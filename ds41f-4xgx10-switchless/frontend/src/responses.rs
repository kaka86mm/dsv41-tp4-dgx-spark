//! OpenAI Responses API (`POST /v1/responses`) on top of the OpenAI chat pipeline: translate the
//! request into a chat-completions body for `prepare()`, then render the engine's deltas in the
//! Responses object / SSE event lifecycle.

use crate::encoding::{api_tool_name, Delta, Encoding, StreamDelta};
use crate::gate::RETRY_AFTER_S;
use crate::server::{
    check_auth, dump, error, hold_image_rows, now_secs, num_i64, prepare, refused, resolve_model_glp, start_mut, App,
    Finish, KEEP_ALIVE,
};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

/// A stable, non-reversible key for response-history ownership. Raw credentials are never held in
/// memory: only an FNV-1a digest of the credential header value (or the empty key when anonymous).
fn owner_key(headers: &HeaderMap) -> String {
    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
    let value = headers
        .get("authorization")
        .or_else(|| headers.get("x-api-key"))
        .map(|v| v.as_bytes());
    match value {
        Some(bytes) => format!("{:016x}", fnv1a64(bytes)),
        None => String::new(),
    }
}

const MAX_INPUT_FILE_BYTES: usize = 8 << 20;

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len().saturating_mul(3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    let mut padded = false;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            padded = true;
            continue;
        }
        if padded {
            return Err("invalid base64 padding".into());
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err("invalid base64 character".into()),
        };
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            if out.len() > MAX_INPUT_FILE_BYTES {
                return Err("input_file data exceeds the 8 MiB limit".into());
            }
        }
    }
    Ok(out)
}

fn namespace_name(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("name").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

fn full_tool_name(name: &str, ns: Option<&Value>) -> Option<String> {
    let ns = ns.and_then(namespace_name)?;
    if name.contains("::") {
        Some(name.to_string())
    } else {
        Some(format!("{ns}::{name}"))
    }
}

fn is_custom_tool(name: &str, custom_tools: &HashSet<String>) -> bool {
    custom_tools.contains(name)
}

fn output_tool_name(
    enc: Encoding,
    name: &str,
    plain_namespaced: &HashSet<String>,
    explicit_namespaced: &HashSet<String>,
) -> String {
    if plain_namespaced.contains(name) {
        return name.to_string();
    }
    if explicit_namespaced.contains(name) {
        return api_tool_name(enc, name).1.to_string();
    }
    // A `namespace::name` the client registered without a separate `namespace` field is the API
    // name itself; never strip a prefix the server did not introduce.
    name.to_string()
}

fn custom_input_from_args(args: &str) -> String {
    match serde_json::from_str::<Value>(args) {
        Ok(Value::Object(o)) => match o.get("input") {
            Some(Value::String(s)) => s.clone(),
            _ if o.is_empty() => String::new(),
            _ => args.to_string(),
        },
        _ => args.to_string(),
    }
}

#[derive(Clone)]
struct EchoFields {
    fields: Map<String, Value>,
}

impl EchoFields {
    fn from_req(req: &Value) -> Self {
        let r = req.as_object();
        let get = |k: &str| r.and_then(|o| o.get(k)).cloned();
        let mut fields = Map::new();
        fields.insert("instructions".into(), get("instructions").unwrap_or(Value::Null));
        fields.insert("tools".into(), get("tools").filter(|v| !v.is_null()).unwrap_or_else(|| json!([])));
        fields.insert("tool_choice".into(), get("tool_choice").unwrap_or_else(|| json!("auto")));
        fields.insert(
            "parallel_tool_calls".into(),
            r.and_then(|o| o.get("parallel_tool_calls")).filter(|v| !v.is_null()).cloned().unwrap_or_else(|| json!(true)),
        );
        fields.insert("max_output_tokens".into(), get("max_output_tokens").unwrap_or(Value::Null));
        fields.insert("temperature".into(), get("temperature").unwrap_or(Value::Null));
        fields.insert("top_p".into(), get("top_p").unwrap_or(Value::Null));
        fields.insert("reasoning".into(), get("reasoning").unwrap_or(Value::Null));
        fields.insert(
            "text".into(),
            get("text").filter(|v| !v.is_null()).unwrap_or_else(|| json!({"format": {"type": "text"}})),
        );
        fields.insert(
            "truncation".into(),
            get("truncation").filter(|v| !v.is_null()).unwrap_or_else(|| json!("disabled")),
        );
        let store = r.and_then(|o| o.get("store")).and_then(Value::as_bool).unwrap_or(true);
        fields.insert("store".into(), json!(store));
        fields.insert("previous_response_id".into(), get("previous_response_id").unwrap_or(Value::Null));
        fields.insert("metadata".into(), get("metadata").filter(|v| !v.is_null()).unwrap_or_else(|| json!({})));
        EchoFields { fields }
    }

    fn apply(&self, m: &mut Map<String, Value>) {
        for (k, v) in &self.fields {
            m.insert(k.clone(), v.clone());
        }
    }
}

fn response_object(
    id: &str,
    created: u64,
    model: &str,
    status: &str,
    echo: &EchoFields,
    output: Vec<Value>,
    output_text: &str,
    usage: Value,
    error: Value,
    incomplete_details: Value,
) -> Value {
    let mut m = Map::new();
    m.insert("id".into(), json!(id));
    m.insert("object".into(), json!("response"));
    m.insert("created_at".into(), json!(created));
    m.insert("status".into(), json!(status));
    m.insert("error".into(), error);
    m.insert("incomplete_details".into(), incomplete_details);
    m.insert("model".into(), json!(model));
    m.insert("output".into(), Value::Array(output));
    m.insert("output_text".into(), json!(output_text));
    m.insert("usage".into(), usage);
    echo.apply(&mut m);
    Value::Object(m)
}

fn assistant_history_message(reasoning: &str, text: &str, calls: &[(String, String, String)]) -> Value {
    let mut m = Map::new();
    m.insert("role".into(), json!("assistant"));
    if text.is_empty() && !calls.is_empty() {
        m.insert("content".into(), Value::Null);
    } else {
        m.insert("content".into(), json!(text));
    }
    if !reasoning.is_empty() {
        m.insert("reasoning_content".into(), json!(reasoning));
    }
    if !calls.is_empty() {
        let arr: Vec<Value> = calls
            .iter()
            .map(|(id, name, args)| {
                json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
            })
            .collect();
        m.insert("tool_calls".into(), Value::Array(arr));
    }
    Value::Object(m)
}

fn content_part(part: &Value) -> Result<Value, String> {
    let o = part.as_object().ok_or("content part must be an object")?;
    let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "input_text" | "output_text" | "text" => {
            let text = match o.get("text") {
                Some(Value::String(s)) => s.clone(),
                None | Some(Value::Null) => String::new(),
                Some(_) => return Err("text content part needs a string text".into()),
            };
            Ok(json!({"type": "text", "text": text}))
        }
        "input_image" | "image_url" => {
            let url = match o.get("image_url") {
                Some(Value::String(s)) => s.clone(),
                Some(v) if v.is_object() => match v.get("url") {
                    Some(Value::String(s)) => s.clone(),
                    _ => return Err("input_image image_url object needs a url".into()),
                },
                None | Some(Value::Null) => {
                    // some clients use a top-level image_url string on the part
                    match o.get("url").and_then(Value::as_str) {
                        Some(s) => s.to_string(),
                        None => return Err("input_image part needs image_url".into()),
                    }
                }
                Some(_) => return Err("input_image image_url must be a string or object".into()),
            };
            Ok(json!({"type": "image_url", "image_url": {"url": url}}))
        }
        "refusal" => {
            let text = match o.get("refusal").or_else(|| o.get("text")) {
                Some(Value::String(s)) => s.clone(),
                None | Some(Value::Null) => String::new(),
                Some(_) => return Err("refusal content part needs a string refusal".into()),
            };
            Ok(json!({"type": "text", "text": text}))
        }
        "input_file" => {
            if let Some(v) = o.get("file_data").filter(|v| !v.is_null()) {
                let data = v.as_str().ok_or("input_file file_data must be a string")?;
                let rest = data
                    .strip_prefix("data:")
                    .ok_or("input_file file_data must be a data: URL")?;
                let (meta, payload) = rest
                    .split_once(',')
                    .ok_or("input_file file_data must be a data: URL with a comma")?;
                let mut meta_parts = meta.split(';');
                let mime = meta_parts.next().unwrap_or("").to_ascii_lowercase();
                let is_base64 = meta_parts.any(|p| p.eq_ignore_ascii_case("base64"));
                if !is_base64 {
                    return Err("input_file data URL must be base64-encoded".into());
                }
                if !(mime.starts_with("text/") || mime == "application/json") {
                    return Err(format!(
                        "input_file media type '{mime}' is not supported; only text/... and application/json data URLs are accepted"
                    ));
                }
                let max_b64_len = ((MAX_INPUT_FILE_BYTES + 2) / 3) * 4 + 1024;
                if payload.len() > max_b64_len {
                    return Err("input_file data exceeds the 8 MiB limit".into());
                }
                let bytes = decode_base64(payload).map_err(|e| format!("input_file: {e}"))?;
                if bytes.len() > MAX_INPUT_FILE_BYTES {
                    return Err("input_file data exceeds the 8 MiB limit".into());
                }
                let decoded = String::from_utf8(bytes)
                    .map_err(|_| "input_file data is not valid UTF-8 text; binary files are not supported".to_string())?;
                let text = match o.get("filename").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    Some(name) => format!("File: {name}\n{decoded}"),
                    None => decoded,
                };
                Ok(json!({"type": "text", "text": text}))
            } else if o.get("file_id").filter(|v| !v.is_null()).is_some() {
                Err("input_file with file_id is not supported; send inline file_data as a base64 text data URL".into())
            } else {
                Err("input_file needs file_data (a base64 data:text/... or data:application/json URL)".into())
            }
        }
        other => Err(format!("unsupported content part type '{other}'")),
    }
}

fn convert_content(content: &Value) -> Result<Value, String> {
    match content {
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Null => Ok(Value::String(String::new())),
        Value::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            let mut all_text = true;
            let mut texts: Vec<String> = Vec::new();
            for p in parts {
                let c = content_part(p)?;
                if c["type"] == "text" {
                    if let Some(s) = c["text"].as_str() {
                        texts.push(s.to_string());
                    }
                } else {
                    all_text = false;
                }
                out.push(c);
            }
            if all_text {
                Ok(Value::String(texts.join("\n\n")))
            } else {
                Ok(Value::Array(out))
            }
        }
        _ => Err("content must be a string or an array of parts".into()),
    }
}

struct ConvertedTools {
    tools: Vec<Value>,
    custom_tools: HashSet<String>,
    plain_namespaced: HashSet<String>,
    explicit_namespaced: HashSet<String>,
}

fn function_tool_value(f: Map<String, Value>, ns: Option<&Value>, out: &mut ConvertedTools) -> Value {
    let name = f.get("name").and_then(Value::as_str).unwrap_or("");
    if let Some(ns) = ns {
        if name.contains("::") {
            out.plain_namespaced.insert(name.to_string());
        }
        if let Some(full) = full_tool_name(name, Some(ns)) {
            out.explicit_namespaced.insert(full);
        }
    } else if name.contains("::") {
        out.plain_namespaced.insert(name.to_string());
    }
    let mut tool = Map::new();
    tool.insert("type".into(), json!("function"));
    tool.insert("function".into(), Value::Object(f));
    if let Some(ns) = ns {
        tool.insert("namespace".into(), ns.clone());
    }
    Value::Object(tool)
}

fn is_builtin_tool_type(ty: &str) -> bool {
    matches!(
        ty,
        "web_search"
            | "file_search"
            | "code_interpreter"
            | "image_generation"
            | "computer"
            | "mcp"
            | "local_shell"
            | "shell"
            | "apply_patch"
    ) || ty.starts_with("web_search_")
        || ty.starts_with("computer_")
}

fn convert_tool_list(tools: &[Value], inherited_ns: Option<&Value>, out: &mut ConvertedTools) -> Result<(), String> {
    for t in tools {
        let o = t.as_object().ok_or("each tool must be an object")?;
        let ns_owned = o
            .get("namespace")
            .filter(|v| !v.is_null())
            .cloned()
            .or_else(|| inherited_ns.cloned());
        let ns = ns_owned.as_ref();
        let ty = o.get("type").and_then(Value::as_str);
        match ty {
            Some("function") => {
                if let Some(f) = o.get("function").and_then(Value::as_object) {
                    // already nested (Chat Completions shape)
                    let tool = function_tool_value(f.clone(), ns, out);
                    out.tools.push(tool);
                    continue;
                }
                // flattened Responses shape: {"type":"function","name":...,"description":...,"parameters":...,"strict":...}
                let name = o.get("name").and_then(Value::as_str).ok_or("function tool needs a name")?;
                let mut f = Map::new();
                f.insert("name".into(), json!(name));
                for k in ["description", "parameters", "strict"] {
                    if let Some(v) = o.get(k).filter(|v| !v.is_null()) {
                        f.insert(k.into(), v.clone());
                    }
                }
                let tool = function_tool_value(f, ns, out);
                out.tools.push(tool);
            }
            Some("custom") => {
                let name = o.get("name").and_then(Value::as_str).ok_or("custom tool needs a name")?;
                let mut desc = o.get("description").and_then(Value::as_str).unwrap_or("").to_string();
                if let Some(fmt) = o.get("format").filter(|v| !v.is_null()) {
                    let hint = match fmt {
                        Value::Object(f) => f
                            .get("definition")
                            .and_then(Value::as_str)
                            .or_else(|| f.get("syntax").and_then(Value::as_str))
                            .map(str::to_string),
                        Value::String(s) => Some(s.clone()),
                        _ => None,
                    };
                    if let Some(hint) = hint.filter(|h| !h.is_empty()) {
                        if !desc.is_empty() {
                            desc.push_str("\n\n");
                        }
                        desc.push_str(&hint);
                    }
                }
                let mut f = Map::new();
                f.insert("name".into(), json!(name));
                if !desc.is_empty() {
                    f.insert("description".into(), json!(desc));
                }
                f.insert(
                    "parameters".into(),
                    json!({
                        "type": "object",
                        "properties": {"input": {"type": "string", "description": "The raw custom tool input text."}},
                        "required": ["input"],
                    }),
                );
                let effective = match ns.and_then(namespace_name) {
                    Some(outer) => format!("{outer}::{name}"),
                    None => name.to_string(),
                };
                let tool = function_tool_value(f, ns, out);
                out.custom_tools.insert(effective);
                out.tools.push(tool);
            }
            Some("namespace") => {
                let outer_raw = o
                    .get("name")
                    .filter(|v| !v.is_null())
                    .or_else(|| o.get("namespace").filter(|v| !v.is_null()))
                    .cloned()
                    .ok_or("namespace tool needs a name")?;
                let outer = namespace_name(&outer_raw).map(Value::String).unwrap_or(outer_raw);
                let children = o
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or("namespace tool needs a tools array")?;
                convert_tool_list(children, Some(&outer), out)?;
            }
            Some("tool_search") => {
                // A server-side tool_search cannot be executed by this server; skip it cleanly. A
                // client-executed one is exposed as a function tool.
                if o.get("execution").and_then(Value::as_str) == Some("client") {
                    let name = o.get("name").and_then(Value::as_str).unwrap_or("tool_search");
                    let mut f = Map::new();
                    f.insert("name".into(), json!(name));
                    if let Some(d) = o.get("description").filter(|v| !v.is_null()) {
                        f.insert("description".into(), d.clone());
                    }
                    let params = o
                        .get("parameters")
                        .filter(|v| !v.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    f.insert("parameters".into(), params);
                    let tool = function_tool_value(f, ns, out);
                    out.tools.push(tool);
                }
            }
            Some(other) if is_builtin_tool_type(other) => {
                // Server-only built-in tools that this front-end cannot execute: skip them cleanly
                // instead of rejecting the whole request (matching anthropic.rs).
            }
            Some(other) => {
                return Err(format!("unsupported tool type '{other}'; only 'function' tools are supported"));
            }
            None => {
                if let Some(f) = o.get("function").and_then(Value::as_object) {
                    let tool = function_tool_value(f.clone(), ns, out);
                    out.tools.push(tool);
                } else {
                    return Err("tool needs a type (only 'function' tools are supported)".into());
                }
            }
        }
    }
    Ok(())
}

fn convert_tools(tools: &Value) -> Result<ConvertedTools, String> {
    let arr = tools.as_array().ok_or("tools must be an array")?;
    let mut out = ConvertedTools {
        tools: Vec::with_capacity(arr.len()),
        custom_tools: HashSet::new(),
        plain_namespaced: HashSet::new(),
        explicit_namespaced: HashSet::new(),
    };
    convert_tool_list(arr, None, &mut out)?;
    Ok(out)
}

fn reasoning_part_texts(v: Option<&Value>) -> Vec<String> {
    let mut texts = Vec::new();
    match v {
        Some(Value::Array(arr)) => {
            for part in arr {
                match part {
                    Value::String(s) => texts.push(s.clone()),
                    Value::Object(p) => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        Some(Value::String(s)) => texts.push(s.clone()),
        _ => {}
    }
    texts
}

fn reasoning_item_text(item: &Map<String, Value>) -> String {
    let content: Vec<String> = reasoning_part_texts(item.get("content")).into_iter().filter(|s| !s.is_empty()).collect();
    if !content.is_empty() {
        return content.join("\n");
    }
    let summary: Vec<String> = reasoning_part_texts(item.get("summary")).into_iter().filter(|s| !s.is_empty()).collect();
    summary.join("\n")
}

fn merge_reasoning_content(obj: &mut Map<String, Value>, r: Option<String>) {
    if let Some(r) = r {
        match obj.get_mut("reasoning_content") {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    s.push('\n');
                }
                s.push_str(&r);
            }
            _ => {
                obj.insert("reasoning_content".into(), json!(r));
            }
        }
    }
}

fn merge_assistant_content(a: Value, b: Value) -> Value {
    match (a, b) {
        (Value::Null, b) => b,
        (a, Value::Null) => a,
        (Value::String(sa), Value::String(sb)) => {
            if sa.is_empty() {
                Value::String(sb)
            } else if sb.is_empty() {
                Value::String(sa)
            } else {
                Value::String(format!("{sa}\n{sb}"))
            }
        }
        (Value::Array(mut aa), Value::Array(bb)) => {
            aa.extend(bb);
            Value::Array(aa)
        }
        (Value::String(sa), Value::Array(bb)) => {
            let mut out = Vec::new();
            if !sa.is_empty() {
                out.push(json!({"type": "text", "text": sa}));
            }
            out.extend(bb);
            Value::Array(out)
        }
        (Value::Array(mut aa), Value::String(sb)) => {
            if !sb.is_empty() {
                aa.push(json!({"type": "text", "text": sb}));
            }
            Value::Array(aa)
        }
        (_, b) => b,
    }
}

fn append_tool_call(assistant: &mut Value, call: Value) {
    let o = assistant.as_object_mut().expect("assistant message is an object");
    match o.get_mut("tool_calls") {
        Some(Value::Array(a)) => a.push(call),
        _ => {
            o.insert("tool_calls".into(), Value::Array(vec![call]));
        }
    }
}

/// Translate an OpenAI Responses request into a Chat Completions request body.
struct Translation {
    oai: Value,
    history_base: Vec<Value>,
    custom_tools: HashSet<String>,
    plain_namespaced: HashSet<String>,
    explicit_namespaced: HashSet<String>,
}

#[allow(dead_code)]
pub(crate) fn responses_to_openai(req: &Value) -> Result<Value, String> {
    responses_to_openai_ex(req).map(|t| t.oai)
}

fn responses_to_openai_ex(req: &Value) -> Result<Translation, String> {
    responses_to_openai_with_history(req, None)
}

fn flush_pending_reasoning(messages: &mut Vec<Value>, pending: &mut Option<String>, open_assistant: &mut bool) {
    if let Some(r) = pending.take().filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "assistant", "content": "", "reasoning_content": r}));
        *open_assistant = true;
    }
}

fn input_call_namespace(item: &Map<String, Value>, name: &str, explicit: &HashSet<String>) -> Option<String> {
    if let Some(ns) = item.get("namespace").filter(|v| !v.is_null()) {
        return namespace_name(ns);
    }
    if explicit.contains(name) {
        if let Some((ns, _)) = name.split_once("::") {
            return Some(ns.to_string());
        }
    }
    let suffix = format!("::{name}");
    let mut found: Option<String> = None;
    for full in explicit {
        if let Some(ns) = full.strip_suffix(&suffix) {
            if !ns.is_empty() {
                if found.is_some() {
                    return None;
                }
                found = Some(ns.to_string());
            }
        }
    }
    found
}

fn responses_to_openai_with_history(req: &Value, recalled_history: Option<&[Value]>) -> Result<Translation, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;

    if let Some(v) = r.get("model") {
        if !v.is_string() {
            return Err("model must be a string".into());
        }
    }
    if let Some(v) = r.get("reasoning").filter(|v| !v.is_null()) {
        if !v.is_object() {
            return Err("reasoning must be an object".into());
        }
    }
    if let Some(v) = r.get("text").filter(|v| !v.is_null()) {
        if !v.is_object() {
            return Err("text must be an object".into());
        }
    }

    let prev_id = match r.get("previous_response_id").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("previous_response_id must be a string".into()),
    };
    let has_prev = prev_id.is_some();
    let mut history: Vec<Value> = Vec::new();
    if let Some(pid) = &prev_id {
        match recalled_history {
            Some(hist) => history.extend(hist.iter().cloned()),
            None => return Err(format!("previous_response_id '{pid}' not found")),
        }
    }

    let instructions = match r.get("instructions").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("instructions must be a string".into()),
    };

    let mut converted_tools: Option<ConvertedTools> = None;
    if let Some(tools) = r.get("tools").filter(|v| !v.is_null()) {
        converted_tools = Some(convert_tools(tools)?);
    }
    let explicit_for_input: HashSet<String> = converted_tools
        .as_ref()
        .map(|ct| ct.explicit_namespaced.clone())
        .unwrap_or_default();

    let mut input_messages: Vec<Value> = Vec::new();
    let mut pending_reasoning: Option<String> = None;
    let mut open_assistant = false;
    let take_reasoning = |pending: &mut Option<String>| pending.take().filter(|s| !s.is_empty());

    match r.get("input") {
        None | Some(Value::Null) => {
            if !has_prev {
                return Err("input is required".into());
            }
        }
        Some(Value::String(s)) => {
            input_messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            if items.is_empty() && !has_prev {
                return Err("input must contain at least one message".into());
            }
            for (i, item) in items.iter().enumerate() {
                match item {
                    Value::String(s) => {
                        flush_pending_reasoning(&mut input_messages, &mut pending_reasoning, &mut open_assistant);
                        input_messages.push(json!({"role": "user", "content": s}));
                        open_assistant = false;
                    }
                    Value::Object(o) => {
                        let ty = o.get("type").and_then(Value::as_str);
                        match ty {
                            Some("reasoning") => {
                                let text = reasoning_item_text(o);
                                if !text.is_empty() {
                                    match &mut pending_reasoning {
                                        Some(p) => {
                                            p.push('\n');
                                            p.push_str(&text);
                                        }
                                        None => pending_reasoning = Some(text),
                                    }
                                }
                            }
                            Some("function_call") | Some("custom_tool_call") => {
                                let custom = ty == Some("custom_tool_call");
                                let label = if custom { "custom_tool_call" } else { "function_call" };
                                let call_id = o
                                    .get("call_id")
                                    .and_then(Value::as_str)
                                    .or_else(|| o.get("id").and_then(Value::as_str))
                                    .ok_or_else(|| format!("input[{i}]: {label} needs call_id"))?;
                                let name = o
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| format!("input[{i}]: {label} needs name"))?;
                                let args = if custom {
                                    let input = match o.get("input") {
                                        Some(Value::String(s)) => s.clone(),
                                        None | Some(Value::Null) => String::new(),
                                        Some(v) => v.to_string(),
                                    };
                                    json!({"input": input}).to_string()
                                } else {
                                    match o.get("arguments") {
                                        Some(Value::String(s)) => s.clone(),
                                        None | Some(Value::Null) => "{}".into(),
                                        Some(v) => v.to_string(),
                                    }
                                };
                                let mut call = json!({
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args},
                                });
                                if let Some(ns) = input_call_namespace(o, name, &explicit_for_input) {
                                    call["namespace"] = json!(ns);
                                }
                                let reasoning = take_reasoning(&mut pending_reasoning);
                                if open_assistant && input_messages.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("assistant") {
                                    let last = input_messages.last_mut().unwrap();
                                    append_tool_call(last, call);
                                    if let Some(obj) = last.as_object_mut() {
                                        merge_reasoning_content(obj, reasoning);
                                    }
                                } else {
                                    let mut msg = Map::new();
                                    msg.insert("role".into(), json!("assistant"));
                                    msg.insert("content".into(), Value::Null);
                                    if let Some(r) = reasoning {
                                        msg.insert("reasoning_content".into(), json!(r));
                                    }
                                    msg.insert("tool_calls".into(), Value::Array(vec![call]));
                                    input_messages.push(Value::Object(msg));
                                    open_assistant = true;
                                }
                            }
                            Some("function_call_output") | Some("custom_tool_call_output") => {
                                let label = if ty == Some("custom_tool_call_output") { "custom_tool_call_output" } else { "function_call_output" };
                                let call_id = o
                                    .get("call_id")
                                    .and_then(Value::as_str)
                                    .or_else(|| o.get("id").and_then(Value::as_str))
                                    .ok_or_else(|| format!("input[{i}]: {label} needs call_id"))?;
                                let output = match o.get("output") {
                                    Some(Value::String(s)) => Value::String(s.clone()),
                                    None | Some(Value::Null) => Value::String(String::new()),
                                    Some(Value::Array(arr)) => convert_content(&Value::Array(arr.clone()))
                                        .map_err(|e| format!("input[{i}]: {e}"))?,
                                    Some(v) => Value::String(v.to_string()),
                                };
                                flush_pending_reasoning(&mut input_messages, &mut pending_reasoning, &mut open_assistant);
                                input_messages.push(json!({"role": "tool", "tool_call_id": call_id, "content": output}));
                                open_assistant = false;
                            }
                            Some("message") | None if o.get("role").and_then(Value::as_str).is_some() || ty == Some("message") => {
                                let role_in = o.get("role").and_then(Value::as_str).ok_or_else(|| format!("input[{i}]: message needs role"))?;
                                let role = match role_in {
                                    "developer" => "system",
                                    r @ ("system" | "user" | "assistant") => r,
                                    other => return Err(format!("input[{i}]: unsupported role '{other}'")),
                                };
                                let content = convert_content(o.get("content").unwrap_or(&Value::Null))
                                    .map_err(|e| format!("input[{i}]: {e}"))?;
                                if role == "assistant" {
                                    let reasoning = take_reasoning(&mut pending_reasoning);
                                    if open_assistant && input_messages.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("assistant") {
                                        let last = input_messages.last_mut().unwrap();
                                        if let Some(obj) = last.as_object_mut() {
                                            let old = obj.get("content").cloned().unwrap_or(Value::Null);
                                            obj.insert("content".into(), merge_assistant_content(old, content));
                                            merge_reasoning_content(obj, reasoning);
                                        }
                                    } else {
                                        let mut msg = Map::new();
                                        msg.insert("role".into(), json!("assistant"));
                                        msg.insert("content".into(), content);
                                        if let Some(r) = reasoning {
                                            msg.insert("reasoning_content".into(), json!(r));
                                        }
                                        input_messages.push(Value::Object(msg));
                                        open_assistant = true;
                                    }
                                } else {
                                    flush_pending_reasoning(&mut input_messages, &mut pending_reasoning, &mut open_assistant);
                                    let mut msg = Map::new();
                                    msg.insert("role".into(), json!(role));
                                    msg.insert("content".into(), content);
                                    input_messages.push(Value::Object(msg));
                                    open_assistant = false;
                                }
                            }
                            _ => {
                                return Err(format!(
                                    "input[{i}]: unsupported input item type {:?}",
                                    ty.unwrap_or("<missing>")
                                ))
                            }
                        }
                    }
                    _ => return Err(format!("input[{i}] must be a string or an object")),
                }
            }
            flush_pending_reasoning(&mut input_messages, &mut pending_reasoning, &mut open_assistant);
        }
        Some(_) => return Err("input must be a string or an array of items".into()),
    }

    let mut history_base = history;
    history_base.extend(input_messages.iter().cloned());
    let mut messages: Vec<Value> = Vec::new();
    if let Some(instr) = instructions.filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "system", "content": instr}));
    }
    messages.extend(history_base.iter().cloned());
    if messages.is_empty() {
        return Err("input must contain at least one message".into());
    }

    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(messages));

    if let Some(tc) = r.get("tool_choice").filter(|v| !v.is_null()) {
        match tc {
            Value::String(s) if matches!(s.as_str(), "none" | "auto" | "required") => {
                out.insert("tool_choice".into(), json!(s));
            }
            Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                Some("allowed_tools") => {
                    let mode = match o.get("mode") {
                        None | Some(Value::Null) => "auto",
                        Some(Value::String(s)) if s == "auto" => "auto",
                        Some(Value::String(s)) if s == "required" => "required",
                        Some(other) => {
                            return Err(format!(
                                "invalid tool_choice.allowed_tools mode {other}; expected 'auto' or 'required'"
                            ))
                        }
                    };
                    out.insert("tool_choice".into(), json!(mode));
                    if let Some(allowed_val) = o.get("tools").filter(|v| !v.is_null()) {
                        let allowed = allowed_val
                            .as_array()
                            .ok_or("tool_choice.allowed_tools.tools must be an array")?;
                        let mut ids: HashSet<(Option<String>, String)> = HashSet::new();
                        for t in allowed {
                            match t {
                                Value::String(s) => {
                                    ids.insert((None, s.clone()));
                                }
                                Value::Object(x) => {
                                    let nested = x.get("function").and_then(Value::as_object);
                                    let name = x
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .map(str::to_string)
                                        .or_else(|| {
                                            nested
                                                .and_then(|f| f.get("name"))
                                                .and_then(Value::as_str)
                                                .map(str::to_string)
                                        });
                                    if let Some(name) = name {
                                        let ns = x
                                            .get("namespace")
                                            .filter(|v| !v.is_null())
                                            .and_then(namespace_name)
                                            .or_else(|| {
                                                nested
                                                    .and_then(|f| f.get("namespace"))
                                                    .filter(|v| !v.is_null())
                                                    .and_then(namespace_name)
                                            });
                                        ids.insert((ns, name));
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(ct) = converted_tools.as_mut() {
                            if ids.is_empty() {
                                ct.tools.clear();
                            } else {
                                ct.tools.retain(|t| {
                                    let fname = t
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    let tns = t.get("namespace").and_then(namespace_name);
                                    ids.contains(&(tns, fname.to_string()))
                                });
                            }
                        }
                    }
                }
                Some("custom") => match o.get("name").and_then(Value::as_str) {
                    Some(n) => {
                        out.insert("tool_choice".into(), json!({"type": "function", "function": {"name": n}}));
                    }
                    None => return Err("invalid tool_choice: expected auto, none, required, or a named function".into()),
                },
                ty => {
                    let name = match ty {
                        Some("function") => {
                            if let Some(n) = o.get("name").and_then(Value::as_str) {
                                Some(n.to_string())
                            } else {
                                o.get("function")
                                    .and_then(Value::as_object)
                                    .and_then(|f| f.get("name"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                            }
                        }
                        Some("tool") => o.get("name").and_then(Value::as_str).map(str::to_string),
                        _ => None,
                    };
                    match name {
                        Some(n) => {
                            out.insert("tool_choice".into(), json!({"type": "function", "function": {"name": n}}));
                        }
                        None => return Err("invalid tool_choice: expected auto, none, required, or a named function".into()),
                    }
                }
            },
            _ => return Err("invalid tool_choice: expected auto, none, required, or a named function".into()),
        }
    }

    let (custom_tools, plain_namespaced, explicit_namespaced) = match converted_tools {
        Some(ct) => {
            out.insert("tools".into(), Value::Array(ct.tools));
            (ct.custom_tools, ct.plain_namespaced, ct.explicit_namespaced)
        }
        None => (HashSet::new(), HashSet::new(), HashSet::new()),
    };

    if let Some(v) = r.get("parallel_tool_calls").filter(|v| !v.is_null()) {
        out.insert("parallel_tool_calls".into(), v.clone());
    }
    if let Some(v) = r.get("reasoning").filter(|v| !v.is_null()) {
        out.insert("reasoning".into(), v.clone());
        if let Some(o) = v.as_object() {
            let has_summary = o.get("summary").filter(|x| !x.is_null()).is_some();
            let has_effort = o.get("effort").filter(|x| !x.is_null()).is_some()
                || o.get("reasoning_effort").filter(|x| !x.is_null()).is_some();
            let disabled = matches!(o.get("enabled"), Some(Value::Bool(false)));
            if has_summary && !has_effort && !disabled {
                out.insert("thinking".into(), json!({"type": "enabled"}));
            }
        }
    }
    for k in ["temperature", "top_p", "top_k", "seed", "stream"] {
        if let Some(v) = r.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(v) = r.get("max_output_tokens").filter(|v| !v.is_null()) {
        match num_i64(v) {
            Some(n) if n >= 1 => {
                out.insert("max_tokens".into(), json!(n));
            }
            _ => return Err("max_output_tokens must be a positive integer".into()),
        }
    }

    if let Some(fmt) = r.get("text").and_then(|t| t.get("format")).filter(|v| !v.is_null()) {
        let o = fmt.as_object().ok_or("text.format must be an object")?;
        let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
        let rf = match ty {
            "text" => json!({"type": "text"}),
            "json_object" => json!({"type": "json_object"}),
            "json_schema" => {
                let mut js = if let Some(Value::Object(j)) = o.get("json_schema") {
                    // already nested
                    Value::Object(j.clone())
                } else {
                    let name = o.get("name").and_then(Value::as_str).ok_or("text.format json_schema needs a name")?;
                    let schema = o.get("schema").cloned().ok_or("text.format json_schema needs a schema")?;
                    let mut j = Map::new();
                    j.insert("name".into(), json!(name));
                    j.insert("schema".into(), schema);
                    if let Some(v) = o.get("strict").filter(|v| !v.is_null()) {
                        j.insert("strict".into(), v.clone());
                    }
                    Value::Object(j)
                };
                if let (Some(j), Some(d)) = (
                    js.as_object_mut(),
                    o.get("description").filter(|v| !v.is_null()),
                ) {
                    j.entry("description").or_insert_with(|| d.clone());
                }
                json!({"type": "json_schema", "json_schema": js})
            }
            other => return Err(format!("unsupported text.format type '{other}'")),
        };
        out.insert("response_format".into(), rf);
    }

    Ok(Translation {
        oai: Value::Object(out),
        history_base,
        custom_tools,
        plain_namespaced,
        explicit_namespaced,
    })
}

fn responses_usage(usage: &crate::server::Usage) -> Value {
    json!({
        "input_tokens": usage.prompt,
        "input_tokens_details": {"cached_tokens": usage.cached},
        "output_tokens": usage.completion,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning},
        "total_tokens": usage.prompt + usage.completion,
    })
}

async fn send_event(tx: &mpsc::Sender<Event>, name: &str, data: &Value) -> bool {
    let event = Event::default().event(name).data(data.to_string());
    matches!(
        tokio::time::timeout(std::time::Duration::from_secs(60), tx.send(event)).await,
        Ok(Ok(()))
    )
}

fn next_seq(seq: &mut u64) -> u64 {
    let s = *seq;
    *seq += 1;
    s
}

async fn send_error_event(tx: &mpsc::Sender<Event>, seq: &mut u64, code: &str, msg: impl Into<String>) -> bool {
    let data = json!({
        "type": "error",
        "sequence_number": next_seq(seq),
        "code": code,
        "message": msg.into(),
        "param": Value::Null,
    });
    send_event(tx, "error", &data).await
}

struct ResponseCtx {
    echo: EchoFields,
    custom_tools: HashSet<String>,
    plain_namespaced: HashSet<String>,
    explicit_namespaced: HashSet<String>,
    history_messages: Vec<Value>,
    store_history: bool,
    owner: String,
    is_glp: bool,
}

#[allow(dead_code)]
pub(crate) async fn get_response(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let owner = owner_key(&headers);
    let meta = app
        .response_history
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_meta(&id, &owner);
    let Some((messages, glp, created_at)) = meta else {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", format!("response '{id}' not found"));
    };
    let model = if glp {
        app.cfg.glp_model_name.clone().unwrap_or_else(|| app.cfg.model_name.clone())
    } else {
        app.cfg.model_name.clone()
    };
    let body = json!({
        "id": id,
        "object": "response",
        "status": "completed",
        "created_at": created_at,
        "model": model,
        "messages_count": messages.len(),
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

#[allow(dead_code)]
pub(crate) async fn delete_response(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let owner = owner_key(&headers);
    let removed = app
        .response_history
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id, &owner);
    if !removed {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", format!("response '{id}' not found"));
    }
    let body = json!({"id": id, "object": "response", "deleted": true});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

pub(crate) async fn responses(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    // Keep the borrowed-image entry point linked for callers that do not take ownership.
    let _ = crate::server::start;
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON: {e}")),
    };
    drop(body);
    if let Some(m) = req.get("model") {
        if !m.is_string() {
            return error(StatusCode::BAD_REQUEST, "invalid_request_error", "model must be a string");
        }
    }
    let (resp_model, is_glp) = match resolve_model_glp(&app.cfg, req.get("model").and_then(Value::as_str)) {
        Ok(v) => v,
        Err(e) => return e.response(),
    };
    let owner = owner_key(&headers);
    let prev_id = match req.get("previous_response_id").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", "previous_response_id must be a string"),
    };
    let recalled = match &prev_id {
        Some(pid) => {
            let hit = app
                .response_history
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recall(pid, is_glp, &owner);
            match hit {
                Some(hist) => Some(hist),
                None => {
                    return error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        format!("previous_response_id '{pid}' not found"),
                    )
                }
            }
        }
        None => None,
    };
    let tr = match responses_to_openai_with_history(&req, recalled.as_deref().map(|v| v.as_slice())) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let Translation {
        oai,
        history_base,
        custom_tools,
        plain_namespaced,
        explicit_namespaced,
    } = tr;
    let echo = EchoFields::from_req(&req);
    let store_history = req.get("store") != Some(&Value::Bool(false));
    let req_for_dump = if app.cfg.dump_dir.is_some() { req } else { drop(req); Value::Null };
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    drop(oai);
    p.model = resp_model;
    p.glp = is_glp;
    if let Err(resp) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return resp;
    }
    let history_messages = if store_history {
        history_base
    } else {
        drop(history_base);
        Vec::new()
    };
    let ctx = ResponseCtx {
        echo,
        custom_tools,
        plain_namespaced,
        explicit_namespaced,
        history_messages,
        store_history,
        owner,
        is_glp,
    };

    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return responses_stream(app, p, req_for_dump, None, ctx);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => {
            let mut resp = refused(r).response();
            resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
            return resp;
        }
    };
    if p.stream {
        let gen = match start_mut(&app, &mut p, pass).await {
            Ok(g) => g,
            Err(e) => return e.response(),
        };
        return responses_stream(app, p, req_for_dump, Some(gen), ctx);
    }
    let mut gen = match start_mut(&app, &mut p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req_for_dump, &p, &gen);
    let id = format!("resp_{}", app.random_hex(24));
    let created = now_secs();
    let model = p.model.clone();
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut trailing_text = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut saw_call_delta = false;
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => {
                    if saw_call_delta {
                        trailing_text.push_str(&s);
                    } else {
                        text.push_str(&s);
                    }
                }
                Delta::ToolCall(_, name, args) => {
                    saw_call_delta = true;
                    calls.push((name, args));
                }
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        }
    };

    let incomplete = finish == Finish::Length || gen.loop_aborted() || gen.had_incomplete_call();
    let all_text = if trailing_text.is_empty() {
        text.clone()
    } else if text.is_empty() {
        trailing_text.clone()
    } else {
        format!("{text}{trailing_text}")
    };
    let mut output: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        let reasoning_status = if incomplete && calls.is_empty() && text.is_empty() {
            "incomplete"
        } else {
            "completed"
        };
        output.push(json!({
            "id": format!("rs_{}", app.random_hex(24)),
            "type": "reasoning",
            "status": reasoning_status,
            "summary": [{"type": "summary_text", "text": reasoning}],
            "content": [{"type": "reasoning_text", "text": reasoning}],
        }));
    }
    if !text.is_empty() || (calls.is_empty() && reasoning.is_empty()) {
        let message_status = if incomplete && calls.is_empty() && !text.is_empty() {
            "incomplete"
        } else {
            "completed"
        };
        output.push(json!({
            "id": format!("msg_{}", app.random_hex(24)),
            "type": "message",
            "status": message_status,
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }));
    }
    let mut history_calls: Vec<(String, String, String)> = Vec::new();
    for (raw_name, args) in calls {
        let custom = is_custom_tool(&raw_name, &ctx.custom_tools);
        let out_name = output_tool_name(app.cfg.encoding, &raw_name, &ctx.plain_namespaced, &ctx.explicit_namespaced);
        let namespace = if ctx.explicit_namespaced.contains(&raw_name) {
            api_tool_name(app.cfg.encoding, &raw_name).0.map(str::to_string)
        } else {
            None
        };
        let call_id = format!("call_{}", app.random_hex(24));
        let mut item = if custom {
            let input = custom_input_from_args(&args);
            json!({
                "id": format!("ctc_{}", app.random_hex(24)),
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": call_id,
                "name": out_name,
                "input": input,
            })
        } else {
            json!({
                "id": format!("fc_{}", app.random_hex(24)),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": out_name,
                "arguments": args,
            })
        };
        if let Some(ns) = namespace {
            item["namespace"] = json!(ns);
        }
        output.push(item);
        history_calls.push((call_id, raw_name, args));
    }
    if !trailing_text.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", app.random_hex(24)),
            "type": "message",
            "status": if incomplete { "incomplete" } else { "completed" },
            "role": "assistant",
            "content": [{"type": "output_text", "text": trailing_text, "annotations": []}],
        }));
    }
    if ctx.store_history {
        let mut hist = ctx.history_messages.clone();
        hist.push(assistant_history_message(&reasoning, &all_text, &history_calls));
        app.response_history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remember(id.clone(), hist, ctx.is_glp, ctx.owner.clone());
    }
    let incomplete_reason = if finish == Finish::Length || gen.loop_aborted() {
        "max_output_tokens"
    } else if incomplete {
        "incomplete_tool_call"
    } else {
        "content_filter"
    };
    let body = response_object(
        &id,
        created,
        &model,
        if incomplete { "incomplete" } else { "completed" },
        &ctx.echo,
        output,
        &all_text,
        responses_usage(&usage),
        Value::Null,
        if incomplete { json!({"reason": incomplete_reason}) } else { Value::Null },
    );
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

enum OpenItem {
    None,
    Reasoning { index: usize, id: String, text: String },
    Message { index: usize, id: String, text: String },
}

async fn close_open_item(
    tx: &mpsc::Sender<Event>,
    seq: &mut u64,
    open: &mut OpenItem,
    output: &mut Vec<Value>,
    active_calls: &mut HashMap<usize, ActiveCall>,
    completed_calls: &mut Vec<(String, String, String)>,
    status: &str,
) -> bool {
    let closed = match std::mem::replace(open, OpenItem::None) {
        OpenItem::None => true,
        OpenItem::Reasoning { index, id, text } => {
            let done = json!({
                "type": "response.reasoning_summary_text.done",
                "sequence_number": next_seq(seq),
                "item_id": id,
                "output_index": index,
                "summary_index": 0,
                "text": text,
            });
            if !send_event(tx, "response.reasoning_summary_text.done", &done).await {
                return false;
            }
            let part_done = json!({
                "type": "response.reasoning_summary_part.done",
                "sequence_number": next_seq(seq),
                "item_id": id,
                "output_index": index,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": text},
            });
            if !send_event(tx, "response.reasoning_summary_part.done", &part_done).await {
                return false;
            }
            let item = json!({
                "id": id,
                "type": "reasoning",
                "status": status,
                "summary": [{"type": "summary_text", "text": text}],
                "content": [{"type": "reasoning_text", "text": text}],
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "sequence_number": next_seq(seq),
                "output_index": index,
                "item": item,
            });
            if !send_event(tx, "response.output_item.done", &item_done).await {
                return false;
            }
            output.push(item);
            true
        }
        OpenItem::Message { index, id, text } => {
            let text_done = json!({
                "type": "response.output_text.done",
                "sequence_number": next_seq(seq),
                "item_id": id,
                "output_index": index,
                "content_index": 0,
                "text": text,
                "logprobs": [],
            });
            if !send_event(tx, "response.output_text.done", &text_done).await {
                return false;
            }
            let part_done = json!({
                "type": "response.content_part.done",
                "sequence_number": next_seq(seq),
                "item_id": id,
                "output_index": index,
                "content_index": 0,
                "part": {"type": "output_text", "text": text, "annotations": []},
            });
            if !send_event(tx, "response.content_part.done", &part_done).await {
                return false;
            }
            let item = json!({
                "id": id,
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            });
            let item_done = json!({
                "type": "response.output_item.done",
                "sequence_number": next_seq(seq),
                "output_index": index,
                "item": item,
            });
            if !send_event(tx, "response.output_item.done", &item_done).await {
                return false;
            }
            output.push(item);
            true
        }
    };
    if !closed {
        return false;
    }
    close_active_calls(tx, seq, active_calls, output, completed_calls, status).await
}

struct ActiveCall {
    output_index: usize,
    item_id: String,
    call_id: String,
    name: String,
    raw_name: String,
    custom: bool,
    namespace: Option<String>,
    args: String,
    input_scan_pos: usize,
    in_input_string: bool,
    input_closed: bool,
    escape_state: u8,
    unicode_buf: String,
    pending_high: Option<u16>,
    input_decoded: String,
    emitted_input_len: usize,
}

impl ActiveCall {
    fn flush_pending_high(&mut self) {
        if self.pending_high.take().is_some() {
            self.input_decoded.push('\u{FFFD}');
        }
    }

    fn push_custom_codepoint(&mut self, code: u16) {
        if let Some(high) = self.pending_high.take() {
            if (0xDC00..=0xDFFF).contains(&code) {
                let cp = 0x10000 + (((high as u32 - 0xD800) << 10) | (code as u32 - 0xDC00));
                if let Some(c) = char::from_u32(cp) {
                    self.input_decoded.push(c);
                }
                return;
            }
            self.input_decoded.push('\u{FFFD}');
        }
        if (0xD800..=0xDBFF).contains(&code) {
            self.pending_high = Some(code);
        } else if (0xDC00..=0xDFFF).contains(&code) {
            self.input_decoded.push('\u{FFFD}');
        } else if let Some(c) = char::from_u32(code as u32) {
            self.input_decoded.push(c);
        }
    }

    /// Incrementally decode the top-level `"input"` string field out of the streamed JSON
    /// arguments and return only the newly decoded text.
    fn drain_custom_input(&mut self) -> String {
        if !self.custom {
            return String::new();
        }
        let before = self.emitted_input_len;
        loop {
            if self.input_closed {
                break;
            }
            if !self.in_input_string {
                let len = self.args.len();
                let Some(rest) = self.args.get(self.input_scan_pos..) else { break };
                let Some(rel) = rest.find("\"input\"") else { break };
                let key_end = self.input_scan_pos + rel + 7;
                let mut i = key_end;
                while i < len && self.args.as_bytes()[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= len {
                    break;
                }
                if self.args.as_bytes()[i] != b':' {
                    self.input_scan_pos = key_end;
                    continue;
                }
                i += 1;
                while i < len && self.args.as_bytes()[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= len {
                    break;
                }
                if self.args.as_bytes()[i] == b'"' {
                    self.in_input_string = true;
                    self.input_scan_pos = i + 1;
                    continue;
                }
                self.input_closed = true;
                self.input_scan_pos = i + 1;
                break;
            }
            let len = self.args.len();
            let mut i = self.input_scan_pos;
            while i < len {
                let b = self.args.as_bytes()[i];
                if self.escape_state == 2 {
                    if b.is_ascii_hexdigit() {
                        self.unicode_buf.push(b as char);
                        i += 1;
                        if self.unicode_buf.len() == 4 {
                            let hex = std::mem::take(&mut self.unicode_buf);
                            let code = u16::from_str_radix(&hex, 16).unwrap_or(0xFFFD);
                            self.escape_state = 0;
                            self.push_custom_codepoint(code);
                        }
                        continue;
                    }
                    self.escape_state = 0;
                    self.unicode_buf.clear();
                    self.flush_pending_high();
                    self.push_custom_codepoint(0xFFFD);
                }
                if self.escape_state == 1 {
                    self.escape_state = 0;
                    match b {
                        b'"' => {
                            self.flush_pending_high();
                            self.input_decoded.push('"');
                        }
                        b'\\' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\\');
                        }
                        b'/' => {
                            self.flush_pending_high();
                            self.input_decoded.push('/');
                        }
                        b'b' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\u{0008}');
                        }
                        b'f' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\u{000c}');
                        }
                        b'n' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\n');
                        }
                        b'r' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\r');
                        }
                        b't' => {
                            self.flush_pending_high();
                            self.input_decoded.push('\t');
                        }
                        b'u' => {
                            self.escape_state = 2;
                            self.unicode_buf.clear();
                        }
                        _ => {}
                    }
                    i += 1;
                    continue;
                }
                match b {
                    b'\\' => {
                        self.escape_state = 1;
                        i += 1;
                    }
                    b'"' => {
                        self.in_input_string = false;
                        self.input_closed = true;
                        i += 1;
                        break;
                    }
                    _ => {
                        let ch = self.args[i..].chars().next().unwrap();
                        self.flush_pending_high();
                        self.input_decoded.push(ch);
                        i += ch.len_utf8();
                    }
                }
            }
            self.input_scan_pos = i;
            if self.input_closed || i >= len {
                break;
            }
        }
        let start = before.min(self.input_decoded.len());
        let start = if self.input_decoded.is_char_boundary(start) {
            start
        } else {
            let mut s = start;
            while s > 0 && !self.input_decoded.is_char_boundary(s) {
                s -= 1;
            }
            s
        };
        let out = self.input_decoded[start..].to_string();
        self.emitted_input_len = self.input_decoded.len();
        out
    }
}

async fn finish_active_call(
    tx: &mpsc::Sender<Event>,
    seq: &mut u64,
    call: ActiveCall,
    final_args: String,
    status: &str,
    output: &mut Vec<Value>,
    completed_calls: &mut Vec<(String, String, String)>,
) -> bool {
    let mut call = call;
    let output_index = call.output_index;
    let item_id = call.item_id.clone();
    let call_id = call.call_id.clone();
    let name = call.name.clone();
    let raw_name = call.raw_name.clone();
    let custom = call.custom;
    let namespace = call.namespace.clone();
    if custom {
        let extra = call.drain_custom_input();
        if !extra.is_empty() {
            let delta = json!({
                "type": "response.custom_tool_call_input.delta",
                "sequence_number": next_seq(seq),
                "item_id": item_id,
                "output_index": output_index,
                "delta": extra,
            });
            if !send_event(tx, "response.custom_tool_call_input.delta", &delta).await {
                return false;
            }
        }
        let input = custom_input_from_args(&final_args);
        let already = call.emitted_input_len.min(input.len());
        if already < input.len() && input.is_char_boundary(already) {
            let suffix = &input[already..];
            if !suffix.is_empty() {
                let delta = json!({
                    "type": "response.custom_tool_call_input.delta",
                    "sequence_number": next_seq(seq),
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": suffix,
                });
                if !send_event(tx, "response.custom_tool_call_input.delta", &delta).await {
                    return false;
                }
            }
        }
        let done = json!({
            "type": "response.custom_tool_call_input.done",
            "sequence_number": next_seq(seq),
            "item_id": item_id,
            "output_index": output_index,
            "input": input,
        });
        if !send_event(tx, "response.custom_tool_call_input.done", &done).await {
            return false;
        }
        let mut item = json!({
            "id": item_id,
            "type": "custom_tool_call",
            "status": status,
            "call_id": call_id,
            "name": name,
            "input": input,
        });
        if let Some(ns) = namespace {
            item["namespace"] = json!(ns);
        }
        let item_done = json!({
            "type": "response.output_item.done",
            "sequence_number": next_seq(seq),
            "output_index": output_index,
            "item": item,
        });
        if !send_event(tx, "response.output_item.done", &item_done).await {
            return false;
        }
        output.push(item);
        completed_calls.push((call_id, raw_name, final_args));
    } else {
        let args_done = json!({
            "type": "response.function_call_arguments.done",
            "sequence_number": next_seq(seq),
            "item_id": item_id,
            "output_index": output_index,
            "name": name,
            "arguments": final_args,
        });
        if !send_event(tx, "response.function_call_arguments.done", &args_done).await {
            return false;
        }
        let mut item = json!({
            "id": item_id,
            "type": "function_call",
            "status": status,
            "call_id": call_id,
            "name": name,
            "arguments": final_args,
        });
        if let Some(ns) = namespace {
            item["namespace"] = json!(ns);
        }
        let item_done = json!({
            "type": "response.output_item.done",
            "sequence_number": next_seq(seq),
            "output_index": output_index,
            "item": item,
        });
        if !send_event(tx, "response.output_item.done", &item_done).await {
            return false;
        }
        output.push(item);
        completed_calls.push((call_id, raw_name, final_args));
    }
    true
}

async fn close_active_calls(
    tx: &mpsc::Sender<Event>,
    seq: &mut u64,
    active_calls: &mut HashMap<usize, ActiveCall>,
    output: &mut Vec<Value>,
    completed_calls: &mut Vec<(String, String, String)>,
    status: &str,
) -> bool {
    if active_calls.is_empty() {
        return true;
    }
    let mut calls: Vec<(usize, ActiveCall)> = active_calls.drain().collect();
    calls.sort_by_key(|(_, c)| c.output_index);
    for (_, call) in calls {
        let args = call.args.clone();
        if !finish_active_call(tx, seq, call, args, status, output, completed_calls).await {
            return false;
        }
    }
    true
}

fn responses_stream(app: Arc<App>, p: crate::server::Prepared, req: Value, started: Option<crate::server::Gen>, ctx: ResponseCtx) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut seq: u64 = 0;
        let mut p = p;
        let mut gen = match started {
            Some(gen) => gen,
            None => {
                let pass = {
                    let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                    let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                    if tx.send(Event::default().comment(note)).await.is_err() {
                        return;
                    }
                    tokio::select! {
                        r = app.gate.enter(&app.engine) => match r {
                            Ok(pass) => pass,
                            Err(r) => {
                                let e = refused(r);
                                let code = e.responses_code();
                                send_error_event(&tx, &mut seq, code, e.2).await;
                                return;
                            }
                        },
                        _ = tx.closed() => return,
                    }
                };
                tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    r = start_mut(&app, &mut p, pass) => match r {
                        Ok(g) => g,
                        Err(e) => {
                            let code = e.responses_code();
                            send_error_event(&tx, &mut seq, code, e.2).await;
                            return;
                        }
                    },
                }
            }
        };
        dump(&app, &req, &p, &gen);
        let id = format!("resp_{}", app.random_hex(24));
        let created = now_secs();
        let model = p.model.clone();
        let skeleton = response_object(
            &id,
            created,
            &model,
            "in_progress",
            &ctx.echo,
            Vec::new(),
            "",
            Value::Null,
            Value::Null,
            Value::Null,
        );
        for event in ["response.created", "response.in_progress"] {
            let data = json!({"type": event, "sequence_number": next_seq(&mut seq), "response": skeleton});
            if !send_event(&tx, event, &data).await {
                return;
            }
        }

        let mut output: Vec<Value> = Vec::new();
        let mut open = OpenItem::None;
        let mut next_index: usize = 0;
        let mut content_text = String::new();
        let mut reasoning_text = String::new();
        let mut completed_calls: Vec<(String, String, String)> = Vec::new();
        let mut active_calls: HashMap<usize, ActiveCall> = HashMap::new();
        let mut saw_incomplete_call = false;
        let mut out: Vec<StreamDelta> = Vec::new();
        loop {
            let end = tokio::select! {
                biased;
                _ = tx.closed() => return,
                r = gen.next_stream(&mut out) => r,
            };
            for d in out.drain(..) {
                match d {
                    StreamDelta::Reasoning(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        reasoning_text.push_str(&s);
                        if !matches!(open, OpenItem::Reasoning { .. }) {
                            if !close_open_item(&tx, &mut seq, &mut open, &mut output, &mut active_calls, &mut completed_calls, "completed").await {
                                return;
                            }
                            let index = next_index;
                            next_index += 1;
                            let item_id = format!("rs_{}", app.random_hex(24));
                            let added = json!({
                                "type": "response.output_item.added",
                                "sequence_number": next_seq(&mut seq),
                                "output_index": index,
                                "item": {
                                    "id": item_id,
                                    "type": "reasoning",
                                    "status": "in_progress",
                                    "summary": [],
                                    "content": [],
                                },
                            });
                            if !send_event(&tx, "response.output_item.added", &added).await {
                                return;
                            }
                            let part_added = json!({
                                "type": "response.reasoning_summary_part.added",
                                "sequence_number": next_seq(&mut seq),
                                "item_id": item_id,
                                "output_index": index,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": ""},
                            });
                            if !send_event(&tx, "response.reasoning_summary_part.added", &part_added).await {
                                return;
                            }
                            open = OpenItem::Reasoning { index, id: item_id, text: String::new() };
                        }
                        if let OpenItem::Reasoning { index, id: item_id, text } = &mut open {
                            text.push_str(&s);
                            let delta = json!({
                                "type": "response.reasoning_summary_text.delta",
                                "sequence_number": next_seq(&mut seq),
                                "item_id": item_id,
                                "output_index": index,
                                "summary_index": 0,
                                "delta": s,
                            });
                            if !send_event(&tx, "response.reasoning_summary_text.delta", &delta).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::Content(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if !matches!(open, OpenItem::Message { .. }) {
                            if !close_open_item(&tx, &mut seq, &mut open, &mut output, &mut active_calls, &mut completed_calls, "completed").await {
                                return;
                            }
                            let index = next_index;
                            next_index += 1;
                            let item_id = format!("msg_{}", app.random_hex(24));
                            let added = json!({
                                "type": "response.output_item.added",
                                "sequence_number": next_seq(&mut seq),
                                "output_index": index,
                                "item": {
                                    "id": item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                },
                            });
                            if !send_event(&tx, "response.output_item.added", &added).await {
                                return;
                            }
                            let part_added = json!({
                                "type": "response.content_part.added",
                                "sequence_number": next_seq(&mut seq),
                                "item_id": item_id,
                                "output_index": index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            });
                            if !send_event(&tx, "response.content_part.added", &part_added).await {
                                return;
                            }
                            open = OpenItem::Message { index, id: item_id, text: String::new() };
                        }
                        content_text.push_str(&s);
                        if let OpenItem::Message { index, id: item_id, text } = &mut open {
                            text.push_str(&s);
                            let delta = json!({
                                "type": "response.output_text.delta",
                                "sequence_number": next_seq(&mut seq),
                                "item_id": item_id,
                                "output_index": index,
                                "content_index": 0,
                                "delta": s,
                                "logprobs": [],
                            });
                            if !send_event(&tx, "response.output_text.delta", &delta).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::ToolCallStart { index, name } => {
                        if !close_open_item(&tx, &mut seq, &mut open, &mut output, &mut active_calls, &mut completed_calls, "completed").await {
                            return;
                        }
                        let output_index = next_index;
                        next_index += 1;
                        let custom = is_custom_tool(&name, &ctx.custom_tools);
                        let out_name = output_tool_name(app.cfg.encoding, &name, &ctx.plain_namespaced, &ctx.explicit_namespaced);
                        let namespace = if ctx.explicit_namespaced.contains(&name) {
                            api_tool_name(app.cfg.encoding, &name).0.map(str::to_string)
                        } else {
                            None
                        };
                        let item_id = if custom {
                            format!("ctc_{}", app.random_hex(24))
                        } else {
                            format!("fc_{}", app.random_hex(24))
                        };
                        let call_id = format!("call_{}", app.random_hex(24));
                        let mut added_item = if custom {
                            json!({
                                "id": item_id,
                                "type": "custom_tool_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": out_name,
                                "input": "",
                            })
                        } else {
                            json!({
                                "id": item_id,
                                "type": "function_call",
                                "status": "in_progress",
                                "call_id": call_id,
                                "name": out_name,
                                "arguments": "",
                            })
                        };
                        if let Some(ns) = &namespace {
                            added_item["namespace"] = json!(ns);
                        }
                        let added = json!({
                            "type": "response.output_item.added",
                            "sequence_number": next_seq(&mut seq),
                            "output_index": output_index,
                            "item": added_item,
                        });
                        if !send_event(&tx, "response.output_item.added", &added).await {
                            return;
                        }
                        active_calls.insert(
                            index,
                            ActiveCall {
                                output_index,
                                item_id,
                                call_id,
                                name: out_name,
                                raw_name: name,
                                custom,
                                namespace,
                                args: String::new(),
                                input_scan_pos: 0,
                                in_input_string: false,
                                input_closed: false,
                                escape_state: 0,
                                unicode_buf: String::new(),
                                pending_high: None,
                                input_decoded: String::new(),
                                emitted_input_len: 0,
                            },
                        );
                    }
                    StreamDelta::ToolCallArgs { index, delta } => {
                        if delta.is_empty() {
                            continue;
                        }
                        let mut sendable: Option<(&'static str, Value)> = None;
                        if let Some(call) = active_calls.get_mut(&index) {
                            call.args.push_str(&delta);
                            if call.custom {
                                let chunk = call.drain_custom_input();
                                if !chunk.is_empty() {
                                    let event = json!({
                                        "type": "response.custom_tool_call_input.delta",
                                        "sequence_number": next_seq(&mut seq),
                                        "item_id": call.item_id,
                                        "output_index": call.output_index,
                                        "delta": chunk,
                                    });
                                    sendable = Some(("response.custom_tool_call_input.delta", event));
                                }
                            } else {
                                let event = json!({
                                    "type": "response.function_call_arguments.delta",
                                    "sequence_number": next_seq(&mut seq),
                                    "item_id": call.item_id,
                                    "output_index": call.output_index,
                                    "delta": delta,
                                });
                                sendable = Some(("response.function_call_arguments.delta", event));
                            }
                        }
                        if let Some((event_name, event)) = sendable {
                            if !send_event(&tx, event_name, &event).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::ToolCallDone { index, name: _, args, incomplete: call_incomplete } => {
                        if call_incomplete {
                            saw_incomplete_call = true;
                        }
                        let Some(mut call) = active_calls.remove(&index) else { continue };
                        let final_args = if args.is_empty() { std::mem::take(&mut call.args) } else { args };
                        let item_status = if call_incomplete { "incomplete" } else { "completed" };
                        if !finish_active_call(&tx, &mut seq, call, final_args, item_status, &mut output, &mut completed_calls).await {
                            return;
                        }
                    }
                }
            }
            match end {
                Ok(None) => continue,
                Ok(Some((finish, usage))) => {
                    let incomplete = finish == Finish::Length
                        || gen.loop_aborted()
                        || saw_incomplete_call
                        || gen.had_incomplete_call();
                    let final_status = if incomplete { "incomplete" } else { "completed" };
                    if !close_open_item(&tx, &mut seq, &mut open, &mut output, &mut active_calls, &mut completed_calls, final_status).await {
                        return;
                    }
                    if ctx.store_history && !saw_incomplete_call {
                        let mut hist = ctx.history_messages.clone();
                        hist.push(assistant_history_message(&reasoning_text, &content_text, &completed_calls));
                        app.response_history
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remember(id.clone(), hist, ctx.is_glp, ctx.owner.clone());
                    }
                    let incomplete_reason = if finish == Finish::Length || gen.loop_aborted() {
                        "max_output_tokens"
                    } else if saw_incomplete_call || gen.had_incomplete_call() {
                        "incomplete_tool_call"
                    } else {
                        "content_filter"
                    };
                    let status = if incomplete { "incomplete" } else { "completed" };
                    let response = response_object(
                        &id,
                        created,
                        &model,
                        status,
                        &ctx.echo,
                        output,
                        &content_text,
                        responses_usage(&usage),
                        Value::Null,
                        if incomplete { json!({"reason": incomplete_reason}) } else { Value::Null },
                    );
                    let event = if incomplete { "response.incomplete" } else { "response.completed" };
                    let data = json!({"type": event, "sequence_number": next_seq(&mut seq), "response": response});
                    let _ = send_event(&tx, event, &data).await;
                    break;
                }
                Err(e) => {
                    let _ = close_open_item(&tx, &mut seq, &mut open, &mut output, &mut active_calls, &mut completed_calls, "incomplete").await;
                    let _ = send_error_event(&tx, &mut seq, "server_error", e.clone()).await;
                    let response = response_object(
                        &id,
                        created,
                        &model,
                        "failed",
                        &ctx.echo,
                        output,
                        &content_text,
                        Value::Null,
                        json!({"code": "server_error", "message": e}),
                        Value::Null,
                    );
                    let data = json!({"type": "response.failed", "sequence_number": next_seq(&mut seq), "response": response});
                    let _ = send_event(&tx, "response.failed", &data).await;
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::ThinkingMode;
    use crate::server::tests::{cfg, http_req, serve_app, spawn_mock, synthetic_tokenizer};
    use crate::server::App;

    #[test]
    fn request_translation_instructions_input_and_items() {
        let oai = responses_to_openai(&json!({
            "model": "gpt-5",
            "instructions": "be helpful",
            "input": "hello",
            "max_output_tokens": 64,
        }))
        .unwrap();
        assert_eq!(oai["messages"][0], json!({"role": "system", "content": "be helpful"}));
        assert_eq!(oai["messages"][1], json!({"role": "user", "content": "hello"}));
        assert_eq!(oai["max_tokens"], json!(64));

        let oai = responses_to_openai(&json!({
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev"}]},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                ]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thought"}]},
                {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{\"a\":1}"},
                {"type": "function_call", "id": "call_2", "name": "g", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "result one"},
                {"type": "function_call_output", "call_id": "call_2", "output": {"ok": true}},
            ],
        }))
        .unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        // system + user(image array) + assistant(tool_calls x2 with reasoning) + 2 tools
        assert_eq!(msgs.len(), 5, "{msgs:?}");
        assert_eq!(msgs[0], json!({"role": "system", "content": "dev"}));
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"][0], json!({"type": "text", "text": "look"}));
        assert_eq!(msgs[1]["content"][1], json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}));

        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["reasoning_content"], "thought");
        let calls = msgs[2]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], json!({"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}));
        assert_eq!(calls[1], json!({"id": "call_2", "type": "function", "function": {"name": "g", "arguments": "{}"}}));

        assert_eq!(msgs[3], json!({"role": "tool", "tool_call_id": "call_1", "content": "result one"}));
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "call_2");
        assert_eq!(serde_json::from_str::<Value>(msgs[4]["content"].as_str().unwrap()).unwrap(), json!({"ok": true}));

        // assistant message text followed by function_call merges into one assistant turn
        let oai = responses_to_openai(&json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            ],
        }))
        .unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"], "calling");
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "c1");
    }

    #[test]
    fn request_translation_tools_tool_choice_and_text_format() {
        let tools = json!([
            {"type": "function", "name": "f", "description": "do f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}, "strict": true},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
        ]);
        let oai = responses_to_openai(&json!({
            "input": "hi",
            "tools": tools,
            "tool_choice": {"type": "function", "name": "f"},
            "parallel_tool_calls": false,
            "reasoning": {"effort": "high"},
            "temperature": 0.3,
            "top_p": 0.8,
            "top_k": 7,
            "seed": 42,
            "stream": true,
        }))
        .unwrap();
        assert_eq!(oai["tools"][0], json!({"type": "function", "function": {"name": "f", "description": "do f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}, "strict": true}}));
        assert_eq!(oai["tools"][1]["function"]["name"], "g");
        assert_eq!(oai["tool_choice"], json!({"type": "function", "function": {"name": "f"}}));
        assert_eq!(oai["parallel_tool_calls"], json!(false));
        assert_eq!(oai["reasoning"], json!({"effort": "high"}));
        assert_eq!(oai["temperature"], json!(0.3));
        assert_eq!(oai["top_p"], json!(0.8));
        assert_eq!(oai["top_k"], json!(7));
        assert_eq!(oai["seed"], json!(42));
        assert_eq!(oai["stream"], json!(true));

        for choice in ["none", "auto", "required"] {
            let oai = responses_to_openai(&json!({"input": "hi", "tool_choice": choice})).unwrap();
            assert_eq!(oai["tool_choice"], choice);
        }
        // server-only built-in tool types are skipped; truly unknown ones are rejected clearly
        let tr = responses_to_openai_ex(&json!({"input": "hi", "tools": [{"type": "web_search"}]})).unwrap();
        assert!(tr.oai["tools"].as_array().unwrap().is_empty());
        let e = responses_to_openai(&json!({"input": "hi", "tools": [{"type": "magic_tool"}]})).err().unwrap();
        assert!(e.contains("unsupported tool type 'magic_tool'"), "{e}");

        let schema = json!({"type": "json_schema", "name": "answer", "schema": {"type": "object", "properties": {"x": {"type": "string"}}}, "strict": true});
        let oai = responses_to_openai(&json!({"input": "hi", "text": {"format": schema}})).unwrap();
        assert_eq!(oai["response_format"], json!({
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object", "properties": {"x": {"type": "string"}}}, "strict": true},
        }));
        let oai = responses_to_openai(&json!({"input": "hi", "text": {"format": {"type": "json_object"}}})).unwrap();
        assert_eq!(oai["response_format"], json!({"type": "json_object"}));
        let oai = responses_to_openai(&json!({"input": "hi", "text": {"format": {"type": "text"}}})).unwrap();
        assert_eq!(oai["response_format"], json!({"type": "text"}));

        // prepare accepts the translated body and still treats reasoning effort as thinking
        let p = prepare(&cfg(), &oai).unwrap();
        assert_eq!(p.mode, ThinkingMode::Chat);
        let oai = responses_to_openai(&json!({"input": "hi", "reasoning": {"effort": "high"}})).unwrap();
        let p = prepare(&cfg(), &oai).unwrap();
        assert_eq!(p.mode, ThinkingMode::Thinking);
    }

    #[tokio::test]
    async fn mock_engine_responses_nonstream_and_streaming() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        // non-streaming: reasoning + text
        let body = json!({
            "input": "hello",
            "reasoning": {"effort": "high"},
            "max_output_tokens": 128,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["object"], "response");
        assert!(v["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(v["status"], "completed");
        assert!(v["error"].is_null() && v["incomplete_details"].is_null());
        let output = v["output"].as_array().unwrap();
        assert_eq!(output[0]["type"], "reasoning");
        assert!(output[0]["summary"][0]["text"].as_str().unwrap().contains("Mock reasoning"));
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["role"], "assistant");
        assert!(output[1]["content"][0]["text"].as_str().unwrap().contains("Mock reply"));
        let text = v["output_text"].as_str().unwrap();
        assert!(text.contains("Mock reply"));
        let u = &v["usage"];
        assert!(u["input_tokens"].as_u64().unwrap() > 0 && u["output_tokens"].as_u64().unwrap() > 0);
        assert_eq!(u["total_tokens"].as_u64().unwrap(), u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap());
        assert!(u["input_tokens_details"]["cached_tokens"].is_u64());
        assert!(u["output_tokens_details"]["reasoning_tokens"].is_u64());

        // non-streaming: function_call
        let body = json!({
            "input": "MOCK_TOOL get_weather {\"city\": \"Paris\"}",
            "max_output_tokens": 512,
            "tools": [{"type": "function", "name": "get_weather", "description": "weather",
                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let output = v["output"].as_array().unwrap();
        let fc = output.iter().find(|o| o["type"] == "function_call").expect("function_call item");
        assert_eq!(fc["name"], "get_weather");
        assert!(fc["id"].as_str().unwrap().starts_with("fc_"));
        assert!(fc["call_id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(serde_json::from_str::<Value>(fc["arguments"].as_str().unwrap()).unwrap(), json!({"city": "Paris"}));

        // streaming: reasoning + output_text lifecycle
        let body = json!({
            "input": "hello",
            "reasoning": {"effort": "high"},
            "stream": true,
            "max_output_tokens": 128,
        })
        .to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        assert!(h["content-type"].starts_with("text/event-stream"));
        let events: Vec<(String, Value)> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok().map(|v| (v["type"].as_str().unwrap_or("").to_string(), v)))
            .collect();
        assert_eq!(events[0].0, "response.created");
        assert_eq!(events[1].0, "response.in_progress");
        let mut last_seq: i64 = -1;
        let mut saw_reasoning_added = false;
        let mut saw_summary_part = false;
        let mut saw_reasoning_delta = false;
        let mut saw_reasoning_done = false;
        let mut saw_message_added = false;
        let mut saw_content_part = false;
        let mut saw_text_delta = false;
        let mut saw_text_done = false;
        let mut saw_completed = false;
        let mut final_resp: Option<Value> = None;
        for (name, v) in &events {
            assert_eq!(v["type"].as_str(), Some(name.as_str()), "event name and payload type agree");
            let seq = v["sequence_number"].as_i64().expect("sequence_number");
            assert_eq!(seq, last_seq + 1, "monotonic sequence numbers in {resp}");
            last_seq = seq;
            match name.as_str() {
                "response.output_item.added" => match v["item"]["type"].as_str() {
                    Some("reasoning") => saw_reasoning_added = true,
                    Some("message") => saw_message_added = true,
                    _ => {}
                },
                "response.reasoning_summary_part.added" => saw_summary_part = true,
                "response.reasoning_summary_text.delta" => saw_reasoning_delta = true,
                "response.output_item.done" if v["item"]["type"] == "reasoning" => saw_reasoning_done = true,
                "response.content_part.added" => saw_content_part = true,
                "response.output_text.delta" => saw_text_delta = true,
                "response.output_text.done" => saw_text_done = true,
                "response.completed" => {
                    saw_completed = true;
                    final_resp = Some(v["response"].clone());
                }
                _ => {}
            }
        }
        assert!(
            saw_reasoning_added && saw_summary_part && saw_reasoning_delta && saw_reasoning_done
                && saw_message_added && saw_content_part && saw_text_delta && saw_text_done && saw_completed,
            "{resp}"
        );
        let final_resp = final_resp.expect("response.completed payload");
        assert_eq!(final_resp["status"], "completed");
        assert!(final_resp["output_text"].as_str().unwrap().contains("Mock reply"));
        assert_eq!(final_resp["output"].as_array().unwrap().len(), 2);
        assert!(final_resp["usage"]["total_tokens"].as_u64().unwrap() > 0);

        // streaming: function_call lifecycle
        let body = json!({
            "input": "MOCK_TOOL get_weather {\"city\": \"Paris\"}",
            "stream": true,
            "max_output_tokens": 512,
            "tools": [{"type": "function", "name": "get_weather", "description": "weather",
                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let events: Vec<(String, Value)> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok().map(|v| (v["type"].as_str().unwrap_or("").to_string(), v)))
            .collect();
        let fc_added = events
            .iter()
            .find(|(n, v)| n == "response.output_item.added" && v["item"]["type"] == "function_call")
            .expect("function_call output_item.added");
        assert_eq!(fc_added.1["item"]["name"], "get_weather");
        assert!(fc_added.1["item"]["call_id"].as_str().unwrap().starts_with("call_"));
        let args_deltas: Vec<&Value> = events
            .iter()
            .filter(|(n, _)| n == "response.function_call_arguments.delta")
            .map(|(_, v)| v)
            .collect();
        assert!(!args_deltas.is_empty(), "function_call_arguments.delta");
        let streamed_args: String = args_deltas.iter().map(|v| v["delta"].as_str().unwrap()).collect();
        assert_eq!(serde_json::from_str::<Value>(&streamed_args).unwrap(), json!({"city": "Paris"}));
        assert!(events.iter().any(|(n, _)| n == "response.function_call_arguments.done"));
        assert!(events.iter().any(|(n, v)| n == "response.output_item.done" && v["item"]["type"] == "function_call"));
        let completed = events.iter().find(|(n, _)| n == "response.completed").expect("response.completed");
        let output = completed.1["response"]["output"].as_array().unwrap();
        assert!(output.iter().any(|o| o["type"] == "function_call" && o["name"] == "get_weather"));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn request_translation_custom_tools_and_outputs() {
        let req = json!({
            "input": [
                {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": [
                    {"type": "input_text", "text": "ok"},
                    {"type": "input_image", "image_url": "https://example.com/a.png"},
                ]},
                {"type": "function_call", "call_id": "call_2", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_2", "output": [
                    {"type": "input_text", "text": "see"},
                    {"type": "input_image", "image_url": {"url": "https://example.com/b.png"}},
                ]},
            ],
            "tools": [
                {"type": "custom", "name": "apply_patch", "description": "apply a patch",
                 "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}},
                {"type": "tool_search", "execution": "server"},
                {"type": "tool_search", "execution": "client", "description": "find tools"},
            ],
            "tool_choice": {"type": "custom", "name": "apply_patch"},
        });
        let tr = responses_to_openai_ex(&req).unwrap();
        assert!(tr.custom_tools.contains("apply_patch"));
        let tools = tr.oai["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2, "{tools:?}");
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "apply_patch");
        assert_eq!(tools[0]["function"]["parameters"]["properties"]["input"]["type"], "string");
        assert!(tools[0]["function"]["description"].as_str().unwrap().contains("start: /.+/"));
        assert_eq!(tools[1]["function"]["name"], "tool_search");
        assert_eq!(tr.oai["tool_choice"], json!({"type": "function", "function": {"name": "apply_patch"}}));

        let msgs = tr.oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4, "{msgs:?}");
        assert_eq!(msgs[0]["role"], "assistant");
        let call = &msgs[0]["tool_calls"][0];
        assert_eq!(call["id"], "call_1");
        assert_eq!(call["function"]["name"], "apply_patch");
        assert_eq!(
            serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
            json!({"input": "*** Begin Patch"})
        );
        assert_eq!(msgs[1]["role"], "tool");
        assert_eq!(msgs[1]["tool_call_id"], "call_1");
        assert_eq!(msgs[1]["content"][0], json!({"type": "text", "text": "ok"}));
        assert_eq!(msgs[1]["content"][1], json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}));
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_2");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["content"][0], json!({"type": "text", "text": "see"}));
        assert_eq!(msgs[3]["content"][1], json!({"type": "image_url", "image_url": {"url": "https://example.com/b.png"}}));
        assert!(!msgs[3]["content"].is_string(), "array tool output must not be stringified JSON");
    }

    #[test]
    fn request_translation_tool_choice_allowed_and_errors() {
        let tr = responses_to_openai_ex(&json!({
            "input": "hi",
            "tools": [
                {"type": "function", "name": "f", "parameters": {"type": "object"}},
                {"type": "function", "name": "g", "parameters": {"type": "object"}},
            ],
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "g"}]},
        }))
        .unwrap();
        assert_eq!(tr.oai["tool_choice"], "required");
        let tools = tr.oai["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "{tools:?}");
        assert_eq!(tools[0]["function"]["name"], "g");

        for bad in [json!(0), json!(-3), json!(1.5), json!("5"), json!(true)] {
            let e = responses_to_openai(&json!({"input": "hi", "max_output_tokens": bad})).err().unwrap();
            assert_eq!(e, "max_output_tokens must be a positive integer");
        }
        let e = responses_to_openai(&json!({"instructions": "sys", "input": []})).err().unwrap();
        assert!(e.contains("input"), "{e}");
        let e = responses_to_openai(&json!({"input": "hi", "previous_response_id": "resp_does_not_exist_xyz"})).err().unwrap();
        assert!(e.contains("previous_response_id 'resp_does_not_exist_xyz' not found"), "{e}");
        // Server-only tool_search and built-in tools are skipped cleanly; unknown types are rejected.
        let tr = responses_to_openai_ex(&json!({"input": "hi", "tools": [{"type": "tool_search"}]})).unwrap();
        assert!(tr.oai["tools"].as_array().unwrap().is_empty());
        for ty in [
            "web_search", "web_search_preview", "web_search_preview_2025_03_11", "local_shell",
            "code_interpreter", "file_search", "computer_use_preview", "image_generation", "mcp",
        ] {
            let tr = responses_to_openai_ex(&json!({"input": "hi", "tools": [{"type": ty}]}))
                .unwrap_or_else(|e| panic!("built-in {ty} must be skipped: {e}"));
            assert!(tr.oai["tools"].as_array().unwrap().is_empty(), "{ty}");
        }
        let e = responses_to_openai(&json!({"input": "hi", "tools": [{"type": "mystery_builtin"}]})).err().unwrap();
        assert!(e.contains("unsupported tool type 'mystery_builtin'"), "{e}");
    }

    #[test]
    fn request_translation_refusal_reasoning_and_assistant_merge() {
        let oai = responses_to_openai(&json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "cannot"}]},
                {"type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "sum"}],
                 "content": [{"type": "reasoning_text", "text": "real content"}]},
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "message", "role": "assistant", "content": "after call"},
            ],
        }))
        .unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2, "{msgs:?}");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["reasoning_content"], "real content");
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "c1");
        assert_eq!(msgs[1]["content"], "cannot\nafter call");

        let oai = responses_to_openai(&json!({"input": "hi", "reasoning": {"summary": "auto"}})).unwrap();
        assert_eq!(oai["thinking"], json!({"type": "enabled"}));
        let p = prepare(&cfg(), &oai).unwrap();
        assert_eq!(p.mode, ThinkingMode::Thinking);
        let oai = responses_to_openai(&json!({"input": "hi", "reasoning": {"summary": "auto", "effort": "none"}})).unwrap();
        assert!(oai.get("thinking").is_none());
    }

    #[test]
    fn request_translation_namespace_preservation() {
        let tr = responses_to_openai_ex(&json!({
            "input": "hi",
            "tools": [
                {"type": "function", "name": "mcp::tool", "description": "d", "parameters": {"type": "object"}},
                {"type": "function", "name": "search", "namespace": "web", "parameters": {"type": "object"}},
            ],
        }))
        .unwrap();
        assert_eq!(tr.oai["tools"][0]["function"]["name"], "mcp::tool");
        assert_eq!(tr.oai["tools"][1]["namespace"], "web");
        assert!(tr.plain_namespaced.contains("mcp::tool"));
        assert!(tr.explicit_namespaced.contains("web::search"));
        assert_eq!(
            output_tool_name(Encoding::V41_1017, "mcp::tool", &tr.plain_namespaced, &tr.explicit_namespaced),
            "mcp::tool"
        );
        assert_eq!(
            output_tool_name(Encoding::V41_1017, "web::search", &tr.plain_namespaced, &tr.explicit_namespaced),
            "search"
        );
    }

    #[test]
    fn previous_response_history_is_prepended_and_bounded() {
        let hist = vec![json!({"role": "user", "content": "old"}), json!({"role": "assistant", "content": "reply"})];
        let tr = responses_to_openai_with_history(
            &json!({"input": "new", "previous_response_id": "resp_unit_history_1"}),
            Some(&hist),
        )
        .unwrap();
        assert_eq!(
            tr.oai["messages"],
            json!([
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "new"},
            ])
        );
        let expected_history: Vec<Value> = hist
            .iter()
            .cloned()
            .chain([json!({"role": "user", "content": "new"})])
            .collect();
        assert_eq!(tr.history_base, expected_history);
        let tr = responses_to_openai_with_history(
            &json!({
                "instructions": "fresh",
                "input": "new",
                "previous_response_id": "resp_unit_history_1",
            }),
            Some(&hist),
        )
        .unwrap();
        assert_eq!(tr.oai["messages"][0], json!({"role": "system", "content": "fresh"}));
        assert_eq!(tr.oai["messages"].as_array().unwrap().len(), 4);
        assert_eq!(tr.history_base.len(), 3, "instructions must not enter stored history");

        let tr = responses_to_openai_with_history(
            &json!({"previous_response_id": "resp_unit_history_1"}),
            Some(&hist),
        )
        .unwrap();
        assert_eq!(tr.oai["messages"], json!(hist));
        let tr = responses_to_openai_with_history(
            &json!({"input": [], "previous_response_id": "resp_unit_history_1"}),
            Some(&hist),
        )
        .unwrap();
        assert_eq!(tr.oai["messages"], json!(hist));

        let e = responses_to_openai(&json!({"input": "new", "previous_response_id": "missing"}))
            .err()
            .unwrap();
        assert!(e.contains("previous_response_id 'missing' not found"), "{e}");

        let mut store = crate::server::ResponseHistory::default();
        let cap = crate::server::ResponseHistory::MAX_ENTRIES;
        for i in 0..(cap + 3) {
            store.remember(format!("resp_unit_cap_{i}"), vec![json!({"role": "user", "content": "x"})], false, "o".into());
        }
        assert!(store.recall("resp_unit_cap_0", false, "o").is_none());
        assert!(store.recall(&format!("resp_unit_cap_{}", cap + 2), false, "o").is_some());
    }

    async fn spawn_script_engine(
        tok: Arc<crate::tokenizer::Tokenizer>,
        max_context: u32,
        tokens: Vec<u32>,
        reason: crate::protocol::DoneReason,
        error: &'static str,
    ) -> (std::path::PathBuf, tokio::task::JoinHandle<()>) {
        use crate::protocol::{read_frame, Done, Frame, HelloEngine, Tokens, VERSION};
        use std::sync::atomic::{AtomicU64, Ordering};
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dsfront-resp-script-{}-{}-{seq}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else { break };
                let tok = tok.clone();
                let tokens = tokens.clone();
                tokio::spawn(async move {
                    let hello = HelloEngine {
                        version: VERSION,
                        max_context,
                        vocab_size: tok.vocab_size() as u32,
                        eos_id: 1,
                        max_sessions: 64,
                        name: "script".into(),
                    };
                    if stream.write_all(&Frame::HelloEngine(hello).encode()).await.is_err() {
                        return;
                    }
                    loop {
                        let (ty, p) = match read_frame(&mut stream).await {
                            Ok(Some(f)) => f,
                            _ => break,
                        };
                        let frame = match Frame::decode(ty, &p, |_| 0) {
                            Ok(f) => f,
                            Err(_) => break,
                        };
                        if let Frame::Submit(s) = frame {
                            if !tokens.is_empty() {
                                let t = Tokens { req_id: s.req_id, ids: tokens.clone(), logprobs: None, top: None };
                                if stream.write_all(&Frame::Tokens(t).encode()).await.is_err() {
                                    break;
                                }
                            }
                            let done = Done {
                                req_id: s.req_id,
                                reason,
                                prompt_tokens: s.prompt.len() as u32,
                                cached_tokens: 0,
                                completion_tokens: tokens.len() as u32,
                                queue_us: 0,
                                prefill_us: 0,
                                decode_us: 0,
                                prefilled_tokens: 0,
                                error: error.to_string(),
                            };
                            if stream.write_all(&Frame::Done(done).encode()).await.is_err() {
                                break;
                            }
                        }
                    }
                });
            }
        });
        for _ in 0..200 {
            if path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        (path, handle)
    }

    #[tokio::test]
    async fn mock_engine_custom_tool_round_trip_and_streaming() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let tools = json!([{
            "type": "custom",
            "name": "apply_patch",
            "description": "edit files",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.*/"},
        }]);

        let body = json!({
            "input": "MOCK_TOOL apply_patch {\"input\":\"PATCH_BODY\"}",
            "tools": tools,
            "max_output_tokens": 256,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let output = v["output"].as_array().unwrap();
        let item = output.iter().find(|o| o["type"] == "custom_tool_call").expect("custom_tool_call item");
        assert_eq!(item["name"], "apply_patch");
        assert_eq!(item["input"], "PATCH_BODY");
        assert_eq!(item["status"], "completed");
        assert!(item["id"].as_str().unwrap().starts_with("ctc_"));
        assert!(item["call_id"].as_str().unwrap().starts_with("call_"));

        let body = json!({
            "input": "MOCK_TOOL apply_patch {\"input\":\"PATCH_BODY\"}",
            "tools": tools,
            "stream": true,
            "max_output_tokens": 256,
        })
        .to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        assert!(h["content-type"].starts_with("text/event-stream"));
        let events: Vec<(String, Value)> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok().map(|v| (v["type"].as_str().unwrap_or("").to_string(), v)))
            .collect();
        let added = events
            .iter()
            .find(|(n, v)| n == "response.output_item.added" && v["item"]["type"] == "custom_tool_call")
            .expect("custom_tool_call added");
        assert_eq!(added.1["item"]["input"], "");
        assert_eq!(added.1["item"]["name"], "apply_patch");
        let deltas: Vec<&Value> = events
            .iter()
            .filter(|(n, _)| n == "response.custom_tool_call_input.delta")
            .map(|(_, v)| v)
            .collect();
        assert!(!deltas.is_empty(), "custom_tool_call_input.delta");
        let streamed: String = deltas.iter().map(|v| v["delta"].as_str().unwrap()).collect();
        assert_eq!(streamed, "PATCH_BODY");
        let done = events
            .iter()
            .find(|(n, _)| n == "response.custom_tool_call_input.done")
            .expect("custom_tool_call_input.done");
        assert_eq!(done.1["input"], "PATCH_BODY");
        assert!(events.iter().any(|(n, v)| n == "response.output_item.done"
            && v["item"]["type"] == "custom_tool_call"
            && v["item"]["input"] == "PATCH_BODY"));
        assert!(!events.iter().any(|(n, _)| n.starts_with("response.function_call_arguments")));
        let completed = events.iter().find(|(n, _)| n == "response.completed").expect("response.completed");
        assert!(completed.1["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["type"] == "custom_tool_call" && o["input"] == "PATCH_BODY"));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn mock_engine_echo_fields_incomplete_and_previous_response_id() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        let req_tools = json!([{"type": "function", "name": "f", "parameters": {"type": "object"}}]);
        let body = json!({
            "input": "hello",
            "instructions": "be brief",
            "tools": req_tools,
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "max_output_tokens": 200,
            "temperature": 0.2,
            "top_p": 0.8,
            "text": {"format": {"type": "text"}},
            "metadata": {"trace": "1"},
            "store": true,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["instructions"], "be brief");
        assert_eq!(v["tools"], req_tools);
        assert_eq!(v["tool_choice"], "auto");
        assert_eq!(v["parallel_tool_calls"], false);
        assert_eq!(v["max_output_tokens"], 200);
        assert_eq!(v["temperature"], 0.2);
        assert_eq!(v["top_p"], 0.8);
        assert_eq!(v["truncation"], "disabled");
        assert_eq!(v["store"], true);
        assert!(v["previous_response_id"].is_null());
        assert_eq!(v["metadata"], json!({"trace": "1"}));
        assert_eq!(v["text"], json!({"format": {"type": "text"}}));
        let id = v["id"].as_str().unwrap().to_string();

        let body = json!({"input": "again", "previous_response_id": id, "max_output_tokens": 200}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v2: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v2["previous_response_id"], id);
        assert_eq!(v2["status"], "completed");

        let body = json!({"input": "again", "previous_response_id": "resp_missing_123"}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        let v3: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v3["error"]["type"], "invalid_request_error");
        assert!(v3["error"]["message"].as_str().unwrap().contains("previous_response_id 'resp_missing_123' not found"));

        // Reasoning-only truncation: incomplete status on the final item, no empty message item.
        let body = json!({
            "input": "hello",
            "reasoning": {"effort": "high"},
            "max_output_tokens": 2,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v4: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v4["status"], "incomplete");
        assert_eq!(v4["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(v4["reasoning"], json!({"effort": "high"}));
        let out = v4["output"].as_array().unwrap();
        assert!(out.iter().any(|o| o["type"] == "reasoning"), "{out:?}");
        assert!(!out.iter().any(|o| o["type"] == "message"), "no empty message after reasoning-only: {out:?}");
        assert_eq!(out.last().unwrap()["status"], "incomplete");
        let reasoning_item = out.iter().find(|o| o["type"] == "reasoning").unwrap();
        let reasoning_text = reasoning_item["content"][0]["text"].as_str().unwrap();
        assert!(!reasoning_text.is_empty(), "{reasoning_item:?}");
        assert_eq!(reasoning_text, reasoning_item["summary"][0]["text"].as_str().unwrap());

        // Streaming truncation reports incomplete on the final output item too.
        let body = json!({"input": "hello", "stream": true, "max_output_tokens": 2}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let events: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let incomplete = events.iter().find(|v| v["type"] == "response.incomplete").expect("response.incomplete");
        assert_eq!(incomplete["response"]["status"], "incomplete");
        let out = incomplete["response"]["output"].as_array().unwrap();
        assert_eq!(out.last().unwrap()["status"], "incomplete");
        let skeleton = events.iter().find(|v| v["type"] == "response.created").unwrap();
        assert_eq!(skeleton["response"]["truncation"], "disabled");
        assert!(skeleton["response"].as_object().unwrap().contains_key("previous_response_id"));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_error_event_schema_and_response_failed() {
        let tok = synthetic_tokenizer();
        let ids = tok.encode("partial");
        let (sock, handle) = spawn_script_engine(
            tok.clone(),
            8192,
            ids,
            crate::protocol::DoneReason::Error,
            "boom",
        )
        .await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "script engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({"input": "hello", "stream": true, "max_output_tokens": 16}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        assert!(h["content-type"].starts_with("text/event-stream"));
        let events: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        assert!(!events.is_empty(), "{resp}");
        let err = events.iter().find(|v| v["type"] == "error").expect("error event");
        assert_eq!(err["code"], "server_error");
        assert_eq!(err["message"], "boom");
        assert!(err["param"].is_null());
        assert!(err.get("error").is_none(), "ResponseErrorEvent fields are top-level: {err}");
        let failed = events.iter().find(|v| v["type"] == "response.failed").expect("response.failed event");
        assert_eq!(failed["response"]["status"], "failed");
        assert_eq!(failed["response"]["error"]["code"], "server_error");
        assert_eq!(failed["response"]["error"]["message"], "boom");
        assert!(events.iter().any(|v| v["type"] == "response.output_text.delta"));
        let mut last_seq: i64 = -1;
        for v in &events {
            let seq = v["sequence_number"].as_i64().expect("sequence_number");
            assert_eq!(seq, last_seq + 1, "monotonic sequence numbers in {resp}");
            last_seq = seq;
        }
        handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn pre_sse_context_overflow_returns_http_400() {
        let tok = synthetic_tokenizer();
        let (sock, handle) = spawn_script_engine(
            tok.clone(),
            64,
            Vec::new(),
            crate::protocol::DoneReason::Stop,
            "",
        )
        .await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "script engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({"input": "x".repeat(200), "stream": true, "max_output_tokens": 8}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        assert!(h.get("content-type").is_some_and(|v| v.contains("application/json")), "{h:?}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn mock_engine_preserves_namespace_tool_name_1017() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let mut c = cfg();
        c.encoding = Encoding::V41_1017;
        let app = App::new(c, tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "input": "MOCK_TOOL mcp::tool {\"x\": 1}",
            "max_output_tokens": 256,
            "tools": [{"type": "function", "name": "mcp::tool", "description": "m", "parameters": {"type": "object"}}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let out = v["output"].as_array().unwrap();
        let fc = out.iter().find(|o| o["type"] == "function_call").expect("function_call item");
        assert_eq!(fc["name"], "mcp::tool", "full namespace::name must be preserved when no namespace field was registered");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }
    #[test]
    fn previous_response_history_preserves_reasoning_and_uses_large_cap() {
        let msg = assistant_history_message(
            "let me think",
            "calling tool",
            &[("call_1".into(), "f".into(), "{}".into())],
        );
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["content"], "calling tool");
        assert_eq!(msg["reasoning_content"], "let me think");
        assert_eq!(msg["tool_calls"][0]["id"], "call_1");
        // empty reasoning is omitted rather than emitted as an empty string
        let msg2 = assistant_history_message("", "hi", &[]);
        assert!(msg2.get("reasoning_content").is_none());

        let hist = vec![
            json!({"role": "user", "content": "q"}),
            assistant_history_message("thought", "answer", &[]),
        ];
        let tr = responses_to_openai_with_history(
            &json!({
                "input": "next",
                "previous_response_id": "resp_unit_reasoning_history",
            }),
            Some(&hist),
        )
        .unwrap();
        let msgs = tr.oai["messages"].as_array().unwrap();
        assert_eq!(msgs[1]["reasoning_content"], "thought");
        assert_eq!(msgs[1]["content"], "answer");
    }


    #[tokio::test]
    async fn stream_truncated_mid_tool_call_emits_incomplete_done_item() {
        let tok = synthetic_tokenizer();
        let complete = format!(
            "Calling the tool.{}",
            crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": "hello"}))])
        );
        let cut = complete.find("hello").expect("argument value") + 2;
        let ids = tok.encode(&complete[..cut]);
        let (sock, handle) = spawn_script_engine(
            tok.clone(),
            8192,
            ids,
            crate::protocol::DoneReason::Length,
            "",
        )
        .await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "input": "call f",
            "tools": [{"type": "function", "name": "f", "description": "f", "parameters": {"type": "object"}}],
            "stream": true,
            "max_output_tokens": 1000,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let events: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let args_done = events
            .iter()
            .find(|v| v["type"] == "response.function_call_arguments.done")
            .expect("function_call_arguments.done emitted for truncated open call");
        let args_str = args_done["arguments"].as_str().unwrap();
        let args: Value = serde_json::from_str(args_str).unwrap_or_else(|e| panic!("closed valid args {args_str:?}: {e}"));
        assert!(args.get("x").is_some(), "{args}");
        let item_done = events
            .iter()
            .find(|v| v["type"] == "response.output_item.done" && v["item"]["type"] == "function_call")
            .expect("function_call output_item.done");
        assert_eq!(item_done["item"]["name"], "f");
        assert_eq!(item_done["item"]["status"], "incomplete");
        let incomplete = events.iter().find(|v| v["type"] == "response.incomplete").expect("response.incomplete");
        let out = incomplete["response"]["output"].as_array().unwrap();
        let fc = out.iter().find(|o| o["type"] == "function_call").expect("function_call recorded in response.output");
        assert_eq!(fc["name"], "f");
        assert_eq!(fc["status"], "incomplete");
        assert!(serde_json::from_str::<Value>(fc["arguments"].as_str().unwrap()).is_ok());
        handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_multi_call_truncation_keeps_completed_call0_status() {
        let tok = synthetic_tokenizer();
        let two_calls = crate::encoding::render_tool_calls(&[
            (json!("f"), json!({"a": "one"})),
            (json!("g"), json!({"b": "hello_world"})),
        ]);
        // Case A: Call #0 completed, Call #1 truncated mid-argument
        let cut_mid = two_calls.find("hello_world").expect("call1 arg") + 3;
        // Case B: Call #0 completed, Call #1 truncated inside its invoke name before ToolCallStart
        let second_invoke = two_calls.rfind("invoke name=\"g\"").expect("call1 invoke") + "invoke name=\"".len();
        let cases = [
            (&two_calls[..cut_mid], 2usize),
            (&two_calls[..second_invoke], 1usize),
        ];
        for (idx, &(prefix, expected_fc_count)) in cases.iter().enumerate() {
            let ids = tok.encode(prefix);
            let (sock, handle) = spawn_script_engine(
                tok.clone(),
                8192,
                ids,
                crate::protocol::DoneReason::Length,
                "",
            )
            .await;
            let engine = crate::engine::EngineClient::start(sock.clone());
            assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
            let app = App::new(cfg(), tok.clone(), engine);
            let srv = serve_app(app).await;
            let body = json!({
                "input": "call f and g",
                "tools": [
                    {"type": "function", "name": "f", "parameters": {"type": "object"}},
                    {"type": "function", "name": "g", "parameters": {"type": "object"}},
                ],
                "stream": true,
                "max_output_tokens": 1000,
            })
            .to_string();
            let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
            assert_eq!(st, 200, "case {idx}: {resp}");
            let events: Vec<Value> = resp
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .collect();
            let done_items: Vec<&Value> = events
                .iter()
                .filter(|v| v["type"] == "response.output_item.done" && v["item"]["type"] == "function_call")
                .collect();
            assert_eq!(done_items.len(), expected_fc_count, "case {idx}: {done_items:?}");
            assert_eq!(done_items[0]["item"]["name"], "f");
            assert_eq!(done_items[0]["item"]["status"], "completed", "case {idx}: call #0 must remain completed");
            if expected_fc_count == 2 {
                assert_eq!(done_items[1]["item"]["name"], "g");
                assert_eq!(done_items[1]["item"]["status"], "incomplete", "case {idx}: truncated call #1 must be incomplete");
            }
            let inc = events.iter().find(|v| v["type"] == "response.incomplete").expect("response.incomplete");
            let out = inc["response"]["output"].as_array().unwrap();
            let fcs: Vec<&Value> = out.iter().filter(|o| o["type"] == "function_call").collect();
            assert_eq!(fcs.len(), expected_fc_count, "case {idx}: {out:?}");
            assert_eq!(fcs[0]["status"], "completed", "case {idx}: response.incomplete must not mutate completed call #0");
            if expected_fc_count == 2 {
                assert_eq!(fcs[1]["status"], "incomplete");
            }
            handle.abort();
            let _ = std::fs::remove_file(&sock);
        }
    }

    #[test]
    fn custom_input_empty_object_and_history_namespace() {
        assert_eq!(custom_input_from_args("{}"), "");
        assert_eq!(custom_input_from_args(r#"{"input":"patch"}"#), "patch");
        let msg = assistant_history_message("", "", &[("c1".into(), "web::search".into(), r#"{"q":"x"}"#.into())]);
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "web::search");
    }


    #[test]
    fn prepare_accepts_function_call_output_input_image_with_vision() {
        let mut c = cfg();
        c.vision_addr = Some("127.0.0.1:18950".into());
        let tr = responses_to_openai_ex(&json!({
            "input": [
                {"role": "user", "content": "look"},
                {"type": "function_call", "call_id": "call_1", "name": "snapshot", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": [
                    {"type": "input_text", "text": "here"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ]},
            ],
            "tools": [{"type": "function", "name": "snapshot", "parameters": {"type": "object"}}],
        }))
        .unwrap();
        let p = prepare(&c, &tr.oai).expect("prepare must accept tool outputs carrying input_image when vision is configured");
        assert!(!p.images.is_empty());
    }

    #[test]
    fn translation_builtins_namespace_input_file_dropped_fields_and_reasoning() {
        let tr = responses_to_openai_ex(&json!({
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "part one"},
                    {"type": "input_text", "text": "part two"},
                    {"type": "input_file", "file_data": "data:text/plain;base64,aGVsbG8gZmlsZQo=", "filename": "notes.txt"},
                ]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "orphan thought"}]},
            ],
            "tools": [
                {"type": "web_search_2025_08_26"},
                {"type": "shell"},
                {"type": "apply_patch"},
                {"type": "namespace", "name": "codex", "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "patch"},
                    {"type": "function", "name": "run", "parameters": {"type": "object"}},
                ]},
            ],
            "text": {"format": {
                "type": "json_schema",
                "name": "answer",
                "description": "answer description",
                "schema": {"type": "object"},
                "strict": true,
            }},
        }))
        .unwrap();
        let msgs = tr.oai["messages"].as_array().unwrap();
        assert_eq!(
            msgs[0]["content"],
            "part one\n\npart two\n\nFile: notes.txt\nhello file\n"
        );
        assert_eq!(msgs[1], json!({"role": "assistant", "content": "", "reasoning_content": "orphan thought"}));

        let tools = tr.oai["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2, "{tools:?}");
        assert_eq!(tools[0]["namespace"], "codex");
        assert_eq!(tools[0]["function"]["name"], "apply_patch");
        assert_eq!(tools[1]["namespace"], "codex");
        assert_eq!(tools[1]["function"]["name"], "run");
        assert!(tr.custom_tools.contains("codex::apply_patch"));
        assert!(tr.explicit_namespaced.contains("codex::apply_patch"));
        assert!(tr.explicit_namespaced.contains("codex::run"));
        assert_eq!(
            tr.oai["response_format"]["json_schema"]["description"],
            "answer description"
        );

        for bad in [
            json!({"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}),
            json!({"type": "input_file", "file_id": "file_123"}),
        ] {
            let e = responses_to_openai(&json!({"input": [{"role": "user", "content": [bad]}]}))
                .err()
                .unwrap();
            assert!(e.contains("input_file"), "{e}");
        }

        let oai = responses_to_openai(&json!({
            "input": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "before"}]},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "one"},
                    {"type": "input_text", "text": "two"},
                ]},
            ],
        }))
        .unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2, "{msgs:?}");
        assert_eq!(msgs[0], json!({"role": "assistant", "content": "", "reasoning_content": "before"}));
        assert_eq!(msgs[1], json!({"role": "user", "content": "one\n\ntwo"}));

        let oai = responses_to_openai(&json!({
            "input": "hi",
            "text": {"format": {"type": "json_object"}},
            "reasoning": {"summary": "auto"},
        }))
        .unwrap();
        assert_eq!(oai["response_format"], json!({"type": "json_object"}));

        let apply_patch_json = responses_to_openai(&json!({
            "input": [{"role": "user", "content": [
                {"type": "input_file", "file_data": "data:application/json;base64,eyJvayI6dHJ1ZX0="}
            ]}],
        }))
        .unwrap();
        assert_eq!(apply_patch_json["messages"][0]["content"], "{\"ok\":true}");
    }

    #[test]
    fn allowed_tools_validates_mode_and_matches_namespace_pair() {
        let tr = responses_to_openai_ex(&json!({
            "input": "hi",
            "tools": [
                {"type": "function", "name": "run", "namespace": "a", "parameters": {"type": "object"}},
                {"type": "function", "name": "run", "namespace": "b", "parameters": {"type": "object"}},
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "run", "namespace": "b"}],
            },
        }))
        .unwrap();
        let tools = tr.oai["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1, "{tools:?}");
        assert_eq!(tools[0]["namespace"], "b");
        assert_eq!(tr.oai["tool_choice"], "auto");

        let tr = responses_to_openai_ex(&json!({
            "input": "hi",
            "tools": [
                {"type": "function", "name": "run", "namespace": "a", "parameters": {"type": "object"}},
                {"type": "function", "name": "run", "namespace": "b", "parameters": {"type": "object"}},
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "run"}],
            },
        }))
        .unwrap();
        assert!(tr.oai["tools"].as_array().unwrap().is_empty());

        let e = responses_to_openai(&json!({
            "input": "hi",
            "tool_choice": {"type": "allowed_tools", "mode": "none", "tools": []},
        }))
        .err()
        .unwrap();
        assert!(e.contains("allowed_tools mode"), "{e}");
    }

    #[test]
    fn custom_tool_namespace_collision_and_stateless_roundtrip() {
        let tr = responses_to_openai_ex(&json!({
            "input": [
                {"type": "function_call", "call_id": "c1", "name": "b::run", "arguments": "{}"},
                {"type": "custom_tool_call", "call_id": "c2", "name": "a::run", "input": "x"},
                {"type": "function_call", "call_id": "c3", "name": "run", "arguments": "{}"},
                {"type": "custom_tool_call", "call_id": "c4", "name": "apply_patch", "input": "PATCH"},
                {"type": "function_call", "call_id": "c5", "name": "plain", "arguments": "{}"},
                {"type": "function_call", "call_id": "c6", "name": "x", "namespace": "explicit", "arguments": "{}"},
            ],
            "tools": [
                {"type": "custom", "name": "run", "namespace": "a"},
                {"type": "function", "name": "run", "namespace": "b", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch", "namespace": "codex"},
            ],
        }))
        .unwrap();
        assert!(tr.custom_tools.contains("a::run"));
        assert!(tr.custom_tools.contains("codex::apply_patch"));
        assert!(!tr.custom_tools.contains("run"));
        assert!(is_custom_tool("a::run", &tr.custom_tools));
        assert!(!is_custom_tool("b::run", &tr.custom_tools));

        let msgs = tr.oai["messages"].as_array().unwrap();
        let calls = msgs[0]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 6, "{msgs:?}");
        assert_eq!(calls[0]["function"]["name"], "b::run");
        assert_eq!(calls[0]["namespace"], "b");
        let custom_args: Value =
            serde_json::from_str(calls[1]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(custom_args, json!({"input": "x"}));
        assert_eq!(calls[1]["namespace"], "a");
        assert!(calls[2].get("namespace").is_none(), "ambiguous bare name must not guess a namespace");
        let apply_args: Value =
            serde_json::from_str(calls[3]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(apply_args, json!({"input": "PATCH"}));
        assert_eq!(calls[3]["namespace"], "codex");
        assert_eq!(calls[3]["function"]["name"], "apply_patch");
        assert!(calls[4].get("namespace").is_none());
        assert_eq!(calls[5]["namespace"], "explicit");
    }

    #[tokio::test]
    async fn app_response_history_isolates_glp_owner_and_instructions() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.glp_model_name = Some("m-glp".into());
        let app = App::new(c, tok, engine);
        let srv = serve_app(app.clone()).await;
        let auth_a = [("Content-Type", "application/json"), ("Authorization", "Bearer owner-a")];
        let auth_b = [("Content-Type", "application/json"), ("Authorization", "Bearer owner-b")];

        let body1 = json!({
            "model": "m",
            "instructions": "sys one",
            "store": true,
            "input": [
                {"type": "message", "role": "developer", "content": "dev rule"},
                {"role": "user", "content": "first"},
            ],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body1)).await;
        assert_eq!(st, 200, "{resp}");
        let v1: Value = serde_json::from_str(&resp).unwrap();
        let id1 = v1["id"].as_str().unwrap().to_string();

        let mut h_a = HeaderMap::new();
        h_a.insert("authorization", "Bearer owner-a".parse().unwrap());
        let mut h_b = HeaderMap::new();
        h_b.insert("authorization", "Bearer owner-b".parse().unwrap());
        let owner_a = owner_key(&h_a);
        let hist = app
            .response_history
            .lock()
            .unwrap()
            .recall(&id1, false, &owner_a)
            .expect("turn 1 history stored for owner a");
        assert_eq!(hist.len(), 3, "{hist:?}");
        assert_eq!(hist[0], json!({"role": "system", "content": "dev rule"}));
        assert_eq!(hist[1], json!({"role": "user", "content": "first"}));
        assert!(
            !hist.iter().any(|m| m.get("content").and_then(Value::as_str) == Some("sys one")),
            "instructions must not be baked into stored history: {hist:?}"
        );

        let body2 = json!({
            "model": "m",
            "previous_response_id": id1,
            "instructions": "sys two",
            "input": "second",
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_b, Some(&body2)).await;
        assert_eq!(st, 400, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert!(v["error"]["message"].as_str().unwrap().contains("not found"));

        let body_glp = json!({
            "model": "m-glp",
            "previous_response_id": id1,
            "input": "second",
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body_glp)).await;
        assert_eq!(st, 400, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert!(v["error"]["message"].as_str().unwrap().contains("not found"));

        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body2)).await;
        assert_eq!(st, 200, "{resp}");

        let tr = responses_to_openai_with_history(
            &serde_json::from_str::<Value>(&body2).unwrap(),
            Some(&hist),
        )
        .unwrap();
        let msgs = tr.oai["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role": "system", "content": "sys two"}));
        assert_eq!(msgs[1], json!({"role": "system", "content": "dev rule"}));
        assert_eq!(msgs[2], json!({"role": "user", "content": "first"}));
        assert_eq!(msgs[4], json!({"role": "user", "content": "second"}));
        assert!(
            !msgs.iter().any(|m| m.get("content").and_then(Value::as_str) == Some("sys one")),
            "turn 2 must not leak turn 1 instructions: {msgs:?}"
        );

        for body_ok in [
            json!({"model": "m", "previous_response_id": id1}),
            json!({"model": "m", "previous_response_id": id1, "input": []}),
        ] {
            let body = body_ok.to_string();
            let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body)).await;
            assert_eq!(st, 200, "{resp}");
        }

        let body_nostore = json!({"model": "m", "store": false, "input": "ephemeral"}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body_nostore)).await;
        assert_eq!(st, 200, "{resp}");
        let v_ns: Value = serde_json::from_str(&resp).unwrap();
        let id_ns = v_ns["id"].as_str().unwrap().to_string();
        assert!(app.response_history.lock().unwrap().recall(&id_ns, false, &owner_a).is_none());
        let body_follow = json!({"model": "m", "previous_response_id": id_ns, "input": "again"}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &auth_a, Some(&body_follow)).await;
        assert_eq!(st, 400, "{resp}");

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn mock_engine_namespace_tools_outputs_and_invalid_allowed_mode() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.encoding = Encoding::V41_1017;
        let app = App::new(c, tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let tools = json!([
            {"type": "custom", "name": "run", "namespace": "a", "description": "run a"},
            {"type": "function", "name": "run", "namespace": "b", "parameters": {"type": "object"}},
            {"type": "custom", "name": "apply_patch", "namespace": "codex", "description": "patch"},
            {"type": "web_search_2025_08_26"},
        ]);

        let body = json!({
            "input": "MOCK_TOOL codex::apply_patch {\"input\":\"hello\"}",
            "tools": tools,
            "max_output_tokens": 256,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let out = v["output"].as_array().unwrap();
        let item = out
            .iter()
            .find(|o| o["type"] == "custom_tool_call")
            .expect("custom_tool_call for codex::apply_patch");
        assert_eq!(item["name"], "apply_patch");
        assert_eq!(item["namespace"], "codex");
        assert_eq!(item["input"], "hello");

        let body = json!({
            "input": "MOCK_TOOL b::run {\"x\":1}",
            "tools": tools,
            "max_output_tokens": 256,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let out = v["output"].as_array().unwrap();
        assert!(
            !out.iter().any(|o| o["type"] == "custom_tool_call"),
            "b::run must stay a function_call: {out:?}"
        );
        let fc = out.iter().find(|o| o["type"] == "function_call").expect("function_call for b::run");
        assert_eq!(fc["name"], "run");
        assert_eq!(fc["namespace"], "b");
        assert_eq!(serde_json::from_str::<Value>(fc["arguments"].as_str().unwrap()).unwrap(), json!({"x": 1}));

        let body = json!({
            "input": "hi",
            "tools": tools,
            "tool_choice": {"type": "allowed_tools", "mode": "none", "tools": []},
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("allowed_tools mode"));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_custom_tool_call_input_delta_incremental_before_done() {
        let tok = synthetic_tokenizer();
        let patch = "*** Begin Patch\n*** Add File: a.txt\n+hello \"world\" \\ slash\n";
        let complete = format!(
            "Calling.{}",
            crate::encoding::render_tool_calls(&[(json!("apply_patch"), json!({"input": patch}))])
        );
        let ids = tok.encode(&complete);
        let (sock, handle) = spawn_script_engine(
            tok.clone(),
            8192,
            ids,
            crate::protocol::DoneReason::Stop,
            "",
        )
        .await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "input": "edit",
            "tools": [{"type": "custom", "name": "apply_patch", "description": "edit files"}],
            "stream": true,
            "max_output_tokens": 1000,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let events: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let deltas: Vec<&Value> = events
            .iter()
            .filter(|v| v["type"] == "response.custom_tool_call_input.delta")
            .collect();
        assert!(deltas.len() >= 2, "expected multiple live deltas, got {}", deltas.len());
        let streamed: String = deltas.iter().map(|v| v["delta"].as_str().unwrap()).collect();
        assert_eq!(streamed, patch);
        let done_pos = events
            .iter()
            .position(|v| v["type"] == "response.custom_tool_call_input.done")
            .expect("custom_tool_call_input.done");
        let last_delta_pos = events
            .iter()
            .rposition(|v| v["type"] == "response.custom_tool_call_input.delta")
            .unwrap();
        assert!(last_delta_pos < done_pos, "deltas must precede done");
        assert_eq!(events[done_pos]["input"], patch);
        assert!(events.iter().any(|v| v["type"] == "response.output_item.done"
            && v["item"]["type"] == "custom_tool_call"
            && v["item"]["input"] == patch));
        assert!(!events
            .iter()
            .any(|v| v["type"].as_str().unwrap_or("").starts_with("response.function_call_arguments")));
        assert!(events.iter().any(|v| v["type"] == "response.completed"));
        handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_incomplete_tool_call_on_premature_eos_emits_incomplete_and_skips_history() {
        let tok = synthetic_tokenizer();
        let complete = format!(
            "Calling.{}",
            crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": "hello_world"}))])
        );
        let cut = complete.find("hello_world").expect("argument value") + 3;
        let ids = tok.encode(&complete[..cut]);
        let (sock, handle) = spawn_script_engine(
            tok.clone(),
            8192,
            ids,
            crate::protocol::DoneReason::Stop,
            "",
        )
        .await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app.clone()).await;
        let body = json!({
            "input": "call f",
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            "stream": true,
            "store": true,
            "max_output_tokens": 1000,
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let events: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        assert!(
            !events.iter().any(|v| v["type"] == "response.completed"),
            "incomplete tool call must never emit response.completed"
        );
        let inc = events
            .iter()
            .find(|v| v["type"] == "response.incomplete")
            .expect("response.incomplete");
        assert_eq!(inc["response"]["status"], "incomplete");
        assert_eq!(inc["response"]["incomplete_details"]["reason"], "incomplete_tool_call");
        let id = inc["response"]["id"].as_str().unwrap().to_string();
        assert!(
            app.response_history.lock().unwrap().recall(&id, false, "").is_none(),
            "incomplete tool call must not pollute response history"
        );
        let follow = json!({"input": "next", "previous_response_id": id}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/responses", &[("Content-Type", "application/json")], Some(&follow)).await;
        assert_eq!(st, 400, "{resp}");
        handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn get_and_delete_response_enforce_owner_and_remove() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let mut h_a = HeaderMap::new();
        h_a.insert("authorization", "Bearer owner-a".parse().unwrap());
        let mut h_b = HeaderMap::new();
        h_b.insert("authorization", "Bearer owner-b".parse().unwrap());
        let id = "resp_owner_test".to_string();
        app.response_history.lock().unwrap().remember(
            id.clone(),
            vec![json!({"role": "user", "content": "hi"})],
            false,
            owner_key(&h_a),
        );

        let resp = get_response(State(app.clone()), h_a.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["id"], id);
        assert_eq!(v["object"], "response");
        assert_eq!(v["status"], "completed");
        assert_eq!(v["model"], app.cfg.model_name);
        assert_eq!(v["messages_count"], 1);
        assert!(v["created_at"].as_u64().unwrap() > 0);

        let resp = get_response(State(app.clone()), h_b.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let resp = delete_response(State(app.clone()), h_b.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let resp = delete_response(State(app.clone()), h_a.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v, json!({"id": id, "object": "response", "deleted": true}));

        let resp = get_response(State(app.clone()), h_a.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let resp = delete_response(State(app.clone()), h_a.clone(), axum::extract::Path(id.clone())).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

}
