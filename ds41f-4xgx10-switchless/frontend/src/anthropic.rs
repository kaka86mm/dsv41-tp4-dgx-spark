//! Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`) on top of the
//! OpenAI chat pipeline: translate the request into an OpenAI chat-completions body for `prepare()`,
//! then render the engine's deltas in the Anthropic message / SSE shapes.

use crate::encoding::{Delta, EncodedPrompt, StreamDelta};
use crate::gate::RETRY_AFTER_S;
use crate::server::{
    ct_eq, dump, hold_image_rows_err, num_i64, prepare, refused, resolve_model_glp, start_mut, App, ApiError, Finish,
    Gen, KEEP_ALIVE,
};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;

fn anthropic_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        _ => "api_error",
    }
}

fn anthropic_api_error(e: ApiError) -> Response {
    let ApiError(status, _kind, msg) = e;
    let mut resp = anthropic_error(status, anthropic_error_type(status), msg);
    if status == StatusCode::SERVICE_UNAVAILABLE {
        resp.headers_mut().insert("retry-after", RETRY_AFTER_S.into());
    } else if status == StatusCode::TOO_MANY_REQUESTS {
        resp.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("5"));
    }
    resp
}

/// Anthropic error body: `{"type": "error", "error": {"type": ..., "message": ...}}`.
pub(crate) fn anthropic_error(status: StatusCode, err_type: &str, msg: impl Into<String>) -> Response {
    let body = json!({"type": "error", "error": {"type": err_type, "message": msg.into()}});
    (status, [("content-type", "application/json")], body.to_string()).into_response()
}

/// Anthropic SDKs send `x-api-key`; some gateways translate it to a bearer token. Accept either.
pub(crate) fn check_anthropic_auth(app: &App, headers: &HeaderMap) -> Result<(), Response> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let xkey = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    let bearer = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| {
        let v = v.trim();
        v.as_bytes()
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"bearer "))
            .then(|| v.get(7..).unwrap_or("").trim())
    });
    let ok = xkey.is_some_and(|k| ct_eq(k.as_bytes(), key.as_bytes()))
        || bearer.is_some_and(|k| ct_eq(k.as_bytes(), key.as_bytes()));
    if ok {
        Ok(())
    } else {
        Err(anthropic_error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

fn image_source_url(src: &Value, what: &str) -> Result<String, String> {
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = src.get("media_type").and_then(Value::as_str).unwrap_or("application/octet-stream");
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("{what}: image source of type base64 needs non-empty data"))?;
            Ok(format!("data:{mt};base64,{data}"))
        }
        Some("url") => src
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("{what}: image source of type url needs a url")),
        other => Err(format!("{what}: unsupported image source type {:?}", other)),
    }
}

fn text_blocks_value(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => {
            let mut texts = Vec::new();
            for part in a {
                match part {
                    Value::String(s) => texts.push(s.clone()),
                    v if v.get("type").and_then(Value::as_str) == Some("text") => {
                        if let Some(t) = v.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        }
                    }
                    _ => {}
                }
            }
            Some(texts.join("\n"))
        }
        _ => None,
    }
}

const MAX_DOCUMENT_BYTES: usize = 8 * 1024 * 1024;

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let chars: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if chars.len() % 4 != 0 {
        return Err("invalid base64: length must be a multiple of 4".into());
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let total = chars.len() / 4;
    let mut out = Vec::with_capacity(total * 3);
    for (ci, chunk) in chars.chunks_exact(4).enumerate() {
        let last = ci + 1 == total;
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err("invalid base64 padding".into());
        }
        let data_len = 4 - pad;
        if chunk[..data_len].iter().any(|&b| val(b).is_none()) {
            return Err("invalid base64 character".into());
        }
        let mut acc: u32 = 0;
        for i in 0..4 {
            let v = if i < data_len { val(chunk[i]).unwrap() as u32 } else { 0 };
            acc = (acc << 6) | v;
        }
        let take = 3 - pad;
        if out.len() + take > MAX_DOCUMENT_BYTES {
            return Err("document exceeds the 8 MiB base64 limit".into());
        }
        let decoded = [(acc >> 16) as u8, (acc >> 8) as u8, acc as u8];
        out.extend_from_slice(&decoded[..take]);
    }
    Ok(out)
}

fn document_content_text(v: &Value) -> Result<String, String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(blocks) => {
            let mut texts = Vec::new();
            for part in blocks {
                match part {
                    Value::String(s) => texts.push(s.clone()),
                    Value::Object(_) => match part.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                texts.push(t.to_string());
                            }
                        }
                        Some("image") => texts.push("[image omitted in document content]".into()),
                        Some("document") => texts.push(document_block_text(part)?),
                        _ => {}
                    },
                    _ => {}
                }
            }
            Ok(texts.join("\n\n"))
        }
        _ => Err("document source of type content needs content".into()),
    }
}

fn document_block_text(b: &Value) -> Result<String, String> {
    let src = b.get("source").ok_or("document content block needs a source")?;
    let body = match src.get("type").and_then(Value::as_str) {
        Some("text") => src
            .get("data")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| "document source of type text needs string data".to_string())?,
        Some("content") => {
            let content = src
                .get("content")
                .ok_or_else(|| "document source of type content needs content".to_string())?;
            document_content_text(content)?
        }
        Some("base64") => {
            let media_type = src.get("media_type").and_then(Value::as_str).unwrap_or("");
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| "document source of type base64 needs string data".to_string())?;
            let is_text = media_type.starts_with("text/")
                || matches!(media_type, "application/json" | "application/xml");
            if !is_text {
                return Err(format!(
                    "unsupported binary document media_type '{media_type}'; pass extracted text or rendered page images"
                ));
            }
            let bytes = decode_base64(data)?;
            String::from_utf8(bytes).map_err(|_| "document base64 data is not valid UTF-8".to_string())?
        }
        other => return Err(format!("unsupported document source type {other:?}")),
    };
    let mut out = String::new();
    if let Some(title) = b.get("title").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.push_str(&format!("[Document: {title}]\n"));
    }
    if let Some(context) = b.get("context").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        out.push_str(context);
        out.push_str("\n\n");
    }
    out.push_str(&body);
    Ok(out)
}

/// Convert an Anthropic content block array for a user message into either a plain string (when all
/// remaining blocks are text) or an OpenAI content-part array.
fn anthropic_user_content(blocks: &[Value]) -> Result<Value, String> {
    let mut parts = Vec::new();
    let mut all_text = true;
    let mut text_parts: Vec<String> = Vec::new();
    for b in blocks {
        let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
        match ty {
            "text" => {
                let Some(t) = b.get("text").and_then(Value::as_str) else { return Err("text content block needs a string text".into()) };
                text_parts.push(t.to_string());
                parts.push(json!({"type": "text", "text": t}));
            }
            "document" => {
                let t = document_block_text(b)?;
                text_parts.push(t.clone());
                parts.push(json!({"type": "text", "text": t}));
            }
            "content" => {
                let t = b
                    .get("content")
                    .and_then(text_blocks_value)
                    .or_else(|| b.get("text").and_then(Value::as_str).map(str::to_string))
                    .ok_or("content block needs text or content")?;
                text_parts.push(t.clone());
                parts.push(json!({"type": "text", "text": t}));
            }
            "image" => {
                all_text = false;
                let src = b.get("source").ok_or("image content block needs a source")?;
                let url = image_source_url(src, "image content block")?;
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            "tool_result" => {}
            other => return Err(format!("unsupported user content block type '{other}'")),
        }
    }
    if all_text {
        Ok(Value::String(text_parts.join("\n\n")))
    } else {
        Ok(Value::Array(parts))
    }
}

enum ToolResultPart {
    Text(String),
    Image(String),
}

fn tool_result_content(content: Option<&Value>, is_error: bool) -> Result<Value, String> {
    let mut parts = Vec::new();
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => parts.push(ToolResultPart::Text(s.clone())),
        Some(Value::Array(a)) => {
            for part in a {
                match part {
                    Value::String(s) => parts.push(ToolResultPart::Text(s.clone())),
                    Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = o.get("text").and_then(Value::as_str) {
                                parts.push(ToolResultPart::Text(t.to_string()));
                            }
                        }
                        Some("image") => {
                            let src = o.get("source").ok_or("image content block needs a source")?;
                            let url = image_source_url(src, "tool_result image block")?;
                            parts.push(ToolResultPart::Image(url));
                        }
                        Some("document") => {
                            parts.push(ToolResultPart::Text(document_block_text(part)?));
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        Some(v) => parts.push(ToolResultPart::Text(v.to_string())),
    }
    let has_image = parts.iter().any(|p| matches!(p, ToolResultPart::Image(_)));
    if has_image {
        let mut out = Vec::new();
        if is_error {
            out.push(json!({"type": "text", "text": "[Tool Error]\n"}));
        }
        for part in parts {
            match part {
                ToolResultPart::Text(t) => out.push(json!({"type": "text", "text": t})),
                ToolResultPart::Image(url) => out.push(json!({"type": "image_url", "image_url": {"url": url}})),
            }
        }
        Ok(Value::Array(out))
    } else {
        let mut text = parts
            .into_iter()
            .filter_map(|p| match p {
                ToolResultPart::Text(t) => Some(t),
                ToolResultPart::Image(_) => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        if is_error {
            text = format!("[Tool Error]\n{text}");
        }
        Ok(Value::String(text))
    }
}

fn convert_tool(t: &Value) -> Result<Option<Value>, String> {
    let o = t.as_object().ok_or("each tool must be an object")?;
    if o.get("type").and_then(Value::as_str) == Some("function") && o.get("function").is_some() {
        // already OpenAI-shaped
        return Ok(Some(t.clone()));
    }
    let name = o.get("name").and_then(Value::as_str).ok_or("each tool needs a string name")?;
    let ty = o.get("type").and_then(Value::as_str);
    let has_schema = o.get("input_schema").filter(|v| !v.is_null()).is_some()
        || o.get("parameters").filter(|v| !v.is_null()).is_some();
    let server_prefix = |s: &str| {
        ["web_search", "code_execution", "web_fetch", "tool_search_tool"]
            .iter()
            .any(|p| s.starts_with(p))
    };
    let server_only = ty.is_some_and(server_prefix) || server_prefix(name);
    if !has_schema && server_only {
        return Ok(None);
    }
    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    for (src, dst) in [("description", "description"), ("input_schema", "parameters"), ("parameters", "parameters"), ("strict", "strict")] {
        if let Some(v) = o.get(src).filter(|v| !v.is_null()) {
            f.insert(dst.into(), v.clone());
        }
    }
    if !f.contains_key("parameters") {
        let schema = if ty.is_some_and(|t| t.starts_with("bash")) || name.starts_with("bash") {
            json!({"type": "object", "properties": {
                "command": {"type": "string"},
                "restart": {"type": "boolean"}
            }})
        } else if ty.is_some_and(|t| t.starts_with("text_editor") || t.starts_with("str_replace"))
            || name.starts_with("text_editor")
            || name.starts_with("str_replace")
        {
            json!({"type": "object", "properties": {
                "command": {"type": "string"},
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "file_text": {"type": "string"},
                "insert_line": {"type": "integer"},
                "view_range": {"type": "array", "items": {"type": "integer"}}
            }})
        } else {
            json!({"type": "object", "properties": {}})
        };
        f.insert("parameters".into(), schema);
    }
    Ok(Some(json!({"type": "function", "function": Value::Object(f)})))
}

/// Translate an Anthropic Messages request into an OpenAI chat-completions request body.
#[cfg(test)]
pub(crate) fn anthropic_to_openai(req: &Value) -> Result<Value, String> {
    anthropic_to_openai_with_default(req, false)
}

fn anthropic_to_openai_with_default(req: &Value, default_thinking: bool) -> Result<Value, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let mut messages: Vec<Value> = Vec::new();

    match r.get("system") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => messages.push(json!({"role": "system", "content": s})),
        Some(Value::Array(blocks)) => {
            let mut texts = Vec::new();
            for b in blocks {
                if b.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        texts.push(t.to_string());
                    }
                }
            }
            messages.push(json!({"role": "system", "content": texts.join("\n\n")}));
        }
        Some(_) => return Err("system must be a string or an array of text blocks".into()),
    }

    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be an array")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] must be an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] needs a role"))?;
        if !matches!(role, "user" | "assistant") {
            return Err(format!("messages[{i}]: unsupported role '{role}'"));
        }
        let content = o.get("content");
        match content {
            Some(Value::String(s)) => messages.push(json!({"role": role, "content": s})),
            Some(Value::Array(blocks)) => {
                if role == "assistant" {
                    let mut thinking: Vec<String> = Vec::new();
                    let mut text = String::new();
                    let mut calls: Vec<Value> = Vec::new();
                    for b in blocks {
                        let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
                        match ty {
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                    thinking.push(t.to_string());
                                }
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(Value::as_str) {
                                    text.push_str(t);
                                }
                            }
                            "tool_use" => {
                                let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                                let name = b.get("name").and_then(Value::as_str).ok_or("tool_use block needs a name")?;
                                let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                let args = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
                                calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}));
                            }
                            _ => {}
                        }
                    }
                    let mut msg = Map::new();
                    msg.insert("role".into(), json!("assistant"));
                    msg.insert(
                        "content".into(),
                        if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) },
                    );
                    if !thinking.is_empty() {
                        msg.insert("reasoning_content".into(), json!(thinking.join("\n")));
                    }
                    if !calls.is_empty() {
                        msg.insert("tool_calls".into(), Value::Array(calls));
                    }
                    messages.push(Value::Object(msg));
                } else {
                    let mut remaining: Vec<Value> = Vec::new();
                    let mut had_tool_result = false;
                    for b in blocks {
                        if b.get("type").and_then(Value::as_str) == Some("tool_result") {
                            had_tool_result = true;
                            let id = b.get("tool_use_id").and_then(Value::as_str).ok_or("tool_result block needs tool_use_id")?;
                            let is_error = b.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                            let out = tool_result_content(b.get("content"), is_error)?;
                            messages.push(json!({"role": "tool", "tool_call_id": id, "content": out}));
                        } else {
                            remaining.push(b.clone());
                        }
                    }
                    if !remaining.is_empty() || !had_tool_result {
                        let content = if remaining.is_empty() {
                            Value::String(String::new())
                        } else {
                            anthropic_user_content(&remaining)?
                        };
                        messages.push(json!({"role": "user", "content": content}));
                    }
                }
            }
            None | Some(Value::Null) => {
                if role == "assistant" {
                    messages.push(json!({"role": "assistant", "content": ""}));
                } else if role == "user" {
                    messages.push(json!({"role": "user", "content": ""}));
                }
            }
            Some(_) => return Err(format!("messages[{i}].content must be a string or an array of blocks")),
        }
    }

    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant") {
            last["wo_eos"] = json!(true);
        }
    }

    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(messages));

    if let Some(tools) = r.get("tools").filter(|v| !v.is_null()) {
        let arr = tools.as_array().ok_or("tools must be an array")?;
        let converted: Vec<Value> = arr
            .iter()
            .map(convert_tool)
            .collect::<Result<Vec<Option<Value>>, _>>()?
            .into_iter()
            .flatten()
            .collect();
        out.insert("tools".into(), Value::Array(converted));
    }

    if let Some(tc) = r.get("tool_choice").filter(|v| !v.is_null()) {
        let o = tc.as_object().ok_or("tool_choice must be an object")?;
        let mut disable_parallel = false;
        let choice = match o.get("type").and_then(Value::as_str) {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => {
                let name = o.get("name").and_then(Value::as_str).ok_or("tool_choice of type tool needs a name")?;
                json!({"type": "function", "function": {"name": name}})
            }
            other => return Err(format!("unsupported tool_choice type {:?}", other)),
        };
        if o.get("disable_parallel_tool_use") == Some(&Value::Bool(true)) {
            disable_parallel = true;
        }
        out.insert("tool_choice".into(), choice);
        if disable_parallel {
            out.insert("parallel_tool_calls".into(), json!(false));
        }
    }
    if r.get("disable_parallel_tool_use") == Some(&Value::Bool(true)) {
        out.insert("parallel_tool_calls".into(), json!(false));
    }

    let has_thinking = r.get("thinking").filter(|v| !v.is_null()).is_some();
    let output_config = match r.get("output_config").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(v.as_object().ok_or("output_config must be an object")?),
    };
    let mut effort_given = false;
    let mut effort_none = false;
    if let Some(oc) = output_config {
        if let Some(v) = oc.get("effort").filter(|v| !v.is_null()) {
            let effort = v.as_str().ok_or("output_config.effort must be a string")?;
            effort_given = true;
            effort_none = effort.trim().eq_ignore_ascii_case("none");
            if has_thinking || effort_none || default_thinking {
                out.insert("reasoning_effort".into(), json!(effort));
            }
        }
    }
    let fmt = output_config
        .and_then(|oc| oc.get("format"))
        .filter(|v| !v.is_null())
        .or_else(|| r.get("output_format").filter(|v| !v.is_null()));
    if let Some(fmt) = fmt {
        let fo = fmt.as_object().ok_or("output_config.format must be an object")?;
        let kind = fo
            .get("type")
            .and_then(Value::as_str)
            .ok_or("output_config.format needs a string type")?;
        let rf = match kind {
            "text" => json!({"type": "text"}),
            "json_object" => json!({"type": "json_object"}),
            "json_schema" => {
                if let Some(schema) = fo.get("schema").filter(|v| !v.is_null()) {
                    let schema_obj = schema
                        .as_object()
                        .ok_or("output_config.format json_schema schema must be an object")?;
                    let mut js = Map::new();
                    js.insert("name".into(), json!(fo.get("name").and_then(Value::as_str).unwrap_or("output")));
                    if let Some(d) = fo.get("description").filter(|v| !v.is_null()) {
                        js.insert("description".into(), d.clone());
                    }
                    js.insert("schema".into(), Value::Object(schema_obj.clone()));
                    json!({"type": "json_schema", "json_schema": Value::Object(js)})
                } else if let Some(js) = fo.get("json_schema").and_then(Value::as_object) {
                    let schema = js
                        .get("schema")
                        .and_then(Value::as_object)
                        .ok_or("output_config.format json_schema needs a schema object")?;
                    let mut out_js = Map::new();
                    out_js.insert("name".into(), json!(js.get("name").and_then(Value::as_str).unwrap_or("output")));
                    if let Some(d) = js.get("description").filter(|v| !v.is_null()) {
                        out_js.insert("description".into(), d.clone());
                    }
                    out_js.insert("schema".into(), Value::Object(schema.clone()));
                    json!({"type": "json_schema", "json_schema": Value::Object(out_js)})
                } else {
                    return Err("output_config.format json_schema needs a schema object".into());
                }
            }
            other => return Err(format!("unsupported output_config.format type '{other}'")),
        };
        out.insert("response_format".into(), rf);
    }

    let mut thinking = match r.get("thinking").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let o = v.as_object().ok_or("thinking must be an object")?;
            match o.get("type").and_then(Value::as_str) {
                Some("adaptive") => Some(json!({"type": "enabled"})),
                Some("enabled") => {
                    if let Some(bv) = o.get("budget_tokens").filter(|v| !v.is_null()) {
                        let budget = num_i64(bv).ok_or("thinking.budget_tokens must be an integer")?;
                        if budget < 1 {
                            return Err("thinking.budget_tokens must be >= 1".into());
                        }
                        if !effort_given {
                            let effort = if budget <= 2048 {
                                25
                            } else if budget <= 8192 {
                                50
                            } else if budget <= 16384 {
                                75
                            } else {
                                100
                            };
                            out.insert("reasoning_effort".into(), json!(effort));
                        }
                    }
                    Some(v.clone())
                }
                _ => Some(v.clone()),
            }
        }
    };
    if effort_none {
        if let Some(t) = thinking.as_mut().and_then(Value::as_object_mut) {
            t.insert("type".into(), json!("disabled"));
        } else if thinking.is_none() {
            thinking = Some(json!({"type": "disabled"}));
        }
    }
    if effort_none && !has_thinking {
        out.insert("chat_template_kwargs".into(), json!({"thinking": false}));
    }
    if let Some(v) = thinking {
        out.insert("thinking".into(), v);
    }

    match r.get("max_tokens") {
        None | Some(Value::Null) => {}
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => {
                out.insert("max_tokens".into(), json!(n));
            }
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    }

    if let Some(ss) = r.get("stop_sequences").filter(|v| !v.is_null()) {
        let arr = ss.as_array().ok_or("stop_sequences must be an array of strings")?;
        let stops: Vec<Value> = arr
            .iter()
            .map(|v| v.as_str().map(|s| json!(s)).ok_or_else(|| "stop_sequences must be strings".to_string()))
            .collect::<Result<_, _>>()?;
        out.insert("stop".into(), Value::Array(stops));
    }

    for k in ["temperature", "top_p", "top_k", "stream"] {
        if let Some(v) = r.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    Ok(Value::Object(out))
}

fn stop_reason(finish: Finish, matched: Option<&str>) -> (&'static str, Option<&str>) {
    match finish {
        Finish::ToolCalls => ("tool_use", None),
        Finish::Length => ("max_tokens", None),
        Finish::Stop => match matched {
            Some(seq) => ("stop_sequence", Some(seq)),
            None => ("end_turn", None),
        },
    }
}

fn parse_tool_input(args: &str) -> Value {
    match serde_json::from_str(args) {
        Ok(v @ Value::Object(_)) => v,
        _ => json!({}),
    }
}

async fn send_event(tx: &mpsc::Sender<Event>, name: &str, data: &Value) -> bool {
    let event = Event::default().event(name).data(data.to_string());
    matches!(tokio::time::timeout(std::time::Duration::from_secs(60), tx.send(event)).await, Ok(Ok(())))
}

async fn send_error_event(tx: &mpsc::Sender<Event>, status: StatusCode, msg: impl Into<String>) {
    let data = json!({"type": "error", "error": {"type": anthropic_error_type(status), "message": msg.into()}});
    let _ = send_event(tx, "error", &data).await;
}

enum ActiveBlock {
    None,
    Thinking(usize, String),
    Text(usize),
    ToolUse(usize),
}

async fn close_block(tx: &mpsc::Sender<Event>, active: &mut ActiveBlock) -> bool {
    match std::mem::replace(active, ActiveBlock::None) {
        ActiveBlock::None => true,
        ActiveBlock::Thinking(idx, sig) => {
            let delta = json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "signature_delta", "signature": sig},
            });
            if !send_event(tx, "content_block_delta", &delta).await {
                return false;
            }
            send_event(tx, "content_block_stop", &json!({"type": "content_block_stop", "index": idx})).await
        }
        ActiveBlock::Text(idx) | ActiveBlock::ToolUse(idx) => {
            send_event(tx, "content_block_stop", &json!({"type": "content_block_stop", "index": idx})).await
        }
    }
}

fn request_model(req: &Value) -> Result<Option<&str>, String> {
    match req.get("model") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err("model must be a string".into()),
    }
}

pub(crate) async fn messages(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_anthropic_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON: {e}")),
    };
    drop(body);
    let model = match request_model(&req) {
        Ok(m) => m,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let (resp_model, is_glp) = match resolve_model_glp(&app.cfg, model) {
        Ok(v) => v,
        Err(e) => return anthropic_error(e.0, &anthropic_error_type(e.0), e.2),
    };
    let oai = match anthropic_to_openai_with_default(&req, app.cfg.default_thinking) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let mut p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    p.model = resp_model;
    p.glp = is_glp;
    if let Err(e) = hold_image_rows_err(&app.cfg, &app.image_rows, &mut p) {
        return anthropic_api_error(e);
    }
    let req_for_dump = if app.cfg.dump_dir.is_some() { req } else { Value::Null };

    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return messages_stream(app, p, req_for_dump, AnthropicStreamStart::Wait);
    }
    let pass = match app.gate.enter(&app.engine).await {
        Ok(pass) => pass,
        Err(r) => return anthropic_api_error(refused(r)),
    };
    if p.stream {
        let gen = match start_mut(&app, &mut p, pass).await {
            Ok(g) => g,
            Err(e) => return anthropic_api_error(e),
        };
        return messages_stream(app, p, req_for_dump, AnthropicStreamStart::Ready(gen));
    }
    let mut gen = match start_mut(&app, &mut p, pass).await {
        Ok(g) => g,
        Err(e) => return anthropic_api_error(e),
    };
    dump(&app, &req_for_dump, &p, &gen);
    let id = format!("msg_{}", app.random_hex(24));
    let model = p.model.clone();
    let mut reasoning = String::new();
    let mut text = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => text.push_str(&s),
                Delta::ToolCall(_, name, args) => calls.push((name, args)),
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return anthropic_api_error(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "api_error".into(), e)),
        }
    };

    let mut content: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": reasoning, "signature": id.clone()}));
    }
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }
    for (name, args) in calls {
        let input = parse_tool_input(&args);
        content.push(json!({
            "type": "tool_use",
            "id": format!("toolu_{}", app.random_hex(24)),
            "name": name,
            "input": input,
        }));
    }
    let (stop, stop_seq) = if gen.loop_aborted() {
        ("max_tokens", None)
    } else {
        stop_reason(finish, gen.matched_stop.as_deref())
    };
    let body = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": stop_seq.map(|s| json!(s)).unwrap_or(Value::Null),
        "usage": {
            "input_tokens": usage.prompt.saturating_sub(usage.cached as usize),
            "output_tokens": usage.completion,
            "cache_read_input_tokens": usage.cached,
            "cache_creation_input_tokens": 0,
        },
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

enum AnthropicStreamStart {
    Wait,
    Ready(Gen),
}

fn messages_stream(app: Arc<App>, mut p: crate::server::Prepared, req: Value, start_state: AnthropicStreamStart) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut gen = match start_state {
            AnthropicStreamStart::Ready(g) => g,
            AnthropicStreamStart::Wait => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                let pass = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            let e = refused(r);
                            send_error_event(&tx, e.0, e.2).await;
                            return;
                        }
                    },
                };
                tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    r = start_mut(&app, &mut p, pass) => match r {
                        Ok(g) => g,
                        Err(e) => {
                            send_error_event(&tx, e.0, e.2).await;
                            return;
                        }
                    },
                }
            }
        };
        dump(&app, &req, &p, &gen);
        let id = format!("msg_{}", app.random_hex(24));
        let model = p.model.clone();
        let prompt_tokens = gen.prompt_ids.len();
        let prefix_hint = gen.prefix_hint;
        let start = json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": prompt_tokens.saturating_sub(prefix_hint),
                    "output_tokens": 0,
                    "cache_read_input_tokens": prefix_hint,
                    "cache_creation_input_tokens": 0,
                },
            },
        });
        if !send_event(&tx, "message_start", &start).await {
            return;
        }
        let mut active = ActiveBlock::None;
        let mut next_index = 0usize;
        let mut saw_incomplete_call = false;
        let mut out = Vec::new();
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
                        if !matches!(&active, ActiveBlock::Thinking(_, _)) {
                            if !close_block(&tx, &mut active).await {
                                return;
                            }
                            let idx = next_index;
                            next_index += 1;
                            let start = json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                            });
                            if !send_event(&tx, "content_block_start", &start).await {
                                return;
                            }
                            active = ActiveBlock::Thinking(idx, id.clone());
                        }
                        if let ActiveBlock::Thinking(idx, _) = &active {
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": *idx,
                                "delta": {"type": "thinking_delta", "thinking": s},
                            });
                            if !send_event(&tx, "content_block_delta", &delta).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::Content(s) => {
                        if s.is_empty() {
                            continue;
                        }
                        if !matches!(&active, ActiveBlock::Text(_)) {
                            if !close_block(&tx, &mut active).await {
                                return;
                            }
                            let idx = next_index;
                            next_index += 1;
                            let start = json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "text", "text": ""},
                            });
                            if !send_event(&tx, "content_block_start", &start).await {
                                return;
                            }
                            active = ActiveBlock::Text(idx);
                        }
                        if let ActiveBlock::Text(idx) = &active {
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": *idx,
                                "delta": {"type": "text_delta", "text": s},
                            });
                            if !send_event(&tx, "content_block_delta", &delta).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::ToolCallStart { name, .. } => {
                        if !close_block(&tx, &mut active).await {
                            return;
                        }
                        let idx = next_index;
                        next_index += 1;
                        let tool_id = format!("toolu_{}", app.random_hex(24));
                        let start = json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
                        });
                        if !send_event(&tx, "content_block_start", &start).await {
                            return;
                        }
                        active = ActiveBlock::ToolUse(idx);
                    }
                    StreamDelta::ToolCallArgs { delta, .. } => {
                        if delta.is_empty() {
                            continue;
                        }
                        if let ActiveBlock::ToolUse(idx) = &active {
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": *idx,
                                "delta": {"type": "input_json_delta", "partial_json": delta},
                            });
                            if !send_event(&tx, "content_block_delta", &delta).await {
                                return;
                            }
                        }
                    }
                    StreamDelta::ToolCallDone { incomplete, .. } => {
                        if incomplete {
                            saw_incomplete_call = true;
                        }
                        if matches!(&active, ActiveBlock::ToolUse(_)) {
                            if !close_block(&tx, &mut active).await {
                                return;
                            }
                        }
                    }
                }
            }
            match end {
                Ok(None) => continue,
                Ok(Some((finish, usage))) => {
                    if !close_block(&tx, &mut active).await {
                        return;
                    }
                    let (stop, stop_seq) = if gen.loop_aborted() || matches!(finish, Finish::Length) {
                        ("max_tokens", None)
                    } else if saw_incomplete_call && gen.matched_stop.is_none() {
                        send_error_event(
                            &tx,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "tool call generation ended before completion",
                        )
                        .await;
                        return;
                    } else {
                        stop_reason(finish, gen.matched_stop.as_deref())
                    };
                    let delta = json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": stop, "stop_sequence": stop_seq.map(|s| json!(s)).unwrap_or(Value::Null)},
                        "usage": {
                            "input_tokens": usage.prompt.saturating_sub(usage.cached as usize),
                            "output_tokens": usage.completion,
                            "cache_read_input_tokens": usage.cached,
                            "cache_creation_input_tokens": 0,
                        },
                    });
                    if !send_event(&tx, "message_delta", &delta).await {
                        return;
                    }
                    let _ = send_event(&tx, "message_stop", &json!({"type": "message_stop"})).await;
                    break;
                }
                Err(e) => {
                    send_error_event(&tx, StatusCode::INTERNAL_SERVER_ERROR, e).await;
                    break;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(KEEP_ALIVE)
                .event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
        )
        .into_response()
}

pub(crate) async fn count_tokens(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_anthropic_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON: {e}")),
    };
    drop(body);
    let model = match request_model(&req) {
        Ok(m) => m,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    if let Err(e) = resolve_model_glp(&app.cfg, model) {
        return anthropic_api_error(e);
    }
    let oai = match anthropic_to_openai_with_default(&req, app.cfg.default_thinking) {
        Ok(v) => v,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let p = match prepare(&app.cfg, &oai) {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let n_images = p.images.len();
    let ep = EncodedPrompt { text: p.prompt, special_spans: p.special_spans };
    let (tok, threads) = (app.tok.clone(), app.cfg.tokenize_threads);
    let _permit = match app.tokenize_sem.acquire().await {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };
    let ids = match tokio::task::spawn_blocking(move || tok.encode_prompt(&ep, threads)).await {
        Ok(ids) => ids,
        Err(e) => return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    };
    let input_tokens = ids.len().saturating_sub(n_images) + n_images.saturating_mul(512);
    let body = json!({"input_tokens": input_tokens});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::ThinkingMode;
    use crate::server::tests::{cfg, http_req, serve_app, spawn_mock, synthetic_tokenizer};
    use crate::server::{now_secs, App};

    #[test]
    fn request_translation_system_string_and_blocks() {
        let oai = anthropic_to_openai(&json!({
            "model": "claude",
            "max_tokens": 128,
            "system": "be nice",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(oai["messages"][0], json!({"role": "system", "content": "be nice"}));
        assert_eq!(oai["messages"][1], json!({"role": "user", "content": "hi"}));
        assert_eq!(oai["max_tokens"], json!(128));

        let oai = anthropic_to_openai(&json!({
            "max_tokens": 16,
            "system": [
                {"type": "text", "text": "one"},
                {"type": "text", "text": "two"},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(oai["messages"][0], json!({"role": "system", "content": "one\n\ntwo"}));
    }

    #[test]
    fn request_translation_assistant_and_mixed_user_tool_results() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "t1"},
                    {"type": "thinking", "thinking": "t2"},
                    {"type": "text", "text": "let me check"},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "sunny"},
                        {"type": "text", "text": "22C"},
                    ]},
                    {"type": "text", "text": "thanks"},
                ]},
            ],
        }))
        .unwrap();
        let msgs = oai["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "assistant");
        assert_eq!(msgs[0]["reasoning_content"], "t1\nt2");
        assert_eq!(msgs[0]["content"], "let me check");
        assert_eq!(msgs[0]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(msgs[0]["tool_calls"][0]["type"], "function");
        assert_eq!(msgs[0]["tool_calls"][0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(msgs[0]["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Paris"}));

        assert_eq!(msgs[1], json!({"role": "tool", "tool_call_id": "toolu_1", "content": "sunny\n22C"}));
        assert_eq!(msgs[2], json!({"role": "user", "content": "thanks"}));

        // an assistant tool call with no text uses null content
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 8,
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "t", "name": "f", "input": {}}
            ]}],
        }))
        .unwrap();
        assert!(oai["messages"][0]["content"].is_null());
    }

    #[test]
    fn request_translation_tools_tool_choice_thinking_and_stops() {
        let tools = json!([
            {"name": "f", "description": "do f", "input_schema": {"type": "object", "properties": {"a": {"type": "string"}}}},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}}
        ]);
        let base = |extra: Value| {
            let mut r = json!({
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools.clone(),
            });
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r
        };
        let oai = anthropic_to_openai(&base(json!({"tool_choice": {"type": "auto"}}))).unwrap();
        assert_eq!(oai["tools"][0], json!({"type": "function", "function": {"name": "f", "description": "do f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}));
        assert_eq!(oai["tools"][1]["function"]["name"], "g");
        assert_eq!(oai["tool_choice"], "auto");

        let oai = anthropic_to_openai(&base(json!({"tool_choice": {"type": "any"}}))).unwrap();
        assert_eq!(oai["tool_choice"], "required");
        let oai = anthropic_to_openai(&base(json!({"tool_choice": {"type": "none"}}))).unwrap();
        assert_eq!(oai["tool_choice"], "none");
        let oai = anthropic_to_openai(&base(json!({"tool_choice": {"type": "tool", "name": "f", "disable_parallel_tool_use": true}}))).unwrap();
        assert_eq!(oai["tool_choice"], json!({"type": "function", "function": {"name": "f"}}));
        assert_eq!(oai["parallel_tool_calls"], json!(false));

        let oai = anthropic_to_openai(&base(json!({
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "stop_sequences": ["END", "STOP"],
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 5,
            "stream": true,
        })))
        .unwrap();
        assert_eq!(oai["thinking"], json!({"type": "enabled", "budget_tokens": 2048}));
        assert_eq!(oai["stop"], json!(["END", "STOP"]));
        assert_eq!(oai["temperature"], json!(0.2));
        assert_eq!(oai["top_p"], json!(0.9));
        assert_eq!(oai["top_k"], json!(5));
        assert_eq!(oai["stream"], json!(true));
        let oai = anthropic_to_openai(&base(json!({"thinking": {"type": "disabled"}}))).unwrap();
        assert_eq!(oai["thinking"], json!({"type": "disabled"}));

        // through prepare: thinking enabled/disabled and stop sequences
        let p = prepare(&cfg(), &anthropic_to_openai(&base(json!({"thinking": {"type": "enabled"}}))).unwrap()).unwrap();
        assert_eq!(p.mode, ThinkingMode::Thinking);
        assert_eq!(p.max_tokens, 32);
        let p = prepare(&cfg(), &anthropic_to_openai(&base(json!({"thinking": {"type": "disabled"}, "stop_sequences": ["x"]}))).unwrap()).unwrap();
        assert_eq!(p.mode, ThinkingMode::Chat);
        assert_eq!(p.stops, vec!["x".to_string()]);
        // max_tokens omitted defaults to the server default; bad max_tokens is rejected
        let p = prepare(&cfg(), &anthropic_to_openai(&json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap()).unwrap();
        assert_eq!(p.max_tokens, cfg().default_max_tokens);
        for bad in [json!(0), json!(-1), json!("5"), json!(1.5)] {
            assert!(anthropic_to_openai(&base(json!({"max_tokens": bad.clone()}))).is_err(), "max_tokens {bad}");
        }
    }

    #[tokio::test]
    async fn messages_auth_shapes() {
        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.api_key = Some("sk-ant-test".into());
        let path = std::env::temp_dir().join(format!("dsfront-ant-noengine-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let engine = crate::engine::EngineClient::start(path);
        let app = App::new(c, tok, engine);
        let srv = serve_app(app).await;
        let body = json!({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}).to_string();

        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 401);
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v, json!({"type": "error", "error": {"type": "authentication_error", "message": "invalid API key"}}));

        let good = [("Content-Type", "application/json"), ("x-api-key", "sk-ant-test")];
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &good, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert!(v["input_tokens"].as_u64().unwrap() > 0);

        let bearer = [("Content-Type", "application/json"), ("Authorization", "Bearer sk-ant-test")];
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &bearer, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");

        let odd_bearer = [("Content-Type", "application/json"), ("Authorization", "bEaReR sk-ant-test")];
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &odd_bearer, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");

        let wrong = [("Content-Type", "application/json"), ("x-api-key", "bad")];
        let (st, _, _) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &wrong, Some(&body)).await;
        assert_eq!(st, 401);
    }

    #[tokio::test]
    async fn mock_engine_messages_nonstream_stream_and_count_tokens() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        // count_tokens
        let body = json!({"max_tokens": 32, "messages": [{"role": "user", "content": "hello"}]}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let n = v["input_tokens"].as_u64().unwrap();
        assert!(n > 0);

        // non-streaming: thinking + text (count tokens for the same thinking request)
        let body = json!({
            "max_tokens": 128,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hello"}],
        })
        .to_string();
        let (st, _, cnt) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{cnt}");
        let n_thinking = serde_json::from_str::<Value>(&cnt).unwrap()["input_tokens"].as_u64().unwrap();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["type"], "message");
        assert_eq!(v["role"], "assistant");
        assert!(v["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(v["stop_reason"], "end_turn");
        assert!(v["stop_sequence"].is_null());
        let content = v["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "thinking");
        assert!(content[0]["thinking"].as_str().unwrap().contains("Mock reasoning"));
        assert!(!content[0]["signature"].as_str().unwrap().is_empty(), "thinking signature must not be empty");
        assert_eq!(content[1]["type"], "text");
        assert!(content[1]["text"].as_str().unwrap().contains("Mock reply"));
        let u = &v["usage"];
        assert_eq!(u["input_tokens"], json!(n_thinking));
        assert!(u["output_tokens"].as_u64().unwrap() > 0);
        assert_eq!(u["cache_read_input_tokens"], 0);
        assert_eq!(u["cache_creation_input_tokens"], 0);

        // non-streaming: tool_use via MOCK_TOOL
        let body = json!({
            "max_tokens": 512,
            "tools": [{"name": "get_weather", "description": "weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "MOCK_TOOL get_weather {\"city\": \"Paris\"}"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["stop_reason"], "tool_use");
        let content = v["content"].as_array().unwrap();
        let tool = content.iter().find(|b| b["type"] == "tool_use").expect("tool_use block");
        assert!(tool["id"].as_str().unwrap().starts_with("toolu_"));
        assert_eq!(tool["name"], "get_weather");
        assert_eq!(tool["input"], json!({"city": "Paris"}));

        // streaming: thinking + text SSE lifecycle
        let body = json!({
            "max_tokens": 128,
            "thinking": {"type": "enabled"},
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}],
        })
        .to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        assert!(h["content-type"].starts_with("text/event-stream"));
        let events: Vec<(String, Value)> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok().map(|v| (v["type"].as_str().unwrap_or("").to_string(), v)))
            .collect();
        assert_eq!(events.first().unwrap().0, "message_start");
        let ms = &events[0].1;
        assert!(ms["message"]["id"].as_str().unwrap().starts_with("msg_"));
        let ms_in = ms["message"]["usage"]["input_tokens"].as_u64().unwrap();
        let ms_cache = ms["message"]["usage"]["cache_read_input_tokens"].as_u64().unwrap();
        assert_eq!(ms_in + ms_cache, n_thinking);
        assert_eq!(ms["message"]["usage"]["cache_creation_input_tokens"], 0);
        assert_eq!(ms["message"]["usage"]["output_tokens"], 0);
        let mut saw_thinking_start = false;
        let mut saw_thinking_delta = false;
        let mut saw_signature_delta = false;
        let mut saw_text_start = false;
        let mut saw_text_delta = false;
        let mut saw_stops = 0;
        let mut saw_message_delta = false;
        let mut saw_message_stop = false;
        let mut thinking_start_idx = None;
        let mut signature_idx = None;
        let mut thinking_stop_idx = None;
        for (i, (name, v)) in events.iter().enumerate() {
            match name.as_str() {
                "content_block_start" => match v["content_block"]["type"].as_str() {
                    Some("thinking") => {
                        saw_thinking_start = true;
                        thinking_start_idx = Some(i);
                        assert_eq!(v["content_block"]["thinking"], "");
                        assert_eq!(v["content_block"]["signature"], "");
                    }
                    Some("text") => saw_text_start = true,
                    _ => {}
                },
                "content_block_delta" => match v["delta"]["type"].as_str() {
                    Some("thinking_delta") => saw_thinking_delta = true,
                    Some("signature_delta") => {
                        saw_signature_delta = true;
                        signature_idx = Some(i);
                        assert!(!v["delta"]["signature"].as_str().unwrap().is_empty());
                    }
                    Some("text_delta") => saw_text_delta = true,
                    _ => {}
                },
                "content_block_stop" => {
                    saw_stops += 1;
                    if signature_idx.is_some() && thinking_stop_idx.is_none() {
                        thinking_stop_idx = Some(i);
                    }
                }
                "message_delta" => {
                    saw_message_delta = true;
                    assert_eq!(v["delta"]["stop_reason"], "end_turn");
                    assert!(v["delta"]["stop_sequence"].is_null());
                    let usage = &v["usage"];
                    assert!(usage["output_tokens"].as_u64().unwrap() > 0);
                    assert_eq!(usage["cache_creation_input_tokens"], 0);
                    let u_in = usage["input_tokens"].as_u64().unwrap();
                    let u_cache = usage["cache_read_input_tokens"].as_u64().unwrap();
                    assert_eq!(u_in + u_cache, n_thinking);
                }
                "message_stop" => saw_message_stop = true,
                _ => {}
            }
        }
        assert!(
            saw_thinking_start && saw_thinking_delta && saw_signature_delta && saw_text_start && saw_text_delta,
            "{resp}"
        );
        assert!(saw_stops >= 2 && saw_message_delta && saw_message_stop, "{resp}");
        let start_i = thinking_start_idx.unwrap();
        let sig_i = signature_idx.unwrap();
        let stop_i = thinking_stop_idx.unwrap();
        assert!(start_i < sig_i && sig_i < stop_i, "signature_delta must come before content_block_stop: {resp}");

        // streaming: tool_use blocks
        let body = json!({
            "max_tokens": 512,
            "stream": true,
            "tools": [{"name": "get_weather", "description": "weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "MOCK_TOOL get_weather {\"city\": \"Paris\"}"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let vals: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let tool_start = vals
            .iter()
            .find(|v| v["type"] == "content_block_start" && v["content_block"]["type"] == "tool_use")
            .expect("tool_use content_block_start");
        assert_eq!(tool_start["content_block"]["name"], "get_weather");
        assert!(tool_start["content_block"]["id"].as_str().unwrap().starts_with("toolu_"));
        let partial: String = vals
            .iter()
            .filter(|v| v["type"] == "content_block_delta" && v["delta"]["type"] == "input_json_delta")
            .map(|v| v["delta"]["partial_json"].as_str().unwrap_or(""))
            .collect();
        let args: Value = serde_json::from_str(&partial).unwrap();
        assert_eq!(args, json!({"city": "Paris"}));
        assert!(vals.iter().any(|v| v["type"] == "content_block_stop" && v["index"] == tool_start["index"]));
        let msg_delta = vals.iter().find(|v| v["type"] == "message_delta").expect("message_delta");
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
        assert!(vals.iter().any(|v| v["type"] == "message_stop"));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn request_translation_output_config_and_thinking_variants() {
        let base = |extra: Value| {
            let mut r = json!({
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            });
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r
        };

        let oai = anthropic_to_openai(&base(json!({"thinking": {"type": "adaptive"}}))).unwrap();
        assert_eq!(oai["thinking"], json!({"type": "enabled"}));
        assert!(oai.get("reasoning_effort").is_none());

        let oai = anthropic_to_openai(&base(json!({
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        })))
        .unwrap();
        assert_eq!(oai["thinking"], json!({"type": "enabled"}));
        assert_eq!(oai["reasoning_effort"], "high");

        let oai = anthropic_to_openai(&base(json!({
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "none"},
        })))
        .unwrap();
        assert_eq!(oai["thinking"], json!({"type": "disabled"}));
        assert_eq!(oai["reasoning_effort"], "none");

        let oai = anthropic_to_openai(&base(json!({"output_config": {"effort": "none"}}))).unwrap();
        assert_eq!(oai["thinking"], json!({"type": "disabled"}));
        assert_eq!(oai["reasoning_effort"], "none");

        for (budget, want) in [
            (1024, 25),
            (2048, 25),
            (2049, 50),
            (8192, 50),
            (8193, 75),
            (16384, 75),
            (16385, 100),
        ] {
            let oai = anthropic_to_openai(&base(json!({
                "thinking": {"type": "enabled", "budget_tokens": budget},
            })))
            .unwrap();
            assert_eq!(oai["reasoning_effort"], want, "budget {budget}");
            assert_eq!(oai["thinking"], json!({"type": "enabled", "budget_tokens": budget}));
        }

        let oai = anthropic_to_openai(&base(json!({
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"effort": "high"},
        })))
        .unwrap();
        assert_eq!(oai["reasoning_effort"], "high", "explicit effort beats budget heuristic");

        let schema = json!({"type": "object", "properties": {"answer": {"type": "string"}}});
        let oai = anthropic_to_openai(&base(json!({
            "output_config": {"format": {"type": "json_schema", "schema": schema.clone()}},
        })))
        .unwrap();
        assert_eq!(
            oai["response_format"],
            json!({"type": "json_schema", "json_schema": {"name": "output", "schema": schema}})
        );
        for kind in ["json_object", "text"] {
            let oai = anthropic_to_openai(&base(json!({
                "output_config": {"format": {"type": kind}},
            })))
            .unwrap();
            assert_eq!(oai["response_format"], json!({"type": kind}));
        }
        let oai = anthropic_to_openai(&base(json!({
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        })))
        .unwrap();
        let p = prepare(&cfg(), &oai).unwrap();
        assert!(p.prompt.contains("## Response Format:") && p.prompt.contains("\"answer\""), "{}", p.prompt);

        assert!(anthropic_to_openai(&base(json!({"output_config": {"effort": 5}}))).is_err());
        assert!(anthropic_to_openai(&base(json!({"output_config": {"format": {"type": "xml"}}}))).is_err());
        assert!(anthropic_to_openai(&base(json!({"output_config": {"format": {"type": "json_schema"}}}))).is_err());

        let p = prepare(&cfg(), &anthropic_to_openai(&base(json!({"thinking": {"type": "adaptive"}}))).unwrap()).unwrap();
        assert_eq!(p.mode, ThinkingMode::Thinking);
    }

    #[test]
    fn request_translation_tool_results_errors_images_documents_and_prefill() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "is_error": true, "content": "boom"},
            ]}],
        }))
        .unwrap();
        assert_eq!(oai["messages"][0], json!({"role": "tool", "tool_call_id": "call_1", "content": "[Tool Error]\nboom"}));

        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_2", "content": [
                    {"type": "text", "text": "see image"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                ]},
            ]}],
        }))
        .unwrap();
        assert_eq!(
            oai["messages"][0],
            json!({"role": "tool", "tool_call_id": "call_2", "content": [
                {"type": "text", "text": "see image"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            ]})
        );

        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_3", "is_error": true, "content": [
                    {"type": "text", "text": "failed"},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}},
                ]},
            ]}],
        }))
        .unwrap();
        assert_eq!(
            oai["messages"][0]["content"],
            json!([
                {"type": "text", "text": "[Tool Error]\n"},
                {"type": "text", "text": "failed"},
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
            ])
        );

        // base64 image with missing/empty data is rejected before it becomes a broken data URL
        for data in [json!(""), json!(null), json!(5)] {
            let r = json!({
                "max_tokens": 8,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                ]}],
            });
            let err = anthropic_to_openai(&r).unwrap_err();
            assert!(err.contains("base64") && err.contains("data"), "{err}");
        }
        let r = json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png"}},
            ]}],
        });
        assert!(anthropic_to_openai(&r).is_err());

        // document and content blocks are flattened to text instead of rejected
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 32,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "text", "data": "document body"}},
                {"type": "document", "source": {"type": "content", "content": [
                    {"type": "text", "text": "content source"},
                ]}},
                {"type": "content", "content": [{"type": "text", "text": "content block"}]},
            ]}],
        }))
        .unwrap();
        assert_eq!(oai["messages"][0]["content"], "document body\n\ncontent source\n\ncontent block");

        let oai = anthropic_to_openai(&json!({
            "max_tokens": 32,
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "Answer:"},
            ],
        }))
        .unwrap();
        let last = oai["messages"].as_array().unwrap().last().unwrap();
        assert_eq!(last["role"], "assistant");
        assert_eq!(last["wo_eos"], json!(true));
    }

    #[test]
    fn request_translation_versioned_tools_and_namespaces() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "bash_20250124", "name": "bash"},
                {"type": "text_editor_20250124", "name": "str_replace_based_edit_tool"},
                {"type": "str_replace_editor", "name": "str_replace_editor"},
                {"type": "web_search_20250305", "name": "web_search"},
                {"type": "code_execution_20250522", "name": "code_execution"},
                {"type": "web_search_20250305", "name": "web_search_with_schema", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}},
                {"name": "deferred", "defer_loading": true, "input_schema": {"type": "object"}},
                {"name": "mcp::read_file", "description": "read", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
            ],
        }))
        .unwrap();
        let tools = oai["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            vec!["bash", "str_replace_based_edit_tool", "str_replace_editor", "web_search_with_schema", "deferred", "mcp::read_file"]
        );
        assert_eq!(
            tools[0]["function"]["parameters"],
            json!({"type": "object", "properties": {"command": {"type": "string"}, "restart": {"type": "boolean"}}})
        );
        let editor_schema = json!({
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "path": {"type": "string"},
                "old_str": {"type": "string"},
                "new_str": {"type": "string"},
                "file_text": {"type": "string"},
                "insert_line": {"type": "integer"},
                "view_range": {"type": "array", "items": {"type": "integer"}}
            }
        });
        assert_eq!(tools[1]["function"]["parameters"], editor_schema);
        assert_eq!(tools[2]["function"]["parameters"], editor_schema);
        assert_eq!(
            tools[3]["function"]["parameters"],
            json!({"type": "object", "properties": {"query": {"type": "string"}}})
        );
        assert_eq!(tools[4]["function"]["name"], "deferred");
        assert_eq!(tools[5]["function"]["name"], "mcp::read_file");
        let p = prepare(&cfg(), &oai).unwrap();
        assert!(p.tools && p.prompt.contains("mcp::read_file"), "{}", p.prompt);
    }

    #[test]
    fn parse_tool_input_only_accepts_json_objects() {
        assert_eq!(parse_tool_input(r#"{"a":1}"#), json!({"a": 1}));
        for bad in ["[1,2]", "null", "\"text\"", "42", "true", "not json", ""] {
            assert_eq!(parse_tool_input(bad), json!({}), "input {bad:?}");
        }
    }

    #[tokio::test]
    async fn anthropic_error_mapping_http_429_and_503_paths() {
        for (status, want) in [
            (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            (StatusCode::BAD_REQUEST, "invalid_request_error"),
            (StatusCode::UNAUTHORIZED, "authentication_error"),
            (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large"),
            (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
        ] {
            let resp = anthropic_api_error(ApiError(status, "ignored".into(), "boom".into()));
            assert_eq!(resp.status(), status);
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v, json!({"type": "error", "error": {"type": want, "message": "boom"}}), "{status}");
        }

        // 429 from the image-rows budget is Anthropic-shaped, including Retry-After
        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.vision_addr = Some("127.0.0.1:18950".into());
        c.max_image_rows_in_flight = 1;
        let path = std::env::temp_dir().join(format!("dsfront-ant-img-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(c, tok.clone(), crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let image_body = json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
            ]}],
        })
        .to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&image_body)).await;
        assert_eq!(st, 429, "{resp}");
        assert_eq!(h.get("retry-after").map(String::as_str), Some("5"));
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("image work in flight"));

        // count_tokens estimates more than the single placeholder token for an image
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &json_hdr, Some(&image_body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert!(v["input_tokens"].as_u64().unwrap() > 512, "{resp}");

        // 503 from the gate is overloaded_error with Retry-After
        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.hold = std::time::Duration::from_millis(50);
        let path = std::env::temp_dir().join(format!("dsfront-ant-503-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(c, tok, crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;
        let body = json!({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 503, "{resp}");
        assert!(h.contains_key("retry-after"));
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "overloaded_error");

        // a waiting stream gets the same mapped type as an SSE error event
        let body = json!({"max_tokens": 8, "stream": true, "messages": [{"role": "user", "content": "hi"}]}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        assert!(h["content-type"].starts_with("text/event-stream"));
        let err_event = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v["type"] == "error")
            .expect("SSE error event");
        assert_eq!(err_event["error"]["type"], "overloaded_error");
    }

    #[tokio::test]
    async fn pre_sse_context_overflow_returns_http_400_for_anthropic_streams() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let body = json!({
            "max_tokens": 8,
            "stream": true,
            "messages": [{"role": "user", "content": "x".repeat(9000)}],
        })
        .to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        assert!(h["content-type"].starts_with("application/json"), "{h:?}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("context"), "{resp}");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stop_sequence_and_streaming_cached_usage_reporting() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        let body = json!({
            "max_tokens": 64,
            "stop_sequences": ["Mock"],
            "messages": [{"role": "user", "content": "stop here"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["stop_reason"], "stop_sequence");
        assert_eq!(v["stop_sequence"], "Mock");

        let body = json!({
            "max_tokens": 64,
            "stream": true,
            "stop_sequences": ["Mock"],
            "messages": [{"role": "user", "content": "stop here"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let vals: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let msg_delta = vals.iter().find(|v| v["type"] == "message_delta").expect("message_delta");
        assert_eq!(msg_delta["delta"]["stop_reason"], "stop_sequence");
        assert_eq!(msg_delta["delta"]["stop_sequence"], "Mock");

        // cache usage: first request seeds a session, second reports cached prompt tokens
        let body = json!({"max_tokens": 64, "messages": [{"role": "user", "content": "cache me please"}]}).to_string();
        let (st, _, cnt) = http_req(srv.addr, "POST", "/v1/messages/count_tokens", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{cnt}");
        let n = serde_json::from_str::<Value>(&cnt).unwrap()["input_tokens"].as_u64().unwrap();
        let stream_body = json!({
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "cache me please"}],
        })
        .to_string();
        let parse_usage = |body: &str| -> (Value, Value) {
            let vals: Vec<Value> = body
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<Value>(d).ok())
                .collect();
            let ms = vals.iter().find(|v| v["type"] == "message_start").expect("message_start");
            let md = vals.iter().find(|v| v["type"] == "message_delta").expect("message_delta");
            (ms["message"]["usage"].clone(), md["usage"].clone())
        };
        let (st, _, first) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&stream_body)).await;
        assert_eq!(st, 200, "{first}");
        let _ = parse_usage(&first);
        let (st, _, second) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&stream_body)).await;
        assert_eq!(st, 200, "{second}");
        let (start_usage, delta_usage) = parse_usage(&second);
        let start_in = start_usage["input_tokens"].as_u64().unwrap();
        let start_cache = start_usage["cache_read_input_tokens"].as_u64().unwrap();
        assert!(start_cache > 0, "message_start cache_read: {start_usage}");
        assert_eq!(start_in + start_cache, n);
        assert_eq!(start_usage["cache_creation_input_tokens"], 0);
        let delta_in = delta_usage["input_tokens"].as_u64().unwrap();
        let delta_cache = delta_usage["cache_read_input_tokens"].as_u64().unwrap();
        assert!(delta_cache > 0, "message_delta cache_read: {delta_usage}");
        assert_eq!(delta_in + delta_cache, n);
        assert_eq!(delta_usage["cache_creation_input_tokens"], 0);

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn mcp_tool_names_stay_verbatim_under_namespace_encoding() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let mut c = cfg();
        c.encoding = crate::encoding::Encoding::V41_1017;
        let app = App::new(c, tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let tools = json!([{
            "name": "mcp::read_file",
            "description": "read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }]);

        let body = json!({
            "max_tokens": 256,
            "tools": tools.clone(),
            "messages": [{"role": "user", "content": "MOCK_TOOL mcp::read_file {\"path\": \"/tmp/x\"}"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let tool = v["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("tool_use block");
        assert_eq!(tool["name"], "mcp::read_file");
        assert_eq!(tool["input"], json!({"path": "/tmp/x"}));

        let body = json!({
            "max_tokens": 256,
            "stream": true,
            "tools": tools,
            "messages": [{"role": "user", "content": "MOCK_TOOL mcp::read_file {\"path\": \"/tmp/x\"}"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let vals: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let tool_start = vals
            .iter()
            .find(|v| v["type"] == "content_block_start" && v["content_block"]["type"] == "tool_use")
            .expect("tool_use content_block_start");
        assert_eq!(tool_start["content_block"]["name"], "mcp::read_file");
        let partial: String = vals
            .iter()
            .filter(|v| v["type"] == "content_block_delta" && v["delta"]["type"] == "input_json_delta")
            .map(|v| v["delta"]["partial_json"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(serde_json::from_str::<Value>(&partial).unwrap(), json!({"path": "/tmp/x"}));

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stale_glp_alias_returns_not_found_error_on_messages_and_count_tokens() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let body = json!({
            "model": "m-glp",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string();
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (st, _, resp) = http_req(srv.addr, "POST", path, &json_hdr, Some(&body)).await;
            assert_eq!(st, 404, "{path}: {resp}");
            let v: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(v["type"], "error", "{path}: {resp}");
            assert_eq!(v["error"]["type"], "not_found_error", "{path}: {resp}");
        }
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn prepare_tool_result_base64_image_with_vision_succeeds() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_img", "content": [
                    {"type": "text", "text": "see this"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                ]},
            ]}],
        }))
        .unwrap();
        let mut c = cfg();
        c.vision_addr = Some("127.0.0.1:18950".into());
        let p = prepare(&c, &oai).unwrap();
        assert_eq!(p.images.len(), 1);
        let err = prepare(&cfg(), &oai).err().expect("tool image without vision must fail");
        assert!(err.contains("not supported"), "{err}");
    }

    #[test]
    fn base64_text_documents_in_user_and_tool_result() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {
                    "type": "document",
                    "title": "Notes",
                    "context": "Extra context",
                    "source": {"type": "base64", "media_type": "text/plain", "data": "aGVsbG8="},
                },
                {"type": "document", "source": {"type": "content", "content": [
                    {"type": "text", "text": "see"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}},
                ]}},
            ]}],
        }))
        .unwrap();
        assert_eq!(
            oai["messages"][0]["content"],
            "[Document: Notes]\nExtra context\n\nhello\n\nsee\n\n[image omitted in document content]"
        );

        let oai = anthropic_to_openai(&json!({
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_doc", "content": [
                    {
                        "type": "document",
                        "title": "ToolDoc",
                        "context": "Tool ctx",
                        "source": {"type": "base64", "media_type": "text/plain", "data": "aGVsbG8="},
                    },
                    {"type": "document", "source": {"type": "base64", "media_type": "application/json", "data": "eyJhIjoxfQ=="}},
                ]},
            ]}],
        }))
        .unwrap();
        assert_eq!(
            oai["messages"][0],
            json!({
                "role": "tool",
                "tool_call_id": "call_doc",
                "content": "[Document: ToolDoc]\nTool ctx\n\nhello\n{\"a\":1}"
            })
        );

        let err = anthropic_to_openai(&json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGVsbG8="}},
            ]}],
        }))
        .unwrap_err();
        assert!(err.contains("unsupported binary document media_type 'application/pdf'"), "{err}");
        assert!(err.contains("pass extracted text or rendered page images"), "{err}");

        for data in ["aGVsbG8", "aGVsbG8!", "/w=="] {
            let r = json!({
                "max_tokens": 8,
                "messages": [{"role": "user", "content": [
                    {"type": "document", "source": {"type": "base64", "media_type": "text/plain", "data": data}},
                ]}],
            });
            assert!(anthropic_to_openai(&r).is_err(), "data {data:?}");
        }
    }

    #[test]
    fn deferred_web_fetch_and_tool_search_tools() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"name": "mcp_deferred", "defer_loading": true, "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"type": "web_fetch_20250910", "name": "web_fetch"},
                {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                {"type": "text_editor_20250429", "name": "text_editor"},
            ],
        }))
        .unwrap();
        let tools = oai["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(names, vec!["mcp_deferred", "text_editor"]);
        let props = tools[1]["function"]["parameters"]["properties"].as_object().unwrap();
        assert!(props.contains_key("old_str") && props.contains_key("new_str"), "{}", tools[1]);
    }

    #[test]
    fn effort_without_thinking_respects_default_and_budget_tiers() {
        let base = |extra: Value| {
            let mut r = json!({"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]});
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r
        };
        let oai = anthropic_to_openai(&base(json!({"output_config": {"effort": "high"}}))).unwrap();
        assert!(oai.get("reasoning_effort").is_none(), "{oai}");
        assert!(oai.get("thinking").is_none(), "{oai}");
        assert_eq!(prepare(&cfg(), &oai).unwrap().mode, ThinkingMode::Chat);

        let oai = anthropic_to_openai_with_default(&base(json!({"output_config": {"effort": "high"}})), true).unwrap();
        assert_eq!(oai["reasoning_effort"], "high");
        let mut c = cfg();
        c.default_thinking = true;
        assert_eq!(prepare(&c, &oai).unwrap().mode, ThinkingMode::Thinking);

        let oai = anthropic_to_openai(&base(json!({"output_config": {"effort": "none"}}))).unwrap();
        assert_eq!(oai["chat_template_kwargs"], json!({"thinking": false}));
        assert_eq!(oai["thinking"], json!({"type": "disabled"}));
        assert_eq!(prepare(&c, &oai).unwrap().mode, ThinkingMode::Chat);

        for (budget, want) in [(1, 25), (2048, 25), (2049, 50), (8192, 50), (8193, 75), (16384, 75), (16385, 100)] {
            let oai = anthropic_to_openai(&base(json!({"thinking": {"type": "enabled", "budget_tokens": budget}}))).unwrap();
            assert_eq!(oai["reasoning_effort"], json!(want), "budget {budget}");
        }
        let err = anthropic_to_openai(&base(json!({"thinking": {"type": "enabled", "budget_tokens": 0}}))).unwrap_err();
        assert_eq!(err, "thinking.budget_tokens must be >= 1");

        let schema = json!({"type": "object", "properties": {"answer": {"type": "string"}}});
        let oai = anthropic_to_openai(&base(json!({"output_format": {"type": "json_schema", "schema": schema.clone()}}))).unwrap();
        assert_eq!(
            oai["response_format"],
            json!({"type": "json_schema", "json_schema": {"name": "output", "schema": schema}})
        );
        let p = prepare(&cfg(), &oai).unwrap();
        assert!(p.prompt.contains("## Response Format:"), "{}", p.prompt);
    }

    #[test]
    fn text_and_document_blocks_join_with_blank_line() {
        let oai = anthropic_to_openai(&json!({
            "max_tokens": 32,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
                {"type": "document", "title": "Doc", "context": "Ctx", "source": {"type": "text", "data": "third"}},
            ]}],
        }))
        .unwrap();
        assert_eq!(oai["messages"][0]["content"], "first\n\nsecond\n\n[Document: Doc]\nCtx\n\nthird");
    }

    #[tokio::test]
    async fn http_validation_model_and_budget_tokens() {
        let tok = synthetic_tokenizer();
        let path = std::env::temp_dir().join(format!("dsfront-ant-validate-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(cfg(), tok, crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for model in [json!(123), json!({})] {
                let body = json!({
                    "model": model,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                })
                .to_string();
                let (st, _, resp) = http_req(srv.addr, "POST", path, &json_hdr, Some(&body)).await;
                assert_eq!(st, 400, "{path}: {resp}");
                let v: Value = serde_json::from_str(&resp).unwrap();
                assert_eq!(v["error"]["type"], "invalid_request_error");
                assert_eq!(v["error"]["message"], "model must be a string");
            }
        }
        let body = json!({
            "model": "m",
            "max_tokens": 16,
            "thinking": {"type": "enabled", "budget_tokens": 0},
            "messages": [{"role": "user", "content": "hi"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["message"], "thinking.budget_tokens must be >= 1");

        let body = json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGVsbG8="}},
            ]}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        assert!(resp.contains("unsupported binary document media_type 'application/pdf'"), "{resp}");
    }

    #[tokio::test]
    async fn streaming_mid_tool_call_premature_eos_emits_error_event() {
        use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, Tokens, VERSION};
        let tok = synthetic_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-ant-incomplete-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&sock);
        let listener = tokio::net::UnixListener::bind(&sock).unwrap();
        let tool_tok = tok.clone();
        let fake = tokio::spawn(async move {
            use tokio::io::AsyncWriteExt;
            let Ok((stream, _)) = listener.accept().await else { return };
            let (mut rd, mut wr) = stream.into_split();
            let hello = HelloEngine {
                version: VERSION,
                max_context: 8192,
                vocab_size: tool_tok.vocab_size() as u32,
                eos_id: 1,
                max_sessions: 64,
                name: "fake".into(),
            };
            if wr.write_all(&Frame::HelloEngine(hello).encode()).await.is_err() {
                return;
            }
            let submit = loop {
                match read_frame(&mut rd).await {
                    Ok(Some((ty, p))) => match Frame::decode(ty, &p, |_| 0) {
                        Ok(Frame::Hello { .. }) => continue,
                        Ok(Frame::Submit(s)) => break s,
                        _ => return,
                    },
                    _ => return,
                }
            };
            let text = "\n\n<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"edit\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">/tmp/x";
            let ids = tool_tok.encode(text);
            let _ = wr
                .write_all(&Frame::Tokens(Tokens { req_id: submit.req_id, ids, logprobs: None, top: None }).encode())
                .await;
            let done = Done {
                req_id: submit.req_id,
                reason: DoneReason::Stop,
                prompt_tokens: submit.prompt.len() as u32,
                cached_tokens: 0,
                completion_tokens: 1,
                queue_us: 0,
                prefill_us: 0,
                decode_us: 0,
                prefilled_tokens: 0,
                error: String::new(),
            };
            let _ = wr.write_all(&Frame::Done(done).encode()).await;
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
        });
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(std::time::Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let body = json!({
            "max_tokens": 128,
            "stream": true,
            "tools": [{"name": "edit", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "edit please"}],
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/messages", &json_hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let vals: Vec<Value> = resp
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .collect();
        let tool_idx = vals
            .iter()
            .position(|v| v["type"] == "content_block_start" && v["content_block"]["type"] == "tool_use")
            .unwrap_or_else(|| panic!("missing tool_use start: {resp}"));
        let err_idx = vals
            .iter()
            .position(|v| v["type"] == "error")
            .unwrap_or_else(|| panic!("missing SSE error event: {resp}"));
        assert!(err_idx > tool_idx);
        assert_eq!(vals[err_idx]["error"]["type"], "api_error");
        assert_eq!(vals[err_idx]["error"]["message"], "tool call generation ended before completion");
        assert!(vals.iter().any(|v| v["type"] == "content_block_stop"), "{resp}");
        assert!(!vals.iter().any(|v| {
            v["type"] == "message_delta"
                && matches!(v["delta"]["stop_reason"].as_str(), Some("end_turn" | "tool_use"))
        }));
        fake.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
