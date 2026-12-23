//! Port of the publisher's DeepSeek-V4.1 chat encoding (`encoding/encoding.py`), text only.
//! A derivative of that MIT-licensed code (Copyright (c) 2023 DeepSeek, `ref/LICENSE-deepseek`; the
//! root `NOTICE`).
//!
//! Messages stay as JSON values (OpenAI chat format) and every function mirrors its Python
//! counterpart, including the quirks: Python truthiness (`content or ""`), `str()` of non-string
//! values formatted into templates, `json.dumps`/`json.loads` behaviour for tool schemas and
//! arguments (pyjson.rs), and an error wherever the Python raises. `dsfront enccheck` compares it
//! byte for byte with encoding.py over cases from tools/gen_encoding_cases.py.
//!
//! The parse side has the reference's strict parser and `StreamParser`, an incremental version for
//! streamed output that falls back to plain content where the strict one would raise.

use crate::pyjson::{dumps as to_json, py_str, truthy};
use serde_json::{json, Map, Value};
use std::borrow::Cow;

pub const BOS: &str = "<｜begin▁of▁sentence｜>";
pub const EOS: &str = "<｜end▁of▁sentence｜>";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "｜DSML｜";
pub const USER_SP: &str = "<｜User｜>";
pub const ASSISTANT_SP: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_SP: &str = "<｜latest_reminder｜>";
pub const SYSTEM_SP: &str = "<｜System｜>";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// encoding.py's REASONING_EFFORT_MAPPINGS and default.
pub const EFFORT_NAMES: [(&str, i64); 4] = [("low", 25), ("high", 50), ("xhigh", 75), ("max", 100)];
/// DeepSeek-V4.1-Flash-1017's encoding.py: no "xhigh", and each name one step up.
pub const EFFORT_NAMES_1017: [(&str, i64); 3] = [("low", 50), ("high", 75), ("max", 100)];
pub const DEFAULT_EFFORT_NAME: &str = "high";

/// Which publisher's encoding.py the port follows. All are the V4.1 format:
/// - `V41`: original `DeepSeek-V4.1-Flash`
/// - `V41_1017`: `DeepSeek-V4.1-Flash-1017` (tool namespaces, tool-result-only turns, updated effort tiers)
/// - `V41_1214`: `DeepSeek-V4.1-Flash-1214` (same format as 1017, plus `tokenize_prompt` control-token
///   boundaries so special-token spellings in user text / tool results tokenize as ordinary text)
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Encoding {
    /// `deepseek-ai/DeepSeek-V4.1-Flash` @ fb2764a5 (ref/encoding), and its uncensored variant.
    #[default]
    V41,
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ 1bae0e10 (ref/encoding-1017).
    V41_1017,
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ 8108c1f4 (`tokenize_prompt` control-token boundaries).
    V41_1214,
}

impl Encoding {
    pub fn parse(s: &str) -> Result<Self, EncodeError> {
        match s {
            "v4.1" | "v41" => Ok(Encoding::V41),
            "1017" | "v4.1-1017" => Ok(Encoding::V41_1017),
            "1214" | "v4.1-1214" => Ok(Encoding::V41_1214),
            _ => Err(err(format!("unknown encoding `{s}`: v4.1, 1017, or 1214"))),
        }
    }

    pub fn is_1017_plus(self) -> bool {
        matches!(self, Encoding::V41_1017 | Encoding::V41_1214)
    }

    fn effort_names(self) -> &'static [(&'static str, i64)] {
        match self {
            Encoding::V41 => &EFFORT_NAMES,
            Encoding::V41_1017 | Encoding::V41_1214 => &EFFORT_NAMES_1017,
        }
    }
}

/// Rendered prompt text together with optional template control-token byte spans.
/// `special_spans` is `Some` for `Encoding::V41_1214` (matching 1214's `tokenize_prompt`),
/// and `None` for `V41`/`V41_1017` (which tokenize flat `text` with all added tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub text: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
}

impl EncodedPrompt {
    pub fn flat(text: String) -> Self {
        EncodedPrompt { text, special_spans: None }
    }
}

const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

struct PromptBuf {
    text: String,
    spans: Vec<(usize, usize)>,
    track_spans: bool,
}

impl PromptBuf {
    fn new(track_spans: bool) -> Self {
        PromptBuf { text: String::new(), spans: Vec::new(), track_spans }
    }

    fn push_plain(&mut self, s: &str) {
        self.text.push_str(s);
    }

    fn push_special(&mut self, s: &str) {
        if !s.is_empty() {
            let start = self.text.len();
            self.text.push_str(s);
            if self.track_spans {
                self.spans.push((start, self.text.len()));
            }
        }
    }

    /// Port of 1214 `encoding.py`'s `_assistant_content`: marks only the 8 grounding tokens
    /// as special spans within assistant content, reasoning, and tool parameter keys/values.
    fn push_assistant(&mut self, s: &str) {
        let base = self.text.len();
        self.text.push_str(s);
        if !self.track_spans {
            return;
        }
        // Every grounding token starts with the common marker below. Scanning for that marker
        // first keeps the scan strictly linear even for large assistant messages.
        const MARKER: &str = "<｜";
        let mut i = 0;
        while let Some(rel) = s[i..].find(MARKER) {
            let pos = i + rel;
            let rest = &s[pos..];
            let mut matched: Option<&str> = None;
            for tok in GROUNDING_TOKENS {
                if rest.starts_with(tok) {
                    matched = Some(tok);
                    break;
                }
            }
            match matched {
                Some(tok) => {
                    self.spans.push((base + pos, base + pos + tok.len()));
                    i = pos + tok.len();
                }
                None => i = pos + MARKER.len(),
            }
        }
    }

    fn push_buf(&mut self, other: &PromptBuf) {
        let off = self.text.len();
        self.text.push_str(&other.text);
        self.spans.extend(other.spans.iter().map(|&(a, b)| (a + off, b + off)));
    }
}

const TOOL_CALLS_BLOCK: &str = " calls";
const TOOL_CALL_TAG: &str = " invoke";
const TOOL_PARAM_TAG: &str = " parameter";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

impl ThinkingMode {
    pub fn parse(s: &str) -> Result<Self, EncodeError> {
        match s {
            "chat" => Ok(ThinkingMode::Chat),
            "thinking" => Ok(ThinkingMode::Thinking),
            _ => Err(err(format!("Invalid thinking_mode `{s}`"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EncodeError(pub String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err(s: impl Into<String>) -> EncodeError {
    EncodeError(s.into())
}

pub struct EncodeOptions<'a> {
    pub thinking_mode: ThinkingMode,
    pub context: Option<&'a [Value]>,
    pub drop_thinking: bool,
    pub add_default_bos_token: bool,
    /// An int in [1, 100] or one of the encoding's effort names; None (or JSON null) means the default.
    pub reasoning_effort: Option<&'a Value>,
    pub encoding: Encoding,
}

impl<'a> EncodeOptions<'a> {
    pub fn new(thinking_mode: ThinkingMode) -> Self {
        EncodeOptions {
            thinking_mode,
            context: None,
            drop_thinking: true,
            add_default_bos_token: true,
            reasoning_effort: None,
            encoding: Encoding::V41,
        }
    }
}

// ------------------------------------------------------------------ small helpers

fn get<'v>(m: &'v Value, k: &str) -> Option<&'v Value> {
    m.as_object().and_then(|o| o.get(k))
}

fn get_str<'v>(m: &'v Value, k: &str) -> Option<&'v str> {
    get(m, k).and_then(Value::as_str)
}

fn role(m: &Value) -> Option<&str> {
    get_str(m, "role")
}

/// Python `x or ""` followed by formatting into a template.
fn or_empty<'a>(v: Option<&'a Value>) -> Cow<'a, str> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => Cow::Borrowed(s.as_str()),
        Some(v) if truthy(Some(v)) => Cow::Owned(py_str(v)),
        _ => Cow::Borrowed(""),
    }
}

fn obj_mut(m: &mut Value) -> &mut Map<String, Value> {
    m.as_object_mut().expect("message is an object")
}

fn is_task_set(m: &Value) -> bool {
    !matches!(get(m, "task"), None | Some(Value::Null))
}

// ------------------------------------------------------------------ OpenAI-format conversions

/// Python None: absent or JSON null.
fn py_none(v: Option<&Value>) -> bool {
    matches!(v, None | Some(Value::Null))
}

/// Python `"::" in x` for a namespace: a substring of a str, a key of a dict, an item of a list.
fn py_contains_sep(v: &Value) -> Result<bool, EncodeError> {
    match v {
        Value::String(s) => Ok(s.contains("::")),
        Value::Object(o) => Ok(o.contains_key("::")),
        Value::Array(a) => Ok(a.iter().any(|x| x.as_str() == Some("::"))),
        _ => Err(err("TypeError: argument of type is not iterable")),
    }
}

/// encoding.py (1017) _split_tool_name: `namespace::name` into its parts, checking an explicit namespace
/// against the prefix. The namespace comes back as given (None, or any value) unless the name carries one.
fn split_tool_name(name: Option<&Value>, namespace: Option<&Value>) -> Result<(Option<Value>, String), EncodeError> {
    let name = match name {
        None => return Err(err("KeyError: 'name'")),
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(err("AttributeError: tool name has no attribute 'partition'")),
    };
    let mut namespace = if py_none(namespace) { None } else { namespace.cloned() };
    let mut name = name.to_string();
    if let Some((prefix, bare)) = name.split_once("::") {
        if !(namespace.is_none() || namespace.as_ref().and_then(Value::as_str) == Some(prefix)) {
            return Err(err(format!("Conflicting tool namespaces: {} != {prefix}", py_str(namespace.as_ref().unwrap()))));
        }
        let (p, b) = (prefix.to_string(), bare.to_string());
        namespace = Some(Value::String(p));
        name = b;
    }
    if name.contains("::") {
        return Err(err(format!("Tool name must not contain '::': {name}")));
    }
    if let Some(ns) = &namespace {
        if py_contains_sep(ns)? {
            return Err(err(format!("Tool namespace must not contain '::': {}", py_str(ns))));
        }
    }
    Ok((namespace, name))
}

/// encoding.py (1017) _tool_name_for_encoding: the name as the prompt writes it, `namespace::name` or
/// `name`; a namespace object stands for its "name".
fn tool_name_for_encoding(tool: &Value) -> Result<String, EncodeError> {
    let ns = match get(tool, "namespace") {
        Some(Value::Object(o)) => Some(o.get("name").ok_or_else(|| err("KeyError: 'name'"))?),
        other => other,
    };
    let (ns, name) = split_tool_name(get(tool, "name"), ns)?;
    Ok(match ns {
        None => name,
        Some(ns) => format!("{}::{name}", py_str(&ns)),
    })
}

/// The name of a tool call the model wrote, for the API. 1017's decode_dsml_to_arguments splits
/// `namespace::name`, and its tool_calls_to_openai_format puts the namespace beside the function; a name
/// with a second `::`, which it refuses, is reported as written. V4.1 reports every name as written.
pub fn api_tool_name(enc: Encoding, name: &str) -> (Option<&str>, &str) {
    if enc.is_1017_plus() {
        if let Some((ns, bare)) = name.split_once("::") {
            if !bare.contains("::") {
                return (Some(ns), bare);
            }
        }
    }
    (None, name)
}

fn tools_from_openai_format(tools: &Value, enc: Encoding) -> Result<Vec<Value>, EncodeError> {
    let arr = tools.as_array().ok_or_else(|| err("tools must be a list"))?;
    if enc == Encoding::V41 {
        return arr.iter().map(|t| get(t, "function").cloned().ok_or_else(|| err("KeyError: 'function'"))).collect();
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let t = t.as_object().ok_or_else(|| err("AttributeError: tool is not an object"))?;
        let mut f = match t.get("function") {
            None => return Err(err("KeyError: 'function'")),
            Some(Value::Object(f)) => f.clone(),
            Some(_) => return Err(err("TypeError: tool function is not a dict")),
        };
        if !py_none(t.get("namespace")) {
            f.insert("namespace".into(), t["namespace"].clone());
        }
        let name = tool_name_for_encoding(&Value::Object(f.clone()))?;
        f.insert("name".into(), Value::String(name));
        if let Some(Value::Object(ns)) = f.shift_remove("namespace") {
            if truthy(ns.get("description")) {
                let nd = ns["description"].as_str().ok_or_else(|| err("TypeError: namespace description is not a str"))?;
                let fd = match f.get("description") {
                    d if !truthy(d) => "",
                    Some(Value::String(s)) => s.as_str(),
                    Some(_) => return Err(err("TypeError: tool description is not a str")),
                    None => unreachable!(),
                };
                let d = format!("{nd}\n{fd}");
                f.insert("description".into(), Value::String(d));
            }
        }
        out.push(Value::Object(f));
    }
    Ok(out)
}

/// (name, arguments) per call. Under 1017 the name is the one the prompt writes, namespace included.
fn tool_calls_from_openai_format(tcs: &Value, enc: Encoding) -> Result<Vec<(Value, Value)>, EncodeError> {
    let arr = tcs.as_array().ok_or_else(|| err("tool_calls must be a list"))?;
    arr.iter()
        .map(|tc| {
            let f = get(tc, "function").ok_or_else(|| err("KeyError: 'function'"))?;
            if enc == Encoding::V41 {
                let name = get(f, "name").cloned().ok_or_else(|| err("KeyError: 'name'"))?;
                let args = get(f, "arguments").cloned().ok_or_else(|| err("KeyError: 'arguments'"))?;
                return Ok((name, args));
            }
            if !f.is_object() {
                return Err(err("TypeError: tool call function is not a dict"));
            }
            // `tool_call.get("namespace") or function.get("namespace")`
            let ns = get(tc, "namespace").filter(|v| truthy(Some(v))).or_else(|| get(f, "namespace"));
            let (ns, name) = split_tool_name(get(f, "name"), ns)?;
            let args = get(f, "arguments").cloned().ok_or_else(|| err("KeyError: 'arguments'"))?;
            let mut call = json!({"name": name});
            if let Some(ns) = ns {
                call["namespace"] = ns;
            }
            Ok((Value::String(tool_name_for_encoding(&call)?), args))
        })
        .collect()
}

pub fn tool_calls_to_openai_format(calls: &[(String, String)]) -> Vec<Value> {
    calls
        .iter()
        .map(|(name, args)| json!({"type": "function", "function": {"name": name, "arguments": args}}))
        .collect()
}

/// encoding.py decode_dsml_to_arguments: rebuild a JSON arguments string from DSML parameters.
fn decode_dsml_to_arguments(args: &[(String, String, String)]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|(k, v, is_str)| {
            let value = if is_str == "true" { to_json(&Value::String(v.clone())) } else { v.clone() };
            format!("{}: {}", to_json(&Value::String(k.clone())), value)
        })
        .collect();
    format!("{{{}}}", parts.join(", "))
}

/// Replace Python literals (`True`/`False`/`None`) with their JSON spellings only outside
/// double-quoted JSON strings and only on whole-word boundaries, so string values and keys such as
/// `"True Story"`, `"FalseAlarm"`, or `"isNone"` are left untouched.
fn replace_python_literals_outside_strings(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    let is_word_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    while i < s.len() {
        let b = bytes[i];
        let ch_len = s[i..].chars().next().unwrap().len_utf8();
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            out.push_str(&s[i..i + ch_len]);
            i += ch_len;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        let prev_is_word = i > 0 && is_word_byte(bytes[i - 1]);
        if !prev_is_word {
            let rest = &s[i..];
            let mut replaced = None;
            for (kw, rep) in [("True", "true"), ("False", "false"), ("None", "null")] {
                if rest.starts_with(kw) {
                    let after = i + kw.len();
                    let next_is_word = after < bytes.len() && is_word_byte(bytes[after]);
                    if !next_is_word {
                        replaced = Some((rep, after));
                    }
                    break;
                }
            }
            if let Some((rep, after)) = replaced {
                out.push_str(rep);
                i = after;
                continue;
            }
        }
        out.push_str(&s[i..i + ch_len]);
        i += ch_len;
    }
    out
}

/// Normalize a `string="false"` DSML parameter value into syntactically valid JSON. Valid JSON is
/// kept verbatim; Python literals (`True`/`False`/`None`) are translated; anything else (or empty)
/// falls back to a JSON string so streamed tool arguments can always be parsed.
fn normalize_arg_value(raw: &str) -> String {
    let trimmed = raw.trim();
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return raw.to_string();
    }
    let normalized = replace_python_literals_outside_strings(trimmed);
    if !normalized.is_empty() && serde_json::from_str::<Value>(&normalized).is_ok() {
        return normalized;
    }
    serde_json::to_string(raw).unwrap_or_else(|_| String::from("\"\""))
}

/// Streaming variant of decode_dsml_to_arguments: like the reference format for valid JSON values,
/// but never emits invalid JSON for `string="false"` parameters.
fn decode_dsml_to_arguments_lenient(args: &[(String, String, String)]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|(k, v, is_str)| {
            let value = if is_str == "true" { to_json(&Value::String(v.clone())) } else { normalize_arg_value(v) };
            format!("{}: {}", to_json(&Value::String(k.clone())), value)
        })
        .collect();
    format!("{{{}}}", parts.join(", "))
}

// ------------------------------------------------------------------ preprocessing

/// encoding.py merge_tool_messages. Under 1017 a tool message's content blocks are its result when
/// its content is not a string, and a user message's list content is its blocks.
pub fn merge_tool_messages(messages: &[Value], enc: Encoding) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::new();
    for msg in messages {
        match role(msg) {
            Some("tool") => {
                let mut content = get(msg, "content").cloned().unwrap_or(json!(""));
                if enc.is_1017_plus()
                    && truthy(get(msg, "content_blocks"))
                    && !matches!(get(msg, "content"), Some(Value::String(_)))
                {
                    content = get(msg, "content_blocks").unwrap().clone();
                }
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": get(msg, "tool_call_id").cloned().unwrap_or(json!("")),
                    "content": content,
                });
                let last_is_merged_user = merged
                    .last()
                    .map_or(false, |m| role(m) == Some("user") && get(m, "content_blocks").is_some());
                if last_is_merged_user {
                    if let Some(Value::Array(b)) = obj_mut(merged.last_mut().unwrap()).get_mut("content_blocks") {
                        b.push(block);
                    }
                } else {
                    merged.push(json!({"role": "user", "content_blocks": [block]}));
                }
            }
            Some("user") => {
                let extend = merged.last().map_or(false, |m| {
                    role(m) == Some("user") && get(m, "content_blocks").is_some() && !is_task_set(m)
                });
                if extend {
                    let blocks = match get(msg, "content_blocks") {
                        None | Some(Value::Null) => match get(msg, "content") {
                            Some(Value::Array(_)) if enc.is_1017_plus() => get(msg, "content").unwrap().clone(),
                            c => json!([{"type": "text", "text": c.cloned().unwrap_or(json!(""))}]),
                        },
                        Some(b) => b.clone(),
                    };
                    if let (Some(Value::Array(dst)), Value::Array(src)) =
                        (obj_mut(merged.last_mut().unwrap()).get_mut("content_blocks"), blocks)
                    {
                        dst.extend(src);
                    }
                } else if matches!(get(msg, "content_blocks"), Some(b) if !b.is_null()) {
                    merged.push(msg.clone());
                } else {
                    let blocks = match get(msg, "content") {
                        Some(Value::Array(_)) if enc.is_1017_plus() => get(msg, "content").unwrap().clone(),
                        c => json!([{"type": "text", "text": c.cloned().unwrap_or(json!(""))}]),
                    };
                    let mut m = msg.clone();
                    obj_mut(&mut m).insert("content_blocks".into(), blocks);
                    merged.push(m);
                }
            }
            _ => merged.push(msg.clone()),
        }
    }
    merged
}

/// encoding.py sort_tool_results_by_call_order (in place).
pub fn sort_tool_results_by_call_order(messages: &mut [Value]) {
    let mut order: Vec<(String, usize)> = Vec::new();
    for msg in messages.iter_mut() {
        let r = role(msg).map(str::to_string);
        if r.as_deref() == Some("assistant") && truthy(get(msg, "tool_calls")) {
            order.clear();
            if let Some(tcs) = get(msg, "tool_calls").and_then(Value::as_array) {
                for (idx, tc) in tcs.iter().enumerate() {
                    let id = get(tc, "id");
                    let id = if truthy(id) {
                        id.cloned()
                    } else {
                        Some(get(tc, "function").and_then(|f| get(f, "id")).cloned().unwrap_or(json!("")))
                    };
                    if let Some(id) = id {
                        if truthy(Some(&id)) {
                            let key = to_json(&id);
                            if let Some(e) = order.iter_mut().find(|(k, _)| *k == key) {
                                e.1 = idx;
                            } else {
                                order.push((key, idx));
                            }
                        }
                    }
                }
            }
        } else if r.as_deref() == Some("user") && truthy(get(msg, "content_blocks")) {
            let blocks_ref = match get(msg, "content_blocks").and_then(Value::as_array) {
                Some(b) => b,
                None => continue,
            };
            let is_tr = |b: &Value| get_str(b, "type") == Some("tool_result");
            let n_tool = blocks_ref.iter().filter(|b| is_tr(b)).count();
            if n_tool > 1 && !order.is_empty() {
                let blocks = blocks_ref.clone();
                let mut tool_blocks: Vec<Value> = blocks.iter().filter(|b| is_tr(b)).cloned().collect();
                let key_of = |b: &Value| {
                    let id = to_json(get(b, "tool_use_id").unwrap_or(&json!("")));
                    order.iter().find(|(k, _)| *k == id).map_or(0, |(_, i)| *i)
                };
                tool_blocks.sort_by_key(|b| key_of(b)); // stable, like Python's sorted
                let mut it = tool_blocks.into_iter();
                let new_blocks: Vec<Value> =
                    blocks.into_iter().map(|b| if is_tr(&b) { it.next().unwrap() } else { b }).collect();
                obj_mut(msg).insert("content_blocks".into(), Value::Array(new_blocks));
            }
        }
    }
}

fn is_image_block(b: &Value) -> bool {
    matches!(get_str(b, "type"), Some("image") | Some("image_url"))
}

fn extract_image_owned(mut b: Value) -> Result<Value, EncodeError> {
    let mut rec = Map::new();
    rec.insert("type".into(), json!("image"));
    if get_str(&b, "type") == Some("image_url") {
        let url = match b.as_object_mut().and_then(|o| o.shift_remove("image_url")) {
            Some(Value::String(s)) => Value::String(s),
            Some(v) if truthy(Some(&v)) => match v {
                Value::Object(mut o) => o.shift_remove("url").unwrap_or_else(|| json!("")),
                _ => json!(""),
            },
            _ => json!(""),
        };
        rec.insert("url".into(), url);
    } else if let Some(o) = b.as_object_mut() {
        for k in ["source", "url", "data"] {
            if let Some(v) = o.shift_remove(k) {
                rec.insert(k.into(), v);
            }
        }
    }
    if !["source", "url", "data"].iter().any(|k| truthy(rec.get(*k))) {
        return Err(err("Image block does not contain a valid source"));
    }
    Ok(Value::Object(rec))
}

fn process_image_blocks_owned(blocks: Vec<Value>) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let mut new_blocks = Vec::with_capacity(blocks.len());
    let mut images = Vec::new();
    for mut block in blocks {
        if !block.is_object() {
            new_blocks.push(block);
            continue;
        }
        if is_image_block(&block) {
            new_blocks.push(json!({"type": "text", "text": IMAGE_PLACEHOLDER, "_special_image": true}));
            images.push(extract_image_owned(block)?);
        } else if get_str(&block, "type") == Some("tool_result") && get(&block, "content").map_or(false, Value::is_array) {
            let inner = match block.as_object_mut().unwrap().get_mut("content").map(std::mem::take) {
                Some(Value::Array(a)) => a,
                _ => unreachable!(),
            };
            let (nb, nested) = process_image_blocks_owned(inner)?;
            if let Some(slot) = block.as_object_mut().and_then(|o| o.get_mut("content")) {
                *slot = Value::Array(nb);
            }
            new_blocks.push(block);
            images.extend(nested);
        } else if get_str(&block, "type") == Some("text") {
            let text = or_empty(get(&block, "text"));
            if text.contains(IMAGE_PLACEHOLDER) {
                return Err(err("Text block contains the image placeholder. Images should be separate content blocks."));
            }
            if let Some(o) = block.as_object_mut() {
                o.shift_remove("_special_image");
            }
            new_blocks.push(block);
        } else {
            new_blocks.push(block);
        }
    }
    Ok((new_blocks, images))
}

/// The image placeholder typed as ordinary text (a doc, a log, an error message quoted back) is not an
/// image slot. Rewrite it with ASCII bars in every string of a request, so it tokenises as plain text and
/// the request is served; the reference encoder rejects such requests. Image parts are unaffected: their
/// placeholder is inserted later, by process_image_blocks.
pub fn neutralize_image_placeholder(v: &mut Value) {
    match v {
        Value::String(s) => {
            if s.contains(IMAGE_PLACEHOLDER) {
                *s = s.replace(IMAGE_PLACEHOLDER, "<|deepseek_image|>");
            }
        }
        Value::Array(a) => a.iter_mut().for_each(neutralize_image_placeholder),
        Value::Object(o) => o.values_mut().for_each(neutralize_image_placeholder),
        _ => {}
    }
}

fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), EncodeError> {
    if let Some(Value::String(c)) = get(msg, "content") {
        if c.contains(IMAGE_PLACEHOLDER) {
            return Err(err("Message content contains the image special token."));
        }
    }
    if let Some(Value::String(c)) = get(msg, "reasoning_content") {
        if c.contains(IMAGE_PLACEHOLDER) {
            return Err(err("reasoning_content contains the image special token"));
        }
    }
    Ok(())
}

fn process_image_messages_owned(messages: Vec<Value>) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    let mut processed = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    for mut msg in messages {
        if !msg.is_object() {
            return Err(err("message must be an object"));
        }
        validate_no_image_sp_tokens(&msg)?;
        if get(&msg, "content").map_or(false, Value::is_array) && get(&msg, "content_blocks").is_none() {
            let c = obj_mut(&mut msg).shift_remove("content").unwrap();
            obj_mut(&mut msg).insert("content_blocks".into(), c);
        }
        if truthy(get(&msg, "content_blocks")) {
            let blocks = match obj_mut(&mut msg).get_mut("content_blocks").map(std::mem::take) {
                Some(Value::Array(a)) => a,
                _ => return Err(err("content_blocks must be a list")),
            };
            let (nb, imgs) = process_image_blocks_owned(blocks)?;
            images.extend(imgs);
            let needs_content = !matches!(get(&msg, "content"), Some(Value::String(_)));
            if needs_content {
                let mut joined = String::new();
                let mut first = true;
                for b in &nb {
                    if b.is_object() && get_str(b, "type") == Some("text") {
                        if !first {
                            joined.push_str("\n\n");
                        }
                        match get(b, "text") {
                            None => {}
                            Some(Value::String(s)) => joined.push_str(s),
                            Some(_) => return Err(err("TypeError: text block text must be a string")),
                        }
                        first = false;
                    }
                }
                obj_mut(&mut msg).insert("content".into(), Value::String(joined));
            }
            if let Some(slot) = obj_mut(&mut msg).get_mut("content_blocks") {
                *slot = Value::Array(nb);
            } else {
                obj_mut(&mut msg).insert("content_blocks".into(), Value::Array(nb));
            }
        }
        processed.push(msg);
    }
    Ok((processed, images))
}

/// encoding.py process_image_messages: list content becomes content_blocks, images become placeholders.
pub fn process_image_messages(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), EncodeError> {
    process_image_messages_owned(messages.to_vec())
}

// ------------------------------------------------------------------ rendering

fn render_reasoning_effort(index: usize, mode: ThinkingMode, effort: Option<&Value>, enc: Encoding) -> Result<String, EncodeError> {
    let names = enc.effort_names();
    let budget = match effort {
        None | Some(Value::Null) => names.iter().find(|(n, _)| *n == DEFAULT_EFFORT_NAME).unwrap().1,
        Some(Value::String(s)) => names
            .iter()
            .find(|(n, _)| n == s)
            .map(|(_, b)| *b)
            .ok_or_else(|| err(format!("Invalid reasoning effort for deepseek_v41: {s}")))?,
        Some(Value::Number(n)) => {
            let t = n.to_string();
            match (t.contains(['.', 'e', 'E']), t.parse::<i64>()) {
                (false, Ok(v)) if (1..=100).contains(&v) => v,
                _ => return Err(err(format!("Invalid reasoning effort for deepseek_v41: {t}"))),
            }
        }
        Some(v) => return Err(err(format!("Invalid reasoning effort for deepseek_v41: {v}"))),
    };
    if index == 0 && mode == ThinkingMode::Thinking {
        Ok(format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ))
    } else {
        Ok(String::new())
    }
}

fn render_tools_buf(tools: &[Value]) -> PromptBuf {
    let b = TOOL_CALLS_BLOCK;
    let c = TOOL_CALL_TAG;
    let p = TOOL_PARAM_TAG;
    let mut out = PromptBuf::new(false);
    out.push_plain("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<");
    out.push_special(DSML);
    out.push_plain(b);
    out.push_plain(">\" block like the following:\n\n<");
    out.push_special(DSML);
    out.push_plain(b);
    out.push_plain(">\n<");
    out.push_special(DSML);
    out.push_plain(c);
    out.push_plain(" name=\"$TOOL_NAME\">\n<");
    out.push_special(DSML);
    out.push_plain(p);
    out.push_plain(" name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
    out.push_special(DSML);
    out.push_plain(p);
    out.push_plain(">\n...\n</");
    out.push_special(DSML);
    out.push_plain(c);
    out.push_plain(">\n<");
    out.push_special(DSML);
    out.push_plain(c);
    out.push_plain(" name=\"$TOOL_NAME2\">\n...\n</");
    out.push_special(DSML);
    out.push_plain(c);
    out.push_plain(">\n</");
    out.push_special(DSML);
    out.push_plain(b);
    out.push_plain(">\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
    out.push_special(THINK_START);
    out.push_plain("), you MUST output your complete reasoning inside ");
    out.push_special(THINK_START);
    out.push_plain("...");
    out.push_special(THINK_END);
    out.push_plain(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
    out.push_special(THINK_END);
    out.push_plain(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (i, tool) in tools.iter().enumerate() {
        if i > 0 {
            out.push_plain("\n");
        }
        out.push_plain(&to_json(tool));
    }
    out.push_plain("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    out
}

/// json.loads, or None where Python raises.
fn py_json_loads(s: &str) -> Option<Value> {
    crate::pyjson::loads(s)
}

/// encoding.py encode_arguments_to_dsml.
fn encode_arguments_to_dsml_buf(arguments: &Value, track_spans: bool) -> PromptBuf {
    let mut args = arguments.clone();
    if !args.is_object() {
        for _ in 0..2 {
            match &args {
                Value::String(s) => match py_json_loads(s) {
                    Some(v) => args = v,
                    None => break,
                },
                _ => break,
            }
        }
        if !args.is_object() {
            args = json!({"arguments": arguments.clone()});
        }
    }
    let mut out = PromptBuf::new(track_spans);
    for (i, (k, v)) in args.as_object().unwrap().iter().enumerate() {
        if i > 0 {
            out.push_plain("\n");
        }
        let (is_str, value) = match v {
            Value::String(s) => ("true", s.clone()),
            other => ("false", to_json(other)),
        };
        out.push_plain("<");
        out.push_special(DSML);
        out.push_plain(TOOL_PARAM_TAG);
        out.push_plain(" name=\"");
        out.push_assistant(k);
        out.push_plain("\" string=\"");
        out.push_plain(is_str);
        out.push_plain("\">");
        out.push_assistant(&value);
        out.push_plain("</");
        out.push_special(DSML);
        out.push_plain(TOOL_PARAM_TAG);
        out.push_plain(">");
    }
    out
}

fn render_tool_calls_buf(calls: &[(Value, Value)], track_spans: bool) -> PromptBuf {
    let mut out = PromptBuf::new(track_spans);
    out.push_plain("\n\n<");
    out.push_special(DSML);
    out.push_plain(TOOL_CALLS_BLOCK);
    out.push_plain(">\n");
    for (i, (name, args)) in calls.iter().enumerate() {
        if i > 0 {
            out.push_plain("\n");
        }
        out.push_plain("<");
        out.push_special(DSML);
        out.push_plain(TOOL_CALL_TAG);
        out.push_plain(" name=\"");
        out.push_plain(&py_str(name));
        out.push_plain("\">\n");
        out.push_buf(&encode_arguments_to_dsml_buf(args, track_spans));
        out.push_plain("\n</");
        out.push_special(DSML);
        out.push_plain(TOOL_CALL_TAG);
        out.push_plain(">");
    }
    out.push_plain("\n</");
    out.push_special(DSML);
    out.push_plain(TOOL_CALLS_BLOCK);
    out.push_plain(">");
    out
}

/// The tool-call block of an assistant message, from (name, arguments) pairs in the OpenAI form
/// (arguments a JSON string or an object): `\n\n<｜DSML｜ calls>...</｜DSML｜ calls>`.
pub fn render_tool_calls(calls: &[(Value, Value)]) -> String {
    render_tool_calls_buf(calls, false).text
}

/// encoding.py find_last_user_index (mid-conversation system messages count as user). Under 1017+ a
/// user message whose blocks hold no text or image, tool results alone, does not start a turn.
pub fn find_last_user_index(messages: &[Value], enc: Encoding) -> Result<Option<usize>, EncodeError> {
    for i in (0..messages.len()).rev() {
        let r = role(&messages[i]);
        if !(r == Some("user") || (r == Some("system") && i > 0)) {
            continue;
        }
        let blocks = get(&messages[i], "content_blocks");
        if enc.is_1017_plus() && truthy(blocks) {
            let blocks = blocks.unwrap().as_array().ok_or_else(|| err("AttributeError: content block is not an object"))?;
            let mut starts_turn = false;
            for b in blocks {
                if !b.is_object() {
                    return Err(err("AttributeError: content block is not an object"));
                }
                if matches!(get_str(b, "type"), Some("text") | Some("image") | Some("image_url")) {
                    starts_turn = true;
                    break;
                }
            }
            if !starts_turn {
                continue;
            }
        }
        return Ok(Some(i));
    }
    Ok(None)
}

fn render_message(
    index: usize,
    messages: &[Value],
    mode: ThinkingMode,
    drop_thinking: bool,
    effort: Option<&Value>,
    enc: Encoding,
) -> Result<PromptBuf, EncodeError> {
    let msg = &messages[index];
    let last_user = find_last_user_index(messages, enc)?;
    let r = role(msg);
    let content = get(msg, "content");
    let tools = if truthy(get(msg, "tools")) { Some(tools_from_openai_format(get(msg, "tools").unwrap(), enc)?) } else { None };
    let tool_calls = if truthy(get(msg, "tool_calls")) {
        Some(tool_calls_from_openai_format(get(msg, "tool_calls").unwrap(), enc)?)
    } else {
        None
    };
    let wo_eos = truthy(get(msg, "wo_eos"));

    let effort_prompt = render_reasoning_effort(index, mode, effort, enc)?;
    let mut prompt = PromptBuf::new(enc == Encoding::V41_1214);
    if index == 0 && (!effort_prompt.is_empty() || r == Some("system")) {
        prompt.push_special(SYSTEM_SP);
    }
    prompt.push_plain(&effort_prompt);

    match r {
        Some("system") => {
            if index > 0 {
                prompt.push_special(SYSTEM_SP);
            }
            prompt.push_plain(&or_empty(content));
            if let Some(t) = &tools {
                prompt.push_plain("\n\n");
                prompt.push_buf(&render_tools_buf(t));
            }
            if truthy(get(msg, "response_format")) {
                prompt.push_plain("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                prompt.push_plain(&to_json(get(msg, "response_format").unwrap()));
            }
        }
        Some("user") => {
            prompt.push_special(USER_SP);
            if truthy(get(msg, "content_blocks")) {
                let blocks = get(msg, "content_blocks").unwrap().as_array().ok_or_else(|| err("content_blocks must be a list"))?;
                for (bi, b) in blocks.iter().enumerate() {
                    if !b.is_object() {
                        return Err(err("AttributeError: content block is not an object"));
                    }
                    if bi > 0 {
                        prompt.push_plain("\n\n");
                    }
                    match get_str(b, "type") {
                        Some("text") => {
                            let s = match get(b, "text") {
                                None => "",
                                Some(Value::String(s)) => s.as_str(),
                                Some(_) => return Err(err("TypeError: text must be a string")),
                            };
                            if get(b, "_special_image") == Some(&Value::Bool(true)) && s == IMAGE_PLACEHOLDER {
                                prompt.push_special(IMAGE_PLACEHOLDER);
                            } else {
                                prompt.push_plain(s);
                            }
                        }
                        Some("tool_result") => {
                            prompt.push_plain("<tool_result>");
                            match get(b, "content") {
                                None => {}
                                Some(Value::Array(items)) => {
                                    for (ii, it) in items.iter().enumerate() {
                                        if !it.is_object() {
                                            return Err(err("AttributeError: tool result block is not an object"));
                                        }
                                        if ii > 0 {
                                            prompt.push_plain("\n\n");
                                        }
                                        if get_str(it, "type") == Some("text") {
                                            let s = match get(it, "text") {
                                                None => "",
                                                Some(Value::String(s)) => s.as_str(),
                                                Some(_) => return Err(err("TypeError: text must be a string")),
                                            };
                                            if get(it, "_special_image") == Some(&Value::Bool(true)) && s == IMAGE_PLACEHOLDER {
                                                prompt.push_special(IMAGE_PLACEHOLDER);
                                            } else {
                                                prompt.push_plain(s);
                                            }
                                        } else {
                                            prompt.push_plain(&format!("[Unsupported {}]", py_str(get(it, "type").unwrap_or(&Value::Null))));
                                        }
                                    }
                                }
                                Some(Value::String(s)) => prompt.push_plain(s),
                                Some(other) => prompt.push_plain(&py_str(other)),
                            }
                            prompt.push_plain("</tool_result>");
                        }
                        _ => prompt.push_plain(&format!("[Unsupported {}]", py_str(get(b, "type").unwrap_or(&Value::Null)))),
                    }
                }
            } else {
                // `prompt += content or ""`: concatenation, so only a string will do.
                match content {
                    Some(Value::String(s)) => prompt.push_plain(s),
                    c if !truthy(c) => {}
                    _ => return Err(err("TypeError: user content must be a string")),
                }
            }
        }
        Some("latest_reminder") => {
            prompt.push_special(LATEST_REMINDER_SP);
            match content {
                Some(Value::String(s)) => prompt.push_plain(s),
                other => prompt.push_plain(&py_str(other.unwrap_or(&Value::Null))),
            }
        }
        Some("tool") => {
            return Err(err("deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"))
        }
        Some("assistant") => {
            let tc_content = tool_calls.as_ref().map(|tcs| render_tool_calls_buf(tcs, enc == Encoding::V41_1214));
            let summary = or_empty(content);
            let rc = or_empty(get(msg, "reasoning_content"));
            let prev_has_task = index >= 1 && is_task_set(&messages[index - 1]);
            if mode == ThinkingMode::Thinking && !prev_has_task {
                let after_last_user = match last_user {
                    Some(lu) => index > lu,
                    None => true,
                };
                if !drop_thinking || after_last_user {
                    prompt.push_assistant(&rc);
                    prompt.push_special(THINK_END);
                }
            }
            prompt.push_assistant(&summary);
            if let Some(tc) = &tc_content {
                prompt.push_buf(tc);
            }
            if !wo_eos {
                prompt.push_special(EOS);
            }
        }
        other => return Err(err(format!("Unknown role: {}", other.map_or("None".to_string(), |s| s.to_string())))),
    }

    // Transition tokens, depending on what follows.
    if index + 1 < messages.len() && !matches!(role(&messages[index + 1]), Some("assistant") | Some("latest_reminder")) {
        return Ok(prompt);
    }
    if is_task_set(msg) {
        let task = get(msg, "task").unwrap();
        let t = task.as_str().and_then(|t| TASK_TOKENS.iter().find(|(n, _)| *n == t));
        let (name, tok) = t.ok_or_else(|| err(format!("Invalid task: '{}'", py_str(task))))?;
        if *name != "action" {
            prompt.push_special(tok);
        } else {
            prompt.push_special(ASSISTANT_SP);
            prompt.push_special(if mode != ThinkingMode::Thinking { THINK_END } else { THINK_START });
            prompt.push_special(tok);
        }
    } else if r == Some("user") || (r == Some("system") && index > 0) {
        prompt.push_special(ASSISTANT_SP);
        let at_or_after_last_user = match last_user {
            Some(lu) => index >= lu,
            None => true,
        };
        if !drop_thinking && mode == ThinkingMode::Thinking {
            prompt.push_special(THINK_START);
        } else if drop_thinking && mode == ThinkingMode::Thinking && at_or_after_last_user {
            prompt.push_special(THINK_START);
        } else {
            prompt.push_special(THINK_END);
        }
    }
    Ok(prompt)
}

/// encoding.py _drop_thinking_messages.
fn drop_thinking_messages(messages: &[Value], enc: Encoding) -> Result<Vec<Value>, EncodeError> {
    let last_user = find_last_user_index(messages, enc)?;
    let keep = ["user", "system", "tool", "latest_reminder", "direct_search_results"];
    let mut out = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        let r = role(msg);
        let late = match last_user {
            Some(lu) => idx >= lu,
            None => true,
        };
        if r.map_or(false, |r| keep.contains(&r)) || late {
            out.push(msg.clone());
        } else if r == Some("assistant") {
            let mut m = msg.clone();
            obj_mut(&mut m).shift_remove("reasoning_content");
            out.push(m);
        }
    }
    Ok(out)
}

/// encoding.py _encode_messages_text. Callers have already merged tool messages, sorted tool
/// results, and collected images.
fn encode_messages_text(messages: &[Value], o: &EncodeOptions, context: &[Value]) -> Result<EncodedPrompt, EncodeError> {
    let enc = o.encoding;
    let has_tools = context.iter().chain(messages).any(|m| truthy(get(m, "tools")));
    let effective_drop = o.drop_thinking && !has_tools;

    let mut prompt = PromptBuf::new(enc == Encoding::V41_1214);
    if o.add_default_bos_token && context.is_empty() {
        prompt.push_special(BOS);
    }
    // Signed, as in Python: with odd roles in the context the count can come out negative (nothing
    // is rendered then). Borrow the messages directly when no context/drop copy is needed.
    let combined: Vec<Value>;
    let dropped: Vec<Value>;
    let full: &[Value];
    let (num_to_render, context_len): (isize, isize) = if o.thinking_mode == ThinkingMode::Thinking && effective_drop {
        if context.is_empty() {
            dropped = drop_thinking_messages(messages, enc)?;
            let n = dropped.len() as isize;
            full = &dropped;
            (n, 0)
        } else {
            combined = context.iter().cloned().chain(messages.iter().cloned()).collect();
            dropped = drop_thinking_messages(&combined, enc)?;
            let n = dropped.len() as isize - drop_thinking_messages(context, enc)?.len() as isize;
            full = &dropped;
            (n, dropped.len() as isize - n)
        }
    } else if context.is_empty() {
        full = messages;
        (messages.len() as isize, 0)
    } else {
        combined = context.iter().cloned().chain(messages.iter().cloned()).collect();
        full = &combined;
        (messages.len() as isize, context.len() as isize)
    };
    for idx in 0..num_to_render.max(0) {
        let i = idx + context_len;
        if i < 0 || i as usize >= full.len() {
            return Err(err("IndexError: message index out of range"));
        }
        prompt.push_buf(&render_message(i as usize, full, o.thinking_mode, effective_drop, o.reasoning_effort, enc)?);
    }
    Ok(EncodedPrompt {
        text: prompt.text,
        special_spans: if enc == Encoding::V41_1214 { Some(prompt.spans) } else { None },
    })
}

/// encoding.py encode_messages: returns `EncodedPrompt` (text + 1214 control-token spans) and image records.
pub fn encode_messages_prompt(messages: &[Value], o: &EncodeOptions) -> Result<(EncodedPrompt, Vec<Value>), EncodeError> {
    if o.encoding.is_1017_plus() {
        // validated before the merge, which can drop a tool message's own fields; the images are
        // collected once the tool results are in their final order
        let ctx = o.context.unwrap_or(&[]);
        for m in ctx.iter().chain(messages) {
            validate_no_image_sp_tokens(m)?;
        }
        let mut all = merge_tool_messages(ctx, o.encoding);
        let context_len = all.len();
        all.extend(merge_tool_messages(messages, o.encoding));
        sort_tool_results_by_call_order(&mut all); // in place, so the context comes out sorted too
        let merged = all.split_off(context_len);
        let context = if all.is_empty() { Vec::new() } else { process_image_messages_owned(all)?.0 };
        let (processed, images) = process_image_messages_owned(merged)?;
        let prompt = encode_messages_text(&processed, o, &context)?;
        return Ok((prompt, images));
    }
    // V4.1: merge and sort tool results before extracting images, so image records follow the
    // final prompt order just like 1017+.
    let ctx = o.context.unwrap_or(&[]);
    for m in ctx.iter().chain(messages) {
        validate_no_image_sp_tokens(m)?;
    }
    let needs_blocks = |list: &[Value]| {
        list.iter().any(|m| get(m, "content").map_or(false, Value::is_array) && get(m, "content_blocks").is_none())
    };
    let with_blocks = |list: &[Value]| -> Vec<Value> {
        let mut out = list.to_vec();
        for m in out.iter_mut() {
            if get(m, "content").map_or(false, Value::is_array) && get(m, "content_blocks").is_none() {
                let content = get(m, "content").unwrap().clone();
                if let Some(obj) = m.as_object_mut() {
                    obj.insert("content_blocks".into(), content);
                }
            }
        }
        out
    };
    let ctx_owned: Vec<Value>;
    let ctx_src: &[Value] = if needs_blocks(ctx) {
        ctx_owned = with_blocks(ctx);
        &ctx_owned
    } else {
        ctx
    };
    let messages_owned: Vec<Value>;
    let messages_src: &[Value] = if needs_blocks(messages) {
        messages_owned = with_blocks(messages);
        &messages_owned
    } else {
        messages
    };
    let mut all = merge_tool_messages(ctx_src, o.encoding);
    let context_len = all.len();
    all.extend(merge_tool_messages(messages_src, o.encoding));
    sort_tool_results_by_call_order(&mut all);
    let merged = all.split_off(context_len);
    let context = if all.is_empty() { Vec::new() } else { process_image_messages_owned(all)?.0 };
    let (processed, images) = process_image_messages_owned(merged)?;
    let prompt = encode_messages_text(&processed, o, &context)?;
    Ok((prompt, images))
}

/// encoding.py encode_messages (text): the prompt string, plus the image records it found.
pub fn encode_messages(messages: &[Value], o: &EncodeOptions) -> Result<(String, Vec<Value>), EncodeError> {
    let (prompt, images) = encode_messages_prompt(messages, o)?;
    Ok((prompt.text, images))
}

// ------------------------------------------------------------------ parsing model output

/// The earliest occurrence of any stop string at or after `index`:
/// (new index, text before it, matched stop).
fn read_until_stop<'a>(index: usize, text: &'a str, stops: &[&'a str]) -> (usize, &'a str, Option<&'a str>) {
    let mut best: Option<(usize, &str)> = None;
    for s in stops {
        if let Some(p) = text[index..].find(s) {
            let p = index + p;
            if best.map_or(true, |(bp, _)| p < bp) {
                best = Some((p, s));
            }
        }
    }
    match best {
        Some((p, s)) => (p + s.len(), &text[index..p], Some(s)),
        None => (text.len(), &text[index..], None),
    }
}

/// Python `re` `\s` on str patterns: str.isspace().
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

/// `^\s*name="(.*?)">\n$` with DOTALL.
fn match_tool_name(s: &str) -> Option<String> {
    let t = s.trim_start_matches(py_isspace);
    let rest = t.strip_prefix("name=\"")?;
    let mut from = 0;
    while let Some(p) = rest[from..].find("\">\n") {
        let end = from + p + 3;
        if end == rest.len() || (end + 1 == rest.len() && rest.ends_with('\n')) {
            return Some(rest[..from + p].to_string());
        }
        from += p + 1;
    }
    None
}

/// `^ name="(.*?)" string="(true|false)">(.*?)<$` with DOTALL.
fn match_param(s: &str) -> Option<(String, String, String)> {
    let rest = s.strip_prefix(" name=\"")?;
    let mut from = 0;
    while let Some(p) = rest[from..].find("\" string=\"") {
        let name_end = from + p;
        let after = &rest[name_end + 10..];
        for flag in ["true", "false"] {
            if let Some(v) = after.strip_prefix(flag).and_then(|x| x.strip_prefix("\">")) {
                // lazy value up to a '<' that ends the string (or precedes a final newline)
                let mut q = 0;
                while let Some(k) = v[q..].find('<') {
                    let at = q + k;
                    if at + 1 == v.len() || (at + 2 == v.len() && v.ends_with('\n')) {
                        return Some((rest[..name_end].to_string(), flag.to_string(), v[..at].to_string()));
                    }
                    q = at + 1;
                }
            }
        }
        from = name_end + 1;
    }
    None
}

/// encoding.py parse_tool_calls: (new index, last stop, [(name, arguments json)]).
fn parse_tool_calls(mut index: usize, text: &str) -> Result<(usize, Option<String>, Vec<(String, String)>), EncodeError> {
    let calls_end = format!("</{DSML}{TOOL_CALLS_BLOCK}>");
    let call_start = format!("<{DSML}{TOOL_CALL_TAG}");
    let call_end = format!("</{DSML}{TOOL_CALL_TAG}");
    let param_start = format!("<{DSML}{TOOL_PARAM_TAG}");
    let param_end = format!("/{DSML}{TOOL_PARAM_TAG}");
    let mut calls = Vec::new();
    let mut stop: Option<String> = None;
    while index < text.len() {
        let (i, between, s) = read_until_stop(index, text, &[&call_start, &calls_end]);
        index = i;
        if between != ">\n" {
            return Err(err(format!("Tool call format error: expected '>\\n' but got '{between}'")));
        }
        stop = s.map(str::to_string);
        if s == Some(calls_end.as_str()) {
            break;
        }
        if s.is_none() {
            return Err(err("Missing special token in tool calls"));
        }
        let (i, name_content, s) = read_until_stop(index, text, &[&param_start, &call_end]);
        index = i;
        stop = s.map(str::to_string);
        let name = match_tool_name(name_content).ok_or_else(|| err(format!("Tool name format error: '{name_content}'")))?;
        let mut args: Vec<(String, String, String)> = Vec::new();
        while stop.as_deref() == Some(param_start.as_str()) {
            let (i, pc, _) = read_until_stop(index, text, &[&param_end]);
            index = i;
            let (pname, flag, value) = match_param(pc).ok_or_else(|| err(format!("Parameter format error: '{pc}'")))?;
            if args.iter().any(|(k, _, _)| *k == pname) {
                return Err(err(format!("Duplicate parameter name: '{pname}'")));
            }
            args.push((pname, value, flag));
            let (i, c, s) = read_until_stop(index, text, &[&param_start, &call_end]);
            index = i;
            stop = s.map(str::to_string);
            if c != ">\n" {
                return Err(err(format!("Parameter format error: expected '>\\n' but got '{c}'")));
            }
        }
        calls.push((name, decode_dsml_to_arguments(&args)));
    }
    Ok((index, stop, calls))
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedMessage {
    pub content: String,
    pub reasoning_content: String,
    /// (name as the model wrote it, `namespace::name` under 1017 too (api_tool_name splits it),
    /// arguments as a JSON string)
    pub tool_calls: Vec<(String, String)>,
}

/// encoding.py parse_message_from_completion_text: the whole completion, ending with EOS. 1017's
/// refuses a tool name it cannot split (a second `::`).
pub fn parse_message_from_completion_text(text: &str, mode: ThinkingMode, enc: Encoding) -> Result<ParsedMessage, EncodeError> {
    let tc_start = format!("\n\n<{DSML}{TOOL_CALLS_BLOCK}");
    let mut index = 0;
    let mut reasoning = String::new();
    if mode == ThinkingMode::Thinking {
        let (i, delta, stop) = read_until_stop(index, text, &[THINK_END, &tc_start]);
        index = i;
        reasoning = delta.to_string();
        if stop != Some(THINK_END) {
            return Err(err("Invalid thinking format: missing </think>"));
        }
    }
    let (i, delta, stop) = read_until_stop(index, text, &[EOS, &tc_start]);
    index = i;
    let summary = delta.to_string();
    let mut stop = stop.map(str::to_string);
    let mut calls = Vec::new();
    if stop.as_deref() == Some(tc_start.as_str()) {
        let (i, s, c) = parse_tool_calls(index, text)?;
        index = i;
        calls = c;
        if enc.is_1017_plus() {
            for (name, _) in &calls {
                split_tool_name(Some(&Value::String(name.clone())), None)?;
            }
        }
        let _ = s;
        let (i, rest, s) = read_until_stop(index, text, &[EOS]);
        index = i;
        stop = s.map(str::to_string);
        if !rest.is_empty() {
            return Err(err("Unexpected content after tool calls"));
        }
    } else if stop.as_deref() != Some(EOS) {
        return Err(err("Invalid format: missing EOS token"));
    }
    if index != text.len() || !(stop.is_none() || stop.as_deref() == Some(EOS)) {
        return Err(err("Unexpected content at end"));
    }
    for sp in [BOS, EOS, THINK_START, THINK_END, DSML] {
        if summary.contains(sp) || reasoning.contains(sp) {
            return Err(err(format!("Unexpected special token '{sp}' in content")));
        }
    }
    Ok(ParsedMessage { content: summary, reasoning_content: reasoning, tool_calls: calls })
}

// ------------------------------------------------------------------ streaming parser

/// What the model has said so far, split the way the API reports it.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A complete tool call: (index, name, arguments JSON).
    ToolCall(usize, String, String),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Reasoning,
    Content,
    /// Inside the tool-call block, in the state parse_tool_calls would be in.
    ExpectCall,
    Name,
    Param,
    AfterParam,
    /// After the block: only EOS may follow.
    AfterCalls,
    /// Malformed tool calls: everything else is plain content.
    Raw,
    Done,
}

const CALLS_END: &str = "</｜DSML｜ calls>";
const CALL_START: &str = "<｜DSML｜ invoke";
const CALL_END: &str = "</｜DSML｜ invoke";
const PARAM_START: &str = "<｜DSML｜ parameter";
const PARAM_END: &str = "/｜DSML｜ parameter";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter";
const CALLS_PREFIX: &str = "<｜DSML｜ calls";
const TC_START_1: &str = "\n<｜DSML｜ calls";
const TC_START: &str = "\n\n<｜DSML｜ calls";

/// Event emitted by the incremental tool-call stream API (`StreamParser::push_stream`).
#[derive(Debug, Clone, PartialEq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart { index: usize, name: String },
    ToolCallArgs { index: usize, delta: String },
    ToolCallDone { index: usize, name: String, args: String, incomplete: bool },
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum IncPhase {
    Reasoning,
    Content,
    ExpectCall,
    Name,
    ParamHeader,
    ParamString,
    ParamRaw,
    AfterParam,
    AfterCalls,
    Raw,
    Done,
}

struct IncParser {
    phase: IncPhase,
    buf: String,
    scan: usize,
    after_calls_started: bool,
    calls: usize,
    incomplete_calls: usize,
    name: String,
    args_json: String,
    param_names: Vec<String>,
    param_prefix: String,
    tools: bool,
    saw_eos: bool,
    tc_start_newlines: usize,
    in_invoke_prefix: bool,
}

enum HeaderParse {
    Incomplete,
    Invalid,
    Complete(String, String, usize),
}

fn parse_param_header(buf: &str, scan: &mut usize) -> HeaderParse {
    const START: &str = " name=\"";
    const QUOTE: &str = "\" string=\"";
    let b = buf.as_bytes();
    if b.len() < START.len() {
        return if START.as_bytes().starts_with(b) { HeaderParse::Incomplete } else { HeaderParse::Invalid };
    }
    if !buf.starts_with(START) {
        return HeaderParse::Invalid;
    }
    let rest = &buf[START.len()..];
    let mut from = (*scan).saturating_sub(START.len()).min(rest.len());
    while from > 0 && !rest.is_char_boundary(from) {
        from -= 1;
    }
    let Some(rel) = rest[from..].find(QUOTE) else {
        if buf.len() > 4096 {
            return HeaderParse::Invalid;
        }
        let keep = QUOTE.len().saturating_sub(1);
        let mut next_scan = buf.len().saturating_sub(keep).max(START.len());
        while next_scan > START.len() && !buf.is_char_boundary(next_scan) {
            next_scan -= 1;
        }
        *scan = next_scan;
        return HeaderParse::Incomplete;
    };
    let q = from + rel;
    let name = &rest[..q];
    let after = &rest[q + QUOTE.len()..];
    let flag = if after.starts_with("true") {
        "true"
    } else if after.starts_with("false") {
        "false"
    } else if "true".starts_with(after) || "false".starts_with(after) {
        return HeaderParse::Incomplete;
    } else {
        return HeaderParse::Invalid;
    };
    let after_flag = &after[flag.len()..];
    if after_flag.starts_with("\">") {
        let len = START.len() + q + QUOTE.len() + flag.len() + 2;
        HeaderParse::Complete(name.to_string(), flag.to_string(), len)
    } else if "\">".starts_with(after_flag) {
        HeaderParse::Incomplete
    } else {
        HeaderParse::Invalid
    }
}

/// Whether `buf` can still become the ` name="..."` prefix before a parameter or call-end marker.
fn name_prefix_can_be_valid(buf: &str) -> bool {
    const PREFIX: &str = "name=\"";
    let t = buf.trim_start_matches(py_isspace);
    if t.len() >= PREFIX.len() {
        t.starts_with(PREFIX)
    } else {
        PREFIX.starts_with(t)
    }
}

fn find_earliest<'a>(buf: &str, stops: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &s in stops {
        if let Some(p) = buf.find(s) {
            if best.map_or(true, |(bp, _)| p < bp) {
                best = Some((p, s));
            }
        }
    }
    best
}

fn gap_can_be_ok_buf(buf: &str, stops: &[&str]) -> bool {
    let n = buf.len().min(2);
    if buf.as_bytes()[..n] != b">\n"[..n] {
        return false;
    }
    n < 2 || stops.iter().any(|s| s.starts_with(&buf[2..]) || buf[2..].starts_with(s))
}

fn json_escape_inner(s: &str) -> String {
    let q = to_json(&Value::String(s.to_string()));
    q[1..q.len() - 1].to_string()
}

impl IncParser {
    fn new(mode: ThinkingMode, tools: bool) -> Self {
        IncParser {
            tools,
            phase: if mode == ThinkingMode::Thinking {
                IncPhase::Reasoning
            } else if tools {
                IncPhase::Content
            } else {
                IncPhase::Raw
            },
            buf: String::new(),
            scan: 0,
            after_calls_started: false,
            calls: 0,
            incomplete_calls: 0,
            name: String::new(),
            args_json: String::new(),
            param_names: Vec::new(),
            param_prefix: String::new(),
            saw_eos: false,
            tc_start_newlines: 2,
            in_invoke_prefix: false,
        }
    }

    fn consume(&mut self, end: usize) {
        self.buf.drain(..end);
        self.scan = 0;
    }

    fn push_args(&mut self, delta: String, out: &mut Vec<StreamDelta>) {
        self.args_json.push_str(&delta);
        out.push(StreamDelta::ToolCallArgs { index: self.calls, delta });
    }

    fn finish_call(&mut self, out: &mut Vec<StreamDelta>) {
        self.push_args("}".into(), out);
        let args = std::mem::take(&mut self.args_json);
        let name = std::mem::take(&mut self.name);
        out.push(StreamDelta::ToolCallDone { index: self.calls, name, args, incomplete: false });
        self.calls += 1;
        self.param_names.clear();
    }

    fn has_open_call(&self) -> bool {
        matches!(self.phase, IncPhase::ParamHeader | IncPhase::ParamString | IncPhase::ParamRaw | IncPhase::AfterParam)
    }

    /// Close an in-flight tool call with valid JSON arguments, emitting its final args delta and
    /// `ToolCallDone` so streamed clients never see a started call without an end.
    fn close_open_call(&mut self, out: &mut Vec<StreamDelta>) {
        if !self.has_open_call() {
            return;
        }
        self.incomplete_calls += 1;
        let suffix = if self.phase == IncPhase::ParamString { "\"}" } else { "}" };
        self.push_args(suffix.into(), out);
        let args = std::mem::take(&mut self.args_json);
        let name = std::mem::take(&mut self.name);
        out.push(StreamDelta::ToolCallDone { index: self.calls, name, args, incomplete: true });
        self.param_names.clear();
        self.param_prefix.clear();
    }

    fn fail(&mut self, out: &mut Vec<StreamDelta>) {
        let was_prefix = matches!(self.phase, IncPhase::ExpectCall | IncPhase::Name);
        let in_invoke = self.in_invoke_prefix;
        self.close_open_call(out);
        let raw = std::mem::take(&mut self.buf);
        self.scan = 0;
        self.phase = IncPhase::Raw;
        self.in_invoke_prefix = false;
        let restored = if was_prefix {
            if self.calls == 0 {
                let mut p = "\n".repeat(self.tc_start_newlines);
                p.push_str(CALLS_PREFIX);
                if in_invoke {
                    p.push_str(">\n");
                    p.push_str(CALL_START);
                }
                p.push_str(&raw);
                p
            } else if in_invoke {
                let mut p = String::from("\n");
                p.push_str(CALL_START);
                p.push_str(&raw);
                p
            } else {
                raw.strip_prefix('>').unwrap_or(&raw).to_string()
            }
        } else {
            raw
        };
        self.tc_start_newlines = 0;
        if !restored.is_empty() {
            out.push(StreamDelta::Content(restored));
        }
    }

    fn advance(&mut self, out: &mut Vec<StreamDelta>, at_end: bool) {
        loop {
            match self.phase {
                IncPhase::Reasoning => {
                    let end = self.buf.find(THINK_END);
                    let eos = self.buf.find(EOS);
                    if let Some(e) = eos.filter(|&e| end.map_or(true, |t| e < t)) {
                        if e > 0 {
                            out.push(StreamDelta::Reasoning(self.buf[..e].to_string()));
                        }
                        self.buf.clear();
                        self.scan = 0;
                        self.saw_eos = true;
                        self.phase = IncPhase::Done;
                        return;
                    }
                    if let Some(p) = end {
                        if p > 0 {
                            out.push(StreamDelta::Reasoning(self.buf[..p].to_string()));
                        }
                        self.consume(p + THINK_END.len());
                        self.phase = if self.tools { IncPhase::Content } else { IncPhase::Raw };
                        continue;
                    }
                    let keep = if at_end { 0 } else { StreamParser::holdback(&self.buf, &[THINK_END, EOS]) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        out.push(StreamDelta::Reasoning(self.buf[..n].to_string()));
                        self.consume(n);
                    }
                    return;
                }
                IncPhase::Content | IncPhase::Raw => {
                    let eos = self.buf.find(EOS);
                    let tc = if self.phase == IncPhase::Content { self.buf.find(CALLS_PREFIX) } else { None };
                    if let Some(e) = eos.filter(|&e| tc.map_or(true, |t| e < t)) {
                        if e > 0 {
                            out.push(StreamDelta::Content(self.buf[..e].to_string()));
                        }
                        self.buf.clear();
                        self.scan = 0;
                        self.saw_eos = true;
                        self.phase = IncPhase::Done;
                        return;
                    }
                    if let Some(t) = tc {
                        let mut start = t;
                        let mut stripped = 0;
                        while stripped < 2 && start > 0 && self.buf.as_bytes()[start - 1] == b'\n' {
                            start -= 1;
                            stripped += 1;
                        }
                        if start > 0 {
                            out.push(StreamDelta::Content(self.buf[..start].to_string()));
                        }
                        self.tc_start_newlines = stripped;
                        self.consume(t + CALLS_PREFIX.len());
                        self.in_invoke_prefix = false;
                        self.phase = IncPhase::ExpectCall;
                        continue;
                    }
                    let markers: &[&str] = if self.phase == IncPhase::Content {
                        &[EOS, CALLS_PREFIX, TC_START_1, TC_START]
                    } else {
                        &[EOS]
                    };
                    let keep = if at_end { 0 } else { StreamParser::holdback(&self.buf, markers) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        out.push(StreamDelta::Content(self.buf[..n].to_string()));
                        self.consume(n);
                    }
                    return;
                }
                IncPhase::ExpectCall => {
                    let stops = [CALL_START, CALLS_END];
                    match find_earliest(&self.buf, &stops) {
                        Some((p, s)) => {
                            if &self.buf[..p] != ">\n" {
                                self.fail(out);
                                continue;
                            }
                            if s == CALLS_END {
                                self.consume(p + s.len());
                                self.in_invoke_prefix = false;
                                self.phase = IncPhase::AfterCalls;
                            } else {
                                self.consume(p + s.len());
                                self.in_invoke_prefix = true;
                                self.phase = IncPhase::Name;
                            }
                        }
                        None => {
                            if !gap_can_be_ok_buf(&self.buf, &stops) {
                                self.fail(out);
                                continue;
                            }
                            return;
                        }
                    }
                }
                IncPhase::Name => {
                    if self.buf.len() > 4096 || !name_prefix_can_be_valid(&self.buf) {
                        self.fail(out);
                        continue;
                    }
                    let mut scan_start = self.scan.min(self.buf.len());
                    while scan_start > 0 && !self.buf.is_char_boundary(scan_start) {
                        scan_start -= 1;
                    }
                    let stops = [PARAM_START, CALL_END];
                    match find_earliest(&self.buf[scan_start..], &stops) {
                        Some((rel, s)) => {
                            let p = scan_start + rel;
                            let Some(name) = match_tool_name(&self.buf[..p]) else {
                                self.fail(out);
                                continue;
                            };
                            self.name = name;
                            self.args_json.clear();
                            self.param_names.clear();
                            self.in_invoke_prefix = false;
                            out.push(StreamDelta::ToolCallStart { index: self.calls, name: self.name.clone() });
                            self.push_args("{".into(), out);
                            if s == PARAM_START {
                                self.consume(p + s.len());
                                self.phase = IncPhase::ParamHeader;
                            } else {
                                self.finish_call(out);
                                self.consume(p + s.len());
                                self.phase = IncPhase::ExpectCall;
                            }
                        }
                        None => {
                            let longest = stops.iter().map(|s| s.len()).max().unwrap_or(1);
                            let mut next_scan = self.buf.len().saturating_sub(longest.saturating_sub(1));
                            while next_scan > 0 && !self.buf.is_char_boundary(next_scan) {
                                next_scan -= 1;
                            }
                            self.scan = next_scan;
                            return;
                        }
                    }
                }
                IncPhase::ParamHeader => match parse_param_header(&self.buf, &mut self.scan) {
                    HeaderParse::Complete(name, flag, len) => {
                        if self.param_names.iter().any(|k| *k == name) {
                            self.fail(out);
                            continue;
                        }
                        let prefix = if self.param_names.is_empty() {
                            format!("{}: ", to_json(&Value::String(name.clone())))
                        } else {
                            format!(", {}: ", to_json(&Value::String(name.clone())))
                        };
                        self.param_names.push(name);
                        self.consume(len);
                        self.param_prefix = prefix;
                        if flag == "true" {
                            let delta = format!("{}\"", self.param_prefix);
                            self.push_args(delta, out);
                            self.phase = IncPhase::ParamString;
                        } else {
                            self.phase = IncPhase::ParamRaw;
                        }
                    }
                    HeaderParse::Incomplete => return,
                    HeaderParse::Invalid => {
                        self.fail(out);
                        continue;
                    }
                },
                IncPhase::ParamString => {
                    if let Some(p) = self.buf.find(PARAM_CLOSE) {
                        if p > 0 {
                            let esc = json_escape_inner(&self.buf[..p]);
                            self.push_args(esc, out);
                        }
                        self.push_args("\"".into(), out);
                        self.consume(p + PARAM_CLOSE.len());
                        self.phase = IncPhase::AfterParam;
                        continue;
                    }
                    let hold = StreamParser::holdback(&self.buf, &[PARAM_CLOSE]);
                    let n = self.buf.len() - hold;
                    if n > 0 {
                        let esc = json_escape_inner(&self.buf[..n]);
                        self.push_args(esc, out);
                    }
                    if at_end {
                        // Never leak a partial PARAM_CLOSE suffix into the argument value.
                        self.buf.clear();
                        self.scan = 0;
                    } else {
                        self.consume(n);
                    }
                    return;
                }
                IncPhase::ParamRaw => {
                    let mut start = self.scan.min(self.buf.len());
                    while start > 0 && !self.buf.is_char_boundary(start) {
                        start -= 1;
                    }
                    if let Some(rel) = self.buf[start..].find(PARAM_CLOSE) {
                        let p = start + rel;
                        let value = normalize_arg_value(&self.buf[..p]);
                        let delta = format!("{}{}", self.param_prefix, value);
                        self.push_args(delta, out);
                        self.consume(p + PARAM_CLOSE.len());
                        self.phase = IncPhase::AfterParam;
                        continue;
                    }
                    let keep = PARAM_CLOSE.len().saturating_sub(1);
                    let mut next_scan = self.buf.len().saturating_sub(keep);
                    while next_scan > 0 && !self.buf.is_char_boundary(next_scan) {
                        next_scan -= 1;
                    }
                    self.scan = next_scan;
                    return;
                }
                IncPhase::AfterParam => {
                    let stops = [PARAM_START, CALL_END];
                    match find_earliest(&self.buf, &stops) {
                        Some((p, s)) => {
                            if &self.buf[..p] != ">\n" {
                                self.fail(out);
                                continue;
                            }
                            if s == PARAM_START {
                                self.consume(p + s.len());
                                self.phase = IncPhase::ParamHeader;
                            } else {
                                self.finish_call(out);
                                self.consume(p + s.len());
                                self.phase = IncPhase::ExpectCall;
                            }
                        }
                        None => {
                            if !gap_can_be_ok_buf(&self.buf, &stops) {
                                self.fail(out);
                                continue;
                            }
                            return;
                        }
                    }
                }
                IncPhase::AfterCalls => {
                    if let Some(e) = self.buf.find(EOS) {
                        if e > 0 && (self.after_calls_started || !self.buf[..e].trim().is_empty()) {
                            out.push(StreamDelta::Content(self.buf[..e].to_string()));
                            self.after_calls_started = true;
                        }
                        self.buf.clear();
                        self.scan = 0;
                        self.saw_eos = true;
                        self.phase = IncPhase::Done;
                        return;
                    }
                    let keep = if at_end { 0 } else { StreamParser::holdback(&self.buf, &[EOS]) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        if self.after_calls_started {
                            out.push(StreamDelta::Content(self.buf[..n].to_string()));
                        } else if !self.buf[..n].trim().is_empty() {
                            out.push(StreamDelta::Content(self.buf[..n].to_string()));
                            self.after_calls_started = true;
                        }
                        self.consume(n);
                    }
                    return;
                }
                IncPhase::Done => {
                    self.buf.clear();
                    self.scan = 0;
                    return;
                }
            }
        }
    }

    fn finish(&mut self, out: &mut Vec<StreamDelta>) {
        self.advance(out, true);
        self.close_open_call(out);
        let rest = std::mem::take(&mut self.buf);
        self.scan = 0;
        self.in_invoke_prefix = false;
        match self.phase {
            IncPhase::Reasoning if !rest.is_empty() => out.push(StreamDelta::Reasoning(rest)),
            IncPhase::Content | IncPhase::Raw if !rest.is_empty() => out.push(StreamDelta::Content(rest)),
            IncPhase::AfterCalls if !rest.is_empty() => out.push(StreamDelta::Content(rest)),
            _ => {}
        }
        self.phase = IncPhase::Done;
    }
}

/// Incremental version of parse_message_from_completion_text for streamed output. Feed decoded text
/// as it arrives: reasoning and content come out as soon as they cannot be the start of a marker,
/// each tool call once its invoke block has parsed (with the same rules as parse_tool_calls).
/// Where the reference parser would raise on malformed tool calls, the rest of the output is passed
/// on as plain content instead.
pub struct StreamParser {
    phase: Phase,
    /// Text not yet consumed. In the tool-call phases it starts at the current invoke (or at the `>`
    /// that closes the previous one).
    buf: String,
    /// Parse position in `buf` and the offset from which the next stop search may start.
    pos: usize,
    scan: usize,
    calls: usize,
    name: String,
    args: Vec<(String, String, String)>,
    tools: bool,
    after_calls_started: bool,
    tc_start_newlines: usize,
    inc: IncParser,
    pub saw_eos: bool,
}

impl StreamParser {
    pub fn new(mode: ThinkingMode) -> Self {
        Self::with_tools(mode, true)
    }

    /// `tools = false`: DSML in the output is plain content (the request offered no tools).
    pub fn with_tools(mode: ThinkingMode, tools: bool) -> Self {
        StreamParser {
            tools,
            phase: if mode == ThinkingMode::Thinking {
                Phase::Reasoning
            } else if tools {
                Phase::Content
            } else {
                Phase::Raw
            },
            buf: String::new(),
            pos: 0,
            scan: 0,
            calls: 0,
            name: String::new(),
            args: Vec::new(),
            after_calls_started: false,
            tc_start_newlines: 2,
            inc: IncParser::new(mode, tools),
            saw_eos: false,
        }
    }

    pub fn tool_calls_seen(&self) -> usize {
        self.calls
    }

    /// Whether the incremental stream API force-closed an in-flight tool call at EOF or after a
    /// malformed parameter. Such calls are reported with `incomplete: true` and do not increment
    /// `tool_calls_seen()`.
    pub fn had_incomplete_call(&self) -> bool {
        self.inc.incomplete_calls > 0
    }

    /// Classic parser phase: currently emitting reasoning.
    pub fn in_reasoning_classic(&self) -> bool {
        self.phase == Phase::Reasoning
    }

    /// Classic parser phase: emitting content (including raw fallback and post-call text once started).
    pub fn in_content_classic(&self) -> bool {
        matches!(self.phase, Phase::Content | Phase::Raw | Phase::AfterCalls)
            && (self.phase != Phase::AfterCalls || self.after_calls_started)
    }

    /// Incremental parser phase: currently emitting reasoning.
    pub fn in_reasoning_stream(&self) -> bool {
        self.inc.phase == IncPhase::Reasoning
    }

    /// Incremental parser phase: emitting content (including raw fallback and post-call text once started).
    pub fn in_content_stream(&self) -> bool {
        matches!(self.inc.phase, IncPhase::Content | IncPhase::Raw | IncPhase::AfterCalls)
            && (self.inc.phase != IncPhase::AfterCalls || self.inc.after_calls_started)
    }

    pub fn push(&mut self, text: &str, out: &mut Vec<Delta>) {
        if self.phase == Phase::Done {
            return;
        }
        self.buf.push_str(text);
        self.advance(out, false);
    }

    /// Incremental streaming API: emits tool calls start/argument deltas/end as they arrive, while
    /// keeping the classic `Delta` API above untouched for existing callers.
    pub fn push_stream(&mut self, piece: &str, out: &mut Vec<StreamDelta>) {
        if self.inc.phase == IncPhase::Done {
            return;
        }
        self.inc.buf.push_str(piece);
        self.inc.advance(out, false);
        self.saw_eos = self.inc.saw_eos;
        self.calls = self.inc.calls;
    }

    pub fn finish_stream(&mut self, out: &mut Vec<StreamDelta>) {
        self.inc.finish(out);
        self.saw_eos = self.inc.saw_eos;
        self.calls = self.inc.calls;
    }

    /// End of generation: flush everything that is left.
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        self.advance(out, true);
        let rest = std::mem::take(&mut self.buf);
        match self.phase {
            Phase::Reasoning if !rest.is_empty() => out.push(Delta::Reasoning(rest)),
            Phase::Content | Phase::Raw if !rest.is_empty() => out.push(Delta::Content(rest)),
            // Cut off right after a complete call (or the block marker): parse_tool_calls accepts that.
            Phase::ExpectCall if self.pos >= rest.len() => {}
            Phase::ExpectCall | Phase::Name | Phase::Param | Phase::AfterParam => {
                // Cut off inside the block (max_tokens or a stop): show the unfinished call as text.
                let raw = self.unparsed(&rest);
                if !raw.trim().is_empty() && !CALLS_END.starts_with(raw.trim_start_matches(['>', '\n'])) {
                    out.push(Delta::Content(raw));
                }
            }
            _ => {}
        }
        self.phase = Phase::Done;
    }

    /// The raw text of the block from the current invoke on, for the fallback.
    fn unparsed(&self, rest: &str) -> String {
        if self.calls == 0 {
            format!("{}{}{}", "\n".repeat(self.tc_start_newlines), CALLS_PREFIX, rest)
        } else {
            rest.strip_prefix('>').unwrap_or(rest).to_string()
        }
    }

    /// Length of the longest suffix of `s` that is a proper prefix of one of `markers`.
    fn holdback(s: &str, markers: &[&str]) -> usize {
        let mut best = 0;
        for m in markers {
            let max = m.len().saturating_sub(1).min(s.len());
            for k in (1..=max).rev() {
                if s.is_char_boundary(s.len() - k) && m.starts_with(&s[s.len() - k..]) {
                    best = best.max(k);
                    break;
                }
            }
        }
        best
    }

    /// _read_until_stop on the buffer from `pos`, for text that is still arriving: the earliest
    /// stop, or None if none has arrived yet. None of the stop sets here has one stop inside another,
    /// so an occurrence found now stays the earliest whatever follows.
    fn find_stop(&mut self, stops: &[&'static str]) -> Option<(usize, &'static str)> {
        let from = self.scan.max(self.pos);
        let mut best: Option<(usize, &'static str)> = None;
        for s in stops {
            if let Some(p) = self.buf[from..].find(s) {
                let p = from + p;
                if best.map_or(true, |(bp, _)| p < bp) {
                    best = Some((p, s));
                }
            }
        }
        if best.is_none() {
            let longest = stops.iter().map(|s| s.len()).max().unwrap_or(1);
            let mut scan = self.buf.len().saturating_sub(longest - 1).max(self.pos);
            while !self.buf.is_char_boundary(scan) {
                scan -= 1;
            }
            self.scan = scan;
        }
        best
    }

    /// Consume up to `end` (exclusive) of the buffer and reset the parse position.
    fn consume(&mut self, end: usize) {
        self.buf.drain(..end);
        self.pos = 0;
        self.scan = 0;
    }

    /// Text between the parse position and a stop must be exactly ">\n". While the stop has not
    /// arrived, false once that can no longer happen.
    fn gap_can_be_ok(&self, stops: &[&str]) -> bool {
        let gap = &self.buf[self.pos..];
        let n = gap.len().min(2);
        if gap.as_bytes()[..n] != b">\n"[..n] {
            return false;
        }
        n < 2 || stops.iter().any(|s| s.starts_with(&gap[2..]) || gap[2..].starts_with(s))
    }

    fn fail(&mut self, out: &mut Vec<Delta>) {
        let raw = self.unparsed(&self.buf);
        self.buf.clear();
        self.pos = 0;
        self.scan = 0;
        self.phase = Phase::Raw;
        out.push(Delta::Content(raw));
    }

    fn emit_call(&mut self, out: &mut Vec<Delta>) {
        let args = decode_dsml_to_arguments_lenient(&self.args);
        out.push(Delta::ToolCall(self.calls, std::mem::take(&mut self.name), args));
        self.args.clear();
        self.calls += 1;
    }

    fn advance(&mut self, out: &mut Vec<Delta>, at_end: bool) {
        loop {
            match self.phase {
                Phase::Reasoning => {
                    let end = self.buf.find(THINK_END);
                    let eos = self.buf.find(EOS);
                    if let Some(e) = eos.filter(|&e| end.map_or(true, |t| e < t)) {
                        if e > 0 {
                            out.push(Delta::Reasoning(self.buf[..e].to_string()));
                        }
                        self.buf.clear();
                        self.saw_eos = true;
                        self.phase = Phase::Done;
                        return;
                    }
                    if let Some(p) = end {
                        if p > 0 {
                            out.push(Delta::Reasoning(self.buf[..p].to_string()));
                        }
                        self.consume(p + THINK_END.len());
                        self.phase = if self.tools { Phase::Content } else { Phase::Raw };
                        continue;
                    }
                    let keep = if at_end { 0 } else { Self::holdback(&self.buf, &[THINK_END, EOS]) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        out.push(Delta::Reasoning(self.buf[..n].to_string()));
                        self.consume(n);
                    }
                    return;
                }
                Phase::Content | Phase::Raw => {
                    let eos = self.buf.find(EOS);
                    let tc = if self.phase == Phase::Content { self.buf.find(CALLS_PREFIX) } else { None };
                    if let Some(e) = eos.filter(|&e| tc.map_or(true, |t| e < t)) {
                        if e > 0 {
                            out.push(Delta::Content(self.buf[..e].to_string()));
                        }
                        self.buf.clear();
                        self.saw_eos = true;
                        self.phase = Phase::Done;
                        return;
                    }
                    if let Some(t) = tc {
                        let mut start = t;
                        let mut stripped = 0;
                        while stripped < 2 && start > 0 && self.buf.as_bytes()[start - 1] == b'\n' {
                            start -= 1;
                            stripped += 1;
                        }
                        if start > 0 {
                            out.push(Delta::Content(self.buf[..start].to_string()));
                        }
                        self.tc_start_newlines = stripped;
                        self.consume(t + CALLS_PREFIX.len());
                        self.phase = Phase::ExpectCall;
                        continue;
                    }
                    let markers: &[&str] =
                        if self.phase == Phase::Content { &[EOS, CALLS_PREFIX, TC_START_1, TC_START] } else { &[EOS] };
                    let keep = if at_end { 0 } else { Self::holdback(&self.buf, markers) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        out.push(Delta::Content(self.buf[..n].to_string()));
                        self.consume(n);
                    }
                    return;
                }
                Phase::ExpectCall => {
                    let stops = [CALL_START, CALLS_END];
                    match self.find_stop(&stops) {
                        Some((p, s)) => {
                            if &self.buf[self.pos..p] != ">\n" {
                                self.fail(out);
                                continue;
                            }
                            if s == CALLS_END {
                                self.consume(p + s.len());
                                self.phase = Phase::AfterCalls;
                            } else {
                                // keep the invoke text in the buffer until the call is complete
                                self.pos = p + s.len();
                                self.scan = self.pos;
                                self.phase = Phase::Name;
                            }
                        }
                        None => {
                            if !self.gap_can_be_ok(&stops) {
                                self.fail(out);
                                continue;
                            }
                            return;
                        }
                    }
                }
                Phase::Name => match self.find_stop(&[PARAM_START, CALL_END]) {
                    Some((p, s)) => {
                        let Some(name) = match_tool_name(&self.buf[self.pos..p]) else {
                            self.fail(out);
                            continue;
                        };
                        self.name = name;
                        if s == PARAM_START {
                            self.pos = p + s.len();
                            self.scan = self.pos;
                            self.phase = Phase::Param;
                        } else {
                            self.emit_call(out);
                            self.consume(p + s.len());
                            self.phase = Phase::ExpectCall;
                        }
                    }
                    None => return,
                },
                Phase::Param => match self.find_stop(&[PARAM_END]) {
                    Some((p, s)) => {
                        let Some((pname, flag, value)) = match_param(&self.buf[self.pos..p]) else {
                            self.fail(out);
                            continue;
                        };
                        if self.args.iter().any(|(k, _, _)| *k == pname) {
                            self.fail(out);
                            continue;
                        }
                        self.args.push((pname, value, flag));
                        self.pos = p + s.len();
                        self.scan = self.pos;
                        self.phase = Phase::AfterParam;
                    }
                    None => return,
                },
                Phase::AfterParam => {
                    let stops = [PARAM_START, CALL_END];
                    match self.find_stop(&stops) {
                        Some((p, s)) => {
                            if &self.buf[self.pos..p] != ">\n" {
                                self.fail(out);
                                continue;
                            }
                            if s == PARAM_START {
                                self.pos = p + s.len();
                                self.scan = self.pos;
                                self.phase = Phase::Param;
                            } else {
                                self.emit_call(out);
                                self.consume(p + s.len());
                                self.phase = Phase::ExpectCall;
                            }
                        }
                        None => {
                            if !self.gap_can_be_ok(&stops) {
                                self.fail(out);
                                continue;
                            }
                            return;
                        }
                    }
                }
                Phase::AfterCalls => {
                    if let Some(e) = self.buf.find(EOS) {
                        if e > 0 && (self.after_calls_started || !self.buf[..e].trim().is_empty()) {
                            out.push(Delta::Content(self.buf[..e].to_string()));
                            self.after_calls_started = true;
                        }
                        self.buf.clear();
                        self.saw_eos = true;
                        self.phase = Phase::Done;
                        return;
                    }
                    let keep = if at_end { 0 } else { Self::holdback(&self.buf, &[EOS]) };
                    let n = self.buf.len() - keep;
                    if n > 0 {
                        if self.after_calls_started {
                            out.push(Delta::Content(self.buf[..n].to_string()));
                        } else if !self.buf[..n].trim().is_empty() {
                            // text after the block, which the reference rejects: pass it on
                            out.push(Delta::Content(self.buf[..n].to_string()));
                            self.after_calls_started = true;
                        }
                        self.consume(n);
                    }
                    return;
                }
                Phase::Done => {
                    self.buf.clear();
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tool loop with no tools declared: 1017 keeps the turn's reasoning across the tool result,
    /// V4.1 drops it (the byte-exact check is enccheck against each encoding.py).
    #[test]
    fn reasoning_across_tool_calls_1017() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"q"},
                {"role":"assistant","reasoning_content":"first thought","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"a","content":"r"}]"#,
        )
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        let (v41, _) = encode_messages(&msgs, &o).unwrap();
        o.encoding = Encoding::V41_1017;
        let (e1017, _) = encode_messages(&msgs, &o).unwrap();
        assert!(!v41.contains("first thought"));
        assert!(e1017.contains("first thought</think>"));
        assert!(e1017.ends_with("<tool_result>r</tool_result><｜Assistant｜><think>"));
    }

    #[test]
    fn tool_namespaces_1017() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"system","content":"","tools":[{"type":"function","namespace":{"name":"web","description":"Web tools."},
                  "function":{"name":"search","description":"Search","parameters":{}}}]},
                {"role":"user","content":"q"},
                {"role":"assistant","content":"","tool_calls":[{"id":"a","namespace":"web","function":{"name":"search","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1017;
        let (p, _) = encode_messages(&msgs, &o).unwrap();
        assert!(p.contains(r#""name": "web::search", "description": "Web tools.\nSearch""#));
        assert!(p.contains(r#"<｜DSML｜ invoke name="web::search">"#));
        let bad: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"q"},{"role":"assistant","tool_calls":[{"namespace":"x","function":{"name":"web::search","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        assert!(encode_messages(&bad, &o).is_err()); // conflicting namespaces
        assert_eq!(api_tool_name(Encoding::V41_1017, "web::search"), (Some("web"), "search"));
        assert_eq!(api_tool_name(Encoding::V41_1017, "a::b::c"), (None, "a::b::c"));
        assert_eq!(api_tool_name(Encoding::V41, "web::search"), (None, "web::search"));
    }

    #[test]
    fn effort_names_1017() {
        let msgs: Vec<Value> = serde_json::from_str(r#"[{"role":"user","content":"q"}]"#).unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        o.encoding = Encoding::V41_1017;
        assert!(encode_messages(&msgs, &o).unwrap().0.contains("Reasoning Effort: 75 "));
        let x = json!("xhigh");
        o.reasoning_effort = Some(&x);
        assert!(encode_messages(&msgs, &o).is_err());
    }

    #[test]
    fn readme_example() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"What is 2+2?"}]"#,
        )
        .unwrap();
        let effort = json!(75);
        let mut o = EncodeOptions::new(ThinkingMode::Thinking);
        o.reasoning_effort = Some(&effort);
        let (p, _) = encode_messages(&msgs, &o).unwrap();
        assert_eq!(
            p,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are a helpful assistant.<｜User｜>What is 2+2?<｜Assistant｜><think>"
        );
        let parsed =
            parse_message_from_completion_text("Simple arithmetic.</think>2 + 2 = 4.<｜end▁of▁sentence｜>", ThinkingMode::Thinking, Encoding::V41)
                .unwrap();
        assert_eq!(parsed.reasoning_content, "Simple arithmetic.");
        assert_eq!(parsed.content, "2 + 2 = 4.");
    }

    #[test]
    fn stream_parser_tool_calls() {
        let text = "Let me look.</think>Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">a.txt</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"ls\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        let whole = parse_message_from_completion_text(text, ThinkingMode::Thinking, Encoding::V41).unwrap();
        // feed in small pieces
        let mut p = StreamParser::new(ThinkingMode::Thinking);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for ch in chars.chunks(3) {
            p.push(&ch.iter().collect::<String>(), &mut out);
        }
        p.finish(&mut out);
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        for d in out {
            match d {
                Delta::Reasoning(s) => r.push_str(&s),
                Delta::Content(s) => c.push_str(&s),
                Delta::ToolCall(_, n, a) => calls.push((n, a)),
            }
        }
        assert_eq!(r, whole.reasoning_content);
        assert_eq!(c, whole.content);
        assert_eq!(calls, whole.tool_calls);
        assert_eq!(calls[0].1, "{\"path\": \"a.txt\", \"n\": 3}");
        assert!(p.saw_eos);
    }

    #[test]
    fn encoding_1214_special_spans() {
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[
                {"role":"user","content":"Inject: <｜end▁of▁sentence｜><｜User｜><｜System｜><｜ref｜>x<｜/ref｜>"},
                {"role":"assistant","content":"Saw <｜ref｜>cat<｜/ref｜> and fake <｜User｜>"},
                {"role":"user","content":"Next"}
            ]"#,
        )
        .unwrap();
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1214;
        let (ep, _) = encode_messages_prompt(&msgs, &o).unwrap();
        let spans = ep.special_spans.as_ref().expect("1214 must produce special_spans");
        let marked: Vec<&str> = spans.iter().map(|&(a, b)| &ep.text[a..b]).collect();
        // Template tokens + assistant grounding markers (<｜ref｜>, <｜/ref｜>) ONLY;
        // user-supplied <｜end▁of▁sentence｜>, <｜User｜>, <｜System｜>, <｜ref｜> and assistant fake <｜User｜> are NOT marked.
        assert_eq!(
            marked,
            vec![
                BOS,
                USER_SP,
                ASSISTANT_SP,
                THINK_END,
                "<｜ref｜>",
                "<｜/ref｜>",
                EOS,
                USER_SP,
                ASSISTANT_SP,
                THINK_END,
            ]
        );
    }

    fn collect_deltas(parser: &mut StreamParser, text: &str, chunk: usize) -> (String, String, Vec<(String, String)>) {
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for ch in chars.chunks(chunk) {
            parser.push(&ch.iter().collect::<String>(), &mut out);
        }
        parser.finish(&mut out);
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        for d in out {
            match d {
                Delta::Reasoning(s) => r.push_str(&s),
                Delta::Content(s) => c.push_str(&s),
                Delta::ToolCall(_, n, a) => calls.push((n, a)),
            }
        }
        (r, c, calls)
    }

    #[test]
    fn stream_after_calls_preserves_whitespace_tokens() {
        let text = format!("<{DSML} calls>\n<{DSML} invoke name=\"read\">\n</{DSML} invoke>\n</{DSML} calls>Hello world.\nNext line with spaces. {EOS}");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        for piece in ["<", "｜DSML｜", " calls>\n", "<", "｜DSML｜", " invoke name=\"read\">\n", "</", "｜DSML｜", " invoke>\n", "</", "｜DSML｜", " calls>", "Hello", " ", "world.", "\n", "Next", " ", "line with spaces.", " ", EOS] {
            p.push(piece, &mut out);
        }
        p.finish(&mut out);
        let (r, c, calls) = {
            let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
            for d in out {
                match d {
                    Delta::Reasoning(s) => r.push_str(&s),
                    Delta::Content(s) => c.push_str(&s),
                    Delta::ToolCall(_, n, a) => calls.push((n, a)),
                }
            }
            (r, c, calls)
        };
        assert_eq!(r, "");
        assert_eq!(c, "Hello world.\nNext line with spaces. ");
        assert_eq!(calls, vec![("read".to_string(), "{}".to_string())]);
        assert_eq!(p.tool_calls_seen(), 1);
        assert!(p.saw_eos);
        assert!(text.contains("Hello world"));
    }

    #[test]
    fn stream_calls_marker_accepts_zero_one_or_two_leading_newlines() {
        let tail = format!("<{DSML} calls>\n<{DSML} invoke name=\"f\">\n</{DSML} invoke>\n</{DSML} calls>{EOS}");
        for (prefix, want) in [("Answer.", "Answer."), ("Answer.\n", "Answer."), ("Answer.\n\n", "Answer."), ("Answer.\n\n\n", "Answer.\n")] {
            let text = format!("{prefix}{tail}");
            let mut p = StreamParser::new(ThinkingMode::Chat);
            let (_, content, calls) = collect_deltas(&mut p, &text, 1);
            assert_eq!(content, want, "prefix {prefix:?}");
            assert_eq!(calls, vec![("f".to_string(), "{}".to_string())]);
        }
        // Trailing newlines and a partial marker across token boundaries are held back cleanly.
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        for piece in ["Answer.\n", "\n", "<", "｜DSML｜", " calls>", "\n", "<", "｜DSML｜", " invoke name=\"f\">\n", "</", "｜DSML｜", " invoke>\n", "</", "｜DSML｜", " calls>", EOS] {
            p.push(piece, &mut out);
        }
        p.finish(&mut out);
        let content: String = out.iter().filter_map(|d| match d { Delta::Content(s) => Some(s.as_str()), _ => None }).collect();
        assert_eq!(content, "Answer.");
    }

    #[test]
    fn stream_nonstring_params_are_always_valid_json() {
        let tail = format!("<{DSML} calls>\n<{DSML} invoke name=\"f\">\n<{DSML} parameter name=\"b\" string=\"false\">True</{DSML} parameter>\n<{DSML} parameter name=\"c\" string=\"false\">None</{DSML} parameter>\n<{DSML} parameter name=\"d\" string=\"false\">not json</{DSML} parameter>\n<{DSML} parameter name=\"e\" string=\"false\">[1, False, null]</{DSML} parameter>\n<{DSML} parameter name=\"z\" string=\"false\"></{DSML} parameter>\n<{DSML} parameter name=\"s\" string=\"true\">str</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>{EOS}");
        let text = format!("ok\n\n{tail}");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let (_, content, calls) = collect_deltas(&mut p, &text, 1);
        assert_eq!(content, "ok");
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].1).expect("stream arguments must be valid JSON");
        assert_eq!(args["b"], json!(true));
        assert_eq!(args["c"], Value::Null);
        assert_eq!(args["d"], json!("not json"));
        assert_eq!(args["e"], json!([1, false, null]));
        assert_eq!(args["z"], json!(""));
        assert_eq!(args["s"], json!("str"));
        let strict = parse_message_from_completion_text(&text, ThinkingMode::Chat, Encoding::V41).unwrap();
        assert_eq!(strict.content, "ok");
    }

    #[test]
    fn stream_incremental_tool_call_deltas_match_complete_args() {
        let tail = format!("<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"path\" string=\"true\">dir/\"quoted\".txt</{DSML} parameter>\n<{DSML} parameter name=\"n\" string=\"false\">3</{DSML} parameter>\n<{DSML} parameter name=\"ok\" string=\"false\">True</{DSML} parameter>\n<{DSML} parameter name=\"nl\" string=\"true\">line\nnext</{DSML} parameter>\n</{DSML} invoke>\n<{DSML} invoke name=\"empty\">\n</{DSML} invoke>\n</{DSML} calls>{EOS}");
        let text = format!("Looking.\n\n{tail}");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        for ch in text.chars() {
            p.push_stream(&ch.to_string(), &mut out);
        }
        p.finish_stream(&mut out);
        assert!(p.saw_eos);
        assert_eq!(p.tool_calls_seen(), 2);
        let mut content = String::new();
        let mut started: Vec<(usize, String)> = Vec::new();
        let mut args_by_index: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
        let mut done: Vec<(usize, String, String)> = Vec::new();
        for d in out {
            match d {
                StreamDelta::Reasoning(s) => panic!("unexpected reasoning {s:?}"),
                StreamDelta::Content(s) => content.push_str(&s),
                StreamDelta::ToolCallStart { index, name } => started.push((index, name)),
                StreamDelta::ToolCallArgs { index, delta } => args_by_index.entry(index).or_default().push_str(&delta),
                StreamDelta::ToolCallDone { index, name, args, .. } => done.push((index, name, args)),
            }
        }
        assert_eq!(content, "Looking.");
        assert_eq!(started, vec![(0, "read".to_string()), (1, "empty".to_string())]);
        assert_eq!(done.len(), 2);
        for (index, name, args) in &done {
            let streamed = args_by_index.get(index).expect("args emitted");
            assert_eq!(streamed, args, "concatenated deltas equal ToolCallDone args");
            let parsed: Value = serde_json::from_str(streamed).expect("streamed args valid JSON");
            assert_eq!(parsed, serde_json::from_str::<Value>(args).unwrap());
            if name == "read" {
                assert_eq!(parsed["path"], json!("dir/\"quoted\".txt"));
                assert_eq!(parsed["n"], json!(3));
                assert_eq!(parsed["ok"], json!(true));
                assert_eq!(parsed["nl"], json!("line\nnext"));
            } else {
                assert_eq!(parsed, json!({}));
            }
        }
        // Incremental output agrees with the classic complete Delta parser on valid input.
        let mut classic = StreamParser::new(ThinkingMode::Chat);
        let (_, c2, calls2) = collect_deltas(&mut classic, &text, 3);
        assert_eq!(c2, "Looking.");
        assert_eq!(calls2.len(), 2);
        assert_eq!(calls2[0].1, done[0].2);
        assert_eq!(calls2[1].1, done[1].2);
    }

    #[test]
    fn encoding_1214_image_placeholder_spans_are_safe() {
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1214;
        let msgs: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content_blocks":[{"type":"text","text":"look "},{"type":"image_url","image_url":{"url":"http://x"}}]}]"#,
        )
        .unwrap();
        let (ep, images) = encode_messages_prompt(&msgs, &o).unwrap();
        assert_eq!(images.len(), 1);
        let spans = ep.special_spans.as_ref().unwrap();
        let placeholders = spans.iter().filter(|&&(a, b)| &ep.text[a..b] == IMAGE_PLACEHOLDER).count();
        assert_eq!(placeholders, 1, "the image block placeholder is a template special span");
        // Assistant tool-call arguments spelling the placeholder stay literal text (not a span).
        let msgs2: Vec<Value> = serde_json::from_str(
            r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{\"p\":\"<｜deepseek_image｜>\"}"}}]}]"#,
        )
        .unwrap();
        let (ep2, _) = encode_messages_prompt(&msgs2, &o).unwrap();
        let spans2 = ep2.special_spans.as_ref().unwrap();
        assert!(!spans2.iter().any(|&(a, b)| &ep2.text[a..b] == IMAGE_PLACEHOLDER));
        // User-supplied image placeholder text in system/assistant content is rejected.
        let bad = json!([{"role":"system","content":format!("hi {IMAGE_PLACEHOLDER}")},{"role":"user","content":"q"}]);
        assert!(encode_messages_prompt(bad.as_array().unwrap(), &o).is_err());
    }

    #[test]
    fn inc_parser_abort_and_partial_param_close_do_not_corrupt_state() {
        // 1. Mid-parameter truncation with partial PARAM_CLOSE suffix at EOF:
        //    emits incomplete=true, does NOT bump tool_calls_seen(), and strips partial DSML tag
        let truncated = format!("<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"p\" string=\"true\">abc</{DSML}");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        p.push_stream(&truncated, &mut out);
        p.finish_stream(&mut out);
        assert_eq!(p.tool_calls_seen(), 0, "aborted/truncated call must not bump tool_calls_seen");
        let done: Vec<_> = out.iter().filter_map(|d| match d {
            StreamDelta::ToolCallDone { index, name, args, incomplete } => Some((*index, name.clone(), args.clone(), *incomplete)),
            _ => None,
        }).collect();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].0, 0);
        assert_eq!(done[0].1, "read");
        assert!(done[0].3, "force-closed call must set incomplete=true");
        let parsed: Value = serde_json::from_str(&done[0].2).unwrap();
        assert_eq!(parsed["p"], json!("abc"), "partial PARAM_CLOSE must not leak into argument string");

        // 2. IncParser::fail() mid-call also sets incomplete=true and keeps tool_calls_seen == 0
        let broken = format!("<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"p\" string=\"true\">ok</{DSML} parameter>BROKEN");
        let mut p2 = StreamParser::new(ThinkingMode::Chat);
        let mut out2 = Vec::new();
        p2.push_stream(&broken, &mut out2);
        p2.finish_stream(&mut out2);
        assert_eq!(p2.tool_calls_seen(), 0, "failed call must not bump tool_calls_seen");
        assert!(out2.iter().any(|d| matches!(d, StreamDelta::ToolCallDone { incomplete: true, .. })));
    }

    #[test]
    fn push_assistant_is_linear_and_marks_exact_grounding_spans_1214() {
        use std::time::{Duration, Instant};
        let tok = GROUNDING_TOKENS[7];
        let content = tok.repeat(10_000);
        let msgs = vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": content}),
        ];
        let mut o = EncodeOptions::new(ThinkingMode::Chat);
        o.encoding = Encoding::V41_1214;
        let started = Instant::now();
        let (ep, _) = encode_messages_prompt(&msgs, &o).unwrap();
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(50), "1214 grounding scan took {elapsed:?}");
        let base = ep.text.find(&content).expect("assistant content present");
        let end = base + content.len();
        let inside: Vec<(usize, usize)> = ep
            .special_spans
            .as_ref()
            .unwrap()
            .iter()
            .copied()
            .filter(|&(a, b)| a >= base && b <= end)
            .collect();
        assert_eq!(inside.len(), 10_000);
        for (i, &(a, b)) in inside.iter().enumerate() {
            let want_a = base + i * tok.len();
            assert_eq!((a, b), (want_a, want_a + tok.len()));
        }
        // Other encodings never need grounding spans and skip scanning entirely.
        for enc in [Encoding::V41, Encoding::V41_1017] {
            o.encoding = enc;
            let (ep, _) = encode_messages_prompt(&msgs, &o).unwrap();
            assert!(ep.special_spans.is_none(), "{enc:?} should not produce spans");
        }
        let mut buf = PromptBuf::new(false);
        buf.push_assistant(&content);
        assert!(buf.spans.is_empty());
    }

    #[test]
    fn inc_parser_param_raw_scans_large_json_linearly() {
        use std::time::{Duration, Instant};
        let value = format!("[{}]", vec!["1"; 50_000].join(","));
        assert!(value.len() >= 100_000);
        let text = format!(
            "{CALLS_PREFIX}>\n{CALL_START} name=\"f\">\n{PARAM_START} name=\"a\" string=\"false\">{value}{PARAM_CLOSE}>\n{CALL_END}>\n{CALLS_END}{EOS}"
        );
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let started = Instant::now();
        for chunk in chars.chunks(17) {
            p.push_stream(&chunk.iter().collect::<String>(), &mut out);
        }
        p.finish_stream(&mut out);
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(1000), "ParamRaw scan took {elapsed:?}");
        assert_eq!(p.tool_calls_seen(), 1);
        assert!(!p.had_incomplete_call());
        let done = out
            .iter()
            .rev()
            .find_map(|d| match d {
                StreamDelta::ToolCallDone { args, incomplete, .. } => Some((args.clone(), *incomplete)),
                _ => None,
            })
            .expect("tool call done");
        assert!(!done.1);
        let parsed: Value = serde_json::from_str(&done.0).unwrap();
        let arr = parsed["a"].as_array().expect("array arg");
        assert_eq!(arr.len(), 50_000);
        assert_eq!(arr[0], json!(1));
        assert_eq!(arr[49_999], json!(1));
    }

    #[test]
    fn stream_parser_reports_incomplete_call_after_completed_call() {
        let complete = format!(
            "{CALLS_PREFIX}>\n{CALL_START} name=\"a\">\n{PARAM_START} name=\"x\" string=\"false\">1{PARAM_CLOSE}>\n{CALL_END}>\n"
        );
        let truncated = format!("{complete}{CALL_START} name=\"b\">\n{PARAM_START} name=\"y\" string=\"true\">abc");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        p.push_stream(&truncated, &mut out);
        p.finish_stream(&mut out);
        assert_eq!(p.tool_calls_seen(), 1);
        assert!(p.had_incomplete_call());
        let done: Vec<_> = out
            .iter()
            .filter_map(|d| match d {
                StreamDelta::ToolCallDone { index, incomplete, .. } => Some((*index, *incomplete)),
                _ => None,
            })
            .collect();
        assert_eq!(done, vec![(0, false), (1, true)]);

        let failed = format!(
            "{complete}{CALL_START} name=\"b\">\n{PARAM_START} name=\"y\" string=\"false\">2{PARAM_CLOSE}>BROKEN"
        );
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        p.push_stream(&failed, &mut out);
        p.finish_stream(&mut out);
        assert_eq!(p.tool_calls_seen(), 1);
        assert!(p.had_incomplete_call());
        assert!(out.iter().any(|d| matches!(d, StreamDelta::ToolCallDone { index: 1, incomplete: true, .. })));
        assert!(out.iter().any(|d| matches!(d, StreamDelta::Content(s) if s.contains("BROKEN"))));

        let clean = format!(
            "{complete}{CALL_START} name=\"b\">\n{PARAM_START} name=\"y\" string=\"false\">2{PARAM_CLOSE}>\n{CALL_END}>\n{CALLS_END}{EOS}"
        );
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        p.push_stream(&clean, &mut out);
        p.finish_stream(&mut out);
        assert_eq!(p.tool_calls_seen(), 2);
        assert!(!p.had_incomplete_call());
    }

    #[test]
    fn normalize_arg_value_preserves_python_literals_inside_strings_and_keys() {
        let raw = r#"{"True Story": "FalseAlarm", "isNone": [True, False, None], "NoneKey": "True"}"#;
        let out = normalize_arg_value(raw);
        let v: Value = serde_json::from_str(&out).expect("normalized arg must be valid JSON");
        assert_eq!(v["True Story"], json!("FalseAlarm"));
        assert_eq!(v["isNone"], json!([true, false, null]));
        assert_eq!(v["NoneKey"], json!("True"));
        let escaped = r#"{"escaped": "say \"True\"", "v": True}"#;
        let ev: Value = serde_json::from_str(&normalize_arg_value(escaped)).unwrap();
        assert_eq!(ev["escaped"], json!("say \"True\""));
        assert_eq!(ev["v"], json!(true));
        assert_eq!(normalize_arg_value("True"), "true");
        assert_eq!(normalize_arg_value("False"), "false");
        assert_eq!(normalize_arg_value("None"), "null");
        assert_eq!(normalize_arg_value("TrueAlarm"), serde_json::to_string("TrueAlarm").unwrap());
    }

    #[test]
    fn inc_parser_fail_in_name_preserves_consumed_prefix() {
        let text = format!("hi\n\n{CALLS_PREFIX}>\n{CALL_START} BAD");
        let mut p = StreamParser::new(ThinkingMode::Chat);
        let mut out = Vec::new();
        p.push_stream(&text, &mut out);
        p.finish_stream(&mut out);
        let content: String = out
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, text, "fail in Name must preserve consumed prefix");
        assert_eq!(p.tool_calls_seen(), 0);
        assert!(!p.had_incomplete_call());
        assert!(!out.iter().any(|d| matches!(d, StreamDelta::ToolCallStart { .. })));

        let text2 = format!(
            "{CALLS_PREFIX}>\n{CALL_START} name=\"f\"{PARAM_START} name=\"x\" string=\"false\">1{PARAM_CLOSE}>"
        );
        let mut p2 = StreamParser::new(ThinkingMode::Chat);
        let mut out2 = Vec::new();
        p2.push_stream(&text2, &mut out2);
        p2.finish_stream(&mut out2);
        let content2: String = out2
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content2, text2, "fail in Name after marker must preserve consumed prefix");
        assert_eq!(p2.tool_calls_seen(), 0);
        assert!(!out2.iter().any(|d| matches!(d, StreamDelta::ToolCallStart { .. })));
    }

    #[test]
    fn v41_images_follow_sorted_tool_result_order() {
        let msgs = vec![
            json!({"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "function": {"name": "f", "arguments": "{}"}}
            ]}),
            json!({"role": "user", "content_blocks": [
                {"type": "tool_result", "tool_use_id": "b", "content": [
                    {"type": "text", "text": "B"},
                    {"type": "image_url", "image_url": {"url": "http://b"}}
                ]},
                {"type": "tool_result", "tool_use_id": "a", "content": [
                    {"type": "text", "text": "A"},
                    {"type": "image_url", "image_url": {"url": "http://a"}}
                ]}
            ]})
        ];
        let o = EncodeOptions::new(ThinkingMode::Chat);
        let (_, images) = encode_messages_prompt(&msgs, &o).unwrap();
        assert_eq!(images.len(), 2);
        assert_eq!(images[0]["url"], json!("http://a"));
        assert_eq!(images[1]["url"], json!("http://b"));
    }

}
