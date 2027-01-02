//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions (streaming and not), /health.
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{encode_messages_prompt, Delta, EncodeOptions, EncodedPrompt, Encoding, StreamDelta, StreamParser, ThinkingMode};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_GLP, FLAG_KEEP, FLAG_LOGPROBS, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::SessionTable;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub glp_model_name: Option<String>,
    pub api_key: Option<String>,
    /// Hard cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Default max_tokens when a request omits it (--default-max-tokens); bounded by max_tokens_cap.
    pub default_max_tokens: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the image encoder's address (host:port); None: image input is refused as before
    pub vision_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
    /// The most sessions kept in the session table (--max-sessions).
    pub max_sessions: usize,
    /// The most prompt tokens kept in the session table (--max-cache-tokens).
    pub max_cache_tokens: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// Monotonic counters for /metrics (sparkDash reads them as `tensorfold:*`).
///
/// `CACHED_TOTAL` counts the prompt tokens whose KV was reused, and those sit *inside*
/// `PROMPT_TOTAL` (see `Done::cached_tokens`): sparkDash derives prefill as `prompt - cached`,
/// so the two are a subset relation, never a partition. The clamp at the update site keeps that
/// true even if an engine ever reports a reuse length past the prompt it was handed.
static GEN_TOTAL: AtomicU64 = AtomicU64::new(0);
static PROMPT_TOTAL: AtomicU64 = AtomicU64::new(0);
static CACHED_TOTAL: AtomicU64 = AtomicU64::new(0);
static TTFT_US_SUM: AtomicU64 = AtomicU64::new(0);
static TTFT_COUNT: AtomicU64 = AtomicU64::new(0);
/// Prefill time as the engine measured it (`Done::prefill_us`: prefill started -> first token),
/// over completed requests. TTFT is not that quantity (it also covers the gate and the submit round
/// trip), so the prefill rate divides the computed tokens, `prompt - cached`, by these.
static PREFILL_US_SUM: AtomicU64 = AtomicU64::new(0);
static PREFILL_COUNT: AtomicU64 = AtomicU64::new(0);

/// A stored response's messages and metadata, bounded by byte size and TTL.
#[allow(dead_code)]
pub(crate) struct StoredResponse {
    pub messages: Arc<Vec<Value>>,
    pub glp: bool,
    pub owner: String,
    pub bytes: usize,
    pub created_at: u64,
}

/// Per-server bounded store of previous response histories (for `previous_response_id`).
/// Entries are isolated by GLP variant and owner, expire after a TTL, and are evicted oldest-first
/// when the entry count or total byte budget is exceeded.
#[allow(dead_code)]
pub(crate) struct ResponseHistory {
    map: HashMap<String, StoredResponse>,
    order: VecDeque<String>,
    total_bytes: usize,
}

#[allow(dead_code)]
impl ResponseHistory {
    pub(crate) const MAX_ENTRIES: usize = 2048;
    pub(crate) const MAX_BYTES: usize = 64 << 20;
    pub(crate) const MAX_ENTRY_BYTES: usize = 8 << 20;
    pub(crate) const TTL_SECS: u64 = 3600;

    fn evict_expired(&mut self, now: u64) {
        let expired: Vec<String> = self
            .map
            .iter()
            .filter(|(_, e)| now.saturating_sub(e.created_at) > Self::TTL_SECS)
            .map(|(id, _)| id.clone())
            .collect();
        if expired.is_empty() {
            return;
        }
        for id in &expired {
            if let Some(e) = self.map.remove(id) {
                self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
            }
        }
        self.order.retain(|id| self.map.contains_key(id));
    }

    fn evict_one(&mut self) {
        while let Some(id) = self.order.pop_front() {
            if let Some(e) = self.map.remove(&id) {
                self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
                return;
            }
        }
    }

    pub(crate) fn remember(&mut self, id: String, messages: Vec<Value>, glp: bool, owner: String) {
        let bytes = estimate_messages_bytes(&messages)
            .saturating_add(id.len())
            .saturating_add(owner.len())
            .saturating_add(32);
        if bytes > Self::MAX_ENTRY_BYTES {
            return;
        }
        let now = now_secs();
        self.evict_expired(now);
        if let Some(old) = self.map.remove(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            self.order.retain(|x| x != &id);
        }
        while !self.map.is_empty()
            && (self.map.len() >= Self::MAX_ENTRIES || self.total_bytes.saturating_add(bytes) > Self::MAX_BYTES)
        {
            self.evict_one();
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.order.push_back(id.clone());
        self.map.insert(
            id,
            StoredResponse { messages: Arc::new(messages), glp, owner, bytes, created_at: now },
        );
    }

    pub(crate) fn recall(&mut self, id: &str, glp: bool, owner: &str) -> Option<Arc<Vec<Value>>> {
        let now = now_secs();
        let state = match self.map.get(id) {
            None => return None,
            Some(e) if now.saturating_sub(e.created_at) > Self::TTL_SECS => 0,
            Some(e) if e.glp == glp && e.owner == owner => 1,
            Some(_) => 2,
        };
        match state {
            0 => {
                if let Some(e) = self.map.remove(id) {
                    self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
                    self.order.retain(|x| x != id);
                }
                None
            }
            1 => self.map.get(id).map(|e| Arc::clone(&e.messages)),
            _ => None,
        }
    }

    pub(crate) fn remove(&mut self, id: &str, owner: &str) -> bool {
        let matches = self.map.get(id).is_some_and(|e| e.owner == owner);
        if !matches {
            return false;
        }
        if let Some(e) = self.map.remove(id) {
            self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
            self.order.retain(|x| x != id);
            true
        } else {
            false
        }
    }

    pub(crate) fn get_meta(&mut self, id: &str, owner: &str) -> Option<(Arc<Vec<Value>>, bool, u64)> {
        let now = now_secs();
        let expired = match self.map.get(id) {
            None => return None,
            Some(e) => now.saturating_sub(e.created_at) > Self::TTL_SECS,
        };
        if expired {
            if let Some(e) = self.map.remove(id) {
                self.total_bytes = self.total_bytes.saturating_sub(e.bytes);
                self.order.retain(|x| x != id);
            }
            return None;
        }
        let e = self.map.get(id)?;
        (e.owner == owner).then(|| (Arc::clone(&e.messages), e.glp, e.created_at))
    }
}

#[allow(dead_code)]
impl Default for ResponseHistory {
    fn default() -> Self {
        ResponseHistory { map: HashMap::new(), order: VecDeque::new(), total_bytes: 0 }
    }
}

fn estimate_json_bytes(v: &Value) -> usize {
    match v {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    1 + decimal_len(i.unsigned_abs())
                } else {
                    decimal_len(i as u64)
                }
            } else if let Some(u) = n.as_u64() {
                decimal_len(u)
            } else {
                8
            }
        }
        Value::String(s) => {
            let mut n = 2usize;
            for &b in s.as_bytes() {
                n = n.saturating_add(if b == b'"' || b == b'\\' {
                    2
                } else if b < 0x20 {
                    6
                } else {
                    1
                });
            }
            n
        }
        Value::Array(a) => {
            let mut n = 2usize;
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    n = n.saturating_add(1);
                }
                n = n.saturating_add(estimate_json_bytes(x));
            }
            n
        }
        Value::Object(o) => {
            let mut n = 2usize;
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    n = n.saturating_add(1);
                }
                n = n.saturating_add(2).saturating_add(estimate_json_string_bytes(k)).saturating_add(1);
                n = n.saturating_add(estimate_json_bytes(x));
            }
            n
        }
    }
}

fn estimate_json_string_bytes(s: &str) -> usize {
    let mut n = 0usize;
    for &b in s.as_bytes() {
        n = n.saturating_add(if b == b'"' || b == b'\\' {
            2
        } else if b < 0x20 {
            6
        } else {
            1
        });
    }
    n
}

fn decimal_len(mut n: u64) -> usize {
    let mut len = 1usize;
    while n >= 10 {
        n /= 10;
        len += 1;
    }
    len
}

fn estimate_messages_bytes(messages: &[Value]) -> usize {
    let mut n = 2usize;
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            n = n.saturating_add(1);
        }
        n = n.saturating_add(estimate_json_bytes(m));
    }
    n
}

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    /// vision: deterministic inline image metadata (sha256 -> rows, hash), bounded LRU
    pub image_meta_cache: Mutex<crate::vision::ImageMetaCache>,
    pub(crate) sessions: Mutex<SessionTable>,
    /// Concurrency limit for blocking tokenize/decode work.
    pub(crate) tokenize_sem: Arc<tokio::sync::Semaphore>,
    /// Bounded per-server response history for previous_response_id.
    #[allow(dead_code)]
    pub(crate) response_history: Mutex<ResponseHistory>,
    think_end_id: Option<u32>,
    counter: AtomicU64,
    pub(crate) created_at: u64,
    /// The last engine connection epoch whose stale image sessions have been cleared.
    last_engine_epoch: AtomicU64,
    /// Minimum prefilled prompt tokens for a cancelled request to keep its prefix snapshot.
    cancel_keep_min_tok: AtomicUsize,
    /// Milliseconds between empty-delta OpenAI SSE data chunks while waiting for the next engine
    /// event; 0 disables them.
    sse_data_keepalive_ms: AtomicU64,
}

/// C++ `std::max(0, std::atoi(getenv("DSGB10_CANCEL_KEEP_MIN_TOK")))` parity:
/// unset defaults to 16384; set parses a leading signed decimal integer (ASCII whitespace
/// trimmed), clamping negatives and parse failures to 0.
pub(crate) fn parse_cancel_keep_min_tok(raw: Option<&str>) -> usize {
    let Some(s) = raw else { return 16384 };
    let s = s.trim_matches(|c: char| c.is_ascii_whitespace());
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'+') => (false, &s[1..]),
        Some(b'-') => (true, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            break;
        }
        v = v.saturating_mul(10).saturating_add((b - b'0') as i64);
    }
    if neg {
        v = -v;
    }
    v.max(0) as usize
}

/// Seconds between empty-delta OpenAI SSE data chunks while `next_stream` waits, so proxies that
/// strip SSE `: keep-alive` comments (litellm) never hit `UND_ERR_BODY_TIMEOUT`. Unset defaults to
/// `DEFAULT_SSE_DATA_KEEPALIVE_S`; a leading signed decimal integer <= 0, non-numeric input, or
/// trailing non-whitespace characters (e.g. `15ms`, `1.5`) disables it; positive values are clamped
/// to 1..=3600 s.
pub(crate) const DEFAULT_SSE_DATA_KEEPALIVE_S: u64 = 15;

pub(crate) fn parse_sse_data_keepalive_ms(raw: Option<&str>) -> u64 {
    let Some(s) = raw else { return DEFAULT_SSE_DATA_KEEPALIVE_S * 1000 };
    let s = s.trim_matches(|c: char| c.is_ascii_whitespace());
    let (neg, digits) = match s.as_bytes().first() {
        Some(b'+') => (false, &s[1..]),
        Some(b'-') => (true, &s[1..]),
        _ => (false, s),
    };
    let mut v: u64 = 0;
    let mut any = false;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            return 0;
        }
        any = true;
        v = v.saturating_mul(10).saturating_add((b - b'0') as u64);
    }
    if !any || neg || v == 0 {
        return 0;
    }
    v.min(3600) * 1000
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id("</think>");
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        let sessions = Mutex::new(SessionTable::new(cfg.max_sessions, cfg.max_cache_tokens));
        let created_at = now_secs();
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            image_rows,
            image_meta_cache: Mutex::new(crate::vision::ImageMetaCache::new(4096)),
            sessions,
            tokenize_sem: Arc::new(tokio::sync::Semaphore::new(4)),
            response_history: Mutex::new(ResponseHistory::default()),
            think_end_id,
            counter: AtomicU64::new(0),
            created_at,
            last_engine_epoch: AtomicU64::new(0),
            cancel_keep_min_tok: AtomicUsize::new(parse_cancel_keep_min_tok(
                std::env::var("DSGB10_CANCEL_KEEP_MIN_TOK").ok().as_deref(),
            )),
            sse_data_keepalive_ms: AtomicU64::new(parse_sse_data_keepalive_ms(
                std::env::var("DSGB10_SSE_DATA_KEEPALIVE_S").ok().as_deref(),
            )),
        })
    }

    pub(crate) fn cancel_keep_min_tok(&self) -> usize {
        self.cancel_keep_min_tok.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn set_cancel_keep_min_tok(&self, n: usize) {
        self.cancel_keep_min_tok.store(n, Ordering::Relaxed);
    }

    pub(crate) fn sse_data_keepalive(&self) -> Duration {
        Duration::from_millis(self.sse_data_keepalive_ms.load(Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(crate) fn set_sse_data_keepalive(&self, d: Duration) {
        let ms = if !d.is_zero() && d.as_millis() == 0 { 1 } else { d.as_millis().min(u64::MAX as u128) as u64 };
        self.sse_data_keepalive_ms.store(ms, Ordering::Relaxed);
    }

    /// After an engine restart (a new HELLO handshake epoch), rank 0's image sessions are gone:
    /// clear our stale table entries so no request forks from a session the engine no longer holds.
    pub(crate) fn sync_engine_epoch(&self) -> u64 {
        let epoch = self.engine.epoch();
        if self.last_engine_epoch.fetch_max(epoch, Ordering::AcqRel) < epoch {
            self.sessions.lock().unwrap_or_else(|e| e.into_inner()).clear_images();
        }
        epoch
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap_or_else(|e| e.into_inner()).load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap_or_else(|e| e.into_inner()).save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    pub(crate) fn random_hex(&self, n: usize) -> String {
        use std::io::Read;
        if n == 0 {
            return String::new();
        }
        let need = (n + 1) / 2;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = vec![0u8; need];
            if f.read_exact(&mut buf).is_ok() {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let mut s = String::with_capacity(need * 2);
                for &b in &buf {
                    s.push(HEX[(b >> 4) as usize] as char);
                    s.push(HEX[(b & 0x0f) as usize] as char);
                }
                s.truncate(n);
                return s;
            }
        }
        // fallback only if /dev/urandom is unavailable: splitmix64 over time and a counter
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/ping", get(health))
        .route("/v1/health", get(health))
        .route("/version", get(version))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/models/{*model_id}", get(model_by_id))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(crate::completions::completions))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens))
        .route("/v1/responses", post(crate::responses::responses))
        .route("/v1/responses/{id}", get(crate::responses::get_response).delete(crate::responses::delete_response))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize));
    body_limit(routes, max_body)
        .with_state(app)
        .layer(axum::middleware::from_fn(json_errors))
        .layer(axum::middleware::from_fn(cors))
}

const DEFAULT_CORS_HEADERS: &str = "Authorization, Content-Type, X-API-Key, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, OpenAI-Organization, OpenAI-Project, OpenAI-Beta, x-stainless-os, x-stainless-lang, x-stainless-package-version, x-stainless-runtime, x-stainless-runtime-version, x-stainless-arch, x-stainless-retry-count, x-stainless-timeout";

/// Map Axum's plain-text/empty 404, 405 and 413 rejections to JSON error bodies.
async fn json_errors(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let resp = next.run(req).await;
    let status = resp.status();
    if !matches!(status, StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::PAYLOAD_TOO_LARGE) {
        return resp;
    }
    let is_json = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|v| v.starts_with("application/json"));
    if is_json {
        return resp;
    }
    let (mut parts, body) = resp.into_parts();
    let raw = axum::body::to_bytes(body, 1 << 20).await.unwrap_or_default();
    let original = String::from_utf8_lossy(&raw).trim().to_string();
    let msg = if original.is_empty() {
        match status {
            StatusCode::NOT_FOUND => "not found".to_string(),
            StatusCode::METHOD_NOT_ALLOWED => "method not allowed".to_string(),
            StatusCode::PAYLOAD_TOO_LARGE => "request body too large".to_string(),
            _ => status.to_string(),
        }
    } else {
        original
    };
    let anthropic = path == "/v1/messages" || path.starts_with("/v1/messages/");
    let body = if anthropic {
        let kind = match status {
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
            _ => "invalid_request_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": msg}}).to_string()
    } else {
        let (kind, code) = match status {
            StatusCode::NOT_FOUND => ("invalid_request_error", "not_found"),
            StatusCode::METHOD_NOT_ALLOWED => ("invalid_request_error", "method_not_allowed"),
            StatusCode::PAYLOAD_TOO_LARGE => ("invalid_request_error", "request_too_large"),
            _ => ("invalid_request_error", "invalid_request"),
        };
        json!({"error": {"message": msg, "type": kind, "param": null, "code": code}}).to_string()
    };
    parts.headers.remove(axum::http::header::CONTENT_LENGTH);
    parts.headers.insert(axum::http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Response::from_parts(parts, Body::from(body))
}

/// CORS for browser clients (including Anthropic SDK preflights): OPTIONS is answered 204 and every
/// response carries the allow headers.
async fn cors(req: Request, next: Next) -> Response {
    let requested = req
        .headers()
        .get("access-control-request-headers")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let mut resp = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    add_cors_headers(&mut resp, requested.as_deref());
    resp
}

fn add_cors_headers(resp: &mut Response, requested_headers: Option<&str>) {
    let h = resp.headers_mut();
    h.insert("access-control-allow-origin", HeaderValue::from_static("*"));
    h.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, DELETE, OPTIONS"));
    let allow = requested_headers
        .filter(|s| !s.trim().is_empty())
        .and_then(|s| HeaderValue::from_bytes(s.as_bytes()).ok())
        .unwrap_or_else(|| HeaderValue::from_static(DEFAULT_CORS_HEADERS));
    h.insert("access-control-allow-headers", allow);
    h.insert("access-control-max-age", HeaderValue::from_static("86400"));
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

pub(crate) fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

pub(crate) fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError(status, kind.to_string(), msg.into()).response()
}

/// A request's failure: its status, error type and message. The answer, or once a stream has started
/// (a stream that waited at the gate), its error event.
#[derive(Debug)]
pub(crate) struct ApiError(pub(crate) StatusCode, pub(crate) String, pub(crate) String);

impl ApiError {
    pub(crate) fn context_length_exceeded(msg: String) -> ApiError {
        ApiError(StatusCode::BAD_REQUEST, "context_length_exceeded".into(), msg)
    }

    #[allow(dead_code)]
    pub(crate) fn error_code(&self) -> &'static str {
        match self.0 {
            StatusCode::UNAUTHORIZED => "invalid_api_key",
            StatusCode::NOT_FOUND => "model_not_found",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_exceeded",
            StatusCode::BAD_REQUEST if self.1 == "context_length_exceeded" => "context_length_exceeded",
            StatusCode::BAD_REQUEST => "invalid_request_error",
            StatusCode::SERVICE_UNAVAILABLE => "service_unavailable",
            StatusCode::INTERNAL_SERVER_ERROR => "server_error",
            _ => "invalid_request_error",
        }
    }

    #[allow(dead_code)]
    pub(crate) fn responses_code(&self) -> &'static str {
        match self.0 {
            StatusCode::BAD_REQUEST if self.1 == "context_length_exceeded" => "context_length_exceeded",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_exceeded",
            StatusCode::SERVICE_UNAVAILABLE => "service_unavailable",
            StatusCode::INTERNAL_SERVER_ERROR => "server_error",
            _ => "invalid_request_error",
        }
    }

    pub(crate) fn json(&self) -> Value {
        let code = match self.0 {
            StatusCode::UNAUTHORIZED => Value::from("invalid_api_key"),
            StatusCode::NOT_FOUND => Value::from("model_not_found"),
            StatusCode::TOO_MANY_REQUESTS => Value::from("rate_limit_exceeded"),
            StatusCode::BAD_REQUEST if self.1 == "context_length_exceeded" => Value::from("context_length_exceeded"),
            StatusCode::SERVICE_UNAVAILABLE => Value::from("service_unavailable"),
            StatusCode::INTERNAL_SERVER_ERROR => Value::from("server_error"),
            _ => Value::Null,
        };
        let kind = if self.1 == "context_length_exceeded" { "invalid_request_error" } else { &self.1 };
        json!({"error": {"message": self.2, "type": kind, "param": null, "code": code}})
    }
    pub(crate) fn response(&self) -> Response {
        let mut resp = (self.0, [("content-type", "application/json")], self.json().to_string()).into_response();
        if self.0 == StatusCode::TOO_MANY_REQUESTS {
            resp.headers_mut().insert("retry-after", IMAGE_RETRY_AFTER_S.into());
        }
        resp
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
pub(crate) fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg)
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
pub(crate) fn hold_image_rows(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), Response> {
    hold_image_rows_err(cfg, budget, p).map_err(|e| e.response())
}

pub(crate) fn hold_image_rows_err(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), ApiError> {
    if p.images.is_empty() {
        return Ok(());
    }
    let rows = crate::vision::rows_estimate(p.images.len(), cfg.max_image_rows);
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(held);
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            Err(ApiError(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error".into(), msg))
        }
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
pub(crate) const KEEP_ALIVE: Duration = Duration::from_secs(5);

pub(crate) fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let v = headers.get("authorization").and_then(|v| v.to_str().ok())?.trim();
    let (scheme, rest) = v.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| rest.trim())
}

pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), Response> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let ok = bearer_token(headers).is_some_and(|got| ct_eq(got.as_bytes(), key.as_bytes()));
    if ok {
        Ok(())
    } else {
        Err(error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

pub(crate) fn check_auth_any(app: &App, headers: &HeaderMap) -> Result<(), Response> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let bearer = bearer_token(headers);
    let xkey = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    let ok = bearer.is_some_and(|got| ct_eq(got.as_bytes(), key.as_bytes()))
        || xkey.is_some_and(|got| ct_eq(got.as_bytes(), key.as_bytes()));
    if ok {
        Ok(())
    } else {
        Err(error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// The `/metrics` body: the two gauges, the counters and the summaries, in the Prometheus text
/// exposition format. Built from the statics alone, so a test reads the exposition without a server.
fn metrics_body(running: u32, waiting: u32) -> String {
    format!(
        "# TYPE tensorfold:requests_running gauge\ntensorfold:requests_running {running}\n\
# TYPE tensorfold:requests_waiting gauge\ntensorfold:requests_waiting {waiting}\n\
# TYPE tensorfold:generation_tokens_total counter\ntensorfold:generation_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_total counter\ntensorfold:prompt_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_cached_total counter\ntensorfold:prompt_tokens_cached_total {}\n\
# TYPE tensorfold:time_to_first_token_seconds summary\ntensorfold:time_to_first_token_seconds_sum {}\ntensorfold:time_to_first_token_seconds_count {}\n\
# TYPE tensorfold:request_prefill_seconds summary\ntensorfold:request_prefill_seconds_sum {}\ntensorfold:request_prefill_seconds_count {}\n\
# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running {running}\n\
# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting {waiting}\n\
# TYPE vllm:prompt_tokens_total counter\nvllm:prompt_tokens_total {}\n\
# TYPE vllm:generation_tokens_total counter\nvllm:generation_tokens_total {}\n\
# TYPE vllm:prefix_cache_hits_total counter\nvllm:prefix_cache_hits_total {}\n\
# TYPE vllm:prefix_cache_queries_total counter\nvllm:prefix_cache_queries_total {}\n",
        GEN_TOTAL.load(Ordering::Relaxed),
        PROMPT_TOTAL.load(Ordering::Relaxed),
        CACHED_TOTAL.load(Ordering::Relaxed),
        TTFT_US_SUM.load(Ordering::Relaxed) as f64 / 1e6,
        TTFT_COUNT.load(Ordering::Relaxed),
        PREFILL_US_SUM.load(Ordering::Relaxed) as f64 / 1e6,
        PREFILL_COUNT.load(Ordering::Relaxed),
        PROMPT_TOTAL.load(Ordering::Relaxed),
        GEN_TOTAL.load(Ordering::Relaxed),
        CACHED_TOTAL.load(Ordering::Relaxed),
        PROMPT_TOTAL.load(Ordering::Relaxed)
    )
}

/// Load gauges for the pipeline scheduler and sparkDash, under the names the TensorFold serve used
/// (`tensorfold:requests_running`, `tensorfold:requests_waiting`). Unauthenticated, like /health.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (running, waiting) = app.gate.load();
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4")], metrics_body(running, waiting)).into_response()
}

#[cfg(test)]
mod metrics_tests {
    use super::*;

    /// Every series a scraper reads is present and every sample is a number: a missing or misnamed
    /// series is how a dashboard silently shows nothing.
    #[test]
    fn the_exposition_has_every_series() {
        let body = metrics_body(2, 1);
        let series = [
            "tensorfold:requests_running 2",
            "tensorfold:requests_waiting 1",
            "tensorfold:generation_tokens_total ",
            "tensorfold:prompt_tokens_total ",
            "tensorfold:prompt_tokens_cached_total ",
            "tensorfold:time_to_first_token_seconds_sum ",
            "tensorfold:time_to_first_token_seconds_count ",
            "tensorfold:request_prefill_seconds_sum ",
            "tensorfold:request_prefill_seconds_count ",
        ];
        for want in series {
            assert!(body.contains(want), "{want} missing from /metrics:\n{body}");
        }
        let samples: Vec<&str> = body.lines().filter(|l| l.starts_with("tensorfold:")).collect();
        assert_eq!(samples.len(), series.len(), "/metrics:\n{body}");
        for line in samples {
            let (name, value) = line.rsplit_once(' ').expect("a sample line has a value");
            assert!(value.parse::<f64>().is_ok(), "not a number: {line}");
            assert!(name.starts_with("tensorfold:"), "unprefixed series: {line}");
        }
    }
}

/// Resolve a request's model name to the response model to echo and whether the request asks for
/// the GLP variant. Only the two configured names count: `glp_model_name` selects GLP, everything
/// else (including an absent model) uses the base model, except stale/mistyped GLP aliases
/// (`<model_name>-glp` / `<model_name>-weightless` that are not the configured `glp_model_name`),
/// which are rejected with 404 `model_not_found` instead of silently answering base output.
pub(crate) fn resolve_model_glp(cfg: &ServerConfig, requested: Option<&str>) -> Result<(String, bool), ApiError> {
    let Some(req) = requested else { return Ok((cfg.model_name.clone(), false)) };
    if req == cfg.model_name {
        return Ok((cfg.model_name.clone(), false));
    }
    if let Some(glp) = cfg.glp_model_name.as_deref() {
        if req == glp {
            return Ok((glp.to_string(), true));
        }
    }
    let stale = [format!("{}-glp", cfg.model_name), format!("{}-weightless", cfg.model_name)];
    if stale.iter().any(|s| s == req) {
        return Err(ApiError(StatusCode::NOT_FOUND, "invalid_request_error".into(), format!("model '{req}' not found")));
    }
    Ok((cfg.model_name.clone(), false))
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth_any(&app, &headers) {
        return r;
    }
    let max_len = app.engine.info().map(|i| i.max_context);
    let created = app.created_at;
    let mut data = vec![json!({
        "id": app.cfg.model_name, "object": "model", "created": created, "owned_by": "dsgb10",
        "root": app.cfg.model_name, "max_model_len": max_len})];
    if let Some(ref glp) = app.cfg.glp_model_name {
        data.push(json!({
            "id": glp, "object": "model", "created": created, "owned_by": "dsgb10",
            "root": app.cfg.model_name, "max_model_len": max_len}));
    }
    let body = json!({"object": "list", "data": data});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn model_by_id(State(app): State<Arc<App>>, headers: HeaderMap, Path(model_id): Path<String>) -> Response {
    if let Err(r) = check_auth_any(&app, &headers) {
        return r;
    }
    let model_id = model_id.trim_start_matches('/').to_string();
    if model_id != app.cfg.model_name && app.cfg.glp_model_name.as_deref() != Some(model_id.as_str()) {
        return error(StatusCode::NOT_FOUND, "invalid_request_error", format!("model '{model_id}' not found"));
    }
    let max_len = app.engine.info().map(|i| i.max_context);
    let body = json!({
        "id": model_id, "object": "model", "created": app.created_at, "owned_by": "dsgb10",
        "root": app.cfg.model_name, "max_model_len": max_len});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

async fn version() -> Response {
    let body = json!({"version": "dsfront-0.1.0-tu95"});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// POST /tokenize: a plain prompt (optionally adding BOS) or a chat request (`messages`), through the
/// same `prepare` + `encode_prompt` path the chat route uses.
async fn tokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    let Some(obj) = req.as_object() else { return bad_request("the request body must be a JSON object") };
    let max_len = app.engine.info().map(|i| i.max_context);
    let ids: Vec<u32> = if let Some(msgs) = obj.get("messages").filter(|v| !v.is_null()) {
        if !msgs.is_array() {
            return bad_request("messages must be a list");
        }
        let p = match prepare(&app.cfg, &req) {
            Ok(p) => p,
            Err(e) => return bad_request(e),
        };
        let ep = EncodedPrompt { text: p.prompt, special_spans: p.special_spans };
        let (tok, threads) = (app.tok.clone(), app.cfg.tokenize_threads);
        let _permit = match app.tokenize_sem.acquire().await {
            Ok(p) => p,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        };
        match tokio::task::spawn_blocking(move || tok.encode_prompt(&ep, threads)).await {
            Ok(ids) => ids,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        }
    } else {
        let Some(prompt) = obj.get("prompt").and_then(Value::as_str) else {
            return bad_request("prompt must be a string (or send messages)");
        };
        let add_special = match obj.get("add_special_tokens") {
            None | Some(Value::Null) => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return bad_request("add_special_tokens must be a boolean"),
        };
        let (tok, threads, text) = (app.tok.clone(), app.cfg.tokenize_threads, prompt.to_string());
        let _permit = match app.tokenize_sem.acquire().await {
            Ok(p) => p,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        };
        let mut ids = match tokio::task::spawn_blocking(move || tok.encode_parallel(&text, threads)).await {
            Ok(ids) => ids,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        };
        let bos = app.tok.token_id(crate::encoding::BOS).unwrap_or(0);
        if add_special && ids.first() != Some(&bos) {
            ids.insert(0, bos);
        }
        ids
    };
    let body = json!({"count": ids.len(), "max_model_len": max_len, "tokens": ids});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// POST /detokenize: token ids back to text, as the stream decoder assembles them.
async fn detokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    let Some(arr) = req.get("tokens").and_then(Value::as_array) else {
        return bad_request("tokens must be an array of integers");
    };
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        let Some(n) = num_i64(v) else { return bad_request("tokens must be an array of integers") };
        if !(0..=u32::MAX as i64).contains(&n) {
            return bad_request("tokens must be an array of non-negative integers");
        }
        ids.push(n as u32);
    }
    let _permit = match app.tokenize_sem.acquire().await {
        Ok(p) => p,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
    };
    let (tok, ids) = (app.tok.clone(), ids);
    let text = match tokio::task::spawn_blocking(move || {
        let mut dec = StreamDecoder::default();
        let mut text = String::new();
        for id in ids {
            dec.push(&tok, id, &mut text);
        }
        dec.finish(&mut text);
        text
    })
    .await
    {
        Ok(text) => text,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
    };
    let body = json!({"prompt": text});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub(crate) struct Prepared {
    /// structured response_format (`json_object` / `json_schema`): pass FLAG_EXACT
    pub exact: bool,
    pub prompt: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub top_logprobs: u32,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<crate::vision::RowsHeld>,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
    /// legacy completions: emit raw decoded text (no StreamParser: no think stripping / DSML parsing)
    pub raw: bool,
    /// legacy completions: already-tokenised prompt ids, planned with plan_ids()
    pub prompt_ids: Option<Vec<u32>>,
    /// the model name echoed in responses (the request's GLP alias, or the server's model)
    pub model: String,
    /// whether the request selected the GLP variant (FLAG_GLP + isolated session table)
    pub glp: bool,
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

pub(crate) fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: off, none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if t == "off" {
                return Ok(0);
            }
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the OpenAI-compatible API: the name is emitted verbatim, including any
/// `namespace::name` prefix, so OpenAI SDKs and LiteLLM dispatch namespaced/MCP tools properly.
pub(crate) fn tool_call_json(_enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    call
}

pub(crate) fn parse_strict_bool(v: Option<&Value>, name: &str) -> Result<bool, String> {
    match v {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("{name} must be a boolean")),
    }
}

pub(crate) fn stream_include_usage(r: &Map<String, Value>) -> Result<bool, String> {
    match r.get("stream_options") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Object(o)) => parse_strict_bool(o.get("include_usage"), "stream_options.include_usage"),
        Some(_) => Err("stream_options must be an object".into()),
    }
}

fn validate_content_parts(parts: &[Value], role: &str, vision: bool, i: usize) -> Result<(), String> {
    for p in parts {
        match p.get("type").and_then(Value::as_str) {
            Some("image_url" | "image" | "input_image") => {
                if !vision {
                    return Err("image, audio and video input are not supported".into());
                }
                if !matches!(role, "user" | "tool") {
                    return Err(format!(
                        "messages[{i}]: image input is not supported on {role} messages; images are only supported on user and tool messages"
                    ));
                }
            }
            Some("video_url" | "input_audio" | "audio_url") => {
                if vision {
                    return Err("audio and video input are not supported; images go in image_url parts".into());
                } else {
                    return Err("image, audio and video input are not supported".into());
                }
            }
            Some("tool_result") => {
                if let Some(Value::Array(inner)) = p.get("content") {
                    validate_content_parts(inner, role, vision, i)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                validate_content_parts(parts, role, vision, i)?;
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        let mut fields = vec!["name", "tool_calls", "tool_call_id", "reasoning_content"];
        if role == "assistant" {
            fields.extend(["prefix", "wo_eos"]);
        }
        for k in fields {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    if let Some(last) = out.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some("assistant")
            && last.get("prefix").is_some_and(|v| truthy(Some(v)))
        {
            last["wo_eos"] = json!(true);
        }
    }
    Ok(out)
}

/// Look a key up at the top level, falling back to an `extra_body` object when the top-level key is
/// absent or null (OpenAI SDKs sometimes send vLLM/template options inside extra_body).
pub(crate) fn field_or_extra<'a>(r: &'a Map<String, Value>, extra: Option<&'a Map<String, Value>>, key: &str) -> Option<&'a Value> {
    r.get(key).filter(|v| !v.is_null()).or_else(|| extra.and_then(|e| e.get(key)).filter(|v| !v.is_null()))
}

fn ensure_system(messages: &mut Vec<Value>) {
    if messages.first().and_then(|m| m.get("role")).and_then(Value::as_str) != Some("system") {
        messages.insert(0, json!({"role": "system", "content": ""}));
    }
}

fn append_system_text(messages: &mut Vec<Value>, text: &str) {
    ensure_system(messages);
    let content = messages[0].get("content").cloned().unwrap_or(Value::Null);
    match content {
        Value::String(mut s) => {
            s.push_str(text);
            messages[0]["content"] = json!(s);
        }
        Value::Array(mut a) => {
            a.push(json!({"type": "text", "text": text}));
            messages[0]["content"] = Value::Array(a);
        }
        Value::Null => messages[0]["content"] = json!(text),
        other => messages[0]["content"] = json!(format!("{other}{text}")),
    }
}

pub(crate) fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let extra = r.get("extra_body").and_then(Value::as_object);
    let mut messages = convert_messages(msgs, cfg.vision_addr.is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    // tools, hosted on a leading system message
    let raw_tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if !ts.is_empty() => ts.clone(),
        _ => Vec::new(),
    };
    enum ToolChoice {
        Auto,
        None,
        Required,
        Named(String),
    }
    let tc = match r.get("tool_choice") {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::String(s)) if s == "auto" => ToolChoice::Auto,
        Some(Value::String(s)) if s == "none" => ToolChoice::None,
        Some(Value::String(s)) if s == "required" => ToolChoice::Required,
        Some(Value::Object(o)) => {
            let name = match o.get("type").and_then(Value::as_str) {
                Some("function") => o.get("function").and_then(Value::as_object).and_then(|f| f.get("name")).and_then(Value::as_str),
                Some("tool") => o.get("name").and_then(Value::as_str),
                _ => None,
            };
            match name {
                Some(n) if !n.is_empty() => ToolChoice::Named(n.to_string()),
                _ => return Err("invalid tool_choice: expected auto, none, required, or a named function/tool".into()),
            }
        }
        Some(_) => return Err("invalid tool_choice: expected auto, none, required, or a named function/tool".into()),
    };
    let all_tools: Vec<Value> = if matches!(&tc, ToolChoice::None) {
        Vec::new()
    } else {
        raw_tools.iter().map(tool_payload).collect::<Result<_, _>>()?
    };
    let mut directive = String::new();
    let mut suppress_tools_directive = false;
    let tools: Vec<Value> = match tc {
        ToolChoice::Auto => all_tools,
        ToolChoice::None => {
            suppress_tools_directive = messages.iter().any(|m| {
                m.get("role").and_then(Value::as_str) == Some("tool")
                    || m.get("tool_calls").is_some_and(|v| match v {
                        Value::Array(a) => !a.is_empty(),
                        Value::Null => false,
                        _ => true,
                    })
            });
            Vec::new()
        }
        ToolChoice::Required => {
            if all_tools.is_empty() {
                return Err("tool_choice 'required' needs at least one tool".into());
            }
            directive.push_str("\n\nYou MUST call at least one of the provided tools in your response.");
            all_tools
        }
        ToolChoice::Named(want) => {
            let tool_ns = |t: &Value| -> Option<String> {
                match t.get("namespace") {
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(Value::Object(o)) => o.get("name").and_then(Value::as_str).map(str::to_string),
                    _ => None,
                }
            };
            let found = all_tools.iter().find(|t| {
                let bare = t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
                let ns = tool_ns(t);
                want == bare || ns.as_deref().map_or(false, |ns| want == format!("{ns}::{bare}"))
            });
            match found {
                Some(t) => {
                    let bare = t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
                    let ns = tool_ns(t);
                    let shown = if cfg.encoding.is_1017_plus() {
                        match ns {
                            Some(ns) => format!("{ns}::{bare}"),
                            None => want.clone(),
                        }
                    } else {
                        bare.to_string()
                    };
                    directive.push_str(&format!("\n\nYou MUST call the tool `{shown}` in your response."));
                    vec![t.clone()]
                }
                None => return Err(format!("tool_choice references unknown tool '{want}'")),
            }
        }
    };
    if !tools.is_empty() {
        ensure_system(&mut messages);
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
    }
    if r.get("parallel_tool_calls") == Some(&Value::Bool(false)) && !tools.is_empty() {
        directive.push_str("\n\nCall at most one tool in this turn (do not make parallel tool calls).");
    }
    if suppress_tools_directive {
        directive.push_str("\n\nDo not call any tools.");
    }
    if !directive.is_empty() {
        append_system_text(&mut messages, &directive);
    }

    // response_format: rendered by the encoder on the leading system message.
    let mut exact = false;
    if let Some(rf) = r.get("response_format").filter(|v| !v.is_null()) {
        let Some(o) = rf.as_object() else { return Err("response_format must be an object with a type".into()) };
        let Some(kind) = o.get("type").and_then(Value::as_str) else { return Err("response_format must have a string type".into()) };
        match kind {
            "text" => {}
            "json_object" => {
                exact = true;
                ensure_system(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), json!({"type": "object"}));
            }
            "json_schema" => {
                exact = true;
                let j = o
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .ok_or("response_format json_schema needs an object json_schema.schema")?;
                let schema = j.get("schema").and_then(Value::as_object).ok_or("response_format json_schema needs an object json_schema.schema")?;
                let mut directive_obj = Map::new();
                if let Some(name) = j.get("name").filter(|v| !v.is_null()) {
                    directive_obj.insert("name".into(), name.clone());
                }
                if let Some(desc) = j.get("description").filter(|v| !v.is_null()) {
                    directive_obj.insert("description".into(), desc.clone());
                }
                directive_obj.insert("schema".into(), Value::Object(schema.clone()));
                ensure_system(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), Value::Object(directive_obj));
            }
            other => return Err(format!("unsupported response_format type '{other}'")),
        }
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = field_or_extra(r, extra, "chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(field_or_extra(r, extra, "reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        field_or_extra(r, extra, "thinking").map(thinking_switch).transpose()?.flatten(),
        switch(field_or_extra(r, extra, "enable_thinking")),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (encoded, images) = encode_messages_prompt(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }

    // logprobs / top_logprobs
    let logprobs_raw = r.get("logprobs");
    let logprobs_explicit_false = matches!(logprobs_raw, Some(Value::Bool(false)));
    let mut logprobs = match logprobs_raw {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("logprobs must be a boolean".into()),
    };
    let top_raw = r.get("top_logprobs");
    let top_logprobs = match top_raw {
        None | Some(Value::Null) => 0u32,
        Some(v) => match num_i64(v) {
            Some(n) if (0..=20).contains(&n) => n as u32,
            _ => return Err("top_logprobs must be an integer from 0 to 20".into()),
        },
    };
    if top_raw.is_some() && top_raw != Some(&Value::Null) {
        if logprobs_explicit_false {
            return Err("top_logprobs requires logprobs to be true".into());
        }
        logprobs = true;
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.default_max_tokens.min(cfg.max_tokens_cap),
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = field_or_extra(r, extra, "top_k")
        .map(|v| num_f64(v).ok_or("top_k must be a number".to_string()))
        .transpose()?
        .map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = field_or_extra(r, extra, "seed").map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    if stops.len() > 16 {
        return Err("at most 16 stop sequences are supported".into());
    }
    for st in &stops {
        if st.len() > 256 {
            return Err("each stop sequence must be at most 256 bytes".into());
        }
    }
    let ignore_eos = parse_strict_bool(field_or_extra(r, extra, "ignore_eos"), "ignore_eos")?;
    let stop_ids: Vec<u32> = match field_or_extra(r, extra, "stop_token_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            let mut ids = Vec::with_capacity(a.len());
            for v in a {
                let Some(n) = num_i64(v) else {
                    return Err("stop_token_ids must be an array of non-negative integers".into());
                };
                if !(0..=u32::MAX as i64).contains(&n) {
                    return Err("stop_token_ids must be an array of non-negative integers".into());
                }
                ids.push(n as u32);
            }
            ids
        }
        Some(_) => return Err("stop_token_ids must be an array of non-negative integers".into()),
    };
    let max_stop_ids = 32 - usize::from(!ignore_eos);
    if stop_ids.len() > max_stop_ids {
        return Err(format!("too many stop_token_ids: at most {max_stop_ids} are allowed (the engine accepts 32 stop ids including EOS)"));
    }
    let stream = parse_strict_bool(r.get("stream"), "stream")?;
    let include_usage = stream_include_usage(r)?;
    Ok(Prepared {
        exact,
        prompt,
        special_spans,
        mode,
        tools: !tools.is_empty(),
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        stops,
        stop_ids,
        ignore_eos,
        logprobs,
        top_logprobs,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images,
        rows_held: None,
        raw: false,
        prompt_ids: None,
        model: cfg.model_name.clone(),
        glp: false,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Debug)]
pub(crate) struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<(String, f32, Vec<u8>)>,
    /// decoded Unicode scalar count appended by this token (from StreamDecoder::push_with_len)
    pub char_count: usize,
}

impl TokenLogprob {
    pub(crate) fn json(&self) -> Value {
        json!({
            "token": self.token,
            "logprob": self.logprob,
            "bytes": self.bytes,
            "top_logprobs": self.top_logprobs.iter().map(|(token, logprob, bytes)| {
                json!({"token": token, "logprob": logprob, "bytes": bytes})
            }).collect::<Vec<_>>(),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) cached: u32,
    pub(crate) completion: usize,
    pub(crate) reasoning: usize,
}

impl Usage {
    pub(crate) fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

trait DeltaSink {
    fn is_empty(&self) -> bool;
    fn raw_content(&mut self, s: String);
    fn parser_push(&mut self, parser: &mut StreamParser, s: &str);
    fn parser_finish(&mut self, parser: &mut StreamParser);
    fn content_bytes(&self) -> usize;
    fn tool_delta_count(&self) -> usize;
    fn in_reasoning(&self, parser: &StreamParser) -> bool;
    fn in_content(&self, parser: &StreamParser) -> bool;
}

impl DeltaSink for Vec<Delta> {
    fn is_empty(&self) -> bool {
        Vec::is_empty(self)
    }
    fn raw_content(&mut self, s: String) {
        self.push(Delta::Content(s));
    }
    fn parser_push(&mut self, parser: &mut StreamParser, s: &str) {
        parser.push(s, self);
    }
    fn parser_finish(&mut self, parser: &mut StreamParser) {
        parser.finish(self);
    }
    fn content_bytes(&self) -> usize {
        self.iter().map(|d| match d { Delta::Content(s) => s.len(), _ => 0 }).sum()
    }
    fn tool_delta_count(&self) -> usize {
        self.iter().filter(|d| matches!(d, Delta::ToolCall(..))).count()
    }
    fn in_reasoning(&self, parser: &StreamParser) -> bool {
        parser.in_reasoning_classic()
    }
    fn in_content(&self, parser: &StreamParser) -> bool {
        parser.in_content_classic()
    }
}

impl DeltaSink for Vec<StreamDelta> {
    fn is_empty(&self) -> bool {
        Vec::is_empty(self)
    }
    fn raw_content(&mut self, s: String) {
        self.push(StreamDelta::Content(s));
    }
    fn parser_push(&mut self, parser: &mut StreamParser, s: &str) {
        parser.push_stream(s, self);
    }
    fn parser_finish(&mut self, parser: &mut StreamParser) {
        parser.finish_stream(self);
    }
    fn content_bytes(&self) -> usize {
        self.iter().map(|d| match d { StreamDelta::Content(s) => s.len(), _ => 0 }).sum()
    }
    fn tool_delta_count(&self) -> usize {
        self.iter()
            .filter(|d| matches!(d, StreamDelta::ToolCallStart { .. } | StreamDelta::ToolCallArgs { .. } | StreamDelta::ToolCallDone { .. }))
            .count()
    }
    fn in_reasoning(&self, parser: &StreamParser) -> bool {
        parser.in_reasoning_stream()
    }
    fn in_content(&self, parser: &StreamParser) -> bool {
        parser.in_content_stream()
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
pub(crate) struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    pub(crate) req_id: u64,
    pub(crate) session_id: u64,
    #[allow(dead_code)]
    pub(crate) prefix_hint: usize,
    pub(crate) matched_stop: Option<String>,
    prompt_text: Arc<str>,
    pub(crate) prompt_ids: Vec<u32>,
    special_spans: Option<Arc<Vec<(usize, usize)>>>,
    img_spans: Option<Vec<crate::session::ImageSpanKey>>,
    rx: mpsc::Receiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    user_stopped: bool,
    loop_aborted: bool,
    done: bool,
    eos_id: u32,
    t0: Instant,
    first_token: Option<Instant>,
    raw: bool,
    want_logprobs: bool,
    n_top_logprobs: u32,
    logprobs_pending: Vec<TokenLogprob>,
    /// queued token logprobs paired with the exact decoded UTF-8 byte length appended by that token
    logprobs_queue: VecDeque<(TokenLogprob, usize)>,
    lp_passed_bytes: usize,
    /// vision: rows held for this request's images; freed on the first engine token (prefill done).
    rows_held: Option<crate::vision::RowsHeld>,
    /// Engine connection epoch at submit time: a reaper must not commit into a restarted engine.
    submit_epoch: u64,
    /// vision: what a sparse submit needs to retry dense if the engine asks for the omitted rows.
    retry_images: Option<RetryImages>,
}

/// Retained only when a sparse submit actually omitted at least one cached image.
struct RetryImages {
    records: Vec<Value>,
    keys: Vec<Option<[u8; 32]>>,
    addr: String,
    timeout: Duration,
    max_image_rows: usize,
    starts: Vec<u32>,
    seed: u64,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    max_new_tokens: u32,
    flags_dense: u32,
    n_top_logprobs: u32,
    prefix_hint: u32,
    stop_ids: Vec<u32>,
    base_session_id: u64,
    epoch: u64,
    retried: bool,
}

impl Gen {
    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    pub(crate) async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<(Finish, Usage), String>> {
        self.next_with(out).await
    }

    /// Incremental version of `next()`: tool calls arrive as start / argument delta / done events.
    pub(crate) async fn next_stream(&mut self, out: &mut Vec<crate::encoding::StreamDelta>) -> Result<Option<(Finish, Usage)>, String> {
        match self.next_with(out).await {
            None => Ok(None),
            Some(Ok(x)) => Ok(Some(x)),
            Some(Err(e)) => Err(e),
        }
    }

    async fn next_with<O: DeltaSink>(&mut self, out: &mut O) -> Option<Result<(Finish, Usage), String>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => {
                    self.done = true;
                    let removed = {
                        let mut t = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner());
                        if self.img_spans.is_some() { t.cancel_plan_images(self.session_id) } else { t.cancel_plan(self.session_id) }
                    };
                    if removed {
                        self.app.engine.release(self.session_id);
                    }
                    return Some(Err("engine stream ended".into()));
                }
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    // The engine has finished prefill and rank 0 has freed the image rows: give our
                    // share back now, before a long text decode keeps them from other requests.
                    self.rows_held = None;
                    self.retry_images = None;
                    self.first_token.get_or_insert_with(Instant::now);
                    GEN_TOTAL.fetch_add(t.ids.len() as u64, Ordering::Relaxed);
                    for (idx, &id) in t.ids.iter().enumerate() {
                        self.ids.push(id);
                        if self.stopped.is_some() {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let track_gen = self.app.cfg.loop_guard.is_some();
                        let tb = if track_gen || self.want_logprobs { Some(self.app.tok.token_bytes(id)) } else { None };
                        if track_gen {
                            if let Some(tb) = tb {
                                self.gen_bytes.extend_from_slice(tb);
                                self.gen_ends.push(self.gen_bytes.len());
                            }
                        }
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            if id != self.eos_id {
                                self.user_stopped = true;
                            }
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        let mut text = String::new();
                        let decoded_bytes = self.dec.push_with_len(&self.app.tok, id, &mut text);
                        if self.want_logprobs {
                            let lp = t.logprobs.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(0.0);
                            let mut top_logprobs = Vec::new();
                            if self.n_top_logprobs > 0 {
                                if let Some(tops) = &t.top {
                                    let k = self.n_top_logprobs as usize;
                                    let start = idx * k;
                                    let end = start + k;
                                    if end <= tops.len() {
                                        for &(tid, tlp) in &tops[start..end] {
                                            let b = self.app.tok.token_bytes(tid);
                                            top_logprobs.push((String::from_utf8_lossy(b).into_owned(), tlp, b.to_vec()));
                                        }
                                    }
                                }
                            }
                            let tb = tb.expect("want_logprobs implies token bytes were fetched");
                            self.logprobs_queue.push_back((
                                TokenLogprob {
                                    token: String::from_utf8_lossy(tb).into_owned(),
                                    logprob: lp,
                                    bytes: tb.to_vec(),
                                    top_logprobs,
                                    char_count: text.chars().count(),
                                },
                                decoded_bytes,
                            ));
                        }
                        let (pass, hit) = self.stopper.push(&text);
                        self.emit_pass(out, pass, hit);
                        if hit {
                            self.matched_stop = self.stopper.matched().map(str::to_string);
                            self.user_stopped = true;
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        }
                    }
                    if self.stopped.is_none() {
                        if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            if let Some(keep) = g.check(out_ids, &tail) {
                                eprintln!("req {}: repetition loop after {} tokens; keeping {keep}", self.req_id, out_ids.len());
                                self.loop_aborted = true;
                                self.stopped = Some(Finish::Length);
                                self.flush(out);
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    if !out.is_empty() {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    if d.reason == DoneReason::NeedImages {
                        if self.ids.is_empty() {
                            if let Some(mut retry) = self.retry_images.take() {
                                if !retry.retried {
                                    retry.retried = true;
                                    // If this future or Gen is dropped while the encoder call is in
                                    // flight, Gen::drop must not spawn a late reaper; rguard owns the
                                    // cleanup (un-busying the in-place session) on every exit path.
                                    self.done = true;
                                    let mut rguard = ReaperGuard {
                                        app: self.app.clone(),
                                        sid: self.session_id,
                                        submit_epoch: self.submit_epoch,
                                        is_images: self.img_spans.is_some(),
                                        active: true,
                                    };
                                    let attempt: Result<(u64, mpsc::Receiver<EngineEvent>), String> = async {
                                        let enc = crate::vision::encode(&retry.addr, &retry.records, retry.timeout, retry.max_image_rows).await?;
                                        let Some(spans) = &self.img_spans else {
                                            return Err("image retry: no image spans".into());
                                        };
                                        if enc.rows.len() != spans.len() || enc.hashes.len() != spans.len() {
                                            let mut cache = self.app.image_meta_cache.lock().unwrap_or_else(|e| e.into_inner());
                                            for k in retry.keys.iter().flatten() {
                                                cache.remove(k);
                                            }
                                            return Err("image encoder: cached metadata mismatch".into());
                                        }
                                        for (idx, (sp, (&r, &h))) in spans.iter().zip(enc.rows.iter().zip(enc.hashes.iter())).enumerate() {
                                            if sp.rows != r || sp.hash != h {
                                                if let Some(k) = retry.keys.get(idx).copied().flatten() {
                                                    self.app.image_meta_cache.lock().unwrap_or_else(|e| e.into_inner()).remove(&k);
                                                }
                                                return Err("image encoder: cached metadata mismatch".into());
                                            }
                                        }
                                        if self.app.sync_engine_epoch() != retry.epoch {
                                            return Err("engine restarted during image retry".into());
                                        }
                                        let submit = Submit {
                                            req_id: 0,
                                            session_id: self.session_id,
                                            base_session_id: retry.base_session_id,
                                            seed: retry.seed,
                                            temperature: retry.temperature,
                                            top_p: retry.top_p,
                                            top_k: retry.top_k,
                                            max_new_tokens: retry.max_new_tokens,
                                            flags: retry.flags_dense,
                                            n_top_logprobs: retry.n_top_logprobs,
                                            prefix_hint: retry.prefix_hint,
                                            stop_ids: retry.stop_ids.clone(),
                                            prompt: self.prompt_ids.clone(),
                                            images: Some(crate::vision::payload(&retry.starts, enc)),
                                            prediction: Vec::new(),
                                        };
                                        self.app.engine.submit_for_epoch(submit, Some(retry.epoch))
                                    }
                                    .await;
                                    match attempt {
                                        Ok((new_req_id, new_rx)) => {
                                            eprintln!(
                                                "req {} -> {} images: engine requested omitted rows, retried dense",
                                                self.req_id, new_req_id
                                            );
                                            self.req_id = new_req_id;
                                            self.rx = new_rx;
                                            self.prefix_hint = retry.prefix_hint as usize;
                                            self.submit_epoch = retry.epoch;
                                            self.done = false;
                                            rguard.disarm();
                                            continue;
                                        }
                                        Err(e) => {
                                            self.done = true;
                                            self.rows_held = None;
                                            self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(self.session_id);
                                            if self.app.engine.epoch() == self.submit_epoch {
                                                self.app.engine.release(self.session_id);
                                            }
                                            rguard.disarm();
                                            return Some(Err(format!("image retry failed: {e}")));
                                        }
                                    }
                                }
                            }
                        }
                        self.done = true;
                        self.rows_held = None;
                        self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(self.session_id);
                        if self.app.engine.epoch() == self.submit_epoch {
                            self.app.engine.release(self.session_id);
                        }
                        return Some(Err("engine requested image rows that were not supplied".into()));
                    }
                    self.done = true;
                    self.rows_held = None;
                    if d.reason == DoneReason::Error {
                        self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(if d.error.is_empty() { "engine error".into() } else { d.error }));
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    let cb_before_finish = if self.raw { 0 } else { out.content_bytes() };
                    if !self.raw {
                        out.parser_finish(&mut self.parser);
                    }
                    let cb_after_finish = if self.raw { 0 } else { out.content_bytes() };
                    self.finish_logprobs(self.matched_stop.is_some(), cb_after_finish > cb_before_finish);
                    let finish = if !self.raw && self.had_incomplete_call() {
                        if self.loop_aborted || matches!(d.reason, DoneReason::Length | DoneReason::Context) {
                            Finish::Length
                        } else {
                            Finish::Stop
                        }
                    } else if self.loop_aborted {
                        Finish::Length
                    } else if self.stopped.is_none() && matches!(d.reason, DoneReason::Length | DoneReason::Context) {
                        Finish::Length
                    } else if self.user_stopped {
                        self.stopped.unwrap_or(Finish::Stop)
                    } else if !self.raw && self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = if self.raw {
                        0
                    } else {
                        match self.app.think_end_id {
                            Some(te) if self.parser_was_thinking() => match kept.iter().position(|&x| x == te) {
                                Some(pos) => pos,
                                None => {
                                    let mut n = kept.len();
                                    if n > 0 && (self.stop_ids.contains(&kept[n - 1]) || kept[n - 1] == self.eos_id) {
                                        n -= 1; // exclude the trailing stop/EOS token
                                    }
                                    n
                                }
                            },
                            _ => 0,
                        }
                    };
                    if d.reason == DoneReason::Cancelled && self.ids.is_empty() {
                        // Cancelled during prefill: keep the prefix the engine actually prefilled,
                        // so a retry reuses it instead of starting cold. `self.done` is already true,
                        // so Gen::drop will not run if this future is cancelled across the
                        // spawn_blocking awaits below; ReaperGuard owns the session cleanup.
                        let mut rguard = ReaperGuard {
                            app: self.app.clone(),
                            sid: self.session_id,
                            submit_epoch: self.submit_epoch,
                            is_images: self.img_spans.is_some(),
                            active: true,
                        };
                        let prefilled = d.prefilled_tokens as usize;
                        let min_keep = self.app.cancel_keep_min_tok();
                        let is_existing = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                            .is_existing(self.session_id, self.img_spans.is_some());
                        let eff_min = if is_existing { 1 } else { min_keep };
                        if is_existing && prefilled == 0 {
                            // Engine may have discarded the in-place session (probe_q == 0):
                            // abandon + release so frontend and engine state cannot diverge.
                            self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(self.session_id);
                            if self.app.engine.epoch() == self.submit_epoch {
                                self.app.engine.release(self.session_id);
                            }
                            rguard.disarm();
                        } else if prefilled == 0
                            || prefilled > self.prompt_ids.len()
                            || (!is_existing && min_keep == 0)
                            || prefilled < eff_min
                        {
                            // Cancelled in queue, bogus prefilled count, or below the keep threshold.
                        } else if prefilled == self.prompt_ids.len() {
                            if let Some(spans) = self.img_spans.clone() {
                                self.app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                                    .finish_images(self.session_id, &self.prompt_ids, &spans, &[]);
                                rguard.disarm();
                            } else {
                                let prompt_text = Arc::clone(&self.prompt_text);
                                let prompt_ids = self.prompt_ids.clone();
                                let special_spans = self.special_spans.take().map(Arc::unwrap_or_clone);
                                let tok = self.app.tok.clone();
                                let pf = tokio::task::spawn_blocking(move || {
                                    SessionTable::prepare_finish(&prompt_text, &prompt_ids, &[], special_spans, &tok)
                                }).await;
                                if self.app.engine.epoch() == self.submit_epoch {
                                    if let Ok(pf) = pf {
                                        let evicted = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(self.session_id, pf);
                                        release_evicted(&self.app, self.submit_epoch, evicted);
                                        rguard.disarm();
                                    }
                                }
                            }
                        } else {
                            if let Some(spans) = self.img_spans.clone() {
                                let k = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                                    .finish_images_partial(self.session_id, &self.prompt_ids, &spans, prefilled);
                                if k > 0 {
                                    rguard.disarm();
                                }
                            } else {
                                let prompt_text = Arc::clone(&self.prompt_text);
                                let prompt_ids = self.prompt_ids.clone();
                                let special_spans = self.special_spans.take().map(Arc::unwrap_or_clone);
                                let tok = self.app.tok.clone();
                                let pf = tokio::task::spawn_blocking(move || {
                                    SessionTable::prepare_partial_finish(&prompt_text, &prompt_ids, prefilled, special_spans, &tok)
                                }).await;
                                if self.app.engine.epoch() == self.submit_epoch {
                                    if let Ok(Some(pf)) = pf {
                                        let evicted = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(self.session_id, pf);
                                        release_evicted(&self.app, self.submit_epoch, evicted);
                                        rguard.disarm();
                                    }
                                }
                            }
                        }
                        // `rguard` drops here: if nothing was committed, it cancels the plan and
                        // releases a fresh placeholder (only in the submit epoch).
                    } else if let Some(spans) = self.img_spans.clone() {
                        self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).finish_images(self.session_id, &self.prompt_ids, &spans, &self.ids);
                    } else {
                        let pf = SessionTable::prepare_finish(
                            &self.prompt_text,
                            &self.prompt_ids,
                            &self.ids,
                            self.special_spans.take().map(Arc::unwrap_or_clone),
                            &self.app.tok,
                        );
                        let evicted = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(self.session_id, pf);
                        release_evicted(&self.app, self.submit_epoch, evicted);
                    }
                    // cached is the reused prefix of the prompt, not an extra counter: sparkDash
                    // derives prefill as prompt - cached, so clamp instead of letting it exceed.
                    let prompt = self.prompt_ids.len();
                    let usage = Usage { prompt, cached: d.cached_tokens.min(prompt as u32), completion: self.kept, reasoning };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if !(d.reason == DoneReason::Cancelled && self.ids.is_empty()) {
                        PROMPT_TOTAL.fetch_add(usage.prompt as u64, Ordering::Relaxed);
                        CACHED_TOTAL.fetch_add(usage.cached as u64, Ordering::Relaxed);
                        TTFT_US_SUM.fetch_add((ttft * 1e6) as u64, Ordering::Relaxed);
                        TTFT_COUNT.fetch_add(1, Ordering::Relaxed);
                        PREFILL_US_SUM.fetch_add(d.prefill_us, Ordering::Relaxed);
                        PREFILL_COUNT.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft && usage.completion > 1 { (usage.completion - 1) as f64 / (total - ttft) } else { 0.0 }
                    );
                    return Some(Ok((finish, usage)));
                }
            }
        }
    }

    fn release_logprobs(&mut self, passed_bytes: usize, stop_hit: bool) -> Vec<(TokenLogprob, usize)> {
        let mut released = Vec::new();
        if !self.want_logprobs {
            return released;
        }
        self.lp_passed_bytes += passed_bytes;
        loop {
            let (front_len, front_pos) = match self.logprobs_queue.front() {
                None => break,
                Some((_, bytes)) if *bytes == 0 => {
                    match self.logprobs_queue.iter().position(|(_, b)| *b > 0) {
                        None => break,
                        Some(pos) => (self.logprobs_queue[pos].1, pos),
                    }
                }
                Some((_, bytes)) => (*bytes, 0),
            };
            if front_len <= self.lp_passed_bytes {
                for _ in 0..=front_pos {
                    let (lp, bytes) = self.logprobs_queue.pop_front().unwrap();
                    self.lp_passed_bytes = self.lp_passed_bytes.saturating_sub(bytes);
                    released.push((lp, bytes));
                }
            } else {
                break;
            }
        }
        if stop_hit {
            if self.lp_passed_bytes > 0 {
                while self.logprobs_queue.front().is_some_and(|(_, b)| *b == 0) {
                    released.push(self.logprobs_queue.pop_front().unwrap());
                }
                if self.logprobs_queue.front().is_some_and(|(_, b)| *b > 0) {
                    released.push(self.logprobs_queue.pop_front().unwrap());
                }
            }
            self.logprobs_queue.clear();
            self.lp_passed_bytes = 0;
        }
        released
    }

    fn publish_released(
        &mut self,
        mut released: Vec<(TokenLogprob, usize)>,
        pass_len: usize,
        cb_delta: usize,
        was_reasoning: bool,
        now_reasoning: bool,
        now_content: bool,
        entered_tool: bool,
    ) {
        if released.is_empty() {
            return;
        }
        if self.raw {
            for (lp, _) in released {
                self.logprobs_pending.push(lp);
            }
            return;
        }
        if was_reasoning && !now_reasoning {
            let drop_bytes = pass_len.saturating_sub(cb_delta);
            let mut cum = 0usize;
            let mut keep_from = released.len();
            for (i, (_, bytes)) in released.iter().enumerate() {
                cum = cum.saturating_add(*bytes);
                if cum > drop_bytes {
                    keep_from = i;
                    break;
                }
            }
            released.drain(..keep_from);
            if cb_delta == 0 {
                released.clear();
            }
        } else if cb_delta == 0 {
            let released_bytes: usize = released.iter().map(|(_, b)| *b).sum();
            let keep = now_content && !entered_tool && !now_reasoning && released_bytes > pass_len;
            if !keep {
                released.clear();
            }
        }
        for (lp, _) in released {
            self.logprobs_pending.push(lp);
        }
    }

    fn emit_pass<O: DeltaSink>(&mut self, out: &mut O, pass: String, hit: bool) {
        let pass_len = pass.len();
        let was_reasoning = !self.raw && out.in_reasoning(&self.parser);
        let cb0 = if self.raw { 0 } else { out.content_bytes() };
        let td0 = if self.raw { 0 } else { out.tool_delta_count() };
        if self.raw {
            if !pass.is_empty() {
                out.raw_content(pass);
            }
        } else {
            out.parser_push(&mut self.parser, &pass);
        }
        let cb1 = if self.raw { 0 } else { out.content_bytes() };
        let td1 = if self.raw { 0 } else { out.tool_delta_count() };
        let now_reasoning = !self.raw && out.in_reasoning(&self.parser);
        let now_content = !self.raw && out.in_content(&self.parser);
        let released = self.release_logprobs(pass_len, hit);
        self.publish_released(
            released,
            pass_len,
            cb1.saturating_sub(cb0),
            was_reasoning,
            now_reasoning,
            now_content,
            td1 > td0,
        );
    }

    fn finish_logprobs(&mut self, stop_hit: bool, keep_leftover: bool) {
        if !self.want_logprobs {
            return;
        }
        if stop_hit {
            self.logprobs_queue.clear();
        } else {
            while let Some((lp, _)) = self.logprobs_queue.pop_front() {
                if self.raw || keep_leftover {
                    self.logprobs_pending.push(lp);
                }
            }
        }
        self.lp_passed_bytes = 0;
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush<O: DeltaSink>(&mut self, out: &mut O) {
        let mut rest = String::new();
        let fin_bytes = self.dec.finish_with_len(&mut rest);
        let fin_chars = rest.chars().count();
        if fin_bytes > 0 || fin_chars > 0 {
            if let Some((lp, bytes)) = self.logprobs_queue.back_mut() {
                *bytes += fin_bytes;
                lp.char_count += fin_chars;
            } else if let Some(lp) = self.logprobs_pending.last_mut() {
                lp.char_count += fin_chars;
            }
        }
        let (pass, hit) = self.stopper.push(&rest);
        self.emit_pass(out, pass, hit);
        if hit && self.matched_stop.is_none() {
            self.matched_stop = self.stopper.matched().map(str::to_string);
            self.user_stopped = true;
        }
        if !hit {
            let tail = self.stopper.finish();
            self.emit_pass(out, tail, false);
        }
    }

    pub(crate) fn take_logprobs(&mut self) -> Vec<TokenLogprob> {
        std::mem::take(&mut self.logprobs_pending)
    }

    #[allow(dead_code)]
    pub(crate) fn loop_aborted(&self) -> bool {
        self.loop_aborted
    }

    pub(crate) fn had_incomplete_call(&self) -> bool {
        self.parser.had_incomplete_call()
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

/// RAII cleanup for the async reaper spawned by `Gen::drop`: any early return, `JoinError`,
/// or panic un-busies (and, for a fresh placeholder, removes + releases) the session, without
/// leaking a `Release` into a newer engine epoch.
struct ReaperGuard {
    app: Arc<App>,
    sid: u64,
    submit_epoch: u64,
    is_images: bool,
    active: bool,
}

impl ReaperGuard {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for ReaperGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let removed = {
            let mut t = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner());
            if self.is_images { t.cancel_plan_images(self.sid) } else { t.cancel_plan(self.sid) }
        };
        if removed && self.app.engine.epoch() == self.submit_epoch {
            self.app.engine.release(self.sid);
        }
    }
}

/// Release sessions evicted by `commit_finish`, but only in the epoch where the request was
/// submitted so a stale completion never frees a session belonging to a newer engine.
fn release_evicted(app: &App, submit_epoch: u64, evicted: Vec<u64>) {
    if evicted.is_empty() || app.engine.epoch() != submit_epoch {
        return;
    }
    for sid in evicted {
        app.engine.release(sid);
    }
}

/// Async tail of `Gen::drop` for a cancelled request with a large prompt: wait briefly for the
/// engine's Done(prefilled_tokens) after Cancel, then keep the prefix snapshot instead of dropping
/// the session. `ReaperGuard` guarantees the session is un-busied on every exit path.
#[allow(clippy::too_many_arguments)]
async fn reap_abandoned(
    app: Arc<App>,
    mut rx: mpsc::Receiver<EngineEvent>,
    sid: u64,
    req_id: u64,
    submit_epoch: u64,
    min_keep: usize,
    prompt_ids: Vec<u32>,
    prompt_text: Arc<str>,
    special_spans: Option<Arc<Vec<(usize, usize)>>>,
    img_spans: Option<Vec<crate::session::ImageSpanKey>>,
) {
    let mut rguard = ReaperGuard {
        app: app.clone(),
        sid,
        submit_epoch,
        is_images: img_spans.is_some(),
        active: true,
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut late_ids: Vec<u32> = Vec::new();
    let mut done: Option<crate::protocol::Done> = None;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(EngineEvent::Tokens(t))) => late_ids.extend(t.ids),
            Ok(Some(EngineEvent::Done(d))) => {
                done = Some(d);
                break;
            }
            Ok(None) | Err(_) => break,
        }
    }
    if app.engine.epoch() != submit_epoch {
        return;
    }
    match done {
        Some(d) if d.reason == DoneReason::Error => {
            app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(sid);
            if app.engine.epoch() == submit_epoch {
                app.engine.release(sid);
            }
            rguard.disarm();
        }
        Some(_) | None if !late_ids.is_empty() && app.engine.info().is_some() => {
            if let Some(spans) = img_spans {
                app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                    .finish_images(sid, &prompt_ids, &spans, &late_ids);
                rguard.disarm();
            } else {
                let tok = app.tok.clone();
                let pf = tokio::task::spawn_blocking(move || {
                    SessionTable::prepare_finish(
                        &prompt_text,
                        &prompt_ids,
                        &late_ids,
                        special_spans.map(Arc::unwrap_or_clone),
                        &tok,
                    )
                })
                .await;
                if app.engine.epoch() == submit_epoch {
                    if let Ok(pf) = pf {
                        let evicted = app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(sid, pf);
                        release_evicted(&app, submit_epoch, evicted);
                        rguard.disarm();
                    }
                }
            }
        }
        Some(d) if d.reason == DoneReason::Cancelled && d.prefilled_tokens == 0 => {
            let is_existing = app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                .is_existing(sid, img_spans.is_some());
            if is_existing {
                // Engine may have discarded the in-place session (probe_q == 0): abandon + release
                // so dsfront never retains a stale entry after engine-side eviction.
                app.sessions.lock().unwrap_or_else(|e| e.into_inner()).abandon(sid);
                if app.engine.epoch() == submit_epoch {
                    app.engine.release(sid);
                }
                rguard.disarm();
            }
        }
        Some(d) if d.reason == DoneReason::Cancelled
            && (d.prefilled_tokens as usize) > 0
            && (d.prefilled_tokens as usize) <= prompt_ids.len() =>
        {
            let prefilled = d.prefilled_tokens as usize;
            let is_existing = app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                .is_existing(sid, img_spans.is_some());
            let eff_min = if is_existing { 1 } else { min_keep };
            if prefilled >= eff_min {
                if let Some(spans) = img_spans {
                    let kept = app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                        .finish_images_partial(sid, &prompt_ids, &spans, prefilled);
                    if kept > 0 {
                        eprintln!(
                            "req {req_id} session {sid}: cancelled mid-prefill, kept {kept}/{} prefix tokens",
                            prompt_ids.len()
                        );
                        rguard.disarm();
                    }
                } else {
                    let prompt_len = prompt_ids.len();
                    let tok = app.tok.clone();
                    let pf = tokio::task::spawn_blocking(move || {
                        SessionTable::prepare_partial_finish(
                            &prompt_text,
                            &prompt_ids,
                            prefilled,
                            special_spans.map(Arc::unwrap_or_clone),
                            &tok,
                        )
                    })
                    .await;
                    if app.engine.epoch() != submit_epoch {
                        return;
                    }
                    if let Ok(Some(pf)) = pf {
                        let kept_k = pf.ids.len();
                        let evicted = app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(sid, pf);
                        release_evicted(&app, submit_epoch, evicted);
                        eprintln!(
                            "req {req_id} session {sid}: cancelled mid-prefill, kept {kept_k}/{prompt_len} prefix tokens"
                        );
                        rguard.disarm();
                    }
                }
            }
        }
        _ => {}
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        self.app.engine.cancel(self.req_id);
        if self.ids.is_empty() {
            let min_keep = self.app.cancel_keep_min_tok();
            let is_existing = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner())
                .is_existing(self.session_id, self.img_spans.is_some());
            if min_keep > 0 && (self.prompt_ids.len() >= min_keep || is_existing) {
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    // Wait briefly for the engine's Done(prefilled_tokens) after Cancel, then keep
                    // the prefix snapshot instead of dropping the session. `_pass` and `rows_held`
                    // stay on `self` and are released as soon as drop returns.
                    let (_, dummy_rx) = mpsc::channel(1);
                    let rx = std::mem::replace(&mut self.rx, dummy_rx);
                    let prompt_ids = std::mem::take(&mut self.prompt_ids);
                    let prompt_text = Arc::clone(&self.prompt_text);
                    let special_spans = self.special_spans.take();
                    let img_spans = self.img_spans.take();
                    handle.spawn(reap_abandoned(
                        self.app.clone(),
                        rx,
                        self.session_id,
                        self.req_id,
                        self.submit_epoch,
                        min_keep,
                        prompt_ids,
                        prompt_text,
                        special_spans,
                        img_spans,
                    ));
                    return;
                }
            }
            // Cancelled during prefill before the first token: cancel the plan instead of
            // finishing it. A brand-new placeholder is removed and freed on the engine; an
            // existing in-place session stays intact.
            let removed = {
                let mut t = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner());
                if self.img_spans.is_some() { t.cancel_plan_images(self.session_id) } else { t.cancel_plan(self.session_id) }
            };
            if removed && self.app.engine.epoch() == self.submit_epoch {
                self.app.engine.release(self.session_id);
            }
            return;
        }
        // The client went away mid-request. A cancelled session keeps what it processed, of
        // which what we received is a prefix: still good for the conversation's next turn.
        if let Some(spans) = self.img_spans.clone() {
            self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).finish_images(self.session_id, &self.prompt_ids, &spans, &self.ids);
        } else {
            let pf = SessionTable::prepare_finish(
                &self.prompt_text,
                &self.prompt_ids,
                &self.ids,
                self.special_spans.take().map(Arc::unwrap_or_clone),
                &self.app.tok,
            );
            let evicted = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner()).commit_finish(self.session_id, pf);
            release_evicted(&self.app, self.submit_epoch, evicted);
        }
    }
}

enum ImageInput<'a> {
    Borrowed(&'a [Value]),
    Owned(Vec<Value>),
}

impl ImageInput<'_> {
    fn as_slice(&self) -> &[Value] {
        match self {
            ImageInput::Borrowed(s) => s,
            ImageInput::Owned(v) => v,
        }
    }
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    fn into_vec(self) -> Vec<Value> {
        match self {
            ImageInput::Borrowed(s) => s.to_vec(),
            ImageInput::Owned(v) => v,
        }
    }
}

/// Holds a freshly planned session until `Gen` takes it over. Dropping it while still armed (the
/// request future was cancelled, or failed before submitting) gives the session back.
struct PlanGuard {
    app: Arc<App>,
    session_id: u64,
    is_images: bool,
    armed: bool,
}

impl PlanGuard {
    fn new(app: Arc<App>, session_id: u64, is_images: bool) -> PlanGuard {
        PlanGuard { app, session_id, is_images, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut t = self.app.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_images {
            t.cancel_plan_images(self.session_id);
        } else {
            t.cancel_plan(self.session_id);
        }
    }
}

pub(crate) async fn start(app: &Arc<App>, p: &Prepared, pass: Pass) -> Result<Gen, ApiError> {
    start_inner(app, p, ImageInput::Borrowed(&p.images), pass).await
}

/// Like `start`, but takes the request's images out and frees them as soon as the encoder has read
/// them (the caller's `p.images` is left empty).
pub(crate) async fn start_mut(app: &Arc<App>, p: &mut Prepared, pass: Pass) -> Result<Gen, ApiError> {
    let images = std::mem::take(&mut p.images);
    let mut gen = start_inner(app, p, ImageInput::Owned(images), pass).await?;
    // The Gen now owns the row share: it is freed on the first engine token (prefill done) or on drop.
    gen.rows_held = p.rows_held.take();
    Ok(gen)
}

async fn start_inner(app: &Arc<App>, p: &Prepared, images: ImageInput<'_>, pass: Pass) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg);
    let bad = |msg: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    let submit_epoch = app.sync_engine_epoch();
    let max_stop_ids = 32 - usize::from(!p.ignore_eos);
    if p.stop_ids.len() > max_stop_ids {
        return Err(bad(format!(
            "too many stop_token_ids: at most {max_stop_ids} are allowed (the engine accepts 32 stop ids including EOS)"
        )));
    }
    if let Some(&bad_id) = p.stop_ids.iter().find(|&&id| id >= info.vocab_size) {
        let vocab = info.vocab_size;
        return Err(bad(format!(
            "stop_token_ids entry {bad_id} is out of range: the vocabulary has {vocab} tokens (0 to {})",
            vocab.saturating_sub(1)
        )));
    }
    let ctx = info.max_context as usize;
    if let Some(ids) = p.prompt_ids.as_ref() {
        if ids.len() >= ctx {
            return Err(ApiError::context_length_exceeded(format!(
                "the prompt is {} tokens; the context window is {ctx}",
                ids.len()
            )));
        }
    }
    if p.prompt.len() > ctx.saturating_mul(8) {
        return Err(ApiError::context_length_exceeded(format!(
            "the prompt is {} bytes; the context window is {ctx} tokens",
            p.prompt.len()
        )));
    }
    if images.len() > 0 {
        return start_images(app, p, images, pass, info, submit_epoch).await;
    }
    let glp = p.glp;
    let prompt_text: Arc<str> = Arc::from(p.prompt.as_str());
    let special_spans = p.special_spans.as_ref().map(|v| Arc::new(v.clone()));
    let (plan, released, prediction, mut guard) = if let Some(ids) = p.prompt_ids.clone() {
        let (plan, released) = app.sessions.lock().unwrap_or_else(|e| e.into_inner()).plan_ids(ids, glp);
        let guard = PlanGuard::new(app.clone(), plan.session_id, false);
        (plan, released, Vec::new(), guard)
    } else {
        let app2 = app.clone();
        let text = Arc::clone(&prompt_text);
        let spans = special_spans.clone();
        let parts = p.prediction.clone();
        tokio::task::spawn_blocking(move || {
            // copy drafts: the prediction's ids, its parts kept apart by an id the engine never drafts
            let mut pred: Vec<u32> = Vec::new();
            for part in &parts {
                if pred.len() >= app2.cfg.prediction_max {
                    break;
                }
                if !pred.is_empty() {
                    pred.push(u32::MAX);
                }
                pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
            }
            pred.truncate(app2.cfg.prediction_max);
            let spans_ref = spans.as_deref().map(|v| v.as_slice());
            let mut pending = {
                let mut t = app2.sessions.lock().unwrap_or_else(|e| e.into_inner());
                t.plan_begin(text.as_ref(), spans_ref, &app2.tok, glp)
            };
            let guard = PlanGuard::new(app2.clone(), pending.session_id, false);
            // Release evicted sessions immediately, even if the client drops while tokenizing.
            for s in &pending.released {
                app2.engine.release(*s);
            }
            pending.released.clear();
            let (plan, released) = SessionTable::encode_pending_suffix(
                pending,
                text.as_ref(),
                spans_ref,
                &app2.tok,
                app2.cfg.tokenize_threads,
            );
            (plan, released, pred, guard)
        })
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))?
    };
    for s in released {
        app.engine.release(s);
    }
    if plan.ids.is_empty() {
        return Err(bad("prompt must not be empty".into()));
    }
    if plan.ids.len() >= ctx {
        return Err(ApiError::context_length_exceeded(format!(
            "the prompt is {} tokens; the context window is {ctx}",
            plan.ids.len()
        )));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | if p.glp { FLAG_GLP } else { 0 }
            | if p.exact { crate::protocol::FLAG_EXACT } else { 0 },
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let (req_id, rx) = match app.engine.submit_for_epoch(submit, Some(submit_epoch)) {
        Ok(x) => x,
        Err(e) => return Err(unavailable(e)),
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(p.prompt.len()));
    let parser_mode = if p.prompt.ends_with(crate::encoding::THINK_START) { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let gen = Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prefix_hint: plan.reused,
        matched_stop: None,
        prompt_text,
        prompt_ids: plan.ids,
        special_spans,
        img_spans: None,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_options(parser_mode, p.tools, p.ignore_eos),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        user_stopped: false,
        loop_aborted: false,
        done: false,
        eos_id: info.eos_id,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw,
        want_logprobs: p.logprobs,
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        logprobs_pending: Vec::new(),
        logprobs_queue: VecDeque::new(),
        lp_passed_bytes: 0,
        rows_held: None,
        submit_epoch,
        retry_images: None,
    };
    guard.disarm();
    Ok(gen)
}

/// A request with images (docs/vision.md): its images through the encoder, the placeholders expanded into
/// their spans, and a session of its own that the engine frees at the end (no KEEP) and the text table
/// never sees, so text requests' prefix reuse is untouched.
async fn start_images(app: &Arc<App>, p: &Prepared, images: ImageInput<'_>, pass: Pass, info: crate::protocol::HelloEngine, submit_epoch: u64) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), msg);
    let unavailable = |msg: String| ApiError(StatusCode::SERVICE_UNAVAILABLE, "server_error".into(), msg);
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    let n_records = images.len();
    crate::vision::validate_records(images.as_slice()).map_err(bad)?;
    let images = images.into_vec();
    // Each URL fetch can take 20 s; allow a full 100-image request to finish encoding.
    let image_timeout = Duration::from_secs(90 + 20 * n_records.saturating_sub(1) as u64);
    // SHA-256 over inline payloads and prompt tokenisation both happen off the Tokio worker thread.
    let (images, keys, ids) = {
        let (app2, ep) = (app.clone(), EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() });
        tokio::task::spawn_blocking(move || {
            let keys: Vec<Option<[u8; 32]>> = images.iter().map(crate::vision::inline_record_key).collect();
            let ids = app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads);
            (images, keys, ids)
        })
        .await
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "server_error".into(), e.to_string()))?
    };
    let mut meta: Vec<Option<(u32, u64)>> = vec![None; n_records];
    {
        let mut cache = app.image_meta_cache.lock().unwrap_or_else(|e| e.into_inner());
        for (i, key) in keys.iter().enumerate() {
            if let Some(k) = key {
                meta[i] = cache.get(k);
            }
        }
    }
    let miss_indices: Vec<usize> = meta.iter().enumerate().filter_map(|(i, m)| m.is_none().then_some(i)).collect();
    let mut encs: Vec<crate::vision::Encoded> = Vec::new();
    let mut encoded_slices: Vec<Option<(usize, usize)>> = vec![None; n_records];
    let mut rows: Vec<u32> = vec![0; n_records];
    let mut hashes: Vec<u64> = vec![0; n_records];
    for (i, m) in meta.iter().enumerate() {
        if let Some((r, h)) = m {
            rows[i] = *r;
            hashes[i] = *h;
        }
    }
    let cached_rows: usize = rows.iter().map(|&r| r as usize).sum();
    let min_miss = miss_indices.len().saturating_mul(3);
    if cached_rows.saturating_add(min_miss) > app.cfg.max_image_rows {
        return Err(bad(crate::vision::too_many_rows(
            app.cfg.max_image_rows,
            cached_rows.saturating_add(min_miss),
        )));
    }
    let mut encoder_ms = 0.0f64;
    if !miss_indices.is_empty() {
        let miss_records: Vec<Value> = miss_indices.iter().map(|&i| images[i].clone()).collect();
        let miss_timeout = Duration::from_secs(90 + 20 * miss_records.len().saturating_sub(1) as u64);
        let miss_cap = app.cfg.max_image_rows - cached_rows;
        let enc = crate::vision::encode(&addr, &miss_records, miss_timeout, miss_cap)
            .await
            .map_err(|e| {
                if crate::vision::is_request_error(&e) {
                    if e.starts_with("at most ") {
                        let miss_total = e
                            .rsplit_once("take ")
                            .and_then(|(_, n)| n.trim().parse::<usize>().ok());
                        if let Some(miss_total) = miss_total {
                            let combined = cached_rows.saturating_add(miss_total);
                            if cached_rows > 0 && combined > app.cfg.max_image_rows {
                                return bad(crate::vision::too_many_rows(app.cfg.max_image_rows, combined));
                            }
                        }
                        bad(e)
                    } else {
                        bad(e)
                    }
                } else {
                    unavailable(e)
                }
            })?;
        encoder_ms += enc.ms;
        let enc_idx = encs.len();
        let enc_rows = enc.rows.clone();
        let enc_hashes = enc.hashes.clone();
        encs.push(enc);
        let mut cache = app.image_meta_cache.lock().unwrap_or_else(|e| e.into_inner());
        for (pos, &orig_idx) in miss_indices.iter().enumerate() {
            let (r, h) = (enc_rows[pos], enc_hashes[pos]);
            rows[orig_idx] = r;
            hashes[orig_idx] = h;
            meta[orig_idx] = Some((r, h));
            encoded_slices[orig_idx] = Some((enc_idx, pos));
            if let Some(k) = keys[orig_idx] {
                cache.insert(k, r, h);
            }
        }
    }
    let total_rows: usize = rows.iter().map(|&r| r as usize).sum();
    if total_rows > app.cfg.max_image_rows {
        return Err(bad(crate::vision::too_many_rows(app.cfg.max_image_rows, total_rows)));
    }
    let (ids, starts) = crate::vision::expand(&ids, &rows).map_err(bad)?;
    // the encoder has said what the images really take: hold that, not the estimate
    if let Some(held) = &p.rows_held {
        held.shrink_to(total_rows);
    }
    let ctx = info.max_context as usize;
    if ids.is_empty() {
        return Err(bad("prompt must not be empty".into()));
    }
    if ids.len() >= ctx {
        return Err(ApiError::context_length_exceeded(format!(
            "the prompt is {} tokens with its images; the context window is {ctx}",
            ids.len()
        )));
    }
    let max_new = (p.max_tokens as usize).min(ctx - ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let img_spans: Vec<crate::session::ImageSpanKey> = starts
        .iter()
        .zip(&rows)
        .zip(&hashes)
        .map(|((&start, &rows), &hash)| crate::session::ImageSpanKey { start, rows, hash })
        .collect();
    if app.sync_engine_epoch() != submit_epoch {
        return Err(unavailable("engine restarted".into()));
    }
    let (plan, released) = app.sessions.lock().unwrap_or_else(|e| e.into_inner()).plan_images(ids, &img_spans, p.glp);
    let mut guard = PlanGuard::new(app.clone(), plan.session_id, true);
    release_evicted(app, submit_epoch, released);
    let session_id = plan.session_id;
    let mut need_extra: Vec<usize> = Vec::new();
    for i in 0..n_records {
        let end = img_spans[i].start as usize + img_spans[i].rows as usize;
        if end > plan.reused && encoded_slices[i].is_none() {
            need_extra.push(i);
        }
    }
    if !need_extra.is_empty() {
        let extra_records: Vec<Value> = need_extra.iter().map(|&i| images[i].clone()).collect();
        let extra_timeout = Duration::from_secs(90 + 20 * extra_records.len().saturating_sub(1) as u64);
        let enc = crate::vision::encode(&addr, &extra_records, extra_timeout, app.cfg.max_image_rows)
            .await
            .map_err(|e| if crate::vision::is_request_error(&e) { bad(e) } else { unavailable(e) })?;
        let mismatch = enc.rows.len() != need_extra.len()
            || enc.hashes.len() != need_extra.len()
            || need_extra.iter().enumerate().any(|(pos, &orig_idx)| {
                enc.rows[pos] != rows[orig_idx] || enc.hashes[pos] != hashes[orig_idx]
            });
        if mismatch {
            let mut cache = app.image_meta_cache.lock().unwrap_or_else(|e| e.into_inner());
            for &orig_idx in &need_extra {
                if let Some(k) = keys[orig_idx] {
                    cache.remove(&k);
                }
            }
            return Err(unavailable("image encoder: cached metadata mismatch".into()));
        }
        encoder_ms += enc.ms;
        let enc_idx = encs.len();
        encs.push(enc);
        for (pos, &orig_idx) in need_extra.iter().enumerate() {
            encoded_slices[orig_idx] = Some((enc_idx, pos));
        }
    }
    let present: Vec<bool> = encoded_slices.iter().map(Option::is_some).collect();
    let n_skipped = present.iter().filter(|&&b| !b).count();
    let base_flags = FLAG_KEEP
        | if p.seed.is_some() { FLAG_SEED } else { 0 }
        | if p.logprobs { FLAG_LOGPROBS } else { 0 }
        | if p.glp { FLAG_GLP } else { 0 }
        | if p.exact { crate::protocol::FLAG_EXACT } else { 0 };
    let flags_dense = base_flags | crate::protocol::FLAG_IMAGES;
    let (submit_flags, images_payload, retry_images) = if n_skipped == 0 {
        let direct = encs.len() == 1
            && encoded_slices.iter().enumerate().all(|(i, s)| *s == Some((0, i)));
        let payload = if direct {
            crate::vision::payload(&starts, encs.pop().unwrap())
        } else {
            let mut payload = Vec::with_capacity(4 + 16 * n_records + total_rows * crate::vision::IMAGE_DIM * 2);
            payload.extend_from_slice(&(n_records as u32).to_le_bytes());
            for i in 0..n_records {
                payload.extend_from_slice(&starts[i].to_le_bytes());
                payload.extend_from_slice(&rows[i].to_le_bytes());
                payload.extend_from_slice(&hashes[i].to_le_bytes());
            }
            for i in 0..n_records {
                let (ei, pos) = encoded_slices[i].expect("present image encoded");
                payload.extend_from_slice(crate::vision::row_slice(&encs[ei], pos));
            }
            payload
        };
        drop(images);
        (flags_dense, payload, None)
    } else {
        let slices: Vec<&[u8]> = (0..n_records)
            .filter(|&i| present[i])
            .map(|i| {
                let (ei, pos) = encoded_slices[i].expect("present image encoded");
                crate::vision::row_slice(&encs[ei], pos)
            })
            .collect();
        let payload = crate::vision::payload_sparse_from_slices(&starts, &rows, &hashes, &present, &slices);
        let retry = RetryImages {
            records: images,
            keys,
            addr: addr.clone(),
            timeout: image_timeout,
            max_image_rows: app.cfg.max_image_rows,
            starts: starts.clone(),
            seed: p.seed.unwrap_or(0),
            temperature: p.temperature,
            top_p: p.top_p,
            top_k: p.top_k,
            max_new_tokens: max_new,
            flags_dense,
            n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
            prefix_hint: plan.reused as u32,
            stop_ids: stop_ids.clone(),
            base_session_id: plan.base_session_id,
            epoch: submit_epoch,
            retried: false,
        };
        (flags_dense | crate::protocol::FLAG_IMAGES_SPARSE, payload, Some(retry))
    };
    drop(encs);
    let submit = Submit {
        req_id: 0,
        session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: submit_flags,
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: Some(images_payload),
        prediction: Vec::new(),
    };
    let (req_id, rx) = match app.engine.submit_for_epoch(submit, Some(submit_epoch)) {
        Ok(v) => v,
        Err(e) => return Err(unavailable(e)),
    };
    let how = if plan.base_session_id != 0 {
        format!("session {session_id} fork of {} (reused {} ids)", plan.base_session_id, plan.reused)
    } else if plan.reused > 0 {
        format!("session {session_id} in place (reused {} ids)", plan.reused)
    } else {
        format!("session {session_id} new (kept)")
    };
    eprintln!(
        "req {req_id} images: {n_records} ({total_rows} rows), encoder {encoder_ms:.0} ms, skipped {n_skipped}/{n_records} cached; prompt {} ids; {how}",
        plan.ids.len()
    );
    let parser_mode = if p.prompt.ends_with(crate::encoding::THINK_START) { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let gen = Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id,
        prefix_hint: plan.reused,
        matched_stop: None,
        prompt_text: Arc::from(p.prompt.as_str()),
        prompt_ids: plan.ids,
        special_spans: p.special_spans.as_ref().map(|v| Arc::new(v.clone())),
        img_spans: Some(img_spans),
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        parser: StreamParser::with_options(parser_mode, p.tools, p.ignore_eos),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        user_stopped: false,
        loop_aborted: false,
        done: false,
        eos_id: info.eos_id,
        t0: Instant::now(),
        first_token: None,
        raw: p.raw,
        want_logprobs: p.logprobs,
        n_top_logprobs: if p.logprobs { p.top_logprobs } else { 0 },
        logprobs_pending: Vec::new(),
        logprobs_queue: VecDeque::new(),
        lp_passed_bytes: 0,
        rows_held: None,
        submit_epoch,
        retry_images,
    };
    guard.disarm();
    Ok(gen)
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref()).await {
        return if e.starts_with("cannot read") { bad_request(e) } else { error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) };
    }
    let mut p = match prepare(&app.cfg, &req) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let (resp_model, is_glp) = match resolve_model_glp(&app.cfg, req.get("model").and_then(Value::as_str)) {
        Ok(v) => v,
        Err(e) => return e.response(),
    };
    p.model = resp_model;
    p.glp = is_glp;
    if let Err(refusal) = hold_image_rows(&app.cfg, &app.image_rows, &mut p) {
        return refusal;
    }
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { req } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return stream(app, p, req, StreamStart::Wait);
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
        return stream(app, p, req, StreamStart::Ready(gen));
    }
    let mut gen = match start_mut(&app, &mut p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = p.model.clone();
    // non-streaming
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut all_lps: Vec<TokenLogprob> = Vec::new();
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        all_lps.extend(gen.take_logprobs());
        for d in out.drain(..) {
            match d {
                Delta::Reasoning(s) => reasoning.push_str(&s),
                Delta::Content(s) => content.push_str(&s),
                Delta::ToolCall(_, name, args) => calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args)),
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        }
    };
    let logprobs_val = if p.logprobs {
        json!({"content": all_lps.iter().map(TokenLogprob::json).collect::<Vec<_>>()})
    } else {
        Value::Null
    };
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": logprobs_val, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
pub(crate) fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

enum StreamStart {
    Wait,
    Ready(Gen),
}

/// Send an SSE event with a 60 s write timeout. A client that stops reading must not hold the
/// request (and its engine session) forever; false means the caller should return and drop Gen.
pub(crate) async fn sse_send(tx: &mpsc::Sender<Event>, ev: Event) -> bool {
    matches!(tokio::time::timeout(Duration::from_secs(60), tx.send(ev)).await, Ok(Ok(())))
}

/// A streamed answer. Without a start it waits at the gate first: the stream starts at once with a
/// comment saying why, and a refusal (the hold limit, a shutdown) is its error event. Any stream gets
/// a comment after KEEP_ALIVE without an event (waiting at the gate, or for a long prefill), and
/// empty-delta OpenAI SSE data chunks every `DSGB10_SSE_DATA_KEEPALIVE_S` while waiting for the
/// next engine event so proxies that strip comments never time out the body.
fn stream(app: Arc<App>, mut p: Prepared, req: Value, start: StreamStart) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let last = |e: ApiError| {
            let tx = tx.clone();
            async move {
                let _ = sse_send(&tx, Event::default().data(e.json().to_string())).await;
                let _ = sse_send(&tx, Event::default().data("[DONE]")).await;
            }
        };
        let mut gen = match start {
            StreamStart::Ready(g) => g,
            StreamStart::Wait => {
                let pass = {
                    let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                    let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                    if !sse_send(&tx, Event::default().comment(note)).await {
                        return;
                    }
                    tokio::select! {
                        r = app.gate.enter(&app.engine) => match r {
                            Ok(pass) => pass,
                            Err(r) => return last(refused(r)).await,
                        },
                        _ = tx.closed() => return, // the client went away: counted out at the gate
                    }
                };
                tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    r = start_mut(&app, &mut p, pass) => match r {
                        Ok(g) => g,
                        Err(e) => return last(e).await,
                    },
                }
            }
        };
        dump(&app, &req, &p, &gen);
        let id = format!("chatcmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = p.model.clone();
        let chunk = |delta: Value, logprobs: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}]})
        };
        let send = |v: Value| sse_send(&tx, Event::default().data(v.to_string()));
        if !send(chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)).await {
            return;
        }
        let mut out = Vec::new();
        let mut pending_lps: Vec<TokenLogprob> = Vec::new();
        let data_ka = app.sse_data_keepalive();
        let ka_sleep = tokio::time::sleep(data_ka);
        tokio::pin!(ka_sleep);
        loop {
            // Pin next_stream so a keepalive tick never drops/cancels the in-flight engine read.
            let end = {
                let next_fut = gen.next_stream(&mut out);
                tokio::pin!(next_fut);
                loop {
                    if data_ka.is_zero() {
                        tokio::select! {
                            biased;
                            _ = tx.closed() => return, // client gone; dropping gen cancels the request
                            r = &mut next_fut => break r,
                        }
                    } else {
                        tokio::select! {
                            biased;
                            _ = tx.closed() => return, // client gone; dropping gen cancels the request
                            r = &mut next_fut => break r,
                            _ = &mut ka_sleep => {
                                if !send(chunk(json!({}), Value::Null, None)).await {
                                    return;
                                }
                                ka_sleep.as_mut().reset(tokio::time::Instant::now() + data_ka);
                            }
                        }
                    }
                }
            };
            pending_lps.extend(gen.take_logprobs());
            // Coalesce adjacent content deltas from speculative multi-token batches so one chunk
            // carries the batch's complete content and its exact logprobs.
            let mut coalesced: Vec<StreamDelta> = Vec::with_capacity(out.len());
            for d in out.drain(..) {
                match d {
                    StreamDelta::Content(s) => {
                        if let Some(StreamDelta::Content(prev)) = coalesced.last_mut() {
                            prev.push_str(&s);
                        } else {
                            coalesced.push(StreamDelta::Content(s));
                        }
                    }
                    StreamDelta::ToolCallArgs { index, delta } => {
                        let merged = match coalesced.last_mut() {
                            Some(StreamDelta::ToolCallArgs { index: prev_index, delta: prev_delta })
                                if *prev_index == index =>
                            {
                                prev_delta.push_str(&delta);
                                true
                            }
                            _ => false,
                        };
                        if !merged {
                            coalesced.push(StreamDelta::ToolCallArgs { index, delta });
                        }
                    }
                    other => coalesced.push(other),
                }
            }
            for d in coalesced {
                match d {
                    StreamDelta::Reasoning(s) => {
                        if !send(chunk(json!({"reasoning_content": s}), Value::Null, None)).await {
                            return;
                        }
                        if !data_ka.is_zero() {
                            ka_sleep.as_mut().reset(tokio::time::Instant::now() + data_ka);
                        }
                    }
                    StreamDelta::Content(s) => {
                        let lp = if p.logprobs && !pending_lps.is_empty() {
                            let content: Vec<Value> = pending_lps.drain(..).map(|t| t.json()).collect();
                            json!({"content": content})
                        } else {
                            Value::Null
                        };
                        if !send(chunk(json!({"content": s}), lp, None)).await {
                            return;
                        }
                        if !data_ka.is_zero() {
                            ka_sleep.as_mut().reset(tokio::time::Instant::now() + data_ka);
                        }
                    }
                    StreamDelta::ToolCallStart { index, name } => {
                        let tool_id = format!("call_{}", app.random_hex(24));
                        let call = json!({
                            "index": index, "id": tool_id, "type": "function",
                            "function": {"name": name, "arguments": ""}
                        });
                        if !send(chunk(json!({"tool_calls": [call]}), Value::Null, None)).await {
                            return;
                        }
                        if !data_ka.is_zero() {
                            ka_sleep.as_mut().reset(tokio::time::Instant::now() + data_ka);
                        }
                    }
                    StreamDelta::ToolCallArgs { index, delta } => {
                        if !delta.is_empty() {
                            let call = json!({"index": index, "function": {"arguments": delta}});
                            if !send(chunk(json!({"tool_calls": [call]}), Value::Null, None)).await {
                                return;
                            }
                            if !data_ka.is_zero() {
                                ka_sleep.as_mut().reset(tokio::time::Instant::now() + data_ka);
                            }
                        }
                    }
                    StreamDelta::ToolCallDone { .. } => {}
                }
            }
            match end {
                Ok(None) => continue,
                Ok(Some((finish, usage))) => {
                    if p.logprobs && !pending_lps.is_empty() {
                        let content: Vec<Value> = pending_lps.drain(..).map(|t| t.json()).collect();
                        let _ = send(chunk(json!({}), json!({"content": content}), None)).await;
                    }
                    let _ = send(chunk(json!({}), Value::Null, Some(finish.as_str()))).await;
                    if p.include_usage {
                        let _ = send(json!({"id": id, "object": "chat.completion.chunk", "created": created,
                                            "model": model, "choices": [], "usage": usage.json()}))
                        .await;
                    }
                    break;
                }
                Err(e) => {
                    let _ = send(json!({"error": {"message": e, "type": "server_error", "param": null, "code": "server_error"}})).await;
                    break;
                }
            }
        }
        let _ = sse_send(&tx, Event::default().data("[DONE]")).await;
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(KeepAlive::new().interval(KEEP_ALIVE)).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            glp_model_name: None,
            api_key: None,
            max_tokens_cap: 32768,
            default_max_tokens: 16384,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
            max_sessions: 256,
            max_cache_tokens: 16 << 20,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: off, none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: off, none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn top_level_enable_thinking_and_off_effort() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        // top-level enable_thinking acts like chat_template_kwargs.enable_thinking
        assert_eq!(with(&cfg(), json!({"enable_thinking": true})).unwrap().mode, ThinkingMode::Thinking);
        assert_eq!(with(&cfg_thinking(), json!({"enable_thinking": false})).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(
            with(&cfg_thinking(), json!({"enable_thinking": true, "thinking": false})).unwrap().mode,
            ThinkingMode::Chat
        );
        assert_eq!(with(&cfg(), json!({"enable_thinking": false, "reasoning_effort": "high"})).unwrap().mode, ThinkingMode::Chat);
        // reasoning_effort "off" is accepted as an alias for "none"
        assert_eq!(effort_budget(Some(&json!("off")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!(" OFF ")), 75).unwrap(), 0);
        assert_eq!(with(&cfg_thinking(), json!({"reasoning_effort": "off"})).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(with(&cfg(), json!({"reasoning_effort": "off", "thinking": true})).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 101]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), "at most 100 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "rate_limit_exceeded");
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    // ---------------------------------------------------------------- new API surface tests

    pub(crate) fn synthetic_tokenizer() -> Arc<Tokenizer> {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 2));
        }
        let j = json!({
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false}
            ],
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        Arc::new(Tokenizer::from_json(&j.to_string()).unwrap())
    }

    pub(crate) struct TestServer {
        pub(crate) addr: std::net::SocketAddr,
        handle: tokio::task::JoinHandle<()>,
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.handle.abort();
        }
    }

    pub(crate) async fn serve_app(app: Arc<App>) -> TestServer {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let routes = router(app);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(l, routes).await;
        });
        TestServer { addr, handle }
    }

    fn decode_chunked(mut b: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let Some(pos) = b.windows(2).position(|w| w == b"\r\n") else { break };
            let line = String::from_utf8_lossy(&b[..pos]);
            let size = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            b = &b[pos + 2..];
            if size == 0 {
                break;
            }
            if b.len() < size {
                out.extend_from_slice(b);
                break;
            }
            out.extend_from_slice(&b[..size]);
            b = &b[size..];
            if b.starts_with(b"\r\n") {
                b = &b[2..];
            }
        }
        out
    }

    pub(crate) async fn http_req(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> (u16, std::collections::HashMap<String, String>, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let body = body.unwrap_or("");
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-length: {}\r\n", body.len());
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        req.push_str(body);
        s.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.unwrap();
        let split = buf.windows(4).position(|w| w == b"\r\n\r\n").expect("HTTP response has headers");
        let head = String::from_utf8_lossy(&buf[..split]).into_owned();
        let mut lines = head.lines();
        let status: u16 = lines.next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
        let mut hdrs = std::collections::HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let raw_body = &buf[split + 4..];
        let body_bytes = if hdrs.get("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
            decode_chunked(raw_body)
        } else {
            raw_body.to_vec()
        };
        (status, hdrs, String::from_utf8_lossy(&body_bytes).into_owned())
    }

    pub(crate) fn sse_data(body: &str) -> Vec<String> {
        body.lines().filter_map(|l| l.strip_prefix("data: ").map(str::to_string)).collect()
    }

    /// Incremental reader for a chunked SSE HTTP response, so a test can consume a prefix of the
    /// stream and then drop the connection to exercise client-disconnect cancellation.
    struct SseLineReader {
        sock: tokio::net::TcpStream,
        raw: Vec<u8>,
        decoded: Vec<u8>,
        pos: usize,
    }

    impl SseLineReader {
        async fn open(addr: std::net::SocketAddr, body: &str) -> Self {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{}",
                body.len(), body
            );
            sock.write_all(req.as_bytes()).await.unwrap();
            let mut r = SseLineReader { sock, raw: Vec::new(), decoded: Vec::new(), pos: 0 };
            let mut tmp = [0u8; 4096];
            loop {
                let n = r.sock.read(&mut tmp).await.unwrap();
                assert!(n > 0, "response closed before headers");
                r.raw.extend_from_slice(&tmp[..n]);
                if let Some(i) = r.raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&r.raw[..i]).into_owned();
                    let mut lines = head.lines();
                    let status = lines.next().unwrap_or("");
                    assert!(status.starts_with("HTTP/1.1 200"), "unexpected status: {status}");
                    assert!(lines.any(|l| {
                        let Some((k, v)) = l.split_once(':') else { return false };
                        k.trim().eq_ignore_ascii_case("transfer-encoding")
                            && v.trim().to_ascii_lowercase().contains("chunked")
                    }), "expected chunked SSE response: {head}");
                    r.raw.drain(..i + 4);
                    r.decoded = decode_chunked(&r.raw);
                    break;
                }
            }
            r
        }

        async fn next_line(&mut self) -> Option<String> {
            use tokio::io::AsyncReadExt;
            loop {
                let rest = &self.decoded[self.pos..];
                if let Some(i) = rest.iter().position(|&b| b == b'\n') {
                    let line = String::from_utf8_lossy(&rest[..i]).trim_end_matches('\r').to_string();
                    self.pos += i + 1;
                    return Some(line);
                }
                let mut tmp = [0u8; 4096];
                let n = self.sock.read(&mut tmp).await.ok()?;
                if n == 0 {
                    return None;
                }
                self.raw.extend_from_slice(&tmp[..n]);
                let d = decode_chunked(&self.raw);
                if d.len() > self.decoded.len() {
                    self.decoded.extend_from_slice(&d[self.decoded.len()..]);
                }
            }
        }

        async fn next_data(&mut self) -> Option<String> {
            loop {
                let line = self.next_line().await?;
                if let Some(d) = line.strip_prefix("data: ") {
                    return Some(d.to_string());
                }
            }
        }
    }

    pub(crate) async fn spawn_mock(tok: Arc<Tokenizer>) -> (std::path::PathBuf, tokio::task::JoinHandle<()>) {
        static SOCK_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dsfront-test-{}-{}-{seq}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let cfg = crate::mock::MockConfig {
            socket: path.clone(),
            tok: tok.clone(),
            delay: Duration::ZERO,
            prefill_tok_per_s: 0.0,
            max_context: 8192,
        };
        let handle = tokio::spawn(async move {
            let _ = crate::mock::run(cfg).await;
        });
        for _ in 0..200 {
            if path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        (path, handle)
    }

    #[test]
    fn logprobs_request_parsing_and_token_json() {
        let p = prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 2})).unwrap();
        assert!(p.logprobs && p.top_logprobs == 2);
        let p = prepare(&cfg(), &request()).unwrap();
        assert!(!p.logprobs && p.top_logprobs == 0);
        // top_logprobs implies logprobs unless logprobs is explicitly false
        let p = prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5})).unwrap();
        assert!(p.logprobs && p.top_logprobs == 5);
        let p = prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 0})).unwrap();
        assert!(p.logprobs && p.top_logprobs == 0);
        for bad in [json!(21), json!(-1), json!(1.5), json!("2"), json!(true)] {
            let r = json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": bad});
            assert!(prepare(&cfg(), &r).is_err(), "top_logprobs {bad} must fail");
        }
        for bad in [json!(1), json!("true"), json!([])] {
            let r = json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": bad});
            assert!(prepare(&cfg(), &r).is_err(), "logprobs {bad} must fail");
        }
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": false, "top_logprobs": 5});
        assert!(prepare(&cfg(), &r).err().unwrap().contains("top_logprobs requires"));

        let lp = TokenLogprob {
            token: "hi".into(),
            logprob: -0.5,
            bytes: b"hi".to_vec(),
            top_logprobs: vec![("hi".into(), -0.5, b"hi".to_vec()), ("ho".into(), -1.0, b"ho".to_vec())],
            char_count: 2,
        };
        let v = lp.json();
        assert_eq!(v["token"], "hi");
        assert_eq!(v["logprob"], json!(-0.5));
        assert_eq!(v["bytes"], json!([104, 105]));
        assert_eq!(v["top_logprobs"][0]["token"], "hi");
        assert_eq!(v["top_logprobs"][1]["logprob"], json!(-1.0));
        assert_eq!(v["top_logprobs"][1]["bytes"], json!([104, 111]));
    }

    #[test]
    fn response_format_wiring() {
        let mut r = request();
        r["response_format"] = json!({"type": "text"});
        let p = prepare(&cfg(), &r).unwrap();
        assert!(!p.prompt.contains("## Response Format:"));

        let mut r = request();
        r["response_format"] = json!({"type": "json_object"});
        let p = prepare(&cfg(), &r).unwrap();
        assert!(p.prompt.contains("## Response Format:"), "{}", p.prompt);
        assert!(p.prompt.contains("{\"type\": \"object\"}") || p.prompt.contains("{\"type\":\"object\"}"), "{}", p.prompt);

        let mut r = request();
        r["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}});
        let p = prepare(&cfg(), &r).unwrap();
        assert!(p.prompt.contains("## Response Format:"));
        assert!(p.prompt.contains("\"properties\"") && p.prompt.contains("\"a\""), "{}", p.prompt);

        for bad in [
            json!({"type": "xml"}),
            json!({"type": "json_schema"}),
            json!({"type": "json_schema", "json_schema": {"name": "x"}}),
            json!({"type": "json_schema", "json_schema": {"schema": []}}),
            json!("json_object"),
            json!({"no_type": true}),
        ] {
            let mut r = request();
            r["response_format"] = bad.clone();
            assert!(prepare(&cfg(), &r).is_err(), "response_format {bad} must fail");
            let e = prepare(&cfg(), &r).err().unwrap();
            assert!(e.contains("response_format") || e.contains("unsupported"), "{e}");
        }
    }

    #[test]
    fn tool_choice_parallel_calls_and_extra_body() {
        let tools = json!([
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}, "namespace": "ns"}
        ]);
        let mk = |extra: Value| {
            let mut r = json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools.clone()});
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r
        };
        let p = prepare(&cfg(), &mk(json!({"tool_choice": "none"}))).unwrap();
        assert!(!p.tools && !p.prompt.contains("## Tools"));
        let p = prepare(&cfg(), &mk(json!({"tool_choice": "auto"}))).unwrap();
        assert!(p.tools && p.prompt.contains("\"name\": \"f\"") && p.prompt.contains("\"name\": \"g\""));
        let p = prepare(&cfg(), &mk(json!({"tool_choice": "required"}))).unwrap();
        assert!(p.prompt.contains("You MUST call at least one of the provided tools in your response."));
        assert!(prepare(&cfg(), &json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"})).is_err());
        let p = prepare(&cfg(), &mk(json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}))).unwrap();
        assert!(p.prompt.contains("You MUST call the tool `f` in your response."));
        assert!(!p.prompt.contains("\"name\": \"g\""));
        let p = prepare(&cfg(), &mk(json!({"tool_choice": {"type": "tool", "name": "ns::g"}}))).unwrap();
        assert!(p.prompt.contains("You MUST call the tool `g` in your response."), "{}", p.prompt);
        assert!(p.prompt.contains("\"name\": \"g\"") && !p.prompt.contains("\"name\": \"f\""));
        let p1017 = prepare(&ServerConfig { encoding: Encoding::V41_1017, ..cfg() }, &mk(json!({"tool_choice": {"type": "tool", "name": "ns::g"}}))).unwrap();
        assert!(p1017.prompt.contains("You MUST call the tool `ns::g` in your response."), "{}", p1017.prompt);
        let e = prepare(&cfg(), &mk(json!({"tool_choice": {"type": "function", "function": {"name": "zz"}}}))).err().unwrap();
        assert!(e.contains("tool_choice references unknown tool 'zz'"), "{e}");
        for bad in [json!("banana"), json!(5), json!({"type": "function"}), json!({"type": "weird", "name": "f"})] {
            assert!(prepare(&cfg(), &mk(json!({"tool_choice": bad.clone()}))).is_err(), "tool_choice {bad}");
        }
        let p = prepare(&cfg(), &mk(json!({"parallel_tool_calls": false}))).unwrap();
        assert!(p.prompt.contains("Call at most one tool in this turn (do not make parallel tool calls)."));
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "parallel_tool_calls": false});
        assert!(!prepare(&cfg(), &r).unwrap().prompt.contains("Call at most one tool"));

        // extra_body fallbacks
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {
            "chat_template_kwargs": {"thinking": true, "reasoning_effort": 30},
            "reasoning_effort": "max", "thinking": {"type": "enabled"},
            "top_k": 7, "stop_token_ids": [5, 6], "ignore_eos": true
        }});
        let p = prepare(&cfg(), &r).unwrap();
        assert_eq!(p.mode, ThinkingMode::Thinking);
        assert!(p.prompt.contains("Reasoning Effort: 30 "), "{}", p.prompt);
        assert_eq!((p.top_k, p.stop_ids, p.ignore_eos), (7, vec![5, 6], true));
        // top-level values win over extra_body
        let mut r = r;
        r["top_k"] = json!(3);
        r["reasoning_effort"] = json!("low");
        r["stop_token_ids"] = json!([9]);
        r["ignore_eos"] = json!(false);
        let p = prepare(&cfg(), &r).unwrap();
        assert!(p.prompt.contains("Reasoning Effort: 30 "), "template effort still wins");
        assert_eq!((p.top_k, p.stop_ids, p.ignore_eos), (3, vec![9], false));
        // extra_body thinking alone can switch thinking on/off
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"thinking": {"type": "enabled"}}});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Thinking);
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"thinking": {"type": "disabled"}}});
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[tokio::test]
    async fn utility_routes_cors_auth_tokenize_detokenize_metrics() {
        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.api_key = Some("testkey".into());
        let path = std::env::temp_dir().join(format!("dsfront-noengine-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let engine = crate::engine::EngineClient::start(path);
        let app = App::new(c, tok.clone(), engine);
        let srv = serve_app(app).await;
        let auth = [("Authorization", "Bearer testkey")];

        // models by id and 404
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models/m", &auth, None).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["id"], "m");
        assert_eq!(v["object"], "model");
        assert_eq!(v["owned_by"], "dsgb10");
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models/nope", &auth, None).await;
        assert_eq!(st, 404);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["message"], "model 'nope' not found");
        let (st, _, _) = http_req(srv.addr, "GET", "/v1/models/m", &[], None).await;
        assert_eq!(st, 401);

        // ping/health alias and version
        let (st, _, body) = http_req(srv.addr, "GET", "/health", &[], None).await;
        assert_eq!(st, 503);
        assert_eq!(body, "engine not connected\n");
        let (st2, _, body2) = http_req(srv.addr, "GET", "/ping", &[], None).await;
        assert_eq!((st2, body2), (st, body.clone()));
        let (st3, _, body3) = http_req(srv.addr, "GET", "/v1/health", &[], None).await;
        assert_eq!((st3, body3), (st, body.clone()));
        let (st, _, body) = http_req(srv.addr, "GET", "/version", &auth, None).await;
        assert_eq!(st, 200);
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["version"], "dsfront-0.1.0-tu95");

        // CORS preflight and headers on normal + error responses
        let (st, h, _) = http_req(srv.addr, "OPTIONS", "/v1/chat/completions", &[("Origin", "http://x"), ("Access-Control-Request-Method", "POST")], None).await;
        assert_eq!(st, 204);
        assert_eq!(h["access-control-allow-origin"], "*");
        assert_eq!(h["access-control-allow-methods"], "GET, POST, DELETE, OPTIONS");
        assert!(h["access-control-allow-headers"].contains("Authorization") && h["access-control-allow-headers"].contains("anthropic-beta"));
        let (st, h, _) = http_req(srv.addr, "GET", "/v1/models", &auth, None).await;
        assert_eq!(st, 200);
        assert_eq!(h["access-control-allow-origin"], "*");
        let (st, h, _) = http_req(srv.addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st, 401);
        assert_eq!(h["access-control-allow-origin"], "*");

        // tokenize plain prompt with and without BOS
        let (st, _, body) = http_req(srv.addr, "POST", "/tokenize", &auth, Some(r#"{"prompt":"Hello","add_special_tokens":false}"#)).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        let ids: Vec<u32> = serde_json::from_value(v["tokens"].clone()).unwrap();
        assert_eq!(v["count"], ids.len());
        assert!(v["max_model_len"].is_null());
        assert_ne!(ids.first(), Some(&0));
        let (_, _, body2) = http_req(srv.addr, "POST", "/tokenize", &auth, Some(r#"{"prompt":"Hello","add_special_tokens":true}"#)).await;
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v2["tokens"][0], 0);
        assert_eq!(v2["count"], ids.len() + 1);
        // tokenize messages path uses prepare + encode_prompt
        let (st, _, body3) = http_req(srv.addr, "POST", "/tokenize", &auth, Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#)).await;
        assert_eq!(st, 200);
        let v3: Value = serde_json::from_str(&body3).unwrap();
        assert_eq!(v3["count"], v3["tokens"].as_array().unwrap().len());
        assert_eq!(v3["tokens"][0], 0);
        let (st, _, _) = http_req(srv.addr, "POST", "/tokenize", &[], Some(r#"{"prompt":"hi"}"#)).await;
        assert_eq!(st, 401);

        // detokenize round trip and validation
        let req = json!({"tokens": ids}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/detokenize", &auth, Some(&req)).await;
        assert_eq!(st, 200);
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["prompt"], "Hello");
        for bad in [r#"{"tokens":["x"]}"#, r#"{"tokens":[-1]}"#, r#"{}"#] {
            let (st, _, _) = http_req(srv.addr, "POST", "/detokenize", &auth, Some(bad)).await;
            assert_eq!(st, 400, "{bad}");
        }

        // metrics: tensorfold series unchanged plus vllm aliases
        let (st, h, body) = http_req(srv.addr, "GET", "/metrics", &[], None).await;
        assert_eq!(st, 200);
        assert!(h["content-type"].starts_with("text/plain"));
        for want in [
            "tensorfold:requests_running", "tensorfold:requests_waiting", "tensorfold:prompt_tokens_total",
            "vllm:num_requests_running 0", "vllm:num_requests_waiting 0",
            "vllm:prompt_tokens_total ", "vllm:generation_tokens_total ",
            "vllm:prefix_cache_hits_total ", "vllm:prefix_cache_queries_total ",
        ] {
            assert!(body.contains(want), "{want} missing from /metrics:\n{body}");
        }
    }

    #[tokio::test]
    async fn mock_engine_chat_logprobs_and_completions() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "mock engine did not connect");
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        // health aliases with connected engine
        let (st, _, body) = http_req(srv.addr, "GET", "/ping", &[], None).await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/health", &[], None).await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));

        // chat non-streaming with logprobs + top_logprobs
        let req = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 32, "logprobs": true, "top_logprobs": 2}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        let lps = v["choices"][0]["logprobs"]["content"].as_array().expect("logprobs.content array");
        assert!(!lps.is_empty());
        assert!(lps[0].get("token").is_some() && lps[0].get("logprob").is_some() && lps[0].get("bytes").is_some() && lps[0].get("top_logprobs").is_some());
        assert_eq!(lps[0]["logprob"], json!(0.0));
        assert!(v["choices"][0]["message"]["content"].as_str().unwrap().contains("Mock reply"));
        // without logprobs the field stays null
        let req2 = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 32}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &json_hdr, Some(&req2)).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["choices"][0]["logprobs"].is_null());

        // chat streaming with logprobs
        let req = json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 32, "logprobs": true, "top_logprobs": 2, "stream": true, "stream_options": {"include_usage": true}}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"));
        let mut saw_lp_chunk = false;
        let mut saw_finish = false;
        let mut saw_usage = false;
        for d in &data {
            if d == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}"));
            for ch in v["choices"].as_array().unwrap() {
                if let Some(lp) = ch.get("logprobs").filter(|v| !v.is_null()) {
                    assert!(lp["content"].as_array().is_some_and(|a| !a.is_empty()));
                    saw_lp_chunk = true;
                }
                if let Some(f) = ch.get("finish_reason").filter(|v| !v.is_null()) {
                    assert_eq!(f, "stop");
                    saw_finish = true;
                }
                if ch.get("delta").is_some_and(|d| d.get("role").is_some()) {
                    assert!(ch["logprobs"].is_null());
                }
            }
            if v.get("usage").is_some_and(|u| !u.is_null()) {
                assert_eq!(v["choices"], json!([]));
                saw_usage = true;
            }
        }
        assert!(saw_lp_chunk && saw_finish && saw_usage, "lp {saw_lp_chunk} finish {saw_finish} usage {saw_usage}: {body}");

        // completions non-streaming with legacy logprobs
        let req = json!({"prompt": "Hello", "max_tokens": 32, "logprobs": 2}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "text_completion");
        assert!(v["id"].as_str().unwrap().starts_with("cmpl-"));
        assert_eq!(v["choices"][0]["index"], 0);
        assert!(v["choices"][0]["text"].as_str().unwrap().contains("Mock reply"));
        let lp = &v["choices"][0]["logprobs"];
        assert_eq!(lp["tokens"].as_array().unwrap().len(), lp["token_logprobs"].as_array().unwrap().len());
        assert_eq!(lp["tokens"].as_array().unwrap().len(), lp["top_logprobs"].as_array().unwrap().len());
        assert_eq!(lp["tokens"].as_array().unwrap().len(), lp["text_offset"].as_array().unwrap().len());
        assert!(!lp["tokens"].as_array().unwrap().is_empty());
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        let u = &v["usage"];
        assert!(u["prompt_tokens"].as_u64().unwrap() > 0 && u["completion_tokens"].as_u64().unwrap() > 0);
        assert_eq!(u["total_tokens"].as_u64().unwrap(), u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap());
        assert!(u["prompt_tokens_details"]["cached_tokens"].is_u64());
        // logprobs omitted -> null
        let req = json!({"prompt": "Hello", "max_tokens": 32}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["choices"][0]["logprobs"].is_null());
        // echo + suffix
        let req = json!({"prompt": "Hello", "max_tokens": 32, "echo": true, "suffix": "END"}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200);
        let text = serde_json::from_str::<Value>(&body).unwrap()["choices"][0]["text"].as_str().unwrap().to_string();
        assert!(text.starts_with("Hello") && text.ends_with("END") && text.contains("Mock reply"), "{text}");
        // token-id prompt and batched rejection
        let req = json!({"prompt": [0, 65], "max_tokens": 32}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let req = json!({"prompt": ["a", "b"], "max_tokens": 32}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 400);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["message"], "batched prompt arrays (len > 1) are not supported; send one prompt per request");
        // n != 1 rejected
        let req = json!({"prompt": "Hello", "n": 2}).to_string();
        let (st, _, _) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 400);

        // completions streaming with logprobs + usage
        let req = json!({"prompt": "Hello", "max_tokens": 32, "stream": true, "logprobs": 2, "stream_options": {"include_usage": true}}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"));
        let mut saw_text = false;
        let mut saw_lp = false;
        let mut saw_finish = false;
        let mut saw_usage = false;
        for d in &data {
            if d == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}"));
            assert_eq!(v["object"], "text_completion");
            for ch in v["choices"].as_array().unwrap() {
                if ch["text"].as_str().is_some_and(|s| !s.is_empty()) {
                    saw_text = true;
                }
                if ch.get("logprobs").is_some_and(|l| !l.is_null()) {
                    assert!(ch["logprobs"]["tokens"].as_array().is_some_and(|a| !a.is_empty()));
                    saw_lp = true;
                }
                if let Some(f) = ch.get("finish_reason").filter(|v| !v.is_null()) {
                    assert_eq!(f, "stop");
                    saw_finish = true;
                }
            }
            if v.get("usage").is_some_and(|u| !u.is_null()) {
                assert_eq!(v["choices"], json!([]));
                assert!(v["usage"]["total_tokens"].as_u64().unwrap() > 0);
                saw_usage = true;
            }
        }
        assert!(saw_text && saw_lp && saw_finish && saw_usage, "text {saw_text} lp {saw_lp} finish {saw_finish} usage {saw_usage}: {body}");

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    /// A minimal rank-0 stand-in that records every SUBMIT it receives (including its flags and
    /// session ids) and answers DONE at once, so tests can inspect exactly what the front-end sent.
    async fn spawn_capture_engine(tok: Arc<Tokenizer>) -> (std::path::PathBuf, Arc<Mutex<Vec<Submit>>>, tokio::task::JoinHandle<()>) {
        use crate::protocol::{read_frame, Done, DoneReason, Frame, HelloEngine, VERSION};
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dsfront-capture-{}-{}-{seq}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let seen: Arc<Mutex<Vec<Submit>>> = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else { break };
                let seen = seen2.clone();
                let tok = tok.clone();
                tokio::spawn(async move {
                    let (mut rd, mut wr) = stream.into_split();
                    let hello = HelloEngine {
                        version: VERSION,
                        max_context: 8192,
                        vocab_size: tok.vocab_size() as u32,
                        eos_id: 1,
                        max_sessions: 64,
                        name: "capture".into(),
                    };
                    if wr.write_all(&Frame::HelloEngine(hello).encode()).await.is_err() {
                        return;
                    }
                    loop {
                        let (ty, p) = match read_frame(&mut rd).await {
                            Ok(Some(f)) => f,
                            _ => break,
                        };
                        let frame = match Frame::decode(ty, &p, |_| 0) {
                            Ok(f) => f,
                            Err(_) => break,
                        };
                        if let Frame::Submit(s) = frame {
                            let (req_id, prompt_len) = (s.req_id, s.prompt.len());
                            seen.lock().unwrap().push(s);
                            let done = Done {
                                req_id,
                                reason: DoneReason::Stop,
                                prompt_tokens: prompt_len as u32,
                                cached_tokens: 0,
                                completion_tokens: 0,
                                queue_us: 0,
                                prefill_us: 0,
                                decode_us: 0,
                                prefilled_tokens: 0,
                                error: String::new(),
                            };
                            if wr.write_all(&Frame::Done(done).encode()).await.is_err() {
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
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        (path, seen, handle)
    }

    #[tokio::test]
    async fn models_advertise_optional_glp_model() {
        let tok = synthetic_tokenizer();
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("dsfront-models-{}-{}-{}.sock", std::process::id(), now_secs(), SEQ.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_file(&path);
        let base_engine = crate::engine::EngineClient::start(path.clone());
        let app = App::new(cfg(), tok.clone(), base_engine);
        let srv = serve_app(app).await;

        // Without glp_model_name only the base model is listed and known.
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0]["id"], "m");
        let (st, _, _) = http_req(srv.addr, "GET", "/v1/models/m-glp", &[], None).await;
        assert_eq!(st, 404);

        // With glp_model_name both models are listed and resolvable.
        let mut c = cfg();
        c.glp_model_name = Some("m-glp".into());
        let app = App::new(c.clone(), tok.clone(), crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        let data = v["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        let ids: Vec<&str> = data.iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["m", "m-glp"]);
        assert_eq!(data[0]["root"], "m");
        assert_eq!(data[1]["root"], "m");
        assert_eq!(data[1]["object"], "model");
        assert!(data[1]["created"].as_u64().unwrap() > 0);
        assert_eq!(data[1]["owned_by"], "dsgb10");

        for (id, want_st) in [("m", 200), ("m-glp", 200), ("bad", 404)] {
            let (st, _, body) = http_req(srv.addr, "GET", &format!("/v1/models/{id}"), &[], None).await;
            assert_eq!(st, want_st, "{id}: {body}");
            if want_st == 200 {
                let v: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(v["id"], id);
                assert_eq!(v["root"], "m");
            }
        }

        // resolve_model_glp only matches the configured GLP name; stale GLP aliases are 404.
        assert!(resolve_model_glp(&cfg(), Some("m-glp")).is_err());
        assert!(resolve_model_glp(&cfg(), Some("m-weightless")).is_err());
        assert_eq!(resolve_model_glp(&cfg(), Some("m")).unwrap(), ("m".into(), false));
        assert_eq!(resolve_model_glp(&c, Some("m-glp")).unwrap(), ("m-glp".into(), true));
        assert_eq!(resolve_model_glp(&c, Some("m")).unwrap(), ("m".into(), false));
        assert_eq!(resolve_model_glp(&c, Some("m-glp-extra")).unwrap(), ("m".into(), false));
        assert_eq!(resolve_model_glp(&c, Some("gpt-5")).unwrap(), ("m".into(), false));
        assert_eq!(resolve_model_glp(&c, None).unwrap(), ("m".into(), false));
        // a configured GLP name that is not <model>-glp still rejects the stale alias
        let mut c2 = cfg();
        c2.glp_model_name = Some("m-steered".into());
        assert!(resolve_model_glp(&c2, Some("m-glp")).is_err());
        assert_eq!(resolve_model_glp(&c2, Some("m-steered")).unwrap(), ("m-steered".into(), true));
    }

    #[tokio::test]
    async fn glp_model_sets_flag_and_echoes_model_on_all_endpoints() {
        let tok = synthetic_tokenizer();
        for configured_glp in [Some("m-glp"), None] {
            let (sock, seen, mock_handle) = spawn_capture_engine(tok.clone()).await;
            let engine = crate::engine::EngineClient::start(sock.clone());
            assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "capture engine did not connect");
            let mut c = cfg();
            c.glp_model_name = configured_glp.map(str::to_string);
            let app = App::new(c, tok.clone(), engine);
            let srv = serve_app(app).await;
            let json_hdr = [("Content-Type", "application/json")];
            let models: &[&str] = if configured_glp.is_some() { &["m-glp", "m"] } else { &["m"] };
            for model in models {
                let want_glp = *model == "m-glp";
                let bodies: Vec<(&str, Value)> = vec![
                    ("chat", json!({"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8})),
                    ("completions", json!({"model": model, "prompt": "hello", "max_tokens": 8})),
                    ("messages", json!({"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": "hello"}]})),
                    ("responses", json!({"model": model, "input": "hello", "max_output_tokens": 8})),
                ];
                for (name, body) in bodies {
                    let path = match name {
                        "chat" => "/v1/chat/completions",
                        "completions" => "/v1/completions",
                        "messages" => "/v1/messages",
                        _ => "/v1/responses",
                    };
                    let before = seen.lock().unwrap().len();
                    let (st, _, resp) = http_req(srv.addr, "POST", path, &json_hdr, Some(&body.to_string())).await;
                    assert_eq!(st, 200, "{name} {model}: {resp}");
                    let st: Value = serde_json::from_str(&resp).unwrap_or_else(|e| panic!("{name} {model}: bad json {resp}: {e}"));
                    assert_eq!(st["model"], *model, "{name} {model} echoes the requested model name");
                    let subs = seen.lock().unwrap();
                    let sub = subs.get(before).unwrap_or_else(|| panic!("{name} {model}: no SUBMIT captured"));
                    assert_eq!(sub.flags & FLAG_GLP != 0, want_glp, "{name} {model}: flags {}", sub.flags);
                }
            }
            mock_handle.abort();
            let _ = std::fs::remove_file(&sock);
        }
    }

    #[tokio::test]
    async fn server_isolates_base_and_glp_prefix_cache() {
        let tok = synthetic_tokenizer();
        let (sock, seen, mock_handle) = spawn_capture_engine(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "capture engine did not connect");
        let mut c = cfg();
        c.glp_model_name = Some("m-glp".into());
        let app = App::new(c, tok.clone(), engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];
        let messages = json!([
            {"role": "system", "content": "You are a careful assistant who answers briefly and well, and keeps every prefix cache isolated across model variants."},
            {"role": "user", "content": "hello"}
        ]);
        let call = |model: &str| json!({"model": model, "messages": messages.clone(), "max_tokens": 8}).to_string();

        let post = |model: &str| {
            let body = call(model);
            let addr = srv.addr;
            async move {
                let (st, _, resp) = http_req(addr, "POST", "/v1/chat/completions", &json_hdr, Some(&body)).await;
                assert_eq!(st, 200, "{resp}");
            }
        };

        // 1. base request -> S1
        post("m").await;
        let s1 = seen.lock().unwrap()[0].clone();
        assert_eq!(s1.base_session_id, 0);
        assert_eq!(s1.prefix_hint, 0);
        assert_eq!(s1.flags & FLAG_GLP, 0);

        // 2. same prompt with GLP -> brand-new S2, not a fork and with no reused prefix
        post("m-glp").await;
        let s2 = seen.lock().unwrap()[1].clone();
        assert_ne!(s2.session_id, s1.session_id, "GLP must not reuse the base KV session");
        assert_eq!(s2.base_session_id, 0, "GLP must not fork the base KV session");
        assert_eq!(s2.prefix_hint, 0, "GLP reuses 0 ids from the base session");
        assert_ne!(s2.flags & FLAG_GLP, 0);

        // 3. follow-up with GLP reuses S2
        post("m-glp").await;
        let s3 = seen.lock().unwrap()[2].clone();
        assert_eq!(s3.session_id, s2.session_id);
        assert_eq!(s3.base_session_id, 0);
        assert!(s3.prefix_hint > 0, "GLP follow-up reuses its own session");
        assert_ne!(s3.flags & FLAG_GLP, 0);

        // 4. follow-up with the base model reuses S1
        post("m").await;
        let s4 = seen.lock().unwrap()[3].clone();
        assert_eq!(s4.session_id, s1.session_id);
        assert_eq!(s4.base_session_id, 0);
        assert!(s4.prefix_hint > 0, "base follow-up reuses its own session");
        assert_eq!(s4.flags & FLAG_GLP, 0);

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[derive(Clone)]
    struct ScriptReply {
        tokens: Vec<u32>,
        batches: Vec<Vec<u32>>,
        reason: DoneReason,
        prefilled_tokens: u32,
        wait_cancel: bool,
        delay: Duration,
        batch_delay: Duration,
    }

    impl ScriptReply {
        fn tokens(ids: Vec<u32>, reason: DoneReason) -> Self {
            ScriptReply { tokens: ids, batches: Vec::new(), reason, prefilled_tokens: 0, wait_cancel: false, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
        fn delayed_tokens(ids: Vec<u32>, reason: DoneReason, delay: Duration) -> Self {
            ScriptReply { delay, ..ScriptReply::tokens(ids, reason) }
        }
        fn batches(batches: Vec<Vec<u32>>, reason: DoneReason) -> Self {
            ScriptReply { tokens: Vec::new(), batches, reason, prefilled_tokens: 0, wait_cancel: false, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
        fn delayed_batches(batches: Vec<Vec<u32>>, reason: DoneReason, batch_delay: Duration) -> Self {
            ScriptReply { batch_delay, ..ScriptReply::batches(batches, reason) }
        }
        fn wait() -> Self {
            ScriptReply { tokens: Vec::new(), batches: Vec::new(), reason: DoneReason::Cancelled, prefilled_tokens: 0, wait_cancel: true, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
        fn cancel_with_prefilled(prefilled_tokens: u32) -> Self {
            ScriptReply { tokens: Vec::new(), batches: Vec::new(), reason: DoneReason::Cancelled, prefilled_tokens, wait_cancel: true, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
        fn cancel_with_late_tokens(ids: Vec<u32>, prefilled_tokens: u32) -> Self {
            ScriptReply { tokens: ids, batches: Vec::new(), reason: DoneReason::Cancelled, prefilled_tokens, wait_cancel: true, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
        fn done_cancelled_with_prefilled(prefilled_tokens: u32) -> Self {
            ScriptReply { tokens: Vec::new(), batches: Vec::new(), reason: DoneReason::Cancelled, prefilled_tokens, wait_cancel: false, delay: Duration::ZERO, batch_delay: Duration::ZERO }
        }
    }

    #[derive(Default)]
    struct EngineLog {
        submits: Vec<Submit>,
        cancels: Vec<u64>,
        releases: Vec<u64>,
    }

    async fn spawn_script_engine(
        tok: Arc<Tokenizer>,
        max_context: u32,
        replies: Arc<Mutex<std::collections::VecDeque<ScriptReply>>>,
    ) -> (std::path::PathBuf, Arc<Mutex<EngineLog>>, tokio::task::JoinHandle<()>) {
        use crate::protocol::{read_frame, Done, Frame, HelloEngine, Tokens, VERSION};
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dsfront-script-{}-{}-{seq}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let log: Arc<Mutex<EngineLog>> = Arc::new(Mutex::new(EngineLog::default()));
        let log2 = log.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else { break };
                let (tok, replies, log) = (tok.clone(), replies.clone(), log2.clone());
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
                    let mut waiting: Option<(crate::protocol::Submit, ScriptReply)> = None;
                    loop {
                        let (ty, p) = match read_frame(&mut stream).await {
                            Ok(Some(f)) => f,
                            _ => break,
                        };
                        let frame = match Frame::decode(ty, &p, |_| 0) {
                            Ok(f) => f,
                            Err(_) => break,
                        };
                        match frame {
                            Frame::Submit(s) => {
                                log.lock().unwrap().submits.push(s.clone());
                                let reply = replies.lock().unwrap().pop_front().unwrap_or(ScriptReply::tokens(Vec::new(), DoneReason::Stop));
                                if reply.wait_cancel {
                                    waiting = Some((s, reply));
                                    continue;
                                }
                                if !reply.delay.is_zero() {
                                    tokio::time::sleep(reply.delay).await;
                                }
                                let mut ok = true;
                                let mut sent_n = 0u32;
                                if !reply.batches.is_empty() {
                                    for (i, batch) in reply.batches.iter().enumerate() {
                                        if i > 0 && !reply.batch_delay.is_zero() {
                                            tokio::time::sleep(reply.batch_delay).await;
                                        }
                                        sent_n += batch.len() as u32;
                                        let lps = vec![-0.25f32; batch.len()];
                                        let t = Tokens { req_id: s.req_id, ids: batch.clone(), logprobs: Some(lps), top: None };
                                        if stream.write_all(&Frame::Tokens(t).encode()).await.is_err() {
                                            ok = false;
                                            break;
                                        }
                                    }
                                } else {
                                    for id in &reply.tokens {
                                        sent_n += 1;
                                        let t = Tokens { req_id: s.req_id, ids: vec![*id], logprobs: Some(vec![-0.25]), top: None };
                                        if stream.write_all(&Frame::Tokens(t).encode()).await.is_err() {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if !ok {
                                    break;
                                }
                                let done = Done {
                                    req_id: s.req_id,
                                    reason: reply.reason,
                                    prompt_tokens: s.prompt.len() as u32,
                                    cached_tokens: 0,
                                    completion_tokens: sent_n,
                                    queue_us: 0,
                                    prefill_us: 0,
                                    decode_us: 0,
                                    prefilled_tokens: reply.prefilled_tokens,
                                    error: String::new(),
                                };
                                if stream.write_all(&Frame::Done(done).encode()).await.is_err() {
                                    break;
                                }
                            }
                            Frame::Cancel { req_id } => {
                                log.lock().unwrap().cancels.push(req_id);
                                if let Some((s, reply)) = waiting.take() {
                                    if s.req_id == req_id {
                                        let mut ok = true;
                                        for id in &reply.tokens {
                                            let t = Tokens { req_id: s.req_id, ids: vec![*id], logprobs: Some(vec![-0.25]), top: None };
                                            if stream.write_all(&Frame::Tokens(t).encode()).await.is_err() {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if !ok {
                                            break;
                                        }
                                        let done = Done {
                                            req_id: s.req_id,
                                            reason: reply.reason,
                                            prompt_tokens: s.prompt.len() as u32,
                                            cached_tokens: 0,
                                            completion_tokens: reply.tokens.len() as u32,
                                            queue_us: 0,
                                            prefill_us: 0,
                                            decode_us: 0,
                                            prefilled_tokens: reply.prefilled_tokens,
                                            error: String::new(),
                                        };
                                        if stream.write_all(&Frame::Done(done).encode()).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            Frame::Release { session_id } => log.lock().unwrap().releases.push(session_id),
                            _ => {}
                        }
                    }
                });
            }
        });
        for _ in 0..200 {
            if path.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        (path, log, handle)
    }

    #[tokio::test]
    async fn pre_sse_start_returns_real_http_errors() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 64, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let json_hdr = [("Content-Type", "application/json")];

        let body = json!({"messages": [{"role": "user", "content": "x".repeat(200)}], "max_tokens": 8, "stream": true}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        assert!(h.get("content-type").is_some_and(|v| v.contains("application/json")), "{h:?}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["code"], "context_length_exceeded");

        let body = json!({"prompt": "y".repeat(200), "max_tokens": 8, "stream": true}).to_string();
        let (st, h, resp) = http_req(srv.addr, "POST", "/v1/completions", &json_hdr, Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        assert!(h.get("content-type").is_some_and(|v| v.contains("application/json")), "{h:?}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["code"], "context_length_exceeded");

        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn api_error_codes_and_json_rejections() {
        for (st, kind, msg, want) in [
            (StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key", Some("invalid_api_key")),
            (StatusCode::NOT_FOUND, "invalid_request_error", "model 'x' not found", Some("model_not_found")),
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "busy", Some("rate_limit_exceeded")),
            (StatusCode::SERVICE_UNAVAILABLE, "server_error", "down", Some("service_unavailable")),
            (StatusCode::INTERNAL_SERVER_ERROR, "server_error", "boom", Some("server_error")),
            (StatusCode::BAD_REQUEST, "invalid_request_error", "tool get_context failed: get_context", None),
            (StatusCode::BAD_REQUEST, "invalid_request_error", "bad thing", None),
        ] {
            let v = ApiError(st, kind.into(), msg.into()).json();
            let code = &v["error"]["code"];
            assert!(!code.is_number(), "{st}: code must never be an integer");
            match want {
                Some(w) => assert_eq!(code, &json!(w), "{st}"),
                None => assert!(code.is_null(), "{st}: {v}"),
            }
        }
        let v = ApiError::context_length_exceeded("the context window is full".into()).json();
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["type"], "invalid_request_error");

        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.api_key = Some("k".into());
        c.max_body_bytes = 256;
        let path = std::env::temp_dir().join(format!("dsfront-jsonerr-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(c, tok, crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models", &[], None).await;
        assert_eq!(st, 401);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_api_key");

        let (st, _, body) = http_req(srv.addr, "GET", "/nope", &[], None).await;
        assert_eq!(st, 404);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "not_found");
        assert!(!v["error"]["message"].as_str().unwrap().is_empty());

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/chat/completions", &[], None).await;
        assert_eq!(st, 405);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "method_not_allowed");

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/messages/nope", &[], None).await;
        assert_eq!(st, 404);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "not_found_error");

        let big = json!({"messages": [{"role": "user", "content": "a".repeat(400)}]}).to_string();
        let hdr = [("Content-Type", "application/json")];
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&big)).await;
        assert_eq!(st, 413, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "request_too_large");

        let (st, _, body) = http_req(srv.addr, "POST", "/v1/messages", &hdr, Some(&big)).await;
        assert_eq!(st, 413, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["type"], "error");
        assert_eq!(v["error"]["type"], "request_too_large");
    }

    #[tokio::test]
    async fn cors_echoes_request_headers_and_sets_max_age() {
        let tok = synthetic_tokenizer();
        let path = std::env::temp_dir().join(format!("dsfront-cors-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(cfg(), tok, crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;
        let requested = "x-stainless-os, x-stainless-lang, x-stainless-runtime-version, authorization";
        let (st, h, _) = http_req(
            srv.addr,
            "OPTIONS",
            "/v1/chat/completions",
            &[("Origin", "http://x"), ("Access-Control-Request-Method", "POST"), ("Access-Control-Request-Headers", requested)],
            None,
        )
        .await;
        assert_eq!(st, 204);
        assert_eq!(h["access-control-allow-headers"], requested);
        assert_eq!(h["access-control-max-age"], "86400");
        let (st, h, _) = http_req(srv.addr, "OPTIONS", "/v1/messages", &[("Origin", "http://x")], None).await;
        assert_eq!(st, 204);
        assert!(h["access-control-allow-headers"].contains("x-stainless-timeout"));
        assert!(h["access-control-allow-headers"].contains("anthropic-dangerous-direct-browser-access"));
        assert!(h["access-control-allow-headers"].contains("OpenAI-Beta"));
        assert_eq!(h["access-control-max-age"], "86400");
        let (st, h, _) = http_req(srv.addr, "GET", "/health", &[("Access-Control-Request-Headers", "x-stainless-arch")], None).await;
        assert_eq!(st, 503);
        assert_eq!(h["access-control-allow-headers"], "x-stainless-arch");
        assert_eq!(h["access-control-max-age"], "86400");
    }

    #[tokio::test]
    async fn models_wildcard_and_x_api_key() {
        let tok = synthetic_tokenizer();
        let mut c = cfg();
        c.model_name = "org/model-v1".into();
        c.glp_model_name = Some("org/model-glp".into());
        c.api_key = Some("secret".into());
        let path = std::env::temp_dir().join(format!("dsfront-models-wild-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let app = App::new(c, tok, crate::engine::EngineClient::start(path));
        let srv = serve_app(app).await;

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models", &[("x-api-key", "secret")], None).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["data"].as_array().unwrap().len(), 2);
        assert!(v["data"][0]["created"].as_u64().unwrap() > 0);

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models/org/model-v1", &[("x-api-key", "secret")], None).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["id"], "org/model-v1");
        assert!(v["created"].as_u64().unwrap() > 0);

        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models/org/model-glp", &[("Authorization", "bEaReR secret")], None).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["id"], "org/model-glp");
        assert_eq!(v["root"], "org/model-v1");

        let (st, _, _) = http_req(srv.addr, "GET", "/v1/models/org/model-v1", &[("x-api-key", "wrong")], None).await;
        assert_eq!(st, 401);
        let (st, _, body) = http_req(srv.addr, "GET", "/v1/models/org/nope", &[("x-api-key", "secret")], None).await;
        assert_eq!(st, 404);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "model_not_found");
    }

    #[tokio::test]
    async fn prefix_continuation_in_thinking_mode_streams_into_content() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let req = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Answer", "prefix": true}
            ],
            "chat_template_kwargs": {"thinking": true},
            "stream": true,
            "max_tokens": 64
        })
        .to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut finish = None;
        for d in &data {
            if d == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(delta) = ch.get("delta") {
                    if let Some(s) = delta.get("content").and_then(Value::as_str) {
                        content.push_str(s);
                    }
                    if let Some(s) = delta.get("reasoning_content").and_then(Value::as_str) {
                        reasoning.push_str(s);
                    }
                }
                if let Some(f) = ch.get("finish_reason").and_then(Value::as_str) {
                    finish = Some(f.to_string());
                }
            }
        }
        assert!(content.contains("Mock reply"), "continuation goes to content: {content:?}");
        assert!(reasoning.is_empty(), "no reasoning_content deltas: {reasoning:?}");
        assert_eq!(finish.as_deref(), Some("stop"));
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn null_thinking_switches_do_not_disable_thinking() {
        let c = cfg_thinking();
        for extra in [
            json!({"chat_template_kwargs": {"thinking": null}}),
            json!({"chat_template_kwargs": {"enable_thinking": null}}),
            json!({"reasoning": {"enabled": null}}),
            json!({"extra_body": {"chat_template_kwargs": {"thinking": null}}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            assert_eq!(prepare(&c, &r).unwrap().mode, ThinkingMode::Thinking, "{extra}");
        }
        let mut r = request();
        r["reasoning_effort"] = json!("high");
        r["chat_template_kwargs"] = json!({"thinking": null});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Thinking);
        // an explicit false still disables it
        let mut r = request();
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&c, &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[tokio::test]
    async fn finish_reason_length_wins_when_truncated_after_tool_call() {
        let tok = synthetic_tokenizer();
        let call_text = format!("Calling the tool.{}", crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": 1}))]));
        let ids = tok.encode(&call_text);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Length)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let req = json!({
            "messages": [{"role": "user", "content": "call f"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "max_tokens": 1000
        })
        .to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(!v["choices"][0]["message"]["tool_calls"].is_null(), "{body}");
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn incremental_tool_call_streaming_emits_name_then_arguments() {
        let tok = synthetic_tokenizer();
        let call_text = format!("Calling the tool.{}", crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": 1}))]));
        let ids = tok.encode(&call_text);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let req = json!({
            "messages": [{"role": "user", "content": "call f"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "stream": true,
            "max_tokens": 1000
        })
        .to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        let mut id = None;
        let mut name = None;
        let mut args = String::new();
        let mut arg_chunks = 0usize;
        let mut finish = None;
        for d in &data {
            if d == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(tcs) = ch["delta"].get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(tid) = tc.get("id").and_then(Value::as_str) {
                            assert!(tid.starts_with("call_"));
                            id = Some(tid.to_string());
                            assert_eq!(tc["type"], "function");
                        }
                        if let Some(f) = tc.get("function") {
                            if let Some(n) = f.get("name").and_then(Value::as_str) {
                                name = Some(n.to_string());
                                assert_eq!(f["arguments"], "");
                            }
                            if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                                if !a.is_empty() {
                                    args.push_str(a);
                                    arg_chunks += 1;
                                }
                            }
                        }
                    }
                }
                if let Some(f) = ch.get("finish_reason").and_then(Value::as_str) {
                    finish = Some(f.to_string());
                }
            }
        }
        assert!(id.is_some());
        assert_eq!(name.as_deref(), Some("f"));
        assert!(arg_chunks > 1, "arguments stream incrementally: {arg_chunks}");
        let parsed: Value = serde_json::from_str(&args).unwrap_or_else(|e| panic!("bad streamed args {args:?}: {e}"));
        assert_eq!(parsed, json!({"x": 1}));
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn drop_mid_prefill_cancels_plan_and_keeps_in_place_session() {
        // A brand-new placeholder is removed and released on the engine.
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let mut p = prepare(&app.cfg, &request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        assert_eq!(app.sessions.lock().unwrap().len(), 1);
        drop(gen);
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "new placeholder is removed");
        tokio::time::sleep(Duration::from_millis(80)).await;
        let l = log.lock().unwrap();
        assert!(l.cancels.len() >= 1);
        assert!(l.releases.contains(&sid), "the placeholder's engine session is released: {:?}", l.releases);
        drop(l);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);

        // An existing in-place session survives a drop after plan (before any token).
        let tok = synthetic_tokenizer();
        let one_token = vec![tok.encode("a")[0]];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(one_token, DoneReason::Stop),
            ScriptReply::wait(),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);

        let mut p1 = prepare(&app.cfg, &request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let sid1 = gen1.session_id;
        let mut out = Vec::new();
        loop {
            match gen1.next(&mut out).await {
                None => out.clear(),
                Some(Ok(_)) => break,
                Some(Err(e)) => panic!("{e}"),
            }
        }
        drop(gen1);
        assert_eq!(app.sessions.lock().unwrap().len(), 1);

        // min_keep == 0: direct cancel_plan path keeps the existing in-place session.
        // The default min_keep > 0 path (reaper + abandon/release on Cancelled(0)) is covered by
        // existing_session_cancelled_with_zero_prefilled_is_abandoned_and_released.
        app.set_cancel_keep_min_tok(0);
        let mut p2 = prepare(&app.cfg, &request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        assert_eq!(gen2.session_id, sid1, "reused in place");
        assert!(gen2.prefix_hint > 0);
        drop(gen2);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(app.sessions.lock().unwrap().len(), 1, "existing in-place session is kept");
        assert!(log.lock().unwrap().releases.is_empty(), "in-place session is not released");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    async fn wait_session_idle(app: &Arc<App>, sid: u64) {
        for _ in 0..200 {
            if app.sessions.lock().unwrap().test_session(sid).is_some_and(|(_, _, _, busy)| !busy) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("session {sid} did not settle");
    }

    fn large_request() -> Value {
        json!({"messages": [{"role": "user", "content": "x".repeat(64)}]})
    }

    #[tokio::test]
    async fn drop_mid_prefill_large_prompt_preserves_prefix_and_reuses_in_place() {
        let tok = synthetic_tokenizer();
        let prefilled = 40u32;
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::cancel_with_prefilled(prefilled),
            ScriptReply::tokens(vec![tok.encode("a")[0]], DoneReason::Stop),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(16);

        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        let prompt_len = gen.prompt_ids.len();
        assert!(prompt_len > prefilled as usize + 16);
        drop(gen);
        wait_session_idle(&app, sid).await;
        {
            let (text, ids, prompt_len, busy) = app.sessions.lock().unwrap().test_session(sid).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), prefilled as usize, "kept the prefilled prefix");
            assert_eq!(text.len(), prompt_len);
        }
        assert!(log.lock().unwrap().releases.is_empty(), "no Release for a kept prefix");

        // Retry reuses the same session in place with a non-zero prefix hint.
        let mut p2 = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        assert_eq!(gen2.session_id, sid, "retry reuses the partial session in place");
        assert!(gen2.prefix_hint > 0);
        assert!(gen2.prefix_hint <= prefilled as usize);
        let sid2 = gen2.session_id;
        drop(gen2);
        wait_session_idle(&app, sid2).await;
        assert!(log.lock().unwrap().releases.is_empty(), "still no Release");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn drop_mid_prefill_large_prompt_zero_prefilled_releases_placeholder() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::cancel_with_prefilled(0),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(16);

        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        drop(gen);
        for _ in 0..200 {
            if app.sessions.lock().unwrap().len() == 0
                && log.lock().unwrap().releases.contains(&sid)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "placeholder removed");
        assert!(log.lock().unwrap().releases.contains(&sid), "placeholder released on the engine");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn drop_mid_prefill_large_prompt_late_tokens_commits_full() {
        let tok = synthetic_tokenizer();
        let late = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::cancel_with_late_tokens(vec![late], 40),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(16);

        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        let prompt_len = gen.prompt_ids.len();
        let prompt_text = gen.prompt_text.to_string();
        drop(gen);
        wait_session_idle(&app, sid).await;
        {
            let (text, ids, _, busy) = app.sessions.lock().unwrap().test_session(sid).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), prompt_len + 1, "full prompt plus late token committed");
            assert_eq!(ids[prompt_len], late);
            assert_eq!(text, format!("{prompt_text}a"));
        }
        assert!(log.lock().unwrap().releases.is_empty(), "no Release for a full commit");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn completions_validation_logprobs_suffix_and_unicode() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];

        // out-of-range token ID
        let req = json!({"prompt": [0, 999999], "max_tokens": 8}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 400, "{body}");
        assert!(body.contains("out of range"), "{body}");

        // best_of != 1
        let req = json!({"prompt": "Hello", "best_of": 2}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 400, "{body}");
        assert!(body.contains("best_of"), "{body}");

        // add_special_tokens must be a boolean
        let req = json!({"prompt": "Hello", "add_special_tokens": "yes"}).to_string();
        let (st, _, _) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 400);

        // logprobs: 0 keeps chosen-token logprobs and empty top_logprobs objects
        let req = json!({"prompt": "Hello", "max_tokens": 16, "logprobs": 0}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let lp = &v["choices"][0]["logprobs"];
        assert!(!lp.is_null(), "{body}");
        let n = lp["tokens"].as_array().unwrap().len();
        assert!(n > 0);
        assert_eq!(lp["top_logprobs"].as_array().unwrap().len(), n);
        assert!(lp["top_logprobs"].as_array().unwrap().iter().all(|x| x.as_object().is_some_and(|o| o.is_empty())), "{body}");

        // streaming emits suffix before finish_reason
        let req = json!({"prompt": "Hi", "max_tokens": 16, "stream": true, "suffix": "END"}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"));
        let mut texts = Vec::new();
        let mut finish_seen = false;
        let mut suffix_before_finish = false;
        for d in &data {
            if d == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(t) = ch["text"].as_str() {
                    if !t.is_empty() {
                        texts.push(t.to_string());
                        if t == "END" && !finish_seen {
                            suffix_before_finish = true;
                        }
                    }
                }
                if ch.get("finish_reason").is_some_and(|f| !f.is_null()) {
                    assert_eq!(ch["finish_reason"], "stop");
                    assert!(!finish_seen);
                    finish_seen = true;
                }
            }
        }
        assert!(finish_seen && suffix_before_finish, "{texts:?} {body}");
        assert!(texts.concat().contains("Mock reply"), "{texts:?}");

        // echo offset starts at Unicode scalar count, not byte count
        let req = json!({"prompt": "你好", "max_tokens": 8, "echo": true, "logprobs": 1}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let offsets = v["choices"][0]["logprobs"]["text_offset"].as_array().unwrap();
        assert!(!offsets.is_empty());
        assert_eq!(offsets[0], json!(2), "echo of two chars starts at offset 2, not 6: {body}");

        // add_special_tokens defaults: true for text, false for raw token ids
        let req = json!({"prompt": "Hello", "max_tokens": 4}).to_string();
        let (_, _, body1) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        let v1: Value = serde_json::from_str(&body1).unwrap();
        let req = json!({"prompt": "Hello", "max_tokens": 4, "add_special_tokens": false}).to_string();
        let (_, _, body2) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v1["usage"]["prompt_tokens"].as_u64().unwrap(), v2["usage"]["prompt_tokens"].as_u64().unwrap() + 1);
        let req = json!({"prompt": [65], "max_tokens": 4}).to_string();
        let (_, _, body3) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        let v3: Value = serde_json::from_str(&body3).unwrap();
        assert_eq!(v3["usage"]["prompt_tokens"], 1);
        let req = json!({"prompt": [65], "max_tokens": 4, "add_special_tokens": true}).to_string();
        let (_, _, body4) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&req)).await;
        let v4: Value = serde_json::from_str(&body4).unwrap();
        assert_eq!(v4["usage"]["prompt_tokens"], 2);

        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn logprobs_omit_tokens_discarded_by_stop_matcher() {
        let tok = synthetic_tokenizer();
        let ids = tok.encode("hiSTOPthere");
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "STOP",
            "logprobs": true,
            "max_tokens": 100
        })
        .to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "hi", "{body}");
        let toks: Vec<&str> = v["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().map(|x| x["token"].as_str().unwrap()).collect();
        assert_eq!(toks, vec!["h", "i"], "stop-string tokens have no logprobs: {body}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    fn tokenizer_with_think_end() -> Arc<Tokenizer> {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 2));
        }
        let j = json!({
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 258, "content": "</think>", "special": true, "normalized": false}
            ],
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        Arc::new(Tokenizer::from_json(&j.to_string()).unwrap())
    }

    #[tokio::test]
    async fn reasoning_tokens_exclude_trailing_eos_when_think_end_not_emitted() {
        let tok = tokenizer_with_think_end();
        let mut ids = tok.encode("hey");
        ids.push(1); // EOS
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg_thinking(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "hey", "{body}");
        assert_eq!(v["usage"]["completion_tokens_details"]["reasoning_tokens"], 3, "EOS excluded: {body}");
        assert_eq!(v["usage"]["completion_tokens"], 4, "kept ids include the stopping EOS: {body}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn tool_namespace_choice_schema_and_image_role_validation() {
        // tool_choice finds a namespaced tool whether namespace is a string or {"name": ...},
        // and writes the qualified name in the directive under 1017+.
        let tool = |ns: Value| json!([
            {"type": "function", "namespace": ns, "function": {"name": "search", "parameters": {"type": "object"}}}
        ]);
        for ns in [json!("web"), json!({"name": "web", "description": "Web tools."})] {
            let mut r = json!({
                "messages": [{"role": "user", "content": "q"}],
                "tools": tool(ns),
                "tool_choice": {"type": "function", "function": {"name": "search"}}
            });
            let c = ServerConfig { encoding: Encoding::V41_1017, ..cfg() };
            let p = prepare(&c, &r).unwrap();
            assert!(p.prompt.contains("You MUST call the tool `web::search` in your response."), "{}", p.prompt);
            // under V41 a bare name picks the tool and the directive keeps what was asked
            let p = prepare(&cfg(), &r).unwrap();
            assert!(p.prompt.contains("You MUST call the tool `search` in your response."), "{}", p.prompt);
            r["tool_choice"] = json!({"type": "tool", "name": "web::search"});
            let p = prepare(&c, &r).unwrap();
            assert!(p.prompt.contains("You MUST call the tool `web::search` in your response."));
        }

        // json_schema includes name and description alongside schema
        let r = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "description": "Answer form",
                "schema": {"type": "object", "properties": {"a": {"type": "string"}}}
            }}
        });
        let p = prepare(&cfg(), &r).unwrap();
        assert!(p.prompt.contains("\"name\": \"answer\"") && p.prompt.contains("\"description\": \"Answer form\""), "{}", p.prompt);
        assert!(p.prompt.contains("\"schema\"") && p.prompt.contains("\"properties\""), "{}", p.prompt);

        // seed comes from extra_body too
        let r = json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"seed": 42}});
        assert_eq!(prepare(&cfg(), &r).unwrap().seed, Some(42));

        // images are refused on system and assistant messages
        let mut c = cfg();
        c.vision_addr = Some("127.0.0.1:18950".into());
        let img = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        for role in ["system", "assistant"] {
            let r = json!({"messages": [{"role": role, "content": [img.clone()]}]});
            let e = prepare(&c, &r).err().expect("image on non-user role must fail");
            assert!(e.contains(role) && e.contains("not supported"), "{e}");
        }
        let r = json!({"messages": [{"role": "user", "content": [img]}]});
        assert_eq!(prepare(&c, &r).unwrap().images.len(), 1);
    }

    #[tokio::test]
    async fn plan_guard_cancels_placeholder_and_releases_in_place_session() {
        let tok = synthetic_tokenizer();
        let path = std::env::temp_dir().join(format!("dsfront-plan-guard-{}-{}.sock", std::process::id(), now_secs()));
        let engine = crate::engine::EngineClient::start(path.clone());
        let app = App::new(cfg(), tok.clone(), engine);

        // A brand-new placeholder is removed when the guard is dropped before Gen takes it over.
        let (plan, _released) = app.sessions.lock().unwrap().plan_ids(vec![7, 8, 9], false);
        assert_eq!(app.sessions.lock().unwrap().len(), 1);
        let guard = PlanGuard::new(app.clone(), plan.session_id, false);
        assert_eq!(app.sessions.lock().unwrap().len(), 1);
        drop(guard);
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "cancelled new plan leaves no placeholder");

        // An existing in-place session is kept but its busy flag is cleared, so the next same-
        // prompt request reuses it in place instead of forking.
        let ids = tok.encode(&"a".repeat(100));
        let text = String::from_utf8(tok.decode_bytes(&ids)).unwrap();
        let (p1, _) = app.sessions.lock().unwrap().plan_ids(ids.clone(), false);
        let sid = p1.session_id;
        app.sessions.lock().unwrap().finish(sid, &text, &ids, &[], &tok);
        let (p2, _) = app.sessions.lock().unwrap().plan_ids(ids.clone(), false);
        assert_eq!((p2.session_id, p2.base_session_id), (sid, 0), "reused in place while idle");
        let guard = PlanGuard::new(app.clone(), sid, false);
        drop(guard);
        let (p3, _) = app.sessions.lock().unwrap().plan_ids(ids.clone(), false);
        assert_eq!((p3.session_id, p3.base_session_id), (sid, 0), "dropping the guard freed the busy session");
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn exact_flag_follows_structured_response_format() {
        let tok = synthetic_tokenizer();
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let cases = [
            (Some(json!({"type": "json_object"})), true),
            (Some(json!({"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}})), true),
            (Some(json!({"type": "text"})), false),
            (None, false),
        ];
        for (rf, want) in cases {
            let mut r = request();
            if let Some(rf) = rf {
                r["response_format"] = rf;
            }
            let mut p = prepare(&app.cfg, &r).unwrap();
            assert_eq!(p.exact, want, "{r}");
            let pass = app.gate.enter(&app.engine).await.unwrap();
            let mut gen = start_mut(&app, &mut p, pass).await.unwrap();
            let mut out = Vec::new();
            while gen.next(&mut out).await.is_none() {
                out.clear();
            }
        }
        for _ in 0..100 {
            if log.lock().unwrap().submits.len() >= 4 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let l = log.lock().unwrap();
        assert_eq!(l.submits.len(), 4);
        let got: Vec<bool> = l.submits.iter().map(|s| s.flags & crate::protocol::FLAG_EXACT != 0).collect();
        assert_eq!(got, vec![true, true, false, false]);
        drop(l);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn rows_held_released_on_first_token_before_generation_completes() {
        let tok = synthetic_tokenizer();
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let budget = crate::vision::RowsInFlight::new(1000);
        let held = budget.reserve(500).unwrap();
        let mut p = prepare(&app.cfg, &request()).unwrap();
        p.rows_held = Some(held);
        assert_eq!(budget.in_flight(), 500);
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen = start_mut(&app, &mut p, pass).await.unwrap();
        assert!(p.rows_held.is_none(), "moved into Gen");
        assert_eq!(budget.in_flight(), 500, "still held while the engine prefills");
        let mut out = Vec::new();
        assert!(gen.next(&mut out).await.is_none(), "first token arrives; Done has not");
        assert!(!out.is_empty());
        assert_eq!(budget.in_flight(), 0, "image rows are released as soon as the first token arrives");
        assert!(!gen.done, "generation has not completed yet");
        if gen.next(&mut out).await.is_none() {
            out.clear();
            let _ = gen.next(&mut out).await;
        }
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }
    #[test]
    fn default_max_tokens_is_separate_from_max_tokens_cap() {
        let mut c = cfg();
        c.max_tokens_cap = 262144;
        c.default_max_tokens = 16384;
        let msg = json!([{"role": "user", "content": "hi"}]);
        let p = prepare(&c, &json!({"messages": msg})).unwrap();
        assert_eq!(p.max_tokens, 16384, "omitted max_tokens uses default_max_tokens");
        let p = prepare(&c, &json!({"messages": msg, "max_tokens": 65536})).unwrap();
        assert_eq!(p.max_tokens, 65536, "explicit max_tokens passes through under the cap");
        let p = prepare(&c, &json!({"messages": msg, "max_completion_tokens": 65536})).unwrap();
        assert_eq!(p.max_tokens, 65536);
        let p = prepare(&c, &json!({"messages": msg, "max_tokens": 300000})).unwrap();
        assert_eq!(p.max_tokens, 262144, "explicit max_tokens clamps to max_tokens_cap");
        // a smaller cap also bounds the default even if default_max_tokens was not pre-clamped
        let mut small = cfg();
        small.max_tokens_cap = 4096;
        small.default_max_tokens = 16384;
        assert_eq!(prepare(&small, &json!({"messages": msg})).unwrap().max_tokens, 4096);
        // config default itself
        assert_eq!(cfg().default_max_tokens, 16384);
        assert!(cfg().default_max_tokens <= cfg().max_tokens_cap);
    }

    #[tokio::test]
    async fn chat_completions_omitted_and_explicit_max_tokens_hit_the_engine() {
        let tok = synthetic_tokenizer();
        let (sock, seen, mock_handle) = spawn_capture_engine(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some(), "capture engine did not connect");
        let mut c = cfg();
        c.max_tokens_cap = 4096;
        c.default_max_tokens = 512;
        let app = App::new(c, tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        for (body, want_max_new) in [
            (json!({"messages": [{"role": "user", "content": "hello"}]}), 512u32),
            (json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2000}), 2000u32),
            (json!({"messages": [{"role": "user", "content": "hello"}], "max_tokens": 99999}), 4096u32),
        ] {
            let before = seen.lock().unwrap().len();
            let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body.to_string())).await;
            assert_eq!(st, 200, "{body}: {resp}");
            let submits = seen.lock().unwrap();
            let sub = submits.get(before).expect("SUBMIT captured");
            assert_eq!(sub.max_new_tokens, want_max_new, "{body}");
        }
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stale_glp_model_alias_is_rejected_with_404() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let body = json!({"model": "m-glp", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 404, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["code"], "model_not_found");
        // third-party aliases still fall back to the base model
        let body = json!({"model": "claude-sonnet", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn chat_streams_mcp_tool_name_verbatim() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.encoding = Encoding::V41_1017;
        let app = App::new(c, tok, engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let tools = json!([{
            "type": "function",
            "function": {"name": "mcp::read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}
        }]);
        // non-streaming
        let body = json!({
            "messages": [{"role": "user", "content": "MOCK_TOOL mcp::read_file {\"path\": \"/tmp/x\"}"}],
            "tools": tools.clone(),
            "max_tokens": 256,
        }).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        let call = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "mcp::read_file");
        assert!(call.get("namespace").is_none(), "{resp}");
        // streaming
        let body = json!({
            "messages": [{"role": "user", "content": "MOCK_TOOL mcp::read_file {\"path\": \"/tmp/x\"}"}],
            "tools": tools,
            "stream": true,
            "max_tokens": 256,
        }).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let mut names = Vec::new();
        let mut has_namespace = false;
        for d in sse_data(&resp) {
            if d == "[DONE]" { continue; }
            let v: Value = serde_json::from_str(&d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(tcs) = ch["delta"].get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if tc.get("namespace").is_some() { has_namespace = true; }
                        if let Some(n) = tc["function"]["name"].as_str() { names.push(n.to_string()); }
                    }
                }
            }
        }
        assert_eq!(names, vec!["mcp::read_file"]);
        assert!(!has_namespace, "no non-standard namespace sibling key");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }


    #[tokio::test]
    async fn chat_stream_truncated_mid_tool_call_closes_cleanly_with_length() {
        let tok = synthetic_tokenizer();
        let complete = format!(
            "Calling the tool.{}",
            crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": "hello"}))])
        );
        let cut = complete.find("hello").expect("argument value") + 2;
        let ids = tok.encode(&complete[..cut]);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Length)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let req = json!({
            "messages": [{"role": "user", "content": "call f"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "stream": true,
            "max_tokens": 1000
        })
        .to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        let mut name = None;
        let mut args = String::new();
        let mut finish = None;
        for d in &data {
            if d == "[DONE]" { continue; }
            let v: Value = serde_json::from_str(d).unwrap();
            assert!(v.get("error").is_none(), "no error event on truncation: {d}");
            for ch in v["choices"].as_array().unwrap() {
                if let Some(tcs) = ch["delta"].get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if let Some(n) = tc["function"]["name"].as_str() { name = Some(n.to_string()); }
                        if let Some(a) = tc["function"]["arguments"].as_str() { args.push_str(a); }
                    }
                }
                if let Some(f) = ch.get("finish_reason").and_then(Value::as_str) { finish = Some(f.to_string()); }
            }
        }
        assert_eq!(name.as_deref(), Some("f"), "tool call start was streamed");
        let parsed: Value = serde_json::from_str(&args).unwrap_or_else(|e| panic!("truncated args must be closed valid JSON {args:?}: {e}"));
        assert!(parsed.get("x").is_some(), "{parsed}");
        assert_eq!(finish.as_deref(), Some("length"));
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_logprobs_across_think_end_handles_multi_token_and_boundary_batches() {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 2));
        }
        let j = json!({
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 258, "content": "</think>", "special": false, "normalized": false}
            ],
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let tok = Arc::new(Tokenizer::from_json(&j.to_string()).unwrap());
        let te = tok.token_id(crate::encoding::THINK_END).expect("think end token");
        let id = |ch: char| tok.encode(&ch.to_string())[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            // 1. Multi-token reasoning batch: [r1, r2, </think>, 'O', 'K'] in one speculative batch
            ScriptReply::batches(vec![vec![id('a'), id('b'), te, id('O'), id('K')]], DoneReason::Stop),
            // 2. [</think>, 'H', 'i'] with no preceding Reasoning delta
            ScriptReply::batches(vec![vec![te, id('H'), id('i')]], DoneReason::Stop),
            // 3. Split across batches: [</think>] then ['Y', 'o']
            ScriptReply::batches(vec![vec![te], vec![id('Y'), id('o')]], DoneReason::Stop),
            // 4. [</think>] immediately followed by empty-content EOS
            ScriptReply::batches(vec![vec![te]], DoneReason::Stop),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];

        let expected: &[(&str, Vec<&str>)] = &[
            ("OK", vec!["O", "K"]),
            ("Hi", vec!["H", "i"]),
            ("Yo", vec!["Y", "o"]),
            ("", vec![]),
        ];
        for (i, (want_text, want_lp_toks)) in expected.iter().enumerate() {
            let req = json!({
                "messages": [{"role": "user", "content": format!("case {i}")}],
                "chat_template_kwargs": {"thinking": true},
                "stream": true,
                "logprobs": true,
                "max_tokens": 64
            })
            .to_string();
            let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&req)).await;
            assert_eq!(st, 200, "case {i}: {body}");
            let mut got_text = String::new();
            let mut got_lp_toks: Vec<String> = Vec::new();
            for d in sse_data(&body) {
                if d == "[DONE]" { continue; }
                let v: Value = serde_json::from_str(&d).unwrap();
                for ch in v["choices"].as_array().unwrap() {
                    if let Some(c) = ch["delta"].get("content").and_then(Value::as_str) {
                        got_text.push_str(c);
                    }
                    if let Some(arr) = ch["logprobs"].get("content").and_then(Value::as_array) {
                        for item in arr {
                            got_lp_toks.push(item["token"].as_str().unwrap().to_string());
                        }
                    }
                }
            }
            assert_eq!(&got_text, want_text, "case {i} content");
            assert_eq!(got_lp_toks, *want_lp_toks, "case {i} logprobs tokens (must never wipe content or leak </think>)");
        }
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn aborted_mid_tool_call_on_stop_does_not_report_tool_calls() {
        let tok = synthetic_tokenizer();
        let complete = format!(
            "Calling.{}",
            crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": "hello_world"}))])
        );
        let cut = complete.find("hello_world").expect("arg") + 5;
        let ids_eos = tok.encode(&complete[..cut]);
        let ids_stop = tok.encode(&complete);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            // Case 1: premature EOS mid-tool-call
            ScriptReply::tokens(ids_eos, DoneReason::Stop),
            // Case 2: user stop sequence mid-tool-call
            ScriptReply::tokens(ids_stop, DoneReason::Stop),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];

        for (i, stop) in [Value::Null, json!(["hello"])].into_iter().enumerate() {
            let mut body = json!({
                "messages": [{"role": "user", "content": format!("call f {i}")}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "stream": true,
                "max_tokens": 512
            });
            if !stop.is_null() {
                body["stop"] = stop;
            }
            let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body.to_string())).await;
            assert_eq!(st, 200, "case {i}: {resp}");
            let mut finish = None;
            for d in sse_data(&resp) {
                if d == "[DONE]" { continue; }
                let v: Value = serde_json::from_str(&d).unwrap();
                for ch in v["choices"].as_array().unwrap() {
                    if let Some(f) = ch.get("finish_reason").and_then(Value::as_str) {
                        finish = Some(f.to_string());
                    }
                }
            }
            assert_eq!(finish.as_deref(), Some("stop"), "case {i} aborted tool call must not report tool_calls");
        }
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }


    #[tokio::test]
    async fn validation_rejects_bad_stop_stop_ids_and_strict_booleans() {
        let tok = synthetic_tokenizer();
        let path = std::env::temp_dir().join(format!("dsfront-val-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&path);
        let mut c = cfg();
        c.hold = Duration::from_millis(20);
        let app = App::new(c, tok, crate::engine::EngineClient::start(path.clone()));
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let chat = |extra: Value| {
            let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r.to_string()
        };
        let comp = |extra: Value| {
            let mut r = json!({"prompt": "hi"});
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r.to_string()
        };

        for extra in [
            json!({"stop": (vec!["x"; 17])}),
            json!({"stop": "x".repeat(257)}),
            json!({"stop_token_ids": (vec![0u32; 32])}),
            json!({"stop_token_ids": [-1]}),
            json!({"stop_token_ids": ["x"]}),
            json!({"stop": "x", "ignore_eos": true, "stop_token_ids": (vec![0u32; 33])}),
            json!({"stream": "false"}),
            json!({"ignore_eos": "false"}),
            json!({"stream_options": {"include_usage": "false"}}),
        ] {
            let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&chat(extra.clone()))).await;
            assert_eq!(st, 400, "chat {extra}: {body}");
            let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&comp(extra.clone()))).await;
            assert_eq!(st, 400, "completions {extra}: {body}");
        }
        // 32 stop ids are accepted when ignore_eos is true (validated before engine submit)
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&comp(json!({"ignore_eos": true, "stop_token_ids": (vec![0u32; 32])})))).await;
        assert_eq!(st, 503, "passes validation, then waits for the disconnected engine: {body}");
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn validation_out_of_vocab_stop_ids_and_completions_empty_nested_prompt() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];

        for (path, body) in [
            ("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "hi"}], "stop_token_ids": [999999]})),
            ("/v1/completions", json!({"prompt": "hi", "stop_token_ids": [999999]})),
            ("/v1/completions", json!({"prompt": "", "add_special_tokens": false})),
            ("/v1/completions", json!({"prompt": [[10], [11]]})),
            ("/v1/completions", json!({"prompt": [[]], "add_special_tokens": false})),
        ] {
            let (st, _, resp) = http_req(srv.addr, "POST", path, &hdr, Some(&body.to_string())).await;
            assert_eq!(st, 400, "{path} {body}: {resp}");
        }
        let (st, _, resp) = http_req(
            srv.addr,
            "POST",
            "/v1/completions",
            &hdr,
            Some(&json!({"prompt": [[10, 11]], "max_tokens": 4}).to_string()),
        )
        .await;
        assert_eq!(st, 200, "nested single prompt {resp}");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn api_error_get_context_is_not_context_length_exceeded_and_real_overflow_is() {
        let e = ApiError(StatusCode::BAD_REQUEST, "invalid_request_error".into(), "unknown tool get_context failed".into());
        let v = e.json();
        assert!(v["error"]["code"].is_null(), "tool name must not trigger context_length_exceeded: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(e.error_code(), "invalid_request_error");
        assert_eq!(e.responses_code(), "invalid_request_error");
        let real = ApiError::context_length_exceeded("the prompt is too long".into());
        assert_eq!(real.error_code(), "context_length_exceeded");
        assert_eq!(real.responses_code(), "context_length_exceeded");

        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 64, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({"messages": [{"role": "user", "content": "x".repeat(200)}], "max_tokens": 8}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 400, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    fn tokenizer_with_added(extra: &[(&str, u32, bool)]) -> Arc<Tokenizer> {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 2));
        }
        let mut added = vec![
            json!({"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false}),
            json!({"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false}),
        ];
        for (content, id, special) in extra {
            added.push(json!({"id": id, "content": content, "special": special, "normalized": false}));
        }
        let j = json!({"added_tokens": added, "model": {"type": "BPE", "vocab": vocab, "merges": []}});
        Arc::new(Tokenizer::from_json(&j.to_string()).unwrap())
    }

    #[tokio::test]
    async fn logprobs_filter_reasoning_dsml_and_utf8_edges() {
        // Non-streaming thinking: reasoning and </think> are excluded from logprobs.content.
        let tok = tokenizer_with_think_end();
        let te = tok.token_id(crate::encoding::THINK_END).unwrap();
        let mut ids = tok.encode("abc");
        ids.push(te);
        ids.extend(tok.encode("OK"));
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"thinking": true},
            "logprobs": true,
            "max_tokens": 64
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "OK", "{resp}");
        let toks: Vec<&str> = v["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().map(|x| x["token"].as_str().unwrap()).collect();
        assert_eq!(toks, vec!["O", "K"], "reasoning and </think> must not appear in content logprobs: {resp}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);

        // Streaming tool call with logprobs: no DSML / closing-tag token leaks.
        let tok = synthetic_tokenizer();
        let call_text = format!("Calling the tool.{}", crate::encoding::render_tool_calls(&[(json!("f"), json!({"x": 1}))]));
        let ids = tok.encode(&call_text);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "messages": [{"role": "user", "content": "call f"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "stream": true,
            "logprobs": true,
            "max_tokens": 1000
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let mut lp_toks: Vec<String> = Vec::new();
        for d in sse_data(&resp) {
            if d == "[DONE]" { continue; }
            let v: Value = serde_json::from_str(&d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(arr) = ch["logprobs"].get("content").and_then(Value::as_array) {
                    for item in arr {
                        lp_toks.push(item["token"].as_str().unwrap().to_string());
                    }
                }
            }
        }
        assert!(lp_toks.join("").contains("Calling the tool."), "{lp_toks:?}");
        assert!(
            !lp_toks.iter().any(|t| t.contains("DSML") || t.contains("calls") || t.contains("invoke") || t.contains("</")),
            "tool-call DSML tokens must not leak into content logprobs: {lp_toks:?}"
        );
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);

        // Invalid UTF-8 0xFF becomes U+FFFD (3 decoded bytes) without leaking stop tokens.
        let tok = synthetic_tokenizer();
        let ff = 0xFFu32 + 2;
        assert_eq!(tok.token_bytes(ff), &[0xFF]);
        let mut ids = vec![ff];
        ids.extend(tok.encode("hi"));
        ids.extend(tok.encode("STOP"));
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "STOP",
            "logprobs": true,
            "max_tokens": 100
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "\u{FFFD}hi", "{resp}");
        let toks: Vec<&str> = v["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().map(|x| x["token"].as_str().unwrap()).collect();
        assert_eq!(toks, vec!["\u{FFFD}", "h", "i"], "stop tokens must not leak: {resp}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);

        // A token ".\n" straddling stop "\n" keeps its logprob because "." was emitted.
        let tok = tokenizer_with_added(&[(".\n", 260, false)]);
        let token = tok.token_id(".\n").expect("added token .\\n");
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(vec![token], DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "\n",
            "logprobs": true,
            "max_tokens": 100
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], ".", "{resp}");
        let toks: Vec<&str> = v["choices"][0]["logprobs"]["content"].as_array().unwrap().iter().map(|x| x["token"].as_str().unwrap()).collect();
        assert_eq!(toks, vec![".\n"], "straddling token must keep its logprob: {resp}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn multi_call_stream_completed_then_aborted_reports_stop() {
        let tok = synthetic_tokenizer();
        let complete = format!(
            "Calling.{}",
            crate::encoding::render_tool_calls(&[
                (json!("f"), json!({"x": 1})),
                (json!("g"), json!({"y": "hello_world"}))
            ])
        );
        let cut = complete.rfind("hello_world").expect("second arg") + 5;
        let ids = tok.encode(&complete[..cut]);
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(ids, DoneReason::Stop)])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({
            "messages": [{"role": "user", "content": "call f and g"}],
            "tools": [
                {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}}
            ],
            "stream": true,
            "max_tokens": 1000
        })
        .to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let mut finish = None;
        for d in sse_data(&resp) {
            if d == "[DONE]" { continue; }
            let v: Value = serde_json::from_str(&d).unwrap();
            for ch in v["choices"].as_array().unwrap() {
                if let Some(f) = ch.get("finish_reason").and_then(Value::as_str) {
                    finish = Some(f.to_string());
                }
            }
        }
        assert_eq!(finish.as_deref(), Some("stop"), "aborted second call must not report tool_calls: {resp}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn convert_messages_tool_images_and_nested_tool_result_validation() {
        let img = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let tool_msg = json!([{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}, img.clone()]}]);
        assert!(convert_messages(tool_msg.as_array().unwrap(), true).is_ok(), "tool images allowed with vision");
        assert!(convert_messages(tool_msg.as_array().unwrap(), false).is_err(), "tool images refused without vision");

        let nested_system = json!([{"role": "system", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [img.clone()]}]}]);
        let e = convert_messages(nested_system.as_array().unwrap(), true).expect_err("nested image on system must fail");
        assert!(e.contains("system") && e.contains("not supported"), "{e}");
        let nested_user = json!([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [img.clone()]}]}]);
        assert!(convert_messages(nested_user.as_array().unwrap(), false).is_err(), "nested image without vision must fail");
        assert!(convert_messages(nested_user.as_array().unwrap(), true).is_ok(), "nested image on user with vision allowed");
    }

    #[test]
    fn response_history_enforces_byte_cap_ttl_glp_and_owner() {
        let messages = vec![json!({"role": "user", "content": "hello"})];
        let mut h = ResponseHistory::default();
        h.remember("r1".into(), messages.clone(), false, "owner-a".into());
        assert!(h.recall("r1", true, "owner-a").is_none(), "glp isolated");
        assert!(h.recall("r1", false, "owner-b").is_none(), "owner isolated");
        assert!(h.recall("r1", false, "owner-a").is_some(), "same glp+owner recalls");
        let (meta, glp, created) = h.get_meta("r1", "owner-a").expect("meta");
        assert_eq!(meta.len(), 1);
        assert!(!glp && created > 0);
        assert!(h.get_meta("r1", "owner-b").is_none());
        assert!(!h.remove("r1", "owner-b"));
        assert!(h.remove("r1", "owner-a"));
        assert!(h.recall("r1", false, "owner-a").is_none());

        // TTL: an entry older than TTL_SECS is expired on recall.
        h.remember("ttl".into(), messages.clone(), false, "o".into());
        h.map.get_mut("ttl").unwrap().created_at = now_secs().saturating_sub(ResponseHistory::TTL_SECS + 1);
        assert!(h.recall("ttl", false, "o").is_none());
        assert!(!h.map.contains_key("ttl"));

        // Single oversized entry is skipped.
        let big = vec![json!({"role": "user", "content": "x".repeat(ResponseHistory::MAX_ENTRY_BYTES + 1)})];
        h.remember("big".into(), big, false, "o".into());
        assert!(h.recall("big", false, "o").is_none());

        // Byte cap evicts oldest entries; use control chars so estimated size is ~6x allocation.
        let chunk = "\u{0001}".repeat(350_000);
        for i in 0..40 {
            let id = format!("b{i}");
            h.remember(id, vec![json!({"role": "user", "content": chunk.clone()})], false, "o".into());
        }
        assert!(h.recall("b0", false, "o").is_none(), "oldest evicted by byte cap");
        assert!(h.recall("b39", false, "o").is_some(), "newest kept");
        assert!(h.map.len() < 40 && h.total_bytes <= ResponseHistory::MAX_BYTES, "{} {}", h.map.len(), h.total_bytes);

        // Entry cap keeps at most MAX_ENTRIES.
        let mut h2 = ResponseHistory::default();
        for i in 0..(ResponseHistory::MAX_ENTRIES + 5) {
            h2.remember(format!("e{i}"), messages.clone(), false, "o".into());
        }
        assert_eq!(h2.map.len(), ResponseHistory::MAX_ENTRIES);
        assert!(h2.recall("e0", false, "o").is_none());
        assert!(h2.recall(&format!("e{}", ResponseHistory::MAX_ENTRIES + 4), false, "o").is_some());
    }

    #[tokio::test]
    async fn completions_text_offset_exact_across_split_utf8_character() {
        let b2u = crate::tokenizer::bytes_to_unicode();
        let mut vocab = Map::new();
        for b in 0..256usize {
            vocab.insert(b2u[b].to_string(), json!(b as u32 + 2));
        }
        let pair = format!("{}{}", b2u[0xE4], b2u[0xB8]);
        vocab.insert(pair, json!(300u32));
        let j = json!({
            "added_tokens": [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": true, "normalized": false}
            ],
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let tok = Arc::new(Tokenizer::from_json(&j.to_string()).unwrap());
        let first = 300u32; // bytes E4 B8 (first two bytes of 中)
        let second = 0xADu32 + 2; // byte AD completes 中
        let dot = tok.encode(".")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::tokens(
            vec![first, second, dot],
            DoneReason::Stop,
        )])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let body = json!({"prompt": [65], "max_tokens": 4, "logprobs": 1}).to_string();
        let (st, _, resp) = http_req(srv.addr, "POST", "/v1/completions", &[("Content-Type", "application/json")], Some(&body)).await;
        assert_eq!(st, 200, "{resp}");
        let v: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(v["choices"][0]["text"], "中.", "{resp}");
        let lp = &v["choices"][0]["logprobs"];
        assert_eq!(lp["tokens"].as_array().unwrap().len(), 3);
        assert_eq!(lp["text_offset"], json!([0, 0, 1]), "split 3-byte char must not drift offsets: {resp}");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn parse_cancel_keep_min_tok_matches_cpp_atoi() {
        assert_eq!(parse_cancel_keep_min_tok(None), 16384);
        assert_eq!(parse_cancel_keep_min_tok(Some("")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("0")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("-1")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("abc")), 0);
        assert_eq!(parse_cancel_keep_min_tok(Some("4096")), 4096);
        assert_eq!(parse_cancel_keep_min_tok(Some(" 8192 ")), 8192);
        assert_eq!(parse_cancel_keep_min_tok(Some("+128")), 128);
        assert_eq!(parse_cancel_keep_min_tok(Some("64abc")), 64);
    }

    #[tokio::test]
    async fn reaper_guard_stale_epoch_unbusies_without_release() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine.clone());
        let prompt_ids = tok.encode(&"x".repeat(100));
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids, false);
        let sid = plan.session_id;
        assert_eq!(app.sessions.lock().unwrap().len(), 1, "busy placeholder created");
        // Simulate the reaper returning after the engine epoch moved on.
        let guard = ReaperGuard {
            app: app.clone(),
            sid,
            submit_epoch: engine.epoch() + 1,
            is_images: false,
            active: true,
        };
        drop(guard);
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "placeholder removed");
        tokio::task::yield_now().await;
        assert!(log.lock().unwrap().releases.is_empty(), "no Release on a newer epoch");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn reap_abandoned_stale_epoch_unbusies_without_release() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine.clone());
        let prompt_ids = tok.encode(&"x".repeat(100));
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone(), false);
        let sid = plan.session_id;
        let (tx, rx) = mpsc::channel(4);
        tx.send(EngineEvent::Done(crate::protocol::Done {
            req_id: 1,
            reason: DoneReason::Cancelled,
            prompt_tokens: prompt_ids.len() as u32,
            cached_tokens: 0,
            completion_tokens: 0,
            queue_us: 0,
            prefill_us: 0,
            decode_us: 0,
            prefilled_tokens: 40,
            error: String::new(),
        })).await.unwrap();
        drop(tx);
        reap_abandoned(app.clone(), rx, sid, 1, engine.epoch() + 1, 16, prompt_ids, Arc::from(""), None, None).await;
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "stale-epoch early return still un-busies");
        assert!(log.lock().unwrap().releases.is_empty(), "no Release on a newer epoch");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn reaper_epoch_bump_unbusies_session_without_release_on_new_epoch() {
        use crate::protocol::{read_frame, Frame, HelloEngine, VERSION};
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;

        let tok = synthetic_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-epoch-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let (close_tx, close_rx) = tokio::sync::oneshot::channel::<()>();
        let vocab = tok.vocab_size() as u32;
        let old = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let hello = HelloEngine { version: VERSION, max_context: 8192, vocab_size: vocab,
                eos_id: 1, max_sessions: 64, name: "old".into() };
            stream.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
            let _ = close_rx.await; // hold the connection open while the reaper waits
            drop(stream);
        });
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine.clone());
        app.set_cancel_keep_min_tok(16);
        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        let epoch = engine.epoch();
        drop(gen); // reaper spawned, waiting for Done

        // Stand up the replacement listener on the same path, then close the old connection so
        // EngineClient reconnects and bumps the epoch while the reaper is still in flight.
        let _ = std::fs::remove_file(&sock);
        let listener2 = UnixListener::bind(&sock).unwrap();
        let new_frames: Arc<Mutex<Vec<Frame>>> = Arc::new(Mutex::new(Vec::new()));
        let new_frames2 = new_frames.clone();
        let new = tokio::spawn(async move {
            let (mut stream, _) = listener2.accept().await.unwrap();
            let hello = HelloEngine { version: VERSION, max_context: 8192, vocab_size: vocab,
                eos_id: 1, max_sessions: 64, name: "new".into() };
            stream.write_all(&Frame::HelloEngine(hello).encode()).await.unwrap();
            while let Ok(Some((ty, p))) = read_frame(&mut stream).await {
                if let Ok(f) = Frame::decode(ty, &p, |_| 0) {
                    new_frames2.lock().unwrap().push(f);
                }
            }
        });
        let _ = close_tx.send(());
        let _ = old.await;
        for _ in 0..200 {
            if engine.epoch() > epoch {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(engine.epoch() > epoch, "engine epoch bumped");
        for _ in 0..200 {
            if app.sessions.lock().unwrap().test_session(sid).is_none_or(|(_, _, _, busy)| !busy) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(app.sessions.lock().unwrap().test_session(sid).is_none_or(|(_, _, _, busy)| !busy),
            "session is not permanently busy");
        assert!(!new_frames.lock().unwrap().iter().any(|f| matches!(f, Frame::Release { session_id } if *session_id == sid)),
            "no Release sent on the new epoch");
        new.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn reaper_commits_late_tokens_when_done_is_none_and_engine_alive() {
        // EVENT_QUEUE overflow (or WRITE_QUEUE dropping Cancel) closes the reaper's rx without a
        // Done frame while the engine connection stays alive: late_ids must still be committed.
        let tok = synthetic_tokenizer();
        let late = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine.clone());
        app.set_cancel_keep_min_tok(16);

        let prompt_ids = tok.encode(&"x".repeat(100));
        let prompt_len = prompt_ids.len();
        let prompt_text: Arc<str> = Arc::from(tok.decode(&prompt_ids).as_str());
        let (plan, _) = app.sessions.lock().unwrap().plan_ids(prompt_ids.clone(), false);
        let sid = plan.session_id;
        let submit_epoch = engine.epoch();

        let (tx, rx) = mpsc::channel(4);
        tx.send(EngineEvent::Tokens(crate::protocol::Tokens {
            req_id: 1, ids: vec![late], logprobs: None, top: None,
        })).await.unwrap();
        drop(tx); // no Done: done == None, late_ids non-empty
        reap_abandoned(app.clone(), rx, sid, 1, submit_epoch, 16, prompt_ids, prompt_text, None, None).await;

        assert!(engine.info().is_some(), "engine stayed connected");
        let (text, ids, _, busy) = app.sessions.lock().unwrap().test_session(sid).unwrap();
        assert!(!busy);
        assert_eq!(ids.len(), prompt_len + 1, "late token committed without Done");
        assert_eq!(ids[prompt_len], late);
        assert!(text.ends_with('a'));
        assert!(log.lock().unwrap().releases.is_empty(), "no Release for a committed session");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn next_with_done_cancelled_prefilled_bounds() {
        let tok = synthetic_tokenizer();
        // Out-of-range prefilled_tokens must not commit the full prompt.
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::done_cancelled_with_prefilled(u32::MAX),
            ScriptReply::done_cancelled_with_prefilled(40),
            ScriptReply::done_cancelled_with_prefilled(5),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(16);

        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        assert!(gen.next(&mut Vec::new()).await.is_some());
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "bogus prefilled rejected");
        for _ in 0..200 {
            if log.lock().unwrap().releases.contains(&sid) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(log.lock().unwrap().releases.contains(&sid), "placeholder released");

        // Valid partial prefilled >= min_keep commits the prefix in place.
        let mut p2 = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        let sid2 = gen2.session_id;
        assert!(gen2.next(&mut Vec::new()).await.is_some());
        {
            let (_, ids, _, busy) = app.sessions.lock().unwrap().test_session(sid2).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), 40, "kept the prefilled prefix");
        }

        // Existing in-place session: 0 < prefilled < min_keep is still kept.
        app.set_cancel_keep_min_tok(100);
        let mut p3 = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen3 = start_mut(&app, &mut p3, pass).await.unwrap();
        assert_eq!(gen3.session_id, sid2, "reused the partial session in place");
        assert!(gen3.next(&mut Vec::new()).await.is_some());
        {
            let (_, ids, _, busy) = app.sessions.lock().unwrap().test_session(sid2).unwrap();
            assert!(!busy);
            assert_eq!(ids.len(), 5, "existing session keeps a small prefilled prefix");
        }
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn commit_finish_releases_evicted_sessions() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.max_cache_tokens = 10;
        let app = App::new(c, tok.clone(), engine.clone());
        let submit_epoch = engine.epoch();

        // Three busy 5-token sessions fit over the token budget because eviction only picks idle ones.
        let (p1, _) = app.sessions.lock().unwrap().plan_ids(tok.encode("aaaaa"), false);
        let (p2, _) = app.sessions.lock().unwrap().plan_ids(tok.encode("bbbbb"), false);
        let (p3, _) = app.sessions.lock().unwrap().plan_ids(tok.encode("ccccc"), false);
        let pf1 = SessionTable::prepare_finish("aaaaa", &p1.ids, &[], None, &tok);
        assert!(app.sessions.lock().unwrap().commit_finish(p1.session_id, pf1).is_empty(),
            "the just-finished session is protected from eviction");
        let pf2 = SessionTable::prepare_finish("bbbbb", &p2.ids, &[], None, &tok);
        assert!(app.sessions.lock().unwrap().commit_finish(p2.session_id, pf2).is_empty());
        let pf3 = SessionTable::prepare_finish("ccccc", &p3.ids, &[], None, &tok);
        let evicted = app.sessions.lock().unwrap().commit_finish(p3.session_id, pf3);
        assert_eq!(evicted, vec![p1.session_id], "oldest idle session evicted");

        release_evicted(&app, submit_epoch, evicted);
        for _ in 0..200 {
            if log.lock().unwrap().releases.contains(&p1.session_id) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(log.lock().unwrap().releases, vec![p1.session_id], "evicted session released");

        // A stale submit epoch must not emit a Release into the current engine.
        release_evicted(&app, submit_epoch + 1, vec![p2.session_id]);
        tokio::task::yield_now().await;
        assert_eq!(log.lock().unwrap().releases, vec![p1.session_id], "stale epoch suppressed");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn existing_session_cancelled_with_zero_prefilled_is_abandoned_and_released() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![tok.encode("a")[0]], DoneReason::Stop),
            ScriptReply::tokens(vec![tok.encode("a")[0]], DoneReason::Stop),
            ScriptReply::cancel_with_prefilled(0),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine.clone());
        let submit_epoch = engine.epoch();

        // Establish an existing in-place session.
        let mut p = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen = start_mut(&app, &mut p, pass).await.unwrap();
        let sid = gen.session_id;
        let mut out = Vec::new();
        loop {
            match gen.next(&mut out).await {
                None => out.clear(),
                Some(Ok(_)) => break,
                Some(Err(e)) => panic!("{e}"),
            }
        }
        drop(gen);
        assert!(app.sessions.lock().unwrap().is_existing(sid, false));

        // reap_abandoned: Cancelled(0) on an existing session abandons + releases it.
        let prompt_ids = tok.encode(&"x".repeat(64));
        let (tx, rx) = mpsc::channel(4);
        tx.send(EngineEvent::Done(crate::protocol::Done {
            req_id: 1,
            reason: DoneReason::Cancelled,
            prompt_tokens: prompt_ids.len() as u32,
            cached_tokens: 0,
            completion_tokens: 0,
            queue_us: 0,
            prefill_us: 0,
            decode_us: 0,
            prefilled_tokens: 0,
            error: String::new(),
        })).await.unwrap();
        drop(tx);
        reap_abandoned(app.clone(), rx, sid, 1, submit_epoch, 16, prompt_ids, Arc::from(""), None, None).await;
        assert!(app.sessions.lock().unwrap().test_session(sid).is_none(), "stale session abandoned");
        for _ in 0..200 {
            if log.lock().unwrap().releases.contains(&sid) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(log.lock().unwrap().releases.contains(&sid), "Release emitted for abandoned session");

        // Gen::drop must spawn the reaper for an existing session even when prompt_ids.len() < min_keep.
        let mut p2 = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        let sid2 = gen2.session_id;
        let mut out2 = Vec::new();
        loop {
            match gen2.next(&mut out2).await {
                None => out2.clear(),
                Some(Ok(_)) => break,
                Some(Err(e)) => panic!("{e}"),
            }
        }
        drop(gen2);
        assert!(app.sessions.lock().unwrap().is_existing(sid2, false));

        let mut p3 = prepare(&app.cfg, &large_request()).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let gen3 = start_mut(&app, &mut p3, pass).await.unwrap();
        assert_eq!(gen3.session_id, sid2, "reused the existing session in place");
        app.set_cancel_keep_min_tok(1000);
        assert!(gen3.prompt_ids.len() < app.cancel_keep_min_tok());
        drop(gen3);
        for _ in 0..200 {
            if app.sessions.lock().unwrap().test_session(sid2).is_none()
                && log.lock().unwrap().releases.contains(&sid2) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(app.sessions.lock().unwrap().test_session(sid2).is_none(),
            "Gen::drop reaper abandoned the existing session");
        assert!(log.lock().unwrap().releases.contains(&sid2),
            "Gen::drop reaper released the existing session after Cancelled(0)");
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn parse_sse_data_keepalive_ms_cases() {
        assert_eq!(parse_sse_data_keepalive_ms(None), 15_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("0")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-0")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("abc")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some(" 10 ")), 10_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("+7")), 7_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("99999")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("999999999999999999999999")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-999999999999999999999999")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15abc")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15ms")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("15s")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("1.5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("0.5")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("   ")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("+")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("-")), 0);
        assert_eq!(parse_sse_data_keepalive_ms(Some("1")), 1000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("3600")), 3_600_000);
        assert_eq!(parse_sse_data_keepalive_ms(Some("3601")), 3_600_000);
    }

    #[tokio::test]
    async fn stream_emits_empty_delta_keepalive_during_slow_prefill() {
        let tok = synthetic_tokenizer();
        let ids = tok.encode("hello");
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::delayed_tokens(ids.clone(), DoneReason::Stop, Duration::from_millis(120)),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(Duration::from_millis(30));
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}")))
            .collect();
        assert!(!chunks.is_empty(), "{body}");
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant", "{body}");
        let mut keepalives = 0;
        let mut content = String::new();
        let mut finish = None;
        let mut finished = false;
        for c in &chunks {
            let ch = &c["choices"][0];
            assert_eq!(ch["index"], 0, "{c}");
            assert!(ch["logprobs"].is_null(), "{c}");
            if ch["delta"] == json!({}) && ch["finish_reason"].is_null() {
                assert!(!finished, "no keepalive after finish_reason: {body}");
                assert_eq!(c["object"], "chat.completion.chunk", "{c}");
                for f in ["id", "object", "created", "model"] {
                    assert_eq!(c[f], chunks[0][f], "keepalive envelope {f} matches: {c}");
                }
                keepalives += 1;
                continue;
            }
            if let Some(s) = ch["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = Some(f.to_string());
                finished = true;
            }
        }
        assert!(keepalives >= 1, "expected empty-delta keepalive chunks: {body}");
        assert_eq!(content, tok.decode(&ids), "{body}");
        assert_eq!(finish.as_deref(), Some("stop"), "{body}");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop", "{body}");
        assert_eq!(chunks.iter().filter(|c| !c["choices"][0]["delta"]["role"].is_null()).count(), 1, "{body}");
        assert_eq!(chunks.iter().filter(|c| !c["choices"][0]["finish_reason"].is_null()).count(), 1, "{body}");
        assert_eq!(log.lock().unwrap().submits.len(), 1, "one engine submit");
        assert!(log.lock().unwrap().cancels.is_empty(), "no spurious cancel");
        drop(srv);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_emits_keepalive_during_mid_stream_holdback() {
        // With stop=["STOP"], batch 1 ("ST") is held inside StopMatcher so Gen::next_with
        // suspends on rx.recv() with out empty; the 100ms inter-batch gap must emit data keepalives
        // without cancelling the in-flight next_stream future.
        let tok = synthetic_tokenizer();
        let batches = vec![tok.encode("ST"), tok.encode("AY")];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::delayed_batches(batches, DoneReason::Stop, Duration::from_millis(100)),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(Duration::from_millis(30));
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true, "max_tokens": 16, "stop": ["STOP"]
        }).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let chunks: Vec<Value> = data[..data.len() - 1]
            .iter()
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}")))
            .collect();
        let mut keepalives = 0;
        let mut content = String::new();
        let mut finished = false;
        for c in &chunks {
            let ch = &c["choices"][0];
            if ch["delta"] == json!({}) && ch["finish_reason"].is_null() {
                assert!(!finished, "no keepalive after finish_reason: {body}");
                keepalives += 1;
                continue;
            }
            if let Some(s) = ch["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if !ch["finish_reason"].is_null() {
                finished = true;
            }
        }
        assert!(keepalives >= 1, "expected empty-delta keepalive during holdback: {body}");
        assert_eq!(content, "STAY", "{body}");
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop", "{body}");
        assert_eq!(log.lock().unwrap().submits.len(), 1, "one engine submit");
        assert!(log.lock().unwrap().cancels.is_empty(), "no spurious cancel");
        drop(srv);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_data_keepalive_disabled_when_zero() {
        let tok = synthetic_tokenizer();
        let ids = tok.encode("hello");
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::delayed_tokens(ids.clone(), DoneReason::Stop, Duration::from_millis(120)),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_sse_data_keepalive(Duration::ZERO);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let (st, _, body) = http_req(srv.addr, "POST", "/v1/chat/completions", &hdr, Some(&req)).await;
        assert_eq!(st, 200, "{body}");
        let data = sse_data(&body);
        assert_eq!(data.last().map(String::as_str), Some("[DONE]"), "{body}");
        let mut content = String::new();
        let mut finish = None;
        for d in &data[..data.len() - 1] {
            let v: Value = serde_json::from_str(d).unwrap_or_else(|e| panic!("bad SSE json {d}: {e}"));
            let ch = &v["choices"][0];
            assert!(!(ch["delta"] == json!({}) && ch["finish_reason"].is_null()),
                "keepalive must be disabled when 0: {body}");
            if let Some(s) = ch["delta"]["content"].as_str() {
                content.push_str(s);
            }
            if let Some(f) = ch["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        assert_eq!(content, tok.decode(&ids), "{body}");
        assert_eq!(finish.as_deref(), Some("stop"), "{body}");
        drop(srv);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn stream_client_disconnect_during_data_keepalive_cancels_cleanly() {
        let tok = synthetic_tokenizer();
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([ScriptReply::wait()])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);
        app.set_cancel_keep_min_tok(0);
        app.set_sse_data_keepalive(Duration::from_millis(25));
        let srv = serve_app(app.clone()).await;
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "stream": true, "max_tokens": 16}).to_string();
        let mut reader = tokio::time::timeout(Duration::from_secs(5), SseLineReader::open(srv.addr, &req))
            .await.expect("timed out waiting for SSE chunk");
        let first = tokio::time::timeout(Duration::from_secs(5), reader.next_data())
            .await.expect("timed out waiting for SSE chunk").expect("initial role chunk");
        let v: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant", "{first}");
        let mut saw_keepalive = false;
        for _ in 0..8 {
            let d = tokio::time::timeout(Duration::from_secs(5), reader.next_data())
                .await.expect("timed out waiting for SSE chunk").expect("empty-delta keepalive chunk");
            let v: Value = serde_json::from_str(&d).unwrap();
            if v["choices"][0]["delta"] == json!({}) && v["choices"][0]["finish_reason"].is_null() {
                saw_keepalive = true;
                break;
            }
        }
        assert!(saw_keepalive, "expected an empty-delta keepalive before disconnect");
        drop(reader);
        for _ in 0..200 {
            if !log.lock().unwrap().cancels.is_empty() && app.sessions.lock().unwrap().len() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!log.lock().unwrap().cancels.is_empty(), "cancel reached the engine");
        assert!(!log.lock().unwrap().releases.is_empty(), "cancelled placeholder released on the engine");
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "no leaked busy session");
        drop(srv);
        eng_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    // ---------------------------------------------------------------- sparse vision tests

    fn vision_tokenizer() -> Arc<Tokenizer> {
        tokenizer_with_added(&[(crate::encoding::IMAGE_PLACEHOLDER, crate::vision::IMAGE_TOKEN_ID, true)])
    }

    fn vision_request(urls: &[&str]) -> Value {
        let mut content = vec![json!({"type": "text", "text": "describe these images carefully ".repeat(4)})];
        content.extend(
            urls.iter()
                .map(|url| json!({"type": "image_url", "image_url": {"url": url}})),
        );
        json!({"messages": [{"role": "user", "content": content}]})
    }

    fn vision_image_hash(rec: &Value) -> u64 {
        let s = rec.to_string();
        let mut h = 0xcbf29ce484222325u64;
        for b in s.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// A loopback stand-in for the image encoder: records the `images` array of every request and
    /// answers each record deterministically with 3 rows and a content hash.
    async fn spawn_fake_vision_encoder() -> (String, Arc<Mutex<Vec<Value>>>, tokio::task::JoinHandle<()>) {
        spawn_fake_vision_encoder_inner(None).await
    }

    /// Like `spawn_fake_vision_encoder`, but when `pause` names a 1-based encoder call it signals
    /// `entered` and waits on `release` before answering that call.
    async fn spawn_fake_vision_encoder_inner(
        pause: Option<(usize, Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    ) -> (String, Arc<Mutex<Vec<Value>>>, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let calls: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let calls2 = calls.clone();
        let call_seq = Arc::new(AtomicUsize::new(0));
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = listener.accept().await else { break };
                let calls = calls2.clone();
                let pause = pause.clone();
                let call_seq = call_seq.clone();
                tokio::spawn(async move {
                    let call = call_seq.fetch_add(1, Ordering::SeqCst) + 1;
                    let mut n4 = [0u8; 4];
                    if s.read_exact(&mut n4).await.is_err() {
                        return;
                    }
                    let n = u32::from_le_bytes(n4) as usize;
                    let mut body = vec![0u8; n];
                    if s.read_exact(&mut body).await.is_err() {
                        return;
                    }
                    let Ok(req) = serde_json::from_slice::<Value>(&body) else { return };
                    let imgs = req.get("images").cloned().unwrap_or_else(|| json!([]));
                    let records = imgs.as_array().cloned().unwrap_or_default();
                    calls.lock().unwrap().push(imgs);
                    if let Some((target, entered, release)) = &pause {
                        if call == *target {
                            entered.notify_one();
                            release.notified().await;
                        }
                    }
                    let mut meta = Vec::with_capacity(records.len());
                    let mut total_rows = 0usize;
                    for rec in &records {
                        let rows = 3u32;
                        total_rows += rows as usize;
                        meta.push(json!({"rows": rows, "hash": vision_image_hash(rec)}));
                    }
                    let header = json!({"ok": true, "images": meta}).to_string().into_bytes();
                    let _ = s.write_all(&(header.len() as u32).to_le_bytes()).await;
                    let _ = s.write_all(&header).await;
                    let _ = s.write_all(&((total_rows * crate::vision::IMAGE_DIM * 2) as u64).to_le_bytes()).await;
                    let rows = vec![0x3fu8; total_rows * crate::vision::IMAGE_DIM * 2];
                    let _ = s.write_all(&rows).await;
                });
            }
        });
        (addr, calls, handle)
    }

    async fn drain_vision_gen(gen: &mut Gen) -> (String, Finish) {
        let mut content = String::new();
        let mut out = Vec::new();
        loop {
            out.clear();
            let end = gen.next(&mut out).await;
            for d in out.drain(..) {
                if let Delta::Content(s) = d {
                    content.push_str(&s);
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, _))) => return (content, finish),
                Some(Err(e)) => panic!("generation failed: {e}"),
            }
        }
    }

    fn sparse_payload_parts(payload: &[u8], n_records: usize) -> (u64, u64, usize) {
        let at = 4 + 16 * n_records;
        let mask_lo = u64::from_le_bytes(payload[at..at + 8].try_into().unwrap());
        let mask_hi = u64::from_le_bytes(payload[at + 8..at + 16].try_into().unwrap());
        (mask_lo, mask_hi, payload.len() - at - 16)
    }

    #[tokio::test]
    async fn sparse_vision_repeat_inline_image_skips_encoder() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        let image = "data:image/png;base64,QUJD";

        // Turn 1: the inline image is new; dense submit, one encoder call.
        let mut p1 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let (text1, finish1) = drain_vision_gen(&mut gen1).await;
        assert_eq!(finish1, Finish::Stop);
        assert_eq!(text1, "a");
        assert_eq!(enc_calls.lock().unwrap().len(), 1, "turn 1 encodes the image once");
        assert_eq!(enc_calls.lock().unwrap()[0].as_array().unwrap().len(), 1);
        {
            let l = log.lock().unwrap();
            assert_eq!(l.submits.len(), 1);
            let flags = l.submits[0].flags;
            assert_ne!(flags & crate::protocol::FLAG_IMAGES, 0);
            assert_eq!(flags & crate::protocol::FLAG_IMAGES_SPARSE, 0, "turn 1 is dense");
        }

        // Turn 2: same image and prompt; metadata cache hits, no encoder call, sparse submit with no rows.
        let mut p2 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        let (text2, finish2) = drain_vision_gen(&mut gen2).await;
        assert_eq!(finish2, Finish::Stop);
        assert_eq!(text2, "a");
        assert_eq!(enc_calls.lock().unwrap().len(), 1, "turn 2 makes no encoder call");
        {
            let l = log.lock().unwrap();
            assert_eq!(l.submits.len(), 2);
            let s = &l.submits[1];
            assert_ne!(s.flags & crate::protocol::FLAG_IMAGES, 0);
            assert_ne!(s.flags & crate::protocol::FLAG_IMAGES_SPARSE, 0, "turn 2 is sparse");
            let payload = s.images.as_deref().expect("sparse images payload");
            let (lo, hi, row_bytes) = sparse_payload_parts(payload, 1);
            assert_eq!((lo, hi), (0, 0));
            assert_eq!(row_bytes, 0);
        }
        assert!(log.lock().unwrap().releases.is_empty());
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_append_new_image_encodes_only_new() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        let a = "data:image/png;base64,QUJD";
        let b = "data:image/png;base64,REVG";

        // Turn 1: image A is encoded and cached.
        let mut p1 = prepare(&app.cfg, &vision_request(&[a])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let (text1, finish1) = drain_vision_gen(&mut gen1).await;
        assert_eq!(finish1, Finish::Stop);
        assert_eq!(text1, "a");
        assert_eq!(enc_calls.lock().unwrap().len(), 1);
        assert_eq!(enc_calls.lock().unwrap()[0].as_array().unwrap().len(), 1);

        // Turn 2: A is reused and only the new B is encoded.
        let mut p2 = prepare(&app.cfg, &vision_request(&[a, b])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        let (text2, finish2) = drain_vision_gen(&mut gen2).await;
        assert_eq!(finish2, Finish::Stop);
        assert_eq!(text2, "a");
        let calls = enc_calls.lock().unwrap();
        assert_eq!(calls.len(), 2, "one encoder call for the new image");
        let second = calls[1].as_array().unwrap();
        assert_eq!(second.len(), 1, "the second encoder call carries only B");
        assert_eq!(second[0]["url"], b);
        drop(calls);
        {
            let l = log.lock().unwrap();
            assert_eq!(l.submits.len(), 2);
            let s = &l.submits[1];
            assert_ne!(s.flags & crate::protocol::FLAG_IMAGES, 0);
            assert_ne!(s.flags & crate::protocol::FLAG_IMAGES_SPARSE, 0);
            let payload = s.images.as_deref().expect("sparse images payload");
            let (lo, hi, row_bytes) = sparse_payload_parts(payload, 2);
            assert_eq!((lo, hi), (0b10, 0));
            assert_eq!(row_bytes, 3 * crate::vision::IMAGE_DIM * 2, "only B's rows are sent");
        }
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_need_images_retries_dense_transparently() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let first = tok.encode("x")[0];
        let second = tok.encode("b")[0];
        let third = tok.encode("c")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![first], DoneReason::Stop),
            ScriptReply::tokens(Vec::new(), DoneReason::NeedImages),
            ScriptReply::tokens(vec![second, third], DoneReason::Stop),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        let image = "data:image/png;base64,QUJD";

        // Turn 1: cache the inline image.
        let mut p1 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let (text1, finish1) = drain_vision_gen(&mut gen1).await;
        assert_eq!(finish1, Finish::Stop);
        assert_eq!(text1, "x");
        assert_eq!(enc_calls.lock().unwrap().len(), 1);

        // Turn 2: the sparse submit is answered NeedImages; dsfront retries dense transparently.
        let mut p2 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        let sid = gen2.session_id;
        let (text2, finish2) = drain_vision_gen(&mut gen2).await;
        assert_eq!(finish2, Finish::Stop);
        assert_eq!(text2, "bc", "all retry tokens stream cleanly");
        assert!(gen2.retry_images.is_none(), "retry state is cleared");
        assert!(gen2.done, "generation completed");
        assert_eq!(enc_calls.lock().unwrap().len(), 2, "turn 2 retried dense through the encoder");
        assert_eq!(enc_calls.lock().unwrap()[1].as_array().unwrap().len(), 1, "the dense retry carries the full record");
        {
            let l = log.lock().unwrap();
            assert_eq!(l.submits.len(), 3);
            assert_ne!(l.submits[1].flags & crate::protocol::FLAG_IMAGES_SPARSE, 0, "turn 2 starts sparse");
            assert_ne!(l.submits[2].flags & crate::protocol::FLAG_IMAGES, 0);
            assert_eq!(l.submits[2].flags & crate::protocol::FLAG_IMAGES_SPARSE, 0, "retry is dense");
            assert!(l.releases.is_empty(), "the retried session is committed, not released");
        }
        assert!(app.sessions.lock().unwrap().is_existing(sid, true), "image session committed cleanly");
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_http_url_not_cached_in_meta_cache() {
        let url = "http://example.com/a.png";
        let record = json!({"url": url});
        assert_eq!(crate::vision::inline_record_key(&record), None);
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        assert_eq!(app.image_meta_cache.lock().unwrap().len(), 0);

        let mut p = prepare(&app.cfg, &vision_request(&[url])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen = start_mut(&app, &mut p, pass).await.unwrap();
        let (text, finish) = drain_vision_gen(&mut gen).await;
        assert_eq!(finish, Finish::Stop);
        assert_eq!(text, "a");
        assert_eq!(enc_calls.lock().unwrap().len(), 1);
        assert_eq!(app.image_meta_cache.lock().unwrap().len(), 0, "an http URL is never meta-cached");
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_retry_cancel_unbusies_session_without_late_reaper() {
        let tok = vision_tokenizer();
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let (enc_addr, enc_calls, enc_handle) =
            spawn_fake_vision_encoder_inner(Some((2, entered.clone(), release.clone()))).await;
        let first = tok.encode("x")[0];
        let later = tok.encode("y")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![first], DoneReason::Stop),
            ScriptReply::tokens(Vec::new(), DoneReason::NeedImages),
            ScriptReply::delayed_tokens(vec![later], DoneReason::Stop, Duration::from_millis(120)),
        ])));
        let (sock, log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        let image = "data:image/png;base64,QUJD";

        // Turn 1 caches the image and commits an in-place image session.
        let mut p1 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let sid = gen1.session_id;
        let (text1, finish1) = drain_vision_gen(&mut gen1).await;
        assert_eq!((text1.as_str(), finish1), ("x", Finish::Stop));
        assert_eq!(enc_calls.lock().unwrap().len(), 1);

        // Turn 2: in-place sparse submit -> NeedImages -> dense retry pauses in vision::encode.
        let mut p2 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen2 = start_mut(&app, &mut p2, pass).await.unwrap();
        assert_eq!(gen2.session_id, sid, "turn 2 reuses the image session in place");
        {
            let mut out2 = Vec::new();
            let fut = gen2.next(&mut out2);
            tokio::pin!(fut);
            tokio::select! {
                _ = &mut fut => panic!("expected the retry encoder call to pause"),
                _ = entered.notified() => {}
            }
        }
        assert_eq!(enc_calls.lock().unwrap().len(), 2, "retry encoder call is in flight");
        // Client disconnects while the retry encoder call is pending.
        drop(gen2);
        assert_eq!(app.sessions.lock().unwrap().test_image_busy(sid), Some(false), "session is un-busied on cancel");
        release.notify_one();

        // A new request takes the same session in place; a late reaper must not clear its busy flag.
        let mut p3 = prepare(&app.cfg, &vision_request(&[image])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen3 = start_mut(&app, &mut p3, pass).await.unwrap();
        assert_eq!(gen3.session_id, sid, "new request acquires the same session in place");
        assert_eq!(app.sessions.lock().unwrap().test_image_busy(sid), Some(true));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            app.sessions.lock().unwrap().test_image_busy(sid),
            Some(true),
            "no late reaper clears the new request's busy flag"
        );
        let (text3, finish3) = drain_vision_gen(&mut gen3).await;
        assert_eq!((text3.as_str(), finish3), ("y", Finish::Stop));
        {
            let l = log.lock().unwrap();
            assert_eq!(l.submits.len(), 3);
            assert_eq!(l.submits[2].session_id, sid);
            assert_eq!(l.submits[2].base_session_id, 0);
            assert_ne!(l.submits[2].flags & crate::protocol::FLAG_IMAGES_SPARSE, 0);
        }
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_early_row_cap_rejects_without_encoder() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let token_id = tok.encode("a")[0];
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::from([
            ScriptReply::tokens(vec![token_id], DoneReason::Stop),
        ])));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        c.max_image_rows = 5;
        let app = App::new(c, tok.clone(), engine);
        let a = "data:image/png;base64,QUJD";
        let b = "data:image/png;base64,REVG";

        // Turn 1 caches A (3 rows) under the 5-row cap.
        let mut p1 = prepare(&app.cfg, &vision_request(&[a])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let mut gen1 = start_mut(&app, &mut p1, pass).await.unwrap();
        let (_, finish1) = drain_vision_gen(&mut gen1).await;
        assert_eq!(finish1, Finish::Stop);
        assert_eq!(enc_calls.lock().unwrap().len(), 1);

        // Turn 2: cached A (3 rows) + miss B (>= 3 rows) exceeds max_image_rows before encoding.
        let mut p2 = prepare(&app.cfg, &vision_request(&[a, b])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let err = start_mut(&app, &mut p2, pass).await.err().expect("row cap refusal");
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert!(err.2.contains("at most 5 image tokens per request"), "{}", err.2);
        assert_eq!(enc_calls.lock().unwrap().len(), 1, "no encoder call for the refused request");
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    async fn spawn_error_vision_encoder(header: Value) -> (String, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = tokio::spawn(async move {
            let Ok((mut s, _)) = listener.accept().await else { return };
            let mut n4 = [0u8; 4];
            if s.read_exact(&mut n4).await.is_err() {
                return;
            }
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            if s.read_exact(&mut body).await.is_err() {
                return;
            }
            let hdr = header.to_string().into_bytes();
            let _ = s.write_all(&(hdr.len() as u32).to_le_bytes()).await;
            let _ = s.write_all(&hdr).await;
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn sparse_vision_too_many_rows_preserves_lower_encoder_cap_when_no_cached_rows() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_handle) = spawn_error_vision_encoder(json!({
            "ok": false,
            "code": "too_many_rows",
            "error": "at most 5 image tokens per request; the first 2 of 2 images already take 6"
        }))
        .await;
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        c.max_image_rows = 100;
        let app = App::new(c, tok.clone(), engine);
        let a = "data:image/png;base64,QUJD";
        let b = "data:image/png;base64,REVG";

        let mut p = prepare(&app.cfg, &vision_request(&[a, b])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let err = start_mut(&app, &mut p, pass).await.err().expect("encoder cap refusal");
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
        assert_eq!(err.2, "at most 5 image tokens per request; the first 2 of 2 images already take 6");
        assert!(!err.2.contains("at most 100"), "lower encoder cap must not be rewritten: {}", err.2);
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn sparse_vision_need_extra_mismatch_evicts_all_extra_keys() {
        let tok = vision_tokenizer();
        let (enc_addr, enc_calls, enc_handle) = spawn_fake_vision_encoder().await;
        let replies = Arc::new(Mutex::new(std::collections::VecDeque::new()));
        let (sock, _log, eng_handle) = spawn_script_engine(tok.clone(), 8192, replies).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let mut c = cfg();
        c.vision_addr = Some(enc_addr);
        let app = App::new(c, tok.clone(), engine);
        let a = "data:image/png;base64,QUJD";
        let b = "data:image/png;base64,REVG";
        let rec_a = json!({"type": "image", "url": a});
        let rec_b = json!({"type": "image", "url": b});
        let key_a = crate::vision::inline_record_key(&rec_a).expect("inline key A");
        let key_b = crate::vision::inline_record_key(&rec_b).expect("inline key B");
        let hash_a = vision_image_hash(&rec_a);
        let hash_b = vision_image_hash(&rec_b);
        {
            let mut cache = app.image_meta_cache.lock().unwrap();
            cache.insert(key_a, 3, hash_a);
            cache.insert(key_b, 3, hash_b ^ 1);
            assert_eq!(cache.len(), 2);
        }

        let mut p = prepare(&app.cfg, &vision_request(&[a, b])).unwrap();
        let pass = app.gate.enter(&app.engine).await.unwrap();
        let err = start_mut(&app, &mut p, pass).await.err().expect("cached metadata mismatch");
        assert_eq!(err.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.2, "image encoder: cached metadata mismatch");
        assert_eq!(enc_calls.lock().unwrap().len(), 1, "one extra encoder call");
        let mut cache = app.image_meta_cache.lock().unwrap();
        assert_eq!(cache.get(&key_a), None, "key A evicted on mismatch");
        assert_eq!(cache.get(&key_b), None, "key B evicted on mismatch");
        assert_eq!(cache.len(), 0);
        drop(cache);
        eng_handle.abort();
        enc_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

}
