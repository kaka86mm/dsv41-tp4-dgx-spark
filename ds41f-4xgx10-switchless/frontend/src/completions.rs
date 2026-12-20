//! OpenAI legacy text completions: `POST /v1/completions` (streaming and not).
//!
//! Unlike chat completions, the output is returned raw: the prompt is tokenised directly (with BOS
//! prepended when missing), the engine is driven through the same `Gen` loop, and the decoded tokens are
//! emitted without the chat `StreamParser` (no `<think>` stripping and no DSML tool-call parsing).

use crate::encoding::{Delta, ThinkingMode};
use crate::gate::RETRY_AFTER_S;
use crate::server::{
    bad_request, check_auth, dump, error, field_or_extra, now_secs, parse_strict_bool, refused, resolve_model_glp,
    sse_send, start_mut, stream_include_usage, App, Gen, Prepared, TokenLogprob, KEEP_ALIVE,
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

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

fn legacy_logprobs(lps: &[TokenLogprob], base_offset: usize) -> Value {
    let mut tokens = Vec::with_capacity(lps.len());
    let mut token_logprobs = Vec::with_capacity(lps.len());
    let mut top_logprobs = Vec::with_capacity(lps.len());
    let mut text_offset = Vec::with_capacity(lps.len());
    let mut off = base_offset;
    for lp in lps {
        tokens.push(lp.token.clone());
        token_logprobs.push(lp.logprob);
        let mut m = Map::new();
        for (tok, val, _) in &lp.top_logprobs {
            m.insert(tok.clone(), json!(val));
        }
        top_logprobs.push(Value::Object(m));
        text_offset.push(off);
        off += lp.char_count;
    }
    json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

fn completions_usage(usage: &crate::server::Usage) -> Value {
    json!({
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.completion,
        "total_tokens": usage.prompt + usage.completion,
        "prompt_tokens_details": {"cached_tokens": usage.cached},
    })
}

pub(crate) async fn completions(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&app, &headers) {
        return r;
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    drop(body);
    let Some(r) = req.as_object() else { return bad_request("the request body must be a JSON object") };
    let extra = r.get("extra_body").and_then(Value::as_object);
    let (resp_model, is_glp) = match resolve_model_glp(&app.cfg, r.get("model").and_then(Value::as_str)) {
        Ok(v) => v,
        Err(e) => return e.response(),
    };

    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return bad_request("only n = 1 is supported");
        }
    }
    if let Some(b) = r.get("best_of").filter(|v| !v.is_null()) {
        if num_i64(b) != Some(1) {
            return bad_request("only best_of = 1 is supported");
        }
    }

    let Some(prompt_val) = r.get("prompt") else { return bad_request("prompt is required") };
    let vocab = app.tok.vocab_size() as i64;
    let mut prompt_text: Option<String> = None;
    let mut token_ids: Option<Vec<u32>> = None;
    match prompt_val {
        Value::String(s) => prompt_text = Some(s.clone()),
        Value::Array(a) => {
            if a.is_empty() {
                return bad_request("prompt must not be empty");
            }
            if a.iter().all(Value::is_string) {
                if a.len() > 1 {
                    return bad_request("batched prompt arrays (len > 1) are not supported; send one prompt per request");
                }
                prompt_text = Some(a[0].as_str().unwrap().to_string());
            } else if a.iter().all(|v| num_i64(v).is_some()) {
                let mut ids = Vec::with_capacity(a.len());
                for v in a {
                    let n = num_i64(v).unwrap();
                    if !(0..=u32::MAX as i64).contains(&n) {
                        return bad_request("prompt token IDs must be non-negative integers");
                    }
                    if n >= vocab {
                        return bad_request(format!("prompt token ID {n} is out of range: the vocabulary has {vocab} tokens (0 to {})", vocab - 1));
                    }
                    ids.push(n as u32);
                }
                token_ids = Some(ids);
            } else if a.iter().all(Value::is_array) {
                if a.len() > 1 {
                    return bad_request("batched prompt arrays (len > 1) are not supported; send one prompt per request");
                }
                let inner = a[0].as_array().unwrap();
                if inner.is_empty() {
                    return bad_request("prompt must not be empty");
                }
                let mut ids = Vec::with_capacity(inner.len());
                for v in inner {
                    let Some(n) = num_i64(v) else {
                        return bad_request("prompt token IDs must be non-negative integers");
                    };
                    if !(0..=u32::MAX as i64).contains(&n) {
                        return bad_request("prompt token IDs must be non-negative integers");
                    }
                    if n >= vocab {
                        return bad_request(format!("prompt token ID {n} is out of range: the vocabulary has {vocab} tokens (0 to {})", vocab - 1));
                    }
                    ids.push(n as u32);
                }
                token_ids = Some(ids);
            } else if a.iter().any(Value::is_string) {
                return bad_request("batched prompt arrays (len > 1) are not supported; send one prompt per request");
            } else {
                return bad_request("prompt must be a string or an array of token IDs");
            }
        }
        _ => return bad_request("prompt must be a string or an array of token IDs"),
    }

    let add_special_tokens = match r.get("add_special_tokens").filter(|v| !v.is_null()) {
        None => prompt_text.is_some(),
        Some(Value::Bool(b)) => *b,
        Some(_) => return bad_request("add_special_tokens must be a boolean"),
    };
    let had_text_prompt = prompt_text.is_some();
    let (mut echo_prompt, mut ids) = if let Some(text) = prompt_text {
        let ids = {
            let (tok, threads, text2) = (app.tok.clone(), app.cfg.tokenize_threads, text.clone());
            let _permit = match app.tokenize_sem.acquire().await {
                Ok(p) => p,
                Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
            };
            match tokio::task::spawn_blocking(move || tok.encode_parallel(&text2, threads)).await {
                Ok(ids) => ids,
                Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
            }
        };
        (text, ids)
    } else {
        (String::new(), token_ids.unwrap())
    };
    let bos = app.tok.token_id(crate::encoding::BOS).unwrap_or(0);
    let inserted_bos = add_special_tokens && ids.first() != Some(&bos);
    if inserted_bos {
        ids.insert(0, bos);
    }
    if ids.is_empty() {
        return bad_request("prompt must not be empty");
    }
    // Decode the final prompt ids once (for session matching, and for echo of raw token-id prompts).
    let decoded = {
        let (tok, ids_for_decode) = (app.tok.clone(), ids.clone());
        let _permit = match app.tokenize_sem.acquire().await {
            Ok(p) => p,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        };
        match tokio::task::spawn_blocking(move || tok.decode(&ids_for_decode)).await {
            Ok(text) => text,
            Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()),
        }
    };
    if !had_text_prompt {
        let bos_text = String::from_utf8_lossy(app.tok.token_bytes(bos));
        echo_prompt = if inserted_bos && decoded.starts_with(bos_text.as_ref()) {
            decoded[bos_text.len()..].to_string()
        } else {
            decoded.clone()
        };
    }
    let prompt_text_for_session = decoded;

    let max_tokens = match r.get("max_tokens").filter(|v| !v.is_null()) {
        None => app.cfg.default_max_tokens.min(app.cfg.max_tokens_cap),
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(app.cfg.max_tokens_cap as u64) as u32,
            _ => return bad_request("max_tokens must be a positive integer"),
        },
    };
    let fnum = |k: &str| {
        field_or_extra(r, extra, k)
            .map(|v| num_f64(v).ok_or(format!("{k} must be a number")))
            .transpose()
    };
    let mut temperature = match fnum("temperature") {
        Ok(v) => v.map_or(app.cfg.default_temperature, |t| t as f32),
        Err(e) => return bad_request(e),
    };
    let mut top_p = match fnum("top_p") {
        Ok(v) => v.map_or(app.cfg.default_top_p, |t| t as f32),
        Err(e) => return bad_request(e),
    };
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return bad_request("temperature must be >= 0 and top_p in [0, 1]");
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = match fnum("top_k") {
        Ok(v) => v.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 }),
        Err(e) => return bad_request(e),
    };
    let seed = match field_or_extra(r, extra, "seed") {
        None => None,
        Some(v) => match num_i64(v) {
            Some(s) => Some(s as u64),
            None => return bad_request("seed must be an integer"),
        },
    };
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => match a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>() {
            Ok(v) => v,
            Err(e) => return bad_request(e),
        },
        _ => return bad_request("stop must be a string or a list of strings"),
    };
    if stops.len() > 16 {
        return bad_request("at most 16 stop sequences are supported");
    }
    for st in &stops {
        if st.len() > 256 {
            return bad_request("each stop sequence must be at most 256 bytes");
        }
    }
    let ignore_eos = match parse_strict_bool(field_or_extra(r, extra, "ignore_eos"), "ignore_eos") {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let stop_ids: Vec<u32> = match field_or_extra(r, extra, "stop_token_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            let mut ids = Vec::with_capacity(a.len());
            for v in a {
                let Some(n) = num_i64(v) else {
                    return bad_request("stop_token_ids must be an array of non-negative integers");
                };
                if !(0..=u32::MAX as i64).contains(&n) {
                    return bad_request("stop_token_ids must be an array of non-negative integers");
                }
                if n >= vocab {
                    return bad_request(format!(
                        "stop_token_id {n} is out of range: the vocabulary has {vocab} tokens (0 to {})",
                        vocab - 1
                    ));
                }
                ids.push(n as u32);
            }
            ids
        }
        Some(_) => return bad_request("stop_token_ids must be an array of non-negative integers"),
    };
    let max_stop_ids = 32 - usize::from(!ignore_eos);
    if stop_ids.len() > max_stop_ids {
        return bad_request(format!(
            "too many stop_token_ids: at most {max_stop_ids} are allowed (the engine accepts 32 stop ids including EOS)"
        ));
    }
    let echo = match parse_strict_bool(r.get("echo"), "echo") {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let suffix = match r.get("suffix").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return bad_request("suffix must be a string"),
    };
    let (want_logprobs, top_logprobs) = match r.get("logprobs") {
        None | Some(Value::Null) => (false, 0),
        Some(Value::Bool(b)) => {
            if *b {
                (true, 1)
            } else {
                (false, 0)
            }
        }
        Some(v) => match num_i64(v) {
            Some(n) if (0..=5).contains(&n) => (true, n as u32),
            _ => return bad_request("logprobs must be a boolean or an integer from 0 to 5"),
        },
    };
    let stream = match parse_strict_bool(r.get("stream"), "stream") {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };
    let include_usage = match stream_include_usage(r) {
        Ok(b) => b,
        Err(e) => return bad_request(e),
    };

    let p = Prepared {
        exact: false,
        prompt: prompt_text_for_session,
        special_spans: None,
        mode: ThinkingMode::Chat,
        tools: false,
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
        logprobs: want_logprobs,
        top_logprobs,
        images: Vec::new(),
        rows_held: None,
        prediction: Vec::new(),
        raw: true,
        prompt_ids: Some(ids),
        model: resp_model,
        glp: is_glp,
    };
    let req_for_dump = if app.cfg.dump_dir.is_some() { req } else { Value::Null };

    let mut p = p;
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return completions_stream(app, p, req_for_dump, None, echo_prompt, echo, suffix);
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
        return completions_stream(app, p, req_for_dump, Some(gen), echo_prompt, echo, suffix);
    }
    let mut gen = match start_mut(&app, &mut p, pass).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req_for_dump, &p, &gen);
    let id = format!("cmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = p.model.clone();
    let mut text = String::new();
    let mut all_lps: Vec<TokenLogprob> = Vec::new();
    let mut out = Vec::new();
    let (finish, usage) = loop {
        let end = gen.next(&mut out).await;
        all_lps.extend(gen.take_logprobs());
        for d in out.drain(..) {
            if let Delta::Content(s) = d {
                text.push_str(&s);
            }
        }
        match end {
            None => continue,
            Some(Ok(x)) => break x,
            Some(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e),
        }
    };
    let mut full = String::new();
    if echo {
        full.push_str(&echo_prompt);
    }
    full.push_str(&text);
    if let Some(suf) = &suffix {
        full.push_str(suf);
    }
    let lp_val = if want_logprobs {
        legacy_logprobs(&all_lps, if echo { echo_prompt.chars().count() } else { 0 })
    } else {
        Value::Null
    };
    let body = json!({
        "id": id, "object": "text_completion", "created": created, "model": model,
        "choices": [{"index": 0, "text": full, "logprobs": lp_val, "finish_reason": finish.as_str()}],
        "usage": completions_usage(&usage),
    });
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

fn completions_stream(app: Arc<App>, p: Prepared, req: Value, started: Option<Gen>, echo_prompt: String, echo: bool, suffix: Option<String>) -> Response {
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let mut p = p;
        let last = |e: crate::server::ApiError| {
            let tx = tx.clone();
            async move {
                let _ = sse_send(&tx, Event::default().data(e.json().to_string())).await;
                let _ = sse_send(&tx, Event::default().data("[DONE]")).await;
            }
        };
        let mut gen = match started {
            Some(gen) => gen,
            None => {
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
                        _ = tx.closed() => return,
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
        let id = format!("cmpl-{}", app.random_hex(24));
        let created = now_secs();
        let model = p.model.clone();
        let chunk = |text: String, logprobs: Value, finish: Option<&str>| {
            json!({"id": id, "object": "text_completion", "created": created, "model": model,
                   "choices": [{"index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish}]})
        };
        let send = |v: Value| sse_send(&tx, Event::default().data(v.to_string()));
        let mut offset = if echo { echo_prompt.chars().count() } else { 0 };
        if echo && !send(chunk(echo_prompt, Value::Null, None)).await {
            return;
        }
        let mut out = Vec::new();
        let mut pending_lps: Vec<TokenLogprob> = Vec::new();
        loop {
            let end = tokio::select! {
                biased;
                _ = tx.closed() => return,
                r = gen.next(&mut out) => r,
            };
            pending_lps.extend(gen.take_logprobs());
            // Coalesce consecutive raw content deltas from a speculative batch into one chunk.
            let mut text = String::new();
            for d in out.drain(..) {
                if let Delta::Content(s) = d {
                    text.push_str(&s);
                }
            }
            if !text.is_empty() {
                let lp = if p.logprobs && !pending_lps.is_empty() {
                    let used = std::mem::take(&mut pending_lps);
                    let v = legacy_logprobs(&used, offset);
                    offset += used.iter().map(|x| x.char_count).sum::<usize>();
                    v
                } else {
                    Value::Null
                };
                if !send(chunk(text, lp, None)).await {
                    return;
                }
            }
            match end {
                None => continue,
                Some(Ok((finish, usage))) => {
                    if p.logprobs && !pending_lps.is_empty() {
                        let used = std::mem::take(&mut pending_lps);
                        let v = legacy_logprobs(&used, offset);
                        if !send(chunk(String::new(), v, None)).await {
                            return;
                        }
                    }
                    if let Some(suf) = suffix.as_ref().filter(|s| !s.is_empty()) {
                        if !send(chunk(suf.clone(), Value::Null, None)).await {
                            return;
                        }
                    }
                    let _ = send(chunk(String::new(), Value::Null, Some(finish.as_str()))).await;
                    if p.include_usage {
                        let _ = send(json!({"id": id, "object": "text_completion", "created": created,
                                            "model": model, "choices": [], "usage": completions_usage(&usage)}))
                        .await;
                    }
                    break;
                }
                Some(Err(e)) => {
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
mod tests {
    use super::*;
    use crate::server::tests::{cfg, http_req, serve_app, spawn_mock, synthetic_tokenizer};
    use std::time::Duration;

    #[tokio::test]
    async fn completions_rejects_bad_stop_stop_ids_and_strict_booleans() {
        let tok = synthetic_tokenizer();
        let (sock, mock_handle) = spawn_mock(tok.clone()).await;
        let engine = crate::engine::EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(5)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let srv = serve_app(app).await;
        let hdr = [("Content-Type", "application/json")];
        for extra in [
            json!({"stop": (vec!["x"; 17])}),
            json!({"stop": "x".repeat(257)}),
            json!({"stop_token_ids": (vec![0u32; 32])}),
            json!({"stop_token_ids": [-1]}),
            json!({"stop_token_ids": [999999]}),
            json!({"stream": "false"}),
            json!({"echo": "false"}),
            json!({"ignore_eos": "false"}),
            json!({"stream_options": {"include_usage": "false"}}),
        ] {
            let mut body = json!({"prompt": "hi"});
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let (st, _, resp) = http_req(srv.addr, "POST", "/v1/completions", &hdr, Some(&body.to_string())).await;
            assert_eq!(st, 400, "{extra}: {resp}");
        }
        let (st, _, resp) = http_req(
            srv.addr,
            "POST",
            "/v1/completions",
            &hdr,
            Some(&json!({"prompt": "", "add_special_tokens": false}).to_string()),
        )
        .await;
        assert_eq!(st, 400, "empty prompt: {resp}");
        let (st, _, resp) = http_req(
            srv.addr,
            "POST",
            "/v1/completions",
            &hdr,
            Some(&json!({"prompt": [[10, 11]], "max_tokens": 4}).to_string()),
        )
        .await;
        assert_eq!(st, 200, "nested single prompt: {resp}");
        mock_handle.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn legacy_logprobs_text_offset_counts_unicode_scalars() {
        let lp = |token: &str| TokenLogprob {
            token: token.to_string(),
            logprob: -0.5,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: Vec::new(),
            char_count: token.chars().count(),
        };
        let lps = vec![lp("你"), lp("好"), lp("!")];
        let v = legacy_logprobs(&lps, 2);
        assert_eq!(v["text_offset"], json!([2, 3, 4]));
    }
}
