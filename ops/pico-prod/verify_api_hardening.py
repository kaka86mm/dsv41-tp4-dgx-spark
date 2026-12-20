#!/usr/bin/env python3
"""Live 4-node GPU end-to-end verification for all dsfront API hardening fixes."""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
M_BASE = "deepseek-v4.1-flash"
M_GLP = "deepseek-v4.1-flash-weightless"


def req_raw(method, path, body=None, headers=None, timeout=120):
    h = dict(headers or {})
    data = None
    if body is not None:
        h.setdefault("Content-Type", "application/json")
        data = json.dumps(body).encode()
    r = urllib.request.Request(f"{BASE}{path}", data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8", "replace")


def req_sse(path, body, headers=None, timeout=120):
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    r = urllib.request.Request(f"{BASE}{path}", data=json.dumps(body).encode(), headers=h, method="POST")
    events = []
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        assert resp.status == 200, resp.status
        cur_event = None
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:"):
                d = line[5:].strip()
                events.append((cur_event, d))
                cur_event = None
    return events


def list_models():
    st, _, txt = req_raw("GET", "/v1/models")
    assert st == 200, (st, txt)
    return [x["id"] for x in json.loads(txt).get("data", [])]


def test_cors_and_errors():
    # 1. CORS preflight echoes x-stainless-* and sets Max-Age
    st, hdrs, _ = req_raw(
        "OPTIONS", "/v1/chat/completions",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization, x-stainless-os, anthropic-dangerous-direct-browser-access",
        },
    )
    hl = {k.lower(): v for k, v in hdrs.items()}
    assert st in (200, 204), st
    assert "x-stainless-os" in hl.get("access-control-allow-headers", "").lower(), hl
    assert hl.get("access-control-max-age") == "86400", hl
    print("[PASS] CORS preflight echoes x-stainless-* + Max-Age=86400")

    # 2. String error.code (NOT int) + JSON 404
    st, _, txt = req_raw("GET", "/v1/models/does-not-exist")
    assert st == 404, st
    j = json.loads(txt)
    assert isinstance(j["error"]["code"], str) or j["error"]["code"] is None, j
    st2, _, txt2 = req_raw("GET", "/v1/no-such-route")
    assert st2 == 404, st2
    j2 = json.loads(txt2)
    assert "error" in j2 and not isinstance(j2["error"].get("code"), int), j2
    print(f"[PASS] JSON 404 & string error.code: {j['error']['code']!r}")


def test_openai_chat_and_1214_reuse():
    # 1. prefix: true assistant continuation under thinking mode
    st, _, txt = req_raw("POST", "/v1/chat/completions", {
        "model": M_BASE, "temperature": 0.0, "max_tokens": 32,
        "chat_template_kwargs": {"thinking": True},
        "messages": [
            {"role": "user", "content": "Complete the JSON object with key 'ok' set to true."},
            {"role": "assistant", "content": "{\"ok\": ", "prefix": True},
        ],
    })
    assert st == 200, (st, txt)
    d = json.loads(txt)
    msg = d["choices"][0]["message"]
    assert msg.get("content"), f"prefix continuation leaked to reasoning: {msg}"
    print(f"[PASS] prefix:true continuation -> content={msg['content']!r} reasoning={msg.get('reasoning_content')!r}")

    # 2. Incremental tool-call streaming (multiple arguments chunks -> valid JSON)
    evs = req_sse("/v1/chat/completions", {
        "model": M_BASE, "temperature": 0.0, "max_tokens": 256, "stream": True,
        "chat_template_kwargs": {"thinking": False},
        "tools": [{
            "type": "function",
            "function": {
                "name": "write_note",
                "description": "Write a note with title and body",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["title", "body"],
                },
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": "write_note"}},
        "messages": [{"role": "user", "content": "Call write_note with title='Test' and body='Hello streaming world from Blackwell!'"}],
    })
    arg_chunks = []
    saw_name = None
    for _, data in evs:
        if data == "[DONE]":
            continue
        obj = json.loads(data)
        for ch in obj.get("choices", []):
            for tc in ch.get("delta", {}).get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name"):
                    saw_name = fn["name"]
                if fn.get("arguments"):
                    arg_chunks.append(fn["arguments"])
    full_args = "".join(arg_chunks)
    parsed = json.loads(full_args)
    assert saw_name == "write_note" and parsed.get("title") == "Test", (saw_name, arg_chunks)
    print(f"[PASS] OpenAI incremental tool streaming: name={saw_name}, chunks={len(arg_chunks)}, args={parsed}")

    # 3. V41_1214 multi-turn KV prefix cache reuse (Turn 1 -> Turn 2 with model's generated text!)
    sys_p = f"KV_REUSE_1214_{int(time.time()*1000)} " + ("You are a concise, precise systems engineer. " * 40)
    st1, _, t1 = req_raw("POST", "/v1/chat/completions", {
        "model": M_BASE, "temperature": 0.0, "max_tokens": 64,
        "chat_template_kwargs": {"thinking": False},
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "Name three Linux memory management syscalls in one short sentence."},
        ],
    })
    assert st1 == 200, (st1, t1)
    r1 = json.loads(t1)
    reply1 = r1["choices"][0]["message"]["content"]
    st2, _, t2 = req_raw("POST", "/v1/chat/completions", {
        "model": M_BASE, "temperature": 0.0, "max_tokens": 48,
        "chat_template_kwargs": {"thinking": False},
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "Name three Linux memory management syscalls in one short sentence."},
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": "Now briefly explain the first one."},
        ],
    })
    assert st2 == 200, (st2, t2)
    r2 = json.loads(t2)
    cached2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
    pt2 = r2["usage"]["prompt_tokens"]
    assert cached2 > 300, f"Expected V41_1214 multi-turn cache hit > 300, got cached={cached2}/{pt2}"
    print(f"[PASS] V41_1214 multi-turn KV reuse: cached={cached2}/{pt2} ({100.0*cached2/pt2:.1f}%)")


def test_completions():
    # 1. OOB token ID -> 400; best_of=2 -> 400
    st, _, _ = req_raw("POST", "/v1/completions", {"model": M_BASE, "prompt": [1, 9999999], "max_tokens": 8})
    assert st == 400, st
    st2, _, _ = req_raw("POST", "/v1/completions", {"model": M_BASE, "prompt": "hi", "best_of": 2, "max_tokens": 8})
    assert st2 == 400, st2
    # 2. logprobs: 0 returns non-null chosen logprobs
    st3, _, t3 = req_raw("POST", "/v1/completions", {"model": M_BASE, "prompt": "2+2=", "max_tokens": 8, "temperature": 0, "logprobs": 0})
    assert st3 == 200, (st3, t3)
    d3 = json.loads(t3)
    assert d3["choices"][0]["logprobs"] is not None and len(d3["choices"][0]["logprobs"]["tokens"]) > 0, d3
    # 3. Streaming suffix emitted
    evs = req_sse("/v1/completions", {"model": M_BASE, "prompt": "Say hi:", "max_tokens": 8, "temperature": 0, "stream": True, "suffix": "<<<SFX>>>"})
    txt = "".join(json.loads(d)["choices"][0]["text"] for _, d in evs if d != "[DONE]" and json.loads(d).get("choices"))
    assert txt.endswith("<<<SFX>>>"), f"suffix missing in stream: {txt!r}"
    print(f"[PASS] /v1/completions: OOB/best_of 400, logprobs:0 OK, stream suffix={txt[-16:]!r}")


def test_anthropic_claude_code():
    hdrs = {"anthropic-version": "2023-06-01"}
    # 1. adaptive thinking + output_config.effort + non-empty signature + stop_sequence
    st, _, txt = req_raw("POST", "/v1/messages", {
        "model": M_BASE, "max_tokens": 256, "temperature": 0.0,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
        "stop_sequences": ["STOP_NOW"],
        "messages": [{"role": "user", "content": "Output the exact string: ALPHA STOP_NOW BETA"}],
    }, headers=hdrs)
    assert st == 200, (st, txt)
    d = json.loads(txt)
    tblocks = [b for b in d["content"] if b["type"] == "thinking"]
    assert tblocks and len(tblocks[0].get("signature", "")) > 0, f"missing thinking signature: {d}"
    assert d["stop_reason"] == "stop_sequence" and d["stop_sequence"] == "STOP_NOW", d
    print(f"[PASS] Anthropic non-stream: adaptive thinking sig={tblocks[0]['signature'][:16]}..., stop_reason={d['stop_reason']} seq={d['stop_sequence']!r}")

    # 2. Streaming signature_delta + incremental input_json_delta
    evs = req_sse("/v1/messages", {
        "model": M_BASE, "max_tokens": 256, "temperature": 0.0, "stream": True,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"},
        "tools": [{
            "name": "mcp::read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }],
        "tool_choice": {"type": "tool", "name": "mcp::read_file"},
        "messages": [{"role": "user", "content": "Read /etc/hostname"}],
    }, headers=hdrs)
    saw_sig = False
    tool_name = None
    json_deltas = []
    for ev_name, data in evs:
        obj = json.loads(data)
        t = obj.get("type")
        if t == "content_block_start" and obj["content_block"]["type"] == "tool_use":
            tool_name = obj["content_block"]["name"]
        elif t == "content_block_delta":
            dt = obj["delta"]["type"]
            if dt == "signature_delta" and len(obj["delta"].get("signature", "")) > 0:
                saw_sig = True
            elif dt == "input_json_delta":
                json_deltas.append(obj["delta"]["partial_json"])
    assert saw_sig, "missing signature_delta in Anthropic stream"
    assert tool_name == "mcp::read_file", f"namespace stripped: {tool_name!r}"
    parsed = json.loads("".join(json_deltas))
    assert parsed.get("path") == "/etc/hostname", parsed
    print(f"[PASS] Anthropic stream: signature_delta=True, verbatim tool={tool_name!r}, input_json_delta chunks={len(json_deltas)} args={parsed}")


def test_responses_codex():
    # 1. Codex custom tool (apply_patch) + echo fields + previous_response_id
    st, _, txt = req_raw("POST", "/v1/responses", {
        "model": M_BASE, "max_output_tokens": 256, "temperature": 0.0,
        "instructions": "Always invoke apply_patch when asked to edit a file.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified patch string to edit files.",
        }],
        "tool_choice": {"type": "custom", "name": "apply_patch"},
        "metadata": {"client": "codex-verify"},
        "input": "Call apply_patch with input '*** Begin Patch\n*** End Patch'",
    })
    assert st == 200, (st, txt)
    d = json.loads(txt)
    assert d.get("metadata") == {"client": "codex-verify"}, d
    custom_items = [x for x in d["output"] if x.get("type") == "custom_tool_call"]
    assert custom_items and custom_items[0]["name"] == "apply_patch", d["output"]
    print(f"[PASS] Responses Codex custom tool: name={custom_items[0]['name']} input={custom_items[0]['input']!r}")

    # 2. previous_response_id stateful turn + unknown ID -> 400
    st1, _, t1 = req_raw("POST", "/v1/responses", {
        "model": M_BASE, "max_output_tokens": 64, "temperature": 0.0,
        "input": "Remember this secret code: ZEBRA-7749. Reply OK.",
    })
    assert st1 == 200, (st1, t1)
    r1 = json.loads(t1)
    st2, _, t2 = req_raw("POST", "/v1/responses", {
        "model": M_BASE, "max_output_tokens": 64, "temperature": 0.0,
        "previous_response_id": r1["id"],
        "input": "What secret code did I just ask you to remember?",
    })
    assert st2 == 200, (st2, t2)
    r2 = json.loads(t2)
    out_txt = " ".join(p.get("text", "") for it in r2["output"] if it.get("type") == "message" for p in it.get("content", []))
    assert "ZEBRA-7749" in out_txt, out_txt
    st3, _, _ = req_raw("POST", "/v1/responses", {
        "model": M_BASE, "max_output_tokens": 16,
        "previous_response_id": "resp_nonexistent_999",
        "input": "hi",
    })
    assert st3 == 400, st3
    print(f"[PASS] Responses previous_response_id: recalled ZEBRA-7749, unknown id -> 400")

    # 3. GLP model still works on /v1/responses (when GLP is armed)
    if M_GLP in list_models():
        st4, _, t4 = req_raw("POST", "/v1/responses", {
            "model": M_GLP, "max_output_tokens": 24, "temperature": 0.0, "input": "Reply with: GLP_RESP_OK",
        })
        assert st4 == 200 and json.loads(t4)["model"] == M_GLP, (st4, t4)
        print(f"[PASS] Responses GLP model echo verified: {M_GLP}")
    else:
        print(f"[SKIP] Responses GLP model not armed ({M_GLP}); set GLP_FILE to enable")


if __name__ == "__main__":
    test_cors_and_errors()
    test_openai_chat_and_1214_reuse()
    test_completions()
    test_anthropic_claude_code()
    test_responses_codex()
    print("=== ALL LIVE API HARDENING CHECKS PASSED ===")
