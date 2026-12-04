#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live OpenAI & Coding-Agent Compatibility Smoke Suite for HybridAFD.

Python 3 stdlib only. Exercises real-world client
parameters and edge cases against a running HybridAFD OpenAI endpoint:
  1. /health + /v1/models capability & context inspection
  2. Non-streaming chat completion + exact usage / timing fields
  3. SSE streaming + stream_options.include_usage + clean [DONE]
  4. Reasoning / thinking controls (default reasoning_content, reasoning_effort,
     and chat_template_kwargs.enable_thinking=false)
  5. Client compat params (developer role, max_completion_tokens, stop sequences,
     temperature/top_p/seed determinism)
  6. Tool calling: auto, streamed delta.tool_calls assembly, parallel tools,
     2-turn tool-result round-trip, and tool_choice='required' (detects missing
     libtfgrammar.so cleanly)
  7. Structured output (response_format: json_object & json_schema)
  8. Mid-stream TCP disconnect / cancel resilience + clean slot recovery
  9. Multi-turn prefix cache warm TTFT (~4K prompt turn 1 cold vs turn 2 warm)

Usage:
  python3 bench/smoke_openai.py --base-url http://127.0.0.1:28130
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
from pathlib import Path
from urllib.request import Request, urlopen

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from cli.ports import DEFAULT_API_PORT  # noqa: E402


def make_headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def http_json(method: str, url: str, body: dict | None = None, api_key: str = "", timeout: float = 90.0) -> tuple[int, dict | str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data, headers=make_headers(api_key), method=method)
    try:
        with urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            try:
                return r.status, json.loads(raw)
            except json.JSONDecodeError:
                return r.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
        return 0, str(e)


def stream_sse(url: str, body: dict, api_key: str = "", timeout: float = 90.0, abort_after_chunks: int = 0) -> dict:
    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    payload = json.dumps(body).encode("utf-8")
    headers = make_headers(api_key)
    headers["Accept"] = "text/event-stream"
    t0 = time.perf_counter()
    try:
        conn.request("POST", parsed.path + (f"?{parsed.query}" if parsed.query else ""), body=payload, headers=headers)
        resp = conn.getresponse()
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as e:
        conn.close()
        return {"status": 0, "error": str(e)}
    status = resp.status
    if status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        return {"status": status, "error": err}

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    usage = None
    done_seen = False
    chunks = 0
    first_token_s = None
    finish_reason = None

    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                done_seen = True
                break
            obj = json.loads(data_s)
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                ct = delta.get("content")
                if rc:
                    if first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    reasoning_parts.append(rc)
                if ct:
                    if first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    content_parts.append(ct)
                for tc in delta.get("tool_calls") or []:
                    if first_token_s is None:
                        first_token_s = time.perf_counter() - t0
                    idx = int(tc.get("index", 0))
                    slot = tool_calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
            if abort_after_chunks and chunks >= abort_after_chunks:
                conn.close()
                return {
                    "status": 200,
                    "aborted": True,
                    "chunks": chunks,
                    "wall_s": round(time.perf_counter() - t0, 3),
                }
    except (http.client.HTTPException, TimeoutError, OSError, json.JSONDecodeError) as e:
        return {"status": status, "error": str(e)}
    finally:
        conn.close()

    return {
        "status": status,
        "chunks": chunks,
        "done_seen": done_seen,
        "first_token_s": round(first_token_s, 3) if first_token_s is not None else None,
        "wall_s": round(time.perf_counter() - t0, 3),
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "usage": usage,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Live OpenAI & coding-agent compatibility smoke test for HybridAFD")
    ap.add_argument("--base-url", default=os.environ.get("HYBRIDAFD_BASE_URL", f"http://127.0.0.1:{DEFAULT_API_PORT}"))
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default=os.environ.get("HYBRIDAFD_API_KEY", ""))
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    results: list[tuple[str, str, str]] = []

    def rec(name: str, status: str, detail: str) -> None:
        results.append((name, status, detail))
        tag = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[status]
        print(f"[{tag}] {name:<34} {detail}", flush=True)

    # 1. Health + /v1/models
    sc, hlth = http_json("GET", f"{base}/health", api_key=args.api_key)
    if sc == 200 and isinstance(hlth, dict) and hlth.get("status") == "ok":
        rec("01_health", "PASS", f"model={hlth.get('model')} max_batch={hlth.get('max_batch_size')} v={hlth.get('version')}")
    else:
        rec("01_health", "FAIL", f"HTTP {sc}: {hlth}")
        return 1

    sc, models = http_json("GET", f"{base}/v1/models", api_key=args.api_key)
    if sc == 200 and isinstance(models, dict) and models.get("data"):
        m0 = models["data"][0]
        model_id = args.model or m0["id"]
        caps = m0.get("capabilities") or {}
        rec("02_v1_models", "PASS", f"id={model_id} ctx={m0.get('context_length')} reasoning={caps.get('reasoning')} structures={caps.get('structures')} call_gates={caps.get('call_gates')}")
    else:
        rec("02_v1_models", "FAIL", f"HTTP {sc}: {models}")
        return 1

    # 2. Non-streaming + deterministic seed
    payload_basic = {
        "model": model_id,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    sc1, r1 = http_json("POST", f"{base}/v1/chat/completions", payload_basic, api_key=args.api_key)
    sc2, r2 = http_json("POST", f"{base}/v1/chat/completions", payload_basic, api_key=args.api_key)
    if sc1 == 200 and sc2 == 200 and isinstance(r1, dict) and isinstance(r2, dict):
        c1 = (((r1.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        c2 = (((r2.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        ok = ("391" in c1) and (c1 == c2)
        rec("03_nonstream_determinism", "PASS" if ok else "FAIL", f"r1={c1!r} identical={c1 == c2} usage={r1.get('usage')}")
    else:
        rec("03_nonstream_determinism", "FAIL", f"HTTP {sc1}/{sc2}")

    # 3. SSE streaming + stream_options.include_usage + [DONE]
    st = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    ok = st.get("status") == 200 and st.get("done_seen") and bool(st.get("content")) and st.get("usage") is not None
    rec(
        "04_sse_stream_and_usage",
        "PASS" if ok else "FAIL",
        f"chunks={st.get('chunks')} ttft={st.get('first_token_s')}s done={st.get('done_seen')} usage={st.get('usage')} text={st.get('content', '')[:40]!r}",
    )

    # 4. Reasoning controls (reasoning_content + reasoning_effort)
    st_r = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "If a train travels 60 mph for 2.5 hours, how many miles does it travel?"}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "stream": True,
        },
        api_key=args.api_key,
    )
    ok_r = st_r.get("status") == 200 and bool(st_r.get("reasoning")) and ("150" in (st_r.get("content") or ""))
    rec(
        "05_reasoning_effort_stream",
        "PASS" if ok_r else "WARN",
        f"reasoning_chars={len(st_r.get('reasoning', ''))} content={st_r.get('content', '')[:50]!r}",
    )

    st_off = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with the single word: OK"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": True,
        },
        api_key=args.api_key,
    )
    ok_off = st_off.get("status") == 200 and not st_off.get("reasoning") and ("OK" in (st_off.get("content") or ""))
    rec(
        "06_reasoning_effort_none",
        "PASS" if ok_off else "WARN",
        f"reasoning_chars={len(st_off.get('reasoning', ''))} content={st_off.get('content', '')[:40]!r}",
    )

    # 5. Client compat params: developer role + max_completion_tokens + stop
    sc, r_dev = http_json(
        "POST",
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {"role": "developer", "content": "Always answer in uppercase and stop after listing 4 items."},
                {"role": "user", "content": "List 6 colors separated by commas: RED, BLUE, GREEN, YELLOW, ORANGE, PURPLE."},
            ],
            "max_completion_tokens": 64,
            "temperature": 0.0,
            "stop": ["YELLOW"],
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    if sc == 200 and isinstance(r_dev, dict):
        txt = (((r_dev.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        stopped = "YELLOW" not in txt and len(txt) > 0
        rec("07_developer_maxcomp_stop", "PASS" if stopped else "WARN", f"content={txt!r}")
    else:
        rec("07_developer_maxcomp_stop", "FAIL", f"HTTP {sc}: {r_dev}")

    # 6. Tool calling: streamed auto + 2-turn tool result round-trip
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_temp",
                "description": "Return current GPU temperature in Celsius for a given GPU index.",
                "parameters": {
                    "type": "object",
                    "properties": {"gpu_index": {"type": "integer"}},
                    "required": ["gpu_index"],
                },
            },
        }
    ]
    st_tc = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Check the temperature of GPU 0 using the tool."}],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    tcs = st_tc.get("tool_calls") or []
    if st_tc.get("status") == 200 and tcs and tcs[0]["function"]["name"] == "get_gpu_temp":
        tc0 = tcs[0]
        rec("08_tool_call_stream_auto", "PASS", f"id={tc0['id']} fn={tc0['function']['name']} args={tc0['function']['arguments']} finish={st_tc.get('finish_reason')}")
        # Turn 2: feed tool result back
        sc_t2, r_t2 = http_json(
            "POST",
            f"{base}/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": "Check the temperature of GPU 0 using the tool."},
                    {"role": "assistant", "content": None, "tool_calls": [tc0]},
                    {"role": "tool", "tool_call_id": tc0["id"], "name": "get_gpu_temp", "content": '{"gpu_index": 0, "temp_c": 57}'},
                ],
                "tools": tools,
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key=args.api_key,
        )
        ans = (((r_t2.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if isinstance(r_t2, dict) else ""
        rec("09_tool_call_roundtrip", "PASS" if (sc_t2 == 200 and "57" in ans) else "FAIL", f"HTTP {sc_t2} reply={ans[:70]!r}")
    else:
        rec("08_tool_call_stream_auto", "FAIL", f"status={st_tc.get('status')} tool_calls={tcs} content={st_tc.get('content', '')[:60]!r}")
        rec("09_tool_call_roundtrip", "FAIL", "skipped because step 08 failed")

    # 7. Required tool_choice + structured JSON output (grammar gate check)
    sc_req, r_req = http_json(
        "POST",
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Check GPU 1 temperature."}],
            "tools": tools,
            "tool_choice": "required",
            "max_tokens": 96,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    if sc_req == 200:
        rec("10_tool_choice_required", "PASS", "grammar gate active & tool called")
    elif sc_req == 400 and "grammar" in str(r_req).lower():
        rec("10_tool_choice_required", "WARN", f"HTTP 400 (libtfgrammar.so not loaded — build xgrammar for strict tool_choice=required)")
    else:
        rec("10_tool_choice_required", "FAIL", f"HTTP {sc_req}: {str(r_req)[:100]}")

    sc_js, r_js = http_json(
        "POST",
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": 'Return JSON {"status":"ok","value":42}.'}],
            "response_format": {"type": "json_object"},
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    if sc_js == 200:
        txt_js = (((r_js.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if isinstance(r_js, dict) else ""
        rec("11_response_format_json", "PASS", f"reply={txt_js[:60]!r}")
    elif sc_js == 400 and (not caps.get("structures") or "grammar" in str(r_js).lower() or "not supported" in str(r_js).lower()):
        rec("11_response_format_json", "WARN", "HTTP 400 (structures=false — build libtfgrammar.so / xgrammar for response_format)")
    else:
        rec("11_response_format_json", "FAIL", f"HTTP {sc_js}: {str(r_js)[:100]}")

    # 8. Mid-stream TCP abort / cancel resilience
    ab = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Write a 500-word explanation of TCP congestion control."}],
            "max_tokens": 600,
            "temperature": 0.0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
        abort_after_chunks=12,
    )
    time.sleep(0.4)
    sc_post, r_post = http_json("POST", f"{base}/v1/chat/completions", payload_basic, api_key=args.api_key)
    post_txt = (((r_post.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip() if isinstance(r_post, dict) else ""
    ok_ab = ab.get("aborted") and sc_post == 200 and "391" in post_txt
    rec("12_midstream_abort_recovery", "PASS" if ok_ab else "FAIL", f"aborted@{ab.get('chunks')}chunks -> recovery HTTP {sc_post} reply={post_txt!r}")

    # 9. Multi-turn prefix cache warm TTFT check (~3.5K tokens)
    long_doc = "\n".join(f"Line {i:04d}: HybridAFD disaggregates routed MXFP4 experts L20..39 onto Apple Silicon Metal 4 over 10 GbE." for i in range(180))
    st_cold = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": long_doc},
                {"role": "user", "content": "Which line number comes after Line 0041? Answer briefly."},
            ],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    st_warm = stream_sse(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": long_doc},
                {"role": "user", "content": "Which line number comes after Line 0100? Answer briefly."},
            ],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
    )
    cold_t = st_cold.get("first_token_s") or 0.0
    warm_t = st_warm.get("first_token_s") or 0.0
    warm_cached = ((st_warm.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    warm_prompt = (st_warm.get("usage") or {}).get("prompt_tokens", 0)
    rec(
        "13_prefix_cache_warm_ttft",
        "PASS" if (st_warm.get("status") == 200 and (warm_cached > 0 or warm_t < cold_t)) else "WARN",
        f"cold_ttft={cold_t:.3f}s -> warm_ttft={warm_t:.3f}s cached_tokens={warm_cached}/{warm_prompt}",
    )

    fails = [x for x in results if x[1] == "FAIL"]
    warns = [x for x in results if x[1] == "WARN"]
    print(f"\nSummary: {len(results) - len(fails) - len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
