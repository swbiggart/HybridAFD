#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic DeepSeek-V4.1-Flash-1214 verification & baseline suite.

Exercises all 1214 capabilities against any OpenAI-compatible HybridAFD endpoint
(standalone Mac Metal 4 or CUDA+Metal split):
  1. Code / math / prose deterministic greedy prompts + SHA-256 output digests
  2. DSML parallel tool calling (non-streaming, streaming SSE, and parallel_tool_calls=false control)
  3. 32-layer BF16 ViT multimodal image understanding (pure-stdlib generated PNG)
  4. Explicit C=1 DSpark-7 acceptance rate (`committed_tokens / verify_rounds` from /afd_stats)

Designed to be reusable across native MXFP4 1214 and future quantization formats
for apples-to-apples acceptance, latency, and output parity comparisons.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

SUITE_SCHEMA = "hybridafd.dsv41_1214_suite.v1"

CORE_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "code_python_lru",
        "category": "code",
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a concise, self-contained Python 3 implementation of an O(1) LRU cache "
                    "using a doubly linked list (no OrderedDict). Include get(key) and put(key, value)."
                ),
            }
        ],
    },
    {
        "id": "math_modular_inverse",
        "category": "math",
        "max_tokens": 256,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Find the smallest positive integer x such that 17x ≡ 1 (mod 101). "
                    "Show the extended Euclidean algorithm steps briefly and state the final integer clearly."
                ),
            }
        ],
    },
    {
        "id": "prose_afd_summary",
        "category": "prose",
        "max_tokens": 192,
        "messages": [
            {
                "role": "user",
                "content": (
                    "In three crisp bullet points, explain why disaggregating attention and routed MoE experts "
                    "across a high-compute GPU and a high-capacity unified-memory host helps large sparse models."
                ),
            }
        ],
    },
)

PARALLEL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature and condition for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_local_time",
            "description": "Get the current local time in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            },
        },
    },
]

PARALLEL_TOOL_PROMPT = (
    "Call get_weather (in celsius) and get_local_time for both Tokyo and Paris right now. "
    "Issue all four tool calls together in parallel."
)


def make_quadrant_png_bytes(width: int = 128, height: int = 128) -> bytes:
    """Generate a deterministic 4-quadrant RGB PNG using Python stdlib only.

    Top-left: bright red, Top-right: bright green,
    Bottom-left: bright blue, Bottom-right: bright yellow.
    """
    raw = bytearray()
    half_x = width // 2
    half_y = height // 2
    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            if y < half_y and x < half_x:
                raw.extend((230, 30, 30))  # Red
            elif y < half_y and x >= half_x:
                raw.extend((30, 210, 40))  # Green
            elif y >= half_y and x < half_x:
                raw.extend((30, 60, 230))  # Blue
            else:
                raw.extend((240, 225, 30))  # Yellow

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_sse_chat(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    content_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            if not body:
                continue
            obj = json.loads(body)
            chunks += 1
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_by_idx.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])
    ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
    return {
        "chunks": chunks,
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "tool_calls": ordered_tcs,
    }


def _fetch_afd_stats(stats_url: str | None) -> dict[str, Any] | None:
    if not stats_url:
        return None
    try:
        return _http_json(stats_url, None, timeout_s=5.0)
    except Exception:
        return None


def _dspark_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compute exact C=1 DSpark acceptance rate (`committed_tokens / verify_rounds`)."""
    if not before or not after:
        return None
    # Support both split coordinator stats and standalone stats keys.
    for acc_k, rnd_k in (
        ("mtp_accepted_tokens", "mtp_verify_rounds"),
        ("dspark_accepted_tokens", "dspark_verify_rounds"),
        ("draft_accepted_tokens", "draft_verify_rounds"),
    ):
        if acc_k in after and rnd_k in after:
            d_acc = int(after.get(acc_k, 0)) - int(before.get(acc_k, 0))
            d_rnd = int(after.get(rnd_k, 0)) - int(before.get(rnd_k, 0))
            if d_rnd > 0:
                committed = d_acc + d_rnd  # bonus/verified token + accepted draft tokens per round
                return {
                    "accepted_draft_tokens": d_acc,
                    "verify_rounds": d_rnd,
                    "committed_tokens": committed,
                    "committed_per_round": round(committed / d_rnd, 3),
                    "accepted_draft_per_round": round(d_acc / d_rnd, 3),
                }
    if "mtp_accepted_total" in after and "generation_tokens_total" in after:
        d_acc = int(after.get("mtp_accepted_total", 0)) - int(before.get("mtp_accepted_total", 0))
        d_drf = int(after.get("mtp_drafted_total", 0)) - int(before.get("mtp_drafted_total", 0))
        d_gen = int(after.get("generation_tokens_total", 0)) - int(before.get("generation_tokens_total", 0))
        d_rnd = max(1, d_gen - d_acc) if d_gen > 0 else 0
        if d_rnd > 0:
            return {
                "accepted_draft_tokens": d_acc,
                "drafted_tokens": d_drf,
                "verify_rounds": d_rnd,
                "committed_tokens": d_gen,
                "committed_per_round": round(d_gen / d_rnd, 3),
                "accepted_draft_per_round": round(d_acc / d_rnd, 3),
            }
    return None


def run_suite(
    base_url: str,
    *,
    stats_url: str | None = None,
    api_key: str | None = None,
    model_name: str = "deepseek-v41-flash",
    skip_vision: bool = False,
    skip_tools: bool = False,
    thinking: bool = False,
) -> dict[str, Any]:
    chat_url = base_url.rstrip("/") + "/v1/chat/completions"
    results: dict[str, Any] = {
        "schema": SUITE_SCHEMA,
        "base_url": base_url,
        "stats_url": stats_url,
        "model": model_name,
        "thinking": thinking,
        "core": [],
        "tool_calling": {},
        "vision": None,
        "ok": True,
    }

    # 1. Core deterministic code/math/prose prompts + SHA-256 + DSpark C=1 acceptance
    for spec in CORE_PROMPTS:
        st_before = _fetch_afd_stats(stats_url)
        t0 = time.perf_counter()
        body: dict[str, Any] = {
            "model": model_name,
            "messages": spec["messages"],
            "max_tokens": spec["max_tokens"],
            "temperature": 0.0,
            "seed": 42,
            "stream": False,
        }
        if not thinking:
            body["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
        resp = _http_json(chat_url, body, api_key=api_key)
        dt = time.perf_counter() - t0
        st_after = _fetch_afd_stats(stats_url)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        text = str(msg.get("content") or "")
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        entry = {
            "id": spec["id"],
            "category": spec["category"],
            "latency_s": round(dt, 3),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": comp_toks,
            "tok_s": round(comp_toks / dt, 2) if dt > 0 and comp_toks > 0 else 0.0,
            "sha256_16": sha,
            "dspark_c1": _dspark_delta(st_before, st_after),
            "preview": text[:160],
        }
        if not text.strip():
            results["ok"] = False
            entry["error"] = "empty completion"
        results["core"].append(entry)

    # 2. DSML Parallel Tool Calling (non-streaming + streaming + parallel_tool_calls=false control)
    if not skip_tools:
        # 2a. Non-streaming parallel tool calls
        t0 = time.perf_counter()
        req_ns = {
            "model": model_name,
            "messages": [{"role": "user", "content": PARALLEL_TOOL_PROMPT}],
            "tools": PARALLEL_TOOLS,
            "parallel_tool_calls": True,
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": False,
        }
        resp_ns = _http_json(chat_url, req_ns, api_key=api_key)
        dt_ns = time.perf_counter() - t0
        ch0 = (resp_ns.get("choices") or [{}])[0]
        tcs_ns = (ch0.get("message") or {}).get("tool_calls") or []
        ns_ok = len(tcs_ns) >= 2 and ch0.get("finish_reason") == "tool_calls"
        results["tool_calling"]["parallel_non_stream"] = {
            "ok": ns_ok,
            "count": len(tcs_ns),
            "finish_reason": ch0.get("finish_reason"),
            "latency_s": round(dt_ns, 3),
            "names": [str((t.get("function") or {}).get("name", "")) for t in tcs_ns],
        }

        # 2b. Streaming SSE parallel tool calls
        t0 = time.perf_counter()
        req_st = dict(req_ns)
        req_st["stream"] = True
        resp_st = _http_sse_chat(chat_url, req_st, api_key=api_key)
        dt_st = time.perf_counter() - t0
        tcs_st = resp_st["tool_calls"]
        st_ok = len(tcs_st) >= 2 and resp_st["finish_reason"] == "tool_calls"
        results["tool_calling"]["parallel_stream"] = {
            "ok": st_ok,
            "count": len(tcs_st),
            "chunks": resp_st["chunks"],
            "finish_reason": resp_st["finish_reason"],
            "latency_s": round(dt_st, 3),
            "names": [str((t.get("function") or {}).get("name", "")) for t in tcs_st],
        }

        # 2c. Single-call control (parallel_tool_calls: false)
        req_ctrl = dict(req_ns)
        req_ctrl["parallel_tool_calls"] = False
        req_ctrl["messages"] = [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}]
        resp_ctrl = _http_json(chat_url, req_ctrl, api_key=api_key)
        ch_c = (resp_ctrl.get("choices") or [{}])[0]
        tcs_c = (ch_c.get("message") or {}).get("tool_calls") or []
        ctrl_ok = len(tcs_c) == 1
        results["tool_calling"]["single_control"] = {
            "ok": ctrl_ok,
            "count": len(tcs_c),
            "finish_reason": ch_c.get("finish_reason"),
        }
        if not (ns_ok and st_ok and ctrl_ok):
            results["ok"] = False

    # 3. Multimodal ViT check
    if not skip_vision:
        png_b64 = base64.b64encode(make_quadrant_png_bytes(128, 128)).decode("ascii")
        t0 = time.perf_counter()
        req_vis: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {
                            "type": "text",
                            "text": (
                                "This image is divided into four solid-colored quadrants. "
                                "Name the four colors in order: top-left, top-right, bottom-left, bottom-right."
                            ),
                        },
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": False,
        }
        if not thinking:
            req_vis["chat_template_kwargs"] = {"thinking": False, "enable_thinking": False}
        try:
            resp_vis = _http_json(chat_url, req_vis, api_key=api_key)
            dt_vis = time.perf_counter() - t0
            vis_text = str(((resp_vis.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            low = vis_text.lower()
            matched_colors = [c for c in ("red", "green", "blue", "yellow") if c in low]
            vis_ok = len(matched_colors) >= 3
            results["vision"] = {
                "ok": vis_ok,
                "latency_s": round(dt_vis, 3),
                "matched_colors": matched_colors,
                "sha256_16": hashlib.sha256(vis_text.encode("utf-8")).hexdigest()[:16],
                "response": vis_text[:300],
            }
            if not vis_ok:
                results["ok"] = False
        except urllib.error.HTTPError as exc:
            results["vision"] = {
                "ok": False,
                "error": f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:200]}",
            }
            results["ok"] = False

    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 deterministic verification suite.")
    ap.add_argument("--url", default="http://127.0.0.1:28130", help="Server base URL (default http://127.0.0.1:28130).")
    ap.add_argument("--stats-url", default=None, help="Optional /afd_stats URL for C=1 DSpark acceptance tracking.")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    ap.add_argument("--model", default="deepseek-v41-flash", help="Model name in chat requests.")
    ap.add_argument("--skip-vision", action="store_true", help="Skip multimodal ViT image test.")
    ap.add_argument("--skip-tools", action="store_true", help="Skip DSML parallel tool calling tests.")
    ap.add_argument("--thinking", action="store_true", help="Enable thinking tokens on core prompts.")
    ap.add_argument("--out", default=None, help="Optional path to save JSON report.")
    args = ap.parse_args(argv)

    rep = run_suite(
        args.url,
        stats_url=args.stats_url,
        api_key=args.api_key,
        model_name=args.model,
        skip_vision=args.skip_vision,
        skip_tools=args.skip_tools,
        thinking=args.thinking,
    )
    rendered = json.dumps(rep, indent=2)
    print(rendered)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
