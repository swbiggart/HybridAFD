#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HybridAFD Public 1-Command Benchmark Runner.

Pure Python 3.9+ stdlib. Measures:
  - C=1 single-stream decode throughput (pooled, code, math, prose) + TTFT + SHA-256
  - C=2 / C=4 / C=8 concurrent aggregate and per-user decode throughput
  - Cold & warm prefix-cache prefill throughput and TTFT (e.g., 8K and 32K)
  - Optional non-default `--verify-copy-rewrite` internal verification check

Works against any OpenAI-compatible endpoint (`--url` + optional `--api-key`).

Usage:
  python3 bench/run_bench.py --url http://127.0.0.1:28130
  python3 bench/run_bench.py --url http://127.0.0.1:28130 --api-key "$HYBRIDAFD_API_KEY" --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from cli.ports import DEFAULT_API_PORT, DEFAULT_STATS_PORT, default_stats_port  # noqa: E402

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parent / "prompts.json"


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def http_get_json(url: str, *, api_key: str = "", timeout: float = 30.0) -> tuple[int, Any]:
    req = Request(url, headers=_headers(api_key), method="GET")
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw
    except Exception as exc:
        return 0, str(exc)


def stream_openai(
    url: str,
    body: dict[str, Any],
    *,
    api_key: str = "",
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Stream an OpenAI `/v1/chat/completions` or `/v1/completions` SSE request."""
    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = conn_cls(parsed.hostname, port, timeout=timeout)

    payload = json.dumps(body).encode("utf-8")
    headers = _headers(api_key)
    headers["Accept"] = "text/event-stream"
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    t0 = time.perf_counter()
    try:
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
    except (ConnectionRefusedError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        conn.close()
        return {"ok": False, "status": 0, "error": f"Connection to {url} failed: {exc}"}
    status = resp.status
    if status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        return {"ok": False, "status": status, "error": err}

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    ttft_s: float | None = None
    content_chunks = 0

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
                break
            try:
                obj = json.loads(data_s)
            except json.JSONDecodeError as exc:
                return {"ok": False, "status": status, "error": f"Malformed SSE JSON: {exc}"}
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("delta") or {}
            txt = delta.get("content")
            if txt is None and "text" in ch:
                txt = ch.get("text")
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                content_chunks += 1
                reasoning_parts.append(rc)
            if txt:
                if ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                content_chunks += 1
                text_parts.append(txt)
    except (http.client.HTTPException, TimeoutError, OSError) as exc:
        return {"ok": False, "status": status, "error": f"SSE read failed: {exc}"}
    finally:
        conn.close()

    wall_s = time.perf_counter() - t0
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or content_chunks)
    cached_tokens = int(
        ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        or usage.get("cached_tokens")
        or 0
    )

    if ttft_s is None or content_chunks == 0:
        return {
            "ok": False,
            "status": status,
            "error": "SSE stream completed without any content or reasoning chunks",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "ttft_s": None,
            "decode_s": None,
            "wall_s": round(wall_s, 4),
            "decode_tok_s": None,
            "prefill_tok_s": None,
            "sha256": hashlib.sha256(b"").hexdigest()[:16],
            "text_preview": "",
        }

    decode_s = max(1e-6, wall_s - ttft_s)

    # Throughput follows standard (N - 1) / decode_s when N > 1 (token 1 completes at TTFT)
    eff_dec_toks = max(1, completion_tokens - 1) if completion_tokens > 1 else completion_tokens
    decode_tok_s = round(eff_dec_toks / decode_s, 2) if completion_tokens > 0 else 0.0
    prefill_tok_s = round(prompt_tokens / max(1e-6, ttft_s), 2) if prompt_tokens > 0 else 0.0

    full_text = "".join(reasoning_parts) + "".join(text_parts)
    sha16 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]

    return {
        "ok": True,
        "status": 200,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "sha256": sha16,
        "text_preview": full_text[:80],
    }


def run_single_prompt(
    base_url: str,
    model_id: str,
    spec: dict[str, Any],
    *,
    api_key: str = "",
    max_tokens_override: int | None = None,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    kind = spec.get("kind", "chat")
    max_tokens = int(max_tokens_override or spec.get("max_tokens", 128))

    if kind == "completion":
        body = {
            "model": model_id,
            "prompt": spec["prompt"],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        res = stream_openai(f"{base_url}/v1/completions", body, api_key=api_key)
        if res.get("ok"):
            return res
        # Fallback to chat/completions if server rejects or does not expose /v1/completions
        if res.get("status") not in (400, 404, 405):
            return res

    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": spec["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return stream_openai(f"{base_url}/v1/chat/completions", body, api_key=api_key)


def run_concurrency_level(
    base_url: str,
    model_id: str,
    prompts: list[str],
    level: int,
    *,
    max_tokens: int = 128,
    api_key: str = "",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    barrier = threading.Barrier(level)
    t_start: list[float] = [0.0]

    def worker(idx: int) -> dict[str, Any]:
        prompt = prompts[idx % len(prompts)]
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 100 + idx,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        barrier.wait()
        if idx == 0:
            t_start[0] = time.perf_counter()
        return stream_openai(f"{base_url}/v1/chat/completions", body, api_key=api_key)

    with ThreadPoolExecutor(max_workers=level) as pool:
        futs = [pool.submit(worker, i) for i in range(level)]
        outs = [f.result() for f in futs]
    wall_s = max(1e-6, time.perf_counter() - t_start[0])

    ok_outs = [o for o in outs if o.get("ok")]
    total_out = sum(int(o.get("completion_tokens", 0)) for o in ok_outs)
    per_user = [float(o.get("decode_tok_s", 0.0)) for o in ok_outs if o.get("decode_tok_s")]
    return {
        "concurrency": level,
        "succeeded": len(ok_outs),
        "total_out_tokens": total_out,
        "wall_s": round(wall_s, 4),
        "agg_tok_s": round(total_out / wall_s, 2) if total_out > 0 else 0.0,
        "per_user_tok_s": round(statistics.mean(per_user), 2) if per_user else 0.0,
    }


def build_prefill_document(
    prefill_cfg: dict[str, Any],
    target_tokens: int,
    *,
    nonce: str | None = None,
) -> str:
    tpl = prefill_cfg["line_template"]
    toks_per_line = max(1, int(prefill_cfg.get("approx_tokens_per_line", 28)))
    n_lines = max(32, target_tokens // toks_per_line)
    lines: list[str] = []
    if nonce:
        lines.append(f"Bench-Session: {nonce} | target_tokens={target_tokens}")
    lines.extend(
        tpl.format(idx=i, layer=i % 60, chk=((i * 2654435761) & 0xFFFFFFFF))
        for i in range(n_lines)
    )
    return "\n".join(lines)


def parse_context_label(raw: str) -> tuple[str, int]:
    s = raw.strip().lower()
    if s.endswith("k"):
        n = int(s[:-1])
        return f"{n}k", n * 1024
    n = int(s)
    label = f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n)
    return label, n


def resolve_stats_urls(base_url: str, stats_url: str = "") -> list[str]:
    """Resolve candidate `/afd_stats` URLs (auto-probing `:<port+1>/afd_stats` for DS41 sidecars)."""
    explicit = (stats_url or "").strip()
    if explicit:
        parsed = urllib.parse.urlparse(explicit)
        if not parsed.path or parsed.path == "/":
            return [explicit.rstrip("/") + "/afd_stats"]
        return [explicit]
    parsed = urllib.parse.urlparse(base_url)
    urls: list[str] = []
    if parsed.port is not None and 1 <= parsed.port <= 65534 and parsed.hostname:
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        urls.append(f"{parsed.scheme}://{host}:{default_stats_port(parsed.port)}/afd_stats")
    urls.append(f"{base_url.rstrip('/')}/afd_stats")
    return urls


def fetch_afd_stats(base_url: str, *, stats_url: str = "", api_key: str = "") -> dict[str, Any] | None:
    """Query candidate `/afd_stats` endpoints, preferring non-stub telemetry payloads."""
    fallback: dict[str, Any] | None = None
    for candidate in resolve_stats_urls(base_url, stats_url):
        sc, payload = http_get_json(candidate, api_key=api_key, timeout=5.0)
        if sc == 200 and isinstance(payload, dict):
            if payload.get("active") is False:
                continue
            # Prefer real AFD stats (has remote_layers / afd_steps / model_dims) over stub dicts.
            if any(k in payload for k in ("remote_layers", "local_layers", "afd_steps", "model_dims", "wire_rtt_ms")):
                return payload
            if fallback is None:
                fallback = payload
    return fallback


def run_prefill_pair(
    base_url: str,
    model_id: str,
    prefill_cfg: dict[str, Any],
    label: str,
    target_tokens: int,
    *,
    api_key: str = "",
    disable_thinking: bool = False,
) -> dict[str, Any]:
    nonce = f"{uuid.uuid4().hex[:12]}-{label}"
    doc = build_prefill_document(prefill_cfg, target_tokens, nonce=nonce)
    max_tokens = int(prefill_cfg.get("max_tokens", 64))

    def _ask(question: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": doc},
                {"role": "user", "content": question},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return stream_openai(f"{base_url}/v1/chat/completions", body, api_key=api_key, timeout=900.0)

    cold = _ask(prefill_cfg["cold_question"])
    warm = _ask(prefill_cfg["warm_question"])
    out: dict[str, Any] = {
        "label": label.upper(),
        "target_tokens": target_tokens,
        "prompt_tokens": cold.get("prompt_tokens", 0),
        "cold_ttft_s": cold.get("ttft_s"),
        "cold_prefill_tok_s": cold.get("prefill_tok_s"),
        "cold_decode_tok_s": cold.get("decode_tok_s"),
        "cold_cached_tokens": cold.get("cached_tokens", 0),
        "warm_ttft_s": warm.get("ttft_s"),
        "warm_decode_tok_s": warm.get("decode_tok_s"),
        "warm_cached_tokens": warm.get("cached_tokens", 0),
        "cold_ok": bool(cold.get("ok")),
        "warm_ok": bool(warm.get("ok")),
    }
    if not cold.get("ok") and cold.get("error"):
        out["cold_error"] = cold["error"]
    if not warm.get("ok") and warm.get("error"):
        out["warm_error"] = warm["error"]
    return out


def detect_model_id(base_url: str, api_key: str) -> str:
    sc, data = http_get_json(f"{base_url}/v1/models", api_key=api_key)
    if sc == 200 and isinstance(data, dict) and data.get("data"):
        return str(data["data"][0]["id"])
    raise RuntimeError(f"Could not detect model from {base_url}/v1/models (HTTP {sc}: {data})")


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.url.rstrip("/")
    api_key = args.api_key or os.environ.get("HYBRIDAFD_API_KEY", "")
    prompts_doc = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    model_id = args.model or detect_model_id(base_url, api_key)

    c1_specs = list(prompts_doc["c1_prompts"])
    if args.quick:
        c1_specs = c1_specs[:3]

    # Warmup 1 short request (excluded from timing)
    if not args.no_warmup:
        run_single_prompt(
            base_url,
            model_id,
            {"kind": "chat", "prompt": "Reply with OK.", "max_tokens": 8},
            api_key=api_key,
            disable_thinking=args.no_thinking,
        )

    # 1. C=1 Decode Suite
    c1_results: dict[str, Any] = {}
    by_cat: dict[str, list[float]] = {"code": [], "math": [], "prose": []}
    total_dec_toks = 0
    total_dec_s = 0.0

    for spec in c1_specs:
        r = run_single_prompt(
            base_url,
            model_id,
            spec,
            api_key=api_key,
            max_tokens_override=args.max_tokens,
            disable_thinking=args.no_thinking,
        )
        c1_results[spec["name"]] = r
        if r.get("ok") and r.get("completion_tokens", 0) > 1:
            cat = spec.get("category", "other")
            if cat in by_cat:
                by_cat[cat].append(float(r["decode_tok_s"]))
            total_dec_toks += max(1, int(r["completion_tokens"]) - 1)
            total_dec_s += float(r["decode_s"])

    pooled_tok_s = round(total_dec_toks / max(1e-6, total_dec_s), 2) if total_dec_toks > 0 else 0.0
    c1_summary: dict[str, Any] = {
        "pooled_tok_s": pooled_tok_s,
        "code_tok_s": round(statistics.mean(by_cat["code"]), 2) if by_cat["code"] else None,
        "math_tok_s": round(statistics.mean(by_cat["math"]), 2) if by_cat["math"] else None,
        "prose_tok_s": round(statistics.mean(by_cat["prose"]), 2) if by_cat["prose"] else None,
        "prompts": c1_results,
    }

    # 2. Concurrency Scaling (C=2, C=4, C=8)
    conc_raw = "2,4" if (args.quick and args.concurrency == "2,4,8") else args.concurrency
    conc_levels = [
        int(x.strip())
        for x in conc_raw.split(",")
        if x.strip() and x.strip().lower() != "none"
    ]
    conc_results: list[dict[str, Any]] = []
    for lvl in conc_levels:
        conc_results.append(
            run_concurrency_level(
                base_url,
                model_id,
                prompts_doc["concurrency_prompts"],
                lvl,
                max_tokens=args.max_tokens,
                api_key=api_key,
                disable_thinking=args.no_thinking,
            )
        )

    # 3. Cold & Warm Prefill (e.g., 8K, 32K)
    ctx_raw = "4k" if (args.quick and args.context == "8k,32k") else args.context
    ctx_specs = [
        parse_context_label(x)
        for x in ctx_raw.split(",")
        if x.strip() and x.strip().lower() != "none"
    ]
    prefill_results: list[dict[str, Any]] = []
    for label, target_toks in ctx_specs:
        prefill_results.append(
            run_prefill_pair(
                base_url,
                model_id,
                prompts_doc["prefill"],
                label,
                target_toks,
                api_key=api_key,
                disable_thinking=args.no_thinking,
            )
        )

    # 4. Optional non-default internal copy-rewrite verification check
    internal_checks: dict[str, Any] = {}
    if args.verify_copy_rewrite:
        rw_spec = prompts_doc["copy_rewrite_verification"]
        internal_checks["copy_rewrite"] = run_single_prompt(
            base_url,
            model_id,
            rw_spec,
            api_key=api_key,
            disable_thinking=args.no_thinking,
        )

    # Optional AFD telemetry snapshot (auto-probes :28131/afd_stats for DS41 sidecar)
    afd_stats = fetch_afd_stats(base_url, stats_url=getattr(args, "stats_url", ""), api_key=api_key)

    errors: list[str] = []
    c1_succeeded = 0
    for name, r in c1_results.items():
        if r.get("ok"):
            c1_succeeded += 1
        else:
            errors.append(f"c1/{name}: HTTP {r.get('status')} {r.get('error', '')}".strip())
    for c in conc_results:
        if int(c.get("succeeded", 0)) == 0:
            errors.append(f"concurrency/C={c.get('concurrency')}: 0/{c.get('concurrency')} succeeded")
    for pf in prefill_results:
        if not pf.get("cold_ok"):
            errors.append(f"prefill/{pf.get('label')}/cold: {pf.get('cold_error', 'failed')}")
        if not pf.get("warm_ok"):
            errors.append(f"prefill/{pf.get('label')}/warm: {pf.get('warm_error', 'failed')}")
    if "copy_rewrite" in internal_checks and not internal_checks["copy_rewrite"].get("ok"):
        rw_err = internal_checks["copy_rewrite"]
        errors.append(f"copy_rewrite: HTTP {rw_err.get('status')} {rw_err.get('error', '')}".strip())

    suite_ok = (
        (not c1_specs or c1_succeeded > 0)
        and all(int(c.get("succeeded", 0)) > 0 for c in conc_results)
        and all(bool(pf.get("cold_ok")) and bool(pf.get("warm_ok")) for pf in prefill_results)
        and ("copy_rewrite" not in internal_checks or bool(internal_checks["copy_rewrite"].get("ok")))
    )

    result: dict[str, Any] = {
        "ok": suite_ok,
        "schema": "hybridafd.bench_run.v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "url": base_url,
        "model": model_id,
        "c1": c1_summary,
        "concurrency": conc_results,
        "prefill": prefill_results,
    }
    if errors:
        result["errors"] = errors
    if internal_checks:
        result["internal_checks"] = internal_checks
    if afd_stats is not None:
        result["afd_stats"] = afd_stats
    return result


def format_human(res: dict[str, Any]) -> str:
    lines = [
        f"HybridAFD Benchmark Summary — {res['model']} ({res['url']})",
        f"  C=1 Pooled Decode : {res['c1']['pooled_tok_s']:.2f} tok/s "
        f"(code={res['c1'].get('code_tok_s')}, math={res['c1'].get('math_tok_s')}, prose={res['c1'].get('prose_tok_s')})",
    ]
    for c in res.get("concurrency", []):
        lines.append(
            f"  C={c['concurrency']:<2d} Concurrent    : {c['agg_tok_s']:.2f} agg tok/s "
            f"({c['per_user_tok_s']:.2f} tok/s per user, {c['succeeded']}/{c['concurrency']} ok)"
        )
    for pf in res.get("prefill", []):
        cold_cached = int(pf.get("cold_cached_tokens") or 0)
        cold_warn = f" [cold_cached={cold_cached}]" if cold_cached > 0 else ""
        lines.append(
            f"  Prefill {pf['label']:<4s}      : cold {pf.get('cold_prefill_tok_s')} tok/s "
            f"(TTFT {pf.get('cold_ttft_s')}s{cold_warn}) -> warm TTFT {pf.get('warm_ttft_s')}s "
            f"(cached {pf.get('warm_cached_tokens')}/{pf.get('prompt_tokens')})"
        )
    rw = (res.get("internal_checks") or {}).get("copy_rewrite")
    if rw:
        lines.append(
            f"  [internal] Copy-Rewrite verification: {rw.get('decode_tok_s')} tok/s "
            f"(tokens={rw.get('completion_tokens')}, sha={rw.get('sha256')})"
        )
    errs = res.get("errors") or []
    if errs:
        lines.append(f"  Errors ({len(errs)})      : {errs[0]}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="HybridAFD 1-command public benchmark runner (C=1, C=2/4/8, cold/warm prefill)."
    )
    ap.add_argument(
        "--url",
        default=os.environ.get("HYBRIDAFD_BASE_URL", f"http://127.0.0.1:{DEFAULT_API_PORT}"),
        help=f"OpenAI-compatible base URL (default http://127.0.0.1:{DEFAULT_API_PORT}).",
    )
    ap.add_argument(
        "--stats-url",
        default="",
        help=f"Optional AFD stats URL (defaults to :<port+1>/afd_stats, e.g. :{DEFAULT_STATS_PORT}, then <url>/afd_stats).",
    )
    ap.add_argument("--api-key", default="", help="Optional Bearer API key (defaults to HYBRIDAFD_API_KEY).")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted).")
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS_PATH), help="Path to prompts.json.")
    ap.add_argument("--max-tokens", type=int, default=128, help="Decode tokens per C=1 and concurrency prompt.")
    ap.add_argument("--concurrency", default="2,4,8", help="Comma-separated concurrency levels (or 'none').")
    ap.add_argument("--context", default="8k,32k", help="Comma-separated prefill context lengths (e.g. '8k,32k', '4k', or 'none').")
    ap.add_argument("--quick", action="store_true", help="Fast smoke subset (3 C=1 prompts, C=2/4, 4K cold/warm).")
    ap.add_argument("--no-warmup", action="store_true", help="Skip initial warmup request.")
    ap.add_argument("--no-thinking", action="store_true", help="Pass chat_template_kwargs.enable_thinking=false.")
    ap.add_argument(
        "--verify-copy-rewrite",
        action="store_true",
        help="Optional non-default internal copy-drafter rewrite verification check (excluded from C=1 headline).",
    )
    ap.add_argument("--out", default="", help="Write JSON results to this file.")
    ap.add_argument("--json", action="store_true", help="Print JSON output to stdout.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = run_suite(args)
    except (ConnectionRefusedError, urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, RuntimeError) as exc:
        fix = (
            f"Verify the coordinator is running and reachable at {args.url} "
            "(pass --url <http://host:port> and --api-key / HYBRIDAFD_API_KEY if auth is enabled)."
        )
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc), "fix": fix}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
            print(f"  Fix: {fix}", file=sys.stderr)
        return 1
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_human(res))
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
