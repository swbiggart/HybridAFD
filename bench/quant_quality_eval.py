#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 zero-dependency quantization fidelity-to-base (KL/PPL) and Speed-Fidelity Pareto evaluator.

Pure Python 3.9+ standard library. Works in two modes:
  1. Live capture (`--capture`): queries any OpenAI-compatible HybridAFD server's
     `/v1/completions` endpoint with `prompt_logprobs=20` across a fixed multi-domain,
     long-prompt (`> 128` tokens; exercises activation-quantized prefill kernels only
     when the server's prompt-logprobs batch chunk exceeds the kernel dispatch threshold),
     and optional ~8K long-context corpus.
  2. Offline comparison (`--compare` / `--compare-dir`): ingests either captures produced
     by this script (`hybridafd.quant_quality_capture.v1`) or archived captures in
     the `hybridafd.glm53_quant_compare.v1` format, computing:
       - Teacher-forced Perplexity (PPL) and paired delta-NLL / delta-PPL vs. base
       - Valid coarsened Data-Processing-Inequality (DPI) KL lower bound over shared
         top-K support + lumped complement bin (`kl_coarsened_lb_nats <= full KL`),
         alongside heuristic top-K tail-imputed KL (`kl_imputed_nats`)
       - Explicit prompt-token alignment & dropped/misaligned position counters
       - Top-1 & Top-5 token agreement + greedy flip rate
       - Prompt-equal mean KL, Kish effective prompt-cluster count (`N_eff`),
         exact two-sided binomial sign test + Holm-Bonferroni FWER correction across
         all tested pairs, and prompt-clustered paired bootstrap 95% CIs
       - Per-domain & prompt-length regime breakdowns (`short` vs `long_prompt_gt128` vs `long_ctx`)
       - 2D Speed vs. Fidelity-to-Base Pareto frontier across `(quant_cuda, quant_mac, hardware, K / mask)`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_PACKAGE = Path(__file__).resolve().parents[1] / "packages" / "fabrictune" / "src"
if str(_PACKAGE) not in sys.path:
    sys.path.insert(0, str(_PACKAGE))

from fabrictune import evalstats

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from bench.eval_stream import Progress, hardware_block, relative_artifact
from packages.eval_contracts import QUANT_QUALITY_CAPTURE_SCHEMA, QUANT_QUALITY_REPORT_SCHEMA

CAPTURE_SCHEMA = QUANT_QUALITY_CAPTURE_SCHEMA
REPORT_SCHEMA = QUANT_QUALITY_REPORT_SCHEMA
DEFAULT_TOP_LOGPROBS = 20
DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 20261210

# Fixed out-of-calibration Stage 1 screening corpus spanning code, math, structured JSON,
# systems prose, reasoning, and a >128-token mixed passage.
# Intentionally diverse and self-contained so it runs offline with zero external datasets.
STAGE1_CORPUS: tuple[dict[str, Any], ...] = (
    {
        "name": "code_rust_ringbuf",
        "domain": "code",
        "regime": "short",
        "text": (
            "pub struct RingBuffer<T, const N: usize> {\n"
            "    buf: [Option<T>; N],\n"
            "    head: usize,\n"
            "    len: usize,\n"
            "}\n"
            "impl<T, const N: usize> RingBuffer<T, N> {\n"
            "    pub fn push(&mut self, item: T) -> Result<(), T> {\n"
            "        if self.len == N { return Err(item); }\n"
            "        let tail = (self.head + self.len) % N;\n"
            "        self.buf[tail] = Some(item);\n"
            "        self.len += 1;\n"
            "        Ok(())\n"
            "    }\n"
            "    pub fn pop(&mut self) -> Option<T> {\n"
            "        if self.len == 0 { return None; }\n"
            "        let out = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % N;\n"
            "        self.len -= 1;\n"
            "        out\n"
            "    }\n"
            "}\n"
        ),
    },
    {
        "name": "code_python_dijkstra",
        "domain": "code",
        "regime": "short",
        "text": (
            "import heapq\n"
            "from typing import Dict, List, Tuple\n\n"
            "def shortest_paths(graph: Dict[int, List[Tuple[int, float]]], src: int) -> Dict[int, float]:\n"
            "    dist: Dict[int, float] = {src: 0.0}\n"
            "    heap: List[Tuple[float, int]] = [(0.0, src)]\n"
            "    while heap:\n"
            "        d, u = heapq.heappop(heap)\n"
            "        if d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, w in graph.get(u, ()):\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(heap, (nd, v))\n"
            "    return dist\n"
        ),
    },
    {
        "name": "code_sql_window",
        "domain": "code",
        "regime": "short",
        "text": (
            "WITH ranked AS (\n"
            "    SELECT dept_id, employee_id, salary,\n"
            "           DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rnk,\n"
            "           AVG(salary) OVER (PARTITION BY dept_id) AS dept_avg\n"
            "    FROM employees\n"
            "    WHERE active = TRUE\n"
            ")\n"
            "SELECT dept_id, employee_id, salary, ROUND(salary - dept_avg, 2) AS delta\n"
            "FROM ranked\n"
            "WHERE rnk <= 3\n"
            "ORDER BY dept_id ASC, salary DESC;\n"
        ),
    },
    {
        "name": "math_number_theory",
        "domain": "math",
        "regime": "short",
        "text": (
            "Theorem: For any prime p > 3, p^2 - 1 is divisible by 24.\n"
            "Proof: Since p is prime and p > 3, p is odd, so p - 1 and p + 1 are consecutive even integers. "
            "One of them is divisible by 4 and the other by 2, hence (p - 1)(p + 1) = p^2 - 1 is divisible by 8. "
            "Moreover, among the three consecutive integers p - 1, p, p + 1, exactly one is divisible by 3. "
            "Because p is prime and greater than 3, 3 cannot divide p, so 3 divides either p - 1 or p + 1. "
            "Since gcd(8, 3) = 1, 24 divides p^2 - 1. QED.\n"
        ),
    },
    {
        "name": "math_probability_bayes",
        "domain": "math",
        "regime": "short",
        "text": (
            "Problem: A diagnostic test has sensitivity 0.96 (true positive rate) and specificity 0.95 "
            "(true negative rate). If disease prevalence in the population is 0.02, compute the posterior "
            "probability P(D | +).\n"
            "Solution: P(+) = P(+ | D) P(D) + P(+ | ~D) P(~D) = 0.96 * 0.02 + 0.05 * 0.98 = 0.0192 + 0.0490 = 0.0682. "
            "Therefore P(D | +) = 0.0192 / 0.0682 = 96 / 341 = 0.281525 (28.15%).\n"
        ),
    },
    {
        "name": "math_calculus_integral",
        "domain": "math",
        "regime": "short",
        "text": (
            "Evaluate I = integral from 0 to 1 of x^2 * exp(x) dx using integration by parts twice.\n"
            "First, let u = x^2, dv = exp(x) dx => du = 2x dx, v = exp(x). "
            "Then I = [x^2 exp(x)]_0^1 - 2 * integral_0^1 x exp(x) dx = e - 2 * ([x exp(x)]_0^1 - integral_0^1 exp(x) dx) "
            "= e - 2 * (e - (e - 1)) = e - 2 = 0.718281828.\n"
        ),
    },
    {
        "name": "json_tool_call_schema",
        "domain": "json",
        "regime": "short",
        "text": (
            '{"tool_calls":[{"id":"call_01","type":"function","function":{"name":"schedule_job",'
            '"arguments":{"cluster":"gpu-node-0","local_layers":12,"quant_cuda":"fp8_b128",'
            '"quant_mac":"nvfp4","max_context":131072,"swap_guard_mb":0.0,'
            '"endpoints":["worker-0.example:29950","worker-1.example:29950"],"retry_policy":{"max_attempts":3,"backoff_ms":250}}}}],'
            '"metadata":{"schema_version":"1.2","strict":true,"checksum":"9f86d081884c7d65"}}\n'
        ),
    },
    {
        "name": "json_telemetry_receipt",
        "domain": "json",
        "regime": "short",
        "text": (
            '{"receipt_id":"hybrid_split_k12","hardware":{"gpu":"RTX PRO 6000","vram_gib":96.0,'
            '"mac":"Mac Studio M5 Ultra","mac_ram_gib":512.0,"link_gbps":100.0},'
            '"metrics":{"c1_tok_s":78.4,"c8_tok_s":154.2,"prefill_32k_tok_s":1420.5,'
            '"wire_rtt_us":245.1,"mac_gpu_us":182.4,"swap_delta_mb":0.0,"parity_exact":true}}\n'
        ),
    },
    {
        "name": "prose_systems_afd",
        "domain": "prose",
        "regime": "short",
        "text": (
            "Attention-FFN Disaggregation separates memory-capacity-bound routed Mixture-of-Experts weights "
            "from latency-sensitive attention and KV-cache reads. By holding prefix layers, shared experts, "
            "and attention KV pages inside high-bandwidth GPU HBM while streaming sparse expert activations "
            "to an Apple Silicon unified-memory worker over low-latency Ethernet or Thunderbolt, a heterogeneous "
            "two-machine cluster avoids both GPU out-of-memory faults and host swap thrashing.\n"
        ),
    },
    {
        "name": "reasoning_constraint_puzzle",
        "domain": "reasoning",
        "regime": "short",
        "text": (
            "Four engineers — Alice, Ben, Clara, and David — each maintain one distinct subsystem: "
            "CUDA, Metal, Protocol, or Planner. Clues: (1) Alice does not maintain CUDA or Metal. "
            "(2) Ben maintains either Metal or Planner. (3) Clara maintains CUDA if and only if David maintains Protocol. "
            "(4) Alice maintains Protocol. Deduction: From (4), Alice = Protocol, so David cannot maintain Protocol. "
            "By (3), Clara cannot maintain CUDA; since Protocol is taken, Clara maintains Metal or Planner, and David must "
            "maintain CUDA (the only remaining person who can, since Ben only does Metal or Planner and Alice does Protocol). "
            "Thus David = CUDA, Alice = Protocol, and Ben/Clara split Metal and Planner.\n"
        ),
    },
    {
        "name": "long_prompt_gt128_mixed",
        "domain": "mixed",
        "regime": "long_prompt_gt128",
        "text": (
            "# Heterogeneous Roofline Analysis & Quantization Stability Note\n\n"
            "When evaluating post-training quantization schemes across heterogeneous CUDA and Apple Silicon "
            "Metal 4 accelerators, single-token perplexity on a short prompt can mask two critical failure modes. "
            "First, activation-quantized matrix multiplication kernels — such as INT8 NAX tile paths on Apple Silicon "
            "or FP8/NVFP4 Tensor Core GEMMs on Blackwell — typically engage only when the effective batch or prefill "
            "row count exceeds a dispatch threshold (for example, 128 rows). If a quality evaluation only runs "
            "short 32-token decode prompts, or if the server chunks prompt logprobs below that threshold, "
            "the high-throughput INT8 activation path is never exercised during scoring, "
            "making the quality benchmark blind to prefill activation-scale clipping or outlier distortion.\n\n"
            "Second, hybrid precision splits place different numerical formats on different subsets of transformer "
            "layers. Keeping attention projections, early feature-extraction layers (L0..K-1), and final logit-shaping "
            "layers at FP8 or BF16 while offloading middle routed MoE experts to NVFP4 can reduce "
            "KL divergence relative to uniform 4-bit quantization while preserving VRAM headroom for larger K.\n\n"
            "```python\n"
            "def kl_coarsened_lb(p_base: dict[str, float], p_quant: dict[str, float], eps: float = 1e-12) -> float:\n"
            "    \"\"\"Compute valid coarsened DPI lower bound on KL(P_base || P_quant) over shared top-K.\"\"\"\n"
            "    shared = [tok for tok in p_base if tok in p_quant]\n"
            "    rem_b = max(0.0, 1.0 - sum(p_base[t] for t in shared))\n"
            "    rem_q = max(0.0, 1.0 - sum(p_quant[t] for t in shared))\n"
            "    total = 0.0\n"
            "    for tok in shared:\n"
            "        pb = p_base[tok]\n"
            "        if pb <= 0.0:\n"
            "            continue\n"
            "        pq = max(eps, p_quant[tok])\n"
            "        total += pb * (math.log(pb) - math.log(pq))\n"
            "    if rem_b > eps:\n"
            "        total += rem_b * (math.log(rem_b) - math.log(max(eps, rem_q)))\n"
            "    return max(0.0, total)\n"
            "```\n\n"
            "In summary, pairing a valid coarsened KL lower bound with teacher-forced negative log-likelihood, "
            "p95/p99 tail quantiles, top-1/top-5 agreement, and prompt-equal exact sign tests with Holm-Bonferroni "
            "correction separates genuine fidelity-to-base differences from finite-sample prompt variance.\n"
        ),
    },
)
# Backward-compatible alias for existing callers/tests
TIER1_CORPUS = STAGE1_CORPUS


def build_long_context_passage(target_words: int = 5600) -> dict[str, Any]:
    """Deterministically build an ~8K-token multi-topic technical passage for long-context scoring."""
    blocks = [
        (
            "Section {idx}: Distributed KV-cache paging assigns fixed 16-token blocks across sequence slots. "
            "When slot {slot} advances to offset {off}, attention reads keys with rotary angle theta={theta:.6f} "
            "and verifies CRC32={crc}. Residual norm stays bounded at {norm:.4f} across layer {layer}.\n"
        ),
        (
            "Algorithm {idx}: def update_ewma_{idx}(prev: float, sample: float, alpha: float = 0.{a:02d}) -> float: "
            "return (1.0 - alpha) * prev + alpha * sample  # checksum={crc}, step={off}\n"
        ),
        (
            '{{"record_id":{idx},"layer":{layer},"slot":{slot},"offset":{off},'
            '"latency_us":{lat:.1f},"wire_bytes":{wb},"checksum":"{crc}"}}\n'
        ),
    ]
    parts: list[str] = ["# Long-Context Fidelity Probe (~8K Tokens)\n\n"]
    words = 6
    idx = 0
    while words < target_words:
        crc = hashlib.sha256(f"longctx:{idx}".encode("ascii")).hexdigest()[:8]
        tpl = blocks[idx % len(blocks)]
        line = tpl.format(
            idx=idx,
            slot=idx % 16,
            off=idx * 32,
            theta=1.0 / (10000.0 ** ((idx % 64) / 64.0)),
            crc=crc,
            norm=1.0 + ((idx * 17) % 97) / 1000.0,
            layer=idx % 48,
            a=10 + (idx % 80),
            lat=120.0 + (idx % 311) * 0.7,
            wb=4096 + (idx % 16) * 512,
        )
        parts.append(line)
        words += len(line.split())
        idx += 1
    return {
        "name": "long_ctx_8k_mixed",
        "domain": "long_ctx",
        "regime": "long_ctx",
        "text": "".join(parts),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def infer_domain_and_regime(prompt_name: str, n_positions: int) -> tuple[str, str]:
    """Infer `(domain, regime)` for any prompt name (compatible with both Stage-1 and glm53 wave prompts)."""
    low = prompt_name.lower()
    if "long_ctx" in low or "8k" in low or n_positions >= 2048:
        domain = "long_ctx"
        regime = "long_ctx"
    elif "nax" in low or "prefill" in low or "long_prompt" in low or n_positions > 128:
        domain = "mixed"
        regime = "long_prompt_gt128"
    else:
        regime = "short"
        if "code" in low or "rust" in low or "python" in low or "sql" in low:
            domain = "code"
        elif "math" in low or "algebra" in low or "prob" in low or "calc" in low:
            domain = "math"
        elif "json" in low:
            domain = "json"
        elif "reason" in low or "logic" in low:
            domain = "reasoning"
        elif "prose" in low or "systems" in low or "narrative" in low:
            domain = "prose"
        else:
            domain = "other"
    return domain, regime


def effective_cluster_count(weights: Sequence[int | float]) -> float:
    return evalstats.kish_effective_n(weights)


def exact_sign_test_pvalue(a_wins: int, b_wins: int) -> float:
    return evalstats.exact_binomial_two_sided(a_wins, b_wins)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    return evalstats.holm_adjust(p_values)


def _prompt_id(step: Mapping[str, Any]) -> str | None:
    label = step.get("prompt_token")
    if label is not None:
        return str(label) or None
    # Legacy captures from the native teacher-forced endpoint put the true prompt
    # token first. Their separate token field can instead hold the argmax.
    top = step.get("top_logprobs")
    return (str(next(iter(top))) or None) if isinstance(top, Mapping) and top else None


def _indexed(steps: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    indexed = {}
    for index, step in enumerate(steps):
        if not isinstance(step, Mapping):
            raise ValueError("invalid prompt step")
        position = step.get("position", index)
        if type(position) is not int or position < 0 or position in indexed:
            raise ValueError("invalid or repeated prompt position")
        indexed[position] = step
    return indexed


def _explicit_prompt_token_mismatch(base_step: Mapping[str, Any], quant_step: Mapping[str, Any]) -> bool:
    """Only compare teacher-forced observations with known, matching labels."""
    label = _prompt_id(base_step)
    return label is None or label != _prompt_id(quant_step)


def compute_position_metrics(
    base_step: Mapping[str, Any],
    quant_step: Mapping[str, Any],
    *,
    eps: float = 1e-12,
    floor_logprob: float = -30.0,
) -> dict[str, Any] | None:
    """Compute per-position coarsened DPI KL lower bound, heuristic imputed KL, top-1/5, and NLL.

    Expects step dicts with `top_logprobs: dict[str, float]` and optionally `prompt_token` / `prompt_logprob`.
    Returns `None` if either distribution is missing/empty or explicit `prompt_token` labels disagree.
    """
    if _explicit_prompt_token_mismatch(base_step, quant_step):
        return None
    b_raw = base_step.get("top_logprobs") or {}
    q_raw = quant_step.get("top_logprobs") or {}
    if not isinstance(b_raw, Mapping) or not isinstance(q_raw, Mapping) or not b_raw or not q_raw:
        return None

    b_items = [(str(k), float(v)) for k, v in b_raw.items() if math.isfinite(float(v))]
    q_map = {str(k): float(v) for k, v in q_raw.items() if math.isfinite(float(v))}
    if not b_items or not q_map:
        return None

    p_base_raw = {k: math.exp(min(0.0, v)) for k, v in b_items}
    b_sum = sum(p_base_raw.values())
    if b_sum > 1.0:
        p_base_raw = {k: v / b_sum for k, v in p_base_raw.items()}
        b_sum = 1.0
    r_base = max(0.0, 1.0 - b_sum)

    p_quant_raw = {k: math.exp(min(0.0, v)) for k, v in q_map.items()}
    q_sum = sum(p_quant_raw.values())
    if q_sum > 1.0:
        p_quant_raw = {k: v / q_sum for k, v in p_quant_raw.items()}
        q_sum = 1.0
    r_quant = max(0.0, 1.0 - q_sum)

    # 1. Valid coarsened DPI lower bound: partition V into shared top-K tokens S = supp(B) ∩ supp(Q)
    #    and a single lumped complement event C = V \ S (includes quant-only top-K mass).
    #    By the log-sum inequality, 0 <= kl_coarsened_lb <= full-vocab KL with zero imputation.
    shared_keys = [k for k in p_base_raw if k in p_quant_raw]
    kl_coarsened_lb = evalstats.coarsened_kl_lower_bound(p_base_raw, p_quant_raw)
    if not math.isfinite(kl_coarsened_lb):
        return None

    # 2. Heuristic top-K tail-imputed KL estimate (upper-side diagnostic; NOT an exact KL or LB).
    missing = [k for k, _ in b_items if k not in p_quant_raw]
    if missing:
        min_q_prob = min(p_quant_raw.values()) if p_quant_raw else math.exp(floor_logprob)
        tail_buckets = float(len(missing) + (1 if r_base > eps else 0))
        q_miss = max(eps, min(min_q_prob, r_quant / tail_buckets))
        r_quant_rem = max(eps, r_quant - q_miss * float(len(missing)))
    else:
        q_miss = eps
        r_quant_rem = max(eps, r_quant)

    kl_imputed = 0.0
    for k, pb in p_base_raw.items():
        if pb <= 0.0:
            continue
        pq = max(eps, p_quant_raw[k] if k in p_quant_raw else q_miss)
        kl_imputed += pb * (math.log(pb) - math.log(pq))
    if r_base > eps:
        kl_imputed += r_base * (math.log(r_base) - math.log(r_quant_rem))
    kl_imputed = max(0.0, kl_imputed)

    b_sorted = sorted(b_items, key=lambda kv: (-kv[1], kv[0]))
    q_sorted = sorted(q_map.items(), key=lambda kv: (-kv[1], kv[0]))
    base_top1 = b_sorted[0][0]
    quant_top1 = q_sorted[0][0]
    quant_top5 = {k for k, _ in q_sorted[:5]}
    top1_agree = base_top1 == quant_top1
    top5_agree = base_top1 in quant_top5

    # Teacher-forced NLL of the ground-truth prompt token when token identity is verified.
    # Prefer explicit `prompt_token`/`prompt_logprob`; when ingesting `glm53_quant_compare.v1`
    # captures (where `token`/`logprob` stored argmax), TensorFold `server/logprobs.zig:54`
    # preserves the true prompt token as the FIRST key of `top_logprobs` — verify identical
    # first key across base & candidate before trusting it as ground-truth NLL.
    b_nll: float | None = None
    q_nll: float | None = None
    nll_aligned = False
    b_plp = base_step.get("prompt_logprob")
    q_plp = quant_step.get("prompt_logprob")
    if isinstance(b_plp, (int, float)) and isinstance(q_plp, (int, float)) and math.isfinite(float(b_plp)) and math.isfinite(float(q_plp)):
        b_nll = max(0.0, -float(b_plp))
        q_nll = max(0.0, -float(q_plp))
        nll_aligned = True
    else:
        b_first_k = next(iter(b_raw.keys()))
        q_first_k = next(iter(q_raw.keys()))
        if str(b_first_k) == str(q_first_k):
            bv = float(b_raw[b_first_k])
            qv = float(q_raw[q_first_k])
            if math.isfinite(bv) and math.isfinite(qv):
                b_nll = max(0.0, -bv)
                q_nll = max(0.0, -qv)
                nll_aligned = True

    return {
        "kl_nats": kl_coarsened_lb,
        "kl_coarsened_lb_nats": kl_coarsened_lb,
        "kl_imputed_nats": kl_imputed,
        "top1_agree": top1_agree,
        "top5_agree": top5_agree,
        "base_nll": b_nll,
        "quant_nll": q_nll,
        "nll_aligned": nll_aligned,
        "delta_nll": (q_nll - b_nll) if (b_nll is not None and q_nll is not None) else None,
        "missing_from_quant_topk": len(missing),
        "shared_support_size": len(shared_keys),
        "base_support_size": len(b_items),
    }


def extract_prompt_logprob_steps(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized teacher-forced steps from an OpenAI `/v1/completions` `prompt_logprobs` response."""
    raw = doc.get("prompt_logprobs")
    if raw is None:
        choices = doc.get("choices") or []
        if choices and isinstance(choices[0], Mapping):
            raw = choices[0].get("prompt_logprobs")
    if not isinstance(raw, list):
        return []
    steps: list[dict[str, Any]] = []
    for position, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            continue
        top_map: dict[str, float] = {}
        actual_tok = ""
        actual_lp: float | None = None
        for tok_id, info in entry.items():
            if not isinstance(info, Mapping):
                continue
            lp_val = info.get("logprob")
            if lp_val is None:
                continue
            fv = float(lp_val)
            if not math.isfinite(fv):
                continue
            top_map[str(tok_id)] = fv
            # vLLM / TensorFold convention: rank == 1 is top-1, and the prompt's own token
            # is always included; prefer explicit `is_prompt_token` or first key if absent.
            if info.get("is_prompt_token") is True:
                if actual_tok:
                    raise ValueError("more than one prompt token at a position")
                actual_tok = str(tok_id)
                actual_lp = fv
        if not top_map:
            continue
        if not actual_tok:
            # TensorFold `/v1/completions` emits the actual prompt token as the first key in the
            # prompt_logprobs dict (with its exact logprob) followed by top-K candidates.
            first_key = next(iter(entry.keys()))
            if str(first_key) not in top_map:
                continue
            actual_tok = str(first_key)
            actual_lp = top_map[actual_tok]
        steps.append({
            "position": position,
            "token": actual_tok,
            "prompt_token": actual_tok,
            "logprob": actual_lp,
            "prompt_logprob": actual_lp,
            "top_logprobs": top_map,
        })
    return steps


def prompt_clustered_bootstrap_ci(
    prompt_sums: Sequence[tuple[float, int]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    include_zero_test: bool = True,
) -> dict[str, Any]:
    """Compute a deterministic prompt-clustered bootstrap 95% CI for a weighted mean.

    Each element of `prompt_sums` is `(sum_metric_over_prompt_units, unit_weight)`.
    Pass `unit_weight=1` and `sum=prompt_mean` for prompt-equal weighting, or
    `unit_weight=token_count` for token-weighted mean (check `effective_clusters`
    to spot single-long-prompt dominance). Set `include_zero_test=False` for
    strictly non-negative metrics (like per-candidate KL) where testing `> 0` is vacuous.
    """
    out = evalstats.clustered_bootstrap_ci(prompt_sums, n_boot=n_boot, seed=seed, alpha=alpha)
    out.update(prompts=sum(n > 0 for _, n in prompt_sums), tokens=sum(n for _, n in prompt_sums))
    if include_zero_test:
        out["ci_excludes_zero"] = out["ci_lo"] is not None and (out["ci_lo"] > 0 or out["ci_hi"] < 0)
    return out


def load_capture(path: Path) -> dict[str, Any]:
    """Load either a `quant_quality_capture.v1` file or a `glm53_quant_compare.v1` capture file."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key in evaluation capture")
        return obj

    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(doc, dict) or doc.get("schema") not in (CAPTURE_SCHEMA, "hybridafd.glm53_quant_compare.v1"):
        raise ValueError("expected a supported evaluation capture")
    schema = str(doc.get("schema") or "")
    run_spec = doc.get("run_spec") if isinstance(doc.get("run_spec"), Mapping) else {}
    slug = str(run_spec.get("slug") or doc.get("slug") or path.stem)
    label = str(doc.get("label") or doc.get("variant") or slug)

    # Extract teacher-forced prompt steps from either format
    steps_map: dict[str, list[dict[str, Any]]] = {}
    prompt_meta: dict[str, dict[str, str]] = {}
    if isinstance(doc.get("prompts"), Mapping):
        for pname, pval in doc["prompts"].items():
            if isinstance(pval, Mapping) and isinstance(pval.get("steps"), list):
                steps_map[str(pname)] = list(pval["steps"])
                d0, r0 = infer_domain_and_regime(str(pname), len(pval["steps"]))
                prompt_meta[str(pname)] = {
                    "domain": str(pval.get("domain") or d0),
                    "regime": str(pval.get("regime") or r0),
                }
            elif isinstance(pval, list):
                steps_map[str(pname)] = list(pval)
                d0, r0 = infer_domain_and_regime(str(pname), len(pval))
                prompt_meta[str(pname)] = {"domain": d0, "regime": r0}
    elif isinstance(doc.get("logprobs"), Mapping) and isinstance(doc["logprobs"].get("steps"), Mapping):
        for pname, plist in doc["logprobs"]["steps"].items():
            if isinstance(plist, list):
                steps_map[str(pname)] = list(plist)
                d0, r0 = infer_domain_and_regime(str(pname), len(plist))
                prompt_meta[str(pname)] = {"domain": d0, "regime": r0}

    if not steps_map or not any(steps_map.values()):
        raise ValueError("capture has no prompt observations")
    # Extract optional speed + hardware + split metadata when present (e.g. glm53_quant_compare.v1)
    c1 = doc.get("c1") if isinstance(doc.get("c1"), Mapping) else {}
    c1_off = doc.get("c1_draft_off") if isinstance(doc.get("c1_draft_off"), Mapping) else {}
    conc = doc.get("concurrency") if isinstance(doc.get("concurrency"), Mapping) else {}
    prefill = doc.get("prefill") if isinstance(doc.get("prefill"), Mapping) else {}
    c1_afd = c1.get("afd_stats") if isinstance(c1.get("afd_stats"), Mapping) else {}

    def _prefill_tok_s(key: str) -> float | None:
        v = prefill.get(key)
        if isinstance(v, Mapping):
            t = v.get("tok_s") or v.get("prefill_tok_s")
            return float(t) if isinstance(t, (int, float)) else None
        return float(v) if isinstance(v, (int, float)) else None

    def _conc_agg(key: str) -> float | None:
        v = conc.get(key)
        if isinstance(v, Mapping):
            t = v.get("aggregate_tok_s")
            return float(t) if isinstance(t, (int, float)) else None
        return None

    rtx_quant = str(run_spec.get("rtx_quant") or doc.get("rtx_quant") or doc.get("variant") or "")
    remote_quant = str(
        run_spec.get("remote_quant")
        or doc.get("remote_quant")
        or (rtx_quant if not run_spec.get("allow_mixed") else "")
    )
    local_layers = run_spec.get("local_layers")
    if local_layers is None:
        local_layers = c1_afd.get("local_layers")
    local_mask = run_spec.get("local_mask")
    speed = {
        "c1_tok_s": float(c1["pooled_tok_s"]) if isinstance(c1.get("pooled_tok_s"), (int, float)) else None,
        "c1_code_tok_s": (
            float(c1["by_category_tok_s"]["code"])
            if isinstance(c1.get("by_category_tok_s"), Mapping)
            and isinstance(c1["by_category_tok_s"].get("code"), (int, float))
            else None
        ),
        "c1_draft_off_tok_s": (
            float(c1_off["pooled_tok_s"]) if isinstance(c1_off.get("pooled_tok_s"), (int, float)) else None
        ),
        "c4_agg_tok_s": _conc_agg("C4"),
        "c8_agg_tok_s": _conc_agg("C8"),
        "c16_agg_tok_s": _conc_agg("C16"),
        "prefill_8k_tok_s": _prefill_tok_s("8K_cold") or _prefill_tok_s("8K"),
        "prefill_32k_tok_s": _prefill_tok_s("32K_cold") or _prefill_tok_s("32K"),
        "drafter_accept_rate": (
            float(c1_afd["drafter_accept_rate"])
            if isinstance(c1_afd.get("drafter_accept_rate"), (int, float))
            else None
        ),
        "swap_used_mb": (
            float(c1_afd["swap_used_mb"])
            if isinstance(c1_afd.get("swap_used_mb"), (int, float))
            else None
        ),
    }

    return {
        "path": str(path),
        "capture_sha256": hashlib.sha256(raw).hexdigest(),
        "hardware": doc.get("hardware"),
        "exercise": doc.get("exercise"),
        "corpus_sha256": doc.get("corpus_sha256"),
        "run_spec": dict(run_spec),
        "schema": schema,
        "slug": slug,
        "label": label,
        "model_id": str(doc.get("model_id") or ""),
        # Legacy provider IDs name the quantized variant. The schema identifies its family.
        "family": "glm53_flash" if schema == "hybridafd.glm53_quant_compare.v1" else
                  str(doc.get("model_family") or doc.get("model_id") or ""),
        "repo": str(doc.get("repo") or ""),
        "quant_cuda": rtx_quant,
        "quant_mac": remote_quant or rtx_quant,
        "allow_mixed": bool(run_spec.get("allow_mixed", False)),
        "local_layers": local_layers,
        "local_mask": local_mask,
        "steps": steps_map,
        "prompt_meta": prompt_meta,
        "speed": speed,
    }


def _summarize_kl_vector(
    kls: Sequence[float],
    top1_hits: int,
    top5_hits: int,
    base_nlls: Sequence[float],
    quant_nlls: Sequence[float],
    *,
    kls_imputed: Sequence[float] | None = None,
) -> dict[str, Any]:
    n = len(kls)
    if n == 0:
        return {
            "positions": 0,
            "mean_kl": None,
            "mean_kl_coarsened_lb": None,
            "mean_kl_imputed": None,
            "std_kl": None,
            "median_kl": None,
            "p95_kl": None,
            "p99_kl": None,
            "max_kl": None,
            "top1_agreement_pct": None,
            "top5_agreement_pct": None,
            "greedy_flip_rate_pct": None,
            "base_ppl": None,
            "quant_ppl": None,
            "delta_ppl": None,
            "delta_nll": None,
        }
    s = sorted(kls)
    mean_kl = sum(s) / float(n)
    mean_kl_imp = (
        round(sum(kls_imputed) / float(len(kls_imputed)), 6)
        if kls_imputed and len(kls_imputed) == n
        else None
    )
    std_kl = statistics.stdev(s) if n > 1 else 0.0
    t1 = 100.0 * float(top1_hits) / float(n)
    t5 = 100.0 * float(top5_hits) / float(n)

    base_ppl = None
    quant_ppl = None
    delta_ppl = None
    delta_nll = None
    if base_nlls and len(base_nlls) == len(quant_nlls):
        b_mean_nll = sum(base_nlls) / float(len(base_nlls))
        q_mean_nll = sum(quant_nlls) / float(len(quant_nlls))
        base_ppl = round(math.exp(min(50.0, b_mean_nll)), 4)
        quant_ppl = round(math.exp(min(50.0, q_mean_nll)), 4)
        delta_ppl = round(quant_ppl - base_ppl, 4)
        delta_nll = round(q_mean_nll - b_mean_nll, 6)

    return {
        "positions": n,
        "mean_kl": round(mean_kl, 6),
        "mean_kl_coarsened_lb": round(mean_kl, 6),
        "mean_kl_imputed": mean_kl_imp,
        "std_kl": round(std_kl, 6),
        "median_kl": round(_percentile(s, 0.50), 6),
        "p95_kl": round(_percentile(s, 0.95), 6),
        "p99_kl": round(_percentile(s, 0.99), 6),
        "max_kl": round(s[-1], 6),
        "top1_agreement_pct": round(t1, 2),
        "top5_agreement_pct": round(t5, 2),
        "greedy_flip_rate_pct": round(100.0 - t1, 2),
        "base_ppl": base_ppl,
        "quant_ppl": quant_ppl,
        "delta_ppl": delta_ppl,
        "delta_nll": delta_nll,
    }


def evaluate_candidate_vs_base(
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Score one candidate capture against the base reference on all aligned teacher-forced positions."""
    b_steps_map = base["steps"]
    c_steps_map = cand["steps"]
    common_prompts = sorted(set(b_steps_map.keys()) & set(c_steps_map.keys()))

    all_kls: list[float] = []
    all_kls_imp: list[float] = []
    all_t1 = 0
    all_t5 = 0
    all_b_nll: list[float] = []
    all_q_nll: list[float] = []

    aligned_positions = 0
    nll_aligned_positions = 0
    nll_unaligned_positions = 0
    dropped_positions = 0
    largest = None
    misaligned_positions = 0
    length_mismatch_positions = 0

    by_domain: dict[str, dict[str, Any]] = {}
    by_regime: dict[str, dict[str, Any]] = {}
    per_prompt: dict[str, dict[str, Any]] = {}
    kl_prompt_sums: list[tuple[float, int]] = []
    kl_prompt_equal: list[tuple[float, int]] = []
    dnll_prompt_sums: list[tuple[float, int]] = []
    prompt_vectors: dict[str, dict[int, float]] = {}
    prompt_mean_kl: dict[str, float] = {}
    prompt_dnll_vectors: dict[str, list[float]] = {}

    def _bucket(mapping: dict[str, dict[str, Any]], key: str) -> dict[str, Any]:
        if key not in mapping:
            mapping[key] = {"kls": [], "kls_imp": [], "t1": 0, "t5": 0, "b_nll": [], "q_nll": []}
        return mapping[key]

    for pname in common_prompts:
        bs = _indexed(b_steps_map[pname])
        cs = _indexed(c_steps_map[pname])
        missing = len(bs.keys() ^ cs.keys())
        length_mismatch_positions += abs(len(bs) - len(cs))
        dropped_positions += missing
        common = sorted(bs.keys() & cs.keys())
        n = len(common)
        if n == 0:
            continue
        meta = (base.get("prompt_meta") or {}).get(pname) or {}
        d0, r0 = infer_domain_and_regime(pname, n)
        domain = str(meta.get("domain") or d0)
        regime = str(meta.get("regime") or r0)
        db = _bucket(by_domain, domain)
        rb = _bucket(by_regime, regime)

        p_kls: list[float] = []
        p_kls_imp: list[float] = []
        p_t1 = 0
        p_t5 = 0
        p_b_nll: list[float] = []
        p_q_nll: list[float] = []
        p_dnll: list[float] = []

        by_position = {}
        for idx in common:
            if _explicit_prompt_token_mismatch(bs[idx], cs[idx]):
                misaligned_positions += 1
                dropped_positions += 1
                continue
            m = compute_position_metrics(bs[idx], cs[idx])
            if m is None:
                dropped_positions += 1
                continue
            aligned_positions += 1
            kl = float(m["kl_coarsened_lb_nats"])
            kl_imp = float(m["kl_imputed_nats"])
            if largest is None or largest["value"] < kl:
                largest = {"value": kl, "position": idx, "prompt": pname}
            by_position[idx] = kl
            p_kls.append(kl)
            p_kls_imp.append(kl_imp)
            all_kls.append(kl)
            all_kls_imp.append(kl_imp)
            db["kls"].append(kl)
            db["kls_imp"].append(kl_imp)
            rb["kls"].append(kl)
            rb["kls_imp"].append(kl_imp)
            if m["top1_agree"]:
                p_t1 += 1
                all_t1 += 1
                db["t1"] += 1
                rb["t1"] += 1
            if m["top5_agree"]:
                p_t5 += 1
                all_t5 += 1
                db["t5"] += 1
                rb["t5"] += 1
            if m["base_nll"] is not None and m["quant_nll"] is not None:
                nll_aligned_positions += 1
                bn = float(m["base_nll"])
                qn = float(m["quant_nll"])
                p_b_nll.append(bn)
                p_q_nll.append(qn)
                p_dnll.append(qn - bn)
                all_b_nll.append(bn)
                all_q_nll.append(qn)
                db["b_nll"].append(bn)
                db["q_nll"].append(qn)
                rb["b_nll"].append(bn)
                rb["q_nll"].append(qn)
            else:
                nll_unaligned_positions += 1

        if p_kls:
            p_mean = sum(p_kls) / float(len(p_kls))
            per_prompt[pname] = {
                "domain": domain,
                "regime": regime,
                **_summarize_kl_vector(p_kls, p_t1, p_t5, p_b_nll, p_q_nll, kls_imputed=p_kls_imp),
            }
            kl_prompt_sums.append((sum(p_kls), len(p_kls)))
            kl_prompt_equal.append((p_mean, 1))
            prompt_vectors[pname] = by_position
            prompt_mean_kl[pname] = p_mean
            if p_dnll:
                dnll_prompt_sums.append((sum(p_dnll), len(p_dnll)))
                prompt_dnll_vectors[pname] = p_dnll

    if largest is not None:
        total_kl = math.fsum(all_kls)
        largest["share_of_lb"] = largest["value"] / total_kl if total_kl > 0 else 0.0
    overall = _summarize_kl_vector(all_kls, all_t1, all_t5, all_b_nll, all_q_nll, kls_imputed=all_kls_imp)
    kl_ci = prompt_clustered_bootstrap_ci(kl_prompt_sums, n_boot=n_boot, seed=seed, include_zero_test=False)
    kl_prompt_eq_ci = prompt_clustered_bootstrap_ci(kl_prompt_equal, n_boot=n_boot, seed=seed + 17, include_zero_test=False)
    dnll_ci = prompt_clustered_bootstrap_ci(dnll_prompt_sums, n_boot=n_boot, seed=seed + 1, include_zero_test=True)
    overall["prompt_equal_mean_kl"] = kl_prompt_eq_ci["mean"]
    overall["effective_prompt_clusters"] = kl_ci["effective_clusters"]

    # Upper-bounded fidelity-to-base index in (0, 1]: exp(-mean_kl_coarsened_lb)
    # (1.0 whenever observed shared top-K + complement distributions match base)
    mean_kl_val = overall["mean_kl"]
    fidelity_retention = round(math.exp(-mean_kl_val), 6) if mean_kl_val is not None else None

    return {
        "slug": cand["slug"],
        "capture_sha256": cand.get("capture_sha256"),
        "hardware": cand.get("hardware"),
        "exercise": cand.get("exercise"),
        "label": cand["label"],
        "quant_cuda": cand["quant_cuda"],
        "quant_mac": cand["quant_mac"],
        "allow_mixed": cand["allow_mixed"],
        "local_layers": cand["local_layers"],
        "local_mask": cand["local_mask"],
        "speed": cand["speed"],
        "overall": overall,
        "largest_position": largest,
        "alignment": {
            "prompts_common": len(common_prompts),
            "unmatched_prompts": sorted(b_steps_map.keys() ^ c_steps_map.keys()),
            "prompts_scored": len(per_prompt),
            "aligned_positions": aligned_positions,
            "nll_aligned_positions": nll_aligned_positions,
            "nll_unaligned_positions": nll_unaligned_positions,
            "dropped_positions": dropped_positions,
            "misaligned_positions": misaligned_positions,
            "length_mismatch_positions": length_mismatch_positions,
        },
        "kl_bootstrap_95ci": kl_ci,
        "prompt_equal_kl_bootstrap_95ci": kl_prompt_eq_ci,
        "delta_nll_bootstrap_95ci": dnll_ci,
        "fidelity_retention_exp_neg_kl": fidelity_retention,
        "by_domain": {
            k: _summarize_kl_vector(v["kls"], v["t1"], v["t5"], v["b_nll"], v["q_nll"], kls_imputed=v["kls_imp"])
            for k, v in sorted(by_domain.items())
        },
        "by_regime": {
            k: _summarize_kl_vector(v["kls"], v["t1"], v["t5"], v["b_nll"], v["q_nll"], kls_imputed=v["kls_imp"])
            for k, v in sorted(by_regime.items())
        },
        "per_prompt": per_prompt,
        "_prompt_kl_vectors": prompt_vectors,
        "_prompt_mean_kl": prompt_mean_kl,
        "_prompt_dnll_vectors": prompt_dnll_vectors,
    }


def compute_pairwise_tests(
    evals: Sequence[Mapping[str, Any]],
    *,
    base_slug: str | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    tie_eps: float = 1e-12,
) -> list[dict[str, Any]]:
    """Run paired prompt-equal sign tests (+ Holm-Bonferroni FWER) & bootstrap CIs across non-base pairs `(A, B)`.

    Excludes `base_slug` when provided because `KL(base, base) == 0` makes base-vs-candidate
    sign tests tautological (`M-0` by definition) and inflates the Holm family size.
    Reports `delta_kl = KL(A) - KL(B)` on the coarsened DPI KL lower bound.
    `significant_holm` requires Holm-Bonferroni adjusted two-sided binomial sign-test
    `sign_p_holm < 0.05` across all tested non-base pairs.
    """
    filtered = [ev for ev in evals if base_slug is None or str(ev.get("slug")) != str(base_slug)]
    pairs: list[dict[str, Any]] = []
    raw_sign_ps: list[float] = []
    for i in range(len(filtered)):
        for j in range(i + 1, len(filtered)):
            a = filtered[i]
            b = filtered[j]
            va = a.get("_prompt_kl_vectors") or {}
            vb = b.get("_prompt_kl_vectors") or {}
            shared = sorted(set(va.keys()) & set(vb.keys()))
            prompt_diffs_tok: list[tuple[float, int]] = []
            prompt_diffs_eq: list[tuple[float, int]] = []
            a_wins = 0
            b_wins = 0
            ties = 0
            for pname in shared:
                ka = va[pname]
                kb = vb[pname]
                aligned = sorted(ka.keys() & kb.keys())
                n = len(aligned)
                if n > 0:
                    delta = math.fsum(ka[t] - kb[t] for t in aligned)
                    prompt_diffs_tok.append((delta, n))
                    diff_mean = delta / n
                    prompt_diffs_eq.append((diff_mean, 1))
                    if diff_mean < -tie_eps:
                        a_wins += 1
                    elif diff_mean > tie_eps:
                        b_wins += 1
                    else:
                        ties += 1
            ci_tok = prompt_clustered_bootstrap_ci(prompt_diffs_tok, n_boot=n_boot, seed=seed + i * 31 + j)
            ci_eq = prompt_clustered_bootstrap_ci(prompt_diffs_eq, n_boot=n_boot, seed=seed + 997 + i * 31 + j)
            sign_p = exact_sign_test_pvalue(a_wins, b_wins)
            raw_sign_ps.append(sign_p)
            pairs.append(
                {
                    "a": str(a["slug"]),
                    "b": str(b["slug"]),
                    "metric": "kl_coarsened_lb_a_minus_b_nats",
                    "mean": ci_tok["mean"],
                    "ci_lo": ci_tok["ci_lo"],
                    "ci_hi": ci_tok["ci_hi"],
                    "prompts": ci_tok["prompts"],
                    "tokens": ci_tok["tokens"],
                    "effective_clusters": ci_tok["effective_clusters"],
                    "bootstrap_ci_excludes_zero": ci_tok["ci_excludes_zero"],
                    "prompt_equal_delta_kl": ci_eq["mean"],
                    "prompt_equal_ci_lo": ci_eq["ci_lo"],
                    "prompt_equal_ci_hi": ci_eq["ci_hi"],
                    "a_wins": a_wins,
                    "b_wins": b_wins,
                    "ties": ties,
                    "sign_p_value": sign_p,
                    "sign_p_holm": 1.0,
                    "significant_holm": False,
                    "significant_winner": None,
                }
            )

    holm_ps = holm_bonferroni_adjust(raw_sign_ps)
    for pair, p_holm in zip(pairs, holm_ps):
        pair["sign_p_holm"] = p_holm
        pair["family_m"] = len(pairs)
        lo, hi = pair["prompt_equal_ci_lo"], pair["prompt_equal_ci_hi"]
        direction = lo is not None and (
            (hi < 0 and pair["a_wins"] > pair["b_wins"]) or (lo > 0 and pair["b_wins"] > pair["a_wins"])
        )
        sig_h = p_holm < 0.05
        pair["verdict"] = "clears_holm" if sig_h and direction else "no_call"
        # Preserve existing v1 report fields. Progress events only expose the verdict.
        pair["significant_holm"] = sig_h
        if pair["verdict"] == "clears_holm":
            if pair["a_wins"] > pair["b_wins"]:
                pair["significant_winner"] = pair["a"]
            elif pair["b_wins"] > pair["a_wins"]:
                pair["significant_winner"] = pair["b"]
    return pairs


def compute_speed_fidelity_pareto(
    evals: Sequence[Mapping[str, Any]],
    *,
    speed_metric: str = "c1_tok_s",
    kl_metric: str = "mean_kl",
) -> dict[str, Any]:
    """Compute exact 2D Speed vs. Fidelity-to-Base Pareto frontier over `(kl_metric, speed)`.

    Fidelity axis: lower `overall[kl_metric]` (`mean_kl` token-weighted LB or `prompt_equal_mean_kl` LB).
    Speed axis: higher `speed[speed_metric]` (default `c1_tok_s`; supports `c8_agg_tok_s`, `prefill_32k_tok_s`).
    """
    eligible: list[dict[str, Any]] = []
    for ev in evals:
        kl = (ev.get("overall") or {}).get(kl_metric)
        spd = (ev.get("speed") or {}).get(speed_metric)
        if kl is None or spd is None or float(spd) <= 0.0:
            continue
        eligible.append(
            {
                "slug": ev["slug"],
                "quant_cuda": ev["quant_cuda"],
                "quant_mac": ev["quant_mac"],
                "local_layers": ev["local_layers"],
                "local_mask": ev["local_mask"],
                "kl_metric": kl_metric,
                "kl_value": float(kl),
                "mean_kl": (ev.get("overall") or {}).get("mean_kl"),
                "prompt_equal_mean_kl": (ev.get("overall") or {}).get("prompt_equal_mean_kl"),
                "mean_kl_imputed": (ev.get("overall") or {}).get("mean_kl_imputed"),
                "p95_kl": (ev.get("overall") or {}).get("p95_kl"),
                "top1_agreement_pct": (ev.get("overall") or {}).get("top1_agreement_pct"),
                "fidelity_retention": float(ev["fidelity_retention_exp_neg_kl"]),
                speed_metric: float(spd),
            }
        )
    if not eligible:
        return {
            "speed_metric": speed_metric,
            "kl_metric": kl_metric,
            "fastest": None,
            "highest_fidelity": None,
            "frontier": [],
            "dominated": [],
        }

    rows = evalstats.frontier_2d([dict(r, id=r["slug"]) for r in eligible],
                                 minimize="kl_value", maximize=speed_metric)
    ordered = sorted(eligible, key=lambda r: (r["kl_value"], -r[speed_metric], r["slug"]))
    included = {r["id"] for r in rows}
    frontier = [r for r in ordered if r["slug"] in included]
    dominated = [r for r in ordered if r["slug"] not in included]
    fastest = frontier[-1]
    highest_fid = frontier[0]
    return {
        "speed_metric": speed_metric,
        "kl_metric": kl_metric,
        "fastest": fastest,
        "highest_fidelity": highest_fid,
        "frontier": frontier,
        "dominated": dominated,
    }


def _http_post_json(url: str, payload: Mapping[str, Any], *, timeout_s: float = 180.0, api_key: str = "") -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection error calling {url}: {exc}") from exc


def capture_from_server(
    base_url: str,
    *,
    slug: str,
    model: str = "",
    quant_cuda: str = "",
    quant_mac: str = "",
    local_layers: int | None = None,
    local_mask: str | None = None,
    top_logprobs: int = DEFAULT_TOP_LOGPROBS,
    include_long_ctx: bool = False,
    api_key: str = "",
    timeout_s: float = 180.0,
    progress=None,
    hardware=None,
) -> dict[str, Any]:
    """Capture teacher-forced `prompt_logprobs` from a live OpenAI `/v1/completions` endpoint."""
    url = base_url.rstrip("/") + "/v1/completions"
    corpus = list(STAGE1_CORPUS)
    if include_long_ctx:
        corpus.append(build_long_context_passage())

    prompts_out: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    total_tokens = 0
    t0 = time.monotonic()

    corpus_hash = _panel_hash(corpus)
    if progress is not None:
        progress.begin(dict(slug=slug, quant_cuda=quant_cuda, quant_mac=quant_mac or quant_cuda,
                            local_layers=local_layers, local_mask=local_mask, model_id=model,
                            corpus_sha256=corpus_hash, label=slug, speed={}, hardware=hardware,
                            allow_mixed=bool(quant_cuda and quant_mac and quant_cuda != quant_mac)))
    for item in corpus:
        pname = str(item["name"])
        payload: dict[str, Any] = {
            "prompt": item["text"],
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": int(top_logprobs),
        }
        if model:
            payload["model"] = model
        try:
            doc = _http_post_json(url, payload, timeout_s=timeout_s, api_key=api_key)
            steps = extract_prompt_logprob_steps(doc)
            if not steps:
                errors[pname] = "server returned empty prompt_logprobs"
                continue
            prompts_out[pname] = {
                "domain": item["domain"],
                "regime": item["regime"],
                "positions": len(steps),
                "steps": steps,
            }
            total_tokens += len(steps)
        except Exception as exc:  # noqa: BLE001
            errors[pname] = str(exc)
            continue
        if progress is not None:
            progress.update(pname, steps)

    return {
        "schema": CAPTURE_SCHEMA,
        "hardware": hardware_block(hardware),
        "corpus_sha256": corpus_hash,
        "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slug": slug,
        "label": slug,
        "model_id": model,
        "url": base_url,
        "top_logprobs": int(top_logprobs),
        "wall_s": round(time.monotonic() - t0, 2),
        "prompts_ok": len(prompts_out),
        "prompts_total": len(corpus),
        "tokens_scored": total_tokens,
        "errors": errors,
        "run_spec": {
            "slug": slug,
            "rtx_quant": quant_cuda,
            "remote_quant": quant_mac or quant_cuda,
            "allow_mixed": bool(quant_cuda and quant_mac and quant_cuda != quant_mac),
            "local_layers": local_layers,
            "local_mask": local_mask,
        },
        "prompts": prompts_out,
    }


def compare_captures(
    base_path: Path,
    candidate_paths: Sequence[Path],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare one base capture against one or more candidate captures (including self-base)."""
    base = load_capture(base_path)
    cands = [load_capture(p) for p in candidate_paths]
    # Include base as a reference row if not already listed
    seen_slugs = {c["slug"] for c in cands}
    if len(seen_slugs) != len(cands):
        raise ValueError("duplicate configuration in comparison")
    if any(c["slug"] == base["slug"] and Path(c["path"]).resolve() != base_path.resolve() for c in cands):
        raise ValueError("a distinct reference repeat needs a distinct configuration ID")
    all_cands = ([base] if base["slug"] not in seen_slugs else []) + cands

    for key in ("family", "corpus_sha256"):
        if len({c[key] for c in all_cands if c.get(key)}) > 1:
            raise ValueError("mismatched evaluation input: " + key)
    raw_evals = [evaluate_candidate_vs_base(base, c, n_boot=n_boot, seed=seed) for c in all_cands]
    pairwise = compute_pairwise_tests(raw_evals, base_slug=base["slug"], n_boot=n_boot, seed=seed)

    # Strip internal per-token arrays before serialization
    clean_evals = [
        {k: v for k, v in ev.items() if not k.startswith("_")}
        for ev in raw_evals
    ]
    pareto_c1 = compute_speed_fidelity_pareto(clean_evals, speed_metric="c1_tok_s", kl_metric="mean_kl")
    pareto_c1_peq = compute_speed_fidelity_pareto(clean_evals, speed_metric="c1_tok_s", kl_metric="prompt_equal_mean_kl")
    pareto_c8 = compute_speed_fidelity_pareto(clean_evals, speed_metric="c8_agg_tok_s", kl_metric="mean_kl")
    pareto_pf32 = compute_speed_fidelity_pareto(clean_evals, speed_metric="prefill_32k_tok_s", kl_metric="mean_kl")

    return {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_slug": base["slug"],
        "hardware": hardware_block(base["hardware"]),
        "model_id": base["model_id"],
        "model_family": base["family"],
        "corpus_sha256": base["corpus_sha256"],
        "base_path": str(base_path),
        "bootstrap_samples": int(n_boot),
        "bootstrap_seed": seed,
        "holm_family": {"id": "paired_screen", "m": len(pairwise), "scope": "all non-reference pairs"},
        "kl_method": "coarsened_dpi_lower_bound_primary_with_imputed_diagnostic",
        "candidates": clean_evals,
        "pairwise_kl_tests": pairwise,
        "pareto": {
            "c1_tok_s": pareto_c1,
            "c1_tok_s_prompt_equal": pareto_c1_peq,
            "c8_agg_tok_s": pareto_c8,
            "prefill_32k_tok_s": pareto_pf32,
        },
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a compact, readable Markdown report of Stage 1 fidelity-to-base + Speed-Fidelity Pareto."""
    lines = [
        f"# Stage 1 Quant Fidelity-to-Base & Speed Pareto Report (Base: `{report['base_slug']}`)",
        "",
        "> **Note:** KL measures **fidelity to the base reference**, not task intelligence. "
        "`KL (LB)` is the valid coarsened Data-Processing-Inequality lower bound over shared top-K support + lumped complement; "
        "`Imputed KL` is an upper-side tail-imputed diagnostic. Pairwise significance requires Holm-Bonferroni FWER `< 0.05` on the exact two-sided prompt sign test.",
        "",
        "| Config | CUDA / Mac Quant | Split | Pos (Drop) | N_eff | Base PPL | Quant PPL | ΔPPL | Prompt-Eq KL (LB) | Tok-Wtd KL (LB) | Imputed KL | Top-1 | C=1 tok/s |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report.get("candidates") or []:
        ov = c.get("overall") or {}
        al = c.get("alignment") or {}
        spd = c.get("speed") or {}
        split = c["local_mask"] if c.get("local_mask") else (f"K={c['local_layers']}" if c.get("local_layers") is not None else "—")
        qpair = f"{c.get('quant_cuda') or '—'} / {c.get('quant_mac') or '—'}"
        pos_str = f"{ov.get('positions', 0)} ({al.get('dropped_positions', 0)})"
        lines.append(
            "| `{slug}` | `{qpair}` | `{split}` | {pos} | {neff} | {bppl} | {qppl} | {dppl} | {peq} | {kl} | {imp} | {t1} | {c1} |".format(
                slug=c["slug"],
                qpair=qpair,
                split=split,
                pos=pos_str,
                neff=f"{ov['effective_prompt_clusters']:.2f}" if ov.get("effective_prompt_clusters") is not None else "—",
                bppl=f"{ov['base_ppl']:.3f}" if ov.get("base_ppl") is not None else "—",
                qppl=f"{ov['quant_ppl']:.3f}" if ov.get("quant_ppl") is not None else "—",
                dppl=f"{ov['delta_ppl']:+.3f}" if ov.get("delta_ppl") is not None else "—",
                peq=f"`{ov['prompt_equal_mean_kl']:.4f}`" if ov.get("prompt_equal_mean_kl") is not None else "—",
                kl=f"`{ov['mean_kl']:.4f}`" if ov.get("mean_kl") is not None else "—",
                imp=f"{ov['mean_kl_imputed']:.4f}" if ov.get("mean_kl_imputed") is not None else "—",
                t1=f"{ov['top1_agreement_pct']:.1f}%" if ov.get("top1_agreement_pct") is not None else "—",
                c1=f"{spd['c1_tok_s']:.1f}" if spd.get("c1_tok_s") is not None else "—",
            )
        )

    p_c1 = (report.get("pareto") or {}).get("c1_tok_s") or {}
    if p_c1.get("frontier"):
        lines += ["", "## 2D Speed vs. Fidelity-to-Base Pareto Frontier (`c1_tok_s` vs. `mean_kl` LB)", ""]
        fast = p_c1["fastest"]
        best = p_c1["highest_fidelity"]
        lines.append(f"- **Fastest:** `{fast['slug']}` (`{fast['c1_tok_s']:.1f} tok/s`, coarsened LB KL `{fast['mean_kl']:.4f}` nats)")
        lines.append(f"- **Highest Fidelity to Base:** `{best['slug']}` (coarsened LB KL `{best['mean_kl']:.4f}` nats, `{best['c1_tok_s']:.1f} tok/s`)")
        f_names = ", ".join(f"`{r['slug']}`" for r in p_c1["frontier"])
        lines.append(f"- **Pareto-Optimal Frontier ({len(p_c1['frontier'])}):** {f_names}")
        if p_c1.get("dominated"):
            d_names = ", ".join(f"`{r['slug']}`" for r in p_c1["dominated"])
            lines.append(f"- **Pareto-Dominated ({len(p_c1['dominated'])}):** {d_names}")
        p_c1_peq = (report.get("pareto") or {}).get("c1_tok_s_prompt_equal") or {}
        if p_c1_peq.get("frontier"):
            peq_names = ", ".join(f"`{r['slug']}`" for r in p_c1_peq["frontier"])
            lines.append(f"- **Prompt-Equal KL Frontier ({len(p_c1_peq['frontier'])}):** {peq_names}")

    all_pairs = report.get("pairwise_kl_tests") or []
    sig_pairs = [p for p in all_pairs if p.get("verdict") == "clears_holm"]
    lines += ["", f"## Holm-Bonferroni Pairwise KL Sign Tests ({len(all_pairs)} Pairs Tested, FWER < 0.05)", ""]
    if sig_pairs:
        for p in sig_pairs:
            lines.append(
                f"- `{p['a']}` vs `{p['b']}`: wins `{p['a_wins']}-{p['b_wins']}` (ties `{p['ties']}`), "
                f"prompt-eq ΔKL = `{p['prompt_equal_delta_kl']:+.5f}`, "
                f"sign p = `{p['sign_p_value']:.4f}`, Holm p = `{p['sign_p_holm']:.4f}` (aligned prompt pairs)"
            )
    else:
        lines.append(f"- No paired directional finding met the confidence and Holm-Bonferroni criteria at FWER `< 0.05` across {len(all_pairs)} tested pairs.")
    return "\n".join(lines) + "\n"


def _panel_hash(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _interval(ci):
    return None if ci["ci_lo"] is None else [ci["ci_lo"], ci["ci_hi"]]


class FidelityProgress:
    """Score successive, complete prompts on exactly the corresponding reference panel."""

    def __init__(self, stream, base, floor, roster, hardware, n_boot, *, live=False):
        self.stream, self.base, self.floor, self.n_boot = stream, base, floor, n_boot
        self.total = sum(map(len, base["steps"].values()))
        if not self.total:
            raise ValueError("empty reference")
        nonbase = len(roster) - 1
        self.m = 0 if live else nonbase * (nonbase - 1) // 2
        stream.start(model=base["model_id"] or "unknown", hardware=hardware_block(hardware or base["hardware"]),
                     base=base["slug"], floor=None if not floor else floor["slug"], roster=roster,
                     suites=[], holm_family=dict(id="paired_screen", m=self.m,
                                               scope="capture only" if live else "all non-reference pairs"),
                     emitter="capture" if live else "replay",
                     corpus_sha256=base.get("corpus_sha256") or _panel_hash({
                         name: [(pos, _prompt_id(step)) for pos, step in _indexed(rows).items()]
                         for name, rows in base["steps"].items()}))

    def begin(self, c):
        self.seen = {}
        self.candidate = c
        self.last = None
        if c.get("corpus_sha256") and self.base.get("corpus_sha256") and c["corpus_sha256"] != self.base["corpus_sha256"]:
            raise ValueError("mismatched reference panel")
        family = c.get("family") or c.get("model_id")
        if family and self.base.get("family") and family != self.base["family"]:
            raise ValueError("mismatched reference model")
        slug = c["slug"]
        role = "base" if slug == self.base["slug"] else "floor" if self.floor and slug == self.floor["slug"] else "candidate"
        self.stream.config_start(1, slug, role=role, positions_total=self.total, twin_of=c.get("twin_of"),
                                 quant_cuda=c["quant_cuda"] or "unknown", quant_mac=c["quant_mac"] or "unknown",
                                 local_layers=c["local_layers"], local_mask=c["local_mask"])

    def update(self, prompt, steps):
        if prompt not in self.base["steps"] or prompt in self.seen:
            raise ValueError("unexpected or duplicate prompt")
        self.seen[prompt] = steps
        base = dict(self.base, steps={k: self.base["steps"][k] for k in self.seen})
        scored = evaluate_candidate_vs_base(base, dict(self.candidate, steps=self.seen), n_boot=self.n_boot)
        a, overall = scored["alignment"], scored["overall"]
        interval = _interval(scored["kl_bootstrap_95ci"])
        floor, verdict = None, "no_ci"
        if self.floor and self.seen.keys() <= self.floor["steps"].keys():
            control = dict(self.floor, steps={k: self.floor["steps"][k] for k in self.seen})
            f = evaluate_candidate_vs_base(base, control, n_boot=self.n_boot)
            # A missing row on either side changes the estimand. Don't compare mismatched panels.
            if not a["dropped_positions"] and not f["alignment"]["dropped_positions"]:
                fi = _interval(f["kl_bootstrap_95ci"])
                floor = dict(kl_lb_mean=f["overall"]["mean_kl"], kl_lb_ci95=fi)
                if interval and fi:
                    verdict = "above_floor" if interval[0] > fi[1] else "inside_floor"
        exercised = self.candidate.get("exercise") or {}
        self.last = dict(positions_done=sum(map(len, base["steps"].values())), positions_total=self.total,
                         prompts_done=len(self.seen), prompts_total=len(self.base["steps"]), prompt=prompt,
                         alignment={k: a[k + "_positions"] for k in
                                    ("aligned", "dropped", "misaligned", "length_mismatch", "nll_aligned")},
                         kl_lb_mean=overall["mean_kl"], kl_lb_prompt_eq=overall["prompt_equal_mean_kl"],
                         kl_imputed_mean=overall["mean_kl_imputed"], kl_lb_ci95=interval,
                         n_eff=overall["effective_prompt_clusters"], top1_agree_pct=overall["top1_agreement_pct"],
                         max_kl=scored["largest_position"], floor=floor, floor_verdict=verdict,
                         exercised={k: exercised.get(k) for k in ("int8_prefill", "max_chunk_rows")})
        self.stream.emit("s1_progress", interim=True, **self.last)

    def done(self, path):
        if not self.last or self.seen.keys() != self.base["steps"].keys():
            raise ValueError("incomplete prompt roster")
        artifact = load_capture(path)
        if (artifact["steps"] != self.seen or artifact["slug"] != self.candidate["slug"]
                or self.candidate.get("capture_sha256", artifact["capture_sha256"]) != artifact["capture_sha256"]):
            raise ValueError("capture changed while scoring")
        if self.last["alignment"]["dropped"]:
            self.stream.emit("flag", kind="dropped", severity="warn", at=self.last["positions_done"],
                             text="Some positions could not be paired")
        self.stream.emit("s1_config_done", interim=False, capture_path=relative_artifact(path, self.stream.root),
                         capture_sha256=artifact["capture_sha256"], **dict(self.last, prompt=None))

    def comparisons(self, report):
        self.stream.pairwise(1, [
            dict(a=p["a"], b=p["b"], a_wins=p["a_wins"], b_wins=p["b_wins"], ties=p["ties"],
                 p_raw=p["sign_p_value"], p_holm=p["sign_p_holm"], delta_prompt_eq=p["prompt_equal_delta_kl"],
                 delta_prompt_eq_ci95=([p["prompt_equal_ci_lo"], p["prompt_equal_ci_hi"]]
                                       if p.get("prompt_equal_ci_lo") is not None else None),
                 verdict=p["verdict"]) for p in report["pairwise_kl_tests"]])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1 zero-dependency quant fidelity-to-base (PPL, coarsened KL LB, sign test + Holm, Pareto) evaluator.")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", metavar="SLUG", help="Capture teacher-forced prompt_logprobs from a live server.")
    mode.add_argument("--compare", nargs="+", metavar="JSON", help="Compare candidate capture JSON(s) against --base.")
    p.add_argument("--url", default="http://127.0.0.1:28130", help="Base URL for --capture.")
    p.add_argument("--model", default="", help="Optional model name for --capture.")
    p.add_argument("--quant-cuda", default="", help="CUDA quant label for metadata.")
    p.add_argument("--quant-mac", default="", help="Mac quant label for metadata.")
    p.add_argument("--local-layers", type=int, default=None, help="Local GPU layers K.")
    p.add_argument("--local-mask", default=None, help="Optional hex local layer mask.")
    p.add_argument("--top-logprobs", type=int, default=DEFAULT_TOP_LOGPROBS, help="Top-K prompt_logprobs (default 20).")
    p.add_argument("--include-long-ctx", action="store_true", help="Include ~8K-token long-context passage in --capture.")
    p.add_argument("--api-key", default="", help="Optional Bearer token.")
    p.add_argument("--base", metavar="BASE_JSON", help="Reference base capture JSON for --compare.")
    p.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES, help="Prompt-clustered bootstrap iterations.")
    p.add_argument("--progress-jsonl", help="Write live capture or offline comparison events to a new PATH or -.")
    p.add_argument("--progress-root", type=Path, help="Common root for relative capture and report paths.")
    p.add_argument("--floor", type=Path, help="Noise-floor capture on the same reference prompts.")
    p.add_argument("--hardware-sample", type=Path, help="Latest owner-provided v1 hw event for this live run.")
    p.add_argument("--hardware-json", type=Path, help="Hardware identity JSON for the measured run.")
    p.add_argument("--out", metavar="OUT_JSON", help="Write JSON output to path.")
    p.add_argument("--markdown-out", metavar="OUT_MD", help="Write Markdown summary report to path.")
    p.add_argument("--json", action="store_true", help="Print JSON result to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.progress_jsonl and (not args.base or (args.capture and not args.out)):
        parser.error("scored progress needs --base and, for live capture, --out")
    if args.capture and args.progress_jsonl and args.local_layers is None:
        parser.error("live progress requires an explicit --local-layers")
    if args.hardware_sample and not (args.capture and args.progress_jsonl):
        parser.error("--hardware-sample requires live --capture and --progress-jsonl")
    if args.floor and not args.progress_jsonl:
        parser.error("--floor requires --progress-jsonl")
    outputs = [Path(f).resolve() for f in (args.out, args.markdown_out, args.progress_jsonl) if f and f != "-"]
    sources = [Path(f).resolve() for f in [args.base, args.hardware_json, args.hardware_sample, args.floor, *(args.compare or [])] if f]
    if set(outputs).intersection(sources) or len(outputs) != len(set(outputs)):
        parser.error("capture inputs, progress and outputs must use distinct paths")
    hardware = json.loads(args.hardware_json.read_text()) if args.hardware_json else None
    redirect = args.progress_jsonl == "-"
    # Replay must never borrow live hardware counters.
    progress_log = Progress(args.progress_jsonl, root=args.progress_root,
                            sample_path=args.hardware_sample) if args.progress_jsonl else contextlib.nullcontext()
    with progress_log as stream:
        progress = None
        if stream:
            base = load_capture(Path(args.base))
            floor = load_capture(args.floor) if args.floor else None
            if floor:
                for key in ("family", "corpus_sha256"):
                    if floor.get(key) and base.get(key) and floor[key] != base[key]:
                        raise ValueError("mismatched noise floor")
            candidates = [load_capture(Path(f)) for f in (args.compare or [])]
            roster = [base["slug"]]
            if args.capture:
                roster.append(args.capture)
                if floor and floor["slug"] not in roster:
                    roster.append(floor["slug"])
            else:
                roster.extend(c["slug"] for c in candidates if c["slug"] != base["slug"])
            if floor and floor["slug"] not in roster:
                parser.error("the floor must also be in --compare")
            progress = FidelityProgress(stream, base, floor, roster, hardware, args.bootstrap, live=bool(args.capture))
            if not args.capture:
                for c in [base] + [x for x in candidates if x["slug"] != base["slug"]]:
                    progress.begin(c)
                    for prompt, steps in c["steps"].items():
                        progress.update(prompt, steps)
                    progress.done(Path(c["path"]))
        result = _evaluate(args, progress, hardware, redirect)
        if stream:
            stream.finish(status="failed" if result else "ok", reports=[f for f in (args.out, args.markdown_out) if f])
        return result


def _evaluate(args, progress, hardware, redirect):
    if args.capture:
        res = capture_from_server(
            args.url,
            slug=args.capture,
            model=args.model,
            quant_cuda=args.quant_cuda,
            quant_mac=args.quant_mac,
            local_layers=args.local_layers,
            local_mask=args.local_mask,
            top_logprobs=args.top_logprobs,
            include_long_ctx=args.include_long_ctx,
            api_key=args.api_key, hardware=hardware, progress=progress,
        )
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        if progress and not res["errors"]:
            progress.done(Path(args.out))
        if not redirect and (args.json or not args.out):
            summary = {k: v for k, v in res.items() if k != "prompts"}
            print(json.dumps(summary, indent=2))
        return 0 if res["prompts_ok"] and not res["errors"] else 1

    if not args.base:
        raise SystemExit("--compare requires --base <base_capture.json>")
    report = compare_captures(
        Path(args.base),
        [Path(p) for p in args.compare],
        n_boot=args.bootstrap,
    )
    if progress:
        progress.comparisons(report)
    md = render_markdown_report(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    if redirect:
        return 0
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
