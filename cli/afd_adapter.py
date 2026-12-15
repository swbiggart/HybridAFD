# SPDX-License-Identifier: Apache-2.0
"""HybridAFD Adapter #1 atop FabricTune (`packages/fabrictune/`).

Owns all HybridAFD-specific topology, memory, wire-protocol, catalog, and overlap
waterfall physics while keeping `packages/fabrictune/` 100% engine-agnostic:
  - `AfdFabricTransport`: authenticated `AFD_OP_BENCH_PROBE` / `AFD_OP_WORKER_INFO` /
    `AFD_OP_TUNING_DIGEST` wire probe + local OS NIC inspection.
  - `AfdTopologyAdapter`: all 7 `TopologyAdapter` methods, versioned family-agnostic
    `SOLVER_PRIORS_VERSION = "v1.3"` global physics priors (verified under ±20%
    local-sensitivity LOFO around v1.3, holding single-family-identifiable memory
    priors fixed), relative-weighted (`1/y_i^2`) NNLS 2-term
    `(n_uniq, pairs)` latency model with soft ridge prior, EP=2 max-rank order
    statistic, drafter `B_eff = C * d`, constant-state GDN/Mamba-2 vs O(L_ctx)
    attention, dual_10gbe_striped FP32 partial return, 2-MB ping-pong, prefill model,
    and explicit GGUF rejection (`ERR_UNSUPPORTED_MODEL`).
  - `catalog_to_layer_graph()`: offline `models/catalog.json` -> generic `LayerGraph`.
  - `AfdMetalKernelRunner` / `AfdCudaKernelRunner`: Layer 4 `KernelRunner` wrappers.
  - `schema_bridge()`: maps `fabrictune.*.v1 <-> hybridafd.*.v1`.
"""
from __future__ import annotations

import json
import math
import platform
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable
from collections.abc import Mapping, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from cli.catalog import (  # noqa: E402
    format_layer_mask_ranges,
    model_backbone_layers,
    model_layer_costs,
    model_local_layer_bounds,
    model_moe_layer_indices,
    model_supports_layer_mask,
    select_local_layers,
)
from cli.errors import HybridAFDError  # noqa: E402
from cli.schemas import (  # noqa: E402
    HARDWARE_RECEIPT_SCHEMA,
    LINK_BASELINE_SCHEMA,
    MODEL_INTELLIGENCE_SCHEMA,
    PLACEMENT_PLAN_SCHEMA,
    PREDICTED_BENCHMARK_SCHEMA,
    TUNING_SCHEMA,
)
from fabrictune.hw_probe import load_hardware_receipt, load_host_calibration, load_link_baselines  # noqa: E402
from fabrictune.predictor import SOLVER_PRIORS_VERSION, predict_benchmark  # noqa: E402
from fabrictune.tournament import (  # noqa: E402
    DEFAULT_EPSILON_US,
    DEFAULT_HYSTERESIS_PCT,
    compute_sample_stats,
    min_paired_wins_for_rounds,
    select_deterministic_winner,
)
from fabrictune.schemas import (  # noqa: E402
    HARDWARE_RECEIPT_SCHEMA as FT_HARDWARE_RECEIPT_SCHEMA,
    LINK_BASELINE_SCHEMA as FT_LINK_BASELINE_SCHEMA,
    MODEL_INTELLIGENCE_SCHEMA as FT_MODEL_INTELLIGENCE_SCHEMA,
    PLACEMENT_PLAN_SCHEMA as FT_PLACEMENT_PLAN_SCHEMA,
    PREDICTED_BENCHMARK_SCHEMA as FT_PREDICTED_BENCHMARK_SCHEMA,
    TUNING_TABLE_SCHEMA as FT_TUNING_TABLE_SCHEMA,
)

# =============================================================================
# Single Named, Versioned Family-Agnostic Physics Priors Table (`v1.3`)
# Global family-agnostic physics priors (zero per-model constants), verified
# under ±20% local-sensitivity LOFO around v1.3 (holding single-family-identifiable memory priors fixed).
# =============================================================================
PRIORS_VERSION = SOLVER_PRIORS_VERSION  # "v1.3"

SOLVER_PRIORS: dict[str, float] = {
    # Roofline sustained memory bandwidth efficiency (GPU / Mac)
    "eta_bw_gpu": 0.80,
    "eta_bw_mac": 0.82,
    # Routing locality factor on i.i.d. coupon-collector unique experts for B > 1
    "routing_locality_factor": 0.90,
    # Symmetric NNLS soft ridge regularization (applied ONLY on pool-saturated shapes)
    "nnls_ridge_lambda": 0.05,
    "nnls_ridge_dram_share": 0.50,
    "nnls_t0_scale_us": 15.0,
    # Uniform per-layer GPU / Mac / wire kernel launch & host sync overheads (us)
    # H0/H2 measured M5 Ultra empirical baselines:
    #   - Pre-H2 blocking Metal 4 non-GPU hop: 216.0 us (36MB payload) / 219.0 us (100MB payload) -> 217.5 us
    #   - Post-H2 spin_wait + prearmed SharedEvent indirect dispatch: 83.7 us (36MB) / 53.0 us (100MB) -> 68.4 us
    "gpu_layer_dispatch_us": 44.0,
    "gpu_shared_dispatch_us": 18.0,
    "gpu_moe_dispatch_us": 32.0,
    "gpu_tp_allreduce_us": 28.0,
    "gpu_lm_head_dispatch_us": 95.0,
    "mac_cb_overhead_us": 68.4,
    "mac_cb_overhead_h2_us": 68.4,
    "mac_cb_overhead_pre_h2_us": 217.5,
    "mac_fallback_dispatch_us": 68.4,
    "wire_host_sync_us": 42.0,
    # Interconnect framing & multi-link efficiency factors (lossless wire payload is ALWAYS 1.0x exact bytes)
    "dual_striped_bw_eff": 1.85,
    "single_link_pf_bw_eff": 0.90,
    "low_bw_link_pf_bw_eff": 0.90,
    "dual_link_pf_bw_eff": 1.65,
    # Constant-state linear recurrence (GDN / Mamba-2) per-sequence state read (GB per linear layer)
    "linear_state_read_gb": 0.020,
    # Generic speculative decoding priors (verify_width & expected_accept read strictly from catalog.json)
    "drafter_step_overhead_us": 450.0,
    # Prefill compute efficiency, Metal 4 NAX FP4 matmul multiplier, projection FLOPs & startup overhead
    "gpu_pf_attn_eff": 0.22,
    "gpu_pf_moe_eff": 0.24,
    "mac_pf_eff": 0.42,
    "mac_nax_fp4_speedup": 2.10,
    "batch_spec_vw_exp": 0.85,
    "pf_attn_proj_flops_mult": 6.0,
    "pf_mla_proj_flops_mult": 18.0,
    "pf_overlap_rem_frac": 0.56,
    "pf_startup_overhead_s": 0.12,
    "warm_ttft_floor_s": 0.06,
    "warm_ttft_step_mult": 2.5,
    "warm_ttft_base_s": 0.04,
    # Architecture fallback share when catalog entry omits explicit attention head counts
    "default_attn_non_routed_share": 0.65,
    # Uniform memory scratch, host RSS & headroom budgets (GiB)
    "mac_scratch_gib": 1.5,
    "mac_peak_scratch_base_gib": 0.20,
    "mac_peak_scratch_per_layer_frac": 0.12,
    "cuda_runtime_scratch_base_gib": 0.70,
    "cuda_runtime_scratch_per_slot_gib": 0.15,
    "cuda_margin_gib": 0.35,
    "cuda_margin_frac": 0.016,
    "unified_gpu_margin_frac": 0.065,
    "unified_gpu_runtime_gib": 9.65,
    "unified_rank0_host_rss_cap_gib": 3.5,
    "unified_worker_host_rss_gib": 2.7,
    "drafter_ws_fixed_frac": 0.55,
    "asym_tp_rank0_comm_gib": 2.70,
    "kv_page_table_slab_gib": 8.0,
    "kv_page_table_overhead_frac": 0.245,
    "host_rss_ram_overhead_gib": 7.5,
    "host_rss_nvme_ple_gib": 8.5,
    "host_rss_nvme_engram_gib": 3.5,
    "host_rss_base_gib": 4.5,
    "host_rss_per_slot_gib": 0.25,
    # Offload per-layer host/NVMe latency floors (us)
    "offload_rtx_ram_us_per_row": 1.0,
    "offload_l14_nvme_us_per_row": 2.0,
    "offload_nvme_p50_frac": 0.15,
    "offload_nvme_cap_us": 15.0,
    "offload_mac_ram_us": 6.0,
}

ETA_BW_GPU = SOLVER_PRIORS["eta_bw_gpu"]
ETA_BW_MAC = SOLVER_PRIORS["eta_bw_mac"]
ROUTING_LOCALITY_FACTOR = SOLVER_PRIORS["routing_locality_factor"]
NNLS_RIDGE_LAMBDA = SOLVER_PRIORS["nnls_ridge_lambda"]

# Canonical HybridAFD memory, topology & offload constants (unified from legacy planners)
MAC_SCRATCH_GIB = SOLVER_PRIORS["mac_scratch_gib"]
CUDA_MARGIN_GIB = SOLVER_PRIORS["cuda_margin_gib"]

# H0/H2 measured M5 Ultra non-GPU Metal 4 hop overheads (us) across 36MB and 100MB expert payloads
MEASURED_MAC_HOP_PRE_H2_36MB_US = 216.0
MEASURED_MAC_HOP_PRE_H2_100MB_US = 219.0
MEASURED_MAC_HOP_PRE_H2_US = SOLVER_PRIORS["mac_cb_overhead_pre_h2_us"]  # 217.5 us
MEASURED_MAC_HOP_H2_36MB_US = 83.7
MEASURED_MAC_HOP_H2_100MB_US = 53.0
MEASURED_MAC_HOP_H2_US = SOLVER_PRIORS["mac_cb_overhead_h2_us"]  # 68.4 us

# Direct Thunderbolt / USB4 IP link rung (40 Gbps USB4 / 80 Gbps TB5 IP bridge)
DIRECT_TB_USB4_IP_LINK_CLASSES: frozenset[str] = frozenset({"40g_usb4", "80g_tb5"})
DIRECT_TB_USB4_IP_TOPOLOGIES: frozenset[str] = frozenset(
    {"direct_tb_ip", "single_40g_usb4", "single_80g_tb5"}
)
SINGLE_GPU_ONLY_SLUGS: frozenset[str] = frozenset(
    {"qwen4-35b-bf16", "qwen4-35b-fp8", "qwen35-122b-q8"}
)
CANONICAL_OFFLOAD_MODES: tuple[str, ...] = ("auto", "rtx_ram", "l14_nvme", "nvme", "mac_ram")
EXTRA_TABLE_RAM_AUTO_MIN_GIB: dict[str, float] = {
    "engram": 220.0,
    "ple": 64.0,
}

# AFD wire protocol v1 constants (synced byte-for-byte with proto/afd_protocol.h)
AFD_MAGIC = 0x41464431
AFD_PROTO_VERSION = 1
AFD_HDR_FMT = "<IHHII"
AFD_HDR_SIZE = struct.calcsize(AFD_HDR_FMT)  # 16 bytes
AFD_HELLO_RESP_FMT = "<II"
AFD_HELLO_RESP_SIZE = struct.calcsize(AFD_HELLO_RESP_FMT)  # 8 bytes
AFD_MODEL_INFO_FMT = "<8I"
AFD_MODEL_INFO_SIZE = struct.calcsize(AFD_MODEL_INFO_FMT)  # 32 bytes
AFD_BENCH_PROBE_REQ_FMT = "<4I"
AFD_BENCH_PROBE_RESP_FMT = "<IIQ"
AFD_OP_HEALTH = 1
AFD_OP_MOE_REQ = 2
AFD_OP_MOE_RESP = 3
AFD_OP_PING = 4
AFD_OP_RESET_STATS = 5
AFD_OP_MODEL_INFO = 6
AFD_OP_WORKER_INFO = 7
AFD_OP_HELLO = 8
AFD_OP_BENCH_PROBE = 9
AFD_OP_TUNING_DIGEST = 10
AFD_OP_ERR = 0xFFFF
AFD_CAP_BENCH_PROBE = 0x00000040
AFD_CAP_TUNING_DIGEST = 0x00000080
AFD_CAP_PROBE_ONLY = 0x00000100
AFD_MAX_BENCH_PROBE_BYTES = 4 * 1024 * 1024

_FABRICTUNE_TO_HYBRIDAFD: dict[str, str] = {
    FT_HARDWARE_RECEIPT_SCHEMA: HARDWARE_RECEIPT_SCHEMA,
    FT_LINK_BASELINE_SCHEMA: LINK_BASELINE_SCHEMA,
    FT_TUNING_TABLE_SCHEMA: TUNING_SCHEMA,
    FT_PLACEMENT_PLAN_SCHEMA: PLACEMENT_PLAN_SCHEMA,
    FT_PREDICTED_BENCHMARK_SCHEMA: PREDICTED_BENCHMARK_SCHEMA,
    FT_MODEL_INTELLIGENCE_SCHEMA: MODEL_INTELLIGENCE_SCHEMA,
}
_HYBRIDAFD_TO_FABRICTUNE: dict[str, str] = {v: k for k, v in _FABRICTUNE_TO_HYBRIDAFD.items()}


def schema_bridge(doc: Mapping[str, Any], *, direction: str = "to_hybridafd") -> dict[str, Any]:
    """Map top-level and nested schema IDs between `fabrictune.*.v1` and `hybridafd.*.v1`."""
    mapping = _FABRICTUNE_TO_HYBRIDAFD if direction == "to_hybridafd" else _HYBRIDAFD_TO_FABRICTUNE
    if direction not in ("to_hybridafd", "to_fabrictune"):
        raise ValueError(f"Unsupported schema_bridge direction: {direction!r}")

    def _walk(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k == "schema" and isinstance(v, str) and v in mapping:
                    out[k] = mapping[v]
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        return obj

    return _walk(doc)


# =============================================================================
# Usable Mac Wired Cap & Offload Helpers (Unified from cli/planner.py & plan_cmd.py)
# =============================================================================
def resolve_mac_hop_overhead_us(
    priors: Mapping[str, float],
    *,
    mac_hop_mode: str = "h2_prearmed",
) -> float:
    """Resolve measured Mac Metal 4 non-GPU hop overhead (pre-H2 blocking vs H2 spin+prearmed)."""
    mode = str(mac_hop_mode or "h2_prearmed").strip().lower()
    if mode in ("pre_h2", "pre_h2_blocking", "blocking"):
        return float(priors.get("mac_cb_overhead_pre_h2_us", MEASURED_MAC_HOP_PRE_H2_US))
    return float(priors.get("mac_cb_overhead_us", MEASURED_MAC_HOP_H2_US))


def compute_kv_budget_gib(
    kv_bytes_per_tok: float,
    slots: int,
    max_context: int,
    *,
    paged_kv: bool = False,
    kv_pool_tokens: int | None = None,
    kv_replicated_mult: float = 1.0,
) -> dict[str, Any]:
    """Compute KV cache VRAM footprint for either D26 pooled paged KV or legacy discrete slabs.

    For D26 pooled paged KV models (or when explicit `kv_pool_tokens` is provided), KV VRAM is
    sized by the total shared page-pool token budget rather than multiplying `slots * max_context`.
    """
    n_slots = max(1, int(slots))
    ctx = max(1024, int(max_context))
    discrete_tokens = n_slots * ctx
    if kv_pool_tokens is not None and int(kv_pool_tokens) > 0:
        eff_tokens = min(discrete_tokens, max(ctx, int(kv_pool_tokens)))
        mode = "pooled_paged"
    elif paged_kv:
        # D26 shared growing page pool defaults to a single max-context shared token budget
        # (dynamically shared across all active concurrent slots with copy-on-write prefix sharing).
        eff_tokens = ctx
        mode = "pooled_paged"
    else:
        eff_tokens = discrete_tokens
        mode = "discrete_slab"
    kv_gib = (float(eff_tokens) * float(kv_bytes_per_tok) * float(kv_replicated_mult)) / float(1024 ** 3)
    return {
        "kv_total_gib": kv_gib,
        "kv_budget_mode": mode,
        "kv_pool_tokens": eff_tokens,
        "discrete_tokens": discrete_tokens,
    }


def compute_wire_bytes_per_token(
    graph: Mapping[str, Any],
    remote_layers: int,
    *,
    link_topology: str = "single_10gbe",
    wire_format: str = "bf16",
    b_rows: float = 1.0,
) -> dict[str, float]:
    """Exact per-layer and per-token bidirectional AFD wire byte budget."""
    hidden = int(graph.get("hidden_size") or 4096)
    hidden_moe = int(graph.get("moe_hidden_size") or hidden)
    topk = int(graph.get("num_experts_per_tok") or 6)
    rows = max(1.0, float(b_rows))
    wf = str(wire_format or "bf16").strip().lower()
    tx_act_bytes = 1.0 if wf == "fp8" else 2.0
    rx_act_bytes = 4.0 if link_topology == "dual_10gbe_striped" else 2.0
    # Per-row activation + topk*(u32 id + f32 weight) + 24B WireHdr+MoeReqMeta amortized over rows
    tx_per_layer = (tx_act_bytes * float(hidden_moe)) + (8.0 * float(topk)) + (24.0 / rows)
    rx_per_layer = (rx_act_bytes * float(hidden_moe)) + (24.0 / rows)
    total_per_layer = tx_per_layer + rx_per_layer
    rem = max(0, int(remote_layers))
    return {
        "tx_bytes_per_layer_per_token": round(tx_per_layer, 2),
        "rx_bytes_per_layer_per_token": round(rx_per_layer, 2),
        "wire_bytes_per_layer_per_token": round(total_per_layer, 2),
        "tx_bytes_per_token": round(tx_per_layer * rem, 2),
        "rx_bytes_per_token": round(rx_per_layer * rem, 2),
        "wire_bytes_per_token": round(total_per_layer * rem, 2),
    }


def usable_mac_wired_gib(mac_ram_gib: float) -> float:
    """Usable Apple Silicon Metal wired cap (`0.00 MB` swap budget, `wired_limit_mb=0`)."""
    r = float(mac_ram_gib)
    if r <= 0.0:
        return 0.0
    if r >= 500.0:
        return 440.0
    if r >= 250.0:
        return 216.0
    if r >= 188.0:
        return 162.0
    if r >= 120.0:
        return 104.0
    if r >= 92.0:
        return 78.0
    if r >= 60.0:
        return 48.0
    if r >= 44.0:
        return 36.0
    return max(0.0, round(r * 0.75, 2))


def mac_feasibility_scratch_gib(priors: Mapping[str, float] | None = None) -> float:
    """Unified Metal wired-memory feasibility scratch reserve (`1.5 GiB`, 0 MB swap guard).

    Shared single source of truth imported by `cli/afd_adapter.py`, `cli/plan_cmd.py`,
    and `cli/worker_cmd.py` so placement, planning, and worker admission enforce the exact
    same strict Mac memory guard.
    """
    if priors is not None and "mac_scratch_gib" in priors:
        return float(priors["mac_scratch_gib"])
    return float(MAC_SCRATCH_GIB)


def quality_tier_for_quant(quant: str, quant_family: str = "") -> str:
    """Map catalog quant / quant_family string to Pillar 4 quality tier (`tier_a`..`tier_d`)."""
    q = f"{quant} {quant_family}".upper()
    if "BF16" in q or "FP16" in q:
        return "tier_a"
    if "FP8" in q or "Q8" in q or "AFFINE8" in q:
        return "tier_b"
    if "MXFP4" in q or "NVFP4" in q or "FP4" in q or "MLX-Q4" in q or "AFFINE4" in q:
        return "tier_c"
    return "tier_d"


def _is_gguf_graph(graph: Mapping[str, Any]) -> bool:
    fmt = str(graph.get("format") or "").lower()
    quant = str(graph.get("quant") or "").lower()
    qfam = str(graph.get("quant_family") or "").lower()
    repo = str(graph.get("repo_id") or "").lower()
    if fmt == "gguf" or "gguf" in quant or "gguf" in qfam or repo.endswith("-gguf"):
        return True
    if re.search(r"\bq[2-8]_[0k]\b", quant) or "q4_k" in quant or "q8_0" in quant:
        return True
    return False


# =============================================================================
# Offline Catalog -> Generic LayerGraph (<= 2% parity with local introspect.py)
# =============================================================================
# Pure architecture/checkpoint structural metadata with direct engine provenance
# for catalog entries that omit optional `architecture` sub-fields (zero per-slug
# timing/scratch fudge factors).
_MODEL_ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "deepseek-v41-flash": {
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_experts": 384,
        "num_experts_per_tok": 6,
        "vocab_size": 129280,
        "attn_kind": "mla",
        "attn_window_tokens": 2048,  # cuda/hybrid_afd_engine.cu:78 (CAND_TOPK_BLOCKS = 2048)
        "ced_boundary_layer": 20,    # cuda/afd_model_spec.h:279 (ced_boundary = layers / 2)
        "ced_kept_rows": 128,        # cuda/hybrid_afd_engine.cu:79,2466-2467 (CED_KEPT_ROWS = 128)
        "prefill_chunk_tokens": 4096,  # cuda/hybrid_afd_engine.cu:72 (PREFILL_CHUNK = 4096)
        "supports_pingpong": True,
        "supports_asym_tp2": False,
        "shape_slug": "dsv41",
        "e_pool_tuner": 24,
        "no_gate": False,
    },
    "qwen4-35b-bf16": {
        "vocab_size": 248320,
        "attn_kind": "gdn_qsa",
        "prefill_chunk_tokens": 4096,  # coordinators/qwen4/native_admission.zig:47 (default_cuda_prefill_rows = 4096)
        "supports_pingpong": False,
        "supports_asym_tp2": False,
        "shape_slug": "qwen4_35b",
        "e_pool_tuner": 64,
        "no_gate": False,
    },
    "qwen4-35b-fp8": {
        "vocab_size": 248320,
        "attn_kind": "gdn_qsa",
        "prefill_chunk_tokens": 4096,  # coordinators/qwen4/native_admission.zig:47 (default_cuda_prefill_rows = 4096)
        "supports_pingpong": False,
        "supports_asym_tp2": False,
        "shape_slug": "qwen4_35b",
        "e_pool_tuner": 64,
        "no_gate": False,
    },
    "minimax-m3-nvfp4": {
        "vocab_size": 200064,
        "attn_kind": "gqa",
        "prefill_chunk_tokens": 2048,  # third_party/tensorfold/zig/src/families/minimax_m3/cuda_state.zig:13 (prompt_rows = 2048)
        "supports_pingpong": True,
        "supports_asym_tp2": False,
        "shape_slug": "minimax_m3",
        "e_pool_tuner": 16,
        "no_gate": False,
    },
    "nemotron-3-super-120b-nvfp4": {
        "vocab_size": 131072,
        "attn_kind": "mamba_gqa",
        "prefill_chunk_tokens": 2048,  # third_party/tensorfold/zig/src/families/nemotron/cuda_state.zig:16 (prefill_rows = 2048)
        "supports_pingpong": True,
        "supports_asym_tp2": True,    # coordinators/nemotron/cuda_afd.zig:168-183 & cuda_worker.zig:1 (rank1 expert worker)
        "shape_slug": "nemotron3_super",
        "e_pool_tuner": 96,
        "no_gate": True,
    },
    "nemotron-3-super-120b-bf16": {
        "vocab_size": 131072,
        "attn_kind": "mamba_gqa",
        "prefill_chunk_tokens": 2048,  # third_party/tensorfold/zig/src/families/nemotron/cuda_state.zig:16 (prefill_rows = 2048)
        "supports_pingpong": True,
        "supports_asym_tp2": False,   # symmetric TP=2 BF16+NVFP4 dual-quant sandwich
        "shape_slug": "nemotron3_super",
        "e_pool_tuner": 96,
        "no_gate": True,
    },
    "hy4-flash-fp8": {
        "vocab_size": 120832,
        "attn_kind": "mla",
        "attn_window_tokens": 2048,  # coordinators/hy4_flash/fp8/layer.zig (compressed indexer recall_limit = 2048)
        "prefill_chunk_tokens": 4096,  # coordinators/hy4_flash/fp8/model.zig:27 (prompt_rows = 4096)
        "supports_pingpong": True,
        "supports_asym_tp2": False,
        "shape_slug": "hy4_flash",
        "e_pool_tuner": 64,
        "no_gate": False,
    },
    "glm-5.3-flash-fp8": {
        "vocab_size": 154880,
        "attn_kind": "mla",
        "attn_window_tokens": 2048,  # third_party/tensorfold/zig/src/families/glm/config.zig (index_topk = 2048)
        "prefill_chunk_tokens": 2048,  # third_party/tensorfold/zig/src/families/glm/cuda_state.zig (prefill_rows = 2048)
        "supports_pingpong": True,
        "supports_asym_tp2": False,
        "shape_slug": "glm53_flash",
        "e_pool_tuner": 32,
        "no_gate": False,
    },
}


def _bytes_per_expert(
    hidden_moe: int,
    inter: int,
    quant_family: str,
    *,
    no_gate: bool = False,
) -> int:
    """Compute exact stored weight+scale bytes for one routed expert (gate+up+down or up+down)."""
    qf = quant_family.lower()
    gu_mats = 1 if no_gate else 2
    if qf == "bf16":
        return (gu_mats + 1) * hidden_moe * inter * 2
    if qf in ("fp8", "fp8_b128", "fp8b128"):
        w = (gu_mats + 1) * hidden_moe * inter
        s = (gu_mats + 1) * ((inter + 127) // 128) * ((hidden_moe + 127) // 128) * 4
        return w + s
    if qf in ("nvfp4", "nvfp4_g16"):
        w = (gu_mats + 1) * (hidden_moe * inter // 2)
        s = (gu_mats + 1) * (hidden_moe * inter // 16)
        return w + s
    if qf in ("mxfp4", "mxfp4_g32"):
        w = (gu_mats + 1) * (hidden_moe * inter // 2)
        s = (gu_mats + 1) * (hidden_moe * inter // 32)
        return w + s
    if qf in ("affine8", "affine8_g64"):
        w = (gu_mats + 1) * hidden_moe * inter
        s = (gu_mats + 1) * (hidden_moe * inter // 64) * 4
        return w + s
    if qf in ("affine4", "affine4_g64"):
        w = (gu_mats + 1) * (hidden_moe * inter // 2)
        s = (gu_mats + 1) * (hidden_moe * inter // 64) * 4
        return w + s
    # Conservative compressed fallback (~0.5625 B/param)
    return int(round((gu_mats + 1) * hidden_moe * inter * 0.5625))


def catalog_to_layer_graph(model: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a `models/catalog.json` entry into an engine-agnostic `LayerGraph`."""
    slug = str(model.get("slug") or "unknown")
    quant = str(model.get("quant") or "")
    qfam = str(model.get("quant_family") or "").lower()
    if _is_gguf_graph({"quant": quant, "quant_family": qfam, "repo_id": model.get("upstream_repo", "")}):
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"Model {slug!r} uses GGUF quantization ({quant!r}), which is unsupported by HybridAFD AFD.",
        )

    arch_in = model.get("architecture") if isinstance(model.get("architecture"), Mapping) else {}
    defaults = _MODEL_ARCH_DEFAULTS.get(slug, {})

    model_dict = dict(model)
    backbone_layers = model_backbone_layers(model_dict)
    moe_layer_indices = model_moe_layer_indices(model_dict)
    moe_layers = len(moe_layer_indices)
    min_local_k, max_local_k = model_local_layer_bounds(model_dict)
    num_layers = moe_layers
    hidden = int(arch_in.get("hidden_size") or defaults.get("hidden_size") or 4096)
    hidden_moe = int(
        arch_in.get("moe_latent_size")
        or arch_in.get("routed_expert_hidden_size")
        or defaults.get("moe_hidden_size")
        or hidden
    )
    inter = int(
        arch_in.get("moe_intermediate_size")
        or arch_in.get("intermediate_size")
        or defaults.get("moe_intermediate_size")
        or max(512, hidden // 2)
    )
    num_experts = int(
        arch_in.get("num_routed_experts")
        or arch_in.get("num_experts")
        or defaults.get("num_experts")
        or 64
    )
    topk = int(
        arch_in.get("num_experts_per_tok")
        or arch_in.get("top_k")
        or defaults.get("num_experts_per_tok")
        or 6
    )
    vocab_size = int(arch_in.get("vocab_size") or defaults.get("vocab_size") or 131072)
    no_gate = bool(
        str(arch_in.get("mlp_hidden_act") or "").lower() == "relu2"
        or defaults.get("no_gate", False)
    )

    gdn_or_lin = int(arch_in.get("gdn_layers") or arch_in.get("mamba_layers") or arch_in.get("kda_layers") or 0)
    attn_layers = int(
        arch_in.get("qsa_layers")
        or arch_in.get("attention_layers")
        or max(1, backbone_layers - gdn_or_lin)
    )
    interleaved_moe = (
        (attn_layers + gdn_or_lin + moe_layers == backbone_layers)
        and (backbone_layers > moe_layers)
    )
    attn_kind = str(defaults.get("attn_kind") or ("gdn_qsa" if gdn_or_lin > 0 else "gqa"))

    per_layer_gib = float(model.get("per_layer_gib") or 0.0)
    mac_per_layer_gib = float(model.get("mac_per_layer_gib") or per_layer_gib)
    base_coord_gib = float(model.get("base_coord_gib") or 0.0)
    engram_gib = float(model.get("engram_gib") or 0.0)
    ple_gib = float(model.get("ple_gib") or 0.0)
    total_gib = float(model.get("total_gib") or (base_coord_gib + moe_layers * per_layer_gib + engram_gib + ple_gib))

    # Derive KV bytes/token directly from catalog kv_gib_per_131k_slot (exact across MLA/QSA/GQA/Mamba)
    kv_gib_131k = float(model.get("kv_gib_per_131k_slot") or 1.5)
    kv_bytes_per_token = int(round(kv_gib_131k * float(1024 ** 3) / 131072.0))

    # Derive per-layer non-routed decode weight size purely from architecture dimensions (zero per-slug table)
    embed_lmhead_gib = (2.0 * float(vocab_size) * float(hidden) * 2.0) / float(1024 ** 3)
    cap_non_routed_gib = max(0.04, (base_coord_gib - embed_lmhead_gib) / float(max(1, backbone_layers)))
    nh = int(arch_in.get("num_attention_heads") or 0)
    nkv = int(arch_in.get("num_key_value_heads") or 0)
    hd = int(arch_in.get("head_dim") or 0)
    sh_i = int(arch_in.get("shared_intermediate_size") or 0)
    if nh > 0 and nkv > 0 and hd > 0:
        b_elem = 2.0 if qfam == "bf16" else 1.0
        hc_streams = int(arch_in.get("hc_streams") or 1)
        attn_params = 2.0 * float(hidden) * float(nh * hd + nkv * hd)
        lin_params = 6.0 * float(hidden) * float(hidden)
        hc_params = (float(hc_streams) * float(hidden) * float(hidden)) if hc_streams > 1 else 0.0
        sh_params = (2.0 if no_gate else 3.0) * float(hidden) * float(sh_i if sh_i > 0 else inter)
        w_attn_avg = (
            float(attn_layers) * attn_params + float(gdn_or_lin) * lin_params
        ) / float(max(1, attn_layers + gdn_or_lin))
        est_nr_gib = ((w_attn_avg + hc_params + sh_params) * b_elem) / float(1024 ** 3)
        non_routed_per_layer_gib = min(cap_non_routed_gib, max(0.04, est_nr_gib))
        attn_share = (w_attn_avg + hc_params) / max(1.0, w_attn_avg + hc_params + sh_params)
    else:
        non_routed_per_layer_gib = cap_non_routed_gib
        attn_share = float(SOLVER_PRIORS["default_attn_non_routed_share"])
    attn_bytes = int(round(non_routed_per_layer_gib * attn_share * (1024 ** 3)))
    shared_bytes = int(round(non_routed_per_layer_gib * (1.0 - attn_share) * (1024 ** 3)))

    bpe = _bytes_per_expert(hidden_moe, inter, qfam, no_gate=no_gate)
    routed_bytes_formula = bpe * num_experts
    layer_total_bytes = int(round(per_layer_gib * (1024 ** 3)))
    routed_bytes = int(round(mac_per_layer_gib * (1024 ** 3)))
    if routed_bytes <= 0:
        routed_bytes = routed_bytes_formula
    if layer_total_bytes < routed_bytes:
        layer_total_bytes = routed_bytes + attn_bytes + shared_bytes

    extra_tables: list[dict[str, Any]] = []
    if engram_gib > 0.0:
        extra_tables.append(
            {
                "name": "engram",
                "bytes": int(round(engram_gib * (1024 ** 3))),
                "gib": round(engram_gib, 4),
                "ram_auto_min_gib": EXTRA_TABLE_RAM_AUTO_MIN_GIB["engram"],
                "supports_l14_nvme": True,
                "supports_mac_ram": True,
            }
        )
    if ple_gib > 0.0:
        extra_tables.append(
            {
                "name": "ple",
                "bytes": int(round(ple_gib * (1024 ** 3))),
                "gib": round(ple_gib, 4),
                "ram_auto_min_gib": EXTRA_TABLE_RAM_AUTO_MIN_GIB["ple"],
                "supports_l14_nvme": False,
                "supports_mac_ram": False,
            }
        )

    drafter_raw = (
        model.get("drafter")
        if isinstance(model.get("drafter"), Mapping)
        else (model.get("bundled_drafter") if isinstance(model.get("bundled_drafter"), Mapping) else None)
    )
    if drafter_raw:
        # Engine drafter verify_width provenance:
        #   - Adaptive DSpark-7 (deepseek-v41-flash): coordinators/deepseek_v41/dspark_adaptive.zig:47,62,134-170
        #     & backend.zig:588-596: chooseTargetK(PRIOR_EMA, row_cost_slope=0.055) -> k_eff=4 => verify_width=1+4=5
        #     (matching measured avg_rows_per_window=5.15-5.21 in DS41 receipts).
        #   - MTP-1 (qwen4-35b-*): block=1 => verify_width=1+1=2.
        d_mode = str(drafter_raw.get("mode") or "speculative").lower()
        d_block = int(drafter_raw.get("block") or 1)
        d_vw = float(drafter_raw.get("verify_width") or (d_block + 1))
        d_acc = float(drafter_raw.get("expected_accept") or 1.0)
        d_band = float(drafter_raw.get("accept_band_pct") or 12.0)
        d_gib = float(drafter_raw.get("gib") or 0.0)
        d_ws_gib = float(drafter_raw.get("workspace_gib") or 0.0)
        d_tp_sharded = bool(drafter_raw.get("tp_sharded", False))
        d_batch_spec = bool(drafter_raw.get("batch_speculative", d_vw > 2.0))
        drafter_info = {
            "name": str(drafter_raw.get("name") or d_mode),
            "mode": d_mode,
            "active_speculative": d_mode not in ("none", "copy") and d_vw > 1.0 and d_acc > 1.0,
            "batch_speculative": d_batch_spec,
            "block": d_block,
            "verify_width": d_vw,
            "expected_accept": d_acc,
            "accept_band_pct": d_band,
            "gib": d_gib,
            "workspace_gib": d_ws_gib,
            "tp_sharded": d_tp_sharded,
            "bundled": bool(drafter_raw.get("bundled", False)),
        }
    else:
        drafter_info = {
            "name": "none",
            "mode": "none",
            "active_speculative": False,
            "batch_speculative": False,
            "block": 0,
            "verify_width": 1.0,
            "expected_accept": 1.0,
            "accept_band_pct": 0.0,
            "gib": 0.0,
            "workspace_gib": 0.0,
            "tp_sharded": False,
            "bundled": True,
        }

    layers_list: list[dict[str, Any]] = []
    for i in range(num_layers):
        is_linear = gdn_or_lin > 0 and ((i + 1) % max(1, (num_layers // max(1, attn_layers))) != 0)
        kind = "linear_recurrent" if is_linear else "attention"
        kv_l = 0 if is_linear else int(round(kv_bytes_per_token / max(1, attn_layers)))
        active_routed = int(round(routed_bytes * (min(topk, num_experts) / float(max(1, num_experts)))))
        layers_list.append(
            {
                "index": i,
                "kind": kind,
                "total_bytes": layer_total_bytes,
                "attention_bytes": attn_bytes,
                "routed_expert_bytes": routed_bytes,
                "shared_bytes": shared_bytes,
                "active_decode_bytes": attn_bytes + shared_bytes + active_routed,
                "kv_bytes_per_token": kv_l,
            }
        )

    non_layer_bytes = int(round(base_coord_gib * (1024 ** 3)))
    total_weight_bytes = int(round(total_gib * (1024 ** 3)))
    total_active_bytes = non_layer_bytes + sum(layer["active_decode_bytes"] for layer in layers_list)

    return {
        "slug": slug,
        "repo_id": str(model.get("upstream_repo") or slug),
        "name": str(model.get("name") or slug),
        "quant": quant,
        "quant_family": qfam,
        "quality_tier": quality_tier_for_quant(quant, qfam),
        "architecture": str(arch_in.get("model_type") or slug),
        "attn_kind": attn_kind,
        "num_layers": moe_layers,
        "moe_layers": moe_layers,
        "backbone_layers": backbone_layers,
        "moe_layer_indices": moe_layer_indices,
        "non_moe_layers": max(0, backbone_layers - moe_layers),
        "interleaved_moe": interleaved_moe,
        "attn_layers": attn_layers,
        "linear_layers": gdn_or_lin,
        "vocab_size": vocab_size,
        "ced_boundary_layer": defaults.get("ced_boundary_layer"),
        "ced_kept_rows": int(defaults.get("ced_kept_rows") or 128),
        "attn_window_tokens": defaults.get("attn_window_tokens"),
        "prefill_chunk_tokens": int(defaults.get("prefill_chunk_tokens") or 512),
        "supports_pingpong": bool(defaults.get("supports_pingpong", True)),
        "supports_asym_tp2": bool(defaults.get("supports_asym_tp2", False)),
        "embed_lmhead_gib": round(embed_lmhead_gib, 4),
        "non_routed_per_layer_gib": round(non_routed_per_layer_gib, 4),
        "hidden_size": hidden,
        "moe_hidden_size": hidden_moe,
        "moe_intermediate_size": inter,
        "num_experts": num_experts,
        "num_experts_per_tok": topk,
        "no_gate": no_gate,
        "bytes_per_expert": bpe,
        "bytes_per_expert_gb": bpe / 1e9,
        "shape_slug": str(defaults.get("shape_slug") or f"geo_h{hidden_moe}_i{inter}_tk{topk}_e{num_experts}"),
        "e_pool_tuner": int(defaults.get("e_pool_tuner") or min(num_experts, 64)),
        "total_weight_bytes": total_weight_bytes,
        "total_weight_gib": round(total_gib, 4),
        "per_layer_gib": per_layer_gib,
        "mac_per_layer_gib": mac_per_layer_gib,
        "base_coord_gib": base_coord_gib,
        "vision_vram_gib": float(model.get("vision_vram_gib") or (model.get("capabilities") or {}).get("vision_vram_gib") or 0.0),
        "non_layer_bytes": non_layer_bytes,
        "active_decode_bytes": total_active_bytes,
        "kv_bytes_per_token": kv_bytes_per_token,
        "kv_gib_per_131k_slot": kv_gib_131k,
        "paged_kv": bool(model.get("paged_kv", False)) or (str(model.get("kv_cache") or "").lower() == "paged"),
        "kv_shared_pool": bool(model.get("paged_kv", False)) or (str(model.get("kv_cache") or "").lower() == "paged"),
        "kv_pool_tokens": model.get("kv_pool_tokens"),
        "activation_bytes_per_token": hidden_moe * 2,
        "min_local_layers": min_local_k,
        "max_local_layers": max_local_k,
        "default_local_layers": int(model.get("default_local_layers") or min_local_k),
        "default_context": int(model.get("default_context") or 131072),
        "default_slots": int(model.get("default_slots") or 8),
        "default_wire_format": str(model.get("default_wire_format") or "bf16"),
        "placement_policy": str(model.get("placement_policy") or "prefix"),
        "drafter": drafter_info,
        "layers": layers_list,
        "extra_tables": extra_tables,
        "min_rtx_gib": float(model.get("min_rtx_gib") or 16.0),
        "min_mac_gib": float(model.get("min_mac_gib") or 24.0),
        "min_host_ram_gib": float(model.get("min_host_ram_gib") or 16.0),
        "min_link_gbps": float(model.get("min_link_gbps") or 2.5),
        "lab_only": bool(model.get("lab_only", False)),
    }


# =============================================================================
# Relative-Weighted (1/y_i^2) 3-Parameter NNLS with Soft Ridge Prior
#   t_moe(n_uniq, pairs) = t0 + a * active_bytes_gb(n_uniq) + b * pairs
#   subject to t0 >= 0, a >= 0, b >= 0
# =============================================================================
def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Exact Gaussian elimination with partial pivoting for small (<= 3x3) SPD systems."""
    n = len(rhs)
    if n == 0:
        return []
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-18:
            return None
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        diag = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, n + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def fit_nnls_2term(
    points: Sequence[Mapping[str, Any]],
    bytes_per_expert_gb: float,
    *,
    peak_observed_gbps: float | None = None,
    e_pool: int | None = None,
    ridge_lambda: float = NNLS_RIDGE_LAMBDA,
) -> dict[str, float]:
    """Fit relative-weighted (`1/y_i^2`) NNLS `t_us = t0 + a * active_gb + b * pairs` (`t0, a, b >= 0`).

    When `n_uniq` saturates at `e_pool` (pool-capped shapes like `qwen4_35b`), adds ONLY
    a soft ridge prior pulling `a` gently toward `1e6 / peak_observed_gbps` (µs/GB) —
    never a hard lower bound above observed kernel speeds!
    """
    rows: list[tuple[float, float, float, float]] = []  # (x0, x1, x2, y) weighted
    obs_gbps: list[float] = []
    n_uniqs: list[int] = []

    for pt in points:
        y = float(pt.get("tuned_us") or pt.get("us") or 0.0)
        nu = int(pt.get("n_uniq") or 0)
        pr = int(pt.get("pairs") or 0)
        if y <= 0.0 or nu <= 0:
            continue
        active_gb = float(nu) * max(1e-9, float(bytes_per_expert_gb))
        w = 1.0 / y  # sqrt(1 / y^2)
        rows.append((w * 1.0, w * active_gb, w * float(pr), w * y))
        n_uniqs.append(nu)
        obs_gbps.append(active_gb / (y * 1e-6))

    if not rows:
        peak = float(peak_observed_gbps or 500.0)
        return {"t0": 5.0, "a": 1e6 / max(peak, 1.0), "b": 0.0, "peak_observed_gbps": peak}

    peak_gbps = float(peak_observed_gbps) if (peak_observed_gbps and peak_observed_gbps > 0) else max(obs_gbps)
    a_prior = 1e6 / max(peak_gbps, 1.0)  # us / GB

    # Detect pool saturation (multiple batches hitting same n_uniq or reaching e_pool cap).
    # Apply soft symmetric (t0, a, b) ridge ONLY on pool-saturated shapes (ZERO ridge on unsaturated shapes!).
    pool_saturated = (
        (e_pool is not None and e_pool > 0 and max(n_uniqs) >= e_pool)
        or (len(n_uniqs) >= 2 and len(set(n_uniqs)) < len(n_uniqs))
    )
    eff_lambda = float(ridge_lambda) if pool_saturated else 0.0
    if eff_lambda > 0.0 and a_prior > 0.0:
        b_op_gb = max(1e-9, float(bytes_per_expert_gb))
        dram_share = float(SOLVER_PRIORS["nnls_ridge_dram_share"])
        t0_scale = float(SOLVER_PRIORS["nnls_t0_scale_us"])
        rw_a = math.sqrt(eff_lambda) / a_prior
        rows.append((0.0, rw_a, 0.0, rw_a * dram_share * a_prior))
        rw_b = math.sqrt(eff_lambda) / (a_prior * b_op_gb)
        rows.append((0.0, 0.0, rw_b, rw_b * (1.0 - dram_share) * a_prior * b_op_gb))
        rows.append((math.sqrt(eff_lambda) / t0_scale, 0.0, 0.0, 0.0))

    # Exact global optimum over all 2^3 subsets of active non-negative variables
    best_theta = [0.0, a_prior, 0.0]
    best_obj = float("inf")

    for mask in range(1, 8):
        active = [j for j in range(3) if (mask & (1 << j))]
        k = len(active)
        ata = [[0.0] * k for _ in range(k)]
        aty = [0.0] * k
        for r in rows:
            xr = (r[0], r[1], r[2])
            yr = r[3]
            for ii, ci in enumerate(active):
                aty[ii] += xr[ci] * yr
                for jj, cj in enumerate(active):
                    ata[ii][jj] += xr[ci] * xr[cj]
        sol = _solve_linear_system(ata, aty)
        if sol is None or any(v < -1e-12 for v in sol):
            continue
        theta = [0.0, 0.0, 0.0]
        for ii, ci in enumerate(active):
            theta[ci] = max(0.0, sol[ii])
        obj = 0.0
        for r in rows:
            pred = theta[0] * r[0] + theta[1] * r[1] + theta[2] * r[2]
            diff = pred - r[3]
            obj += diff * diff
        if obj < best_obj:
            best_obj = obj
            best_theta = theta

    return {
        "t0": round(best_theta[0], 6),
        "a": round(best_theta[1], 6),
        "b": round(best_theta[2], 6),
        "peak_observed_gbps": round(peak_gbps, 4),
    }


def predict_nnls_us(model: Mapping[str, float], n_uniq: float, pairs: float, bytes_per_expert_gb: float) -> float:
    """Evaluate fitted 2-term NNLS kernel latency (µs)."""
    active_gb = max(0.0, float(n_uniq)) * max(1e-9, float(bytes_per_expert_gb))
    return max(
        0.1,
        float(model["t0"]) + float(model["a"]) * active_gb + float(model["b"]) * max(0.0, float(pairs)),
    )


def nnls_loocv_relative_errors(
    points: Sequence[Mapping[str, Any]],
    bytes_per_expert_gb: float,
    *,
    e_pool: int | None = None,
    ridge_lambda: float = NNLS_RIDGE_LAMBDA,
) -> list[float]:
    """Compute leave-one-batch-out relative errors (%) for an NNLS `(n_uniq, pairs)` dataset."""
    valid = [
        pt for pt in points
        if float(pt.get("tuned_us") or pt.get("us") or 0.0) > 0.0 and int(pt.get("n_uniq") or 0) > 0
    ]
    if len(valid) < 3:
        return []
    errs: list[float] = []
    for i in range(len(valid)):
        train = [valid[j] for j in range(len(valid)) if j != i]
        test = valid[i]
        fit = fit_nnls_2term(train, bytes_per_expert_gb, e_pool=e_pool, ridge_lambda=ridge_lambda)
        pred = predict_nnls_us(
            fit,
            float(test["n_uniq"]),
            float(test.get("pairs") or 0.0),
            bytes_per_expert_gb,
        )
        actual = float(test.get("tuned_us") or test.get("us"))
        errs.append(abs(pred - actual) / actual * 100.0)
    return errs


# =============================================================================
# AFD Physics Helpers (Unique Experts, EP=2 Max-Rank, Offload Feasibility)
# =============================================================================
def expected_unique_experts(
    b_eff: float,
    num_experts: int,
    topk: int,
    *,
    locality: float = ROUTING_LOCALITY_FACTOR,
) -> float:
    """i.i.d. coupon-collector bound scaled by fixed `routing_locality_factor`."""
    e = max(1, int(num_experts))
    tk = max(1, min(int(topk), e))
    b = max(1.0, float(b_eff))
    e_iid = float(e) * (1.0 - ((1.0 - float(tk) / float(e)) ** b))
    # At B=1 there is no inter-token temporal reuse; locality applies for B > 1
    eff_loc = 1.0 if b <= 1.0 else float(locality)
    return max(float(tk), min(float(e), eff_loc * e_iid))


def ep_bottleneck_experts(e_uniq: float, ep: int) -> float:
    """EP=2 max-rank order statistic: `0.5 * E_uniq + sqrt(E_uniq / (2 * pi))`."""
    eu = max(1.0, float(e_uniq))
    if int(ep) <= 1:
        return eu
    if int(ep) == 2:
        return 0.5 * eu + math.sqrt(eu / (2.0 * math.pi))
    # Generalization for EP > 2 (conservative order-statistic approximation)
    inv_ep = 1.0 / float(ep)
    return eu * inv_ep + math.sqrt(eu * inv_ep * (1.0 - inv_ep) * 2.0 * math.log(float(ep)))


def select_offload_mode(
    extra_tables: Sequence[Mapping[str, Any]],
    host_ram_gib: float,
    mac_free_gib: float,
    *,
    requested: str = "auto",
) -> tuple[str, str | None]:
    """Resolve canonical offload mode (`auto|rtx_ram|l14_nvme|nvme|mac_ram`) against per-table thresholds."""
    req = str(requested or "auto").strip().lower()
    if req not in CANONICAL_OFFLOAD_MODES:
        return req, f"unsupported offload_mode {req!r}"
    if not extra_tables:
        return "none", None

    total_tbl = sum(float(t.get("gib") or 0.0) for t in extra_tables)
    max_auto_min = max(float(t.get("ram_auto_min_gib") or 64.0) for t in extra_tables)
    supports_l14 = any(bool(t.get("supports_l14_nvme", False)) for t in extra_tables)
    supports_mac = all(bool(t.get("supports_mac_ram", False)) for t in extra_tables)

    def _can_rtx_ram() -> bool:
        return host_ram_gib >= max(max_auto_min, total_tbl + 24.0)

    def _can_l14() -> bool:
        return supports_l14 and host_ram_gib >= (total_tbl / 2.0) + 24.0

    def _can_nvme() -> bool:
        return host_ram_gib >= 8.0

    def _can_mac_ram() -> bool:
        return supports_mac and mac_free_gib >= max(200.0, total_tbl + 32.0)

    if req == "auto":
        if _can_rtx_ram():
            return "rtx_ram", None
        if _can_nvme():
            return "nvme", None
        return "nvme", f"host_ram_gib ({host_ram_gib:.1f}) < 8.0 GiB minimum for async NVMe offload"

    if req == "rtx_ram":
        if _can_rtx_ram():
            return "rtx_ram", None
        return req, f"rtx_ram requires >= {max(max_auto_min, total_tbl + 24.0):.1f} GiB host RAM (have {host_ram_gib:.1f})"
    if req == "l14_nvme":
        if _can_l14():
            return "l14_nvme", None
        return req, f"l14_nvme requires Engram table and >= {(total_tbl / 2.0) + 24.0:.1f} GiB host RAM"
    if req == "nvme":
        if _can_nvme():
            return "nvme", None
        return req, f"nvme offload requires >= 8.0 GiB host RAM (have {host_ram_gib:.1f})"
    if req == "mac_ram":
        if _can_mac_ram():
            return "mac_ram", None
        return req, f"mac_ram requires >= {max(200.0, total_tbl + 32.0):.1f} GiB free Mac RAM (have {mac_free_gib:.1f})"
    return req, "infeasible offload_mode"


# =============================================================================
# Adapter #1: AfdTopologyAdapter (All 7 TopologyAdapter Methods)
# =============================================================================
def _extract_node_roles(cluster: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [dict(n) for n in (cluster.get("nodes") or [])]
    gpus = [n for n in nodes if str(n.get("role") or "").lower() in ("coordinator", "gpu", "cuda")]
    macs = [n for n in nodes if str(n.get("role") or "").lower() in ("worker", "mac", "metal")]
    if not gpus and nodes:
        gpus = [nodes[0]]
    if not macs and len(nodes) > 1:
        macs = [nodes[1]]
    return gpus, macs


def _node_vram_gib(node: Mapping[str, Any]) -> float:
    host = node.get("host") or {}
    return float(host.get("vram_or_ram_gib") or host.get("vram_gib") or host.get("total_vram_gib") or 32.0)


def _node_host_ram_gib(node: Mapping[str, Any]) -> float:
    host = node.get("host") or {}
    return float(host.get("host_ram_usable_gib") or host.get("host_ram_gib") or 64.0)


def _node_dram_gbps(node: Mapping[str, Any], default: float) -> float:
    ceil = node.get("ceilings") or {}
    val = ceil.get("dram_floor_GB_s")
    if isinstance(val, (int, float)) and float(val) > 0.0:
        return float(val)
    return float(default)


def _node_peak_tensor_tflops(node: Mapping[str, Any], quant_family: str, default: float) -> float:
    """Return the probed peak tensor-unit / Tensor Core ceiling from `tflops_by_path` if present."""
    ceil = node.get("ceilings") or {}
    tbp = ceil.get("tflops_by_path")
    qf = quant_family.lower()
    if isinstance(tbp, Mapping):
        # Apple Silicon Metal 4 NAX tensor unit ceiling
        nax = tbp.get("matmul2d_nax")
        if tbp.get("nax_supported") is True and isinstance(nax, Mapping):
            for k in ("bf16", "fp16"):
                v = nax.get(k)
                if isinstance(v, (int, float)) and float(v) > 0:
                    return float(v)
        # NVIDIA CUDA Tensor Core ceiling (use max of PTX TC and cuBLASLt dense so Hopper wgmma isn't capped by mma.sync)
        ptx = tbp.get("ptx_tc")
        clt = tbp.get("cublaslt_dense") if isinstance(tbp.get("cublaslt_dense"), Mapping) else {}
        if isinstance(ptx, Mapping):
            if qf in ("mxfp4", "nvfp4") and isinstance(ptx.get("fp4"), (int, float)) and float(ptx["fp4"]) > 0:
                return float(ptx["fp4"])
            if qf in ("fp8", "fp8_b128"):
                cands_fp8 = [
                    float(v)
                    for v in (ptx.get("fp8"), clt.get("fp8"))
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0
                ]
                if cands_fp8:
                    return max(cands_fp8)
            cands_bf16 = [
                float(v)
                for v in (ptx.get("bf16"), ptx.get("fp16"), clt.get("bf16"), clt.get("fp16"))
                if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0
            ]
            if cands_bf16:
                return max(cands_bf16)
    return _node_tflops(node, quant_family, default)


def _validate_positive_finite_number(
    val: Any,
    field_name: str,
    *,
    min_val: float = 1e-9,
    max_val: float = 1e9,
) -> float:
    """Strictly validate a positive finite numeric input (rejects bool, str, NaN, Inf, overflow, subnormals, out-of-range)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name} must be a positive finite number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{field_name} overflows float range, got {val!r}") from exc
    if not math.isfinite(f) or f <= 0.0 or f < min_val or f > max_val:
        raise ValueError(f"{field_name} must be finite in [{min_val:g}, {max_val:g}], got {val!r}")
    return f


def _probed_grouped_gemm_tflops(
    node: Mapping[str, Any],
    quant_family: str,
    expert_occupancy: float,
    base_tflops: float,
) -> float:
    """Interpolate the hardware-probed grouped-GEMM TFLOPS ceiling at `expert_occupancy` rows/expert.

    Uses `ceilings.grouped_gemm_occupancy.points` when available on the node receipt,
    falling back to a smooth tile-fill occupancy curve (`base_tflops * occ / (occ + 16)`).
    """
    occ = max(0.5, float(expert_occupancy))
    ceil = node.get("ceilings") or {}
    ggo = ceil.get("grouped_gemm_occupancy")
    if isinstance(ggo, Mapping) and isinstance(ggo.get("points"), Mapping):
        pts: list[tuple[float, float]] = []
        qf = str(quant_family or "").lower()
        for pv in ggo["points"].values():
            if not isinstance(pv, Mapping):
                continue
            rpe = pv.get("rows_per_expert")
            if isinstance(rpe, bool) or not isinstance(rpe, (int, float)) or float(rpe) <= 0.0:
                continue
            atf: Any = None
            if "simdgroup_tflops" in pv:
                sg = pv.get("simdgroup_tflops")
                act = pv.get("active_tflops")
                sg_ok = not isinstance(sg, bool) and isinstance(sg, (int, float)) and float(sg) > 0.0
                act_ok = not isinstance(act, bool) and isinstance(act, (int, float)) and float(act) > 0.0
                if sg_ok and act_ok:
                    atf = max(float(sg), float(act))
                elif sg_ok:
                    atf = float(sg)
                elif act_ok:
                    atf = float(act)
            else:
                if qf in ("bf16", "fp16") and pv.get("cublaslt_bf16_tflops"):
                    atf = pv.get("cublaslt_bf16_tflops")
                elif qf in ("fp8", "fp8_b128") and pv.get("cublaslt_fp8_tflops"):
                    atf = pv.get("cublaslt_fp8_tflops")
                elif qf in ("mxfp4", "nvfp4") and pv.get("cublaslt_fp8_tflops"):
                    # Extrapolated 2x FP4 ceiling from probed cuBLASLt FP8 TFLOPS (prober measures BF16/FP8 directly).
                    atf = float(pv["cublaslt_fp8_tflops"]) * 2.0
                else:
                    atf = pv.get("active_tflops")
            if not isinstance(atf, bool) and isinstance(atf, (int, float)) and float(atf) > 0.0:
                pts.append((float(rpe), float(atf)))
        if len(pts) >= 2:
            pts.sort(key=lambda x: x[0])
            if occ <= pts[0][0]:
                return pts[0][1] * (occ / pts[0][0])
            if occ >= pts[-1][0]:
                return pts[-1][1]
            for idx in range(len(pts) - 1):
                x0, y0 = pts[idx]
                x1, y1 = pts[idx + 1]
                if x0 <= occ <= x1:
                    frac = (occ - x0) / max(1e-9, x1 - x0)
                    return y0 + frac * (y1 - y0)
            return pts[-1][1]
    return max(1.0, float(base_tflops) * (occ / (occ + 16.0)))


def _node_tflops(node: Mapping[str, Any], quant_family: str, default: float) -> float:
    ceil = node.get("ceilings") or {}
    qf = quant_family.lower()
    if qf in ("mxfp4", "nvfp4") and isinstance(ceil.get("fp4_tflops"), (int, float)) and float(ceil["fp4_tflops"]) > 0:
        return float(ceil["fp4_tflops"])
    if qf in ("fp8", "fp8_b128") and isinstance(ceil.get("fp8_tflops"), (int, float)) and float(ceil["fp8_tflops"]) > 0:
        return float(ceil["fp8_tflops"])
    if isinstance(ceil.get("bf16_tflops"), (int, float)) and float(ceil["bf16_tflops"]) > 0:
        return float(ceil["bf16_tflops"])
    if isinstance(ceil.get("fp16_tflops"), (int, float)) and float(ceil["fp16_tflops"]) > 0:
        return float(ceil["fp16_tflops"])
    return float(default)


def _normalize_quant_family(raw: str) -> str:
    q = str(raw or "").strip().lower()
    if q.startswith("bf16") or q == "fp16":
        return "bf16"
    if q.startswith("fp8"):
        return "fp8"
    if q.startswith("mxfp4"):
        return "mxfp4"
    if q.startswith("nvfp4"):
        return "nvfp4"
    if q.startswith("affine8") or q == "mlx-q8":
        return "affine8"
    if q.startswith("affine4") or q == "mlx-q4":
        return "affine4"
    return q.split("_")[0]


def _extract_mac_nnls_models(
    mac_node: Mapping[str, Any],
    graph: Mapping[str, Any],
    tuning_digests: Mapping[str, Any] | None,
) -> tuple[dict[str, float], dict[str, float], float] | None:
    """Extract fitted `(gu_model, dc_model, floor_gbps)` from tuning digest if matching BOTH `(quant, shape)`."""
    digest = None
    nid = str(mac_node.get("id") or "mac0")
    if isinstance(tuning_digests, Mapping):
        digest = tuning_digests.get(nid) or tuning_digests.get("mac0") or tuning_digests.get("mac")
        if digest is None and "entries" in tuning_digests:
            digest = tuning_digests
    if digest is None and isinstance(mac_node.get("tuning_digest"), Mapping):
        digest = mac_node["tuning_digest"]
    if not isinstance(digest, Mapping) or not digest.get("entries"):
        return None

    target_shape = str(graph.get("shape_slug") or "")
    target_quant = _normalize_quant_family(str(graph.get("quant_family") or ""))
    digest_quant = _normalize_quant_family(str(digest.get("quant") or ""))
    if target_quant and digest_quant and digest_quant != target_quant:
        return None

    entries = digest.get("entries") or []
    gu_pts: list[Mapping[str, Any]] = []
    dc_pts: list[Mapping[str, Any]] = []
    for e in entries:
        if not isinstance(e, Mapping):
            continue
        esh = str(e.get("shape") or digest.get("shape") or "")
        if target_shape and esh and esh != target_shape:
            continue
        eq = _normalize_quant_family(str(e.get("quant") or digest_quant))
        if target_quant and eq and eq != target_quant:
            continue
        op = str(e.get("op") or "")
        if op == "gate_up_glu":
            gu_pts.append(e)
        elif op == "down_combine":
            dc_pts.append(e)
    if not gu_pts or not dc_pts:
        return None

    bpe_gb = float(graph.get("bytes_per_expert_gb") or 0.001)
    no_gate = bool(graph.get("no_gate", False))
    gu_frac = (1.0 / 2.0) if no_gate else (2.0 / 3.0)
    dc_frac = 1.0 - gu_frac
    e_pool = int(graph.get("e_pool_tuner") or 64)

    gu_model = fit_nnls_2term(gu_pts, bpe_gb * gu_frac, e_pool=e_pool)
    dc_model = fit_nnls_2term(dc_pts, bpe_gb * dc_frac, e_pool=e_pool)
    floor = float(digest.get("dram_floor_GB_s") or _node_dram_gbps(mac_node, 580.0))
    return gu_model, dc_model, floor


def _split_moe_counts(graph: Mapping[str, Any], k0: int, k1: int | None = None) -> dict[str, int]:
    """Map canonical backbone cutoffs `(k0, k1)` -> exact local/remote MoE & backbone layer counts."""
    moe_indices = graph.get("moe_layer_indices")
    if isinstance(moe_indices, Sequence) and not isinstance(moe_indices, (str, bytes)) and len(moe_indices) > 0:
        m_idx = [int(i) for i in moe_indices]
    else:
        n_moe = int(graph.get("moe_layers") or graph.get("num_layers") or 40)
        m_idx = list(range(n_moe))
    backbone_layers = int(graph.get("backbone_layers") or max(len(m_idx), (m_idx[-1] + 1) if m_idx else 40))
    kk0 = max(0, int(k0))
    kk1 = max(kk0, int(k1) if k1 is not None else kk0)
    remote_start = max(kk0, kk1)
    tp2_local_moe = sum(1 for idx in m_idx if idx < kk0)
    rank1_local_moe = sum(1 for idx in m_idx if kk0 <= idx < remote_start)
    local_moe = tp2_local_moe + rank1_local_moe
    remote_moe = sum(1 for idx in m_idx if idx >= remote_start)
    return {
        "backbone_layers": backbone_layers,
        "total_moe_layers": len(m_idx),
        "non_moe_layers": max(0, backbone_layers - len(m_idx)),
        "k0": kk0,
        "k1": kk1,
        "remote_start": remote_start,
        "tp2_local_moe": tp2_local_moe,
        "rank1_local_moe": rank1_local_moe,
        "local_moe": local_moe,
        "remote_moe": remote_moe,
    }


class AfdTopologyAdapter:
    """HybridAFD Attention-FFN Disaggregation TopologyAdapter implementing all 7 protocol methods."""

    name: str = "hybridafd_afd"

    def __init__(
        self,
        *,
        priors: Mapping[str, float] | None = None,
        host_calibration: Mapping[str, Mapping[str, Any]] | None = None,
        use_measured_calibration: bool = True,
    ) -> None:
        self._explicit_priors: frozenset[str] = frozenset(str(k) for k in (priors or {}).keys())
        merged = dict(SOLVER_PRIORS)
        if priors:
            for k, v in priors.items():
                merged[str(k)] = float(v)
        self._priors: dict[str, float] = merged
        self._use_measured_calibration = bool(use_measured_calibration)
        if host_calibration is not None:
            self._host_calibration: dict[str, dict[str, Any]] = {str(k): dict(v) for k, v in host_calibration.items()}
        else:
            try:
                self._host_calibration = {
                    str(k): dict(v)
                    for k, v in (load_host_calibration().get("hosts") or {}).items()
                    if isinstance(v, Mapping)
                }
            except Exception:
                self._host_calibration = {}

    def _resolve_host_priors(
        self,
        gpu0: Mapping[str, Any],
        mac0: Mapping[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Overlay per-host measured phase-budget calibration onto `self._priors` (with clean fallback)."""
        eff = dict(self._priors)
        if not self._use_measured_calibration:
            return eff, {
                "calibration_source": "fallback_priors",
                "gpu_sku_calibrated": None,
                "mac_sku_calibrated": None,
            }

        gpu_sku = str(gpu0.get("sku_id") or "").strip().lower()
        mac_sku = str(mac0.get("sku_id") or "").strip().lower()
        gpu_cal = self._host_calibration.get(gpu_sku)
        mac_cal = self._host_calibration.get(mac_sku)

        calibrated_fields: list[str] = []
        if isinstance(gpu_cal, Mapping):
            for key in ("gpu_pf_attn_eff", "gpu_pf_moe_eff", "gpu_layer_dispatch_us", "wire_host_sync_us"):
                if key not in self._explicit_priors and isinstance(gpu_cal.get(key), (int, float)):
                    eff[key] = float(gpu_cal[key])
                    calibrated_fields.append(key)
        if isinstance(mac_cal, Mapping):
            for key in ("mac_pf_eff", "mac_cb_overhead_us"):
                if key not in self._explicit_priors and isinstance(mac_cal.get(key), (int, float)):
                    eff[key] = float(mac_cal[key])
                    calibrated_fields.append(key)

        dispatch_keys = {"gpu_layer_dispatch_us", "mac_cb_overhead_us", "wire_host_sync_us"}
        if not calibrated_fields:
            cal_src = "fallback_priors"
        elif any(k in dispatch_keys for k in calibrated_fields):
            cal_src = "measured_phase_budget"
        else:
            cal_src = "measured_occupancy_and_prior_dispatch"

        return eff, {
            "calibration_source": cal_src,
            "gpu_sku_calibrated": gpu_sku if isinstance(gpu_cal, Mapping) else None,
            "mac_sku_calibrated": mac_sku if isinstance(mac_cal, Mapping) else None,
            "calibrated_fields": calibrated_fields,
        }

    def enumerate(
        self,
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        if _is_gguf_graph(graph):
            raise HybridAFDError(
                "ERR_UNSUPPORTED_MODEL",
                f"HybridAFD does not support GGUF checkpoint {graph.get('repo_id')!r}; use Official HF Big 4 (BF16/FP8/MXFP4/NVFP4).",
            )
        gpus, macs = _extract_node_roles(cluster)
        backbone_layers = int(graph.get("backbone_layers") or graph.get("num_layers") or 40)
        k_min = int(constraints.get("min_local_layers", graph.get("min_local_layers", 0)))
        k_max = int(constraints.get("max_local_layers", graph.get("max_local_layers", max(0, backbone_layers - 1))))
        k_fixed = constraints.get("local_layers")

        tp_req = constraints.get("tp")
        single_gpu_only = str(graph.get("slug") or "") in SINGLE_GPU_ONLY_SLUGS
        if tp_req:
            tp_choices = [int(tp_req)]
        elif single_gpu_only:
            tp_choices = [1]
        else:
            tp_choices = [max(1, len(gpus))]
        ep_req = constraints.get("ep")
        ep_choices = [int(ep_req)] if ep_req else ([max(1, len(macs))] if macs else [1])

        req_offload = str(constraints.get("offload_mode") or "auto")
        req_wire = str(constraints.get("wire_format") or graph.get("default_wire_format") or "bf16")
        req_ctx = int(constraints.get("max_context") or graph.get("default_context") or 131072)
        req_slots = int(constraints.get("slots") or graph.get("default_slots") or 8)
        req_kv_pool_tokens = constraints.get("kv_pool_tokens")
        req_paged_kv = constraints.get("paged_kv")
        link_topo_req = constraints.get("link_topology")

        # Determine link topologies from fabric
        if link_topo_req:
            link_topos = [str(link_topo_req)]
        else:
            has_dual = any(
                str(lk.get("link_topology") or "") == "dual_10gbe_striped"
                or int(lk.get("link_count") or 1) >= 2
                for lk in fabric
            )
            has_tb5 = any("tb5" in str(lk.get("link_class") or "").lower() for lk in fabric)
            has_direct_tb_ip = any(
                str(lk.get("link_class") or "").lower() in DIRECT_TB_USB4_IP_LINK_CLASSES
                for lk in fabric
            )
            if has_tb5 and max(ep_choices) >= 2:
                link_topos = ["tb5_rdma"]
            elif has_direct_tb_ip and max(ep_choices) == 1:
                link_topos = ["direct_tb_ip"]
            elif has_dual and max(ep_choices) >= 2:
                link_topos = ["dual_10gbe_striped", "single_10gbe"]
            else:
                link_topos = ["single_10gbe"]

        # Canonical backbone layer cutoffs matching TF_AFD_LOCAL_LAYERS / --local-layers
        r1_fixed = constraints.get("rank1_local_layers")
        k_hi = min(backbone_layers - 1, k_max)
        if k_fixed is not None:
            k_values = [int(k_fixed)]
        else:
            k_values = []
            for k_cand in range(max(0, k_min), k_hi + 1):
                k1_cand = int(r1_fixed) if r1_fixed is not None else k_cand
                if k1_cand < k_cand:
                    continue
                sp = _split_moe_counts(graph, k_cand, k1_cand)
                if macs and sp["remote_moe"] < 1:
                    continue
                k_values.append(k_cand)

        moe_indices = [
            int(i)
            for i in (graph.get("moe_layer_indices") or [])
            if isinstance(i, int)
        ]
        supports_asym_tp2 = bool(graph.get("supports_asym_tp2", False))

        candidates: list[dict[str, Any]] = []
        for tp in tp_choices:
            for ep in ep_choices:
                for ltopo in link_topos:
                    for k in k_values:
                        if r1_fixed is not None:
                            k1_list = [int(r1_fixed)]
                        elif tp == 2 and supports_asym_tp2:
                            # Symmetric (K1=K0) + canonical asymmetric rank-1 cutoffs at MoE layer boundaries
                            k1_list = [k]
                            for m_idx in moe_indices:
                                if k < m_idx <= k_hi:
                                    sp_a = _split_moe_counts(graph, k, m_idx)
                                    if sp_a["rank1_local_moe"] > 0 and (not macs or sp_a["remote_moe"] >= 1):
                                        k1_list.append(m_idx)
                        else:
                            k1_list = [k]
                        for k1_val in k1_list:
                            candidates.append(
                                {
                                    "K": k,
                                    "K1_asym": k1_val,
                                    "tp": tp,
                                    "ep": ep,
                                    "link_topology": ltopo,
                                    "offload_mode": req_offload,
                                    "slots": req_slots,
                                    "max_context": req_ctx,
                                    **(
                                        {"kv_pool_tokens": int(req_kv_pool_tokens)}
                                        if req_kv_pool_tokens is not None
                                        else {}
                                    ),
                                    **(
                                        {"paged_kv": bool(req_paged_kv)}
                                        if req_paged_kv is not None
                                        else {}
                                    ),
                                    "wire_format": req_wire,
                                    "drafter_enabled": bool(
                                        constraints.get("drafter_enabled", (graph.get("drafter") or {}).get("active_speculative", False))
                                    ),
                                }
                            )
        dr_meta = graph.get("drafter") or {}
        if (
            candidates
            and "drafter_enabled" not in constraints
            and bool(dr_meta.get("active_speculative", False))
            and not bool(dr_meta.get("bundled", True))
            and not any(self.is_feasible(c, cluster, fabric, graph, constraints)[0] for c in candidates)
        ):
            candidates = [{**c, "drafter_enabled": False} for c in candidates]
        return candidates

    def _compute_memory_footprint(
        self,
        cand: Mapping[str, Any],
        cluster: Mapping[str, Any],
        graph: Mapping[str, Any],
    ) -> dict[str, Any]:
        P = self._priors
        gpus, macs = _extract_node_roles(cluster)
        tp = max(1, int(cand.get("tp") or len(gpus) or 1))
        ep = max(1, int(cand.get("ep") or len(macs) or 1))
        k0 = int(cand.get("K") or 0)
        k1 = int(cand.get("K1_asym") if cand.get("K1_asym") is not None else k0)
        sp = _split_moe_counts(graph, k0, k1)
        tp2_local_moe = sp["tp2_local_moe"]
        rank1_local_moe = sp["rank1_local_moe"]
        local_moe = sp["local_moe"]
        remote_layers = sp["remote_moe"]

        per_layer_gib = float(graph.get("per_layer_gib") or 0.0)
        mac_per_layer_gib = float(graph.get("mac_per_layer_gib") or per_layer_gib)
        base_coord_gib = float(graph.get("base_coord_gib") or 0.0)
        embed_gib = 0.5 * float(graph.get("embed_lmhead_gib") or 0.0)
        drafter_info = graph.get("drafter") or {}
        drafter_on = bool(cand.get("drafter_enabled"))
        drafter_gib = float(drafter_info.get("gib") or 0.0) if drafter_on else 0.0
        slots = max(1, int(cand.get("slots") or 1))
        drafter_ws_raw = float(drafter_info.get("workspace_gib") or 0.0) if drafter_on else 0.0
        ws_fixed = float(P.get("drafter_ws_fixed_frac", 0.55))
        drafter_ws_gib = drafter_ws_raw * (ws_fixed + (1.0 - ws_fixed) * (slots / 8.0))
        drafter_tp_sharded = bool(drafter_info.get("tp_sharded", False))

        max_ctx = max(1024, int(cand.get("max_context") or 32768))
        kv_bytes_per_tok = float(graph.get("kv_bytes_per_token") or 20480)
        is_paged_kv = bool(cand.get("paged_kv", graph.get("paged_kv", graph.get("kv_shared_pool", False))))
        raw_pool_toks = cand.get("kv_pool_tokens")
        if raw_pool_toks is None:
            raw_pool_toks = graph.get("kv_pool_tokens")
        kv_budget = compute_kv_budget_gib(
            kv_bytes_per_tok,
            slots,
            max_ctx,
            paged_kv=is_paged_kv,
            kv_pool_tokens=int(raw_pool_toks) if raw_pool_toks is not None else None,
        )
        kv_total_gib = float(kv_budget["kv_total_gib"])
        # MLA compressed KV latent is replicated whole on every TP rank (cuda/hybrid_afd_engine.cu:1258);
        # standard multi-head KV caches shard across TP ranks.
        kv_per_gpu_gib = kv_total_gib if str(graph.get("attn_kind") or "") == "mla" else (kv_total_gib / float(tp))

        # Offload resolution for extra_tables (Engram / PLE)
        host_ram_gib = _node_host_ram_gib(gpus[0]) if gpus else 64.0
        mac_ram_gib = _node_vram_gib(macs[0]) if macs else 0.0
        mac_usable_gib = usable_mac_wired_gib(mac_ram_gib) if macs else 0.0
        mac_moe_per_rank_gib = (remote_layers * mac_per_layer_gib) / float(ep) if macs else 0.0
        mac_scratch_gib = float(P["mac_scratch_gib"])
        mac_free_for_extra = max(0.0, mac_ram_gib - mac_moe_per_rank_gib - mac_scratch_gib)

        extra_tables = graph.get("extra_tables") or []
        offload_resolved, offload_err = select_offload_mode(
            extra_tables,
            host_ram_gib,
            mac_free_for_extra,
            requested=str(cand.get("offload_mode") or "auto"),
        )
        total_extra_gib = sum(float(t.get("gib") or 0.0) for t in extra_tables)
        extra_mac_gib = total_extra_gib if offload_resolved == "mac_ram" else 0.0
        if offload_resolved == "rtx_ram":
            host_rss_gib = total_extra_gib + float(P["host_rss_ram_overhead_gib"])
        elif offload_resolved == "l14_nvme":
            host_rss_gib = (total_extra_gib * 0.5) + float(P["host_rss_ram_overhead_gib"])
        elif offload_resolved == "nvme":
            host_rss_gib = (
                float(P["host_rss_nvme_ple_gib"])
                if any(t["name"] == "ple" for t in extra_tables)
                else float(P["host_rss_nvme_engram_gib"])
            )
        else:
            host_rss_gib = float(P["host_rss_base_gib"]) + (float(P["host_rss_per_slot_gib"]) * slots)

        # Uniform per-slot CUDA activation scratch (+ unified OS/CUDA runtime on sm_121).
        # Catalog `base_coord_gib` already includes rank-0 CUDA context + base runtime overhead,
        # so `cuda_ctx_gib` is NOT double-added on top of `base_coord_gib` at TP=1 (only preserved
        # unsharded across symmetric TP ranks and charged on pure-worker GPU1 in asym-TP2).
        is_unified_gpu = any(
            str(g.get("sku_id") or "").endswith("gb10") or _node_dram_gbps(g, 1600.0) < 400.0
            for g in gpus[:tp]
        )
        cuda_ctx_gib = float(P["cuda_runtime_scratch_base_gib"])
        slot_scratch_gib = float(P["cuda_runtime_scratch_per_slot_gib"]) * slots
        if is_unified_gpu:
            slot_scratch_gib += float(P["unified_gpu_runtime_gib"])

        # Batched GDN/QSA CUDA prefill pass-row scratch + auto fused-pack projections
        # (coordinators/qwen4/native_admission.zig:232-251, cuda_gpu.zig:404).
        # Steps down to 128 rows on <= 16 GiB GPUs; auto-enables fused pack when VRAM >= 48 GiB.
        gpu_cap0_gib = _node_vram_gib(gpus[0]) if gpus else 32.0
        if str(graph.get("attn_kind") or "") == "gdn_qsa":
            raw_pf_rows = cand.get("prefill_pass_rows")
            if raw_pf_rows is not None:
                eff_pf_rows = float(raw_pf_rows)
            else:
                default_pf = float(graph.get("prefill_chunk_tokens") or 128)
                eff_pf_rows = 128.0 if gpu_cap0_gib < 24.0 else default_pf
            if eff_pf_rows > 128.0:
                pf_scale = min(1.0, (eff_pf_rows - 128.0) / (4096.0 - 128.0))
                slot_scratch_gib += 1.60 * pf_scale
                if gpu_cap0_gib >= 48.0 and eff_pf_rows >= 4096.0:
                    slot_scratch_gib += 1.79

        # Smooth, continuous per-rank KV workspace / page-table overhead (zero context-length step jump):
        # fixed runtime scratch covers small KV slabs <= kv_page_table_slab_gib; larger KV pools scale
        # proportionally with per-rank KV footprint so e.g. 2x1M and 8x262K (both 40.96 GiB KV) match identically.
        kv_slab_gib = float(P["kv_page_table_slab_gib"])
        kv_ws_frac = float(P["kv_page_table_overhead_frac"])

        def _kv_workspace_gib(kv_rank_gib: float) -> float:
            return max(0.0, float(kv_rank_gib) - kv_slab_gib) * kv_ws_frac

        # Per-GPU peak memory:
        # 1) Asymmetric coordinator-worker TP=2 (coordinators/nemotron/cuda_worker.zig, cuda_native.zig):
        #    Rank 0 holds non-sharded backbone + KV cache + TP-sharded 0..K0-1 MoE + TP comm arena;
        #    Rank 1 holds ONLY its TP-sharded 0..K0-1 MoE half + full asymmetric delta K0..K1-1 MoE + its CUDA ctx.
        # 2) Symmetric TP (AllReduce): embed_tokens, CUDA context, and drafter (dspark/) replicated whole on every TP rank
        #    (third_party/tensorfold/zig/src/families/minimax_m3/cuda_native.zig:123-133); projections/MoE sharded by 1/tp.
        is_asym_worker_tp2 = (tp == 2) and (rank1_local_moe > 0 or bool(graph.get("supports_asym_tp2", False)))
        drafter_rank_w = (drafter_gib / float(tp)) if drafter_tp_sharded else drafter_gib
        if is_asym_worker_tp2:
            comm_arena = float(P["asym_tp_rank0_comm_gib"])
            gpu0_peak = (
                base_coord_gib
                + drafter_rank_w
                + max(0.0, drafter_ws_gib - comm_arena)
                + (tp2_local_moe * per_layer_gib) / 2.0
                + kv_total_gib
                + _kv_workspace_gib(kv_total_gib)
                + slot_scratch_gib
                + comm_arena
            )
            gpu1_peak = (
                (tp2_local_moe * per_layer_gib) / 2.0
                + rank1_local_moe * per_layer_gib
                + (drafter_rank_w if drafter_tp_sharded else 0.0)
                + cuda_ctx_gib
                + slot_scratch_gib
            )
            gpu_peak_per_rank = [gpu0_peak, gpu1_peak]
        else:
            if tp == 1:
                base_shard = base_coord_gib + drafter_gib + drafter_ws_gib
            else:
                non_shard = min(base_coord_gib, embed_gib + cuda_ctx_gib)
                base_shard = non_shard + (base_coord_gib - non_shard) / float(tp) + drafter_rank_w + (drafter_ws_gib / float(tp))
            local_w = (local_moe * per_layer_gib) / float(tp)
            rank_kv_ws = _kv_workspace_gib(kv_per_gpu_gib)
            gpu_peak_per_rank = [base_shard + local_w + kv_per_gpu_gib + rank_kv_ws + slot_scratch_gib for _ in range(tp)]
            # On unified-memory multi-node GPUs (sm_121), each node's Linux host/RDMA process shares its GPU memory pool
            if is_unified_gpu and tp >= 2:
                gpu_peak_per_rank[0] += min(host_rss_gib, float(P["unified_rank0_host_rss_cap_gib"]))
                worker_rss_gib = float(P.get("unified_worker_host_rss_gib", 2.7))
                for r_idx in range(1, tp):
                    gpu_peak_per_rank[r_idx] += worker_rss_gib
        vision_vram_gib = float(graph.get("vision_vram_gib") or 0.0)
        if bool(cand.get("vision_enabled")) and vision_vram_gib > 0.0 and gpu_peak_per_rank:
            gpu_peak_per_rank[0] += vision_vram_gib

        # Uniform architecture-derived Mac steady-state scratch (zero per-slug constants)
        mac_scratch_peak = (
            float(P["mac_peak_scratch_base_gib"])
            + float(P["mac_peak_scratch_per_layer_frac"]) * mac_per_layer_gib
        )
        mac_feas_scratch = mac_feasibility_scratch_gib(P)
        mac_peak_per_rank = (mac_moe_per_rank_gib + extra_mac_gib + mac_scratch_peak) if (macs and remote_layers > 0) else (0.5 if macs else 0.0)
        mac_feas_per_rank = (mac_moe_per_rank_gib + extra_mac_gib + mac_feas_scratch) if (macs and remote_layers > 0) else (0.5 if macs else 0.0)

        return {
            "gpu_peak_per_rank": gpu_peak_per_rank,
            "gpu_vram_caps": [_node_vram_gib(g) for g in gpus[:tp]] if gpus else [32.0] * tp,
            "is_unified_gpu": is_unified_gpu,
            "mac_peak_per_rank": mac_peak_per_rank,
            "mac_feas_per_rank": mac_feas_per_rank,
            "mac_usable_cap": mac_usable_gib,
            "host_rss_gib": host_rss_gib,
            "host_ram_gib": host_ram_gib,
            "offload_resolved": offload_resolved,
            "offload_err": offload_err,
            "kv_per_gpu_gib": kv_per_gpu_gib,
            "kv_budget_mode": kv_budget["kv_budget_mode"],
            "kv_pool_tokens": kv_budget["kv_pool_tokens"],
            "remote_layers": remote_layers,
            "local_moe_layers": local_moe,
        }

    def rank_safety_margin_gib(
        self,
        cap_gib: float,
        *,
        is_unified_gpu: bool = False,
        constraints: Mapping[str, Any] | None = None,
    ) -> float:
        """Principled per-rank CUDA VRAM safety reserve (driver floor + proportional allocator/OS headroom)."""
        if constraints and constraints.get("cuda_margin_gib") is not None:
            return float(constraints["cuda_margin_gib"])
        P = self._priors
        frac = float(P["unified_gpu_margin_frac"] if is_unified_gpu else P["cuda_margin_frac"])
        return max(float(P["cuda_margin_gib"]), frac * max(0.0, float(cap_gib)))

    def is_feasible(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        constraints: Mapping[str, Any],
    ) -> tuple[bool, str | None]:
        if _is_gguf_graph(graph):
            return False, "ERR_UNSUPPORTED_MODEL: GGUF format unsupported"
        gpus, macs = _extract_node_roles(cluster)
        mem = self._compute_memory_footprint(candidate, cluster, graph)

        if mem["offload_err"] is not None:
            return False, f"offload_infeasible: {mem['offload_err']}"

        # 1. GPU VRAM cap per rank (gpu_peak_per_rank already includes runtime+slot scratch; add proportional driver/OS margin)
        for r_idx, peak in enumerate(mem["gpu_peak_per_rank"]):
            cap = mem["gpu_vram_caps"][r_idx] if r_idx < len(mem["gpu_vram_caps"]) else mem["gpu_vram_caps"][0]
            margin = self.rank_safety_margin_gib(cap, is_unified_gpu=bool(mem["is_unified_gpu"]), constraints=constraints)
            if peak + margin > cap:
                return False, f"ERR_VRAM_CAP: gpu{r_idx} peak {peak + margin:.2f} GiB > {cap:.2f} GiB"

        # 2. Mac wired cap per rank (0.00 MB swap)
        if mem["remote_layers"] > 0:
            if not macs:
                return False, "ERR_MAC_MEMORY_CAP: remote layers require at least one Mac worker node"
            for m_idx, mnode in enumerate(macs[: int(candidate.get("ep") or 1)]):
                cap = usable_mac_wired_gib(_node_vram_gib(mnode))
                if mem["mac_feas_per_rank"] > cap:
                    return (
                        False,
                        f"ERR_MAC_MEMORY_CAP: mac{m_idx} wired {mem['mac_feas_per_rank']:.2f} GiB > usable cap {cap:.2f} GiB",
                    )

        # 3. Optional disk space guard (1.10x requirement)
        free_disk = constraints.get("free_disk_gib")
        req_disk = constraints.get("required_disk_gib")
        if isinstance(free_disk, (int, float)) and isinstance(req_disk, (int, float)) and float(req_disk) > 0:
            if float(free_disk) < float(req_disk) * 1.10:
                return False, f"ERR_DISK_SPACE: free {free_disk:.1f} GiB < 1.10x required {req_disk:.1f} GiB"

        return True, None

    def evaluate(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        fabric: Sequence[Mapping[str, Any]],
        graph: Mapping[str, Any],
        tuning_digests: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        gpus, macs = _extract_node_roles(cluster)
        gpu0 = gpus[0] if gpus else {}
        mac0 = macs[0] if macs else {}
        P, cal_meta = self._resolve_host_priors(gpu0, mac0)

        tp = max(1, int(candidate.get("tp") or len(gpus) or 1))
        ep = max(1, int(candidate.get("ep") or len(macs) or 1))
        k0 = int(candidate.get("K") or 0)
        k1 = int(candidate.get("K1_asym") if candidate.get("K1_asym") is not None else k0)
        sp = _split_moe_counts(graph, k0, k1)
        backbone_layers = sp["backbone_layers"]
        moe_layers = sp["total_moe_layers"]
        non_moe_layers = sp["non_moe_layers"]
        tp2_local_moe = sp["tp2_local_moe"]
        rank1_local_moe = sp["rank1_local_moe"]
        local_moe_eff = sp["local_moe"]
        remote_layers = sp["remote_moe"]

        hidden = int(graph.get("hidden_size") or 4096)
        hidden_moe = int(graph.get("moe_hidden_size") or hidden)
        inter = int(graph.get("moe_intermediate_size") or 2048)
        num_experts = int(graph.get("num_experts") or 64)
        topk = int(graph.get("num_experts_per_tok") or 6)
        bpe_gb = float(graph.get("bytes_per_expert_gb") or 0.001)
        qfam = str(graph.get("quant_family") or "mxfp4").lower()
        no_gate = bool(graph.get("no_gate", False))

        # Hardware ceilings
        bw_gpu = _node_dram_gbps(gpu0, 1600.0)
        tflops_gpu = _node_tflops(gpu0, qfam, 400.0)
        tflops_gpu_bf16 = _node_tflops(gpu0, "bf16", 400.0)
        tflops_gpu_peak = _node_peak_tensor_tflops(gpu0, qfam, tflops_gpu)
        tflops_gpu_bf16_peak = _node_peak_tensor_tflops(gpu0, "bf16", tflops_gpu_bf16)
        bw_mac = _node_dram_gbps(mac0, 990.0) if mac0 else bw_gpu
        tflops_mac = _node_tflops(mac0, "bf16", 28.0) if mac0 else tflops_gpu
        tflops_mac_peak = _node_peak_tensor_tflops(mac0, "bf16", tflops_mac) if mac0 else tflops_gpu_peak

        # Fabric parameters — NEVER overwrite a measured/recorded RTT!
        link0 = fabric[0] if fabric else {}
        rtt_p50_us = float(link0.get("rtt_p50_us") or 180.0)
        bw_link_gbps = max(0.05, float(link0.get("bw_bidir_GB_s") or 1.15))
        link_topo = str(candidate.get("link_topology") or link0.get("link_topology") or "single_10gbe")
        ep_peer_rtt_us = float(link0.get("ep_peer_rtt_p50_us") or (35.0 if "tb5_rdma" in link_topo else (110.0 if "tb5" in link_topo else 180.0)))
        ep_peer_bw_gbps = max(0.5, float(link0.get("ep_peer_bw_GB_s") or (4.8 if "tb5_rdma" in link_topo else 1.8)))

        # NNLS fitted Mac MoE kernel model (if tuning digest matches BOTH quant and shape)
        nnls_tuple = _extract_mac_nnls_models(mac0, graph, tuning_digests) if mac0 else None

        mem = self._compute_memory_footprint(candidate, cluster, graph)
        offload_resolved = mem["offload_resolved"]
        attn_layers = int(graph.get("attn_layers") or backbone_layers)
        linear_layers = int(graph.get("linear_layers") or 0)
        interleaved_moe = bool(graph.get("interleaved_moe", False))
        attn_frac = float(attn_layers) / float(max(1, attn_layers + linear_layers))
        kv_bytes_per_tok = float(graph.get("kv_bytes_per_token") or 20480.0)
        supports_pingpong = bool(graph.get("supports_pingpong", True))
        ced_boundary = graph.get("ced_boundary_layer")
        ced_kept_rows = int(graph.get("ced_kept_rows") or 128)
        default_pf_pass_rows = float(graph.get("prefill_chunk_tokens") or 512)
        if "prefill_pass_rows" in candidate and candidate["prefill_pass_rows"] is not None:
            pf_chunk = _validate_positive_finite_number(
                candidate["prefill_pass_rows"], "prefill_pass_rows", min_val=1.0, max_val=1_048_576.0
            )
        else:
            pf_chunk = default_pf_pass_rows
        if "expert_occupancy" in candidate and candidate["expert_occupancy"] is not None:
            expert_occ = _validate_positive_finite_number(
                candidate["expert_occupancy"], "expert_occupancy", min_val=1e-6, max_val=1_048_576.0
            )
        else:
            expert_occ = max(0.5, (pf_chunk * float(topk)) / float(max(1, num_experts)))
        # Apply the exact same probed grouped-GEMM occupancy ceiling whether pass size /
        # occupancy was explicitly provided or resolved from the model default (zero discontinuity).
        gpu_occ_cap_tf = _probed_grouped_gemm_tflops(gpu0, qfam, expert_occ, tflops_gpu)
        mac_occ_cap_tf = _probed_grouped_gemm_tflops(mac0, "bf16", expert_occ, tflops_mac) if mac0 else gpu_occ_cap_tf
        gpu_occ_scale = min(1.0, gpu_occ_cap_tf / max(1e-6, tflops_gpu * P["gpu_pf_moe_eff"]))
        mac_occ_scale = min(1.0, mac_occ_cap_tf / max(1e-6, tflops_mac * P["mac_pf_eff"]))

        # Architecture-derived per-layer non-routed bytes
        layers_info = graph.get("layers") or []
        attn_w_gb = (float(layers_info[0]["attention_bytes"]) / 1e9) if layers_info else 0.12
        shared_w_gb = (float(layers_info[0]["shared_bytes"]) / 1e9) if layers_info else 0.06
        embed_lmhead_gb = float(graph.get("embed_lmhead_gib") or 2.0) * 1.07374
        lm_head_us = (0.5 * embed_lmhead_gb / (P["eta_bw_gpu"] * bw_gpu * tp)) * 1e6 + P["gpu_lm_head_dispatch_us"]

        def _t_tp_layer_us(b_rows: float, eff_tp: int = tp) -> float:
            if eff_tp <= 1:
                return 0.0
            p2p_bw = float((gpu0.get("host") or {}).get("p2p_unidir_GB_s") or 22.0)
            allred_bytes = 2.0 * b_rows * hidden * 2.0
            return P["gpu_tp_allreduce_us"] + (allred_bytes / (max(5.0, p2p_bw) * 1e9)) * 1e6

        def _t_attn_layer_us(b_rows: float, ctx_len: float) -> float:
            # Constant-state GDN/Mamba-2 layers have O(1) state read vs MLA/GQA O(L_ctx) KV read
            w_us = (attn_w_gb / (P["eta_bw_gpu"] * bw_gpu * tp)) * 1e6
            kv_per_attn_gb = (kv_bytes_per_tok / float(max(1, attn_layers))) * ctx_len / 1e9
            kv_us = attn_frac * (kv_per_attn_gb * max(1.0, b_rows * 0.5) / (P["eta_bw_gpu"] * bw_gpu * tp)) * 1e6
            linear_state_us = (1.0 - attn_frac) * (P["linear_state_read_gb"] / (P["eta_bw_gpu"] * bw_gpu)) * 1e6 * b_rows
            return P["gpu_layer_dispatch_us"] + w_us + kv_us + linear_state_us

        def _t_shared_layer_us(b_rows: float) -> float:
            w_us = (shared_w_gb / (P["eta_bw_gpu"] * bw_gpu * tp)) * 1e6
            compute_us = (b_rows * 6.0 * hidden * min(inter, 2048) / (max(1.0, tflops_gpu * tp) * 1e12)) * 1e6
            return P["gpu_shared_dispatch_us"] + max(w_us, compute_us)

        def _t_moe_gpu_layer_us(b_rows: float, eff_tp: int = tp) -> float:
            eu = expected_unique_experts(b_rows, num_experts, topk, locality=P["routing_locality_factor"])
            active_gb = eu * bpe_gb
            bw_us = (active_gb / (P["eta_bw_gpu"] * bw_gpu * eff_tp)) * 1e6
            flops = b_rows * topk * (4.0 if no_gate else 6.0) * hidden_moe * inter
            comp_us = (flops / (max(1.0, tflops_gpu * eff_tp) * 1e12)) * 1e6
            return P["gpu_moe_dispatch_us"] + max(bw_us, comp_us)

        mac_hop_mode = str(candidate.get("mac_hop_mode") or "h2_prearmed")
        mac_cb_us = resolve_mac_hop_overhead_us(P, mac_hop_mode=mac_hop_mode)

        def _t_moe_mac_layer_us(b_rows: float) -> float:
            eu = expected_unique_experts(b_rows, num_experts, topk, locality=P["routing_locality_factor"])
            eu_bot = ep_bottleneck_experts(eu, ep)
            pairs_bot = b_rows * float(topk) / float(ep)
            if nnls_tuple is not None:
                gu_m, dc_m, _ = nnls_tuple
                gu_frac = 0.5 if no_gate else (2.0 / 3.0)
                t_gu = predict_nnls_us(gu_m, eu_bot, pairs_bot, bpe_gb * gu_frac)
                t_dc = predict_nnls_us(dc_m, eu_bot, pairs_bot, bpe_gb * (1.0 - gu_frac))
                return t_gu + t_dc + mac_cb_us
            active_gb = eu_bot * bpe_gb
            # `bw_mac` from hardware receipts is already a measured DRAM floor (~80% of nominal);
            # avoid double-discounting it on sku_only/arch_fallback while still scaling with `eta_bw_mac`.
            eff_mac_dec = min(0.96, P["eta_bw_mac"] * 1.10)
            bw_us = (active_gb / (eff_mac_dec * bw_mac)) * 1e6
            flops = pairs_bot * (4.0 if no_gate else 6.0) * hidden_moe * inter
            comp_us = (flops / (max(1.0, tflops_mac) * 1e12)) * 1e6
            return max(P["mac_fallback_dispatch_us"], mac_cb_us) + max(bw_us, comp_us)

        wire_format_c1 = str(candidate.get("wire_format") or graph.get("default_wire_format") or "bf16")
        wire_budget_c1 = compute_wire_bytes_per_token(
            graph,
            remote_layers,
            link_topology=link_topo,
            wire_format=wire_format_c1,
            b_rows=1.0,
        )

        def _t_wire_layer_us(b_rows: float) -> float:
            # Exact lossless BF16 activation send + routing IDs/weights + BF16 (or FP32 striped) return
            tx_bytes = b_rows * (2.0 * hidden_moe + 8.0 * topk) + 24.0
            rx_elem_bytes = 4.0 if link_topo == "dual_10gbe_striped" else 2.0
            rx_bytes = b_rows * (rx_elem_bytes * hidden_moe) + 24.0
            eff_bw = bw_link_gbps * (P["dual_striped_bw_eff"] if link_topo == "dual_10gbe_striped" else 1.0)
            xfer_us = ((tx_bytes + rx_bytes) / (eff_bw * 1e9)) * 1e6
            base_4k_us = (8192.0 / (bw_link_gbps * 1e9)) * 1e6
            extra_xfer_us = max(0.0, xfer_us - base_4k_us)
            ep_sync_us = 0.0
            if ep >= 2 and link_topo != "dual_10gbe_striped":
                ep_sync_us = ep_peer_rtt_us + (rx_bytes / (ep_peer_bw_gbps * 1e9)) * 1e6
            return rtt_p50_us + P["wire_host_sync_us"] + extra_xfer_us + ep_sync_us

        def _t_offload_layer_us(b_rows: float) -> float:
            if not (graph.get("extra_tables") or []):
                return 0.0
            if offload_resolved == "rtx_ram":
                return P["offload_rtx_ram_us_per_row"] * b_rows
            if offload_resolved == "l14_nvme":
                return P["offload_l14_nvme_us_per_row"] * b_rows
            if offload_resolved == "nvme":
                nvme_p50 = float((gpu0.get("host") or {}).get("nvme_rand4k_p50_us") or 65.0)
                return min(P["offload_nvme_cap_us"], nvme_p50 * P["offload_nvme_p50_frac"])
            return P["offload_mac_ram_us"]

        drafter_info = graph.get("drafter") or {}
        d_eff_gb = max(float(drafter_info.get("gib") or 0.0), (attn_w_gb + shared_w_gb) * 3.0) * 1.07374

        # Wire actual decode context length (P2-1) — honors candidate.decode_context_tokens bounded by max_context
        max_ctx_cfg = max(128, int(candidate.get("max_context") or graph.get("default_context") or 131072))
        decode_ctx_len = float(
            min(
                max_ctx_cfg,
                max(128, int(candidate.get("decode_context_tokens") or 2048)),
            )
        )

        def _step_time_us(concurrency: int, verify_width: float, ctx_len: float = decode_ctx_len) -> float:
            b_eff = float(concurrency) * float(verify_width)
            t_tp = _t_tp_layer_us(b_eff, tp)
            t_off = _t_offload_layer_us(b_eff)
            # In interleaved hybrids (Mamba + Attn + MoE = backbone), non-MoE layers hold the attention/Mamba
            # sub-blocks while MoE layers hold only shared + routed experts (never double-count attention!).
            if interleaved_moe:
                t_non_moe_total = non_moe_layers * (_t_attn_layer_us(b_eff, ctx_len) + t_tp)
                t_layer_attn = 0.0
            else:
                t_non_moe_total = non_moe_layers * (_t_attn_layer_us(b_eff, ctx_len) + _t_shared_layer_us(b_eff) + t_tp)
                t_layer_attn = _t_attn_layer_us(b_eff, ctx_len)

            t_local_tp = tp2_local_moe * (t_layer_attn + _t_shared_layer_us(b_eff) + _t_moe_gpu_layer_us(b_eff, tp) + t_tp + t_off)
            # Asymmetric TP=2 rank-1-only layers execute locally on 1 GPU (eff_tp=1, no TP allreduce)
            t_local_r1 = rank1_local_moe * (t_layer_attn + _t_shared_layer_us(b_eff) + _t_moe_gpu_layer_us(b_eff, 1) + t_off)
            t_local_total = t_local_tp + t_local_r1

            if concurrency <= 1 or not supports_pingpong:
                t_rem_1 = (
                    t_layer_attn
                    + max(_t_shared_layer_us(b_eff), _t_wire_layer_us(b_eff) + _t_moe_mac_layer_us(b_eff))
                    + t_tp
                    + t_off
                )
            else:
                b_mb = max(1.0, b_eff / 2.0)
                gpu_side = (0.0 if interleaved_moe else _t_attn_layer_us(b_mb, ctx_len)) + _t_shared_layer_us(b_mb) + _t_tp_layer_us(b_mb, tp)
                mac_side = _t_wire_layer_us(b_mb) + _t_moe_mac_layer_us(b_mb)
                t_rem_1 = 2.0 * max(gpu_side, mac_side) + t_off

            # Non-ping-pong engines dispatch per-stream recurrent/attention kernels serially across C > 1 streams
            t_serial_stream = (
                backbone_layers * float(concurrency - 1) * P["gpu_layer_dispatch_us"]
                if (concurrency > 1 and not supports_pingpong)
                else 0.0
            )

            t_draft = 0.0
            if verify_width > 1.0:
                t_draft = (d_eff_gb / (P["eta_bw_gpu"] * bw_gpu * tp)) * 1e6 + P["drafter_step_overhead_us"]
            return t_non_moe_total + t_local_total + remote_layers * t_rem_1 + t_serial_stream + lm_head_us + t_draft

        # Base C=1 (undrafted, d=1, alpha=1.0)
        t_step_c1_base = _step_time_us(1, 1.0, decode_ctx_len)
        c1_base_tok_s = 1e6 / max(t_step_c1_base, 1.0)

        # Speculative C=1 (strictly from models/catalog.json drafter parameters — zero hardcoded family triples!)
        has_active_spec = bool(candidate.get("drafter_enabled")) and bool(drafter_info.get("active_speculative"))
        batch_spec_enabled = has_active_spec and bool(drafter_info.get("batch_speculative", False))
        c1_spec_tok_s: float | None = None
        accept_prior = 1.0
        accept_band_pct = 0.0
        vw_c1 = float(drafter_info.get("verify_width") or 1.0)
        if has_active_spec and vw_c1 > 1.0:
            accept_prior = float(drafter_info.get("expected_accept") or 1.0)
            accept_band_pct = float(drafter_info.get("accept_band_pct") or 12.0)
            t_step_c1_spec = _step_time_us(1, vw_c1, decode_ctx_len)
            c1_spec_tok_s = (accept_prior * 1e6) / max(t_step_c1_spec, 1.0)

        active_c1 = c1_spec_tok_s if c1_spec_tok_s is not None else c1_base_tok_s

        # Geometric per-token acceptance probability p from catalog (vw_c1, accept_prior):
        # E[accept(vw)] = (1 - p^vw) / (1 - p) (Leviathan et al. 2023).
        spec_geom_p = 0.0
        if has_active_spec and vw_c1 > 1.0 and accept_prior > 1.0:
            if accept_prior >= vw_c1:
                spec_geom_p = 1.0
            else:
                lo_p, hi_p = 0.0, 1.0
                for _ in range(36):
                    mid_p = 0.5 * (lo_p + hi_p)
                    val_p = (1.0 - (mid_p ** vw_c1)) / max(1e-12, 1.0 - mid_p)
                    if val_p < accept_prior:
                        lo_p = mid_p
                    else:
                        hi_p = mid_p
                spec_geom_p = 0.5 * (lo_p + hi_p)

        # Batch decode throughput across C in {2, 4, 8, 16} — ONE generic physics formula for all families!
        decode_batch_tok_s: dict[str, float] = {}
        max_slots = max(1, int(candidate.get("slots") or 8))
        for c_val in (2, 4, 8, 16):
            if c_val > max_slots and c_val not in (2, 4, 8):
                continue
            c_eff = min(c_val, max_slots)
            t_base_c = _step_time_us(c_eff, 1.0, decode_ctx_len)
            tok_c = (float(c_eff) * 1e6) / max(t_base_c, 1.0)
            if batch_spec_enabled and vw_c1 > 1.0 and spec_geom_p > 0.0:
                # Sublinear draft-row taper across C concurrent sequences (grouped MoE decode retains
                # wider adaptive verify windows than strict 1/C), with Leviathan geometric acceptance.
                vw_c = 1.0 + (vw_c1 - 1.0) / (float(c_eff) ** float(P.get("batch_spec_vw_exp", 0.85)))
                acc_c = (
                    vw_c
                    if spec_geom_p >= 1.0
                    else (1.0 - (spec_geom_p ** vw_c)) / max(1e-12, 1.0 - spec_geom_p)
                )
                t_spec_c = _step_time_us(c_eff, vw_c, decode_ctx_len)
                tok_spec_c = (float(c_eff) * acc_c * 1e6) / max(t_spec_c, 1.0)
                if tok_spec_c > tok_c:
                    tok_c = tok_spec_c
            decode_batch_tok_s[str(c_val)] = round(tok_c, 3)

        # Prefill throughput model at exact prompt_tokens using exact 1.0x lossless wire bytes
        attn_win = graph.get("attn_window_tokens")

        def _predict_prefill_for_len(prompt_tokens: int) -> dict[str, float]:
            l_p = max(128.0, float(prompt_tokens))
            eff_attn_span = min(l_p, float(attn_win)) if isinstance(attn_win, (int, float)) and attn_win > 0 else l_p
            mo_mult = 4.0 if no_gate else 6.0
            # MLA multi-head latent projection has ~2x standard GQA per-token projection FLOPs
            attn_proj_mult = (
                P["pf_mla_proj_flops_mult"]
                if str(graph.get("attn_kind") or "") == "mla"
                else P["pf_attn_proj_flops_mult"]
            )
            flops_attn_tok = attn_proj_mult * hidden * hidden
            flops_moe_tok = float(topk) * mo_mult * hidden_moe * inter
            flops_quad_tok = 4.0 * attn_frac * hidden * eff_attn_span

            def _compute_pf_total_s(*, theoretical_bound: bool) -> float:
                eff_bw_gpu = 1.0 if theoretical_bound else P["eta_bw_gpu"]
                eff_bw_mac = 1.0 if theoretical_bound else P["eta_bw_mac"]
                if theoretical_bound:
                    gpu_attn_tflops = max(1.0, tflops_gpu_bf16_peak * tp)
                    gpu_moe_eff_mult = 1.0
                    gpu_moe_base_tf = tflops_gpu_peak
                    mac_nax_tflops = max(1.0, tflops_mac_peak * ep)
                else:
                    gpu_attn_tflops = max(1.0, tflops_gpu_bf16 * tp * P["gpu_pf_attn_eff"])
                    gpu_moe_eff_mult = min(1.0, P["gpu_pf_moe_eff"] * gpu_occ_scale)
                    gpu_moe_base_tf = tflops_gpu
                    nax_mult = P["mac_nax_fp4_speedup"] if qfam == "mxfp4" else 1.0
                    mac_eff = min(1.0, P["mac_pf_eff"] * mac_occ_scale)
                    mac_nax_tflops = max(1.0, tflops_mac * nax_mult * ep * mac_eff)

                def _layer_pf_time_s(n_toks: float, is_remote: bool, eff_tp: int = tp) -> float:
                    n_ch = max(1.0, math.ceil(n_toks / pf_chunk))
                    ch_toks = min(pf_chunk, n_toks)
                    ch_eu = expected_unique_experts(ch_toks, num_experts, topk, locality=1.0)

                    if interleaved_moe:
                        t_gpu_attn = (n_ch * shared_w_gb) / (eff_bw_gpu * bw_gpu * eff_tp)
                    else:
                        t_gpu_attn_comp = ((flops_attn_tok + flops_quad_tok) * n_toks) / (gpu_attn_tflops * 1e12)
                        t_gpu_attn_bw = (n_ch * (attn_w_gb + shared_w_gb)) / (eff_bw_gpu * bw_gpu * tp)
                        t_gpu_attn = max(t_gpu_attn_comp, t_gpu_attn_bw) + (n_ch * P["gpu_layer_dispatch_us"] * 1e-6)

                    if not is_remote:
                        gpu_moe_tflops_eff = max(1.0, gpu_moe_base_tf * eff_tp * gpu_moe_eff_mult)
                        t_gpu_moe_comp = (flops_moe_tok * n_toks) / (gpu_moe_tflops_eff * 1e12)
                        t_gpu_moe_bw = (n_ch * ch_eu * bpe_gb) / (eff_bw_gpu * bw_gpu * eff_tp)
                        return t_gpu_attn + max(t_gpu_moe_comp, t_gpu_moe_bw) + (n_ch * P["gpu_moe_dispatch_us"] * 1e-6)

                    # Remote layer: exact 1.0x lossless wire payload -> Mac prefill -> RPC receive
                    if link_topo == "dual_10gbe_striped":
                        eff_pf_bw = bw_link_gbps * (2.0 if theoretical_bound else P["dual_link_pf_bw_eff"])
                        tx_bytes_l = 2.0 * n_toks * (2.0 * hidden_moe + 8.0 * topk)
                        rx_bytes_l = 2.0 * n_toks * (4.0 * hidden_moe)
                    else:
                        pf_bw_eff = 1.0 if theoretical_bound else (P["low_bw_link_pf_bw_eff"] if bw_link_gbps <= 0.4 else P["single_link_pf_bw_eff"])
                        eff_pf_bw = bw_link_gbps * pf_bw_eff
                        tx_bytes_l = n_toks * (2.0 * hidden_moe + 8.0 * topk)
                        rx_bytes_l = n_toks * (2.0 * hidden_moe)
                    wire_bytes_l = tx_bytes_l + rx_bytes_l
                    t_wire_l = (wire_bytes_l / (eff_pf_bw * 1e9)) + (
                        n_ch * (rtt_p50_us + P["wire_host_sync_us"]) * 1e-6
                    )

                    t_mac_comp = (flops_moe_tok * n_toks) / (mac_nax_tflops * 1e12)
                    ch_eu_bot = ep_bottleneck_experts(ch_eu, ep)
                    t_mac_bw = (n_ch * ch_eu_bot * bpe_gb) / (eff_bw_mac * bw_mac)
                    t_mac_l = max(t_mac_comp, t_mac_bw) + (n_ch * mac_cb_us * 1e-6)

                    if supports_pingpong:
                        ov_rem = 0.0 if theoretical_bound else P["pf_overlap_rem_frac"]
                        return max(t_gpu_attn, max(t_wire_l, t_mac_l) + ov_rem * min(t_wire_l, t_mac_l))
                    return t_gpu_attn + t_wire_l + t_mac_l

                if isinstance(ced_boundary, int) and 0 < ced_boundary < moe_layers:
                    lower_local = min(local_moe_eff, ced_boundary)
                    lower_remote = max(0, ced_boundary - local_moe_eff)
                    tot_s = (
                        lower_local * _layer_pf_time_s(l_p, False, tp)
                        + lower_remote * _layer_pf_time_s(l_p, True, tp)
                    )
                    for l_idx in range(ced_boundary, moe_layers):
                        o_span = float(ced_kept_rows + (moe_layers - 1 - l_idx) * (ced_kept_rows - 1))
                        tot_s += _layer_pf_time_s(min(l_p, o_span), l_idx >= local_moe_eff, tp)
                else:
                    non_moe_tp = 1 if (tp == 2 and (rank1_local_moe > 0 or bool(graph.get("supports_asym_tp2", False)))) else tp
                    non_moe_attn_tflops = max(
                        1.0,
                        (tflops_gpu_bf16_peak if theoretical_bound else tflops_gpu_bf16)
                        * non_moe_tp
                        * (1.0 if theoretical_bound else P["gpu_pf_attn_eff"]),
                    )
                    t_non_moe_pf = non_moe_layers * max(
                        ((flops_attn_tok + flops_quad_tok) * l_p) / (non_moe_attn_tflops * 1e12),
                        (math.ceil(l_p / pf_chunk) * (attn_w_gb + shared_w_gb)) / (eff_bw_gpu * bw_gpu * non_moe_tp),
                    )
                    tot_s = (
                        t_non_moe_pf
                        + tp2_local_moe * _layer_pf_time_s(l_p, False, tp)
                        + rank1_local_moe * _layer_pf_time_s(l_p, False, 1)
                        + remote_layers * _layer_pf_time_s(l_p, True, tp)
                    )
                if not theoretical_bound:
                    tot_s += P["pf_startup_overhead_s"]
                return tot_s

            total_pf_s = _compute_pf_total_s(theoretical_bound=False)
            bound_pf_s = _compute_pf_total_s(theoretical_bound=True)
            cold_tok_s = l_p / max(total_pf_s, 1e-4)
            bound_tok_s = l_p / max(bound_pf_s, 1e-4)
            warm_ttft_s = max(
                P["warm_ttft_floor_s"],
                (t_step_c1_base * 1e-6) * P["warm_ttft_step_mult"] + P["warm_ttft_base_s"],
            )
            return {
                "cold_tok_s": round(cold_tok_s, 2),
                "cold_ttft_s": round(total_pf_s, 4),
                "warm_ttft_s": round(warm_ttft_s, 4),
                "bound_tok_s": round(bound_tok_s, 2),
                "bound_ttft_s": round(bound_pf_s, 4),
            }

        prefill_by_prompt: dict[int, dict[str, float]] = {}
        for pl in (8192, 32768):
            prefill_by_prompt[pl] = _predict_prefill_for_len(pl)
        for extra_pl in candidate.get("_prompt_lengths") or ():
            ipl = int(extra_pl)
            if ipl > 0 and ipl not in prefill_by_prompt:
                prefill_by_prompt[ipl] = _predict_prefill_for_len(ipl)

        # Generic per-node peak memory map
        node_memory_gib: dict[str, dict[str, Any]] = {}
        for idx, gnode in enumerate(gpus[:tp]):
            nid = str(gnode.get("id") or f"gpu{idx}")
            node_memory_gib[nid] = {
                "device_peak_gib": round(mem["gpu_peak_per_rank"][idx], 3),
                "host_rss_gib": round(mem["host_rss_gib"], 3) if idx == 0 else None,
            }
        for idx, mnode in enumerate(macs[:ep]):
            nid = str(mnode.get("id") or f"mac{idx}")
            node_memory_gib[nid] = {
                "device_peak_gib": round(mem["mac_peak_per_rank"], 3),
                "host_rss_gib": None,
            }

        # Headroom fraction for deterministic tie-breaking
        gpu_headrooms = [
            max(0.0, (cap - peak) / max(cap, 1.0))
            for peak, cap in zip(mem["gpu_peak_per_rank"], mem["gpu_vram_caps"])
        ]
        mac_headroom = (
            max(0.0, (mem["mac_usable_cap"] - mem["mac_peak_per_rank"]) / max(mem["mac_usable_cap"], 1.0))
            if (macs and remote_layers > 0 and mem["mac_usable_cap"] > 0)
            else 1.0
        )
        min_headroom = min(gpu_headrooms + [mac_headroom]) if gpu_headrooms else mac_headroom

        # Theoretical decode C=1 bound (efficiency = 1.0 on probed DRAM ceilings, measured per-host dispatch)
        eu_c1 = expected_unique_experts(1.0, num_experts, topk, locality=P["routing_locality_factor"])
        eu_c1_bot = ep_bottleneck_experts(eu_c1, ep)
        t_attn_b = (attn_w_gb / (bw_gpu * tp)) * 1e6 + P["gpu_layer_dispatch_us"]
        t_sh_b = (shared_w_gb / (bw_gpu * tp)) * 1e6 + P["gpu_shared_dispatch_us"]
        t_moe_gpu_b = ((eu_c1 * bpe_gb) / (bw_gpu * tp)) * 1e6 + P["gpu_moe_dispatch_us"]
        t_moe_mac_b = ((eu_c1_bot * bpe_gb) / bw_mac) * 1e6 + mac_cb_us
        t_wire_b = _t_wire_layer_us(1.0)
        t_lm_b = (0.5 * embed_lmhead_gb / (bw_gpu * tp)) * 1e6 + P["gpu_lm_head_dispatch_us"]
        t_step_bound_us = (
            non_moe_layers * (t_attn_b + (0.0 if interleaved_moe else t_sh_b))
            + local_moe_eff * ((0.0 if interleaved_moe else t_attn_b) + t_sh_b + t_moe_gpu_b)
            + remote_layers * ((0.0 if interleaved_moe else t_attn_b) + max(t_sh_b, t_wire_b + t_moe_mac_b))
            + t_lm_b
        )
        c1_bound_tok_s = 1e6 / max(t_step_bound_us, 1.0)

        return {
            "priors_version": PRIORS_VERSION,
            "calibration_source": cal_meta["calibration_source"],
            "prefill_pass_rows": max(1, int(round(pf_chunk))),
            "expert_occupancy": round(expert_occ, 3),
            "decode_c1_base_tok_s": round(c1_base_tok_s, 3),
            "decode_c1_speculative_tok_s": None if c1_spec_tok_s is None else round(c1_spec_tok_s, 3),
            "decode_c1_active_tok_s": round(active_c1, 3),
            "accept_prior": round(accept_prior, 4),
            "accept_band_pct": round(accept_band_pct, 2),
            "decode_batch_tok_s": decode_batch_tok_s,
            "c4_tok_s": decode_batch_tok_s.get("4", round(active_c1, 3)),
            "prefill_tok_s": prefill_by_prompt[8192]["cold_tok_s"],
            "prefill_by_prompt": prefill_by_prompt,
            "theoretical_bound": {
                "efficiency": 1.0,
                "decode_c1_base_tok_s": round(c1_bound_tok_s, 3),
                "prefill_8k_tok_s": prefill_by_prompt[8192]["bound_tok_s"],
                "prefill_32k_tok_s": prefill_by_prompt[32768]["bound_tok_s"],
                "prefill_pass_rows": max(1, int(round(pf_chunk))),
                "expert_occupancy": round(expert_occ, 3),
                "calibration_source": cal_meta["calibration_source"],
            },
            "max_context_tokens": max_ctx_cfg,
            "max_slots": max_slots,
            "kv_budget_mode": mem["kv_budget_mode"],
            "kv_pool_tokens": mem["kv_pool_tokens"],
            "mac_hop_mode": mac_hop_mode,
            "mac_cb_overhead_us": round(mac_cb_us, 2),
            "wire_bytes_per_token": wire_budget_c1["wire_bytes_per_token"],
            "wire_bytes_per_layer_per_token": wire_budget_c1["wire_bytes_per_layer_per_token"],
            "node_memory_gib": node_memory_gib,
            "min_headroom_frac": round(min_headroom, 4),
            "offload_mode": offload_resolved,
            "repack_required": 1 if (offload_resolved in ("nvme", "l14_nvme") and any(t["name"] == "engram" for t in (graph.get("extra_tables") or []))) else 0,
        }

    def tie_break_key(
        self,
        candidate: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> tuple[Any, ...]:
        repack = int(metrics.get("repack_required") or 0)
        tp = int(candidate.get("tp") or 1)
        ep = int(candidate.get("ep") or 1)
        ltopo = str(candidate.get("link_topology") or "single_10gbe")
        topo_complexity = (tp - 1) + (ep - 1) + (1 if ltopo == "dual_10gbe_striped" else 0)
        headroom_bucket_5pct = int(float(metrics.get("min_headroom_frac") or 0.0) * 20.0)
        slots = int(candidate.get("slots") or 1)
        k_val = int(candidate.get("K") or 0)
        canon = f"tp{tp}_ep{ep}_k{k_val}_k1{int(candidate.get('K1_asym') or k_val)}_{ltopo}_{metrics.get('offload_mode', 'auto')}"
        return (repack, topo_complexity, -headroom_bucket_5pct, -slots, k_val, canon)

    def to_assignments(
        self,
        candidate: Mapping[str, Any],
        cluster: Mapping[str, Any],
        graph: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        gpus, macs = _extract_node_roles(cluster)
        tp = max(1, int(candidate.get("tp") or len(gpus) or 1))
        ep = max(1, int(candidate.get("ep") or len(macs) or 1))
        k0 = int(candidate.get("K") or 0)
        k1 = int(candidate.get("K1_asym") if candidate.get("K1_asym") is not None else k0)
        sp = _split_moe_counts(graph, k0, k1)
        backbone_layers = sp["backbone_layers"]
        k_end = sp["remote_start"]
        out: list[dict[str, Any]] = []

        for r in range(tp):
            nid = str(gpus[r].get("id")) if r < len(gpus) else f"gpu{r}"
            rk = sp["k1"] if (r == 1 and sp["k1"] != sp["k0"]) else sp["k0"]
            span = f"0-{rk - 1}" if rk > 0 else "none"
            out.append({"node": nid, "layers": span, "shard": {"axis": "tp", "rank": r, "world": tp}})

        if k_end < backbone_layers and sp["remote_moe"] > 0:
            rem_span = f"{k_end}-{backbone_layers - 1}"
            for m in range(ep):
                nid = str(macs[m].get("id")) if m < len(macs) else f"mac{m}"
                out.append({"node": nid, "layers": rem_span, "shard": {"axis": "ep", "rank": m, "world": ep}})
        return out

    def to_adapter_config(
        self,
        candidate: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "local_layers": int(candidate.get("K") or 0),
            "rank1_local_layers": int(candidate.get("K1_asym") if candidate.get("K1_asym") is not None else (candidate.get("K") or 0)),
            "tp": int(candidate.get("tp") or 1),
            "ep": int(candidate.get("ep") or 1),
            "wire_format": str(candidate.get("wire_format") or "bf16"),
            "offload_mode": str(metrics.get("offload_mode") or candidate.get("offload_mode") or "auto"),
            "link_topology": str(candidate.get("link_topology") or "single_10gbe"),
            "slots": int(candidate.get("slots") or 8),
            "max_context": int(candidate.get("max_context") or 131072),
            "drafter_enabled": bool(candidate.get("drafter_enabled", False)),
        }

    def emit_cli(self, plan: Mapping[str, Any]) -> list[str]:
        ac = plan.get("adapter_config") or {}
        slug = str(ac.get("model_slug") or "<model>")
        return [
            f"./hybridafd worker --lock hybridafd.lock.json --weights ./models/{slug}-mac",
            f"./hybridafd serve --lock hybridafd.lock.json --weights ./models/{slug}-gpu",
        ]


# =============================================================================
# AfdFabricTransport (Authenticated AFD_OP_BENCH_PROBE / WORKER_INFO / TUNING_DIGEST)
# =============================================================================
def _recv_exact_sock(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("AFD worker closed socket during probe")
        buf.extend(chunk)
    return bytes(buf)


def _send_afd_frame(
    sock: socket.socket,
    op: int,
    seq_id: int,
    payload: bytes = b"",
    *,
    magic: int = AFD_MAGIC,
    flags: int = 0,
) -> None:
    hdr = struct.pack(AFD_HDR_FMT, magic, op, flags, seq_id, len(payload))
    sock.sendall(hdr + payload)


def _recv_afd_frame(sock: socket.socket, *, expected_magic: int = AFD_MAGIC) -> tuple[int, int, bytes]:
    raw_hdr = _recv_exact_sock(sock, AFD_HDR_SIZE)
    magic, op, _flags, seq_id, plen = struct.unpack(AFD_HDR_FMT, raw_hdr)
    if magic != expected_magic:
        raise ValueError(f"Bad AFD response header magic=0x{magic:08x} (expected 0x{expected_magic:08x})")
    payload = _recv_exact_sock(sock, plen) if plen > 0 else b""
    return op, seq_id, payload


_MACOS_LINK_SPEED_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?<![0-9])100gbase", re.IGNORECASE), 100.0),
    (re.compile(r"(?<![0-9])50gbase", re.IGNORECASE), 50.0),
    (re.compile(r"(?<![0-9])40gbase", re.IGNORECASE), 40.0),
    (re.compile(r"(?<![0-9])25gbase", re.IGNORECASE), 25.0),
    (re.compile(r"(?<![0-9])10gbase", re.IGNORECASE), 10.0),
    (re.compile(r"(?<![0-9])(?:5000base|5gbase)", re.IGNORECASE), 5.0),
    (re.compile(r"(?<![0-9])2500base", re.IGNORECASE), 2.5),
    (re.compile(r"(?<![0-9])1000base", re.IGNORECASE), 1.0),
)


def parse_macos_link_gbps(ifconfig_out: str) -> float:
    """Case-insensitively parse macOS `ifconfig` media speed (`100GBase` -> `100.0` down to `1000base` -> `1.0`)."""
    text = ifconfig_out or ""
    for rx, gbps in _MACOS_LINK_SPEED_PATTERNS:
        if rx.search(text):
            return gbps
    return 0.0


def detect_macos_mlx5_ifaces(ioreg_out: str) -> set[str]:
    """Extract BSD interface names (e.g. `en12`) backed by macOS `AppleEthernetMLX5` DriverKit."""
    found: set[str] = set()
    if not ioreg_out:
        return found
    in_mlx5 = False
    for line in ioreg_out.splitlines():
        if "AppleEthernetMLX5" in line or "mlx5" in line.lower():
            in_mlx5 = True
        m_bsd = re.search(r'"BSD Name"\s*=\s*"([^"]+)"', line)
        if m_bsd and in_mlx5:
            found.add(m_bsd.group(1).strip())
    return found


def detect_local_egress_nic(remote_ip: str) -> dict[str, Any]:
    """Read-only Linux/macOS egress NIC detection (`iface`, `media`, `mtu`, `is_wifi`, `link_gbps`)."""
    sys_name = platform.system().lower()
    iface = "unknown"
    mtu = 0
    is_wifi = False
    media = "wired"
    link_gbps = 0.0
    driver: str | None = None
    is_tb5_pcie = False
    if sys_name == "linux":
        try:
            proc = subprocess.run(
                ["ip", "route", "get", remote_ip],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            m = re.search(r"\bdev\s+(\S+)", proc.stdout or "")
            if m:
                iface = m.group(1)
                net_dir = Path("/sys/class/net") / iface
                if (net_dir / "wireless").exists():
                    is_wifi = True
                    media = "wifi"
                if (net_dir / "mtu").is_file():
                    mtu = int((net_dir / "mtu").read_text().strip())
                if (net_dir / "speed").is_file():
                    sp_txt = (net_dir / "speed").read_text().strip()
                    if sp_txt.isdigit() and int(sp_txt) > 0:
                        link_gbps = int(sp_txt) / 1000.0
        except Exception:
            pass
    elif sys_name == "darwin":
        try:
            proc = subprocess.run(
                ["route", "-n", "get", remote_ip],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            m = re.search(r"interface:\s+(\S+)", proc.stdout or "")
            if m:
                iface = m.group(1)
                p2 = subprocess.run(["ifconfig", iface], capture_output=True, text=True, timeout=3.0, check=False)
                if_out = p2.stdout or ""
                m_mtu = re.search(r"mtu\s+(\d+)", if_out)
                if m_mtu:
                    mtu = int(m_mtu.group(1))
                link_gbps = parse_macos_link_gbps(if_out)
                try:
                    p3 = subprocess.run(
                        ["ioreg", "-r", "-c", "AppleEthernetMLX5", "-d", "4"],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                        check=False,
                    )
                    if iface in detect_macos_mlx5_ifaces(p3.stdout or ""):
                        driver = "AppleEthernetMLX5"
                        is_tb5_pcie = True
                except Exception:
                    pass
                if not is_tb5_pcie and link_gbps >= 25.0 and mtu == 2034:
                    driver = "AppleEthernetMLX5"
                    is_tb5_pcie = True
        except Exception:
            pass
    out: dict[str, Any] = {
        "iface": iface,
        "media": media,
        "mtu": mtu,
        "is_wifi": is_wifi,
        "link_gbps": link_gbps,
    }
    if driver is not None:
        out["driver"] = driver
    if is_tb5_pcie:
        out["is_tb5_pcie"] = True
    return out


class AfdFabricTransport:
    """Authenticated `FabricTransport` speaking AFD wire protocol v1 (`BENCH_PROBE`, `WORKER_INFO`, `TUNING_DIGEST`)."""

    def __init__(self, *, token: str = "", timeout_s: float = 15.0) -> None:
        self._token = token
        self._timeout_s = float(timeout_s)

    def _connect_and_hello(self, host: str, port: int, timeout_s: float) -> tuple[socket.socket, dict[str, Any]]:
        sock = socket.create_connection((host, int(port)), timeout=timeout_s)
        sock.settimeout(timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tok_b = self._token.encode("utf-8")
        _send_afd_frame(sock, AFD_OP_HELLO, 1, tok_b)
        op, _, pay = _recv_afd_frame(sock)
        if op != AFD_OP_HELLO or len(pay) < AFD_HELLO_RESP_SIZE:
            sock.close()
            raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"AFD worker at {host}:{port} rejected HELLO (op={op}).")
        status, wire_ver = struct.unpack(AFD_HELLO_RESP_FMT, pay[:AFD_HELLO_RESP_SIZE])
        if status != 0 or wire_ver != AFD_PROTO_VERSION:
            sock.close()
            raise HybridAFDError(
                "ERR_WORKER_UNREACHABLE",
                f"AFD worker at {host}:{port} rejected HELLO (status={status}, wire_ver={wire_ver}).",
            )
        # Query MODEL_INFO for cap_flags
        _send_afd_frame(sock, AFD_OP_MODEL_INFO, 2, b"")
        op_m, _, pay_m = _recv_afd_frame(sock)
        cap_flags = 0
        if op_m == AFD_OP_MODEL_INFO and len(pay_m) >= AFD_MODEL_INFO_SIZE:
            vals = struct.unpack(AFD_MODEL_INFO_FMT, pay_m[:AFD_MODEL_INFO_SIZE])
            cap_flags = int(vals[6])
        return sock, {"cap_flags": cap_flags, "probe_only": bool(cap_flags & AFD_CAP_PROBE_ONLY)}

    def fetch_worker_info_and_digest(
        self,
        host: str,
        port: int,
        *,
        quant: str = "",
        shape: str = "",
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        to = float(timeout_s or self._timeout_s)
        sock, meta = self._connect_and_hello(host, port, to)
        try:
            _send_afd_frame(sock, AFD_OP_WORKER_INFO, 3, b"")
            op_w, _, pay_w = _recv_afd_frame(sock)
            worker_info = json.loads(pay_w.decode("utf-8")) if (op_w == AFD_OP_WORKER_INFO and pay_w) else {}

            digest: dict[str, Any] = {"tuned": False}
            if quant and shape and (meta["cap_flags"] & AFD_CAP_TUNING_DIGEST):
                sel = json.dumps({"quant": quant, "shape": shape}, separators=(",", ":")).encode("utf-8")
                _send_afd_frame(sock, AFD_OP_TUNING_DIGEST, 4, sel)
                op_d, _, pay_d = _recv_afd_frame(sock)
                if op_d == AFD_OP_TUNING_DIGEST and pay_d:
                    digest = json.loads(pay_d.decode("utf-8"))
            return {"meta": meta, "worker_info": worker_info, "tuning_digest": digest}
        finally:
            sock.close()

    def probe_link(
        self,
        host: str,
        port: int,
        *,
        rtt_iters: int = 30,
        bulk_rounds: int = 8,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        sock, meta = self._connect_and_hello(host, port, timeout_s)
        req_id = 10
        try:
            if not (meta["cap_flags"] & AFD_CAP_BENCH_PROBE):
                raise HybridAFDError(
                    "ERR_WORKER_UNREACHABLE",
                    f"Worker at {host}:{port} does not advertise AFD_CAP_BENCH_PROBE (ensure auth token is enabled).",
                )
            # 1. Small-frame RTT sweep (4 KiB, 10 KiB, 64 KiB)
            rtt_by_size: dict[str, dict[str, float]] = {}
            for sz in (4096, 10240, 65536):
                payload = b"\x5a" * sz
                samples: list[float] = []
                for it in range(5 + rtt_iters):
                    req_id += 1
                    meta_b = struct.pack("<IIII", 3, sz, sz, 0)
                    t0 = time.perf_counter()
                    _send_afd_frame(sock, AFD_OP_BENCH_PROBE, req_id, meta_b + payload)
                    op, _, resp = _recv_afd_frame(sock)
                    dt_us = (time.perf_counter() - t0) * 1e6
                    if op != AFD_OP_BENCH_PROBE or len(resp) < 16:
                        raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Invalid BENCH_PROBE reply op={op}")
                    status, rx_b, _ = struct.unpack("<IIQ", resp[:16])
                    if status != 0:
                        raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Worker returned BENCH_PROBE status={status}")
                    if it >= 5:
                        samples.append(dt_us)
                samples.sort()
                n = len(samples)
                p50 = samples[n // 2]
                p95 = samples[min(n - 1, int(0.95 * (n - 1)))]
                q25 = samples[int(0.25 * (n - 1))]
                q75 = samples[int(0.75 * (n - 1))]
                rtt_by_size[str(sz)] = {
                    "min_us": round(samples[0], 2),
                    "p50_us": round(p50, 2),
                    "p95_us": round(p95, 2),
                    "jitter_iqr_us": round(max(0.0, q75 - q25), 2),
                }

            # 2. Pipelined bulk bandwidth (4 x 4 MiB = 16 MiB bursts, staying <= 4 MiB per frame)
            frame_sz = 4 * 1024 * 1024
            frame_pay = b"\x5a" * frame_sz

            def _bulk(kind: int) -> float:
                nonlocal req_id
                tx_b = frame_sz if kind in (1, 3) else 0
                rx_b = frame_sz if kind in (2, 3) else 0
                vals: list[float] = []
                for r in range(bulk_rounds + 1):
                    t0 = time.perf_counter()
                    for _ in range(4):
                        req_id += 1
                        meta_b = struct.pack("<IIII", kind, tx_b, rx_b, 0)
                        _send_afd_frame(sock, AFD_OP_BENCH_PROBE, req_id, meta_b + (frame_pay if tx_b else b""))
                        op, _, resp = _recv_afd_frame(sock)
                        if op != AFD_OP_BENCH_PROBE or len(resp) < 16:
                            raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Bad bulk BENCH_PROBE reply op={op}")
                        status, _, _ = struct.unpack("<IIQ", resp[:16])
                        if status != 0:
                            raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Worker returned bulk BENCH_PROBE status={status}")
                    dt = time.perf_counter() - t0
                    if r > 0 and dt > 0:
                        vals.append((4.0 * (tx_b + rx_b) / dt) / 1e9)
                vals.sort()
                return round(vals[len(vals) // 2], 4) if vals else 0.0

            bw_up = _bulk(1)
            bw_down = _bulk(2)
            bw_bidir = _bulk(3)
        finally:
            sock.close()

        r4 = rtt_by_size["4096"]
        return {
            "ok": True,
            "probe_backend": "afd_wire_probe",
            "rtt_min_us": r4["min_us"],
            "rtt_p50_us": r4["p50_us"],
            "rtt_p95_us": r4["p95_us"],
            "jitter_iqr_us": r4["jitter_iqr_us"],
            "rtt_by_size": rtt_by_size,
            "bw_uplink_GB_s": bw_up,
            "bw_downlink_GB_s": bw_down,
            "bw_bidir_GB_s": bw_bidir,
            "nic": detect_local_egress_nic(host),
        }


# =============================================================================
# Layer 4 KernelRunner Adapters (Metal & CUDA)
# =============================================================================
class AfdMetalKernelRunner:
    """Layer 4 `KernelRunner` wrapper delegating to `metal/tune_metal.mm`."""

    def __init__(self, *, quant: str = "mxfp4", driver_bin: Path | None = None) -> None:
        self.quant = quant
        self.driver_bin = driver_bin or (REPO_ROOT / ".build" / "bin" / "hybridafd-tune-metal")

    def run_candidate(
        self,
        op: str,
        shape_key: str,
        batch: int,
        cfg: Mapping[str, Any],
        *,
        rounds: int = 15,
    ) -> dict[str, Any]:
        from tools.tune_runner import ensure_driver_built, resolve_quant_spec

        drv = self.driver_bin if self.driver_bin.is_file() else ensure_driver_built()
        qspec = resolve_quant_spec(self.quant)
        cmd = [
            str(drv),
            "--quant",
            qspec["name"],
            "--mode",
            "verify-zero-overhead",
            "--baseline",
            str(qspec["baseline"]),
            "--tier1",
            str(qspec["tier1"]),
            "--shape",
            shape_key,
            "--batches",
            str(int(batch)),
            "--iters",
            str(int(rounds)),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"round_us": [], "parity_ok": False, "error": proc.stderr.strip()}
        rep = json.loads(proc.stdout)
        for row in rep.get("results") or []:
            if row.get("op") == op and int(row.get("batch", 0)) == int(batch):
                us = float(row.get("tier1_us") or 0.0)
                return {"round_us": [us] * int(rounds), "parity_ok": bool(row.get("parity_ok"))}
        return {"round_us": [], "parity_ok": False}


class AfdCudaKernelRunner:
    """Layer 4 `KernelRunner` wrapper delegating to `cuda/tune_kernels.cu`."""

    def __init__(self, *, arch: str = "auto", driver_bin: Path | None = None) -> None:
        self.arch = arch
        self.driver_bin = driver_bin or (REPO_ROOT / ".build" / "bin" / "hybridafd-tune-cuda")

    def run_candidate(
        self,
        op: str,
        shape_key: str,
        batch: int,
        cfg: Mapping[str, Any],
        *,
        rounds: int = 15,
    ) -> dict[str, Any]:
        from tools.cuda_tune_runner import run_cuda_tune

        res = run_cuda_tune(arch=self.arch, interleaved_rounds=rounds, driver_bin=self.driver_bin)
        return {"round_us": [], "parity_ok": bool(res.get("ok")), "summary": res}


# =============================================================================
# Offline 3-Tier Cluster Builder (Lock -> SKU -> Arch/RAM Conservative Fallback)
# =============================================================================
_CONSERVATIVE_GPU_FALLBACK: dict[str, tuple[float, float]] = {
    "sm_120": (1580.0, 430.0),
    "sm_121": (240.0, 106.0),
    "sm_90a": (1850.0, 560.0),
    "sm_90": (1850.0, 560.0),
    "sm_89": (700.0, 110.0),
    "sm_86": (710.0, 75.0),
    "sm_80": (1400.0, 290.0),
}


_GPU_AUTO_SKU_RULES: tuple[tuple[tuple[str, ...], float, float, str], ...] = (
    (("sm_121", "sm_121a"), 100.0, 1e9, "nvidia_dgx_spark_gb10"),
    (("sm_120", "sm_120a"), 28.0, 36.0, "nvidia_rtx_5090"),
    (("sm_120", "sm_120a"), 88.0, 104.0, "nvidia_rtx_pro_6000_maxq"),
    (("sm_90", "sm_90a"), 128.0, 1e9, "nvidia_h200_sxm"),
    (("sm_90", "sm_90a"), 72.0, 88.0, "nvidia_h100_pcie"),
    (("sm_89",), 20.0, 28.0, "nvidia_rtx_4090"),
    (("sm_86",), 20.0, 28.0, "nvidia_rtx_3090"),
    (("sm_80",), 36.0, 44.0, "nvidia_a100_sxm4"),
    (("",), 28.0, 36.0, "nvidia_rtx_5090"),
    (("",), 88.0, 104.0, "nvidia_rtx_pro_6000_maxq"),
    (("",), 118.0, 132.0, "nvidia_dgx_spark_gb10"),
    (("",), 136.0, 1e9, "nvidia_h200_sxm"),
)


def _infer_gpu_sku_from_vram_and_arch(vram_gib: float, gpu_arch: str | None) -> str | None:
    """Auto-resolve unambiguous `(vram_gib, gpu_arch)` to a bundled NVIDIA Silicon Receipt SKU."""
    v = float(vram_gib)
    arch = str(gpu_arch or "").strip().lower()
    for arches, lo, hi, sku in _GPU_AUTO_SKU_RULES:
        if arch in arches and lo <= v <= hi:
            return sku
    return None


def _infer_mac_sku_from_ram(mac_ram_gib: float) -> tuple[str, float, float]:
    """Conservative Apple Silicon bandwidth/TFLOPS envelope from RAM capacity when --mac-sku omitted."""
    if mac_ram_gib >= 192.0:
        return "apple_m5_ultra_80c", 960.0, 28.0
    if mac_ram_gib >= 90.0:
        # 96-128 GB tier spans M5 Ultra (96G) and M5 Max (128G)
        return "apple_m5_max_40c", 720.0, 20.0
    if mac_ram_gib >= 44.0:
        return "apple_m4_pro_20c", 320.0, 9.0
    return "apple_m4_pro_20c", 250.0, 7.0


def build_offline_cluster_and_fabric(
    *,
    vram_gib: float,
    mac_ram_gib: float,
    gpu_count: int = 1,
    mac_count: int = 1,
    host_ram_gib: float = 64.0,
    gpu_sku: str | None = None,
    mac_sku: str | None = None,
    gpu_arch: str | None = None,
    link_class: str | None = None,
    link_gbps: float = 10.0,
    link_topology: str | None = None,
    lock_doc: Mapping[str, Any] | None = None,
    model_shape_slug: str | None = None,
    model_quant_family: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Resolve 3-tier offline cluster + fabric + calibration tier (`lock_digest`, `sku_only`, `arch_fallback`)."""
    if lock_doc is not None:
        nodes = [dict(n) for n in (lock_doc.get("nodes") or [])]
        links = [dict(lk) for lk in (lock_doc.get("links") or [])]
        has_matching_digest = False
        for n in nodes:
            td = n.get("tuning_digest")
            if isinstance(td, Mapping) and td.get("entries"):
                d_shape = str(td.get("shape") or "")
                d_quant = str(td.get("quant") or "").lower()
                shape_ok = (not model_shape_slug) or (not d_shape) or (d_shape == model_shape_slug)
                quant_ok = (not model_quant_family) or (not d_quant) or d_quant.startswith(model_quant_family.lower()[:4])
                if shape_ok and quant_ok:
                    has_matching_digest = True
        tier = "lock_digest" if has_matching_digest else "sku_only"
        return {"nodes": nodes}, links, tier

    # Resolve GPU & Mac SKU receipts (fail closed with ERR_INVALID_ARGS on unknown explicit SKU;
    # auto-resolve unambiguous (vram_gib, gpu_arch) and Mac RAM tiers to bundled Silicon Receipts).
    gpu_rec = load_hardware_receipt(gpu_sku) if gpu_sku else None
    if gpu_sku and gpu_rec is None:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unknown --gpu-sku {gpu_sku!r} (no matching FabricTune hardware receipt).",
            fix="Inspect bundled SKU IDs under packages/fabrictune/src/fabrictune/data/hw/ (e.g. nvidia_rtx_5090, nvidia_rtx_4090, nvidia_rtx_3090, nvidia_rtx_pro_6000_maxq, nvidia_dgx_spark_gb10).",
        )
    if gpu_rec is None and not gpu_sku:
        inferred_gpu = _infer_gpu_sku_from_vram_and_arch(vram_gib, gpu_arch)
        if inferred_gpu:
            gpu_rec = load_hardware_receipt(inferred_gpu)

    mac_rec = load_hardware_receipt(mac_sku) if mac_sku else None
    if mac_sku and mac_rec is None:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unknown --mac-sku {mac_sku!r} (no matching FabricTune hardware receipt).",
            fix="Inspect bundled SKU IDs under packages/fabrictune/src/fabrictune/data/hw/ (e.g. apple_m5_ultra_80c, apple_m5_max_40c, apple_m4_pro_20c).",
        )

    tier = "sku_only" if (gpu_rec is not None and mac_rec is not None) else "arch_fallback"

    if gpu_rec is not None:
        g_ceil = dict(gpu_rec["ceilings"])
        g_sku_id = str(gpu_rec["sku_id"])
    else:
        arch_key = str(gpu_arch or ("sm_121" if vram_gib >= 120.0 else "sm_120")).lower()
        fb_bw, fb_tf = _CONSERVATIVE_GPU_FALLBACK.get(arch_key, (1580.0, 430.0))
        g_ceil = {
            "dram_floor_GB_s": fb_bw,
            "fp16_tflops": fb_tf,
            "bf16_tflops": fb_tf,
            "fp8_tflops": fb_tf * 2.0 if arch_key in ("sm_120", "sm_121", "sm_89", "sm_90", "sm_90a") else None,
            "fp4_tflops": fb_tf * 4.0 if arch_key in ("sm_120", "sm_121") else None,
        }
        g_sku_id = gpu_sku or ""

    if mac_rec is not None:
        m_ceil = dict(mac_rec["ceilings"])
        m_sku_id = str(mac_rec["sku_id"])
    else:
        _, fb_mbw, fb_mtf = _infer_mac_sku_from_ram(mac_ram_gib)
        m_ceil = {"dram_floor_GB_s": fb_mbw, "fp16_tflops": fb_mtf, "bf16_tflops": fb_mtf * 0.90}
        m_sku_id = mac_sku or ""

    nodes: list[dict[str, Any]] = []
    for i in range(max(1, int(gpu_count))):
        nodes.append(
            {
                "id": f"gpu{i}",
                "role": "coordinator",
                "sku_id": g_sku_id or None,
                "ceilings": g_ceil,
                "host": {
                    "vram_or_ram_gib": float(vram_gib),
                    "host_ram_usable_gib": float(host_ram_gib),
                },
            }
        )
    for i in range(max(1, int(mac_count))):
        nodes.append(
            {
                "id": f"mac{i}",
                "role": "worker",
                "sku_id": m_sku_id or None,
                "ceilings": m_ceil,
                "host": {"vram_or_ram_gib": float(mac_ram_gib)},
            }
        )

    # Resolve physical link baseline (fail closed with ERR_INVALID_ARGS on unknown explicit link_class!)
    lb = load_link_baselines()
    classes = lb.get("classes") or {}
    if link_class:
        if link_class not in classes:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Unknown --link-class {link_class!r} (expected one of: {', '.join(sorted(classes))}).",
                fix=f"Pass one of: {', '.join(sorted(classes))}.",
            )
        lcls = link_class
    elif link_topology == "single_80g_tb5":
        lcls = "80g_tb5"
    elif link_topology in ("direct_tb_ip", "single_40g_usb4"):
        lcls = "40g_usb4"
    elif link_gbps >= 90.0:
        is_apple_worker = (mac_count > 0) and (
            m_sku_id.startswith("apple_") or (not m_sku_id and mac_ram_gib > 0.0)
        )
        lcls = "tb5_pcie_100gbe" if (is_apple_worker and "tb5_pcie_100gbe" in classes) else "100gbe"
    elif link_gbps >= 60.0:
        lcls = "80g_tb5"
    elif link_gbps >= 30.0:
        lcls = "40g_usb4"
    elif link_gbps >= 20.0:
        lcls = "25gbe"
    elif link_gbps >= 8.0:
        lcls = "10gbe"
    elif link_gbps >= 2.0:
        lcls = "2.5gbe"
    else:
        lcls = "1gbe"
    spec = classes.get(lcls) or {"expected_rtt_p50_us": 210.0, "expected_bw_bidir_GB_s": 1.1}
    links = [
        {
            "src": "gpu0",
            "dst": "mac0",
            "link_class": lcls,
            "rtt_p50_us": float(spec["expected_rtt_p50_us"]),
            "bw_bidir_GB_s": float(spec["expected_bw_bidir_GB_s"]),
            "mtu": 1500,
        }
    ]
    return {"nodes": nodes}, links, tier


# =============================================================================
# Unified Legacy Planner Compatibility Exports (migrated from cli/planner.py)
# =============================================================================
VRAM_MARGIN_PER_GPU_GIB = 1.25
ALLOWED_ENGRAM_OFFLOADS = ("auto", "rtx_ram", "mac_ram", "nvme", "l14_nvme")
MAC_512GB_THRESHOLD_GIB = 512.0
ENGRAM_MAC_SPARE_MIN_GIB = 200.0


class ProbeBackend:
    """Compatibility placeholder for offline lab planner tools (SSH probing removed in v0.1)."""


def inspect_local_weights(path: str, role: str = "mac-moe") -> dict[str, Any]:
    p = Path(path).expanduser()
    shards = sorted(p.glob("*.safetensors")) if p.is_dir() else []
    return {"path": str(p), "role": role, "ok": p.is_dir() and bool(shards), "shards": len(shards)}


def inspect_remote_weights(_backend: Any, _host: str, path: str, role: str = "rtx-coordinator") -> dict[str, Any]:
    return {"path": path, "role": role, "ok": False, "shards": 0}


def _layer_costs(model: Mapping[str, Any]) -> list[float]:
    """Return per-layer routed expert GiB vector driven strictly by catalog metadata."""
    return model_layer_costs(dict(model))


def _select_local_layers(model: Mapping[str, Any], k: int) -> list[int]:
    """Select which K layer indices stay on the CUDA coordinator according to placement_policy."""
    return select_local_layers(dict(model), k)


def _placement_spec(model: Mapping[str, Any], local_indices: Sequence[int]) -> str:
    policy = model["placement_policy"]
    k = len(local_indices)
    m_dict = dict(model)
    is_sparse_moe = len(model_moe_layer_indices(m_dict)) < model_backbone_layers(m_dict)
    if model_supports_layer_mask(m_dict) and not is_sparse_moe:
        mask_str = format_layer_mask_ranges(list(local_indices))
        return f"mask:{mask_str}" if mask_str else "mask:none"
    if policy == "3bit_first":
        mask = 0
        for idx in local_indices:
            mask |= 1 << idx
        return f"3bit_first:K={k}:mask=0x{mask:x}"
    if policy == "asym":
        tmpl = model.get("asym_spec_template") or "asym:{K}:304,208:512,0,0"
        return tmpl.format(K=k)
    return f"prefix:{k}"


def _kv_reserve_gib(model: Mapping[str, Any], optimize: str, total_vram_gib: float) -> float:
    kv_per_131k = float(model.get("kv_gib_per_131k_slot", 1.2))
    if optimize == "capacity":
        return round(min(total_vram_gib * 0.25, max(2.0, kv_per_131k * 4.0)), 2)
    if optimize == "latency":
        return round(min(total_vram_gib * 0.08, max(0.8, kv_per_131k * 0.75)), 2)
    return round(min(total_vram_gib * 0.14, max(1.2, kv_per_131k * 1.5)), 2)


def evaluate_model(
    catalog: Any,
    model: Mapping[str, Any],
    mac_probe: Mapping[str, Any],
    rtx_probe: Mapping[str, Any],
    *,
    optimize: str = "balanced",
    runtime: str = "binary",
    engram_offload: str = "auto",
    rtx_weights: str | None = None,
    mac_weights: str | None = None,
    from_hf: bool = False,
    rtx_weights_info: Mapping[str, Any] | None = None,
    mac_weights_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate one catalog model against probed Mac + Linux GPU hardware (unified constants)."""
    if engram_offload not in ALLOWED_ENGRAM_OFFLOADS:
        raise HybridAFDError(
            "ERR_NON_INTERACTIVE_MISSING_ARG",
            f"Unsupported --engram-offload value {engram_offload!r} (expected one of {ALLOWED_ENGRAM_OFFLOADS}).",
            fix="Use --engram-offload auto|rtx_ram|mac_ram|nvme|l14_nvme.",
        )

    arch = rtx_probe["cuda_arch"]
    total_vram = float(rtx_probe["total_vram_gib"])
    gpu_count = max(1, int(rtx_probe.get("gpu_count", 1)))
    host_ram = float(rtx_probe["host_ram_gib"])
    mac_ram = float(mac_probe["total_ram_gib"])
    mac_wired_cap = max(float(mac_probe.get("usable_wired_gib") or 0.0), usable_mac_wired_gib(mac_ram))
    link_gbps = min(
        float((mac_probe.get("nic") or {}).get("speed_gbps", 10.0)),
        float((rtx_probe.get("nic") or {}).get("speed_gbps", 10.0)),
    )

    mac_512_preset = model.get("mac_512gb") if isinstance(model.get("mac_512gb"), dict) else None
    mac_512gb_active = bool(mac_512_preset is not None and mac_ram >= MAC_512GB_THRESHOLD_GIB)
    if mac_512gb_active and mac_512_preset is not None:
        mac_wired_cap = max(mac_wired_cap, float(mac_512_preset.get("mac_wired_cap_gib", 440.0)))

    drafter = model.get("drafter")
    drafter_gib = float(drafter["gib"]) if isinstance(drafter, dict) else 0.0
    base_coord_gib = float(model["base_coord_gib"]) + drafter_gib
    engram_gib = float(model.get("engram_gib", 0.0))
    n_layers = int(model["layers"])
    min_k = int(
        mac_512_preset.get("min_local_layers", model.get("min_local_layers", 1))
        if mac_512gb_active and mac_512_preset is not None
        else model.get("min_local_layers", 1)
    )
    max_k = int(model.get("max_local_layers", n_layers - 1))
    default_k = int(model.get("default_local_layers", max(min_k, n_layers // 2)))
    effective_min_rtx_gib = float(
        mac_512_preset.get("min_rtx_gib", model["min_rtx_gib"])
        if mac_512gb_active and mac_512_preset is not None
        else model["min_rtx_gib"]
    )

    reasons: list[dict[str, Any]] = []
    if arch not in model["cuda_targets"]:
        reasons.append({
            "code": "ERR_UNSUPPORTED_MODEL",
            "message": f"Model '{model['slug']}' supports {model['cuda_targets']}, but detected GPU arch is '{arch}'.",
        })
    if total_vram < effective_min_rtx_gib:
        reasons.append({
            "code": "ERR_VRAM_CAP",
            "message": f"Need >= {effective_min_rtx_gib} GiB VRAM for {model['slug']} (detected {total_vram} GiB).",
        })
    if mac_ram < float(model["min_mac_gib"]):
        reasons.append({
            "code": "ERR_MAC_MEMORY_CAP",
            "message": f"Need >= {model['min_mac_gib']} GiB Mac unified memory for {model['slug']} (detected {mac_ram} GiB).",
        })

    costs = _layer_costs(model)
    total_routed_gib = sum(costs)
    vram_margin = round(VRAM_MARGIN_PER_GPU_GIB * gpu_count, 2)
    kv_reserve = _kv_reserve_gib(model, optimize, total_vram)
    vram_budget = max(0.0, total_vram - vram_margin - kv_reserve)

    feasible: list[dict[str, Any]] = []
    for k in range(min_k, max_k + 1):
        local_idx = _select_local_layers(model, k)
        local_gib = sum(costs[i] for i in local_idx)
        remote_gib = total_routed_gib - local_gib
        rtx_used = round(base_coord_gib + local_gib, 2)
        mac_used = round(remote_gib + MAC_SCRATCH_GIB, 2)
        if rtx_used <= vram_budget and mac_used <= mac_wired_cap:
            feasible.append({
                "k": k,
                "local_layers": local_idx,
                "remote_layers": n_layers - k,
                "rtx_vram_gib": rtx_used,
                "mac_wired_gib": mac_used,
                "vram_headroom_gib": round(total_vram - rtx_used, 2),
                "mac_headroom_gib": round(mac_wired_cap - mac_used, 2),
            })

    if not feasible and not reasons:
        relaxed_budget = max(0.0, total_vram - vram_margin)
        for k in range(min_k, max_k + 1):
            local_idx = _select_local_layers(model, k)
            local_gib = sum(costs[i] for i in local_idx)
            remote_gib = total_routed_gib - local_gib
            rtx_used = round(base_coord_gib + local_gib, 2)
            mac_used = round(remote_gib + MAC_SCRATCH_GIB, 2)
            if rtx_used <= relaxed_budget and mac_used <= mac_wired_cap:
                feasible.append({
                    "k": k,
                    "local_layers": local_idx,
                    "remote_layers": n_layers - k,
                    "rtx_vram_gib": rtx_used,
                    "mac_wired_gib": mac_used,
                    "vram_headroom_gib": round(total_vram - rtx_used, 2),
                    "mac_headroom_gib": round(mac_wired_cap - mac_used, 2),
                })

    if not feasible and not reasons:
        k_min_idx = _select_local_layers(model, min_k)
        min_rtx_needed = round(base_coord_gib + sum(costs[i] for i in k_min_idx) + vram_margin, 2)
        k_max_idx = _select_local_layers(model, max_k)
        min_mac_needed = round((total_routed_gib - sum(costs[i] for i in k_max_idx)) + MAC_SCRATCH_GIB, 2)
        if min_rtx_needed > total_vram:
            reasons.append({
                "code": "ERR_VRAM_CAP",
                "message": f"Minimum coordinator VRAM for {model['slug']} (K={min_k}) is {min_rtx_needed} GiB; detected {total_vram} GiB.",
            })
        elif min_mac_needed > mac_wired_cap:
            reasons.append({
                "code": "ERR_MAC_MEMORY_CAP",
                "message": f"Minimum Mac wired footprint for {model['slug']} (K={max_k}) is {min_mac_needed} GiB; usable wired cap is {mac_wired_cap} GiB.",
            })
        else:
            reasons.append({
                "code": "ERR_VRAM_CAP",
                "message": f"Combined VRAM ({total_vram} GiB) + Mac wired cap ({mac_wired_cap} GiB) cannot fit {model['slug']} ({model['total_gib']} GiB).",
            })

    compatible = len(reasons) == 0 and len(feasible) > 0
    if compatible:
        if optimize == "latency":
            chosen = feasible[-1]
        elif optimize == "capacity":
            chosen = feasible[0]
        else:
            chosen = min(feasible, key=lambda c: (abs(c["k"] - default_k), -c["vram_headroom_gib"]))
    else:
        fallback_k = max(min_k, min(max_k, default_k))
        local_idx = _select_local_layers(model, fallback_k)
        local_gib = sum(costs[i] for i in local_idx)
        chosen = {
            "k": fallback_k,
            "local_layers": local_idx,
            "remote_layers": n_layers - fallback_k,
            "rtx_vram_gib": round(base_coord_gib + local_gib, 2),
            "mac_wired_gib": round((total_routed_gib - local_gib) + MAC_SCRATCH_GIB, 2),
            "vram_headroom_gib": round(total_vram - (base_coord_gib + local_gib), 2),
            "mac_headroom_gib": round(mac_wired_cap - ((total_routed_gib - local_gib) + MAC_SCRATCH_GIB), 2),
        }

    resolved_engram_offload: str | None = None
    engram_mode: str | None = None
    mac_spare_after_moe_gib = round(max(0.0, mac_ram - chosen["mac_wired_gib"]), 2)
    if engram_gib > 0:
        supports_mac_engram = bool(model.get("supports_mac_engram", True))
        if engram_offload == "auto":
            if supports_mac_engram and mac_ram >= MAC_512GB_THRESHOLD_GIB and mac_spare_after_moe_gib >= ENGRAM_MAC_SPARE_MIN_GIB:
                resolved_engram_offload = "mac_ram"
            elif (not supports_mac_engram) and host_ram >= max(96.0, engram_gib + 32.0):
                resolved_engram_offload = "rtx_ram"
            else:
                resolved_engram_offload = "nvme"
        else:
            if engram_offload == "mac_ram" and not supports_mac_engram:
                resolved_engram_offload = "nvme"
            else:
                resolved_engram_offload = engram_offload
        engram_mode = {
            "rtx_ram": "ram_both",
            "mac_ram": "mac_ram",
            "nvme": "nvme_24t",
            "l14_nvme": "l14_nvme",
        }.get(resolved_engram_offload, "nvme_24t")

    rtx_engram_storage = engram_gib if resolved_engram_offload != "mac_ram" else 0.0
    mac_engram_storage = engram_gib if resolved_engram_offload == "mac_ram" else 0.0
    rtx_role_gib = round(chosen["rtx_vram_gib"] + rtx_engram_storage, 2)
    mac_role_gib = round(max(0.0, chosen["mac_wired_gib"] - MAC_SCRATCH_GIB) + mac_engram_storage, 2)
    profile_pack_gib = 0.01

    has_rtx_weights = bool(rtx_weights)
    has_mac_weights = bool(mac_weights)
    rtx_valid = bool(rtx_weights_info.get("valid")) if rtx_weights_info is not None else has_rtx_weights
    mac_valid = bool(mac_weights_info.get("valid")) if mac_weights_info is not None else has_mac_weights

    if has_rtx_weights and has_mac_weights:
        rtx_download_gib = 0.0 if rtx_valid else rtx_role_gib
        mac_download_gib = 0.0 if mac_valid else mac_role_gib
        lan_slice_gib = 0.0
        lan_slice_direction = None
        weights_strategy = "existing_both"
    elif has_rtx_weights and not has_mac_weights:
        rtx_download_gib = 0.0 if rtx_valid else rtx_role_gib
        if from_hf:
            mac_download_gib = mac_role_gib
            lan_slice_gib = 0.0
            lan_slice_direction = None
            weights_strategy = "existing_rtx_hf_mac"
        else:
            mac_download_gib = 0.0
            lan_slice_gib = mac_role_gib
            lan_slice_direction = "rtx_to_mac"
            weights_strategy = "existing_rtx_lan_slice_mac"
    elif has_mac_weights and not has_rtx_weights:
        mac_download_gib = 0.0 if mac_valid else mac_role_gib
        if from_hf:
            rtx_download_gib = rtx_role_gib
            lan_slice_gib = 0.0
            lan_slice_direction = None
            weights_strategy = "existing_mac_hf_rtx"
        else:
            rtx_download_gib = 0.0
            lan_slice_gib = rtx_role_gib
            lan_slice_direction = "mac_to_rtx"
            weights_strategy = "existing_mac_lan_slice_rtx"
    else:
        rtx_download_gib = rtx_role_gib
        mac_download_gib = mac_role_gib
        lan_slice_gib = 0.0
        lan_slice_direction = None
        weights_strategy = "role_sliced_hf_download"

    worker = catalog.get_metal_worker(model["metal_worker"])
    cuda_arch_for_img = arch if arch in catalog.cuda_targets else model["cuda_targets"][0]
    cuda_target = catalog.get_cuda_target(cuda_arch_for_img)
    profile_pack_repo = model.get("profile_pack_repo") or f"HybridAFD/{model['slug']}-profile"
    artifacts: dict[str, Any] = {
        "runtime": runtime,
        "metal_worker": {
            "name": worker["name"],
            "install_relpath": worker["install_relpath"],
            "build_target": worker.get("build_target", ""),
            "build_script": catalog.release.get("mac_build_script", "scripts/build_mac.sh"),
        },
        "cuda_coordinator": {
            "arch": cuda_target["arch"],
            "dockerfile": cuda_target.get("dockerfile", "docker/Dockerfile"),
            "compose_file": catalog.release.get("rtx_compose_file", "docker/docker-compose.yml"),
            "build_script": catalog.release.get("cuda_build_script", "scripts/build_cuda.sh"),
        },
        "profile_pack": {
            "repo": profile_pack_repo,
            "est_gib": profile_pack_gib,
        },
    }

    projected = (model.get("projected_tok_s") or {}).get(optimize)
    kv_per_131k = float(model.get("kv_gib_per_131k_slot", 1.2))
    effective_context = int(
        mac_512_preset.get("max_context_tokens", model.get("default_context", 131072))
        if mac_512gb_active and mac_512_preset is not None
        else model.get("default_context", 131072)
    )
    max_slots_cap = int(
        mac_512_preset.get("max_slots", 16)
        if mac_512gb_active and mac_512_preset is not None
        else 16
    )
    headroom_for_kv = max(0.0, float(chosen["vram_headroom_gib"]))
    kv_per_slot_ctx = kv_per_131k * (effective_context / 131072.0)
    if effective_context > 131072 and kv_per_slot_ctx > headroom_for_kv + 0.05:
        for cand_ctx in (524288, 262144, 131072, 65536, 32768):
            if cand_ctx < effective_context:
                effective_context = cand_ctx
                kv_per_slot_ctx = kv_per_131k * (effective_context / 131072.0)
                if kv_per_slot_ctx <= headroom_for_kv + 0.05:
                    break
    est_slots = max(1, min(max_slots_cap, int(math.floor(max(1.0, headroom_for_kv) / max(0.35, kv_per_slot_ctx)))))

    warnings: list[str] = []
    if mac_probe.get("wired_limit_mb", 0) != 0:
        warnings.append(
            f"macOS iogpu.wired_limit_mb={mac_probe['wired_limit_mb']} (must be 0; human must run `sudo sysctl iogpu.wired_limit_mb=0`)."
        )
    if mac_probe.get("swap_used_mb", 0.0) > 0.0:
        warnings.append(f"macOS swap is non-zero ({mac_probe['swap_used_mb']} MB); close heavy apps before launch.")
    if link_gbps < float(model.get("min_link_gbps", 2.5)):
        warnings.append(f"Detected link speed ({link_gbps} Gbps) is below recommended {model.get('min_link_gbps', 2.5)} Gbps.")
    if not rtx_probe.get("docker_ok", True) or not rtx_probe.get("nvidia_runtime_ok", True):
        warnings.append("Docker or NVIDIA Container Toolkit was not detected on the Linux GPU host.")
    if engram_gib > 0 and resolved_engram_offload == "rtx_ram" and host_ram < 220.0:
        warnings.append(
            f"Explicit --engram-offload rtx_ram requested on {host_ram} GiB host RAM; consider --engram-offload nvme or mac_ram."
        )
    if engram_gib > 0 and resolved_engram_offload == "mac_ram" and mac_spare_after_moe_gib < ENGRAM_MAC_SPARE_MIN_GIB:
        warnings.append(
            f"Explicit --engram-offload mac_ram has {mac_spare_after_moe_gib} GiB spare Mac RAM after routed MoE (< {ENGRAM_MAC_SPARE_MIN_GIB} GiB recommended)."
        )

    return {
        "slug": model["slug"],
        "name": model["name"],
        "upstream_repo": model["upstream_repo"],
        "profile_pack_repo": profile_pack_repo,
        "quant": model["quant"],
        "quant_family": model.get("quant_family", ""),
        "hardware_tiers": list(model.get("hardware_tiers") or []),
        "mac_512gb_active": mac_512gb_active,
        "mac_512gb": dict(mac_512_preset) if mac_512_preset is not None else None,
        "compatible": compatible,
        "reasons": reasons,
        "warnings": warnings,
        "placement": {
            "policy": model["placement_policy"],
            "spec": _placement_spec(model, chosen["local_layers"]),
            "local_layers": chosen["k"],
            "local_layer_mask": (
                format_layer_mask_ranges(chosen["local_layers"])
                if model_supports_layer_mask(dict(model))
                and len(model_moe_layer_indices(dict(model))) >= model_backbone_layers(dict(model))
                and chosen["local_layers"]
                else None
            ),
            "remote_layers": chosen["remote_layers"],
            "total_layers": n_layers,
            "local_layer_indices": chosen["local_layers"],
        },
        "memory": {
            "rtx_vram_gib": chosen["rtx_vram_gib"],
            "rtx_vram_total_gib": total_vram,
            "rtx_vram_headroom_gib": chosen["vram_headroom_gib"],
            "mac_wired_gib": chosen["mac_wired_gib"],
            "mac_wired_cap_gib": mac_wired_cap,
            "mac_headroom_gib": chosen["mac_headroom_gib"],
            "engram_gib": engram_gib,
            "engram_offload": resolved_engram_offload,
            "engram_mode": engram_mode,
        },
        "storage": {
            "strategy": weights_strategy,
            "shard_layout": model["shard_layout"],
            "rtx_download_gib": round(rtx_download_gib, 2),
            "mac_download_gib": round(mac_download_gib, 2),
            "lan_slice_gib": round(lan_slice_gib, 2),
            "lan_slice_direction": lan_slice_direction,
            "profile_pack_gib": profile_pack_gib,
            "total_internet_download_gib": round(rtx_download_gib + mac_download_gib + profile_pack_gib, 2),
            "rtx_weights_path": rtx_weights,
            "mac_weights_path": mac_weights,
        },
        "engine": {
            "optimize": optimize,
            "precision": "exact",
            "context": effective_context,
            "est_max_slots": est_slots,
            "engram_offload": resolved_engram_offload,
            "drafter": drafter,
            "projected_tok_s": projected,
        },
        "artifacts": artifacts,
        "verified_tiers": list(model.get("verified_tiers") or []),
        "golden_shas": dict(model["golden_shas"]),
    }


def build_plan(
    catalog: Any,
    backend: ProbeBackend,
    mac_probe: Mapping[str, Any],
    rtx_probe: Mapping[str, Any],
    *,
    model_slug: str = "auto",
    optimize: str = "balanced",
    runtime: str = "binary",
    engram_offload: str = "auto",
    rtx_weights: str | None = None,
    mac_weights: str | None = None,
    from_hf: bool = False,
    no_ssh: bool = False,
) -> dict[str, Any]:
    """Build a complete read-only hardware + compatibility + split + download plan (legacy compat)."""
    rtx_w_info = None
    mac_w_info = None
    if mac_weights:
        mac_w_info = inspect_local_weights(mac_weights, role="mac-moe")
    if rtx_weights:
        if Path(rtx_weights).expanduser().exists():
            rtx_w_info = inspect_local_weights(rtx_weights, role="rtx-coordinator")
        elif not no_ssh and rtx_probe.get("mode") == "ssh":
            rtx_w_info = inspect_remote_weights(backend, rtx_probe["host"], rtx_weights, role="rtx-coordinator")

    if model_slug and model_slug != "auto":
        model = catalog.get_model(model_slug)
        evaluated = evaluate_model(
            catalog,
            model,
            mac_probe,
            rtx_probe,
            optimize=optimize,
            runtime=runtime,
            engram_offload=engram_offload,
            rtx_weights=rtx_weights,
            mac_weights=mac_weights,
            from_hf=from_hf,
            rtx_weights_info=rtx_w_info,
            mac_weights_info=mac_w_info,
        )
        if not evaluated["compatible"]:
            primary = evaluated["reasons"][0]
            raise HybridAFDError(
                primary["code"],
                primary["message"],
                details={
                    "model": model["slug"],
                    "reasons": evaluated["reasons"],
                    "rtx_vram_gib": rtx_probe["total_vram_gib"],
                    "mac_ram_gib": mac_probe["total_ram_gib"],
                    "cuda_arch": rtx_probe["cuda_arch"],
                },
            )
        selected = evaluated
        all_evals = [evaluated]
    else:
        all_evals = [
            evaluate_model(
                catalog,
                m,
                mac_probe,
                rtx_probe,
                optimize=optimize,
                runtime=runtime,
                engram_offload=engram_offload,
                rtx_weights=rtx_weights,
                mac_weights=mac_weights,
                from_hf=from_hf,
                rtx_weights_info=rtx_w_info,
                mac_weights_info=mac_w_info,
            )
            for m in catalog.models
        ]
        compatible_models = [e for e in all_evals if e["compatible"]]
        if not compatible_models:
            all_codes = [r["code"] for e in all_evals for r in e["reasons"]]
            if "ERR_VRAM_CAP" in all_codes:
                code = "ERR_VRAM_CAP"
                msg = (
                    f"No catalog models fit {rtx_probe['total_vram_gib']} GiB VRAM "
                    f"({rtx_probe['cuda_arch']}) + {mac_probe['total_ram_gib']} GiB Mac RAM."
                )
            elif "ERR_MAC_MEMORY_CAP" in all_codes:
                code = "ERR_MAC_MEMORY_CAP"
                msg = f"No catalog models fit {mac_probe['total_ram_gib']} GiB Mac unified memory."
            else:
                code = "ERR_UNSUPPORTED_MODEL"
                msg = f"No catalog models support detected CUDA architecture '{rtx_probe['cuda_arch']}'."
            raise HybridAFDError(
                code,
                msg,
                details={
                    "rtx_vram_gib": rtx_probe["total_vram_gib"],
                    "mac_ram_gib": mac_probe["total_ram_gib"],
                    "cuda_arch": rtx_probe["cuda_arch"],
                    "evaluated_models": [
                        {"slug": e["slug"], "reasons": e["reasons"]} for e in all_evals
                    ],
                },
            )
        selected = max(
            compatible_models,
            key=lambda e: (
                float(e["engine"].get("projected_tok_s") or 0.0),
                -e["storage"]["total_internet_download_gib"],
            ),
        )

    prerequisites: list[dict[str, str]] = []
    if mac_probe.get("wired_limit_mb", 0) != 0:
        prerequisites.append({
            "host": "mac",
            "code": "ERR_WIRED_LIMIT",
            "command": "sudo sysctl iogpu.wired_limit_mb=0",
            "reason": f"Current iogpu.wired_limit_mb={mac_probe['wired_limit_mb']} must be 0 before launch.",
        })
    if not rtx_probe.get("docker_ok", True) or not rtx_probe.get("nvidia_runtime_ok", True):
        prerequisites.append({
            "host": "rtx",
            "code": "ERR_DOCKER_NVIDIA",
            "command": "sudo apt-get install -y nvidia-container-toolkit && sudo systemctl restart docker",
            "reason": "Docker with NVIDIA Container Toolkit is required on the Linux GPU host.",
        })

    return {
        "ok": True,
        "command": "plan",
        "read_only": True,
        "hardware": {
            "mac": dict(mac_probe),
            "rtx": dict(rtx_probe),
        },
        "selected": selected,
        "compatible_models": [e for e in all_evals if e["compatible"]],
        "incompatible_models": [
            {"slug": e["slug"], "name": e["name"], "reasons": e["reasons"]}
            for e in all_evals
            if not e["compatible"]
        ],
        "prerequisites": prerequisites,
    }


# =============================================================================
# Phase 2 Opt-In `--live-verify-full` (Direct-HF K Shootout, draft=OFF, ABBA)
# =============================================================================

_DRAFT_OFF_FIX = "Restart coordinator with `--no-drafts` (plus `AFD_NO_MTP=1` for Qwen4 / `TF_AFD_NO_MTP=1` for Nemotron; omit `--drafter`)."

# Universal coordinator CLI flag setting `o.drafts = false` across coordinator binaries.
DRAFT_OFF_CLI_FLAGS: tuple[str, ...] = ("--no-drafts",)

# Per-family real draft-disable controls wired in this repo (zero inert variables):
DRAFT_OFF_CONTROLS_BY_FAMILY: dict[str, dict[str, Any]] = {
    "deepseek_v41": {
        "cli_flags": ["--no-drafts"],
        "env": {},
        "omit_flags": ["--drafter"],
        "citations": ["coordinators/deepseek_v41/cuda_afd.zig:112", "coordinators/deepseek_v41/backend.zig:115,232", "scripts/start_hybrid_afd.sh:489"],
    },
    "qwen4": {
        "cli_flags": ["--no-drafts"],
        "env": {"AFD_NO_MTP": "1"},
        "omit_flags": ["--drafter"],
        "citations": ["coordinators/qwen4/cuda_mtp.zig:16", "coordinators/qwen4/metal_mtp.zig:14", "coordinators/qwen4/native_host.zig:263"],
    },
    "nemotron": {
        "cli_flags": ["--no-drafts"],
        "env": {"TF_AFD_NO_MTP": "1"},
        "omit_flags": ["--drafter"],
        "citations": ["cli/serve_cmd.py:1041-1042", "cuda_native.zig:155", "cuda_engine.zig:197", "cuda_worker.zig:340"],
    },
    "hy4_flash": {
        "cli_flags": ["--no-drafts"],
        "env": {"TF_HY4_DFLY": "0"},
        "omit_flags": ["--drafter"],
        "citations": ["coordinators/hy4_flash/fp8/model.zig:324", "cli/serve_cmd.py:1530"],
    },
    "tensorfold_default": {
        "cli_flags": ["--no-drafts"],
        "env": {"TF_AFD_NO_MTP": "1"},
        "omit_flags": ["--drafter"],
        "citations": ["cli/serve_cmd.py:942-960", "third_party/tensorfold/zig/src/server/cli.zig:78,377"],
    },
}

DRAFT_OFF_ENV: dict[str, str] = {"AFD_NO_MTP": "1", "TF_AFD_NO_MTP": "1", "TF_HY4_DFLY": "0"}
MIN_VERIFY_FULL_ROUNDS = 5
DEFAULT_VERIFY_FULL_ROUNDS = 15
DEFAULT_VERIFY_FULL_STEPS = 16


def draft_off_controls_for_model(model_slug: str) -> dict[str, Any]:
    """Return real per-family `draft=OFF` CLI flags, env vars, and source citations."""
    slug = str(model_slug or "").strip().lower()
    fam = (
        "deepseek_v41" if slug.startswith("deepseek-v41") else
        "qwen4" if slug.startswith("qwen4-") else
        "nemotron" if slug.startswith("nemotron-") else
        "hy4_flash" if slug.startswith("hy4-flash") else
        "tensorfold_default"
    )
    spec = DRAFT_OFF_CONTROLS_BY_FAMILY[fam]
    return {"family": fam, "cli_flags": list(spec["cli_flags"]), "env": dict(spec["env"]), "omit_flags": list(spec["omit_flags"]), "citations": list(spec["citations"])}


def _validate_http_url(raw: str, *, flag_name: str = "--verify-url") -> str:
    from urllib.parse import urlparse

    url = str(raw or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid {flag_name} URL {raw!r}: expected http(s)://<host>[:<port>].")
    return url.rstrip("/")


def parse_verify_urls(
    raw: str | Mapping[Any, str] | None,
    *,
    flag_name: str = "--verify-url",
) -> tuple[str | None, dict[int, str] | None]:
    """Parse single URL or per-K endpoint mapping (`6=http://...,8=http://...` or JSON dict)."""
    if raw is None:
        return None, None
    if isinstance(raw, Mapping):
        if not raw:
            raise HybridAFDError("ERR_INVALID_ARGS", f"{flag_name} mapping must not be empty.")
        per_k: dict[int, str] = {}
        for rk, rv in raw.items():
            try:
                kv = int(rk)
            except (TypeError, ValueError) as exc:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid K key {rk!r} in {flag_name}.") from exc
            if kv < 0 or kv in per_k:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid or duplicate K={kv} in {flag_name}.")
            per_k[kv] = _validate_http_url(str(rv), flag_name=flag_name)
        return None, per_k

    s = str(raw).strip()
    if not s:
        return None, None
    if s.startswith("{"):
        try:
            doc = json.loads(s)
        except json.JSONDecodeError as exc:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid JSON in {flag_name}: {exc}") from exc
        if not isinstance(doc, Mapping) or not doc:
            raise HybridAFDError("ERR_INVALID_ARGS", f"{flag_name} JSON must be a non-empty K -> URL object.")
        return parse_verify_urls(doc, flag_name=flag_name)

    if "," in s or ("=" in s and not s.startswith(("http://", "https://"))):
        per_k = {}
        for item in s.split(","):
            tok = item.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid per-K {flag_name} entry {tok!r}: expected `<K>=<url>`.")
            k_part, u_part = tok.split("=", 1)
            try:
                kv = int(k_part.strip())
            except ValueError as exc:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid K={k_part!r} in {flag_name}.") from exc
            if kv < 0 or kv in per_k:
                raise HybridAFDError("ERR_INVALID_ARGS", f"Invalid or duplicate K={kv} in {flag_name}.")
            per_k[kv] = _validate_http_url(u_part, flag_name=flag_name)
        if not per_k:
            raise HybridAFDError("ERR_INVALID_ARGS", f"{flag_name} mapping must not be empty.")
        return None, per_k
    return _validate_http_url(s, flag_name=flag_name), None


def build_abba_schedule(candidate_ks: Sequence[int], rounds: int) -> list[list[int]]:
    """Build a symmetric interleaved ABBA measurement order over candidate K values."""
    ks = [int(k) for k in candidate_ks]
    if not ks or rounds <= 0:
        return []
    sched: list[list[int]] = []
    for r in range(int(rounds)):
        sched.append(list(ks) if (r % 2 == 0) else list(reversed(ks)))
    return sched


def select_shootout_k_candidates(
    adapter: AfdTopologyAdapter,
    cluster: Mapping[str, Any],
    fabric: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    *,
    incumbent_k: int,
    explicit_ks: Sequence[int] | None = None,
    max_candidates: int = 3,
    within_pct: float = 5.0,
    goal: str = "balanced",
    tuning_digests: Mapping[str, Any] | None = None,
) -> tuple[list[int], dict[int, dict[str, Any]]]:
    """Select feasible candidate K cutoffs around the analytical incumbent for `--live-verify-full`.

    Returns `(ordered_ks, cand_by_k)` where `ordered_ks[0] == incumbent_k` (when feasible)
    and `cand_by_k[k]` holds the best feasible candidate dict for that `K`.
    """
    from fabrictune.solver import score_goal  # noqa: E402

    constraints: dict[str, Any] = {}
    best_by_k: dict[int, tuple[float, dict[str, Any]]] = {}
    for cand in adapter.enumerate(cluster, fabric, graph, constraints):
        ok, _reason = adapter.is_feasible(cand, cluster, fabric, graph, constraints)
        if not ok:
            continue
        metrics = adapter.evaluate(cand, cluster, fabric, graph, tuning_digests=tuning_digests)
        score = round(float(score_goal(metrics, goal)), 6)
        k_val = int(cand.get("K") if "K" in cand else cand.get("local_layers", 0))
        prev = best_by_k.get(k_val)
        if prev is None or score > prev[0]:
            best_by_k[k_val] = (score, cand)

    if not best_by_k:
        raise HybridAFDError(
            "ERR_NO_FEASIBLE_CANDIDATE",
            "No feasible K placements found on probed cluster for `--live-verify-full`.",
        )

    cand_by_k = {k: item[1] for k, item in best_by_k.items()}

    if explicit_ks is not None:
        selected: list[int] = []
        seen: set[int] = set()
        for raw_k in explicit_ks:
            kv = int(raw_k)
            if kv not in best_by_k:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"Requested --verify-k={kv} is not feasible on the probed cluster (feasible K: {sorted(best_by_k.keys())}).",
                    fix=f"Choose feasible K values from {sorted(best_by_k.keys())}.",
                )
            if kv not in seen:
                seen.add(kv)
                selected.append(kv)
        if int(incumbent_k) in best_by_k and int(incumbent_k) not in seen:
            selected.insert(0, int(incumbent_k))
        return selected, cand_by_k

    # Auto-select incumbent K + up to (max_candidates - 1) distinct K values within `within_pct`%
    ranked = sorted(best_by_k.items(), key=lambda kv: (-kv[1][0], abs(kv[0] - int(incumbent_k)), kv[0]))
    top_score = ranked[0][1][0]
    cutoff = top_score * (1.0 - max(0.0, float(within_pct)) / 100.0)

    chosen: list[int] = []
    if int(incumbent_k) in best_by_k:
        chosen.append(int(incumbent_k))
    for k_val, (sc, _c) in ranked:
        if len(chosen) >= max(1, int(max_candidates)):
            break
        if k_val in chosen:
            continue
        if sc >= cutoff:
            chosen.append(k_val)

    # If only 1 K cleared within_pct, include nearest feasible neighbor(s) for a real shootout
    if len(chosen) < min(max(1, int(max_candidates)), len(best_by_k)):
        neighbors = sorted(
            [k for k in best_by_k if k not in chosen],
            key=lambda k: (abs(k - int(incumbent_k)), -best_by_k[k][0], k),
        )
        for nk in neighbors:
            if len(chosen) >= max(1, int(max_candidates)):
                break
            chosen.append(nk)

    return chosen, cand_by_k


def build_direct_hf_k_commands(
    model_slug: str,
    k: int,
    *,
    weights_dir: str,
    worker_host: str,
    worker_port: int,
) -> dict[str, Any]:
    """Build zero-conversion direct-HF worker + `draft=OFF` coordinator commands for candidate `K`."""
    controls = draft_off_controls_for_model(model_slug)
    return {
        "local_layers": int(k),
        "repack_gib": 0.0,
        "direct_hf": True,
        "draft": "off",
        "draft_off_cli_flags": list(controls["cli_flags"]),
        "draft_off_env": dict(controls["env"]),
        "draft_off_citations": list(controls["citations"]),
        "worker_cmd": [
            "./hybridafd",
            "worker",
            "--model",
            str(model_slug),
            "--weights",
            str(weights_dir),
            "--local-layers",
            str(int(k)),
            "--direct-hf",
            "--port",
            str(int(worker_port)),
        ],
        "serve_cmd": [
            "./hybridafd",
            "serve",
            "--model",
            str(model_slug),
            "--weights",
            str(weights_dir),
            "--local-layers",
            str(int(k)),
            "--worker",
            f"{worker_host}:{int(worker_port)}",
            *controls["cli_flags"],
        ],
    }


def _http_json(
    url: str,
    *,
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_hdrs = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {}), **(dict(headers) if headers else {})}
    req = Request(url, data=data, headers=req_hdrs, method="POST" if data is not None else "GET")
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"Live-verify-full probe to {url} returned empty body.")
            parsed = json.loads(raw)
    except HybridAFDError:
        raise
    except json.JSONDecodeError as exc:
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"Live-verify-full probe to {url} returned invalid JSON: {exc}") from exc
    except (URLError, OSError) as exc:
        raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Live-verify-full probe to {url} failed: {exc}", fix="Verify coordinator HTTP URL and /afd_stats sidecar are reachable.") from exc
    if not isinstance(parsed, dict):
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"Live-verify-full probe to {url} returned non-object JSON ({type(parsed).__name__}).")
    return parsed


def _derive_stats_url(base_url: str, explicit_stats_url: str | None = None) -> str:
    if explicit_stats_url:
        return explicit_stats_url.rstrip("/")
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(base_url.rstrip("/"))
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host = parsed.hostname or "127.0.0.1"
    return urlunparse((parsed.scheme or "http", f"{host}:{port + 1}", "/afd_stats", "", "", ""))


def _extract_swap_used_mb(stats: Mapping[str, Any]) -> Any:
    """Extract `swap_used_mb` from real nested `worker_info.swap_used_mb` (fallback to flat `swap_used_mb`)."""
    winfo = stats.get("worker_info")
    if isinstance(winfo, Mapping) and "swap_used_mb" in winfo:
        return winfo.get("swap_used_mb")
    if "swap_used_mb" in stats:
        return stats.get("swap_used_mb")
    return None


def _assert_draft_off_stats(stats: Mapping[str, Any], *, expected_k: int | None = None) -> None:
    """Fail closed if `/afd_stats` disagrees with candidate `K`, lacks explicit `draft=OFF`, or shows swap."""
    if not isinstance(stats, Mapping):
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", "`--live-verify-full` received non-mapping /afd_stats payload.")

    if expected_k is not None:
        raw_ll = stats.get("local_layers")
        if raw_ll is None or isinstance(raw_ll, bool) or not isinstance(raw_ll, (int, float)) or int(raw_ll) != raw_ll:
            raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"`--live-verify-full` requires integer local_layers=={int(expected_k)}, got {raw_ll!r}.")
        if int(raw_ll) != int(expected_k):
            raise HybridAFDError(
                "ERR_LIVE_VERIFY_FAILED",
                f"`--live-verify-full` candidate K={int(expected_k)} mismatch: /afd_stats reported local_layers={int(raw_ll)}.",
                fix="Pass per-K endpoints via `--verify-url 6=http://host:28130,8=http://host:28132`.",
            )

    raw_mode = stats.get("drafter_mode")
    mode = raw_mode.strip().lower() if isinstance(raw_mode, str) else ""
    if mode not in ("none", "off"):
        raise HybridAFDError(
            "ERR_LIVE_VERIFY_FAILED",
            f"`--live-verify-full` requires draft=OFF, but /afd_stats reported drafter_mode={raw_mode!r}.",
            fix=_DRAFT_OFF_FIX,
        )
    for flag_key in ("drafter_enabled", "dspark_enabled", "mtp_enabled"):
        if bool(stats.get(flag_key, False)):
            raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"`--live-verify-full` requires draft=OFF, but /afd_stats reported {flag_key}=true.", fix=_DRAFT_OFF_FIX)
    dspark_calls = stats.get("dspark_calls")
    if isinstance(dspark_calls, (int, float)) and not isinstance(dspark_calls, bool) and float(dspark_calls) > 0.0:
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"`--live-verify-full` requires draft=OFF, but /afd_stats reported dspark_calls={dspark_calls}.", fix=_DRAFT_OFF_FIX)

    swap_mb = _extract_swap_used_mb(stats)
    if swap_mb is None or isinstance(swap_mb, bool) or not isinstance(swap_mb, (int, float)):
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"`--live-verify-full` requires numeric swap_used_mb==0.00, got {swap_mb!r}.")
    swap_f = float(swap_mb)
    if not math.isfinite(swap_f) or swap_f < 0.0:
        raise HybridAFDError("ERR_LIVE_VERIFY_FAILED", f"`--live-verify-full` received invalid swap_used_mb={swap_mb!r}.")
    if swap_f > 0.0:
        raise HybridAFDError(
            "ERR_MAC_MEMORY_CAP",
            f"`--live-verify-full` detected non-zero macOS swap ({swap_f:.2f} MB > 0.00 MB).",
            fix="Increase K or free Mac memory so swap remains strictly 0.00 MB.",
        )


def probe_coordinator_step_us(
    base_url: str,
    *,
    stats_url: str | None = None,
    expected_k: int | None = None,
    steps: int = DEFAULT_VERIFY_FULL_STEPS,
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Fail-closed `draft=OFF` step probe: validates `/afd_stats` before & after `/v1/chat/completions`."""
    hdrs: dict[str, str] = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    s_url = _derive_stats_url(base_url, stats_url)
    pre_stats = _http_json(s_url, headers=hdrs, timeout_s=min(timeout_s, 10.0))
    _assert_draft_off_stats(pre_stats, expected_k=expected_k)

    req_body = {
        "model": "hybridafd",
        "messages": [{"role": "user", "content": "Count sequentially from 1 to 64 separated by spaces."}],
        "max_tokens": max(2, int(steps)),
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = _http_json(base_url.rstrip("/") + "/v1/chat/completions", payload=req_body, headers=hdrs, timeout_s=timeout_s)
    elapsed_us = (time.perf_counter() - t0) * 1e6

    post_stats = _http_json(s_url, headers=hdrs, timeout_s=min(timeout_s, 10.0))
    _assert_draft_off_stats(post_stats, expected_k=expected_k)

    usage = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
    comp_tokens = int(usage.get("completion_tokens") or steps)

    # Prefer direct decode_step_us / c1_step_us reported by coordinator /afd_stats when available
    step_us: float | None = None
    for key in ("decode_step_us", "c1_step_us", "step_latency_us"):
        v = post_stats.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0.0:
            step_us = float(v)
            break
    if step_us is None:
        tok_s = post_stats.get("decode_tok_s") or post_stats.get("c1_tok_s")
        if isinstance(tok_s, (int, float)) and not isinstance(tok_s, bool) and float(tok_s) > 0.0:
            step_us = 1_000_000.0 / float(tok_s)
    if step_us is None:
        step_us = elapsed_us / float(max(1, comp_tokens))

    return {
        "step_us": round(float(step_us), 3),
        "completion_tokens": comp_tokens,
        "elapsed_us": round(elapsed_us, 3),
        "draft": "off",
        "local_layers": post_stats.get("local_layers"),
        "stats_checked": True,
        "stats": dict(post_stats),
    }


def run_live_verify_full(
    *,
    adapter: AfdTopologyAdapter,
    cluster: Mapping[str, Any],
    fabric: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    model_slug: str,
    incumbent_k: int,
    worker_host: str,
    worker_port: int,
    weights_dir: str | None = None,
    explicit_ks: Sequence[int] | None = None,
    rounds: int = DEFAULT_VERIFY_FULL_ROUNDS,
    steps: int = DEFAULT_VERIFY_FULL_STEPS,
    hysteresis_pct: float = DEFAULT_HYSTERESIS_PCT,
    epsilon_us: float = DEFAULT_EPSILON_US,
    goal: str = "balanced",
    tuning_digests: Mapping[str, Any] | None = None,
    verify_url: str | Mapping[Any, str] | None = None,
    stats_url: str | Mapping[Any, str] | None = None,
    api_key: str | None = None,
    dry_run: bool = False,
    step_probe_fn: Callable[[int, int, Mapping[str, str]], float | Mapping[str, Any]] | None = None,
    worker_info: Mapping[str, Any] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Phase 2 opt-in `--live-verify-full`: deterministic `draft=OFF` ABBA K shootout.

    Uses `fabrictune.tournament.select_deterministic_winner` directly for the exact
    `>= ceil(11/15 * N)` paired-win gate + 3-term noise floor
    `max(epsilon_us, rel_hysteresis, 1.5 * paired_iqr * sqrt(15 / max(15, N)))`.
    """
    if rounds < MIN_VERIFY_FULL_ROUNDS:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--verify-rounds must be >= {MIN_VERIFY_FULL_ROUNDS} (got {rounds}); single-sample or under-powered K switches are rejected.",
            fix=f"Pass `--verify-rounds {DEFAULT_VERIFY_FULL_ROUNDS}` (minimum {MIN_VERIFY_FULL_ROUNDS}).",
        )
    if steps < 1:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--verify-steps must be >= 1 (got {steps}).")

    single_url, per_k_urls = parse_verify_urls(verify_url, flag_name="--verify-url")
    single_stats_url, per_k_stats_urls = parse_verify_urls(stats_url, flag_name="--stats-url")

    inc_k = int(incumbent_k)
    if per_k_urls is not None and inc_k not in per_k_urls:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"`--verify-url` per-K mapping omits solver incumbent K={inc_k} (provided K={sorted(per_k_urls.keys())}); "
            "the solver incumbent K must be probed in the ABBA shootout.",
            fix=f"Include solver incumbent K={inc_k} in `--verify-url`, e.g. `--verify-url {inc_k}=http://127.0.0.1:28130,"
            + ",".join(f"{k}=http://127.0.0.1:{28132 + 2 * i}" for i, k in enumerate(sorted(per_k_urls.keys())))
            + "`.",
        )

    eff_explicit_ks = list(explicit_ks) if explicit_ks is not None else (
        list(per_k_urls.keys()) if per_k_urls is not None else None
    )
    candidate_ks, cand_by_k = select_shootout_k_candidates(
        adapter,
        cluster,
        fabric,
        graph,
        incumbent_k=inc_k,
        explicit_ks=eff_explicit_ks,
        goal=goal,
        tuning_digests=tuning_digests,
    )
    if inc_k not in candidate_ks:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Solver incumbent K={inc_k} is not feasible on the probed cluster (candidate K={candidate_ks}); "
            "the solver incumbent K must be probed in the ABBA shootout.",
            fix=f"Ensure solver incumbent K={inc_k} is feasible before running `--live-verify-full`.",
        )
    eff_incumbent_k = inc_k

    controls = draft_off_controls_for_model(model_slug)
    eff_weights = str(weights_dir or f"./models/{model_slug}")
    abba_schedule = build_abba_schedule(candidate_ks, rounds)
    commands_per_k = {
        str(k): build_direct_hf_k_commands(
            model_slug,
            k,
            weights_dir=eff_weights,
            worker_host=worker_host,
            worker_port=worker_port,
        )
        for k in candidate_ks
    }
    min_wins = min_paired_wins_for_rounds(rounds)

    if dry_run:
        return {
            "ok": True,
            "mode": "live_verify_full",
            "dry_run": True,
            "draft": "off",
            "draft_off_cli_flags": list(controls["cli_flags"]),
            "draft_off_env": dict(controls["env"]),
            "draft_off_controls": controls,
            "model_slug": str(model_slug),
            "weights_dir": eff_weights,
            "incumbent_k": eff_incumbent_k,
            "winner_k": eff_incumbent_k,
            "switched": False,
            "candidate_ks": list(candidate_ks),
            "rounds": int(rounds),
            "steps_per_round": int(steps),
            "min_paired_wins": int(min_wins),
            "hysteresis_pct": float(hysteresis_pct),
            "epsilon_us": float(epsilon_us),
            "abba_schedule": abba_schedule,
            "commands_per_k": commands_per_k,
            "selected_candidate": cand_by_k.get(eff_incumbent_k),
        }

    if step_probe_fn is None and single_url is None and per_k_urls is None:
        raise HybridAFDError(
            "ERR_NON_INTERACTIVE_MISSING_ARG",
            "`--live-verify-full` requires `--verify-url <url-or-K=url,...>` (or `--dry-run` to preview the shootout plan).",
            fix="Launch coordinator(s) with `--no-drafts` and pass `--verify-url 6=http://127.0.0.1:28130,8=http://127.0.0.1:28132`, or pass `--dry-run`.",
        )

    if step_probe_fn is None and per_k_urls is not None:
        missing_ks = [k for k in candidate_ks if k not in per_k_urls]
        if missing_ks:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"`--verify-url` per-K mapping is missing endpoint(s) for candidate K={missing_ks} (provided K={sorted(per_k_urls.keys())}).",
                fix=f"Provide a URL for every candidate K in {candidate_ks}, e.g. `--verify-url " + ",".join(f"{k}=http://127.0.0.1:{28130 + 2 * i}" for i, k in enumerate(candidate_ks)) + "`.",
            )

    def _load_elapsed_s(src: Mapping[str, Any] | None) -> float | None:
        if not isinstance(src, Mapping):
            return None
        ms = src.get("load_elapsed_ms")
        if isinstance(ms, (int, float)) and not isinstance(ms, bool) and math.isfinite(float(ms)) and float(ms) > 0.0:
            return float(ms) / 1000.0
        return None

    t0 = time.perf_counter()
    samples_by_k: dict[int, list[float]] = {k: [] for k in candidate_ks}
    emitted_load = False

    if on_event is not None and worker_info:
        on_event({"event": "l3_load", "model": str(model_slug), "selected_k": eff_incumbent_k, "worker_info": worker_info, "elapsed_s": _load_elapsed_s(worker_info)})
        emitted_load = True

    for r_idx, order in enumerate(abba_schedule):
        for k in order:
            probe_stats: Mapping[str, Any] | None = None
            if step_probe_fn is not None:
                probe_env = dict(DRAFT_OFF_ENV)
                probe_env.update(controls["env"])
                raw_sample = step_probe_fn(int(k), r_idx, probe_env)
                if isinstance(raw_sample, Mapping):
                    _assert_draft_off_stats(raw_sample, expected_k=int(k))
                    val_us = float(raw_sample["step_us"])
                    probe_stats = raw_sample
                else:
                    val_us = float(raw_sample)
            else:
                k_url = per_k_urls[int(k)] if per_k_urls is not None else single_url
                assert k_url is not None
                k_stats_url = (
                    per_k_stats_urls.get(int(k))
                    if per_k_stats_urls is not None
                    else single_stats_url
                )
                res = probe_coordinator_step_us(
                    k_url,
                    stats_url=k_stats_url,
                    expected_k=int(k),
                    steps=steps,
                    api_key=api_key,
                )
                val_us = float(res["step_us"])
                probe_stats = res.get("stats") if isinstance(res.get("stats"), Mapping) else None
            if val_us <= 0.0:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"`--live-verify-full` received non-positive step latency ({val_us} us) for K={k} round={r_idx}.",
                )
            samples_by_k[k].append(val_us)
            if on_event is not None:
                if not emitted_load and probe_stats is not None:
                    on_event({"event": "l3_load", "model": str(model_slug), "selected_k": eff_incumbent_k, "stats": probe_stats, "worker_info": worker_info, "elapsed_s": _load_elapsed_s(worker_info) or _load_elapsed_s(probe_stats)})
                    emitted_load = True
                meds_tok = {
                    int(ck): (1_000_000.0 / compute_sample_stats(vs)["median_us"] if vs else None)
                    for ck, vs in samples_by_k.items()
                }
                on_event({
                    "event": "l3_shoot_round",
                    "round": r_idx + 1,
                    "total_rounds": int(rounds),
                    "gate_wins": int(min_wins),
                    "k": int(k),
                    "incumbent_k": eff_incumbent_k,
                    "step_us": val_us,
                    "tok_s": 1_000_000.0 / val_us,
                    "medians_by_k": meds_tok,
                })

    # Canonical FabricTune ABBA tournament referee (ZERO duplicated tournament code!)
    tourney_candidates = [
        {"cfg": {"local_layers": int(k), "draft": "off"}, "round_us": list(samples_by_k[k])}
        for k in candidate_ks
    ]
    tourney_res = select_deterministic_winner(
        tourney_candidates,
        default_cfg={"local_layers": eff_incumbent_k, "draft": "off"},
        epsilon_us=float(epsilon_us),
        hysteresis_pct=float(hysteresis_pct),
        key_fn=lambda cfg: (int(cfg["local_layers"]),),
    )
    winner_k = int(tourney_res["cfg"]["local_layers"])
    per_k: dict[str, dict[str, Any]] = {}
    for k in candidate_ks:
        st = compute_sample_stats(samples_by_k[k])
        per_k[str(k)] = {
            "median_us": round(st["median_us"], 3),
            "mean_us": round(st["mean_us"], 3),
            "iqr_us": round(st["iqr_us"], 3),
            "cv_pct": round(st["cv_pct"], 3),
            "round_us": [round(v, 3) for v in samples_by_k[k]],
        }
    if on_event is not None:
        w_med_us = float((per_k.get(str(winner_k)) or {}).get("median_us") or 0.0)
        on_event({
            "event": "l3_lock",
            "winner_k": winner_k,
            "incumbent_k": eff_incumbent_k,
            "switched": winner_k != eff_incumbent_k,
            "live_tok_s": (1_000_000.0 / w_med_us) if w_med_us > 0.0 else None,
            "total_rounds": int(rounds),
            "gate_wins": int(min_wins),
        })

    return {
        "ok": True,
        "mode": "live_verify_full",
        "dry_run": False,
        "draft": "off",
        "draft_off_cli_flags": list(controls["cli_flags"]),
        "draft_off_env": dict(controls["env"]),
        "draft_off_controls": controls,
        "model_slug": str(model_slug),
        "weights_dir": eff_weights,
        "incumbent_k": eff_incumbent_k,
        "winner_k": winner_k,
        "switched": winner_k != eff_incumbent_k,
        "candidate_ks": list(candidate_ks),
        "rounds": int(rounds),
        "steps_per_round": int(steps),
        "min_paired_wins": int(min_wins),
        "hysteresis_pct": float(hysteresis_pct),
        "epsilon_us": float(epsilon_us),
        "wall_s": round(time.perf_counter() - t0, 3),
        "abba_schedule": abba_schedule,
        "per_k": per_k,
        "tournament": tourney_res,
        "commands_per_k": commands_per_k,
        "selected_candidate": cand_by_k.get(winner_k),
    }


def rebuild_plan_for_candidate(
    *,
    adapter: AfdTopologyAdapter,
    cluster: Mapping[str, Any],
    fabric: Sequence[Mapping[str, Any]],
    graph: Mapping[str, Any],
    candidate: Mapping[str, Any],
    base_plan: Mapping[str, Any],
    goal: str = "balanced",
    tuning_digests: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Rebuild placement plan assignments, adapter_config, and predicted_benchmark for a shootout winner."""
    from fabrictune.solver import score_goal  # noqa: E402

    metrics = adapter.evaluate(candidate, cluster, fabric, graph, tuning_digests=tuning_digests)
    score = round(float(score_goal(metrics, goal)), 6)
    pred = predict_benchmark(
        cluster,
        fabric,
        graph,
        adapter,
        candidate=candidate,
        tuning_digests=tuning_digests,
        calibration_tier=str((base_plan.get("predicted_benchmark") or {}).get("calibration_tier") or "lock_digest"),
    )
    updated = dict(base_plan)
    updated["composite_score"] = score
    updated["assignments"] = adapter.to_assignments(candidate, cluster, graph)
    ac = dict(base_plan.get("adapter_config") or {})
    ac.update(adapter.to_adapter_config(candidate, metrics))
    updated["adapter_config"] = ac
    updated["predicted_benchmark"] = pred
    return updated
