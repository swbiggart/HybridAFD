# SPDX-License-Identifier: Apache-2.0
"""Pure offline hardware planner & split calculator (`./hybridafd plan`).

Resolve prefix, asymmetric, masked or standalone placements, then attach
per-workload evidence and copyable role commands. No SSH or network calls.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Any

from cli.catalog import (
    Catalog,
    REPO_ROOT,
    backbone_cutoff_for_local_moe_count,
    format_layer_mask_ranges,
    model_backbone_layers,
    model_layer_costs,
    model_layer_stats,
    model_local_layer_bounds,
    model_moe_layer_indices,
    model_supports_layer_mask,
    select_local_layers,
)
from cli.errors import HybridAFDError
try:
    from cli.horizon_tui import (
        HORIZON_HEIGHT,
        HORIZON_WIDTH,
        build_l1_plan_frame as _build_l1_plan_frame,
        render_frame,
        validate_view,
    )
    _HORIZON_TUI_AVAILABLE = True
except ImportError:  # v0.1.0 export without cli/horizon_tui.py
    _HORIZON_TUI_AVAILABLE = False
    HORIZON_WIDTH = 96  # type: ignore[misc]
    HORIZON_HEIGHT = 22  # type: ignore[misc]
    _build_l1_plan_frame = None  # type: ignore[assignment]
    render_frame = None  # type: ignore[assignment]
    _VIEW_MODES_FALLBACK = ("layers", "spectrum", "quiet", "delta")

    def validate_view(raw: str | None, *, default: str = "spectrum") -> str:  # type: ignore[no-redef]
        if raw is None or not str(raw).strip():
            return default
        v = str(raw).strip().lower()
        if v not in _VIEW_MODES_FALLBACK:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--view must be one of {_VIEW_MODES_FALLBACK} (got {raw!r}).",
                fix=f"Pass one of: {', '.join(_VIEW_MODES_FALLBACK)}.",
            )
        return v
from cli.palette import detect_color_mode, detect_theme_with_confidence
from cli.ports import DEFAULT_WORKER_PORT
from cli.plan_decision import PlanDecision, validate_request
from cli.plan_evidence import preset_simulated, projected_axes, read_document
from cli.afd_adapter import (
    DIRECT_TB_USB4_IP_TOPOLOGIES as DIRECT_TB_USB4_IP_TOPOLOGIES,
    MAC_SCRATCH_GIB as MAC_SCRATCH_GIB,
    SINGLE_GPU_ONLY_SLUGS,
    SOLVER_PRIORS,
    AfdTopologyAdapter,
    build_offline_cluster_and_fabric,
    catalog_to_layer_graph,
    compute_kv_budget_gib,
    compute_wire_bytes_per_token,
    mac_feasibility_scratch_gib,
    quality_tier_for_quant,
    resolve_mac_hop_overhead_us,
    schema_bridge,
    usable_mac_wired_gib as usable_mac_wired_gib,
)

PLAN_LINK_TOPOLOGIES: tuple[str, ...] = (
    "single_10gbe",
    "dual_10gbe_striped",
    "single_25gbe",
    "dual_25gbe_striped",
    "single_100gbe",
    "dual_100gbe_striped",
    "direct_tb_ip",
    "single_40g_usb4",
    "dual_40g_usb4",
    "single_80g_tb5",
)

_FABRICTUNE_SRC = REPO_ROOT / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from fabrictune.hw_probe import load_hardware_receipt, load_link_baselines  # noqa: E402
from fabrictune.pareto import recommend_pareto  # noqa: E402
from fabrictune.predictor import predict_benchmark  # noqa: E402
from fabrictune.solver import (  # noqa: E402
    TIER_ORDER,
    NoFeasibleCandidateError,
    score_goal,
    compute_inputs_sha256,
    select_sibling_pool,
    solve_placement,
)

PHYSICS_GOALS: tuple[str, ...] = ("c1", "prefill", "batch", "context", "balanced")
BYO_EVAL_GOALS: tuple[str, ...] = ("intelligence", "balanced_iq", "pareto")
EP2_SUPPORTED_MODELS = frozenset({"deepseek-v41-flash", "inkling2-small-nvfp4", "ergo-1.1t-mxfp4"})
ALLOWED_LINK_TOPOLOGIES = (
    "single_10gbe",
    "dual_10gbe_striped",
    "single_25gbe",
    "dual_25gbe_striped",
    "single_100gbe",
    "dual_100gbe_striped",
    "single_40g_usb4",
    "dual_40g_usb4",
)
DUAL_LINK_TOPOLOGIES = frozenset({"dual_10gbe_striped", "dual_25gbe_striped", "dual_100gbe_striped", "dual_40g_usb4"})


@dataclass(frozen=True)
class ProvenPreset:
    name: str
    description: str
    model: str
    gpus: int
    vram_per_gpu_gib: float
    gpu_arch: str
    mac_ram_gib: float
    local_layers: int
    measured_tok_s: float
    measured_label: str
    receipt: str
    rank1_local_layers: int | None = None
    context_tokens: int | None = None
    slots: int | None = None
    mac_count: int = 1
    link_topology: str = "single_10gbe"
    engram_offload: str = "auto"
    ep_transport: str = "rdma"
    gpu_sku: str | None = None
    mac_sku: str | None = None
    link_class: str | None = None
    kv_pool_tokens: int | None = None


def _preset_default_skus(preset: ProvenPreset) -> tuple[str | None, str | None, str | None]:
    """Resolve committed FabricTune hardware receipt SKUs and link class for a ProvenPreset."""
    gpu_sku = preset.gpu_sku
    if not gpu_sku:
        if preset.gpu_arch == "sm_121":
            gpu_sku = "nvidia_dgx_spark_gb10"
        else:
            desc_l_gpu = f"{preset.description} {preset.measured_label} {preset.receipt}".lower()
            is_sim = bool(re.search(r"\bsim(?:ulated)?[-\s]*(?:1x|2x|rtx|5090)\b|\bsim5090\b", desc_l_gpu))
            gpu_sku = "nvidia_rtx_5090" if (not is_sim and 28.0 <= preset.vram_per_gpu_gib <= 36.0) else "nvidia_rtx_pro_6000_maxq"

    mac_sku = preset.mac_sku
    if not mac_sku:
        desc_l = f"{preset.description} {preset.measured_label} {preset.receipt}".lower()
        if "m4 pro" in desc_l or "m4pro" in desc_l:
            mac_sku = "apple_m4_pro_20c"
        elif "m5 max" in desc_l or "m5max" in desc_l:
            mac_sku = "apple_m5_max_40c"
        elif "m5 ultra" in desc_l or "m5ultra" in desc_l or preset.mac_ram_gib >= 192.0:
            mac_sku = "apple_m5_ultra_80c"
        elif preset.mac_ram_gib >= 60.0:
            mac_sku = "apple_m5_max_40c"
        else:
            mac_sku = "apple_m4_pro_20c"

    link_class = preset.link_class
    if not link_class:
        desc_l = f"{preset.description} {preset.measured_label} {preset.receipt}".lower()
        if "100gbe" in desc_l or "25g+ tb5" in desc_l or "tb5_pcie_100gbe" in desc_l:
            link_class = "tb5_pcie_100gbe"
        elif "2.5 gbe" in desc_l or "2.5gbe" in desc_l:
            link_class = "2.5gbe"
        elif "10 gbe" in desc_l or "10gbe" in desc_l:
            link_class = "10gbe"
        elif preset.gpu_arch == "sm_121" or mac_sku in ("apple_m5_max_40c", "apple_m4_pro_20c"):
            link_class = "2.5gbe"
        else:
            link_class = "10gbe"

    return gpu_sku, mac_sku, link_class


PROVEN_PRESETS: dict[str, ProvenPreset] = {
    "2x-rtx6000-2mac-tb5-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-tb5-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x sim-96 GB M5 Ultra (78G cap, 4x TB5 RDMA EP=2, Async-NVMe Engram, K=22) — DeepSeek-V4.1-Flash-1214",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=22,
        context_tokens=131072,
        slots=16,
        mac_count=2,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        engram_offload="nvme",
        measured_tok_s=163.2,
        measured_label="measured C=1 pooled (100GbE + 4x TB5 RDMA EP=2, 2x sim-96 GB M5 Ultra 78G cap, K=22, Adaptive DSpark-7, Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json",
    ),
    "1x-rtx5090-512g-dsv41": ProvenPreset(
        name="1x-rtx5090-512g-dsv41",
        description="SIM 1x RTX 5090 (31.8 GiB CAP, TP=1, K=0) + 1x 512 GB M5 Ultra (Async-NVMe Engram) — DeepSeek-V4.1-Flash-1214",
        model="deepseek-v41-flash",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=0,
        context_tokens=65536,
        slots=16,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        engram_offload="nvme",
        measured_tok_s=93.0,
        measured_label="simulated 31.8 GiB VRAM cap on RTX PRO 6000 (TP=1 K=0, 100GbE, Adaptive DSpark-7, Async-NVMe Engram)",
        receipt="benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json",
    ),
    "1x-rtx6000-256g-minimax-m3": ProvenPreset(
        name="1x-rtx6000-256g-minimax-m3",
        description="1x RTX PRO 6000 (96 GiB) + 512 GB M5 Ultra (sim-256 GB cap) — MiniMax-M3 (NVFP4)",
        model="minimax-m3-nvfp4",
        gpus=1,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=256.0,
        local_layers=17,
        context_tokens=33280,
        slots=3,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=55.8,
        measured_label="measured C=1 pooled (100 GbE, 6L MiniMax-M3-DSpark, exact BF16; 512 GB M5 Ultra sim-256 GB cap)",
        receipt="benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json",
    ),
    "2x-rtx6000-96g-minimax-m3": ProvenPreset(
        name="2x-rtx6000-96g-minimax-m3",
        description="2x RTX PRO 6000 (192 GiB, TP=2, K=40) + sim-96 GB M5 Ultra (100 GbE) — MiniMax-M3 (NVFP4 + 6L DSpark)",
        model="minimax-m3-nvfp4",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=40,
        context_tokens=32768,
        slots=2,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=79.5,
        measured_label="measured C=1 pooled (2x RTX PRO 6000 TP=2 K=40 + sim-96 GB M5 Ultra, 6L MiniMax-M3-DSpark, 100 GbE)",
        receipt="benchmarks/receipts/minimax_m3_nvfp4_2x6000_m5ultra96.json",
    ),
    "1x-rtx5090-96g-nemotron": ProvenPreset(
        name="1x-rtx5090-96g-nemotron",
        description="SIM 1x RTX 5090 (31.8 GiB cap) + sim-96 GB M5 Ultra (78 GiB cap, 25G+ TB5 NIC) — Nemotron-3-Super-120B (NVFP4, Native MTP)",
        model="nemotron-3-super-120b-nvfp4",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=21,
        context_tokens=45056,
        slots=4,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=115.3,
        measured_label="simulated 31.8 GiB VRAM cap on RTX PRO 6000 + sim-96 GB M5 Ultra (78 GiB cap, K=21, Native MTP, 25G+ TB5 NIC, C=1 pooled)",
        receipt="benchmarks/receipts/nemotron3_super_nvfp4_sim5090_m5ultra96.json",
    ),
    "2x-rtx5090-96g-nemotron": ProvenPreset(
        name="2x-rtx5090-96g-nemotron",
        description="SIM 2x RTX 5090 (31.8 GiB/GPU cap) + sim-96 GB M5 Ultra (78 GiB cap, 25G+ TB5 NIC) — Nemotron-3-Super-120B (NVFP4, asym-TP2, Native MTP)",
        model="nemotron-3-super-120b-nvfp4",
        gpus=2,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=33,
        rank1_local_layers=61,
        context_tokens=45056,
        slots=8,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=141.5,
        measured_label="simulated 31.8 GiB/GPU VRAM cap on 2x RTX PRO 6000 + sim-96 GB M5 Ultra (asym-TP2 K0=33/K1=61, Native MTP, 25G+ TB5 NIC, C=1 pooled)",
        receipt="benchmarks/receipts/nemotron3_super_nvfp4_sim2x5090_m5ultra96.json",
    ),
    "1x-rtx5090-48g-qwen4-fp8": ProvenPreset(
        name="1x-rtx5090-48g-qwen4-fp8",
        description="SIM 1x RTX 5090 (31.8 GiB cap) + Real 48 GB M4 Pro (2.5 GbE, K=21) — Qwen4-35B-A3B (Official FP8, MTP-1, Host-RAM PLE)",
        model="qwen4-35b-fp8",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=48.0,
        local_layers=21,
        context_tokens=36864,
        slots=4,
        measured_tok_s=97.9,
        measured_label="simulated 31.8 GiB VRAM cap on RTX PRO 6000 + Real 48 GB M4 Pro (2.5 GbE, 14.5 GiB wired, K=21, MTP-1, Host-RAM PLE, C=1 pooled)",
        receipt="benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json",
        gpu_sku="nvidia_rtx_pro_6000_maxq",
        mac_sku="apple_m4_pro_20c",
        link_class="2.5gbe",
    ),
    "1x-rtx6000-512g-qwen4-bf16-2x1m": ProvenPreset(
        name="1x-rtx6000-512g-qwen4-bf16-2x1m",
        description="1x RTX PRO 6000 (96 GiB) + sim-96 GB M5 Ultra (78G cap, 25G+ TB5 NIC) — Qwen4-35B-A3B (Official Lossless BF16, Growing Paged KV 4x 491K, MTP-1)",
        model="qwen4-35b-bf16",
        gpus=1,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=32,
        context_tokens=491520,
        slots=4,
        kv_pool_tokens=1130752,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=154.9,
        measured_label="measured C=1 pooled (1x RTX PRO 6000 + sim-96 GB M5 Ultra, 78G cap, 12.2 GiB wired, 25G+ TB5 NIC, K=32, Growing Paged KV 4x 491K ctx, MTP-1)",
        receipt="benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json",
    ),
    "2x-rtx6000-512g-ergo-k16": ProvenPreset(
        name="2x-rtx6000-512g-ergo-k16",
        description="2x RTX PRO 6000 (192 GiB, TP=2, K=16) + 1x 512 GB M5 Ultra (100 GbE, 131K paged KV) — Amazon Ergo 1.1T (MXFP4 + Ergo-dspark)",
        model="ergo-1.1t-mxfp4",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=16,
        context_tokens=131072,
        slots=8,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=36.8,
        measured_label="measured C=1 pooled (2x RTX PRO 6000 TP=2 K=16 + 1x 512 GB M5 Ultra, 100 GbE, Ergo-dspark)",
        receipt="benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json",
    ),
    "2x-rtx6000-2x512g-ergo-k9-1m": ProvenPreset(
        name="2x-rtx6000-2x512g-ergo-k9-1m",
        description="2x RTX PRO 6000 (192 GiB, TP=2, K=9) + 2x 512 GB M5 Ultra (4x TB5 RDMA EP=2, 100 GbE, 1M paged KV) — Amazon Ergo 1.1T (MXFP4 + Ergo-dspark)",
        model="ergo-1.1t-mxfp4",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=9,
        context_tokens=1048576,
        slots=8,
        mac_count=2,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=41.3,
        measured_label="measured C=1 pooled (2x RTX PRO 6000 TP=2 K=9 + 2x 512 GB M5 Ultra 4x TB5 RDMA EP=2, 100 GbE, 1M paged KV, Ergo-dspark)",
        receipt="benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json",
    ),
    "1x-rtx5090-256g-hy4-flash": ProvenPreset(
        name="1x-rtx5090-256g-hy4-flash",
        description="SIM 1x RTX 5090 (31.8 GiB cap, K=4) + sim-256 GB M5 Ultra (215G cap, 100 GbE, PCIe NVMe Engram) — Tencent/Hy4-flash (FP8-B128 + DFly2)",
        model="hy4-flash-fp8",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=256.0,
        local_layers=4,
        context_tokens=40960,
        slots=8,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        engram_offload="nvme",
        measured_tok_s=46.5,
        measured_label="measured C=1 pooled (SIM 1x RTX 5090 31.8G cap K=4 + sim-256 GB M5 Ultra, 100 GbE, PCIe NVMe Engram, DFly2)",
        receipt="benchmarks/receipts/hy4_flash_fp8_sim5090_m5ultra256.json",
    ),
    "1x-rtx6000-128g-hy4-flash": ProvenPreset(
        name="1x-rtx6000-128g-hy4-flash",
        description="1x RTX PRO 6000 (96 GiB, K=22) + 128 GB M5 Max (2.5 GbE, PCIe NVMe Engram) — Tencent/Hy4-flash (FP8-B128 + DFly2)",
        model="hy4-flash-fp8",
        gpus=1,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=128.0,
        local_layers=22,
        context_tokens=40960,
        slots=8,
        link_topology="single_10gbe",
        link_class="2.5gbe",
        engram_offload="nvme",
        measured_tok_s=52.9,
        measured_label="measured C=1 pooled (1x RTX PRO 6000 K=22 + 128 GB M5 Max, 2.5 GbE, PCIe NVMe Engram, DFly2)",
        receipt="benchmarks/receipts/hy4_flash_fp8_1x6000_m5max128.json",
    ),
    "1x-rtx5090-512g-glm53-flash": ProvenPreset(
        name="1x-rtx5090-512g-glm53-flash",
        description="SIM 1x RTX 5090 (31.8 GiB cap, K=3) + 512 GB M5 Ultra (100 GbE) — zai-org/GLM-5.3-Flash (FP8-B128 + DFlash2)",
        model="glm-5.3-flash-fp8",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=3,
        context_tokens=40960,
        slots=8,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=57.7,
        measured_label="measured C=1 pooled (SIM 1x RTX 5090 31.8G cap K=3 + 512 GB M5 Ultra, 100 GbE, DFlash2)",
        receipt="benchmarks/receipts/glm53_flash_fp8_sim5090_m5ultra512.json",
    ),
    "1x-rtx6000-512g-glm53-flash": ProvenPreset(
        name="1x-rtx6000-512g-glm53-flash",
        description="1x RTX PRO 6000 (96 GiB, K=12) + 512 GB M5 Ultra (100 GbE) — zai-org/GLM-5.3-Flash (FP8-B128 + DFlash2)",
        model="glm-5.3-flash-fp8",
        gpus=1,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=12,
        context_tokens=40960,
        slots=8,
        link_topology="single_100gbe",
        link_class="tb5_pcie_100gbe",
        measured_tok_s=70.3,
        measured_label="measured C=1 pooled (1x RTX PRO 6000 K=12 + 512 GB M5 Ultra, 100 GbE, DFlash2)",
        receipt="benchmarks/receipts/glm53_flash_fp8_1x6000_m5ultra512.json",
    ),
}


def mac_wired_cap_gib(mac_ram_gib: float) -> float:
    """Safe macOS wired Metal cap keeping 0 MB swap."""
    if mac_ram_gib >= 500.0:
        return 440.0
    if mac_ram_gib >= 250.0:
        return 215.0
    if mac_ram_gib >= 190.0:
        return 162.0
    if mac_ram_gib >= 120.0:
        return 104.0
    if mac_ram_gib >= 90.0:
        return 78.0
    if mac_ram_gib >= 60.0:
        return 48.0
    return max(8.0, round(mac_ram_gib * 0.78, 1))


def _match_exact_preset(
    slug: str,
    gpus: int,
    total_vram_gib: float,
    gpu_arch: str,
    mac_ram_gib: float,
    local_layers: int,
    rank1_local_layers: int,
    preset: ProvenPreset | None,
    *,
    mac_count: int = 1,
    link_topology: str = "single_10gbe",
    engram_offload: str = "auto",
    active_presets: dict[str, ProvenPreset] | None = None,
) -> ProvenPreset | None:
    """Return a receipt-backed preset ONLY on an exact hardware + split match."""
    pool = active_presets if active_presets is not None else PROVEN_PRESETS
    candidates = [preset] if preset is not None else list(pool.values())

    def _base_match(p: ProvenPreset) -> bool:
        if not p.receipt or not (REPO_ROOT / p.receipt).is_file():
            return False
        p_k1 = p.rank1_local_layers if p.rank1_local_layers is not None else p.local_layers
        engram_ok = (
            engram_offload == "auto"
            or p.engram_offload == "auto"
            or p.engram_offload == engram_offload
        )
        single_links = ("single_10gbe", "single_25gbe", "single_100gbe")
        topo_ok = (p.link_topology == link_topology) or (
            preset is None
            and link_topology == "single_10gbe"
            and p.link_topology in single_links
        )
        return (
            p.model == slug
            and p.gpus == gpus
            and abs((p.gpus * p.vram_per_gpu_gib) - total_vram_gib) < 0.5
            and p.gpu_arch == gpu_arch
            and p.mac_count == mac_count
            and topo_ok
            and engram_ok
            and p.local_layers == local_layers
            and p_k1 == rank1_local_layers
        )

    # 1. Prefer exact Mac RAM tier match first
    for p in candidates:
        if p is not None and _base_match(p) and abs(p.mac_ram_gib - mac_ram_gib) < 0.5:
            return p

    # 2. For M5 Ultra identical-bus tiers (96 / 256 / 512 GB only — never 128 GB M5 Max),
    # allow higher-RAM M5 Ultra Macs to match a verified lower-cap M5 Ultra receipt
    # when the user did not request a different explicit preset.
    ultra_tiers = (96.0, 256.0, 512.0)
    if preset is None and any(abs(mac_ram_gib - t) < 0.5 for t in ultra_tiers):
        compat = [
            p for p in candidates
            if p is not None
            and _base_match(p)
            and p.mac_ram_gib <= mac_ram_gib
            and any(abs(p.mac_ram_gib - t) < 0.5 for t in ultra_tiers)
        ]
        if compat:
            compat.sort(key=lambda p: (p.mac_ram_gib, p.measured_tok_s), reverse=True)
            return compat[0]
    return None


def compute_split(
    model: dict[str, Any],
    *,
    total_vram_gib: float,
    gpus: int,
    gpu_arch: str,
    mac_ram_gib: float,
    mac_count: int = 1,
    link_topology: str = "single_10gbe",
    engram_offload: str = "auto",
    context_tokens: int | None = None,
    slots: int | None = None,
    kv_pool_tokens: int | None = None,
    requested_k: int | None = None,
    requested_rank1_k: int | None = None,
    preset: ProvenPreset | None = None,
    active_presets: dict[str, ProvenPreset] | None = None,
) -> dict[str, Any]:
    """Compute exact layer split and memory placement for one model on given hardware."""
    backbone_layers = model_backbone_layers(model)
    moe_indices = model_moe_layer_indices(model)
    total_moe = len(moe_indices)
    per_layer = float(model["per_layer_gib"])
    base_coord = float(model["base_coord_gib"])
    preset_for_model = preset if (preset is not None and preset.model == model["slug"]) else None
    ctx = int(
        context_tokens
        if context_tokens is not None
        else (preset_for_model.context_tokens if preset_for_model and preset_for_model.context_tokens else model.get("default_context", 131072))
    )
    n_slots = int(
        slots
        if slots is not None
        else (preset_for_model.slots if preset_for_model and preset_for_model.slots else model.get("default_slots", 4))
    )
    drafter = model.get("drafter") or model.get("bundled_drafter")
    if isinstance(drafter, dict):
        drafter_w = float(drafter.get("gib", 0.0))
        ws_fixed = float(SOLVER_PRIORS.get("drafter_ws_fixed_frac", 0.55))
        drafter_ws = float(drafter.get("workspace_gib", 0.0)) * (ws_fixed + (1.0 - ws_fixed) * (max(1, n_slots) / 8.0))
        if gpus >= 2 and bool(drafter.get("tp_sharded", False)):
            drafter_ws = max(0.0, drafter_ws - float(SOLVER_PRIORS["asym_tp_rank0_comm_gib"]))
        drafter_gib = drafter_w + drafter_ws
    else:
        drafter_gib = 0.0
    engram_gib = float(model.get("engram_gib", 0.0))
    kv_per_131k = float(model.get("kv_gib_per_131k_slot", 1.5))
    kv_bytes_per_tok = kv_per_131k * float(1024 ** 3) / 131072.0
    kv_replicated_mult = float(gpus) if str(model.get("kv_cache") or "").lower().startswith("mla") else 1.0
    eff_pool_toks = kv_pool_tokens if kv_pool_tokens is not None else model.get("kv_pool_tokens")
    is_paged_kv = (
        bool(model.get("paged_kv", False))
        or (str(model.get("kv_cache") or "").lower() == "paged")
        or (eff_pool_toks is not None)
    )
    kv_budget = compute_kv_budget_gib(
        kv_bytes_per_tok,
        n_slots,
        ctx,
        paged_kv=is_paged_kv,
        kv_pool_tokens=int(eff_pool_toks) if eff_pool_toks is not None else None,
        kv_replicated_mult=kv_replicated_mult,
    )
    kv_gib = round(float(kv_budget["kv_total_gib"]), 2)

    # Reserve principled per-GPU CUDA safety margin + per-slot activation scratch
    # (unified with AfdTopologyAdapter.rank_safety_margin_gib and SOLVER_PRIORS, capped at 4 GiB/GPU).
    per_gpu_vram = total_vram_gib / float(max(1, gpus))
    margin_frac = float(SOLVER_PRIORS["cuda_margin_frac"])
    per_gpu_margin = max(float(SOLVER_PRIORS["cuda_margin_gib"]), margin_frac * per_gpu_vram)
    slot_scratch = float(SOLVER_PRIORS["cuda_runtime_scratch_per_slot_gib"]) * max(1, n_slots)
    vram_headroom = min(4.0 * gpus, round(gpus * (per_gpu_margin + slot_scratch), 2))
    usable_vram = round(max(0.0, total_vram_gib - vram_headroom), 2)
    wired_cap = mac_wired_cap_gib(mac_ram_gib)
    caps_model = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    ep2_supported = bool(caps_model.get("supports_ep2")) or (model["slug"] in EP2_SUPPORTED_MODELS)
    mac_count_unsupported = (mac_count > 1 and not ep2_supported)
    dual_topo_unsupported = (link_topology in DUAL_LINK_TOPOLOGIES and (mac_count < 2 or not ep2_supported))
    supported_arches = [str(a) for a in (model.get("cuda_targets") or [])]
    arch_unsupported = bool(supported_arches) and gpu_arch not in supported_arches
    eff_mac_count = max(1, min(2, int(mac_count)))
    mac_per_layer = float(model.get("mac_per_layer_gib", per_layer))
    per_layer_per_mac = mac_per_layer / float(eff_mac_count)

    # Max local MoE layers that fit in usable GPU VRAM
    vram_avail_for_layers = usable_vram - base_coord - drafter_gib - kv_gib
    if vram_avail_for_layers < 0 and isinstance(drafter, dict) and not bool(drafter.get("bundled", True)):
        # Optional external drafter exceeds VRAM floor on small GPUs (e.g. 32 GiB); plan undrafted cleanly.
        drafter_gib = 0.0
        drafter = None
        vram_avail_for_layers = usable_vram - base_coord - kv_gib
    if vram_avail_for_layers < 0:
        max_local_moe_vram = -1
    else:
        max_local_moe_vram = min(total_moe - 1, int(math.floor(vram_avail_for_layers / per_layer)))

    # Min local MoE layers needed so remote MoE layers fit in each Mac's wired RAM (EP=2 halves per-Mac experts!)
    mac_scratch_eff = mac_feasibility_scratch_gib()
    mac_avail_for_layers = wired_cap - mac_scratch_eff
    max_remote_moe_mac = int(math.floor(max(0.0, mac_avail_for_layers) / per_layer_per_mac))
    min_local_moe_mac = max(0, total_moe - max_remote_moe_mac)

    # Convert MoE bounds to backbone layer cutoffs and intersect with engine-supported [min_k, max_k]
    min_model_k, max_model_k = model_local_layer_bounds(model)
    min_k_backbone = max(min_model_k, backbone_cutoff_for_local_moe_count(model, min_local_moe_mac))
    max_k_backbone = (
        -1
        if max_local_moe_vram < 0
        else min(
            max_model_k,
            backbone_cutoff_for_local_moe_count(model, max_local_moe_vram),
        )
    )

    if requested_k is not None:
        k0 = int(requested_k)
    elif preset_for_model is not None:
        k0 = preset_for_model.local_layers
        if (
            (context_tokens is not None or slots is not None)
            and max_k_backbone >= min_k_backbone >= 0
            and k0 > max_k_backbone
        ):
            k0 = max_k_backbone
    else:
        if max_k_backbone >= min_k_backbone >= 0 and max_local_moe_vram >= min_local_moe_mac and max_local_moe_vram >= 0:
            default_k = int(model.get("default_local_layers", min_k_backbone))
            if model["slug"] == "ergo-1.1t-mxfp4" and total_vram_gib >= 240.0:
                default_k = 19
            default_stats = model_layer_stats(model, default_k)
            if (
                min_k_backbone <= default_k <= max_k_backbone
                and min_local_moe_mac <= default_stats["local_moe_layers"] <= max_local_moe_vram
                and default_stats["remote_moe_layers"] >= 1
            ):
                k0 = default_k
            else:
                k0 = max(min_k_backbone, min(max_k_backbone, default_k))
        else:
            k0 = max(min_model_k, min(max_model_k, max_k_backbone))

    if requested_rank1_k is not None:
        k1 = int(requested_rank1_k)
    elif requested_k is None and preset_for_model is not None and preset_for_model.rank1_local_layers is not None:
        k1 = preset_for_model.rank1_local_layers
    else:
        k1 = k0

    rank1_unsupported_model = requested_rank1_k is not None and model["slug"] != "nemotron-3-super-120b-nvfp4"
    rank1_needs_2gpu = (requested_rank1_k is not None or k1 > k0) and gpus < 2
    rank1_order_invalid = k1 < k0

    stats = model_layer_stats(model, k0, k0 if rank1_order_invalid else k1)
    remote_start = stats["remote_start_layer"]
    local_moe = stats["local_moe_layers"]
    remote_moe = stats["remote_moe_layers"]

    supports_mask = model_supports_layer_mask(model)
    is_sparse_moe = len(model_moe_layer_indices(model)) < backbone_layers
    local_layer_mask_str: str | None = None
    if supports_mask and not is_sparse_moe:
        costs = model_layer_costs(model)
        total_routed_gib = sum(costs)
        # Re-select K using exact non-uniform per-layer costs (e.g. MXFP8 + looped core)
        if requested_k is None and preset_for_model is None:
            feasible_ks: list[int] = []
            for cand_k in range(min_model_k, max_model_k + 1):
                c_idx = select_local_layers(model, cand_k)
                c_loc_gib = sum(costs[i] for i in c_idx)
                c_rem_gib = total_routed_gib - c_loc_gib
                c_gpu = round(base_coord + drafter_gib + c_loc_gib + kv_gib, 2)
                c_mac = round((c_rem_gib / float(eff_mac_count)) + mac_scratch_eff, 2)
                if c_gpu <= usable_vram + 0.05 and c_mac <= wired_cap + 0.05 and (backbone_layers - cand_k) >= 1:
                    feasible_ks.append(cand_k)
            if feasible_ks:
                default_k = int(model.get("default_local_layers", feasible_ks[0]))
                k0 = min(feasible_ks, key=lambda x: abs(x - default_k))
                k1 = k0
                min_k_backbone = feasible_ks[0]
                max_k_backbone = feasible_ks[-1]
        sel_indices = select_local_layers(model, k0)
        local_moe = len(sel_indices)
        remote_moe = backbone_layers - local_moe
        local_layer_mask_str = format_layer_mask_ranges(sel_indices) if sel_indices else None
        local_gib = sum(costs[i] for i in sel_indices)
        remote_gib = total_routed_gib - local_gib
        gpu_weights_gib = round(base_coord + drafter_gib + local_gib, 2)
        gpu_total_gib = round(gpu_weights_gib + kv_gib, 2)
        mac_weights_gib = round(remote_gib / float(eff_mac_count), 2)
        mac_total_gib = round(mac_weights_gib + mac_scratch_eff, 2)
    else:
        gpu_weights_gib = round(base_coord + drafter_gib + local_moe * per_layer, 2)
        gpu_total_gib = round(gpu_weights_gib + kv_gib, 2)
        mac_weights_gib = round(remote_moe * per_layer_per_mac, 2)
        mac_total_gib = round(mac_weights_gib + mac_scratch_eff, 2)

    # Engram host-RAM truth: auto pins L1+L14 (188.8 GiB) in RAM on >= 220 GiB hosts,
    # or streams BOTH L1+L14 via 24-thread async-NVMe pread (<= 8 GiB RSS) on low-RAM hosts.
    if engram_gib > 0.0:
        engram_layers_lbl = "L1/L11/L21/L31" if str(model.get("slug") or "").startswith("hy4-") else "L1 + L14"
        if engram_offload == "nvme":
            engram_host_ram_gib = 0.0
            engram_note = (
                f"Async-NVMe offload for {engram_layers_lbl} (`--engram-offload nvme` / `AFD_ENGRAM_OFFLOAD=nvme`, "
                "0 GiB Engram mmap, <= 8 GiB total RTX host RAM)."
            )
        elif engram_offload == "l14_nvme":
            engram_host_ram_gib = round(engram_gib / 2.0, 1)
            engram_note = (
                f"Hybrid Engram offload (`--engram-offload l14_nvme`): L1 pinned in RAM (~{engram_host_ram_gib:.1f} GiB), "
                "L14 streamed asynchronously from NVMe (>= 128 GB GPU-host RAM)."
            )
        else:
            engram_host_ram_gib = round(engram_gib, 1)
            engram_note = (
                f"Host-RAM mmap ({engram_gib:.1f} GiB resident on >= 256 GB GPU-host RAM; "
                f"`--engram-offload auto` automatically uses {engram_layers_lbl} async-NVMe <= 8 GiB RSS on < 220 GB hosts, "
                "or pass `--engram-offload nvme` explicitly)."
            )
    else:
        engram_host_ram_gib = 0.0
        engram_note = ""

    fits = (
        not arch_unsupported
        and not rank1_unsupported_model
        and not rank1_needs_2gpu
        and not rank1_order_invalid
        and not mac_count_unsupported
        and not dual_topo_unsupported
        and min_model_k <= k0 <= k1 <= max_model_k
        and k1 < backbone_layers
        and remote_moe >= 1
        and (model["slug"] not in SINGLE_GPU_ONLY_SLUGS or gpus == 1)
        and (model["slug"] == "nemotron-3-super-120b-nvfp4" or k1 == k0)
        and gpu_total_gib <= usable_vram + 0.05
        and mac_total_gib <= wired_cap + 0.05
    )

    # Preserve the legacy preset reference. PlanDecision verifies each requested metric separately.
    matched_preset = _match_exact_preset(
        model["slug"],
        gpus,
        total_vram_gib,
        gpu_arch,
        mac_ram_gib,
        k0,
        k1,
        preset_for_model,
        mac_count=eff_mac_count,
        link_topology=link_topology,
        engram_offload=engram_offload,
        active_presets=active_presets,
    )
    if matched_preset is not None and (REPO_ROOT / matched_preset.receipt).is_file():
        ctx_ok = matched_preset.context_tokens is None or ctx <= matched_preset.context_tokens
        slots_ok = matched_preset.slots is None or n_slots <= matched_preset.slots
        if ctx_ok and slots_ok:
            perf: dict[str, Any] = {
                "source": "measured",
                "tok_s": matched_preset.measured_tok_s,
                "label": matched_preset.measured_label,
                "receipt": matched_preset.receipt,
            }
        else:
            perf = {
                "source": "estimated",
                "tok_s": None,
                "label": (
                    f"estimated ({n_slots}x {ctx // 1024}K exceeds receipt's measured "
                    f"{matched_preset.slots}x {(matched_preset.context_tokens or 0) // 1024}K envelope; "
                    f"run bench/run_bench.py after launch)"
                ),
                "receipt": matched_preset.receipt,
            }
    else:
        perf = {
            "source": "unmeasured",
            "tok_s": None,
            "label": "unmeasured on this hardware (run bench/run_bench.py after launch)",
            "receipt": None,
        }

    slug = model["slug"]
    caps = model.get("capabilities") if isinstance(model.get("capabilities"), dict) else {}
    prepared_layout = str(caps.get("prepared_gpu_layout") or "")
    default_gpus = int(caps.get("default_gpus") or 1)
    mac_dir = f"~/models/{slug}-mac"
    gpu_dir = f"/srv/models/{slug}-gpu"
    default_port = int(caps.get("default_worker_port") or (29951 if slug == "minimax-m3-nvfp4" else DEFAULT_WORKER_PORT))
    gpus_flag = f" --gpus {gpus}" if (gpus > 1 or (default_gpus > 1 and gpus == 1)) else ""
    rank1_flag = f" --rank1-local-layers {k1}" if k1 > k0 else ""
    has_ext_drafter = isinstance(drafter, dict) and not bool(drafter.get("bundled", False)) and bool(drafter.get("repo"))
    drafter_dir = f"/srv/models/{slug}-drafter"
    drafter_flag = f" --drafter {drafter_dir}" if has_ext_drafter else ""
    engram_flag = f" --engram-offload {engram_offload}" if (engram_gib > 0.0 and engram_offload != "auto") else ""
    serve_weights_dir = f"{gpu_dir}-prepared" if (prepared_layout in ("dsv41", "ergo") or slug in ("deepseek-v41-flash", "ergo-1.1t-mxfp4")) else gpu_dir
    mac_worker_r0_dir = f"{mac_dir}-r0" if slug == "ergo-1.1t-mxfp4" else mac_dir
    mac_worker_r1_dir = f"{mac_dir}-r1" if slug == "ergo-1.1t-mxfp4" else mac_dir
    mac_worker_single_dir = f"{mac_dir}-prepared" if slug == "ergo-1.1t-mxfp4" else mac_dir

    layer_spec_flag = (
        f"--local-layer-mask {local_layer_mask_str}"
        if local_layer_mask_str
        else f"--local-layers {k0}{rank1_flag}"
    )
    dl_layer_flag = (
        f"--local-layer-mask {local_layer_mask_str}"
        if local_layer_mask_str
        else f"--local-layers {remote_start}"
    )

    if eff_mac_count == 2:
        if link_topology in DUAL_LINK_TOPOLOGIES:
            mac_worker_r0 = (
                f"./hybridafd worker --model {slug} --weights {mac_worker_r0_dir} {layer_spec_flag}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 0 --link-topology {link_topology}"
            )
            mac_worker_r1 = (
                f"./hybridafd worker --model {slug} --weights {mac_worker_r1_dir} {layer_spec_flag}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 1 --link-topology {link_topology}"
            )
            serve_topo_flags = f" --link-topology {link_topology} --worker-peer1 <RANK1_MAC_IP>:{default_port}"
        else:
            ep_tr_flag = (
                " --ep-transport tcp"
                if (matched_preset is not None and matched_preset.ep_transport == "tcp")
                else ""
            )
            mac_worker_r0 = (
                f"./hybridafd worker --model {slug} --weights {mac_worker_r0_dir} {layer_spec_flag}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 0{ep_tr_flag} --rdma-peer <RANK1_MAC_IP>"
            )
            mac_worker_r1 = (
                f"./hybridafd worker --model {slug} --weights {mac_worker_r1_dir} {layer_spec_flag}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 1{ep_tr_flag}"
            )
            serve_topo_flags = ""
        commands: dict[str, str] = {
            "mac_download": f"./hybridafd download --model {slug} --role mac {dl_layer_flag} --dir {mac_dir}",
            "mac_worker": mac_worker_r0,
            "mac_worker_rank0": mac_worker_r0,
            "mac_worker_rank1": mac_worker_r1,
            "gpu_download": f"./hybridafd download --model {slug} --role gpu {dl_layer_flag} --dir {gpu_dir}",
            "gpu_serve": (
                f"./hybridafd serve --model {slug} --weights {serve_weights_dir} {layer_spec_flag}{gpus_flag}"
                f"{drafter_flag}{engram_flag} --worker <RANK0_MAC_IP>:{default_port}{serve_topo_flags}"
            ),
        }
    else:
        commands = {
            "mac_download": f"./hybridafd download --model {slug} --role mac {dl_layer_flag} --dir {mac_dir}",
            "mac_worker": f"./hybridafd worker --model {slug} --weights {mac_worker_single_dir} {layer_spec_flag}{gpus_flag} --port {default_port}",
            "gpu_download": f"./hybridafd download --model {slug} --role gpu {dl_layer_flag} --dir {gpu_dir}",
            "gpu_serve": (
                f"./hybridafd serve --model {slug} --weights {serve_weights_dir} {layer_spec_flag}{gpus_flag}"
                f"{drafter_flag}{engram_flag} --worker <MAC_LAN_IP>:{default_port}"
            ),
        }
    if prepared_layout == "dsv41" or slug == "deepseek-v41-flash":
        commands["gpu_prepare"] = (
            f"python3 slicer/prepare_dsv41_gpu.py --src {gpu_dir} --dst {serve_weights_dir} --local-layers {k0} --pack-engram"
        )
    elif prepared_layout == "ergo" or slug == "ergo-1.1t-mxfp4":
        commands["gpu_prepare"] = (
            f"python3 slicer/prepare_ergo.py --src {gpu_dir} --out {serve_weights_dir} --role gpu "
            f"--start-layer {remote_start} --dspark-dir {drafter_dir}"
        )
        if eff_mac_count == 2:
            commands["mac_prepare_rank0"] = (
                f"python3 slicer/prepare_ergo.py --src {mac_dir} --out {mac_dir}-r0 --role mac "
                f"--start-layer {remote_start} --ep-world 2 --ep-rank 0"
            )
            commands["mac_prepare_rank1"] = (
                f"python3 slicer/prepare_ergo.py --src {mac_dir} --out {mac_dir}-r1 --role mac "
                f"--start-layer {remote_start} --ep-world 2 --ep-rank 1"
            )
        else:
            commands["mac_prepare"] = (
                f"python3 slicer/prepare_ergo.py --src {mac_dir} --out {mac_dir}-prepared --role mac "
                f"--start-layer {remote_start} --ep-world 1 --ep-rank 0"
            )
    if has_ext_drafter:
        commands["drafter_download"] = f"hf download {drafter['repo']} --local-dir {drafter_dir}"

    reason = None
    rejection = None
    if not fits:
        rejection = "unsupported"
        if arch_unsupported:
            rejection = "unsupported_arch"
            reason = f"{model['slug']} supports CUDA target(s) {supported_arches}, but GPU arch is '{gpu_arch}'."
        elif mac_count_unsupported:
            reason = f"--mac-count 2 (EP=2) is not supported for {model['slug']}."
        elif dual_topo_unsupported:
            reason = f"--link-topology {link_topology} requires --mac-count 2 and an EP=2-capable model (got {model['slug']})."
        elif model["slug"] in SINGLE_GPU_ONLY_SLUGS and gpus > 1:
            reason = f"{model['slug']} runs on 1 CUDA GPU (--gpus 1); tensor-parallel ranks are not supported for this model."
        elif rank1_unsupported_model or (k1 > k0 and model["slug"] != "nemotron-3-super-120b-nvfp4"):
            rejection = "rank1_unsupported"
            reason = f"--rank1-local-layers is not supported for {model['slug']}."
        elif rank1_needs_2gpu:
            rejection = "rank1_requires_tp"
            reason = "--rank1-local-layers requires 2 local GPUs (--gpus 2)."
        elif rank1_order_invalid:
            rejection = "rank1_order"
            reason = f"--rank1-local-layers ({k1}) must be >= --local-layers ({k0})."
        elif not (min_model_k <= k0 <= k1 <= max_model_k):
            rejection = "layer_bounds"
            reason = (
                f"{model['slug']} engine requires --local-layers in [{min_model_k}, {max_model_k}] "
                f"(got K0={k0}, K1={k1})."
            )
        elif gpu_total_gib > usable_vram + 0.05:
            rejection = "memory_gpu"
            reason = (
                f"GPU VRAM {total_vram_gib:.0f} GiB (usable {usable_vram:.1f} GiB) cannot fit "
                f"base+KV ({base_coord + drafter_gib + kv_gib:.1f} GiB) + {local_moe} local MoE layers ({gpu_total_gib:.1f} GiB)."
            )
        elif mac_total_gib > wired_cap + 0.05:
            rejection = "memory_mac"
            reason = f"Mac wired RAM cap {wired_cap:.0f} GiB cannot hold {remote_moe} remote MoE layers ({mac_total_gib:.1f} GiB/Mac)."
        else:
            rejection = "no_split"
            reason = f"No feasible backbone layer split K in [{min_k_backbone}, {max_k_backbone}]."

    graph_for_wire = catalog_to_layer_graph(model)
    wire_budget = compute_wire_bytes_per_token(
        graph_for_wire,
        remote_moe,
        link_topology=link_topology,
        wire_format="bf16",
        b_rows=1.0,
    )

    return {
        "model": slug,
        "name": model["name"],
        "quant": model["quant"],
        "wire_format": "bf16",
        "fits": fits,
        "reason": reason,
        **({"placement_rejection": rejection} if rejection else {}),
        "hardware": {
            "gpus": gpus,
            "total_vram_gib": total_vram_gib,
            "usable_vram_gib": usable_vram,
            "gpu_arch": gpu_arch,
            "mac_count": eff_mac_count,
            "mac_ram_gib": mac_ram_gib,
            "mac_wired_cap_gib": wired_cap,
            "link_topology": link_topology,
            "ep_transport": (
                None if eff_mac_count < 2 else "striped" if link_topology in DUAL_LINK_TOPOLOGIES
                else matched_preset.ep_transport if matched_preset else "rdma"
            ),
        },
        "split": {
            "backbone_layers": backbone_layers,
            "total_layers": total_moe,
            "local_layers": k0,
            "local_layer_mask": local_layer_mask_str,
            "rank1_local_layers": k1 if k1 > k0 else None,
            "remote_start_layer": remote_start,
            "local_moe_layers": local_moe,
            "remote_layers": remote_moe,
            "feasible_k_range": [min_k_backbone, max_k_backbone] if max_k_backbone >= min_k_backbone else [],
            "gpu_weights_gib": gpu_weights_gib,
            "kv_cache_gib": kv_gib,
            "kv_budget_mode": kv_budget["kv_budget_mode"],
            "kv_pool_tokens": kv_budget["kv_pool_tokens"],
            "wire_bytes_per_token": wire_budget["wire_bytes_per_token"],
            "wire_bytes_per_layer_per_token": wire_budget["wire_bytes_per_layer_per_token"],
            "mac_cb_overhead_us": round(resolve_mac_hop_overhead_us(SOLVER_PRIORS), 2),
            "gpu_total_gib": gpu_total_gib,
            "mac_weights_gib": mac_weights_gib,
            "mac_total_gib": mac_total_gib,
            "context_tokens": ctx,
            "slots": n_slots,
            "engram_offload": engram_offload if engram_gib > 0.0 else None,
            "engram_host_ram_gib": engram_host_ram_gib,
            "engram_note": engram_note,
        },
        "performance": perf,
        "commands": commands,
    }


def _active_presets(cat: Catalog, *, include_lab: bool = False) -> dict[str, ProvenPreset]:
    """Return presets whose model slug is active in catalog.json and whose receipt file exists."""
    models_by_slug = {str(m["slug"]): m for m in cat.public_models(include_lab=include_lab)}
    active: dict[str, ProvenPreset] = {}
    for name, p in PROVEN_PRESETS.items():
        m = models_by_slug.get(p.model)
        if m is None:
            continue
        if not p.receipt or not (REPO_ROOT / p.receipt).is_file():
            continue
        cat_receipts = m.get("measured_receipts")
        if isinstance(cat_receipts, list) and cat_receipts and p.receipt not in cat_receipts:
            continue
        active[name] = p
    return active


# Measured sm_121 unified-memory Linux host/process RSS at 4x36K (10.97 GiB -> rounded UP to 11.0 GiB).
# Applied strictly to sm_121 unified_cuda (usable_vram = 0.94 * total_ram omits Linux host RSS);
# macOS `mac_wired_cap_gib` already carves out OS/host RAM so Mac does not add this overhead.
UNIFIED_STANDALONE_HOST_RSS_GIB = 11.0


def compute_standalone_memory_budget(
    model: dict[str, Any],
    *,
    standalone_kind: str,
    total_mem_gib: float,
    is_unified_cuda: bool = False,
    requested_ple: str | None = None,
    eff_ctx: int,
    eff_slots: int,
    drafter_gib: float = 0.0,
    kv_pool_tokens: int | None = None,
) -> dict[str, Any]:
    """Single source of truth for standalone memory budgeting & PLE/Engram resolution across `plan` and `serve`."""
    total_gib = float(model["total_gib"])
    ple_gib = float(model.get("ple_gib") or 0.0)
    engram_gib = float(model.get("engram_gib") or 0.0)
    offloadable_gib = ple_gib + engram_gib
    active_weights_gib = round(total_gib - offloadable_gib, 1)
    kv_per_131k = float(model.get("kv_gib_per_131k_slot") or 2.56)
    kv_bytes_per_tok = kv_per_131k * float(1024 ** 3) / 131072.0
    eff_pool_toks = kv_pool_tokens if kv_pool_tokens is not None else model.get("kv_pool_tokens")
    kv_budget = compute_kv_budget_gib(
        kv_bytes_per_tok,
        eff_slots,
        eff_ctx,
        paged_kv=bool(model.get("paged_kv", False)),
        kv_pool_tokens=int(eff_pool_toks) if eff_pool_toks is not None else None,
    )
    kv_gib = round(float(kv_budget["kv_total_gib"]), 2)
    norm_ple = "rtx_ram" if requested_ple in ("ram", "rtx_ram") else (requested_ple or "auto")

    if standalone_kind == "mac":
        budget_gib = mac_wired_cap_gib(total_mem_gib) if total_mem_gib > 0.0 else 0.0
        min_floor_gib = float(model.get("standalone_mac_min_gib") or active_weights_gib)
        host_rss_overhead_gib = 0.0
        if norm_ple in ("rtx_ram", "nvme"):
            resolved_ple = norm_ple
        else:
            resolved_ple = (
                "rtx_ram"
                if budget_gib > 0.0 and (total_gib + kv_gib + drafter_gib + 4.0) <= budget_gib
                else "nvme"
            )
        weights_gib = total_gib if resolved_ple == "rtx_ram" else active_weights_gib
        # Default standalone Mac Engram LRU RAM cache (~17 GiB for 32M rows on >=384 GiB Macs)
        engram_cache_gib = 17.0 if (engram_gib > 0.0 and resolved_ple == "nvme" and total_mem_gib >= 384.0) else 0.0
        used_gib = round(weights_gib + kv_gib + drafter_gib + engram_cache_gib, 1)
        fits = budget_gib >= min_floor_gib and used_gib <= budget_gib
    else:
        engram_cache_gib = 0.0
        budget_gib = round(total_mem_gib * 0.94, 1) if total_mem_gib > 0.0 else 0.0
        min_floor_gib = float(model.get("standalone_gpu_min_gib") or (active_weights_gib + 4.0))
        host_rss_overhead_gib = UNIFIED_STANDALONE_HOST_RSS_GIB if is_unified_cuda else 0.0
        if norm_ple in ("rtx_ram", "nvme"):
            resolved_ple = norm_ple
        elif is_unified_cuda:
            resolved_ple = (
                "rtx_ram"
                if budget_gib > 0.0 and (total_gib + kv_gib + drafter_gib + host_rss_overhead_gib + 4.0) <= budget_gib
                else "nvme"
            )
        else:
            resolved_ple = "auto"
        weights_gib = total_gib if (is_unified_cuda and resolved_ple == "rtx_ram") else active_weights_gib
        used_gib = round(weights_gib + kv_gib + drafter_gib + host_rss_overhead_gib, 1)
        fits = total_mem_gib >= min_floor_gib and used_gib <= budget_gib

    return {
        "total_gib": total_gib,
        "ple_gib": ple_gib,
        "engram_gib": engram_gib,
        "engram_cache_gib": engram_cache_gib,
        "active_weights_gib": active_weights_gib,
        "weights_gib": weights_gib,
        "kv_gib": kv_gib,
        "kv_budget_mode": kv_budget["kv_budget_mode"],
        "kv_pool_tokens": kv_budget["kv_pool_tokens"],
        "drafter_gib": round(drafter_gib, 3),
        "host_rss_overhead_gib": host_rss_overhead_gib,
        "resolved_ple": resolved_ple,
        "budget_gib": budget_gib,
        "min_floor_gib": min_floor_gib,
        "used_gib": used_gib,
        "fits": fits,
    }


def compute_standalone_plan(
    model: dict[str, Any],
    *,
    standalone_kind: str,
    total_vram_gib: float = 0.0,
    gpu_arch: str = "sm_120",
    mac_ram_gib: float = 0.0,
    ple_offload: str = "auto",
    context_tokens: int | None = None,
    slots: int | None = None,
    catalog: Catalog | None = None,
) -> dict[str, Any]:
    """Pure offline single-machine standalone planner (1x CUDA GPU or 1x Apple Silicon Mac)."""
    slug = model["slug"]
    backbone_layers = model_backbone_layers(model)
    execution_topology = "standalone_mac" if standalone_kind == "mac" else "standalone_gpu"
    ctx = int(context_tokens if context_tokens is not None else model.get("default_context", 32768))
    sl = int(slots if slots is not None else model.get("default_slots", 4))

    cat_targets = (catalog.data.get("cuda_targets") or {}) if catalog is not None else {}
    is_unified_cuda = (
        standalone_kind == "gpu"
        and (cat_targets.get(gpu_arch) or {}).get("memory_type") == "unified_cuda"
    )

    if not bool(model.get("standalone_supported", False)):
        return {
            "model": slug,
            "name": model["name"],
            "execution_topology": execution_topology,
            "fits": False,
            "placement_rejection": "unsupported",
            "reason": f"{slug} does not support single-machine --standalone mode.",
        }

    mem = compute_standalone_memory_budget(
        model,
        standalone_kind=standalone_kind,
        total_mem_gib=mac_ram_gib if standalone_kind == "mac" else total_vram_gib,
        is_unified_cuda=is_unified_cuda,
        requested_ple=ple_offload,
        eff_ctx=ctx,
        eff_slots=sl,
        drafter_gib=0.0,
    )
    ple_gib = mem["ple_gib"]
    kv_gib = mem["kv_gib"]
    resolved_ple = mem["resolved_ple"]
    used_gib = mem["used_gib"]
    fits = mem["fits"]
    host_rss_overhead_gib = mem["host_rss_overhead_gib"]

    if standalone_kind == "mac":
        wired_cap = mem["budget_gib"]
        min_mac = mem["min_floor_gib"]
        reason = None if fits else (
            f"Mac wired cap ({wired_cap:.1f} GiB / {mac_ram_gib:.0f} GiB unified RAM) is below {slug} standalone requirement "
            f"(floor {min_mac:.1f} GiB, est {used_gib:.1f} GiB with ple={resolved_ple})."
        )
        memory_basis = "measured" if (slug == "qwen4-35b-bf16" and mac_ram_gib >= 512.0) else "estimated"
        hw = {
            "gpus": 0,
            "total_vram_gib": 0.0,
            "usable_vram_gib": 0.0,
            "gpu_arch": None,
            "mac_ram_gib": mac_ram_gib,
            "mac_count": 1,
            "mac_wired_cap_gib": wired_cap,
            "execution_topology": execution_topology,
        }
        ple_flag = f" --ple-offload {'ram' if resolved_ple == 'rtx_ram' else resolved_ple}" if ple_gib > 0 else ""
        cmds = {
            "standalone_download": f"./hybridafd download --model {slug} --role standalone --dir ./models/{slug}",
            "standalone_serve": f"./hybridafd serve --standalone --model {slug} --weights ./models/{slug}{ple_flag}",
        }
    else:
        usable_vram = mem["budget_gib"]
        min_gpu = mem["min_floor_gib"]
        reason = None if fits else (
            f"GPU VRAM ({total_vram_gib:.1f} GiB, usable {usable_vram:.1f} GiB) is below {slug} standalone floor "
            f"({min_gpu:.1f} GiB, est {used_gib:.1f} GiB); pair with an Apple Silicon Mac in split mode."
        )
        memory_basis = "estimated"
        hw = {
            "gpus": 1,
            "total_vram_gib": total_vram_gib,
            "usable_vram_gib": usable_vram,
            "gpu_arch": gpu_arch,
            "memory_type": "unified_cuda" if is_unified_cuda else "discrete_cuda",
            "mac_ram_gib": 0.0,
            "mac_count": 0,
            "mac_wired_cap_gib": 0.0,
            "execution_topology": execution_topology,
        }
        ple_flag = f" --ple-offload {'ram' if resolved_ple == 'rtx_ram' else resolved_ple}" if ple_gib > 0 and resolved_ple != "auto" else ""
        cmds = {
            "standalone_download": f"./hybridafd download --model {slug} --role standalone --dir ./models/{slug}",
            "standalone_serve": f"./hybridafd serve --standalone --model {slug} --weights ./models/{slug}{ple_flag}",
        }

    split_info: dict[str, Any] = {
        "local_layers": backbone_layers,
        "rank1_local_layers": None,
        "backbone_layers": backbone_layers,
        "total_layers": backbone_layers,
        "local_moe_layers": len(model_moe_layer_indices(model)),
        "remote_layers": 0,
        "gpu_weights_gib": 0.0 if standalone_kind == "mac" else mem["weights_gib"],
        "mac_weights_gib": mem["weights_gib"] if standalone_kind == "mac" else 0.0,
        "kv_cache_gib": kv_gib,
        "kv_budget_mode": mem["kv_budget_mode"],
        "kv_pool_tokens": mem["kv_pool_tokens"],
        "gpu_total_gib": 0.0 if standalone_kind == "mac" else used_gib,
        "mac_total_gib": used_gib if standalone_kind == "mac" else 0.0,
        "ple_offload": resolved_ple,
        "context_tokens": ctx,
        "slots": sl,
    }
    if standalone_kind == "gpu":
        split_info["host_rss_overhead_gib"] = host_rss_overhead_gib

    return {
        "model": slug,
        "name": model["name"],
        "execution_topology": execution_topology,
        "fits": fits,
        "reason": reason,
        **({"placement_rejection": "memory_" + standalone_kind} if not fits else {}),
        "memory_floor_gib": mem["min_floor_gib"],
        "memory_basis": memory_basis,
        "hardware": hw,
        "split": split_info,
        "performance": {
            "tok_s": None,
            "source": memory_basis,
            "label": f"standalone ({memory_basis}; default out-of-the-box MTP-1, opt-in DFlash2 via `download --role drafter`)",
        },
        "commands": cmds,
    }


def _lock_nodes(lock, *, gpu):
    roles = ("coordinator", "gpu", "cuda") if gpu else ("worker", "mac", "metal")
    return [node for node in lock["nodes"] if node["role"].lower() in roles]


def _load_plan_lockfile(lock_path_raw: str) -> dict[str, Any]:
    from fabrictune.schemas import validate_placement_plan
    raw = schema_bridge(read_document(lock_path_raw, "--lock"), direction="to_fabrictune")
    try:
        if validate_placement_plan(raw) or raw["adapter"] != AfdTopologyAdapter.name:
            raise ValueError("invalid placement plan")
        nodes = raw["nodes"]
        ids = {n["id"] for n in nodes}
        if len(ids) != len(nodes) or any(link[k] not in ids for link in raw["links"] for k in ("src", "dst")):
            raise ValueError("ambiguous lock topology")
        groups = {"gpu": [], "mac": []}
        for node in nodes:
            role = node["role"].lower()
            if role not in ("coordinator", "gpu", "cuda", "worker", "mac", "metal"):
                raise ValueError("invalid node role")
            kind = "gpu" if role in ("coordinator", "gpu", "cuda") else "mac"
            size = node["host"]["vram_or_ram_gib"]
            if type(size) not in (int, float) or not 0 < size <= 2**31:
                raise ValueError("invalid node capacity")
            if node.get("sku_id") is not None and not isinstance(node["sku_id"], str):
                raise ValueError("invalid node SKU")
            groups[kind].append((size, node.get("sku_id")))
            digest = node.get("tuning_digest") or {}
            entries = digest.get("entries", [])
            if not isinstance(entries, list):
                raise ValueError("invalid tuning entries")
            for entry in entries:
                for key in ("n_uniq", "pairs", "batch"):
                    value = entry.get(key, 1 if key == "batch" else None)
                    if type(value) is not int or not 0 < value <= 2**31:
                        raise ValueError("invalid tuning counts")
                duration = entry.get("tuned_us", entry.get("us"))
                if type(duration) not in (int, float) or not 0 < duration <= 2**31:
                    raise ValueError("invalid tuning duration")
            for source, fields in ((node["host"], ("host_ram_usable_gib",)),
                                   (digest, ("dram_floor_GB_s",)),
                                   (node.get("ceilings", {}), ("dram_floor_GB_s", "fp16_tflops", "bf16_tflops",
                                                              "fp8_tflops", "fp4_tflops"))):
                for field in fields:
                    value = source.get(field)
                    if value is not None and (type(value) not in (int, float) or not 0 < value <= 2**31):
                        raise ValueError("invalid host or ceiling")
        for group in groups.values():
            if len(group) not in (1, 2) or len(set(group)) != 1:
                raise ValueError("requires one or two equal-capacity nodes per role")
        for link in raw["links"]:
            if link["src"] == link["dst"]:
                raise ValueError("self-link")
            for key in ("rtt_p50_us", "bw_bidir_GB_s", "ep_peer_rtt_p50_us", "ep_peer_bw_GB_s"):
                value = link.get(key)
                if value is not None and (type(value) not in (int, float) or not 0 < value <= 2**31):
                    raise ValueError("invalid fabric value")
        if not raw["links"]:
            raise ValueError("missing link")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Invalid placement lockfile or node capacities.") from exc
    return raw


def _extract_active_c1_from_prediction(pred: dict[str, Any] | None) -> tuple[float, float]:
    if not isinstance(pred, dict):
        return 0.0, 25.0
    dc1 = pred.get("decode_c1") or {}
    spec = dc1.get("speculative")
    if isinstance(spec, dict) and spec.get("tok_s") is not None:
        return float(spec["tok_s"]), float(spec.get("band_pct") or 15.0)
    base = dc1.get("base") or {}
    return float(base.get("tok_s") or 0.0), float(base.get("band_pct") or 12.0)


_MAC_SKU_TO_TUNING_CHIP: dict[str, str] = {
    "apple_m5_ultra_80c": "apple_m5_ultra",
    "apple_m5_max_40c": "apple_m5_max",
    "apple_m4_pro_20c": "apple_m4_pro",
}


def _load_bundled_sku_tuning_digest(
    mac_sku: str | None,
    quant_family: str,
    shape_slug: str,
) -> dict[str, Any] | None:
    """Load committed `tuning/<chip>_<quant>.json` digest for a known Apple Silicon SKU (zero live probes)."""
    if not mac_sku or not quant_family or not shape_slug:
        return None
    chip = _MAC_SKU_TO_TUNING_CHIP.get(str(mac_sku).strip().lower())
    if not chip:
        return None
    q_norm = str(quant_family).strip().lower()
    tpath = REPO_ROOT / "tuning" / f"{chip}_{q_norm}.json"
    if not tpath.is_file():
        return None
    try:
        tdoc = json.loads(tpath.read_text(encoding="utf-8"))
    except Exception:
        return None
    entries = [
        {
            "shape": str(e["shape"]),
            "op": str(e["op"]),
            "batch": int(e["batch"]),
            "n_uniq": int(e["n_uniq"]),
            "pairs": int(e["pairs"]),
            "tuned_us": float(e["tuned_us"]),
            "tuned_gbps": float(e["tuned_gbps"]),
        }
        for e in (tdoc.get("entries") or [])
        if str(e.get("shape")) == shape_slug and e.get("n_uniq") and e.get("pairs") and e.get("tuned_us")
    ]
    if not entries:
        return None
    return {
        "tuned": True,
        "source_table": f"tuning/{chip}_{q_norm}.json",
        "quant": q_norm,
        "shape": shape_slug,
        "dram_floor_GB_s": None,
        "entries": entries,
    }


def _attach_prediction(
    split_res: dict[str, Any],
    model: dict[str, Any],
    *,
    host_ram_gib: float = 64.0,
    gpu_sku: str | None = None,
    mac_sku: str | None = None,
    link_class: str | None = None,
    ep_transport: str = "rdma",
    lock_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach `quality_tier` and `predicted_benchmark` (`hybridafd.predicted_benchmark.v1`) to a split result."""
    qtier = quality_tier_for_quant(str(model.get("quant", "")), str(model.get("quant_family", "")))
    split_res["quality_tier"] = qtier
    split_res["upstream_repo"] = str(model.get("upstream_repo") or model["slug"])
    if not split_res.get("fits"):
        return split_res

    hw = split_res["hardware"]
    sp = split_res["split"]
    gpus = max(1, int(hw.get("gpus") or 1))
    vram_per_gpu = float(hw.get("total_vram_gib") or 32.0) / float(gpus)
    mac_count = max(1, int(hw.get("mac_count") or 1))
    mac_ram = float(hw.get("mac_ram_gib") or 96.0)
    gpu_arch = str(hw.get("gpu_arch") or "sm_120")

    eff_link_topo = str(hw.get("link_topology") or "single_10gbe")
    # The coordinator link class and the Mac-to-Mac transport are independent.
    if mac_count == 2 and eff_link_topo in ("single_10gbe", "single_25gbe", "single_100gbe"):
        eff_link_topo = "tb5_tcp" if ep_transport == "tcp" else "tb5_rdma"

    graph = catalog_to_layer_graph(model)
    cluster, fabric, cal_tier = build_offline_cluster_and_fabric(
        vram_gib=vram_per_gpu,
        mac_ram_gib=mac_ram,
        gpu_count=gpus,
        mac_count=mac_count,
        host_ram_gib=host_ram_gib,
        gpu_sku=gpu_sku,
        mac_sku=mac_sku,
        gpu_arch=gpu_arch,
        link_class=link_class,
        link_gbps=2.5 if gpu_arch == "sm_121" else 10.0,
        link_topology=eff_link_topo,
        lock_doc=lock_doc,
        model_shape_slug=str(graph.get("shape_slug") or ""),
        model_quant_family=str(model.get("quant_family") or ""),
    )

    tuning_digests: dict[str, Any] = {}
    if lock_doc is not None:
        for n in lock_doc.get("nodes") or []:
            if isinstance(n, dict) and isinstance(n.get("tuning_digest"), dict):
                tuning_digests[str(n.get("id") or "mac0")] = n["tuning_digest"]
    elif mac_sku:
        bundled_td = _load_bundled_sku_tuning_digest(
            mac_sku,
            str(model.get("quant_family") or ""),
            str(graph.get("shape_slug") or ""),
        )
        if bundled_td is not None:
            for i in range(mac_count):
                tuning_digests[f"mac{i}"] = bundled_td

    drafter_info = graph.get("drafter") or {}
    cand = {
        "K": int(sp["local_layers"]),
        "K1_asym": int(sp["rank1_local_layers"]) if sp.get("rank1_local_layers") is not None else int(sp["local_layers"]),
        "tp": gpus,
        "ep": mac_count,
        "link_topology": eff_link_topo,
        "offload_mode": str(sp.get("engram_offload") or "auto"),
        "slots": int(sp.get("slots") or 4),
        "max_context": int(sp.get("context_tokens") or 32768),
        "kv_pool_tokens": sp.get("kv_pool_tokens") if sp.get("kv_budget_mode") == "pooled_paged" else None,
        "paged_kv": sp.get("kv_budget_mode") == "pooled_paged",
        "wire_format": str(split_res.get("wire_format") or "bf16"),
        "drafter_enabled": bool(drafter_info.get("active_speculative", False)),
    }
    adapter = AfdTopologyAdapter()
    pred_ft = predict_benchmark(
        cluster,
        fabric,
        graph,
        adapter,
        cand,
        tuning_digests=tuning_digests or None,
        calibration_tier=cal_tier,
    )
    split_res["prediction_inputs_sha256"] = compute_inputs_sha256({
        "cluster": cluster, "fabric": fabric, "graph": graph, "candidate": cand, "digests": tuning_digests,
    })
    split_res["resolved_drafter"] = drafter_info.get("mode") if cand["drafter_enabled"] else "off"
    split_res["predicted_benchmark"] = schema_bridge(pred_ft, direction="to_hybridafd")
    return split_res


def _plan_model_with_solver(
    model: dict[str, Any],
    *,
    total_vram_gib: float,
    gpus: int,
    gpu_arch: str,
    mac_ram_gib: float,
    mac_count: int,
    link_topology: str,
    engram_offload: str,
    context_tokens: int | None,
    slots: int | None,
    kv_pool_tokens: int | None = None,
    requested_k: int | None = None,
    requested_rank1_k: int | None,
    preset: ProvenPreset | None,
    active_presets: dict[str, ProvenPreset],
    goal: str,
    host_ram_gib: float,
    gpu_sku: str | None,
    mac_sku: str | None,
    link_class: str | None,
    lock_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute a model split using `fabrictune.solver.solve_placement` when K is not pinned."""
    base = compute_split(
        model,
        total_vram_gib=total_vram_gib,
        gpus=gpus,
        gpu_arch=gpu_arch,
        mac_ram_gib=mac_ram_gib,
        mac_count=mac_count,
        link_topology=link_topology,
        engram_offload=engram_offload,
        context_tokens=context_tokens,
        slots=slots,
        kv_pool_tokens=kv_pool_tokens,
        requested_k=requested_k,
        requested_rank1_k=requested_rank1_k,
        preset=preset,
        active_presets=active_presets,
    )
    if not base.get("fits"):
        base["quality_tier"] = quality_tier_for_quant(str(model.get("quant", "")), str(model.get("quant_family", "")))
        base["upstream_repo"] = str(model.get("upstream_repo") or model["slug"])
        return base

    # Resolve SKU / link-class defaults from explicit or matched receipt-backed preset
    matched_preset = preset
    if matched_preset is None and (base.get("performance") or {}).get("source") == "measured":
        m_rec = str((base.get("performance") or {}).get("receipt") or "")
        for p_cand in active_presets.values():
            if p_cand.receipt == m_rec:
                matched_preset = p_cand
                break
    eff_gpu_sku = gpu_sku
    eff_mac_sku = mac_sku
    eff_link_class = link_class
    eff_ep_transport = matched_preset.ep_transport if matched_preset is not None else "rdma"
    if matched_preset is not None:
        p_gpu_sku, p_mac_sku, p_link_class = _preset_default_skus(matched_preset)
        eff_gpu_sku = eff_gpu_sku or p_gpu_sku
        eff_mac_sku = eff_mac_sku or p_mac_sku
        eff_link_class = eff_link_class or p_link_class

    # When neither preset nor explicit K is pinned, optimize K via `fabrictune.solver.solve_placement`
    if preset is None and requested_k is None and requested_rank1_k is None:
        sp = base["split"]
        graph = catalog_to_layer_graph(model)
        vram_per_gpu = float(total_vram_gib) / max(1, int(gpus))
        cluster, fabric, _cal_tier = build_offline_cluster_and_fabric(
            vram_gib=vram_per_gpu,
            mac_ram_gib=float(mac_ram_gib),
            gpu_count=gpus,
            mac_count=mac_count,
            host_ram_gib=host_ram_gib,
            gpu_sku=eff_gpu_sku,
            mac_sku=eff_mac_sku,
            gpu_arch=gpu_arch,
            link_class=eff_link_class,
            link_gbps=2.5 if gpu_arch == "sm_121" else 10.0,
            link_topology=link_topology,
            lock_doc=lock_doc,
            model_shape_slug=str(graph.get("shape_slug") or ""),
            model_quant_family=str(model.get("quant_family") or ""),
        )
        tuning_digests: dict[str, Any] = {}
        if lock_doc is not None:
            for n in lock_doc.get("nodes") or []:
                if isinstance(n, dict) and isinstance(n.get("tuning_digest"), dict):
                    tuning_digests[str(n.get("id") or "mac0")] = n["tuning_digest"]
        elif eff_mac_sku:
            bundled_td = _load_bundled_sku_tuning_digest(
                eff_mac_sku,
                str(model.get("quant_family") or ""),
                str(graph.get("shape_slug") or ""),
            )
            if bundled_td is not None:
                for i in range(mac_count):
                    tuning_digests[f"mac{i}"] = bundled_td

        solver_goal = goal if goal in PHYSICS_GOALS else "balanced"
        constraints = {
            "slots": int(sp.get("slots") or 4),
            "max_context": int(sp.get("context_tokens") or 32768),
            "link_topology": link_topology,
            "offload_mode": engram_offload,
            **({"kv_pool_tokens": int(kv_pool_tokens), "paged_kv": True} if kv_pool_tokens is not None else {}),
        }
        adapter = AfdTopologyAdapter()
        incumbent_cand: dict[str, Any] | None = None
        eq_tol: float | None = None
        if (
            solver_goal == "balanced"
            and lock_doc is None
            and context_tokens is None
            and slots is None
            and (base.get("performance") or {}).get("source") == "measured"
        ):
            drafter_info = graph.get("drafter") or {}
            incumbent_cand = {
                "K": int(sp["local_layers"]),
                "K1_asym": int(sp["rank1_local_layers"]) if sp.get("rank1_local_layers") is not None else int(sp["local_layers"]),
                "tp": gpus,
                "ep": mac_count,
                "link_topology": link_topology,
                "offload_mode": str(sp.get("engram_offload") or engram_offload),
                "slots": int(sp.get("slots") or 4),
                "max_context": int(sp.get("context_tokens") or 32768),
                "wire_format": str(base.get("wire_format") or "bf16"),
                "drafter_enabled": bool(drafter_info.get("active_speculative", False)),
            }
            eq_tol = 0.03
        try:
            solve_kwargs: dict[str, Any] = {
                "goal": solver_goal,
                "constraints": constraints,
                "tuning_digests": tuning_digests or None,
                "calibration_tier": _cal_tier,
            }
            if incumbent_cand is not None:
                solve_kwargs["incumbent_candidate"] = incumbent_cand
                if eq_tol is not None:
                    solve_kwargs["equivalence_tol"] = eq_tol
            try:
                plan = solve_placement(
                    cluster,
                    fabric,
                    graph,
                    adapter,
                    **solve_kwargs,
                )
            except NoFeasibleCandidateError:
                dr_meta = model.get("drafter")
                if (
                    isinstance(dr_meta, dict)
                    and not bool(dr_meta.get("bundled", True))
                    and constraints.get("drafter_enabled") is not False
                ):
                    solve_kwargs["constraints"] = {**constraints, "drafter_enabled": False}
                    plan = solve_placement(
                        cluster,
                        fabric,
                        graph,
                        adapter,
                        **solve_kwargs,
                    )
                else:
                    raise
            ac = plan.get("adapter_config") or {}
            opt_k = int(ac["local_layers"])
            opt_r1_val = int(ac.get("rank1_local_layers") or opt_k)
            opt_r1 = (
                opt_r1_val
                if (gpus == 2 and opt_r1_val > opt_k and model["slug"] == "nemotron-3-super-120b-nvfp4")
                else None
            )
            solved = compute_split(
                model,
                total_vram_gib=total_vram_gib,
                gpus=gpus,
                gpu_arch=gpu_arch,
                mac_ram_gib=mac_ram_gib,
                mac_count=mac_count,
                link_topology=link_topology,
                engram_offload=engram_offload,
                context_tokens=context_tokens,
                slots=slots,
                kv_pool_tokens=kv_pool_tokens,
                requested_k=opt_k,
                requested_rank1_k=opt_r1,
                preset=None,
                active_presets=active_presets,
            )
            if solved.get("fits"):
                solved["quality_tier"] = quality_tier_for_quant(
                    str(model.get("quant", "")), str(model.get("quant_family", ""))
                )
                solved["upstream_repo"] = str(model.get("upstream_repo") or model["slug"])
                solved["predicted_benchmark"] = schema_bridge(
                    plan["predicted_benchmark"], direction="to_hybridafd"
                )
                solved["prediction_inputs_sha256"] = plan.get("inputs_sha256")
                solved["resolved_drafter"] = (graph.get("drafter") or {}).get("mode") if ac.get("drafter_enabled") else "off"
                solved["resolved_offload"] = ac.get("offload_mode")
                solved["solver_selection_reason"] = plan.get("selection_reason")
                solved["solver_optimized"] = True
                solved["solver_goal"] = solver_goal
                return solved
            base["solver_optimized"] = False
            base["solver_goal"] = solver_goal
            base["solver_fallback_reason"] = (
                f"solve_placement candidate K={opt_k}"
                + (f"/K1={opt_r1}" if opt_r1 is not None else "")
                + f" failed compute_split validation: {solved.get('reason') or 'infeasible split'}"
            )
        except NoFeasibleCandidateError as exc:
            base["fits"] = False
            base["placement_rejection"] = "solver_infeasible"
            base["reason"] = str(exc)
            base["solver_infeasible_reason"] = str(exc)
            base["quality_tier"] = quality_tier_for_quant(
                str(model.get("quant", "")), str(model.get("quant_family", ""))
            )
            base["upstream_repo"] = str(model.get("upstream_repo") or model["slug"])
            return base
        except HybridAFDError as exc:
            if exc.code not in ("ERR_VRAM_CAP", "ERR_MAC_MEMORY_CAP", "ERR_NO_FEASIBLE_CANDIDATE"):
                raise
            base["fits"] = False
            base["placement_rejection"] = {
                "ERR_VRAM_CAP": "memory_gpu", "ERR_MAC_MEMORY_CAP": "memory_mac",
            }.get(exc.code, "solver_infeasible")
            base["reason"] = exc.message
            base["solver_infeasible_reason"] = exc.message
            base["quality_tier"] = quality_tier_for_quant(
                str(model.get("quant", "")), str(model.get("quant_family", ""))
            )
            base["upstream_repo"] = str(model.get("upstream_repo") or model["slug"])
            return base

    return _attach_prediction(
        base,
        model,
        host_ram_gib=host_ram_gib,
        gpu_sku=eff_gpu_sku,
        mac_sku=eff_mac_sku,
        link_class=eff_link_class,
        ep_transport=eff_ep_transport,
        lock_doc=lock_doc,
    )


def _model_family_key(repo_id: str) -> str:
    """Normalize sibling quant repo suffixes (e.g. `-FP8`, `-BF16`) into one canonical model family key."""
    base = str(repo_id or "").strip()
    for suf in ("-FP8", "-BF16", "-FP16", "-MXFP4", "-NVFP4", "-fp8", "-bf16", "-mxfp4", "-nvfp4"):
        if base.endswith(suf):
            return base[: -len(suf)]
    return base


def _build_quality_tiers_summary(feasible_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build side-by-side quality tier comparison rows for model families with >= 2 fitting sibling quants."""
    by_family: dict[str, list[dict[str, Any]]] = {}
    for c in feasible_candidates:
        fam = _model_family_key(str(c.get("upstream_repo") or c["model"]))
        by_family.setdefault(fam, []).append(c)

    rows: list[dict[str, Any]] = []
    for fam, sibs in sorted(by_family.items()):
        if len(sibs) < 2:
            continue
        sibs_sorted = sorted(
            sibs,
            key=lambda s: (
                TIER_ORDER.get(str(s.get("quality_tier", "tier_c")).lower(), 2),
                -_extract_active_c1_from_prediction(s.get("predicted_benchmark"))[0],
            ),
        )
        entries: list[dict[str, Any]] = []
        for s in sibs_sorted:
            c1_tok, c1_band = _extract_active_c1_from_prediction(s.get("predicted_benchmark"))
            entries.append(
                {
                    "model": s["model"],
                    "quant": s["quant"],
                    "quality_tier": s.get("quality_tier", "tier_c"),
                    "local_layers": s["split"]["local_layers"],
                    "gpu_total_gib": s["split"]["gpu_total_gib"],
                    "mac_total_gib": s["split"]["mac_total_gib"],
                    "predicted_c1_tok_s": round(c1_tok, 2),
                    "predicted_c1_band_pct": round(c1_band, 1),
                }
            )
        rows.append({"family": fam, "siblings": entries})
    return rows


def _score_candidate_for_goal(cand: dict[str, Any], goal: str) -> float:
    pred = cand.get("predicted_benchmark") or {}
    c1_tok, _ = _extract_active_c1_from_prediction(pred)
    db = pred.get("decode_batch") or {}
    c4_tok = float((db.get("4") or {}).get("tok_s") or c1_tok)
    pf_list = pred.get("prefill") or []
    pf_tok = float(pf_list[0].get("cold_tok_s") or c1_tok) if pf_list else c1_tok
    metrics = {
        "decode_c1_active_tok_s": max(1e-6, c1_tok),
        "c4_tok_s": max(1e-6, c4_tok),
        "prefill_tok_s": max(1e-6, pf_tok),
        "max_context_tokens": int(cand["split"].get("context_tokens") or 32768),
        "max_slots": int(cand["split"].get("slots") or 4),
    }
    return score_goal(metrics, goal=goal)


def run_plan_cmd(args: Any, *, catalog: Catalog | None = None) -> dict[str, Any]:
    """Shared read-only entry point for the CLI and offline builders."""
    validate_view(getattr(args, "view", None), default="spectrum")
    validate_request(args)
    cat = catalog or Catalog.load()
    decision = PlanDecision(args, cat)
    try:
        payload = _place(args, cat, decision)
    except HybridAFDError as exc:
        if decision.rows and (exc.code != "ERR_INVALID_ARGS" or not any(r["fits"] for r in decision.rows)):
            decision.finish(exc.details, code=exc.code)
        raise
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, ArithmeticError) as exc:
        if not (getattr(args, "lock", None) or getattr(args, "intelligence_file", None)):
            raise
        raise HybridAFDError("ERR_CONFIG_NOT_FOUND", "Invalid placement lock or intelligence inputs.") from exc
    if "presets" not in payload and "selected" in payload:
        decision.finish(payload)
    return {**payload, **decision.overlay}


def _place(args: Any, cat: Catalog, decision: PlanDecision) -> dict[str, Any]:
    active_presets = _active_presets(cat)

    # Rule 8 (Option A — Pure BYO-Eval): enforce explicit `--intelligence-file` for any IQ/Pareto flag.
    goal = str(getattr(args, "goal", None) or "balanced").strip().lower()
    if goal not in PHYSICS_GOALS and goal not in BYO_EVAL_GOALS:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unsupported --goal {goal!r}. Objective physics modes: {', '.join(PHYSICS_GOALS)}.",
            fix="Use `--goal c1|prefill|batch|context|balanced` (or supply `--intelligence-file <path>` for BYO-eval Pareto).",
        )

    intel_file = getattr(args, "intelligence_file", None)
    iq_domain = getattr(args, "iq_domain", None)
    workload_profile = getattr(args, "workload_profile", None)
    iq_weight = getattr(args, "iq_weight", None)
    floor_mode = getattr(args, "floor_mode", None)
    byo_requested = (
        goal in BYO_EVAL_GOALS
        or iq_domain is not None
        or workload_profile is not None
        or iq_weight is not None
        or floor_mode is not None
    )
    if byo_requested and not intel_file:
        raise HybridAFDError(
            "ERR_NON_INTERACTIVE_MISSING_ARG",
            "BYO-eval intelligence/Pareto ranking requires `--intelligence-file <path>`; HybridAFD ships zero bundled opinionated IQ scores.",
            fix="Pass `--intelligence-file <path/to/model_intelligence.json>` or use an objective physics `--goal` (c1, prefill, batch, context, balanced).",
        )

    min_quality = getattr(args, "min_quality", None)
    allow_compressed = bool(getattr(args, "allow_compressed", False))
    all_quants = bool(getattr(args, "all_quants", False))
    min_tok_s = getattr(args, "min_tok_s", None)
    min_ctx = getattr(args, "min_ctx", None)
    gpu_sku = getattr(args, "gpu_sku", None)
    mac_sku = getattr(args, "mac_sku", None)
    link_class = getattr(args, "link_class", None)
    # Fail closed with ERR_INVALID_ARGS on unknown explicit SKU or link-class overrides (P2-9)
    if gpu_sku and (load_hardware_receipt(gpu_sku) or {}).get("vendor") != "nvidia":
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unknown --gpu-sku {gpu_sku!r} (no matching FabricTune hardware receipt).",
            fix="Use a bundled SKU ID under packages/fabrictune/src/fabrictune/data/hw/ (e.g. nvidia_rtx_pro_6000_maxq, nvidia_dgx_spark_gb10).",
        )
    if mac_sku and (load_hardware_receipt(mac_sku) or {}).get("vendor") != "apple":
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"Unknown --mac-sku {mac_sku!r} (no matching FabricTune hardware receipt).",
            fix="Use a bundled SKU ID under packages/fabrictune/src/fabrictune/data/hw/ (e.g. apple_m5_ultra_80c, apple_m5_max_40c, apple_m4_pro_20c).",
        )
    if link_class:
        valid_links = sorted((load_link_baselines().get("classes") or {}).keys())
        if link_class not in valid_links:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Unknown --link-class {link_class!r} (expected one of: {', '.join(valid_links)}).",
                fix=f"Pass one of: {', '.join(valid_links)}.",
            )
    host_ram_gib = float(getattr(args, "host_ram", 64.0) or 64.0)
    lock_raw = getattr(args, "lock", None)

    if getattr(args, "list_presets", False):
        return {
            "ok": True,
            "presets": [
                {
                    "name": p.name,
                    "description": p.description,
                    "model": p.model,
                    "gpus": p.gpus,
                    "total_vram_gib": p.gpus * p.vram_per_gpu_gib,
                    "gpu_arch": p.gpu_arch,
                    "mac_ram_gib": p.mac_ram_gib,
                    "local_layers": p.local_layers,
                    "rank1_local_layers": p.rank1_local_layers,
                    "tok_s": p.measured_tok_s,
                    "source": "measured",
                    "scope": "preset_reference",
                    "simulated": preset_simulated(decision.models[p.model], p.receipt),
                    "receipt": p.receipt,
                }
                for p in active_presets.values()
            ],
        }

    if any(getattr(args, key, None) is not None for key in ("fidelity_report", "finalists")):
        from cli.plan_reports import load_overlay
        decision.overlay = load_overlay(args, decision.request, cat)
        if not any(getattr(args, k, None) is not None for k in ("vram", "mac_ram", "standalone", "preset", "lock")):
            if intel_file or getattr(args, "model", None) or any(getattr(args, k, None) is not None for k in (
                    "min_quality", "min_ctx", "min_tok_s", "local_layers", "rank1_local_layers", "context", "slots")):
                raise HybridAFDError("ERR_INVALID_ARGS", "Include hardware to apply placement or ranking options.")
            return decision.report_only()

    preset_name = getattr(args, "preset", None)
    standalone_kind = getattr(args, "standalone", None)
    if standalone_kind is not None:
        if preset_name:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "--preset cannot be combined with --standalone (presets define multi-machine split rigs).",
            )
        if lock_raw:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "--lock cannot be combined with --standalone (lockfiles bind multi-machine split topology).",
            )
        if intel_file:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "--intelligence-file cannot be combined with --standalone.",
            )
        if standalone_kind not in ("gpu", "mac"):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--standalone must be 'gpu' or 'mac' (got {standalone_kind!r}).")
        vram_arg = getattr(args, "vram", None)
        mac_arg = getattr(args, "mac_ram", None)
        if (getattr(args, "gpus", None) == 2 or getattr(args, "mac_count", None) == 2
                or link_class or getattr(args, "link_topology", None)
                or any(getattr(args, name, None) is not None for name in ("local_layers", "rank1_local_layers"))):
            raise HybridAFDError("ERR_INVALID_ARGS", "Standalone planning uses one device and no split or link.")
        if goal != "balanced" or min_tok_s is not None:
            raise HybridAFDError("ERR_INVALID_ARGS", "Standalone plans use memory fit and have no speed prediction.",
                                 fix="Omit --min-tok-s and --goal, or plan a split placement.")
        if standalone_kind == "gpu" and vram_arg is None:
            raise HybridAFDError("ERR_INVALID_ARGS", "--standalone gpu requires `--vram <GiB>`.")
        if standalone_kind == "mac" and mac_arg is None:
            raise HybridAFDError("ERR_INVALID_ARGS", "--standalone mac requires `--mac-ram <GiB>`.")
        if min_ctx is not None and int(min_ctx) <= 0:
            raise HybridAFDError("ERR_INVALID_ARGS", f"--min-ctx must be a positive integer (got {min_ctx!r}).")
        gpu_arch = str(getattr(args, "gpu_arch", "sm_120") or "sm_120")
        ple_arg = str(getattr(args, "ple_offload", None) or "auto")
        ctx = getattr(args, "context", None)
        slots = getattr(args, "slots", None)
        model_arg = getattr(args, "model", None) or "auto"
        exec_topo = "standalone_mac" if standalone_kind == "mac" else "standalone_gpu"
        decision.resolve(exec_topo, model_arg, host_ram_gib)
        decision.request["gpus"] = int(standalone_kind == "gpu")

        def meets_quality(row):
            model = cat.get_model(row["model"])
            tier = quality_tier_for_quant(str(model.get("quant")), str(model.get("quant_family", "")))
            if min_quality is None or TIER_ORDER.get(tier, len(TIER_ORDER)) <= TIER_ORDER[min_quality]:
                return True
            decision.reject(row, "quality_floor", observed=tier, required=min_quality)
            return False

        decision.request["hardware"] = dict(gpus=int(standalone_kind == "gpu"), mac_count=int(standalone_kind == "mac"),
                                            total_vram_gib=vram_arg if standalone_kind == "gpu" else 0,
                                            mac_ram_gib=mac_arg if standalone_kind == "mac" else 0,
                                            gpu_arch=gpu_arch if standalone_kind == "gpu" else None)
        if model_arg == "auto":
            standalone_models = [
                m for m in cat.public_models(include_lab=False)
                if bool(m.get("standalone_supported", False))
            ]
            candidates = [
                compute_standalone_plan(
                    m,
                    standalone_kind=standalone_kind,
                    total_vram_gib=float(vram_arg or 0.0),
                    gpu_arch=gpu_arch,
                    mac_ram_gib=float(mac_arg or 0.0),
                    ple_offload=ple_arg,
                    context_tokens=ctx,
                    slots=slots,
                    catalog=cat,
                )
                for m in standalone_models
            ]
            decision.rows = candidates
            feasible = [c for c in candidates if c["fits"]]
            if not feasible:
                err_code = "ERR_MAC_MEMORY_CAP" if standalone_kind == "mac" else "ERR_VRAM_CAP"
                hw_str = f"{float(mac_arg):.0f} GiB Mac" if standalone_kind == "mac" else f"1x GPU ({float(vram_arg):.0f} GiB VRAM)"
                raise HybridAFDError(
                    err_code,
                    f"No standalone-capable catalog model fits {hw_str}.",
                    details={"candidates": candidates},
                )
            feasible = [row for row in feasible if meets_quality(row)]
            if not feasible:
                raise HybridAFDError("ERR_NO_FEASIBLE_CANDIDATE",
                                     f"No fitting standalone model meets --min-quality {min_quality}.",
                                     details={"candidates": candidates})
            if min_ctx is not None:
                min_ctx_i = int(min_ctx)
                ctx_feasible = [
                    c for c in feasible
                    if int((c.get("split") or {}).get("context_tokens") or 0) >= min_ctx_i
                ]
                for row in feasible:
                    decision.context_floor(row, min_ctx_i)
                if not ctx_feasible:
                    max_seen = max(int((c.get("split") or {}).get("context_tokens") or 0) for c in feasible)
                    raise HybridAFDError(
                        "ERR_NO_FEASIBLE_CANDIDATE",
                        f"No fitting standalone model meets --min-ctx {min_ctx_i} (planned standalone context is {max_seen}; pass `--context` within memory limits or lower `--min-ctx`).",
                        fix="Pass `--context <tokens>` within memory limits or lower `--min-ctx`.",
                        details={"candidates": candidates, "min_ctx": min_ctx_i, "max_context_tokens": max_seen},
                    )
                feasible = ctx_feasible
            decision.scores = {c["model"]: float(cat.get_model(c["model"])["total_gib"]) for c in feasible}
            feasible.sort(key=lambda c: decision.scores[c["model"]], reverse=True)
            decision.ranked = [c["model"] for c in feasible]
            return {
                "ok": True,
                "mode": "offline_plan",
                "execution_topology": exec_topo,
                "preset": None,
                "selected": feasible[0],
                "candidates": candidates,
            }
        model = cat.get_model(model_arg)
        selected = compute_standalone_plan(
            model,
            standalone_kind=standalone_kind,
            total_vram_gib=float(vram_arg or 0.0),
            gpu_arch=gpu_arch,
            mac_ram_gib=float(mac_arg or 0.0),
            ple_offload=ple_arg,
            context_tokens=ctx,
            slots=slots,
            catalog=cat,
        )
        decision.rows = [selected]
        if not selected["fits"]:
            reason = selected["reason"] or "Model does not fit standalone hardware."
            if selected.get("placement_rejection") == "unsupported":
                code = "ERR_UNSUPPORTED_MODEL"
            elif standalone_kind == "mac":
                code = "ERR_MAC_MEMORY_CAP"
            else:
                code = "ERR_VRAM_CAP"
            raise HybridAFDError(code, reason, details={"plan": selected})
        if not meets_quality(selected):
            raise HybridAFDError("ERR_NO_FEASIBLE_CANDIDATE",
                                 f"Standalone {model['slug']} does not meet --min-quality {min_quality}.",
                                 details={"plan": selected})
        if min_ctx is not None:
            min_ctx_i = int(min_ctx)
            sel_ctx = int((selected.get("split") or {}).get("context_tokens") or 0)
            if decision.context_floor(selected, min_ctx_i):
                raise HybridAFDError(
                    "ERR_NO_FEASIBLE_CANDIDATE",
                    f"Standalone {model['slug']} context ({sel_ctx} tokens) is below --min-ctx {min_ctx_i}.",
                    fix="Pass `--context <tokens>` within memory limits or lower `--min-ctx`.",
                    details={"plan": selected, "min_ctx": min_ctx_i, "context_tokens": sel_ctx},
                )
        return {
            "ok": True,
            "mode": "offline_plan",
            "execution_topology": exec_topo,
            "preset": None,
            "selected": selected,
        }

    lock_doc: dict[str, Any] | None = _load_plan_lockfile(lock_raw) if lock_raw else None
    if lock_doc is not None:
        gpu_nodes = _lock_nodes(lock_doc, gpu=True)
        mac_nodes = _lock_nodes(lock_doc, gpu=False)

    preset: ProvenPreset | None = None
    if preset_name:
        if preset_name not in active_presets:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Unknown preset '{preset_name}'.",
                fix=f"Use `--list-presets` or pick one of: {', '.join(active_presets)}.",
                details={"available_presets": list(active_presets)},
            )
        preset = active_presets[preset_name]
        gpus = preset.gpus
        total_vram = preset.gpus * preset.vram_per_gpu_gib
        gpu_arch = preset.gpu_arch
        mac_ram = preset.mac_ram_gib
        model_arg = getattr(args, "model", None) or preset.model
    elif lock_doc is not None and getattr(args, "vram", None) is None and getattr(args, "mac_ram", None) is None:
        gpus = len(gpu_nodes)
        total_vram = sum(float(n["host"]["vram_or_ram_gib"]) for n in gpu_nodes)
        mac_ram = float(mac_nodes[0]["host"]["vram_or_ram_gib"])
        g0_sku = str(gpu_nodes[0].get("sku_id") or "")
        gpu_arch = "sm_121" if ("gb10" in g0_sku or "spark" in g0_sku) else str(getattr(args, "gpu_arch", "sm_120") or "sm_120")
        ac = lock_doc.get("adapter_config") or {}
        model_arg = getattr(args, "model", None) or ac.get("model_slug") or "auto"
        if host_ram_gib == 64.0 and (gpu_nodes[0].get("host") or {}).get("host_ram_usable_gib"):
            host_ram_gib = float(gpu_nodes[0]["host"]["host_ram_usable_gib"])
    else:
        vram_arg = getattr(args, "vram", None)
        mac_arg = getattr(args, "mac_ram", None)
        if vram_arg is None or mac_arg is None:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "Provide either `--preset <name>`, `--lock <hybridafd.lock.json>`, or both `--vram <GiB>` and `--mac-ram <GiB>`.",
                fix="Example: `./hybridafd plan --vram 192 --gpus 2 --mac-ram 512 --model deepseek-v41-flash` or `./hybridafd plan --list-presets`.",
            )
        gpus = int(getattr(args, "gpus", 1) or 1)
        if gpus not in (1, 2):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--gpus must be 1 or 2 (got {gpus}).")
        total_vram = float(vram_arg) * gpus if bool(getattr(args, "vram_per_gpu", False)) else float(vram_arg)
        raw_gpu_arch = getattr(args, "gpu_arch", None)
        explicit_gpu_arch = str(raw_gpu_arch).strip().lower() if raw_gpu_arch else None
        sku_arch: str | None = None
        if gpu_sku:
            rec_for_arch = load_hardware_receipt(gpu_sku)
            if rec_for_arch is not None and rec_for_arch.get("arch"):
                sku_arch = str(rec_for_arch["arch"]).strip().lower()
            elif "gb10" in gpu_sku.lower() or "spark" in gpu_sku.lower():
                sku_arch = "sm_121"
        if explicit_gpu_arch and sku_arch:
            norm_exp = "sm_90a" if explicit_gpu_arch == "sm_90" else explicit_gpu_arch
            norm_sku = "sm_90a" if sku_arch == "sm_90" else sku_arch
            if norm_exp != norm_sku:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"--gpu-arch {explicit_gpu_arch!r} conflicts with --gpu-sku {gpu_sku!r} (receipt arch {sku_arch!r}).",
                    fix=f"Omit --gpu-arch or pass `--gpu-arch {sku_arch}`.",
                )
        gpu_arch = explicit_gpu_arch or sku_arch or "sm_120"
        mac_ram = float(mac_arg)
        model_arg = getattr(args, "model", None) or "auto"

    requested_k = getattr(args, "local_layers", None)
    requested_rank1_k = getattr(args, "rank1_local_layers", None)
    ctx = getattr(args, "context", None)
    slots = getattr(args, "slots", None)
    raw_mac_count = getattr(args, "mac_count", None)
    if raw_mac_count is not None:
        mac_count = int(raw_mac_count)
    elif preset is not None:
        mac_count = preset.mac_count
    elif lock_doc is not None:
        mac_count = len(mac_nodes)
    else:
        mac_count = 1
    if mac_count not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--mac-count must be 1 or 2 (got {mac_count}).")
    if lock_doc is not None:
        locked_model = (lock_doc.get("adapter_config") or {}).get("model_slug")
        if getattr(args, "gpus", None) not in (None, len(gpu_nodes)) or (locked_model and model_arg != locked_model):
            raise HybridAFDError("ERR_INVALID_ARGS", "Requested GPU count or model conflicts with --lock.")
        for nodes, count, capacity, sku in ((gpu_nodes, gpus, total_vram / gpus, gpu_sku),
                                            (mac_nodes, mac_count, mac_ram, mac_sku)):
            if (len(nodes) != count or nodes[0]["host"]["vram_or_ram_gib"] != capacity
                    or sku and nodes[0].get("sku_id") not in (None, sku)):
                raise HybridAFDError("ERR_INVALID_ARGS", "Requested hardware conflicts with --lock.",
                                     fix="Use the lockfile's node counts, capacities and SKUs or omit --lock.")
    raw_link_topo = getattr(args, "link_topology", None)
    link_topology = str(raw_link_topo if raw_link_topo is not None else (preset.link_topology if preset else "single_10gbe"))
    if link_topology not in PLAN_LINK_TOPOLOGIES:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--link-topology must be one of {', '.join(PLAN_LINK_TOPOLOGIES)} (got {link_topology!r}).",
        )
    raw_kv_pool = getattr(args, "kv_pool_tokens", None)
    kv_pool_tokens = (
        int(raw_kv_pool)
        if raw_kv_pool is not None
        else (preset.kv_pool_tokens if preset is not None else None)
    )
    if kv_pool_tokens is not None and kv_pool_tokens <= 0:
        raise HybridAFDError("ERR_INVALID_ARGS", f"--kv-pool-tokens must be positive (got {kv_pool_tokens}).")
    raw_engram = getattr(args, "engram_offload", None)
    engram_offload = str(raw_engram if raw_engram is not None else (preset.engram_offload if preset else "auto"))
    if engram_offload not in ("auto", "rtx_ram", "nvme", "l14_nvme"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--engram-offload must be auto, rtx_ram, nvme, or l14_nvme (got {engram_offload!r}).")

    decision.resolve("split", model_arg, host_ram_gib, lock_doc, mac_wired_cap_gib(mac_ram))
    decision.request["hardware"] = dict(gpus=gpus, total_vram_gib=total_vram, gpu_arch=gpu_arch, mac_count=mac_count,
                                        mac_ram_gib=mac_ram, link_topology=link_topology)
    decision.request["gpus"] = gpus
    decision.request["engram_offload"] = engram_offload
    decision.request["kv_pool_tokens"] = kv_pool_tokens
    if preset:
        for key in ("gpu_sku", "mac_sku", "link_class"):
            decision.request[key] = decision.request[key] or getattr(preset, key)
    if model_arg == "auto":
        pub_models = cat.public_models(include_lab=False)
        candidates: list[dict[str, Any]] = []
        for m in pub_models:
            c = _plan_model_with_solver(
                m,
                total_vram_gib=total_vram,
                gpus=gpus,
                gpu_arch=gpu_arch,
                mac_ram_gib=mac_ram,
                mac_count=mac_count,
                link_topology=link_topology,
                engram_offload=engram_offload,
                context_tokens=ctx,
                slots=slots,
                kv_pool_tokens=kv_pool_tokens,
                requested_k=requested_k,
                requested_rank1_k=requested_rank1_k,
                preset=preset,
                active_presets=active_presets,
                goal=goal,
                host_ram_gib=host_ram_gib,
                gpu_sku=gpu_sku,
                mac_sku=mac_sku,
                link_class=link_class,
                lock_doc=lock_doc,
            )
            candidates.append(c)

        decision.rows = candidates
        feasible = [c for c in candidates if c["fits"]]
        if not feasible:
            if requested_rank1_k is not None:
                nemo_cand = next((c for c in candidates if c["model"] == "nemotron-3-super-120b-nvfp4"), None)
                nemo_reason = (nemo_cand or {}).get("reason") or ""
                if (nemo_cand or {}).get("placement_rejection") in ("layer_bounds", "rank1_requires_tp", "rank1_order"):
                    raise HybridAFDError(
                        "ERR_INVALID_ARGS",
                        nemo_reason,
                        details={"candidates": candidates},
                    )
            raise HybridAFDError(
                "ERR_VRAM_CAP",
                f"No catalog model fits {gpus}x GPU ({total_vram:.0f} GiB VRAM) + {mac_count}x {mac_ram:.0f} GiB Mac unified memory.",
                details={"candidates": candidates},
            )

        quality_tiers = _build_quality_tiers_summary(feasible)

        decision.quality_tiers = quality_tiers
        ranking_inputs = []
        by_slug = {c["model"]: c for c in feasible}
        for c in feasible:
            c1_tok, c1_band = _extract_active_c1_from_prediction(c.get("predicted_benchmark"))
            ranking_inputs.append({
                "repo_id": _model_family_key(str(c.get("upstream_repo") or c["model"])),
                "model_id": c["model"], "quant": c["quant"], "quality_tier": c.get("quality_tier", "tier_c"),
                "active_c1_tok_s": c1_tok, "active_c1_band_pct": c1_band,
                "max_context_tokens": int(c["split"]["context_tokens"]),
            })

        # Opt-in BYO-Eval Pareto / Intelligence ranking
        if goal in BYO_EVAL_GOALS:
            intel_reg = schema_bridge(read_document(intel_file, "--intelligence-file"), direction="to_fabrictune")
            decision.request["intelligence_sha256"] = compute_inputs_sha256(intel_reg)
            try:
                pareto_res = recommend_pareto(
                    ranking_inputs,
                    goal=goal,
                    workload_profile=workload_profile or "interactive",
                    iq_domain=iq_domain or "composite",
                    min_tok_s=min_tok_s,
                    floor_mode=floor_mode or "lower_band",
                    min_ctx=int(min_ctx) if min_ctx is not None else 32768,
                    min_quality=min_quality,
                    allow_compressed=allow_compressed,
                    all_quants=all_quants,
                    w_iq=float(iq_weight) if iq_weight is not None else 1.0,
                    registry=intel_reg,
                )
            except ValueError as exc:
                raise HybridAFDError("ERR_INVALID_ARGS", str(exc)) from exc

            decision.pareto = pareto_res
            decision.request["ranking"] = {k: pareto_res[k] for k in
                                           ("floor_mode", "min_ctx", "min_tok_s", "workload_profile", "iq_domain")}
            decision.exclusions.update(pareto_res["exclusions"])
            decision.ranked = pareto_res.get("ranked_ids", [])
            if not pareto_res.get("ok"):
                raise HybridAFDError(
                    "ERR_NO_FEASIBLE_CANDIDATE",
                    f"No fitting model met the requested BYO-eval {goal!r} floors (min_tok_s={pareto_res.get('min_tok_s')}, min_ctx={pareto_res.get('min_ctx')}).",
                    fix="Lower `--min-tok-s`, `--min-ctx`, or `--min-quality`, or pass `--floor-mode point`.",
                    details={
                        "near_misses": pareto_res.get("near_misses", []),
                        "unranked": pareto_res.get("unranked", []),
                        "staleness_warnings": pareto_res.get("staleness_warnings", []),
                    },
                )
            win_slug = str(pareto_res["winner"]["model_id"])
            selected = by_slug[win_slug]
            out_payload: dict[str, Any] = {
                "ok": True,
                "mode": "offline_plan",
                "goal": goal,
                "preset": preset_name,
                "selected": selected,
                "candidates": candidates,
                "pareto": pareto_res,
            }
            if quality_tiers:
                out_payload["quality_tiers"] = quality_tiers
            return out_payload

        pool, excluded = select_sibling_pool(
            ranking_inputs, min_quality=min_quality, allow_compressed=allow_compressed, all_quants=all_quants,
        )
        decision.exclusions.update(excluded)

        # Apply explicit speed/context floors when requested
        usable: list[dict[str, Any]] = []
        near_misses: list[dict[str, Any]] = []
        for item in pool:
            c = by_slug[item["model_id"]]
            c1_tok = item["active_c1_tok_s"]
            c_ctx = int(c["split"]["context_tokens"])
            viols: list[str] = []
            miss_dist = 0.0
            if min_tok_s is not None and c1_tok < float(min_tok_s):
                decision.reject(c, "speed_floor", observed=c1_tok, required=min_tok_s, mode="point")
                viols.append(f"predicted C=1 {c1_tok:.2f} tok/s < --min-tok-s {float(min_tok_s):.2f}")
                miss_dist += (float(min_tok_s) - c1_tok) / max(float(min_tok_s), 1e-6)
            if decision.context_floor(c, min_ctx):
                viols.append(f"context {c_ctx} < --min-ctx {int(min_ctx)}")
                miss_dist += (int(min_ctx) - c_ctx) / max(float(min_ctx), 1.0)
            if viols:
                near_misses.append(
                    {
                        "model": c["model"],
                        "quant": c["quant"],
                        "quality_tier": c.get("quality_tier"),
                        "predicted_c1_tok_s": round(c1_tok, 2),
                        "context_tokens": c_ctx,
                        "violated_constraints": viols,
                        "_dist": miss_dist,
                    }
                )
            else:
                usable.append(c)

        if not usable:
            near_misses.sort(key=lambda m: (m["_dist"], -m["predicted_c1_tok_s"], m["model"]))
            top3 = [{k: v for k, v in m.items() if k != "_dist"} for m in near_misses[:3]]
            raise HybridAFDError(
                "ERR_NO_FEASIBLE_CANDIDATE",
                f"Models fit memory ({len(feasible)} fitting), but none met the requested usability/quality floors.",
                fix="Relax `--min-tok-s`, `--min-ctx`, or `--min-quality` (or pass `--allow-compressed`).",
                details={"near_misses": top3, "fitting_count": len(feasible)},
            )

        decision.scores = {c["model"]: _score_candidate_for_goal(c, goal) for c in usable}
        usable.sort(
            key=lambda c: (
                decision.scores[c["model"]],
                c["split"]["gpu_weights_gib"] + c["split"]["mac_weights_gib"] * mac_count,
            ),
            reverse=True,
        )
        decision.ranked = [c["model"] for c in usable]
        selected = usable[0]
        out_res: dict[str, Any] = {
            "ok": True,
            "mode": "offline_plan",
            "execution_topology": "split",
            "goal": goal,
            "preset": preset_name,
            "selected": selected,
            "candidates": candidates,
        }
        if quality_tiers:
            out_res["quality_tiers"] = quality_tiers
        return out_res

    model = cat.get_model(model_arg)
    selected = _plan_model_with_solver(
        model,
        total_vram_gib=total_vram,
        gpus=gpus,
        gpu_arch=gpu_arch,
        mac_ram_gib=mac_ram,
        mac_count=mac_count,
        link_topology=link_topology,
        engram_offload=engram_offload,
        context_tokens=ctx,
        slots=slots,
        kv_pool_tokens=kv_pool_tokens,
        requested_k=requested_k,
        requested_rank1_k=requested_rank1_k,
        preset=preset,
        active_presets=_active_presets(cat, include_lab=True) if model.get("lab_only") else active_presets,
        goal=goal,
        host_ram_gib=host_ram_gib,
        gpu_sku=gpu_sku,
        mac_sku=mac_sku,
        link_class=link_class,
        lock_doc=lock_doc,
    )
    decision.rows = [selected]
    if not selected["fits"]:
        reason = selected["reason"] or "Model does not fit hardware."
        code = {
            "unsupported_arch": "ERR_UNSUPPORTED_MODEL",
            "memory_mac": "ERR_MAC_MEMORY_CAP",
            "memory_gpu": "ERR_VRAM_CAP",
            "solver_infeasible": "ERR_VRAM_CAP",
            "no_split": "ERR_VRAM_CAP",
        }.get(selected.get("placement_rejection"), "ERR_INVALID_ARGS")
        raise HybridAFDError(code, reason, details={"plan": selected})

    return {
        "ok": True,
        "mode": "offline_plan",
        "execution_topology": "split",
        "goal": goal,
        "preset": preset_name,
        "selected": selected,
    }


def _decision_lines(payload: dict[str, Any]) -> list[str]:
    """Display the producer's eligibility and evidence without recalculating placement or rank."""
    decision, row = payload.get("plan_decision"), payload["selected"]
    if not decision:
        return []
    choice = decision["basis"].replace("_", " ")
    if decision["basis"] != "explicit_model":
        if decision["basis"] != "standalone_memory":
            choice += f" ({decision['goal']})"
        choice += (f" · {len(decision['ranked_ids'])} eligible · {len(decision['rejections'])} excluded"
                   f" · fallback {decision['fallback_id'] or '—'}")
    lines = [f"  Choice     : {choice}"]
    resources = []
    for name, r in (row.get("storage") or {}).items():
        host = {"gpu": "GPU", "mac": "Mac"}.get(name, name)
        copies = f"{r['copies']}× " if r["copies"] > 1 else ""
        resources.append(f"{copies}{host} {r['estimated_download_gib']:.1f}/{r['estimated_staging_disk_gib']:.1f}")
    if resources:
        lines.append("  Storage    : " + " · ".join(resources) + " GiB (download/staging estimates)")
    room = row["headroom"]
    parts = [f"{label} {room[key]:.2f} GiB" for key, label in
             (("gpu_gib", "GPU"), ("mac_gib_per_node", "per Mac")) if room[key] is not None]
    if room["pooled_tokens_per_slot"] is not None:
        parts.append(f"{room['pooled_tokens_per_slot']:,} KV tokens/slot at equal share")
    if parts:
        lines.append("  Headroom   : " + " · ".join(parts))
    extra = room["extra_context_tokens_per_slot_estimate"]
    if extra is not None:
        lines.append(f"  Context    : ~{extra:,} extra tokens/slot by KV capacity · "
                     f"{room['model_context_limit']:,} model limit")
    for axis, metric in row["evidence"].items():
        if metric["source"] not in ("measured", "sim"):
            continue
        label = axis.removesuffix("_tok_s").replace("_", " ")
        origin = "SIM" if metric["source"] == "sim" else "measured"
        gain = metric.get("draft_speedup")
        net = "" if gain is None else f" · draft {gain:.2f}×"
        lines.append(f"  {origin:11}: {label} {metric['value']:.1f} tok/s{net} · {metric['receipt_id']}")
    return lines


def format_plan_human(payload: dict[str, Any]) -> str:
    """Format `./hybridafd plan` output for human operators."""
    if "fidelity_pareto" in payload or "finalist_deck" in payload:
        from cli.plan_overlay import format_overlay
        summary = format_overlay(payload)
        if "selected" not in payload:
            return summary
        placement = {k: v for k, v in payload.items() if k not in ("fidelity_pareto", "finalist_deck")}
        return format_plan_human(placement) + "\n\n" + summary
    if "presets" in payload:
        lines = ["HybridAFD Receipt-Backed Presets (offline):"]
        for p in payload["presets"]:
            k_str = (
                f"K0={p['local_layers']}/K1={p['rank1_local_layers']}"
                if p.get("rank1_local_layers")
                else f"K={p['local_layers']:2d}"
            )
            kind = "SIM reference" if p.get("simulated") else "preset reference"
            lines.append(
                f"  {p['name']:30s}  {k_str:11s}  "
                f"{p['tok_s']:5.1f} tok/s [{kind}]  {p['description']}"
            )
        return "\n".join(lines)

    sel = payload["selected"]
    hw = sel["hardware"]
    sp = sel["split"]
    perf = sel["performance"]
    cmds = sel["commands"]

    exec_topo = payload.get("execution_topology") or sel.get("execution_topology") or "split"
    if exec_topo in ("standalone_gpu", "standalone_mac"):
        is_mac = exec_topo == "standalone_mac"
        host_desc = (
            f"1x {hw['mac_ram_gib']:.0f} GiB Mac (wired cap {hw['mac_wired_cap_gib']:.0f} GiB)"
            if is_mac
            else f"1x GPU ({hw['total_vram_gib']:.0f} GiB VRAM, {hw['gpu_arch']})"
        )
        mem_line = (
            f"  Mac Memory : {sp['mac_total_gib']:.1f} / {hw['mac_wired_cap_gib']:.1f} GiB wired ({sel.get('memory_basis', 'estimated')}, ple={sp.get('ple_offload', 'auto')})"
            if is_mac
            else f"  GPU Memory : {sp['gpu_total_gib']:.1f} / {hw['usable_vram_gib']:.1f} GiB usable ({sel.get('memory_basis', 'estimated')}, ple={sp.get('ple_offload', 'auto')})"
        )
        lines = [
            f"HybridAFD Offline Standalone Plan — {sel['name']} ({sel['model']})",
            f"  Hardware   : {host_desc}",
            f"  Placement  : Standalone K={sp['local_layers']}/{sp['backbone_layers']} local (0 remote layers)",
            mem_line,
            *([] if any(m["source"] in ("measured", "sim") for m in sel.get("evidence", {}).values())
              else ["  Throughput : unavailable (memory estimate only)"]),
            *_decision_lines(payload),
            "",
            f"Run on {'Apple Silicon Mac' if is_mac else 'Linux GPU host'} (standalone):",
            f"  1) {cmds['standalone_download']}",
            f"  2) {cmds['standalone_serve']}",
        ]
        return "\n".join(lines)

    if sp.get("local_layer_mask"):
        split_desc = (f"K={sp['local_layers']}/{sp['backbone_layers']} GPU mask {sp['local_layer_mask']} "
                      f"· {sp['remote_layers']} remote MoE on Mac")
    elif sp.get("rank1_local_layers"):
        split_desc = (
            f"asym-TP2 K0={sp['local_layers']}/K1={sp['rank1_local_layers']} "
            f"(backbone {sp['backbone_layers']}: {sp['local_moe_layers']} local MoE on GPU, {sp['remote_layers']} remote MoE on Mac)"
        )
    elif sp["backbone_layers"] != sp["total_layers"]:
        split_desc = (
            f"cutoff K={sp['local_layers']}/{sp['backbone_layers']} backbone "
            f"({sp['local_moe_layers']} local MoE on GPU, {sp['remote_layers']} remote MoE on Mac)"
        )
    else:
        split_desc = f"K={sp['local_layers']}/{sp['backbone_layers']} local on GPU, {sp['remote_layers']} remote routed-MoE layers on Mac"

    ref = "SIM preset" if perf.get("simulated") else "preset"
    tp_line = (
        f"  Throughput : {ref} reference only · {perf['tok_s']:.1f} tok/s ({perf['label']})"
        if perf.get("tok_s") is not None
        else f"  Throughput : {perf['label']}"
    )

    mac_count = int(hw.get("mac_count", 1) or 1)
    mac_hw_str = (
        f"{mac_count}x {hw['mac_ram_gib']:.0f} GiB Mac EP=2 ({hw.get('link_topology', 'single_10gbe')}, wired cap {hw['mac_wired_cap_gib']:.0f} GiB/Mac)"
        if mac_count > 1
        else f"{hw['mac_ram_gib']:.0f} GiB Mac (wired cap {hw['mac_wired_cap_gib']:.0f} GiB)"
    )
    mac_mem_suffix = "/Mac" if mac_count > 1 else ""
    lines = [
        f"HybridAFD Offline Plan — {sel['name']} ({sel['model']})",
        f"  Hardware   : {hw['gpus']}x GPU ({hw['total_vram_gib']:.0f} GiB VRAM, {hw['gpu_arch']}) + {mac_hw_str}",
        f"  Split      : {split_desc}",
        f"  GPU Memory : {sp['gpu_weights_gib']:.1f} GiB weights + {sp['kv_cache_gib']:.1f} GiB KV ({sp['slots']}x {sp['context_tokens']//1024}K) = {sp['gpu_total_gib']:.1f} / {hw['usable_vram_gib']:.1f} GiB usable",
        f"  Mac Memory : {sp['mac_total_gib']:.1f} / {hw['mac_wired_cap_gib']:.1f} GiB{mac_mem_suffix} wired (0 MB swap target)",
        "  Wire       : BF16 exact (TCP)" + (f" · EP {hw['ep_transport']}" if hw.get("ep_transport") else ""),
        tp_line,
        *_decision_lines(payload),
    ]
    if isinstance(sel.get("predicted_benchmark"), dict):
        axes = sel.get("evidence") or projected_axes(sel)
        projected = []
        for key, title in (("c1_tok_s", "C=1"), ("c4_agg_tok_s", "C=4 agg"), ("c8_agg_tok_s", "C=8 agg"),
                           ("prefill_8k_tok_s", "8K pf"), ("prefill_32k_tok_s", "32K pf")):
            point = axes[key]
            if point["source"] != "projected":
                continue
            digits = 0 if key.startswith("prefill") else 1
            if ".speculative." in point["metric_path"]:
                title += " spec"
            projected.append(f"{title} {point['value']:.{digits}f} tok/s (±{point['band_pct']:.0f}%)")
        if projected:
            tier = sel["predicted_benchmark"].get("calibration_tier")
            lines.append("  Predicted  : " + ", ".join(projected) + (f" [{tier}]" if tier else ""))
    if sp.get("engram_note"):
        lines.append(f"  Engram     : {sp['engram_note']}")
    qtiers = payload.get("quality_tiers") or []
    if qtiers:
        lines.append("  Quality Tiers (sibling quants fitting this hardware):")
        for fam_row in qtiers:
            parts = [
                f"{s['model']} [{s['quality_tier']}] ~{s['predicted_c1_tok_s']:.1f} tok/s (±{s['predicted_c1_band_pct']:.0f}%)"
                for s in fam_row["siblings"]
            ]
            lines.append(f"    - {fam_row['family']}: " + " | ".join(parts))
    pareto = payload.get("pareto")
    if isinstance(pareto, dict) and pareto.get("frontier"):
        lines.append(f"  BYO-Eval Pareto Frontier (domain={pareto.get('iq_domain')}, profile={pareto.get('workload_profile')}):")
        for f_row in pareto["frontier"]:
            lines.append(
                f"    - {f_row.get('model_id')}: IQ={f_row.get('effective_iq'):.1f} | "
                f"C=1={f_row.get('active_c1_tok_s'):.1f} tok/s | U={f_row.get('u_balanced_iq'):.2f}"
            )
    lines.extend(["", "Run on Mac Rank 0 & Rank 1 (EP=2 workers):" if mac_count > 1 else "Run on Mac (worker):"])
    mac_steps = [cmds["mac_download"]]
    if mac_count == 2:
        for rank in (0, 1):
            prepare = cmds.get(f"mac_prepare_rank{rank}")
            if prepare:
                mac_steps.append(f"Rank {rank}: {prepare}")
            mac_steps.append(f"Rank {rank}: HYBRIDAFD_TOKEN=<WORKER_TOKEN> {cmds[f'mac_worker_rank{rank}']}")
    else:
        if "mac_prepare" in cmds:
            mac_steps.append(cmds["mac_prepare"])
        mac_steps.append(cmds["mac_worker"])
    lines.extend(f"  {i}) {step}" for i, step in enumerate(mac_steps, 1))
    lines.extend(["", "Run on Linux GPU host (coordinator):"])
    gpu_steps = [cmds[k] for k in ("gpu_download", "drafter_download", "gpu_prepare") if k in cmds]
    gpu_steps.append(f"HYBRIDAFD_TOKEN=<WORKER_TOKEN> {cmds['gpu_serve']}")
    lines.extend(f"  {i}) {step}" for i, step in enumerate(gpu_steps, 1))
    return "\n".join(lines)


def build_plan_l1_frame(
    payload: dict[str, Any],
    *,
    catalog: Catalog | None = None,
) -> Any:
    """Build an `L1 Plan` `PhaseFrame` via `cli/horizon_tui.py`."""
    if not _HORIZON_TUI_AVAILABLE or _build_l1_plan_frame is None:
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            "Horizon TUI renderer (`cli/horizon_tui.py`) is not available in this build.",
            fix="Use plain-text `--no-tui` or `--json` output.",
        )
    return _build_l1_plan_frame(
        payload,
        catalog=catalog,
        compute_split_fn=compute_split,
        extract_c1_fn=_extract_active_c1_from_prediction,
        mac_wired_cap_fn=mac_wired_cap_gib,
    )


def render_plan_horizon(
    payload: dict[str, Any],
    *,
    view: str = "spectrum",
    width: int = HORIZON_WIDTH,
    height: int | None = HORIZON_HEIGHT,
    color_mode: str = "none",
    theme: str = "dark",
    catalog: Catalog | None = None,
    output_format: str = "ansi",
    focus: str | None = None,
) -> str:
    """Render `./hybridafd plan` as a deterministic `96×22` L1 Plan Horizon TUI frame."""
    if not _HORIZON_TUI_AVAILABLE:
        return format_plan_human(payload)
    if "fidelity_pareto" in payload or "finalist_deck" in payload:
        from cli.plan_overlay import render_plan_overlay
        if width < HORIZON_WIDTH or (height is not None and height < HORIZON_HEIGHT):
            return format_plan_human(payload)
        return render_plan_overlay(payload, focus=focus, color_mode=color_mode, theme=theme, output_format=output_format)
    frame = build_plan_l1_frame(payload, catalog=catalog)
    return render_frame(
        frame,
        view=validate_view(view, default="spectrum"),
        width=width,
        height=height,
        color_mode=color_mode,
        theme=theme,
        output_format=output_format,
    )


def format_plan_interactive(
    payload: dict[str, Any],
    *,
    view: str = "spectrum",
    theme: str = "auto",
    no_tui: bool = False,
    stream: Any = None,
) -> str:
    """Render Horizon L1 Plan TUI + full human details on interactive TTY (unless `--no-tui`), else plain text."""
    out_s = sys.stdout if stream is None else stream
    is_dumb = os.environ.get("TERM", "").strip().lower() == "dumb"
    try:
        is_tty = bool(out_s.isatty())
    except Exception:
        is_tty = False
    overlay = "fidelity_pareto" in payload or "finalist_deck" in payload
    if not _HORIZON_TUI_AVAILABLE or no_tui or is_dumb or not is_tty or not (overlay or "selected" in payload):
        return format_plan_human(payload)
    try:
        size = shutil.get_terminal_size(fallback=(HORIZON_WIDTH, HORIZON_HEIGHT))
        raw_cols = int(size.columns)
        if overlay and (raw_cols < HORIZON_WIDTH or size.lines < HORIZON_HEIGHT):
            return format_plan_human(payload)
    except Exception:
        raw_cols = HORIZON_WIDTH
    if raw_cols < 72:
        return format_plan_human(payload)
    cols = raw_cols
    cmode = detect_color_mode(out_s)
    theme_hint, confirmed = detect_theme_with_confidence(
        out_s,
        requested=theme,
        probe_osc11=(is_tty and cmode != "none"),
    )
    resolved_theme = theme_hint if confirmed else "dark"
    frame_txt = render_plan_horizon(
        payload,
        view=validate_view(view, default="spectrum"),
        width=min(HORIZON_WIDTH, cols) if cols >= HORIZON_WIDTH else cols,
        height=HORIZON_HEIGHT,
        color_mode=cmode,
        theme=resolved_theme,
    )
    human_txt = format_plan_human(payload)
    human_lines = human_txt.splitlines()
    if human_lines and human_lines[0].startswith("HybridAFD Offline "):
        body_txt = "\n".join(human_lines[1:]).lstrip("\n")
    else:
        body_txt = human_txt
    return f"{frame_txt}\n\n{body_txt}" if body_txt else frame_txt

