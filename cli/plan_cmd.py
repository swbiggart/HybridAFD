# SPDX-License-Identifier: Apache-2.0
"""Pure offline hardware planner & split calculator (`./hybridafd plan`).

Zero SSH, zero network calls. Computes exact GPU VRAM and Mac unified-memory
layer splits using one unambiguous backbone layer cutoff (`--local-layers`),
prints measured throughput ONLY when an exact committed receipt matches, and
emits copy-paste commands for each machine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from cli.catalog import (
    Catalog,
    REPO_ROOT,
    backbone_cutoff_for_local_moe_count,
    model_backbone_layers,
    model_layer_stats,
    model_local_layer_bounds,
    model_moe_layer_indices,
)
from cli.errors import HybridAFDError
from cli.ports import DEFAULT_WORKER_PORT

MAC_SCRATCH_GIB = 1.5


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


PROVEN_PRESETS: dict[str, ProvenPreset] = {
    "2x-rtx6000-2mac-tb5-nvme-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-tb5-nvme-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x 96+ GB M5 Ultra (4x TB5 RDMA EP=2, 78 GiB cap, Async-NVMe Engram) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        mac_count=2,
        link_topology="single_10gbe",
        engram_offload="nvme",
        measured_tok_s=133.6,
        measured_label="measured C=1 pooled (10 GbE + 4x TB5 RDMA auto-GID EP=2, 78 GiB cap, Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json",
    ),
    "2x-rtx6000-2mac-dual10gbe-nvme-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-dual10gbe-nvme-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x 96+ GB M5 Ultra (Dual 10GbE Striped, zero TB5, 78 GiB cap, Async-NVMe) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        mac_count=2,
        link_topology="dual_10gbe_striped",
        engram_offload="nvme",
        measured_tok_s=130.8,
        measured_label="measured C=1 pooled (Dual 10GbE Striped EP=2, zero TB5, 78 GiB cap, Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json",
    ),
    "2x-rtx6000-2mac-tb5-tcp-nvme-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-tb5-tcp-nvme-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x 96+ GB M5 Ultra (TB5 Plain TCP EP=2, zero rdma_ctl, 78 GiB cap, Async-NVMe) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=96.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        mac_count=2,
        link_topology="single_10gbe",
        engram_offload="nvme",
        ep_transport="tcp",
        measured_tok_s=124.3,
        measured_label="measured C=1 pooled (10 GbE + TB5 Plain TCP EP=2, zero rdma_ctl, 78 GiB cap, Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json",
    ),
    "2x-rtx6000-2mac-tb5-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-tb5-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x 512 GB M5 Ultra (4x TB5 RDMA EP=2) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        mac_count=2,
        link_topology="single_10gbe",
        engram_offload="rtx_ram",
        measured_tok_s=134.4,
        measured_label="measured C=1 pooled (10 GbE + 4x TB5 RDMA EP=2, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json",
    ),
    "2x-rtx6000-2mac-dual10gbe-dsv41": ProvenPreset(
        name="2x-rtx6000-2mac-dual10gbe-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 2x 512 GB M5 Ultra (Dual 10GbE Striped, zero TB5) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        mac_count=2,
        link_topology="dual_10gbe_striped",
        engram_offload="rtx_ram",
        measured_tok_s=130.6,
        measured_label="measured C=1 pooled (Dual 10GbE Striped EP=2, zero TB5, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json",
    ),
    "2x-rtx6000-512g-dsv41": ProvenPreset(
        name="2x-rtx6000-512g-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 1x 512 GB M5 Ultra — DeepSeek-V4.1-Flash (MXFP4, Adaptive DSpark-7)",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        engram_offload="rtx_ram",
        measured_tok_s=126.3,
        measured_label="measured C=1 pooled (10 GbE, Adaptive DSpark-7, 1x 512 GB M5 Ultra)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json",
    ),
    "2x-rtx6000-nvme-engram-dsv41": ProvenPreset(
        name="2x-rtx6000-nvme-engram-dsv41",
        description="2x RTX PRO 6000 (192 GiB) + 1x 256+ GB M5 Ultra (215 GiB cap, Async-NVMe Engram, 1.7 C=1 / 3.1 GiB peak RSS) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=256.0,
        local_layers=20,
        context_tokens=139264,
        slots=16,
        engram_offload="nvme",
        measured_tok_s=124.8,
        measured_label="measured C=1 pooled (10 GbE, Adaptive DSpark-7, 215 GiB cap, L1/L14 Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json",
    ),
    "1x-rtx6000-256g-dsv41": ProvenPreset(
        name="1x-rtx6000-256g-dsv41",
        description="1x RTX PRO 6000 (96 GiB, TP=1, K=10) + 1x 256+ GB M5 Ultra (215 GiB cap, L10..39 sliced, Async-NVMe Engram) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=1,
        vram_per_gpu_gib=96.0,
        gpu_arch="sm_120",
        mac_ram_gib=256.0,
        local_layers=10,
        context_tokens=131072,
        slots=8,
        engram_offload="nvme",
        measured_tok_s=94.9,
        measured_label="measured C=1 pooled (1x RTX PRO 6000 TP=1 K=10, 10 GbE, 215 GiB cap, Adaptive DSpark-7, Async-NVMe Engram)",
        receipt="benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json",
    ),
    "1x-rtx5090-512g-dsv41": ProvenPreset(
        name="1x-rtx5090-512g-dsv41",
        description="SIM 1x RTX 5090 (31.8 GiB CAP, TP=1, K=0) + 1x 512 GB M5 Ultra (Async-NVMe Engram) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=1,
        vram_per_gpu_gib=32.0,
        gpu_arch="sm_120",
        mac_ram_gib=512.0,
        local_layers=0,
        context_tokens=65536,
        slots=8,
        engram_offload="nvme",
        measured_tok_s=79.5,
        measured_label="simulated 31.8 GiB VRAM cap on RTX PRO 6000 (TP=1 K=0, 10 GbE, Adaptive DSpark-7, Async-NVMe Engram)",
        receipt="benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json",
    ),
    "2x-spark-256g-dsv41": ProvenPreset(
        name="2x-spark-256g-dsv41",
        description="2x DGX Spark GB10 (256 GiB, 400G RoCEv2) + 512 GB M5 Ultra (sim-256 GB cap, 2.5 GbE, K=20) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=128.0,
        gpu_arch="sm_121",
        mac_ram_gib=256.0,
        local_layers=20,
        context_tokens=131072,
        slots=8,
        engram_offload="nvme",
        measured_tok_s=40.2,
        measured_label="measured C=1 pooled (2x DGX Spark + sim-256 GB M5 Ultra, 2.5 GbE, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json",
    ),
    "2x-spark-2x96g-tb5-dsv41": ProvenPreset(
        name="2x-spark-2x96g-tb5-dsv41",
        description="2x DGX Spark GB10 (256 GiB, 400G RoCEv2) + 2x sim-96 GB M5 Ultra (4x TB5 RDMA EP=2, K=20) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=128.0,
        gpu_arch="sm_121",
        mac_ram_gib=96.0,
        local_layers=20,
        context_tokens=53248,
        slots=8,
        mac_count=2,
        link_topology="single_10gbe",
        engram_offload="nvme",
        measured_tok_s=41.1,
        measured_label="measured C=1 pooled (2x DGX Spark + 2x sim-96 GB M5 Ultra 4x TB5 RDMA EP=2, 2.5 GbE, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json",
    ),
    "2x-spark-2x256g-tb5-dsv41": ProvenPreset(
        name="2x-spark-2x256g-tb5-dsv41",
        description="2x DGX Spark GB10 (256 GiB, 400G RoCEv2) + 2x sim-256 GB M5 Ultra (4x TB5 RDMA EP=2, K=8) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=128.0,
        gpu_arch="sm_121",
        mac_ram_gib=256.0,
        local_layers=8,
        context_tokens=131072,
        slots=8,
        mac_count=2,
        link_topology="single_10gbe",
        engram_offload="nvme",
        measured_tok_s=39.6,
        measured_label="measured C=1 pooled (2x DGX Spark + 2x sim-256 GB M5 Ultra 4x TB5 RDMA EP=2, 2.5 GbE, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json",
    ),
    "2x-spark-128g-m5max-dsv41": ProvenPreset(
        name="2x-spark-128g-m5max-dsv41",
        description="2x DGX Spark GB10 (256 GiB, 400G RoCEv2) + Real 128 GB M5 Max (2.5 GbE, K=25) — DeepSeek-V4.1-Flash",
        model="deepseek-v41-flash",
        gpus=2,
        vram_per_gpu_gib=128.0,
        gpu_arch="sm_121",
        mac_ram_gib=128.0,
        local_layers=25,
        context_tokens=53248,
        slots=8,
        engram_offload="nvme",
        measured_tok_s=37.5,
        measured_label="measured C=1 pooled (2x DGX Spark + Real 128 GB M5 Max, 2.5 GbE, Adaptive DSpark-7)",
        receipt="benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json",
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
        return 50.0
    return max(24.0, round(mac_ram_gib * 0.78, 1))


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
        return (
            p.model == slug
            and p.gpus == gpus
            and abs((p.gpus * p.vram_per_gpu_gib) - total_vram_gib) < 0.5
            and p.gpu_arch == gpu_arch
            and p.mac_count == mac_count
            and p.link_topology == link_topology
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
    drafter = model.get("drafter")
    drafter_gib = float(drafter["gib"]) if isinstance(drafter, dict) else 0.0
    engram_gib = float(model.get("engram_gib", 0.0))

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
    kv_per_131k = float(model.get("kv_gib_per_131k_slot", 1.5))
    kv_gib = round(kv_per_131k * (ctx / 131072.0) * n_slots, 2)

    # Reserve realistic CUDA runtime headroom (KV cache is budgeted explicitly above)
    vram_headroom = min(4.0 * gpus, max(1.0 * gpus, round(total_vram_gib * 0.04, 2)))
    usable_vram = round(max(0.0, total_vram_gib - vram_headroom), 2)
    wired_cap = mac_wired_cap_gib(mac_ram_gib)
    mac_count_unsupported = (mac_count > 1 and model["slug"] != "deepseek-v41-flash")
    dual_topo_unsupported = (link_topology == "dual_10gbe_striped" and (mac_count < 2 or model["slug"] != "deepseek-v41-flash"))
    eff_mac_count = max(1, min(2, int(mac_count)))
    mac_per_layer = float(model.get("mac_per_layer_gib", per_layer))
    per_layer_per_mac = mac_per_layer / float(eff_mac_count)

    # Max local MoE layers that fit in usable GPU VRAM
    vram_avail_for_layers = usable_vram - base_coord - drafter_gib - kv_gib
    if vram_avail_for_layers < 0:
        max_local_moe_vram = -1
    else:
        max_local_moe_vram = min(total_moe - 1, int(math.floor(vram_avail_for_layers / per_layer)))

    # Min local MoE layers needed so remote MoE layers fit in each Mac's wired RAM (EP=2 halves per-Mac experts!)
    mac_avail_for_layers = wired_cap - MAC_SCRATCH_GIB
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
    else:
        if max_k_backbone >= min_k_backbone >= 0 and max_local_moe_vram >= min_local_moe_mac and max_local_moe_vram >= 0:
            default_k = int(model.get("default_local_layers", min_k_backbone))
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

    gpu_weights_gib = round(base_coord + drafter_gib + local_moe * per_layer, 2)
    gpu_total_gib = round(gpu_weights_gib + kv_gib, 2)
    mac_weights_gib = round(remote_moe * per_layer_per_mac, 2)
    mac_total_gib = round(mac_weights_gib + MAC_SCRATCH_GIB, 2)

    # Engram host-RAM truth: auto pins L1+L14 (188.8 GiB) in RAM on >= 220 GiB hosts,
    # or streams BOTH L1+L14 via 24-thread async-NVMe pread (<= 8 GiB RSS) on low-RAM hosts.
    if engram_gib > 0.0:
        if engram_offload == "nvme":
            engram_host_ram_gib = 0.0
            engram_note = (
                "Async-NVMe offload for L1 + L14 (`--engram-offload nvme` / `AFD_ENGRAM_OFFLOAD=nvme`, "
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
                "`--engram-offload auto` automatically uses L1+L14 async-NVMe <= 8 GiB RSS on < 220 GB hosts, "
                "or pass `--engram-offload nvme` explicitly)."
            )
    else:
        engram_host_ram_gib = 0.0
        engram_note = ""

    fits = (
        not rank1_unsupported_model
        and not rank1_needs_2gpu
        and not rank1_order_invalid
        and not mac_count_unsupported
        and not dual_topo_unsupported
        and min_model_k <= k0 <= k1 <= max_model_k
        and k1 < backbone_layers
        and remote_moe >= 1
        and (model["slug"] != "qwen35-122b-q8" or gpus == 1)
        and (model["slug"] == "nemotron-3-super-120b-nvfp4" or k1 == k0)
        and gpu_total_gib <= usable_vram + 0.05
        and mac_total_gib <= wired_cap + 0.05
    )

    # Exact receipt match ONLY — never label unmeasured context/slots/hardware as "measured"!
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
    mac_dir = f"~/models/{slug}-mac"
    gpu_dir = f"/srv/models/{slug}-gpu"
    default_port = 29951 if slug == "minimax-m3-nvfp4" else DEFAULT_WORKER_PORT
    gpus_flag = f" --gpus {gpus}" if (gpus > 1 or (slug == "deepseek-v41-flash" and gpus == 1)) else ""
    rank1_flag = f" --rank1-local-layers {k1}" if k1 > k0 else ""
    has_ext_drafter = isinstance(drafter, dict) and not bool(drafter.get("bundled", False)) and bool(drafter.get("repo"))
    drafter_dir = f"/srv/models/{slug}-drafter"
    drafter_flag = f" --drafter {drafter_dir}" if has_ext_drafter else ""
    engram_flag = f" --engram-offload {engram_offload}" if (engram_gib > 0.0 and engram_offload != "auto") else ""
    serve_weights_dir = f"{gpu_dir}-prepared" if slug == "deepseek-v41-flash" else gpu_dir

    if eff_mac_count == 2:
        if link_topology == "dual_10gbe_striped":
            mac_worker_r0 = (
                f"./hybridafd worker --model {slug} --weights {mac_dir} --local-layers {k0}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 0 --link-topology dual_10gbe_striped"
            )
            mac_worker_r1 = (
                f"./hybridafd worker --model {slug} --weights {mac_dir} --local-layers {k0}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 1 --link-topology dual_10gbe_striped"
            )
            serve_topo_flags = f" --link-topology dual_10gbe_striped --worker-peer1 <RANK1_MAC_IP>:{default_port}"
        else:
            ep_tr_flag = (
                " --ep-transport tcp"
                if (matched_preset is not None and matched_preset.ep_transport == "tcp")
                else ""
            )
            mac_worker_r0 = (
                f"./hybridafd worker --model {slug} --weights {mac_dir} --local-layers {k0}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 0{ep_tr_flag} --rdma-peer <RANK1_MAC_IP>"
            )
            mac_worker_r1 = (
                f"./hybridafd worker --model {slug} --weights {mac_dir} --local-layers {k0}{gpus_flag} "
                f"--port {default_port} --ep-world 2 --ep-rank 1{ep_tr_flag}"
            )
            serve_topo_flags = ""
        commands: dict[str, str] = {
            "mac_download": f"./hybridafd download --model {slug} --role mac --local-layers {remote_start} --dir {mac_dir}",
            "mac_worker": mac_worker_r0,
            "mac_worker_rank0": mac_worker_r0,
            "mac_worker_rank1": mac_worker_r1,
            "gpu_download": f"./hybridafd download --model {slug} --role gpu --local-layers {remote_start} --dir {gpu_dir}",
            "gpu_serve": (
                f"./hybridafd serve --model {slug} --weights {serve_weights_dir} --local-layers {k0}{rank1_flag}{gpus_flag}"
                f"{drafter_flag}{engram_flag} --worker <RANK0_MAC_IP>:{default_port}{serve_topo_flags}"
            ),
        }
    else:
        commands = {
            "mac_download": f"./hybridafd download --model {slug} --role mac --local-layers {remote_start} --dir {mac_dir}",
            "mac_worker": f"./hybridafd worker --model {slug} --weights {mac_dir} --local-layers {k0}{rank1_flag}{gpus_flag} --port {default_port}",
            "gpu_download": f"./hybridafd download --model {slug} --role gpu --local-layers {remote_start} --dir {gpu_dir}",
            "gpu_serve": (
                f"./hybridafd serve --model {slug} --weights {serve_weights_dir} --local-layers {k0}{rank1_flag}{gpus_flag}"
                f"{drafter_flag}{engram_flag} --worker <MAC_LAN_IP>:{default_port}"
            ),
        }
    if slug == "deepseek-v41-flash":
        commands["gpu_prepare"] = (
            f"python3 slicer/prepare_dsv41_gpu.py --src {gpu_dir} --dst {serve_weights_dir} --local-layers {k0} --pack-engram"
        )
    if has_ext_drafter:
        commands["drafter_download"] = f"hf download {drafter['repo']} --local-dir {drafter_dir}"

    reason = None
    if not fits:
        if mac_count_unsupported:
            reason = f"--mac-count 2 (EP=2) is currently supported for deepseek-v41-flash (got {model['slug']})."
        elif dual_topo_unsupported:
            reason = "--link-topology dual_10gbe_striped requires --mac-count 2 and --model deepseek-v41-flash."
        elif model["slug"] == "qwen35-122b-q8" and gpus > 1:
            reason = f"{model['slug']} runs on 1 CUDA GPU (--gpus 1); tensor-parallel ranks are not supported for this model."
        elif rank1_unsupported_model or (k1 > k0 and model["slug"] != "nemotron-3-super-120b-nvfp4"):
            reason = f"--rank1-local-layers is not supported for {model['slug']}."
        elif rank1_needs_2gpu:
            reason = "--rank1-local-layers requires 2 local GPUs (--gpus 2)."
        elif rank1_order_invalid:
            reason = f"--rank1-local-layers ({k1}) must be >= --local-layers ({k0})."
        elif not (min_model_k <= k0 <= k1 <= max_model_k):
            reason = (
                f"{model['slug']} engine requires --local-layers in [{min_model_k}, {max_model_k}] "
                f"(got K0={k0}, K1={k1})."
            )
        elif gpu_total_gib > usable_vram + 0.05:
            reason = (
                f"GPU VRAM {total_vram_gib:.0f} GiB (usable {usable_vram:.1f} GiB) cannot fit "
                f"base+KV ({base_coord + drafter_gib + kv_gib:.1f} GiB) + {local_moe} local MoE layers ({gpu_total_gib:.1f} GiB)."
            )
        elif mac_total_gib > wired_cap + 0.05:
            reason = f"Mac wired RAM cap {wired_cap:.0f} GiB cannot hold {remote_moe} remote MoE layers ({mac_total_gib:.1f} GiB/Mac)."
        else:
            reason = f"No feasible backbone layer split K in [{min_k_backbone}, {max_k_backbone}]."

    return {
        "model": slug,
        "name": model["name"],
        "quant": model["quant"],
        "wire_format": "bf16",
        "fits": fits,
        "reason": reason,
        "hardware": {
            "gpus": gpus,
            "total_vram_gib": total_vram_gib,
            "usable_vram_gib": usable_vram,
            "gpu_arch": gpu_arch,
            "mac_count": eff_mac_count,
            "mac_ram_gib": mac_ram_gib,
            "mac_wired_cap_gib": wired_cap,
            "link_topology": link_topology,
        },
        "split": {
            "backbone_layers": backbone_layers,
            "total_layers": total_moe,
            "local_layers": k0,
            "rank1_local_layers": k1 if k1 > k0 else None,
            "remote_start_layer": remote_start,
            "local_moe_layers": local_moe,
            "remote_layers": remote_moe,
            "feasible_k_range": [min_k_backbone, max_k_backbone] if max_k_backbone >= min_k_backbone else [],
            "gpu_weights_gib": gpu_weights_gib,
            "kv_cache_gib": kv_gib,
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


def _active_presets(cat: Catalog) -> dict[str, ProvenPreset]:
    """Return presets whose model slug is active in catalog.json and whose receipt file exists."""
    models_by_slug = {str(m["slug"]): m for m in cat.public_models(include_lab=False)}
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


def run_plan_cmd(args: Any, *, catalog: Catalog | None = None) -> dict[str, Any]:
    """Execute `./hybridafd plan` (pure offline, zero SSH)."""
    cat = catalog or Catalog.load()
    active_presets = _active_presets(cat)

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
                    "receipt": p.receipt,
                }
                for p in active_presets.values()
            ],
        }

    preset_name = getattr(args, "preset", None)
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
    else:
        vram_arg = getattr(args, "vram", None)
        mac_arg = getattr(args, "mac_ram", None)
        if vram_arg is None or mac_arg is None:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                "Provide either `--preset <name>` or both `--vram <GiB>` and `--mac-ram <GiB>`.",
                fix="Example: `./hybridafd plan --vram 192 --gpus 2 --mac-ram 512 --model deepseek-v41-flash` or `./hybridafd plan --list-presets`.",
            )
        gpus = int(getattr(args, "gpus", 1) or 1)
        if gpus not in (1, 2):
            raise HybridAFDError("ERR_INVALID_ARGS", f"--gpus must be 1 or 2 (got {gpus}).")
        total_vram = float(vram_arg) * gpus if bool(getattr(args, "vram_per_gpu", False)) else float(vram_arg)
        gpu_arch = str(getattr(args, "gpu_arch", "sm_120") or "sm_120")
        mac_ram = float(mac_arg)
        model_arg = getattr(args, "model", None) or "auto"

    requested_k = getattr(args, "local_layers", None)
    requested_rank1_k = getattr(args, "rank1_local_layers", None)
    ctx = getattr(args, "context", None)
    slots = getattr(args, "slots", None)
    raw_mac_count = getattr(args, "mac_count", None)
    mac_count = int(raw_mac_count if raw_mac_count is not None else (preset.mac_count if preset else 1))
    if mac_count not in (1, 2):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--mac-count must be 1 or 2 (got {mac_count}).")
    raw_link_topo = getattr(args, "link_topology", None)
    link_topology = str(raw_link_topo if raw_link_topo is not None else (preset.link_topology if preset else "single_10gbe"))
    if link_topology not in ("single_10gbe", "dual_10gbe_striped"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--link-topology must be single_10gbe or dual_10gbe_striped (got {link_topology!r}).")
    raw_engram = getattr(args, "engram_offload", None)
    engram_offload = str(raw_engram if raw_engram is not None else (preset.engram_offload if preset else "auto"))
    if engram_offload not in ("auto", "rtx_ram", "nvme", "l14_nvme"):
        raise HybridAFDError("ERR_INVALID_ARGS", f"--engram-offload must be auto, rtx_ram, nvme, or l14_nvme (got {engram_offload!r}).")

    if model_arg == "auto":
        candidates = [
            compute_split(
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
                requested_k=requested_k,
                requested_rank1_k=requested_rank1_k,
                preset=preset,
                active_presets=active_presets,
            )
            for m in cat.public_models(include_lab=False)
        ]
        feasible = [c for c in candidates if c["fits"]]
        if not feasible:
            if requested_rank1_k is not None:
                nemo_cand = next((c for c in candidates if c["model"] == "nemotron-3-super-120b-nvfp4"), None)
                nemo_reason = (nemo_cand or {}).get("reason") or ""
                if "--rank1-local-layers" in nemo_reason or "engine requires --local-layers" in nemo_reason:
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
        feasible.sort(key=lambda c: c["split"]["gpu_weights_gib"] + c["split"]["mac_weights_gib"] * mac_count, reverse=True)
        selected = feasible[0]
        return {
            "ok": True,
            "mode": "offline_plan",
            "preset": preset_name,
            "selected": selected,
            "candidates": candidates,
        }

    model = cat.get_model(model_arg)
    selected = compute_split(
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
        requested_k=requested_k,
        requested_rank1_k=requested_rank1_k,
        preset=preset,
        active_presets=active_presets,
    )
    if not selected["fits"]:
        reason = selected["reason"] or "Model does not fit hardware."
        if (
            "engine requires --local-layers" in reason
            or "--rank1-local-layers" in reason
            or "--mac-count" in reason
            or "--link-topology" in reason
            or "runs on 1 CUDA GPU" in reason
            or "requires 2 local Blackwell GPUs" in reason
        ):
            code = "ERR_INVALID_ARGS"
        elif "Mac wired" in reason:
            code = "ERR_MAC_MEMORY_CAP"
        else:
            code = "ERR_VRAM_CAP"
        raise HybridAFDError(code, reason, details={"plan": selected})

    return {
        "ok": True,
        "mode": "offline_plan",
        "preset": preset_name,
        "selected": selected,
    }


def format_plan_human(payload: dict[str, Any]) -> str:
    """Format `./hybridafd plan` output for human operators."""
    if "presets" in payload:
        lines = ["HybridAFD Receipt-Backed Presets (offline):"]
        for p in payload["presets"]:
            k_str = (
                f"K0={p['local_layers']}/K1={p['rank1_local_layers']}"
                if p.get("rank1_local_layers")
                else f"K={p['local_layers']:2d}"
            )
            lines.append(
                f"  {p['name']:30s}  {k_str:11s}  "
                f"{p['tok_s']:5.1f} tok/s [measured]  {p['description']}"
            )
        return "\n".join(lines)

    sel = payload["selected"]
    hw = sel["hardware"]
    sp = sel["split"]
    perf = sel["performance"]
    cmds = sel["commands"]

    if sp.get("rank1_local_layers"):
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

    tp_line = (
        f"  Throughput : {perf['tok_s']:.1f} tok/s ({perf['label']})"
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
        f"  Wire       : BF16 exact (TCP only)",
        tp_line,
    ]
    if sp.get("engram_note"):
        lines.append(f"  Engram     : {sp['engram_note']}")
    if mac_count > 1:
        lines.extend([
            "",
            "Run on Mac Rank 0 & Rank 1 (EP=2 workers):",
            f"  1) {cmds['mac_download']}",
            f"  2) Rank 0: HYBRIDAFD_TOKEN=<WORKER_TOKEN> {cmds['mac_worker_rank0']}",
            f"  3) Rank 1: HYBRIDAFD_TOKEN=<WORKER_TOKEN> {cmds['mac_worker_rank1']}",
            "",
            "Run on Linux GPU host (coordinator):",
        ])
    else:
        lines.extend([
            "",
            "Run on Mac (worker):",
            f"  1) {cmds['mac_download']}",
            f"  2) {cmds['mac_worker']}",
            "",
            "Run on Linux GPU host (coordinator):",
        ])
    step = 1
    lines.append(f"  {step}) {cmds['gpu_download']}")
    step += 1
    if cmds.get("gpu_prepare"):
        lines.append(f"  {step}) {cmds['gpu_prepare']}")
        step += 1
    if cmds.get("drafter_download"):
        lines.append(f"  {step}) {cmds['drafter_download']}")
        step += 1
    lines.append(f"  {step}) HYBRIDAFD_TOKEN=<WORKER_TOKEN> {cmds['gpu_serve']}")
    return "\n".join(lines)
