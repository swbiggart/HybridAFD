# SPDX-License-Identifier: Apache-2.0
"""HybridAFD v0.1 Zero-SSH Per-Machine CLI (`./hybridafd`).

Pure Python 3.9+ stdlib. Zero SSH probing, zero remote orchestration magic.
Six explicit, machine-local subcommands:
  plan | download | worker | serve | tune | monitor
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from cli.catalog import Catalog, CatalogValidationError
from cli.download_cmd import format_download_human, run_download_cmd
from cli.errors import HybridAFDError, error_codes_schema
try:
    from cli.horizon_tui import VIEW_MODES
except ImportError:  # v0.1.0 export without horizon_tui
    VIEW_MODES = ("quiet", "spectrum", "delta", "layers")
from cli.monitor_cmd import format_monitor_human, run_monitor_cmd
from cli.plan_cmd import (
    PROVEN_PRESETS as PROVEN_PRESETS,
    _active_presets,
    format_plan_human as format_plan_human,
    format_plan_interactive,
    run_plan_cmd,
)
from cli.ports import (
    DEFAULT_API_PORT,
    DEFAULT_RDMA_PORT,
    DEFAULT_STATS_PORT,
    DEFAULT_TP_PORT,
    DEFAULT_WORKER_PORT,
)
from cli.schemas import CLI_SCHEMA
from cli.serve_cmd import format_serve_human, run_serve_cmd
from cli.tune_cmd import QUANT_FAMILIES, format_tune_human, run_tune_cmd
from cli.worker_cmd import format_worker_human, run_worker_cmd

from cli import __version__ as CLI_VERSION
LINK_TOPOLOGY_CHOICES = (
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


def _active_quant_choices() -> tuple[str, ...]:
    """Derive `--quant` choices dynamically from the active catalog's public models."""
    try:
        cat = Catalog.load()
        active = {
            str(m.get("quant_family", "")).strip()
            for m in cat.public_models(include_lab=False)
            if m.get("quant_family")
        }
        ordered = tuple(q for q in QUANT_FAMILIES if q in active)
        if ordered:
            return ("all",) + ordered
    except Exception:
        pass
    return ("all",) + tuple(QUANT_FAMILIES)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="./hybridafd",
        description=(
            f"HybridAFD v{CLI_VERSION} — Zero-SSH per-machine CLI for Blackwell GPU + Apple Silicon "
            "Attention-FFN Disaggregation (TCP-only, BF16 wire default)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"hybridafd {CLI_VERSION}")
    parser.add_argument(
        "--help-json",
        action="store_true",
        help="Emit machine-readable JSON schema of all subcommands, flags, launch models, presets, and error codes.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # 1. plan (pure offline calculator)
    p_plan = sub.add_parser("plan", help="Pure offline VRAM/RAM split calculator & benchmark predictor (zero SSH, zero network).")
    p_plan.add_argument("--preset", help="Proven hardware+model preset name (use --list-presets to inspect).")
    p_plan.add_argument("--list-presets", action="store_true", help="List proven hardware presets and exit.")
    p_plan.add_argument("--lock", default=None, help="Path to hybridafd.lock.json (hybridafd.placement_plan.v1) for Tier-1 measured-ceiling predictions.")
    p_plan.add_argument("--vram", type=float, help="Total GPU VRAM in GiB (or per-GPU with --vram-per-gpu).")
    p_plan.add_argument("--vram-per-gpu", action="store_true", help="Treat --vram as per-GPU VRAM and multiply by --gpus.")
    p_plan.add_argument("--gpus", type=int, default=None, choices=(1, 2), help="Number of GPUs (1 or 2; default 1).")
    p_plan.add_argument(
        "--gpu-arch",
        choices=("sm_120", "sm_121", "sm_90a", "sm_90", "sm_89", "sm_86", "sm_80"),
        default=None,
        help="CUDA compute capability target (defaults to sm_120 or derived from --gpu-sku).",
    )
    p_plan.add_argument(
        "--gpu-sku",
        default=None,
        help="Bundled GPU Silicon Receipt SKU ID (e.g. nvidia_rtx_5090, nvidia_rtx_5080, nvidia_rtx_4090, nvidia_rtx_3090, nvidia_rtx_pro_6000_maxq, nvidia_rtx_pro_6000, nvidia_h100_pcie, nvidia_h200_sxm, nvidia_dgx_spark_gb10).",
    )
    p_plan.add_argument("--mac-ram", type=float, help="Apple Silicon unified memory in GiB (per Mac when --mac-count 2).")
    p_plan.add_argument("--mac-sku", default=None, help="Bundled Apple Silicon Receipt SKU ID (e.g. apple_m5_ultra_80c, apple_m5_max_40c, apple_m4_pro_20c).")
    p_plan.add_argument("--mac-count", type=int, default=None, choices=(1, 2), help="Number of Apple Silicon Macs (1 or 2; 2 = EP=2 sharded experts for deepseek-v41-flash).")
    p_plan.add_argument("--host-ram", type=float, default=64.0, help="Linux GPU host usable RAM in GiB (default 64.0).")
    p_plan.add_argument("--link-class", default=None, choices=("1gbe", "2.5gbe", "10gbe", "25gbe", "40g_usb4", "80g_tb5", "100gbe", "tb5_pcie_100gbe", "400g_roce"), help="Physical fabric link class for predicted throughput.")
    p_plan.add_argument("--link-topology", default=None, choices=LINK_TOPOLOGY_CHOICES, help="Transport topology: single_10gbe, dual_10gbe_striped, single_25gbe, dual_25gbe_striped, single_100gbe, dual_100gbe_striped, direct_tb_ip, single_40g_usb4, dual_40g_usb4, or single_80g_tb5.")
    p_plan.add_argument("--engram-offload", default=None, choices=("auto", "rtx_ram", "nvme", "l14_nvme"), help="DeepSeek-V4.1 Engram offload mode: auto (RAM >=220 GiB else NVMe <=8 GiB), rtx_ram, nvme (L1+L14), or l14_nvme.")
    p_plan.add_argument("--ple-offload", default=None, choices=("auto", "ram", "rtx_ram", "nvme"), help="Qwen4-35B-A3B L2 PLE offload mode: auto, ram (host/unified RAM), rtx_ram, or nvme.")
    p_plan.add_argument("--standalone", default=None, choices=("gpu", "mac"), help="Plan a single-machine standalone run (1x CUDA GPU or 1x Apple Silicon Mac) instead of a split rig.")
    p_plan.add_argument("--model", default=None, help="Catalog model slug or 'auto'.")
    p_plan.add_argument(
        "--goal",
        default="balanced",
        metavar="{c1,prefill,batch,context,balanced}",
        help="Objective physics optimization goal: c1, prefill, batch, context, or balanced (default: balanced).",
    )
    p_plan.add_argument("--min-quality", default=None, choices=("tier_a", "tier_b", "tier_c", "tier_d"), help="Minimum fidelity tier floor (tier_a=BF16/FP16, tier_b=FP8/Q8, tier_c=FP4/Q4, tier_d=<=3-bit).")
    p_plan.add_argument("--allow-compressed", action="store_true", help="Allow Tier D (<=3-bit) models even when Tier A-C siblings fit.")
    p_plan.add_argument("--all-quants", action="store_true", help="Show all sibling quantizations instead of preferring the best fidelity tier per model family.")
    p_plan.add_argument("--min-tok-s", type=float, default=None, help="Minimum active C=1 decode throughput floor in tok/s.")
    p_plan.add_argument("--min-ctx", type=int, default=None, help="Minimum usable context length floor in tokens.")
    # Opt-in BYO-eval ranking flags (require explicit --intelligence-file; zero bundled opinionated IQ scores)
    p_plan.add_argument("--intelligence-file", default=None, help="Path to user-supplied model_intelligence.v1 JSON file (opt-in BYO-eval Pareto ranking).")
    p_plan.add_argument("--fidelity-report", metavar="PATH", help="Read a local quant quality report as a separate KL vs speed frontier.")
    p_plan.add_argument("--speed-metric", choices=("c1_tok_s", "c8_agg_tok_s", "prefill_32k_tok_s"),
                        help="Speed axis for --fidelity-report (default c1_tok_s).")
    p_plan.add_argument("--finalists", metavar="PATH", help="Read a local finalist deck with paired results and reference controls.")
    p_plan.add_argument("--iq-domain", default=None, help=argparse.SUPPRESS)
    p_plan.add_argument("--workload-profile", default=None, choices=("interactive", "coding"), help=argparse.SUPPRESS)
    p_plan.add_argument("--iq-weight", type=float, default=None, help=argparse.SUPPRESS)
    p_plan.add_argument("--floor-mode", default=None, choices=("lower_band", "point"), help=argparse.SUPPRESS)
    p_plan.add_argument("--local-layers", type=int, default=None, help="Override local backbone layer cutoff K.")
    p_plan.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 backbone layer cutoff K1.")
    p_plan.add_argument("--context", type=int, default=None, help="Target context length in tokens.")
    p_plan.add_argument("--slots", type=int, default=None, help="Concurrent KV slots.")
    p_plan.add_argument("--kv-pool-tokens", type=int, default=None, help="Optional D26 pooled paged KV total token budget (overrides slots * context multiplication).")
    p_plan.add_argument("--view", default="spectrum", choices=VIEW_MODES, help="Horizon TUI view mode for interactive terminals: spectrum (default), layers, quiet, or delta.")
    p_plan.add_argument("--theme", default="auto", choices=("auto", "dark", "light", "adaptive"), help="Terminal background theme (default auto via live OSC 11, dark fallback when unconfirmed; dark, light, or adaptive).")
    p_plan.add_argument("--no-tui", action="store_true", help="Disable interactive Horizon TUI output and print plain text.")
    p_plan.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 2. download (role-specific HF downloader + offline validator)
    p_dl = sub.add_parser("download", help="Download role-specific shards via `hf download` or validate offline `--weights`.")
    p_dl.add_argument("--model", required=True, help="Catalog model slug.")
    p_dl.add_argument("--role", required=True, choices=("mac", "gpu", "standalone", "drafter"), help="Host role (mac worker, gpu coordinator, standalone full checkpoint, or opt-in drafter).")
    p_dl.add_argument("--drafter-id", default=None, help="Optional drafter id from catalog optional_drafters when --role drafter (e.g. dflash2).")
    p_dl.add_argument("--local-layers", type=int, default=None, help="Backbone layer cutoff K (first remote layer on Mac).")
    p_dl.add_argument("--local-layer-mask", default=None, help="Optional non-contiguous local GPU layer mask (hex 0x... or comma ranges like '6-17,20-23').")
    p_dl.add_argument("--dir", help="Target local directory for resumable HF download.")
    p_dl.add_argument("--index", default=None, help="Optional local model.safetensors.index.json path for offline shard planning.")
    p_dl.add_argument("--weights", help="Validate an existing local checkpoint directory offline (zero HF calls).")
    p_dl.add_argument("--dry-run", action="store_true", help="Print the exact `hf download` command without running it.")
    p_dl.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 3. worker (Mac Apple Silicon Metal 4 worker)
    p_w = sub.add_parser("worker", help="Run the Apple Silicon Metal 4 routed-MoE worker (TCP-only, token-authenticated).")
    p_w.add_argument("--probe-only", action="store_true", help="Launch weightless probe-only daemon (zero model/weights, 0 GiB model memory) for cluster probing and tuning digest queries.")
    p_w.add_argument("--lock", default=None, help="Path to hybridafd.lock.json (hybridafd.placement_plan.v1) to populate model, layer cutoff, and topology.")
    p_w.add_argument("--model", default=None, help="Catalog model slug (required unless --probe-only or --lock).")
    p_w.add_argument("--weights", default=None, help="Local Mac checkpoint directory (required unless --probe-only).")
    p_w.add_argument("--remote-quant", choices=("nvfp4",), help="Experimental GLM-5.3-Flash NVFP4 expert worker. Requires --direct-hf and the full NVFP4 checkpoint.")
    p_w.add_argument("--local-layers", type=int, default=None, help="First remote layer K (or rank-0 cutoff K0 when --rank1-local-layers is set).")
    p_w.add_argument("--local-layer-mask", default=None, help="Optional non-contiguous local GPU layer mask (hex 0x... or comma ranges like '6-17,20-23').")
    p_w.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 cutoff K1 (Mac serves >= K1; printed serve 1-liner includes --gpus 2 --rank1-local-layers K1).")
    p_w.add_argument("--gpus", type=int, default=None, choices=(1, 2), help="Optional GPU count (1 or 2) to include in printed copy-paste `serve` command.")
    p_w.add_argument("--bind", default=None, help="Bind IPv4 address (auto-detects LAN IP if omitted).")
    p_w.add_argument("--port", type=int, default=None, help=f"TCP listen port (default {DEFAULT_WORKER_PORT}).")
    p_w.add_argument("--token", default=None, help="Shared-secret handshake token (or HYBRIDAFD_TOKEN; auto-generated if omitted).")
    p_w.add_argument("--allow-peer", default=None, help="Optional single peer IPv4 allowlist (GPU coordinator IP on 1-Mac/Rank 0; Rank 0 Mac IP for TB5 RDMA bootstrap on --ep-rank 1).")
    p_w.add_argument("--unsafe-no-auth", action="store_true", help="Explicitly disable token authentication (unsafe).")
    p_w.add_argument("--tuning", default=None, help="Path to Autotuning JSON table.")
    p_w.add_argument("--direct-hf", action="store_true", help="Load unmodified official HF checkpoints directly via F_NOCACHE pread (zero mmap, zero conversion across BF16/FP8/MXFP4/NVFP4).")
    p_w.add_argument("--binary", default=None, help="Explicit path to Metal worker binary.")
    p_w.add_argument("--ep-world", type=int, default=None, choices=(1, 2), help="Expert-parallel Mac worker world size (1 or 2; default 1 or lockfile).")
    p_w.add_argument("--ep-rank", type=int, default=0, choices=(0, 1), help="Expert-parallel Mac rank (0 or 1).")
    p_w.add_argument("--ep-transport", default="auto", choices=("auto", "rdma", "tcp"), help="EP=2 inter-Mac transport: auto (RDMA with TCP fallback), rdma (TB5 RDMA), or tcp (direct TCP).")
    p_w.add_argument("--link-topology", default=None, choices=LINK_TOPOLOGY_CHOICES, help="Transport topology: single_10gbe, dual_10gbe_striped, single_25gbe, dual_25gbe_striped, single_100gbe, dual_100gbe_striped, dual_40g_usb4, or single_40g_usb4 (default single_10gbe or lockfile).")
    p_w.add_argument("--rdma-peer", default=None, help="Rank 1 peer IPv4 for TB5 RDMA bootstrap (required when --ep-world 2 --ep-rank 0 in single_10gbe mode).")
    p_w.add_argument("--rdma-bind", default=None, help="Rank 1 listen IPv4 for TB5 RDMA bootstrap (defaults to --bind).")
    p_w.add_argument("--rdma-port", type=int, default=DEFAULT_RDMA_PORT, help=f"Bootstrap TCP port for TB5 RDMA QP exchange (default {DEFAULT_RDMA_PORT}).")
    p_w.add_argument("--rdma-devs", default=None, help="Comma-separated Apple TB5 RDMA devices (e.g. rdma_en2,rdma_en13,rdma_en3,rdma_en4).")
    p_w.add_argument("--rdma-gid", default="auto", help="RDMA GID index for TB5 RDMA QP setup (integer index or 'auto').")
    p_w.add_argument("--strict", action="store_true", help="Escalate soft warnings to hard failures.")
    p_w.add_argument("--dry-run", action="store_true", help="Run sanity checks and print launch command without executing.")
    p_w.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 4. serve (Linux GPU CUDA coordinator or single-machine --standalone server)
    p_s = sub.add_parser("serve", help="Run the Linux Blackwell CUDA coordinator (or single-machine --standalone GPU/Mac server).")
    p_s.add_argument("--lock", default=None, help="Path to hybridafd.lock.json (hybridafd.placement_plan.v1) to populate model, layer cutoff, offload, and topology.")
    p_s.add_argument("--model", default=None, help="Catalog model slug (required unless --lock is provided).")
    p_s.add_argument("--weights", required=True, help="Local GPU or standalone checkpoint directory.")
    p_s.add_argument("--no-thinking", action="store_true", help="Disable thinking on the model server.")
    p_s.add_argument("--standalone", action="store_true", help="Run single-machine standalone inference (1x CUDA GPU on Linux or 1x Apple Silicon Mac on macOS; no remote worker).")
    p_s.add_argument("--local-layers", type=int, default=None, help="Local GPU backbone layer cutoff K (sets TF_AFD_LOCAL_LAYERS / AFD_LOCAL_LAYERS).")
    p_s.add_argument("--local-layer-mask", default=None, help="Optional non-contiguous local GPU layer mask (sets TF_AFD_LOCAL_LAYER_MASK).")
    p_s.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 backbone layer cutoff K1 (sets TF_AFD_RANK1_LOCAL_LAYERS; implies --gpus 2).")
    p_s.add_argument("--gpus", type=int, default=None, choices=(1, 2), help="Number of GPUs in TP world (1 or 2; use with --tp-rank 0|1 for 2x 1-GPU DGX Spark).")
    p_s.add_argument("--tp-rank", type=int, default=None, choices=(0, 1), help="Multi-host TP=2 rank (0=coordinator, 1=rank-1 daemon for 2x DGX Spark).")
    p_s.add_argument("--tp-master", default=None, help="Multi-host TP=2 Rank 0 IPv4 address (sets AFD_TP_MASTER).")
    p_s.add_argument("--tp-port", type=int, default=DEFAULT_TP_PORT, help=f"Multi-host TP=2 control TCP port (default {DEFAULT_TP_PORT}, sets AFD_TP_PORT).")
    p_s.add_argument("--worker", default=None, help="Running Mac worker TCP address (`<ip>:<port>`; required unless --tp-rank 1).")
    p_s.add_argument("--link-topology", default=None, choices=LINK_TOPOLOGY_CHOICES, help="Transport topology: single_10gbe (default or lockfile), dual_10gbe_striped, single_25gbe, dual_25gbe_striped, single_100gbe, dual_100gbe_striped, dual_40g_usb4, or single_40g_usb4.")
    p_s.add_argument("--worker-peer1", default=None, help="Rank 1 Mac worker TCP address (`<ip>[:<port>]`, required for --link-topology dual_10gbe_striped).")
    p_s.add_argument("--nic0-iface", default=None, help="Optional Linux NIC0 interface name for SO_BINDTODEVICE (e.g. enp74s0).")
    p_s.add_argument("--nic0-src-ip", default=None, help="Optional NIC0 source IPv4 for bind(src_ip).")
    p_s.add_argument("--nic1-iface", default=None, help="Optional Linux NIC1 interface name for SO_BINDTODEVICE (e.g. enp3s0).")
    p_s.add_argument("--nic1-src-ip", default=None, help="Optional NIC1 source IPv4 for bind(src_ip).")
    p_s.add_argument("--dspark-block", type=int, default=None, help="DSpark max draft block size (1..8; default 7 for deepseek-v41-flash).")
    p_s.add_argument("--dspark-policy", default=None, choices=("adaptive", "fixed"), help="DSpark depth policy: adaptive (per-position acceptance EMA, default) or fixed.")
    p_s.add_argument("--dspark-min-k", type=int, default=None, help="Minimum adaptive DSpark draft length (1..dspark-block; default 1).")
    p_s.add_argument("--engram-offload", default=None, choices=("auto", "rtx_ram", "nvme", "l14_nvme"), help="DeepSeek-V4.1 Engram offload mode (sets AFD_ENGRAM_OFFLOAD=auto|rtx_ram|nvme|l14_nvme).")
    p_s.add_argument("--engram-dir", default=None, help="Optional directory containing packed Engram binaries (`engram-manifest.json`, `engram-token-map.bin`, `engram-l*.bin`) for standalone Mac or split serving.")
    p_s.add_argument("--vision", action="store_true", help="Enable vision encoder (ViT + aligner) for multimodal models declaring `has_vision=true`.")
    p_s.add_argument("--ple-offload", default=None, choices=("auto", "ram", "rtx_ram", "nvme"), help="Qwen4-35B-A3B L2 PLE offload mode (auto, ram, rtx_ram, or nvme).")
    p_s.add_argument("--remote-quant", default=None, choices=("mxfp4", "nvfp4", "fp8", "bf16", "fp8_pt"), help="Experimental mixed precision (mxfp4, nvfp4, fp8, bf16, or fp8_pt). Omit to require matching precision.")
    p_s.add_argument("--fp8-weights", default=None, help="Secondary official FP8 checkpoint directory for single-GPU --standalone BF16+FP8 sandwiches (BF16 mask-capable model + --local-layer-mask).")
    p_s.add_argument("--token", default=None, help="Mac worker shared-secret token (or HYBRIDAFD_TOKEN).")
    p_s.add_argument("--host", default="127.0.0.1", help="HTTP API bind address (default 127.0.0.1).")
    p_s.add_argument("--port", type=int, default=DEFAULT_API_PORT, help=f"HTTP API port (default {DEFAULT_API_PORT}; auto-derives AFD_STATS_PORT=port+1).")
    p_s.add_argument("--api-key", default=None, help="HTTP API bearer key (prefer HYBRIDAFD_API_KEY env var to avoid ps-visible argv; required on non-loopback).")
    p_s.add_argument("--unsafe-no-auth", action="store_true", help="Explicitly allow unauthenticated non-loopback HTTP bind (unsafe).")
    p_s.add_argument("--drafter", default=None, help="Optional local speculative drafter checkpoint directory (e.g. DFlash2 via `download --role drafter`).")
    p_s.add_argument("--no-drafts", action="store_true", help="Disable all speculative drafting (passes --no-drafts to coordinator and sets AFD_NO_MTP=1 / TF_AFD_NO_MTP=1).")
    p_s.add_argument("--context", type=int, default=None, help="Optional maximum context length in tokens.")
    p_s.add_argument("--parallel", type=int, default=None, help="Optional concurrent slot count.")
    p_s.add_argument("--binary", default=None, help="Explicit path to CUDA coordinator binary.")
    p_s.add_argument("--skip-worker-probe", action="store_true", help="Skip live TCP worker probe (useful for offline --dry-run).")
    p_s.add_argument("--strict", action="store_true", help="Escalate soft warnings (RTT > 1ms, <10GbE) to hard failures.")
    p_s.add_argument("--strict-silicon", action="store_true", help="Escalate local Silicon Gut-Check degradation (>15%% below SKU floor) to a hard failure (default: warn-only).")
    p_s.add_argument("--dry-run", action="store_true", help="Run sanity checks & handshake probe without exec'ing server.")
    p_s.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 5. tune (Metal 4 / CUDA Kernel Autotuning + Cluster Link Probe & Placement Lock)
    p_t = sub.add_parser("tune", help="Run Metal 4 / CUDA kernel autotuning (<= 512 MiB footprint), read-only fabric audit (`--check-fabric`), or cluster probe + placement lock (`--worker`).")
    p_t.add_argument("--check-fabric", action="store_true", help="Read-only local OS/NIC/Thunderbolt/TCP fabric audit (prints exact copy-paste sudo remediation commands; zero mutations, zero SSH).")
    p_t.add_argument("--iface", default=None, help="Optional network interface to inspect with `--check-fabric` (auto-detects fastest active wired NIC if omitted).")
    p_t.add_argument("--quant", default="all", choices=_active_quant_choices(), help="Quant family to tune.")
    p_t.add_argument("--shape", default="auto", help="Model shape(s) or 'auto'.")
    p_t.add_argument("--config", default=None, help="Path to Hugging Face config.json for shape-agnostic tuning.")
    p_t.add_argument("--dims", default=None, help="Explicit MoE dimensions H:I:topk:E[:act_mode[:no_gate[:use_ptrs]]] for shape-agnostic tuning.")
    p_t.add_argument("--batches", default="", help="Comma-separated decode batch sizes.")
    p_t.add_argument("--out", default=None, help="Optional output tuning table path.")
    p_t.add_argument("--core-keyed", action="store_true", help="Write core-keyed Metal tuning table `tuning/<chip>_<cores>c_<quant>.json`.")
    p_t.add_argument("--verify-only", action="store_true", help="Read-only zero-overhead parity check.")
    p_t.add_argument("--replay-only", action="store_true", help="Replay existing tuning tables without modifying files.")
    p_t.add_argument("--skip-replay", action="store_true", help="Skip replay verification after writing table.")
    p_t.add_argument("--worker", default=None, help="Running Mac worker TCP address (`<mac-ip>:<port>`) for cluster tune, link probe, and lockfile generation.")
    p_t.add_argument("--token", default=None, help="Mac worker shared-secret token (or HYBRIDAFD_TOKEN) for `--worker` cluster tune.")
    p_t.add_argument("--model", default=None, help="Catalog model slug (or 'auto') to solve when `--worker` is specified.")
    p_t.add_argument("--goal", default="balanced", choices=("c1", "prefill", "batch", "context", "balanced"), help="Objective physics goal for cluster solve (`--worker`).")
    p_t.add_argument("--live-verify", action="store_true", help="Run <=10s Phase-1 live interleaved wire+kernel verification against `--worker`.")
    p_t.add_argument("--live-verify-full", action="store_true", help="Opt-in Phase-2 (~60-90s) end-to-end Mac+GPU K shootout over direct-HF weights measuring deterministic per-step latency us with draft=OFF (11/15 paired ABBA gate).")
    p_t.add_argument("--weights", default=None, help="Direct-HF checkpoint directory for `--live-verify-full` (zero conversion/repacking across candidate K splits).")
    p_t.add_argument("--verify-k", default=None, help="Comma-separated candidate K cutoffs (e.g. 18,20,22) for `--live-verify-full` (default: auto top 2-3 feasible K around solver optimum).")
    p_t.add_argument("--verify-rounds", type=int, default=15, help="Paired ABBA rounds for `--live-verify-full` (default: 15, min: 5, requiring >= ceil(11/15 * N) wins).")
    p_t.add_argument("--verify-steps", type=int, default=16, help="Deterministic draft=OFF decode steps per round for `--live-verify-full` (default: 16).")
    p_t.add_argument("--verify-url", default=None, help="Live coordinator HTTP base URL for `--live-verify-full`, or per-K mapping (e.g. '6=http://host:28130,8=http://host:28132' or JSON dict).")
    p_t.add_argument("--dry-run", action="store_true", help="Preview cluster tune / `--live-verify-full` shootout plan without running live shootout or writing lockfile.")
    p_t.add_argument("--lock-out", default=None, help="Output placement lockfile path (default: hybridafd.lock.json when `--worker` is set).")
    p_t.add_argument("--export-hw-receipt", default=None, help="Export local Silicon Probe receipt JSON (`hybridafd.hardware_receipt.v1`) to path.")
    p_t.add_argument("--strict", action="store_true", help="Escalate silicon or link gut-check warnings to hard failures.")
    p_t.add_argument("--require-wired", action="store_true", help="Fail with ERR_SUBOPTIMAL_FABRIC (exit 25) if Wi-Fi or <100 Mb/s link is detected.")
    p_t.add_argument("--warmup", type=int, default=3)
    p_t.add_argument("--iters", type=int, default=11)
    p_t.add_argument("--rebuild", action="store_true", help="Rebuild hybridafd-tune-metal before running.")
    p_t.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        default=True,
        help="Enable deterministic ABBA tournament, hysteresis, and canonical tie-breaking (default: on).",
    )
    p_t.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable two-stage deterministic tournament and run legacy single-stage sweep.",
    )
    p_t.add_argument(
        "--guided",
        dest="guided",
        action="store_true",
        default=False,
        help="Use 16-point (sg x rps, k_unroll=1, stage_x=0) guided Metal sweep grid.",
    )
    p_t.add_argument(
        "--exhaustive",
        dest="guided",
        action="store_false",
        help="Use exhaustive Metal sweep grid (default).",
    )
    p_t.add_argument(
        "--stability-runs",
        type=int,
        default=1,
        help="Number of independent tune passes to assert 100%% identical winning configs.",
    )
    p_t.add_argument(
        "--strict-stability",
        action="store_true",
        help="Require >= 2 stability passes with 100%% identical winners; fail without overwriting table on mismatch.",
    )
    p_t.add_argument(
        "--align-offset",
        type=int,
        choices=(0, 8),
        default=0,
        help="Pointer-table FP4 weight byte offset (0 or 8 for safetensors mod16==8).",
    )
    p_t.add_argument("--rounds", type=int, default=15, help="Stage-2 interleaved ABBA paired rounds (default: 15).")
    p_t.add_argument("--hysteresis-pct", type=float, default=1.5, help="Noise-floor relative hysteresis percentage (default: 1.5).")
    p_t.add_argument("--sweep-log", default=None, help="Optional external artifact path (outside git) for full per-candidate sweep logs.")
    p_t.add_argument("--view", default="spectrum", choices=VIEW_MODES, help="Horizon TUI view mode: spectrum (default), layers, quiet, or delta.")
    p_t.add_argument("--theme", default="auto", choices=("auto", "dark", "light", "adaptive"), help="Terminal background theme (default auto via live OSC 11, dark fallback when unconfirmed; dark, light, or adaptive).")
    p_t.add_argument("--no-tui", action="store_true", help="Disable interactive Horizon TUI output and print plain text.")
    p_t.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 6. monitor (SSH-native real-time Overlap Waterfall TUI)
    p_m = sub.add_parser("monitor", help="SSH-native real-time Overlap Waterfall terminal monitor (zero ports, zero HTTP server).")
    p_m.add_argument("--model", default=None, help="Optional catalog model slug for layer/drafter metadata.")
    p_m.add_argument("--coordinator", default=None, help=f"Coordinator host or base URL (default 127.0.0.1:{DEFAULT_API_PORT}).")
    p_m.add_argument("--port", type=int, default=None, help=f"Coordinator HTTP API port (default {DEFAULT_API_PORT}; derives stats port = port + 1).")
    p_m.add_argument("--stats-port", type=int, default=None, help=f"Coordinator /afd_stats sidecar port (default {DEFAULT_STATS_PORT}, or --port + 1).")
    p_m.add_argument("--api-key", default=None, help="Coordinator Bearer API key (prefer HYBRIDAFD_API_KEY env var).")
    p_m.add_argument("--token", default=None, help="Metal worker AFD_OP_HELLO shared secret (prefer HYBRIDAFD_TOKEN env var).")
    p_m.add_argument("--worker", action="append", default=[], help=f"Optional Metal worker target [id=]host:port (repeatable; default port {DEFAULT_WORKER_PORT}).")
    p_m.add_argument("--standalone", action="store_true", help="Explicitly monitor a single-machine standalone server (hides split-rig worker/wire panels).")
    p_m.add_argument("--replay", default=None, help="Replay a committed hybridafd.benchmark.v1 receipt JSON (zero hardware required).")
    p_m.add_argument("--eval", default=None, metavar="PATH|-", help="Read evaluation progress JSONL from a file or stdin, without contacting a server.")
    p_m.add_argument("--tab", default=None, choices=("tape", "gate5"), help="Monitor tab (default tape, g toggles the informational Gate 5 view).")
    p_m.add_argument("--window", type=int, default=3, choices=(1, 3, 10), help="Smoothing window in seconds (1, 3, or 10; default 3).")
    p_m.add_argument("--interval", type=float, default=0.5, help="Live poll interval in seconds (0.25–5.0; default 0.5 = 2 Hz; Mac health throttled to 1 Hz).")
    p_m.add_argument("--width", type=int, default=None, help="Override render width in columns (auto-detected; 92+ full, 72–91 tight).")
    p_m.add_argument("--height", type=int, default=None, help="Override render height in rows (auto-detected; 22 full, sheds the serial pair and spacers down to 16).")
    p_m.add_argument("--ply-mode", default="auto", choices=("auto", "solid", "rows"), help="Rank plies: 'auto' uses 'solid' on modern terminals and 'rows' on Terminal.app; 'solid' fuses each backend's ranks into one half-block band; 'rows' keeps each rank on its own bar.")
    p_m.add_argument("--separate-rows", action="store_true", help="Shorthand for --ply-mode rows.")
    p_m.add_argument("--local-swap-guard", default="auto", choices=("auto", "on", "off"), help="Treat local macOS swap as a rig guard: auto (when local Mac worker detected), on, or off.")
    p_m.add_argument("--color", default="auto", choices=("auto", "truecolor", "256", "16", "none"), help="Terminal color mode (default auto; respects NO_COLOR and TERM=dumb).")
    p_m.add_argument("--theme", default="auto", choices=("auto", "dark", "light", "adaptive"), help="Terminal background theme (default auto via live OSC 11, dark fallback when unconfirmed; dark, light, or adaptive).")
    p_m.add_argument("--view", default="layers", choices=VIEW_MODES, help="Horizon TUI view mode: layers (default everywhere), spectrum, quiet, or delta.")
    p_m.add_argument("--lock", default=None, help="Optional path to hybridafd.lock.json for lock band & target tok/s baseline (falls back to 30s median).")
    p_m.add_argument("--no-tui", action="store_true", help="Disable interactive alt-screen TUI and print a single plain-text snapshot.")
    p_m.add_argument("--once", action="store_true", help="Print a single snapshot to stdout and exit.")
    p_m.add_argument("--json", action="store_true", help="Emit single structured JSON snapshot and exit.")
    p_m.add_argument("--render-svg", default=None, help="Render the pure-SVG monitor hero to path and exit.")

    return parser


def help_json_payload(catalog: Catalog | None = None) -> dict[str, Any]:
    cat = catalog or Catalog.load()
    return {
        "schema": CLI_SCHEMA,
        "version": CLI_VERSION,
        "wire_default": "bf16",
        "transport": "tcp",
        "ssh_probing": False,
        "horizon_views": list(VIEW_MODES),
        "subcommands": [
            {"name": "plan", "mutates": False, "summary": "Pure offline hardware & split calculator."},
            {"name": "download", "mutates": True, "summary": "Role-specific resumable HF download or offline --weights check."},
            {"name": "worker", "mutates": False, "summary": "Launch Apple Silicon Metal 4 worker with local checks & token auth."},
            {"name": "serve", "mutates": False, "summary": "Launch Linux CUDA coordinator (or single-machine --standalone GPU/Mac server)."},
            {"name": "tune", "mutates": True, "read_only_modes": ["--verify-only", "--replay-only", "--check-fabric"], "summary": "Run Metal 4 / CUDA Autotuning, read-only `--check-fabric` audit, or `--worker` cluster probe."},
            {"name": "monitor", "mutates": False, "summary": "SSH-native Overlap Waterfall terminal monitor (zero ports, --replay capable)."},
        ],
        "models": [
            {
                "slug": m["slug"],
                "name": m["name"],
                "quant": m["quant"],
                "layers": m["layers"],
                "total_gib": m["total_gib"],
                "wire_default": m.get("default_wire_format", "bf16"),
            }
            for m in cat.public_models(include_lab=False)
        ],
        "presets": list(_active_presets(cat).keys()),
        "error_codes": error_codes_schema(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "help_json", False):
        try:
            print(json.dumps(help_json_payload(), indent=2))
            return 0
        except CatalogValidationError as exc:
            err = HybridAFDError(
                "ERR_CONFIG_NOT_FOUND",
                f"Catalog validation failed: {exc}",
                fix="Inspect `models/catalog.json` for syntax or schema errors.",
            )
            print(json.dumps(err.to_dict(), indent=2))
            return err.exit_code

    if not args.command:
        parser.print_help()
        return 0

    want_json = bool(getattr(args, "json", False))

    try:
        if args.command == "plan":
            res = run_plan_cmd(args)
            fmt = lambda payload: format_plan_interactive(  # noqa: E731
                payload,
                view=str(getattr(args, "view", "spectrum") or "spectrum"),
                theme=str(getattr(args, "theme", "auto") or "auto"),
                no_tui=bool(getattr(args, "no_tui", False)),
            )
        elif args.command == "download":
            res = run_download_cmd(args)
            fmt = format_download_human
        elif args.command == "worker":
            res = run_worker_cmd(args)
            fmt = format_worker_human
        elif args.command == "serve":
            res = run_serve_cmd(args)
            fmt = format_serve_human
        elif args.command == "tune":
            res = run_tune_cmd(args)
            fmt = format_tune_human
        elif args.command == "monitor":
            res = run_monitor_cmd(args)
            fmt = format_monitor_human
        else:
            raise HybridAFDError("ERR_INVALID_ARGS", f"Unknown command: {args.command}")
    except CatalogValidationError as exc:
        err = HybridAFDError(
            "ERR_CONFIG_NOT_FOUND",
            f"Catalog validation failed: {exc}",
            fix="Inspect `models/catalog.json` for syntax or schema errors.",
        )
        if want_json:
            print(json.dumps(err.to_dict(), indent=2))
        else:
            print(f"ERROR [{err.code}]: {err.message}", file=sys.stderr)
            print(f"  Fix: {err.fix}", file=sys.stderr)
        return err.exit_code
    except HybridAFDError as exc:
        if want_json:
            print(json.dumps(exc.to_dict(), indent=2))
        else:
            print(f"ERROR [{exc.code}]: {exc.message}", file=sys.stderr)
            print(f"  Fix: {exc.fix}", file=sys.stderr)
        return exc.exit_code

    if want_json:
        res.pop("_banner_printed", None)
        print(json.dumps(res, indent=2))
    elif not res.pop("_banner_printed", False):
        print(fmt(res))
    rc = res.get("returncode")
    if rc not in (None, 0):
        return int(rc)
    return 0 if res.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
