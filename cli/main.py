# SPDX-License-Identifier: Apache-2.0
"""HybridAFD v0.1 Zero-SSH Per-Machine CLI (`./hybridafd`).

Pure Python 3.9+ stdlib. Zero SSH probing, zero remote orchestration magic.
Six explicit, machine-local subcommands:
  plan | download | worker | serve | tune | dashboard
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from cli.catalog import Catalog, CatalogValidationError
from cli.dashboard_cmd import format_dashboard_human, run_dashboard_cmd
from cli.download_cmd import format_download_human, run_download_cmd
from cli.errors import HybridAFDError, error_codes_schema
from cli.plan_cmd import PROVEN_PRESETS, _active_presets, format_plan_human, run_plan_cmd
from cli.serve_cmd import format_serve_human, run_serve_cmd
from cli.tune_cmd import QUANT_FAMILIES, format_tune_human, run_tune_cmd
from cli.worker_cmd import format_worker_human, run_worker_cmd

CLI_VERSION = "0.1.0"
LINK_TOPOLOGY_CHOICES = ("single_10gbe", "dual_10gbe_striped", "dual_40g_usb4", "single_40g_usb4")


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
            "HybridAFD v0.1 — Zero-SSH per-machine CLI for Blackwell GPU + Apple Silicon "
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
    p_plan = sub.add_parser("plan", help="Pure offline VRAM/RAM split calculator (zero SSH, zero network).")
    p_plan.add_argument("--preset", help="Proven hardware+model preset name (use --list-presets to inspect).")
    p_plan.add_argument("--list-presets", action="store_true", help="List proven hardware presets and exit.")
    p_plan.add_argument("--vram", type=float, help="Total GPU VRAM in GiB (or per-GPU with --vram-per-gpu).")
    p_plan.add_argument("--vram-per-gpu", action="store_true", help="Treat --vram as per-GPU VRAM and multiply by --gpus.")
    p_plan.add_argument("--gpus", type=int, default=1, choices=(1, 2), help="Number of GPUs (1 or 2; default 1).")
    p_plan.add_argument("--gpu-arch", choices=("sm_120", "sm_121"), default="sm_120", help="Blackwell CUDA target.")
    p_plan.add_argument("--mac-ram", type=float, help="Apple Silicon unified memory in GiB (per Mac when --mac-count 2).")
    p_plan.add_argument("--mac-count", type=int, default=None, choices=(1, 2), help="Number of Apple Silicon Macs (1 or 2; 2 = EP=2 sharded experts for deepseek-v41-flash).")
    p_plan.add_argument("--link-topology", default=None, choices=("single_10gbe", "dual_10gbe_striped"), help="2-Mac transport topology: single_10gbe (TB5 RDMA) or dual_10gbe_striped (direct 2x 10GbE).")
    p_plan.add_argument("--engram-offload", default=None, choices=("auto", "rtx_ram", "nvme", "l14_nvme"), help="DeepSeek-V4.1 Engram offload mode: auto (RAM >=220 GiB else NVMe <=8 GiB), rtx_ram, nvme (L1+L14), or l14_nvme.")
    p_plan.add_argument("--model", default=None, help="Catalog model slug or 'auto'.")
    p_plan.add_argument("--local-layers", type=int, default=None, help="Override local backbone layer cutoff K.")
    p_plan.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 backbone layer cutoff K1.")
    p_plan.add_argument("--context", type=int, default=None, help="Target context length in tokens.")
    p_plan.add_argument("--slots", type=int, default=None, help="Concurrent KV slots.")
    p_plan.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 2. download (role-specific HF downloader + offline validator)
    p_dl = sub.add_parser("download", help="Download role-specific shards via `hf download` or validate offline `--weights`.")
    p_dl.add_argument("--model", required=True, help="Catalog model slug.")
    p_dl.add_argument("--role", required=True, choices=("mac", "gpu"), help="Host role (mac worker or gpu coordinator).")
    p_dl.add_argument("--local-layers", type=int, default=None, help="Backbone layer cutoff K (first remote layer on Mac).")
    p_dl.add_argument("--dir", help="Target local directory for resumable HF download.")
    p_dl.add_argument("--index", default=None, help="Optional local model.safetensors.index.json path for offline shard planning.")
    p_dl.add_argument("--weights", help="Validate an existing local checkpoint directory offline (zero HF calls).")
    p_dl.add_argument("--dry-run", action="store_true", help="Print the exact `hf download` command without running it.")
    p_dl.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 3. worker (Mac Apple Silicon Metal 4 worker)
    p_w = sub.add_parser("worker", help="Run the Apple Silicon Metal 4 routed-MoE worker (TCP-only, token-authenticated).")
    p_w.add_argument("--model", required=True, help="Catalog model slug.")
    p_w.add_argument("--weights", required=True, help="Local Mac checkpoint directory.")
    p_w.add_argument("--local-layers", type=int, default=None, help="First remote layer K (or rank-0 cutoff K0 when --rank1-local-layers is set).")
    p_w.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 cutoff K1 (Mac serves >= K1; printed serve 1-liner includes --gpus 2 --rank1-local-layers K1).")
    p_w.add_argument("--gpus", type=int, default=None, choices=(1, 2), help="Optional GPU count (1 or 2) to include in printed copy-paste `serve` command.")
    p_w.add_argument("--bind", default=None, help="Bind IPv4 address (auto-detects LAN IP if omitted).")
    p_w.add_argument("--port", type=int, default=None, help="TCP listen port (default 29950).")
    p_w.add_argument("--token", default=None, help="Shared-secret handshake token (or HYBRIDAFD_TOKEN; auto-generated if omitted).")
    p_w.add_argument("--allow-peer", default=None, help="Optional single peer IPv4 allowlist (GPU coordinator IP on 1-Mac/Rank 0; Rank 0 Mac IP for TB5 RDMA bootstrap on --ep-rank 1).")
    p_w.add_argument("--unsafe-no-auth", action="store_true", help="Explicitly disable token authentication (unsafe).")
    p_w.add_argument("--tuning", default=None, help="Path to Autotuning JSON table.")
    p_w.add_argument("--binary", default=None, help="Explicit path to Metal worker binary.")
    p_w.add_argument("--ep-world", type=int, default=1, choices=(1, 2), help="Expert-parallel Mac worker world size (1 or 2).")
    p_w.add_argument("--ep-rank", type=int, default=0, choices=(0, 1), help="Expert-parallel Mac rank (0 or 1).")
    p_w.add_argument("--ep-transport", default="auto", choices=("auto", "rdma", "tcp"), help="EP=2 inter-Mac transport: auto (RDMA with TCP fallback), rdma (TB5 RDMA), or tcp (direct TCP).")
    p_w.add_argument("--link-topology", default="single_10gbe", choices=LINK_TOPOLOGY_CHOICES, help="2-Mac transport topology: single_10gbe, dual_10gbe_striped, dual_40g_usb4, or single_40g_usb4.")
    p_w.add_argument("--rdma-peer", default=None, help="Rank 1 peer IPv4 for TB5 RDMA bootstrap (required when --ep-world 2 --ep-rank 0 in single_10gbe mode).")
    p_w.add_argument("--rdma-bind", default=None, help="Rank 1 listen IPv4 for TB5 RDMA bootstrap (defaults to --bind).")
    p_w.add_argument("--rdma-port", type=int, default=29960, help="Bootstrap TCP port for TB5 RDMA QP exchange (default 29960).")
    p_w.add_argument("--rdma-devs", default=None, help="Comma-separated Apple TB5 RDMA devices (e.g. rdma_en2,rdma_en13,rdma_en3,rdma_en4).")
    p_w.add_argument("--rdma-gid", default="auto", help="RDMA GID index for TB5 RDMA QP setup (integer index or 'auto').")
    p_w.add_argument("--strict", action="store_true", help="Escalate soft warnings to hard failures.")
    p_w.add_argument("--dry-run", action="store_true", help="Run sanity checks and print launch command without executing.")
    p_w.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 4. serve (Linux GPU CUDA coordinator)
    p_s = sub.add_parser("serve", help="Run the Linux Blackwell CUDA coordinator with live Mac worker handshake probe.")
    p_s.add_argument("--model", required=True, help="Catalog model slug.")
    p_s.add_argument("--weights", required=True, help="Local GPU checkpoint directory.")
    p_s.add_argument("--local-layers", type=int, default=None, help="Local GPU backbone layer cutoff K (sets TF_AFD_LOCAL_LAYERS / AFD_LOCAL_LAYERS).")
    p_s.add_argument("--rank1-local-layers", type=int, default=None, help="Optional asymmetric TP=2 rank-1 backbone layer cutoff K1 (sets TF_AFD_RANK1_LOCAL_LAYERS; implies --gpus 2).")
    p_s.add_argument("--gpus", type=int, default=None, choices=(1, 2), help="Number of GPUs in TP world (1 or 2; use with --tp-rank 0|1 for 2x 1-GPU DGX Spark).")
    p_s.add_argument("--tp-rank", type=int, default=None, choices=(0, 1), help="Multi-host TP=2 rank (0=coordinator, 1=rank-1 daemon for 2x DGX Spark).")
    p_s.add_argument("--tp-master", default=None, help="Multi-host TP=2 Rank 0 IPv4 address (sets AFD_TP_MASTER).")
    p_s.add_argument("--tp-port", type=int, default=29970, help="Multi-host TP=2 control TCP port (default 29970, sets AFD_TP_PORT).")
    p_s.add_argument("--worker", default=None, help="Running Mac worker TCP address (`<ip>:<port>`; required unless --tp-rank 1).")
    p_s.add_argument("--link-topology", default="single_10gbe", choices=LINK_TOPOLOGY_CHOICES, help="2-Mac transport topology: single_10gbe (default), dual_10gbe_striped, dual_40g_usb4, or single_40g_usb4.")
    p_s.add_argument("--worker-peer1", default=None, help="Rank 1 Mac worker TCP address (`<ip>[:<port>]`, required for --link-topology dual_10gbe_striped).")
    p_s.add_argument("--nic0-iface", default=None, help="Optional Linux NIC0 interface name for SO_BINDTODEVICE (e.g. enp74s0).")
    p_s.add_argument("--nic0-src-ip", default=None, help="Optional NIC0 source IPv4 for bind(src_ip).")
    p_s.add_argument("--nic1-iface", default=None, help="Optional Linux NIC1 interface name for SO_BINDTODEVICE (e.g. enp3s0).")
    p_s.add_argument("--nic1-src-ip", default=None, help="Optional NIC1 source IPv4 for bind(src_ip).")
    p_s.add_argument("--dspark-block", type=int, default=None, help="DSpark max draft block size (1..8; default 7 for deepseek-v41-flash).")
    p_s.add_argument("--dspark-policy", default=None, choices=("adaptive", "fixed"), help="DSpark depth policy: adaptive (per-position acceptance EMA, default) or fixed.")
    p_s.add_argument("--dspark-min-k", type=int, default=None, help="Minimum adaptive DSpark draft length (1..dspark-block; default 1).")
    p_s.add_argument("--engram-offload", default=None, choices=("auto", "rtx_ram", "nvme", "l14_nvme"), help="DeepSeek-V4.1 Engram offload mode (sets AFD_ENGRAM_OFFLOAD=auto|rtx_ram|nvme|l14_nvme).")
    p_s.add_argument("--token", default=None, help="Mac worker shared-secret token (or HYBRIDAFD_TOKEN).")
    p_s.add_argument("--host", default="127.0.0.1", help="HTTP API bind address (default 127.0.0.1).")
    p_s.add_argument("--port", type=int, default=8090, help="HTTP API port (default 8090).")
    p_s.add_argument("--api-key", default=None, help="HTTP API bearer key (prefer HYBRIDAFD_API_KEY env var to avoid ps-visible argv; required on non-loopback).")
    p_s.add_argument("--unsafe-no-auth", action="store_true", help="Explicitly allow unauthenticated non-loopback HTTP bind (unsafe).")
    p_s.add_argument("--drafter", default=None, help="Optional speculative drafter directory (e.g. DFlash-16).")
    p_s.add_argument("--context", type=int, default=None, help="Optional maximum context length in tokens.")
    p_s.add_argument("--parallel", type=int, default=None, help="Optional concurrent slot count.")
    p_s.add_argument("--binary", default=None, help="Explicit path to CUDA coordinator binary.")
    p_s.add_argument("--skip-worker-probe", action="store_true", help="Skip live TCP worker probe (useful for offline --dry-run).")
    p_s.add_argument("--strict", action="store_true", help="Escalate soft warnings (RTT > 1ms, <10GbE) to hard failures.")
    p_s.add_argument("--dry-run", action="store_true", help="Run sanity checks & handshake probe without exec'ing server.")
    p_s.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 5. tune (Metal 4 Autotuning)
    p_t = sub.add_parser("tune", help="Run Apple Silicon Metal 4 Autotuning (<= 512 MiB synthetic footprint).")
    p_t.add_argument("--quant", default="all", choices=_active_quant_choices(), help="Quant family to tune.")
    p_t.add_argument("--shape", default="auto", help="Model shape(s) or 'auto'.")
    p_t.add_argument("--batches", default="", help="Comma-separated decode batch sizes.")
    p_t.add_argument("--out", default=None, help="Optional output tuning table path.")
    p_t.add_argument("--verify-only", action="store_true", help="Read-only zero-overhead parity check.")
    p_t.add_argument("--replay-only", action="store_true", help="Replay existing tuning tables without modifying files.")
    p_t.add_argument("--skip-replay", action="store_true", help="Skip replay verification after writing table.")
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
    p_t.add_argument("--json", action="store_true", help="Emit JSON output.")

    # 6. dashboard (HybridAFD Dashboard telemetry console)
    p_db = sub.add_parser("dashboard", help="Launch the HybridAFD Dashboard telemetry web console.")
    p_db.add_argument("--model", default=None, help="Optional model slug (deepseek-v41-flash splits stats :8091 and API/metrics :8090).")
    p_db.add_argument("--coordinator", default=None, help="Coordinator base URL (default http://127.0.0.1:8090, or stats :8091 + API :8090 for deepseek-v41-flash).")
    p_db.add_argument("--coordinator-api", default=None, help="Explicit coordinator /health URL (e.g. http://127.0.0.1:8090/health).")
    p_db.add_argument("--coordinator-stats", default=None, help="Explicit coordinator /afd_stats URL (e.g. http://127.0.0.1:8091/afd_stats).")
    p_db.add_argument("--coordinator-metrics", default=None, help="Explicit coordinator /metrics URL (e.g. http://127.0.0.1:8090/metrics).")
    p_db.add_argument("--worker-health", action="append", default=[], help="Metal worker AFD_OP_HEALTH target [id=]host:port (repeatable).")
    p_db.add_argument("--receipts-dir", action="append", default=[], help="Extra directory of local benchmark receipts to scan (repeatable).")
    p_db.add_argument("--no-bundled-receipts", action="store_true", help="Hide reference receipts bundled with the repo (scan only --receipts-dir).")
    p_db.add_argument("--token", default=None, help="Worker AFD_OP_HELLO shared secret (prefer HYBRIDAFD_TOKEN env var; forwarded via env only).")
    p_db.add_argument("--coordinator-api-key", default=None, help="Outbound coordinator Bearer key (prefer HYBRIDAFD_COORDINATOR_API_KEY env var; falls back to HYBRIDAFD_API_KEY).")
    p_db.add_argument("--api-key", default=None, help="Dashboard Bearer API key (required for --allow-lan; prefer HYBRIDAFD_API_KEY env var to avoid ps-visible argv; forwarded to child via env var).")
    p_db.add_argument("--host", default="127.0.0.1", help="Dashboard bind address (default 127.0.0.1; non-loopback requires --allow-lan).")
    p_db.add_argument("--allow-lan", action="store_true", help="Explicitly allow non-loopback Dashboard bind (requires HYBRIDAFD_API_KEY).")
    p_db.add_argument("--port", type=int, default=8088, help="Dashboard HTTP port (default 8088).")
    p_db.add_argument("--dry-run", action="store_true", help="Print launch details without starting server.")
    p_db.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def help_json_payload(catalog: Catalog | None = None) -> dict[str, Any]:
    cat = catalog or Catalog.load()
    return {
        "schema_version": "hybridafd.cli.v0.1",
        "version": CLI_VERSION,
        "wire_default": "bf16",
        "transport": "tcp",
        "ssh_probing": False,
        "subcommands": [
            {"name": "plan", "mutates": False, "summary": "Pure offline hardware & split calculator."},
            {"name": "download", "mutates": True, "summary": "Role-specific resumable HF download or offline --weights check."},
            {"name": "worker", "mutates": False, "summary": "Launch Apple Silicon Metal 4 worker with local checks & token auth."},
            {"name": "serve", "mutates": False, "summary": "Launch Linux CUDA coordinator with live worker TCP handshake probe."},
            {"name": "tune", "mutates": True, "summary": "Run Apple Silicon Metal 4 Autotuning."},
            {"name": "dashboard", "mutates": False, "summary": "Launch HybridAFD Dashboard telemetry console."},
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
            fmt = format_plan_human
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
        elif args.command == "dashboard":
            res = run_dashboard_cmd(args)
            fmt = format_dashboard_human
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
