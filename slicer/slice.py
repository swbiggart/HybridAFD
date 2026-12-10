#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HybridAFD Role-Sliced Checkpoint Planner & Downloader.

Inspects a checkpoint's `model.safetensors.index.json` (locally or remotely on
Hugging Face before downloading weights) and resolves the exact minimal shard set
required for each Hybrid AFD role:

  - mac-moe:         ONLY routed MoE expert tensors for layers K..N-1 (saves 340+ GiB on Mac SSD)
  - rtx-coordinator: embed, lm_head, norms, MTP/DSpark, Engram, full layers 0..K-1,
                     and non-expert tensors (attention/shared/router/indexer) for layers K..N-1

Supports --dry-run JSON output, Hugging Face CLI download, or SSH/rsync peer slicing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
ROUTED_EXPERT_MARKERS = (
    ".mlp.experts.",
    ".mlp.switch_mlp.",
    ".ffn.experts.",
    ".block_sparse_moe.experts.",
    ".mixer.experts.",
    ".moe.experts.",
    ".feed_forward.experts.",
)
META_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "hf_quant_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
)


def is_routed_expert_tensor(
    tensor_name: str,
    local_layers: int,
    local_layer_set: set[int] | None = None,
) -> tuple[bool, int | None]:
    """Return (is_remote_routed_expert, layer_idx) for a given weight tensor name."""
    m = LAYER_RE.search(tensor_name)
    if not m:
        return False, None
    layer_idx = int(m.group(1))
    rest = "." + m.group(2)
    is_routed = any(marker in rest for marker in ROUTED_EXPERT_MARKERS)
    is_local = (layer_idx in local_layer_set) if local_layer_set is not None else (layer_idx < local_layers)
    if is_routed and not is_local:
        return True, layer_idx
    return False, layer_idx


def plan_role_shards(
    index_data: dict[str, Any],
    role: str,
    local_layers: int = 20,
    include_meta: bool = True,
    local_layer_set: set[int] | None = None,
) -> dict[str, Any]:
    """Compute exact minimal safetensors shard filenames for a Hybrid AFD role."""
    if role not in ("mac-moe", "rtx-coordinator", "full"):
        raise ValueError(f"Unsupported role: {role}")

    weight_map: dict[str, str] = index_data.get("weight_map") or {}
    all_shards = sorted(set(weight_map.values()))
    mac_shards: set[str] = set()
    rtx_shards: set[str] = set()
    remote_expert_tensors = 0
    rtx_tensors = 0

    for tname, shard in weight_map.items():
        remote_exp, _ = is_routed_expert_tensor(tname, local_layers, local_layer_set=local_layer_set)
        if remote_exp:
            mac_shards.add(shard)
            remote_expert_tensors += 1
        else:
            rtx_shards.add(shard)
            rtx_tensors += 1

    if role == "mac-moe":
        selected = sorted(mac_shards)
    elif role == "rtx-coordinator":
        selected = sorted(rtx_shards)
    else:
        selected = all_shards

    total_bytes = (index_data.get("metadata") or {}).get("total_size")
    est_role_gib = None
    est_saved_gib = None
    if isinstance(total_bytes, (int, float)) and len(all_shards) > 0:
        frac = len(selected) / len(all_shards)
        est_role_gib = round((total_bytes * frac) / (1024 ** 3), 2)
        est_saved_gib = round((total_bytes * (1.0 - frac)) / (1024 ** 3), 2)

    return {
        "role": role,
        "local_layers": local_layers,
        "total_shards": len(all_shards),
        "selected_shard_count": len(selected),
        "skipped_shard_count": len(all_shards) - len(selected),
        "shared_overlap_shards": sorted(mac_shards & rtx_shards),
        "remote_expert_tensors": remote_expert_tensors,
        "rtx_tensors": rtx_tensors,
        "est_role_gib": est_role_gib,
        "est_saved_gib": est_saved_gib,
        "meta_files": list(META_FILES) if include_meta else [],
        "shards": selected,
    }


def fetch_index(model_or_dir: str, revision: str = "main") -> dict[str, Any]:
    local_path = Path(model_or_dir)
    if local_path.is_dir():
        idx = local_path / "model.safetensors.index.json"
        return json.loads(idx.read_text(encoding="utf-8"))
    if local_path.is_file():
        return json.loads(local_path.read_text(encoding="utf-8"))

    url = f"https://huggingface.co/{model_or_dir}/resolve/{revision}/model.safetensors.index.json"
    headers = {"User-Agent": "HybridAFD-Slicer/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_download_command(
    model_id: str,
    plan: dict[str, Any],
    dest: str,
    revision: str = "main",
    peer_source: str | None = None,
) -> list[str]:
    files = list(plan["meta_files"]) + list(plan["shards"])
    if peer_source:
        src = peer_source.rstrip("/") + "/"
        cmd = ["rsync", "-avh", "--progress", "--ignore-missing-args"]
        for f in files:
            cmd.extend(["--include", f])
        cmd.extend(["--exclude", "*", src, dest.rstrip("/") + "/"])
        return cmd

    hf_bin = shutil.which("hf") or shutil.which("huggingface-cli") or "huggingface-cli"
    cmd = [hf_bin, "download", model_id, "--revision", revision, "--local-dir", dest]
    for f in files:
        cmd.extend(["--include", f])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="HybridAFD Role-Sliced Checkpoint Planner & Downloader")
    ap.add_argument("model", help="Hugging Face repo ID (e.g. deepseek-ai/DeepSeek-V4.1-Flash-1017) or local index/dir")
    ap.add_argument("--role", required=True, choices=("mac-moe", "rtx-coordinator", "full"))
    ap.add_argument("--local-layers", type=int, default=20, help="Prefix layers 0..K-1 kept on RTX (default: 20)")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dest", default="./models/slice")
    ap.add_argument("--peer-source", default=None, help="Optional SSH/local peer directory to slice via rsync")
    ap.add_argument("--download", action="store_true", help="Execute download (default is dry-run)")
    ap.add_argument("--json", action="store_true", help="Print JSON manifest")
    args = ap.parse_args()

    index_data = fetch_index(args.model, revision=args.revision)
    plan = plan_role_shards(index_data, role=args.role, local_layers=args.local_layers)
    cmd = build_download_command(
        args.model, plan, dest=args.dest, revision=args.revision, peer_source=args.peer_source
    )
    out = {"model": args.model, "dest": args.dest, "plan": plan, "command": cmd}

    if args.json or not args.download:
        print(json.dumps(out, indent=2))
        if not args.download:
            return 0

    Path(args.dest).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
