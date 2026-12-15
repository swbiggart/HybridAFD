#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare a DeepSeek-V4.1-Flash GPU coordinator checkpoint from Hugging Face shards.

`cuda/hybrid_afd_engine.cu` opens per-role safetensors files:
  - model-top.safetensors             (embed.weight, norm.weight, head.weight)
  - model-layer-00..{K-1}.safetensors (full local layers L0..K-1, excluding engram.embed.*)
  - model-upper-nonrouted.safetensors (upper layers LK..39 attention/norm/router/shared ONLY; zero routed experts)
  - model-mtp-0..2.safetensors        (DSpark MTP stages 0..2)

Plus Engram host-RAM binary tables produced by TensorFold's host tools:
  - tf-dsv41-engram-pack pack <hf-dir> <out-dir>     -> engram-l1-r0of1.bin, engram-l14-r0of1.bin, engram-manifest.json
  - tf-dsv41-token-map --tokenizer <hf-dir>/tokenizer.json --config <hf-dir>/config.json --output <out-dir>/engram-token-map.bin

Pure Python 3.9+ stdlib only. Streams tensor bytes directly between files in 8 MiB chunks
with zero full-checkpoint RAM buffering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

CHUNK_BYTES = 8 * 1024 * 1024

META_FILES = (
    "LICENSE",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    ".hybridafd_revision.json",
)

TOP_TENSORS = {"embed.weight", "head.weight", "norm.weight"}
VISION_DELIM_TENSORS = {"image_start", "image_end", "image_newline"}
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")


def classify_dsv41_tensor(
    name: str,
    local_layers: int,
    include_mtp: bool = True,
    include_vision: bool = True,
) -> str | None:
    """Return output safetensors filename for `name`, or None to omit from GPU checkpoint.

    Fails closed on unrecognized tensor prefixes so newly added upstream weights
    are never silently dropped.
    """
    if name in TOP_TENSORS:
        return "model-top.safetensors"

    if name.startswith("vision.") or name.startswith("aligner.") or name in VISION_DELIM_TENSORS:
        return "model-vision.safetensors" if include_vision else None

    m = _LAYER_RE.match(name)
    if m:
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        # Huge FP8 Engram embedding tables are packed separately into engram-l{1,14}-r0of1.bin
        if suffix.startswith("engram.embed."):
            return None
        if layer_idx < local_layers:
            return f"model-layer-{layer_idx:02d}.safetensors"
        # Upper layers LK..39 keep ONLY non-routed tensors (preserving ffn.gate.bias_vl; zero routed experts)
        if suffix.startswith("ffn.experts."):
            return None
        return "model-upper-nonrouted.safetensors"

    m_mtp = _MTP_RE.match(name)
    if m_mtp:
        if not include_mtp:
            return None
        stage = int(m_mtp.group(1))
        return f"model-mtp-{stage}.safetensors"

    raise ValueError(f"Unrecognized DeepSeek-V4.1 tensor prefix: '{name}' (refusing to silently drop)")


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return `(header_dict, data_start_offset)` for a safetensors file."""
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = f.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    hdr = json.loads(raw_hdr.decode("utf-8"))
    return hdr, 8 + hdr_len


def _stream_write_safetensors(
    out_path: Path,
    entries: list[tuple[str, Path, int, dict[str, Any]]],
) -> int:
    """Write a single safetensors file by streaming tensors from their source shards.

    Each entry is `(tensor_name, src_path, src_data_base, tensor_meta)`.
    Returns total bytes written.
    """
    header: dict[str, Any] = {}
    offset = 0
    ordered = sorted(entries, key=lambda item: item[0])
    for name, _src, _base, meta in ordered:
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        size = end - start
        if size < 0:
            raise ValueError(f"Invalid negative tensor size for {name}")
        header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + size],
        }
        offset += size

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    open_files: dict[Path, Any] = {}
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_bytes)))
            out_f.write(hdr_bytes)
            for _name, src_path, data_base, meta in ordered:
                src_f = open_files.get(src_path)
                if src_f is None:
                    src_f = src_path.open("rb")
                    open_files[src_path] = src_f
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                remaining = end - start
                src_f.seek(data_base + start)
                while remaining > 0:
                    chunk = src_f.read(min(CHUNK_BYTES, remaining))
                    if not chunk:
                        raise EOFError(f"Unexpected EOF reading {src_path}")
                    out_f.write(chunk)
                    remaining -= len(chunk)
        os.replace(tmp_path, out_path)
    finally:
        for f in open_files.values():
            f.close()
        if tmp_path.exists():
            tmp_path.unlink()

    return 8 + len(hdr_bytes) + offset


def prepare_dsv41_gpu_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    local_layers: int = 20,
    include_mtp: bool = True,
    include_vision: bool = True,
    pack_engram: bool = False,
    bin_dir: Path | None = None,
) -> dict[str, Any]:
    """Re-slice a Hugging Face DeepSeek-V4.1-Flash checkpoint into HybridAFD GPU layout."""
    src_dir = src_dir.expanduser().resolve()
    dst_dir = dst_dir.expanduser().resolve()
    if src_dir == dst_dir:
        raise ValueError(f"--dst ({dst_dir}) must be a different directory from --src ({src_dir}).")
    if local_layers < 0 or local_layers > 40:
        raise ValueError(f"--local-layers must be in 0..40 for DeepSeek-V4.1-Flash (got {local_layers}).")

    # Resolve Engram tools early so --pack-engram fails fast BEFORE writing ~150 GiB of sliced shards
    if bin_dir is not None:
        resolved_bin = bin_dir
    else:
        local_bin = Path(__file__).resolve().parent.parent / ".build" / "bin"
        docker_bin = Path("/opt/hybridafd/bin")
        resolved_bin = local_bin if (local_bin / "tf-dsv41-engram-pack").is_file() else (
            docker_bin if (docker_bin / "tf-dsv41-engram-pack").is_file() else local_bin
        )
    pack_bin = resolved_bin / "tf-dsv41-engram-pack"
    tmap_bin = resolved_bin / "tf-dsv41-token-map"
    if pack_engram and (not pack_bin.is_file() or not tmap_bin.is_file()):
        raise FileNotFoundError(
            f"Engram tools missing in {resolved_bin} (expected tf-dsv41-engram-pack and tf-dsv41-token-map). "
            "Build them with: bash scripts/build_cuda.sh --target dsv41"
        )

    idx_path = src_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {src_dir}")

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx.get("weight_map") or {}
    if not weight_map:
        raise ValueError(f"Empty weight_map in {idx_path}")

    # Group needed tensors by destination file
    shard_headers: dict[Path, tuple[dict[str, Any], int]] = {}
    buckets: dict[str, list[tuple[str, Path, int, dict[str, Any]]]] = {}
    skipped_tensors = 0

    for tensor_name, shard_name in weight_map.items():
        target = classify_dsv41_tensor(
            tensor_name,
            local_layers=local_layers,
            include_mtp=include_mtp,
            include_vision=include_vision,
        )
        if target is None:
            skipped_tensors += 1
            continue
        shard_path = src_dir / shard_name
        if shard_path not in shard_headers:
            if not shard_path.is_file():
                raise FileNotFoundError(f"Referenced shard missing: {shard_path}")
            shard_headers[shard_path] = _read_safetensors_header(shard_path)
        hdr, data_base = shard_headers[shard_path]
        meta = hdr.get(tensor_name)
        if not isinstance(meta, dict):
            raise KeyError(f"Tensor '{tensor_name}' listed in index but missing from {shard_name}")
        buckets.setdefault(target, []).append((tensor_name, shard_path, data_base, meta))

    if "model-top.safetensors" not in buckets:
        raise ValueError("Source checkpoint is missing top tensors (embed.weight, norm.weight, head.weight).")

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata files + optional encoding directory
    copied_meta: list[str] = []
    for fn in META_FILES:
        src_p = src_dir / fn
        if src_p.is_file():
            shutil.copy2(src_p, dst_dir / fn)
            copied_meta.append(fn)
    enc_src = src_dir / "encoding"
    if enc_src.is_dir():
        enc_dst = dst_dir / "encoding"
        if enc_dst.exists():
            shutil.rmtree(enc_dst)
        shutil.copytree(enc_src, enc_dst)
        copied_meta.append("encoding/")

    # Ensure revision/template marker exists on the prepared GPU slice for fail-closed revision checks
    rev_dst = dst_dir / ".hybridafd_revision.json"
    if not rev_dst.is_file():
        tpl_p = dst_dir / "chat_template.jinja"
        tpl_sha = hashlib.sha256(tpl_p.read_bytes()).hexdigest() if tpl_p.is_file() else None
        marker: dict[str, Any] = {"prepared_gpu_layout": "dsv41", "local_layers": local_layers}
        if tpl_sha:
            marker["chat_template_sha256"] = tpl_sha
        rev_dst.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        copied_meta.append(".hybridafd_revision.json")

    written_files: dict[str, dict[str, int]] = {}
    for out_name in sorted(buckets):
        out_path = dst_dir / out_name
        nbytes = _stream_write_safetensors(out_path, buckets[out_name])
        written_files[out_name] = {
            "tensors": len(buckets[out_name]),
            "bytes": nbytes,
        }

    # Optional Engram packing via built TensorFold host tools
    engram_packed = False
    engram_commands = [
        f"{pack_bin} pack {src_dir} {dst_dir}",
        f"{tmap_bin} --tokenizer {src_dir / 'tokenizer.json'} --config {src_dir / 'config.json'} --output {dst_dir / 'engram-token-map.bin'}",
    ]
    if pack_engram:
        subprocess.run([str(pack_bin), "pack", str(src_dir), str(dst_dir)], check=True)
        subprocess.run(
            [
                str(tmap_bin),
                "--tokenizer",
                str(src_dir / "tokenizer.json"),
                "--config",
                str(src_dir / "config.json"),
                "--output",
                str(dst_dir / "engram-token-map.bin"),
            ],
            check=True,
        )
        engram_packed = True

    return {
        "ok": True,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "local_layers": local_layers,
        "include_mtp": include_mtp,
        "include_vision": include_vision,
        "files_written": written_files,
        "copied_meta": copied_meta,
        "skipped_tensors": skipped_tensors,
        "engram_packed": engram_packed,
        "engram_commands": engram_commands,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Re-slice a Hugging Face DeepSeek-V4.1-Flash checkpoint into HybridAFD GPU coordinator layout."
    )
    ap.add_argument("--src", required=True, help="Source Hugging Face checkpoint directory (model.safetensors.index.json + shards).")
    ap.add_argument("--dst", required=True, help="Destination GPU checkpoint directory.")
    ap.add_argument("--local-layers", type=int, default=20, help="Local GPU full layers K (L0..K-1; default 20, max 40).")
    ap.add_argument("--no-mtp", action="store_true", help="Omit DSpark MTP stage files (model-mtp-*.safetensors).")
    ap.add_argument("--no-vision", action="store_true", help="Omit ViT / aligner / delimiter tensors (model-vision.safetensors).")
    ap.add_argument("--pack-engram", action="store_true", help="Also run tf-dsv41-engram-pack and tf-dsv41-token-map into --dst.")
    ap.add_argument("--bin-dir", default=None, help="Directory holding tf-dsv41-engram-pack and tf-dsv41-token-map (default .build/bin).")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = ap.parse_args(argv)

    res = prepare_dsv41_gpu_checkpoint(
        Path(args.src),
        Path(args.dst),
        local_layers=args.local_layers,
        include_mtp=not args.no_mtp,
        include_vision=not args.no_vision,
        pack_engram=args.pack_engram,
        bin_dir=Path(args.bin_dir) if args.bin_dir else None,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        total_gib = sum(v["bytes"] for v in res["files_written"].values()) / (1024 ** 3)
        print(f"Prepared DeepSeek-V4.1-Flash GPU checkpoint in {res['dst_dir']} (K={res['local_layers']}, {len(res['files_written'])} files, {total_gib:.2f} GiB)")
        if not res["engram_packed"]:
            print("Next — pack Engram host-RAM tables (~188.8 GiB):")
            for cmd in res["engram_commands"]:
                print(f"  {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
