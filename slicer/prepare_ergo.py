#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare role-specific GPU coordinator and Mac worker checkpoints for Amazon Ergo (1.1T MXFP4).

Exploits Ergo's 1-layer-per-shard Hugging Face layout (`model-00001..00065-of-00065.safetensors`):
  - `--role gpu --start-layer <S>`:
      * `model-top.safetensors`            (tok_embeddings.weight, norm.weight, output.weight)
      * `model-layer-00..{S-1}.safetensors`(full local layers L0 dense + L1..L_{S-1} MoE)
      * `model-upper-nonrouted.safetensors`(upper layers L_S..L63 attention/norms/router/shared ONLY)
      * optional `dspark/`                 (`Amazon-FMR/Ergo-dspark` model.safetensors + config.json)
  - `--role mac --start-layer <S> [--ep-world 1|2 --ep-rank 0|1]`:
      * `model-mac-layer-{L:02d}.safetensors` for each remote layer `L = S..63` containing ONLY:
          - `layers.{L}.feed_forward.up_proj`              (`U8  [E_local, 4096, 4096]`)
          - `layers.{L}.feed_forward.up_proj_scale`        (`U8  [E_local, 4096, 256]`)
          - `layers.{L}.feed_forward.down_proj`            (`U8  [E_local, 8192, 2048]`)
          - `layers.{L}.feed_forward.down_proj_scale`      (`U8  [E_local, 8192, 128]`)
          - `layers.{L}.feed_forward.expert_output_norm.scale` (`F32 [E_local, 8192]`)
      * When `--ep-world 2`, slices axis-0 (`[0:128]` for rank 0, `[128:256]` for rank 1) on the fly
        in 8 MiB chunks with zero full-layer RAM buffering!

Pure Python 3.9+ stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

CHUNK_BYTES = 8 * 1024 * 1024
MAX_META_LIMIT = 256 * 1024 * 1024

META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "LICENSE.md",
)

TOP_TENSORS = {"tok_embeddings.weight", "norm.weight", "output.weight"}
ROUTED_SUFFIXES = {
    "feed_forward.up_proj",
    "feed_forward.up_proj_scale",
    "feed_forward.down_proj",
    "feed_forward.down_proj_scale",
    "feed_forward.expert_output_norm.scale",
}
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

DTYPE_ITEMSIZE = {
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Delegate safetensors header parsing to canonical `fabrictune.introspect`."""
    ft_src = Path(__file__).resolve().parent.parent / "packages" / "fabrictune" / "src"
    if ft_src.is_dir() and str(ft_src) not in sys.path:
        sys.path.insert(0, str(ft_src))
    from fabrictune.introspect import read_safetensors_header_with_offset

    hdr, base, _ = read_safetensors_header_with_offset(path)
    return hdr, base


def build_tensor_catalog(src_dir: Path) -> dict[str, tuple[Path, int, dict[str, Any]]]:
    """Map every tensor name -> (shard_path, data_base, meta) from safetensors headers."""
    src_root = src_dir.resolve()
    index_path = src_dir / "model.safetensors.index.json"
    shard_names: list[str]
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        shard_names = sorted(p.name for p in src_dir.glob("*.safetensors"))
    catalog: dict[str, tuple[Path, int, dict[str, Any]]] = {}
    for sname in shard_names:
        spath = (src_dir / sname).resolve()
        if not spath.is_relative_to(src_root):
            raise ValueError(f"Shard path escapes source directory: {sname!r}")
        if not spath.exists():
            raise FileNotFoundError(f"Missing shard: {spath}")
        hdr, base = read_safetensors_header(spath)
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            catalog[k] = (spath, base, v)
    return catalog


def stream_write_safetensors(
    out_path: Path,
    entries: list[tuple[str, Path, int, dict[str, Any], int, int, list[int]]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Stream slices `(name, src_path, src_data_base, meta, rel_start, rel_end, out_shape)` to `out_path`."""
    ordered = sorted(entries, key=lambda x: x[0])
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, _spath, _base, meta, rel_start, rel_end, out_shape in ordered:
        size = rel_end - rel_start
        if size < 0:
            raise ValueError(f"Negative slice size for {name}")
        header[name] = {
            "dtype": meta["dtype"],
            "shape": out_shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header so data payload starts on a 16-byte boundary (direct uint4 Metal 4 loads).
    pad = (16 - ((8 + len(hdr_bytes)) % 16)) % 16
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_bytes)))
            out_f.write(hdr_bytes)
            for name, spath, base, meta, rel_start, rel_end, _out_shape in ordered:
                src_start = base + int(meta["data_offsets"][0]) + rel_start
                rem = rel_end - rel_start
                with spath.open("rb") as in_f:
                    in_f.seek(src_start)
                    while rem > 0:
                        chunk = in_f.read(min(CHUNK_BYTES, rem))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF reading {name} from {spath}")
                        out_f.write(chunk)
                        rem -= len(chunk)
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return 8 + len(hdr_bytes) + offset


def slice_axis0(meta: dict[str, Any], e_start: int, e_count: int) -> tuple[int, int, list[int]]:
    shape = list(meta["shape"])
    total_e = int(shape[0])
    if e_start < 0 or e_count <= 0 or e_start + e_count > total_e:
        raise ValueError(f"Invalid axis-0 slice [{e_start}:{e_start+e_count}] for shape {shape}")
    total_bytes = int(meta["data_offsets"][1]) - int(meta["data_offsets"][0])
    if total_bytes % total_e != 0:
        raise ValueError(f"Tensor byte length {total_bytes} not divisible by axis-0 {total_e}")
    row_bytes = total_bytes // total_e
    out_shape = [e_count] + shape[1:]
    return e_start * row_bytes, (e_start + e_count) * row_bytes, out_shape


def copy_meta_files(src_dir: Path, dst_dir: Path, dry_run: bool) -> list[str]:
    copied: list[str] = []
    for fname in META_FILES:
        src = src_dir / fname
        if src.exists():
            copied.append(fname)
            if not dry_run:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst_dir / fname)
    return copied


def prepare_gpu(
    src_dir: Path,
    out_dir: Path,
    start_layer: int,
    dspark_dir: Path | None,
    hardlink_local: bool,
    dry_run: bool,
) -> dict[str, Any]:
    if out_dir.resolve() == src_dir.resolve():
        raise ValueError(f"--out ({out_dir}) must be a different directory from --src ({src_dir})")
    catalog = build_tensor_catalog(src_dir)
    buckets: dict[str, list[tuple[str, Path, int, dict[str, Any], int, int, list[int]]]] = {}
    omitted = 0

    for name, (spath, base, meta) in catalog.items():
        target: str | None = None
        if name in TOP_TENSORS:
            target = "model-top.safetensors"
        else:
            m = _LAYER_RE.match(name)
            if m:
                li = int(m.group(1))
                suffix = m.group(2)
                if li < start_layer:
                    target = f"model-layer-{li:02d}.safetensors"
                elif suffix not in ROUTED_SUFFIXES:
                    target = "model-upper-nonrouted.safetensors"
        if target is None:
            omitted += 1
            continue
        size = int(meta["data_offsets"][1]) - int(meta["data_offsets"][0])
        buckets.setdefault(target, []).append((name, spath, base, meta, 0, size, list(meta["shape"])))

    total_bytes = 0
    weight_map: dict[str, str] = {}
    files_written: dict[str, int] = {}
    for fname, entries in sorted(buckets.items()):
        for name, *_ in entries:
            weight_map[name] = fname
        out_path = out_dir / fname
        est = sum(e[5] - e[4] for e in entries)
        if dry_run:
            files_written[fname] = est
            total_bytes += est
            continue
        # Fast-path: if every tensor in `entries` comes verbatim from a single source shard with identical tensor set,
        # hardlink when requested and on the same filesystem!
        src_paths = {e[1] for e in entries}
        can_link = False
        if hardlink_local and len(src_paths) == 1:
            only_src = next(iter(src_paths))
            hdr, _ = read_safetensors_header(only_src)
            src_keys = {k for k in hdr.keys() if k != "__metadata__"}
            if src_keys == {e[0] for e in entries}:
                can_link = True
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if only_src.resolve() == out_path.resolve():
                    raise ValueError(f"Refusing to overwrite source shard in place: {only_src}")
                if out_path.exists():
                    out_path.unlink()
                try:
                    os.link(only_src, out_path)
                    written = out_path.stat().st_size
                except OSError:
                    can_link = False
        if not can_link:
            written = stream_write_safetensors(out_path, entries, metadata={"format": "pt"})
        files_written[fname] = written
        total_bytes += written

    copied_meta = copy_meta_files(src_dir, out_dir, dry_run)
    if not dry_run:
        idx = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

    cfg_path = src_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        num_layers = int(cfg.get("num_hidden_layers", 64))
    else:
        num_layers = 64

    dspark_copied: list[str] = []
    if dspark_dir is not None:
        if not dspark_dir.exists() or not dspark_dir.is_dir():
            raise FileNotFoundError(f"Explicit --dspark-dir does not exist or is not a directory: {dspark_dir}")
        dst_ds = out_dir / "dspark"
        for p in sorted(dspark_dir.iterdir()):
            if p.is_file() and p.name in ("config.json", "model.safetensors", "SHA256SUMS", "README.md"):
                dspark_copied.append(p.name)
                if not dry_run:
                    dst_ds.mkdir(parents=True, exist_ok=True)
                    dst_file = dst_ds / p.name
                    if dst_file.exists():
                        dst_file.unlink()
                    try:
                        if hardlink_local:
                            os.link(p, dst_file)
                        else:
                            shutil.copy2(p, dst_file)
                    except OSError:
                        shutil.copy2(p, dst_file)

    return {
        "ok": True,
        "role": "gpu",
        "start_layer": start_layer,
        "local_layers": start_layer,
        "remote_layers": max(0, num_layers - start_layer),
        "files": len(files_written),
        "omitted_tensors": omitted,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 2),
        "meta_files": copied_meta,
        "dspark_files": dspark_copied,
        "dry_run": dry_run,
    }


def prepare_mac(
    src_dir: Path,
    out_dir: Path,
    start_layer: int,
    ep_world: int,
    ep_rank: int,
    dry_run: bool,
) -> dict[str, Any]:
    if out_dir.resolve() == src_dir.resolve():
        raise ValueError(f"--out ({out_dir}) must be a different directory from --src ({src_dir})")
    if ep_world not in (1, 2):
        raise ValueError(f"Unsupported --ep-world {ep_world} (expected 1 or 2)")
    if ep_rank < 0 or ep_rank >= ep_world:
        raise ValueError(f"Invalid --ep-rank {ep_rank} for --ep-world {ep_world}")

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    num_experts = int(cfg["num_experts"])
    e_per = num_experts // ep_world
    e_start = ep_rank * e_per
    e_count = e_per if ep_rank + 1 < ep_world else (num_experts - e_start)

    catalog = build_tensor_catalog(src_dir)
    per_layer: dict[int, list[tuple[str, Path, int, dict[str, Any], int, int, list[int]]]] = {}

    for li in range(start_layer, num_layers):
        entries: list[tuple[str, Path, int, dict[str, Any], int, int, list[int]]] = []
        for suffix in sorted(ROUTED_SUFFIXES):
            tname = f"layers.{li}.{suffix}"
            if tname not in catalog:
                raise KeyError(f"Missing expected routed tensor {tname}")
            spath, base, meta = catalog[tname]
            rel_s, rel_e, out_shape = slice_axis0(meta, e_start, e_count)
            entries.append((tname, spath, base, meta, rel_s, rel_e, out_shape))
        per_layer[li] = entries

    total_bytes = 0
    weight_map: dict[str, str] = {}
    meta_hdr = {
        "format": "pt",
        "hybridafd_ep_world": str(ep_world),
        "hybridafd_ep_rank": str(ep_rank),
        "hybridafd_e_start": str(e_start),
        "hybridafd_e_count": str(e_count),
    }

    for li, entries in sorted(per_layer.items()):
        fname = f"model-mac-layer-{li:02d}.safetensors"
        for tname, *_ in entries:
            weight_map[tname] = fname
        est = sum(e[5] - e[4] for e in entries)
        if dry_run:
            total_bytes += est
        else:
            out_path = out_dir / fname
            if out_path.exists() and out_path.stat().st_size >= est:
                # Verify header matches expected shape & ep_rank before skipping
                try:
                    existing_hdr, _ = read_safetensors_header(out_path)
                    ex_meta = existing_hdr.get("__metadata__", {})
                    if (
                        ex_meta.get("hybridafd_ep_world") == str(ep_world)
                        and ex_meta.get("hybridafd_ep_rank") == str(ep_rank)
                        and len(existing_hdr) - 1 == len(entries)
                    ):
                        total_bytes += out_path.stat().st_size
                        continue
                except Exception:
                    pass
            written = stream_write_safetensors(out_path, entries, metadata=meta_hdr)
            total_bytes += written

    copied_meta = copy_meta_files(src_dir, out_dir, dry_run)
    if not dry_run:
        idx = {"metadata": {"total_size": total_bytes}, "weight_map": dict(sorted(weight_map.items()))}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "role": "mac",
        "start_layer": start_layer,
        "remote_layers": num_layers - start_layer,
        "ep_world": ep_world,
        "ep_rank": ep_rank,
        "e_start": e_start,
        "e_count": e_count,
        "files": len(per_layer),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 2),
        "meta_files": copied_meta,
        "dry_run": dry_run,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Amazon Ergo 1.1T MXFP4 GPU/Mac shards.")
    ap.add_argument("--src", required=True, type=Path, help="Path to full Hugging Face Amazon-FMR/Ergo directory")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for prepared shards")
    ap.add_argument("--role", required=True, choices=("gpu", "mac"), help="Target role")
    ap.add_argument("--start-layer", type=int, default=16, help="First remote MoE layer on Mac (default: 16 -> L0..L15 GPU, L16..L63 Mac)")
    ap.add_argument("--ep-world", type=int, default=1, help="Mac expert-parallel world size (1 or 2)")
    ap.add_argument("--ep-rank", type=int, default=0, help="Mac expert-parallel rank (0 or 1)")
    ap.add_argument("--dspark-dir", type=Path, default=None, help="Optional path to Amazon-FMR/Ergo-dspark directory (GPU role)")
    ap.add_argument("--no-hardlink", action="store_true", help="Copy local shards instead of hardlinking (GPU role)")
    ap.add_argument("--dry-run", action="store_true", help="Compute exact shard plan without writing files")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args()

    if args.role == "gpu":
        res = prepare_gpu(
            src_dir=args.src,
            out_dir=args.out,
            start_layer=args.start_layer,
            dspark_dir=args.dspark_dir,
            hardlink_local=not args.no_hardlink,
            dry_run=args.dry_run,
        )
    else:
        res = prepare_mac(
            src_dir=args.src,
            out_dir=args.out,
            start_layer=args.start_layer,
            ep_world=args.ep_world,
            ep_rank=args.ep_rank,
            dry_run=args.dry_run,
        )

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[prepare_ergo] role={res['role']} start_layer={res['start_layer']} "
            f"files={res['files']} total={res['total_gib']} GiB dry_run={res['dry_run']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
