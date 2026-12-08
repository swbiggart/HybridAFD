#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency Qwen4-35B-A3B (FP8 & BF16) HybridAFD weight slicer.

Produces role-specific, vision-stripped weight directories from official Alibaba
Hugging Face checkpoints (`Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen4-35B-A3B`):

  - `--role mac`: Emits one 64-byte-aligned contiguous safetensors shard per
    remote layer (`model-layer-XX.safetensors`) containing stacked routed expert
    tensors (`layers.{L}.{w1,w3,w2}_weight`, plus F32 `{w1,w3,w2}_scale` for FP8)
    for zero-copy mmap into `hybridafd-mac-worker`.
  - `--role gpu`: Emits a compact text-only GPU coordinator directory containing
    the BF16 backbone, embeddings, lm_head, MTP-1, L2 PLE shards, and ONLY local
    layers' routed experts (`--local-layers K` or `--local-layer-mask 0x...`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

TOKENIZER_AND_META_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
)


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


def build_aligned_header(tensors_meta: list[tuple[str, str, list[int], int]]) -> tuple[bytes, dict[str, list[int]]]:
    """Build a safetensors header whose payload starts on a 64-byte boundary."""
    # First compute relative offsets with 64-byte alignment between tensors.
    offsets: dict[str, list[int]] = {}
    hdr_obj: dict[str, Any] = {}
    cur = 0
    for name, dtype, shape, nbytes in tensors_meta:
        pad = (64 - (cur % 64)) % 64
        cur += pad
        offsets[name] = [cur, cur + nbytes]
        hdr_obj[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cur, cur + nbytes]}
        cur += nbytes
    raw = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    # Pad header JSON with trailing spaces so (8 + len(raw)) % 64 == 0.
    rem = (8 + len(raw)) % 64
    if rem != 0:
        raw += b" " * (64 - rem)
    return struct.pack("<Q", len(raw)) + raw, offsets


class ShardReaderCache:
    """Thread-safe positional reader over source safetensors shards."""

    def __init__(self, src_dir: Path, weight_map: dict[str, str]) -> None:
        self.src_dir = src_dir
        self.weight_map = weight_map
        self._meta: dict[str, tuple[int, dict[str, Any]]] = {}
        self._fds: dict[str, int] = {}

    def preload_headers(self, filenames: set[str]) -> None:
        for fn in sorted(filenames):
            if fn not in self._meta:
                p = self.src_dir / fn
                self._meta[fn] = read_safetensors_header(p)
                self._fds[fn] = os.open(p, os.O_RDONLY)

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def info(self, key: str) -> tuple[str, list[int], int, int, int]:
        fn = self.weight_map[key]
        base_off, hdr = self._meta[fn]
        ent = hdr[key]
        a, b = ent["data_offsets"]
        return ent["dtype"], ent["shape"], self._fds[fn], base_off + a, b - a

    def read_bytes(self, key: str) -> bytes:
        _, _, fd, off, nbytes = self.info(key)
        return os.pread(fd, nbytes, off)


def parse_local_mask(num_layers: int, local_layers: int | None, mask_hex: str | None) -> int:
    if mask_hex is not None:
        return int(mask_hex, 0) & ((1 << num_layers) - 1)
    k = num_layers if local_layers is None else max(0, min(num_layers, local_layers))
    return (1 << k) - 1


def detect_checkpoint_kind(weight_map: dict[str, str]) -> str:
    if "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in weight_map:
        return "fp8"
    if "model.language_model.layers.0.mlp.experts.gate_up_proj" in weight_map:
        return "bf16"
    raise ValueError("Unrecognized Qwen4-MoE checkpoint layout (neither FP8 per-expert nor BF16 fused gate_up_proj)")


def slice_mac_layer_fp8(
    cache: ShardReaderCache,
    out_dir: Path,
    layer: int,
    num_experts: int,
    hidden: int,
    inter: int,
) -> tuple[str, list[str]]:
    shard_name = f"model-layer-{layer:02d}.safetensors"
    out_path = out_dir / shard_name
    tmp_path = out_dir / (shard_name + ".tmp")

    w_gu_bytes = num_experts * inter * hidden
    s_gu_bytes = num_experts * (inter // 128) * (hidden // 128) * 4
    w_dn_bytes = num_experts * hidden * inter
    s_dn_bytes = num_experts * (hidden // 128) * (inter // 128) * 4

    specs = [
        (f"layers.{layer}.w1_weight", "F8_E4M3", [num_experts, inter, hidden], w_gu_bytes),
        (f"layers.{layer}.w1_scale", "F32", [num_experts, inter // 128, hidden // 128], s_gu_bytes),
        (f"layers.{layer}.w3_weight", "F8_E4M3", [num_experts, inter, hidden], w_gu_bytes),
        (f"layers.{layer}.w3_scale", "F32", [num_experts, inter // 128, hidden // 128], s_gu_bytes),
        (f"layers.{layer}.w2_weight", "F8_E4M3", [num_experts, hidden, inter], w_dn_bytes),
        (f"layers.{layer}.w2_scale", "F32", [num_experts, hidden // 128, inter // 128], s_dn_bytes),
    ]
    hdr_bytes, offsets = build_aligned_header(specs)
    prefix = f"model.language_model.layers.{layer}.mlp.experts"
    role_map = [
        (f"layers.{layer}.w1_weight", "gate_proj.weight"),
        (f"layers.{layer}.w1_scale", "gate_proj.weight_scale_inv"),
        (f"layers.{layer}.w3_weight", "up_proj.weight"),
        (f"layers.{layer}.w3_scale", "up_proj.weight_scale_inv"),
        (f"layers.{layer}.w2_weight", "down_proj.weight"),
        (f"layers.{layer}.w2_scale", "down_proj.weight_scale_inv"),
    ]

    with open(tmp_path, "wb") as out:
        out.write(hdr_bytes)
        cur = 0
        for dst_name, suffix in role_map:
            start, end = offsets[dst_name]
            if start > cur:
                out.write(b"\x00" * (start - cur))
                cur = start
            for e in range(num_experts):
                data = cache.read_bytes(f"{prefix}.{e}.{suffix}")
                out.write(data)
                cur += len(data)
            if cur != end:
                raise RuntimeError(f"Size mismatch for {dst_name}: wrote {cur - start} != {end - start}")
    os.replace(tmp_path, out_path)
    return shard_name, [s[0] for s in specs]


def slice_mac_layer_bf16(
    cache: ShardReaderCache,
    out_dir: Path,
    layer: int,
    num_experts: int,
    hidden: int,
    inter: int,
) -> tuple[str, list[str]]:
    shard_name = f"model-layer-{layer:02d}.safetensors"
    out_path = out_dir / shard_name
    tmp_path = out_dir / (shard_name + ".tmp")

    one_gu_bytes = inter * hidden * 2
    w_gu_bytes = num_experts * one_gu_bytes
    w_dn_bytes = num_experts * hidden * inter * 2

    specs = [
        (f"layers.{layer}.w1_weight", "BF16", [num_experts, inter, hidden], w_gu_bytes),
        (f"layers.{layer}.w3_weight", "BF16", [num_experts, inter, hidden], w_gu_bytes),
        (f"layers.{layer}.w2_weight", "BF16", [num_experts, hidden, inter], w_dn_bytes),
    ]
    hdr_bytes, offsets = build_aligned_header(specs)

    gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    gu_dtype, _, gu_fd, gu_off, gu_len = cache.info(gu_key)
    dn_dtype, _, dn_fd, dn_off, dn_len = cache.info(dn_key)
    if gu_dtype != "BF16" or dn_dtype != "BF16":
        raise RuntimeError(f"Unexpected BF16 expert dtype on layer {layer}: gu={gu_dtype}, dn={dn_dtype}")
    if gu_len != 2 * w_gu_bytes or dn_len != w_dn_bytes:
        raise RuntimeError(f"Unexpected BF16 expert tensor size on layer {layer}: gu={gu_len}, dn={dn_len}")

    with open(tmp_path, "wb") as out:
        out.write(hdr_bytes)
        cur = 0
        # w1_weight = gate_up_proj[e, 0:inter, :]
        start, end = offsets[f"layers.{layer}.w1_weight"]
        if start > cur:
            out.write(b"\x00" * (start - cur))
            cur = start
        for e in range(num_experts):
            chunk = os.pread(gu_fd, one_gu_bytes, gu_off + e * 2 * one_gu_bytes)
            out.write(chunk)
            cur += len(chunk)
        if cur != end:
            raise RuntimeError(f"w1_weight size mismatch on layer {layer}: wrote {cur - start} != {end - start}")

        # w3_weight = gate_up_proj[e, inter:2*inter, :]
        start, end = offsets[f"layers.{layer}.w3_weight"]
        if start > cur:
            out.write(b"\x00" * (start - cur))
            cur = start
        for e in range(num_experts):
            chunk = os.pread(gu_fd, one_gu_bytes, gu_off + e * 2 * one_gu_bytes + one_gu_bytes)
            out.write(chunk)
            cur += len(chunk)
        if cur != end:
            raise RuntimeError(f"w3_weight size mismatch on layer {layer}: wrote {cur - start} != {end - start}")

        # w2_weight = down_proj[e, :, :] (stream in 64 MiB chunks)
        start, end = offsets[f"layers.{layer}.w2_weight"]
        if start > cur:
            out.write(b"\x00" * (start - cur))
            cur = start
        rem = dn_len
        pos = dn_off
        while rem > 0:
            take = min(rem, 64 * 1024 * 1024)
            buf = os.pread(dn_fd, take, pos)
            out.write(buf)
            pos += take
            rem -= take
            cur += len(buf)
        assert cur == end

    os.replace(tmp_path, out_path)
    return shard_name, [s[0] for s in specs]


def slice_mac(src_dir: Path, out_dir: Path, start_layer: int, workers: int) -> dict[str, Any]:
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    num_experts = int(tcfg["num_experts"])
    hidden = int(tcfg["hidden_size"])
    inter = int(tcfg["moe_intermediate_size"])

    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    kind = detect_checkpoint_kind(weight_map)

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_dir / "config.json", out_dir / "config.json")

    needed_files: set[str] = set()
    for layer in range(start_layer, num_layers):
        prefix = f"model.language_model.layers.{layer}.mlp.experts"
        for k, fn in weight_map.items():
            if k.startswith(prefix):
                needed_files.add(fn)

    cache = ShardReaderCache(src_dir, weight_map)
    cache.preload_headers(needed_files)
    new_weight_map: dict[str, str] = {}
    try:
        fn_worker = slice_mac_layer_fp8 if kind == "fp8" else slice_mac_layer_bf16
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {
                ex.submit(fn_worker, cache, out_dir, layer, num_experts, hidden, inter): layer
                for layer in range(start_layer, num_layers)
            }
            for fut in concurrent.futures.as_completed(futs):
                layer = futs[fut]
                shard_name, keys = fut.result()
                for k in keys:
                    new_weight_map[k] = shard_name
                print(f"[prepare_qwen4:mac:{kind}] layer {layer:02d}/{num_layers - 1:02d} -> {shard_name}", file=sys.stderr)
    finally:
        cache.close()

    total_bytes = sum((out_dir / f).stat().st_size for f in set(new_weight_map.values()))
    index_out = {
        "metadata": {"total_size": total_bytes, "hybridafd_role": "mac", "quant": kind, "start_layer": start_layer},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_out, indent=2) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "role": "mac",
        "quant": kind,
        "start_layer": start_layer,
        "num_layers": num_layers - start_layer,
        "total_bytes": total_bytes,
        "out_dir": str(out_dir),
    }


def slice_gpu(src_dir: Path, out_dir: Path, local_mask: int, keep_ple: bool) -> dict[str, Any]:
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    kind = detect_checkpoint_kind(weight_map)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in TOKENIZER_AND_META_FILES:
        src_p = src_dir / fn
        if src_p.is_file():
            shutil.copy2(src_p, out_dir / fn)
        elif (src_dir / "tokenizer-compat" / fn).is_file():
            shutil.copy2(src_dir / "tokenizer-compat" / fn, out_dir / fn)

    keep_keys: list[str] = []
    for k in sorted(weight_map.keys()):
        if k.startswith("model.visual."):
            continue
        if not keep_ple and ".ple.ple_embedding.ngram_embedding.shard_" in k:
            continue
        if ".mlp.experts." in k and k.startswith("model.language_model.layers."):
            parts = k.split(".")
            layer_id = int(parts[3])
            if ((local_mask >> layer_id) & 1) == 0:
                continue
        keep_keys.append(k)

    # Group kept keys by original shard so we can stream-copy intact shards via symlink or repack filtered shards.
    by_shard: dict[str, list[str]] = {}
    all_by_shard: dict[str, int] = {}
    for k, fn in weight_map.items():
        all_by_shard[fn] = all_by_shard.get(fn, 0) + 1
    for k in keep_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    for shard_fn, keys in sorted(by_shard.items()):
        src_shard = src_dir / shard_fn
        dst_shard = out_dir / shard_fn
        if len(keys) == all_by_shard[shard_fn]:
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            os.symlink(src_shard.resolve(), dst_shard)
            total_bytes += src_shard.stat().st_size
            for k in keys:
                new_weight_map[k] = shard_fn
            continue
        base_off, hdr = read_safetensors_header(src_shard)
        specs = []
        for k in keys:
            ent = hdr[k]
            a, b = ent["data_offsets"]
            specs.append((k, ent["dtype"], ent["shape"], b - a))
        hdr_bytes, offsets = build_aligned_header(specs)
        tmp_path = out_dir / (shard_fn + ".tmp")
        with open(src_shard, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(hdr_bytes)
            cur = 0
            for k in keys:
                start, end = offsets[k]
                if start > cur:
                    fout.write(b"\x00" * (start - cur))
                    cur = start
                a, b = hdr[k]["data_offsets"]
                fin.seek(base_off + a)
                rem = b - a
                while rem > 0:
                    chunk = fin.read(min(rem, 32 * 1024 * 1024))
                    if not chunk:
                        raise RuntimeError(f"Unexpected EOF reading {k} from {shard_fn}")
                    fout.write(chunk)
                    rem -= len(chunk)
                    cur += len(chunk)
                assert cur == end
        os.replace(tmp_path, dst_shard)
        total_bytes += dst_shard.stat().st_size
        for k in keys:
            new_weight_map[k] = shard_fn
        print(f"[prepare_qwen4:gpu:{kind}] repacked {shard_fn} ({len(keys)}/{all_by_shard[shard_fn]} tensors)", file=sys.stderr)

    index_out = {
        "metadata": {
            "total_size": total_bytes,
            "hybridafd_role": "gpu",
            "quant": kind,
            "local_layer_mask": hex(local_mask),
        },
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_out, indent=2) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "role": "gpu",
        "quant": kind,
        "local_layer_mask": hex(local_mask),
        "kept_tensors": len(keep_keys),
        "total_bytes": total_bytes,
        "out_dir": str(out_dir),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Slice official Qwen4-35B-A3B checkpoints for HybridAFD")
    ap.add_argument("--src", required=True, type=Path, help="Source Hugging Face checkpoint directory")
    ap.add_argument("--role", required=True, choices=("mac", "gpu"), help="Target role")
    ap.add_argument("--out", required=True, type=Path, help="Output directory")
    ap.add_argument("--start-layer", type=int, default=0, help="First remote layer to include (--role mac)")
    ap.add_argument("--local-layers", type=int, default=None, help="Prefix K local layers to keep (--role gpu)")
    ap.add_argument("--local-layer-mask", type=str, default=None, help="Explicit hex local layer mask (--role gpu)")
    ap.add_argument("--no-ple", action="store_true", help="Exclude PLE ngram shards (--role gpu)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel layer workers for --role mac")
    args = ap.parse_args(argv)

    cfg = json.loads((args.src / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])
    if args.role == "mac":
        res = slice_mac(args.src, args.out, args.start_layer, args.workers)
    else:
        mask = parse_local_mask(num_layers, args.local_layers, args.local_layer_mask)
        res = slice_gpu(args.src, args.out, mask, keep_ple=not args.no_ple)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
