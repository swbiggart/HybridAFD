#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Role-split checkpoint slicer for Thinking Machines Inkling-2 (`Small` & `Mini`).

Inspects a Hugging Face Inkling-2 checkpoint (`model.safetensors.index.json` or single
`model.safetensors`, plus optional `mtp.safetensors`) and extracts minimal, role-specific
checkpoints by streaming tensor bytes in 8 MiB chunks with zero full-checkpoint RAM buffering:

  - `--role gpu`:
      Embeddings, norms, unembed, `attn_res.*`, attention/sconv/router tensors for all layers,
      optional vision tower (`--no-vision` to drop) and `mtp.safetensors` (`--no-mtp` to drop),
      PLUS full routed experts ONLY for layers in `local_layer_mask` (automatically including
      any `F8_E4M3` MXFP8 boundary layers such as `Inkling-2-Small` `L47`).
  - `--role mac`:
      ONLY pure NVFP4 (`U8` packed + `F8_E4M3` g16 scales + `F32` `amax` + `F32`
      `outer_scale_denominator`) routed expert tensors for remote layers (`~local_layer_mask`).
      Emits 16-byte-aligned per-layer safetensors shards for zero-copy Apple Silicon Metal mmap
      (single-Mac EP=1; NVFP4 EP=2 will be added once the Metal NVFP4 kernels support EP sharding).

Security hygiene:
  - Enforces strict path-traversal containment on every shard filename in the index.
  - Enforces a 256 MiB (`MAX_HEADER_BYTES`) safetensors header cap before reading header bytes.
  - Validates every tensor `data_offsets` span against the actual file length.

Pure Python 3.9+ stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

_FABRICTUNE_SRC = Path(__file__).resolve().parent.parent / "packages" / "fabrictune" / "src"
if _FABRICTUNE_SRC.is_dir() and str(_FABRICTUNE_SRC) not in sys.path:
    sys.path.insert(0, str(_FABRICTUNE_SRC))

from fabrictune.introspect import read_safetensors_header_with_offset  # noqa: E402

CHUNK_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safetensors JSON header cap
MAX_LAYERS = 128

META_FILES_GPU = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "hf_quant_config.json",
)
META_FILES_MAC = (
    "config.json",
    "hf_quant_config.json",
)

DTYPE_ITEMSIZE: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

_LAYER_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.(.+)$")
_ROUTED_EXPERT_SUFFIXES = frozenset({
    "mlp.experts.w13_weight",
    "mlp.experts.w13_weight_scale",
    "mlp.experts.w13_weight_amax",
    "mlp.experts.w13_weight_outer_scale_denominator",
    "mlp.experts.w2_weight",
    "mlp.experts.w2_weight_scale",
    "mlp.experts.w2_weight_amax",
    "mlp.experts.w2_weight_outer_scale_denominator",
})
_AXIS0_SHARDABLE_SUFFIXES = frozenset({
    "mlp.experts.w13_weight",
    "mlp.experts.w13_weight_scale",
    "mlp.experts.w13_weight_amax",
    "mlp.experts.w2_weight",
    "mlp.experts.w2_weight_scale",
    "mlp.experts.w2_weight_amax",
})


def parse_layer_mask(spec: str | None, num_layers: int) -> set[int]:
    """Parse a non-contiguous layer mask (`0x...` hex bitmask or `6-17` / `0-9,47` ranges)."""
    if num_layers <= 0 or num_layers > MAX_LAYERS:
        raise ValueError(f"num_layers must be in 1..{MAX_LAYERS} (got {num_layers}).")
    if not spec or not spec.strip():
        return set()
    raw = spec.strip()
    if raw.lower().startswith("0x"):
        bits = int(raw, 16)
        if bits < 0:
            raise ValueError(f"Negative layer mask is not allowed: {spec!r}")
        if bits >= (1 << num_layers):
            raise ValueError(
                f"Layer mask {spec!r} sets bits >= num_layers ({num_layers})."
            )
        return {i for i in range(num_layers) if (bits >> i) & 1}

    out: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo = int(lo_s.strip())
            hi = int(hi_s.strip())
            if lo < 0 or lo > hi or hi >= num_layers:
                raise ValueError(
                    f"Layer range {tok!r} out of bounds for num_layers={num_layers}."
                )
            out.update(range(lo, hi + 1))
        else:
            idx = int(tok)
            if idx < 0 or idx >= num_layers:
                raise ValueError(
                    f"Layer index {idx} out of bounds for num_layers={num_layers}."
                )
            out.add(idx)
    return out


def format_layer_mask_hex(layers: set[int]) -> str:
    bits = 0
    for idx in layers:
        bits |= 1 << int(idx)
    return f"0x{bits:x}"


def format_layer_mask_ranges(layers: set[int]) -> str:
    """Format a set of layer indices as canonical compact ranges (e.g. '0-20,47' or '6-17')."""
    if not layers:
        return ""
    ordered = sorted(int(i) for i in layers)
    runs: list[str] = []
    start = prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        runs.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = idx
    runs.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(runs)


def resolve_safe_shard_path(
    src_dir: Path,
    shard_name: str,
    *,
    allow_hf_cache_symlinks: bool = False,
) -> Path:
    """Resolve `shard_name` strictly inside `src_dir`, preventing path-traversal & symlink escapes.

    When `allow_hf_cache_symlinks=True`, permits Hugging Face cache snapshot symlinks whose
    resolved target lives inside the sibling `../../blobs/` directory of the HF hub cache while
    still rejecting all parent-traversal strings, absolute paths, and arbitrary external symlinks.
    """
    if not isinstance(shard_name, str) or not shard_name or "\x00" in shard_name:
        raise ValueError(f"Unsafe shard filename: {shard_name!r}")
    if os.path.isabs(shard_name):
        raise ValueError(f"Absolute shard path rejected (path traversal guard): {shard_name!r}")
    parts = Path(shard_name).parts
    if any(p in ("..", "") for p in parts):
        raise ValueError(f"Parent-directory traversal rejected in shard name: {shard_name!r}")

    src_root = src_dir.resolve()
    raw_path = src_root / shard_name
    candidate = raw_path.resolve()
    try:
        candidate.relative_to(src_root)
        return candidate
    except ValueError as exc:
        if allow_hf_cache_symlinks and raw_path.is_symlink():
            # Standard HF cache layout: <repo>/snapshots/<rev>/<file> -> ../../blobs/<hash>
            # Require strict `snapshots/<rev>` parent structure and a real (non-symlink) `blobs` directory.
            blobs_raw = src_root.parent.parent / "blobs"
            if src_root.parent.name == "snapshots" and blobs_raw.is_dir() and not blobs_raw.is_symlink():
                blobs_root = blobs_raw.resolve()
                try:
                    candidate.relative_to(blobs_root)
                    return candidate
                except ValueError:
                    pass
        raise ValueError(
            f"Shard path {shard_name!r} resolves outside source directory {src_root}."
        ) from exc


def read_safetensors_header(path: Path, *, max_hdr_cap: int = MAX_HEADER_BYTES) -> tuple[dict[str, Any], int, int]:
    """Read and validate a safetensors header via canonical fabrictune.introspect.

    Returns `(header_dict, data_start_offset, file_size_bytes)`.
    """
    hdr, data_base, file_size = read_safetensors_header_with_offset(path, max_hdr_cap)
    data_len = file_size - data_base
    for tname, meta in hdr.items():
        if tname == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed tensor metadata for {tname!r} in {path.name}.")
        offs = meta.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2:
            raise ValueError(f"Malformed data_offsets for {tname!r} in {path.name}.")
        start, end = int(offs[0]), int(offs[1])
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"Out-of-bounds data_offsets [{start}, {end}] (data_len={data_len}) "
                f"for tensor {tname!r} in {path.name}."
            )
    return hdr, data_base, file_size


def _expected_tensor_nbytes(meta: dict[str, Any]) -> int | None:
    dtype = str(meta.get("dtype") or "")
    itemsize = DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None:
        return None
    shape = meta.get("shape")
    if not isinstance(shape, list):
        return None
    n = 1
    for dim in shape:
        n *= int(dim)
    return n * itemsize


def _validate_tensor_entry(
    name: str,
    suffix: str,
    meta: dict[str, Any],
    expected_experts: int | None = None,
) -> tuple[list[int], int, int]:
    """Validate tensor metadata and return `(shape, rel_byte_start, rel_byte_end)`."""
    src_start, src_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    total_bytes = src_end - src_start
    dtype = meta.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError(f"Tensor {name!r} is missing required string 'dtype'.")
    shape_raw = meta.get("shape")
    if not isinstance(shape_raw, list):
        raise ValueError(f"Tensor {name!r} is missing required list 'shape'.")
    shape = [int(d) for d in shape_raw]
    exp_bytes = _expected_tensor_nbytes(meta)
    if exp_bytes is not None and exp_bytes != total_bytes:
        raise ValueError(
            f"Tensor {name!r} byte length {total_bytes} != dtype/shape expected {exp_bytes}."
        )
    if suffix in _AXIS0_SHARDABLE_SUFFIXES and expected_experts is not None:
        if not shape or shape[0] != expected_experts:
            raise ValueError(
                f"Expert tensor {name!r} axis-0 dim {shape[0] if shape else None} "
                f"!= config n_routed_experts={expected_experts}."
            )
    return shape, src_start, src_end


def _alignment_sort_key(entry: tuple[str, Path, int, str, list[int], int, int]) -> tuple[int, str]:
    """Order tensors so 16B-aligned weights & scales precede 4B scalars (preserves Metal zero-copy mmap)."""
    name, _src, _base, _dtype, _shape, rel_start, rel_end = entry
    size = rel_end - rel_start
    if size % 16 == 0:
        bucket = 0
    elif size % 8 == 0:
        bucket = 1
    elif size % 4 == 0:
        bucket = 2
    else:
        bucket = 3
    return (bucket, name)


def _stream_write_safetensors(
    out_path: Path,
    entries: list[tuple[str, Path, int, str, list[int], int, int]],
) -> int:
    """Stream tensors from source shards into one safetensors file atomically.

    Each entry is `(name, src_path, src_data_base, dtype, out_shape, rel_start, rel_end)`.
    Pads the JSON header so `data_base = 8 + len(hdr_bytes)` is 16-byte aligned and writes
    16B-multiple tensors before 4B scalars so every packed weight/scale tensor stays 16B-aligned
    for zero-copy Apple Silicon Metal residency (avoids +49 GiB extra arena copy on w2_weight).
    """
    header: dict[str, Any] = {}
    offset = 0
    ordered = sorted(entries, key=_alignment_sort_key)
    for name, _src, _base, dtype, out_shape, rel_start, rel_end in ordered:
        size = rel_end - rel_start
        if size < 0:
            raise ValueError(f"Negative slice size for tensor {name!r}.")
        header[name] = {
            "dtype": dtype,
            "shape": out_shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (16 - ((8 + len(hdr_bytes)) % 16)) % 16
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    open_files: dict[Path, Any] = {}
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(len(hdr_bytes).to_bytes(8, "little"))
            out_f.write(hdr_bytes)
            for _name, src_path, data_base, _dtype, _shape, rel_start, rel_end in ordered:
                src_f = open_files.get(src_path)
                if src_f is None:
                    src_f = src_path.open("rb")
                    open_files[src_path] = src_f
                remaining = rel_end - rel_start
                src_f.seek(data_base + rel_start)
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


def _discover_weight_map(
    src_dir: Path,
    *,
    allow_hf_cache_symlinks: bool = False,
) -> tuple[dict[str, str], dict[Path, tuple[dict[str, Any], int, int]]]:
    """Load tensor->shard map from `model.safetensors.index.json` or single `model.safetensors`."""
    idx_path = src_dir / "model.safetensors.index.json"
    shard_headers: dict[Path, tuple[dict[str, Any], int, int]] = {}
    if idx_path.is_file():
        safe_idx = resolve_safe_shard_path(
            src_dir, "model.safetensors.index.json", allow_hf_cache_symlinks=allow_hf_cache_symlinks
        )
        idx = json.loads(safe_idx.read_text(encoding="utf-8"))
        raw_map = idx.get("weight_map")
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError(f"Empty or invalid weight_map in {idx_path}")
        weight_map: dict[str, str] = {}
        for tname, shard_name in raw_map.items():
            shard_path = resolve_safe_shard_path(
                src_dir, shard_name, allow_hf_cache_symlinks=allow_hf_cache_symlinks
            )
            if not shard_path.is_file():
                raise FileNotFoundError(f"Referenced shard missing: {shard_path}")
            if shard_path not in shard_headers:
                shard_headers[shard_path] = read_safetensors_header(shard_path)
            weight_map[str(tname)] = str(shard_name)
        return weight_map, shard_headers

    single = src_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"Missing model.safetensors.index.json and model.safetensors in {src_dir}"
        )
    safe_single = resolve_safe_shard_path(
        src_dir, "model.safetensors", allow_hf_cache_symlinks=allow_hf_cache_symlinks
    )
    hdr, data_base, fsize = read_safetensors_header(safe_single)
    shard_headers[safe_single] = (hdr, data_base, fsize)
    weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
    return weight_map, shard_headers


def detect_layer_precisions(
    src_dir: Path,
    weight_map: dict[str, str],
    shard_headers: dict[Path, tuple[dict[str, Any], int, int]],
    num_layers: int,
    *,
    allow_hf_cache_symlinks: bool = False,
) -> dict[int, str]:
    """Inspect each present layer's `w13_weight` dtype: `U8` -> `nvfp4`, `F8_E4M3` -> `mxfp8`.

    Role-filtered downloads intentionally omit expert shards belonging to the other role,
    so layers absent from `weight_map` are omitted here and required-layer presence is
    validated per-role in `prepare_inkling2_checkpoint`.
    """
    out: dict[int, str] = {}
    for layer_idx in range(num_layers):
        tname = f"model.llm.layers.{layer_idx}.mlp.experts.w13_weight"
        shard_name = weight_map.get(tname)
        if shard_name is None:
            continue
        shard_path = resolve_safe_shard_path(
            src_dir, shard_name, allow_hf_cache_symlinks=allow_hf_cache_symlinks
        )
        hdr, _base, _fs = shard_headers[shard_path]
        meta = hdr.get(tname)
        if not isinstance(meta, dict):
            raise KeyError(f"Tensor {tname!r} listed in index but missing from {shard_name}")
        dtype = str(meta.get("dtype") or "")
        if dtype == "U8":
            out[layer_idx] = "nvfp4"
        elif dtype == "F8_E4M3":
            out[layer_idx] = "mxfp8"
        else:
            raise ValueError(
                f"Unsupported Inkling-2 expert dtype {dtype!r} on layer {layer_idx} "
                "(expected U8 for NVFP4 or F8_E4M3 for MXFP8)."
            )
    return out


def prepare_inkling2_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    *,
    role: str,
    local_layers: int = 0,
    local_layer_mask: str | None = None,
    auto_boundary_local: bool = True,
    include_mtp: bool = True,
    include_vision: bool = True,
    allow_hf_cache_symlinks: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prepare a role-split GPU or Mac (EP=1) Inkling-2 checkpoint."""
    if role not in ("gpu", "mac"):
        raise ValueError(f"--role must be 'gpu' or 'mac' (got {role!r}).")

    src_dir = src_dir.expanduser().resolve()
    dst_dir = dst_dir.expanduser().resolve()
    if not dry_run and src_dir == dst_dir:
        raise ValueError(f"--dst ({dst_dir}) must be a different directory from --src ({src_dir}).")

    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    safe_cfg = resolve_safe_shard_path(
        src_dir, "config.json", allow_hf_cache_symlinks=allow_hf_cache_symlinks
    )
    cfg = json.loads(safe_cfg.read_text(encoding="utf-8"))
    if cfg.get("model_type") not in ("inkling2", "inkling2_loop"):
        raise ValueError(
            f"Expected Inkling-2 config.json with model_type in ('inkling2', 'inkling2_loop') (got {cfg.get('model_type')!r})."
        )
    text_cfg = cfg.get("text_config") or {}
    num_layers = int(text_cfg.get("num_hidden_layers") or 0)
    num_experts = int(text_cfg.get("n_routed_experts") or 0)
    if num_layers <= 0 or num_layers > MAX_LAYERS or num_experts <= 0:
        raise ValueError(
            f"Invalid Inkling-2 text_config dimensions: layers={num_layers}, experts={num_experts}."
        )
    if local_layers < 0 or local_layers > num_layers:
        raise ValueError(f"--local-layers must be in 0..{num_layers} (got {local_layers}).")

    weight_map, shard_headers = _discover_weight_map(
        src_dir, allow_hf_cache_symlinks=allow_hf_cache_symlinks
    )
    precisions = detect_layer_precisions(
        src_dir,
        weight_map,
        shard_headers,
        num_layers,
        allow_hf_cache_symlinks=allow_hf_cache_symlinks,
    )
    mxfp8_layers = sorted(l for l, p in precisions.items() if p == "mxfp8")

    local_set: set[int] = set(range(local_layers))
    local_set.update(parse_layer_mask(local_layer_mask, num_layers))
    if auto_boundary_local:
        local_set.update(mxfp8_layers)
    remote_set = sorted(set(range(num_layers)) - local_set)

    # Guard: Mac Metal worker runs pure NVFP4 only; refuse MXFP8 boundary layers on Mac.
    bad_mac_mxfp8 = sorted(l for l in remote_set if precisions.get(l) == "mxfp8")
    if role == "mac" and bad_mac_mxfp8:
        raise ValueError(
            f"Refusing to place F8_E4M3 MXFP8 boundary layer(s) {bad_mac_mxfp8} on Mac NVFP4 worker; "
            "include them in --local-layer-mask or leave --auto-boundary-local enabled."
        )

    # Validate that every layer whose experts this role requires actually has w13_weight & w2_weight present.
    required_expert_layers = remote_set if role == "mac" else sorted(local_set)
    missing_role_layers: list[int] = []
    for req_l in required_expert_layers:
        w13_k = f"model.llm.layers.{req_l}.mlp.experts.w13_weight"
        w2_k = f"model.llm.layers.{req_l}.mlp.experts.w2_weight"
        if w13_k not in weight_map or w2_k not in weight_map:
            missing_role_layers.append(req_l)
    if missing_role_layers:
        raise ValueError(
            f"Inkling-2 {role} checkpoint is missing required expert tensors (w13_weight/w2_weight) "
            f"on layer(s): {missing_role_layers}"
        )

    # Validate meta-file safe paths up front (including in --dry-run) so errors never leave partial output.
    meta_list = META_FILES_GPU if role == "gpu" else META_FILES_MAC
    safe_meta_files: list[tuple[str, Path]] = []
    for fn in meta_list:
        sp = src_dir / fn
        if sp.is_file():
            safe_sp = resolve_safe_shard_path(
                src_dir, fn, allow_hf_cache_symlinks=allow_hf_cache_symlinks
            )
            safe_meta_files.append((fn, safe_sp))

    buckets: dict[str, list[tuple[str, Path, int, str, list[int], int, int]]] = {}
    skipped_tensors = 0
    selected_tensors = 0
    total_selected_bytes = 0

    for tname in sorted(weight_map):
        shard_name = weight_map[tname]
        shard_path = resolve_safe_shard_path(
            src_dir, shard_name, allow_hf_cache_symlinks=allow_hf_cache_symlinks
        )
        hdr, data_base, _fsize = shard_headers[shard_path]
        meta = hdr.get(tname)
        if not isinstance(meta, dict):
            raise KeyError(f"Tensor {tname!r} listed in index but missing from {shard_name}")
        dtype_val = meta.get("dtype")
        if not isinstance(dtype_val, str) or not dtype_val:
            raise ValueError(f"Tensor {tname!r} in {shard_name} is missing a valid 'dtype'.")

        m = _LAYER_RE.match(tname)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx < 0 or layer_idx >= num_layers:
                raise ValueError(
                    f"Tensor {tname!r} references layer {layer_idx} outside 0..{num_layers - 1}."
                )
        if role == "mac":
            if not m:
                skipped_tensors += 1
                continue
            layer_idx = int(m.group(1))
            suffix = m.group(2)
            if layer_idx in local_set or suffix not in _ROUTED_EXPERT_SUFFIXES:
                skipped_tensors += 1
                continue
            out_shape, rel_s, rel_e = _validate_tensor_entry(
                tname, suffix, meta, expected_experts=num_experts
            )
            target = f"model-layer-{layer_idx:02d}.safetensors"
            buckets.setdefault(target, []).append(
                (tname, shard_path, data_base, dtype_val, out_shape, rel_s, rel_e)
            )
            selected_tensors += 1
            total_selected_bytes += rel_e - rel_s
        else:
            if tname.startswith("model.visual.") and not include_vision:
                skipped_tensors += 1
                continue
            if m:
                layer_idx = int(m.group(1))
                suffix = m.group(2)
                if suffix in _ROUTED_EXPERT_SUFFIXES:
                    if layer_idx not in local_set:
                        skipped_tensors += 1
                        continue
                    target = f"model-layer-{layer_idx:02d}.safetensors"
                else:
                    target = (
                        f"model-layer-{layer_idx:02d}.safetensors"
                        if layer_idx in local_set
                        else "model-remote-nonrouted.safetensors"
                    )
            else:
                target = "model-vision.safetensors" if tname.startswith("model.visual.") else "model-top.safetensors"

            exp_suffix = suffix if (m and suffix in _ROUTED_EXPERT_SUFFIXES) else ""
            out_shape, rel_s, rel_e = _validate_tensor_entry(
                tname, exp_suffix, meta, expected_experts=num_experts if exp_suffix else None
            )
            buckets.setdefault(target, []).append(
                (tname, shard_path, data_base, dtype_val, out_shape, rel_s, rel_e)
            )
            selected_tensors += 1
            total_selected_bytes += rel_e - rel_s

    if role == "mac" and not buckets:
        raise ValueError(
            "Mac role selected 0 remote NVFP4 expert tensors (check --local-layers / --local-layer-mask)."
        )

    # Validate optional mtp.safetensors safely before copying
    mtp_raw = src_dir / "mtp.safetensors"
    copy_mtp = bool(role == "gpu" and include_mtp and mtp_raw.is_file())
    mtp_safe: Path | None = None
    if copy_mtp:
        mtp_safe = resolve_safe_shard_path(
            src_dir, "mtp.safetensors", allow_hf_cache_symlinks=allow_hf_cache_symlinks
        )
        _ = read_safetensors_header(mtp_safe)

    written_files: dict[str, dict[str, int]] = {}
    copied_meta: list[str] = []
    out_weight_map: dict[str, str] = {}

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fn, safe_sp in safe_meta_files:
            shutil.copy2(safe_sp, dst_dir / fn)
            copied_meta.append(fn)
        if copy_mtp and mtp_safe is not None:
            shutil.copy2(mtp_safe, dst_dir / "mtp.safetensors")
            copied_meta.append("mtp.safetensors")

        for out_name in sorted(buckets):
            out_path = dst_dir / out_name
            nbytes = _stream_write_safetensors(out_path, buckets[out_name])
            written_files[out_name] = {"tensors": len(buckets[out_name]), "bytes": nbytes}
            for entry in buckets[out_name]:
                out_weight_map[entry[0]] = out_name

        idx_out = {
            "metadata": {
                "total_size": total_selected_bytes,
                "hybridafd_role": role,
                "local_layers": sorted(local_set),
                "remote_layers": remote_set,
                "local_layer_mask": format_layer_mask_hex(local_set),
            },
            "weight_map": out_weight_map,
        }
        tmp_idx = dst_dir / "model.safetensors.index.json.tmp"
        tmp_idx.write_text(json.dumps(idx_out, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_idx, dst_dir / "model.safetensors.index.json")
        copied_meta.append("model.safetensors.index.json")
    else:
        for out_name in sorted(buckets):
            est = sum(e[6] - e[5] for e in buckets[out_name])
            written_files[out_name] = {"tensors": len(buckets[out_name]), "bytes": est}

    return {
        "ok": True,
        "dry_run": dry_run,
        "role": role,
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "local_layers": sorted(local_set),
        "remote_layers": remote_set,
        "local_layer_mask": format_layer_mask_hex(local_set),
        "mxfp8_boundary_layers": mxfp8_layers,
        "include_mtp": copy_mtp,
        "include_vision": include_vision if role == "gpu" else False,
        "selected_tensors": selected_tensors,
        "skipped_tensors": skipped_tensors,
        "selected_bytes": total_selected_bytes,
        "files_written": written_files,
        "copied_meta": copied_meta,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Role-split Hugging Face Inkling-2 (Small/Mini) checkpoints for GPU or Mac (EP=1)."
    )
    ap.add_argument("--src", required=True, help="Source Inkling-2 Hugging Face checkpoint directory.")
    ap.add_argument("--dst", required=True, help="Destination sliced checkpoint directory.")
    ap.add_argument("--role", required=True, choices=("gpu", "mac"), help="Target role: gpu coordinator or mac NVFP4 worker.")
    ap.add_argument("--local-layers", type=int, default=0, help="Prefix local GPU layers 0..K-1 (default 0).")
    ap.add_argument(
        "--local-layer-mask",
        default=None,
        help="Non-contiguous local GPU layer mask (hex 0x... or comma ranges like '6-17' or '0-20,47').",
    )
    ap.add_argument(
        "--no-auto-boundary-local",
        action="store_true",
        help="Disable automatically forcing F8_E4M3 MXFP8 boundary layers local on GPU.",
    )
    ap.add_argument("--no-mtp", action="store_true", help="Omit mtp.safetensors from GPU output.")
    ap.add_argument("--no-vision", action="store_true", help="Omit model.visual.* tensors from GPU output.")
    ap.add_argument(
        "--allow-hf-cache-symlinks",
        action="store_true",
        help="Allow Hugging Face hub cache snapshot symlinks resolving inside ../../blobs/.",
    )
    ap.add_argument("--dry-run", action="store_true", help="Plan role split without writing files.")
    ap.add_argument("--json", action="store_true", help="Emit JSON manifest.")
    args = ap.parse_args(argv)

    res = prepare_inkling2_checkpoint(
        Path(args.src),
        Path(args.dst),
        role=args.role,
        local_layers=args.local_layers,
        local_layer_mask=args.local_layer_mask,
        auto_boundary_local=not args.no_auto_boundary_local,
        include_mtp=not args.no_mtp,
        include_vision=not args.no_vision,
        allow_hf_cache_symlinks=args.allow_hf_cache_symlinks,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        gib = res["selected_bytes"] / (1024 ** 3)
        prefix = "[DRY RUN] " if res["dry_run"] else ""
        print(
            f"{prefix}Prepared Inkling-2 {res['role']} checkpoint in {res['dst_dir']} "
            f"(local_mask={res['local_layer_mask']}, remote={len(res['remote_layers'])}L, "
            f"{res['selected_tensors']} tensors, {gib:.2f} GiB)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
