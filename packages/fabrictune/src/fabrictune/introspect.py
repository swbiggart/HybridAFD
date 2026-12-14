# SPDX-License-Identifier: Apache-2.0
"""Layer 2 pure-stdlib Hugging Face config.json & binary .safetensors header introspector.

Reads ONLY `config.json` and the 8-byte little-endian header length + JSON metadata
header of each `.safetensors` shard (zero weight bytes read!). Emits a generic `LayerGraph`.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any
from collections.abc import Mapping

_DTYPE_BYTES: dict[str, float] = {
    "BOOL": 1.0,
    "U8": 1.0,
    "I8": 1.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
}

_LAYER_INDEX_RX = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
_EXPERT_TOKEN_RX = re.compile(r"(?:^|\.)(?:experts|routed_experts|moe\.experts)\.", re.IGNORECASE)
_SHARED_EXPERT_RX = re.compile(r"shared_expert", re.IGNORECASE)
_EXTRA_TABLE_RX = re.compile(r"(?:embedding_table|per_layer_embed|ple_|lookup_table|ngram_table)", re.IGNORECASE)
MAX_INTROSPECT_LAYERS = 4096


def read_safetensors_header_with_offset(
    path: str | Path,
    max_header_bytes: int = 256 * 1024 * 1024,
) -> tuple[dict[str, Any], int, int]:
    """Read ONLY the JSON metadata header from a `.safetensors` file plus `(data_base, file_size)`."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"{p.name}: truncated safetensors file (<8 bytes)")
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{p.name}: truncated safetensors header length")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > max_header_bytes:
            raise ValueError(f"{p.name}: unreasonable safetensors header length {hdr_len}")
        if 8 + hdr_len > file_size:
            raise ValueError(f"{p.name}: safetensors header length {hdr_len} exceeds file size {file_size}")
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"{p.name}: truncated safetensors JSON header")
    meta = json.loads(hdr_bytes.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{p.name}: safetensors header must be a JSON object")
    return meta, 8 + hdr_len, file_size


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read ONLY the JSON metadata header from a `.safetensors` file (zero weight reads)."""
    meta, _, _ = read_safetensors_header_with_offset(path)
    return meta


def _tensor_nbytes(spec: Mapping[str, Any]) -> int:
    offsets = spec.get("data_offsets")
    if isinstance(offsets, list) and len(offsets) == 2:
        delta = int(offsets[1]) - int(offsets[0])
        if delta >= 0:
            return delta
    dtype = str(spec.get("dtype") or "BF16").upper()
    bpe = _DTYPE_BYTES.get(dtype, 2.0)
    shape = spec.get("shape") or []
    nel = 1
    for dim in shape:
        nel *= int(dim)
    return int(round(nel * bpe))


def _resolve_text_config(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, Mapping) else cfg


def introspect_checkpoint(
    checkpoint_dir: str | Path,
    *,
    repo_id: str | None = None,
    kv_dtype_bytes: int = 2,
    activation_dtype_bytes: int = 2,
) -> dict[str, Any]:
    """Introspect a local HF checkpoint directory (`config.json` + `.safetensors` headers).

    Returns a strictly engine-agnostic `LayerGraph` dictionary containing:
      - architecture dims (`num_hidden_layers`, `hidden_size`, `num_attention_heads`,
        `num_key_value_heads`, `head_dim`, `num_experts`, `num_experts_per_tok`)
      - per-layer weight byte breakdown (`layers[]`: `total_bytes`, `attention_bytes`,
        `routed_expert_bytes`, `shared_bytes`, `active_decode_bytes`, `kv_bytes_per_token`)
      - totals (`total_weight_bytes`, `non_layer_bytes`, `active_decode_bytes`,
        `kv_bytes_per_token`, `activation_bytes_per_token`)
      - `extra_tables[]`: large auxiliary lookup/embedding tables with per-table byte size
        and `ram_auto_min_gib`
    """
    root = Path(checkpoint_dir)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {root}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = _resolve_text_config(raw_cfg)

    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
    if num_layers < 0 or num_layers > MAX_INTROSPECT_LAYERS:
        raise ValueError(f"Unreasonable num_hidden_layers={num_layers} in {cfg_path} (max {MAX_INTROSPECT_LAYERS})")
    max_allowed_layer_idx = (
        min(MAX_INTROSPECT_LAYERS, max(num_layers + 16, 256))
        if num_layers > 0
        else MAX_INTROSPECT_LAYERS
    )
    hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
    num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 1)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_heads)
    head_dim = int(cfg.get("head_dim") or (hidden_size // max(1, num_heads)))
    num_experts = int(
        cfg.get("num_routed_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 0
    )
    topk = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or (1 if num_experts == 0 else 2))

    # Detect hybrid linear/recurrent layers if declared in config.json
    layer_types = cfg.get("layer_types") if isinstance(cfg.get("layer_types"), list) else None
    kv_lora_rank = int(cfg.get("kv_lora_rank") or 0)
    qk_rope_head_dim = int(cfg.get("qk_rope_head_dim") or 0)

    shard_paths = sorted(root.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {root}")

    per_layer: list[dict[str, Any]] = [
        {
            "index": i,
            "kind": (
                str(layer_types[i])
                if layer_types and i < len(layer_types)
                else "attention"
            ),
            "total_bytes": 0,
            "attention_bytes": 0,
            "routed_expert_bytes": 0,
            "shared_bytes": 0,
            "active_decode_bytes": 0,
            "kv_bytes_per_token": 0,
        }
        for i in range(num_layers)
    ]

    non_layer_bytes = 0
    total_weight_bytes = 0
    extra_tables_map: dict[str, int] = {}
    tensor_count = 0

    for sp in shard_paths:
        hdr = read_safetensors_header(sp)
        for tname, spec in hdr.items():
            if tname == "__metadata__" or not isinstance(spec, dict):
                continue
            nbytes = _tensor_nbytes(spec)
            tensor_count += 1
            total_weight_bytes += nbytes

            m_layer = _LAYER_INDEX_RX.search(tname)
            if m_layer is None:
                non_layer_bytes += nbytes
                if _EXTRA_TABLE_RX.search(tname) and nbytes >= 64 * 1024 * 1024:
                    prefix = tname.split(".")[0]
                    extra_tables_map[prefix] = extra_tables_map.get(prefix, 0) + nbytes
                continue

            lidx = int(m_layer.group(1))
            if lidx < 0 or lidx >= max_allowed_layer_idx:
                raise ValueError(
                    f"{sp.name}: layer index {lidx} in tensor {tname!r} exceeds bound {max_allowed_layer_idx - 1}"
                )
            if lidx >= len(per_layer):
                while len(per_layer) <= lidx:
                    per_layer.append(
                        {
                            "index": len(per_layer),
                            "kind": "attention",
                            "total_bytes": 0,
                            "attention_bytes": 0,
                            "routed_expert_bytes": 0,
                            "shared_bytes": 0,
                            "active_decode_bytes": 0,
                            "kv_bytes_per_token": 0,
                        }
                    )
            entry = per_layer[lidx]
            entry["total_bytes"] += nbytes
            if _EXPERT_TOKEN_RX.search(tname) and not _SHARED_EXPERT_RX.search(tname):
                entry["routed_expert_bytes"] += nbytes
            elif any(tok in tname.lower() for tok in ("self_attn", "attn", "mamba", "linear_attn", "mixer")):
                entry["attention_bytes"] += nbytes
            else:
                entry["shared_bytes"] += nbytes

    total_active_bytes = non_layer_bytes
    total_kv_bytes_per_token = 0
    for entry in per_layer:
        non_routed = entry["total_bytes"] - entry["routed_expert_bytes"]
        if num_experts > 0 and entry["routed_expert_bytes"] > 0:
            active_routed = int(round(entry["routed_expert_bytes"] * (min(topk, num_experts) / float(num_experts))))
        else:
            active_routed = entry["routed_expert_bytes"]
        entry["active_decode_bytes"] = non_routed + active_routed
        total_active_bytes += entry["active_decode_bytes"]

        kind_l = str(entry["kind"]).lower()
        if any(tok in kind_l for tok in ("mamba", "linear", "gdn", "ssm", "recurrent")):
            kv_layer = 0
        elif kv_lora_rank > 0:
            # Compressed latent KV cache (MLA)
            kv_layer = (kv_lora_rank + qk_rope_head_dim) * kv_dtype_bytes
        else:
            # Standard GQA/MHA K + V cache
            kv_layer = 2 * num_kv_heads * head_dim * kv_dtype_bytes
        entry["kv_bytes_per_token"] = kv_layer
        total_kv_bytes_per_token += kv_layer

    extra_tables = [
        {
            "name": name,
            "bytes": bsz,
            "gib": round(bsz / float(1024 ** 3), 4),
            "ram_auto_min_gib": round(max(64.0, (bsz / float(1024 ** 3)) + 24.0), 2),
        }
        for name, bsz in sorted(extra_tables_map.items())
    ]

    activation_bytes_per_token = hidden_size * activation_dtype_bytes

    return {
        "repo_id": repo_id or root.name,
        "architecture": (cfg.get("architectures") or [cfg.get("model_type") or "unknown"])[0],
        "num_layers": len(per_layer),
        "hidden_size": hidden_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "num_experts": num_experts,
        "num_experts_per_tok": topk,
        "shard_count": len(shard_paths),
        "tensor_count": tensor_count,
        "total_weight_bytes": total_weight_bytes,
        "total_weight_gib": round(total_weight_bytes / float(1024 ** 3), 4),
        "non_layer_bytes": non_layer_bytes,
        "active_decode_bytes": total_active_bytes,
        "kv_bytes_per_token": total_kv_bytes_per_token,
        "activation_bytes_per_token": activation_bytes_per_token,
        "layers": per_layer,
        "extra_tables": extra_tables,
    }
