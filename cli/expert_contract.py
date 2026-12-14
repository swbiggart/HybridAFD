# SPDX-License-Identifier: Apache-2.0
"""Authenticated v1 expert compatibility checks, repeated by the native coordinator at admission."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from cli.errors import HybridAFDError

EVIDENCE = struct.Struct("<8I2Q32s32s")
_FIELDS = ("version", "architecture", "quant", "format_revision", "vocabulary", "required_flags",
           "routed_scale_bits", "routing_revision", "mask_lo", "mask_hi", "tokenizer_sha256", "routers_sha256")
_QWEN4_LAYERS = (1 << 40) - 1
_GLM_LAYERS = ((1 << 45) - 1) & ~7
_GLM_SLUG = "glm-5.3-flash-fp8"
_REMAP = {"expert_order", "expert_map", "expert_permutation", "layer_order", "layer_map",
          "moe_router_topk_limited_devices", "moe_routed_scaling_factor"}
_ROUTER_PREFIX_FMTS = (
    "model.language_model.layers.{d}.mlp.gate.",
    "language_model.model.layers.{d}.mlp.gate.",
    "model.layers.{d}.mlp.gate.",
    "backbone.layers.{d}.mixer.gate.",
    "layers.{d}.ffn.gate.",
    "model.layers.{d}.ffn.gate.",
    "model.layers.{d}.block_sparse_moe.gate.",
    "model.layers.{d}.moe.gate.",
    "model.layers.{d}.feed_forward.gate.",
)
_QUANT_NAMES = {0: "mxfp4", 1: "nvfp4", 2: "fp8", 3: "bf16", 4: "fp8_pt"}


def supports_pair(slug: str, local: str, remote: str) -> bool:
    return (slug, local, remote) in {
        ("qwen4-35b-bf16", "bf16", "fp8"),
        ("qwen4-35b-fp8", "fp8", "bf16"),
        (_GLM_SLUG, "fp8", "nvfp4"),
        ("nemotron-3-super-120b-bf16", "bf16", "nvfp4"),
        ("nemotron-3-super-120b-fp8", "fp8_pt", "nvfp4"),
    }


def decode(data: bytes) -> dict[str, Any]:
    return {key: val.hex() if isinstance(val, bytes) else val
            for key, val in zip(_FIELDS, EVIDENCE.unpack(data))}


def _unique(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(fields)
    if len(fields) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def _read(path: Path, limit: int) -> bytes:
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if not raw or len(raw) > limit:
        raise ValueError(f"invalid size for {path.name}")
    return raw


def _has_nvfp4_in_mixed(fmt: dict[str, Any]) -> bool:
    ql = fmt.get("quantized_layers")
    if isinstance(ql, dict):
        for entry in ql.values():
            if isinstance(entry, dict) and entry.get("quant_algo") == "NVFP4":
                return True
    cg = fmt.get("config_groups")
    if isinstance(cg, dict):
        for entry in cg.values():
            w = entry.get("weights") if isinstance(entry, dict) else None
            if isinstance(w, dict) and w.get("num_bits") == 4:
                return True
    return False


def validate_local_format(cfg: dict[str, Any], quant: int) -> None:
    """Validate local checkpoint quantization_config against declared quant ID."""
    text = cfg.get("text_config")
    if isinstance(text, dict) and "quantization_config" in text:
        raise ValueError("ambiguous nested quantization format")
    fmt = cfg.get("quantization_config")
    if quant == 3:
        if fmt is not None:
            raise ValueError("expected unquantized BF16 checkpoint without quantization_config")
        return
    if not isinstance(fmt, dict) or {"version", "revision", "format_revision"}.intersection(fmt):
        raise ValueError("invalid or ambiguous quantization_config")
    if quant == 2:
        if (fmt.get("quant_method") != "fp8"
                or fmt.get("activation_scheme") != "dynamic"
                or fmt.get("weight_block_size") != [128, 128]
                or (fmt.get("fmt") is not None and fmt.get("fmt") != "e4m3")
                or (fmt.get("weight_per_tensor") is not None and fmt.get("weight_per_tensor") is not False)
                or (fmt.get("act_per_tensor") is not None and fmt.get("act_per_tensor") is not False)):
            raise ValueError("expected dynamic FP8-B128 format revision 1")
        return
    if quant == 4:
        if fmt.get("quant_method") == "modelopt" and fmt.get("quant_algo") == "FP8":
            return
        raise ValueError("expected ModelOpt per-tensor FP8 format revision 1")
    if quant == 1:
        algo = fmt.get("quant_algo")
        if fmt.get("quant_method") == "modelopt" and (
            algo == "NVFP4" or (algo == "MIXED_PRECISION" and _has_nvfp4_in_mixed(fmt))
        ):
            return
        raise ValueError("expected ModelOpt NVFP4 format revision 1")
    raise ValueError(f"unsupported contract quant id {quant}")


def _hash_canonical_value(h: "hashlib._Hash", val: Any) -> None:
    if val is None:
        h.update(b"null")
    elif isinstance(val, bool):
        h.update(b"b:1" if val else b"b:0")
    elif isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError("non-finite numeric metadata")
        if f == 0.0:
            f = 0.0
        h.update(b"n:" + struct.pack("<d", f))
    elif isinstance(val, str):
        raw = val.encode("utf-8")
        h.update(b"s:" + struct.pack("<I", len(raw)) + b":" + raw)
    elif isinstance(val, list):
        h.update(b"a:" + struct.pack("<I", len(val)) + b"[")
        for elem in val:
            _hash_canonical_value(h, elem)
            h.update(b",")
        h.update(b"]")
    else:
        raise ValueError(f"unsupported metadata value type: {type(val).__name__}")


def hash_quant_invariant_config(cfg: dict[str, Any], h: "hashlib._Hash") -> None:
    """Fold ONLY quant-invariant routing & geometry keys into `h` (matches Zig byte-for-byte)."""
    if not isinstance(cfg, dict):
        raise ValueError("invalid config object")
    if "text_config" in cfg:
        tc = cfg["text_config"]
        if not isinstance(tc, dict):
            raise ValueError("invalid text_config")
        text = tc
    else:
        text = cfg
    if _REMAP.intersection(cfg) or _REMAP.intersection(text):
        raise ValueError("unsupported routing convention")

    def _get(key: str) -> Any:
        v = text.get(key)
        if v is not None:
            return v
        return cfg.get(key)

    h.update(b"hybridafd.expert_contract.digest\n")
    fields = (
        ("architectures", cfg.get("architectures")),
        ("first_k_dense_replace", _get("first_k_dense_replace")),
        ("hidden_act", _get("hidden_act")),
        ("hidden_size", _get("hidden_size")),
        ("hybrid_override_pattern", _get("hybrid_override_pattern")),
        ("layer_types", _get("layer_types")),
        ("mlp_hidden_act", _get("mlp_hidden_act")),
        ("mlp_layer_types", _get("mlp_layer_types")),
        ("model_type", cfg.get("model_type")),
        ("moe_intermediate_size", _get("moe_intermediate_size")),
        ("moe_latent_size", _get("moe_latent_size")),
        ("n_group", _get("n_group")),
        ("n_routed_experts", _get("n_routed_experts")),
        ("norm_topk_prob", _get("norm_topk_prob")),
        ("num_experts", _get("num_experts")),
        ("num_experts_per_tok", _get("num_experts_per_tok")),
        ("num_hidden_layers", _get("num_hidden_layers")),
        ("routed_scaling_factor", _get("routed_scaling_factor")),
        ("scoring_func", _get("scoring_func")),
        ("swiglu_limit", _get("swiglu_limit")),
        ("text_model_type", text.get("model_type")),
        ("topk_group", _get("topk_group")),
        ("topk_method", _get("topk_method")),
        ("vocab_size", _get("vocab_size")),
    )
    for key, val in fields:
        if val is None:
            continue
        h.update(key.encode("ascii") + b"=")
        _hash_canonical_value(h, val)
        h.update(b"\n")


def derive_spec(cfg: dict[str, Any], owners: dict[str, str]) -> dict[str, Any]:
    """Derive generic contract spec (u128 allowed_layers, router prefix, bias, arch) from config + index."""
    if "text_config" in cfg:
        tc = cfg["text_config"]
        if not isinstance(tc, dict):
            raise ValueError("invalid text_config")
        text = tc
    else:
        text = cfg

    def _get(key: str) -> Any:
        v = text.get(key)
        return v if v is not None else cfg.get(key)

    num_layers = _get("num_hidden_layers")
    vocab = _get("vocab_size")
    experts = None
    for ek in ("n_routed_experts", "num_local_experts", "num_experts"):
        ev = _get(ek)
        if ev is not None:
            experts = ev
            break
    topk = _get("num_experts_per_tok")
    if type(num_layers) is not int or not (1 <= num_layers <= 128):
        raise ValueError("invalid num_hidden_layers")
    if type(vocab) is not int or vocab <= 0 or type(experts) is not int or experts <= 0:
        raise ValueError("missing vocabulary or expert count")
    if topk is not None and (type(topk) is not int or topk <= 0 or topk > experts):
        raise ValueError("invalid num_experts_per_tok")

    pat = _get("hybrid_override_pattern")
    dense_k = _get("first_k_dense_replace")
    if pat is not None and not isinstance(pat, str):
        raise ValueError("invalid hybrid_override_pattern")
    if isinstance(pat, str):
        if len(pat) != num_layers:
            raise ValueError("hybrid_override_pattern length mismatch")
        allowed = sum((1 << idx) for idx, ch in enumerate(pat) if ch == "E")
    elif type(dense_k) is int and dense_k > 0:
        if dense_k >= num_layers:
            raise ValueError("first_k_dense_replace >= num_hidden_layers")
        allowed = sum((1 << li) for li in range(dense_k, num_layers))
    elif dense_k is not None and (type(dense_k) is not int or dense_k < 0):
        raise ValueError("invalid first_k_dense_replace")
    else:
        allowed = (1 << num_layers) - 1
    if allowed == 0:
        raise ValueError("no MoE layers in config")

    first_moe = (allowed & -allowed).bit_length() - 1
    prefix_fmt = None
    has_bias = False
    for fmt in _ROUTER_PREFIX_FMTS:
        wkey = fmt.replace("{d}", str(first_moe)) + "weight"
        if wkey in owners:
            prefix_fmt = fmt
            bkey = fmt.replace("{d}", str(first_moe)) + "e_score_correction_bias"
            has_bias = bkey in owners
            break
    if prefix_fmt is None:
        raise ValueError("missing router weight key in safetensors index")

    raw_scale = _get("routed_scaling_factor")
    if raw_scale is None:
        scale = 1.0
    elif type(raw_scale) in (int, float):
        scale = float(raw_scale)
    else:
        raise ValueError("invalid routed_scaling_factor")
    if not math.isfinite(scale) or scale <= 0.0 or scale > 3.4028234663852886e+38:
        raise ValueError("invalid routed_scaling_factor")
    scale_f32_bytes = struct.pack("<f", scale)
    scale_f32 = struct.unpack("<f", scale_f32_bytes)[0]
    if not math.isfinite(scale_f32) or scale_f32 <= 0.0:
        raise ValueError("routed_scaling_factor underflows f32")
    scale_bits = struct.unpack("<I", scale_f32_bytes)[0]
    latent_sz = _get("moe_latent_size")
    has_latent = type(latent_sz) is int and latent_sz > 0
    arch = 3 if has_latent else (2 if has_bias else 1)
    return dict(
        architecture=arch,
        routing_revision=arch,
        vocabulary=vocab,
        routed_scale_bits=scale_bits,
        allowed_layers=allowed,
        num_layers=num_layers,
        num_experts=experts,
        topk=topk,
        router_prefix_fmt=prefix_fmt,
        has_bias=has_bias,
    )


def _read_tensor_entry(root: Path, owners: dict[str, str], cache: dict[str, tuple[int, dict[str, Any]]], key: str) -> tuple[str, list[int], bytes]:
    name = owners[key]
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("invalid indexed shard name")
    with (root / name).open("rb") as f:
        if name not in cache:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 64 << 20:
                raise ValueError("invalid safetensors header length")
            header = json.loads(f.read(length), object_pairs_hook=_unique)
            cache[name] = (length, header)
        length, header = cache[name]
        tensor = header[key]
        dtype = tensor["dtype"]
        shape = tensor["shape"]
        start, end = tensor["data_offsets"]
        if type(start) is not int or type(end) is not int or start < 0 or end < start:
            raise ValueError(f"invalid router offsets {key}")
        f.seek(8 + length + start)
        raw = f.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"truncated router tensor {key}")
        return dtype, shape, raw


def _hash_routers(root: Path, cfg: dict[str, Any], owners: dict[str, str], spec: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    hash_quant_invariant_config(cfg, digest)
    digest.update(b"routers\n")
    cache: dict[str, tuple[int, dict[str, Any]]] = {}
    allowed = spec["allowed_layers"]
    experts = spec["num_experts"]
    prefix_fmt = spec["router_prefix_fmt"]
    has_bias = spec["has_bias"]
    dtype_ids = {"BF16": (1, 2), "F32": (2, 4)}
    expected_router_hidden: int | None = None

    for layer in range(128):
        if not ((allowed >> layer) & 1):
            continue
        digest.update(struct.pack("<I", layer))
        wkey = prefix_fmt.replace("{d}", str(layer)) + "weight"
        dtype, shape, raw = _read_tensor_entry(root, owners, cache, wkey)
        if dtype not in dtype_ids or not isinstance(shape, list) or len(shape) != 2 or shape[0] != experts or shape[1] <= 0:
            raise ValueError(f"invalid router tensor {wkey}")
        dtype_id, elem_bytes = dtype_ids[dtype]
        if expected_router_hidden is None:
            expected_router_hidden = shape[1]
        elif expected_router_hidden != shape[1]:
            raise ValueError(f"inconsistent router hidden dim at layer {layer}")
        if len(raw) != experts * shape[1] * elem_bytes:
            raise ValueError(f"router byte size mismatch {wkey}")
        digest.update(struct.pack("<BQQ", dtype_id, shape[0], shape[1]))
        digest.update(raw)

        if not has_bias:
            digest.update(b"\x00")
        else:
            bkey = prefix_fmt.replace("{d}", str(layer)) + "e_score_correction_bias"
            bdtype, bshape, braw = _read_tensor_entry(root, owners, cache, bkey)
            if bdtype not in dtype_ids or not isinstance(bshape, list) or len(bshape) != 1 or bshape[0] != experts:
                raise ValueError(f"invalid router bias tensor {bkey}")
            bdtype_id, belem_bytes = dtype_ids[bdtype]
            if len(braw) != experts * belem_bytes:
                raise ValueError(f"router bias byte size mismatch {bkey}")
            digest.update(struct.pack("<BBQ", 1, bdtype_id, bshape[0]))
            digest.update(braw)

    if expected_router_hidden is None:
        raise ValueError("no router layers hashed")
    return digest.hexdigest()


def identity_with_spec(root: Path, local: int) -> tuple[str, str, dict[str, Any]]:
    try:
        cfg = json.loads(_read(root / "config.json", 16 << 20), object_pairs_hook=_unique)
        validate_local_format(cfg, local)
        index = json.loads(_read(root / "model.safetensors.index.json", 64 << 20), object_pairs_hook=_unique)
        owners = index["weight_map"]
        spec = derive_spec(cfg, owners)
        tokenizer = hashlib.sha256(_read(root / "tokenizer.json", 64 << 20)).hexdigest()
        routers = _hash_routers(root, cfg, owners, spec)
        return tokenizer, routers, spec
    except (AttributeError, KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError) as exc:
        raise HybridAFDError("ERR_WEIGHTS_MISMATCH", f"Cannot verify local expert identity ({exc}).",
                             fix="Select the full indexed checkpoint including its tokenizer and all router tensors.") from exc


def verify(root: Path, slug: str, local: int, requested: int, layers: list[int], proof: Any) -> None:
    """Compare identity evidence. Quantized expert bytes can differ between the peers."""
    if not supports_pair(slug, _QUANT_NAMES.get(local, ""), _QUANT_NAMES.get(requested, "")):
        raise HybridAFDError("ERR_INVALID_ARGS", "Unsupported mixed expert formats.")
    if not isinstance(proof, dict) or set(proof) != set(_FIELDS):
        raise HybridAFDError("ERR_WORKER_UNREACHABLE", "The worker did not provide a complete expert contract.",
                             fix="Use the matching worker release with the full original checkpoint.")
    tokenizer, routers, spec = identity_with_spec(root, local)
    allowed = spec["allowed_layers"]
    if (not layers or any(type(layer) is not int or not 0 <= layer < 128 or not (allowed & (1 << layer))
                          for layer in layers) or len(set(layers)) != len(layers)):
        raise HybridAFDError("ERR_INVALID_ARGS", "Invalid remote expert layer mapping.")
    mask = sum(1 << layer for layer in layers)
    expected = dict(
        version=1,
        architecture=spec["architecture"],
        quant=requested,
        format_revision=1,
        vocabulary=spec["vocabulary"],
        required_flags=0x10,
        routed_scale_bits=spec["routed_scale_bits"],
        routing_revision=spec["routing_revision"],
        tokenizer_sha256=tokenizer,
        routers_sha256=routers,
    )
    bad = [k for k, v in expected.items() if type(proof[k]) is not type(v) or proof[k] != v]
    lo, hi = proof["mask_lo"], proof["mask_hi"]
    allowed_lo = allowed & ((1 << 64) - 1)
    allowed_hi = allowed >> 64
    mask_lo_req = mask & ((1 << 64) - 1)
    mask_hi_req = mask >> 64
    if type(lo) is not int or lo < 0 or lo >= (1 << 64):
        bad.append("mask_lo")
    elif (lo & ~allowed_lo) or (lo & mask_lo_req) != mask_lo_req:
        bad.append("mask_lo")
    if type(hi) is not int or hi < 0 or hi >= (1 << 64):
        bad.append("mask_hi")
    elif (hi & ~allowed_hi) or (hi & mask_hi_req) != mask_hi_req:
        bad.append("mask_hi")
    if "mask_lo" not in bad and "mask_hi" not in bad and ((hi << 64) | lo) <= 0:
        bad.append("mask_lo")
    if bad:
        raise HybridAFDError("ERR_WORKER_UNREACHABLE", f"Incompatible expert contract ({', '.join(bad)}).",
                             fix="Match the checkpoint lineage, tokenizer, routing convention and physical layer split.")
