# SPDX-License-Identifier: Apache-2.0
"""Declarative model & runtime catalog loader, schema validator, and layer-split math (`models/catalog.json`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.errors import HybridAFDError

from cli.schemas import CATALOG_SCHEMA

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_PATH = REPO_ROOT / "models" / "catalog.json"

REQUIRED_METAL_WORKERS = (
    "hybridafd-metal-mxfp4",
)
REQUIRED_CUDA_TARGETS = ("sm_120", "sm_121")
ALLOWED_POLICIES = ("prefix", "asym")
ALLOWED_SHARD_LAYOUTS = ("per_layer", "mixed_mlx")
ALLOWED_HARDWARE_TIERS = ("compact", "prosumer", "creator", "workstation")
REQUIRED_KERNEL_DEP_QUANTS = ("mxfp4",)

REQUIRED_MODEL_FIELDS: dict[str, tuple[type, ...]] = {
    "slug": (str,),
    "name": (str,),
    "upstream_repo": (str,),
    "quant": (str,),
    "metal_worker": (str,),
    "cuda_targets": (list,),
    "layers": (int,),
    "total_gib": (int, float),
    "per_layer_gib": (int, float),
    "base_coord_gib": (int, float),
    "placement_policy": (str,),
    "shard_layout": (str,),
    "min_rtx_gib": (int, float),
    "min_mac_gib": (int, float),
    "golden_shas": (dict,),
    "measured_receipts": (list,),
}


class CatalogValidationError(ValueError):
    """Raised when models/catalog.json fails schema validation."""


def model_backbone_layers(model: dict[str, Any]) -> int:
    """Return total backbone layer count (equals `layers` on uniform models, 88 on Nemotron-H)."""
    arch = model.get("architecture") or {}
    return int(arch.get("total_backbone_layers") or model["layers"])


def model_local_layer_bounds(model: dict[str, Any]) -> tuple[int, int]:
    """Return engine-supported inclusive [min_k, max_k] backbone cutoff bounds."""
    backbone_layers = model_backbone_layers(model)
    min_k = max(0, int(model.get("min_local_layers", 0)))
    max_k = min(backbone_layers - 1, int(model.get("max_local_layers", backbone_layers - 1)))
    return min_k, max_k


def model_moe_layer_indices(model: dict[str, Any]) -> list[int]:
    """Return exact sorted backbone indices of routed-MoE layers for a model."""
    arch = model.get("architecture") or {}
    explicit = arch.get("moe_layer_indices")
    if isinstance(explicit, list) and explicit:
        return [int(i) for i in explicit]
    pat = arch.get("hybrid_override_pattern")
    if isinstance(pat, str) and pat:
        return [i for i, ch in enumerate(pat) if ch == "E"]
    layers = int(model["layers"])
    dense = int(arch.get("dense_layers", 0) or 0)
    return list(range(dense, layers))


def model_layer_stats(
    model: dict[str, Any],
    local_layers: int,
    rank1_local_layers: int | None = None,
) -> dict[str, int]:
    """Single source of truth for backbone cutoff (`--local-layers`) -> exact local/remote MoE counts.

    `--local-layers` (K0) and optional `--rank1-local-layers` (K1) are ALWAYS backbone layer
    indices matching `--start-layer` on the Mac worker and `TF_AFD_LOCAL_LAYERS` /
    `TF_AFD_RANK1_LOCAL_LAYERS` / `AFD_LOCAL_LAYERS` on the CUDA coordinator:
      - Backbone layers `< K0`: local on GPU (or TP=2 across both GPUs)
      - Backbone layers `[K0, K1)`: local full on GPU rank 1 (asymmetric TP=2 when K1 > K0)
      - Backbone MoE layers `>= max(K0, K1)`: remote routed MoE on Apple Silicon Mac worker
    """
    backbone_layers = model_backbone_layers(model)
    moe_indices = model_moe_layer_indices(model)
    k0 = int(local_layers)
    k1 = int(rank1_local_layers) if rank1_local_layers is not None else k0
    if k1 < k0:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--rank1-local-layers ({k1}) must be >= --local-layers ({k0}).",
        )
    remote_start = max(k0, k1)
    tp2_local_moe = sum(1 for idx in moe_indices if idx < k0)
    rank1_local_moe = sum(1 for idx in moe_indices if k0 <= idx < remote_start)
    local_moe = tp2_local_moe + rank1_local_moe
    remote_moe = sum(1 for idx in moe_indices if idx >= remote_start)
    return {
        "backbone_layers": backbone_layers,
        "total_moe_layers": len(moe_indices),
        "local_layers": k0,
        "rank1_local_layers": k1,
        "remote_start_layer": remote_start,
        "tp2_local_moe_layers": tp2_local_moe,
        "rank1_local_moe_layers": rank1_local_moe,
        "local_moe_layers": local_moe,
        "remote_moe_layers": remote_moe,
    }


def backbone_cutoff_for_local_moe_count(model: dict[str, Any], target_local_moe: int) -> int:
    """Return the smallest backbone cutoff K such that at most `target_local_moe` MoE layers have idx < K."""
    moe_indices = model_moe_layer_indices(model)
    backbone_layers = model_backbone_layers(model)
    if target_local_moe <= 0:
        return 0
    if target_local_moe >= len(moe_indices):
        return backbone_layers
    # Putting cutoff right after the (target_local_moe - 1)-th MoE layer (i.e. at the next MoE index)
    return moe_indices[target_local_moe]


def model_supports_layer_mask(model: dict[str, Any]) -> bool:
    """Return True if the model declares non-contiguous `--local-layer-mask` support."""
    return bool(model.get("supports_local_layer_mask", False))


def model_pinned_local_layers(model: dict[str, Any]) -> list[int]:
    """Return sorted backbone indices that default local on GPU (e.g. MXFP8 boundary layers)."""
    n = model_backbone_layers(model)
    arch = model.get("architecture") or {}
    raw = arch.get("fp8_boundary_layers") or []
    return sorted({int(i) for i in raw if 0 <= int(i) < n})


def model_layer_costs(model: dict[str, Any]) -> list[float]:
    """Return per-layer routed expert GiB vector driven strictly by catalog metadata."""
    n = int(model["layers"])
    profile = model.get("bitwidth_profile")
    if isinstance(profile, dict):
        low_set = set(profile.get("low_bit_layers") or [])
        low_gib = float(profile.get("low_bit_gib", model["per_layer_gib"]))
        high_gib = float(profile.get("high_bit_gib", model["per_layer_gib"]))
        dense_prefix = set(profile.get("dense_prefix") or [])
        costs: list[float] = []
        for idx in range(n):
            if idx in dense_prefix:
                costs.append(round(low_gib * 0.65, 3))
            elif idx in low_set:
                costs.append(low_gib)
            else:
                costs.append(high_gib)
        return costs
    arch = model.get("architecture") or {}
    fp8_layers = set(model_pinned_local_layers(model))
    fp8_gib = arch.get("fp8_boundary_layer_gib")
    base_gib = float(model["per_layer_gib"])
    if fp8_layers and fp8_gib is not None:
        fg = float(fp8_gib)
        return [fg if idx in fp8_layers else base_gib for idx in range(n)]
    return [base_gib] * n


def select_local_layers(model: dict[str, Any], k: int) -> list[int]:
    """Select which K layer indices stay on the CUDA coordinator according to placement_policy."""
    n = int(model["layers"])
    k = max(0, min(n, k))
    if k == 0:
        return []
    policy = model.get("placement_policy", "prefix")
    if policy == "3bit_first" and isinstance(model.get("bitwidth_profile"), dict):
        prof = model["bitwidth_profile"]
        ordered: list[int] = []
        seen: set[int] = set()
        for idx in list(prof.get("dense_prefix") or []) + list(prof.get("low_bit_layers") or []):
            if 0 <= idx < n and idx not in seen:
                ordered.append(idx)
                seen.add(idx)
        for idx in range(n):
            if idx not in seen:
                ordered.append(idx)
                seen.add(idx)
        return sorted(ordered[:k])
    if model_supports_layer_mask(model):
        arch = model.get("architecture") or {}
        ordered = []
        seen = set()
        # Priority 1: looped core layers (e.g. Inkling-2-Mini 3-pass L6..17)
        for idx in arch.get("loop_core_layers") or []:
            ii = int(idx)
            if 0 <= ii < n and ii not in seen:
                ordered.append(ii)
                seen.add(ii)
        # Priority 2: MXFP8 boundary layers (kept GPU-local whenever K fits them)
        for ii in model_pinned_local_layers(model):
            if ii not in seen:
                ordered.append(ii)
                seen.add(ii)
        # Priority 3: remaining layers in ascending order
        for ii in range(n):
            if ii not in seen:
                ordered.append(ii)
                seen.add(ii)
        return sorted(ordered[:k])
    return list(range(k))


def model_default_local_layer_mask(model: dict[str, Any]) -> str | None:
    """Return catalog default `--local-layer-mask` string when declared, else None."""
    arch = model.get("architecture") or {}
    raw = arch.get("default_local_layer_mask")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def parse_layer_mask_spec(raw: str, num_layers: int) -> set[int]:
    """Parse a hex bitmask ('0x...') or comma-separated index/range list ('6-17,20-23') into layer indices."""
    s = raw.strip()
    if not s:
        return set()
    if s.lower().startswith("0x"):
        val = int(s, 16)
        if val < 0:
            raise ValueError(f"Negative layer mask: {raw!r}")
        if num_layers > 0 and (val >> num_layers) != 0:
            raise ValueError(f"Layer mask {raw!r} sets bits beyond backbone layers 0..{num_layers - 1}")
        return {i for i in range(num_layers) if (val >> i) & 1}
    out: set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            pieces = tok.split("-")
            if len(pieces) != 2:
                raise ValueError(f"Invalid layer range {tok!r} in {raw!r}")
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 0 or hi < lo or hi >= num_layers:
                raise ValueError(f"Layer range {tok!r} out of bounds [0, {num_layers - 1}]")
            out.update(range(lo, hi + 1))
        else:
            idx = int(tok)
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Layer index {idx} out of bounds [0, {num_layers - 1}]")
            out.add(idx)
    return out


def format_layer_mask_ranges(layers: set[int] | list[int]) -> str:
    """Format a set of layer indices into compact sorted range notation (e.g. '6-17,20-23')."""
    if not layers:
        return ""
    s = sorted(set(int(x) for x in layers))
    ranges: list[str] = []
    start = prev = s[0]
    for x in s[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = x
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def resolve_effective_local_layers(
    model: dict[str, Any],
    local_layers_arg: int | None,
    local_layer_mask_arg: str | None,
    rank1_local_layers: int | None = None,
) -> dict[str, Any]:
    """Resolve effective local/remote layer sets across worker and serve commands."""
    slug = model["slug"]
    mask_raw = local_layer_mask_arg.strip() if isinstance(local_layer_mask_arg, str) else None
    if mask_raw == "":
        mask_raw = None

    supports_mask = model_supports_layer_mask(model)
    if mask_raw is not None and not supports_mask:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--local-layer-mask is not supported for {slug} (use --local-layers K).",
        )

    backbone_layers = model_backbone_layers(model)
    moe_indices = model_moe_layer_indices(model)
    moe_set = set(moe_indices)
    is_sparse_moe = len(moe_set) < backbone_layers
    min_k, max_k = model_local_layer_bounds(model)

    if mask_raw is not None and rank1_local_layers is not None:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            "--local-layer-mask cannot be combined with --rank1-local-layers.",
        )

    if supports_mask and (mask_raw is not None or (local_layers_arg is None and rank1_local_layers is None)):
        if local_layers_arg is None and mask_raw is None:
            default_mask = model_default_local_layer_mask(model)
            if default_mask:
                mask_raw = default_mask
                local_layers = 0
            else:
                local_layers = int(model.get("default_local_layers", 0))
        else:
            local_layers = int(local_layers_arg if local_layers_arg is not None else 0)
        if local_layers < 0 or local_layers > backbone_layers:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"--local-layers {local_layers} out of range [0, {backbone_layers}] for {slug}.",
            )
        masked_set: set[int] = set()
        if mask_raw is not None:
            try:
                masked_set = parse_layer_mask_spec(mask_raw, backbone_layers)
            except ValueError as exc:
                raise HybridAFDError(
                    "ERR_INVALID_ARGS",
                    f"Invalid --local-layer-mask {mask_raw!r}: {exc}",
                ) from exc
            if is_sparse_moe:
                non_moe = sorted(masked_set - moe_set)
                if non_moe:
                    raise HybridAFDError(
                        "ERR_INVALID_ARGS",
                        f"--local-layer-mask contains non-MoE backbone layer(s) {non_moe} for {slug}.",
                    )
        effective_local = set(range(local_layers)) | masked_set
        effective_local_sorted = sorted(effective_local)
        local_moe_sorted = sorted(effective_local & moe_set) if is_sparse_moe else effective_local_sorted
        remote_moe_sorted = sorted(moe_set - effective_local) if is_sparse_moe else sorted(set(range(backbone_layers)) - effective_local)
        if len(effective_local) < min_k or len(effective_local) > max_k:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Effective local layer count {len(effective_local)} out of range [{min_k}, {max_k}] for {slug}.",
            )
        if len(remote_moe_sorted) < 1:
            raise HybridAFDError(
                "ERR_INVALID_ARGS",
                f"Local layer selection must leave at least 1 remote MoE layer on Mac (backbone 0..{backbone_layers - 1}).",
            )
        is_contiguous_prefix = effective_local_sorted == list(range(len(effective_local_sorted)))
        mask_source = local_moe_sorted if is_sparse_moe else effective_local_sorted
        canonical_mask = format_layer_mask_ranges(mask_source) if (not is_contiguous_prefix and mask_source) else None
        start_layer = len(effective_local_sorted) if is_contiguous_prefix else 0
        costs = model_layer_costs(model)
        if is_sparse_moe:
            per_layer = float(model.get("per_layer_gib", 0.0))
            mac_per_layer = float(model.get("mac_per_layer_gib") or per_layer)
            local_moe_gib = round(len(local_moe_sorted) * per_layer, 2)
            remote_moe_gib = round(len(remote_moe_sorted) * mac_per_layer, 2)
        else:
            local_moe_gib = round(sum(costs[i] for i in local_moe_sorted if i < len(costs)), 2)
            remote_moe_gib = round(sum(costs[i] for i in remote_moe_sorted if i < len(costs)), 2)
        return {
            "backbone_layers": backbone_layers,
            "local_layers": start_layer,
            "rank1_local_layers": None,
            "remote_start_layer": start_layer,
            "local_layer_mask": canonical_mask,
            "local_layer_indices": local_moe_sorted,
            "remote_layer_indices": remote_moe_sorted,
            "local_moe_layers": len(local_moe_sorted),
            "remote_moe_layers": len(remote_moe_sorted),
            "local_moe_gib": local_moe_gib,
            "remote_moe_gib": remote_moe_gib,
        }

    local_layers = int(local_layers_arg if local_layers_arg is not None else model.get("default_local_layers", 0))
    stats = model_layer_stats(model, local_layers, rank1_local_layers)
    remote_start_layer = stats["remote_start_layer"]
    if local_layers < min_k or remote_start_layer > max_k:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--local-layers {local_layers} / --rank1-local-layers {stats['rank1_local_layers']} out of engine-supported range [{min_k}, {max_k}] for {slug}.",
        )
    if remote_start_layer >= backbone_layers or stats["remote_moe_layers"] < 1:
        raise HybridAFDError(
            "ERR_INVALID_ARGS",
            f"--local-layers {local_layers} / --rank1-local-layers {stats['rank1_local_layers']} must leave at least 1 remote MoE layer on Mac (backbone 0..{backbone_layers - 1}).",
        )
    per_layer = float(model.get("per_layer_gib", 0.0))
    mac_per_layer = float(model.get("mac_per_layer_gib") or per_layer)
    local_prefix_indices = [i for i in moe_indices if i < remote_start_layer] if is_sparse_moe else list(range(remote_start_layer))
    remote_prefix_indices = [i for i in moe_indices if i >= remote_start_layer] if is_sparse_moe else list(range(remote_start_layer, backbone_layers))
    return {
        "backbone_layers": backbone_layers,
        "local_layers": local_layers,
        "rank1_local_layers": stats["rank1_local_layers"],
        "remote_start_layer": remote_start_layer,
        "local_layer_mask": None,
        "local_layer_indices": local_prefix_indices,
        "remote_layer_indices": remote_prefix_indices,
        "local_moe_layers": stats["local_moe_layers"],
        "remote_moe_layers": stats["remote_moe_layers"],
        "local_moe_gib": round(stats["local_moe_layers"] * per_layer, 2),
        "remote_moe_gib": round(stats["remote_moe_layers"] * mac_per_layer, 2),
    }


def validate_catalog(data: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate the declarative catalog structure and cross-references."""
    if not isinstance(data, dict):
        raise CatalogValidationError("Catalog root must be a JSON object.")

    if data.get("schema") != CATALOG_SCHEMA:
        raise CatalogValidationError(
            f"Unsupported catalog schema: {data.get('schema')!r} (expected {CATALOG_SCHEMA!r})"
        )

    release = data.get("release")
    if not isinstance(release, dict):
        raise CatalogValidationError("Missing or invalid 'release' section.")
    for key in ("version", "source_submodule", "bootstrap_script", "mac_build_script", "cuda_build_script"):
        if not isinstance(release.get(key), str) or not release[key].strip():
            raise CatalogValidationError(f"release.{key} must be a non-empty string.")

    metal_workers = data.get("metal_workers")
    if not isinstance(metal_workers, dict):
        raise CatalogValidationError("Missing or invalid 'metal_workers' section.")
    for req_worker in REQUIRED_METAL_WORKERS:
        if req_worker not in metal_workers:
            raise CatalogValidationError(f"Required Metal worker missing from catalog: {req_worker}")
    for wkey, wval in metal_workers.items():
        if not isinstance(wval, dict):
            raise CatalogValidationError(f"metal_workers.{wkey} must be an object.")
        for f in ("name", "os", "arch", "install_relpath"):
            if not isinstance(wval.get(f), str) or not wval[f].strip():
                raise CatalogValidationError(f"metal_workers.{wkey}.{f} must be a non-empty string.")
        if wval["os"] != "darwin" or wval["arch"] != "arm64":
            raise CatalogValidationError(f"metal_workers.{wkey} must target darwin/arm64.")

    cuda_targets = data.get("cuda_targets")
    if not isinstance(cuda_targets, dict):
        raise CatalogValidationError("Missing or invalid 'cuda_targets' section.")
    for req_arch in REQUIRED_CUDA_TARGETS:
        if req_arch not in cuda_targets:
            raise CatalogValidationError(f"Required CUDA target missing from catalog: {req_arch}")
    for akey, aval in cuda_targets.items():
        if not isinstance(aval, dict):
            raise CatalogValidationError(f"cuda_targets.{akey} must be an object.")
        for f in ("arch", "memory_type"):
            if not isinstance(aval.get(f), str) or not aval[f].strip():
                raise CatalogValidationError(f"cuda_targets.{akey}.{f} must be a non-empty string.")
        if not isinstance(aval.get("devices"), list) or not aval["devices"]:
            raise CatalogValidationError(f"cuda_targets.{akey}.devices must be a non-empty list.")

    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise CatalogValidationError("'models' must be a non-empty list.")

    seen_slugs: set[str] = set()
    for idx, model in enumerate(models):
        if not isinstance(model, dict):
            raise CatalogValidationError(f"models[{idx}] must be an object.")
        for field, expected_types in REQUIRED_MODEL_FIELDS.items():
            if field not in model:
                raise CatalogValidationError(f"models[{idx}] missing required field '{field}'.")
            val = model[field]
            if isinstance(val, bool) or not isinstance(val, expected_types):
                raise CatalogValidationError(
                    f"models[{idx}].{field} has invalid type {type(val).__name__}."
                )

        slug = model["slug"]
        if slug in seen_slugs:
            raise CatalogValidationError(f"Duplicate model slug in catalog: {slug}")
        seen_slugs.add(slug)

        is_lab = bool(model.get("lab_only", False))
        if not is_lab and model["metal_worker"] not in metal_workers:
            raise CatalogValidationError(
                f"Model {slug}: unknown metal_worker {model['metal_worker']!r}."
            )
        if not model["cuda_targets"] or any(t not in cuda_targets for t in model["cuda_targets"]):
            raise CatalogValidationError(
                f"Model {slug}: invalid cuda_targets {model['cuda_targets']!r}."
            )
        if not is_lab and model["placement_policy"] not in ALLOWED_POLICIES:
            raise CatalogValidationError(
                f"Model {slug}: placement_policy must be one of {ALLOWED_POLICIES}."
            )
        if not is_lab and model["shard_layout"] not in ALLOWED_SHARD_LAYOUTS:
            raise CatalogValidationError(
                f"Model {slug}: shard_layout must be one of {ALLOWED_SHARD_LAYOUTS}."
            )
        if not is_lab:
            golden_shas = model.get("golden_shas")
            if isinstance(golden_shas, dict):
                for gname, gval in golden_shas.items():
                    if isinstance(gval, str) and gval.strip().lower().startswith("pending"):
                        raise CatalogValidationError(
                            f"Model {slug}: public model cannot have placeholder golden_shas[{gname!r}] = {gval!r}."
                        )
        if model["layers"] <= 0:
            raise CatalogValidationError(f"Model {slug}: layers must be positive.")
        for num_field in ("total_gib", "per_layer_gib", "base_coord_gib", "min_rtx_gib", "min_mac_gib"):
            if model[num_field] <= 0:
                raise CatalogValidationError(f"Model {slug}: {num_field} must be > 0.")

        min_host_ram = model.get("min_host_ram_gib")
        if min_host_ram is not None:
            if isinstance(min_host_ram, bool) or not isinstance(min_host_ram, (int, float)) or min_host_ram <= 0:
                raise CatalogValidationError(f"Model {slug}: min_host_ram_gib must be a positive number.")
            host_ram_cap = 512.0 if float(model.get("engram_gib") or 0.0) > 0.0 else 64.0
            if float(min_host_ram) > host_ram_cap:
                raise CatalogValidationError(
                    f"Model {slug}: min_host_ram_gib ({min_host_ram} GiB) exceeds the {host_ram_cap:.0f} GiB host RAM cap."
                )

        mac_512 = model.get("mac_512gb")
        if mac_512 is not None:
            if not isinstance(mac_512, dict):
                raise CatalogValidationError(f"Model {slug}: mac_512gb must be an object.")
            for req_f in ("mac_wired_cap_gib", "max_context_tokens", "max_slots"):
                v = mac_512.get(req_f)
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                    raise CatalogValidationError(f"Model {slug}: mac_512gb.{req_f} must be a positive number.")

        drafter = model.get("drafter")
        if drafter is not None:
            if not isinstance(drafter, dict):
                raise CatalogValidationError(f"Model {slug}: drafter must be an object or null.")
            for df in ("name", "repo"):
                if not isinstance(drafter.get(df), str) or not drafter[df].strip():
                    raise CatalogValidationError(f"Model {slug}: drafter.{df} must be a non-empty string.")
            if not isinstance(drafter.get("block"), int) or drafter["block"] <= 0:
                raise CatalogValidationError(f"Model {slug}: drafter.block must be a positive int.")
            if isinstance(drafter.get("gib"), bool) or not isinstance(drafter.get("gib"), (int, float)):
                raise CatalogValidationError(f"Model {slug}: drafter.gib must be a number.")

        standalone_sup = model.get("standalone_supported")
        if standalone_sup is not None and not isinstance(standalone_sup, bool):
            raise CatalogValidationError(f"Model {slug}: standalone_supported must be a boolean.")
        for sfield in ("standalone_gpu_min_gib", "standalone_mac_min_gib", "vision_vram_gib"):
            sval = model.get(sfield)
            if sval is not None:
                if isinstance(sval, bool) or not isinstance(sval, (int, float)) or float(sval) <= 0:
                    raise CatalogValidationError(f"Model {slug}: {sfield} must be a positive number.")
        has_vis = model.get("has_vision")
        if has_vis is not None and not isinstance(has_vis, bool):
            raise CatalogValidationError(f"Model {slug}: has_vision must be a boolean.")
        up_rev = model.get("upstream_revision")
        if up_rev is not None:
            if not isinstance(up_rev, str) or len(up_rev.strip()) != 40 or not all(ch in "0123456789abcdefABCDEF" for ch in up_rev.strip()):
                raise CatalogValidationError(f"Model {slug}: upstream_revision must be a 40-hex commit SHA.")

        opt_drafters = model.get("optional_drafters")
        if opt_drafters is not None:
            if not isinstance(opt_drafters, list):
                raise CatalogValidationError(f"Model {slug}: optional_drafters must be a list.")
            seen_dids: set[str] = set()
            for didx, od in enumerate(opt_drafters):
                if not isinstance(od, dict):
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}] must be an object.")
                for req_s in ("id", "name", "hf_repo", "hf_revision"):
                    if not isinstance(od.get(req_s), str) or not od[req_s].strip():
                        raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].{req_s} must be a non-empty string.")
                if od["id"] in seen_dids:
                    raise CatalogValidationError(f"Model {slug}: duplicate optional_drafters id {od['id']!r}.")
                seen_dids.add(od["id"])
                rev = od["hf_revision"].strip()
                if len(rev) != 40 or any(ch not in "0123456789abcdefABCDEF" for ch in rev):
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].hf_revision must be a 40-hex commit SHA.")
                sha_pin = od.get("safetensors_sha256")
                if sha_pin is not None:
                    if not isinstance(sha_pin, str) or len(sha_pin) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in sha_pin):
                        raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].safetensors_sha256 must be a 64-hex SHA-256 digest.")
                pats = od.get("allow_patterns")
                if not isinstance(pats, list) or not pats or not all(isinstance(p, str) and p.strip() for p in pats):
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].allow_patterns must be a non-empty list of strings.")
                for nf in ("vram_gib", "base_vram_gib", "per_slot_vram_gib"):
                    if nf in od and (isinstance(od[nf], bool) or not isinstance(od[nf], (int, float)) or float(od[nf]) < 0):
                        raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].{nf} must be a non-negative number.")
                if "vram_gib" not in od or float(od["vram_gib"]) <= 0:
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].vram_gib must be a positive number.")
                dd = od.get("default_depth")
                if isinstance(dd, bool) or not isinstance(dd, int) or dd <= 0:
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].default_depth must be a positive int.")
                if "third_party" in od and not isinstance(od["third_party"], bool):
                    raise CatalogValidationError(f"Model {slug}: optional_drafters[{didx}].third_party must be a boolean.")

        if not is_lab and not model["golden_shas"]:
            raise CatalogValidationError(f"Model {slug}: golden_shas must contain at least one verified digest.")
        for pname, digest in model["golden_shas"].items():
            if not isinstance(pname, str) or not isinstance(digest, str) or len(digest) < 8:
                raise CatalogValidationError(f"Model {slug}: invalid golden_shas entry {pname!r}: {digest!r}.")

        receipts = model["measured_receipts"]
        if not all(isinstance(r, str) and r for r in receipts):
            raise CatalogValidationError(f"Model {slug}: measured_receipts must be a list of non-empty strings.")
        if not is_lab and not receipts:
            raise CatalogValidationError(f"Model {slug}: public launch model must have at least one measured_receipts entry.")

        anchor_receipts = model.get("anchor_receipts")
        if anchor_receipts is not None:
            if not isinstance(anchor_receipts, list) or not all(isinstance(r, str) and r for r in anchor_receipts):
                raise CatalogValidationError(f"Model {slug}: anchor_receipts must be a list of non-empty strings.")

        hw_tiers = model.get("hardware_tiers")
        if hw_tiers is not None:
            if not isinstance(hw_tiers, list) or not hw_tiers or any(t not in ALLOWED_HARDWARE_TIERS for t in hw_tiers):
                raise CatalogValidationError(
                    f"Model {slug}: hardware_tiers must be a non-empty subset of {ALLOWED_HARDWARE_TIERS}."
                )

    anchor_registry = data.get("anchor_receipts")
    if anchor_registry is None:
        raise CatalogValidationError("Missing required top-level 'anchor_receipts' registry.")
    seen_anchors: set[str] = set()
    if isinstance(anchor_registry, dict):
        if not anchor_registry:
            raise CatalogValidationError("'anchor_receipts' registry must be non-empty.")
        for fam, paths in anchor_registry.items():
            if not isinstance(fam, str) or not fam.strip():
                raise CatalogValidationError("anchor_receipts family keys must be non-empty strings.")
            if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.strip() for p in paths):
                raise CatalogValidationError(
                    f"anchor_receipts.{fam} must be a non-empty list of repo-relative paths."
                )
            for p in paths:
                norm_p = p.strip().lstrip("./")
                if norm_p in seen_anchors:
                    raise CatalogValidationError(f"Duplicate anchor_receipts entry: {norm_p!r}.")
                seen_anchors.add(norm_p)
    elif isinstance(anchor_registry, list):
        if not anchor_registry or not all(isinstance(p, str) and p.strip() for p in anchor_registry):
            raise CatalogValidationError("'anchor_receipts' must be a non-empty list of repo-relative paths.")
        for p in anchor_registry:
            seen_anchors.add(p.strip().lstrip("./"))
    else:
        raise CatalogValidationError("'anchor_receipts' must be a JSON object or list.")

    lab_anchor_registry = data.get("lab_anchor_receipts")
    if lab_anchor_registry is not None:
        if not isinstance(lab_anchor_registry, dict):
            raise CatalogValidationError("'lab_anchor_receipts' must be a JSON object when present.")
        for fam, paths in lab_anchor_registry.items():
            if not isinstance(fam, str) or not fam.strip():
                raise CatalogValidationError("lab_anchor_receipts family keys must be non-empty strings.")
            if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.strip() for p in paths):
                raise CatalogValidationError(
                    f"lab_anchor_receipts.{fam} must be a non-empty list of repo-relative paths."
                )
            for p in paths:
                norm_p = p.strip().lstrip("./")
                if norm_p in seen_anchors:
                    raise CatalogValidationError(f"Duplicate anchor entry across anchor_receipts/lab_anchor_receipts: {norm_p!r}.")
                seen_anchors.add(norm_p)

    kernel_deps = data.get("kernel_deps")
    if kernel_deps is not None:
        if not isinstance(kernel_deps, dict):
            raise CatalogValidationError("'kernel_deps' must be a JSON object when present.")
        needed_quants = set(REQUIRED_KERNEL_DEP_QUANTS)
        for m in models:
            if not bool(m.get("lab_only", False)):
                qf = str(m.get("quant_family") or "").strip().lower()
                if qf:
                    needed_quants.add(qf)
        for qkey in sorted(needed_quants):
            qpaths = kernel_deps.get(qkey)
            if not isinstance(qpaths, list) or not qpaths or not all(isinstance(p, str) and p for p in qpaths):
                raise CatalogValidationError(f"kernel_deps.{qkey} must be a non-empty list of repo-relative paths.")
        if "shared_wire" in kernel_deps:
            sw = kernel_deps["shared_wire"]
            if not isinstance(sw, list) or not all(isinstance(p, str) and p for p in sw):
                raise CatalogValidationError("kernel_deps.shared_wire must be a list of repo-relative paths.")

        standalone_deps = data.get("standalone_deps")
        if standalone_deps is not None:
            if not isinstance(standalone_deps, dict):
                raise CatalogValidationError("'standalone_deps' must be a JSON object when present.")
            bad_sd_keys = sorted(set(standalone_deps.keys()) - {"common", "cuda", "mac"})
            if bad_sd_keys:
                raise CatalogValidationError(
                    f"standalone_deps contains unsupported key(s): {bad_sd_keys} (expected 'common', 'cuda', 'mac')."
                )
            for sk, sv in standalone_deps.items():
                if not isinstance(sv, list) or not all(isinstance(p, str) and p.strip() for p in sv):
                    raise CatalogValidationError(f"standalone_deps.{sk} must be a list of repo-relative paths.")

        model_deps = data.get("model_deps")
        if model_deps is not None:
            if not isinstance(model_deps, dict):
                raise CatalogValidationError("'model_deps' must be a JSON object when present.")
            allowed_md_keys = {"shared", "cuda", "metal", "hybrid_only", "by_quant", "extra_hybrid_quants", "uses_cuda_server"}
            for fam, spec in model_deps.items():
                if not isinstance(fam, str) or not fam.strip():
                    raise CatalogValidationError("model_deps keys must be non-empty strings.")
                if not isinstance(spec, dict):
                    raise CatalogValidationError(f"model_deps.{fam} must be a JSON object.")
                bad_mk = sorted(set(spec.keys()) - allowed_md_keys)
                if bad_mk:
                    raise CatalogValidationError(f"model_deps.{fam} has unsupported key(s): {bad_mk}.")
                for lk in ("shared", "cuda", "metal", "hybrid_only"):
                    if lk in spec:
                        lv = spec[lk]
                        if not isinstance(lv, list) or not all(isinstance(p, str) and p.strip() for p in lv):
                            raise CatalogValidationError(f"model_deps.{fam}.{lk} must be a list of repo-relative paths.")
                if "by_quant" in spec:
                    bq = spec["by_quant"]
                    if not isinstance(bq, dict):
                        raise CatalogValidationError(f"model_deps.{fam}.by_quant must be a JSON object.")
                    for bqk, bqv in bq.items():
                        if not isinstance(bqv, list) or not all(isinstance(p, str) and p.strip() for p in bqv):
                            raise CatalogValidationError(f"model_deps.{fam}.by_quant.{bqk} must be a list of repo-relative paths.")
                if "extra_hybrid_quants" in spec:
                    ehq = spec["extra_hybrid_quants"]
                    if not isinstance(ehq, list) or not all(isinstance(q, str) and q.strip() for q in ehq):
                        raise CatalogValidationError(f"model_deps.{fam}.extra_hybrid_quants must be a list of quant slugs.")
                if "uses_cuda_server" in spec and not isinstance(spec["uses_cuda_server"], bool):
                    raise CatalogValidationError(f"model_deps.{fam}.uses_cuda_server must be a boolean.")
            for m in models:
                mf = m.get("model_family")
                if not isinstance(mf, str) or not mf.strip():
                    raise CatalogValidationError(
                        f"model {m.get('slug')!r} missing required 'model_family' when catalog declares 'model_deps'."
                    )
                if mf.strip() not in model_deps:
                    raise CatalogValidationError(
                        f"model {m.get('slug')!r} references unknown model_family={mf!r} not in model_deps."
                    )

        kernel_dep_roles = data.get("kernel_dep_roles")
        if kernel_dep_roles is None:
            raise CatalogValidationError(
                "'kernel_dep_roles' is required whenever 'kernel_deps' is declared (fail-closed role classification)."
            )
        if not isinstance(kernel_dep_roles, dict):
            raise CatalogValidationError("'kernel_dep_roles' must be a JSON object.")
        valid_roles = ("numerics", "performance", "observability")
        unknown_roles = sorted(set(kernel_dep_roles.keys()) - set(valid_roles))
        if unknown_roles:
            raise CatalogValidationError(
                f"kernel_dep_roles contains unsupported role key(s): {unknown_roles} "
                f"(expected only 'numerics', 'performance', and optional 'observability')."
            )
        role_sets: dict[str, set[str]] = {}
        for rname in valid_roles:
            if rname == "observability" and rname not in kernel_dep_roles:
                role_sets[rname] = set()
                continue
            rlist = kernel_dep_roles.get(rname)
            if not isinstance(rlist, list) or not all(isinstance(p, str) and p.strip() for p in rlist):
                raise CatalogValidationError(f"kernel_dep_roles.{rname} must be a list of repo-relative paths.")
            cleaned_r: set[str] = set()
            dups_r: list[str] = []
            for p in rlist:
                norm_p = p.strip().lstrip("./")
                if norm_p in cleaned_r:
                    dups_r.append(norm_p)
                cleaned_r.add(norm_p)
            if dups_r:
                raise CatalogValidationError(
                    f"kernel_dep_roles.{rname} contains duplicate entry(s): {sorted(set(dups_r))}"
                )
            role_sets[rname] = cleaned_r
        for i_r, r1 in enumerate(valid_roles):
            for r2 in valid_roles[i_r + 1:]:
                overlap = sorted(role_sets[r1] & role_sets[r2])
                if overlap:
                    raise CatalogValidationError(
                        f"kernel_dep_roles files cannot belong to both {r1} and {r2}: {overlap}"
                    )
        all_kd_files = {
            p.strip().lstrip("./")
            for vals in kernel_deps.values()
            if isinstance(vals, list)
            for p in vals
            if isinstance(p, str) and p.strip()
        }
        if isinstance(standalone_deps, dict):
            for vals in standalone_deps.values():
                if isinstance(vals, list):
                    all_kd_files.update(p.strip().lstrip("./") for p in vals if isinstance(p, str) and p.strip())
        if isinstance(model_deps, dict):
            for spec in model_deps.values():
                if not isinstance(spec, dict):
                    continue
                for lk in ("shared", "cuda", "metal", "hybrid_only"):
                    vals = spec.get(lk)
                    if isinstance(vals, list):
                        all_kd_files.update(p.strip().lstrip("./") for p in vals if isinstance(p, str) and p.strip())
                bq = spec.get("by_quant")
                if isinstance(bq, dict):
                    for vals in bq.values():
                        if isinstance(vals, list):
                            all_kd_files.update(p.strip().lstrip("./") for p in vals if isinstance(p, str) and p.strip())
        classified_files = role_sets["numerics"] | role_sets["performance"] | role_sets["observability"]
        unclassified = sorted(all_kd_files - classified_files)
        if unclassified:
            raise CatalogValidationError(
                f"Unclassified kernel_deps file(s) missing from kernel_dep_roles: {unclassified}"
            )
        orphans = sorted(classified_files - all_kd_files)
        if orphans:
            raise CatalogValidationError(
                f"Orphan kernel_dep_roles file(s) not present in kernel_deps/standalone_deps/model_deps: {orphans}"
            )

    return data


class Catalog:
    """In-memory accessor over the validated declarative catalog."""

    def __init__(self, data: dict[str, Any], path: Path | None = None) -> None:
        self.data = validate_catalog(data)
        self.path = path or DEFAULT_CATALOG_PATH
        self._models_by_slug: dict[str, dict[str, Any]] = {
            m["slug"]: m for m in self.data["models"]
        }

    @classmethod
    def load(cls, path: str | Path | None = None) -> Catalog:
        p = Path(path) if path else DEFAULT_CATALOG_PATH
        if not p.exists():
            raise CatalogValidationError(f"Catalog file not found: {p}")
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CatalogValidationError(f"Failed to read catalog {p}: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CatalogValidationError(f"Invalid JSON in catalog {p}: {exc}") from exc
        return cls(raw, path=p)

    @property
    def release(self) -> dict[str, Any]:
        return self.data["release"]

    @property
    def metal_workers(self) -> dict[str, dict[str, Any]]:
        return self.data["metal_workers"]

    @property
    def cuda_targets(self) -> dict[str, dict[str, Any]]:
        return self.data["cuda_targets"]

    @property
    def models(self) -> list[dict[str, Any]]:
        return list(self.data["models"])

    def public_models(self, include_lab: bool = False) -> list[dict[str, Any]]:
        if include_lab:
            return list(self.data["models"])
        return [m for m in self.data["models"] if not m.get("lab_only", False)]

    @property
    def hardware_tiers(self) -> dict[str, dict[str, Any]]:
        return dict(self.data.get("hardware_tiers") or {})

    @property
    def kernel_deps(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in (self.data.get("kernel_deps") or {}).items()}

    @property
    def kernel_dep_roles(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in (self.data.get("kernel_dep_roles") or {}).items()}

    def slugs(self, include_lab: bool = False) -> list[str]:
        return [m["slug"] for m in self.public_models(include_lab=include_lab)]

    def get_model(self, slug_or_repo: str) -> dict[str, Any]:
        key = slug_or_repo.strip()
        if key in self._models_by_slug:
            return self._models_by_slug[key]
        low = key.lower()
        for m in self.data["models"]:
            if m["slug"].lower() == low or m["upstream_repo"].lower() == low:
                return m
        raise HybridAFDError(
            "ERR_UNSUPPORTED_MODEL",
            f"Model '{slug_or_repo}' is not present in models/catalog.json.",
            fix=f"Use one of the supported catalog slugs: {', '.join(self.slugs())}.",
            details={"requested": slug_or_repo, "supported_slugs": self.slugs()},
        )

    def get_metal_worker(self, name: str) -> dict[str, Any]:
        if name not in self.metal_workers:
            raise CatalogValidationError(f"Unknown Metal worker: {name}")
        return self.metal_workers[name]

    def get_cuda_target(self, arch: str) -> dict[str, Any]:
        if arch not in self.cuda_targets:
            raise HybridAFDError(
                "ERR_UNSUPPORTED_MODEL",
                f"CUDA architecture '{arch}' has no supported coordinator target in catalog.",
                fix=f"Supported CUDA targets: {', '.join(sorted(self.cuda_targets))}.",
                details={"arch": arch, "supported_cuda_targets": sorted(self.cuda_targets)},
            )
        return self.cuda_targets[arch]
