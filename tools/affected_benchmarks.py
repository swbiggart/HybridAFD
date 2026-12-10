#!/usr/bin/env python3
"""Per-kernel & per-chip fingerprinting and affected-benchmark scoping for HybridAFD.

Pure Python 3.9+ stdlib CLI backed by declarative `kernel_deps` in `models/catalog.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = REPO_ROOT / "models" / "catalog.json"

QUANT_ALIASES: dict[str, str] = {
    "affine4": "affine4",
    "affine4_g64": "affine4",
    "mlx-q4": "affine4",
    "affine8": "affine8",
    "affine8_g64": "affine8",
    "mlx-q8": "affine8",
    "mxfp4": "mxfp4",
    "mxfp4_g32": "mxfp4",
    "nvfp4": "nvfp4",
    "nvfp4_g16": "nvfp4",
    "mxfp8": "mxfp8",
    "mxfp8_g32": "mxfp8",
    "fp8": "fp8",
    "fp8-b128": "fp8",
    "fp8b128": "fp8",
    "bf16": "bf16",
}

_APPLE_CHIP_RE = re.compile(r"\bm([1-9])[\s_-]*(ultra|max|pro)\b", re.IGNORECASE)
_APPLE_BASE_RE = re.compile(r"\bapple[\s_-]+m([1-9])\b", re.IGNORECASE)
_SM_ARCH_RE = re.compile(r"\b(sm_\d+[a-z]?)\b", re.IGNORECASE)
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_HEX_RE = re.compile(r"^[0-9a-f]+$")

KERNEL_DEP_ROLES: tuple[str, ...] = ("numerics", "performance")

_TUNING_PERF_ONLY_ROOT_KEYS: frozenset[str] = frozenset({
    "generated_at_utc",
    "source",
    "memcpy_floor_gbps",
    "memcpy_floor_cv_pct",
    "memcpy_floor_cb_ms",
    "provenance",
})
_TUNING_PERF_ONLY_SHAPE_KEYS: frozenset[str] = frozenset({
    "memcpy_floor_gbps",
    "gpu_footprint_mib",
    "memcpy_floor_cv_pct",
    "memcpy_floor_cb_ms",
})
_TUNING_PERF_ONLY_ENTRY_KEYS: frozenset[str] = frozenset({
    "baseline_us",
    "tuned_us",
    "baseline_gbps",
    "tuned_gbps",
    "baseline_pct_memcpy",
    "tuned_pct_memcpy",
    "speedup_vs_baseline",
    "stats",
    "candidates",
})
_TUNING_PERF_ONLY_CFG_KEYS: frozenset[str] = frozenset({
    "sg_per_tg",
    "rps",
    "k_unroll",
    "stage_x",
})

SPEC_NUMERICS_FIELDS: tuple[str, ...] = (
    "codec",
    "operand_path",
    "reduction_tree",
    "scale_rounding",
    "epilogue",
)
SPEC_PERFORMANCE_FIELDS: tuple[str, ...] = (
    "tile_geometry",
    "staging",
    "loader_form",
    "rows_per_group",
    "dispatch_grid",
)
SPEC_METADATA_FIELDS: frozenset[str] = frozenset({
    "schema",
    "id",
    "spec_id",
    "op",
    "name",
    "description",
    "notes",
    "emitter_numerics_version",
    "numerics",
    "performance",
})


def normalize_quant(name: str) -> str:
    key = name.strip().lower()
    if key in QUANT_ALIASES:
        return QUANT_ALIASES[key]
    for prefix, canonical in (
        ("nvfp4", "nvfp4"),
        ("mxfp8", "mxfp8"),
        ("mxfp4", "mxfp4"),
        ("affine8", "affine8"),
        ("mlx-q8", "affine8"),
        ("affine4", "affine4"),
        ("mlx-q4", "affine4"),
        ("fp8", "fp8"),
        ("bf16", "bf16"),
    ):
        if key.startswith(prefix):
            return canonical
    raise ValueError(f"Unsupported quant family: {name!r}")


def _norm_relpath(path: str | Path, repo_root: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix().lstrip("./")


def load_catalog_data(catalog_path: Path | None = None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    p = catalog_path if catalog_path is not None else (repo_root / "models" / "catalog.json")
    return json.loads(p.read_text(encoding="utf-8"))


def get_kernel_deps(catalog_data: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    kd = catalog_data.get("kernel_deps") or {}
    if not isinstance(kd, dict):
        raise ValueError("models/catalog.json missing valid 'kernel_deps' object")
    shared_wire = sorted({str(x) for x in (kd.get("shared_wire") or [])})
    per_quant = {str(k): sorted({str(x) for x in (v or [])}) for k, v in kd.items() if k != "shared_wire"}
    return shared_wire, per_quant


def get_kernel_dep_roles(catalog_data: dict[str, Any]) -> dict[str, str]:
    """Return strict fail-closed `rel_path -> 'numerics' | 'performance'` classification for all `kernel_deps`.

    Raises ValueError if `kernel_dep_roles` is missing/invalid, has unknown role keys, duplicate
    entries within a role, overlaps between roles, orphan entries not in `kernel_deps`, or leaves
    ANY file in `kernel_deps` unclassified.
    """
    shared_wire, per_quant = get_kernel_deps(catalog_data)
    all_deps: set[str] = set(shared_wire)
    for deps in per_quant.values():
        all_deps.update(deps)

    roles = catalog_data.get("kernel_dep_roles")
    if not isinstance(roles, dict):
        raise ValueError("models/catalog.json missing valid 'kernel_dep_roles' object (fail-closed)")

    unknown_roles = sorted(set(roles.keys()) - set(KERNEL_DEP_ROLES))
    if unknown_roles:
        raise ValueError(
            f"models/catalog.json kernel_dep_roles has unsupported role key(s): {unknown_roles} "
            f"(expected only {list(KERNEL_DEP_ROLES)})"
        )

    role_sets: dict[str, set[str]] = {}
    for role in KERNEL_DEP_ROLES:
        raw_list = roles.get(role)
        if not isinstance(raw_list, list):
            raise ValueError(f"models/catalog.json kernel_dep_roles.{role} must be a list")
        cleaned: set[str] = set()
        dups: list[str] = []
        for item in raw_list:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"models/catalog.json kernel_dep_roles.{role} contains invalid entry {item!r}")
            norm = item.strip().lstrip("./")
            if norm in cleaned:
                dups.append(norm)
            cleaned.add(norm)
        if dups:
            raise ValueError(
                f"models/catalog.json kernel_dep_roles.{role} contains duplicate entry(s): {sorted(set(dups))}"
            )
        role_sets[role] = cleaned

    overlap = sorted(role_sets["numerics"] & role_sets["performance"])
    if overlap:
        raise ValueError(f"kernel_dep_roles overlap between numerics and performance: {overlap}")

    classified = role_sets["numerics"] | role_sets["performance"]
    unclassified = sorted(all_deps - classified)
    if unclassified:
        raise ValueError(f"Unclassified kernel_deps file(s) missing from kernel_dep_roles: {unclassified}")

    orphans = sorted(classified - all_deps)
    if orphans:
        raise ValueError(f"Orphan kernel_dep_roles file(s) not registered in kernel_deps: {orphans}")

    role_map: dict[str, str] = {}
    for p in sorted(role_sets["numerics"]):
        role_map[p] = "numerics"
    for p in sorted(role_sets["performance"]):
        role_map[p] = "performance"
    return role_map


def validate_kernel_dep_roles(catalog_data: dict[str, Any]) -> list[str]:
    """Validate bidirectional consistency between `kernel_deps` and `kernel_dep_roles`."""
    try:
        get_kernel_dep_roles(catalog_data)
    except ValueError as exc:
        return [str(exc)]
    return []


def _validate_dict_str_keys(d: dict[Any, Any], path: str) -> None:
    for k in d.keys():
        if not isinstance(k, str):
            raise ValueError(f"{path} contains non-string dict key {k!r} (type {type(k).__name__})")
        if not k.strip():
            raise ValueError(f"{path} contains empty dict key")


def _validate_spec_value(val: Any, path: str, *, forbid_bool: bool = False) -> Any:
    """Strictly validate a spec field value, rejecting None, NaN/Inf, empty containers/strings,
    bool where disallowed, non-str dict keys, and non-JSON-serializable values."""
    if val is None:
        raise ValueError(f"{path} must not be None")
    if isinstance(val, bool):
        if forbid_bool:
            raise ValueError(f"{path} must not be bool (got {val!r})")
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{path} must be a finite number (got {val!r})")
        return val
    if isinstance(val, str):
        if not val.strip():
            raise ValueError(f"{path} must be a non-empty string")
        return val
    if isinstance(val, dict):
        if len(val) == 0:
            raise ValueError(f"{path} must not be an empty dict")
        _validate_dict_str_keys(val, path)
        return {k: _validate_spec_value(v, f"{path}.{k}", forbid_bool=False) for k, v in val.items()}
    if isinstance(val, list):
        if len(val) == 0:
            raise ValueError(f"{path} must not be an empty list")
        return [_validate_spec_value(v, f"{path}[{i}]", forbid_bool=False) for i, v in enumerate(val)]
    raise ValueError(f"{path} contains non-JSON-serializable value of type {type(val).__name__}")


def _canonical_json_bytes(obj: Any, *, label: str) -> bytes:
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not strictly JSON-serializable: {exc}") from exc


def _extract_spec_group(
    spec: dict[str, Any],
    *,
    group_key: str,
    allowed_fields: tuple[str, ...],
    require_all: bool,
) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ValueError(f"Kernel spec must be a dict (got {type(spec).__name__})")
    _validate_dict_str_keys(spec, "Kernel spec")
    known_top = set(SPEC_NUMERICS_FIELDS) | set(SPEC_PERFORMANCE_FIELDS) | SPEC_METADATA_FIELDS
    unknown_top = sorted(set(spec.keys()) - known_top)
    if unknown_top:
        raise ValueError(
            f"Kernel spec contains unclassified field(s) {unknown_top}; every spec field must be explicitly "
            f"assigned to numerics ({list(SPEC_NUMERICS_FIELDS)}) or performance ({list(SPEC_PERFORMANCE_FIELDS)})"
        )
    nested = spec.get(group_key)
    if group_key in spec and nested is None:
        raise ValueError(f"Kernel spec '{group_key}' must not be None")
    if nested is not None and not isinstance(nested, dict):
        raise ValueError(f"Kernel spec '{group_key}' must be a dict (got {type(nested).__name__})")
    if isinstance(nested, dict):
        _validate_dict_str_keys(nested, f"Kernel spec '{group_key}'")
        unknown_nested = sorted(set(nested.keys()) - set(allowed_fields))
        if unknown_nested:
            raise ValueError(f"Kernel spec '{group_key}' contains unsupported field(s): {unknown_nested}")

    out: dict[str, Any] = {}
    for field in allowed_fields:
        in_top = field in spec
        in_nested = isinstance(nested, dict) and field in nested
        if in_top and spec[field] is None:
            raise ValueError(f"Kernel spec {group_key} field '{field}' must not be None")
        if in_nested and nested[field] is None:
            raise ValueError(f"Kernel spec '{group_key}.{field}' must not be None")
        if in_top and in_nested and spec[field] != nested[field]:
            raise ValueError(f"Kernel spec conflicting values for '{field}' at top-level vs '{group_key}.{field}'")
        if in_nested:
            val = nested[field]
        elif in_top:
            val = spec[field]
        else:
            if require_all:
                raise ValueError(f"Kernel spec missing required {group_key} field '{field}'")
            continue
        out[field] = _validate_spec_value(val, f"Kernel spec {group_key}.{field}", forbid_bool=True)
    return out


def compute_spec_numerics_fingerprint(spec: dict[str, Any], emitter_numerics_version: str) -> str:
    """Compute canonical SHA-256 numerics fingerprint for a generated-kernel spec (§4A + §6.3).

    Hashes ONLY canonicalized numerics fields (`codec`, `operand_path`, `reduction_tree`,
    `scale_rounding`, `epilogue`), required `op`, optional `schema`, and `emitter_numerics_version`.
    Changes to performance fields (`tile_geometry`, `staging`, `loader_form`, `rows_per_group`,
    `dispatch_grid`) produce the exact same digest; any change to a numerics field, `op`, `schema`,
    or `emitter_numerics_version` changes it.
    """
    if isinstance(emitter_numerics_version, bool) or not isinstance(emitter_numerics_version, str) or not emitter_numerics_version.strip():
        raise ValueError("emitter_numerics_version must be a non-empty string")
    emitter_ver = emitter_numerics_version.strip()

    numerics = _extract_spec_group(
        spec,
        group_key="numerics",
        allowed_fields=SPEC_NUMERICS_FIELDS,
        require_all=True,
    )
    # Also validate any nested performance group so unknown/invalid fields never slip past fail-closed checks
    _extract_spec_group(
        spec,
        group_key="performance",
        allowed_fields=SPEC_PERFORMANCE_FIELDS,
        require_all=False,
    )

    # Require non-empty string `op` in the numerics contract
    raw_op = spec.get("op")
    if isinstance(raw_op, bool) or not isinstance(raw_op, str) or not raw_op.strip():
        raise ValueError("Kernel spec missing required non-empty string 'op'")
    op_val = raw_op.strip()

    # Optional `schema`: if present, must be a non-empty string and included in the hash
    schema_val: str | None = None
    if "schema" in spec:
        raw_schema = spec["schema"]
        if isinstance(raw_schema, bool) or not isinstance(raw_schema, str) or not raw_schema.strip():
            raise ValueError("Kernel spec 'schema' must be a non-empty string when present")
        schema_val = raw_schema.strip()

    # Reject conflicting `emitter_numerics_version` inside `spec` vs explicit argument
    if "emitter_numerics_version" in spec:
        raw_spec_ver = spec["emitter_numerics_version"]
        if isinstance(raw_spec_ver, bool) or not isinstance(raw_spec_ver, str) or not raw_spec_ver.strip():
            raise ValueError("Kernel spec 'emitter_numerics_version' must be a non-empty string when present")
        if raw_spec_ver.strip() != emitter_ver:
            raise ValueError(
                f"Conflicting emitter_numerics_version: spec has {raw_spec_ver.strip()!r}, "
                f"argument has {emitter_ver!r}"
            )

    canonical: dict[str, Any] = {
        "emitter_numerics_version": emitter_ver,
        "op": op_val,
        "numerics": numerics,
    }
    if schema_val is not None:
        canonical["schema"] = schema_val
    payload = _canonical_json_bytes(canonical, label="Kernel spec numerics payload")
    return hashlib.sha256(payload).hexdigest()


def compute_spec_performance_fingerprint(spec: dict[str, Any], emitter_version: str = "") -> str:
    """Compute canonical SHA-256 performance fingerprint over a generated-kernel spec's performance fields."""
    if isinstance(emitter_version, bool) or not isinstance(emitter_version, str):
        raise ValueError("emitter_version must be a string")
    performance = _extract_spec_group(
        spec,
        group_key="performance",
        allowed_fields=SPEC_PERFORMANCE_FIELDS,
        require_all=False,
    )
    canonical = {
        "emitter_version": emitter_version.strip(),
        "performance": performance,
    }
    payload = _canonical_json_bytes(canonical, label="Kernel spec performance payload")
    return hashlib.sha256(payload).hexdigest()


def parse_tuning_table_chip(
    rel_path: str,
    known_quants: Sequence[str] | None = None,
) -> tuple[str | None, str | None]:
    """Return `(chip_slug, quant)` for chip-scoped `tuning/<chip>_<q>.json`, or `(None, q)` for defaults."""
    norm = str(rel_path).strip().lstrip("./")
    if not norm.startswith("tuning/") or not norm.endswith(".json"):
        return None, None
    stem = norm[7:-5]
    if "/" in stem or not stem:
        return None, None
    if stem.startswith("defaults_"):
        return None, (stem[9:].lower() or None)
    quants = sorted(set(known_quants) if known_quants is not None else set(QUANT_ALIASES.values()), key=len, reverse=True)
    for q in quants:
        sfx = f"_{q}"
        if stem.endswith(sfx) and len(stem) > len(sfx):
            chip = stem[: -len(sfx)].strip().lower()
            if chip and chip != "defaults":
                return chip, q
    return None, None


def partition_quant_deps(
    shared_wire: Sequence[str],
    quant_deps: Sequence[str],
    *,
    known_quants: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """Split quant deps into `(base_deps, chip_tuning_map)`."""
    base_set = set(shared_wire)
    chip_map: dict[str, set[str]] = {}
    for rel in quant_deps:
        chip, _ = parse_tuning_table_chip(rel, known_quants=known_quants)
        if chip is None:
            base_set.add(rel)
        else:
            chip_map.setdefault(chip, set()).add(rel)
    return sorted(base_set), {c: sorted(ps) for c, ps in sorted(chip_map.items())}


def _is_tuning_json_path(rel: str) -> bool:
    rel_p = Path(rel)
    return rel_p.suffix == ".json" and rel_p.parent.as_posix() == "tuning"


def _reject_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {val!r}")


def _loads_reject_duplicate_keys(raw_bytes: bytes | str) -> Any:
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity constants."""
    try:
        text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, (bytes, bytearray)) else raw_bytes
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys_hook,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid tuning JSON: {exc}") from exc


def _is_valid_perf_cfg_value(key: str, val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, int):
        return False
    if key == "stage_x":
        return val in (0, 1)
    return val > 0


def _strip_perf_only_entry(ent: Any) -> Any:
    if not isinstance(ent, dict):
        return ent
    out: dict[str, Any] = {}
    for k, v in ent.items():
        if k in _TUNING_PERF_ONLY_ENTRY_KEYS:
            continue
        if k == "cfg" and isinstance(v, dict):
            out["cfg"] = {
                ck: cv
                for ck, cv in v.items()
                if not (ck in _TUNING_PERF_ONLY_CFG_KEYS and _is_valid_perf_cfg_value(ck, cv))
            }
        else:
            out[k] = v
    return out


def _extract_tuning_numerics_payload(raw_bytes: bytes) -> dict[str, Any]:
    """Fail-closed tuning JSON numerics projection: retain the entire document minus an
    explicit, strict strip-list of proven performance-only fields.

    Raises ValueError on invalid UTF-8/JSON, duplicate JSON keys, non-standard JSON
    constants (NaN/Inf), or non-object payload (fail-closed).
    """
    doc = _loads_reject_duplicate_keys(raw_bytes)
    if not isinstance(doc, dict):
        raise ValueError(f"Tuning JSON must be a JSON object (got {type(doc).__name__})")

    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k in _TUNING_PERF_ONLY_ROOT_KEYS:
            continue
        if k == "shapes" and isinstance(v, dict):
            cleaned_shapes: dict[str, Any] = {}
            for s_name, s_val in v.items():
                if isinstance(s_val, dict):
                    cleaned_shapes[s_name] = {
                        sk: sv
                        for sk, sv in s_val.items()
                        if sk not in _TUNING_PERF_ONLY_SHAPE_KEYS
                    }
                else:
                    cleaned_shapes[s_name] = s_val
            out["shapes"] = cleaned_shapes
        elif k == "entries" and isinstance(v, list):
            out["entries"] = [_strip_perf_only_entry(ent) for ent in v]
        else:
            out[k] = v
    return out


def _tuning_numerics_digest(rel: str, raw_bytes: bytes | None) -> str:
    if raw_bytes is None:
        return "MISSING"
    try:
        payload = _extract_tuning_numerics_payload(raw_bytes)
        canonical = _canonical_json_bytes(payload, label=f"{rel} tuning numerics payload")
        return hashlib.sha256(canonical).hexdigest()
    except ValueError:
        return "UNPARSEABLE:" + hashlib.sha256(raw_bytes).hexdigest()


def _verify_git_commit_ref(git_ref: str, repo_root: Path) -> str:
    ref = git_ref.strip()
    if not ref:
        raise ValueError("git ref must be non-empty")
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"Unresolvable git commit ref {ref!r} in {repo_root}")
    return proc.stdout.strip()


def _read_git_blob_bytes(
    rel: str,
    git_ref: str,
    repo_root: Path,
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> bytes | None:
    cache_key = (git_ref, rel)
    if raw_blob_cache is not None and cache_key in raw_blob_cache:
        return raw_blob_cache[cache_key]
    proc = subprocess.run(
        ["git", "show", f"{git_ref}:{rel}"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    raw = proc.stdout if proc.returncode == 0 else None
    if raw_blob_cache is not None:
        raw_blob_cache[cache_key] = raw
    return raw


def _read_dep_raw_bytes(
    rel: str,
    repo_root: Path,
    *,
    git_ref: str = "",
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> bytes | None:
    ref = git_ref.strip()
    if ref:
        return _read_git_blob_bytes(rel, ref, repo_root, raw_blob_cache=raw_blob_cache)
    fp = repo_root / rel
    if not fp.is_file():
        return None
    try:
        return fp.read_bytes()
    except OSError:
        return None


def _sha256_bytes(rel: str, raw: bytes) -> str:
    # Strip non-runtime `entries[].candidates` from tuning/*.json so lab & public hashes match.
    rel_p = Path(rel)
    if rel_p.suffix == ".json" and rel_p.parent.name == "tuning":
        try:
            doc = _loads_reject_duplicate_keys(raw)
            if isinstance(doc, dict) and isinstance(doc.get("entries"), list):
                cleaned = dict(doc)
                cleaned["entries"] = [
                    ({k: v for k, v in ent.items() if k != "candidates"} if isinstance(ent, dict) else ent)
                    for ent in doc["entries"]
                ]
                payload = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                return hashlib.sha256(payload).hexdigest()
        except Exception:
            pass
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    # Strip non-runtime `entries[].candidates` from tuning/*.json so lab & public hashes match.
    if path.suffix == ".json" and path.parent.name == "tuning":
        try:
            doc = _loads_reject_duplicate_keys(path.read_bytes())
            if isinstance(doc, dict) and isinstance(doc.get("entries"), list):
                cleaned = dict(doc)
                cleaned["entries"] = [
                    ({k: v for k, v in ent.items() if k != "candidates"} if isinstance(ent, dict) else ent)
                    for ent in doc["entries"]
                ]
                payload = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                return hashlib.sha256(payload).hexdigest()
        except Exception:
            pass
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _sha256_git_blob(
    rel: str,
    git_ref: str,
    repo_root: Path,
    blob_cache: dict[tuple[str, str], str | None] | None = None,
) -> str | None:
    cache_key = (git_ref, rel)
    if blob_cache is not None and cache_key in blob_cache:
        return blob_cache[cache_key]
    proc = subprocess.run(
        ["git", "show", f"{git_ref}:{rel}"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    digest = _sha256_bytes(rel, proc.stdout) if proc.returncode == 0 else None
    if blob_cache is not None:
        blob_cache[cache_key] = digest
    return digest


def _hash_dep_files(
    dep_files: Sequence[str],
    repo_root: Path,
    *,
    extra_entries: Sequence[tuple[str, str]] = (),
    git_ref: str = "",
    blob_cache: dict[tuple[str, str], str | None] | None = None,
) -> tuple[str, dict[str, str], list[str]]:
    h = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    missing: list[str] = []
    ref = git_ref.strip()
    for rel in sorted(set(dep_files)):
        if ref:
            git_digest = _sha256_git_blob(rel, ref, repo_root, blob_cache=blob_cache)
            if git_digest is not None:
                digest = git_digest
            else:
                digest = "MISSING"
                missing.append(rel)
        else:
            fp = repo_root / rel
            if fp.is_file():
                digest = _sha256_file(fp)
            else:
                digest = "MISSING"
                missing.append(rel)
        file_hashes[rel] = digest
        h.update(f"{rel}:{digest}\n".encode("utf-8"))
    for key, digest in sorted(extra_entries):
        h.update(f"{key}:{digest}\n".encode("utf-8"))
    return h.hexdigest(), file_hashes, missing


def _normalize_generated_specs(
    generated_specs: Sequence[dict[str, Any]] | None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[dict[str, str]]]:
    """Compute canonical order-independent numerics & performance digests for generated-kernel specs (§4A + §6.3)."""
    if not generated_specs:
        return [], [], []
    num_entries: list[tuple[str, str]] = []
    perf_entries: list[tuple[str, str]] = []
    summaries: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(generated_specs):
        if not isinstance(item, dict):
            raise ValueError(f"generated_specs[{idx}] must be a dict")
        if "spec" in item and not isinstance(item["spec"], dict):
            raise ValueError(f"generated_specs[{idx}].spec must be a dict")
        spec_obj = item["spec"] if "spec" in item else item

        # Resolve emitter_numerics_version and reject wrapper vs spec conflicts
        wrap_ver_raw = item.get("emitter_numerics_version") if "spec" in item else None
        spec_ver_raw = spec_obj.get("emitter_numerics_version")
        for lbl, rv in (("wrapper", wrap_ver_raw), ("spec", spec_ver_raw)):
            if rv is not None and (isinstance(rv, bool) or not isinstance(rv, str) or not rv.strip()):
                raise ValueError(f"generated_specs[{idx}] {lbl} 'emitter_numerics_version' must be a non-empty string")
        wrap_ver = wrap_ver_raw.strip() if isinstance(wrap_ver_raw, str) else ""
        spec_ver = spec_ver_raw.strip() if isinstance(spec_ver_raw, str) else ""
        if wrap_ver and spec_ver and wrap_ver != spec_ver:
            raise ValueError(
                f"generated_specs[{idx}] conflicting emitter_numerics_version: wrapper={wrap_ver!r} vs spec={spec_ver!r}"
            )
        emitter_ver = wrap_ver or spec_ver
        if not emitter_ver:
            raise ValueError(f"generated_specs[{idx}] missing non-empty 'emitter_numerics_version'")

        # Require an explicit unique non-empty string `spec_id` (or `id`), never a positional fallback
        cand_ids: list[tuple[str, Any]] = []
        if "spec" in item:
            for k in ("spec_id", "id"):
                if k in item:
                    cand_ids.append((f"wrapper.{k}", item[k]))
        for k in ("spec_id", "id"):
            if k in spec_obj:
                cand_ids.append((f"spec.{k}", spec_obj[k]))
        resolved_ids: list[str] = []
        for lbl, raw_id in cand_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"generated_specs[{idx}] {lbl} must be a non-empty string")
            resolved_ids.append(raw_id.strip())
        if not resolved_ids:
            raise ValueError(f"generated_specs[{idx}] missing required explicit 'spec_id' (or 'id')")
        if len(set(resolved_ids)) > 1:
            raise ValueError(f"generated_specs[{idx}] conflicting spec_id/id values: {resolved_ids}")
        spec_key = resolved_ids[0]
        if spec_key in seen_ids:
            raise ValueError(f"generated_specs contains duplicate spec_id/id: {spec_key!r}")
        seen_ids.add(spec_key)

        n_fp = compute_spec_numerics_fingerprint(spec_obj, emitter_ver)
        p_fp = compute_spec_performance_fingerprint(spec_obj, emitter_version=emitter_ver)
        num_entries.append((f"generated_spec_numerics:{spec_key}", n_fp))
        perf_entries.append((f"generated_spec_performance:{spec_key}", p_fp))
        summaries.append({
            "id": spec_key,
            "spec_id": spec_key,
            "emitter_numerics_version": emitter_ver,
            "numerics_fingerprint": n_fp,
            "short_numerics_fingerprint": n_fp[:16],
            "performance_fingerprint": p_fp,
            "short_performance_fingerprint": p_fp[:16],
        })
    num_entries.sort()
    perf_entries.sort()
    summaries.sort(key=lambda s: s["spec_id"])
    return num_entries, perf_entries, summaries


def compute_kernel_fingerprint(
    quant: str,
    *,
    chips: Sequence[str] | None = None,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    generated_specs: Sequence[dict[str, Any]] | None = None,
    git_ref: str = "",
    blob_cache: dict[tuple[str, str], str | None] | None = None,
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> dict[str, Any]:
    """Compute combined, numerics-only, and performance-only SHA-256 fingerprints for `(quant, chips)`."""
    ref = git_ref.strip()
    if ref:
        _verify_git_commit_ref(ref, repo_root)
    q = normalize_quant(quant)
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    shared_wire, per_quant = get_kernel_deps(data)
    if q not in per_quant:
        raise ValueError(f"Quant family {q!r} not found in kernel_deps ({sorted(per_quant)})")
    role_map = get_kernel_dep_roles(data)

    known_quants = sorted(set(QUANT_ALIASES.values()) | set(per_quant.keys()))
    base_deps, chip_tuning = partition_quant_deps(shared_wire, per_quant[q], known_quants=known_quants)

    dep_files = list(base_deps)
    matched_chips: list[str] = []
    included_tuning: list[str] = []
    requested_chips: list[str] = []
    if chips is not None:
        requested_chips = sorted({str(c).strip().lower() for c in chips if str(c).strip()})
        for c in requested_chips:
            if c in chip_tuning:
                matched_chips.append(c)
                included_tuning.extend(chip_tuning[c])
                dep_files.extend(chip_tuning[c])

    dep_files = sorted(set(dep_files))
    numerics_files = [f for f in dep_files if role_map[f] == "numerics"]
    performance_files = [f for f in dep_files if role_map[f] == "performance"]

    spec_num_entries, spec_perf_entries, spec_summaries = _normalize_generated_specs(generated_specs)
    tuning_num_entries: list[tuple[str, str]] = []
    for rel in sorted(f for f in performance_files if _is_tuning_json_path(f)):
        raw = _read_dep_raw_bytes(rel, repo_root, git_ref=ref, raw_blob_cache=raw_blob_cache)
        tuning_num_entries.append((f"tuning_numerics:{rel}", _tuning_numerics_digest(rel, raw)))

    full_hex, file_hashes, missing = _hash_dep_files(
        dep_files,
        repo_root,
        extra_entries=[*spec_num_entries, *spec_perf_entries],
        git_ref=ref,
        blob_cache=blob_cache,
    )
    num_hex, _, _ = _hash_dep_files(
        numerics_files,
        repo_root,
        extra_entries=[*spec_num_entries, *tuning_num_entries],
        git_ref=ref,
        blob_cache=blob_cache,
    )
    perf_hex, _, _ = _hash_dep_files(
        performance_files,
        repo_root,
        extra_entries=spec_perf_entries,
        git_ref=ref,
        blob_cache=blob_cache,
    )

    out: dict[str, Any] = {
        "quant": q,
        "fingerprint": full_hex,
        "short_fingerprint": full_hex[:16],
        "numerics_fingerprint": num_hex,
        "short_numerics_fingerprint": num_hex[:16],
        "performance_fingerprint": perf_hex,
        "short_performance_fingerprint": perf_hex[:16],
        "dep_count": len(dep_files),
        "numerics_dep_count": len(numerics_files),
        "performance_dep_count": len(performance_files),
        "numerics_files": numerics_files,
        "performance_files": performance_files,
        "missing_files": missing,
        "files": file_hashes,
        "chip_tuning_files": chip_tuning,
    }
    if git_ref.strip():
        out["git_ref"] = git_ref.strip()
    if spec_summaries:
        out["generated_specs"] = spec_summaries
    if chips is not None:
        out["requested_chips"] = requested_chips
        out["chips"] = sorted(matched_chips)
        out["tuning_files"] = sorted(set(included_tuning))
    return out


def compute_all_fingerprints(
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    _, per_quant = get_kernel_deps(data)
    result: dict[str, dict[str, Any]] = {}
    for q in sorted(per_quant):
        base = compute_kernel_fingerprint(q, repo_root=repo_root, catalog_data=data)
        base["chip_fingerprints"] = {
            chip: {
                "chip": chip,
                "fingerprint": cfp["fingerprint"],
                "short_fingerprint": cfp["short_fingerprint"],
                "numerics_fingerprint": cfp["numerics_fingerprint"],
                "short_numerics_fingerprint": cfp["short_numerics_fingerprint"],
                "performance_fingerprint": cfp["performance_fingerprint"],
                "short_performance_fingerprint": cfp["short_performance_fingerprint"],
                "dep_count": cfp["dep_count"],
                "numerics_dep_count": cfp["numerics_dep_count"],
                "performance_dep_count": cfp["performance_dep_count"],
                "tuning_files": cfp.get("tuning_files", []),
                "missing_files": cfp["missing_files"],
            }
            for chip in sorted((base.get("chip_tuning_files") or {}).keys())
            for cfp in (compute_kernel_fingerprint(q, chips=[chip], repo_root=repo_root, catalog_data=data),)
        }
        result[q] = base
    return result


def _detect_apple_chip(text: str) -> str | None:
    if not text:
        return None
    if m := _APPLE_CHIP_RE.search(text):
        return f"apple_m{m.group(1)}_{m.group(2).lower()}"
    if m := _APPLE_BASE_RE.search(text):
        return f"apple_m{m.group(1)}"
    return None


def _detect_cuda_chip(text: str) -> str | None:
    if not text:
        return None
    low = text.lower()
    if m := _SM_ARCH_RE.search(low):
        return m.group(1).lower()
    if any(t in low for t in ("gb10", "dgx spark", "spark")):
        return "sm_121"
    if any(t in low for t in ("rtx pro 6000", "rtx 5090", "rtx 5080", "rtx 5070", "5090", "5080", "gb202", "blackwell")):
        return "sm_120"
    if any(t in low for t in ("h100", "h200")):
        return "sm_90a"
    if any(t in low for t in ("4090", "4080", "l40")):
        return "sm_89"
    if any(t in low for t in ("3090", "a6000")):
        return "sm_86"
    return None


def infer_chip_slug_from_node(node: dict[str, Any]) -> str | None:
    """Infer physical tuning chip slug (`apple_m5_ultra`, `sm_120`, ...) for a topology or standalone node."""
    if not isinstance(node, dict):
        return None
    if isinstance(node.get("chip_slug"), str) and node["chip_slug"].strip():
        return node["chip_slug"].strip().lower()
    kind = str(node.get("kind") or "").strip().lower()
    role = str(node.get("role") or "").strip().lower()
    sim = node.get("simulated") if isinstance(node.get("simulated"), dict) else {}
    blobs = (
        str(sim.get("host_device") or ""),
        str(node.get("cuda_arch") or ""),
        str(node.get("arch") or ""),
        str(node.get("chip") or ""),
        str(node.get("mac") or ""),
        str(node.get("gpu") or ""),
        str(node.get("device") or ""),
        str(node.get("gpu_sku") or ""),
        str(node.get("name") or ""),
        str(node.get("label") or ""),
        str(node.get("id") or ""),
    )
    if kind == "metal" or "mac" in role:
        det = _detect_apple_chip
    elif kind == "cuda" or "gpu" in role:
        det = _detect_cuda_chip
    else:
        det = None
    for blob in blobs:
        chip = det(blob) if det else (_detect_apple_chip(blob) or _detect_cuda_chip(blob))
        if chip:
            return chip
    return None


def infer_receipt_chips(receipt_obj_or_path: dict[str, Any] | Path) -> list[str]:
    """Infer sorted unique hardware chip slugs (`apple_*`, `sm_*`) for a receipt or standalone baseline."""
    if isinstance(receipt_obj_or_path, Path):
        try:
            obj = json.loads(receipt_obj_or_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
    else:
        obj = receipt_obj_or_path
    if not isinstance(obj, dict):
        return []
    chips: set[str] = set()
    topo = obj.get("topology") if isinstance(obj.get("topology"), dict) else {}
    for node in topo.get("nodes") or []:
        if isinstance(node, dict) and (c := infer_chip_slug_from_node(node)):
            chips.add(c)
    rig = obj.get("rig") if isinstance(obj.get("rig"), dict) else {}
    if not chips:
        # Support STANDALONE_BASELINE_SCHEMA (`rig.nodes[]`, `rig.mac`, `rig.device`, `rig.name`, `rig.label`)
        for node in rig.get("nodes") or []:
            if isinstance(node, dict) and (c := infer_chip_slug_from_node(node)):
                chips.add(c)
    if not chips:
        rsim = rig.get("simulated") if isinstance(rig.get("simulated"), dict) else {}
        for txt in (
            str(rsim.get("host_device") or ""),
            str(rig.get("chip_slug") or ""),
            str(rig.get("chip") or ""),
            str(rig.get("mac") or ""),
            str(rig.get("device") or ""),
            str(rig.get("gpu") or ""),
            str(rig.get("name") or ""),
            str(rig.get("label") or ""),
            str(rig.get("short_name") or ""),
            str(rig.get("id") or ""),
            str(obj.get("title") or ""),
            str(obj.get("id") or ""),
        ):
            for c in (_detect_apple_chip(txt), _detect_cuda_chip(txt)):
                if c:
                    chips.add(c)
    return sorted(chips)


def _match_quant_tokens(text: str, *, allow_bf16_fp8: bool = True) -> str | None:
    joined = text.lower()
    if "nvfp4" in joined:
        return "nvfp4"
    if "mxfp4" in joined:
        return "mxfp4"
    if "affine8" in joined or "mlx-q8" in joined or "_q8" in joined or "-q8" in joined or "122b-q8" in joined or "122b_q8" in joined:
        return "affine8"
    if "affine4" in joined or "mlx-q4" in joined or "_q4" in joined or "-q4" in joined:
        return "affine4"
    if allow_bf16_fp8:
        if "fp8" in joined:
            return "fp8"
        if "bf16" in joined:
            return "bf16"
    return None


def infer_receipt_quant_family_from_obj(
    obj: dict[str, Any],
    catalog_models: Sequence[dict[str, Any]] = (),
    *,
    filename: str = "",
    receipt_rel: str = "",
) -> str | None:
    """Infer canonical quant family, preferring explicit `quant_family` with legacy fallback."""
    if not isinstance(obj, dict) or "net_probe" in filename.lower():
        return None
    topo_m = (obj.get("topology") or {}).get("model") if isinstance(obj.get("topology"), dict) else {}
    if not isinstance(topo_m, dict):
        topo_m = {}
    top_m = obj.get("model") if isinstance(obj.get("model"), dict) else {}
    cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}

    for raw_qf in (topo_m.get("quant_family"), top_m.get("quant_family"), cfg.get("quant_family"), obj.get("quant_family")):
        if isinstance(raw_qf, str) and raw_qf.strip():
            try:
                return normalize_quant(raw_qf)
            except ValueError:
                pass

    norm_rel = receipt_rel.strip().lstrip("./")
    slugs = {
        str(v).strip().lower()
        for v in (obj.get("model_slug"), top_m.get("slug"), top_m.get("hf_repo"), cfg.get("model_slug"), topo_m.get("slug"), topo_m.get("id"))
        if isinstance(v, str) and v.strip()
    }
    for m in catalog_models:
        if not isinstance(m, dict) or not isinstance(m.get("quant_family"), str):
            continue
        if (
            (norm_rel and norm_rel in {str(r).strip().lstrip("./") for r in (m.get("measured_receipts") or [])})
            or str(m.get("slug") or "").lower() in slugs
            or str(m.get("upstream_repo") or "").lower() in slugs
        ):
            try:
                return normalize_quant(m["quant_family"])
            except ValueError:
                pass

    for q_text in (topo_m.get("quant"), cfg.get("quant")):
        if isinstance(q_text, str) and (hit := _match_quant_tokens(q_text, allow_bf16_fp8=True)):
            return hit

    parts = [
        str(v).lower()
        for v in (obj.get("id"), obj.get("title"), topo_m.get("name"), topo_m.get("id"), cfg.get("model"), cfg.get("model_slug"), cfg.get("model_id"))
        if isinstance(v, str) and v.strip()
    ]
    if isinstance(obj.get("tags"), list):
        parts.extend(str(t).lower() for t in obj["tags"])
    if filename:
        parts.append(filename.lower())
    joined = " ".join(parts)
    if hit := _match_quant_tokens(joined, allow_bf16_fp8=False):
        return hit
    for m in catalog_models:
        slug = str(m.get("slug", "")).lower() if isinstance(m, dict) else ""
        if slug and (slug in joined or slug.replace("-", "_") in joined) and isinstance(m.get("quant_family"), str):
            try:
                return normalize_quant(m["quant_family"])
            except ValueError:
                pass
    if hit := _match_quant_tokens(joined, allow_bf16_fp8=True):
        return hit
    if any(tok in filename.lower() for tok in ("hybrid_afd_v1", "hybrid_afd_v2", "opt_v3_exact")):
        return "mxfp4"
    return None


def infer_receipt_quant_family(receipt_path: Path, catalog_models: Sequence[dict[str, Any]]) -> str | None:
    try:
        obj = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    return infer_receipt_quant_family_from_obj(
        obj, catalog_models, filename=receipt_path.name, receipt_rel=_norm_relpath(receipt_path, REPO_ROOT)
    )


def _extract_named_fingerprint(obj: dict[str, Any], key: str) -> str | None:
    for cand in (
        obj.get(key),
        (obj.get("provenance") or {}).get(key) if isinstance(obj.get("provenance"), dict) else None,
        (obj.get("config") or {}).get(key) if isinstance(obj.get("config"), dict) else None,
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return None


def extract_receipt_fingerprint(obj: dict[str, Any]) -> str | None:
    return _extract_named_fingerprint(obj, "kernel_fingerprint")


def extract_receipt_numerics_fingerprint(obj: dict[str, Any]) -> str | None:
    return _extract_named_fingerprint(obj, "numerics_fingerprint")


def extract_receipt_performance_fingerprint(obj: dict[str, Any]) -> str | None:
    return _extract_named_fingerprint(obj, "performance_fingerprint")


def extract_receipt_git_commit(obj: dict[str, Any]) -> str | None:
    """Return optional recorded git commit SHA from receipt top-level/provenance/config/engine."""
    containers = [
        obj,
        obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {},
        obj.get("config") if isinstance(obj.get("config"), dict) else {},
        obj.get("engine") if isinstance(obj.get("engine"), dict) else {},
    ]
    for container in containers:
        for k in ("git_commit", "commit_sha", "commit"):
            val = container.get(k)
            if isinstance(val, str) and _GIT_SHA_RE.fullmatch(val.strip()):
                return val.strip()
    return None


def extract_reverified_fingerprint(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    rev = obj.get("parity_reverified_at_kernel_fingerprint")
    if rev is None:
        return None, None
    if not isinstance(rev, dict):
        return None, f"parity_reverified_at_kernel_fingerprint must be a structured evidence object, not {type(rev).__name__}"
    fp = rev.get("fingerprint") or rev.get("short_fingerprint")
    matched = rev.get("matched_shas")
    c1 = rev.get("c1_tok_s")
    m_ok = isinstance(matched, str) and re.fullmatch(r"(\d+)/(\d+)", matched.strip())
    if (
        isinstance(fp, str)
        and len(fp.strip()) >= 12
        and re.fullmatch(r"[0-9a-fA-F]+", fp.strip())
        and isinstance(rev.get("verified_utc"), str)
        and rev["verified_utc"].strip()
        and isinstance(rev.get("smoke_rig"), str)
        and rev["smoke_rig"].strip()
        and m_ok
        and int(m_ok.group(1)) > 0
        and m_ok.group(1) == m_ok.group(2)
        and not isinstance(c1, bool)
        and isinstance(c1, (int, float))
        and float(c1) > 0
    ):
        return fp.strip(), None
    return None, None


def check_receipt_fingerprint_consistency(obj: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    prov = obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {}
    cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}
    for key in ("kernel_fingerprint", "numerics_fingerprint", "performance_fingerprint"):
        vals: list[tuple[str, str]] = []
        for label, container in (("top-level", obj), ("provenance", prov), ("config", cfg)):
            raw = container.get(key)
            if isinstance(raw, str) and raw.strip():
                vals.append((label, raw.strip()))
        if len(vals) >= 2:
            first_lbl, first_v = vals[0]
            for other_lbl, other_v in vals[1:]:
                if other_v != first_v:
                    errs.append(f"{first_lbl} {key} ({first_v}) != {other_lbl}.{key} ({other_v})")
    rec_num = extract_receipt_numerics_fingerprint(obj)
    rec_perf = extract_receipt_performance_fingerprint(obj)
    if bool(rec_num) != bool(rec_perf):
        errs.append(
            "split fingerprint fields must be recorded together: both numerics_fingerprint and "
            "performance_fingerprint are required when either is present"
        )
    _, rev_err = extract_reverified_fingerprint(obj)
    if rev_err:
        errs.append(rev_err)
    return errs


def _fp_matches(cand: str | None, exp_full: str, exp_short: str) -> bool:
    """Strictly match a candidate fingerprint against canonical 64-hex full or 16-hex short digest."""
    if not isinstance(cand, str) or not cand.strip() or not exp_full:
        return False
    c, ef, es = cand.strip().lower(), exp_full.strip().lower(), exp_short.strip().lower()
    if not _HEX_RE.fullmatch(c):
        return False
    return c == ef or c == es


def compute_receipt_expected_fingerprint(
    receipt_obj: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    filename: str = "",
    receipt_rel: str = "",
) -> dict[str, Any]:
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    _, per_quant = get_kernel_deps(data)
    quant = infer_receipt_quant_family_from_obj(receipt_obj, data.get("models") or (), filename=filename, receipt_rel=receipt_rel)
    chips = infer_receipt_chips(receipt_obj)
    empty_split = {
        "numerics_fingerprint": "",
        "short_numerics_fingerprint": "",
        "performance_fingerprint": "",
        "short_performance_fingerprint": "",
        "base_numerics_fingerprint": "",
        "base_performance_fingerprint": "",
    }
    if not quant or quant not in per_quant:
        return {
            "quant": quant,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": "",
            "base_short_fingerprint": "",
            **empty_split,
            "tuning_files": [],
            "error": f"unknown/untracked quant_family {quant!r}",
        }
    base = compute_kernel_fingerprint(quant, chips=None, repo_root=repo_root, catalog_data=data)
    chip_tuning = base.get("chip_tuning_files") or {}
    if chip_tuning and not chips:
        return {
            "quant": quant,
            "chips": [],
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": base["fingerprint"],
            "base_short_fingerprint": base["short_fingerprint"],
            "numerics_fingerprint": "",
            "short_numerics_fingerprint": "",
            "performance_fingerprint": "",
            "short_performance_fingerprint": "",
            "base_numerics_fingerprint": base["numerics_fingerprint"],
            "base_performance_fingerprint": base["performance_fingerprint"],
            "tuning_files": [],
            "error": (
                f"cannot infer hardware chip(s) for quant {quant!r}, which has per-chip tuning tables "
                f"({', '.join(sorted(chip_tuning))}); refusing silent base-fingerprint fallback"
            ),
            "status_hint": "uninferable_chip",
        }
    scoped = compute_kernel_fingerprint(quant, chips=chips, repo_root=repo_root, catalog_data=data)
    return {
        "quant": quant,
        "chips": chips,
        "matched_chips": scoped.get("chips", []),
        "fingerprint": scoped["fingerprint"],
        "short_fingerprint": scoped["short_fingerprint"],
        "base_fingerprint": base["fingerprint"],
        "base_short_fingerprint": base["short_fingerprint"],
        "numerics_fingerprint": scoped["numerics_fingerprint"],
        "short_numerics_fingerprint": scoped["short_numerics_fingerprint"],
        "performance_fingerprint": scoped["performance_fingerprint"],
        "short_performance_fingerprint": scoped["short_performance_fingerprint"],
        "base_numerics_fingerprint": base["numerics_fingerprint"],
        "base_performance_fingerprint": base["performance_fingerprint"],
        "dep_files": sorted((scoped.get("files") or {}).keys()),
        "tuning_files": scoped.get("tuning_files", []),
        "error": None,
    }


def _parse_git_name_status_z(stdout: str) -> list[str]:
    """Parse `git diff -z -M --name-status` output, recording BOTH old and new paths for renames/copies."""
    tokens = stdout.split("\x00")
    paths: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        status = tokens[i]
        if not status:
            i += 1
            continue
        code = status[0]
        if code in ("R", "C"):
            if i + 2 < n:
                if tokens[i + 1]:
                    paths.append(tokens[i + 1])
                if tokens[i + 2]:
                    paths.append(tokens[i + 2])
                i += 3
            else:
                break
        else:
            if i + 1 < n and tokens[i + 1]:
                paths.append(tokens[i + 1])
            i += 2
    return paths


def _load_catalog_at_git_ref(git_ref: str, repo_root: Path) -> dict[str, Any] | None:
    ref = git_ref.strip()
    if not ref:
        return None
    proc = subprocess.run(
        ["git", "show", f"{ref}:models/catalog.json"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return doc if isinstance(doc, dict) else None


def _diagnose_legacy_git_drift(
    commit_sha: str,
    dep_files: Sequence[str],
    role_map: dict[str, str],
    repo_root: Path,
) -> dict[str, Any] | None:
    """Advisory-only commit diff hint for legacy combined-only receipts (NEVER lowers requires_recert)."""
    rev = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{commit_sha}^{{commit}}"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        return None
    changed: set[str] = set()
    for cmd in (
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status", f"{commit_sha}..HEAD"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--cached", "--name-status"],
    ):
        proc = subprocess.run(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode == 0:
            changed.update(_parse_git_name_status_z(proc.stdout))
    dep_set = set(dep_files)
    relevant = sorted(f for f in changed if f in dep_set)
    num_hits = [f for f in relevant if role_map.get(f) == "numerics"]
    perf_hits = [f for f in relevant if role_map.get(f) == "performance"]
    if num_hits:
        return {
            "diagnostic_commit_diff_class": "numerics_drift",
            "diagnostic_commit": commit_sha,
            "diagnostic_numerics_files": num_hits,
            "diagnostic_performance_files": perf_hits,
        }
    if perf_hits:
        return {
            "diagnostic_commit_diff_class": "performance_only_drift",
            "diagnostic_commit": commit_sha,
            "diagnostic_numerics_files": [],
            "diagnostic_performance_files": perf_hits,
        }
    return None


def verify_receipt_fingerprint(
    receipt_obj: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    filename: str = "",
    receipt_rel: str = "",
) -> dict[str, Any]:
    """Single canonical verifier checking a receipt's split (numerics/performance) and combined fingerprints."""
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    consistency_errs = check_receipt_fingerprint_consistency(receipt_obj)
    exp = compute_receipt_expected_fingerprint(receipt_obj, repo_root=repo_root, catalog_data=data, filename=filename, receipt_rel=receipt_rel)
    recorded = extract_receipt_fingerprint(receipt_obj)
    recorded_num = extract_receipt_numerics_fingerprint(receipt_obj)
    recorded_perf = extract_receipt_performance_fingerprint(receipt_obj)
    reverified, rev_err = extract_reverified_fingerprint(receipt_obj)
    has_split = bool(recorded_num and recorded_perf)
    base_res = {
        "quant": exp["quant"],
        "chips": exp["chips"],
        "matched_chips": exp["matched_chips"],
        "recorded_fingerprint": recorded,
        "recorded_numerics_fingerprint": recorded_num,
        "recorded_performance_fingerprint": recorded_perf,
        "reverified_fingerprint": reverified,
        "expected_fingerprint": exp["fingerprint"],
        "expected_short_fingerprint": exp["short_fingerprint"],
        "expected_numerics_fingerprint": exp["numerics_fingerprint"],
        "expected_short_numerics_fingerprint": exp["short_numerics_fingerprint"],
        "expected_performance_fingerprint": exp["performance_fingerprint"],
        "expected_short_performance_fingerprint": exp["short_performance_fingerprint"],
        "tuning_files": exp["tuning_files"],
        "legacy_fingerprint": not has_split,
        "numerics_ok": False,
        "performance_ok": False,
        "drift_class": "unknown",
        "requires_recert": True,
        "requires_golden_and_anchor_check": False,
    }
    if rev_err:
        return {**base_res, "ok": False, "status": "invalid_reverified_stamp", "reverified_fingerprint": None, "error": rev_err}
    if consistency_errs:
        return {**base_res, "ok": False, "status": "self_contradiction", "error": "; ".join(consistency_errs)}
    if exp["error"]:
        return {**base_res, "ok": False, "status": str(exp.get("status_hint") or "unknown_quant"), "error": exp["error"]}
    if not recorded and not reverified and not has_split:
        return {**base_res, "ok": False, "status": "unfingerprinted", "error": "missing kernel_fingerprint"}

    scope_lbl = f"{exp['quant']} ({','.join(exp['matched_chips']) or 'base'})"

    if has_split:
        num_ok = _fp_matches(recorded_num, exp["numerics_fingerprint"], exp["short_numerics_fingerprint"])
        perf_ok = _fp_matches(recorded_perf, exp["performance_fingerprint"], exp["short_performance_fingerprint"])
        comb_ok = (
            _fp_matches(recorded, exp["fingerprint"], exp["short_fingerprint"])
            or _fp_matches(reverified, exp["fingerprint"], exp["short_fingerprint"])
        )
        # Combined fingerprint matching while either split digest disagrees is an impossible contradiction -> hard fail!
        if comb_ok and (not num_ok or not perf_ok):
            return {
                **base_res,
                "ok": False,
                "status": "self_contradiction",
                "numerics_ok": num_ok,
                "performance_ok": perf_ok,
                "drift_class": "unknown",
                "requires_recert": True,
                "requires_golden_and_anchor_check": False,
                "error": (
                    f"combined kernel_fingerprint ({recorded or reverified}) matches {scope_lbl}, "
                    f"but split fingerprints disagree (numerics_ok={num_ok}, performance_ok={perf_ok})"
                ),
            }
        if not num_ok:
            return {
                **base_res,
                "ok": False,
                "status": "numerics_drift",
                "numerics_ok": False,
                "performance_ok": perf_ok,
                "drift_class": "numerics_drift",
                "requires_recert": True,
                "requires_golden_and_anchor_check": False,
                "error": (
                    f"receipt numerics_fingerprint ({recorded_num}) != {scope_lbl} "
                    f"numerics_fingerprint ({exp['short_numerics_fingerprint']}); full re-certification required"
                ),
            }
        if not perf_ok:
            return {
                **base_res,
                "ok": False,
                "status": "performance_only_drift",
                "numerics_ok": True,
                "performance_ok": False,
                "drift_class": "performance_only_drift",
                "requires_recert": False,
                "requires_golden_and_anchor_check": True,
                "error": (
                    f"Class E performance_only_drift: receipt numerics_fingerprint ({recorded_num}) matches, "
                    f"but performance_fingerprint ({recorded_perf}) != {scope_lbl} "
                    f"({exp['short_performance_fingerprint']}); golden check + 1 anchor per host class required"
                ),
            }
        if recorded and not comb_ok:
            return {
                **base_res,
                "ok": False,
                "status": "self_contradiction",
                "numerics_ok": True,
                "performance_ok": True,
                "drift_class": "unknown",
                "requires_recert": True,
                "requires_golden_and_anchor_check": False,
                "error": (
                    f"receipt numerics_fingerprint and performance_fingerprint match {scope_lbl}, "
                    f"but combined kernel_fingerprint ({recorded}) != ({exp['short_fingerprint']})"
                ),
            }
        return {
            **base_res,
            "ok": True,
            "status": "fresh",
            "numerics_ok": True,
            "performance_ok": True,
            "drift_class": "none",
            "requires_recert": False,
            "requires_golden_and_anchor_check": False,
            "error": None,
        }

    # Legacy receipt (combined kernel_fingerprint only — NEVER trusts self-attested git_commit to waive recert!)
    is_fresh = _fp_matches(recorded, exp["fingerprint"], exp["short_fingerprint"]) or _fp_matches(reverified, exp["fingerprint"], exp["short_fingerprint"])
    if is_fresh:
        return {
            **base_res,
            "ok": True,
            "status": "fresh",
            "numerics_ok": True,
            "performance_ok": True,
            "drift_class": "none",
            "requires_recert": False,
            "requires_golden_and_anchor_check": False,
            "error": None,
        }

    diag: dict[str, Any] = {}
    commit_sha = extract_receipt_git_commit(receipt_obj)
    if commit_sha:
        role_map = get_kernel_dep_roles(data)
        git_diag = _diagnose_legacy_git_drift(commit_sha, exp.get("dep_files") or (), role_map, repo_root)
        if git_diag is not None:
            diag = git_diag

    diag_cls = str(diag.get("diagnostic_commit_diff_class") or "")
    diag_suffix = f" [advisory legacy commit diff vs {commit_sha}: {diag_cls}]" if diag_cls else ""
    err = (
        f"receipt fingerprint ({recorded or reverified or 'missing'}) != {scope_lbl} "
        f"fingerprint ({exp['short_fingerprint']}){diag_suffix}"
    )
    return {
        **base_res,
        **diag,
        "ok": False,
        "status": "stale",
        "numerics_ok": False,
        "performance_ok": False,
        "drift_class": "unknown",
        "requires_recert": True,
        "requires_golden_and_anchor_check": False,
        "error": err,
    }


def discover_changed_files_from_git(
    base_ref: str,
    head_ref: str = "",
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Return repo-relative changed files (including both old & new paths on renames and deleted paths)."""
    _verify_git_commit_ref(base_ref, repo_root)
    if head_ref.strip():
        _verify_git_commit_ref(head_ref, repo_root)
    changed: set[str] = set()
    if head_ref.strip():
        cmd = ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status", f"{base_ref}..{head_ref.strip()}"]
        proc = subprocess.run(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"git diff {base_ref}..{head_ref.strip()} failed: {proc.stderr.strip()}")
        changed.update(_parse_git_name_status_z(proc.stdout))
        return sorted(changed)

    for cmd in (
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status", f"{base_ref}...HEAD"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--cached", "--name-status"],
    ):
        proc = subprocess.run(cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode == 0:
            changed.update(_parse_git_name_status_z(proc.stdout))
    untracked = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files", "-z", "--others", "--exclude-standard"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if untracked.returncode == 0:
        changed.update(raw for raw in untracked.stdout.split("\x00") if raw)
    return sorted(changed)


def _diff_catalog_kernel_deps(
    base_cat: dict[str, Any],
    curr_cat: dict[str, Any],
    curr_role_map: dict[str, str],
    known_quants: Sequence[str],
) -> dict[str, Any]:
    """Detect catalog-level `kernel_deps` & `kernel_dep_roles` changes (fail-closed on numerics->performance demotion)."""
    curr_shared, curr_per_quant = get_kernel_deps(curr_cat)
    base_shared: list[str] = []
    base_per_quant: dict[str, list[str]] = {}
    if isinstance(base_cat.get("kernel_deps"), dict):
        base_shared, base_per_quant = get_kernel_deps(base_cat)

    base_role_map: dict[str, str] = {}
    if isinstance(base_cat.get("kernel_dep_roles"), dict):
        try:
            base_role_map = get_kernel_dep_roles(base_cat)
        except ValueError:
            base_role_map = {}

    all_quants = sorted(set(curr_per_quant.keys()) | set(base_per_quant.keys()))
    curr_quant_set = set(curr_per_quant.keys())

    # Map every dep file to the quant families (and optional chip scope) it touches in base or curr.
    def _dep_targets(rel: str) -> list[tuple[str, str | None]]:
        if rel in curr_shared or rel in base_shared:
            return [(q, None) for q in sorted(curr_quant_set)]
        chip, _ = parse_tuning_table_chip(rel, known_quants=known_quants)
        out: list[tuple[str, str | None]] = []
        for q in sorted(curr_quant_set):
            if rel in curr_per_quant.get(q, ()) or rel in base_per_quant.get(q, ()):
                out.append((q, chip))
        return out

    per_quant_num: dict[str, set[str]] = {}
    per_quant_perf: dict[str, set[str]] = {}
    per_quant_chips: dict[str, set[str]] = {}
    demoted: list[str] = []
    promoted: list[str] = []
    added_deps: list[str] = []
    removed_deps: list[str] = []

    def _record(q: str, chip: str | None, role: str, reason: str) -> None:
        if role == "numerics":
            per_quant_num.setdefault(q, set()).add(reason)
        else:
            per_quant_perf.setdefault(q, set()).add(reason)
        chips_s = per_quant_chips.setdefault(q, set())
        if chip is None:
            chips_s.add("*")
        elif "*" not in chips_s:
            chips_s.add(chip)

    # 1. Role changes (demotion numerics -> performance MUST fail closed as numerics!)
    for f in sorted(set(base_role_map.keys()) & set(curr_role_map.keys())):
        old_r = base_role_map[f]
        new_r = curr_role_map[f]
        if old_r == "numerics" and new_r == "performance":
            demoted.append(f)
            for q, chip in _dep_targets(f):
                _record(q, chip, "numerics", f"catalog:demoted_numerics_to_performance:{f}")
        elif old_r == "performance" and new_r == "numerics":
            promoted.append(f)
            for q, chip in _dep_targets(f):
                _record(q, chip, "numerics", f"catalog:promoted_performance_to_numerics:{f}")

    # 2. shared_wire additions/removals
    for f in sorted(set(curr_shared) - set(base_shared)):
        added_deps.append(f)
        role = curr_role_map.get(f, "numerics")
        for q in sorted(curr_quant_set):
            _record(q, None, role, f"catalog:added_shared_dep:{f}")
    for f in sorted(set(base_shared) - set(curr_shared)):
        removed_deps.append(f)
        role = base_role_map.get(f, curr_role_map.get(f, "numerics"))
        for q in sorted(curr_quant_set):
            _record(q, None, role, f"catalog:removed_shared_dep:{f}")

    # 3. Per-quant additions/removals
    for q in all_quants:
        if q not in curr_quant_set:
            continue
        b_set = set(base_per_quant.get(q, ()))
        c_set = set(curr_per_quant.get(q, ()))
        for f in sorted(c_set - b_set):
            added_deps.append(f)
            role = curr_role_map.get(f, "numerics")
            chip, _ = parse_tuning_table_chip(f, known_quants=known_quants)
            _record(q, chip, role, f"catalog:added_dep:{f}")
        for f in sorted(b_set - c_set):
            removed_deps.append(f)
            role = base_role_map.get(f, curr_role_map.get(f, "numerics"))
            chip, _ = parse_tuning_table_chip(f, known_quants=known_quants)
            _record(q, chip, role, f"catalog:removed_dep:{f}")

    return {
        "demoted_to_performance": sorted(set(demoted)),
        "promoted_to_numerics": sorted(set(promoted)),
        "added_deps": sorted(set(added_deps)),
        "removed_deps": sorted(set(removed_deps)),
        "per_quant_numerics": {q: sorted(v) for q, v in sorted(per_quant_num.items())},
        "per_quant_performance": {q: sorted(v) for q, v in sorted(per_quant_perf.items())},
        "per_quant_chips": {q: (["*"] if "*" in v else sorted(v)) for q, v in sorted(per_quant_chips.items())},
    }


def _is_perf_tuning_numerics_unchanged(
    rel: str,
    repo_root: Path,
    *,
    base_ref: str = "",
    head_ref: str = "",
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> bool:
    """Return True iff `rel` (a performance-role tuning/*.json) loads cleanly at both base and head/WT
    and its extracted numerics payload is identical. Fails closed (False) on any missing/unparseable base."""
    head_bytes = _read_dep_raw_bytes(rel, repo_root, git_ref=head_ref, raw_blob_cache=raw_blob_cache)
    if head_bytes is None:
        return False
    try:
        head_payload = _extract_tuning_numerics_payload(head_bytes)
    except ValueError:
        return False

    base_r = base_ref.strip()
    head_r = head_ref.strip()
    if base_r:
        base_bytes = _read_dep_raw_bytes(rel, repo_root, git_ref=base_r, raw_blob_cache=raw_blob_cache)
    elif not head_r:
        cand_base = _read_dep_raw_bytes(rel, repo_root, git_ref="HEAD", raw_blob_cache=raw_blob_cache)
        base_bytes = cand_base if (cand_base is not None and cand_base != head_bytes) else None
    else:
        base_bytes = None

    if base_bytes is None:
        return False
    try:
        base_payload = _extract_tuning_numerics_payload(base_bytes)
        return _canonical_json_bytes(base_payload, label=f"{rel}@base") == _canonical_json_bytes(
            head_payload, label=f"{rel}@head"
        )
    except ValueError:
        return False


def compute_affected(
    changed_files: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    base_catalog_data: dict[str, Any] | None = None,
    base_ref: str = "",
    head_ref: str = "",
) -> dict[str, Any]:
    head_git_ref = head_ref.strip()
    base_git_ref = base_ref.strip()
    if head_git_ref:
        _verify_git_commit_ref(head_git_ref, repo_root)
    if base_git_ref:
        _verify_git_commit_ref(base_git_ref, repo_root)

    if catalog_data is not None:
        data = catalog_data
    elif head_git_ref:
        head_cat = _load_catalog_at_git_ref(head_git_ref, repo_root)
        if head_cat is not None and isinstance(head_cat.get("kernel_dep_roles"), dict):
            data = head_cat
        elif head_cat is not None:
            wt_cat = load_catalog_data(repo_root=repo_root)
            data = dict(head_cat)
            if isinstance(wt_cat.get("kernel_dep_roles"), dict):
                wt_roles = wt_cat["kernel_dep_roles"]
                hc_sw, hc_pq = get_kernel_deps(head_cat)
                hc_deps = set(hc_sw) | {f for v in hc_pq.values() for f in v}
                perf_set = {f for f in wt_roles.get("performance", []) if f in hc_deps}
                num_set = hc_deps - perf_set
                data["kernel_dep_roles"] = {"numerics": sorted(num_set), "performance": sorted(perf_set)}
        else:
            data = load_catalog_data(repo_root=repo_root)
    else:
        data = load_catalog_data(repo_root=repo_root)

    shared_wire, per_quant = get_kernel_deps(data)
    role_map = get_kernel_dep_roles(data)
    models = list(data.get("models") or [])
    known_quants = sorted(set(QUANT_ALIASES.values()) | set(per_quant.keys()))
    norm_files = sorted({_norm_relpath(f, repo_root) for f in changed_files if str(f).strip()})
    shared_hits = sorted(f for f in norm_files if f in set(shared_wire))

    # Catalog-level dep/role change detection (including fail-closed numerics -> performance loosening guard)
    cat_changes: dict[str, Any] | None = None
    catalog_fail_closed = False
    eff_base_cat = base_catalog_data
    if eff_base_cat is None and "models/catalog.json" in norm_files:
        if base_git_ref:
            eff_base_cat = _load_catalog_at_git_ref(base_git_ref, repo_root)
            if eff_base_cat is None:
                raise ValueError(
                    f"Unable to load models/catalog.json from base_ref {base_git_ref!r} in {repo_root}"
                )
        elif not head_git_ref:
            head_cat = _load_catalog_at_git_ref("HEAD", repo_root)
            if head_cat is not None and head_cat != data:
                eff_base_cat = head_cat
            else:
                catalog_fail_closed = True
        else:
            catalog_fail_closed = True
    if isinstance(eff_base_cat, dict):
        cat_changes = _diff_catalog_kernel_deps(eff_base_cat, data, role_map, known_quants)

    raw_blob_cache: dict[tuple[str, str], bytes | None] = {}
    perf_tuning_unchanged_cache: dict[str, bool] = {}

    reasons: dict[str, list[str]] = {}
    numerics_reasons: dict[str, list[str]] = {}
    performance_reasons: dict[str, list[str]] = {}
    per_quant_change_class: dict[str, str] = {}
    affected_chips: dict[str, list[str]] = {}
    all_quants = sorted(per_quant.keys())
    for q in all_quants:
        base_deps, chip_tuning = partition_quant_deps(shared_wire, per_quant[q], known_quants=known_quants)
        base_hits = set(shared_hits) | {f for f in norm_files if f in set(base_deps)}
        chip_hits = {c: sorted(f for f in norm_files if f in set(cf)) for c, cf in chip_tuning.items() if any(f in set(cf) for f in norm_files)}
        q_num_set: set[str] = set()
        q_perf_set: set[str] = set()
        q_scope: set[str] = set()
        if base_hits:
            q_file_hits = sorted(base_hits | {f for hs in chip_hits.values() for f in hs})
            q_scope.add("*")
        elif chip_hits:
            q_file_hits = sorted({f for hs in chip_hits.values() for f in hs})
            q_scope.update(chip_hits.keys())
        else:
            q_file_hits = []
        for f in q_file_hits:
            if role_map[f] == "numerics":
                q_num_set.add(f)
            elif _is_tuning_json_path(f):
                if f not in perf_tuning_unchanged_cache:
                    perf_tuning_unchanged_cache[f] = _is_perf_tuning_numerics_unchanged(
                        f,
                        repo_root,
                        base_ref=base_git_ref,
                        head_ref=head_git_ref,
                        raw_blob_cache=raw_blob_cache,
                    )
                if perf_tuning_unchanged_cache[f]:
                    q_perf_set.add(f)
                else:
                    q_num_set.add(f)
            else:
                q_perf_set.add(f)

        if catalog_fail_closed:
            q_num_set.add("models/catalog.json (no base catalog available — fail-closed numerics)")
            q_scope.add("*")

        if cat_changes is not None:
            c_num = cat_changes["per_quant_numerics"].get(q, [])
            c_perf = cat_changes["per_quant_performance"].get(q, [])
            c_chips = cat_changes["per_quant_chips"].get(q, [])
            q_num_set.update(c_num)
            q_perf_set.update(c_perf)
            if "*" in c_chips:
                q_scope.add("*")
            else:
                q_scope.update(c_chips)

        q_all_hits = sorted(q_num_set | q_perf_set)
        if q_all_hits:
            reasons[q] = q_all_hits
            affected_chips[q] = ["*"] if ("*" in q_scope or not q_scope) else sorted(q_scope)
            if q_num_set:
                numerics_reasons[q] = sorted(q_num_set)
            if q_perf_set:
                performance_reasons[q] = sorted(q_perf_set)
            per_quant_change_class[q] = "numerics" if q_num_set else "performance_only"

    affected_quants = sorted(reasons.keys())
    affected_set = set(affected_quants)
    if not affected_quants:
        change_class = "none"
    elif numerics_reasons:
        change_class = "numerics"
    else:
        change_class = "performance_only"

    affected_models: list[str] = []
    for m in models:
        qf = m.get("quant_family")
        if not qf:
            try:
                qf = normalize_quant(str(m.get("quant", "")))
            except ValueError:
                qf = ""
        if qf in affected_set:
            affected_models.append(str(m["slug"]))

    blob_cache: dict[tuple[str, str], str | None] = {}
    affected_receipts: list[dict[str, Any]] = []
    recert_required_receipts: list[dict[str, Any]] = []
    golden_and_anchor_check_receipts: list[dict[str, Any]] = []
    receipts_dir = repo_root / "benchmarks" / "receipts"
    if receipts_dir.is_dir() and affected_set:
        for rp in sorted(receipts_dir.glob("*.json")):
            rel = _norm_relpath(rp, repo_root)
            try:
                robj = json.loads(rp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(robj, dict):
                continue
            rq = infer_receipt_quant_family_from_obj(robj, models, filename=rp.name, receipt_rel=rel)
            if rq not in affected_set:
                continue
            r_chips = infer_receipt_chips(robj)
            scope = affected_chips.get(rq) or ["*"]
            if "*" not in scope and r_chips and not (set(r_chips) & set(scope)):
                continue
            exp_fp = compute_kernel_fingerprint(
                rq,
                chips=r_chips,
                repo_root=repo_root,
                catalog_data=data,
                git_ref=head_git_ref,
                blob_cache=blob_cache,
                raw_blob_cache=raw_blob_cache,
            )
            r_class = per_quant_change_class.get(rq, "numerics")
            entry = {
                "path": rel,
                "quant": rq,
                "chips": r_chips,
                "fingerprint": exp_fp["short_fingerprint"],
                "numerics_fingerprint": exp_fp["short_numerics_fingerprint"],
                "performance_fingerprint": exp_fp["short_performance_fingerprint"],
                "change_class": r_class,
            }
            affected_receipts.append(entry)
            if r_class == "numerics":
                recert_required_receipts.append(entry)
            else:
                golden_and_anchor_check_receipts.append(entry)

    fingerprints: dict[str, str] = {}
    numerics_fingerprints: dict[str, str] = {}
    performance_fingerprints: dict[str, str] = {}
    chip_fingerprints: dict[str, dict[str, str]] = {}
    chip_numerics_fingerprints: dict[str, dict[str, str]] = {}
    chip_performance_fingerprints: dict[str, dict[str, str]] = {}
    for q in affected_quants:
        q_base = compute_kernel_fingerprint(
            q,
            repo_root=repo_root,
            catalog_data=data,
            git_ref=head_git_ref,
            blob_cache=blob_cache,
            raw_blob_cache=raw_blob_cache,
        )
        fingerprints[q] = q_base["short_fingerprint"]
        numerics_fingerprints[q] = q_base["short_numerics_fingerprint"]
        performance_fingerprints[q] = q_base["short_performance_fingerprint"]
        scope = affected_chips.get(q) or ["*"]
        tchips = sorted((q_base.get("chip_tuning_files") or {}).keys()) if "*" in scope else scope
        if tchips:
            chip_fingerprints[q] = {}
            chip_numerics_fingerprints[q] = {}
            chip_performance_fingerprints[q] = {}
            for c in tchips:
                cfp = compute_kernel_fingerprint(
                    q,
                    chips=[c],
                    repo_root=repo_root,
                    catalog_data=data,
                    git_ref=head_git_ref,
                    blob_cache=blob_cache,
                    raw_blob_cache=raw_blob_cache,
                )
                chip_fingerprints[q][c] = cfp["short_fingerprint"]
                chip_numerics_fingerprints[q][c] = cfp["short_numerics_fingerprint"]
                chip_performance_fingerprints[q][c] = cfp["short_performance_fingerprint"]

    out: dict[str, Any] = {
        "changed_files": norm_files,
        "change_class": change_class,
        "per_quant_change_class": per_quant_change_class,
        "fingerprint_source": f"git:{head_git_ref}" if head_git_ref else "working_tree",
        "shared_wire_touched": bool(shared_hits),
        "shared_wire_files": shared_hits,
        "affected_quants": affected_quants,
        "unaffected_quants": [q for q in all_quants if q not in affected_set],
        "affected_chips": affected_chips,
        "affected_models": affected_models,
        "affected_receipts": affected_receipts,
        "recert_required_receipts": recert_required_receipts,
        "golden_and_anchor_check_receipts": golden_and_anchor_check_receipts,
        "reasons": reasons,
        "numerics_reasons": numerics_reasons,
        "performance_reasons": performance_reasons,
        "fingerprints": fingerprints,
        "numerics_fingerprints": numerics_fingerprints,
        "performance_fingerprints": performance_fingerprints,
        "chip_fingerprints": chip_fingerprints,
        "chip_numerics_fingerprints": chip_numerics_fingerprints,
        "chip_performance_fingerprints": chip_performance_fingerprints,
    }
    if cat_changes is not None:
        out["catalog_dep_changes"] = {
            "demoted_to_performance": cat_changes["demoted_to_performance"],
            "promoted_to_numerics": cat_changes["promoted_to_numerics"],
            "added_deps": cat_changes["added_deps"],
            "removed_deps": cat_changes["removed_deps"],
        }
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tools/affected_benchmarks.py", description="Per-kernel & per-chip split fingerprinting for HybridAFD.")
    ap.add_argument("--fingerprint", default="", help="Compute deterministic combined + numerics/performance SHA-256 fingerprints for one quant family.")
    ap.add_argument("--chip", action="append", default=None, help="Optional chip slug(s) to scope `--fingerprint`.")
    ap.add_argument("--fingerprints", action="store_true", help="Compute base + per-chip combined/numerics/performance fingerprints for all quant families.")
    ap.add_argument("--base", default="", help="Git base ref to diff against.")
    ap.add_argument("--head", default="", help="Optional git head ref for `base..head` range diff (computes fingerprints against `<head>` tree).")
    ap.add_argument("--files", nargs="+", action="extend", default=None, help="Explicit changed file path(s) to evaluate.")
    ap.add_argument("--catalog", default="", help="Optional override path to models/catalog.json.")
    ap.add_argument("--repo-root", default="", help="Optional override repository root.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    cat_override = load_catalog_data(catalog_path=Path(args.catalog).resolve(), repo_root=root) if args.catalog else None

    if args.fingerprint:
        cat_data = cat_override if cat_override is not None else load_catalog_data(repo_root=root)
        res = compute_kernel_fingerprint(args.fingerprint, chips=args.chip, repo_root=root, catalog_data=cat_data, git_ref=args.head)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"{res['quant']}: combined={res['short_fingerprint']} "
                f"numerics={res['short_numerics_fingerprint']} ({res['numerics_dep_count']} files) "
                f"performance={res['short_performance_fingerprint']} ({res['performance_dep_count']} files)"
            )
        return 0

    if args.fingerprints:
        cat_data = cat_override if cat_override is not None else load_catalog_data(repo_root=root)
        res = compute_all_fingerprints(repo_root=root, catalog_data=cat_data)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            for q, info in res.items():
                print(
                    f"{q:8s} combined={info['short_fingerprint']} "
                    f"num={info['short_numerics_fingerprint']} perf={info['short_performance_fingerprint']} "
                    f"(base, {info['dep_count']} files)"
                )
                for chip, cinfo in (info.get("chip_fingerprints") or {}).items():
                    print(
                        f"  └─ {chip:16s} combined={cinfo['short_fingerprint']} "
                        f"num={cinfo['short_numerics_fingerprint']} perf={cinfo['short_performance_fingerprint']} "
                        f"(+{len(cinfo.get('tuning_files', []))} tuning)"
                    )
        return 0

    changed = (
        list(args.files or [])
        or (discover_changed_files_from_git(args.base, head_ref=args.head, repo_root=root) if args.base else [])
    )
    if not changed and not args.files and not args.base:
        build_parser().error("Specify --fingerprint <quant>, --fingerprints, --base <ref>, or --files <paths...>")

    res = compute_affected(
        changed,
        repo_root=root,
        catalog_data=cat_override,
        base_ref=args.base,
        head_ref=args.head,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Changed files: {len(res['changed_files'])} (change_class={res['change_class']})")
        print(f"Affected quants: {', '.join(res['affected_quants']) or '(none)'}")
        print(f"Affected models: {', '.join(res['affected_models']) or '(none)'}")
        print(f"Recert required receipts (numerics): {', '.join(r['path'] for r in res['recert_required_receipts']) or '(none)'}")
        print(f"Golden+anchor check receipts (Class E): {', '.join(r['path'] for r in res['golden_and_anchor_check_receipts']) or '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
