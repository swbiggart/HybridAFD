#!/usr/bin/env python3
"""Per-kernel & per-chip fingerprinting and affected-benchmark scoping for HybridAFD.

Pure Python 3.9+ stdlib CLI backed by declarative `kernel_deps` in `models/catalog.json`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import posixpath
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any
from collections.abc import Sequence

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

KERNEL_DEP_ROLES: tuple[str, ...] = ("numerics", "performance", "observability")
_REQUIRED_DEP_ROLES: tuple[str, ...] = ("numerics", "performance")

_OBSERVABILITY_ALLOWED_EXTS: frozenset[str] = frozenset({".zig"})
_OBSERVABILITY_FORBIDDEN_PREFIXES: tuple[str, ...] = ("proto/", "tuning/", "cuda/", "metal/kernels/")
# Strict pinned positive allowlist: ONLY registered pure-version string constants may live
# in `observability`-role files (prevents sneaking numeric/boolean/feature constants past hashes).
OBSERVABILITY_ALLOWED_EXPORTS: dict[str, frozenset[str]] = {
    "metal/common/version.zig": frozenset({"VERSION"}),
}
_OBSERVABILITY_ZIG_STR_CONST_LINE_RE = re.compile(
    r'^pub\s+const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\[\]const\s+u8\s*=\s*"([\x20\x21\x23-\x5B\x5D-\x7E]*)"\s*;\s*$'
)
_CUDA_SPEC_SAFE_FLAG_RE = re.compile(
    r"^(?:-O[0-3s]|-std=(?:c|c\+\+)(?:11|14|17|20)|-D[A-Za-z_][A-Za-z0-9_]*(?:=[A-Za-z0-9_.-]+)?|"
    r"--fmad=(?:true|false)|--ftz=(?:true|false)|--prec-div=(?:true|false)|--prec-sqrt=(?:true|false))$"
)

_BUILD_SCOPE_START_RE = re.compile(r"^\s*//\s*@fingerprint-scope:\s*([^\s]+)\s*$")
_BUILD_SCOPE_END_RE = re.compile(r"^\s*//\s*@end-fingerprint-scope\s*$")
_BUILD_EXACT_SCOPES: frozenset[str] = frozenset({
    "test_only",
    "mac_worker",
    "mac_affine_worker",
    "mac_server",
    "cuda_server_shared",
})
_BUILD_MODEL_SCOPE_RE = re.compile(r"^model:([a-z0-9_]+)$")
_BUILD_EXCLUSIVE_BRANCH_MODES: dict[str, tuple[str, ...]] = {
    "mac_worker": ("mac_worker",),
    "mac_affine_worker": ("mac_affine_worker",),
    "mac_server": ("mac_server",),
    "model:deepseek_v41": ("dsv41_server",),
    "model:ergo": ("ergo_server",),
    "cuda_server_shared": ("cuda_server",),
}
_BUILD_TEST_ONLY_FORBIDDEN_KEYWORDS: frozenset[str] = frozenset({"pub", "export", "extern", "comptime"})

EXECUTION_MODES: frozenset[str] = frozenset({"hybrid", "standalone_cuda", "standalone_mac"})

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
    return p.as_posix()


def load_catalog_data(catalog_path: Path | None = None, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    p = catalog_path if catalog_path is not None else (repo_root / "models" / "catalog.json")
    return _loads_reject_duplicate_keys(p.read_bytes())


def get_kernel_deps(catalog_data: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    kd = catalog_data.get("kernel_deps") or {}
    if not isinstance(kd, dict):
        raise ValueError("models/catalog.json missing valid 'kernel_deps' object")
    shared_wire = sorted({str(x) for x in (kd.get("shared_wire") or [])})
    per_quant = {str(k): sorted({str(x) for x in (v or [])}) for k, v in kd.items() if k != "shared_wire"}
    return shared_wire, per_quant


def get_standalone_deps(catalog_data: dict[str, Any]) -> dict[str, list[str]]:
    sd = catalog_data.get("standalone_deps")
    if sd is None:
        return {}
    if not isinstance(sd, dict):
        raise ValueError("models/catalog.json 'standalone_deps' must be an object")
    out: dict[str, list[str]] = {}
    for k, vals in sd.items():
        if k not in ("common", "cuda", "mac"):
            raise ValueError(f"models/catalog.json standalone_deps has unsupported key {k!r}")
        if not isinstance(vals, list):
            raise ValueError(f"models/catalog.json standalone_deps.{k} must be a list")
        out[str(k)] = sorted({str(x).strip().lstrip("./") for x in vals if str(x).strip()})
    return out


def get_model_deps(catalog_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    md = catalog_data.get("model_deps")
    if md is None:
        return {}
    if not isinstance(md, dict):
        raise ValueError("models/catalog.json 'model_deps' must be an object")
    allowed_fields = frozenset({"shared", "cuda", "metal", "hybrid_only", "by_quant", "extra_hybrid_quants", "uses_cuda_server"})
    out: dict[str, dict[str, Any]] = {}
    for fam, spec in md.items():
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError(f"models/catalog.json model_deps has invalid family key {fam!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"models/catalog.json model_deps.{fam} must be an object")
        unknown = sorted(set(spec.keys()) - allowed_fields)
        if unknown:
            raise ValueError(f"models/catalog.json model_deps.{fam} has unsupported key(s): {unknown}")
        entry: dict[str, Any] = {
            "uses_cuda_server": bool(spec.get("uses_cuda_server", True)),
            "extra_hybrid_quants": sorted({str(q).strip().lower() for q in (spec.get("extra_hybrid_quants") or []) if str(q).strip()}),
            "by_quant": {},
        }
        for bk in ("shared", "cuda", "metal", "hybrid_only"):
            raw_list = spec.get(bk) or []
            if not isinstance(raw_list, list):
                raise ValueError(f"models/catalog.json model_deps.{fam}.{bk} must be a list")
            entry[bk] = sorted({str(x).strip().lstrip("./") for x in raw_list if str(x).strip()})
        raw_bq = spec.get("by_quant")
        if raw_bq is not None:
            if not isinstance(raw_bq, dict):
                raise ValueError(f"models/catalog.json model_deps.{fam}.by_quant must be an object")
            for bq, bvals in raw_bq.items():
                if not isinstance(bvals, list):
                    raise ValueError(f"models/catalog.json model_deps.{fam}.by_quant.{bq} must be a list")
                entry["by_quant"][str(bq).strip().lower()] = sorted({str(x).strip().lstrip("./") for x in bvals if str(x).strip()})
        out[fam.strip()] = entry
    return out


def get_all_registered_dep_files(catalog_data: dict[str, Any]) -> set[str]:
    """Return the union of every registered dependency path across kernel_deps, standalone_deps, and model_deps."""
    shared_wire, per_quant = get_kernel_deps(catalog_data)
    all_deps: set[str] = set(shared_wire)
    for deps in per_quant.values():
        all_deps.update(deps)
    for deps in get_standalone_deps(catalog_data).values():
        all_deps.update(deps)
    for mspec in get_model_deps(catalog_data).values():
        for bk in ("shared", "cuda", "metal", "hybrid_only"):
            all_deps.update(mspec.get(bk) or ())
        for bvals in (mspec.get("by_quant") or {}).values():
            all_deps.update(bvals)
    return all_deps


def get_kernel_dep_roles(catalog_data: dict[str, Any]) -> dict[str, str]:
    """Return strict fail-closed `rel_path -> 'numerics' | 'performance' | 'observability'` classification.

    Raises ValueError if `kernel_dep_roles` is missing/invalid, has unknown role keys, duplicate
    entries within a role, overlaps between roles, orphan entries not registered in deps, or leaves
    ANY registered file unclassified.
    """
    all_deps = get_all_registered_dep_files(catalog_data)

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
        if role not in roles:
            if role in _REQUIRED_DEP_ROLES:
                raise ValueError(f"models/catalog.json kernel_dep_roles.{role} must be a list")
            role_sets[role] = set()
            continue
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

    for i, r1 in enumerate(KERNEL_DEP_ROLES):
        for r2 in KERNEL_DEP_ROLES[i + 1 :]:
            overlap = sorted(role_sets[r1] & role_sets[r2])
            if overlap:
                raise ValueError(f"kernel_dep_roles overlap between {r1} and {r2}: {overlap}")

    classified = role_sets["numerics"] | role_sets["performance"] | role_sets["observability"]
    unclassified = sorted(all_deps - classified)
    if unclassified:
        raise ValueError(f"Unclassified kernel_deps file(s) missing from kernel_dep_roles: {unclassified}")

    orphans = sorted(classified - all_deps)
    if orphans:
        raise ValueError(f"Orphan kernel_dep_roles file(s) not registered in kernel_deps: {orphans}")

    role_map: dict[str, str] = {}
    for role in KERNEL_DEP_ROLES:
        for p in sorted(role_sets[role]):
            role_map[p] = role
    return role_map


def _decode_strict_ascii_lf_lines(raw_bytes: bytes, *, label: str) -> list[str]:
    """Validate pure printable ASCII (+ HT/LF only) and split STRICTLY on LF (`\\n`).

    Eliminates Python `str.splitlines()` vs Zig LF-only line-splitting differentials (e.g. U+2028,
    U+2029, U+0085, CR, NEL, BOM, NUL) where a comment/multiline-string continues in Zig but starts
    a new line in Python.
    """
    for idx, b in enumerate(raw_bytes):
        if not (0x20 <= b <= 0x7E or b in (0x09, 0x0A)):
            raise ValueError(
                f"{label}: disallowed non-ASCII or control byte 0x{b:02x} at byte offset {idx} "
                f"(only printable ASCII, TAB, and LF are permitted)"
            )
    text = raw_bytes.decode("ascii")
    if not text:
        return []
    parts = text.split("\n")
    if text.endswith("\n"):
        return [ln + "\n" for ln in parts[:-1]]
    return [ln + "\n" for ln in parts[:-1]] + [parts[-1]]


def validate_observability_files(
    catalog_data: dict[str, Any],
    repo_root: Path = REPO_ROOT,
    *, git_ref: str = "",
) -> list[str]:
    """Strict pinned positive-allowlist guard ensuring `observability`-role files are explicitly
    allowlisted pure-ASCII LF-only metadata files containing ONLY pinned `pub const NAME: []const u8 = "...";` exports."""
    violations: list[str] = []
    try:
        role_map = get_kernel_dep_roles(catalog_data)
    except ValueError as exc:
        return [str(exc)]
    for rel, role in sorted(role_map.items()):
        if role != "observability":
            continue
        p = Path(rel)
        if p.suffix.lower() not in _OBSERVABILITY_ALLOWED_EXTS:
            violations.append(
                f"observability role allows only pure-constant .zig metadata files (got {rel})"
            )
            continue
        if any(rel.startswith(pfx) for pfx in _OBSERVABILITY_FORBIDDEN_PREFIXES):
            violations.append(f"observability role forbids path prefix: {rel}")
            continue
        allowed_names = OBSERVABILITY_ALLOWED_EXPORTS.get(rel)
        if not allowed_names:
            violations.append(
                f"observability file {rel} is not in OBSERVABILITY_ALLOWED_EXPORTS "
                f"({sorted(OBSERVABILITY_ALLOWED_EXPORTS)})"
            )
            continue
        raw_obs = _read_dep_raw_bytes(rel, repo_root, git_ref=git_ref)
        if raw_obs is None:
            violations.append(f"observability file missing or unreadable: {rel}")
            continue
        try:
            obs_lines = _decode_strict_ascii_lf_lines(raw_obs, label=f"observability file {rel}")
        except ValueError as exc:
            violations.append(str(exc))
            continue
        seen_names: set[str] = set()
        for lineno, raw_line in enumerate(obs_lines, start=1):
            stripped = raw_line.strip(" \t\n")
            if not stripped or stripped.startswith("//"):
                continue
            m_const = _OBSERVABILITY_ZIG_STR_CONST_LINE_RE.fullmatch(stripped)
            if not m_const:
                violations.append(
                    f"observability file {rel}:{lineno} violates pinned string-constant allowlist "
                    f"(only `pub const NAME: []const u8 = \"...\";` allowed): {stripped[:80]!r}"
                )
                break
            const_name = m_const.group(1)
            if const_name not in allowed_names:
                violations.append(
                    f"observability file {rel}:{lineno} exports unpinned constant {const_name!r} "
                    f"(allowed for {rel}: {sorted(allowed_names)})"
                )
                break
            if const_name in seen_names:
                violations.append(
                    f"observability file {rel}:{lineno} duplicates pinned constant {const_name!r}"
                )
                break
            seen_names.add(const_name)
        else:
            if not seen_names:
                violations.append(f"observability file {rel} contains no declarations")
    return violations


# Explicit allowlist for pure unit-test fixtures, standalone autotuner/bench tools, and unused legacy
# lab fixtures that are never compiled into or loaded by production inference binaries.
KERNEL_DEP_TEST_ALLOWLIST: frozenset[str] = frozenset({
    "coordinators/common/afd_client_test.zig",
    "proto/afd_protocol_test.zig",
    "metal/kernels/contract_controls.metal",
    "metal/draft_head_q8.metal",  # unused legacy shader (0 references in runtime/build)
    "metal/tune_metal.mm",        # standalone Metal autotuner harness (not inference worker)
    "cuda/tune_kernels.cu",       # standalone CUDA autotuner harness
    "cuda/test_afd_engine.cu",
    "cuda/test_engram_nvme.cpp",
    "cuda/test_ergo_parity.cu",
    "cuda/test_fp8_wire.cpp",
    "cuda/test_prefix_cache.cpp",
    "cuda/test_segment_graph.cpp",
    "cuda/test_afd_model_spec.cpp",
    "cuda/test_tuning_table.cpp",
})


_RUNTIME_ROOTS = ("coordinators", "cuda", "metal", "proto", "patches", "tuning")
_BUILD_INPUTS = ("build.zig", "build.zig.zon", "third_party/TENSORFOLD_PIN",
                 "scripts/bootstrap.sh", "scripts/build_mac.sh", "scripts/build_cuda.sh", "scripts/build_release.sh")
_AUXILIARY_FILES = frozenset()
# These source paths are resolved inside the pinned TensorFold checkout by the CUDA compiler.
_UPSTREAM_INCLUDES = frozenset({
    "experts.cuh", "nvfp4_experts.cu", "../nax.h", "../metal/core/weight_only.h",
    "common/glue_math.cuh", "common/kv_pages.cuh", "common/qmm_frag.cuh",
    "common/fp_pairs.cuh", "minimax_m3.cuh",
})
FINGERPRINT_ALGORITHM = "kernel-sha256-r2.2"

# Embedded by Zig unit tests only. The build's generated source is covered by build.zig.
_TEST_EMBEDS = frozenset({"coordinators/qwen4/fixtures/tiny-dense.json", "coordinators/minimax_m3/config_fixture.json"})


def _runtime_path(rel: str) -> bool:
    p = Path(rel)
    if not p.parts or rel in KERNEL_DEP_TEST_ALLOWLIST | _TEST_EMBEDS | _AUXILIARY_FILES:
        return False
    # A suffix list would silently drop a new include, generator input or binary table.
    return p.parts[0] in _RUNTIME_ROOTS or rel in _BUILD_INPUTS or p.match("scripts/build_*.sh")


def _tree_files(repo_root: Path, git_ref: str, paths: Sequence[str]) -> set[str]:
    """Read only the selected tree. A failed inventory is never an empty inventory."""
    if git_ref:
        result = subprocess.run(["git", "ls-tree", "-r", "-z", git_ref, "--", *paths],
                                cwd=repo_root, capture_output=True, check=True)
        files = set()
        for entry in result.stdout.decode().split("\0"):
            if not entry:
                continue
            meta, name = entry.split("\t", 1)
            if not meta.startswith(("100644 blob ", "100755 blob ")):
                raise ValueError(f"non-regular input in selected tree: {name}")
            files.add(name)
        return files
    if (repo_root / ".git").exists():
        # Keep all tracked paths, including names that now match .gitignore.
        # Ignored, untracked build outputs are not part of a checkout. Explicit
        # source references below still require registration regardless of ignore rules.
        listed = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", *paths],
            cwd=repo_root,
        )
        names = set(listed.decode().split("\0"))
        # Bootstrap globs and runtime tuning discovery also see Git-ignored files.
        for pattern in ("tuning/*.json", "patches/*.patch", "coordinators/*/*.zig", "coordinators/*/*.metal",
                        "coordinators/*/*/*.zig", "coordinators/*/*/*.metal"):
            for entry in repo_root.glob(pattern):
                relative = entry.relative_to(repo_root)
                if not any(part.startswith(".") for part in relative.parts):
                    names.add(relative.as_posix())
        result_paths = set()
        for name in sorted(names):
            if not name:
                continue
            path = repo_root / name
            if path.is_symlink() or path.resolve() != repo_root.resolve() / name:
                raise ValueError(f"redirected input: {name}")
            if path.is_file():
                result_paths.add(name)
        return result_paths
    result_paths = set()
    for name in paths:
        path = repo_root / name
        if path.is_symlink():
            raise ValueError(f"redirected input: {name}")
        if path.is_file():
            result_paths.add(name)
        elif path.is_dir():
            for child in path.rglob("*"):
                rel = child.relative_to(repo_root)
                if child.is_symlink():
                    raise ValueError(f"redirected input: {rel}")
                if child.is_file():
                    result_paths.add(rel.as_posix())
    return result_paths


def _upstream_overlay(rel: str, target: str, kind: str, root: Path, git_ref: str) -> bool:
    """Only overlays copied by bootstrap can resolve imports inside pinned TensorFold."""
    parts = Path(rel).parts
    if parts[:3] == ("coordinators", "deepseek_v41", "overlay") and len(parts) in (4, 5):
        parent = posixpath.join("zig/src/families/deepseek_v41", *parts[3:-1])
    elif len(parts) in (3, 4) and parts[0] == "coordinators" and parts[1] not in ("common", "deepseek_v41"):
        family = "glm" if parts[1] == "glm53_flash" else parts[1]
        parent = posixpath.join("zig/src/families", family, *parts[2:-1])
    else:
        return False
    resolved = posixpath.normpath(posixpath.join(parent, target))
    if kind == "import":
        if not resolved.endswith(".zig") or not resolved.startswith(("zig/src/", "zig/tests/")):
            return False
    elif not resolved.startswith("zig/kernels/"):
        return False
    # Source-only exports lack the submodule, and a Git range must not see a
    # different working tree. In those cases the path is still bound to the pin.
    upstream = root / "third_party/tensorfold"
    return bool(git_ref) or not (upstream / "zig").is_dir() or (upstream / resolved).is_file()


_SDK_INCLUDES = frozenset("""
Foundation/Foundation.h Metal/Metal.h MetalPerformancePrimitives/MetalPerformancePrimitives.h
algorithm arpa/inet.h atomic cctype cerrno chrono climits cmath condition_variable cstddef cstdint
cstdlib cstring cublas_v2.h cuda_bf16.h cuda_fp16.h cuda_fp8.h cuda_runtime.h cuda_runtime_api.h
dirent.h dlfcn.h errno.h fcntl.h fstream functional infiniband/verbs.h libproc.h list math.h memory
metal_simdgroup_matrix metal_stdlib mutex nccl.h netdb.h netinet/in.h netinet/tcp.h poll.h sstream
stdarg.h stdatomic.h stddef.h stdexcept stdint.h stdio.h stdlib.h string string.h sys/mman.h sys/socket.h
sys/stat.h sys/sysctl.h sys/time.h sys/uio.h thread time.h type_traits unistd.h unordered_map vector
""".split())


def _build_inputs(text: str, *, zig: bool) -> set[str]:
    """Inventory literal compiler, linker, overlay and generator inputs, including extensionless files."""
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//" if zig else "#"))
    text = text.replace("$" + "{REPO_ROOT}/", "").replace("$REPO_ROOT/", "")
    if zig:
        text = re.sub(r'\bb\.step\("[^"]*",\s*"[^"]*"\)', "", text)
        text = re.sub(r'\baddIncludePath\(b\.path\("(?:metal|proto)"\)\)', "", text)
    else:
        text = re.sub(r'(?:-I|-d\s+)["\']?coordinators/[\w]+["\']?(?=\s|$)', "", text)
    paths = set()
    for ref in re.findall(r'(?<![\w/.-])((?:\./)?[\w.-]+/[\w/.-]+)(?![\w/.-])', text):
        ref = posixpath.normpath(ref)
        # Generated artifacts, SDK locations, shell substitutions and diagnostic strings.
        if ref.startswith((".build/", "zig-out/", "CPU_MODEL/", "CUDA_SM_ARCH/")) or ref in {
            "third_party/tensorfold/LICENSES", "third_party/tensorfold/THIRD_PARTY_NOTICES.md",
            "lib", "System/Library/Frameworks", "usr/include", "usr/lib", "third_party/tensorfold",
            "Affine8/Affine4", "FP4/FP8/BF16", "MXFP4/NVFP4/FP8/BF16", "RUNPATH/RPATH", "path/hostname",
        }:
            continue
        if (ref.startswith(("coordinators/", "metal/")) and "/" not in ref.split("/", 1)[1]
                and "." not in ref and (f'dirExists(b, "{ref}")' in text or
                                         f'b.path("{ref}")' in text or f'-I{ref}' in text)):
            continue
        paths.add(ref)
    # Inputs in the repository root also lack a directory prefix.
    if zig:
        paths.update(re.findall(r'\bb\.path\("([\w.-]+)"\)', text))
    else:
        paths.update(re.findall(r'(?:^|[\s;&|])(?:source|\.|-include|-imacros|-T|make\s+-f|(?:cp|install)(?:[ \t]+-\w+)*)[ \t]+["\']?([\w.][\w.-]*)(?=["\'\s]|$)', text, re.M))
    return paths


def _common_module_imports(text: str) -> set[str]:
    # Follow named build-module exports even when the family aliases afd_common.
    aliases = set(re.findall(r'\bconst\s+(\w+)\s*=\s*@import\(\s*"afd_common"\s*\)\s*;', text))
    names = re.findall(r'@import\(\s*"afd_common"\s*\)\s*\.\s*(\w+)', text)
    for name in aliases:
        names.extend(re.findall(rf'\b{re.escape(name)}\s*\.\s*(\w+)', text))
    return {f"coordinators/common/{name}.zig" for name in names}


def _check_build_links(raw: bytes, data: dict[str, Any]) -> list[str]:
    """Cross-check the declarative CUDA linker switches against the effective family buckets."""
    families = get_model_deps(data)
    if not families:
        return []
    _, quants = get_kernel_deps(data)
    sections = _cached_build_sections(raw, tuple(sorted(families)), tuple(sorted(quants)))
    failures = []
    for key, body in sections.items():
        if not key.startswith("model:"):
            continue
        family = key.split(":", 1)[1]
        if family not in families:
            continue  # inactive projection, no compiled target
        tokens = [v for i, line in enumerate(body.decode().splitlines(), 1)
                  for kind, v, _ in _lex_zig_line(line, i) if kind != "STR"]
        if "CudaModelSpec" not in tokens:
            continue
        if tokens.count("link_afd_ops") > 1:
            failures.append(f"duplicate build.zig {family}.link_afd_ops")
            continue
        link = "link_afd_ops" in tokens and tokens[tokens.index("link_afd_ops") + 2] == "true"
        registered = "cuda/afd_moe_ops.cu" in families[family]["cuda"]
        if link != registered:
            failures.append(f"build.zig {family}.link_afd_ops={link} disagrees with model_deps.{family}.cuda for cuda/afd_moe_ops.cu")
    # A family can also import the shared fatbin directly, outside a model
    # specification. Resolve its build variable via the directory guard.
    text = re.sub(r'//[^\n]*', '', raw.decode())
    guards = dict(re.findall(r'\bconst\s+has_(\w+)\s*=\s*dirExists\(\s*b\s*,\s*"coordinators/(\w+)"\s*\)', text))
    for match in re.finditer(r'\b(\w+)\s*\.\s*addImport\(\s*"afd_moe_fatbin"\s*,', text):
        module = match.group(1)
        if module == "mod" and re.search(r'if\s*\(\s*spec\.link_afd_ops\s*\)\s*$', text[:match.start()]):
            continue  # checked per CudaModelSpec above
        family = guards.get(module.removesuffix("_mod"))
        if not family:
            failures.append(f"unresolved build.zig afd_moe_fatbin consumer: {module}")
        elif family in families and "cuda/afd_moe_ops.cu" not in families[family]["cuda"]:
            failures.append(f"build.zig direct import requires model_deps.{family}.cuda -> cuda/afd_moe_ops.cu")
    return failures


def _is_tuning_path_binop(expr: ast.expr, arch_var: str, quant_var: str) -> tuple[bool, set[str]]:
    """Match `REPO_ROOT / "tuning" / f"{arch_var}_{quant_var}.json"` (or legacy literal quant)."""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Div):
        return False, set()
    lhs = expr.left
    if not (
        isinstance(lhs, ast.BinOp)
        and isinstance(lhs.op, ast.Div)
        and isinstance(lhs.left, ast.Name)
        and lhs.left.id == "REPO_ROOT"
        and isinstance(lhs.right, ast.Constant)
        and lhs.right.value == "tuning"
    ):
        return False, set()
    rhs = expr.right
    if not isinstance(rhs, ast.JoinedStr):
        return False, set()
    parts: list[str] = []
    for v in rhs.values:
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            parts.append(v.value)
        elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name):
            parts.append("{" + v.value.id + "}")
        else:
            return False, set()
    rendered = "".join(parts)
    if rendered == f"{{{arch_var}}}_{{{quant_var}}}.json":
        return True, set()
    m = re.fullmatch(rf"\{{{re.escape(arch_var)}\}}_(\w+)\.json", rendered)
    if m:
        return False, {m.group(1)}
    return False, set()


def _inspect_serve_cuda_tuning(source: str) -> tuple[set[str], bool, bool, set[str], set[str]]:
    """Inspect cli/serve_cmd.py AST for bound CUDA tuning arches, capability chain, and legacy literals."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"invalid Python syntax in cli/serve_cmd.py: {exc}") from exc

    arches: set[str] = set()
    fallback_arches: set[str] = set()
    sets_tuning_env_bound = False
    bound_cap_chain = False
    hardcoded_formats: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (any(isinstance(t, ast.Name) and t.id == "CUDA_TUNING_ARCHES" for t in targets)
                    and isinstance(node.value, (ast.Tuple, ast.List, ast.Set))):
                for elt in node.value.elts:
                    if (isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                            and re.fullmatch(r"sm_[0-9]+", elt.value)):
                        arches.add(elt.value)

    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name != "run_serve_cmd":
            continue
        # Direct `quant_var = caps.get("cuda_tuning_quant")` binding in run_serve_cmd
        cap_quant_vars: set[str] = set()
        for stmt in ast.walk(fn):
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = stmt.value
                if (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Attribute)
                    and isinstance(val.func.value, ast.Name)
                    and val.func.value.id == "caps"
                    and val.func.attr == "get"
                    and len(val.args) == 1
                    and isinstance(val.args[0], ast.Constant)
                    and val.args[0].value == "cuda_tuning_quant"
                    and not val.keywords
                ):
                    cap_quant_vars.add(stmt.targets[0].id)

        # Look for an `if` block that resolves detected_arch, builds `tuning_cand = REPO_ROOT / "tuning" / ...`,
        # and assigns `env_vars["HYBRIDAFD_TUNING_JSON"] = str(tuning_cand)`.
        for node in ast.walk(fn):
            if not isinstance(node, ast.If):
                continue
            cand_dynamic_vars: set[str] = set()
            cand_legacy_vars: set[str] = set()
            block_fallback_arches: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    tname = sub.targets[0].id
                    if tname == "detected_arch":
                        for c in ast.walk(sub.value):
                            if (isinstance(c, ast.Constant) and isinstance(c.value, str)
                                    and re.fullmatch(r"sm_[0-9]+", c.value)):
                                block_fallback_arches.add(c.value)
                    for qv in cap_quant_vars or {"cuda_tuning_quant"}:
                        is_dyn, legacy_fmts = _is_tuning_path_binop(sub.value, "detected_arch", qv)
                        if is_dyn and qv in cap_quant_vars:
                            cand_dynamic_vars.add(tname)
                        if legacy_fmts:
                            hardcoded_formats.update(legacy_fmts)
                            cand_legacy_vars.add(tname)
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    t = sub.targets[0]
                    if (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "env_vars"
                        and isinstance(t.slice, ast.Constant)
                        and t.slice.value == "HYBRIDAFD_TUNING_JSON"
                        and isinstance(sub.value, ast.Call)
                        and isinstance(sub.value.func, ast.Name)
                        and sub.value.func.id == "str"
                        and len(sub.value.args) == 1
                        and isinstance(sub.value.args[0], ast.Name)
                    ):
                        arg_var = sub.value.args[0].id
                        if arg_var in cand_dynamic_vars:
                            bound_cap_chain = True
                            sets_tuning_env_bound = True
                            fallback_arches.update(block_fallback_arches)
                        elif arg_var in cand_legacy_vars:
                            sets_tuning_env_bound = True
                            fallback_arches.update(block_fallback_arches)

    uses_cap_selector = bound_cap_chain and sets_tuning_env_bound and not hardcoded_formats
    return arches, uses_cap_selector, sets_tuning_env_bound, hardcoded_formats, fallback_arches


def _cuda_table_defaults(
    repo_root: Path,
    git_ref: str,
    catalog_data: dict[str, Any] | None = None,
) -> set[str]:
    """Tie catalog capabilities and both launchers' default CUDA filenames to checked reader tables."""
    cli = _read_dep_raw_bytes("cli/serve_cmd.py", repo_root, git_ref=git_ref)
    entry = _read_dep_raw_bytes("docker/entrypoint.sh", repo_root, git_ref=git_ref)
    if cli is None or entry is None:
        raise ValueError("missing CUDA tuning selector in cli/serve_cmd.py or docker/entrypoint.sh")
    source, shell = cli.decode(), entry.decode()

    data = catalog_data
    if data is None:
        data = _load_catalog_at_git_ref(git_ref, repo_root) if git_ref else load_catalog_data(repo_root=repo_root)
    catalog_formats: set[str] = set()
    if isinstance(data, dict):
        for model in data.get("models") or ():
            if not isinstance(model, dict):
                continue
            caps = model.get("capabilities")
            if isinstance(caps, dict) and caps.get("cuda_tuning_quant") is not None:
                q = caps["cuda_tuning_quant"]
                if not isinstance(q, str) or not re.fullmatch(r"[A-Za-z0-9_]+", q):
                    raise ValueError(
                        f"unrecognized CUDA tuning selection in models/catalog.json for {model.get('slug')}: {q!r}"
                    )
                catalog_formats.add(q)

    arches, uses_cap_selector, sets_tuning_env, hardcoded_formats, fallback_arches = _inspect_serve_cuda_tuning(source)
    docker_formats = set(re.findall(r'\$\{HYBRIDAFD_TUNING_QUANT:-(\w+)\}', shell))
    fallbacks = set(re.findall(r'/tuning/\$\{_sm_arch\}_(\w+)\.json', shell))
    shell_ok = (
        len(docker_formats) == 1
        and docker_formats == fallbacks
        and '/tuning/${_sm_arch}_${_quant_slug}.json' in shell
        and 'export HYBRIDAFD_TUNING_JSON="${_default_tuning}"' in shell
    )

    if catalog_formats:
        if not (uses_cap_selector and shell_ok and catalog_formats == docker_formats):
            raise ValueError(
                "unrecognized or inconsistent CUDA tuning selection in models/catalog.json, cli/serve_cmd.py, and docker/entrypoint.sh"
            )
        formats = catalog_formats
        if not fallback_arches <= arches:
            raise ValueError("unregistered CUDA tuning architecture in launchers")
    else:
        # Backwards-compatible fallback for historical pre-capabilities git refs.
        if not (sets_tuning_env and len(hardcoded_formats) == 1 and hardcoded_formats == docker_formats and shell_ok):
            raise ValueError("unrecognized or inconsistent CUDA tuning selection in cli/serve_cmd.py and docker/entrypoint.sh")
        formats = hardcoded_formats
        if not arches:
            arches = set(re.findall(r'"(sm_[0-9]+)"', source))

    catalog_arches = (
        {str(k) for k in (data.get("cuda_targets") or {}) if re.fullmatch(r"sm_[0-9]+", str(k))}
        if isinstance(data, dict)
        else set()
    )
    if (not {"sm_120", "sm_121"} <= arches
            or not catalog_arches <= arches
            or not set(re.findall(r'"(sm_[0-9]+)"', shell)) <= arches):
        raise ValueError("unregistered CUDA tuning architecture in launchers")
    return {f"tuning/{chip}_{fmt}.json" for chip in arches for fmt in formats}


def runtime_dependency_violations(
    catalog_data: dict[str, Any], repo_root: Path = REPO_ROOT, *, git_ref: str = "",
) -> list[str]:
    """Production and CI share one inventory, including dot directories and direct embedded inputs."""
    registered = get_all_registered_dep_files(catalog_data)
    paths = _tree_files(repo_root, git_ref, (*_RUNTIME_ROOTS, *_BUILD_INPUTS, "scripts"))
    imports: dict[str, set[str]] = {}
    cuda_readers: set[str] = set()
    errors = [f"Orphan kernel/tuning file not registered in models/catalog.json['kernel_deps']: {p}"
              for p in sorted(paths - registered) if _runtime_path(p)]
    for rel in sorted(registered):
        if Path(rel).is_absolute() or ".." in Path(rel).parts or Path(rel).as_posix() != rel:
            errors.append(f"non-canonical dependency path: {rel}")
            continue
        if rel not in paths and _read_dep_raw_bytes(rel, repo_root, git_ref=git_ref) is None:
            errors.append(f"models/catalog.json kernel_deps/model_deps/standalone_deps references missing file: {rel}")
            continue
        if not git_ref and (repo_root / rel).resolve() != repo_root.resolve() / rel:
            errors.append(f"redirected dependency: {rel}")
            continue
        if Path(rel).suffix in {".json", ".patch"} or rel == "third_party/TENSORFOLD_PIN":
            continue
        raw = _read_dep_raw_bytes(rel, repo_root, git_ref=git_ref)
        if raw is None:
            errors.append(f"unreadable dependency: {rel}")
            continue
        if b"\x00" in raw and Path(rel).suffix in {".fatbin", ".cubin", ".metallib", ".air", ".bin"}:
            continue  # Binary input is hashed directly.
        text = raw.decode("utf-8")
        parent = posixpath.dirname(rel)
        if rel == "build.zig" or rel.endswith(".sh"):
            if rel == "build.zig":
                errors.extend(_check_build_links(raw, catalog_data))
            for ref in sorted(_build_inputs(text, zig=rel == "build.zig")):
                if rel == "scripts/build_release.sh" and ref in {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"}:
                    continue  # Copied into the archive after compilation.
                if rel == "build.zig" and (
                    ref == "tests/d26_paged_kv_test.zig" or
                    ("third_party/TENSORFOLD_PIN" in registered and (
                        ref.startswith("third_party/tensorfold/zig/") or f'tf_dep.path("{ref}")' in text))
                ):
                    continue
                # Public projections keep the guarded optional worker build mode
                # byte-identical. Only its absence with no catalog target is valid.
                if (ref == "metal/affine_moe_worker.zig" and ref not in paths
                        and not {"affine4", "affine8"}.intersection(catalog_data["kernel_deps"])):
                    continue
                # Shared build drivers multiplex several independent targets.
                if rel.endswith(".sh") and rel not in _BUILD_INPUTS and ref in registered:
                    imports.setdefault(rel, set()).add(ref)
                if ref not in registered | KERNEL_DEP_TEST_ALLOWLIST and ref != "planner/p2p_probe.cu":
                    errors.append(f"unregistered build dependency: {rel} -> {ref}")
            continue
        if rel.endswith((".cu", ".cuh", ".h", ".cpp")) and re.search(
                r"\bcuda_tuning\s*::\s*(?:init_from_env|get_table)\s*\(", text):
            cuda_readers.add(rel)
        if rel.endswith(".zig"):
            if re.search(r'@import\(\s*"afd_moe_fatbin"\s*\)', text):
                imports.setdefault(rel, set()).add("cuda/afd_moe_ops.cu")
            if rel.startswith("coordinators/"):
                for dst in _common_module_imports(text):
                    if dst not in registered:
                        errors.append(f"unregistered named module: {rel} -> {dst}")
                    imports.setdefault(rel, set()).add(dst)
            for kind, target in re.findall(r'@(embedFile|import)\(\s*"([^"]+)"\s*\)', text):
                dst = posixpath.normpath(posixpath.join(parent, target))
                if kind == "import" and "." not in target:
                    continue  # named build module
                if dst in registered:
                    if (kind == "import" and rel.startswith(("metal/", "coordinators/common/"))
                            and rel != "coordinators/common/common.zig"):
                        # common.zig is a lazy export table. Only named consumers
                        # require the referenced backend in their target scope.
                        imports.setdefault(rel, set()).add(dst)
                    continue
                if dst in _TEST_EMBEDS and kind == "embedFile":
                    continue
                if (dst not in paths and "third_party/TENSORFOLD_PIN" in registered
                        and _upstream_overlay(rel, target, kind, repo_root, git_ref)):
                    continue
                errors.append(f"unregistered runtime dependency: {rel} -> {dst}")
        quoted = re.findall(r'^\s*#\s*(?:include|import)\s*"([^"]+)"', text, re.M)
        angle = re.findall(r'^\s*#\s*(?:include|import)\s*<([^>]+)>', text, re.M)
        angle.extend(re.findall(r'@cInclude\(\s*"([^"]+)"\s*\)', text))
        for ref in quoted + angle:
            search = (parent, "", "cuda", "metal", "coordinators", "proto")
            options = [posixpath.normpath(posixpath.join(directory, ref)) for directory in search]
            dst = next((x for x in options if x in paths or x in registered), None)
            if dst in registered:
                imports.setdefault(rel, set()).add(dst)
                if dst == "cuda/tuning_table.cuh":
                    # Namespace aliases and unqualified calls also consume this table.
                    cuda_readers.add(rel)
            elif dst is None and ref in angle and ref in _SDK_INCLUDES:
                continue
            elif dst or ref not in _UPSTREAM_INCLUDES or "third_party/TENSORFOLD_PIN" not in registered:
                errors.append(f"unregistered include: {rel} -> {ref}")
    defaults: set[str] = set()
    if cuda_readers and catalog_data.get("fingerprint_algorithm"):
        try:
            defaults = _cuda_table_defaults(repo_root, git_ref, catalog_data=catalog_data)
        except ValueError as exc:
            errors.append(str(exc))
    # Check target closure as well as global inventory. A dependency assigned to a
    # different family or backend does not protect the source that actually imports it.
    for model in catalog_data.get("models", ()):
        family, quant = model.get("model_family"), model.get("quant_family")
        if not isinstance(quant, str) or not isinstance(family, str):
            errors.append(f"invalid model_family or quant_family for {model.get('slug')}")
            continue
        if family not in (catalog_data.get("model_deps") or {}) or not quant:
            continue
        modes = EXECUTION_MODES if model.get("standalone_supported") else ("hybrid",)
        for mode in sorted(modes):
            deps, chip_tables = resolve_scoped_dep_files(quant, model_family=family, mode=mode, catalog_data=catalog_data)
            selected = set(deps)
            if mode == "standalone_mac" and any(p.startswith("tuning/sm_") for p in selected):
                errors.append(f"CUDA tuning dependency in {family}/{mode}/{quant} base")
            if mode != "standalone_mac" and cuda_readers & selected:
                for table in sorted(defaults):
                    chip, _ = parse_tuning_table_chip(table)
                    if table not in chip_tables.get(chip, ()):
                        errors.append(f"missing {family}/{mode}/{quant} CUDA tuning dependency: {table}")
            for src in sorted(set(imports) & selected):
                for dst in sorted(imports[src] - selected):
                    if (mode == "standalone_mac" and src == "coordinators/qwen4/cuda_moe_afd.zig"
                            and dst == "coordinators/common/cuda_segment_graph.zig"):
                        # Only the CUDA Moe(C) generic uses graph types. The Metal
                        # entry point imports totalLocalExpertBytes, outside Moe(C).
                        continue
                    errors.append(f"missing {family}/{mode}/{quant} dependency: {src} -> {dst}")
    return errors


def validate_kernel_dep_roles(catalog_data: dict[str, Any]) -> list[str]:
    """Validate bidirectional consistency between registered deps and `kernel_dep_roles`."""
    try:
        get_kernel_dep_roles(catalog_data)
    except ValueError as exc:
        return [str(exc)]
    return []


def _is_valid_build_scope(
    scope: str,
    *,
    valid_model_families: set[str] | frozenset[str] | None = None,
    valid_quants: set[str] | frozenset[str] | None = None,
) -> bool:
    _ = valid_quants  # quant:* scopes are disallowed in build.zig (unused attack surface)
    if scope in _BUILD_EXACT_SCOPES:
        return True
    m = _BUILD_MODEL_SCOPE_RE.fullmatch(scope)
    if not m:
        return False
    name = m.group(1)
    if valid_model_families is not None:
        return name in valid_model_families
    return True


def _lex_zig_line(line: str, lineno: int) -> list[tuple[str, str, int]]:
    """Stateless exact single-line Zig lexer (Zig has no /* */ comments and no multiline \"...\" strings).

    Returns list of `(kind, value, lineno)` where `kind` is one of:
      `PUNC`, `IDENT`, `BUILTIN`, `QIDENT`, `STR`, `CHAR`, `NUM`, `SYM`.
    Braces inside `//` comments, `\\\\` multiline strings, `\"...\"` strings, `'...'` char literals,
    and `@\"...\"` quoted identifiers are NEVER emitted as `PUNC` braces.
    """
    toks: list[tuple[str, str, int]] = []
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break  # line comment to EOL
        if ch == "\\" and i + 1 < n and line[i + 1] == "\\":
            toks.append(("STR", line[i + 2 :].rstrip("\r\n"), lineno))
            break  # multiline string literal to EOL
        if ch == '"':
            j = i + 1
            buf: list[str] = []
            closed = False
            while j < n:
                c = line[j]
                if c == "\\":
                    if j + 1 >= n:
                        raise ValueError(f"build.zig:{lineno}: unterminated escape in string literal")
                    buf.append(line[j : j + 2])
                    j += 2
                    continue
                if c == '"':
                    closed = True
                    j += 1
                    break
                buf.append(c)
                j += 1
            if not closed:
                raise ValueError(f"build.zig:{lineno}: unterminated string literal")
            toks.append(("STR", "".join(buf), lineno))
            i = j
            continue
        if ch == "c" and i + 1 < n and line[i + 1] == '"':
            j = i + 2
            buf = []
            closed = False
            while j < n:
                c = line[j]
                if c == "\\":
                    if j + 1 >= n:
                        raise ValueError(f"build.zig:{lineno}: unterminated escape in c-string literal")
                    buf.append(line[j : j + 2])
                    j += 2
                    continue
                if c == '"':
                    closed = True
                    j += 1
                    break
                buf.append(c)
                j += 1
            if not closed:
                raise ValueError(f"build.zig:{lineno}: unterminated c-string literal")
            toks.append(("STR", "".join(buf), lineno))
            i = j
            continue
        if ch == "'":
            j = i + 1
            closed = False
            while j < n:
                c = line[j]
                if c == "\\":
                    if j + 1 >= n:
                        raise ValueError(f"build.zig:{lineno}: unterminated escape in char literal")
                    j += 2
                    continue
                if c == "'":
                    closed = True
                    j += 1
                    break
                j += 1
            if not closed:
                raise ValueError(f"build.zig:{lineno}: unterminated char literal")
            toks.append(("CHAR", line[i:j], lineno))
            i = j
            continue
        if ch == "@":
            if i + 1 < n and line[i + 1] == '"':
                j = i + 2
                closed = False
                while j < n:
                    c = line[j]
                    if c == "\\":
                        if j + 1 >= n:
                            raise ValueError(f"build.zig:{lineno}: unterminated quoted identifier")
                        j += 2
                        continue
                    if c == '"':
                        closed = True
                        j += 1
                        break
                    j += 1
                if not closed:
                    raise ValueError(f"build.zig:{lineno}: unterminated quoted identifier")
                toks.append(("QIDENT", line[i:j], lineno))
                i = j
                continue
            j = i + 1
            while j < n and (line[j].isalnum() or line[j] == "_"):
                j += 1
            if j == i + 1:
                raise ValueError(f"build.zig:{lineno}: invalid '@' token")
            toks.append(("BUILTIN", line[i:j], lineno))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (line[j].isalnum() or line[j] == "_"):
                j += 1
            toks.append(("IDENT", line[i:j], lineno))
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (line[j].isalnum() or line[j] in "_."):
                j += 1
            toks.append(("NUM", line[i:j], lineno))
            i = j
            continue
        if ch in "{}()[];:,.&=":
            toks.append(("PUNC", ch, lineno))
            i += 1
            continue
        toks.append(("SYM", ch, lineno))
        i += 1
    return toks


def _match_mode_if_opener(branch_prefix_toks: list[tuple[str, str, int]]) -> str | None:
    """Match exact `if (std.mem.eql(u8, mode, "<mode>"))` (optionally preceded by `else`) at depth 1."""
    # Expected suffix: if ( std . mem . eql ( u8 , mode , STR ) )
    pat_kinds_vals: tuple[tuple[str, str | None], ...] = (
        ("IDENT", "if"),
        ("PUNC", "("),
        ("IDENT", "std"),
        ("PUNC", "."),
        ("IDENT", "mem"),
        ("PUNC", "."),
        ("IDENT", "eql"),
        ("PUNC", "("),
        ("IDENT", "u8"),
        ("PUNC", ","),
        ("IDENT", "mode"),
        ("PUNC", ","),
        ("STR", None),
        ("PUNC", ")"),
        ("PUNC", ")"),
    )
    k = len(pat_kinds_vals)
    if len(branch_prefix_toks) < k:
        return None
    tail = branch_prefix_toks[-k:]
    mode_val: str | None = None
    for (tk, tv, _), (pk, pv) in zip(tail, pat_kinds_vals):
        if tk != pk:
            return None
        if pv is not None and tv != pv:
            return None
        if pk == "STR":
            mode_val = tv
    # Ensure the statement immediately before `if` is either start-of-stmt (`;`, `{`, `}`) or `else`
    if len(branch_prefix_toks) > k:
        prev_k, prev_v, _ = branch_prefix_toks[-(k + 1)]
        if not ((prev_k == "IDENT" and prev_v == "else") or (prev_k == "PUNC" and prev_v in (";", "{", "}"))):
            return None
    return mode_val


def _validate_family_rel_path(val: str, fam: str, *, allow_cuda_dir: bool = False, scope: str, lineno: int) -> None:
    norm = val.strip()
    if not norm or norm.startswith("/") or ".." in Path(norm).parts or "\\" in norm:
        raise ValueError(f"build.zig:{lineno}: {scope} contains unsafe path literal {val!r}")
    if allow_cuda_dir and norm == "cuda":
        return
    if norm == f"coordinators/{fam}" or norm.startswith(f"coordinators/{fam}/"):
        return
    raise ValueError(
        f"build.zig:{lineno}: {scope} path literal {val!r} escapes coordinators/{fam}/"
    )


def _validate_cuda_model_spec_scope(fam: str, toks: list[tuple[str, str, int]]) -> None:
    """Strict positive token-grammar parser for top-level `model:<fam>` pure-data `CudaModelSpec` scopes.

    Accepts ONLY:
      `const cuda_spec_<fam>: CudaModelSpec = .{ <allowlisted literal fields> };`
    Rejects ALL functions, variable references, module traversals, string concatenations (`++`),
    builtins (`@...`), foreign paths, and unknown fields.
    """
    scope = f"model:{fam}"
    pos = 0
    n = len(toks)

    def _peek() -> tuple[str, str, int] | None:
        return toks[pos] if pos < n else None

    def _expect(kind: str, val: str | None = None) -> tuple[str, str, int]:
        nonlocal pos
        if pos >= n:
            raise ValueError(f"build.zig: {scope} truncated inside CudaModelSpec literal")
        tk, tv, ln = toks[pos]
        if tk != kind or (val is not None and tv != val):
            want = f"{kind}({val!r})" if val is not None else kind
            raise ValueError(f"build.zig:{ln}: {scope} violates pure-data CudaModelSpec grammar (expected {want}, got {tk} {tv!r})")
        pos += 1
        return tk, tv, ln

    def _parse_bool() -> None:
        tk, tv, ln = _expect("IDENT")
        if tv not in ("true", "false"):
            raise ValueError(f"build.zig:{ln}: {scope} expected bool literal, got {tv!r}")

    def _parse_arch_mode() -> None:
        _expect("PUNC", ".")
        _, tv, ln = _expect("IDENT")
        if tv not in ("sm", "sm_blackwell_a"):
            raise ValueError(f"build.zig:{ln}: {scope} invalid FatbinArchMode .{tv}")

    def _parse_str(*, path_check: str = "") -> str:
        _, tv, ln = _expect("STR")
        if path_check == "family_file":
            _validate_family_rel_path(tv, fam, allow_cuda_dir=False, scope=scope, lineno=ln)
        elif path_check == "include_dir":
            _validate_family_rel_path(tv, fam, allow_cuda_dir=True, scope=scope, lineno=ln)
        elif path_check == "ident":
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tv):
                raise ValueError(f"build.zig:{ln}: {scope} expected safe identifier string, got {tv!r}")
        elif path_check == "filename":
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", tv) or ".." in tv:
                raise ValueError(f"build.zig:{ln}: {scope} expected safe filename string, got {tv!r}")
        elif path_check == "flag":
            if not _CUDA_SPEC_SAFE_FLAG_RE.fullmatch(tv):
                raise ValueError(
                    f"build.zig:{ln}: {scope} compiler flag {tv!r} violates positive flag allowlist "
                    f"(no -I/-include/path flags allowed in narrow model scopes)"
                )
        return tv

    def _parse_str_list(*, path_check: str = "") -> None:
        _expect("PUNC", "&")
        _expect("PUNC", ".")
        _expect("PUNC", "{")
        while True:
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            _parse_str(path_check=path_check)
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == ",":
                _expect("PUNC", ",")
            elif cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            else:
                ln = cur[2] if cur else 0
                raise ValueError(f"build.zig:{ln}: {scope} expected ',' or '}}' in string slice literal")

    def _parse_struct(field_parsers: dict[str, Any]) -> None:
        _expect("PUNC", ".")
        _expect("PUNC", "{")
        seen_fields: set[str] = set()
        while True:
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            _expect("PUNC", ".")
            _, fname, ln = _expect("IDENT")
            if fname not in field_parsers:
                raise ValueError(f"build.zig:{ln}: {scope} uses disallowed CudaModelSpec field '.{fname}'")
            if fname in seen_fields:
                raise ValueError(f"build.zig:{ln}: {scope} duplicates field '.{fname}'")
            seen_fields.add(fname)
            _expect("PUNC", "=")
            field_parsers[fname]()
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == ",":
                _expect("PUNC", ",")
            elif cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            else:
                ln2 = cur[2] if cur else 0
                raise ValueError(f"build.zig:{ln2}: {scope} expected ',' or '}}' in struct literal")

    def _parse_struct_list(field_parsers: dict[str, Any]) -> None:
        _expect("PUNC", "&")
        _expect("PUNC", ".")
        _expect("PUNC", "{")
        while True:
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            _parse_struct(field_parsers)
            cur = _peek()
            if cur and cur[0] == "PUNC" and cur[1] == ",":
                _expect("PUNC", ",")
            elif cur and cur[0] == "PUNC" and cur[1] == "}":
                _expect("PUNC", "}")
                return
            else:
                ln = cur[2] if cur else 0
                raise ValueError(f"build.zig:{ln}: {scope} expected ',' or '}}' in struct slice literal")

    c_source_fields = {
        "file": lambda: _parse_str(path_check="family_file"),
        "flags": lambda: _parse_str_list(path_check="flag"),
    }
    single_fatbin_fields = {
        "import_name": lambda: _parse_str(path_check="ident"),
        "file_name": lambda: _parse_str(path_check="filename"),
        "src": lambda: _parse_str(path_check="family_file"),
        "name": lambda: _parse_str(path_check="ident"),
        "arch_mode": _parse_arch_mode,
        "use_glue_flags": _parse_bool,
        "extra_flags": lambda: _parse_str_list(path_check="flag"),
        "blackwell_extra_flags": lambda: _parse_str_list(path_check="flag"),
    }
    bundle_entry_fields = {
        "aligned_var": lambda: _parse_str(path_check="ident"),
        "pub_const": lambda: _parse_str(path_check="ident"),
        "file_name": lambda: _parse_str(path_check="filename"),
        "src": lambda: _parse_str(path_check="family_file"),
        "name": lambda: _parse_str(path_check="ident"),
        "arch_mode": _parse_arch_mode,
        "use_glue_flags": _parse_bool,
        "extra_flags": lambda: _parse_str_list(path_check="flag"),
        "blackwell_extra_flags": lambda: _parse_str_list(path_check="flag"),
    }
    fatbin_bundle_fields = {
        "import_name": lambda: _parse_str(path_check="ident"),
        "zig_name": lambda: _parse_str(path_check="filename"),
        "entries": lambda: _parse_struct_list(bundle_entry_fields),
        "empty_consts": lambda: _parse_str_list(path_check="ident"),
    }

    def _parse_optional_bundle() -> None:
        cur = _peek()
        if cur and cur[0] == "IDENT" and cur[1] == "null":
            _expect("IDENT", "null")
            return
        _parse_struct(fatbin_bundle_fields)

    top_fields = {
        "link_afd_common": _parse_bool,
        "link_afd_ops": _parse_bool,
        "link_libcpp": _parse_bool,
        "include_paths": lambda: _parse_str_list(path_check="include_dir"),
        "c_sources": lambda: _parse_struct_list(c_source_fields),
        "single_fatbins": lambda: _parse_struct_list(single_fatbin_fields),
        "fatbin_bundle": _parse_optional_bundle,
    }

    _expect("IDENT", "const")
    _expect("IDENT", f"cuda_spec_{fam}")
    _expect("PUNC", ":")
    _expect("IDENT", "CudaModelSpec")
    _expect("PUNC", "=")
    _parse_struct(top_fields)
    _expect("PUNC", ";")
    if pos != n:
        tk, tv, ln = toks[pos]
        raise ValueError(f"build.zig:{ln}: {scope} contains trailing tokens after CudaModelSpec declaration ({tk} {tv!r})")


def extract_build_zig_sections(
    raw_bytes: bytes,
    *,
    valid_model_families: set[str] | frozenset[str] | None = None,
    valid_quants: set[str] | frozenset[str] | None = None,
) -> dict[str, bytes]:
    """Parse `build.zig` into fail-closed scope sections with structural brace-depth & positive-grammar proofs.

    Guarantees (fail-closed `ValueError` on ANY violation):
    1. Every byte outside explicit `// @fingerprint-scope: <scope>` ... `// @end-fingerprint-scope`
       markers (plus canonical scope-boundary markers) belongs to `global` (hashed into EVERY target).
    2. Each scope name may appear AT MOST ONCE (prevents splicing a second scope inside a shared branch).
    3. `quant:*` scopes are unconditionally rejected; every `model:<fam>` must be registered in catalog.
    4. Exact Zig lexical brace-depth tracking (ignoring `//` comments, `\\\\` multiline strings, `\"...\"`,
       `'...'`, `@\"...\"`) proves EVERY scoped block has `min_depth == start_depth == end_depth` (zero
       brace escapes out of `mode == "test"` or exclusive `-Dmode=...` branches).
    5. `test_only` must occupy the entire `if (std.mem.eql(u8, mode, "test")) { ... return; }` branch
       inside `pub fn build`, with zero preceding statements and immediate `return; }` in `global`.
    6. Exclusive mode branches (`mac_server`, `model:deepseek_v41`, `model:ergo`, `cuda_server_shared`,
       plus `mac_worker`/`mac_affine_worker`) must live at `depth == 2` inside their exact `-Dmode=...`
       branch in `pub fn build` and terminate cleanly at the branch's closing `}`.
    7. All other `model:<fam>` scopes must live at top-level `depth == 0` and parse strictly under the
       pure-data `const cuda_spec_<fam>: CudaModelSpec = .{ ... };` positive grammar (zero functions,
       zero `b`/`mod`/`afd_common` variables, zero executable logic, zero foreign coordinator paths).
    """
    all_lines = _decode_strict_ascii_lf_lines(raw_bytes, label="build.zig")
    buckets: dict[str, list[str]] = {"global": []}
    seen_scopes: set[str] = set()
    cur_scope: str | None = None
    cur_start_idx: int = -1
    cur_start_depth: int = 0
    cur_in_build: bool = False
    cur_branch_mode: str | None = None
    cur_branch_had_code: bool = False
    cur_tokens: list[tuple[str, str, int]] = []
    has_markers = False

    depth = 0
    in_pub_fn_build = False
    pending_pub_fn_build = False
    active_build_mode: str | None = None
    active_branch_had_code = False
    depth0_toks: list[tuple[str, str, int]] = []
    depth1_toks: list[tuple[str, str, int]] = []
    # Post-scope global token checks queued when a scope ends:
    # (scope_name, end_lineno, required_next_tokens)
    pending_post_checks: list[tuple[str, int, tuple[tuple[str, str], ...]]] = []
    post_buf: list[tuple[str, str, int]] = []

    def _flush_post_checks(new_tok: tuple[str, str, int]) -> None:
        nonlocal pending_post_checks, post_buf
        if not pending_post_checks:
            return
        post_buf.append(new_tok)
        remaining: list[tuple[str, int, tuple[tuple[str, str], ...]]] = []
        for sc_name, end_ln, req in pending_post_checks:
            idx_chk = len(post_buf) - 1
            if idx_chk < len(req):
                rk, rv = req[idx_chk]
                if new_tok[0] != rk or new_tok[1] != rv:
                    raise ValueError(
                        f"build.zig:{new_tok[2]}: @fingerprint-scope {sc_name!r} (closed at line {end_ln}) "
                        f"must be immediately followed by {[v for _, v in req]} in global scope "
                        f"(got {new_tok[0]} {new_tok[1]!r})"
                    )
            if len(post_buf) < len(req):
                remaining.append((sc_name, end_ln, req))
        pending_post_checks = remaining
        if not pending_post_checks:
            post_buf = []

    for idx, line in enumerate(all_lines):
        lineno = idx + 1
        m_start = _BUILD_SCOPE_START_RE.match(line)
        if m_start:
            if cur_scope is not None:
                raise ValueError(
                    f"build.zig:{lineno}: nested @fingerprint-scope {m_start.group(1)!r} inside active scope {cur_scope!r}"
                )
            scope = m_start.group(1).strip()
            if not _is_valid_build_scope(
                scope,
                valid_model_families=valid_model_families,
                valid_quants=valid_quants,
            ):
                raise ValueError(f"build.zig:{lineno}: unsupported or unregistered @fingerprint-scope {scope!r}")
            if scope in seen_scopes:
                raise ValueError(
                    f"build.zig:{lineno}: duplicate @fingerprint-scope {scope!r} (each scope may appear at most once)"
                )
            # If a previous scope required immediate closing tokens in global, opening a new scope violates it.
            if pending_post_checks:
                sc_prev, end_ln, req = pending_post_checks[0]
                raise ValueError(
                    f"build.zig:{lineno}: @fingerprint-scope {sc_prev!r} (closed at line {end_ln}) "
                    f"must be immediately followed by {[v for _, v in req]} before opening {scope!r}"
                )

            seen_scopes.add(scope)
            cur_scope = scope
            cur_start_idx = idx
            cur_start_depth = depth
            cur_in_build = in_pub_fn_build
            cur_branch_mode = active_build_mode
            cur_branch_had_code = active_branch_had_code
            cur_tokens = []
            has_markers = True
            buckets.setdefault(scope, [])
            # Hash canonical scope boundary into global so adding/moving/splitting ANY marker drifts global!
            buckets["global"].append(f"// @scope-boundary-start:{scope}\n")
            continue

        if _BUILD_SCOPE_END_RE.match(line):
            if cur_scope is None:
                raise ValueError(f"build.zig:{lineno}: unmatched @end-fingerprint-scope")
            if depth != cur_start_depth:
                raise ValueError(
                    f"build.zig:{lineno}: @fingerprint-scope {cur_scope!r} has unbalanced braces "
                    f"(started at depth {cur_start_depth}, ended at depth {depth})"
                )
            # Validate structural placement & content grammar of completed scope
            if cur_scope == "test_only":
                if not (cur_in_build and cur_start_depth == 2 and cur_branch_mode == "test" and not cur_branch_had_code):
                    raise ValueError(
                        f"build.zig:{cur_start_idx + 1}: test_only scope must occupy the entire "
                        f"`if (std.mem.eql(u8, mode, \"test\")) {{ ... return; }}` branch inside pub fn build "
                        f"(got in_build={cur_in_build}, depth={cur_start_depth}, mode={cur_branch_mode!r}, had_prior_code={cur_branch_had_code})"
                    )
                for tk, tv, tln in cur_tokens:
                    if tk == "IDENT" and tv in _BUILD_TEST_ONLY_FORBIDDEN_KEYWORDS:
                        raise ValueError(
                            f"build.zig:{tln}: test_only scope contains forbidden top-level/comptime keyword {tv!r}"
                        )
                pending_post_checks.append(("test_only", lineno, (("IDENT", "return"), ("PUNC", ";"), ("PUNC", "}"))))
                post_buf = []
            elif cur_scope in _BUILD_EXCLUSIVE_BRANCH_MODES:
                req_modes = _BUILD_EXCLUSIVE_BRANCH_MODES[cur_scope]
                if not (cur_in_build and cur_start_depth == 2 and cur_branch_mode in req_modes and not cur_branch_had_code):
                    raise ValueError(
                        f"build.zig:{cur_start_idx + 1}: {cur_scope!r} scope must occupy the entire "
                        f"`mode in {req_modes!r}` branch inside pub fn build "
                        f"(got in_build={cur_in_build}, depth={cur_start_depth}, mode={cur_branch_mode!r}, had_prior_code={cur_branch_had_code})"
                    )
                pending_post_checks.append((cur_scope, lineno, (("PUNC", "}"),)))
                post_buf = []
            elif cur_scope.startswith("model:"):
                fam = cur_scope.split(":", 1)[1]
                if cur_in_build or cur_start_depth != 0:
                    raise ValueError(
                        f"build.zig:{cur_start_idx + 1}: {cur_scope!r} pure-data scope must be at top-level "
                        f"depth 0 outside pub fn build (got in_build={cur_in_build}, depth={cur_start_depth})"
                    )
                _validate_cuda_model_spec_scope(fam, cur_tokens)

            buckets["global"].append(f"// @scope-boundary-end:{cur_scope}\n")
            cur_scope = None
            cur_start_idx = -1
            cur_tokens = []
            continue

        line_toks = _lex_zig_line(line, lineno)
        if cur_scope is None:
            buckets["global"].append(line)
            for tok in line_toks:
                tk, tv, tln = tok
                _flush_post_checks(tok)
                if depth == 0:
                    if tk == "PUNC" and tv == "{":
                        # Check if depth0_toks ends with `pub fn build ( ... ) ...`
                        if pending_pub_fn_build:
                            in_pub_fn_build = True
                            pending_pub_fn_build = False
                            depth1_toks = []
                        depth = 1
                        depth0_toks = []
                        continue
                    if tk == "PUNC" and tv == "}":
                        raise ValueError(f"build.zig:{tln}: unmatched closing '}}' at top level")
                    depth0_toks.append(tok)
                    # Detect `pub fn build (` header at depth 0
                    if len(depth0_toks) >= 4:
                        d4 = depth0_toks[-4:]
                        if (
                            d4[0][0] == "IDENT" and d4[0][1] == "pub"
                            and d4[1][0] == "IDENT" and d4[1][1] == "fn"
                            and d4[2][0] == "IDENT" and d4[2][1] == "build"
                            and d4[3][0] == "PUNC" and d4[3][1] == "("
                        ):
                            pending_pub_fn_build = True
                    if tk == "PUNC" and tv == ";":
                        pending_pub_fn_build = False
                        depth0_toks = []
                elif depth == 1:
                    if tk == "PUNC" and tv == "{":
                        if in_pub_fn_build:
                            active_build_mode = _match_mode_if_opener(depth1_toks)
                            active_branch_had_code = False
                        depth = 2
                        depth1_toks = []
                        continue
                    if tk == "PUNC" and tv == "}":
                        depth = 0
                        in_pub_fn_build = False
                        active_build_mode = None
                        active_branch_had_code = False
                        depth1_toks = []
                        continue
                    if in_pub_fn_build:
                        depth1_toks.append(tok)
                else:
                    # depth >= 2 in global (e.g., preamble inside mac_worker branch or closing `}`)
                    if tk == "PUNC" and tv == "{":
                        if in_pub_fn_build and depth == 2 and active_build_mode is not None:
                            active_branch_had_code = True
                        depth += 1
                    elif tk == "PUNC" and tv == "}":
                        depth -= 1
                        if depth == 1:
                            active_build_mode = None
                            active_branch_had_code = False
                            depth1_toks = [tok]
                    else:
                        if in_pub_fn_build and depth == 2 and active_build_mode is not None:
                            active_branch_had_code = True
        else:
            buckets[cur_scope].append(line)
            for tok in line_toks:
                tk, tv, tln = tok
                cur_tokens.append(tok)
                if tk == "PUNC" and tv == "{":
                    depth += 1
                elif tk == "PUNC" and tv == "}":
                    depth -= 1
                    if depth < cur_start_depth:
                        raise ValueError(
                            f"build.zig:{tln}: @fingerprint-scope {cur_scope!r} escapes its enclosing block "
                            f"(brace depth dropped to {depth} < {cur_start_depth})"
                        )

    if cur_scope is not None:
        raise ValueError(f"build.zig: unclosed @fingerprint-scope {cur_scope!r}")
    if depth != 0:
        raise ValueError(f"build.zig: unbalanced braces at EOF (depth={depth})")
    if pending_post_checks:
        sc_prev, end_ln, req = pending_post_checks[0]
        raise ValueError(
            f"build.zig: @fingerprint-scope {sc_prev!r} (closed at line {end_ln}) reached EOF before {[v for _, v in req]}"
        )

    if not has_markers:
        return {"global": raw_bytes}

    return {sc: "".join(lines).encode("utf-8") for sc, lines in sorted(buckets.items())}


def build_zig_scopes_for_target(
    quant: str,
    *,
    model_family: str | None = None,
    mode: str | None = None,
    catalog_data: dict[str, Any] | None = None,
) -> list[str]:
    """Return sorted deterministic list of `build.zig` sections that govern `(quant, model_family, mode)`."""
    q = normalize_quant(quant)
    model_deps = get_model_deps(catalog_data) if isinstance(catalog_data, dict) else {}
    scopes: set[str] = {"global"}

    if mode == "standalone_mac":
        if model_family != "deepseek_v41":
            scopes.add("mac_server")
        if model_family:
            scopes.add(f"model:{model_family}")
        return sorted(scopes)

    if mode == "standalone_cuda":
        mspec = model_deps.get(model_family or "") or {}
        if mspec.get("uses_cuda_server", True):
            scopes.add("cuda_server_shared")
        if model_family:
            scopes.add(f"model:{model_family}")
        return sorted(scopes)

    if mode == "hybrid":
        if q in ("affine4", "affine8"):
            scopes.add("mac_affine_worker")
        elif q in ("mxfp4", "nvfp4", "fp8", "bf16", "mxfp8"):
            scopes.add("mac_worker")
        mspec = model_deps.get(model_family or "") or {}
        if mspec.get("uses_cuda_server", True):
            scopes.add("cuda_server_shared")
        if model_family:
            scopes.add(f"model:{model_family}")
        return sorted(scopes)

    # Quant-wide aggregate (mode is None): union of all build scopes used by models of this quant
    if q in ("affine4", "affine8"):
        scopes.add("mac_affine_worker")
    elif q in ("mxfp4", "nvfp4", "fp8", "bf16", "mxfp8"):
        scopes.add("mac_worker")
    models = (catalog_data.get("models") or ()) if isinstance(catalog_data, dict) else ()
    matched_fams: set[str] = set()
    any_standalone_mac = False
    any_cuda_srv = False
    for m in models:
        if not isinstance(m, dict):
            continue
        mq = m.get("quant_family")
        if not mq:
            continue
        try:
            if normalize_quant(str(mq)) != q:
                continue
        except ValueError:
            continue
        mfam = str(m.get("model_family") or "").strip()
        if mfam:
            matched_fams.add(mfam)
            mspec = model_deps.get(mfam) or {}
            if mspec.get("uses_cuda_server", True):
                any_cuda_srv = True
        if bool(m.get("standalone_supported", False)):
            any_standalone_mac = True
    if any_standalone_mac:
        scopes.add("mac_server")
    if any_cuda_srv or not matched_fams:
        scopes.add("cuda_server_shared")
    for fam in matched_fams:
        scopes.add(f"model:{fam}")
    return sorted(scopes)


def _diff_build_zig_changed_scopes(
    repo_root: Path,
    *,
    base_ref: str = "",
    head_ref: str = "",
    catalog_data: dict[str, Any] | None = None,
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> set[str] | None:
    """Return set of changed `build.zig` scopes vs base, or `None` to fail closed (affect ALL targets)."""
    valid_fams: set[str] | None = None
    valid_qs: set[str] | None = None
    if isinstance(catalog_data, dict):
        md = get_model_deps(catalog_data)
        if md:
            valid_fams = set(md.keys())
        _, pq = get_kernel_deps(catalog_data)
        if pq:
            valid_qs = set(pq.keys())

    head_bytes = _read_dep_raw_bytes("build.zig", repo_root, git_ref=head_ref, raw_blob_cache=raw_blob_cache)
    if head_bytes is None:
        return None
    try:
        head_secs = extract_build_zig_sections(
            head_bytes,
            valid_model_families=valid_fams,
            valid_quants=valid_qs,
        )
    except ValueError:
        return None

    base_r = base_ref.strip()
    head_r = head_ref.strip()
    if base_r:
        base_bytes = _read_dep_raw_bytes("build.zig", repo_root, git_ref=base_r, raw_blob_cache=raw_blob_cache)
    elif not head_r:
        cand_base = _read_dep_raw_bytes("build.zig", repo_root, git_ref="HEAD", raw_blob_cache=raw_blob_cache)
        base_bytes = cand_base if (cand_base is not None and cand_base != head_bytes) else None
    else:
        base_bytes = None

    if base_bytes is None:
        return None
    try:
        # Base tree may predate newly registered model/quant families; parse without head's catalog filter,
        # while head MUST strictly satisfy head's catalog filter above.
        base_secs = extract_build_zig_sections(base_bytes)
    except ValueError:
        return None

    changed_scopes: set[str] = set()
    for sc in set(base_secs.keys()) | set(head_secs.keys()):
        if base_secs.get(sc, b"") != head_secs.get(sc, b""):
            changed_scopes.add(sc)
    return changed_scopes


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
    if not ref or ref.startswith("-"):
        raise ValueError("git ref must be non-empty and cannot begin with a dash")
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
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
        capture_output=True,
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
    if rel == "build.zig.zon":
        raw = re.sub(rb'\A(\.\{\n    \.name = \.hybridafd,\n    \.version = ")[0-9]+\.[0-9]+\.[0-9]+(",\n)',
                     rb'\1<release>\2', raw, count=1)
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
        capture_output=True,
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
            if blob_cache is not None and (ref, rel) in blob_cache:
                digest = blob_cache[(ref, rel)]
            elif fp.is_file():
                digest = _sha256_bytes(rel, fp.read_bytes())
                if blob_cache is not None:
                    blob_cache[(ref, rel)] = digest
            else:
                digest = "MISSING"
                missing.append(rel)
        file_hashes[rel] = digest
        h.update(f"{rel}:{digest}\n".encode())
    for key, digest in sorted(extra_entries):
        h.update(f"{key}:{digest}\n".encode())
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


def _model_families_for_quant(quant: str, catalog_data: dict[str, Any]) -> list[str]:
    q = normalize_quant(quant)
    fams: set[str] = set()
    for m in catalog_data.get("models") or ():
        if not isinstance(m, dict):
            continue
        mq = m.get("quant_family")
        if not mq:
            continue
        try:
            if normalize_quant(str(mq)) != q:
                continue
        except ValueError:
            continue
        mf = str(m.get("model_family") or "").strip()
        if mf:
            fams.add(mf)
    return sorted(fams)


def _collect_model_dep_files(
    model_family: str,
    quant: str,
    mode: str | None,
    model_deps: dict[str, dict[str, Any]],
) -> list[str]:
    mspec = model_deps.get(model_family)
    if not isinstance(mspec, dict):
        return []
    out: set[str] = set(mspec.get("shared") or ())
    q = normalize_quant(quant)
    by_q = mspec.get("by_quant") or {}
    if q in by_q:
        out.update(by_q[q])
    if mode == "standalone_mac":
        out.update(mspec.get("metal") or ())
    elif mode == "standalone_cuda":
        out.update(mspec.get("cuda") or ())
    elif mode == "hybrid":
        out.update(mspec.get("cuda") or ())
        out.update(mspec.get("hybrid_only") or ())
    else:
        # Quant-wide aggregate includes all modes of the family
        out.update(mspec.get("cuda") or ())
        out.update(mspec.get("metal") or ())
        out.update(mspec.get("hybrid_only") or ())
    return sorted(out)


def resolve_scoped_dep_files(
    quant: str,
    *,
    model_family: str | None = None,
    mode: str | None = None,
    catalog_data: dict[str, Any],
) -> tuple[list[str], dict[str, list[str]]]:
    """Resolve `(base_deps, chip_tuning_map)` for `(quant, model_family, mode)`.

    When `model_deps` is absent (legacy/synthetic catalogs), falls back cleanly to quant-wide
    `partition_quant_deps(shared_wire, per_quant[q])`.
    """
    q = normalize_quant(quant)
    shared_wire, per_quant = get_kernel_deps(catalog_data)
    if q not in per_quant:
        raise ValueError(f"Quant family {q!r} not found in kernel_deps ({sorted(per_quant)})")
    known_quants = sorted(set(QUANT_ALIASES.values()) | set(per_quant.keys()))
    model_deps = get_model_deps(catalog_data)
    standalone_deps = get_standalone_deps(catalog_data)

    if not model_deps:
        return partition_quant_deps(shared_wire, per_quant[q], known_quants=known_quants)

    if mode is not None and mode not in EXECUTION_MODES:
        raise ValueError(f"Unsupported execution mode {mode!r} (expected one of {sorted(EXECUTION_MODES)})")
    if model_family is not None and model_family not in model_deps:
        raise ValueError(f"Unknown model_family {model_family!r} (registered: {sorted(model_deps)})")

    if mode == "standalone_cuda":
        raw_deps: set[str] = set(standalone_deps.get("common") or ()) | set(standalone_deps.get("cuda") or ())
        if model_family:
            raw_deps.update(_collect_model_dep_files(model_family, q, "standalone_cuda", model_deps))
        # A model CUDA bucket may name a table shared with other quantizations.
        # Keep it chip-scoped just like a quant-wide table.
        for rel in per_quant[q]:
            chip, _ = parse_tuning_table_chip(rel, known_quants=known_quants)
            if chip is not None and chip.startswith("sm_"):
                raw_deps.add(rel)
        return partition_quant_deps((), sorted(raw_deps), known_quants=known_quants)

    if mode == "standalone_mac":
        raw_deps = set(standalone_deps.get("common") or ()) | set(standalone_deps.get("mac") or ())
        if model_family:
            raw_deps.update(_collect_model_dep_files(model_family, q, "standalone_mac", model_deps))
        # Standalone Mac only includes Apple (`apple_*`) tuning tables + defaults_<q>.json (never CUDA or hybrid worker)
        chip_map = {}
        for rel in per_quant[q]:
            chip, tq = parse_tuning_table_chip(rel, known_quants=known_quants)
            if chip is not None and chip.startswith("apple_"):
                chip_map.setdefault(chip, set()).add(rel)
            elif chip is None and tq == q and rel.startswith("tuning/defaults_"):
                raw_deps.add(rel)
        return sorted(raw_deps), {c: sorted(ps) for c, ps in sorted(chip_map.items())}

    # Hybrid (specific model_family) or quant-wide aggregate (mode is None)
    combined_q_deps: list[str] = list(per_quant[q])
    if model_family:
        mspec = model_deps[model_family]
        combined_q_deps.extend(_collect_model_dep_files(model_family, q, mode or "hybrid", model_deps))
        for eq in mspec.get("extra_hybrid_quants") or ():
            if eq in per_quant:
                combined_q_deps.extend(per_quant[eq])
    else:
        has_standalone_in_q = any(
            isinstance(m, dict)
            and bool(m.get("standalone_supported", False))
            and str(m.get("quant_family") or "").strip().lower() == q
            for m in (catalog_data.get("models") or ())
        )
        if has_standalone_in_q:
            for sk in ("common", "cuda", "mac"):
                combined_q_deps.extend(standalone_deps.get(sk) or ())
        for fam in _model_families_for_quant(q, catalog_data):
            if fam in model_deps:
                combined_q_deps.extend(_collect_model_dep_files(fam, q, mode, model_deps))
                for eq in model_deps[fam].get("extra_hybrid_quants") or ():
                    if eq in per_quant:
                        combined_q_deps.extend(per_quant[eq])

    return partition_quant_deps(shared_wire, combined_q_deps, known_quants=known_quants)


@lru_cache(maxsize=8)
def _cached_build_sections(raw: bytes, families: tuple[str, ...], quants: tuple[str, ...]) -> dict[str, bytes]:
    return extract_build_zig_sections(raw, valid_model_families=set(families) or None, valid_quants=set(quants) or None)


def _target_dependencies(
    quant: str, remote_quant: str | None, model_family: str | None, mode: str | None,
    catalog_data: dict[str, Any],
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Resolve the same files, chip tables and build sections for hashing and impact analysis."""
    files: set[str] = set()
    tables: dict[str, set[str]] = {}
    scopes: set[str] = set()
    quants = {normalize_quant(quant)}
    if remote_quant is not None:
        quants.add(normalize_quant(remote_quant))
    for q in sorted(quants):
        base, tuning = resolve_scoped_dep_files(
            q, model_family=model_family, mode=mode, catalog_data=catalog_data)
        files.update(base)
        for chip, paths in tuning.items():
            tables.setdefault(chip, set()).update(paths)
        scopes.update(build_zig_scopes_for_target(
            q, model_family=model_family, mode=mode, catalog_data=catalog_data))
    return sorted(files), {chip: sorted(tables[chip]) for chip in sorted(tables)}, sorted(scopes)


def compute_kernel_fingerprint(
    quant: str,
    *,
    remote_quant: str | None = None,
    chips: Sequence[str] | None = None,
    model_family: str | None = None,
    mode: str | None = None,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    generated_specs: Sequence[dict[str, Any]] | None = None,
    git_ref: str = "",
    blob_cache: dict[tuple[str, str], str | None] | None = None,
    raw_blob_cache: dict[tuple[str, str], bytes | None] | None = None,
) -> dict[str, Any]:
    """Compute combined, numerics-only, and performance-only SHA-256 fingerprints for `(quant, model_family, mode, chips)`."""
    ref = git_ref.strip()
    if ref:
        _verify_git_commit_ref(ref, repo_root)
    q = normalize_quant(quant)
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    role_map = get_kernel_dep_roles(data)

    base_deps, chip_tuning, build_scopes = _target_dependencies(
        q, remote_quant, model_family, mode, data)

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
    observability_files = [f for f in dep_files if role_map[f] == "observability"]
    active_dep_files = [f for f in dep_files if role_map[f] != "observability"]
    numerics_files = [f for f in active_dep_files if role_map[f] == "numerics"]
    performance_files = [f for f in active_dep_files if role_map[f] == "performance"]

    # Upgrade #2: replace raw `build.zig` hashing with fail-closed section-scoped digests
    build_zig_entries: list[tuple[str, str]] = []
    build_zig_scopes_used: list[str] = []
    build_zig_missing = False
    if "build.zig" in numerics_files:
        bz_raw = _read_dep_raw_bytes("build.zig", repo_root, git_ref=ref, raw_blob_cache=raw_blob_cache)
        if bz_raw is None:
            build_zig_missing = True
        else:
            md_valid = get_model_deps(data)
            _, pq_valid = get_kernel_deps(data)
            bz_secs = _cached_build_sections(bz_raw, tuple(sorted(md_valid)), tuple(sorted(pq_valid)))
            build_zig_scopes_used = build_scopes
            for sc in build_zig_scopes_used:
                sc_bytes = bz_secs.get(sc, b"")
                build_zig_entries.append((f"build_zig_scope:{sc}", hashlib.sha256(sc_bytes).hexdigest()))
            active_dep_files = [f for f in active_dep_files if f != "build.zig"]
            numerics_files = [f for f in numerics_files if f != "build.zig"]

    spec_num_entries, spec_perf_entries, spec_summaries = _normalize_generated_specs(generated_specs)
    algorithm = data.get("fingerprint_algorithm")
    if algorithm:
        if algorithm != FINGERPRINT_ALGORITHM:
            raise ValueError(f"unsupported fingerprint_algorithm: {algorithm!r}")
        # Advance the catalog revision together with any change to digest semantics.
        spec_num_entries.append(("fingerprint_algorithm", algorithm))
    tuning_num_entries: list[tuple[str, str]] = []
    for rel in sorted(f for f in performance_files if _is_tuning_json_path(f)):
        raw = _read_dep_raw_bytes(rel, repo_root, git_ref=ref, raw_blob_cache=raw_blob_cache)
        tuning_num_entries.append((f"tuning_numerics:{rel}", _tuning_numerics_digest(rel, raw)))

    full_hex, file_hashes, missing = _hash_dep_files(
        active_dep_files,
        repo_root,
        extra_entries=[*build_zig_entries, *spec_num_entries, *spec_perf_entries],
        git_ref=ref,
        blob_cache=blob_cache,
    )
    num_hex, _, _ = _hash_dep_files(
        numerics_files,
        repo_root,
        extra_entries=[*build_zig_entries, *spec_num_entries, *tuning_num_entries],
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
    if build_zig_entries:
        bz_h = hashlib.sha256()
        for k, d in sorted(build_zig_entries):
            bz_h.update(f"{k}:{d}\n".encode())
        file_hashes["build.zig"] = bz_h.hexdigest()
    elif build_zig_missing and "build.zig" not in missing:
        missing.append("build.zig")

    out: dict[str, Any] = {
        "quant": q,
        "model_family": model_family,
        "mode": mode,
        "fingerprint": full_hex,
        "short_fingerprint": full_hex[:16],
        "numerics_fingerprint": num_hex,
        "short_numerics_fingerprint": num_hex[:16],
        "performance_fingerprint": perf_hex,
        "short_performance_fingerprint": perf_hex[:16],
        "dep_count": len(active_dep_files) + (1 if build_zig_entries else 0),
        "numerics_dep_count": len(numerics_files) + (1 if build_zig_entries else 0),
        "performance_dep_count": len(performance_files),
        "observability_dep_count": len(observability_files),
        "numerics_files": sorted(numerics_files + (["build.zig"] if build_zig_entries else [])),
        "performance_files": performance_files,
        "observability_files": observability_files,
        "build_zig_scopes": build_zig_scopes_used,
        "fingerprint_algorithm": algorithm,
        "missing_files": sorted(set(missing)),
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
    git_ref: str = "",
) -> dict[str, dict[str, Any]]:
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    _, per_quant = get_kernel_deps(data)
    blob_cache = {}
    raw_cache = {}
    def compute(q, **kwargs):
        return compute_kernel_fingerprint(q, repo_root=repo_root, catalog_data=data, git_ref=git_ref,
                                          blob_cache=blob_cache, raw_blob_cache=raw_cache, **kwargs)

    result: dict[str, dict[str, Any]] = {}
    for q in sorted(per_quant):
        base = compute(q)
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
            for cfp in (compute(q, chips=[chip]),)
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


def infer_receipt_remote_quant_family_from_obj(receipt: dict[str, Any]) -> str | None:
    """Only explicit metadata can add a worker quant to a receipt's scope."""
    topology = receipt.get("topology")
    model = topology.get("model") if isinstance(topology, dict) else None
    sources = (model, receipt.get("model"), receipt, receipt.get("provenance"))
    remote = set()
    for source in sources:
        if isinstance(source, dict) and "remote_quant_family" in source:
            value = source["remote_quant_family"]
            if not isinstance(value, str) or value not in QUANT_ALIASES.values():
                raise ValueError(f"Invalid remote_quant_family: {value!r}")
            remote.add(value)
    if not remote:
        return None
    if len(remote) != 1:
        raise ValueError("Conflicting remote_quant_family values")
    worker = remote.pop()
    return None if worker == infer_receipt_quant_family_from_obj(receipt) else worker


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


def _is_valid_fp_hex(val: str | None) -> bool:
    """Return True iff `val` is a valid canonical 16-hex short or 64-hex full SHA-256 fingerprint."""
    if not isinstance(val, str):
        return False
    c = val.strip().lower()
    return len(c) in (16, 64) and bool(_HEX_RE.fullmatch(c))


def _fp_matches(cand: str | None, exp_full: str, exp_short: str) -> bool:
    """Strictly match a candidate fingerprint against canonical 64-hex full or 16-hex short digest."""
    if not _is_valid_fp_hex(cand) or not exp_full:
        return False
    c, ef, es = str(cand).strip().lower(), exp_full.strip().lower(), exp_short.strip().lower()
    return c == ef or c == es


def infer_receipt_mode_from_obj(obj: dict[str, Any]) -> str | None:
    """Infer execution mode (`hybrid` | `standalone_cuda` | `standalone_mac`), failing closed on ambiguity."""
    if not isinstance(obj, dict):
        return None
    schema = str(obj.get("schema") or "").strip()
    rig = obj.get("rig") if isinstance(obj.get("rig"), dict) else {}
    rig_mode = str(rig.get("mode") or "").strip().lower()
    is_standalone = (schema == "hybridafd.standalone_baseline.v1") or (
        rig_mode in ("standalone", "standalone_cuda", "standalone_mac")
    )
    if not is_standalone:
        return "hybrid"

    chips = infer_receipt_chips(obj)
    has_cuda = any(c.startswith("sm_") for c in chips)
    has_mac = any(c.startswith("apple_") for c in chips)
    if has_cuda and has_mac:
        return None  # ambiguous standalone claiming both CUDA and Apple Silicon
    if rig_mode == "standalone_cuda":
        return None if has_mac else "standalone_cuda"
    if rig_mode == "standalone_mac":
        return None if has_cuda else "standalone_mac"
    if has_cuda and not has_mac:
        return "standalone_cuda"
    if has_mac and not has_cuda:
        return "standalone_mac"

    kinds: set[str] = set()
    for container in (rig, obj.get("topology") if isinstance(obj.get("topology"), dict) else {}, (obj.get("metrics") or {}).get("memory") if isinstance(obj.get("metrics"), dict) else {}):
        if isinstance(container, dict):
            for nd in container.get("nodes") or ():
                if isinstance(nd, dict) and nd.get("kind"):
                    kinds.add(str(nd["kind"]).strip().lower())
    if kinds == {"cuda"}:
        return "standalone_cuda"
    if kinds == {"metal"}:
        return "standalone_mac"
    return None


def infer_receipt_topology_class(
    obj: dict[str, Any],
    *,
    mode: str | None = None,
    filename: str = "",
) -> str:
    """Classify host topology for Class E clearance (`standalone` | `single_mac` | `ep2_rdma`).

    Separates single-Mac TCP rigs from dual-Mac TB5 RDMA EP=2 rigs so a 1-Mac run can never
    falsely clear an EP=2 RDMA receipt (which exercises `ep_rdma.zig` / `tb5_rdma.c` / TP=2).
    Checks integer/string `ep_world`, counted Metal/Apple nodes in `topology.nodes` &
    `metrics.memory.nodes`, and fabric/title/filename markers.
    """
    if mode and mode != "hybrid":
        return "standalone"
    if not isinstance(obj, dict):
        return "single_mac"
    cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}
    topo = obj.get("topology") if isinstance(obj.get("topology"), dict) else {}
    for raw_ep in (cfg.get("ep_world"), topo.get("ep_world"), obj.get("ep_world")):
        if isinstance(raw_ep, bool) or raw_ep is None:
            continue
        if isinstance(raw_ep, int) and raw_ep >= 2:
            return "ep2_rdma"
        if isinstance(raw_ep, str) and raw_ep.strip().isascii() and raw_ep.strip().isdigit() and int(raw_ep.strip()) >= 2:
            return "ep2_rdma"
    # Count distinct Metal/Apple worker nodes in topology.nodes and metrics.memory.nodes
    metrics_obj = obj.get("metrics") if isinstance(obj.get("metrics"), dict) else None
    mem_obj = metrics_obj.get("memory") if isinstance(metrics_obj, dict) else None
    mem_nodes = mem_obj.get("nodes") if isinstance(mem_obj, dict) else None
    for node_list in (topo.get("nodes"), mem_nodes):
        if isinstance(node_list, list):
            metal_nodes = 0
            for nd in node_list:
                if not isinstance(nd, dict):
                    continue
                kind_s = str(nd.get("kind") or nd.get("role") or nd.get("backend") or "").strip().lower()
                dev_s = str(nd.get("device") or nd.get("chip") or nd.get("name") or "").strip().lower()
                if kind_s in ("metal", "mac", "apple", "worker") or "apple" in dev_s or "m4 " in dev_s or "m5 " in dev_s:
                    cnt = nd.get("count")
                    metal_nodes += cnt if (isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0) else 1
            if metal_nodes >= 2:
                return "ep2_rdma"
    parts = " ".join(
        str(v).lower()
        for v in (
            obj.get("id"),
            obj.get("title"),
            filename,
            cfg.get("fabric"),
            topo.get("fabric"),
        )
        if isinstance(v, str) and v.strip()
    )
    if any(tok in parts for tok in ("rdma", "2mac", "2xstudio", "2xm5", "ep=2", "ep2")):
        return "ep2_rdma"
    return "single_mac"


def infer_receipt_model_slug_from_obj(
    obj: dict[str, Any],
    catalog_models: Sequence[dict[str, Any]] = (),
    *,
    filename: str = "",
    receipt_rel: str = "",
) -> str | None:
    """Infer authoritative catalog model `slug` for a receipt/baseline, failing closed on any
    contradiction between `measured_receipts` registry and self-asserted receipt slugs."""
    if not isinstance(obj, dict) or "net_probe" in filename.lower():
        return None
    topo_m = (obj.get("topology") or {}).get("model") if isinstance(obj.get("topology"), dict) else {}
    if not isinstance(topo_m, dict):
        topo_m = {}
    top_m = obj.get("model") if isinstance(obj.get("model"), dict) else {}
    cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}

    norm_rel = receipt_rel.strip().replace("\\", "/").lstrip("./")
    slugs = {
        str(v).strip().lower()
        for v in (obj.get("model_slug"), top_m.get("slug"), top_m.get("hf_repo"), cfg.get("model_slug"), topo_m.get("slug"), topo_m.get("id"))
        if isinstance(v, str) and v.strip()
    }
    reg_slugs: set[str] = set()
    self_slugs: set[str] = set()
    for m in catalog_models:
        if not isinstance(m, dict):
            continue
        mslug = str(m.get("slug") or "").strip().lower()
        if not mslug:
            continue
        reg_set = {str(r).strip().replace("\\", "/").lstrip("./") for r in (m.get("measured_receipts") or [])}
        if norm_rel and norm_rel in reg_set:
            reg_slugs.add(mslug)
        up_repo = str(m.get("upstream_repo") or "").strip().lower()
        if mslug in slugs or (up_repo and up_repo in slugs):
            self_slugs.add(mslug)

    if len(reg_slugs) > 1 or len(self_slugs) > 1:
        return None  # ambiguous multi-model match
    if reg_slugs and self_slugs and reg_slugs != self_slugs:
        return None  # fail closed: receipt self-asserted slug contradicts measured_receipts registry
    if reg_slugs:
        return next(iter(reg_slugs))
    if self_slugs:
        return next(iter(self_slugs))

    parts = [
        str(v).lower()
        for v in (
            obj.get("id"),
            obj.get("title"),
            topo_m.get("name"),
            topo_m.get("id"),
            top_m.get("name"),
            cfg.get("model"),
            cfg.get("model_slug"),
            cfg.get("model_id"),
            filename,
        )
        if isinstance(v, str) and v.strip()
    ]
    joined = " ".join(parts)
    # Match longest catalog slug or slug prefix deterministically
    candidates: list[tuple[int, str]] = []
    for m in catalog_models:
        if not isinstance(m, dict):
            continue
        mslug = str(m.get("slug") or "").strip().lower()
        if not mslug:
            continue
        forms = [mslug, mslug.replace("-", "_")]
        # Also handle common shortened stem without quant suffix (e.g. inkling2_mini, inkling2_small, nemotron3_super)
        qf_tok = str(m.get("quant_family") or "").strip().lower()
        stem = mslug[: -(len(qf_tok) + 1)] if (qf_tok and mslug.endswith(f"-{qf_tok}")) else re.sub(r"-(?:nvfp4|mxfp4|fp8|bf16|q4|q8)$", "", mslug)
        if stem and stem != mslug:
            forms.extend([stem, stem.replace("-", "_")])
        for form in forms:
            if form and form in joined:
                candidates.append((len(form), mslug))
    if candidates:
        candidates.sort(key=lambda x: (-x[0], x[1]))
        top_len = candidates[0][0]
        top_slugs = {s for ln, s in candidates if ln == top_len}
        if len(top_slugs) > 1:
            return None  # ambiguous tie between distinct catalog slugs
        return candidates[0][1]
    return None


def infer_receipt_model_family_from_obj(
    obj: dict[str, Any],
    catalog_models: Sequence[dict[str, Any]] = (),
    *,
    model_deps: dict[str, Any] | None = None,
    filename: str = "",
    receipt_rel: str = "",
) -> str | None:
    """Infer canonical `model_family` registered in `model_deps`, prioritizing authoritative catalog
    matches over receipt self-assertions and failing closed on ANY contradiction or ambiguity."""
    if not isinstance(obj, dict) or "net_probe" in filename.lower():
        return None
    known_fams = set(model_deps.keys()) if isinstance(model_deps, dict) else set()
    topo_m = (obj.get("topology") or {}).get("model") if isinstance(obj.get("topology"), dict) else {}
    if not isinstance(topo_m, dict):
        topo_m = {}
    top_m = obj.get("model") if isinstance(obj.get("model"), dict) else {}
    cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}

    explicit_fams: list[str] = []
    for raw_mf in (obj.get("model_family"), topo_m.get("model_family"), top_m.get("model_family"), cfg.get("model_family")):
        if isinstance(raw_mf, str) and raw_mf.strip():
            explicit_fams.append(raw_mf.strip().lower())
    if len(set(explicit_fams)) > 1:
        return None  # contradictory explicit model_family fields inside receipt
    explicit_mf = explicit_fams[0] if explicit_fams else None

    # 1. Authoritative catalog match checked SEPARATELY for measured_receipts vs self-asserted slugs!
    norm_rel = receipt_rel.strip().replace("\\", "/").lstrip("./")
    slugs = {
        str(v).strip().lower()
        for v in (obj.get("model_slug"), top_m.get("slug"), top_m.get("hf_repo"), cfg.get("model_slug"), topo_m.get("slug"), topo_m.get("id"))
        if isinstance(v, str) and v.strip()
    }
    reg_fams: set[str] = set()
    self_fams: set[str] = set()
    for m in catalog_models:
        if not isinstance(m, dict):
            continue
        mf = str(m.get("model_family") or "").strip().lower()
        if not mf or (known_fams and mf not in known_fams):
            continue
        reg_set = {str(r).strip().replace("\\", "/").lstrip("./") for r in (m.get("measured_receipts") or [])}
        if norm_rel and norm_rel in reg_set:
            reg_fams.add(mf)
        mslug = str(m.get("slug") or "").strip().lower()
        up_repo = str(m.get("upstream_repo") or "").strip().lower()
        if (mslug and mslug in slugs) or (up_repo and up_repo in slugs):
            self_fams.add(mf)

    if len(reg_fams) > 1 or len(self_fams) > 1:
        return None  # ambiguous multi-family match
    if reg_fams and self_fams and reg_fams != self_fams:
        return None  # fail closed: receipt self-asserted slug contradicts measured_receipts registry!
    catalog_mf: str | None = next(iter(reg_fams)) if reg_fams else (next(iter(self_fams)) if self_fams else None)

    if catalog_mf is not None:
        if explicit_mf is not None and explicit_mf != catalog_mf:
            return None  # fail closed: receipt explicit model_family contradicts catalog slug/registry
        return catalog_mf

    # 2. Explicit receipt model_family (when no authoritative catalog entry matched)
    if explicit_mf is not None:
        if not known_fams or explicit_mf in known_fams:
            return explicit_mf
        return None

    # 3. Deterministic text/filename matching against known catalog slugs and canonical family aliases
    parts = [
        str(v).lower()
        for v in (
            obj.get("id"),
            obj.get("title"),
            topo_m.get("name"),
            topo_m.get("id"),
            top_m.get("name"),
            cfg.get("model"),
            cfg.get("model_slug"),
            cfg.get("model_id"),
            filename,
        )
        if isinstance(v, str) and v.strip()
    ]
    joined = " ".join(parts)
    for m in catalog_models:
        if not isinstance(m, dict):
            continue
        slug = str(m.get("slug") or "").lower()
        mf = str(m.get("model_family") or "").strip().lower()
        if slug and mf and (slug in joined or slug.replace("-", "_") in joined):
            if not known_fams or mf in known_fams:
                return mf

    for tokens, fam in (
        (("ergo",), "ergo"),
        (("deepseek", "dsv41", "hybrid_afd_v1", "hybrid_afd_v2", "opt_v3_exact"), "deepseek_v41"),
        (("hy4", "hunyuan"), "hy4_flash"),
        (("inkling2", "inkling-2"), "inkling2"),
        (("minimax_m3", "minimax-m3", "mm3"), "minimax_m3"),
        (("nemotron",), "nemotron"),
        (("qwen4", "qwen-4"), "qwen4"),
    ):
        if any(tok in joined for tok in tokens):
            if not known_fams or fam in known_fams:
                return fam
    for fam in sorted(known_fams):
        fam_variants = {fam, fam.replace("_", "-"), fam.replace("_", "")}
        if any(v and v in joined for v in fam_variants):
            return fam
    return None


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
    model_deps = get_model_deps(data)
    quant = infer_receipt_quant_family_from_obj(receipt_obj, data.get("models") or (), filename=filename, receipt_rel=receipt_rel)
    chips = infer_receipt_chips(receipt_obj)
    mode = infer_receipt_mode_from_obj(receipt_obj) if model_deps else None
    topology_class = infer_receipt_topology_class(receipt_obj, mode=mode, filename=filename)
    model_family = (
        infer_receipt_model_family_from_obj(
            receipt_obj,
            data.get("models") or (),
            model_deps=model_deps,
            filename=filename,
            receipt_rel=receipt_rel,
        )
        if model_deps
        else None
    )
    model_slug = infer_receipt_model_slug_from_obj(
        receipt_obj,
        data.get("models") or (),
        filename=filename,
        receipt_rel=receipt_rel,
    )
    empty_split = {
        "model_slug": model_slug,
        "topology_class": topology_class,
        "numerics_fingerprint": "",
        "short_numerics_fingerprint": "",
        "performance_fingerprint": "",
        "short_performance_fingerprint": "",
        "base_numerics_fingerprint": "",
        "base_performance_fingerprint": "",
        "performance_files": [],
    }
    if not quant or quant not in per_quant:
        return {
            "quant": quant,
            "model_family": model_family,
            "mode": mode,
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
    if model_deps and not mode:
        return {
            "quant": quant,
            "model_family": model_family,
            "mode": mode,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": "",
            "base_short_fingerprint": "",
            **empty_split,
            "tuning_files": [],
            "error": "cannot infer execution mode (hybrid | standalone_cuda | standalone_mac); refusing silent fallback",
            "status_hint": "uninferable_mode",
        }
    if model_deps and not model_family:
        return {
            "quant": quant,
            "model_family": None,
            "mode": mode,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": "",
            "base_short_fingerprint": "",
            **empty_split,
            "tuning_files": [],
            "error": f"cannot infer model_family for quant {quant!r} (registered: {sorted(model_deps)}); refusing silent fallback",
            "status_hint": "uninferable_model_family",
        }
    if model_deps and not model_slug:
        return {
            "quant": quant,
            "model_family": model_family,
            "mode": mode,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": "",
            "base_short_fingerprint": "",
            **empty_split,
            "tuning_files": [],
            "error": (
                f"cannot infer authoritative model_slug for family {model_family!r} "
                f"(missing or contradictory registry/self-asserted slug); refusing silent fallback"
            ),
            "status_hint": "uninferable_model_slug",
        }
    if model_deps and model_slug and model_family:
        slug_cat_fams = {
            str(m.get("model_family") or "").strip().lower()
            for m in (data.get("models") or ())
            if isinstance(m, dict) and str(m.get("slug") or "").strip().lower() == model_slug and m.get("model_family")
        }
        if slug_cat_fams and model_family not in slug_cat_fams:
            return {
                "quant": quant,
                "model_family": None,
                "mode": mode,
                "chips": chips,
                "matched_chips": [],
                "fingerprint": "",
                "short_fingerprint": "",
                "base_fingerprint": "",
                "base_short_fingerprint": "",
                **empty_split,
                "tuning_files": [],
                "error": (
                    f"inferred model_slug {model_slug!r} belongs to catalog family {sorted(slug_cat_fams)}, "
                    f"contradicting inferred model_family {model_family!r}"
                ),
                "status_hint": "uninferable_model_family",
            }
    try:
        remote_quant = infer_receipt_remote_quant_family_from_obj(receipt_obj)
        base = compute_kernel_fingerprint(
            quant,
            remote_quant=remote_quant,
            chips=None,
            model_family=model_family,
            mode=mode,
            repo_root=repo_root,
            catalog_data=data,
        )
    except ValueError as exc:
        return {
            "quant": quant,
            "model_family": model_family,
            "mode": mode,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": "",
            "base_short_fingerprint": "",
            **empty_split,
            "tuning_files": [],
            "error": str(exc),
            "status_hint": "invalid_build_zig" if "build.zig" in str(exc) else "invalid_fingerprint_spec",
        }
    chip_tuning = base.get("chip_tuning_files") or {}
    if chip_tuning and not chips:
        return {
            "quant": quant,
            "model_family": model_family,
            "model_slug": model_slug,
            "mode": mode,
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
            "performance_files": [],
            "tuning_files": [],
            "error": (
                f"cannot infer hardware chip(s) for quant {quant!r}, which has per-chip tuning tables "
                f"({', '.join(sorted(chip_tuning))}); refusing silent base-fingerprint fallback"
            ),
            "status_hint": "uninferable_chip",
        }
    try:
        scoped = compute_kernel_fingerprint(
            quant,
            remote_quant=remote_quant,
            chips=chips,
            model_family=model_family,
            mode=mode,
            repo_root=repo_root,
            catalog_data=data,
        )
    except ValueError as exc:
        return {
            "quant": quant,
            "model_family": model_family,
            "mode": mode,
            "chips": chips,
            "matched_chips": [],
            "fingerprint": "",
            "short_fingerprint": "",
            "base_fingerprint": base["fingerprint"],
            "base_short_fingerprint": base["short_fingerprint"],
            **empty_split,
            "tuning_files": [],
            "error": str(exc),
            "status_hint": "invalid_build_zig" if "build.zig" in str(exc) else "invalid_fingerprint_spec",
        }
    return {
        "quant": quant,
        "model_family": model_family,
        "model_slug": model_slug,
        "mode": mode,
        "topology_class": topology_class,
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
        "performance_files": list(scoped.get("performance_files") or []),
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
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        doc = _loads_reject_duplicate_keys(proc.stdout)
    except ValueError:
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
        capture_output=True,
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
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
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
        "model_family": exp.get("model_family"),
        "model_slug": exp.get("model_slug"),
        "mode": exp.get("mode"),
        "topology_class": exp.get("topology_class"),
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
        "performance_files": list(exp.get("performance_files") or []),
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

    scope_parts = [str(exp["quant"])]
    if exp.get("model_family"):
        scope_parts.append(str(exp["model_family"]))
    if exp.get("mode"):
        scope_parts.append(str(exp["mode"]))
    scope_lbl = f"{'/'.join(scope_parts)} ({','.join(exp['matched_chips']) or 'base'})"

    if has_split:
        # P2-2: Reject malformed/non-hex stamps BEFORE classifying performance_only_drift
        bad_stamps: list[str] = []
        if not _is_valid_fp_hex(recorded_num):
            bad_stamps.append(f"numerics_fingerprint={recorded_num!r}")
        if not _is_valid_fp_hex(recorded_perf):
            bad_stamps.append(f"performance_fingerprint={recorded_perf!r}")
        if recorded is not None and not _is_valid_fp_hex(recorded):
            bad_stamps.append(f"kernel_fingerprint={recorded!r}")
        if bad_stamps:
            return {
                **base_res,
                "ok": False,
                "status": "invalid_fingerprint",
                "error": f"malformed non-hex fingerprint stamp(s): {', '.join(bad_stamps)}",
            }
        num_ok = _fp_matches(recorded_num, exp["numerics_fingerprint"], exp["short_numerics_fingerprint"])
        perf_ok = _fp_matches(recorded_perf, exp["performance_fingerprint"], exp["short_performance_fingerprint"])
        # P2-3: Self-attested reverified stamps NEVER substitute for recorded kernel_fingerprint
        comb_ok = _fp_matches(recorded, exp["fingerprint"], exp["short_fingerprint"])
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
                    f"combined kernel_fingerprint ({recorded}) matches {scope_lbl}, "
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

    # Legacy receipt (combined kernel_fingerprint only — NEVER trusts self-attested git_commit or reverified stamp to waive recert!)
    if recorded is not None and not _is_valid_fp_hex(recorded):
        return {
            **base_res,
            "ok": False,
            "status": "invalid_fingerprint",
            "error": f"malformed non-hex kernel_fingerprint={recorded!r}",
        }
    is_fresh = _fp_matches(recorded, exp["fingerprint"], exp["short_fingerprint"])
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


def model_has_own_performance_deps(
    model_family: str | None,
    mode: str | None,
    catalog_data: dict[str, Any],
    role_map: dict[str, str],
) -> bool:
    """Return True iff `model_deps[model_family]` owns any `performance`-role file active in `mode`."""
    if not model_family:
        return False
    model_deps = get_model_deps(catalog_data)
    mspec = model_deps.get(model_family)
    if not isinstance(mspec, dict):
        return False
    files: set[str] = set(mspec.get("shared") or ())
    for qfiles in (mspec.get("by_quant") or {}).values():
        files.update(qfiles)
    if mode == "standalone_mac":
        files.update(mspec.get("metal") or ())
    elif mode == "standalone_cuda":
        files.update(mspec.get("cuda") or ())
    else:
        files.update(mspec.get("cuda") or ())
        files.update(mspec.get("hybrid_only") or ())
    return any(role_map.get(f) == "performance" for f in files)


def compute_tier1_clearance_key(
    ver: dict[str, Any],
    catalog_data: dict[str, Any],
    role_map: dict[str, str],
) -> tuple[str, str, str, tuple[str, ...], str, str, str]:
    """Compute canonical Class E clearance key `(quant, mode, engine_class, chips_tuple, family_scope, slug_scope, topology_class)`.

    - `mode` (`hybrid` | `standalone_cuda` | `standalone_mac`) prevents standalone from clearing hybrid or vice versa.
    - `engine_class` (`zig` | `cabi`) prevents a C-ABI coordinator from clearing a Zig coordinator or vice versa.
    - When `model_deps` is active, BOTH `family_scope` AND `slug_scope` are pinned strictly to the
      receipt's `(model_family, model_slug)` — ZERO cross-family wildcard clearance, ZERO cross-shape
      clearance, and ZERO fallback from missing `model_slug` to `model_family` (missing maps to `"__unscoped__"`
      which can NEVER clear or be cleared).
    - `topology_class` (`standalone` | `single_mac` | `ep2_rdma`) separates single-Mac TCP rigs from
      dual-Mac TB5 RDMA EP=2 rigs so a 1-Mac run can never falsely clear an EP=2 RDMA anchor/receipt.
    - On legacy/synthetic catalogs without `model_deps`, falls back cleanly to `"*"` for family/slug.
    """
    _ = role_map
    quant = str(ver.get("quant") or "")
    mode = str(ver.get("mode") or "hybrid")
    chips = tuple(sorted(str(c) for c in (ver.get("chips") or []) if str(c).strip()))
    mfam = str(ver.get("model_family") or "").strip()
    mslug = str(ver.get("model_slug") or "").strip()
    topo_class = str(ver.get("topology_class") or ("standalone" if mode != "hybrid" else "single_mac")).strip()
    model_deps = get_model_deps(catalog_data)
    mspec = model_deps.get(mfam) if mfam else None
    if isinstance(mspec, dict):
        engine_class = "zig" if bool(mspec.get("uses_cuda_server", True)) else "cabi"
    else:
        engine_class = "cabi" if quant == "mxfp4" else "zig"
    if model_deps:
        fam_scope = mfam or "__unscoped__"
        slug_scope = mslug or "__unscoped__"
    else:
        fam_scope = "*"
        slug_scope = "*"
    return (quant, mode, engine_class, chips, fam_scope, slug_scope, topo_class)


def _authoritative_anchor_paths_from_catalog(catalog_data: dict[str, Any]) -> set[str]:
    anchors: set[str] = set()
    for field in ("anchor_receipts", "lab_anchor_receipts"):
        reg = catalog_data.get(field)
        if isinstance(reg, dict):
            for vals in reg.values():
                if isinstance(vals, list):
                    for rel in vals:
                        if isinstance(rel, str) and rel.strip():
                            anchors.add(rel.strip().replace("\\", "/").lstrip("./"))
    return anchors


def verify_receipt_collection(
    receipt_records: Sequence[tuple[str, dict[str, Any]]],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    anchor_paths: set[str] | frozenset[str] | None = None,
    demoted_roles: Sequence[str] = (),
) -> dict[str, Any]:
    """Canonical 3-level receipt-collection verifier shared by `publish_public.sh` Gate 3,
    `tools/preflight.py`, and `bench/validate_receipts.py`.

    - Level 0 (`fresh`): exact combined + split match -> PASS.
    - Class E (`performance_only_drift`): requires `numerics_ok == True`, valid split hex fingerprints,
      ZERO `demoted_roles` in the active diff, AND >=1 fresh clearing receipt in the EXACT SAME
      `compute_tier1_clearance_key` `(quant, mode, engine_class, chips, model_family, model_slug, topology_class)`
      whose hashed `performance_files` set is a superset of the drifted receipt's `performance_files` set.
      (Authoritative anchors require an authoritative fresh anchor; non-anchors/baselines accept any
      fresh receipt in the exact same clearance group.) Zero fake re-stamps: carried-forward receipts
      keep their original fingerprints and are explicitly audited under `cleared_perf_drift`.
    - Blocking (`numerics_drift`, `stale`, `self_contradiction`, `unfingerprinted`, `invalid_fingerprint`,
      `invalid_build_zig`, `uninferable_*`, `invalid_reverified_stamp`): ALWAYS HARD FAIL.
    """
    data = catalog_data if catalog_data is not None else load_catalog_data(repo_root=repo_root)
    role_map = get_kernel_dep_roles(data)
    anchors = set(anchor_paths) if anchor_paths is not None else _authoritative_anchor_paths_from_catalog(data)
    demoted_list = sorted({str(p).strip() for p in demoted_roles if str(p).strip()})
    ClearanceKey = tuple[str, str, str, tuple[str, ...], str, str, str]

    verified_items: list[tuple[str, bool, dict[str, Any], ClearanceKey, frozenset[str]]] = []
    fresh_anchor_by_key: dict[ClearanceKey, list[tuple[str, frozenset[str]]]] = {}
    fresh_any_by_key: dict[ClearanceKey, list[tuple[str, frozenset[str]]]] = {}

    for rec_rel, rec_obj in receipt_records:
        norm_rel = rec_rel.strip().replace("\\", "/").lstrip("./")
        ver = verify_receipt_fingerprint(
            rec_obj,
            repo_root=repo_root,
            catalog_data=data,
            filename=Path(norm_rel).name,
            receipt_rel=norm_rel,
        )
        is_anchor = norm_rel in anchors
        ckey = compute_tier1_clearance_key(ver, data, role_map)
        perf_files = frozenset(ver.get("performance_files") or ())
        verified_items.append((norm_rel, is_anchor, ver, ckey, perf_files))
        if (
            ver.get("ok") is True
            and not ver.get("legacy_fingerprint", True)
            and ver.get("numerics_ok") is True
            and ver.get("performance_ok") is True
            and ver.get("quant")
            and ckey[4] != "__unscoped__"
            and ckey[5] != "__unscoped__"
        ):
            fresh_any_by_key.setdefault(ckey, []).append((norm_rel, perf_files))
            if is_anchor:
                fresh_anchor_by_key.setdefault(ckey, []).append((norm_rel, perf_files))

    fresh: list[dict[str, Any]] = []
    cleared_perf_drift: list[dict[str, Any]] = []
    blocking_perf_drift: list[dict[str, Any]] = []
    hard_failures: list[dict[str, Any]] = []
    seen_quants: set[str] = set()

    for norm_rel, is_anchor, ver, ckey, perf_files in verified_items:
        if ver.get("quant"):
            seen_quants.add(str(ver["quant"]))
        status = str(ver.get("status") or "unknown")
        item_rec = {
            "path": norm_rel,
            "anchor": is_anchor,
            "status": status,
            "quant": ver.get("quant"),
            "model_family": ver.get("model_family"),
            "model_slug": ver.get("model_slug"),
            "mode": ver.get("mode"),
            "topology_class": ver.get("topology_class"),
            "chips": ver.get("chips") or [],
            "clearance_key": [ckey[0], ckey[1], ckey[2], list(ckey[3]), ckey[4], ckey[5], ckey[6]],
            "error": ver.get("error"),
            "ver": ver,
        }
        if ver.get("ok") is True:
            fresh.append(item_rec)
            continue
        if status == "performance_only_drift" and ver.get("numerics_ok") is True and not ver.get("legacy_fingerprint", True):
            if demoted_list:
                item_rec["status"] = "role_demotion_blocks_class_e"
                item_rec["error"] = (
                    f"Class E clearance refused due to kernel_dep_roles demotion ({', '.join(demoted_list)}); "
                    f"full re-certification required"
                )
                hard_failures.append(item_rec)
                continue
            if ckey[4] == "__unscoped__" or ckey[5] == "__unscoped__":
                blocking_perf_drift.append(item_rec)
                continue
            candidates = (
                fresh_anchor_by_key.get(ckey, [])
                if is_anchor
                else (fresh_anchor_by_key.get(ckey, []) + fresh_any_by_key.get(ckey, []))
            )
            clearing_anchor: str | None = None
            for cand_path, cand_perf_files in candidates:
                if perf_files <= cand_perf_files:
                    clearing_anchor = cand_path
                    break
            if clearing_anchor:
                item_rec["cleared_by"] = clearing_anchor
                cleared_perf_drift.append(item_rec)
            else:
                blocking_perf_drift.append(item_rec)
            continue
        hard_failures.append(item_rec)

    return {
        "ok": (len(hard_failures) == 0 and len(blocking_perf_drift) == 0),
        "total": len(verified_items),
        "fresh": fresh,
        "cleared_perf_drift": cleared_perf_drift,
        "blocking_perf_drift": blocking_perf_drift,
        "hard_failures": hard_failures,
        "seen_quants": sorted(seen_quants),
        "demoted_roles": demoted_list,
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
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"git diff {base_ref}..{head_ref.strip()} failed: {proc.stderr.strip()}")
        changed.update(_parse_git_name_status_z(proc.stdout))
        return sorted(changed)

    for cmd in (
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status", f"{base_ref}..HEAD"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--name-status"],
        ["git", "-c", "core.quotepath=off", "diff", "-z", "-M", "--cached", "--name-status"],
    ):
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        if proc.returncode:
            raise RuntimeError(f"git diff failed: {proc.stderr.strip()}")
        changed.update(_parse_git_name_status_z(proc.stdout))
    untracked = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files", "-z", "--others", "--exclude-standard"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if untracked.returncode:
        raise RuntimeError(f"git ls-files failed: {untracked.stderr.strip()}")
    changed.update(raw for raw in untracked.stdout.split("\x00") if raw)
    return sorted(changed)


def _diff_catalog_kernel_deps(
    base_cat: dict[str, Any],
    curr_cat: dict[str, Any],
    curr_role_map: dict[str, str],
    known_quants: Sequence[str],
) -> dict[str, Any]:
    """Detect catalog-level dep & role changes (fail-closed on ANY role demotion)."""
    curr_shared, curr_per_quant = get_kernel_deps(curr_cat)
    curr_model_deps = get_model_deps(curr_cat)
    curr_standalone = get_standalone_deps(curr_cat)

    base_shared: list[str] = []
    base_per_quant: dict[str, list[str]] = {}
    base_model_deps: dict[str, dict[str, Any]] = {}
    base_standalone: dict[str, list[str]] = {}
    if isinstance(base_cat.get("kernel_deps"), dict):
        base_shared, base_per_quant = get_kernel_deps(base_cat)
    if isinstance(base_cat.get("model_deps"), dict):
        base_model_deps = get_model_deps(base_cat)
    if isinstance(base_cat.get("standalone_deps"), dict):
        base_standalone = get_standalone_deps(base_cat)

    base_role_map: dict[str, str] = {}
    if isinstance(base_cat.get("kernel_dep_roles"), dict):
        try:
            base_role_map = get_kernel_dep_roles(base_cat)
        except ValueError:
            base_role_map = {}

    all_quants = sorted(set(curr_per_quant.keys()) | set(base_per_quant.keys()))
    curr_quant_set = set(curr_per_quant.keys())

    # Pre-index which quants use each model_family in curr_cat or base_cat
    fam_to_quants: dict[str, set[str]] = {}
    for cat_src in (curr_cat, base_cat):
        for m in cat_src.get("models") or ():
            if not isinstance(m, dict):
                continue
            mf = str(m.get("model_family") or "").strip()
            mq = m.get("quant_family")
            if mf and mq:
                try:
                    nq = normalize_quant(str(mq))
                    if nq in curr_quant_set:
                        fam_to_quants.setdefault(mf, set()).add(nq)
                except ValueError:
                    pass

    def _model_files(md: dict[str, dict[str, Any]], fam: str) -> set[str]:
        spec = md.get(fam) or {}
        fs: set[str] = set()
        for bk in ("shared", "cuda", "metal", "hybrid_only"):
            fs.update(spec.get(bk) or ())
        for bvals in (spec.get("by_quant") or {}).values():
            fs.update(bvals)
        return fs

    # Map every dep file to `(quant, chip_or_None, family_or_None)` targets it touches in base or curr.
    def _dep_targets(rel: str) -> list[tuple[str, str | None, str | None]]:
        standalone_union = {f for vs in curr_standalone.values() for f in vs} | {f for vs in base_standalone.values() for f in vs}
        if rel in curr_shared or rel in base_shared or rel in standalone_union:
            return [(q, None, None) for q in sorted(curr_quant_set)]
        chip, _ = parse_tuning_table_chip(rel, known_quants=known_quants)
        out: list[tuple[str, str | None, str | None]] = []
        for q in sorted(curr_quant_set):
            if rel in curr_per_quant.get(q, ()) or rel in base_per_quant.get(q, ()):
                out.append((q, chip, None))
        for fam in sorted(set(curr_model_deps.keys()) | set(base_model_deps.keys())):
            if rel in _model_files(curr_model_deps, fam) or rel in _model_files(base_model_deps, fam):
                f_quants = sorted(fam_to_quants.get(fam) or curr_quant_set)
                for q in f_quants:
                    out.append((q, chip, fam))
        return out

    per_quant_num: dict[str, set[str]] = {}
    per_quant_perf: dict[str, set[str]] = {}
    per_quant_chips: dict[str, set[str]] = {}
    per_family_num: dict[str, set[str]] = {}
    per_family_perf: dict[str, set[str]] = {}
    demoted: list[str] = []
    promoted: list[str] = []
    added_deps: list[str] = []
    removed_deps: list[str] = []

    _ROLE_RANK = {"observability": 0, "performance": 1, "numerics": 2}

    def _record(q: str, chip: str | None, role: str, reason: str, fam: str | None = None) -> None:
        if role == "observability":
            return
        if role == "numerics":
            per_quant_num.setdefault(q, set()).add(reason)
            if fam:
                per_family_num.setdefault(fam, set()).add(reason)
        else:
            per_quant_perf.setdefault(q, set()).add(reason)
            if fam:
                per_family_perf.setdefault(fam, set()).add(reason)
        chips_s = per_quant_chips.setdefault(q, set())
        if chip is None:
            chips_s.add("*")
        elif "*" not in chips_s:
            chips_s.add(chip)

    # 1. Role changes (ANY demotion numerics->performance, numerics->observability, performance->observability MUST fail closed as numerics!)
    for f in sorted(set(base_role_map.keys()) & set(curr_role_map.keys())):
        old_r = base_role_map[f]
        new_r = curr_role_map[f]
        if old_r == new_r:
            continue
        if _ROLE_RANK.get(new_r, 0) < _ROLE_RANK.get(old_r, 0):
            demoted.append(f)
            for q, chip, fam in _dep_targets(f):
                _record(q, chip, "numerics", f"catalog:demoted_{old_r}_to_{new_r}:{f}", fam=fam)
        else:
            promoted.append(f)
            for q, chip, fam in _dep_targets(f):
                _record(q, chip, "numerics", f"catalog:promoted_{old_r}_to_{new_r}:{f}", fam=fam)

    # 2. shared_wire & standalone_deps additions/removals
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

    for sk in ("common", "cuda", "mac"):
        b_sd = set(base_standalone.get(sk, ()))
        c_sd = set(curr_standalone.get(sk, ()))
        for f in sorted(c_sd - b_sd):
            added_deps.append(f)
            role = curr_role_map.get(f, "numerics")
            for q in sorted(curr_quant_set):
                _record(q, None, role, f"catalog:added_standalone_{sk}_dep:{f}")
        for f in sorted(b_sd - c_sd):
            removed_deps.append(f)
            role = base_role_map.get(f, curr_role_map.get(f, "numerics"))
            for q in sorted(curr_quant_set):
                _record(q, None, role, f"catalog:removed_standalone_{sk}_dep:{f}")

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

    # 4. Per-model-family additions, removals, sub-bucket moves, and structural metadata changes
    for fam in sorted(set(curr_model_deps.keys()) | set(base_model_deps.keys())):
        b_spec = base_model_deps.get(fam) or {}
        c_spec = curr_model_deps.get(fam) or {}
        f_quants = sorted(fam_to_quants.get(fam) or ())
        for bk in ("shared", "cuda", "metal", "hybrid_only"):
            b_bk = set(b_spec.get(bk) or ())
            c_bk = set(c_spec.get(bk) or ())
            for f in sorted(c_bk - b_bk):
                added_deps.append(f)
                role = curr_role_map.get(f, "numerics")
                for q in f_quants:
                    _record(q, None, role, f"catalog:added_model_dep:{fam}.{bk}:{f}", fam=fam)
            for f in sorted(b_bk - c_bk):
                removed_deps.append(f)
                role = base_role_map.get(f, curr_role_map.get(f, "numerics"))
                for q in f_quants:
                    _record(q, None, role, f"catalog:removed_model_dep:{fam}.{bk}:{f}", fam=fam)
        b_bq = b_spec.get("by_quant") or {}
        c_bq = c_spec.get("by_quant") or {}
        for qk in sorted(set(b_bq.keys()) | set(c_bq.keys())):
            b_qset = set(b_bq.get(qk) or ())
            c_qset = set(c_bq.get(qk) or ())
            target_qs = [qk] if qk in curr_quant_set else f_quants
            for f in sorted(c_qset - b_qset):
                added_deps.append(f)
                role = curr_role_map.get(f, "numerics")
                for q in target_qs:
                    _record(q, None, role, f"catalog:added_model_dep:{fam}.by_quant.{qk}:{f}", fam=fam)
            for f in sorted(b_qset - c_qset):
                removed_deps.append(f)
                role = base_role_map.get(f, curr_role_map.get(f, "numerics"))
                for q in target_qs:
                    _record(q, None, role, f"catalog:removed_model_dep:{fam}.by_quant.{qk}:{f}", fam=fam)
        if sorted(b_spec.get("extra_hybrid_quants") or ()) != sorted(c_spec.get("extra_hybrid_quants") or ()):
            for q in f_quants:
                _record(q, None, "numerics", f"catalog:changed_model_meta:{fam}.extra_hybrid_quants", fam=fam)
        if bool(b_spec.get("uses_cuda_server", True)) != bool(c_spec.get("uses_cuda_server", True)):
            for q in f_quants:
                _record(q, None, "numerics", f"catalog:changed_model_meta:{fam}.uses_cuda_server", fam=fam)

    # 5. Model-slug -> model_family reassignments (fail closed as numerics on both old & new families/quants)
    base_models_by_slug = {
        str(m.get("slug")): m for m in (base_cat.get("models") or ()) if isinstance(m, dict) and m.get("slug")
    }
    curr_models_by_slug = {
        str(m.get("slug")): m for m in (curr_cat.get("models") or ()) if isinstance(m, dict) and m.get("slug")
    }
    for slug in sorted(set(base_models_by_slug.keys()) & set(curr_models_by_slug.keys())):
        bm = base_models_by_slug[slug]
        cm = curr_models_by_slug[slug]
        old_mf = str(bm.get("model_family") or "").strip()
        new_mf = str(cm.get("model_family") or "").strip()
        if old_mf != new_mf:
            qs_to_hit: set[str] = set()
            for raw_q in (bm.get("quant_family"), cm.get("quant_family")):
                if raw_q:
                    try:
                        nq = normalize_quant(str(raw_q))
                        if nq in curr_quant_set:
                            qs_to_hit.add(nq)
                    except ValueError:
                        pass
            for fam_hit in (old_mf, new_mf):
                if fam_hit:
                    for q in sorted(qs_to_hit or fam_to_quants.get(fam_hit) or curr_quant_set):
                        _record(q, None, "numerics", f"catalog:changed_model_meta:{slug}.model_family:{old_mf}->{new_mf}", fam=fam_hit)

    return {
        "demoted_to_performance": sorted(set(demoted)),
        "demoted_roles": sorted(set(demoted)),
        "promoted_to_numerics": sorted(set(promoted)),
        "added_deps": sorted(set(added_deps)),
        "removed_deps": sorted(set(removed_deps)),
        "per_quant_numerics": {q: sorted(v) for q, v in sorted(per_quant_num.items())},
        "per_quant_performance": {q: sorted(v) for q, v in sorted(per_quant_perf.items())},
        "per_quant_chips": {q: (["*"] if "*" in v else sorted(v)) for q, v in sorted(per_quant_chips.items())},
        "per_family_numerics": {f: sorted(v) for f, v in sorted(per_family_num.items())},
        "per_family_performance": {f: sorted(v) for f, v in sorted(per_family_perf.items())},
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


def _explain_hits(
    data: dict[str, Any], quant: str, family: str | None, mode: str | None,
    numeric: set[str], performance: set[str], build_scopes: set[str] | None,
    remote_quant: str | None = None,
) -> list[dict[str, Any]]:
    """Show only dependency routes that apply to this selected receipt."""
    buckets = {}
    spec = get_model_deps(data).get(family or "", {})
    if mode in ("standalone_mac", "standalone_cuda"):
        standalone = get_standalone_deps(data)
        for key in ("common", mode.split("_")[-1]):
            buckets[f"standalone_deps.{key}"] = standalone.get(key, ())
    else:
        buckets["kernel_deps.shared_wire"] = data["kernel_deps"].get("shared_wire", ())
    keys = {"standalone_mac": ("metal",), "standalone_cuda": ("cuda",), "hybrid": ("cuda", "hybrid_only")}
    for key in ("shared", *keys.get(mode, ())):
        buckets[f"model_deps.{family}.{key}"] = spec.get(key, ())
    for q in (quant, remote_quant):
        if q:
            buckets[f"model_deps.{family}.by_quant.{q}"] = spec.get("by_quant", {}).get(q, ())
            buckets[f"kernel_deps.{q}"] = data["kernel_deps"].get(q, ())
    if mode == "hybrid":
        for extra in spec.get("extra_hybrid_quants", ()):
            buckets[f"model_deps.{family}.extra_hybrid_quants -> kernel_deps.{extra}"] = data["kernel_deps"][extra]
    result = []
    for hit in sorted(numeric | performance):
        changed = hit
        if hit.startswith(("catalog:", "models/catalog.json")):
            changed = "models/catalog.json"
            paths = [[changed, *hit.split(":")[1:]]]
        elif hit == "build.zig":
            relevant = set(_target_dependencies(quant, remote_quant, family, mode, data)[2])
            scopes = sorted(relevant & build_scopes) if build_scopes is not None else ["unresolved"]
            paths = [["build.zig", f"build.zig:{scope}"] for scope in scopes]
        else:
            paths = [["models/catalog.json", key, hit] for key, deps in buckets.items() if hit in deps]
        if not paths:
            raise ValueError(f"unresolved dependency route for {family}/{mode}/{quant}: {hit}")
        for path in paths:
            result.append({"changed_file": changed, "dependency_path": path,
                           "role": "numerics" if hit in numeric else "performance"})
    return result


def _validate_pin(repo_root: Path, git_ref: str) -> None:
    """A submodule revision is covered by the pin only while they agree."""
    if not git_ref and not (repo_root / ".git").exists():
        return
    link = "third_party/tensorfold"
    command = ["git", "ls-tree", git_ref, "--", link] if git_ref else ["git", "ls-files", "--stage", "--", link]
    entries = subprocess.check_output(command, cwd=repo_root, text=True).splitlines()
    if not entries:  # Source exports can carry only the pin.
        modules = _read_dep_raw_bytes(".gitmodules", repo_root, git_ref=git_ref)
        if modules and b"third_party/tensorfold" in modules:
            raise ValueError("missing TensorFold gitlink")
        return
    if len(entries) != 1 or not entries[0].startswith("160000 "):
        raise ValueError("unexpected or conflicted TensorFold gitlink")
    expected = entries[0].split()[2 if git_ref else 1]
    pin = _read_dep_raw_bytes("third_party/TENSORFOLD_PIN", repo_root, git_ref=git_ref)
    if not pin or pin.decode("ascii").strip() != expected:
        raise ValueError("third_party/tensorfold gitlink differs from TENSORFOLD_PIN")
    if not git_ref and (repo_root / link / ".git").exists():
        if _verify_git_commit_ref("HEAD", repo_root / link) != expected or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo_root / link
        ):
            raise ValueError("TensorFold checkout is dirty or differs from the pinned revision")


def audit_runtime_inputs(data: dict[str, Any], repo_root: Path, *, git_ref: str = "") -> None:
    if data.get("model_deps") and data.get("schema") == "hybridafd.catalog.v1" and (
        data.get("fingerprint_algorithm") != FINGERPRINT_ALGORITHM
    ):
        raise ValueError(f"catalog requires fingerprint_algorithm={FINGERPRINT_ALGORITHM}")
    violations = runtime_dependency_violations(data, repo_root, git_ref=git_ref)
    violations.extend(validate_observability_files(data, repo_root, git_ref=git_ref))
    _, quants = get_kernel_deps(data)
    families = get_model_deps(data)
    for fam, spec in families.items():
        for q in set(spec["extra_hybrid_quants"]) | set(spec["by_quant"]):
            if q not in quants:
                violations.append(f"unknown quant dependency {fam}/{q}")
    if violations:
        raise ValueError("; ".join(violations))
    _validate_pin(repo_root, git_ref)
    if "build.zig" in get_all_registered_dep_files(data):
        raw = _read_dep_raw_bytes("build.zig", repo_root, git_ref=git_ref)
        if raw is None:
            raise ValueError("missing build.zig")
        _cached_build_sections(raw, tuple(sorted(families)), tuple(sorted(quants)))


def compute_affected(
    changed_files: Sequence[str],
    *,
    repo_root: Path = REPO_ROOT,
    catalog_data: dict[str, Any] | None = None,
    base_catalog_data: dict[str, Any] | None = None,
    base_ref: str = "",
    head_ref: str = "",
    explain: bool = False,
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
        if explain and (head_cat is None or not isinstance(head_cat.get("kernel_dep_roles"), dict)):
            raise ValueError(f"Missing catalog or kernel_dep_roles at {head_git_ref!r}")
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
    model_deps = get_model_deps(data)
    role_map = get_kernel_dep_roles(data)
    models = list(data.get("models") or [])
    known_quants = sorted(set(QUANT_ALIASES.values()) | set(per_quant.keys()))
    norm_files = sorted({_norm_relpath(f, repo_root) for f in changed_files if str(f).strip()})
    if explain or (model_deps and catalog_data is None):
        audit_runtime_inputs(data, repo_root, git_ref=head_git_ref)
    metadata = {f for f in norm_files if f == "VERSION" or role_map.get(f) == "observability"}
    if "build.zig.zon" in norm_files and base_git_ref:
        zon = "build.zig.zon"
        old_zon = _read_dep_raw_bytes(zon, repo_root, git_ref=base_git_ref)
        new_zon = _read_dep_raw_bytes(zon, repo_root, git_ref=head_git_ref)
        if old_zon and new_zon and _sha256_bytes(zon, old_zon) == _sha256_bytes(zon, new_zon):
            metadata.add(zon)
    unchanged_tuning: set[str] = set()
    if base_git_ref:
        for rel in filter(_is_tuning_json_path, norm_files):
            prev = _read_dep_raw_bytes(rel, repo_root, git_ref=base_git_ref)
            curr = _read_dep_raw_bytes(rel, repo_root, git_ref=head_git_ref)
            if (prev is not None and curr is not None and _sha256_bytes(rel, prev) == _sha256_bytes(rel, curr)
                    and _tuning_numerics_digest(rel, prev) == _tuning_numerics_digest(rel, curr)):
                unchanged_tuning.add(rel)
    active_norm_files = sorted(set(norm_files) - metadata - unchanged_tuning)
    observability_only_hits = sorted(metadata)
    shared_hits = sorted(set(active_norm_files).intersection(shared_wire))

    # Catalog-level dep/role change detection (including fail-closed demotion guards)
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

    if explain or (model_deps and catalog_data is None):
        old_deps = get_all_registered_dep_files(eff_base_cat) if eff_base_cat else set()
        unknown = sorted(f for f in norm_files if _runtime_path(f) and f not in role_map and f not in old_deps)
        if unknown:
            raise ValueError(f"unregistered runtime dependency: {unknown}")

    raw_blob_cache: dict[tuple[str, str], bytes | None] = {}
    perf_tuning_unchanged_cache: dict[str, bool] = {}

    # Upgrade #2: compute exact changed `build.zig` scopes (`None` -> fail closed to all targets)
    build_zig_changed_scopes: set[str] | None = None
    build_zig_in_diff = "build.zig" in active_norm_files
    if build_zig_in_diff:
        build_zig_changed_scopes = _diff_build_zig_changed_scopes(
            repo_root,
            base_ref=base_git_ref,
            head_ref=head_git_ref,
            catalog_data=data,
            raw_blob_cache=raw_blob_cache,
        )

    def _classify_target_hits(
        target_q: str,
        target_fam: str | None,
        target_mode: str | None,
        target_chips: Sequence[str] | None,
        remote_quant: str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """Return `(num_hits, perf_hits, chip_scope)` for one `(quant, model_family, mode, chips)` target."""
        base_deps, chip_tuning, scopes = _target_dependencies(
            target_q, remote_quant, target_fam, target_mode, data)
        base_set = {f for f in base_deps if role_map.get(f) != "observability"}
        base_hits = {f for f in active_norm_files if f in base_set}
        if target_chips is None:
            chip_hits = {
                c: sorted(f for f in active_norm_files if f in set(cf) and role_map.get(f) != "observability")
                for c, cf in chip_tuning.items()
                if any(f in set(cf) and role_map.get(f) != "observability" for f in active_norm_files)
            }
        else:
            req_c = {str(c).strip().lower() for c in target_chips if str(c).strip()}
            chip_hits = {
                c: sorted(f for f in active_norm_files if f in set(cf) and role_map.get(f) != "observability")
                for c, cf in chip_tuning.items()
                if c in req_c and any(f in set(cf) and role_map.get(f) != "observability" for f in active_norm_files)
            }

        # Filter `build.zig` by exact changed scopes when available (fail closed if `build_zig_changed_scopes is None`)
        if "build.zig" in base_hits and build_zig_changed_scopes is not None:
            relevant_scopes = build_zig_changed_scopes & set(scopes)
            if not relevant_scopes:
                base_hits.discard("build.zig")

        t_num: set[str] = set()
        t_perf: set[str] = set()
        t_scope: set[str] = set()
        if base_hits:
            all_hits = sorted(base_hits | {f for hs in chip_hits.values() for f in hs})
            t_scope.add("*")
        elif chip_hits:
            all_hits = sorted({f for hs in chip_hits.values() for f in hs})
            t_scope.update(chip_hits.keys())
        else:
            all_hits = []

        for f in all_hits:
            if f == "build.zig":
                t_num.add("build.zig")
            elif role_map.get(f) == "numerics":
                t_num.add(f)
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
                    t_perf.add(f)
                else:
                    t_num.add(f)
            else:
                t_perf.add(f)

        if catalog_fail_closed:
            t_num.add("models/catalog.json (no base catalog available — fail-closed numerics)")
            t_scope.add("*")
        elif cat_changes is not None:
            if eff_base_cat.get("fingerprint_algorithm") != data.get("fingerprint_algorithm"):
                t_num.add("catalog:fingerprint_algorithm:" + str(data.get("fingerprint_algorithm")))
                t_scope.add("*")
            if target_fam and target_mode and model_deps and eff_base_cat:
                # Compare effective target sets. Bucket moves can leave hybrid hashes
                # unchanged while adding a dependency to standalone Mac, or vice versa.
                old_families = get_model_deps(eff_base_cat)
                old_quants = get_kernel_deps(eff_base_cat)[1]
                if (target_fam not in old_families or target_q not in old_quants
                        or (remote_quant and remote_quant not in old_quants)):
                    t_num.add(f"catalog:added_target:{target_fam}.{target_mode}.{target_q}")
                else:
                    old_base, old_tables, old_scopes = _target_dependencies(
                        target_q, remote_quant, target_fam, target_mode, eff_base_cat)
                    old_roles = get_kernel_dep_roles(eff_base_cat)
                    def _target_set(base, tables):
                        return set(base).union(*(v for c, v in tables.items() if target_chips is None or c in target_chips))
                    before, after = _target_set(old_base, old_tables), _target_set(base_deps, chip_tuning)
                    for f in sorted(before ^ after):
                        op = "added" if f in after else "removed"
                        role = role_map[f] if f in after else old_roles[f]
                        if role != "observability":
                            dest = t_num if role == "numerics" or _is_tuning_json_path(f) else t_perf
                            dest.add(f"catalog:{op}_dep:{f}")
                    for f in sorted(before & after):
                        if old_roles[f] != role_map[f]:
                            t_num.add(f"catalog:role_{old_roles[f]}_to_{role_map[f]}:{f}")
                    if old_scopes != scopes:
                        t_num.add(f"catalog:changed_build_scope:{target_fam}")
                    t_num.update(r for r in cat_changes["per_family_numerics"].get(target_fam, [])
                                 if ".model_family:" in r)
                if any(h.startswith("catalog:") for h in t_num | t_perf):
                    t_scope.add("*")
            else:
                for q in (target_q, remote_quant):
                    if q:
                        t_num.update(cat_changes["per_quant_numerics"].get(q, []))
                        t_perf.update(cat_changes["per_quant_performance"].get(q, []))
                        t_scope.update(cat_changes["per_quant_chips"].get(q, []))

        return t_num, t_perf, t_scope

    reasons: dict[str, list[str]] = {}
    numerics_reasons: dict[str, list[str]] = {}
    performance_reasons: dict[str, list[str]] = {}
    per_quant_change_class: dict[str, str] = {}
    affected_chips: dict[str, list[str]] = {}
    all_quants = sorted(per_quant.keys())
    for q in all_quants:
        q_num_set, q_perf_set, q_scope = _classify_target_hits(q, None, None, None)
        # A family can borrow another quant's kernels, even if no model has
        # the borrowed quant as its primary format. Include effective hybrid
        # catalog deltas before building the aggregate model and chip filters.
        if cat_changes and model_deps:
            for family in _model_families_for_quant(q, data):
                if family not in model_deps:
                    continue
                hn, hp, hc = _classify_target_hits(q, family, "hybrid", None)
                q_num_set.update(hn)
                q_perf_set.update(hp)
                q_scope.update(hc)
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
    affected_model_families: set[str] = set()
    for m in models:
        qf = m.get("quant_family")
        if not qf:
            try:
                qf = normalize_quant(str(m.get("quant", "")))
            except ValueError:
                qf = ""
        if not qf or qf not in affected_set:
            continue
        mfam = str(m.get("model_family") or "").strip() if model_deps else ""
        if model_deps and mfam and mfam in model_deps:
            m_num_h, m_perf_h, _ = _classify_target_hits(qf, mfam, "hybrid", None)
            m_hit = bool(m_num_h or m_perf_h)
            if not m_hit and bool(m.get("standalone_supported", False)):
                for smode in ("standalone_cuda", "standalone_mac"):
                    sn, sp, _ = _classify_target_hits(qf, mfam, smode, None)
                    if sn or sp:
                        m_hit = True
                        break
            if m_hit:
                affected_models.append(str(m["slug"]))
                affected_model_families.add(mfam)
        else:
            affected_models.append(str(m["slug"]))

    blob_cache: dict[tuple[str, str], str | None] = {}

    def _scan_receipt_dir(rdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        aff_list: list[dict[str, Any]] = []
        recert_list: list[dict[str, Any]] = []
        class_e_list: list[dict[str, Any]] = []
        if not affected_set and not explain and not model_deps:
            return aff_list, recert_list, class_e_list
        directory = rdir.relative_to(repo_root).as_posix()
        paths = _tree_files(repo_root, head_git_ref, (directory,))
        if explain:
            missing = {p for p in _authoritative_anchor_paths_from_catalog(data) if Path(p).parent.as_posix() == directory} - paths
            if missing:
                raise ValueError(f"missing registered receipts: {sorted(missing)}")
        for rel in sorted(paths):
            rp = Path(rel)
            if rp.suffix != ".json" or rp.parent.as_posix() != directory:
                continue
            try:
                raw = _read_dep_raw_bytes(rel, repo_root, git_ref=head_git_ref)
                robj = _loads_reject_duplicate_keys(raw or b"")
                if not isinstance(robj, dict):
                    raise ValueError("expected an object")
                if "metrics" in robj and not isinstance(robj["metrics"], dict):
                    raise ValueError("expected metrics to be an object")
            except (ValueError, UnicodeError) as exc:
                if explain:
                    raise ValueError(f"invalid receipt {rel}: {exc}") from exc
                continue
            rq = infer_receipt_quant_family_from_obj(robj, models, filename=rp.name, receipt_rel=rel)
            if explain and rq not in per_quant:
                raise ValueError(f"unresolved receipt quantization: {rel}")
            r_chips = infer_receipt_chips(robj)
            r_mode = infer_receipt_mode_from_obj(robj) if model_deps else None
            r_fam = (
                infer_receipt_model_family_from_obj(robj, models, model_deps=model_deps, filename=rp.name, receipt_rel=rel)
                if model_deps
                else None
            )
            if explain and model_deps and (not r_fam or not r_mode or not r_chips):
                raise ValueError(f"unresolved receipt family, mode or chip: {rel}")
            remote_quant = infer_receipt_remote_quant_family_from_obj(robj)
            if rq in per_quant and (remote_quant or (model_deps and r_fam and r_mode)):
                rn, rp_h, r_scope = _classify_target_hits(rq, r_fam, r_mode, r_chips or None, remote_quant)
                if not rn and not rp_h:
                    continue
                if "*" not in r_scope and r_chips and not (set(r_chips) & set(r_scope)):
                    continue
                r_class = "numerics" if rn else "performance_only"
            else:
                if rq not in affected_set:
                    continue
                rn, rp_h = set(numerics_reasons.get(rq, ())), set(performance_reasons.get(rq, ()))
                scope = affected_chips.get(rq) or ["*"]
                if "*" not in scope and r_chips and not (set(r_chips) & set(scope)):
                    continue
                r_class = per_quant_change_class.get(rq, "numerics")
            exp_fp = compute_kernel_fingerprint(
                rq,
                remote_quant=remote_quant,
                chips=r_chips,
                model_family=r_fam,
                mode=r_mode,
                repo_root=repo_root,
                catalog_data=data,
                git_ref=head_git_ref,
                blob_cache=blob_cache,
                raw_blob_cache=raw_blob_cache,
            )
            entry = {
                "path": rel,
                "quant": rq,
                "model_family": r_fam,
                "mode": r_mode,
                "chips": r_chips,
                "fingerprint": exp_fp["short_fingerprint"],
                "numerics_fingerprint": exp_fp["short_numerics_fingerprint"],
                "performance_fingerprint": exp_fp["short_performance_fingerprint"],
                "change_class": r_class,
            }
            if explain:
                entry["reasons"] = _explain_hits(data, rq, r_fam, r_mode, rn, rp_h, build_zig_changed_scopes, remote_quant)
                topology = infer_receipt_topology_class(robj, mode=r_mode, filename=rp.name)
                entry["estimated_rerun_minutes"] = ({"standalone": 8, "single_mac": 12, "ep2_rdma": 18}[topology]
                                                     + (3 if (robj.get("metrics") or {}).get("opt_in_drafter") else 0))
            aff_list.append(entry)
            if r_class == "numerics":
                recert_list.append(entry)
            else:
                class_e_list.append(entry)
        return aff_list, recert_list, class_e_list

    affected_receipts, recert_required_receipts, golden_and_anchor_check_receipts = _scan_receipt_dir(
        repo_root / "benchmarks" / "receipts"
    )
    affected_baselines, recert_required_baselines, golden_and_anchor_check_baselines = _scan_receipt_dir(
        repo_root / "benchmarks" / "baselines"
    )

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
        "fingerprint_algorithm": data.get("fingerprint_algorithm"),
        "observability_only_files": observability_only_hits,
        "change_class": change_class,
        "per_quant_change_class": per_quant_change_class,
        "fingerprint_source": f"git:{head_git_ref}" if head_git_ref else "working_tree",
        "shared_wire_touched": bool(shared_hits),
        "shared_wire_files": shared_hits,
        "affected_quants": affected_quants,
        "unaffected_quants": [q for q in all_quants if q not in affected_set],
        "affected_chips": affected_chips,
        "affected_models": affected_models,
        "affected_model_families": sorted(affected_model_families),
        "affected_receipts": affected_receipts,
        "recert_required_receipts": recert_required_receipts,
        "golden_and_anchor_check_receipts": golden_and_anchor_check_receipts,
        "affected_baselines": affected_baselines,
        "recert_required_baselines": recert_required_baselines,
        "golden_and_anchor_check_baselines": golden_and_anchor_check_baselines,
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
    if explain:
        out["estimated_rerun_minutes"] = sum(r["estimated_rerun_minutes"] for r in affected_receipts + affected_baselines)
        out["estimate_basis"] = "Scheduling heuristic, minutes per run: standalone 8, hybrid 12, EP=2 18, opt-in drafter +3"
        out["excluded_changes"] = [{"changed_file": f, "role": "observability"} for f in observability_only_hits]
        out["excluded_changes"].extend({"changed_file": f, "role": "performance", "reason": "unchanged runtime tuning"}
                                       for f in sorted(unchanged_tuning))
    if build_zig_in_diff and build_zig_changed_scopes is not None:
        out["build_zig_changed_scopes"] = sorted(build_zig_changed_scopes)
    if cat_changes is not None:
        out["catalog_dep_changes"] = {
            "demoted_to_performance": cat_changes["demoted_to_performance"],
            "demoted_roles": cat_changes["demoted_roles"],
            "promoted_to_numerics": cat_changes["promoted_to_numerics"],
            "added_deps": cat_changes["added_deps"],
            "removed_deps": cat_changes["removed_deps"],
        }
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tools/affected_benchmarks.py", description="Per-kernel & per-chip split fingerprinting for HybridAFD.")
    ap.add_argument("--fingerprint", default="", help="Compute deterministic combined + numerics/performance SHA-256 fingerprints for one quant family.")
    ap.add_argument("--chip", action="append", default=None, help="Optional chip slug(s) to scope `--fingerprint`.")
    ap.add_argument("--model-family", default="", help="Optional model family (e.g. qwen4, deepseek_v41) to scope `--fingerprint`.")
    ap.add_argument("--mode", default="", help="Optional execution mode (hybrid, standalone_cuda, standalone_mac) to scope `--fingerprint`.")
    ap.add_argument("--fingerprints", action="store_true", help="Compute base + per-chip combined/numerics/performance fingerprints for all quant families.")
    ap.add_argument("--explain", action="store_true", help="Audit runtime inputs and explain each receipt invalidation with dependency paths and a rerun estimate.")
    ap.add_argument("--base", default="", help="Git base ref to diff against.")
    ap.add_argument("--head", default="", help="Optional git head ref for `base..head` range diff (computes fingerprints against `<head>` tree).")
    ap.add_argument("--files", nargs="+", action="extend", default=None, help="Explicit changed file path(s) to evaluate.")
    ap.add_argument("--catalog", default="", help="Optional override path to models/catalog.json.")
    ap.add_argument("--repo-root", default="", help="Optional override repository root.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return _run_cli(args)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, AttributeError, IndexError,
            OverflowError, subprocess.CalledProcessError) as exc:
        error = {"ok": False, "code": "ERR_FINGERPRINT_AUDIT", "message": str(exc),
                 "fix": "Check the selected Git refs, dependency registration, roles, and receipt metadata."}
        if args.json:
            print(json.dumps(error))
        else:
            print(f"Fingerprint audit failed: {exc}", file=sys.stderr)
        return 28


def _run_cli(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    cat_override = load_catalog_data(catalog_path=Path(args.catalog).resolve(), repo_root=root) if args.catalog else None

    if args.explain and (args.fingerprint or args.fingerprints):
        raise ValueError("--explain requires --base or --files, without --fingerprint or --fingerprints")
    if args.fingerprint or args.fingerprints:
        if args.head:
            _verify_git_commit_ref(args.head, root)
        cat_data = cat_override if cat_override is not None else (
            _load_catalog_at_git_ref(args.head, root) if args.head else load_catalog_data(repo_root=root))
        if not cat_data:
            raise ValueError("missing fingerprint catalog")
        # The exporter fingerprints lab sources using the smaller public catalog.
        # Audit the full tree against its own catalog, then verify the projection.
        native_catalog = (_load_catalog_at_git_ref(args.head, root) if args.head else load_catalog_data(repo_root=root))
        if not native_catalog:
            raise ValueError("missing source catalog")
        audit_runtime_inputs(native_catalog, root, git_ref=args.head)
        if cat_override is not None:
            if cat_override.get("fingerprint_algorithm") != native_catalog.get("fingerprint_algorithm"):
                raise ValueError("catalog override changes fingerprint_algorithm")
            actual_roles = get_kernel_dep_roles(native_catalog)
            for rel, role in get_kernel_dep_roles(cat_override).items():
                if actual_roles.get(rel) != role:
                    raise ValueError(f"catalog override has unknown or reclassified input: {rel}")
    if args.fingerprint:
        res = compute_kernel_fingerprint(
            args.fingerprint,
            chips=args.chip,
            model_family=args.model_family or None,
            mode=args.mode or None,
            repo_root=root,
            catalog_data=cat_data,
            git_ref=args.head,
        )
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
        res = compute_all_fingerprints(repo_root=root, catalog_data=cat_data, git_ref=args.head)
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
        explain=args.explain,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Changed files: {len(res['changed_files'])} (change_class={res['change_class']})")
        print(f"Affected quants: {', '.join(res['affected_quants']) or '(none)'}")
        print(f"Affected models: {', '.join(res['affected_models']) or '(none)'}")
        print(f"Recert required receipts (numerics): {', '.join(r['path'] for r in res['recert_required_receipts']) or '(none)'}")
        print(f"Golden+anchor check receipts (Class E): {', '.join(r['path'] for r in res['golden_and_anchor_check_receipts']) or '(none)'}")
        if args.explain:
            for entry in res["affected_receipts"] + res["affected_baselines"]:
                print(f"{entry['path']} (~{entry['estimated_rerun_minutes']} min)")
                for reason in entry["reasons"]:
                    print(f"  {reason['role']}  {' -> '.join(reason['dependency_path'])}")
            print(f"Estimated total: {res['estimated_rerun_minutes']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
