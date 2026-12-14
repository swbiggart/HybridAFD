"""Deterministic architectural contract tests for HybridAFD kernel autotuning.

Enforces that every Metal 4 shader, serving worker, and Blackwell CUDA hot kernel
stays wired through compile-time autotuning (Metal ``[[function_constant(N)]]``
and CUDA ``cuda/tuning_table.cuh`` template dispatchers) with matching baselines,
autotuner sweeps, and per-quant ``tuning/defaults_*.json`` fallback coverage.

Runs in <50 ms with zero GPU hardware required; invoked directly by both
``python3 -m unittest discover -s tests`` and ``tools/preflight.py`` (both
``code`` and ``kernel`` lanes).
"""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical mapping from metal/kernels/<quant>_moe.metal slug -> tuning JSON quant tag.
METAL_QUANT_TAGS: dict[str, str] = {
    "affine4": "affine4_g64",
    "affine8": "affine8_g64",
    "mxfp4": "mxfp4_g32",
    "nvfp4": "nvfp4_g16",
}

# Optional non-public quant families excluded from the public autotuner sweep.
LAB_ONLY_METAL_QUANTS: frozenset[str] = frozenset()

# Autotuned CUDA template kernels that MUST NEVER be launched directly with `<<<...>>>`
# from engine/serving `.cu` files outside `cuda/tune_kernels.cu` and `cuda/test_*.cu`.
CUDA_AUTOTUNED_KERNELS: tuple[str, ...] = (
    "fp8_decode_tc_u4_128b",
    "fp8_decode_dual_u4_128b",
    "bf16_decode_tc",
    "bf16_decode_tc_128b_splitk",
    "fp8_gemm_bm128_tc",
    "bf16_gemm_tc",
    "moe_gu_prefill",
    "moe_down_prefill",
    "bf16_lm_head_decode_kernel",
    "nvfp4_decode_tc",
)

RE_FUNC_CONST = re.compile(r"\[\[\s*function_constant\s*\(\s*\d+\s*\)\s*\]\]")
RE_NO_AUTOTUNE = re.compile(r"//\s*hybridafd:no-autotune\s*\([^)]+\)")
RE_CUDA_OP_DEF = re.compile(r'op\s*==\s*"([A-Za-z0-9_]+)"')
RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
RE_LINE_COMMENT = re.compile(r"//[^\n]*")


def _strip_c_comments(source: str) -> str:
    return RE_LINE_COMMENT.sub("", RE_BLOCK_COMMENT.sub("", source))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_cuda_table_ops(repo_root: Path) -> list[str]:
    table_path = repo_root / "cuda" / "tuning_table.cuh"
    text = table_path.read_text(encoding="utf-8")
    start = text.find("default_cfg_for(")
    end = text.find("class TuningTable", start if start >= 0 else 0)
    section = text[start:end] if (start >= 0 and end > start) else text
    ops: list[str] = []
    for match in RE_CUDA_OP_DEF.finditer(section):
        op = match.group(1)
        if op not in ops:
            ops.append(op)
    return ops


def check_metal_shaders_contract(repo_root: Path) -> list[str]:
    """Verify every Metal shader outside baselines declares function_constant or opt-out."""
    violations: list[str] = []
    metal_dir = repo_root / "metal"
    baselines_dir = (metal_dir / "kernels" / "baselines").resolve()

    shader_files: list[Path] = []
    for path in sorted(metal_dir.rglob("*.metal")):
        rp = path.resolve()
        if baselines_dir in rp.parents or rp == baselines_dir:
            continue
        shader_files.append(path)

    if not shader_files:
        violations.append("No production .metal shaders discovered under metal/ or metal/kernels/.")
        return violations

    for path in shader_files:
        rel = path.relative_to(repo_root)
        text = path.read_text(encoding="utf-8")
        if not RE_FUNC_CONST.search(text) and not RE_NO_AUTOTUNE.search(text):
            violations.append(
                f"{rel}: missing [[function_constant(N)]] parameterization "
                f"(or explicit `// hybridafd:no-autotune (<reason>)` opt-out)."
            )
    return violations


def check_metal_quant_families_contract(repo_root: Path) -> list[str]:
    """Verify every metal/kernels/<quant>_moe.metal has baseline, driver, referee, and defaults."""
    violations: list[str] = []
    kernels_dir = repo_root / "metal" / "kernels"
    baselines_dir = kernels_dir / "baselines"
    quant_shaders = sorted(kernels_dir.glob("*_moe.metal"))

    if not quant_shaders:
        violations.append("No metal/kernels/*_moe.metal quant shaders found.")
        return violations

    tune_metal_src = (repo_root / "metal" / "tune_metal.mm").read_text(encoding="utf-8")
    tune_runner_src = (repo_root / "tools" / "tune_runner.py").read_text(encoding="utf-8")
    eval_path = repo_root / "tools" / "kernel_search" / "evaluate.py"
    defaults_files = sorted((repo_root / "tuning").glob("defaults_*.json"))
    if not defaults_files:
        violations.append("tuning/: no per-quant tuning/defaults_*.json files found.")
        return violations
    default_entries: list[dict] = []
    for df in defaults_files:
        ddoc = _load_json(df)
        default_entries.extend(ddoc.get("entries") or [])

    # Verify evaluate.py (when present) uses QUANT_DEFAULTS / resolve_quant_spec from tools.tune_runner.
    if eval_path.is_file():
        evaluate_src = eval_path.read_text(encoding="utf-8")
        if "QUANT_DEFAULTS" not in evaluate_src and "resolve_quant_spec" not in evaluate_src:
            violations.append(
                "tools/kernel_search/evaluate.py does not import QUANT_DEFAULTS / resolve_quant_spec from tools.tune_runner."
            )

    active_quants: set[str] | None = None
    cat_path = repo_root / "models" / "catalog.json"
    if cat_path.is_file():
        cat_doc = _load_json(cat_path)
        cat_models = cat_doc.get("models") or []
        if isinstance(cat_models, list) and cat_models:
            active_quants = {str(m.get("quant_family") or "") for m in cat_models if isinstance(m, dict)}
    has_full_baseline_set = len(list(baselines_dir.glob("*_baseline.metal"))) > 1 if baselines_dir.is_dir() else False

    for shader in quant_shaders:
        quant = shader.name.removesuffix("_moe.metal")
        baseline = baselines_dir / f"{quant}_baseline.metal"
        if (active_quants is None or quant in active_quants) and not baseline.is_file():
            violations.append(
                f"metal/kernels/{shader.name}: missing baseline shader {baseline.relative_to(repo_root)}."
            )
        if quant in LAB_ONLY_METAL_QUANTS:
            continue
        if f'"{quant}"' not in tune_metal_src:
            violations.append(
                f'metal/tune_metal.mm: missing quant registration for "{quant}".'
            )
        if "_moe.metal" not in tune_metal_src or "_baseline.metal" not in tune_metal_src:
            violations.append(
                "metal/tune_metal.mm: missing _moe.metal / _baseline.metal shader path resolution."
            )
        if f'"{quant}"' not in tune_runner_src:
            violations.append(
                f"tools/tune_runner.py: QUANT_DEFAULTS missing registration for quant `{quant}`."
            )

        expected_tag = METAL_QUANT_TAGS.get(quant, quant)
        q_def_path = repo_root / "tuning" / f"defaults_{quant}.json"
        if not q_def_path.is_file():
            violations.append(
                f"tuning/defaults_{quant}.json: missing per-quant defaults table for Metal quant `{quant}`."
            )
            continue
        q_def_entries = (_load_json(q_def_path).get("entries") or [])
        matching_ops = {
            e.get("op")
            for e in q_def_entries
            if e.get("parity_ok") is True
            and (
                str(e.get("quant") or "").startswith(quant)
                or e.get("quant") == expected_tag
            )
        }
        for required_op in ("gate_up_glu", "down_combine"):
            if required_op not in matching_ops:
                violations.append(
                    f"tuning/defaults_{quant}.json: missing parity_ok=true `{required_op}` default for Metal quant `{quant}` (`{expected_tag}`)."
                )
    return violations


def check_metal_workers_contract(repo_root: Path) -> list[str]:
    """Verify every metal/*_moe_worker.zig imports tuning_loader.zig and specializes pipelines."""
    violations: list[str] = []
    workers = sorted((repo_root / "metal").glob("*_moe_worker.zig"))
    if not workers:
        violations.append("No metal/*_moe_worker.zig serving workers discovered.")
        return violations

    for worker in workers:
        rel = worker.relative_to(repo_root)
        text = worker.read_text(encoding="utf-8")
        if RE_NO_AUTOTUNE.search(text):
            continue
        if '@import("tuning_loader.zig")' not in text:
            violations.append(f'{rel}: must import `@import("tuning_loader.zig")`.')
        if "SpecializedTable" not in text and "compileSpecializedPipeline" not in text:
            violations.append(
                f"{rel}: must specialize/dispatch autotuned pipelines via SpecializedTable or compileSpecializedPipeline."
            )
        if "TuningConfig.load(" not in text and "TuningConfig.loadEx(" not in text:
            violations.append(
                f"{rel}: must load tuning configuration via TuningConfig.load(...) or TuningConfig.loadEx(...)."
            )
    return violations


def check_cuda_engine_dispatch_contract(repo_root: Path) -> list[str]:
    """Forbid direct `<<<...>>>` launches of autotuned CUDA kernels in engine `.cu` files."""
    violations: list[str] = []
    cuda_dir = repo_root / "cuda"
    engine_files = [
        p
        for p in sorted(cuda_dir.glob("*.cu"))
        if p.name != "tune_kernels.cu" and not p.name.startswith("test_")
    ]
    if not engine_files:
        violations.append("No CUDA serving engine `.cu` files discovered under cuda/.")
        return violations

    kernel_pat = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in CUDA_AUTOTUNED_KERNELS) + r")\b"
        r"(?:\s*<[^>]*>)?\s*<<<"
    )
    for cu_file in engine_files:
        rel = cu_file.relative_to(repo_root)
        stripped = _strip_c_comments(cu_file.read_text(encoding="utf-8"))
        for match in kernel_pat.finditer(stripped):
            lineno = stripped[: match.start()].count("\n") + 1
            violations.append(
                f"{rel}:{lineno}: direct hardcoded launch of autotuned kernel `{match.group(1)}<<<...>>>`; "
                f"route through its `dispatch_*` / `launch_*` wrapper backed by cuda/tuning_table.cuh."
            )

    main_engine = cuda_dir / "hybrid_afd_engine.cu"
    if main_engine.is_file():
        engine_text = main_engine.read_text(encoding="utf-8")
        if "hybridafd::cuda_tuning::init_from_env" not in engine_text:
            violations.append(
                "cuda/hybrid_afd_engine.cu: must initialize tuning table via hybridafd::cuda_tuning::init_from_env()."
            )
    return violations


def check_cuda_ops_coverage_contract(repo_root: Path) -> list[str]:
    """Verify every op in cuda/tuning_table.cuh has defaults, sm_120/sm_121 tables, and sweep coverage."""
    violations: list[str] = []
    ops = _extract_cuda_table_ops(repo_root)
    if not ops:
        violations.append("Could not extract any CUDA ops from cuda/tuning_table.cuh default_cfg_for().")
        return violations

    tune_cu_path = repo_root / "cuda" / "tune_kernels.cu"
    tune_cu_src = tune_cu_path.read_text(encoding="utf-8") if tune_cu_path.is_file() else None
    table_paths = (
        repo_root / "tuning" / "defaults_mxfp4.json",
        repo_root / "tuning" / "sm_120_mxfp4.json",
        repo_root / "tuning" / "sm_121_mxfp4.json",
    )
    loaded_tables = {p: _load_json(p) for p in table_paths}

    for op in ops:
        for tpath, doc in loaded_tables.items():
            entries = doc.get("entries") or []
            has_ok = any(e.get("op") == op and e.get("parity_ok") is True for e in entries)
            if not has_ok:
                violations.append(
                    f"{tpath.relative_to(repo_root)}: missing parity_ok=true entry for CUDA op `{op}`."
                )
        if tune_cu_src is not None and f'"{op}"' not in tune_cu_src:
            violations.append(
                f"cuda/tune_kernels.cu: missing autotuner sweep coverage for CUDA op `{op}`."
            )

    # Bidirectional check: every CUDA op in tuning tables must exist in default_cfg_for() and avoid _vN suffixes
    op_set = set(ops)
    versioned_op_rx = re.compile(r"_v[0-9]+[a-z]?$")
    cuda_cfg_keys = ("nw", "mt", "sk", "stages", "chunk_r")
    checked_cuda_entries = 0
    for tpath, doc in loaded_tables.items():
        is_cuda_table = tpath.name.startswith("sm_")
        for entry in doc.get("entries") or []:
            eop = str(entry.get("op") or "")
            if not eop:
                continue
            cfg = entry.get("cfg")
            is_cuda_entry = is_cuda_table or (
                isinstance(cfg, dict) and any(k in cfg for k in cuda_cfg_keys)
            )
            if not is_cuda_entry:
                continue
            checked_cuda_entries += 1
            if eop not in op_set:
                violations.append(
                    f"{tpath.relative_to(repo_root)}: CUDA op `{eop}` not found in cuda/tuning_table.cuh default_cfg_for()."
                )
            if versioned_op_rx.search(eop):
                violations.append(
                    f"{tpath.relative_to(repo_root)}: CUDA op `{eop}` uses forbidden sequential version suffix."
                )
    if checked_cuda_entries == 0:
        violations.append("Bidirectional CUDA op coverage check inspected 0 CUDA entries (vacuous check).")
    return violations


_CUDA_GLOBAL_RX = re.compile(
    r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\("
)


def check_cuda_zero_dead_globals_contract(repo_root: Path) -> list[str]:
    """Verify every __global__ CUDA kernel in cuda/kernels_sm120_*.cuh is referenced by a launcher/caller."""
    violations: list[str] = []
    cuda_dir = repo_root / "cuda"
    if not cuda_dir.is_dir():
        return violations
    header_files = sorted(cuda_dir.glob("kernels_sm120_*.cuh"))
    if not header_files:
        return violations

    # Collect searchable CUDA/C++ corpus across cuda/ and coordinators/
    corpus_parts: list[str] = []
    for p in sorted(cuda_dir.glob("*")):
        if p.is_file() and p.suffix in {".cu", ".cuh", ".h", ".cpp"}:
            corpus_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    coord_dir = repo_root / "coordinators"
    if coord_dir.is_dir():
        for p in sorted(coord_dir.rglob("*")):
            if p.is_file() and p.suffix in {".cu", ".cuh", ".h", ".cpp", ".zig"}:
                corpus_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    corpus = "\n".join(corpus_parts)

    checked_globals = 0
    for hf in header_files:
        src = hf.read_text(encoding="utf-8")
        for m in _CUDA_GLOBAL_RX.finditer(src):
            checked_globals += 1
            kname = m.group(1)
            # Must be launched with <<<
            launch_rx = re.compile(rf"\b{re.escape(kname)}\s*(?:<[^;{{}}]*>)?\s*<<<")
            if not launch_rx.search(corpus):
                violations.append(
                    f"{hf.relative_to(repo_root)}: dead __global__ kernel `{kname}` has no `<<<` launch site."
                )
    if checked_globals == 0:
        violations.append("Zero __global__ kernels matched in cuda/kernels_sm120_*.cuh (vacuous check).")
    return violations


def check_exported_architectural_naming_contract(repo_root: Path) -> list[str]:
    """Enforce no sequential _v2.._v9 suffixes in exported code filenames or kernel/dispatch symbols."""
    violations: list[str] = []
    seq_ver_rx = re.compile(r"_v[2-9][a-z]?(?![A-Za-z0-9])")

    # 1. Check code filenames across exported source directories (excluding receipts, cards, lab bench script)
    code_dirs = ("cli", "cuda", "metal", "proto", "slicer", "tools", "scripts", "dashboard", "coordinators")
    excluded_files = {"bench/bench_hybrid_v2_10gbe.py"}
    code_exts = {".py", ".zig", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".mm", ".m", ".metal", ".js", ".sh"}
    for dname in code_dirs:
        dpath = repo_root / dname
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in code_exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel in excluded_files or "/__pycache__/" in f"/{rel}":
                continue
            if seq_ver_rx.search(p.stem):
                violations.append(f"{rel}: code filename uses forbidden sequential version suffix.")

    # 2. Check exported __global__, kernel void, dispatch_*, launch_* symbols
    symbol_patterns = (
        ("CUDA __global__", _CUDA_GLOBAL_RX),
        ("Metal kernel", re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")),
        ("dispatch/launch helper", re.compile(r"\b(?:void|bool|int|cudaError_t|inline\s+void|static\s+inline\s+void)\s+((?:dispatch|launch)_[A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(")),
    )
    symbol_targets: list[Path] = []
    for p in (
        list((repo_root / "cuda").glob("kernels_sm120_*.cuh"))
        + list((repo_root / "cuda").glob("kernels_afd_*.cuh"))
        + list((repo_root / "cuda").glob("hybrid_afd_engine.cu"))
        + list((repo_root / "metal" / "kernels").glob("*.metal"))
    ):
        if p.is_file():
            symbol_targets.append(p)

    for fp in sorted(set(symbol_targets)):
        rel = fp.relative_to(repo_root).as_posix()
        src = fp.read_text(encoding="utf-8")
        for kind, rx in symbol_patterns:
            for m in rx.finditer(src):
                sym = m.group(1)
                if seq_ver_rx.search(sym):
                    lno = src.count("\n", 0, m.start()) + 1
                    violations.append(f"{rel}:{lno}: {kind} symbol `{sym}` uses forbidden sequential version suffix.")

    return violations


def check_cuda_batch_invariance_contract(repo_root: Path) -> list[str]:
    """Verify every tuning/sm_*.json table keeps constant (nw, sk) across decode batches."""
    violations: list[str] = []
    tuning_dir = repo_root / "tuning"
    for tbl_path in sorted(tuning_dir.glob("sm_*.json")):
        rel = tbl_path.relative_to(repo_root)
        data = _load_json(tbl_path)
        by_shape: dict[tuple[str, int, int], list[tuple[int, int | None, int | None]]] = {}
        for entry in data.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            batch = int(entry.get("batch") or 0)
            # In TuningTable::lookup even a bucket above the maximum live
            # width can win when no smaller bucket covers the request.
            if batch <= 0:
                batch = int(entry.get("M") or 0)
            if batch <= 0:
                continue
            cfg = entry.get("cfg") if isinstance(entry.get("cfg"), dict) else entry
            key = (str(entry.get("op") or ""), int(entry.get("N") or 0), int(entry.get("K") or 0))
            by_shape.setdefault(key, []).append(
                (batch, cfg.get("nw"), cfg.get("sk"))
            )
        for (op, n_dim, k_dim), vals in sorted(by_shape.items()):
            red_cfgs = {(nw, sk) for _, nw, sk in vals}
            if len(red_cfgs) > 1:
                violations.append(
                    f"{rel}: decode op `{op}` (N={n_dim}, K={k_dim}) varies K-reduction cfg (nw, sk) "
                    f"across decode batches {vals}. A wider verification pass could change the reduction order."
                )
    return violations


def verify_kernel_tuning_contract(repo_root: Path = REPO_ROOT) -> list[str]:
    """Run all Metal and CUDA kernel autotuning architectural contracts; return violations."""
    violations: list[str] = []
    violations.extend(check_metal_shaders_contract(repo_root))
    violations.extend(check_metal_quant_families_contract(repo_root))
    violations.extend(check_metal_workers_contract(repo_root))
    violations.extend(check_cuda_engine_dispatch_contract(repo_root))
    violations.extend(check_cuda_ops_coverage_contract(repo_root))
    violations.extend(check_cuda_batch_invariance_contract(repo_root))
    violations.extend(check_cuda_zero_dead_globals_contract(repo_root))
    violations.extend(check_exported_architectural_naming_contract(repo_root))
    return violations


class TestKernelTuningContract(unittest.TestCase):
    """Architectural guardrails preventing silent kernel autotuning regressions."""

    def test_metal_shaders_declare_function_constants_or_opt_out(self) -> None:
        violations = check_metal_shaders_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_metal_quant_families_have_baselines_driver_referee_and_defaults(self) -> None:
        violations = check_metal_quant_families_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_metal_serving_workers_wire_tuning_loader_and_specialized_pipelines(self) -> None:
        workers = sorted((REPO_ROOT / "metal").glob("*_moe_worker.zig"))
        min_workers = 4 if (REPO_ROOT / "tools" / "kernel_search").is_dir() else 1
        self.assertGreaterEqual(len(workers), min_workers, f"Expected >= {min_workers} Metal worker(s), got {workers}")
        violations = check_metal_workers_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_cuda_engine_forbids_direct_launches_of_autotuned_kernels(self) -> None:
        violations = check_cuda_engine_dispatch_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_cuda_tuning_table_ops_have_defaults_and_autotuner_sweep_coverage(self) -> None:
        ops = _extract_cuda_table_ops(REPO_ROOT)
        self.assertGreaterEqual(len(ops), 10, f"Expected >= 10 CUDA ops in tuning_table.cuh, got {ops}")
        violations = check_cuda_ops_coverage_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_wide_verification_preserves_reductions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tuning").mkdir()
            table = root / "tuning" / "sm_120_mxfp4.json"
            for op, key, before, after in (("bf16_decode_splitk_tc", "sk", 8, 4),
                                           ("q4_gemv_bf16_rows", "nw", 4, 8)):
                with self.subTest(op=op):
                    narrow = {"op": op, "batch": 32, "cfg": {key: before}}
                    wide = {"op": op, "M": 256, key: after}
                    table.write_text(json.dumps({"entries": [narrow, wide]}), encoding="utf-8")
                    self.assertTrue(any(op in msg for msg in check_cuda_batch_invariance_contract(root)))
                    wide[key] = before
                    table.write_text(json.dumps({"entries": [narrow, wide]}), encoding="utf-8")
                    self.assertEqual([], check_cuda_batch_invariance_contract(root))

    def test_cuda_zero_dead_global_kernels(self) -> None:
        violations = check_cuda_zero_dead_globals_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_exported_architectural_naming_forbids_sequential_version_suffixes(self) -> None:
        violations = check_exported_architectural_naming_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_full_contract_helper_passes(self) -> None:
        violations = verify_kernel_tuning_contract(REPO_ROOT)
        self.assertEqual(violations, [], "\n".join(violations))

    def test_contract_catches_unparameterized_metal_and_allows_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metal" / "kernels").mkdir(parents=True)
            bad = root / "metal" / "foo.metal"
            bad.write_text("kernel void foo() {}\n", encoding="utf-8")
            v_bad = check_metal_shaders_contract(root)
            self.assertEqual(len(v_bad), 1)
            self.assertIn("metal/foo.metal", v_bad[0])

            bad.write_text("// hybridafd:no-autotune (trivial elementwise copy)\nkernel void foo() {}\n", encoding="utf-8")
            self.assertEqual(check_metal_shaders_contract(root), [])

    def test_contract_catches_direct_cuda_hardcoded_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cuda").mkdir(parents=True)
            eng = root / "cuda" / "hybrid_afd_engine.cu"
            eng.write_text(
                "void f() {\n"
                "  hybridafd::cuda_tuning::init_from_env();\n"
                "  sm120::bf16_decode_tc_128b_splitk<8, 1><<<dim3(24, 8), 64>>>();\n"
                "}\n",
                encoding="utf-8",
            )
            violations = check_cuda_engine_dispatch_contract(root)
            self.assertEqual(len(violations), 1)
            self.assertIn("bf16_decode_tc_128b_splitk", violations[0])

    def test_negative_catches_dead_launch_bounds_global_and_versioned_cuda_op(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cuda").mkdir(parents=True)
            (root / "tuning").mkdir(parents=True)
            (root / "metal" / "kernels").mkdir(parents=True)

            # 1. Dead __global__ with __launch_bounds__ BEFORE void AND sequential _v4 suffix
            hdr = root / "cuda" / "kernels_sm120_tc.cuh"
            hdr.write_text(
                "__global__ __launch_bounds__(256) void dead_probe_kernel_v4(float* x) { x[0] = 1.0f; }\n",
                encoding="utf-8",
            )
            dead_v = check_cuda_zero_dead_globals_contract(root)
            self.assertTrue(any("dead_probe_kernel_v4" in v for v in dead_v), dead_v)
            name_v = check_exported_architectural_naming_contract(root)
            self.assertTrue(any("dead_probe_kernel_v4" in v for v in name_v), name_v)

            # 2. Unknown + _v3 CUDA op in sm_120_mxfp4.json must be caught by bidirectional op check
            (root / "cuda" / "tuning_table.cuh").write_text(
                'static CudaTemplateCfg default_cfg_for(const std::string& op, int batch) {\n'
                '  if (op == "fp8_decode_tc") return {};\n'
                '  return {};\n'
                '}\n',
                encoding="utf-8",
            )
            valid_entry = {"op": "fp8_decode_tc", "batch": 1, "cfg": {"nw": 4, "mt": 1, "sk": 1}, "parity_ok": True}
            bad_entry = {"op": "rogue_moe_v3", "batch": 1, "cfg": {"nw": 4, "mt": 1, "sk": 1}, "parity_ok": True}
            for fname, entries in (
                ("defaults_mxfp4.json", [valid_entry]),
                ("sm_120_mxfp4.json", [valid_entry, bad_entry]),
                ("sm_121_mxfp4.json", [valid_entry]),
            ):
                (root / "tuning" / fname).write_text(
                    json.dumps({"schema": "hybridafd.tuning.v1", "entries": entries}),
                    encoding="utf-8",
                )
            op_v = check_cuda_ops_coverage_contract(root)
            self.assertTrue(any("rogue_moe_v3" in v and "not found" in v for v in op_v), op_v)
            self.assertTrue(any("rogue_moe_v3" in v and "sequential version suffix" in v for v in op_v), op_v)

            # 3. Cross-batch nw/sk drift in sm_120_mxfp4.json must be caught by batch-invariance check
            (root / "tuning" / "sm_120_mxfp4.json").write_text(
                json.dumps(
                    {
                        "schema": "hybridafd.tuning.v1",
                        "entries": [
                            {"op": "fp8_decode_tc", "batch": 8, "N": 5120, "K": 2304, "cfg": {"nw": 8, "mt": 1, "sk": 1}, "parity_ok": True},
                            {"op": "fp8_decode_tc", "batch": 16, "N": 5120, "K": 2304, "cfg": {"nw": 2, "mt": 2, "sk": 1}, "parity_ok": True},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bi_v = check_cuda_batch_invariance_contract(root)
            self.assertTrue(any("varies K-reduction cfg" in v for v in bi_v), bi_v)


if __name__ == "__main__":
    unittest.main()
