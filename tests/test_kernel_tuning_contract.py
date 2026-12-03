"""Deterministic architectural contract tests for HybridAFD kernel autotuning.

Enforces that every Metal 4 shader, serving worker, and Blackwell CUDA hot kernel
stays wired through compile-time autotuning (Metal ``[[function_constant(N)]]``
and CUDA ``cuda/tuning_table.cuh`` template dispatchers) with matching baselines,
autotuner sweeps, and ``tuning/defaults.json`` fallback coverage.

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

# Optional non-public quant families excluded from the v0.1.0 public autotuner sweep.
LAB_ONLY_METAL_QUANTS: frozenset[str] = frozenset()

# Autotuned CUDA template kernels that MUST NEVER be launched directly with `<<<...>>>`
# from engine/serving `.cu` files outside `cuda/tune_kernels.cu` and `cuda/test_*.cu`.
CUDA_AUTOTUNED_KERNELS: tuple[str, ...] = (
    "fp8_decode_tc_u4_128b_v3",
    "fp8_decode_dual_u4_128b_v3",
    "bf16_decode_tc_v3",
    "bf16_decode_tc_128b_sk_v3",
    "fp8_gemm_bm128_v3",
    "bf16_gemm_v3",
    "moe_gu_prefill_v3f",
    "moe_down_prefill_v3",
    "bf16_lm_head_decode_kernel",
    "nvfp4_decode_v3",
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
    defaults_doc = _load_json(repo_root / "tuning" / "defaults.json")
    default_entries = defaults_doc.get("entries") or []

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
        if (has_full_baseline_set or active_quants is None or quant in active_quants) and not baseline.is_file():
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
        matching_ops = {
            e.get("op")
            for e in default_entries
            if e.get("parity_ok") is True
            and (
                str(e.get("quant") or "").startswith(quant)
                or e.get("quant") == expected_tag
            )
        }
        for required_op in ("gate_up_glu", "down_combine"):
            if required_op not in matching_ops:
                violations.append(
                    f"tuning/defaults.json: missing parity_ok=true `{required_op}` default for Metal quant `{quant}` (`{expected_tag}`)."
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
        if "TuningConfig.load(" not in text:
            violations.append(
                f"{rel}: must load tuning configuration via TuningConfig.load(...)."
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
        repo_root / "tuning" / "defaults.json",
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
    return violations


def verify_kernel_tuning_contract(repo_root: Path = REPO_ROOT) -> list[str]:
    """Run all Metal and CUDA kernel autotuning architectural contracts; return violations."""
    violations: list[str] = []
    violations.extend(check_metal_shaders_contract(repo_root))
    violations.extend(check_metal_quant_families_contract(repo_root))
    violations.extend(check_metal_workers_contract(repo_root))
    violations.extend(check_cuda_engine_dispatch_contract(repo_root))
    violations.extend(check_cuda_ops_coverage_contract(repo_root))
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
                "  k120_v3::bf16_decode_tc_128b_sk_v3<8, 1><<<dim3(24, 8), 64>>>();\n"
                "}\n",
                encoding="utf-8",
            )
            violations = check_cuda_engine_dispatch_contract(root)
            self.assertEqual(len(violations), 1)
            self.assertIn("bf16_decode_tc_128b_sk_v3", violations[0])


if __name__ == "__main__":
    unittest.main()
