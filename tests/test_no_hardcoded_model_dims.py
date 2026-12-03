"""Permanent CI anti-hardcode gate: zero hardcoded model dimensions in proto/, metal/, cuda/."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Scoped synthetic-benchmark / autotuner files that intentionally sweep fixed synthetic test shapes.
EXEMPT_RELPATHS = {
    "cuda/tune_kernels.cu",
    "cuda/test_fp8_wire.cpp",
    "cuda/test_tuning_table.cpp",
    "metal/tune_metal.mm",
}

BANNED_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "proto_hardcoded_dims",
        re.compile(r"^\s*#\s*define\s+AFD_(?:HIDDEN_DIM|TOPK)\b"),
        "Protocol headers must negotiate hidden_dim/topk dynamically via AFD_OP_MODEL_INFO.",
    ),
    (
        "c_abi_hardcoded_dims",
        re.compile(r"^\s*(?:#\s*define\s+AFD_API_(?:VOCAB|HIDDEN)\b|pub\s+const\s+AFD_API_(?:VOCAB|HIDDEN)\b)"),
        "C ABI must query vocab/hidden dynamically via afd_get_model_dims().",
    ),
    (
        "zig_worker_hardcoded_dims",
        re.compile(r"^\s*const\s+(?:HIDDEN|WIDTH|INTER|EXPERTS|TOPK|TOTAL_LAYERS|VOCAB)\s*(?::\s*u\d+)?\s*=\s*(?:5120|6144|7168|2304|3072|1152|384|128|60|40|6|4|129280|c\.AFD_API_VOCAB)\b"),
        "Metal workers and Zig bridge must load model geometry dynamically from config.json / afd_get_model_dims().",
    ),
    (
        "cuda_engine_hardcoded_constexpr",
        re.compile(
            r"^\s*static\s+constexpr\s+(?:uint32_t|size_t|int)\s+"
            r"(?:NUM_LAYERS|H_DIM|HEADS_FULL|HEADS_LOCAL|HEAD_DIM|Q_LORA|O_GROUPS_L|O_LORA|"
            r"IX_HEADS|IX_DIM|N_EXPERTS|EXP_W_FULL|EXP_W_LOCAL|VOCAB_SIZE|VOCAB_LOCAL|"
            r"CED_CONE_MAX|EXP_STRIDE|EXP_W1_OFF|EXP_S1_OFF|EXP_W3_OFF|EXP_S3_OFF|EXP_W2_OFF|EXP_S2_OFF)\s*="
        ),
        "CUDA engine and kernel headers must pass runtime ModelSpec / ExpLayout instead of file-scope constexpr model dims.",
    ),
    (
        "literal_topk6_stride",
        re.compile(r"\b(?:R|Rm|o_off|o_len|row_off|ro|MAX_DEC_ROWS|coff\[\d+\]|coff\[c\])\s*\*\s*6\b"),
        "Router/MoE top-k strides must use runtime TOPK/spec.topk rather than literal `* 6`.",
    ),
    (
        "literal_engram_or_hidden_6144",
        re.compile(r"(?:\*\s*6144u?\b|,\s*6144\s*[,)])"),
        "Hidden/Engram dimensions must come from runtime ModelSpec (H_DIM/ENGRAM_ROW_W), never literal 6144.",
    ),
    (
        "literal_fp8_scale_stride_192",
        re.compile(r"\bR\s*\*\s*192\b"),
        "FP8 scale buffer stride must be derived dynamically (max(H_DIM, ENGRAM_ROW_W) / 32), never literal 192.",
    ),
    (
        "literal_layers_20_boundary",
        re.compile(r"\blayers\[20\]"),
        "CED boundary layer index must use runtime CED_BOUNDARY/spec.ced_boundary, never literal layers[20].",
    ),
    (
        "literal_ndev_lt_2",
        re.compile(r"\bndev\s*<\s*2\b"),
        "GPU count check must compare against runtime TP_WORLD/spec.tp_size rather than literal `ndev < 2`.",
    ),
)

SCAN_TARGETS = (
    "proto/afd_protocol.h",
    "cuda/afd_protocol.h",
    "cuda/afd_client.h",
    "cuda/afd_engine_api.h",
    "cuda/hybrid_afd_engine.cu",
    "cuda/kernels_sm120.cuh",
    "cuda/kernels_sm120_v2.cuh",
    "cuda/kernels_sm120_v3.cuh",
    "cuda/zig_bridge/c_abi.zig",
    "cuda/zig_bridge/backend.zig",
    "metal/afd_moe_worker.zig",
)


def find_hardcoded_model_dim_violations(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return a list of `<relpath>:<lineno>: <rule> — <msg>` strings for any violations."""
    violations: list[str] = []
    targets: list[str] = list(SCAN_TARGETS)
    metal_dir = repo_root / "metal"
    if metal_dir.is_dir():
        for worker in sorted(metal_dir.glob("*_moe_worker.zig")):
            rel_w = worker.relative_to(repo_root).as_posix()
            if rel_w not in targets:
                targets.append(rel_w)
    for rel in targets:
        if rel in EXEMPT_RELPATHS:
            continue
        path = repo_root / rel
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if "no-hardcode:allow" in line or stripped.startswith("//"):
                continue
            for rule_id, pattern, msg in BANNED_RULES:
                if pattern.search(line):
                    violations.append(f"{rel}:{lineno}: [{rule_id}] {msg} -> {line.strip()}")
    return violations


class TestNoHardcodedModelDims(unittest.TestCase):
    def test_zero_hardcoded_model_dims_in_proto_metal_cuda(self) -> None:
        violations = find_hardcoded_model_dim_violations(REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            "Hardcoded model dimensions found (must be loaded dynamically via ModelSpec / config.json / AFD_OP_MODEL_INFO):\n"
            + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
