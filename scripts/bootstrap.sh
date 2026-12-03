#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare a clean, patched TensorFold build tree from the pinned upstream submodule (95ae40817)
# by applying the tiny surgical hook patch and overlaying in-tree coordinators, protocol, and Metal workers.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/.build/tf-patched"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --out <dir>)" >&2; exit 2 ;;
  esac
done

TF_SUB="${REPO_ROOT}/third_party/tensorfold"
if [[ ! -d "${TF_SUB}/zig" ]]; then
  echo "[bootstrap] Initializing third_party/tensorfold submodule..."
  git -C "${REPO_ROOT}" submodule update --init --depth 1 third_party/tensorfold
fi

echo "[bootstrap] Staging clean TensorFold build tree at ${OUT_DIR}..."
rm -rf "${OUT_DIR}"
mkdir -p "$(dirname "${OUT_DIR}")"
cp -R "${TF_SUB}" "${OUT_DIR}"
rm -rf "${OUT_DIR}/.git"

echo "[bootstrap] Applying patches/0001-tensorfold-afd-hooks.patch..."
(
  cd "${OUT_DIR}"
  git init -q
  git apply --check "${REPO_ROOT}/patches/0001-tensorfold-afd-hooks.patch"
  git apply "${REPO_ROOT}/patches/0001-tensorfold-afd-hooks.patch"
  rm -rf .git
)

echo "[bootstrap] Overlaying in-tree coordinators..."
mkdir -p "${OUT_DIR}/zig/src/families/deepseek_v41/hybrid_afd"
cp "${REPO_ROOT}/coordinators/deepseek_v41/"*.zig "${OUT_DIR}/zig/src/families/deepseek_v41/hybrid_afd/"
cp "${REPO_ROOT}/proto/afd_protocol.h" "${OUT_DIR}/zig/src/families/deepseek_v41/hybrid_afd/"

for coord_dir in "${REPO_ROOT}/coordinators/"*; do
  [[ -d "${coord_dir}" ]] || continue
  fam="$(basename "${coord_dir}")"
  [[ "${fam}" == "deepseek_v41" ]] && continue
  if [[ -d "${OUT_DIR}/zig/src/families/${fam}" ]]; then
    cp "${coord_dir}/"*.zig "${OUT_DIR}/zig/src/families/${fam}/"
  fi
done

echo "[bootstrap] Overlaying Apple Silicon Metal 4 worker sources..."
mkdir -p "${OUT_DIR}/zig/src/families/deepseek_v41/metal/kernels"
cp "${REPO_ROOT}/metal/tuning_loader.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/wire_safety.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/ep_rdma.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/tb5_rdma.h" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/tb5_rdma.c" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/afd_moe_worker.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
for extra_worker in "${REPO_ROOT}/metal/"*_moe_worker.zig; do
  [[ -f "${extra_worker}" ]] || continue
  [[ "$(basename "${extra_worker}")" == "afd_moe_worker.zig" ]] && continue
  cp "${extra_worker}" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
done
cp "${REPO_ROOT}/metal/kernels/"*.metal "${OUT_DIR}/zig/src/families/deepseek_v41/metal/kernels/"
cp "${REPO_ROOT}/metal/draft_head_q8.metal" "${OUT_DIR}/zig/kernels/metal/deepseek_v41/"

if grep -q 'affine_worker_core\.zig' "${REPO_ROOT}/patches/0001-tensorfold-afd-hooks.patch" 2>/dev/null; then
  cat > "${OUT_DIR}/zig/src/core/affine_worker_core.zig" <<'ZIG'
// SPDX-License-Identifier: Apache-2.0
pub const safetensors = @import("safetensors.zig");
pub const row_projection = @import("row_projection.zig");
pub const affine_mm = @import("affine_mm.zig");
ZIG
fi

# Honor explicit `-Dtarget=aarch64-macos.<ver>` (e.g. 26.0) in macOS Metal worker builds
# instead of pinning to the build host's SDK/OS version via `b.graph.host`.
MACOS_MIN="${MACOS_DEPLOYMENT_TARGET:-26.0}"
MACOS_SDK=""
if [[ "$(uname -s)" == "Darwin" ]] && command -v xcrun >/dev/null 2>&1; then
  MACOS_SDK="$(xcrun --show-sdk-path 2>/dev/null || true)"
fi
python3 - "${OUT_DIR}" "${MACOS_MIN}" "${MACOS_SDK}" <<'PY'
import pathlib, sys

out_dir = pathlib.Path(sys.argv[1])
macos_min = sys.argv[2]
macos_sdk = sys.argv[3]

bz = out_dir / "build.zig"
if bz.is_file():
    txt = bz.read_text(encoding="utf-8")
    # Resolve standardTargetOptions before dsv41_* steps so explicit -Dcpu=<model>
    # (e.g. -Dcpu=baseline on x86_64 CI or -Dcpu=apple_m1 on macOS) applies to
    # all host-targeted binaries (dsv41-hybrid-afd-serve, engram-pack, assets, mac worker).
    target_line = "    const target = b.standardTargetOptions(.{});\n"
    anchor_line = '    @import("zig/build/dsv41_shared.zig").steps(b);\n'
    if target_line not in txt or anchor_line not in txt:
        sys.exit(
            "ERROR: build.zig anchor missing for portable -Dcpu host-target patch; "
            "refusing to fall back silently to runner-native CPU."
        )
    txt = txt.replace(target_line, "", 1)
    target_patch = (
        target_line
        + '    if (b.user_input_options.contains("cpu") and target.result.os.tag == b.graph.host.result.os.tag and target.result.cpu.arch == b.graph.host.result.cpu.arch) {\n'
        + "        b.graph.host = target;\n"
        + "    }\n"
        + anchor_line
    )
    txt = txt.replace(anchor_line, target_patch, 1)
    old = "const budget_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);"
    new = (
        "const metal_target = if (target.result.os.tag == .macos) target else b.graph.host;\n"
        "        const budget_mods = metalEngineModules(b, metal_target, .Debug, draft_ids);"
    )
    if old in txt:
        txt = txt.replace(old, new, 1)
    bz.write_text(txt, encoding="utf-8")

dm = out_dir / "zig/build/dsv41_metal.zig"
if dm.is_file():
    txt = dm.read_text(encoding="utf-8")
    txt = txt.replace("b.graph.host", "mt")
    for fn_sig in (
        "pub fn package(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) struct { pkg: *std.Build.Module, host: *std.Build.Module } {",
        "pub fn engine(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) *std.Build.Module {",
        "pub fn steps(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, test_step: *std.Build.Step) void {",
    ):
        if fn_sig in txt:
            txt = txt.replace(fn_sig, fn_sig + "\n    const mt = metal.resolved_target orelse b.graph.host;", 1)
    txt = txt.replace(
        '.flags = &.{"-O3"}',
        f'.flags = &.{{ "-O3", "-mmacosx-version-min={macos_min}" }}',
    )
    if macos_sdk:
        sdk_lines = (
            f'    afd_mod.addSystemFrameworkPath(.{{ .cwd_relative = "{macos_sdk}/System/Library/Frameworks" }});\n'
            f'    afd_mod.addLibraryPath(.{{ .cwd_relative = "{macos_sdk}/usr/lib" }});\n'
            f'    afd_mod.addSystemIncludePath(.{{ .cwd_relative = "{macos_sdk}/usr/include" }});\n'
            f'    metal.addSystemFrameworkPath(.{{ .cwd_relative = "{macos_sdk}/System/Library/Frameworks" }});\n'
            f'    metal.addLibraryPath(.{{ .cwd_relative = "{macos_sdk}/usr/lib" }});\n'
            "    afd_mod.addIncludePath"
        )
        txt = txt.replace("    afd_mod.addIncludePath", sdk_lines, 1)
        if "const affine_mod = b.createModule" in txt:
            affine_sdk = (
                f'    affine_mod.addSystemFrameworkPath(.{{ .cwd_relative = "{macos_sdk}/System/Library/Frameworks" }});\n'
                f'    affine_mod.addLibraryPath(.{{ .cwd_relative = "{macos_sdk}/usr/lib" }});\n'
                "    const affine_exe ="
            )
            if "    const affine_exe =" in txt:
                txt = txt.replace("    const affine_exe =", affine_sdk, 1)
            else:
                txt = txt.replace(
                    ".root_module = affine_mod",
                    ".root_module = affine_mod",
                )
                # Inject right before the step referencing affine_mod
                import re as _re
                txt = _re.sub(
                    r"(\n    b\.step\([^\n]*affine_mod[^\n]*\))",
                    f'\n    affine_mod.addSystemFrameworkPath(.{{ .cwd_relative = "{macos_sdk}/System/Library/Frameworks" }});\n'
                    f'    affine_mod.addLibraryPath(.{{ .cwd_relative = "{macos_sdk}/usr/lib" }});\\1',
                    txt,
                    count=1,
                )
    dm.write_text(txt, encoding="utf-8")
PY

echo "[bootstrap] Ready: ${OUT_DIR}"
