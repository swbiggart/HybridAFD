#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare a clean, patched TensorFold build tree from the pinned upstream submodule (fb00ac31e, v1.3.8)
# by applying the surgical hook patches and overlaying in-tree coordinators, protocol, and Metal workers.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/.build/tf-patched"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --out <dir>)" >&2; exit 2 ;;
  esac
done

PIN_FILE="${REPO_ROOT}/third_party/TENSORFOLD_PIN"
if [[ ! -f "${PIN_FILE}" ]]; then
  echo "ERROR: missing ${PIN_FILE}; refusing to build against an unpinned TensorFold checkout." >&2
  exit 1
fi
EXPECTED_PIN="$(tr -d '[:space:]' < "${PIN_FILE}")"
if [[ ! "${EXPECTED_PIN}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: invalid 40-hex commit SHA in ${PIN_FILE}: '${EXPECTED_PIN}'" >&2
  exit 1
fi

TF_SUB="${REPO_ROOT}/third_party/tensorfold"
if [[ ! -d "${TF_SUB}/zig" ]]; then
  echo "[bootstrap] Initializing third_party/tensorfold submodule..."
  git -C "${REPO_ROOT}" submodule update --init --depth 1 third_party/tensorfold
fi

TF_SUB_REAL="$(cd "${TF_SUB}" && pwd -P)"
REPO_ROOT_REAL="$(cd "${REPO_ROOT}" && pwd -P)"
TF_TOP="$(git -c safe.directory='*' -C "${TF_SUB}" rev-parse --show-toplevel 2>/dev/null || true)"
TF_TOP_REAL=""
if [[ -n "${TF_TOP}" && -d "${TF_TOP}" ]]; then
  TF_TOP_REAL="$(cd "${TF_TOP}" && pwd -P)"
fi

TF_HEAD=""
if [[ -n "${TF_TOP_REAL}" && "${TF_TOP_REAL}" == "${TF_SUB_REAL}" ]]; then
  TF_HEAD="$(git -c safe.directory='*' -C "${TF_SUB}" rev-parse --verify HEAD 2>/dev/null || true)"
fi

if [[ -n "${TF_HEAD}" ]]; then
  if [[ "${TF_HEAD}" != "${EXPECTED_PIN}" ]]; then
    echo "ERROR: third_party/tensorfold HEAD (${TF_HEAD}) != third_party/TENSORFOLD_PIN (${EXPECTED_PIN})" >&2
    exit 1
  fi
  if [[ "${HYBRIDAFD_RELEASE_BUILD:-0}" == "1" ]]; then
    TF_DIRTY="$(git -c safe.directory='*' -C "${TF_SUB}" status --porcelain 2>/dev/null || true)"
    if [[ -n "${TF_DIRTY}" ]]; then
      echo "ERROR: third_party/tensorfold working tree is dirty under HYBRIDAFD_RELEASE_BUILD=1:" >&2
      printf '%s\n' "${TF_DIRTY}" >&2
      exit 1
    fi
  fi
  REPO_TOP="$(git -c safe.directory='*' -C "${REPO_ROOT}" rev-parse --show-toplevel 2>/dev/null || true)"
  if [[ -n "${REPO_TOP}" && -d "${REPO_TOP}" && "$(cd "${REPO_TOP}" && pwd -P)" == "${REPO_ROOT_REAL}" ]]; then
    GITLINK_SHA="$(git -c safe.directory='*' -C "${REPO_ROOT}" ls-tree HEAD third_party/tensorfold 2>/dev/null | awk '$2=="commit" {print $3; exit}')"
    if [[ -n "${GITLINK_SHA}" && "${GITLINK_SHA}" != "${EXPECTED_PIN}" ]]; then
      echo "ERROR: superproject gitlink HEAD third_party/tensorfold (${GITLINK_SHA}) != third_party/TENSORFOLD_PIN (${EXPECTED_PIN})" >&2
      exit 1
    fi
  fi
else
  ENV_SHA="${HYBRIDAFD_TENSORFOLD_SHA:-}"
  if [[ -z "${ENV_SHA}" || "${ENV_SHA}" != "${EXPECTED_PIN}" ]]; then
    echo "ERROR: third_party/tensorfold has no valid git HEAD and HYBRIDAFD_TENSORFOLD_SHA ('${ENV_SHA}') != third_party/TENSORFOLD_PIN (${EXPECTED_PIN})" >&2
    exit 1
  fi
fi

echo "[bootstrap] Staging clean TensorFold build tree (${EXPECTED_PIN:0:9}) at ${OUT_DIR}..."
rm -rf "${OUT_DIR}"
mkdir -p "$(dirname "${OUT_DIR}")"
cp -R "${TF_SUB}" "${OUT_DIR}"
rm -rf "${OUT_DIR}/.git"

PATCH_FILES=()
for p in "${REPO_ROOT}/patches/"*.patch; do
  [[ -f "$p" ]] || continue
  PATCH_FILES+=("$p")
done
if [[ ${#PATCH_FILES[@]} -eq 0 ]]; then
  echo "ERROR: no patches/*.patch found under ${REPO_ROOT}/patches" >&2
  exit 1
fi

echo "[bootstrap] Applying ${#PATCH_FILES[@]} TensorFold hook patch(es)..."
(
  cd "${OUT_DIR}"
  git init -q
  cat "${PATCH_FILES[@]}" | git apply --check -
  for p in "${PATCH_FILES[@]}"; do
    echo "[bootstrap]   applying $(basename "$p")..."
    git apply "$p"
  done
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
mkdir -p "${OUT_DIR}/zig/src/families/deepseek_v41/metal/common"
cp "${REPO_ROOT}/metal/tuning_loader.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/wire_safety.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/ep_rdma.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/tb5_rdma.h" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/tb5_rdma.c" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
cp "${REPO_ROOT}/metal/afd_moe_worker.zig" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
if [[ -d "${REPO_ROOT}/metal/common" ]]; then
  cp "${REPO_ROOT}/metal/common/"*.zig "${OUT_DIR}/zig/src/families/deepseek_v41/metal/common/"
fi
for extra_worker in "${REPO_ROOT}/metal/"*_moe_worker.zig; do
  [[ -f "${extra_worker}" ]] || continue
  [[ "$(basename "${extra_worker}")" == "afd_moe_worker.zig" ]] && continue
  cp "${extra_worker}" "${OUT_DIR}/zig/src/families/deepseek_v41/metal/"
done
cp -R "${REPO_ROOT}/metal/kernels/." "${OUT_DIR}/zig/src/families/deepseek_v41/metal/kernels/"
cp "${REPO_ROOT}/metal/draft_head_q8.metal" "${OUT_DIR}/zig/kernels/metal/deepseek_v41/"

FAMILIES_PATCH="${REPO_ROOT}/patches/0002-tensorfold-afd-families.patch"
if [[ -f "${FAMILIES_PATCH}" ]] && grep -q 'affine_worker_core\.zig' "${FAMILIES_PATCH}"; then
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
    target_fns = (
        "pub fn package(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) struct { pkg: *std.Build.Module, host: *std.Build.Module } {",
        "pub fn engine(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, optimize: std.builtin.OptimizeMode) *std.Build.Module {",
        "pub fn steps(b: *std.Build, metal: *std.Build.Module, sources: *std.Build.Module, test_step: *std.Build.Step) void {",
    )
    for fn_sig in target_fns:
        idx = txt.find(fn_sig)
        if idx < 0:
            sys.exit(
                f"ERROR: zig/build/dsv41_metal.zig anchor missing for macOS target rewrite: {fn_sig}"
            )
        brace_start = idx + len(fn_sig) - 1
        depth = 0
        end_idx = -1
        in_str = False
        in_line_comment = False
        i = brace_start
        while i < len(txt):
            ch = txt[i]
            if in_line_comment:
                if ch == "\n":
                    in_line_comment = False
            elif in_str:
                if ch == "\\" and i + 1 < len(txt):
                    i += 1
                elif ch == '"':
                    in_str = False
            else:
                if ch == "/" and i + 1 < len(txt) and txt[i + 1] == "/":
                    in_line_comment = True
                    i += 1
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i + 1
                        break
            i += 1
        if end_idx < 0:
            sys.exit(f"ERROR: unbalanced braces in zig/build/dsv41_metal.zig for: {fn_sig}")
        body = txt[brace_start + 1 : end_idx - 1]
        patched_body = "\n    const mt = metal.resolved_target orelse b.graph.host;" + body.replace("b.graph.host", "mt")
        txt = txt[: brace_start + 1] + patched_body + txt[end_idx - 1 :]
    if "pub fn hostSteps(" in txt:
        hs_idx = txt.find("pub fn hostSteps(")
        hs_end = txt.find("\npub fn ", hs_idx + 1)
        hs_block = txt[hs_idx:] if hs_end < 0 else txt[hs_idx:hs_end]
        if "b.graph.host" not in hs_block or ".target = mt" in hs_block:
            sys.exit("ERROR: hostSteps(b) in zig/build/dsv41_metal.zig must remain on b.graph.host, not mt.")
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
