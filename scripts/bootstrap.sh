#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage a clean TensorFold Zig package from the pinned upstream submodule (fb00ac31e, v1.3.8)
# by applying the single surgical module-export patch (patches/0001-tensorfold-afd-core.patch)
# and overlaying HybridAFD's in-tree customized coordinator family modules.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/.build/tf-patched"

OVERLAY_QUANT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --overlay-quant) OVERLAY_QUANT="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --out <dir>)" >&2; exit 2 ;;
  esac
done

# Only an explicitly selected quant may contribute an overlay. Its driver and
# sources must be part of that quant's fingerprint, even in a local build.
OVERLAY=""
if [[ -n "$OVERLAY_QUANT" ]]; then
  OVERLAY="$(python3 - "$REPO_ROOT" "$OVERLAY_QUANT" <<'CHECK_OVERLAY'
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
catalog = json.loads((root / "models" / "catalog.json").read_bytes())
deps = catalog["kernel_deps"].get(sys.argv[2], [])
choices = [x for x in deps if re.fullmatch(r"scripts/[a-z][a-z0-9_]*_overlay[.]sh", x)]
if len(choices) != 1:
    sys.exit("Missing or ambiguous overlay for requested quant")
path = root / choices[0]
if not path.is_file() or path.resolve() != path or choices[0] not in catalog["kernel_dep_roles"]["numerics"]:
    sys.exit("Invalid or untracked build overlay")
print(path)
CHECK_OVERLAY
  )"
fi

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

echo "[bootstrap] Staging clean TensorFold module (${EXPECTED_PIN:0:9}) at ${OUT_DIR}..."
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

echo "[bootstrap] Applying ${#PATCH_FILES[@]} surgical TensorFold module-export patch(es)..."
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

echo "[bootstrap] Overlaying in-tree coordinator family sources..."
for coord_dir in "${REPO_ROOT}/coordinators/"*; do
  [[ -d "${coord_dir}" ]] || continue
  fam="$(basename "${coord_dir}")"
  [[ "${fam}" == "deepseek_v41" || "${fam}" == "common" ]] && continue
  target_fam="${fam}"
  [[ "${fam}" == "glm53_flash" ]] && target_fam="glm"
  if [[ -d "${OUT_DIR}/zig/src/families/${target_fam}" ]]; then
    for zf in "${coord_dir}/"*.zig; do
      [[ -f "${zf}" ]] && cp "${zf}" "${OUT_DIR}/zig/src/families/${target_fam}/"
    done
    for mf in "${coord_dir}/"*.metal; do
      [[ -f "${mf}" ]] && cp "${mf}" "${OUT_DIR}/zig/src/families/${target_fam}/"
    done
    for sub_dir in "${coord_dir}/"*; do
      [[ -d "${sub_dir}" ]] || continue
      sub="$(basename "${sub_dir}")"
      if [[ -d "${OUT_DIR}/zig/src/families/${target_fam}/${sub}" ]]; then
        for zf in "${sub_dir}/"*.zig; do
          [[ -f "${zf}" ]] && cp "${zf}" "${OUT_DIR}/zig/src/families/${target_fam}/${sub}/"
        done
        for mf in "${sub_dir}/"*.metal; do
          [[ -f "${mf}" ]] && cp "${mf}" "${OUT_DIR}/zig/src/families/${target_fam}/${sub}/"
        done
      fi
    done
  fi
done

if [[ -n "$OVERLAY" ]]; then
  bash "$OVERLAY" "$OUT_DIR"
fi

echo "[bootstrap] Ready: ${OUT_DIR}"
