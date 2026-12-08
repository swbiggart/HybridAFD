#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local zero-CI-cost release tarball packager for HybridAFD.
# Packages prebuilt platform binaries built on your own Apple Silicon Mac and
# Linux Blackwell hosts into dist/<version>/ with a verified SHA256SUMS.txt
# ready for `gh release create`.
#
# Usage:
#   # Package local macOS arm64 binaries (after `bash scripts/build_mac.sh`):
#   bash scripts/build_release.sh --version v0.1.0 --target darwin-arm64
#
#   # Package local Linux x86_64 sm_120 binaries (after `bash scripts/build_cuda.sh`):
#   bash scripts/build_release.sh --version v0.1.0 --target linux-x86_64-sm120
#
#   # Package local Linux aarch64 sm_121 binaries (after `bash scripts/build_cuda.sh`):
#   bash scripts/build_release.sh --version v0.1.0 --target linux-aarch64-sm121
#
#   # Generate/refresh SHA256SUMS.txt across all tarballs in dist/<version>/:
#   bash scripts/build_release.sh --version v0.1.0 --checksums-only
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="v$(tr -d '[:space:]' < "$(cd "$(dirname "$0")/.." && pwd)/VERSION" 2>/dev/null || echo '0.2.0')"
TARGET="auto"
OUT_BASE="${REPO_ROOT}/dist"
BUILD_FIRST=0
CHECKSUMS_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --out-dir) OUT_BASE="$2"; shift 2 ;;
    --build) BUILD_FIRST=1; shift ;;
    --checksums-only) CHECKSUMS_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

VERSION="${VERSION#v}"
VERSION="v${VERSION}"
OUT_DIR="${OUT_BASE}/${VERSION}"
mkdir -p "${OUT_DIR}"

detect_target() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "${os}" == "Darwin" && "${arch}" == "arm64" ]]; then
    echo "darwin-arm64"
  elif [[ "${os}" == "Linux" && "${arch}" == "x86_64" ]]; then
    echo "linux-x86_64-sm120"
  elif [[ "${os}" == "Linux" && ("${arch}" == "aarch64" || "${arch}" == "arm64") ]]; then
    echo "linux-aarch64-sm121"
  else
    echo "ERROR: unsupported host ${os}/${arch}; specify --target explicitly" >&2
    exit 1
  fi
}

write_checksums() {
  (
    cd "${OUT_DIR}"
    shopt -s nullglob
    local files=(hybridafd-"${VERSION}"-*.tar.gz)
    if [[ ${#files[@]} -eq 0 ]]; then
      echo "ERROR: no tarballs found in ${OUT_DIR}" >&2
      exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum "${files[@]}" > SHA256SUMS.txt
    else
      shasum -a 256 "${files[@]}" > SHA256SUMS.txt
    fi
  )
  echo "[release] Wrote ${OUT_DIR}/SHA256SUMS.txt:"
  cat "${OUT_DIR}/SHA256SUMS.txt"
}

if [[ "${CHECKSUMS_ONLY}" == "1" ]]; then
  write_checksums
  exit 0
fi

if [[ "${TARGET}" == "auto" ]]; then
  TARGET="$(detect_target)"
fi

STAGE="$(mktemp -d /tmp/hybridafd_rel_stage.XXXXXX)"
trap 'rm -rf "${STAGE}"' EXIT
chmod 0755 "${STAGE}"

mkdir -p "${STAGE}/bin" "${STAGE}/lib"

case "${TARGET}" in
  darwin-arm64)
    if [[ "${BUILD_FIRST}" == "1" ]]; then
      HYBRIDAFD_RELEASE_BUILD=1 bash "${REPO_ROOT}/scripts/build_mac.sh" --cpu apple_m1
    fi
    mac_bins=(hybridafd-mac-worker hybridafd-tune-metal)
    if [[ -d "${REPO_ROOT}/coordinators/qwen4" ]]; then
      mac_bins+=(hybridafd-mac-server)
    fi
    for b in "${mac_bins[@]}"; do
      src="${REPO_ROOT}/.build/bin/${b}"
      if [[ ! -x "${src}" ]]; then
        echo "ERROR: missing ${src}. Run 'bash scripts/build_mac.sh' or pass --build." >&2
        exit 1
      fi
      cp -p "${src}" "${STAGE}/bin/${b}"
    done
    ;;
  linux-x86_64-sm120|linux-aarch64-sm121)
    if [[ "${BUILD_FIRST}" == "1" ]]; then
      HYBRIDAFD_RELEASE_BUILD=1 bash "${REPO_ROOT}/scripts/build_cuda.sh" --cpu baseline
    fi
    linux_bins=(hybridafd-dsv41-server hybridafd-dsv41-rank1 tf-dsv41-engram-pack tf-dsv41-token-map p2p_probe)
    for d in "${REPO_ROOT}/coordinators/"*; do
      if [[ -d "${d}" && "$(basename "${d}")" != "deepseek_v41" ]]; then
        linux_bins+=(hybridafd-server)
        break
      fi
    done
    for b in "${linux_bins[@]}"; do
      src="${REPO_ROOT}/.build/bin/${b}"
      if [[ ! -x "${src}" ]]; then
        echo "ERROR: missing ${src}. Run 'bash scripts/build_cuda.sh' or pass --build." >&2
        exit 1
      fi
      cp -p "${src}" "${STAGE}/bin/${b}"
    done
    lib_src="${REPO_ROOT}/.build/lib/libdsv41_hybrid_afd.so"
    if [[ ! -f "${lib_src}" ]]; then
      echo "ERROR: missing ${lib_src}. Run 'bash scripts/build_cuda.sh' or pass --build." >&2
      exit 1
    fi
    cp -p "${lib_src}" "${STAGE}/lib/libdsv41_hybrid_afd.so"
    ;;
  *)
    echo "ERROR: unsupported --target '${TARGET}' (expected darwin-arm64, linux-x86_64-sm120, or linux-aarch64-sm121)" >&2
    exit 2
    ;;
esac

cp -p "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/THIRD_PARTY_NOTICES.md" "${STAGE}/"
TF_NOTICES="${REPO_ROOT}/third_party/tensorfold/THIRD_PARTY_NOTICES.md"
TF_LICENSES="${REPO_ROOT}/third_party/tensorfold/LICENSES"
if [[ ! -f "${TF_NOTICES}" || ! -f "${TF_LICENSES}/MIT.txt" ]]; then
  echo "ERROR: missing TensorFold attribution under third_party/tensorfold/ (run 'git submodule update --init --depth 1 third_party/tensorfold')." >&2
  exit 1
fi
mkdir -p "${STAGE}/licenses/tensorfold/LICENSES"
cp -p "${TF_NOTICES}" "${STAGE}/licenses/tensorfold/THIRD_PARTY_NOTICES.md"
cp -p "${TF_LICENSES}/"* "${STAGE}/licenses/tensorfold/LICENSES/"

# Hard binary hygiene gate: refuse to package binaries with leaked build-host paths or absolute RUNPATHs
# (SIGPIPE-safe: grep -aEq reads files directly without a pipe, and readelf output is captured before grep)
for art in "${STAGE}/bin/"* "${STAGE}/lib/"*; do
  [[ -f "${art}" ]] || continue
  if grep -aEq '(/Users/|/home/|[A-Za-z0-9_-]+\.lan([^A-Za-z0-9_.-]|$))' "${art}"; then  # preflight:allow
    echo "ERROR: release binary hygiene gate failed: private path/hostname leaked in ${art}" >&2
    if command -v strings >/dev/null 2>&1; then
      strings -a "${art}" | grep -E '(/Users/|/home/|[A-Za-z0-9_-]+\.lan\b)' | head -n 5 >&2 || true  # preflight:allow
    fi
    exit 1
  fi
  if command -v readelf >/dev/null 2>&1 && [[ "${TARGET}" == linux-* ]]; then
    rpath_lines="$(readelf -d "${art}" 2>/dev/null | grep -E 'RUNPATH|RPATH' || true)"
    if [[ -n "${rpath_lines}" ]] && grep -Eq '(\[|:)/' <<< "${rpath_lines}"; then
      echo "ERROR: release binary hygiene gate failed: absolute RUNPATH/RPATH in ${art} (expected \$ORIGIN/../lib)" >&2
      echo "${rpath_lines}" >&2
      exit 1
    fi
  fi
done

# Normalize directory permissions (never ship 0700 staging root) and scrub macOS xattrs
chmod 0755 "${STAGE}"
find "${STAGE}" -type d -exec chmod 0755 {} +
if command -v xattr >/dev/null 2>&1; then
  xattr -cr "${STAGE}" 2>/dev/null || true
fi

TARBALL="${OUT_DIR}/hybridafd-${VERSION}-${TARGET}.tar.gz"
TAR_EXTRA=()
if tar --version 2>&1 | grep -qi 'bsdtar'; then
  TAR_EXTRA=(--no-mac-metadata --no-xattrs --uid 0 --gid 0 --uname root --gname wheel)
elif tar --version 2>&1 | grep -qi 'GNU tar'; then
  TAR_EXTRA=(--no-xattrs --owner=0 --group=0 --numeric-owner)
fi
COPYFILE_DISABLE=1 tar ${TAR_EXTRA[@]+"${TAR_EXTRA[@]}"} -C "${STAGE}" -czf "${TARBALL}" .
echo "[release] Packaged: ${TARBALL} ($(du -h "${TARBALL}" | awk '{print $1}'))"

write_checksums

echo ""
echo "[release] Upload all platform tarballs + SHA256SUMS.txt to GitHub Releases when ready:"
echo "  gh release create ${VERSION} ${OUT_DIR}/hybridafd-${VERSION}-*.tar.gz ${OUT_DIR}/SHA256SUMS.txt --title \"HybridAFD ${VERSION}\""
