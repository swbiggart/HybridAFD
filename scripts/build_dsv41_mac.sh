#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the DeepSeek-V4.1 Apple Silicon Metal 4 standalone server and its Engram tools:
#   - hybridafd-dsv41-mac-server, tf-dsv41-engram-pack, tf-dsv41-token-map
#
# Usage:
#   scripts/build_dsv41_mac.sh [--cpu apple_m1|native|<zig-cpu>] [--out <dir>]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_TREE="${REPO_ROOT}/.build/tf-patched"
BIN_DIR="${REPO_ROOT}/.build/bin"
FAMILY="deepseek_v41"
CPU_MODEL="${HYBRIDAFD_CPU:-}"
MACOS_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET:-26.0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU_MODEL="$2"; shift 2 ;;
    --out) BIN_DIR="${2}/bin"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --cpu <cpu> --out <dir>)" >&2; exit 2 ;;
  esac
done

if [[ -z "${CPU_MODEL}" && "${HYBRIDAFD_RELEASE_BUILD:-0}" == "1" ]]; then
  CPU_MODEL="apple_m1"
fi
if [[ "${CPU_MODEL}" == "baseline" ]]; then
  CPU_MODEL="apple_m1"
fi
ZIG_CPU_FLAGS=()
if [[ -n "${CPU_MODEL}" && "${CPU_MODEL}" != "native" ]]; then
  ZIG_CPU_FLAGS+=("-Dcpu=${CPU_MODEL}")
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: build_dsv41_mac.sh must be run on macOS (Apple Silicon)." >&2
  exit 1
fi
command -v xcrun >/dev/null 2>&1 || { echo "ERROR: Full Xcode required (xcrun)." >&2; exit 1; }
command -v zig >/dev/null 2>&1 || { echo "ERROR: zig not found in PATH." >&2; exit 1; }
MACOS_SDK="$(xcrun --show-sdk-path 2>/dev/null || true)"
mkdir -p "${BIN_DIR}"

OVERLAY_SRC="${REPO_ROOT}/coordinators/${FAMILY}/overlay"
OVERLAY_DST="${BUILD_TREE}/zig/src/families/${FAMILY}"
restage() {
  # Leave the shared staged tree exactly as bootstrap produces it for every other build.
  bash "${REPO_ROOT}/scripts/bootstrap.sh" --out "${BUILD_TREE}" >/dev/null
}
bash "${REPO_ROOT}/scripts/bootstrap.sh" --out "${BUILD_TREE}"
trap restage EXIT
if [[ ! -d "${OVERLAY_SRC}" || ! -d "${OVERLAY_DST}" ]]; then
  echo "ERROR: missing DeepSeek-V4.1 overlay sources or staged family directory." >&2
  exit 2
fi
echo "[build_dsv41_mac] Overlaying ${FAMILY} standalone Metal sources..."
cp -R "${OVERLAY_SRC}/." "${OVERLAY_DST}/"

echo "[build_dsv41_mac] Building hybridafd-dsv41-mac-server + Engram tools (Metal 4 standalone, ReleaseFast, macOS >= ${MACOS_DEPLOYMENT_TARGET}, cpu=${CPU_MODEL:-native})..."
(
  cd "${REPO_ROOT}"
  zig build -Dmode=dsv41_server "-Dmacos-sdk=${MACOS_SDK}" "-Dmacos-min=${MACOS_DEPLOYMENT_TARGET}" \
    ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast dsv41-mac-server
)
for bin in hybridafd-dsv41-mac-server tf-dsv41-engram-pack tf-dsv41-token-map; do
  cp "${REPO_ROOT}/zig-out/bin/${bin}" "${BIN_DIR}/${bin}"
  strip "${BIN_DIR}/${bin}"
done
vtool -set-build-version macos "${MACOS_DEPLOYMENT_TARGET}" "${MACOS_DEPLOYMENT_TARGET}" \
  -replace -output "${BIN_DIR}/hybridafd-dsv41-mac-server.vtool" "${BIN_DIR}/hybridafd-dsv41-mac-server"
mv "${BIN_DIR}/hybridafd-dsv41-mac-server.vtool" "${BIN_DIR}/hybridafd-dsv41-mac-server"
codesign --force --sign - "${BIN_DIR}/hybridafd-dsv41-mac-server" >/dev/null
echo "[build_dsv41_mac] Built: ${BIN_DIR}/hybridafd-dsv41-mac-server, tf-dsv41-engram-pack, tf-dsv41-token-map"
