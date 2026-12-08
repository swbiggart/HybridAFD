#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the hardened Apple Silicon Metal 4 / NAX routed-MoE worker, standalone server, and autotuner on macOS:
#   - hybridafd-mac-worker   (MXFP4/FP8/BF16, metal/afd_moe_worker.zig)
#   - hybridafd-mac-server   (Standalone Apple Silicon Metal 4 server, when standalone Metal dispatch is present)
#   - hybridafd-tune-metal   (Metal 4 autotuner & structural search driver, metal/tune_metal.mm)
#
# Usage:
#   scripts/build_mac.sh [--target all|mxfp4|server|tune|affine] [--cpu apple_m1|native|<zig-cpu>]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_TREE="${REPO_ROOT}/.build/tf-patched"
BIN_DIR="${REPO_ROOT}/.build/bin"
TARGET="all"
CPU_MODEL="${HYBRIDAFD_CPU:-}"

MACOS_DEPLOYMENT_TARGET="${MACOS_DEPLOYMENT_TARGET:-26.0}"
ZIG_MACOS_TARGET="aarch64-macos.${MACOS_DEPLOYMENT_TARGET}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --cpu) CPU_MODEL="$2"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --target all|mxfp4|server|tune|affine --cpu <cpu>)" >&2; exit 2 ;;
  esac
done

if [[ -z "${CPU_MODEL}" && "${HYBRIDAFD_RELEASE_BUILD:-0}" == "1" ]]; then
  CPU_MODEL="apple_m1"
fi
if [[ "${CPU_MODEL}" == "baseline" ]]; then
  CPU_MODEL="apple_m1"
fi

ZIG_CPU_FLAGS=()
CLANG_CPU_FLAGS=()
if [[ -n "${CPU_MODEL}" && "${CPU_MODEL}" != "native" ]]; then
  ZIG_CPU_FLAGS+=("-Dcpu=${CPU_MODEL}")
  CLANG_CPU_FLAGS+=("-mcpu=${CPU_MODEL//_/-}")
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "ERROR: build_mac.sh must be run on macOS (Apple Silicon)." >&2
  exit 1
fi

command -v xcrun >/dev/null 2>&1 || { echo "ERROR: Full Xcode + Metal Toolchain required (xcrun metal)." >&2; exit 1; }
MACOS_SDK="$(xcrun --show-sdk-path 2>/dev/null || true)"
mkdir -p "${BIN_DIR}"

build_tune_metal() {
  local hybridafd_ver="0.0.0-dev"
  if [[ -f "${REPO_ROOT}/VERSION" ]]; then
    hybridafd_ver="$(tr -d '[:space:]' < "${REPO_ROOT}/VERSION")"
  fi
  echo "[build_mac] Building hybridafd-tune-metal ${hybridafd_ver} (metal/tune_metal.mm, macOS >= ${MACOS_DEPLOYMENT_TARGET}, cpu=${CPU_MODEL:-native})..."
  (
    cd "${REPO_ROOT}"
    /usr/bin/clang++ -O3 -std=c++17 -fobjc-arc "-mmacosx-version-min=${MACOS_DEPLOYMENT_TARGET}" \
      ${CLANG_CPU_FLAGS[@]+"${CLANG_CPU_FLAGS[@]}"} \
      "-DHYBRIDAFD_VERSION=\"${hybridafd_ver}\"" \
      "-ffile-prefix-map=${REPO_ROOT}=." \
      -framework Metal -framework Foundation \
      metal/tune_metal.mm -o "${BIN_DIR}/hybridafd-tune-metal"
  )
  strip "${BIN_DIR}/hybridafd-tune-metal"
  echo "[build_mac] Built: ${BIN_DIR}/hybridafd-tune-metal"
}

if [[ "${TARGET}" == "tune" ]]; then
  build_tune_metal
  exit 0
fi

command -v zig >/dev/null 2>&1 || { echo "ERROR: zig not found in PATH." >&2; exit 1; }
bash "${REPO_ROOT}/scripts/bootstrap.sh" --out "${BUILD_TREE}"

build_mxfp4() {
  echo "[build_mac] Building hybridafd-mac-worker (MXFP4/NVFP4/FP8/BF16, ReleaseFast, ${ZIG_MACOS_TARGET}, cpu=${CPU_MODEL:-native})..."
  (
    cd "${REPO_ROOT}"
    zig build -Dmode=mac_worker "-Dtarget=${ZIG_MACOS_TARGET}" "-Dmacos-sdk=${MACOS_SDK}" "-Dmacos-min=${MACOS_DEPLOYMENT_TARGET}" \
      ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast mac-worker
  )
  cp "${REPO_ROOT}/zig-out/bin/hybridafd-mac-worker" "${BIN_DIR}/hybridafd-mac-worker"
  strip "${BIN_DIR}/hybridafd-mac-worker"
  echo "[build_mac] Built: ${BIN_DIR}/hybridafd-mac-worker"
}

build_mac_server() {
  if [[ ! -f "${REPO_ROOT}/coordinators/native_metal_dispatch.zig" ]]; then
    echo "ERROR: standalone Metal 4 server requires coordinators/native_metal_dispatch.zig (not present in this release)." >&2
    exit 2
  fi
  echo "[build_mac] Building hybridafd-mac-server (Metal 4 standalone, ReleaseFast, macOS >= ${MACOS_DEPLOYMENT_TARGET}, cpu=${CPU_MODEL:-native})..."
  (
    cd "${REPO_ROOT}"
    zig build -Dmode=mac_server "-Dmacos-sdk=${MACOS_SDK}" "-Dmacos-min=${MACOS_DEPLOYMENT_TARGET}" \
      ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast mac-server
  )
  cp "${REPO_ROOT}/zig-out/bin/hybridafd-mac-server" "${BIN_DIR}/hybridafd-mac-server"
  strip "${BIN_DIR}/hybridafd-mac-server"
  vtool -set-build-version macos "${MACOS_DEPLOYMENT_TARGET}" "${MACOS_DEPLOYMENT_TARGET}" \
    -replace -output "${BIN_DIR}/hybridafd-mac-server.vtool" "${BIN_DIR}/hybridafd-mac-server"
  mv "${BIN_DIR}/hybridafd-mac-server.vtool" "${BIN_DIR}/hybridafd-mac-server"
  codesign --force --sign - "${BIN_DIR}/hybridafd-mac-server" >/dev/null
  echo "[build_mac] Built: ${BIN_DIR}/hybridafd-mac-server"
}


case "${TARGET}" in
  all)
    build_mxfp4
    if [[ -f "${REPO_ROOT}/coordinators/native_metal_dispatch.zig" ]]; then
      build_mac_server
    fi
    build_tune_metal
    ;;
  mxfp4)  build_mxfp4 ;;
  server) build_mac_server ;;
  *)
    echo "ERROR: unknown --target '${TARGET}' (expected all|mxfp4|server|tune|affine)" >&2
    exit 2
    ;;
esac
