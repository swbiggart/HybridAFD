#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build HybridAFD CUDA coordinators on Linux (x86_64 RTX sm_120a or aarch64 DGX Spark sm_121a):
#   - libdsv41_hybrid_afd.so       (Blackwell CUDA master engine for DeepSeek-V4.1-Flash)
#   - hybridafd-dsv41-server       (DeepSeek-V4.1-Flash HybridAFD OpenAI coordinator)
#   - hybridafd-server             (Multi-family CUDA OpenAI coordinator, when additional families are present)
#   - p2p_probe                    (CUDA P2P / NVLink capability probe)
#
# Usage:
#   scripts/build_cuda.sh [--arch sm_120a|sm_121a] [--target all|dsv41|native|lib] [--cpu baseline|native|<zig-cpu>] [--out <dir>]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_TREE="${REPO_ROOT}/.build/tf-patched"
OUT_DIR="${REPO_ROOT}/.build"
TARGET="all"
CUDA_SM_ARCH=""
CPU_MODEL="${HYBRIDAFD_CPU:-}"

OVERLAY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch) CUDA_SM_ARCH="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --cpu) CPU_MODEL="$2"; shift 2 ;;
    --overlay-quant) OVERLAY_ARGS=(--overlay-quant "$2"); shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1 (expected --arch sm_120a|sm_121a --target all|dsv41|native|lib --cpu <cpu> --out <dir>)" >&2; exit 2 ;;
  esac
done

HOST_ARCH="$(uname -m)"
if [[ -z "${CUDA_SM_ARCH}" ]]; then
  if [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
    CUDA_SM_ARCH="sm_121a"
  else
    CUDA_SM_ARCH="sm_120a"
  fi
fi
case "${CUDA_SM_ARCH}" in
  sm_120a|sm_121a) ;;
  *)
    echo "ERROR: unsupported --arch '${CUDA_SM_ARCH}' (supported: sm_120a, sm_121a)" >&2
    exit 2
    ;;
esac
if [[ -z "${CPU_MODEL}" && "${HYBRIDAFD_RELEASE_BUILD:-0}" == "1" ]]; then
  CPU_MODEL="baseline"
fi

ZIG_CPU_FLAGS=()
CXX_CPU_FLAGS=()
NVCC_CPU_OPT=""
if [[ -n "${CPU_MODEL}" && "${CPU_MODEL}" != "native" ]]; then
  ZIG_CPU_FLAGS+=("-Dcpu=${CPU_MODEL}")
  if [[ "${HOST_ARCH}" == "x86_64" ]]; then
    case "${CPU_MODEL}" in
      baseline) CXX_CPU_FLAGS+=("-march=x86-64"); NVCC_CPU_OPT=",-march=x86-64" ;;
      x86_64_v2) CXX_CPU_FLAGS+=("-march=x86-64-v2"); NVCC_CPU_OPT=",-march=x86-64-v2" ;;
      x86_64_v3) CXX_CPU_FLAGS+=("-march=x86-64-v3"); NVCC_CPU_OPT=",-march=x86-64-v3" ;;
      x86_64_v4) CXX_CPU_FLAGS+=("-march=x86-64-v4"); NVCC_CPU_OPT=",-march=x86-64-v4" ;;
      *) CXX_CPU_FLAGS+=("-march=${CPU_MODEL//_/-}"); NVCC_CPU_OPT=",-march=${CPU_MODEL//_/-}" ;;
    esac
  elif [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]]; then
    case "${CPU_MODEL}" in
      baseline) CXX_CPU_FLAGS+=("-march=armv8-a"); NVCC_CPU_OPT=",-march=armv8-a" ;;
      *) CXX_CPU_FLAGS+=("-mcpu=${CPU_MODEL//_/-}"); NVCC_CPU_OPT=",-mcpu=${CPU_MODEL//_/-}" ;;
    esac
  fi
fi

CUDA_COMPUTE_ARCH="${CUDA_SM_ARCH/sm_/compute_}"
BIN_DIR="${OUT_DIR}/bin"
LIB_DIR="${OUT_DIR}/lib"
mkdir -p "${BIN_DIR}" "${LIB_DIR}"

command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc not found in PATH." >&2; exit 1; }
command -v zig >/dev/null 2>&1 || { echo "ERROR: zig 0.17.0 not found in PATH." >&2; exit 1; }
command -v strip >/dev/null 2>&1 || { echo "ERROR: strip (binutils) not found in PATH." >&2; exit 1; }

build_lib() {
  echo "[build_cuda] Building libdsv41_hybrid_afd.so (${HOST_ARCH}, ${CUDA_SM_ARCH}, cpu=${CPU_MODEL:-native})..."
  local nccl_flags=()
  local nccl_libs=()
  local has_nccl=0
  for h in /usr/include/nccl.h /usr/local/cuda/include/nccl.h /usr/local/cuda/targets/sbsa-linux/include/nccl.h /usr/local/cuda/targets/x86_64-linux/include/nccl.h; do
    if [[ -f "${h}" ]]; then
      has_nccl=1
      break
    fi
  done
  if [[ "${has_nccl}" == "1" ]]; then
    nccl_libs=(-lnccl)
  else
    echo "[build_cuda] libnccl-dev header not found; compiling libdsv41_hybrid_afd.so with -DHYBRIDAFD_NO_NCCL"
    nccl_flags=(-DHYBRIDAFD_NO_NCCL)
  fi

  local cuda_lib_flags=()
  for d in /usr/local/cuda/lib64 /usr/local/cuda/targets/sbsa-linux/lib /usr/local/cuda/targets/x86_64-linux/lib; do
    if [[ -d "${d}" ]]; then
      cuda_lib_flags+=(-L"${d}")
    fi
  done

  (
    cd "${REPO_ROOT}"
    nvcc -O3 -std=c++17 -gencode="arch=${CUDA_COMPUTE_ARCH},code=${CUDA_SM_ARCH}" \
      -Xcompiler "-fPIC,-ffile-prefix-map=${REPO_ROOT}=.${NVCC_CPU_OPT}" -shared \
      "${nccl_flags[@]}" \
      -Iproto -Icuda \
      cuda/hybrid_afd_engine.cu \
      -o "${LIB_DIR}/libdsv41_hybrid_afd.so" \
      "${cuda_lib_flags[@]}" -lcudart -lcublas "${nccl_libs[@]}" -lpthread
  )
  strip --strip-unneeded "${LIB_DIR}/libdsv41_hybrid_afd.so"
  echo "[build_cuda] Built: ${LIB_DIR}/libdsv41_hybrid_afd.so"

  if [[ ! -f "${REPO_ROOT}/cuda/tp_rank1_main.cpp" ]]; then
    echo "ERROR: Missing required TP rank-1 daemon source: ${REPO_ROOT}/cuda/tp_rank1_main.cpp" >&2
    exit 1
  fi
  local hybridafd_ver="0.0.0-dev"
  if [[ -f "${REPO_ROOT}/VERSION" ]]; then
    hybridafd_ver="$(tr -d '[:space:]' < "${REPO_ROOT}/VERSION")"
  fi
  (
    cd "${REPO_ROOT}"
    g++ -O3 -std=c++17 ${CXX_CPU_FLAGS[@]+"${CXX_CPU_FLAGS[@]}"} \
      "-DHYBRIDAFD_VERSION=\"${hybridafd_ver}\"" \
      "-ffile-prefix-map=${REPO_ROOT}=." \
      -Icuda cuda/tp_rank1_main.cpp \
      -L"${LIB_DIR}" -Wl,-rpath,'$ORIGIN/../lib' -ldsv41_hybrid_afd -lpthread \
      -o "${BIN_DIR}/hybridafd-dsv41-rank1"
  )
  strip -s "${BIN_DIR}/hybridafd-dsv41-rank1"
  echo "[build_cuda] Built: ${BIN_DIR}/hybridafd-dsv41-rank1"

  (
    cd "${REPO_ROOT}"
    nvcc -O3 -std=c++17 -gencode="arch=${CUDA_COMPUTE_ARCH},code=${CUDA_SM_ARCH}" \
      -Xcompiler "-ffile-prefix-map=${REPO_ROOT}=.${NVCC_CPU_OPT}" \
      planner/p2p_probe.cu \
      -o "${BIN_DIR}/p2p_probe" "${cuda_lib_flags[@]}" -lcudart
  )
  strip -s "${BIN_DIR}/p2p_probe"
  echo "[build_cuda] Built: ${BIN_DIR}/p2p_probe"
}

build_ergo_lib() {
  local src_cu="${REPO_ROOT}/cuda/ergo_afd_engine.cu"
  if [[ ! -f "${src_cu}" ]]; then
    echo "ERROR: ${src_cu} not found; cannot build libergo_hybrid_afd.so." >&2
    exit 1
  fi
  echo "[build_cuda] Building libergo_hybrid_afd.so (${HOST_ARCH}, ${CUDA_SM_ARCH}, cpu=${CPU_MODEL:-native})..."
  local nccl_flags=()
  local nccl_libs=()
  local has_nccl=0
  for h in /usr/include/nccl.h /usr/local/cuda/include/nccl.h /usr/local/cuda/targets/sbsa-linux/include/nccl.h /usr/local/cuda/targets/x86_64-linux/include/nccl.h; do
    if [[ -f "${h}" ]]; then
      has_nccl=1
      break
    fi
  done
  if [[ "${has_nccl}" == "1" ]]; then
    nccl_libs=(-lnccl)
  else
    echo "[build_cuda] libnccl-dev header not found; compiling libergo_hybrid_afd.so with -DHYBRIDAFD_NO_NCCL"
    nccl_flags=(-DHYBRIDAFD_NO_NCCL)
  fi
  local cuda_lib_flags=()
  for d in /usr/local/cuda/lib64 /usr/local/cuda/targets/sbsa-linux/lib /usr/local/cuda/targets/x86_64-linux/lib; do
    if [[ -d "${d}" ]]; then
      cuda_lib_flags+=(-L"${d}")
    fi
  done
  (
    cd "${REPO_ROOT}"
    nvcc -O3 -std=c++17 -gencode="arch=${CUDA_COMPUTE_ARCH},code=${CUDA_SM_ARCH}" \
      -Xcompiler "-fPIC,-ffile-prefix-map=${REPO_ROOT}=.${NVCC_CPU_OPT}" -shared \
      "${nccl_flags[@]}" \
      -Iproto -Icuda \
      cuda/ergo_afd_engine.cu \
      -o "${LIB_DIR}/libergo_hybrid_afd.so" \
      "${cuda_lib_flags[@]}" -lcudart -lcublas "${nccl_libs[@]}" -lpthread
  )
  strip --strip-unneeded "${LIB_DIR}/libergo_hybrid_afd.so"
  echo "[build_cuda] Built: ${LIB_DIR}/libergo_hybrid_afd.so"
}

build_ergo() {
  echo "[build_cuda] Building hybridafd-ergo-server (${HOST_ARCH}, ReleaseFast, cpu=${CPU_MODEL:-native})..."
  (
    cd "${REPO_ROOT}"
    zig build --cache-dir "${REPO_ROOT}/.build/zig-cache" -Dmode=ergo_server \
      ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast -Dafd-lib-dir="${LIB_DIR}" ergo-server
  )
  cp "${REPO_ROOT}/zig-out/bin/hybridafd-ergo-server" "${BIN_DIR}/hybridafd-ergo-server"
  strip -s "${BIN_DIR}/hybridafd-ergo-server"
  echo "[build_cuda] Built: ${BIN_DIR}/hybridafd-ergo-server"
}

bootstrap_tree() {
  bash "${REPO_ROOT}/scripts/bootstrap.sh" --out "${BUILD_TREE}" ${OVERLAY_ARGS[@]+"${OVERLAY_ARGS[@]}"}
}

build_dsv41() {
  echo "[build_cuda] Building hybridafd-dsv41-server + Engram pack tools (${HOST_ARCH}, ReleaseFast, cpu=${CPU_MODEL:-native})..."
  (
    cd "${REPO_ROOT}"
    zig build --cache-dir "${REPO_ROOT}/.build/zig-cache" -Dmode=dsv41_server \
      ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast -Dafd-lib-dir="${LIB_DIR}" dsv41-server
  )
  cp "${REPO_ROOT}/zig-out/bin/hybridafd-dsv41-server" "${BIN_DIR}/hybridafd-dsv41-server"
  cp "${REPO_ROOT}/zig-out/bin/tf-dsv41-engram-pack" "${BIN_DIR}/tf-dsv41-engram-pack"
  cp "${REPO_ROOT}/zig-out/bin/tf-dsv41-token-map" "${BIN_DIR}/tf-dsv41-token-map"
  strip -s "${BIN_DIR}/hybridafd-dsv41-server" "${BIN_DIR}/tf-dsv41-engram-pack" "${BIN_DIR}/tf-dsv41-token-map"
  echo "[build_cuda] Built: ${BIN_DIR}/hybridafd-dsv41-server, ${BIN_DIR}/tf-dsv41-engram-pack, ${BIN_DIR}/tf-dsv41-token-map"
}

build_native() {
  echo "[build_cuda] Building hybridafd-server multi-family CUDA coordinator (${HOST_ARCH}, ${CUDA_SM_ARCH}, cpu=${CPU_MODEL:-native})..."
  local tf_arch="${CUDA_SM_ARCH%a}"
  local nvcc_bin
  nvcc_bin="$(command -v nvcc)"
  (
    cd "${REPO_ROOT}"
    zig build --cache-dir "${REPO_ROOT}/.build/zig-cache" -Dmode=cuda_server \
      ${ZIG_CPU_FLAGS[@]+"${ZIG_CPU_FLAGS[@]}"} -Doptimize=fast -Dgpu="${tf_arch}" -Dnvcc="${nvcc_bin}" cuda-server
  )
  cp "${REPO_ROOT}/zig-out/bin/hybridafd-server" "${BIN_DIR}/hybridafd-server"
  strip -s "${BIN_DIR}/hybridafd-server"
  echo "[build_cuda] Built: ${BIN_DIR}/hybridafd-server"
}

has_extra_coordinators() {
  [[ -f "${REPO_ROOT}/coordinators/native_cuda_dispatch.zig" ]]
}

case "${TARGET}" in
  lib)
    build_lib
    ;;
  ergo-lib)
    build_ergo_lib
    ;;
  dsv41)
    build_lib
    bootstrap_tree
    build_dsv41
    ;;
  ergo)
    build_ergo_lib
    bootstrap_tree
    build_ergo
    ;;
  native)
    if ! has_extra_coordinators; then
      echo "ERROR: multi-family native coordinator target is not included in this release (expected --target all|dsv41|ergo|lib|ergo-lib)." >&2
      exit 2
    fi
    bootstrap_tree
    build_native
    ;;
  all)
    # Independent targets share a read-only bootstrap and publish distinct outputs.
    # Opt in on build hosts with sufficient CPU and RAM. Wait for every producer,
    # including on failure, before allowing the staging directory to be inspected.
    if [[ "${HYBRIDAFD_PARALLEL_BUILD:-0}" == 1 ]]; then
      bootstrap_tree
      jobs_to_wait=()
      if has_extra_coordinators; then
        (build_native) &
        jobs_to_wait+=("$!")
      fi
      (build_lib; build_dsv41) &
      jobs_to_wait+=("$!")
      if [[ -f "${REPO_ROOT}/cuda/ergo_afd_engine.cu" ]]; then
        (build_ergo_lib; build_ergo) &
        jobs_to_wait+=("$!")
      fi
      build_rc=0
      for producer in "${jobs_to_wait[@]}"; do
        wait "$producer" || build_rc=1
      done
      exit "$build_rc"
    fi
    build_lib
    bootstrap_tree
    build_dsv41
    if [[ -f "${REPO_ROOT}/cuda/ergo_afd_engine.cu" ]]; then
      build_ergo_lib
      build_ergo
    fi
    if has_extra_coordinators; then
      build_native
    fi
    ;;
  *)
    echo "ERROR: unknown --target '${TARGET}' (expected all|dsv41|ergo|native|lib|ergo-lib)" >&2
    exit 2
    ;;
esac
