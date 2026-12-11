// SPDX-License-Identifier: Apache-2.0
// Host-side C++17 tuning table bridge for Qwen4-35B-A3B CUDA coordinator.
// Compiled and linked directly into `hybridafd-server` by Zig's `qwen4` build
// module so `zig/src/families/qwen4/cuda_gpu.zig` dispatches `qwen4_gemv_bf16`
// (`nw=4` vs `nw=8`) live from `cuda/tuning_table.cuh` + `HYBRIDAFD_TUNING_JSON`.

#include "tuning_table.cuh"
#include "kv_paged_batch.cuh"

extern "C" int qwen4_afd_tuning_init(const char* explicit_path) {
  return hybridafd::cuda_tuning::init_from_env(explicit_path) ? 1 : 0;
}

extern "C" int qwen4_afd_tuning_loaded(void) {
  return hybridafd::cuda_tuning::get_table().loaded() ? 1 : 0;
}

extern "C" const char* qwen4_afd_tuning_source_path(void) {
  const auto& p = hybridafd::cuda_tuning::get_table().source_path();
  return p.empty() ? "" : p.c_str();
}

extern "C" int qwen4_afd_select_bf16_decode_nw(int rows, int N, int K) {
  const auto& tbl = hybridafd::cuda_tuning::get_table();
  const auto cfg = tbl.lookup("q4_gemv_bf16_rows", rows, N, K);
  return (cfg.nw == 8) ? 8 : 4;
}
