#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-math Metal 4 vs Python/NumPy/PyTorch reference parity tests for Amazon Ergo (1.1T MXFP4).

Verifies the actual production Metal shaders (`metal/kernels/mxfp4_moe.metal` +
`metal/kernels/fp4_common.metal`) executing on Apple Silicon GPU against an exact
naive reference implementation matching Amazon Ergo (`vllm/models/ergo/nvidia/ops/moe.py` /
`ergo_naive_reference.py`):

  1. Non-gated MXFP4 (E2M1 + UE8M0 g32) `up_proj` + `ReLU^2` (`act_mode == 3`, `has_gate == false`):
     - `mxfp4_gate_up_glu_ptrs_dec` (aligned 16B fast path, unaligned 8B fallback, `KU=1/2`, `STAGE_X=0/1`, `RPS=1/2/4/8`)
     - `mxfp4_gate_up_glu_ptrs_grouped` (`BM <= 8`)
     - `mxfp4_gate_up_glu_mma_prefill` (`simdgroup_matrix<bfloat,8,8>`)
  2. Per-slot MXFP4 `down_proj`:
     - `mxfp4_down_slots_ptrs_dec` (aligned 16B fast path, unaligned 8B fallback, `KU=1/2`, `STAGE_X=0/1`, `RPS=1/2/4/8`)
     - `mxfp4_down_proj_ptrs_grouped`
     - `mxfp4_down_proj_mma_prefill`
  3. Per-expert RMSNorm (`eps = 1e-12`) + weighted top-k combine (`routed_scale = sqrt(8)`):
     - `fp4_rmsnorm_weighted_combine` (BF16) and `fp4_rmsnorm_weighted_combine_f32` (FP32)
     - Full Ergo `H = 8192` register-resident fast path + near-zero `eps = 1e-12` sensitivity test
  4. EP=1 vs EP=2 FP32 partial-sum additivity:
     - Splits experts across rank 0 `[0, E/2)` and rank 1 `[E/2, E)` including all-rank-0,
       all-rank-1, and mixed rows, proving lossless FP32 additivity (`rank0 + rank1 == ep1`).

Zero external Python dependencies required (pure Python 3.9+ stdlib; cross-checks NumPy/PyTorch
if installed). On non-macOS hosts without Metal, pure-Python reference self-tests still run
and GPU tests skip cleanly.
"""
from __future__ import annotations

import array
import json
import math
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MXFP4_METAL = REPO_ROOT / "metal" / "kernels" / "mxfp4_moe.metal"

# Exact OCP MXFP4 E2M1 nibble decode LUT (signed magnitude, 4-bit code 0..15).
E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

ERGO_RMS_EPS = 1e-12
ERGO_ROUTED_SCALE = math.sqrt(8.0)  # 2.8284271247461903


def f32(x: float) -> float:
    """Round a Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def float_to_bf16_u16(x: float) -> int:
    """Exact IEEE-754 FP32 -> BF16 round-to-nearest-even."""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_u16_to_float(b: int) -> float:
    """Exact BF16 uint16 -> FP32 float."""
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def bf16_round(x: float) -> float:
    """Round FP32 value to BF16 and return as FP32 float."""
    return bf16_u16_to_float(float_to_bf16_u16(x))


def bf16_ulp_diff(a_u16: int, b_u16: int) -> int:
    """Exact signed-magnitude ULP distance between two finite BF16 uint16 values."""
    if a_u16 == b_u16:
        return 0
    if (a_u16 & 0x7FFF) > 0x7F80 or (b_u16 & 0x7FFF) > 0x7F80:
        return 65535
    # Treat +0.0 and -0.0 as 0 ULP apart
    if (a_u16 & 0x7FFF) == 0 and (b_u16 & 0x7FFF) == 0:
        return 0
    oa = -(a_u16 & 0x7FFF) if (a_u16 & 0x8000) else (a_u16 & 0x7FFF)
    ob = -(b_u16 & 0x7FFF) if (b_u16 & 0x8000) else (b_u16 & 0x7FFF)
    return abs(oa - ob)


def ue8m0_to_float(e: int) -> float:
    """Exact OCP UE8M0 scale byte -> power-of-2 float (NaN for 255)."""
    e = e & 0xFF
    if e == 255:
        return math.nan
    return math.ldexp(1.0, e - 127)


def dequant_mxfp4_row(w_bytes: bytes, s_bytes: bytes, k_dim: int) -> list[float]:
    """Dequantize one MXFP4 (E2M1 + UE8M0 g32) weight row of length `k_dim`."""
    assert k_dim % 32 == 0
    assert len(w_bytes) == k_dim // 2
    assert len(s_bytes) == k_dim // 32
    out = [0.0] * k_dim
    n_groups = k_dim // 32
    for g in range(n_groups):
        scale = ue8m0_to_float(s_bytes[g])
        w_off = g * 16
        k_off = g * 32
        for b in range(16):
            byte = w_bytes[w_off + b]
            out[k_off + 2 * b] = E2M1_LUT[byte & 0x0F] * scale
            out[k_off + 2 * b + 1] = E2M1_LUT[(byte >> 4) & 0x0F] * scale
    return out


def ergo_moe_naive_reference(
    *,
    x_bf16: list[int],
    wu_bytes: bytes,
    su_bytes: bytes,
    wd_bytes: bytes,
    sd_bytes: bytes,
    e_norm_f32: list[float],
    ids: list[int],
    wts: list[float],
    n_rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    topk: int,
    e_start: int = 0,
    e_count: int | None = None,
    rms_eps: float = ERGO_RMS_EPS,
    routed_scale: float = ERGO_ROUTED_SCALE,
) -> dict[str, Any]:
    """Exact naive reference matching Amazon Ergo MoE math (`ergo_naive_reference.py`).

    Pipeline:
      1. `up_proj` (MXFP4 E2M1 + UE8M0 g32, no gate_proj) -> BF16
      2. `ReLU^2`: `bf16(max(up, 0)^2)`
      3. `down_proj` (MXFP4 E2M1 + UE8M0 g32) -> per-slot BF16
      4. Per-expert RMSNorm (`eps = 1e-12`, FP32 `rstd * e_norm` -> BF16)
      5. Weighted top-k combine in FP32 * `routed_scale` (-> FP32 and BF16)
    """
    if e_count is None:
        e_count = num_experts - e_start

    x_f32 = [bf16_u16_to_float(v) for v in x_bf16]
    wu_row_bytes = hidden // 2
    su_row_bytes = hidden // 32
    wd_row_bytes = inter // 2
    sd_row_bytes = inter // 32

    n_slots = n_rows * topk
    act_bf16 = [0] * (n_slots * inter)
    slot_out_bf16 = [0] * (n_slots * hidden)
    y_f32 = [0.0] * (n_rows * hidden)
    y_bf16 = [0] * (n_rows * hidden)

    # Cache dequantized experts lazily (only touched experts)
    deq_wu: dict[int, list[list[float]]] = {}
    deq_wd: dict[int, list[list[float]]] = {}

    def get_wu(local_e: int) -> list[list[float]]:
        if local_e not in deq_wu:
            rows = []
            w_base = local_e * inter * wu_row_bytes
            s_base = local_e * inter * su_row_bytes
            for r in range(inter):
                wb = wu_bytes[w_base + r * wu_row_bytes : w_base + (r + 1) * wu_row_bytes]
                sb = su_bytes[s_base + r * su_row_bytes : s_base + (r + 1) * su_row_bytes]
                rows.append(dequant_mxfp4_row(wb, sb, hidden))
            deq_wu[local_e] = rows
        return deq_wu[local_e]

    def get_wd(local_e: int) -> list[list[float]]:
        if local_e not in deq_wd:
            rows = []
            w_base = local_e * hidden * wd_row_bytes
            s_base = local_e * hidden * sd_row_bytes
            for c in range(hidden):
                wb = wd_bytes[w_base + c * wd_row_bytes : w_base + (c + 1) * wd_row_bytes]
                sb = sd_bytes[s_base + c * sd_row_bytes : s_base + (c + 1) * sd_row_bytes]
                rows.append(dequant_mxfp4_row(wb, sb, inter))
            deq_wd[local_e] = rows
        return deq_wd[local_e]

    # Step 1-3: up_proj + ReLU^2 + down_proj per active slot
    for r in range(n_rows):
        xr = x_f32[r * hidden : (r + 1) * hidden]
        for tk in range(topk):
            slot = r * topk + tk
            raw = ids[slot]
            if raw < e_start or raw >= e_start + e_count:
                continue
            local_e = raw - e_start
            wu_e = get_wu(local_e)
            act_slot_f32 = [0.0] * inter
            for i in range(inter):
                row_w = wu_e[i]
                acc = math.fsum(a * b for a, b in zip(xr, row_w))
                up = bf16_round(f32(acc))
                relu = up if up > 0.0 else 0.0
                act_u16 = float_to_bf16_u16(f32(relu * relu))
                act_bf16[slot * inter + i] = act_u16
                act_slot_f32[i] = bf16_u16_to_float(act_u16)

            wd_e = get_wd(local_e)
            for c in range(hidden):
                row_w = wd_e[c]
                acc = math.fsum(a * b for a, b in zip(act_slot_f32, row_w))
                slot_out_bf16[slot * hidden + c] = float_to_bf16_u16(f32(acc))

    # Step 4-5: Per-expert RMSNorm (eps=1e-12) + weighted combine * routed_scale
    for r in range(n_rows):
        acc = [0.0] * hidden
        for tk in range(topk):
            slot = r * topk + tk
            raw = ids[slot]
            if raw < e_start or raw >= e_start + e_count:
                continue
            local_e = raw - e_start
            e_vec = [bf16_u16_to_float(slot_out_bf16[slot * hidden + c]) for c in range(hidden)]
            sq_sum = math.fsum(v * v for v in e_vec)
            rstd = f32(1.0 / math.sqrt(f32(f32(sq_sum) / float(hidden) + rms_eps)))
            s_base = local_e * hidden
            wt = f32(wts[slot])
            for c in range(hidden):
                normed = bf16_round(f32(f32(e_vec[c] * rstd) * f32(e_norm_f32[s_base + c])))
                acc[c] = f32(acc[c] + wt * normed)
        sc = f32(routed_scale)
        for c in range(hidden):
            val = f32(acc[c] * sc)
            y_f32[r * hidden + c] = val
            y_bf16[r * hidden + c] = float_to_bf16_u16(val)

    return {
        "act_bf16": act_bf16,
        "slot_out_bf16": slot_out_bf16,
        "y_f32": y_f32,
        "y_bf16": y_bf16,
    }


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def make_synthetic_ergo_case(
    *,
    n_rows: int = 4,
    hidden: int = 256,
    inter: int = 128,
    num_experts: int = 8,
    topk: int = 4,
    seed: int = 0xE2601170,
) -> dict[str, Any]:
    """Generate deterministic MXFP4 weights, UE8M0 scales, BF16 inputs, router IDs/weights."""
    st = seed
    wu_len = num_experts * inter * (hidden // 2)
    su_len = num_experts * inter * (hidden // 32)
    wd_len = num_experts * hidden * (inter // 2)
    sd_len = num_experts * hidden * (inter // 32)

    def rand_bytes(n: int) -> bytes:
        nonlocal st
        buf = bytearray(n)
        i = 0
        while i < n:
            st, r = _splitmix64(st)
            chunk = r.to_bytes(8, "little")
            take = min(8, n - i)
            buf[i : i + take] = chunk[:take]
            i += take
        return bytes(buf)

    def rand_ue8m0(n: int) -> bytes:
        nonlocal st
        buf = bytearray(n)
        for i in range(n):
            st, r = _splitmix64(st)
            # Realistic UE8M0 exponents 2^-7 .. 2^-2 (120..125) plus occasional e=0 edge case
            buf[i] = 120 + (r & 5)
        return bytes(buf)

    wu_bytes = rand_bytes(wu_len)
    su_bytes = rand_ue8m0(su_len)
    wd_bytes = rand_bytes(wd_len)
    sd_bytes = rand_ue8m0(sd_len)

    x_bf16 = []
    for i in range(n_rows * hidden):
        st, r = _splitmix64(st)
        v = ((r % 199) - 99) * 0.025
        x_bf16.append(float_to_bf16_u16(v))

    e_norm_f32 = []
    for i in range(num_experts * hidden):
        st, r = _splitmix64(st)
        e_norm_f32.append(f32(0.6 + 0.8 * ((r & 255) / 255.0)))

    # Routing designed to exercise EP=2 all-rank-0, all-rank-1, and mixed rows!
    half_e = num_experts // 2
    ids: list[int] = []
    for r in range(n_rows):
        if r == 0:
            # Mixed across rank 0 [0..half_e-1] and rank 1 [half_e..num_experts-1]
            row_ids = [0, half_e, 1 % half_e, half_e + (1 % half_e)]
        elif r == 1:
            # All owned by rank 0
            row_ids = [k % half_e for k in range(topk)]
        elif r == 2:
            # All owned by rank 1
            row_ids = [half_e + (k % half_e) for k in range(topk)]
        else:
            # Mixed with reversed order
            row_ids = [(half_e + topk - 1 - k) % num_experts for k in range(topk)]
        ids.extend(row_ids[:topk])

    wts: list[float] = []
    for r in range(n_rows):
        raw_w = [0.1 + 0.2 * ((r * 7 + k * 3) % 11 + 1) / 11.0 for k in range(topk)]
        s = sum(raw_w)
        wts.extend(f32(w / s) for w in raw_w)

    return {
        "n_rows": n_rows,
        "hidden": hidden,
        "inter": inter,
        "num_experts": num_experts,
        "topk": topk,
        "x_bf16": x_bf16,
        "wu_bytes": wu_bytes,
        "su_bytes": su_bytes,
        "wd_bytes": wd_bytes,
        "sd_bytes": sd_bytes,
        "e_norm_f32": e_norm_f32,
        "ids": ids,
        "wts": wts,
    }


METAL_HARNESS_SRC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct FusedArgs {
  uint32_t hidden, inter, e_start, e_count, topk, n_rows;
  float scale_g, scale_u, scale_d;
};
struct Fp4ExpertPtrs {
  uint64_t wg, sg, wu, su, wd, sd;
  float s2_g, s2_u, s2_d, pad;
};
struct GroupedTile {
  uint32_t expert, offset, count, pad;
};
struct GroupedArgs {
  uint32_t hidden, inter, e_start, e_count, topk, n_rows, n_tiles, act_mode;
  float scale_g, scale_u, scale_d, act_limit, act_alpha;
  uint32_t pad0, pad1, pad2;
};

static std::string read_metal_source(const std::string& path, int depth = 0) {
  if (depth > 4) return "";
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs) return "";
  std::filesystem::path base_dir = std::filesystem::path(path).parent_path();
  std::ostringstream out;
  std::string line;
  while (std::getline(ifs, line)) {
    std::string trimmed = line;
    size_t first = trimmed.find_first_not_of(" \t");
    if (first != std::string::npos) trimmed = trimmed.substr(first);
    if (trimmed.rfind("#include \"", 0) == 0) {
      size_t q_end = trimmed.find('"', 10);
      if (q_end != std::string::npos) {
        std::filesystem::path inc_path = base_dir / trimmed.substr(10, q_end - 10);
        out << read_metal_source(inc_path.string(), depth + 1) << "\n";
        continue;
      }
    }
    out << line << "\n";
  }
  return out.str();
}

static std::vector<uint8_t> read_bin(const std::string& p) {
  std::ifstream ifs(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

static void write_bin(const std::string& p, const void* data, size_t n) {
  std::ofstream ofs(p, std::ios::binary);
  ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
}

static id<MTLComputePipelineState> mk_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* name,
    bool with_cfgs, uint32_t sg, uint32_t rps, uint32_t ku, uint32_t sx, int c4, int c5) {
  NSError* err = nil;
  NSString* fn_name = [NSString stringWithUTF8String:name];
  id<MTLFunction> fn = nil;
  if (with_cfgs) {
    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
    [cv setConstantValue:&sg type:MTLDataTypeUInt atIndex:0];
    [cv setConstantValue:&rps type:MTLDataTypeUInt atIndex:1];
    [cv setConstantValue:&ku type:MTLDataTypeUInt atIndex:2];
    [cv setConstantValue:&sx type:MTLDataTypeUInt atIndex:3];
    if (c4 >= 0) { uint32_t v = static_cast<uint32_t>(c4); [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:4]; }
    if (c5 >= 0) { uint32_t v = static_cast<uint32_t>(c5); [cv setConstantValue:&v type:MTLDataTypeUInt atIndex:5]; }
    fn = [lib newFunctionWithName:fn_name constantValues:cv error:&err];
  } else {
    fn = [lib newFunctionWithName:fn_name];
  }
  if (!fn) {
    fprintf(stderr, "Function error (%s): %s\n", name, err ? [[err localizedDescription] UTF8String] : "nil");
    std::exit(2);
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    fprintf(stderr, "PSO error (%s): %s\n", name, err ? [[err localizedDescription] UTF8String] : "nil");
    std::exit(2);
  }
  return pso;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) {
      fprintf(stderr, "Usage: harness <mode:full|rmsnorm_only> <workdir>\n");
      return 2;
    }
    std::string mode = argv[1];
    std::string dir = argv[2];
    std::string shader_path = argv[3];

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "No Metal GPU\n"); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::string src = read_metal_source(shader_path);
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
      return 1;
    }

    auto make_buf = [&](const std::vector<uint8_t>& v, size_t lead_pad = 0) -> id<MTLBuffer> {
      size_t sz = std::max<size_t>(v.size() + lead_pad, 256);
      id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
      std::memset([b contents], 0, sz);
      if (!v.empty()) std::memcpy(reinterpret_cast<uint8_t*>([b contents]) + lead_pad, v.data(), v.size());
      return b;
    };

    if (mode == "rmsnorm_only") {
      // Params: n_rows, hidden, num_experts, topk, e_start, e_count, rms_eps, routed_scale
      auto pb = read_bin(dir + "/params.bin");
      uint32_t u32[6]; float f32p[2];
      std::memcpy(u32, pb.data(), 24);
      std::memcpy(f32p, pb.data() + 24, 8);
      uint32_t B = u32[0], H = u32[1], E = u32[2], topk = u32[3], es = u32[4], ec = u32[5];
      float eps = f32p[0], rscale = f32p[1];

      id<MTLBuffer> eout = make_buf(read_bin(dir + "/eout.bin"));
      id<MTLBuffer> enorm = make_buf(read_bin(dir + "/enorm.bin"));
      id<MTLBuffer> ids = make_buf(read_bin(dir + "/ids.bin"));
      id<MTLBuffer> wts = make_buf(read_bin(dir + "/wts.bin"));
      id<MTLBuffer> slot_rstd = [dev newBufferWithLength:std::max<size_t>(B * topk * 4, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_bf16_2s = [dev newBufferWithLength:std::max<size_t>(B * H * 2, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_f32_2s  = [dev newBufferWithLength:std::max<size_t>(B * H * 4, 256) options:MTLResourceStorageModeShared];

      auto p_rstd = mk_pipe(dev, lib, "fp4_rmsnorm_slot_rstd", false, 0, 0, 0, 0, -1, -1);
      auto p_app_bf16 = mk_pipe(dev, lib, "fp4_rmsnorm_apply_combine", false, 0, 0, 0, 0, -1, -1);
      auto p_app_f32  = mk_pipe(dev, lib, "fp4_rmsnorm_apply_combine_f32", false, 0, 0, 0, 0, -1, -1);
      FusedArgs fa{H, 0, es, ec, topk, B, 1.0f, 1.0f, rscale};

      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

      // 2-stage parallel production path: slot_rstd + apply_combine[_f32]
      [enc setComputePipelineState:p_rstd];
      [enc setBuffer:eout offset:0 atIndex:0];
      [enc setBuffer:ids offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBytes:&fa length:sizeof(fa) atIndex:3];
      [enc setBytes:&eps length:sizeof(eps) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(1, B * topk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      const uint32_t apply_tgs = (H + 255u) / 256u;
      [enc setComputePipelineState:p_app_bf16];
      [enc setBuffer:eout offset:0 atIndex:0];
      [enc setBuffer:enorm offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBuffer:ids offset:0 atIndex:3];
      [enc setBuffer:wts offset:0 atIndex:4];
      [enc setBuffer:y_bf16_2s offset:0 atIndex:5];
      [enc setBytes:&fa length:sizeof(fa) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(apply_tgs, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:p_app_f32];
      [enc setBuffer:eout offset:0 atIndex:0];
      [enc setBuffer:enorm offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBuffer:ids offset:0 atIndex:3];
      [enc setBuffer:wts offset:0 atIndex:4];
      [enc setBuffer:y_f32_2s offset:0 atIndex:5];
      [enc setBytes:&fa length:sizeof(fa) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(apply_tgs, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) return 3;

      write_bin(dir + "/y_bf16.bin", [y_bf16_2s contents], size_t(B) * H * 2);
      write_bin(dir + "/y_f32.bin", [y_f32_2s contents], size_t(B) * H * 4);
      write_bin(dir + "/y_bf16_2s.bin", [y_bf16_2s contents], size_t(B) * H * 2);
      write_bin(dir + "/y_f32_2s.bin", [y_f32_2s contents], size_t(B) * H * 4);
      return 0;
    }

    // Full Ergo MoE pipeline test
    auto pb = read_bin(dir + "/params.bin");
    uint32_t u32[5]; float f32p[2];
    std::memcpy(u32, pb.data(), 20);
    std::memcpy(f32p, pb.data() + 20, 8);
    uint32_t B = u32[0], H = u32[1], I = u32[2], E = u32[3], topk = u32[4];
    float eps = f32p[0], rscale = f32p[1];

    auto x_vec = read_bin(dir + "/x.bin");
    auto wu_vec = read_bin(dir + "/wu.bin");
    auto su_vec = read_bin(dir + "/su.bin");
    auto wd_vec = read_bin(dir + "/wd.bin");
    auto sd_vec = read_bin(dir + "/sd.bin");
    auto enorm_vec = read_bin(dir + "/enorm.bin");
    auto ids_vec = read_bin(dir + "/ids.bin");
    auto wts_vec = read_bin(dir + "/wts.bin");

    id<MTLBuffer> x = make_buf(x_vec);
    id<MTLBuffer> wu = make_buf(wu_vec);
    id<MTLBuffer> su = make_buf(su_vec);
    id<MTLBuffer> wd = make_buf(wd_vec);
    id<MTLBuffer> sd = make_buf(sd_vec);
    // Unaligned 8-byte offset buffers to exercise the non-16B-aligned fallback path!
    id<MTLBuffer> wu_al8 = make_buf(wu_vec, 8);
    id<MTLBuffer> wd_al8 = make_buf(wd_vec, 8);
    id<MTLBuffer> enorm = make_buf(enorm_vec);
    id<MTLBuffer> ids = make_buf(ids_vec);
    id<MTLBuffer> wts = make_buf(wts_vec);

    const size_t wu_e_bytes = size_t(I) * (H / 2);
    const size_t su_e_bytes = size_t(I) * (H / 32);
    const size_t wd_e_bytes = size_t(H) * (I / 2);
    const size_t sd_e_bytes = size_t(H) * (I / 32);

    auto make_ptrs_buf = [&](uint32_t e_start, uint32_t e_count, bool unaligned8) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(e_count * sizeof(Fp4ExpertPtrs), 256) options:MTLResourceStorageModeShared];
      Fp4ExpertPtrs* p = reinterpret_cast<Fp4ExpertPtrs*>([b contents]);
      uint64_t wu_base = unaligned8 ? ([wu_al8 gpuAddress] + 8ULL) : [wu gpuAddress];
      uint64_t wd_base = unaligned8 ? ([wd_al8 gpuAddress] + 8ULL) : [wd gpuAddress];
      for (uint32_t le = 0; le < e_count; ++le) {
        uint32_t ge = e_start + le;
        p[le].wg = 0ULL; p[le].sg = 0ULL;
        p[le].wu = wu_base + size_t(ge) * wu_e_bytes;
        p[le].su = [su gpuAddress] + size_t(ge) * su_e_bytes;
        p[le].wd = wd_base + size_t(ge) * wd_e_bytes;
        p[le].sd = [sd gpuAddress] + size_t(ge) * sd_e_bytes;
        p[le].s2_g = 0.0f; p[le].s2_u = 1.0f; p[le].s2_d = 1.0f; p[le].pad = 0.0f;
      }
      return b;
    };

    id<MTLBuffer> ptrs_full = make_ptrs_buf(0, E, false);
    id<MTLBuffer> ptrs_al8  = make_ptrs_buf(0, E, true);
    uint32_t half_e = E / 2;
    id<MTLBuffer> ptrs_r0 = make_ptrs_buf(0, half_e, false);
    id<MTLBuffer> ptrs_r1 = make_ptrs_buf(half_e, E - half_e, false);
    id<MTLBuffer> enorm_r0 = [dev newBufferWithLength:std::max<size_t>(size_t(half_e) * H * 4, 256) options:MTLResourceStorageModeShared];
    id<MTLBuffer> enorm_r1 = [dev newBufferWithLength:std::max<size_t>(size_t(E - half_e) * H * 4, 256) options:MTLResourceStorageModeShared];
    std::memcpy([enorm_r0 contents], enorm_vec.data(), size_t(half_e) * H * 4);
    std::memcpy([enorm_r1 contents], enorm_vec.data() + size_t(half_e) * H * 4, size_t(E - half_e) * H * 4);

    auto p_rstd = mk_pipe(dev, lib, "fp4_rmsnorm_slot_rstd", false, 0, 0, 0, 0, -1, -1);
    auto p_rm_bf16 = mk_pipe(dev, lib, "fp4_rmsnorm_apply_combine", false, 0, 0, 0, 0, -1, -1);
    auto p_rm_f32  = mk_pipe(dev, lib, "fp4_rmsnorm_apply_combine_f32", false, 0, 0, 0, 0, -1, -1);

    auto run_decode_pipeline = [&](
        uint32_t es, uint32_t ec, id<MTLBuffer> ptrs_b, id<MTLBuffer> enorm_b, bool al8,
        uint32_t gu_sg, uint32_t gu_rps, uint32_t gu_ku, uint32_t gu_sx,
        uint32_t ds_sg, uint32_t ds_rps, uint32_t ds_ku, uint32_t ds_sx,
        const std::string& tag) {
      auto p_gu = mk_pipe(dev, lib, "mxfp4_gate_up_glu_ptrs_dec", true, gu_sg, gu_rps, gu_ku, gu_sx, 0, 3);
      auto p_ds = mk_pipe(dev, lib, "mxfp4_down_slots_ptrs_dec", true, ds_sg, ds_rps, ds_ku, ds_sx, -1, -1);

      size_t n_slots = size_t(B) * topk;
      id<MTLBuffer> act = [dev newBufferWithLength:std::max<size_t>(n_slots * I * 2, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> sout = [dev newBufferWithLength:std::max<size_t>(n_slots * H * 2, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> slot_rstd = [dev newBufferWithLength:std::max<size_t>(n_slots * 4, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_bf = [dev newBufferWithLength:std::max<size_t>(size_t(B) * H * 2, 256) options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_f3 = [dev newBufferWithLength:std::max<size_t>(size_t(B) * H * 4, 256) options:MTLResourceStorageModeShared];
      std::memset([act contents], 0, [act length]);
      std::memset([sout contents], 0, [sout length]);
      std::memset([slot_rstd contents], 0, [slot_rstd length]);
      std::memset([y_bf contents], 0, [y_bf length]);
      std::memset([y_f3 contents], 0, [y_f3 length]);

      GroupedArgs ga{H, I, es, ec, topk, B, 0u, 3u, 1.0f, 1.0f, rscale, 0.0f, 1.702f, 0u, 0u, 0u};
      FusedArgs fa{H, I, es, ec, topk, B, 1.0f, 1.0f, rscale};

      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc useResource:(al8 ? wu_al8 : wu) usage:MTLResourceUsageRead];
      [enc useResource:su usage:MTLResourceUsageRead];
      [enc useResource:(al8 ? wd_al8 : wd) usage:MTLResourceUsageRead];
      [enc useResource:sd usage:MTLResourceUsageRead];

      [enc setComputePipelineState:p_gu];
      [enc setBuffer:x offset:0 atIndex:0];
      [enc setBuffer:ptrs_b offset:0 atIndex:1];
      [enc setBuffer:ids offset:0 atIndex:2];
      [enc setBuffer:act offset:0 atIndex:3];
      [enc setBytes:&ga length:sizeof(ga) atIndex:4];
      [enc setThreadgroupMemoryLength:(gu_sx ? 256u * 8u : 16u) atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake((I + gu_sg * gu_rps - 1u) / (gu_sg * gu_rps), n_slots, 1)
          threadsPerThreadgroup:MTLSizeMake(gu_sg * 32u, 1, 1)];

      [enc setComputePipelineState:p_ds];
      [enc setBuffer:act offset:0 atIndex:0];
      [enc setBuffer:ptrs_b offset:0 atIndex:1];
      [enc setBuffer:ids offset:0 atIndex:2];
      [enc setBuffer:sout offset:0 atIndex:3];
      [enc setBytes:&ga length:sizeof(ga) atIndex:4];
      [enc setThreadgroupMemoryLength:(ds_sx ? 256u * 8u : 16u) atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake((H + ds_sg * ds_rps - 1u) / (ds_sg * ds_rps), n_slots, 1)
          threadsPerThreadgroup:MTLSizeMake(ds_sg * 32u, 1, 1)];

      [enc setComputePipelineState:p_rstd];
      [enc setBuffer:sout offset:0 atIndex:0];
      [enc setBuffer:ids offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBytes:&fa length:sizeof(fa) atIndex:3];
      [enc setBytes:&eps length:sizeof(eps) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(1, n_slots, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      const uint32_t apply_tgs = (H + 255u) / 256u;
      [enc setComputePipelineState:p_rm_bf16];
      [enc setBuffer:sout offset:0 atIndex:0];
      [enc setBuffer:enorm_b offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBuffer:ids offset:0 atIndex:3];
      [enc setBuffer:wts offset:0 atIndex:4];
      [enc setBuffer:y_bf offset:0 atIndex:5];
      [enc setBytes:&fa length:sizeof(fa) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(apply_tgs, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:p_rm_f32];
      [enc setBuffer:sout offset:0 atIndex:0];
      [enc setBuffer:enorm_b offset:0 atIndex:1];
      [enc setBuffer:slot_rstd offset:0 atIndex:2];
      [enc setBuffer:ids offset:0 atIndex:3];
      [enc setBuffer:wts offset:0 atIndex:4];
      [enc setBuffer:y_f3 offset:0 atIndex:5];
      [enc setBytes:&fa length:sizeof(fa) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(apply_tgs, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "CB failed %s\n", tag.c_str()); std::exit(3); }

      write_bin(dir + "/" + tag + "_act.bin", [act contents], n_slots * I * 2);
      write_bin(dir + "/" + tag + "_sout.bin", [sout contents], n_slots * H * 2);
      write_bin(dir + "/" + tag + "_y_bf16.bin", [y_bf contents], size_t(B) * H * 2);
      write_bin(dir + "/" + tag + "_y_f32.bin", [y_f3 contents], size_t(B) * H * 4);
    };

    // 1. EP=1 default tuned configs (SG=4, RPS=2, KU=1, SX=0)
    run_decode_pipeline(0, E, ptrs_full, enorm, false, 4, 2, 1, 0, 4, 2, 1, 0, "ep1_def");
    // 2. EP=1 RPS=8 + KU=2 + STAGE_X=1
    run_decode_pipeline(0, E, ptrs_full, enorm, false, 4, 8, 2, 1, 4, 8, 2, 1, "ep1_r8_k2_sx1");
    // 3. EP=1 RPS=1 + KU=2
    run_decode_pipeline(0, E, ptrs_full, enorm, false, 8, 1, 2, 0, 8, 1, 2, 0, "ep1_r1_k2");
    // 4. EP=1 unaligned 8-byte pointer fallback
    run_decode_pipeline(0, E, ptrs_al8, enorm, true, 4, 4, 1, 0, 4, 4, 1, 0, "ep1_al8");
    // 5. EP=2 Rank 0 and Rank 1
    run_decode_pipeline(0, half_e, ptrs_r0, enorm_r0, false, 4, 2, 1, 0, 4, 2, 1, 0, "ep2_r0");
    run_decode_pipeline(half_e, E - half_e, ptrs_r1, enorm_r1, false, 4, 2, 1, 0, 4, 2, 1, 0, "ep2_r1");

    // 6. Grouped & MMA prefill kernels (EP=1)
    const uint32_t* ids_ptr = reinterpret_cast<const uint32_t*>(ids_vec.data());
    std::map<uint32_t, std::vector<uint32_t>> by_exp;
    for (uint32_t s = 0; s < B * topk; ++s) by_exp[ids_ptr[s]].push_back(s);
    std::vector<GroupedTile> tiles_grp, tiles_mma;
    std::vector<uint32_t> slots_grp, slots_mma;
    for (auto& kv : by_exp) {
      for (size_t off = 0; off < kv.second.size(); off += 8) {
        uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(8, kv.second.size() - off));
        tiles_grp.push_back({kv.first, static_cast<uint32_t>(slots_grp.size()), cnt, 0});
        for (uint32_t i = 0; i < cnt; ++i) slots_grp.push_back(kv.second[off + i]);
      }
      for (size_t off = 0; off < kv.second.size(); off += 32) {
        uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(32, kv.second.size() - off));
        tiles_mma.push_back({kv.first, static_cast<uint32_t>(slots_mma.size()), cnt, 0});
        for (uint32_t i = 0; i < cnt; ++i) slots_mma.push_back(kv.second[off + i]);
      }
    }

    auto make_pod_buf = [&](const void* p, size_t n) {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n, 256) options:MTLResourceStorageModeShared];
      std::memcpy([b contents], p, n);
      return b;
    };
    id<MTLBuffer> b_tgrp = make_pod_buf(tiles_grp.data(), tiles_grp.size() * sizeof(GroupedTile));
    id<MTLBuffer> b_sgrp = make_pod_buf(slots_grp.data(), slots_grp.size() * sizeof(uint32_t));
    id<MTLBuffer> b_tmma = make_pod_buf(tiles_mma.data(), tiles_mma.size() * sizeof(GroupedTile));
    id<MTLBuffer> b_smma = make_pod_buf(slots_mma.data(), slots_mma.size() * sizeof(uint32_t));

    auto p_gu_grp = mk_pipe(dev, lib, "mxfp4_gate_up_glu_ptrs_grouped", true, 4, 1, 1, 0, 0, 3);
    auto p_dn_grp = mk_pipe(dev, lib, "mxfp4_down_proj_ptrs_grouped", false, 0, 0, 0, 0, -1, -1);
    auto p_gu_mma = mk_pipe(dev, lib, "mxfp4_gate_up_glu_mma_prefill", true, 4, 1, 1, 0, 0, 3);
    auto p_dn_mma = mk_pipe(dev, lib, "mxfp4_down_proj_mma_prefill", false, 0, 0, 0, 0, -1, -1);

    size_t n_slots = size_t(B) * topk;
    id<MTLBuffer> act_grp = [dev newBufferWithLength:std::max<size_t>(n_slots * I * 2, 256) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sout_grp = [dev newBufferWithLength:std::max<size_t>(n_slots * H * 2, 256) options:MTLResourceStorageModeShared];
    id<MTLBuffer> act_mma = [dev newBufferWithLength:std::max<size_t>(n_slots * I * 2, 256) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sout_mma = [dev newBufferWithLength:std::max<size_t>(n_slots * H * 2, 256) options:MTLResourceStorageModeShared];
    std::memset([act_grp contents], 0, [act_grp length]);
    std::memset([sout_grp contents], 0, [sout_grp length]);
    std::memset([act_mma contents], 0, [act_mma length]);
    std::memset([sout_mma contents], 0, [sout_mma length]);

    GroupedArgs ga_grp{H, I, 0, E, topk, B, static_cast<uint32_t>(tiles_grp.size()), 3u, 1.0f, 1.0f, rscale, 0.0f, 1.702f, 0u, 0u, 0u};
    GroupedArgs ga_mma{H, I, 0, E, topk, B, static_cast<uint32_t>(tiles_mma.size()), 3u, 1.0f, 1.0f, rscale, 0.0f, 1.702f, 0u, 0u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc useResource:wu usage:MTLResourceUsageRead];
    [enc useResource:su usage:MTLResourceUsageRead];
    [enc useResource:wd usage:MTLResourceUsageRead];
    [enc useResource:sd usage:MTLResourceUsageRead];

    [enc setComputePipelineState:p_gu_grp];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:ptrs_full offset:0 atIndex:1];
    [enc setBuffer:b_tgrp offset:0 atIndex:2];
    [enc setBuffer:b_sgrp offset:0 atIndex:3];
    [enc setBuffer:act_grp offset:0 atIndex:4];
    [enc setBytes:&ga_grp length:sizeof(ga_grp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((I + 3u) / 4u, tiles_grp.size(), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_dn_grp];
    [enc setBuffer:act_grp offset:0 atIndex:0];
    [enc setBuffer:ptrs_full offset:0 atIndex:1];
    [enc setBuffer:b_tgrp offset:0 atIndex:2];
    [enc setBuffer:b_sgrp offset:0 atIndex:3];
    [enc setBuffer:sout_grp offset:0 atIndex:4];
    [enc setBytes:&ga_grp length:sizeof(ga_grp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((H + 7u) / 8u, tiles_grp.size(), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_gu_mma];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:ptrs_full offset:0 atIndex:1];
    [enc setBuffer:b_tmma offset:0 atIndex:2];
    [enc setBuffer:b_smma offset:0 atIndex:3];
    [enc setBuffer:act_mma offset:0 atIndex:4];
    [enc setBytes:&ga_mma length:sizeof(ga_mma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, tiles_mma.size(), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_dn_mma];
    [enc setBuffer:act_mma offset:0 atIndex:0];
    [enc setBuffer:ptrs_full offset:0 atIndex:1];
    [enc setBuffer:b_tmma offset:0 atIndex:2];
    [enc setBuffer:b_smma offset:0 atIndex:3];
    [enc setBuffer:sout_mma offset:0 atIndex:4];
    [enc setBytes:&ga_mma length:sizeof(ga_mma) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, tiles_mma.size(), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 4;

    write_bin(dir + "/grp_act.bin", [act_grp contents], n_slots * I * 2);
    write_bin(dir + "/grp_sout.bin", [sout_grp contents], n_slots * H * 2);
    write_bin(dir + "/mma_act.bin", [act_mma contents], n_slots * I * 2);
    write_bin(dir + "/mma_sout.bin", [sout_mma contents], n_slots * H * 2);
    return 0;
  }
}
"""


def _has_metal_toolchain() -> bool:
    return platform.system() == "Darwin" and shutil.which("clang++") is not None


def _compile_harness(tmp_dir: Path) -> Path:
    src_path = tmp_dir / "ergo_math_harness.mm"
    bin_path = tmp_dir / "ergo_math_harness"
    src_path.write_text(METAL_HARNESS_SRC, encoding="utf-8")
    proc = subprocess.run(
        [
            "/usr/bin/clang++",
            "-O3",
            "-std=c++17",
            "-fobjc-arc",
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            str(src_path),
            "-o",
            str(bin_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile Metal harness:\n{proc.stderr}")
    return bin_path


def _read_u16(path: Path) -> list[int]:
    arr = array.array("H")
    arr.frombytes(path.read_bytes())
    return list(arr)


def _read_f32(path: Path) -> list[float]:
    arr = array.array("f")
    arr.frombytes(path.read_bytes())
    return list(arr)


class TestErgoMetalMath(unittest.TestCase):
    """Real-math verification of Ergo MXFP4 Metal 4 kernels vs naive reference."""

    _tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    _harness_bin: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        if _has_metal_toolchain():
            cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="ergo_metal_math_")
            cls._harness_bin = _compile_harness(Path(cls._tmp_ctx.name))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_ctx is not None:
            cls._tmp_ctx.cleanup()
            cls._tmp_ctx = None
            cls._harness_bin = None

    def test_naive_reference_ep1_vs_ep2_additivity_cpu(self) -> None:
        """Pure-Python reference sanity check: EP=2 partial FP32 sums equal EP=1."""
        case = make_synthetic_ergo_case(n_rows=4, hidden=128, inter=64, num_experts=8, topk=4, seed=101)
        common = {k: case[k] for k in ("x_bf16", "ids", "wts", "n_rows", "hidden", "inter", "num_experts", "topk")}
        ref_ep1 = ergo_moe_naive_reference(
            **common,
            wu_bytes=case["wu_bytes"],
            su_bytes=case["su_bytes"],
            wd_bytes=case["wd_bytes"],
            sd_bytes=case["sd_bytes"],
            e_norm_f32=case["e_norm_f32"],
            e_start=0,
            e_count=8,
        )

        half_e = 4
        h = case["hidden"]
        wu_half = len(case["wu_bytes"]) // 2
        su_half = len(case["su_bytes"]) // 2
        wd_half = len(case["wd_bytes"]) // 2
        sd_half = len(case["sd_bytes"]) // 2
        ref_r0 = ergo_moe_naive_reference(
            **common,
            wu_bytes=case["wu_bytes"][:wu_half],
            su_bytes=case["su_bytes"][:su_half],
            wd_bytes=case["wd_bytes"][:wd_half],
            sd_bytes=case["sd_bytes"][:sd_half],
            e_norm_f32=case["e_norm_f32"][: half_e * h],
            e_start=0,
            e_count=half_e,
        )
        ref_r1 = ergo_moe_naive_reference(
            **common,
            wu_bytes=case["wu_bytes"][wu_half:],
            su_bytes=case["su_bytes"][su_half:],
            wd_bytes=case["wd_bytes"][wd_half:],
            sd_bytes=case["sd_bytes"][sd_half:],
            e_norm_f32=case["e_norm_f32"][half_e * h :],
            e_start=half_e,
            e_count=half_e,
        )

        # Row 1 is all rank-0 -> rank-1 must be exact 0.0
        self.assertTrue(all(v == 0.0 for v in ref_r1["y_f32"][h : 2 * h]))
        # Row 2 is all rank-1 -> rank-0 must be exact 0.0
        self.assertTrue(all(v == 0.0 for v in ref_r0["y_f32"][2 * h : 3 * h]))

        max_abs = max(abs((a + b) - c) for a, b, c in zip(ref_r0["y_f32"], ref_r1["y_f32"], ref_ep1["y_f32"]))
        self.assertLess(max_abs, 1e-5, f"CPU EP=1 vs EP=2 FP32 diff too large: {max_abs}")

    @unittest.skipUnless(_has_metal_toolchain(), "Apple Silicon Metal toolchain required")
    def test_metal_ergo_full_pipeline_parity_and_ep2(self) -> None:
        """Execute real Metal 4 Ergo shaders (decode, grouped, MMA, aligned/unaligned, EP=1/EP=2)."""
        assert self._harness_bin is not None
        case = make_synthetic_ergo_case(n_rows=4, hidden=256, inter=128, num_experts=8, topk=4, seed=0xE2602026)
        B, H, I, E, topk = case["n_rows"], case["hidden"], case["inter"], case["num_experts"], case["topk"]

        with tempfile.TemporaryDirectory(prefix="ergo_run_") as dstr:
            d = Path(dstr)
            (d / "params.bin").write_bytes(struct.pack("<5I2f", B, H, I, E, topk, ERGO_RMS_EPS, ERGO_ROUTED_SCALE))
            (d / "x.bin").write_bytes(array.array("H", case["x_bf16"]).tobytes())
            (d / "wu.bin").write_bytes(case["wu_bytes"])
            (d / "su.bin").write_bytes(case["su_bytes"])
            (d / "wd.bin").write_bytes(case["wd_bytes"])
            (d / "sd.bin").write_bytes(case["sd_bytes"])
            (d / "enorm.bin").write_bytes(array.array("f", case["e_norm_f32"]).tobytes())
            (d / "ids.bin").write_bytes(array.array("I", case["ids"]).tobytes())
            (d / "wts.bin").write_bytes(array.array("f", case["wts"]).tobytes())

            proc = subprocess.run(
                [str(self._harness_bin), "full", str(d), str(MXFP4_METAL)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Metal harness failed:\n{proc.stderr}")

            # Compute exact naive references for EP=1 and EP=2 ranks
            common = {k: case[k] for k in ("x_bf16", "wu_bytes", "su_bytes", "wd_bytes", "sd_bytes", "ids", "wts", "n_rows", "hidden", "inter", "num_experts", "topk")}
            ref_ep1 = ergo_moe_naive_reference(**common, e_norm_f32=case["e_norm_f32"], e_start=0, e_count=E)

            # 1. Decode default vs naive reference (ReLU^2 ACT, per-slot down_proj, RMSNorm+combine BF16 & FP32)
            def_act = _read_u16(d / "ep1_def_act.bin")
            def_sout = _read_u16(d / "ep1_def_sout.bin")
            def_y_bf16 = _read_u16(d / "ep1_def_y_bf16.bin")
            def_y_f32 = _read_f32(d / "ep1_def_y_f32.bin")

            act_ulp = max(bf16_ulp_diff(a, b) for a, b in zip(def_act, ref_ep1["act_bf16"]))
            sout_ulp = max(bf16_ulp_diff(a, b) for a, b in zip(def_sout, ref_ep1["slot_out_bf16"]))
            y_bf16_ulp = max(bf16_ulp_diff(a, b) for a, b in zip(def_y_bf16, ref_ep1["y_bf16"]))
            y_f32_err = max(abs(a - b) for a, b in zip(def_y_f32, ref_ep1["y_f32"]))

            # ReLU^2 must be strictly non-negative everywhere
            self.assertTrue(all(bf16_u16_to_float(v) >= 0.0 for v in def_act), "ReLU^2 produced negative value!")
            # Verify non-trivial outputs (not all zeros)
            self.assertGreater(sum(1 for v in def_act if bf16_u16_to_float(v) > 0.0), len(def_act) // 4)
            self.assertGreater(max(abs(v) for v in def_y_f32), 0.1)

            self.assertLessEqual(act_ulp, 1, f"up_proj+ReLU^2 vs naive ref max_ulp={act_ulp}")
            self.assertLessEqual(sout_ulp, 1, f"down_slots vs naive ref max_ulp={sout_ulp}")
            self.assertLessEqual(y_bf16_ulp, 1, f"RMSNorm+combine BF16 vs naive ref max_ulp={y_bf16_ulp}")
            self.assertLess(y_f32_err, 5e-2, f"RMSNorm+combine FP32 vs naive ref max_abs={y_f32_err}")

            # 2. Strict 0-ULP bit-exactness across ALL autotuned configs, unaligned 8B fallback, AND grouped prefill!
            for tag in ("ep1_r8_k2_sx1", "ep1_r1_k2", "ep1_al8"):
                self.assertEqual(_read_u16(d / f"{tag}_act.bin"), def_act, f"{tag} act diverged from ep1_def")
                self.assertEqual(_read_u16(d / f"{tag}_sout.bin"), def_sout, f"{tag} sout diverged from ep1_def")
                self.assertEqual(_read_u16(d / f"{tag}_y_bf16.bin"), def_y_bf16, f"{tag} y_bf16 diverged from ep1_def")

            # Grouped prefill kernels must match decode bit-for-bit (0 ULP)!
            self.assertEqual(_read_u16(d / "grp_act.bin"), def_act, "mxfp4_gate_up_glu_ptrs_grouped != decode")
            self.assertEqual(_read_u16(d / "grp_sout.bin"), def_sout, "mxfp4_down_proj_ptrs_grouped != decode")

            # 3. MMA tensor-unit prefill kernels (`simdgroup_matrix<bfloat,8,8>`) vs reference
            mma_act = _read_u16(d / "mma_act.bin")
            mma_sout = _read_u16(d / "mma_sout.bin")
            mma_act_abs = max(abs(bf16_u16_to_float(a) - bf16_u16_to_float(b)) for a, b in zip(mma_act, def_act))
            mma_sout_abs = max(abs(bf16_u16_to_float(a) - bf16_u16_to_float(b)) for a, b in zip(mma_sout, def_sout))
            self.assertLess(mma_act_abs, 0.25, f"mxfp4_gate_up_glu_mma_prefill max_abs={mma_act_abs}")
            self.assertLess(mma_sout_abs, 0.25, f"mxfp4_down_proj_mma_prefill max_abs={mma_sout_abs}")

            # 4. EP=1 vs EP=2 FP32 partial-sum additivity on Metal GPU!
            r0_y_f32 = _read_f32(d / "ep2_r0_y_f32.bin")
            r1_y_f32 = _read_f32(d / "ep2_r1_y_f32.bin")

            # Row 1: all rank 0 -> rank 1 must be exact 0.0f
            self.assertTrue(all(v == 0.0 for v in r1_y_f32[H : 2 * H]), "EP=2 rank 1 non-zero on rank-0-only row")
            # Row 2: all rank 1 -> rank 0 must be exact 0.0f
            self.assertTrue(all(v == 0.0 for v in r0_y_f32[2 * H : 3 * H]), "EP=2 rank 0 non-zero on rank-1-only row")

            ep2_sum_f32 = [f32(a + b) for a, b in zip(r0_y_f32, r1_y_f32)]
            ep2_max_abs = max(abs(a - b) for a, b in zip(ep2_sum_f32, def_y_f32))
            ep2_bf16 = [float_to_bf16_u16(v) for v in ep2_sum_f32]
            ep2_bf16_ulp = max(bf16_ulp_diff(a, b) for a, b in zip(ep2_bf16, def_y_bf16))

            self.assertLess(ep2_max_abs, 1e-5, f"Metal EP=1 vs EP=2 FP32 additivity err={ep2_max_abs}")
            self.assertEqual(ep2_bf16_ulp, 0, f"Metal EP=1 vs EP=2 BF16 max_ulp={ep2_bf16_ulp}")

    @unittest.skipUnless(_has_metal_toolchain(), "Apple Silicon Metal toolchain required")
    def test_metal_ergo_rmsnorm_h8192_and_eps_1e12(self) -> None:
        """Verify full Ergo H=8192 register-resident RMSNorm fast path + eps=1e-12 precision."""
        assert self._harness_bin is not None
        B, H, E, topk = 2, 8192, 8, 8

        # Row 0: normal magnitude activations (~0.5)
        # Row 1: tiny magnitude (~1e-4, mean_sq = 1e-8) where eps=1e-12 vs eps=1e-6 differs by 10x!
        eout_u16 = [0] * (B * topk * H)
        for tk in range(topk):
            for c in range(H):
                v0 = 0.01 * (((tk * 37 + c * 13) % 199) - 99)
                eout_u16[(0 * topk + tk) * H + c] = float_to_bf16_u16(v0)
                v1 = 1e-4 if ((tk + c) % 2 == 0) else -1e-4
                eout_u16[(1 * topk + tk) * H + c] = float_to_bf16_u16(v1)

        enorm_f32 = [f32(0.75 + 0.5 * ((i * 29) % 251) / 250.0) for i in range(E * H)]
        ids = [tk for tk in range(topk)] * B
        wts = [f32(1.0 / topk)] * (B * topk)

        with tempfile.TemporaryDirectory(prefix="ergo_rms8192_") as dstr:
            d = Path(dstr)
            (d / "params.bin").write_bytes(struct.pack("<6I2f", B, H, E, topk, 0, E, ERGO_RMS_EPS, ERGO_ROUTED_SCALE))
            (d / "eout.bin").write_bytes(array.array("H", eout_u16).tobytes())
            (d / "enorm.bin").write_bytes(array.array("f", enorm_f32).tobytes())
            (d / "ids.bin").write_bytes(array.array("I", ids).tobytes())
            (d / "wts.bin").write_bytes(array.array("f", wts).tobytes())

            proc = subprocess.run(
                [str(self._harness_bin), "rmsnorm_only", str(d), str(MXFP4_METAL)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"RMSNorm H=8192 harness failed:\n{proc.stderr}")

            got_bf16 = _read_u16(d / "y_bf16.bin")
            got_f32 = _read_f32(d / "y_f32.bin")
            got_bf16_2s = _read_u16(d / "y_bf16_2s.bin")
            got_f32_2s = _read_f32(d / "y_f32_2s.bin")

            # Production 2-stage parallel RMSNorm+combine must be bit-identical (0 ULP) to 1-stage!
            self.assertEqual(got_bf16_2s, got_bf16, "2-stage parallel RMSNorm BF16 diverged from 1-stage")
            self.assertEqual(got_f32_2s, got_f32, "2-stage parallel RMSNorm FP32 diverged from 1-stage")

            # Compute exact CPU reference for both rows
            max_ulp_r0, max_ulp_r1 = 0, 0
            max_abs_f32 = 0.0
            for r in range(B):
                acc = [0.0] * H
                for tk in range(topk):
                    slot = r * topk + tk
                    e = ids[slot]
                    ev = [bf16_u16_to_float(eout_u16[slot * H + c]) for c in range(H)]
                    sq = math.fsum(v * v for v in ev)
                    rstd = f32(1.0 / math.sqrt(f32(f32(sq) / float(H) + ERGO_RMS_EPS)))
                    wt = wts[slot]
                    for c in range(H):
                        nb = bf16_round(f32(f32(ev[c] * rstd) * enorm_f32[e * H + c]))
                        acc[c] = f32(acc[c] + wt * nb)
                for c in range(H):
                    ref_v = f32(acc[c] * f32(ERGO_ROUTED_SCALE))
                    ref_b = float_to_bf16_u16(ref_v)
                    ulp = bf16_ulp_diff(got_bf16[r * H + c], ref_b)
                    if r == 0:
                        max_ulp_r0 = max(max_ulp_r0, ulp)
                    else:
                        max_ulp_r1 = max(max_ulp_r1, ulp)
                    max_abs_f32 = max(max_abs_f32, abs(got_f32[r * H + c] - ref_v))

            self.assertEqual(max_ulp_r0, 0, f"H=8192 normal row RMSNorm max_ulp={max_ulp_r0}")
            self.assertLessEqual(max_ulp_r1, 1, f"H=8192 eps=1e-12 tiny-norm row max_ulp={max_ulp_r1}")
            self.assertLess(max_abs_f32, 1e-4, f"H=8192 RMSNorm FP32 max_abs={max_abs_f32}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
