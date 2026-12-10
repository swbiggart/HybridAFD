// SPDX-License-Identifier: Apache-2.0
// Standalone NVIDIA CUDA silicon ceiling prober (<= 512 MiB GPU footprint).
// Measures >= 5 ms multi-pass DRAM bandwidth (after >= 650 ms DVFS warmup),
// Tensor Core TFLOPS (FP16/BF16/INT8 + SM89+ FP8 + SM120+ FP4), multi-GPU P2P BW,
// 24-thread async pread NVMe throughput/latency (O_EXCL|O_NOFOLLOW + explicit
// page-cache fallback reporting), timed kernel output verification, and
// non-tautological 0-ULP IEEE-754 FMA SHA-256 parity.
//
// Build:
//   nvcc -O3 -std=c++17 -arch=native -DFABRICTUNE_WITH_CUBLASLT cuda_probe.cu -lcublasLt -lpthread -o fabrictune-cuda-probe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#if defined(FABRICTUNE_WITH_CUBLASLT)
#include <cublasLt.h>
#include <cuda_fp8.h>
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define ST_CUDA_CHECK(call)                                                               \
  do {                                                                                    \
    cudaError_t _err = (call);                                                            \
    if (_err != cudaSuccess) {                                                            \
      std::fprintf(stderr, "ERROR: CUDA call %s failed: %s\n", #call,                     \
                   cudaGetErrorString(_err));                                             \
      return 1;                                                                           \
    }                                                                                     \
  } while (0)

namespace {

using namespace nvcuda;

// Minimal standalone SHA-256 (FIPS 180-4) so zero external crypto libs are needed.
struct Sha256 {
  uint32_t h[8];
  uint64_t total_len;
  uint8_t buf[64];
  size_t buf_len;

  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void init() {
    h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
    h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    total_len = 0;
    buf_len = 0;
  }

  void compress(const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* data, size_t len) {
    total_len += len;
    size_t i = 0;
    if (buf_len > 0) {
      while (i < len && buf_len < 64) buf[buf_len++] = data[i++];
      if (buf_len == 64) {
        compress(buf);
        buf_len = 0;
      }
    }
    while (i + 64 <= len) {
      compress(data + i);
      i += 64;
    }
    while (i < len) buf[buf_len++] = data[i++];
  }

  std::string hex() {
    uint64_t bit_len = total_len * 8ULL;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      while (buf_len < 64) buf[buf_len++] = 0;
      compress(buf);
      buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) buf[buf_len++] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    compress(buf);
    std::ostringstream oss;
    for (int i = 0; i < 8; ++i) {
      oss << std::hex << std::setw(8) << std::setfill('0') << h[i];
    }
    return oss.str();
  }
};

float make_non_dyadic_f32(uint32_t seed) {
  uint32_t h = seed * 0x9e3779b9u + 0x7f4a7c15u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  uint32_t sign = h & 0x80000000u;
  uint32_t exp = 123u + ((h >> 23) & 7u);      // magnitudes in [2^-4, 2^4)
  uint32_t mant = (h & 0x7fffffu) | 0x10101u;  // full 23-bit mantissa populated
  uint32_t bits = sign | (exp << 23) | mant;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::string json_escape(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    switch (c) {
      case '"': oss << "\\\""; break;
      case '\\': oss << "\\\\"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        if (c < 0x20) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        } else {
          oss << char(c);
        }
    }
  }
  return oss.str();
}

double compute_percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = q * double(v.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(idx));
  size_t hi = static_cast<size_t>(std::ceil(idx));
  double frac = idx - double(lo);
  return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double compute_cv_pct(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  double sum = 0.0;
  for (double x : v) sum += x;
  double mean = sum / double(v.size());
  if (mean <= 0.0) return 0.0;
  double sq = 0.0;
  for (double x : v) {
    double d = x - mean;
    sq += d * d;
  }
  return 100.0 * std::sqrt(sq / double(v.size() - 1)) / mean;
}

__global__ void st_keep_hot_kernel(float* out, uint32_t iters) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  float a = float(tid & 63u) * 0.001f + 1.0f;
  float b = 1.0001f;
  float c = 0.9999f;
  for (uint32_t i = 0; i < iters; ++i) {
    a = fmaf(a, b, c);
    b = fmaf(b, c, 1e-4f);
  }
  if (tid < 1024u) out[tid] = a + b;
}

__global__ void st_init_dram_kernel(uint4* dst, size_t total_u4) {
  const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
  for (size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
       idx < total_u4;
       idx += stride) {
    uint32_t base = static_cast<uint32_t>(idx) * 2654435761u + 17u;
    dst[idx] = make_uint4(base, base ^ 0x9e3779b9u, base + 0x7f4a7c15u, (base << 7) | (base >> 25));
  }
}

__global__ void st_dram_stream_kernel(const uint4* __restrict__ src, uint32_t* sink, size_t total_u4) {
  const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
  size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
  uint4 a2 = make_uint4(0, 0, 0, 0), a3 = make_uint4(0, 0, 0, 0);
  const size_t step4 = stride * 4;
  for (; idx + stride * 3 < total_u4; idx += step4) {
    uint4 v0 = __ldcs(&src[idx]);
    uint4 v1 = __ldcs(&src[idx + stride]);
    uint4 v2 = __ldcs(&src[idx + stride * 2]);
    uint4 v3 = __ldcs(&src[idx + stride * 3]);
    a0.x ^= v0.x; a0.y ^= v0.y; a0.z ^= v0.z; a0.w ^= v0.w;
    a1.x ^= v1.x; a1.y ^= v1.y; a1.z ^= v1.z; a1.w ^= v1.w;
    a2.x ^= v2.x; a2.y ^= v2.y; a2.z ^= v2.z; a2.w ^= v2.w;
    a3.x ^= v3.x; a3.y ^= v3.y; a3.z ^= v3.z; a3.w ^= v3.w;
  }
  for (; idx < total_u4; idx += stride) {
    uint4 v0 = __ldcs(&src[idx]);
    a0.x ^= v0.x; a0.y ^= v0.y; a0.z ^= v0.z; a0.w ^= v0.w;
  }
  uint32_t v = (a0.x ^ a1.x ^ a2.x ^ a3.x) ^ (a0.y ^ a1.y ^ a2.y ^ a3.y) ^
               (a0.z ^ a1.z ^ a2.z ^ a3.z) ^ (a0.w ^ a1.w ^ a2.w ^ a3.w);
  if (threadIdx.x == 0 && blockIdx.x < 256) sink[blockIdx.x] = v;
}

__global__ void st_tc_fp16_kernel(float* out, uint32_t k_iters) {
#if __CUDA_ARCH__ >= 800
  uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
  uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  for (uint32_t i = 0; i < k_iters; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float v = d0 + e0 + f0 + g0;
  if ((threadIdx.x & 31) == 0) {
    out[(blockIdx.x * 8 + (threadIdx.x >> 5)) & 16383u] = v;
  }
#endif
}

__global__ void st_tc_bf16_kernel(float* out, uint32_t k_iters) {
#if __CUDA_ARCH__ >= 800
  uint32_t a0 = 0x3f803f80u, a1 = 0x3f803f80u, a2 = 0x3f803f80u, a3 = 0x3f803f80u;
  uint32_t b0 = 0x3f803f80u, b1 = 0x3f803f80u;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  for (uint32_t i = 0; i < k_iters; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float v = d0 + e0 + f0 + g0;
  if ((threadIdx.x & 31) == 0) {
    out[(blockIdx.x * 8 + (threadIdx.x >> 5)) & 16383u] = v;
  }
#endif
}

__global__ void st_tc_int8_kernel(int32_t* out, uint32_t k_iters) {
#if __CUDA_ARCH__ >= 800
  uint32_t a0 = 0x01010101u, a1 = 0x01010101u, a2 = 0x01010101u, a3 = 0x01010101u;
  uint32_t b0 = 0x01010101u, b1 = 0x01010101u;
  int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
  int32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;
  int32_t g0 = 0, g1 = 0, g2 = 0, g3 = 0;
  for (uint32_t i = 0; i < k_iters; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(e0), "+r"(e1), "+r"(e2), "+r"(e3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(f0), "+r"(f1), "+r"(f2), "+r"(f3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(g0), "+r"(g1), "+r"(g2), "+r"(g3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  int32_t v = d0 + e0 + f0 + g0;
  if ((threadIdx.x & 31) == 0) {
    out[(blockIdx.x * 8 + (threadIdx.x >> 5)) & 16383u] = v;
  }
#endif
}

__global__ void st_tc_fp8_kernel(float* out, uint32_t k_iters) {
#if (__CUDA_ARCH__ == 890) || (__CUDA_ARCH__ >= 1200)
  uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
  uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  for (uint32_t i = 0; i < k_iters; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float v = d0 + e0 + f0 + g0;
  if ((threadIdx.x & 31) == 0) {
    out[(blockIdx.x * 8 + (threadIdx.x >> 5)) & 16383u] = v;
  }
#endif
}

__global__ void st_tc_fp4_kernel(float* out, uint32_t k_iters) {
#if __CUDA_ARCH__ >= 1200
  uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
  uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
  uint32_t sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
  uint16_t tidA = 0, bidA = 0, tidB = 0, bidB = 0;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  for (uint32_t i = 0; i < k_iters; ++i) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA), "r"(sfb), "h"(bidB), "h"(tidB));
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA), "r"(sfb), "h"(bidB), "h"(tidB));
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(f0), "+f"(f1), "+f"(f2), "+f"(f3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA), "r"(sfb), "h"(bidB), "h"(tidB));
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA), "r"(sfb), "h"(bidB), "h"(tidB));
  }
  float v = d0 + e0 + f0 + g0;
  if ((threadIdx.x & 31) == 0) {
    out[(blockIdx.x * 8 + (threadIdx.x >> 5)) & 16383u] = v;
  }
#endif
}

__global__ void st_parity_verify_kernel(const float* x, const float* y, float* out, uint32_t n) {
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  float a = x[tid];
  float b = y[tid];
  float c = fmaf(a, b, 0.31415927f);
  float d = fmaf(c, -0.71828183f, a);
  float e = fmaf(d, b, -c);
  out[tid] = fmaf(e, 1.41421356f, d);
}

struct NvmeProbeResult {
  bool ran = false;
  bool direct_io = false;
  bool page_cache_fallback = false;
  double rand64k_gb_s = 0.0;
  double rand4k_p50_us = 0.0;
  double rand4k_p95_us = 0.0;
};

NvmeProbeResult run_nvme_probe(const std::string& dir, int threads = 24) {
  NvmeProbeResult res;
  const uint64_t ns = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::string path = dir + "/fabrictune_nvme_probe_" + std::to_string(getpid()) + "_" +
                     std::to_string(ns) + ".bin";
  const size_t file_bytes = 64ULL << 20;  // 64 MiB aligned scratch file
  int wfd = open(path.c_str(), O_CREAT | O_WRONLY | O_EXCL | O_NOFOLLOW, 0600);
  if (wfd < 0) return res;
  std::vector<uint8_t> chunk(1ULL << 20, 0x5Au);
  for (size_t off = 0; off < file_bytes; off += chunk.size()) {
    if (write(wfd, chunk.data(), chunk.size()) != static_cast<ssize_t>(chunk.size())) {
      close(wfd);
      unlink(path.c_str());
      return res;
    }
  }
  fsync(wfd);
  close(wfd);

  int rfd = open(path.c_str(), O_RDONLY | O_DIRECT | O_NOFOLLOW);
  if (rfd >= 0) {
    res.direct_io = true;
    res.page_cache_fallback = false;
  } else {
    rfd = open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    res.direct_io = false;
    res.page_cache_fallback = (rfd >= 0);
  }
  if (rfd < 0) {
    unlink(path.c_str());
    return res;
  }

  // 1. 24-thread random 64 KiB pread bandwidth
  const size_t blk64 = 65536;
  const int ops_per_t64 = 64;
  std::atomic<uint64_t> bytes_read{0};
  auto t0 = std::chrono::steady_clock::now();
  {
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back([&, t]() {
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096, blk64) != 0 || !buf) return;
        uint64_t state = 0x9e3779b97f4a7c15ULL ^ (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ULL);
        const size_t n_blocks = file_bytes / blk64;
        uint64_t local_b = 0;
        for (int i = 0; i < ops_per_t64; ++i) {
          state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
          off_t off = static_cast<off_t>((state % n_blocks) * blk64);
          ssize_t r = pread(rfd, buf, blk64, off);
          if (r > 0) local_b += static_cast<uint64_t>(r);
        }
        bytes_read.fetch_add(local_b, std::memory_order_relaxed);
        free(buf);
      });
    }
    for (auto& th : pool) th.join();
  }
  double dt64 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (dt64 > 0.0) {
    res.rand64k_gb_s = double(bytes_read.load()) / dt64 / 1e9;
  }

  // 2. Random 4 KiB pread latency p50 / p95
  const size_t blk4 = 4096;
  void* buf4 = nullptr;
  if (posix_memalign(&buf4, 4096, blk4) == 0 && buf4) {
    std::vector<double> lat_us;
    lat_us.reserve(256);
    uint64_t state = 0x123456789abcdef0ULL;
    const size_t n_blocks = file_bytes / blk4;
    for (int i = 0; i < 256; ++i) {
      state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
      off_t off = static_cast<off_t>((state % n_blocks) * blk4);
      auto s0 = std::chrono::steady_clock::now();
      ssize_t r = pread(rfd, buf4, blk4, off);
      auto s1 = std::chrono::steady_clock::now();
      if (r == static_cast<ssize_t>(blk4)) {
        lat_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
      }
    }
    free(buf4);
    if (!lat_us.empty()) {
      res.rand4k_p50_us = compute_percentile(lat_us, 0.50);
      res.rand4k_p95_us = compute_percentile(lat_us, 0.95);
    }
  }

  close(rfd);
  unlink(path.c_str());
  res.ran = true;
  return res;
}

template <typename Fn>
double bench_tc_tflops(Fn launch_fn, double total_flops, int warmup_runs, int samples) {
  cudaEvent_t ev0, ev1;
  if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
    return 0.0;
  }
  for (int w = 0; w < warmup_runs; ++w) {
    launch_fn();
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0.0;
  }
  std::vector<double> vals;
  vals.reserve(samples);
  for (int s = 0; s < samples; ++s) {
    cudaEventRecord(ev0);
    launch_fn();
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) break;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (ms > 0.0f) {
      vals.push_back(total_flops / (double(ms) * 1e-3 * 1e12));
    }
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return compute_percentile(vals, 0.50);
}

bool verify_device_float_nonzero(const float* d_buf, size_t count) {
  std::vector<float> h(count, 0.0f);
  if (cudaMemcpy(h.data(), d_buf, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  bool any_nz = false;
  for (float v : h) {
    if (!std::isfinite(v)) return false;
    if (v != 0.0f) any_nz = true;
  }
  return any_nz;
}

bool verify_device_i32_nonzero(const int32_t* d_buf, size_t count) {
  std::vector<int32_t> h(count, 0);
  if (cudaMemcpy(h.data(), d_buf, count * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
    return false;
  }
  for (int32_t v : h) {
    if (v != 0) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  int device_idx = 0;
  uint32_t buffer_mib = 384;
  uint32_t warmup_ms = 700;
  double min_window_ms = 6.0;
  int samples = 15;
  int pool_experts = 64;
  bool allow_large_pool = false;
  bool skip_nvme = false;
  std::string nvme_dir = "/tmp";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--device" && i + 1 < argc) device_idx = std::atoi(argv[++i]);
    else if (a == "--buffer-mib" && i + 1 < argc) buffer_mib = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--warmup-ms" && i + 1 < argc) warmup_ms = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--min-window-ms" && i + 1 < argc) min_window_ms = std::atof(argv[++i]);
    else if (a == "--samples" && i + 1 < argc) samples = std::atoi(argv[++i]);
    else if (a == "--pool-experts" && i + 1 < argc) pool_experts = std::atoi(argv[++i]);
    else if (a == "--allow-large-pool") allow_large_pool = true;
    else if (a == "--skip-nvme") skip_nvme = true;
    else if (a == "--nvme-dir" && i + 1 < argc) nvme_dir = argv[++i];
  }
  if (buffer_mib < 64) buffer_mib = 64;
  if (buffer_mib > 480) buffer_mib = 480;
  if (warmup_ms < 650) warmup_ms = 650;
  if (min_window_ms < 5.0) min_window_ms = 5.0;
  if (samples < 5) samples = 5;
  if (pool_experts < 16) pool_experts = 16;
  if (pool_experts > 256) pool_experts = 256;
  if (pool_experts > 64 && !allow_large_pool) {
    std::fprintf(stderr,
                 "ERROR: --pool-experts %d exceeds the default <= 512 MiB footprint cap (max 64); "
                 "pass --allow-large-pool to opt in\n",
                 pool_experts);
    return 2;
  }

  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
    std::fprintf(stderr, "ERROR: no CUDA device available\n");
    return 1;
  }
  if (device_idx >= ndev) device_idx = 0;
  // Cap buffer_mib so even with 2x32 MiB P2P buffers total footprint stays <= 512 MiB
  if (ndev >= 2 && buffer_mib > 432) {
    buffer_mib = 432;
  }
  ST_CUDA_CHECK(cudaSetDevice(device_idx));

  cudaDeviceProp prop{};
  ST_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_idx));
  const int sm_num = prop.major * 10 + prop.minor;

  const size_t dram_bytes = size_t(buffer_mib) * 1024ULL * 1024ULL;
  const size_t total_u4 = dram_bytes / sizeof(uint4);

  uint4* d_dram = nullptr;
  uint32_t* d_sink = nullptr;
  float* d_kh = nullptr;
  float* d_out = nullptr;
  int32_t* d_iout = nullptr;
  ST_CUDA_CHECK(cudaMalloc(&d_dram, dram_bytes));
  ST_CUDA_CHECK(cudaMalloc(&d_sink, 4096));
  ST_CUDA_CHECK(cudaMalloc(&d_kh, 4096));
  ST_CUDA_CHECK(cudaMalloc(&d_out, 65536));
  ST_CUDA_CHECK(cudaMalloc(&d_iout, 65536));
  const int sm_count = prop.multiProcessorCount;
  const int dram_blocks = sm_count * 8;
  const int dram_threads = 256;

  st_init_dram_kernel<<<dram_blocks, dram_threads>>>(d_dram, total_u4);
  ST_CUDA_CHECK(cudaMemset(d_sink, 0, 4096));
  ST_CUDA_CHECK(cudaDeviceSynchronize());

  // 1. >= 650 ms DVFS warmup (mix ALU keep-hot + DRAM streaming)
  auto w0 = std::chrono::steady_clock::now();
  double warmed_ms = 0.0;
  while (warmed_ms < double(warmup_ms)) {
    st_keep_hot_kernel<<<sm_count * 8, 256>>>(d_kh, 4000u);
    st_dram_stream_kernel<<<dram_blocks, dram_threads>>>(d_dram, d_sink, total_u4);
    ST_CUDA_CHECK(cudaDeviceSynchronize());
    warmed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
  }

  // 2. Calibrate multi-pass count for >= min_window_ms per timed sample
  cudaEvent_t ev0, ev1;
  ST_CUDA_CHECK(cudaEventCreate(&ev0));
  ST_CUDA_CHECK(cudaEventCreate(&ev1));
  ST_CUDA_CHECK(cudaEventRecord(ev0));
  for (int p = 0; p < 4; ++p) {
    st_dram_stream_kernel<<<dram_blocks, dram_threads>>>(d_dram, d_sink, total_u4);
  }
  ST_CUDA_CHECK(cudaEventRecord(ev1));
  ST_CUDA_CHECK(cudaEventSynchronize(ev1));
  float cal_ms = 1.0f;
  ST_CUDA_CHECK(cudaEventElapsedTime(&cal_ms, ev0, ev1));
  double single_pass_ms = std::max(0.05, double(cal_ms) / 4.0);
  int passes = static_cast<int>(std::ceil((min_window_ms * 1.4) / single_pass_ms));
  if (passes < 4) passes = 4;
  if (passes > 128) passes = 128;

  // Capture multi-pass DRAM loop into a CUDA graph for zero launch overhead
  cudaStream_t stream;
  ST_CUDA_CHECK(cudaStreamCreate(&stream));
  cudaGraph_t graph;
  cudaGraphExec_t graph_exec;
  ST_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int p = 0; p < passes; ++p) {
    st_dram_stream_kernel<<<dram_blocks, dram_threads, 0, stream>>>(d_dram, d_sink, total_u4);
  }
  ST_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  ST_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

  // Warmup graph twice
  for (int w = 0; w < 2; ++w) {
    ST_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
  }
  ST_CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<double> dram_ms_samples;
  std::vector<double> dram_gbps_samples;
  dram_ms_samples.reserve(samples);
  dram_gbps_samples.reserve(samples);
  const double bytes_per_sample = double(dram_bytes) * double(passes);

  for (int s = 0; s < samples; ++s) {
    ST_CUDA_CHECK(cudaEventRecord(ev0, stream));
    ST_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    ST_CUDA_CHECK(cudaEventRecord(ev1, stream));
    ST_CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    ST_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (ms > 0.0f) {
      dram_ms_samples.push_back(double(ms));
      dram_gbps_samples.push_back(bytes_per_sample / (double(ms) * 1e-3 * 1e9));
    }
  }
  cudaGraphExecDestroy(graph_exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  const double dram_window_ms = compute_percentile(dram_ms_samples, 0.50);
  const double dram_floor_gbps = compute_percentile(dram_gbps_samples, 0.50);
  const double dram_cv_pct = compute_cv_pct(dram_gbps_samples);

  // Verify DRAM stream wrote non-zero sink checksums & sustained >= 5.0 ms window
  std::vector<uint32_t> h_sink(256, 0);
  ST_CUDA_CHECK(cudaMemcpy(h_sink.data(), d_sink, 256u * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  uint32_t sink_or = 0;
  for (uint32_t v : h_sink) sink_or |= v;
  if (dram_window_ms < 5.0 || dram_floor_gbps <= 0.0 || sink_or == 0u) {
    std::fprintf(stderr,
                 "ERROR: DRAM probe failed closed (window_ms=%.4f < 5.0, gbps=%.4f, sink_or=0x%x)\n",
                 dram_window_ms, dram_floor_gbps, sink_or);
    return 3;
  }

  // 3. Tensor Core TFLOPS benchmarks (asm volatile PTX MMA — zero CSE)
  const int tc_blocks = sm_count * 16;
  const int tc_warps_per_block = 8;
  const uint32_t tc_iters = 1024u;

  const double ops_k16 = double(tc_blocks) * double(tc_warps_per_block) * double(tc_iters) * 16384.0;
  const double ops_k32 = double(tc_blocks) * double(tc_warps_per_block) * double(tc_iters) * 32768.0;
  const double ops_k64 = double(tc_blocks) * double(tc_warps_per_block) * double(tc_iters) * 65536.0;

  ST_CUDA_CHECK(cudaMemset(d_out, 0, 65536));
  const double fp16_tflops = bench_tc_tflops(
      [&]() { st_tc_fp16_kernel<<<tc_blocks, 256>>>(d_out, tc_iters); }, ops_k16, 3, 9);
  bool tc_outputs_ok = verify_device_float_nonzero(d_out, 16384);

  bool has_bf16 = (sm_num >= 80);
  double bf16_tflops = 0.0;
  if (has_bf16) {
    ST_CUDA_CHECK(cudaMemset(d_out, 0, 65536));
    bf16_tflops = bench_tc_tflops(
        [&]() { st_tc_bf16_kernel<<<tc_blocks, 256>>>(d_out, tc_iters); }, ops_k16, 3, 9);
    tc_outputs_ok = tc_outputs_ok && verify_device_float_nonzero(d_out, 16384);
  }

  bool has_int8 = (sm_num >= 80);
  double int8_tflops = 0.0;
  if (has_int8) {
    ST_CUDA_CHECK(cudaMemset(d_iout, 0, 65536));
    int8_tflops = bench_tc_tflops(
        [&]() { st_tc_int8_kernel<<<tc_blocks, 256>>>(d_iout, tc_iters); }, ops_k32, 3, 9);
    tc_outputs_ok = tc_outputs_ok && verify_device_i32_nonzero(d_iout, 16384);
  }

  // FP8 (m16n8k32 PTX mma.sync) is native on sm_89 and sm_120+; Hopper sm_90 uses wgmma (measured via cuBLASLt).
  bool has_fp8 = (sm_num >= 89);
  bool has_ptx_fp8 = (sm_num == 89 || sm_num >= 120);
  double fp8_tflops = 0.0;
  if (has_ptx_fp8) {
    ST_CUDA_CHECK(cudaMemset(d_out, 0, 65536));
    fp8_tflops = bench_tc_tflops(
        [&]() { st_tc_fp8_kernel<<<tc_blocks, 256>>>(d_out, tc_iters); }, ops_k32, 3, 9);
    tc_outputs_ok = tc_outputs_ok && verify_device_float_nonzero(d_out, 16384);
  }

  // FP4 (m16n8k64) on sm_120+
  bool has_fp4 = (sm_num >= 120);
  double fp4_tflops = 0.0;
  if (has_fp4) {
    ST_CUDA_CHECK(cudaMemset(d_out, 0, 65536));
    fp4_tflops = bench_tc_tflops(
        [&]() { st_tc_fp4_kernel<<<tc_blocks, 256>>>(d_out, tc_iters); }, ops_k64, 3, 9);
    tc_outputs_ok = tc_outputs_ok && verify_device_float_nonzero(d_out, 16384);
  }

  if (!tc_outputs_ok) {
    std::fprintf(stderr, "ERROR: Tensor Core output checksum verification failed\n");
    return 4;
  }

  // 4. Non-tautological 0-ULP IEEE-754 FMA parity verification + SHA-256 digest
  const uint32_t parity_n = 65536u;
  const size_t parity_bytes = size_t(parity_n) * sizeof(float);
  std::vector<float> hx(parity_n), hy(parity_n), href(parity_n), hgpu(parity_n);
  uint32_t rounding_divergences = 0;
  for (uint32_t i = 0; i < parity_n; ++i) {
    float a = make_non_dyadic_f32(i * 2u + 1u);
    float b = make_non_dyadic_f32(i * 2u + 2u);
    hx[i] = a;
    hy[i] = b;
    float c = std::fmaf(a, b, 0.31415927f);
    float d = std::fmaf(c, -0.71828183f, a);
    float e = std::fmaf(d, b, -c);
    href[i] = std::fmaf(e, 1.41421356f, d);
    // Confirm inputs genuinely exercise fused rounding (prevent FP contraction via volatile products)
    volatile float ab = a * b;
    float cu = ab + 0.31415927f;
    volatile float cm = cu * -0.71828183f;
    float du = cm + a;
    volatile float dm = du * b;
    float eu = dm - cu;
    volatile float em = eu * 1.41421356f;
    float ru = em + du;
    if (std::memcmp(&href[i], &ru, sizeof(float)) != 0) {
      rounding_divergences++;
    }
  }
  float *dx = nullptr, *dy = nullptr, *dout = nullptr;
  ST_CUDA_CHECK(cudaMalloc(&dx, parity_bytes));
  ST_CUDA_CHECK(cudaMalloc(&dy, parity_bytes));
  ST_CUDA_CHECK(cudaMalloc(&dout, parity_bytes));
  ST_CUDA_CHECK(cudaMemcpy(dx, hx.data(), parity_bytes, cudaMemcpyHostToDevice));
  ST_CUDA_CHECK(cudaMemcpy(dy, hy.data(), parity_bytes, cudaMemcpyHostToDevice));
  st_parity_verify_kernel<<<(parity_n + 255u) / 256u, 256>>>(dx, dy, dout, parity_n);
  ST_CUDA_CHECK(cudaDeviceSynchronize());
  ST_CUDA_CHECK(cudaMemcpy(hgpu.data(), dout, parity_bytes, cudaMemcpyDeviceToHost));
  bool parity_ok = (rounding_divergences > 1000u) &&
                   (std::memcmp(hgpu.data(), href.data(), parity_bytes) == 0);
  Sha256 sha;
  sha.init();
  sha.update(reinterpret_cast<const uint8_t*>(hgpu.data()), parity_bytes);
  std::string parity_sha = sha.hex();
  cudaFree(dx);
  cudaFree(dy);
  cudaFree(dout);

  // 5. Optional P2P bandwidth (when >= 2 GPUs) — included in <= 512 MiB footprint accounting
  bool p2p_supported = false;
  double p2p_unidir_gb_s = 0.0;
  size_t p2p_footprint_bytes = 0;
  if (ndev >= 2) {
    int c01 = 0, c10 = 0;
    cudaDeviceCanAccessPeer(&c01, 0, 1);
    cudaDeviceCanAccessPeer(&c10, 1, 0);
    p2p_supported = (c01 != 0 && c10 != 0);
    if (p2p_supported) {
      cudaSetDevice(0); cudaDeviceEnablePeerAccess(1, 0); cudaGetLastError();
      cudaSetDevice(1); cudaDeviceEnablePeerAccess(0, 0); cudaGetLastError();
      const size_t psz = 32ULL << 20;
      void *p0 = nullptr, *p1 = nullptr;
      cudaError_t e0 = cudaSetDevice(0);
      if (e0 == cudaSuccess) e0 = cudaMalloc(&p0, psz);
      cudaError_t e1 = cudaSetDevice(1);
      if (e1 == cudaSuccess) e1 = cudaMalloc(&p1, psz);
      if (e0 == cudaSuccess && e1 == cudaSuccess && p0 && p1) {
        p2p_footprint_bytes = 2u * psz;
        cudaSetDevice(0);
        if (cudaMemcpyPeer(p1, 1, p0, 0, psz) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess) {
          auto pt0 = std::chrono::steady_clock::now();
          bool copy_ok = true;
          for (int k = 0; k < 8; ++k) {
            if (cudaMemcpyPeer(p1, 1, p0, 0, psz) != cudaSuccess) {
              copy_ok = false;
              break;
            }
          }
          if (copy_ok && cudaDeviceSynchronize() == cudaSuccess) {
            double pdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - pt0).count();
            if (pdt > 0.0) p2p_unidir_gb_s = (double(psz) * 8.0) / pdt / 1e9;
          }
        }
      }
      if (p0) { cudaSetDevice(0); cudaFree(p0); }
      if (p1) { cudaSetDevice(1); cudaFree(p1); }
      cudaSetDevice(device_idx);
    }
  }

  // 6. Optional 24-thread async pread NVMe probe
  NvmeProbeResult nvme;
  if (!skip_nvme) {
    nvme = run_nvme_probe(nvme_dir, 24);
  }

  const double core_footprint_mib =
      double(dram_bytes + 4096u + 4096u + 65536u + 65536u + 3u * parity_bytes + p2p_footprint_bytes) /
      (1024.0 * 1024.0);

  cudaFree(d_dram);
  cudaFree(d_sink);
  cudaFree(d_kh);
  cudaFree(d_out);
  cudaFree(d_iout);

  // 7. Dual-path cuBLASLt dense ceiling + grouped-GEMM occupancy probe (runs after d_dram free;
  //    peak = 32 MiB workspace + (a_mat + b_mat + c_mat) * b_store = 384 MiB at default pool_experts=64,
  //    1440 MiB at --pool-experts 256 --allow-large-pool).
  struct OccPoint {
    int m_total;
    double rows_per_expert;
    double bf16_tflops;
    double fp8_tflops;
    double active_tflops;
  };
  bool cublaslt_supported = false;
  double cublaslt_bf16_tflops = 0.0;
  double cublaslt_fp8_tflops = 0.0;
  size_t occ_peak_bytes = 0;
  std::vector<OccPoint> occ_points;
  const int occ_m_vals[4] = {128, 512, 2048, 8192};

#if defined(FABRICTUNE_WITH_CUBLASLT)
  {
    cublasLtHandle_t lt_handle = nullptr;
    if (cublasLtCreate(&lt_handle) == CUBLAS_STATUS_SUCCESS && lt_handle != nullptr) {
      void* ws = nullptr;
      const size_t ws_bytes = 32ULL << 20;
      if (cudaMalloc(&ws, ws_bytes) == cudaSuccess) {
        occ_peak_bytes = std::max(occ_peak_bytes, ws_bytes);
        auto run_lt_gemm = [&](int M, int N, int K, int batch_count, bool use_fp8, double& out_ms) -> bool {
          const size_t elem_ab = use_fp8 ? 1u : 2u;
          const size_t elem_c = 2u;
          const size_t a_mat = size_t(M) * size_t(K) * elem_ab;
          const size_t b_mat = size_t(K) * size_t(N) * elem_ab;
          const size_t c_mat = size_t(M) * size_t(N) * elem_c;
          // Cap batch storage to configurable --pool-experts (default 64 keeps peak <= 384 MiB;
          // --pool-experts 256 --allow-large-pool uses 1440 MiB on high-VRAM GPUs).
          const int b_store = std::min(batch_count, pool_experts);
          void *dA = nullptr, *dB = nullptr, *dC = nullptr;
          if (cudaMalloc(&dA, a_mat * size_t(b_store)) != cudaSuccess) return false;
          if (cudaMalloc(&dB, b_mat * size_t(b_store)) != cudaSuccess) { cudaFree(dA); return false; }
          if (cudaMalloc(&dC, c_mat * size_t(b_store)) != cudaSuccess) { cudaFree(dA); cudaFree(dB); return false; }
          occ_peak_bytes = std::max(occ_peak_bytes, ws_bytes + (a_mat + b_mat + c_mat) * size_t(b_store));
          cudaMemset(dA, 0x3c, a_mat * size_t(b_store));
          cudaMemset(dB, 0x3c, b_mat * size_t(b_store));
          cudaMemset(dC, 0, c_mat * size_t(b_store));

          cublasLtMatmulDesc_t op_desc = nullptr;
          cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
          cublasLtMatmulPreference_t pref = nullptr;
          bool ok = false;
          if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
            cublasOperation_t trans_a = CUBLAS_OP_T;
            cublasOperation_t trans_b = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
            cudaDataType_t dt_ab = use_fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
            cudaDataType_t dt_c = CUDA_R_16BF;
            if (cublasLtMatrixLayoutCreate(&a_desc, dt_ab, K, M, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&b_desc, dt_ab, K, N, K) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatrixLayoutCreate(&c_desc, dt_c, M, N, M) == CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
              if (batch_count > 1) {
                int32_t bc = b_store;
                int64_t sa = int64_t(M) * int64_t(K);
                int64_t sb = int64_t(K) * int64_t(N);
                int64_t sc = int64_t(M) * int64_t(N);
                cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
                cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
                cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc));
              }
              cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
              cublasLtMatmulHeuristicResult_t heur{};
              int found = 0;
              if (cublasLtMatmulAlgoGetHeuristic(lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &found) == CUBLAS_STATUS_SUCCESS && found > 0) {
                float alpha = 1.0f, beta = 0.0f;
                const int reps_per_layer = std::max(1, batch_count / b_store);
                auto invoke = [&]() -> bool {
                  for (int r = 0; r < reps_per_layer; ++r) {
                    if (cublasLtMatmul(lt_handle, op_desc, &alpha, dA, a_desc, dB, b_desc, &beta, dC, c_desc, dC, c_desc, &heur.algo, ws, ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                      return false;
                    }
                  }
                  return true;
                };
                bool ran_ok = true;
                for (int w = 0; w < 3 && ran_ok; ++w) ran_ok = invoke();
                cudaDeviceSynchronize();
                if (ran_ok) {
                  cudaEvent_t ev0, ev1;
                  cudaEventCreate(&ev0);
                  cudaEventCreate(&ev1);
                  std::vector<double> ms_samples;
                  for (int it = 0; it < 7 && ran_ok; ++it) {
                    cudaEventRecord(ev0, 0);
                    ran_ok = invoke();
                    cudaEventRecord(ev1, 0);
                    cudaEventSynchronize(ev1);
                    float ms_f = 0.0f;
                    cudaEventElapsedTime(&ms_f, ev0, ev1);
                    if (ms_f > 0.0f) ms_samples.push_back(double(ms_f));
                  }
                  cudaEventDestroy(ev0);
                  cudaEventDestroy(ev1);
                  if (ran_ok && !ms_samples.empty()) {
                    std::sort(ms_samples.begin(), ms_samples.end());
                    const double med_ms = ms_samples[ms_samples.size() / 2];
                    const double executed = double(reps_per_layer) * double(b_store);
                    out_ms = med_ms * (double(batch_count) / std::max(1.0, executed));
                    ok = true;
                  }
                }
              }
            }
          }
          if (pref) cublasLtMatmulPreferenceDestroy(pref);
          if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
          if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
          if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
          if (op_desc) cublasLtMatmulDescDestroy(op_desc);
          cudaFree(dA);
          cudaFree(dB);
          cudaFree(dC);
          return ok;
        };

        // Dense 4096^3 BF16 and FP8
        double dense_bf16_ms = 0.0, dense_fp8_ms = 0.0;
        const double dense_flops = 2.0 * 4096.0 * 4096.0 * 4096.0;
        if (has_bf16 && run_lt_gemm(4096, 4096, 4096, 1, false, dense_bf16_ms) && dense_bf16_ms > 0.0) {
          cublaslt_bf16_tflops = (dense_flops / (dense_bf16_ms * 1e-3)) / 1e12;
          cublaslt_supported = true;
        }
        if (has_fp8 && run_lt_gemm(4096, 4096, 4096, 1, true, dense_fp8_ms) && dense_fp8_ms > 0.0) {
          cublaslt_fp8_tflops = (dense_flops / (dense_fp8_ms * 1e-3)) / 1e12;
          cublaslt_supported = true;
        }

        // Grouped GEMM occupancy at E=256, topk=8, H=2048, I=512 for M_total in {128, 512, 2048, 8192}
        if (cublaslt_supported) {
          for (int mi = 0; mi < 4; ++mi) {
            const int m_tot = occ_m_vals[mi];
            const int m_e = std::max(1, (m_tot * 8) / 256);
            const double flops_layer = 256.0 * (2.0 * double(m_e) * 1024.0 * 2048.0 + 2.0 * double(m_e) * 2048.0 * 512.0);
            double up_bf16 = 0.0, dn_bf16 = 0.0, up_fp8 = 0.0, dn_fp8 = 0.0;
            double bf_tf = 0.0, fp8_tf = 0.0;
            if (has_bf16 && run_lt_gemm(m_e, 1024, 2048, 256, false, up_bf16) &&
                run_lt_gemm(m_e, 2048, 512, 256, false, dn_bf16) && (up_bf16 + dn_bf16) > 0.0) {
              bf_tf = (flops_layer / ((up_bf16 + dn_bf16) * 1e-3)) / 1e12;
            }
            if (has_fp8 && run_lt_gemm(m_e, 1024, 2048, 256, true, up_fp8) &&
                run_lt_gemm(m_e, 2048, 512, 256, true, dn_fp8) && (up_fp8 + dn_fp8) > 0.0) {
              fp8_tf = (flops_layer / ((up_fp8 + dn_fp8) * 1e-3)) / 1e12;
            }
            double act_tf = fp8_tf > 0.0 ? fp8_tf : bf_tf;
            if (act_tf > 0.0) {
              occ_points.push_back(OccPoint{m_tot, double(m_tot) * 8.0 / 256.0, bf_tf, fp8_tf, act_tf});
            }
          }
        }
        cudaFree(ws);
      }
      cublasLtDestroy(lt_handle);
    }
  }
#endif

  const double occ_peak_mib = double(occ_peak_bytes) / (1024.0 * 1024.0);
  const double total_footprint_mib = std::fmax(core_footprint_mib, occ_peak_mib);
  const bool large_pool_opt_in = allow_large_pool && (pool_experts > 64) && (occ_peak_mib > 512.0);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "{\n";
  std::cout << "  \"ok\": true,\n";
  std::cout << "  \"backend\": \"cuda\",\n";
  std::cout << "  \"device_name\": \"" << json_escape(prop.name) << "\",\n";
  std::cout << "  \"arch\": \"sm_" << prop.major << prop.minor << "\",\n";
  std::cout << "  \"gpu_cores_or_sms\": " << sm_count << ",\n";
  std::cout << "  \"gpu_count\": " << ndev << ",\n";
  std::cout << "  \"total_vram_gib\": " << (double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)) << ",\n";
  std::cout << "  \"ceilings\": {\n";
  std::cout << "    \"dram_floor_GB_s\": " << dram_floor_gbps << ",\n";
  std::cout << "    \"dram_probe_window_ms\": " << dram_window_ms << ",\n";
  std::cout << "    \"dram_probe_buffer_mib\": " << buffer_mib << ",\n";
  std::cout << "    \"dram_probe_passes\": " << passes << ",\n";
  std::cout << "    \"fp16_tflops\": " << fp16_tflops << ",\n";
  if (has_bf16) std::cout << "    \"bf16_tflops\": " << bf16_tflops << ",\n";
  else std::cout << "    \"bf16_tflops\": null,\n";
  const double top_fp8_tflops = has_ptx_fp8 ? fp8_tflops : cublaslt_fp8_tflops;
  const bool has_top_fp8 = (top_fp8_tflops > 0.0);
  if (has_top_fp8) std::cout << "    \"fp8_tflops\": " << top_fp8_tflops << ",\n";
  else std::cout << "    \"fp8_tflops\": null,\n";
  if (has_fp4) std::cout << "    \"fp4_tflops\": " << fp4_tflops << ",\n";
  else std::cout << "    \"fp4_tflops\": null,\n";
  if (has_int8) std::cout << "    \"int8_tflops\": " << int8_tflops << ",\n";
  else std::cout << "    \"int8_tflops\": null,\n";
  std::cout << "    \"tflops_by_path\": {\n";
  std::cout << "      \"cublaslt_supported\": " << (cublaslt_supported ? "true" : "false") << ",\n";
  std::cout << "      \"ptx_tc\": {\n";
  std::cout << "        \"fp16\": " << fp16_tflops << ",\n";
  if (has_bf16) std::cout << "        \"bf16\": " << bf16_tflops << ",\n";
  else std::cout << "        \"bf16\": null,\n";
  if (has_ptx_fp8) std::cout << "        \"fp8\": " << fp8_tflops << ",\n";
  else std::cout << "        \"fp8\": null,\n";
  if (has_fp4) std::cout << "        \"fp4\": " << fp4_tflops << ",\n";
  else std::cout << "        \"fp4\": null,\n";
  if (has_int8) std::cout << "        \"int8\": " << int8_tflops << "\n";
  else std::cout << "        \"int8\": null\n";
  std::cout << "      },\n";
  if (cublaslt_supported) {
    std::cout << "      \"cublaslt_dense\": {\n";
    if (cublaslt_bf16_tflops > 0.0) std::cout << "        \"bf16\": " << cublaslt_bf16_tflops << ",\n";
    else std::cout << "        \"bf16\": null,\n";
    if (cublaslt_fp8_tflops > 0.0) std::cout << "        \"fp8\": " << cublaslt_fp8_tflops << "\n";
    else std::cout << "        \"fp8\": null\n";
    std::cout << "      }\n";
  } else {
    std::cout << "      \"cublaslt_dense\": null\n";
  }
  if (!occ_points.empty()) {
    std::cout << "    },\n";
    std::cout << "    \"grouped_gemm_occupancy\": {\n";
    std::cout << "      \"large_pool_opt_in\": " << (large_pool_opt_in ? "true" : "false") << ",\n";
    std::cout << "      \"stage_footprint_mib\": " << occ_peak_mib << ",\n";
    std::cout << "      \"shape\": {\"num_experts\": 256, \"topk\": 8, \"hidden\": 2048, \"inter\": 512, \"dtype\": \"fp8_and_bf16\", \"weight_pool_experts\": "
              << pool_experts << "},\n";
    std::cout << "      \"points\": {\n";
    for (size_t oi = 0; oi < occ_points.size(); ++oi) {
      const auto& p = occ_points[oi];
      std::cout << "        \"m_" << p.m_total << "\": {\"m_total\": " << p.m_total
                << ", \"rows_per_expert\": " << p.rows_per_expert << ", ";
      if (p.bf16_tflops > 0.0) std::cout << "\"cublaslt_bf16_tflops\": " << p.bf16_tflops << ", ";
      else std::cout << "\"cublaslt_bf16_tflops\": null, ";
      if (p.fp8_tflops > 0.0) std::cout << "\"cublaslt_fp8_tflops\": " << p.fp8_tflops << ", ";
      else std::cout << "\"cublaslt_fp8_tflops\": null, ";
      std::cout << "\"active_tflops\": " << p.active_tflops << "}"
                << (oi + 1 < occ_points.size() ? "," : "") << "\n";
    }
    std::cout << "      }\n";
    std::cout << "    }\n";
  } else {
    std::cout << "    }\n";
  }
  std::cout << "  },\n";
  std::cout << "  \"host\": {\n";
  std::cout << "    \"p2p_supported\": " << (p2p_supported ? "true" : "false") << ",\n";
  std::cout << "    \"p2p_unidir_GB_s\": " << p2p_unidir_gb_s << ",\n";
  if (nvme.ran) {
    std::cout << "    \"nvme_direct_io\": " << (nvme.direct_io ? "true" : "false") << ",\n";
    std::cout << "    \"nvme_page_cache_fallback\": " << (nvme.page_cache_fallback ? "true" : "false") << ",\n";
    std::cout << "    \"nvme_rand64k_GB_s\": " << nvme.rand64k_gb_s << ",\n";
    std::cout << "    \"nvme_rand4k_p50_us\": " << nvme.rand4k_p50_us << ",\n";
    std::cout << "    \"nvme_rand4k_p95_us\": " << nvme.rand4k_p95_us << "\n";
  } else {
    std::cout << "    \"nvme_direct_io\": null,\n";
    std::cout << "    \"nvme_page_cache_fallback\": null,\n";
    std::cout << "    \"nvme_rand64k_GB_s\": null,\n";
    std::cout << "    \"nvme_rand4k_p50_us\": null,\n";
    std::cout << "    \"nvme_rand4k_p95_us\": null\n";
  }
  std::cout << "  },\n";
  std::cout << "  \"verification\": {\n";
  std::cout << "    \"parity_0ulp_ok\": " << (parity_ok ? "true" : "false") << ",\n";
  std::cout << "    \"parity_0ulp_sha256\": \"" << parity_sha << "\",\n";
  std::cout << "    \"probe_footprint_mib\": " << total_footprint_mib << ",\n";
  std::cout << "    \"core_probe_footprint_mib\": " << core_footprint_mib << ",\n";
  std::cout << "    \"warmup_ms\": " << static_cast<int>(std::round(warmed_ms)) << ",\n";
  std::cout << "    \"cv_pct\": " << dram_cv_pct << "\n";
  std::cout << "  }\n";
  std::cout << "}\n";

  return parity_ok ? 0 : 2;
}
