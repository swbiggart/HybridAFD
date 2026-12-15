// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash 32-layer BF16 Vision Transformer (ViT) + 3x3 Aligner + Stream Merge on CUDA (sm_120/sm_121).
// Matches `third_party/tensorfold/zig/kernels/metal/deepseek_v41/vision.metal` 1:1 with exact BF16 rounding points.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdio.h>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "kernels_sm120_tc.cuh"
#include "safetensors.h"
#include "segment_graph.cuh"

namespace dsv41_vis {

constexpr uint32_t VIS_LAYERS = 32;
constexpr uint32_t VIS_DIM = 1024;
constexpr uint32_t VIS_HEADS = 16;
constexpr uint32_t VIS_HD = 64;
constexpr uint32_t VIS_INTER = 2816;
constexpr uint32_t VIS_PATCH = 14;
constexpr uint32_t VIS_PATCH_VALS = 3 * VIS_PATCH * VIS_PATCH; // 588
// Pad K=588 -> 640 (multiple of 64 & 32) so both bf16_gemm_sm120 (BK=32) and
// dispatch_bf16_gemm (K%64==0) execute with zero K-tail OOB reads.
constexpr uint32_t VIS_PATCH_K_PAD = 640;
constexpr uint32_t VIS_RATIO = 3;
constexpr uint32_t VIS_ALIGN_IN = VIS_DIM * VIS_RATIO * VIS_RATIO; // 9216
constexpr uint32_t VIS_OUT_DIM = 5120;
constexpr float    VIS_EPS = 1e-6f;
constexpr double   VIS_ROPE_THETA = 10000.0;
constexpr uint32_t VIS_VBASE = (1u << 24);
constexpr uint32_t VIS_IMAGE_TOKEN_ID = 129264u;

__device__ __forceinline__ float vis_bf_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint16_t vis_f_to_bf16(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t u;
    memcpy(&u, &b, 2);
    return u;
}

__device__ __forceinline__ float vis_bf16_to_f(uint16_t u) {
    __nv_bfloat16 b;
    memcpy(&b, &u, 2);
    return __bfloat162float(b);
}

// RMSNorm: X[rows][D] bf16, W[D] f32 -> Y[rows][D] bf16
__global__ void vis_rmsnorm_kernel(
        const uint16_t* __restrict__ X,
        const float* __restrict__ W,
        uint16_t* __restrict__ Y,
        uint32_t rows, uint32_t D, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = X + (size_t)r * D;
    uint16_t* yr = Y + (size_t)r * D;

    float sum = 0.0f;
    for (uint32_t c = tid; c < D; c += blockDim.x) {
        float v = vis_bf16_to_f(xr[c]);
        sum += v * v;
    }
    // Warp + block reduction
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float s_warp[32];
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31;
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const uint32_t nwarps = blockDim.x >> 5;
        for (uint32_t w = 0; w < nwarps; ++w) tot += s_warp[w];
        s_warp[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_warp[0];
    for (uint32_t c = tid; c < D; c += blockDim.x) {
        float v = vis_bf16_to_f(xr[c]) * inv * W[c];
        yr[c] = vis_f_to_bf16(v);
    }
}

// Linear epilogue matching tf_dsv41_vis_epi: ACC[rows][n] f32 + optional BIAS[n] bf16 -> bf16 round -> optional GELU -> optional residual add -> bf16
__global__ void vis_epi_kernel(
        const float* __restrict__ ACC,
        const uint16_t* __restrict__ BIAS,
        const uint16_t* __restrict__ RES,
        uint16_t* __restrict__ Y,
        uint32_t rows, uint32_t n, uint32_t do_gelu) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= n || row >= rows) return;
    const size_t at = (size_t)row * n + col;
    float v = ACC[at];
    if (BIAS) v = v + vis_bf16_to_f(BIAS[col]);
    float z = vis_bf_round(v);
    if (do_gelu) {
        z = vis_bf_round(0.5f * z * (1.0f + erff(z * 0.70710678118654752f)));
    }
    if (RES) {
        z = vis_bf_round(vis_bf16_to_f(RES[at]) + z);
    }
    Y[at] = vis_f_to_bf16(z);
}

// QKV bias + 2D RoPE matching tf_dsv41_vis_qkv: ACC[rows][3*D] f32 + BIAS[3*D] bf16 + CS[rows][hd/2] float2 -> QKV[rows][3*D] bf16
__global__ void vis_qkv_rope_kernel(
        const float* __restrict__ ACC,
        const uint16_t* __restrict__ BIAS,
        const float2* __restrict__ CS,
        uint16_t* __restrict__ QKV,
        uint32_t rows, uint32_t heads, uint32_t hd) {
    const uint32_t half_hd = hd >> 1;
    const uint32_t gx = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t gz = blockIdx.y;
    if (gx >= half_hd || row >= rows || gz >= 3u * heads) return;
    const uint32_t part = gz / heads;
    const uint32_t head = gz % heads;
    const uint32_t D = heads * hd;
    const uint32_t c1 = part * D + head * hd + gx;
    const size_t at = (size_t)row * (3u * D) + c1;
    const float x1 = vis_bf_round(ACC[at] + vis_bf16_to_f(BIAS[c1]));
    const float x2 = vis_bf_round(ACC[at + half_hd] + vis_bf16_to_f(BIAS[c1 + half_hd]));
    if (part == 2u) {
        QKV[at] = vis_f_to_bf16(x1);
        QKV[at + half_hd] = vis_f_to_bf16(x2);
        return;
    }
    const float2 cs = CS[(size_t)row * half_hd + gx];
    const float p = x1 * cs.x, q = x2 * cs.y;
    const float r = x2 * cs.x, s = x1 * cs.y;
    QKV[at] = vis_f_to_bf16(p - q);
    QKV[at + half_hd] = vis_f_to_bf16(r + s);
}

// Full bidirectional ViT attention matching tf_dsv41_vis_attn: 1 warp per (query, head), hd=64
__global__ void vis_attn_kernel(
        const uint16_t* __restrict__ QKV,
        uint16_t* __restrict__ O,
        uint32_t n, uint32_t heads, float scale) {
    const uint32_t qi = blockIdx.x;
    const uint32_t h  = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (qi >= n || h >= heads) return;
    const uint32_t D = heads * 64u;
    const size_t stride = 3ull * D;
    const uint16_t* qp = QKV + (size_t)qi * stride + h * 64u;
    float q[64];
    #pragma unroll
    for (uint32_t d = 0; d < 64u; ++d) q[d] = vis_bf16_to_f(qp[d]);

    float m = -3.0e38f, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t j0 = 0; j0 < n; j0 += 32u) {
        const uint32_t j = j0 + lane;
        float s = -3.0e38f;
        if (j < n) {
            const uint16_t* kp = QKV + (size_t)j * stride + D + h * 64u;
            float t = 0.0f;
            #pragma unroll
            for (uint32_t d = 0; d < 64u; ++d) t += q[d] * vis_bf16_to_f(kp[d]);
            s = t * scale;
        }
        float smax = s;
        for (int off = 16; off > 0; off >>= 1) smax = fmaxf(smax, __shfl_xor_sync(0xffffffff, smax, off));
        const float mn = fmaxf(m, smax);
        const float alpha = expf(m - mn);
        const float p = (j < n) ? expf(s - mn) : 0.0f;
        float psum = p;
        for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffff, psum, off);
        l = l * alpha + psum;
        acc0 *= alpha;
        acc1 *= alpha;
        const uint32_t cnt = (n - j0 < 32u) ? (n - j0) : 32u;
        for (uint32_t jj = 0; jj < cnt; ++jj) {
            const float pj = __shfl_sync(0xffffffff, p, jj);
            const uint16_t* vp = QKV + (size_t)(j0 + jj) * stride + 2u * D + h * 64u + 2u * lane;
            acc0 += pj * vis_bf16_to_f(vp[0]);
            acc1 += pj * vis_bf16_to_f(vp[1]);
        }
        m = mn;
    }
    uint16_t* op = O + (size_t)qi * D + h * 64u + 2u * lane;
    op[0] = vis_f_to_bf16(acc0 / l);
    op[1] = vis_f_to_bf16(acc1 / l);
}

// MLP SwiGLU matching tf_dsv41_vis_swiglu: ACC[rows][2*inter] f32 -> Y[rows][inter] bf16
__global__ void vis_swiglu_kernel(
        const float* __restrict__ ACC,
        uint16_t* __restrict__ Y,
        uint32_t rows, uint32_t inter) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= inter || row >= rows) return;
    const size_t at = (size_t)row * (2ull * inter) + col;
    const float gt = vis_bf_round(ACC[at]);
    const float up = vis_bf_round(ACC[at + inter]);
    const float s = vis_bf_round(gt / (1.0f + expf(-gt)));
    Y[(size_t)row * inter + col] = vis_f_to_bf16(s * up);
}

// 3x3 pixel unshuffle (F.unfold with zero padding) matching tf_dsv41_vis_unshuffle
__global__ void vis_unshuffle_kernel(
        const uint16_t* __restrict__ X,
        uint16_t* __restrict__ Y,
        uint32_t nh, uint32_t nw, uint32_t lh, uint32_t lw, uint32_t dim, uint32_t r) {
    const uint32_t rr = r * r;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= dim * rr || row >= lh * lw) return;
    const uint32_t c = col / rr;
    const uint32_t k = col % rr;
    const uint32_t py = (row / lw) * r + (k / r);
    const uint32_t px = (row % lw) * r + (k % r);
    const bool in = (py < nh && px < nw);
    Y[(size_t)row * (dim * rr) + col] = in ? X[((size_t)py * nw + px) * dim + c] : (uint16_t)0;
}

// Merge aligner features / delimiter embeddings into 4-stream HC buffer [rows][4][out_dim] bf16
__global__ void vis_merge_kernel(
        const uint16_t* __restrict__ FEAT,
        const uint16_t* __restrict__ DELIM,
        const int32_t* __restrict__ SRC,
        uint16_t* __restrict__ Y,
        uint32_t rows, uint32_t dim) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (col >= dim || row >= rows) return;
    const int32_t s = SRC[row];
    if (s <= -4) return;
    const uint16_t v = (s >= 0)
        ? FEAT[(size_t)s * dim + col]
        : DELIM[(size_t)(-1 - s) * dim + col];
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        Y[((size_t)row * 4ull + k) * dim + col] = v;
    }
}

// Compute 2D RoPE (cos, sin) pairs matching third_party/tensorfold/.../metal/vision.zig:ropeTable
// (inv_freq rounded to f32, pos * inv in f32, then cos/sin in f64 -> f32).
inline void build_rope_table_2d(std::vector<float2>& out, uint32_t gh, uint32_t gw, uint32_t hd = VIS_HD, double theta = VIS_ROPE_THETA) {
    const uint32_t half = hd / 2;
    const uint32_t qtr  = half / 2;
    out.resize((size_t)gh * gw * half);
    std::vector<float> inv_freq(qtr);
    for (uint32_t i = 0; i < qtr; ++i) {
        inv_freq[i] = (float)(1.0 / std::pow(theta, (2.0 * (double)i) / (double)half));
    }
    for (uint32_t y = 0; y < gh; ++y) {
        const float fy = (float)y;
        for (uint32_t x = 0; x < gw; ++x) {
            const float fx = (float)x;
            float2* dst = out.data() + ((size_t)y * gw + x) * half;
            for (uint32_t i = 0; i < qtr; ++i) {
                const double ay = (double)(fy * inv_freq[i]);
                const double ax = (double)(fx * inv_freq[i]);
                dst[i]       = make_float2((float)std::cos(ay), (float)std::sin(ay));
                dst[qtr + i] = make_float2((float)std::cos(ax), (float)std::sin(ax));
            }
        }
    }
}

struct VisBlockWeights {
    float*    norm1 = nullptr; // [VIS_DIM] f32
    uint16_t* wqkv  = nullptr; // [3*VIS_DIM, VIS_DIM] bf16
    uint16_t* bqkv  = nullptr; // [3*VIS_DIM] bf16
    uint16_t* wo    = nullptr; // [VIS_DIM, VIS_DIM] bf16
    uint16_t* bo    = nullptr; // [VIS_DIM] bf16
    float*    norm2 = nullptr; // [VIS_DIM] f32
    uint16_t* w1    = nullptr; // [2*VIS_INTER, VIS_DIM] bf16
    uint16_t* w2    = nullptr; // [VIS_DIM, VIS_INTER] bf16
};

struct Dsv41VisionTower {
    bool loaded = false;
    int  dev_id = 0;
    size_t weight_bytes = 0;

    uint16_t* patch_w = nullptr; // [VIS_DIM, VIS_PATCH_VALS] bf16
    uint16_t* patch_b = nullptr; // [VIS_DIM] bf16
    VisBlockWeights blocks[VIS_LAYERS]{};
    float*    final_norm = nullptr; // [VIS_DIM] f32
    uint16_t* al_w1   = nullptr; // [VIS_OUT_DIM, VIS_ALIGN_IN] bf16
    uint16_t* al_b1   = nullptr; // [VIS_OUT_DIM] bf16
    uint16_t* al_w2   = nullptr; // [VIS_OUT_DIM, VIS_OUT_DIM] bf16
    uint16_t* al_b2   = nullptr; // [VIS_OUT_DIM] bf16
    uint16_t* delims  = nullptr; // [3, VIS_OUT_DIM] bf16 (start, end, newline)

    // Reusable host & device scratch (grown lazily per max image size)
    uint32_t  cap_n = 0;
    uint32_t  cap_t = 0;
    std::vector<uint16_t> h_pin;
    std::vector<float2>   h_cs;
    uint16_t* d_pin = nullptr;
    uint16_t* d_x   = nullptr;
    uint16_t* d_xn  = nullptr;
    float*    d_acc = nullptr;
    uint16_t* d_qkv = nullptr;
    uint16_t* d_o   = nullptr;
    uint16_t* d_h   = nullptr;
    uint16_t* d_u   = nullptr;
    uint16_t* d_t   = nullptr;
    uint16_t* d_out = nullptr;
    float2*   d_cs  = nullptr;

    std::vector<void*> allocs;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        size_t bytes = count * sizeof(T);
        if (cudaMalloc(&p, bytes ? bytes : 256) != cudaSuccess) return nullptr;
        allocs.push_back(p);
        weight_bytes += bytes;
        return p;
    }

    uint16_t* upload_bf16(SafeTensorsFile& sf, const std::string& name) {
        const auto& ti = sf.need(name);
        const uint64_t nb = ti.nbytes();
        std::vector<uint8_t> raw(nb);
        sf.read_raw(ti, raw.data(), 0, nb);
        uint16_t* d = dev_alloc<uint16_t>(nb / 2);
        if (!d) return nullptr;
        if (cudaMemcpy(d, raw.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        return d;
    }

    uint16_t* upload_bf16_padded_rows(SafeTensorsFile& sf, const std::string& name, uint32_t rows, uint32_t k_raw, uint32_t k_pad) {
        const auto& ti = sf.need(name);
        const uint64_t expected_nb = (uint64_t)rows * k_raw * 2ull;
        if (ti.nbytes() != expected_nb) {
            fprintf(stderr, "[dsv41_vis] unexpected size for %s: got %llu expected %llu\n",
                    name.c_str(), (unsigned long long)ti.nbytes(), (unsigned long long)expected_nb);
            return nullptr;
        }
        std::vector<uint16_t> raw((size_t)rows * k_raw);
        sf.read_raw(ti, raw.data(), 0, expected_nb);
        std::vector<uint16_t> padded((size_t)rows * k_pad, 0u);
        for (uint32_t r = 0; r < rows; ++r) {
            memcpy(padded.data() + (size_t)r * k_pad, raw.data() + (size_t)r * k_raw, (size_t)k_raw * 2u);
        }
        uint16_t* d = dev_alloc<uint16_t>(padded.size());
        if (!d) return nullptr;
        if (cudaMemcpy(d, padded.data(), padded.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        return d;
    }

    float* upload_bf16_as_f32(SafeTensorsFile& sf, const std::string& name) {
        const auto& ti = sf.need(name);
        const uint64_t nb = ti.nbytes();
        size_t n = nb / 2;
        std::vector<uint16_t> raw(n);
        sf.read_raw(ti, raw.data(), 0, nb);
        std::vector<float> f32(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            memcpy(&f32[i], &u, 4);
        }
        float* d = dev_alloc<float>(n);
        if (!d) return nullptr;
        if (cudaMemcpy(d, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        return d;
    }

    bool load_from_file(const std::string& path, int device_id) {
        if (::access(path.c_str(), R_OK) != 0) return false;
        dev_id = device_id;
        if (cudaSetDevice(dev_id) != cudaSuccess) return false;
        SafeTensorsFile sf;
        sf.open(path);
        if (!sf.has("vision.patch_embed.proj.weight")) return false;

        bool ok = true;
        auto req = [&](auto* p) { if (!p) ok = false; return p; };

        patch_w = req(upload_bf16_padded_rows(sf, "vision.patch_embed.proj.weight", VIS_DIM, VIS_PATCH_VALS, VIS_PATCH_K_PAD));
        patch_b = req(upload_bf16(sf, "vision.patch_embed.proj.bias"));
        for (uint32_t k = 0; k < VIS_LAYERS && ok; ++k) {
            std::string pfx = "vision.blocks." + std::to_string(k);
            auto& b = blocks[k];
            b.norm1 = req(upload_bf16_as_f32(sf, pfx + ".norm1.weight"));
            b.wqkv  = req(upload_bf16(sf, pfx + ".attn.wqkv.weight"));
            b.bqkv  = req(upload_bf16(sf, pfx + ".attn.wqkv.bias"));
            b.wo    = req(upload_bf16(sf, pfx + ".attn.wo.weight"));
            b.bo    = req(upload_bf16(sf, pfx + ".attn.wo.bias"));
            b.norm2 = req(upload_bf16_as_f32(sf, pfx + ".norm2.weight"));
            b.w1    = req(upload_bf16(sf, pfx + ".mlp.w1.weight"));
            b.w2    = req(upload_bf16(sf, pfx + ".mlp.w2.weight"));
        }
        if (ok) {
            final_norm = req(upload_bf16_as_f32(sf, "vision.norm.weight"));
            al_w1 = req(upload_bf16(sf, "aligner.w1.weight"));
            al_b1 = req(upload_bf16(sf, "aligner.w1.bias"));
            al_w2 = req(upload_bf16(sf, "aligner.w2.weight"));
            al_b2 = req(upload_bf16(sf, "aligner.w2.bias"));

            // Contiguous [3, VIS_OUT_DIM] delimiters: start, end, newline
            delims = req(dev_alloc<uint16_t>(3ull * VIS_OUT_DIM));
            const char* dnames[3] = { "image_start", "image_end", "image_newline" };
            for (int i = 0; i < 3 && ok; ++i) {
                const auto& ti = sf.need(dnames[i]);
                const uint64_t nb = ti.nbytes();
                if (nb < (uint64_t)VIS_OUT_DIM * 2ull) { ok = false; break; }
                std::vector<uint8_t> raw(nb);
                sf.read_raw(ti, raw.data(), 0, nb);
                if (cudaMemcpy(delims + (size_t)i * VIS_OUT_DIM, raw.data(), VIS_OUT_DIM * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            destroy();
            return false;
        }
        loaded = true;
        fprintf(stderr, "[dsv41_vis] loaded 32-layer BF16 ViT + 3x3 aligner from %s (%.2f MiB on GPU%d)\n",
                path.c_str(), weight_bytes / double(1ULL << 20), dev_id);
        return true;
    }

    void free_scratch() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_pin); cf(d_x); cf(d_xn); cf(d_acc); cf(d_qkv);
        cf(d_o); cf(d_h); cf(d_u); cf(d_t); cf(d_out); cf(d_cs);
        cap_n = 0; cap_t = 0;
    }

    void ensure_scratch(uint32_t n, uint32_t tokens) {
        if (n <= cap_n && tokens <= cap_t) return;
        if (cudaSetDevice(dev_id) != cudaSuccess) {
            throw std::runtime_error("[dsv41_vis] cudaSetDevice failed in ensure_scratch");
        }
        const uint32_t next_n = (n > cap_n) ? n : cap_n;
        const uint32_t next_t = (tokens > cap_t) ? tokens : cap_t;
        free_scratch();
        const size_t N = next_n, L = next_t;
        size_t acc_elems = N * 2ull * VIS_INTER;
        if (N * 3ull * VIS_DIM > acc_elems) acc_elems = N * 3ull * VIS_DIM;
        if (L * VIS_OUT_DIM > acc_elems) acc_elems = L * VIS_OUT_DIM;
        auto alloc_or_throw = [&](auto** ptr, size_t bytes, const char* label) {
            cudaError_t err = cudaMalloc(ptr, bytes ? bytes : 256);
            if (err != cudaSuccess) {
                free_scratch();
                throw std::runtime_error(std::string("[dsv41_vis] cudaMalloc failed for ") + label + ": " + cudaGetErrorString(err));
            }
        };
        alloc_or_throw(&d_pin, N * VIS_PATCH_K_PAD * 2, "d_pin");
        alloc_or_throw(&d_x,   N * VIS_DIM * 2, "d_x");
        alloc_or_throw(&d_xn,  N * VIS_DIM * 2, "d_xn");
        alloc_or_throw(&d_acc, acc_elems * 4, "d_acc");
        alloc_or_throw(&d_qkv, N * 3ull * VIS_DIM * 2, "d_qkv");
        alloc_or_throw(&d_o,   N * VIS_DIM * 2, "d_o");
        alloc_or_throw(&d_h,   N * VIS_INTER * 2, "d_h");
        alloc_or_throw(&d_u,   L * VIS_ALIGN_IN * 2, "d_u");
        alloc_or_throw(&d_t,   L * VIS_OUT_DIM * 2, "d_t");
        alloc_or_throw(&d_out, L * VIS_OUT_DIM * 2, "d_out");
        alloc_or_throw(&d_cs,  N * (VIS_HD / 2) * sizeof(float2), "d_cs");
        cap_n = next_n;
        cap_t = next_t;
    }

    // Run one image through the 32-layer ViT + 3x3 aligner; writes `lh * lw` rows of BF16[VIS_OUT_DIM] to `d_dst`.
    void encode_image(cudaStream_t st, const float* h_patches_f32, uint32_t gh, uint32_t gw, uint16_t* d_dst) {
        if (cudaSetDevice(dev_id) != cudaSuccess) {
            throw std::runtime_error("[dsv41_vis] cudaSetDevice failed in encode_image");
        }
        const uint32_t n = gh * gw;
        const uint32_t lh = (gh + VIS_RATIO - 1) / VIS_RATIO;
        const uint32_t lw = (gw + VIS_RATIO - 1) / VIS_RATIO;
        const uint32_t tokens = lh * lw;
        ensure_scratch(n, tokens);

        // Convert host patch f32 values (already bf16-exact) to zero-padded [n, VIS_PATCH_K_PAD] uint16 bf16
        h_pin.assign((size_t)n * VIS_PATCH_K_PAD, 0u);
        for (uint32_t r = 0; r < n; ++r) {
            const float* src = h_patches_f32 + (size_t)r * VIS_PATCH_VALS;
            uint16_t* dst = h_pin.data() + (size_t)r * VIS_PATCH_K_PAD;
            for (uint32_t c = 0; c < VIS_PATCH_VALS; ++c) {
                uint32_t u;
                memcpy(&u, &src[c], 4);
                dst[c] = (uint16_t)(u >> 16);
            }
        }
        build_rope_table_2d(h_cs, gh, gw);
        if (cudaMemcpyAsync(d_pin, h_pin.data(), h_pin.size() * 2u, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_cs, h_cs.data(), h_cs.size() * sizeof(float2), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            throw std::runtime_error("[dsv41_vis] H2D copy failed in encode_image");
        }

        // Patch embedding: [n, 640] x [1024, 640]^T (zero-padded from 588) + patch_b -> d_x[n, 1024]
        sm120::launch_bf16_linear(st, d_pin, patch_w, nullptr, d_acc, (int)n, (int)VIS_DIM, (int)VIS_PATCH_K_PAD, true);
        vis_epi_kernel<<<dim3((VIS_DIM + 255) / 256, n), 256, 0, st>>>(d_acc, patch_b, nullptr, d_x, n, VIS_DIM, 0);

        const float attn_scale = 1.0f / std::sqrt((float)VIS_HD);
        for (uint32_t k = 0; k < VIS_LAYERS; ++k) {
            const auto& b = blocks[k];
            // Attention block
            vis_rmsnorm_kernel<<<n, 256, 0, st>>>(d_x, b.norm1, d_xn, n, VIS_DIM, VIS_EPS);
            sm120::launch_bf16_linear(st, d_xn, b.wqkv, nullptr, d_acc, (int)n, (int)(3 * VIS_DIM), (int)VIS_DIM, true);
            vis_qkv_rope_kernel<<<dim3(n, 3 * VIS_HEADS), VIS_HD / 2, 0, st>>>(d_acc, b.bqkv, d_cs, d_qkv, n, VIS_HEADS, VIS_HD);
            vis_attn_kernel<<<dim3(n, VIS_HEADS), 32, 0, st>>>(d_qkv, d_o, n, VIS_HEADS, attn_scale);
            sm120::launch_bf16_linear(st, d_o, b.wo, nullptr, d_acc, (int)n, (int)VIS_DIM, (int)VIS_DIM, true);
            vis_epi_kernel<<<dim3((VIS_DIM + 255) / 256, n), 256, 0, st>>>(d_acc, b.bo, d_x, d_x, n, VIS_DIM, 0);

            // MLP block (SwiGLU)
            vis_rmsnorm_kernel<<<n, 256, 0, st>>>(d_x, b.norm2, d_xn, n, VIS_DIM, VIS_EPS);
            sm120::launch_bf16_linear(st, d_xn, b.w1, nullptr, d_acc, (int)n, (int)(2 * VIS_INTER), (int)VIS_DIM, true);
            vis_swiglu_kernel<<<dim3((VIS_INTER + 255) / 256, n), 256, 0, st>>>(d_acc, d_h, n, VIS_INTER);
            sm120::launch_bf16_linear(st, d_h, b.w2, nullptr, d_acc, (int)n, (int)VIS_DIM, (int)VIS_INTER, true);
            vis_epi_kernel<<<dim3((VIS_DIM + 255) / 256, n), 256, 0, st>>>(d_acc, nullptr, d_x, d_x, n, VIS_DIM, 0);
        }

        // Final norm -> 3x3 unshuffle -> Aligner (Linear + GELU -> Linear)
        vis_rmsnorm_kernel<<<n, 256, 0, st>>>(d_x, final_norm, d_xn, n, VIS_DIM, VIS_EPS);
        vis_unshuffle_kernel<<<dim3((VIS_ALIGN_IN + 255) / 256, tokens), 256, 0, st>>>(d_xn, d_u, gh, gw, lh, lw, VIS_DIM, VIS_RATIO);
        sm120::launch_bf16_linear(st, d_u, al_w1, nullptr, d_acc, (int)tokens, (int)VIS_OUT_DIM, (int)VIS_ALIGN_IN, true);
        vis_epi_kernel<<<dim3((VIS_OUT_DIM + 255) / 256, tokens), 256, 0, st>>>(d_acc, al_b1, nullptr, d_t, tokens, VIS_OUT_DIM, 1);
        sm120::launch_bf16_linear(st, d_t, al_w2, nullptr, d_acc, (int)tokens, (int)VIS_OUT_DIM, (int)VIS_OUT_DIM, true);
        vis_epi_kernel<<<dim3((VIS_OUT_DIM + 255) / 256, tokens), 256, 0, st>>>(d_acc, al_b2, nullptr, d_dst ? d_dst : d_out, tokens, VIS_OUT_DIM, 0);
    }

    void destroy() {
        if (!loaded && allocs.empty()) return;
        cudaSetDevice(dev_id);
        free_scratch();
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        loaded = false;
        weight_bytes = 0;
    }
};

// DeepSeek-V4.1 upper-layer AFD FFN join with transposed COMB layout (`c[i], c[4+i], c[8+i], c[12+i]`).
__global__ __launch_bounds__(256) void dsv41_add_routed_hc_post_kernel(
        const uint16_t* shared_bf16,
        const uint16_t* __restrict__ routed_bf16,
        const uint16_t* __restrict__ x1,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        uint16_t* __restrict__ x_out,
        uint32_t R, uint32_t H) {
    hybridafd::pdl_enter();
    const uint32_t row = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R || d >= H) return;
    const float m = sm120::bf16_to_f(shared_bf16[(size_t)row * H + d]) + sm120::bf16_to_f(routed_bf16[(size_t)row * H + d]);
    const float mb = sm120::bf16_to_f(sm120::f_to_bf16(m)); // exact BF16 join before hc_post
    float xs[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) xs[s] = sm120::bf16_to_f(x1[((size_t)row * 4 + s) * H + d]);
    const float* p = post + (size_t)row * 4;
    const float* c = comb + (size_t)row * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float c0 = c[i], c1 = c[4 + i], c2 = c[8 + i], c3 = c[12 + i];
        x_out[((size_t)row * 4 + i) * H + d] =
            sm120::f_to_bf16(p[i] * mb + ((c0 * xs[0] + c1 * xs[1] + c2 * xs[2]) + c3 * xs[3]));
    }
}

// DeepSeek-V4.1 top-6 router selection with optional multimodal `bias_vl` + `is_image` row mask.
__global__ __launch_bounds__(32) void dsv41_router_select_kernel(
        const float* __restrict__ logits, const float* __restrict__ bias,
        int32_t* __restrict__ picks, float* __restrict__ wts,
        uint32_t R, float scale,
        const float* __restrict__ bias_vl = nullptr,
        const uint8_t* __restrict__ is_image = nullptr) {
    const uint32_t r = blockIdx.x, lane = threadIdx.x;
    if (r >= R) return;
    const float* lg = logits + (size_t)r * 384;
    const float* b = (bias_vl && is_image && is_image[r]) ? bias_vl : bias;
    float s[12], ch[12];
    int eid[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int e = j * 32 + (int)lane;
        s[j] = sqrtf(sm120::softplus_exact(lg[e]));
        ch[j] = s[j] + b[e];
        eid[j] = e;
    }
    float w[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best = -INFINITY;
        int bid = 384;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (eid[j] >= 0 && (ch[j] > best || (ch[j] == best && eid[j] < bid))) {
                best = ch[j]; bid = eid[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        float mine = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (eid[j] == bid) { mine = s[j]; eid[j] = -1; ch[j] = -INFINITY; }
        }
        w[k] = __shfl_sync(0xffffffffu, mine, bid & 31);
        if (lane == 0) picks[(size_t)r * 6 + k] = bid;
    }
    if (lane == 0) {
        float tot = w[0] + w[1] + w[2] + w[3] + w[4] + w[5];
        for (int k = 0; k < 6; ++k) wts[(size_t)r * 6 + k] = (w[k] / (tot + 1e-20f)) * scale;
    }
}

// DeepSeek-V4.1 vectorized 256-thread Engram gate with optional `is_image[R]` masking (G = 0.0f on vision rows).
__global__ __launch_bounds__(256) void dsv41_engram_gate_kernel(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ KV,
        const uint16_t* __restrict__ Qw, const uint16_t* __restrict__ Kw,
        float* __restrict__ G, uint32_t R, uint32_t H, float eps, float dscale,
        const uint8_t* __restrict__ is_image = nullptr) {
    const uint32_t tg = blockIdx.x;
    if (tg >= R * 4u) return;
    const uint32_t r = tg >> 2, hc = tg & 3u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (is_image && is_image[r] != 0u) {
        if (tid == 0) G[tg] = 0.0f;
        return;
    }
    const uint4* h8  = reinterpret_cast<const uint4*>(X + (size_t)tg * H);
    const uint4* k8  = reinterpret_cast<const uint4*>(KV + ((size_t)r * 5 + hc) * H);
    const uint4* qw8 = reinterpret_cast<const uint4*>(Qw + (size_t)hc * H);
    const uint4* kw8 = reinterpret_cast<const uint4*>(Kw + (size_t)hc * H);
    const uint32_t H8 = H >> 3;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (uint32_t i = tid; i < H8; i += 256) {
        uint4 hv = h8[i], kv = k8[i], qv = qw8[i], wv = kw8[i];
        uint32_t ha[4] = {hv.x, hv.y, hv.z, hv.w}, ka[4] = {kv.x, kv.y, kv.z, kv.w};
        uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float x0 = sm120::bf16_to_f(ha[u] & 0xFFFFu), x1 = sm120::bf16_to_f(ha[u] >> 16);
            float y0 = sm120::bf16_to_f(ka[u] & 0xFFFFu), y1 = sm120::bf16_to_f(ka[u] >> 16);
            float q0 = sm120::bf16_to_f(qa[u] & 0xFFFFu), q1 = sm120::bf16_to_f(qa[u] >> 16);
            float w0 = sm120::bf16_to_f(wa[u] & 0xFFFFu), w1 = sm120::bf16_to_f(wa[u] >> 16);
            sh = fmaf(x0, x0, fmaf(x1, x1, sh));
            sk = fmaf(y0, y0, fmaf(y1, y1, sk));
            sd = fmaf((x0 * (q0 * w0)), y0, fmaf((x1 * (q1 * w1)), y1, sd));
        }
    }
    __shared__ float sm[3][8];
    sh = sm120::warp_sum(sh); sk = sm120::warp_sum(sk); sd = sm120::warp_sum(sd);
    if (lane == 0) { sm[0][warp] = sh; sm[1][warp] = sk; sm[2][warp] = sd; }
    __syncthreads();
    if (tid == 0) {
        float th = 0, tk = 0, td = 0;
        for (int w = 0; w < 8; ++w) { th += sm[0][w]; tk += sm[1][w]; td += sm[2][w]; }
        const float rstd = rsqrtf(th / (float)H + eps) * rsqrtf(tk / (float)H + eps);
        const float dot = (td * rstd) * dscale;
        const float z = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        G[tg] = 1.0f / (1.0f + expf(-z));
    }
}

} // namespace dsv41_vis
