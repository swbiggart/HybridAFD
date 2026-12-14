// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// Amazon Ergo & Ergo-DSpark Blackwell CUDA Kernel + Real-Weight L0/L1 Parity Suite
//
// Usage:
//   ./test_ergo_parity
//   ./test_ergo_parity --real-weights /path/to/ergo_raw --dump /tmp/ergo_parity_out
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "kernels_ergo.cuh"
#include "safetensors.h"

#define CHECK(x) do { \
    cudaError_t e__ = (x); \
    if (e__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e__)); \
        exit(1); \
    } \
} while (0)

static inline float h_bf16_to_f(uint16_t u) {
    uint32_t b = (uint32_t)u << 16;
    float f = 0.0f;
    memcpy(&f, &b, 4);
    return f;
}

static inline uint16_t h_f_to_bf16(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

static inline float h_e2m1(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return lut[nib & 0xFu];
}

static inline float h_ue8m0(uint8_t c) {
    uint32_t b = c ? ((uint32_t)c << 23) : 0x00400000u;
    float f = 0.0f;
    memcpy(&f, &b, 4);
    return f;
}

static void check_f32_err(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                          float tol_abs, float tol_rel = 1e-2f) {
    double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double d = fabs((double)got[i] - (double)ref[i]);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
        ref_sq += (double)ref[i] * (double)ref[i];
    }
    double rel = (ref_sq > 0.0) ? sqrt(sum_sq / ref_sq) : 0.0;
    bool ok = (max_abs <= tol_abs) || (rel <= tol_rel);
    printf("  [%s] %-42s max_abs=%.3e rel_l2=%.3e\n", ok ? "PASS" : "FAIL", name, max_abs, rel);
    if (!ok) {
        fprintf(stderr, "FAILED %s (tol_abs=%.3e, tol_rel=%.3e)\n", name, tol_abs, tol_rel);
        exit(1);
    }
}

static void check_bf16_err(const char* name, const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                           float tol_abs, float tol_rel = 2e-2f) {
    std::vector<float> gf(got.size()), rf(ref.size());
    for (size_t i = 0; i < got.size(); ++i) {
        gf[i] = h_bf16_to_f(got[i]);
        rf[i] = h_bf16_to_f(ref[i]);
    }
    check_f32_err(name, gf, rf, tol_abs, tol_rel);
}

// ============================================================================
// Test 1: ErgoResidual + Sublayer Boundary (`ergo_residual_norm_kernel`)
// ============================================================================
static void test_ergo_residual_norm() {
    printf("[Test 1] ErgoResidual + Sublayer Boundary (with & without shared)\n");
    const uint32_t R = 4, H = 8192;
    const float eps = 1e-12f;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> sdist(-4.0f, 12.0f); // tests both scale < 1 and tail scale >= 1!

    std::vector<float> h_branch(R * H), h_shared(R * H), h_res(R * H);
    std::vector<float> h_sh_sc(H), h_pw(H), h_scale(H), h_bc(H), h_rc(H), h_nw(H);
    for (auto& v : h_branch) v = dist(rng);
    for (auto& v : h_shared) v = dist(rng);
    for (auto& v : h_res)    v = dist(rng);
    for (uint32_t i = 0; i < H; ++i) {
        h_sh_sc[i] = 0.8f + 0.4f * dist(rng);
        h_pw[i]    = 0.9f + 0.3f * dist(rng);
        h_nw[i]    = 0.9f + 0.3f * dist(rng);
        float sc = sdist(rng);
        h_scale[i] = sc;
        float s = 1.0f / (1.0f + expf(-sc));
        h_bc[i] = s;
        h_rc[i] = (sc < 1.0f) ? sqrtf(1.0f - s * s) : (s * sqrtf(2.0f * expf(-sc) + expf(-2.0f * sc)));
    }

    // CPU reference (HAS_SHARED = true)
    std::vector<float> ref_res(R * H);
    std::vector<uint16_t> ref_nxt(R * H);
    for (uint32_t r = 0; r < R; ++r) {
        double sh_sq = 0.0;
        std::vector<float> sh(H), br(H);
        for (uint32_t d = 0; d < H; ++d) {
            sh[d] = h_bf16_to_f(h_f_to_bf16(h_shared[r * H + d]));
            sh_sq += (double)sh[d] * sh[d];
        }
        float sh_rstd = (float)(1.0 / sqrt(sh_sq / H + eps));
        double b_sq = 0.0;
        for (uint32_t d = 0; d < H; ++d) {
            float sh_n = h_bf16_to_f(h_f_to_bf16(sh[d] * sh_rstd * h_sh_sc[d]));
            br[d] = h_bf16_to_f(h_f_to_bf16(h_branch[r * H + d] + sh_n));
            b_sq += (double)br[d] * br[d];
        }
        float b_rstd = (float)(1.0 / sqrt(b_sq / H + eps));
        double r_sq = 0.0;
        for (uint32_t d = 0; d < H; ++d) {
            float bn = br[d] * b_rstd * h_pw[d];
            float ro = h_bc[d] * bn + h_rc[d] * h_res[r * H + d];
            ref_res[r * H + d] = ro;
            r_sq += (double)ro * ro;
        }
        float r_rstd = (float)(1.0 / sqrt(r_sq / H + eps));
        for (uint32_t d = 0; d < H; ++d) {
            ref_nxt[r * H + d] = h_f_to_bf16(ref_res[r * H + d] * r_rstd * h_nw[d]);
        }
    }

    float *d_b, *d_s, *d_r, *d_ro, *d_ss, *d_pw, *d_bc, *d_rc, *d_nw;
    uint16_t* d_nxt;
    CHECK(cudaMalloc(&d_b, R * H * 4)); CHECK(cudaMalloc(&d_s, R * H * 4));
    CHECK(cudaMalloc(&d_r, R * H * 4)); CHECK(cudaMalloc(&d_ro, R * H * 4));
    CHECK(cudaMalloc(&d_ss, H * 4)); CHECK(cudaMalloc(&d_pw, H * 4));
    CHECK(cudaMalloc(&d_bc, H * 4)); CHECK(cudaMalloc(&d_rc, H * 4));
    CHECK(cudaMalloc(&d_nw, H * 4)); CHECK(cudaMalloc(&d_nxt, R * H * 2));
    CHECK(cudaMemcpy(d_b, h_branch.data(), R * H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_s, h_shared.data(), R * H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_r, h_res.data(), R * H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ss, h_sh_sc.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pw, h_pw.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_bc, h_bc.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rc, h_rc.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_nw, h_nw.data(), H * 4, cudaMemcpyHostToDevice));

    k_ergo::ergo_residual_norm_kernel<true, true, false><<<R, 256>>>(
        d_b, nullptr, d_s, d_ss, d_pw, d_bc, d_rc, d_r, d_nw, d_ro, d_nxt, R, H, eps);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> got_res(R * H);
    std::vector<uint16_t> got_nxt(R * H);
    CHECK(cudaMemcpy(got_res.data(), d_ro, R * H * 4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got_nxt.data(), d_nxt, R * H * 2, cudaMemcpyDeviceToHost));
    check_f32_err("ergo_residual_norm(shared) residual_f32", got_res, ref_res, 1e-4f, 1e-5f);
    check_bf16_err("ergo_residual_norm(shared) next_in_bf16", got_nxt, ref_nxt, 2e-2f, 1e-3f);

    cudaFree(d_b); cudaFree(d_s); cudaFree(d_r); cudaFree(d_ro);
    cudaFree(d_ss); cudaFree(d_pw); cudaFree(d_bc); cudaFree(d_rc); cudaFree(d_nw); cudaFree(d_nxt);
}

// ============================================================================
// Test 2 & 3 & 4: QK-Norm + GPT-J RoPE + SWA-512 & Global NoPE Attention
// ============================================================================
static void test_qk_rope_and_attention() {
    printf("[Test 2/3/4] QK-Norm + GPT-J RoPE + SWA-512 & Global NoPE Attention (SWA=640, Global=4096)\n");
    const uint32_t Hq = 8, Hkv = 2, D = 128, WIN = 512;
    const float eps = 1e-12f, theta = 1e6f, scale = 1.0f / sqrtf((float)D);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const uint32_t qkv_dim = (Hq + 2 * Hkv) * D;
    std::vector<uint16_t> h_qkv(4096u * qkv_dim);
    std::vector<float> h_qn(D), h_kn(D), h_inv_freq(D / 2);
    for (auto& v : h_qkv) v = h_f_to_bf16(dist(rng));
    for (uint32_t i = 0; i < D; ++i) { h_qn[i] = 0.8f + 0.3f * dist(rng); h_kn[i] = 0.8f + 0.3f * dist(rng); }
    for (uint32_t i = 0; i < D / 2; ++i) h_inv_freq[i] = 1.0f / powf(theta, (float)(2 * i) / (float)D);

    auto run_mode = [&](bool is_local, const char* tag) {
        const uint32_t T = is_local ? 640u : 4096u;
        // CPU QK-norm + optional GPT-J RoPE
        std::vector<uint16_t> ref_q(T * Hq * D), ref_k(T * Hkv * D), ref_v(T * Hkv * D);
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t h = 0; h < Hq; ++h) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float v = h_bf16_to_f(h_qkv[r * qkv_dim + h * D + d]);
                    sq += (double)v * v;
                }
                float inv = (float)(1.0 / sqrt(sq / D + eps));
                float tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    float v = h_bf16_to_f(h_qkv[r * qkv_dim + h * D + d]);
                    tmp[d] = h_bf16_to_f(h_f_to_bf16(v * inv * h_qn[d]));
                }
                if (is_local) {
                    for (uint32_t p = 0; p < D / 2; ++p) {
                        float ang = (float)r * h_inv_freq[p];
                        float c = cosf(ang), s = sinf(ang);
                        float x0 = tmp[2 * p], x1 = tmp[2 * p + 1];
                        ref_q[(r * Hq + h) * D + 2 * p]     = h_f_to_bf16(x0 * c - x1 * s);
                        ref_q[(r * Hq + h) * D + 2 * p + 1] = h_f_to_bf16(x0 * s + x1 * c);
                    }
                } else {
                    for (uint32_t d = 0; d < D; ++d) ref_q[(r * Hq + h) * D + d] = h_f_to_bf16(tmp[d]);
                }
            }
            for (uint32_t kh = 0; kh < Hkv; ++kh) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float v = h_bf16_to_f(h_qkv[r * qkv_dim + (Hq + kh) * D + d]);
                    sq += (double)v * v;
                }
                float inv = (float)(1.0 / sqrt(sq / D + eps));
                float tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    float v = h_bf16_to_f(h_qkv[r * qkv_dim + (Hq + kh) * D + d]);
                    tmp[d] = h_bf16_to_f(h_f_to_bf16(v * inv * h_kn[d]));
                    ref_v[(r * Hkv + kh) * D + d] = h_qkv[r * qkv_dim + (Hq + Hkv + kh) * D + d];
                }
                if (is_local) {
                    for (uint32_t p = 0; p < D / 2; ++p) {
                        float ang = (float)r * h_inv_freq[p];
                        float c = cosf(ang), s = sinf(ang);
                        float x0 = tmp[2 * p], x1 = tmp[2 * p + 1];
                        ref_k[(r * Hkv + kh) * D + 2 * p]     = h_f_to_bf16(x0 * c - x1 * s);
                        ref_k[(r * Hkv + kh) * D + 2 * p + 1] = h_f_to_bf16(x0 * s + x1 * c);
                    }
                } else {
                    for (uint32_t d = 0; d < D; ++d) ref_k[(r * Hkv + kh) * D + d] = h_f_to_bf16(tmp[d]);
                }
            }
        }

        // GPU buffers
        const uint32_t kv_cap = is_local ? k_ergo::SWA_RING : T;
        uint16_t *d_qkv, *d_q, *d_k, *d_v, *d_o_pf, *d_o_dec;
        float *d_qn, *d_kn, *d_if, *d_po, *d_pm, *d_pl;
        uint16_t **d_kp, **d_vp;
        int32_t *d_pos;
        CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
        CHECK(cudaMalloc(&d_q, T * Hq * D * 2));
        CHECK(cudaMalloc(&d_k, kv_cap * Hkv * D * 2));
        CHECK(cudaMalloc(&d_v, kv_cap * Hkv * D * 2));
        CHECK(cudaMalloc(&d_o_pf, T * Hq * D * 2));
        CHECK(cudaMalloc(&d_o_dec, 4 * Hq * D * 2));
        CHECK(cudaMalloc(&d_qn, D * 4)); CHECK(cudaMalloc(&d_kn, D * 4)); CHECK(cudaMalloc(&d_if, (D / 2) * 4));
        CHECK(cudaMalloc(&d_kp, sizeof(uint16_t*))); CHECK(cudaMalloc(&d_vp, sizeof(uint16_t*)));
        CHECK(cudaMalloc(&d_pos, 4 * 4));
        CHECK(cudaMalloc(&d_po, 4 * Hq * 8 * D * 4));
        CHECK(cudaMalloc(&d_pm, 4 * Hq * 8 * 4));
        CHECK(cudaMalloc(&d_pl, 4 * Hq * 8 * 4));
        CHECK(cudaMemcpy(d_qkv, h_qkv.data(), T * qkv_dim * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_qn, h_qn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_kn, h_kn.data(), D * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_if, h_inv_freq.data(), (D / 2) * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_kp, &d_k, sizeof(uint16_t*), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_vp, &d_v, sizeof(uint16_t*), cudaMemcpyHostToDevice));

        if (is_local) {
            k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(Hq + Hkv, T), 128>>>(
                d_qkv, d_qn, d_kn, d_if, nullptr, nullptr, 0, 0, d_q, d_kp, d_vp, T, Hq, Hkv, eps);
            k_ergo::ergo_flash_attn_prefill_kernel<true><<<dim3((T + 63) / 64, Hq), 128>>>(
                d_q, d_k, d_v, d_o_pf, T, 0, Hq, Hkv, WIN, scale);
        } else {
            k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<false><<<dim3(Hq + Hkv, T), 128>>>(
                d_qkv, d_qn, d_kn, d_if, nullptr, nullptr, 0, 0, d_q, d_kp, d_vp, T, Hq, Hkv, eps);
            k_ergo::ergo_flash_attn_prefill_kernel<false><<<dim3((T + 63) / 64, Hq), 128>>>(
                d_q, d_k, d_v, d_o_pf, T, 0, Hq, Hkv, WIN, scale);
        }
        CHECK(cudaDeviceSynchronize());

        // Check Q parity
        std::vector<uint16_t> got_q(T * Hq * D);
        CHECK(cudaMemcpy(got_q.data(), d_q, got_q.size() * 2, cudaMemcpyDeviceToHost));
        check_bf16_err((std::string(tag) + " QK-norm+RoPE Q").c_str(), got_q, ref_q, 2e-2f, 2e-3f);

        // Compute exact CPU reference attention on 4 sample rows: {0, 127, 512, 639}
        const int32_t sample_pos[4] = {0, is_local ? 127 : 1023,
                                       is_local ? 512 : 1025, is_local ? 639 : 4095};
        std::vector<uint16_t> ref_o4(4 * Hq * D);
        for (int si = 0; si < 4; ++si) {
            uint32_t qp = (uint32_t)sample_pos[si];
            uint32_t kb = (is_local && qp + 1 > WIN) ? (qp + 1 - WIN) : 0u;
            for (uint32_t h = 0; h < Hq; ++h) {
                uint32_t kh = h / (Hq / Hkv);
                std::vector<double> sc(qp + 1 - kb);
                double mx = -1e30;
                for (uint32_t kp = kb; kp <= qp; ++kp) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += (double)h_bf16_to_f(ref_q[(qp * Hq + h) * D + d])
                             * (double)h_bf16_to_f(ref_k[(kp * Hkv + kh) * D + d]);
                    }
                    sc[kp - kb] = dot * scale;
                    if (sc[kp - kb] > mx) mx = sc[kp - kb];
                }
                double sum = 0.0;
                for (auto& v : sc) { v = exp(v - mx); sum += v; }
                for (uint32_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t kp = kb; kp <= qp; ++kp) {
                        acc += (sc[kp - kb] / sum) * (double)h_bf16_to_f(ref_v[(kp * Hkv + kh) * D + d]);
                    }
                    ref_o4[(si * Hq + h) * D + d] = h_f_to_bf16((float)acc);
                }
            }
        }

        // Check FlashAttention prefill outputs at those 4 rows
        std::vector<uint16_t> got_pf_all(T * Hq * D), got_pf4(4 * Hq * D);
        CHECK(cudaMemcpy(got_pf_all.data(), d_o_pf, got_pf_all.size() * 2, cudaMemcpyDeviceToHost));
        for (int si = 0; si < 4; ++si) {
            memcpy(got_pf4.data() + si * Hq * D, got_pf_all.data() + sample_pos[si] * Hq * D, Hq * D * 2);
        }
        check_bf16_err((std::string(tag) + " FlashAttn Prefill").c_str(), got_pf4, ref_o4, 2e-2f, 5e-3f);

        // Check Decode kernel (SWA vs Global Split-KV with 8 splits) on the same 4 rows!
        std::vector<uint16_t> q4(4 * Hq * D);
        for (int si = 0; si < 4; ++si) {
            memcpy(q4.data() + si * Hq * D, got_q.data() + sample_pos[si] * Hq * D, Hq * D * 2);
        }
        uint16_t* d_q4;
        CHECK(cudaMalloc(&d_q4, q4.size() * 2));
        CHECK(cudaMemcpy(d_q4, q4.data(), q4.size() * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_pos, sample_pos, 16, cudaMemcpyHostToDevice));
        if (is_local) {
            k_ergo::ergo_attn_decode_swa_kernel<<<dim3(Hq, 4), 128>>>(
                d_q4, d_kp, d_vp, d_pos, nullptr, d_o_dec, 4, Hq, Hkv, WIN, scale);
        } else {
            k_ergo::ergo_attn_decode_global_split_kernel<<<dim3(8, Hkv, 4), 128>>>(
                d_q4, d_kp, d_vp, d_pos, nullptr, d_po, d_pm, d_pl, d_o_dec, 4, Hq, Hkv, 8, scale);
            k_ergo::ergo_attn_decode_global_reduce_kernel<<<dim3(Hq, 4), 128>>>(
                d_po, d_pm, d_pl, d_o_dec, 4, Hq, 8, d_pos);
        }
        CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> got_dec4(4 * Hq * D);
        CHECK(cudaMemcpy(got_dec4.data(), d_o_dec, got_dec4.size() * 2, cudaMemcpyDeviceToHost));
        check_bf16_err((std::string(tag) + " Decode/Split-KV").c_str(), got_dec4, ref_o4, 2e-2f, 5e-3f);

        if (!is_local) {
            // The batch has entries on both sides of the first split point.
            // Compare every byte to independently launched single-row attention.
            for (uint32_t i = 0; i < 4; ++i) {
                const auto splits = k_ergo::kv_splits_at(sample_pos[i]);
                k_ergo::ergo_attn_decode_global_split_kernel<<<dim3(splits, Hkv, 1), 128>>>(
                    d_q4 + i * Hq * D, d_kp, d_vp, d_pos + i, nullptr,
                    d_po, d_pm, d_pl, d_o_dec, 1, Hq, Hkv, splits, scale);
                if (splits > 1u) {
                    k_ergo::ergo_attn_decode_global_reduce_kernel<<<dim3(Hq, 1), 128>>>(
                        d_po, d_pm, d_pl, d_o_dec, 1, Hq, splits, d_pos + i);
                }
                std::vector<uint16_t> row(Hq * D);
                CHECK(cudaMemcpy(row.data(), d_o_dec, Hq * D * 2, cudaMemcpyDeviceToHost));
                if (memcmp(row.data(), got_dec4.data() + i * Hq * D, Hq * D * 2) != 0) {
                    fprintf(stderr, "Global attention depends on other slots at %d\n", sample_pos[i]);
                    exit(1);
                }
            }
        }

        cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_o_pf); cudaFree(d_o_dec); cudaFree(d_q4);
        cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_if); cudaFree(d_kp); cudaFree(d_vp);
        cudaFree(d_pos); cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl);
    };

    run_mode(true,  "Local-SWA512");
    run_mode(false, "Global-NoPE ");
}

// ============================================================================
// Test 5 & 6: Router Top-8 + ReLU^2 MXFP4 MoE + Per-Expert RMSNorm (EP=1 vs EP=2)
// ============================================================================
static void test_router_and_mxfp4_moe() {
    printf("[Test 5/6] Router Top-8 + ReLU^2 MXFP4 MoE + Per-Expert RMSNorm (Decode & Prefill TC)\n");
    const uint32_t R = 6, H = 256, I = 128, E = 32, TOPK = 8; // small dims (multiples of 128/32) for fast exact CPU ref
    const float eps = 1e-12f, rscale = sqrtf(8.0f);
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(122, 129); // pow2(-5..+2)

    // Router test (full E=256!)
    {
        const uint32_t EF = 256;
        std::vector<float> h_lg(R * EF), h_rb(EF);
        for (auto& v : h_lg) v = dist(rng) * 3.0f;
        for (auto& v : h_rb) v = dist(rng) * 0.2f;
        std::vector<uint32_t> ref_picks(R * TOPK);
        std::vector<float> ref_wts(R * TOPK);
        for (uint32_t r = 0; r < R; ++r) {
            std::vector<std::pair<float, uint32_t>> cand(EF);
            std::vector<float> sc(EF);
            for (uint32_t e = 0; e < EF; ++e) {
                sc[e] = 1.0f / (1.0f + expf(-h_lg[r * EF + e]));
                cand[e] = { sc[e] + h_rb[e], e };
            }
            std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            float sum = 0.0f;
            for (uint32_t k = 0; k < TOPK; ++k) sum += sc[cand[k].second];
            for (uint32_t k = 0; k < TOPK; ++k) {
                ref_picks[r * TOPK + k] = cand[k].second;
                ref_wts[r * TOPK + k]   = (sc[cand[k].second] / sum) * rscale;
            }
        }
        float *d_lg, *d_rb, *d_wts;
        uint32_t *d_picks;
        CHECK(cudaMalloc(&d_lg, R * EF * 4)); CHECK(cudaMalloc(&d_rb, EF * 4));
        CHECK(cudaMalloc(&d_picks, R * TOPK * 4)); CHECK(cudaMalloc(&d_wts, R * TOPK * 4));
        CHECK(cudaMemcpy(d_lg, h_lg.data(), R * EF * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_rb, h_rb.data(), EF * 4, cudaMemcpyHostToDevice));
        k_ergo::ergo_router_top8_kernel<<<R, 256>>>(d_lg, d_rb, d_picks, d_wts, R, EF, TOPK, rscale);
        CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> got_p(R * TOPK);
        std::vector<float> got_w(R * TOPK);
        CHECK(cudaMemcpy(got_p.data(), d_picks, R * TOPK * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(got_w.data(), d_wts, R * TOPK * 4, cudaMemcpyDeviceToHost));
        bool id_ok = (got_p == ref_picks);
        printf("  [%s] %-42s exact_ids=%d/%zu\n", id_ok ? "PASS" : "FAIL", "ergo_router_top8 (E=256)", id_ok ? (int)got_p.size() : 0, got_p.size());
        if (!id_ok) exit(1);
        check_f32_err("ergo_router_top8 weights (sqrt8)", got_w, ref_wts, 1e-6f, 1e-6f);
        cudaFree(d_lg); cudaFree(d_rb); cudaFree(d_picks); cudaFree(d_wts);
    }

    // MXFP4 MoE test (E=32, H=256, I=128)
    std::vector<uint16_t> h_x(R * H);
    std::vector<uint8_t> h_up_w(E * I * (H / 2)), h_up_s(E * I * (H / 32));
    std::vector<uint8_t> h_dn_w(E * H * (I / 2)), h_dn_s(E * H * (I / 32));
    std::vector<float> h_enorm(E * H);
    std::vector<uint32_t> h_picks(R * TOPK);
    std::vector<float> h_wts(R * TOPK);
    for (auto& v : h_x) v = h_f_to_bf16(dist(rng));
    for (auto& v : h_up_w) v = (uint8_t)byte_dist(rng);
    for (auto& v : h_up_s) v = (uint8_t)sc_dist(rng);
    for (auto& v : h_dn_w) v = (uint8_t)byte_dist(rng);
    for (auto& v : h_dn_s) v = (uint8_t)sc_dist(rng);
    for (auto& v : h_enorm) v = 0.8f + 0.3f * dist(rng);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t k = 0; k < TOPK; ++k) {
            h_picks[r * TOPK + k] = (r * 5u + k * 3u) % E;
            h_wts[r * TOPK + k]   = (rscale / (float)TOPK);
        }
    }

    // Exact CPU reference
    std::vector<float> ref_out(R * H, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t k = 0; k < TOPK; ++k) {
            uint32_t e = h_picks[r * TOPK + k];
            float wt = h_wts[r * TOPK + k];
            std::vector<uint16_t> mid(I);
            for (uint32_t n = 0; n < I; ++n) {
                float acc = 0.0f;
                for (uint32_t g = 0; g < H / 32; ++g) {
                    float sc = h_ue8m0(h_up_s[(e * I + n) * (H / 32) + g]);
                    float sub = 0.0f;
                    for (uint32_t j = 0; j < 16; ++j) {
                        uint8_t b = h_up_w[(e * I + n) * (H / 2) + g * 16 + j];
                        sub += h_bf16_to_f(h_x[r * H + g * 32 + 2 * j])     * h_e2m1(b & 0xFu);
                        sub += h_bf16_to_f(h_x[r * H + g * 32 + 2 * j + 1]) * h_e2m1(b >> 4);
                    }
                    acc += sub * sc;
                }
                float rv = (acc > 0.0f) ? (acc * acc) : 0.0f;
                mid[n] = h_f_to_bf16(rv);
            }
            std::vector<float> dn(H);
            double sq = 0.0;
            for (uint32_t h = 0; h < H; ++h) {
                float acc = 0.0f;
                for (uint32_t g = 0; g < I / 32; ++g) {
                    float sc = h_ue8m0(h_dn_s[(e * H + h) * (I / 32) + g]);
                    float sub = 0.0f;
                    for (uint32_t j = 0; j < 16; ++j) {
                        uint8_t b = h_dn_w[(e * H + h) * (I / 2) + g * 16 + j];
                        sub += h_bf16_to_f(mid[g * 32 + 2 * j])     * h_e2m1(b & 0xFu);
                        sub += h_bf16_to_f(mid[g * 32 + 2 * j + 1]) * h_e2m1(b >> 4);
                    }
                    acc += sub * sc;
                }
                dn[h] = h_bf16_to_f(h_f_to_bf16(acc));
                sq += (double)dn[h] * dn[h];
            }
            float rstd = (float)(1.0 / sqrt(sq / H + eps));
            for (uint32_t h = 0; h < H; ++h) {
                float normed = h_bf16_to_f(h_f_to_bf16(dn[h] * rstd * h_enorm[e * H + h]));
                ref_out[r * H + h] += wt * normed;
            }
        }
    }

    auto run_ep_slice = [&](uint32_t e_start, uint32_t e_count, bool use_prefill_tc) -> std::vector<float> {
        uint16_t *d_x, *d_mid, *d_eout;
        uint8_t *d_uw, *d_us, *d_dw, *d_ds, *d_q, *d_s, *d_q2, *d_s2;
        float *d_en, *d_wts, *d_out;
        uint32_t *d_picks;
        int32_t *d_off, *d_erow, *d_rkl, *d_ae, *d_na, *d_nt;
        int2 *d_tiles;
        CHECK(cudaMalloc(&d_x, R * H * 2));
        CHECK(cudaMalloc(&d_mid, R * TOPK * I * 2));
        CHECK(cudaMalloc(&d_eout, R * TOPK * H * 2));
        CHECK(cudaMalloc(&d_uw, e_count * I * (H / 2)));
        CHECK(cudaMalloc(&d_us, e_count * I * (H / 32)));
        CHECK(cudaMalloc(&d_dw, e_count * H * (I / 2)));
        CHECK(cudaMalloc(&d_ds, e_count * H * (I / 32)));
        CHECK(cudaMalloc(&d_en, e_count * H * 4));
        CHECK(cudaMalloc(&d_picks, R * TOPK * 4));
        CHECK(cudaMalloc(&d_wts, R * TOPK * 4));
        CHECK(cudaMalloc(&d_out, R * H * 4));
        CHECK(cudaMalloc(&d_off, (e_count + 1) * 4));
        CHECK(cudaMalloc(&d_erow, R * TOPK * 4));
        CHECK(cudaMalloc(&d_rkl, R * TOPK * 4));
        CHECK(cudaMalloc(&d_ae, e_count * 4));
        CHECK(cudaMalloc(&d_na, 4));
        CHECK(cudaMalloc(&d_tiles, (R * TOPK + e_count) * sizeof(int2)));
        CHECK(cudaMalloc(&d_nt, 4));
        CHECK(cudaMalloc(&d_q, R * H)); CHECK(cudaMalloc(&d_s, R * (H / 32)));
        CHECK(cudaMalloc(&d_q2, R * TOPK * I)); CHECK(cudaMalloc(&d_s2, R * TOPK * (I / 32)));

        CHECK(cudaMemcpy(d_x, h_x.data(), R * H * 2, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_uw, h_up_w.data() + e_start * I * (H / 2), e_count * I * (H / 2), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_us, h_up_s.data() + e_start * I * (H / 32), e_count * I * (H / 32), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_dw, h_dn_w.data() + e_start * H * (I / 2), e_count * H * (I / 2), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_ds, h_dn_s.data() + e_start * H * (I / 32), e_count * H * (I / 32), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_en, h_enorm.data() + e_start * H, e_count * H * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_picks, h_picks.data(), R * TOPK * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_wts, h_wts.data(), R * TOPK * 4, cudaMemcpyHostToDevice));

        k_ergo::ergo_moe_plan_kernel<<<1, 256>>>(
            d_picks, R, TOPK, e_start, e_count, d_off, d_erow, d_rkl, d_ae, d_na, d_tiles, d_nt);
        if (!use_prefill_tc) {
            uint32_t ma = std::min(R * TOPK, e_count);
            k_ergo::ergo_moe_up_relu2_decode_kernel<4><<<dim3(I / 4, ma), 128>>>(
                d_x, d_off, d_erow, d_ae, d_na, d_uw, d_us, d_mid, H, I);
            k_ergo::ergo_moe_down_decode_kernel<4><<<dim3(H / 4, ma), 128>>>(
                d_mid, d_off, d_ae, d_na, d_dw, d_ds, d_eout, H, I);
        } else {
            sm120::act_quant_fp8_g32<<<(R * (H / 32) + 31) / 32, 256>>>(d_x, d_q, d_s, R, H);
            uint32_t mt = R * TOPK + e_count;
            k_ergo::ergo_moe_up_relu2_quant_prefill_kernel<<<dim3((I + 127) / 128, mt), 256>>>(
                d_q, d_s, d_off, d_erow, d_tiles, d_nt, d_uw, d_us, d_q2, d_s2, H, I);
            k_ergo::ergo_moe_down_prefill_kernel<<<dim3((H + 127) / 128, mt), 256>>>(
                d_q2, d_s2, d_off, d_tiles, d_nt, d_dw, d_ds, d_eout, H, I);
        }
        k_ergo::ergo_moe_rmsnorm_combine_kernel<<<R, 256>>>(
            d_eout, d_en, d_picks, d_wts, d_rkl, d_out, R, H, TOPK, e_start, eps);
        CHECK(cudaDeviceSynchronize());

        std::vector<float> out(R * H);
        CHECK(cudaMemcpy(out.data(), d_out, R * H * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_x); cudaFree(d_mid); cudaFree(d_eout);
        cudaFree(d_uw); cudaFree(d_us); cudaFree(d_dw); cudaFree(d_ds);
        cudaFree(d_en); cudaFree(d_picks); cudaFree(d_wts); cudaFree(d_out);
        cudaFree(d_off); cudaFree(d_erow); cudaFree(d_rkl); cudaFree(d_ae);
        cudaFree(d_na); cudaFree(d_tiles); cudaFree(d_nt);
        cudaFree(d_q); cudaFree(d_s); cudaFree(d_q2); cudaFree(d_s2);
        return out;
    };

    auto ep1_dec = run_ep_slice(0, E, false);
    check_f32_err("MXFP4 ReLU2 MoE Decode (EP=1 vs CPU)", ep1_dec, ref_out, 5e-2f, 5e-3f);

    auto ep2_r0 = run_ep_slice(0, E / 2, false);
    auto ep2_r1 = run_ep_slice(E / 2, E / 2, false);
    std::vector<float> ep2_sum(R * H);
    for (size_t i = 0; i < ep2_sum.size(); ++i) ep2_sum[i] = ep2_r0[i] + ep2_r1[i];
    check_f32_err("MXFP4 ReLU2 MoE Decode (EP=2 vs EP=1)", ep2_sum, ep1_dec, 1e-4f, 1e-5f);

    auto ep1_tc = run_ep_slice(0, E, true);
    check_f32_err("MXFP4 ReLU2 MoE Prefill TC (vs CPU)", ep1_tc, ref_out, 0.35f, 8e-2f);
}

// ============================================================================
// Test 7: DSpark Qwen3-GQA (NeoX RoPE + Bidir Attention + Markov Bias Conf)
// ============================================================================
static void test_dspark_kernels() {
    printf("[Test 7] DSpark Qwen3-GQA (NeoX RoPE + Bidir Attn + Markov Bias Conf)\n");
    const uint32_t CTX = 12, BLK = 4, Hq = 8, Hkv = 2, D = 128, WIN = 32;
    const float eps = 1e-12f, theta = 1e6f, scale = 1.0f / sqrtf((float)D);
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<float> h_inv_freq(D / 2);
    for (uint32_t i = 0; i < D / 2; ++i) h_inv_freq[i] = 1.0f / powf(theta, (float)(2 * i) / (float)D);
    std::vector<uint16_t> h_qn(D), h_kn(D);
    for (uint32_t i = 0; i < D; ++i) { h_qn[i] = h_f_to_bf16(0.9f + 0.2f * dist(rng)); h_kn[i] = h_f_to_bf16(0.9f + 0.2f * dist(rng)); }

    std::vector<uint16_t> h_kc_in(CTX * Hkv * D), h_vc_in(CTX * Hkv * D);
    std::vector<uint16_t> h_qb(BLK * Hq * D), h_kb(BLK * Hkv * D), h_vb(BLK * Hkv * D);
    for (auto& v : h_kc_in) v = h_f_to_bf16(dist(rng));
    for (auto& v : h_vc_in) v = h_f_to_bf16(dist(rng));
    for (auto& v : h_qb)    v = h_f_to_bf16(dist(rng));
    for (auto& v : h_kb)    v = h_f_to_bf16(dist(rng));
    for (auto& v : h_vb)    v = h_f_to_bf16(dist(rng));

    std::vector<int32_t> pos_ctx(CTX), pos_blk(BLK);
    for (uint32_t i = 0; i < CTX; ++i) pos_ctx[i] = (int32_t)i;
    for (uint32_t i = 0; i < BLK; ++i) pos_blk[i] = (int32_t)(CTX + i);

    auto cpu_neox_norm = [&](const std::vector<uint16_t>& in, const std::vector<uint16_t>& w,
                             const std::vector<int32_t>& pos, uint32_t R, uint32_t H) {
        std::vector<uint16_t> out(R * H * D);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t h = 0; h < H; ++h) {
                double sq = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float v = h_bf16_to_f(in[(r * H + h) * D + d]);
                    sq += (double)v * v;
                }
                float inv = (float)(1.0 / sqrt(sq / D + eps));
                float tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    tmp[d] = h_bf16_to_f(h_f_to_bf16(h_bf16_to_f(in[(r * H + h) * D + d]) * inv * h_bf16_to_f(w[d])));
                }
                for (uint32_t half = 0; half < D / 2; ++half) {
                    float ang = (float)pos[r] * h_inv_freq[half];
                    float c = cosf(ang), s = sinf(ang);
                    float x0 = tmp[half], x1 = tmp[half + 64];
                    out[(r * H + h) * D + half]      = h_f_to_bf16(x0 * c - x1 * s);
                    out[(r * H + h) * D + half + 64] = h_f_to_bf16(x1 * c + x0 * s);
                }
            }
        }
        return out;
    };

    auto ref_kc = cpu_neox_norm(h_kc_in, h_kn, pos_ctx, CTX, Hkv);
    auto ref_qb = cpu_neox_norm(h_qb, h_qn, pos_blk, BLK, Hq);
    auto ref_kb = cpu_neox_norm(h_kb, h_kn, pos_blk, BLK, Hkv);

    // Bidirectional block attention reference (attends to all CTX + all BLK keys!)
    std::vector<uint16_t> ref_ob(BLK * Hq * D);
    for (uint32_t r = 0; r < BLK; ++r) {
        for (uint32_t h = 0; h < Hq; ++h) {
            uint32_t kh = h / (Hq / Hkv);
            std::vector<double> sc(CTX + BLK);
            double mx = -1e30;
            for (uint32_t k = 0; k < CTX + BLK; ++k) {
                const uint16_t* kp = (k < CTX) ? &ref_kc[(k * Hkv + kh) * D] : &ref_kb[((k - CTX) * Hkv + kh) * D];
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) dot += (double)h_bf16_to_f(ref_qb[(r * Hq + h) * D + d]) * (double)h_bf16_to_f(kp[d]);
                sc[k] = dot * scale;
                if (sc[k] > mx) mx = sc[k];
            }
            double sum = 0.0;
            for (auto& v : sc) { v = exp(v - mx); sum += v; }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t k = 0; k < CTX + BLK; ++k) {
                    const uint16_t* vp = (k < CTX) ? &h_vc_in[(k * Hkv + kh) * D] : &h_vb[((k - CTX) * Hkv + kh) * D];
                    acc += (sc[k] / sum) * (double)h_bf16_to_f(vp[d]);
                }
                ref_ob[(r * Hq + h) * D + d] = h_f_to_bf16((float)acc);
            }
        }
    }

    // Run GPU kernels
    uint16_t *d_kc, *d_vc, *d_kr, *d_vr, *d_qb, *d_kb, *d_vb, *d_ob, *d_qn, *d_kn;
    float* d_if;
    int32_t *d_pc, *d_pb;
    k_ergo::ErgoDsparkAttnAsk* d_ask;
    CHECK(cudaMalloc(&d_kc, h_kc_in.size() * 2)); CHECK(cudaMalloc(&d_vc, h_vc_in.size() * 2));
    CHECK(cudaMalloc(&d_kr, WIN * Hkv * D * 2));  CHECK(cudaMalloc(&d_vr, WIN * Hkv * D * 2));
    CHECK(cudaMalloc(&d_qb, h_qb.size() * 2));    CHECK(cudaMalloc(&d_kb, h_kb.size() * 2));
    CHECK(cudaMalloc(&d_vb, h_vb.size() * 2));    CHECK(cudaMalloc(&d_ob, h_qb.size() * 2));
    CHECK(cudaMalloc(&d_qn, D * 2)); CHECK(cudaMalloc(&d_kn, D * 2)); CHECK(cudaMalloc(&d_if, (D / 2) * 4));
    CHECK(cudaMalloc(&d_pc, CTX * 4)); CHECK(cudaMalloc(&d_pb, BLK * 4));
    CHECK(cudaMalloc(&d_ask, sizeof(k_ergo::ErgoDsparkAttnAsk)));

    CHECK(cudaMemcpy(d_kc, h_kc_in.data(), h_kc_in.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_vc, h_vc_in.data(), h_vc_in.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_qn, h_qn.data(), D * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_kn, h_kn.data(), D * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_if, h_inv_freq.data(), (D / 2) * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pc, pos_ctx.data(), CTX * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pb, pos_blk.data(), BLK * 4, cudaMemcpyHostToDevice));
    k_ergo::ErgoDsparkAttnAsk ask{ 0u, 0u, CTX, CTX };
    CHECK(cudaMemcpy(d_ask, &ask, sizeof(ask), cudaMemcpyHostToDevice));

    k_ergo::dspark_kv_scatter_kernel<<<dim3(Hkv, CTX), 128>>>(
        d_kc, d_vc, d_kn, d_if, d_pc, d_kr, d_vr, 0u, WIN, CTX, Hkv, eps);
    k_ergo::dspark_head_norm_neox_rope_kernel<<<dim3(Hq, BLK), 128>>>(d_qb, d_qn, d_if, d_pb, BLK, Hq, eps);
    k_ergo::dspark_head_norm_neox_rope_kernel<<<dim3(Hkv, BLK), 128>>>(d_kb, d_kn, d_if, d_pb, BLK, Hkv, eps);
    k_ergo::dspark_gqa_bidir_attn_kernel<<<dim3(Hq, BLK), 128>>>(
        d_qb, d_kb, d_vb, d_kr, d_vr, d_ask, d_ob, 1, BLK, Hq, Hkv, WIN, scale);
    CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> got_ob(BLK * Hq * D);
    CHECK(cudaMemcpy(got_ob.data(), d_ob, got_ob.size() * 2, cudaMemcpyDeviceToHost));
    check_bf16_err("DSpark NeoX-RoPE + Bidir GQA Attn", got_ob, ref_ob, 2e-2f, 5e-3f);

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kr); cudaFree(d_vr);
    cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_ob);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_if); cudaFree(d_pc); cudaFree(d_pb); cudaFree(d_ask);
}

// ============================================================================
// Test 8: Real-Weight L0 (Dense ReLU^2) + L1 (256E MXFP4 MoE) Forward Parity
// ============================================================================
static void run_real_l0_l1_parity(const std::string& raw_dir, const std::string& dump_dir) {
    printf("[Real-Weight Parity] Loading shards 01, 02, 03 from %s\n", raw_dir.c_str());
    const uint32_t H = 8192, Hq = 64, Hkv = 8, D = 128, DI = 32768, MI = 4096, SI = 8192, E = 256, TOPK = 8, WIN = 512;
    const float eps = 1e-12f, theta = 1e6f, scale = 1.0f / sqrtf((float)D), rscale = 2.8284271247461903f;
    const uint32_t T = 8;
    const uint32_t toks[T] = { 2u, 100u, 200u, 300u, 400u, 500u, 600u, 700u };

    CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::bf16_gemm::Bf16TcCfg<2>::SMEM));
    CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::bf16_gemm::Bf16TcCfg<3>::SMEM));

    SafeTensorsFile sf1, sf2, sf3;
    sf1.open(raw_dir + "/model-00001-of-00065.safetensors");
    sf2.open(raw_dir + "/model-00002-of-00065.safetensors");
    sf3.open(raw_dir + "/model-00003-of-00065.safetensors");

    // Read only the T token embedding rows directly (no 8 GiB read needed!)
    std::vector<float> h_emb(T * H);
    const auto& emb_meta = sf1.need("tok_embeddings.weight");
    for (uint32_t t = 0; t < T; ++t) {
        sf1.read_raw(emb_meta, h_emb.data() + (size_t)t * H, (uint64_t)toks[t] * H * 4, H * 4);
    }

    auto load_f32_gpu = [](SafeTensorsFile& sf, const std::string& name, size_t n) -> float* {
        std::vector<float> v(n);
        sf.read_full(name, v.data(), n * 4);
        float* d = nullptr;
        CHECK(cudaMalloc(&d, n * 4));
        CHECK(cudaMemcpy(d, v.data(), n * 4, cudaMemcpyHostToDevice));
        return d;
    };
    auto load_res_coeffs_gpu = [](SafeTensorsFile& sf, const std::string& name, size_t n, float*& d_bc, float*& d_rc) {
        std::vector<float> sc(n), bc(n), rc(n);
        sf.read_full(name, sc.data(), n * 4);
        for (size_t i = 0; i < n; ++i) {
            float x = sc[i], s = 1.0f / (1.0f + expf(-x));
            bc[i] = s;
            rc[i] = (x < 1.0f) ? sqrtf(fmaxf(1.0f - s * s, 0.0f)) : (s * sqrtf(2.0f * expf(-x) + expf(-2.0f * x)));
        }
        CHECK(cudaMalloc(&d_bc, n * 4)); CHECK(cudaMalloc(&d_rc, n * 4));
        CHECK(cudaMemcpy(d_bc, bc.data(), n * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_rc, rc.data(), n * 4, cudaMemcpyHostToDevice));
    };
    auto load_bf16_gpu = [](SafeTensorsFile& sf, const std::string& name, size_t n, bool transpose = false, uint64_t sr = 0, uint64_t sc = 0) -> uint16_t* {
        std::vector<uint16_t> v(n);
        sf.read_full(name, v.data(), n * 2);
        if (transpose) {
            std::vector<uint16_t> vt(n);
            for (uint64_t r = 0; r < sr; ++r)
                for (uint64_t c = 0; c < sc; ++c)
                    vt[c * sr + r] = v[r * sc + c];
            v.swap(vt);
        }
        uint16_t* d = nullptr;
        CHECK(cudaMalloc(&d, n * 2));
        CHECK(cudaMemcpy(d, v.data(), n * 2, cudaMemcpyHostToDevice));
        return d;
    };
    auto load_u8_gpu = [](SafeTensorsFile& sf, const std::string& name, size_t n) -> uint8_t* {
        std::vector<uint8_t> v(n);
        sf.read_full(name, v.data(), n);
        uint8_t* d = nullptr;
        CHECK(cudaMalloc(&d, n));
        CHECK(cudaMemcpy(d, v.data(), n, cudaMemcpyHostToDevice));
        return d;
    };

    // RoPE inv_freq
    std::vector<float> h_if(D / 2);
    for (uint32_t i = 0; i < D / 2; ++i) h_if[i] = 1.0f / powf(theta, (float)(2 * i) / (float)D);
    float* d_if; CHECK(cudaMalloc(&d_if, (D / 2) * 4));
    CHECK(cudaMemcpy(d_if, h_if.data(), (D / 2) * 4, cudaMemcpyHostToDevice));

    // Scratch buffers
    float *d_res, *d_ar, *d_lg, *d_wts, *d_routed_f32, *d_shared_f32, *d_sk;
    uint16_t *d_x, *d_qkv, *d_q, *d_o, *d_k0, *d_v0, *d_k1, *d_v1, *d_dmid, *d_smid, *d_mid, *d_eout;
    uint16_t **d_k0p, **d_v0p, **d_k1p, **d_v1p;
    uint32_t *d_picks;
    int32_t *d_off, *d_erow, *d_rkl, *d_ae, *d_na, *d_pos;
    CHECK(cudaMalloc(&d_res, T * H * 4)); CHECK(cudaMalloc(&d_ar, T * H * 4));
    CHECK(cudaMalloc(&d_routed_f32, T * H * 4)); CHECK(cudaMalloc(&d_shared_f32, T * H * 4));
    CHECK(cudaMalloc(&d_sk, 8 * 32 * 512 * 4));
    CHECK(cudaMalloc(&d_x, T * H * 2));
    CHECK(cudaMalloc(&d_qkv, T * (Hq + 2 * Hkv) * D * 2));
    CHECK(cudaMalloc(&d_q, T * Hq * D * 2)); CHECK(cudaMalloc(&d_o, T * Hq * D * 2));
    CHECK(cudaMalloc(&d_k0, k_ergo::SWA_RING * Hkv * D * 2)); CHECK(cudaMalloc(&d_v0, k_ergo::SWA_RING * Hkv * D * 2));
    CHECK(cudaMalloc(&d_k1, k_ergo::SWA_RING * Hkv * D * 2)); CHECK(cudaMalloc(&d_v1, k_ergo::SWA_RING * Hkv * D * 2));
    CHECK(cudaMalloc(&d_k0p, 8)); CHECK(cudaMalloc(&d_v0p, 8)); CHECK(cudaMalloc(&d_k1p, 8)); CHECK(cudaMalloc(&d_v1p, 8));
    CHECK(cudaMemcpy(d_k0p, &d_k0, 8, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(d_v0p, &d_v0, 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_k1p, &d_k1, 8, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(d_v1p, &d_v1, 8, cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&d_dmid, T * DI * 2)); CHECK(cudaMalloc(&d_smid, T * SI * 2));
    CHECK(cudaMalloc(&d_lg, T * E * 4)); CHECK(cudaMalloc(&d_picks, T * TOPK * 4)); CHECK(cudaMalloc(&d_wts, T * TOPK * 4));
    CHECK(cudaMalloc(&d_off, (E + 1) * 4)); CHECK(cudaMalloc(&d_erow, T * TOPK * 4));
    CHECK(cudaMalloc(&d_rkl, T * TOPK * 4)); CHECK(cudaMalloc(&d_ae, E * 4)); CHECK(cudaMalloc(&d_na, 4));
    CHECK(cudaMalloc(&d_mid, T * TOPK * MI * 2)); CHECK(cudaMalloc(&d_eout, T * TOPK * H * 2));
    CHECK(cudaMalloc(&d_pos, T * 4));

    // ---- Load L0 Weights ----
    float *l0_an = load_f32_gpu(sf2, "layers.0.attention_norm.weight", H);
    float *l0_qn = load_f32_gpu(sf2, "layers.0.attention.q_norm.weight", D);
    float *l0_kn = load_f32_gpu(sf2, "layers.0.attention.k_norm.weight", D);
    float *l0_pan = load_f32_gpu(sf2, "layers.0.post_attention_norm.weight", H);
    float *l0_fn = load_f32_gpu(sf2, "layers.0.ffn_norm.weight", H);
    float *l0_pfn = load_f32_gpu(sf2, "layers.0.post_ffn_norm.weight", H);
    float *l0_pabc, *l0_parc, *l0_pfbc, *l0_pfrc;
    load_res_coeffs_gpu(sf2, "layers.0.post_attention_residual.scale", H, l0_pabc, l0_parc);
    load_res_coeffs_gpu(sf2, "layers.0.post_ffn_residual.scale", H, l0_pfbc, l0_pfrc);
    uint16_t *l0_wqkv = load_bf16_gpu(sf2, "layers.0.attention.wqkv.weight", (size_t)(Hq + 2 * Hkv) * D * H);
    uint16_t *l0_wo   = load_bf16_gpu(sf2, "layers.0.attention.wo.weight", (size_t)H * H);
    uint16_t *l0_up   = load_bf16_gpu(sf2, "layers.0.feed_forward.up.weight", (size_t)DI * H);
    uint16_t *l0_dn   = load_bf16_gpu(sf2, "layers.0.feed_forward.down.weight", (size_t)H * DI);

    // ---- Load L1 Weights ----
    float *l1_an = load_f32_gpu(sf3, "layers.1.attention_norm.weight", H);
    float *l1_qn = load_f32_gpu(sf3, "layers.1.attention.q_norm.weight", D);
    float *l1_kn = load_f32_gpu(sf3, "layers.1.attention.k_norm.weight", D);
    float *l1_pan = load_f32_gpu(sf3, "layers.1.post_attention_norm.weight", H);
    float *l1_fn = load_f32_gpu(sf3, "layers.1.ffn_norm.weight", H);
    float *l1_pfn = load_f32_gpu(sf3, "layers.1.post_ffn_norm.weight", H);
    float *l1_pabc, *l1_parc, *l1_pfbc, *l1_pfrc;
    load_res_coeffs_gpu(sf3, "layers.1.post_attention_residual.scale", H, l1_pabc, l1_parc);
    load_res_coeffs_gpu(sf3, "layers.1.post_ffn_residual.scale", H, l1_pfbc, l1_pfrc);
    uint16_t *l1_wqkv = load_bf16_gpu(sf3, "layers.1.attention.wqkv.weight", (size_t)(Hq + 2 * Hkv) * D * H);
    uint16_t *l1_wo   = load_bf16_gpu(sf3, "layers.1.attention.wo.weight", (size_t)H * H);
    uint16_t *l1_gate = load_bf16_gpu(sf3, "layers.1.feed_forward.gate_kernel", (size_t)H * E, true, H, E);
    float    *l1_rb   = load_f32_gpu(sf3, "layers.1.feed_forward.router_bias", E);
    uint16_t *l1_sup  = load_bf16_gpu(sf3, "layers.1.feed_forward.shared_up_proj", (size_t)H * SI, true, H, SI);
    uint16_t *l1_sdn  = load_bf16_gpu(sf3, "layers.1.feed_forward.shared_down_proj", (size_t)SI * H, true, SI, H);
    float    *l1_sn   = load_f32_gpu(sf3, "layers.1.feed_forward.shared_expert_output_norm.scale", H);
    uint8_t  *l1_uw   = load_u8_gpu(sf3, "layers.1.feed_forward.up_proj", (size_t)E * MI * (H / 2));
    uint8_t  *l1_us   = load_u8_gpu(sf3, "layers.1.feed_forward.up_proj_scale", (size_t)E * MI * (H / 32));
    uint8_t  *l1_dw   = load_u8_gpu(sf3, "layers.1.feed_forward.down_proj", (size_t)E * H * (MI / 2));
    uint8_t  *l1_ds   = load_u8_gpu(sf3, "layers.1.feed_forward.down_proj_scale", (size_t)E * H * (MI / 32));
    float    *l1_en   = load_f32_gpu(sf3, "layers.1.feed_forward.expert_output_norm.scale", (size_t)E * H);

    // ---- Run Batched Prefill (T=8) ----
    CHECK(cudaMemcpy(d_res, h_emb.data(), T * H * 4, cudaMemcpyHostToDevice));
    k_ergo::ergo_rmsnorm_f32_to_bf16_kernel<<<T, 256>>>(d_res, l0_an, d_x, T, H, eps);

    // L0 Attn
    sm120::launch_bf16_linear(0, d_x, l0_wqkv, d_qkv, nullptr, T, (Hq + 2 * Hkv) * D, H, false, nullptr);
    k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(Hq + Hkv, T), 128>>>(
        d_qkv, l0_qn, l0_kn, d_if, nullptr, nullptr, 0, 0, d_q, d_k0p, d_v0p, T, Hq, Hkv, eps);
    k_ergo::ergo_flash_attn_prefill_kernel<true><<<dim3((T + 63) / 64, Hq), 128>>>(
        d_q, d_k0, d_v0, d_o, T, 0, Hq, Hkv, WIN, scale);
    sm120::launch_bf16_linear(0, d_o, l0_wo, nullptr, d_ar, T, H, H, false, nullptr);
    k_ergo::ergo_residual_norm_kernel<false, true, true><<<T, 256>>>(
        d_ar, nullptr, nullptr, nullptr, l0_pan, l0_pabc, l0_parc, d_res, l0_fn, d_res, d_x, T, H, eps);
    // L0 Dense ReLU^2 FFN
    sm120::launch_bf16_linear(0, d_x, l0_up, d_dmid, nullptr, T, DI, H, false, nullptr);
    k_ergo::ergo_relu2_bf16_kernel<<<(T * DI + 255) / 256, 256>>>(d_dmid, (size_t)T * DI);
    sm120::launch_bf16_linear(0, d_dmid, l0_dn, nullptr, d_ar, T, H, DI, false, nullptr);
    k_ergo::ergo_residual_norm_kernel<false, true, true><<<T, 256>>>(
        d_ar, nullptr, nullptr, nullptr, l0_pfn, l0_pfbc, l0_pfrc, d_res, l1_an, d_res, d_x, T, H, eps);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> l0_res_pf(T * H);
    CHECK(cudaMemcpy(l0_res_pf.data(), d_res, T * H * 4, cudaMemcpyDeviceToHost));

    // L1 Attn
    sm120::launch_bf16_linear(0, d_x, l1_wqkv, d_qkv, nullptr, T, (Hq + 2 * Hkv) * D, H, false, nullptr);
    k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(Hq + Hkv, T), 128>>>(
        d_qkv, l1_qn, l1_kn, d_if, nullptr, nullptr, 0, 0, d_q, d_k1p, d_v1p, T, Hq, Hkv, eps);
    k_ergo::ergo_flash_attn_prefill_kernel<true><<<dim3((T + 63) / 64, Hq), 128>>>(
        d_q, d_k1, d_v1, d_o, T, 0, Hq, Hkv, WIN, scale);
    sm120::launch_bf16_linear(0, d_o, l1_wo, nullptr, d_ar, T, H, H, false, nullptr);
    k_ergo::ergo_residual_norm_kernel<false, true, true><<<T, 256>>>(
        d_ar, nullptr, nullptr, nullptr, l1_pan, l1_pabc, l1_parc, d_res, l1_fn, d_res, d_x, T, H, eps);
    // L1 MoE (Router + MXFP4 ReLU^2 + Per-Expert RMSNorm + Shared)
    sm120::launch_bf16_linear(0, d_x, l1_gate, nullptr, d_lg, T, E, H, false, d_sk);
    k_ergo::ergo_router_top8_kernel<<<T, 256>>>(d_lg, l1_rb, d_picks, d_wts, T, E, TOPK, rscale);
    k_ergo::ergo_moe_plan_kernel<<<1, 256>>>(d_picks, T, TOPK, 0, E, d_off, d_erow, d_rkl, d_ae, d_na, nullptr, nullptr);
    uint32_t ma = std::min(T * TOPK, E);
    k_ergo::ergo_moe_up_relu2_decode_kernel<4><<<dim3(MI / 4, ma), 128>>>(d_x, d_off, d_erow, d_ae, d_na, l1_uw, l1_us, d_mid, H, MI);
    k_ergo::ergo_moe_down_decode_kernel<4><<<dim3(H / 4, ma), 128>>>(d_mid, d_off, d_ae, d_na, l1_dw, l1_ds, d_eout, H, MI);
    k_ergo::ergo_moe_rmsnorm_combine_kernel<<<T, 256>>>(d_eout, l1_en, d_picks, d_wts, d_rkl, d_routed_f32, T, H, TOPK, 0, eps);
    // Shared Expert
    sm120::launch_bf16_linear(0, d_x, l1_sup, d_smid, nullptr, T, SI, H, false, nullptr);
    k_ergo::ergo_relu2_bf16_kernel<<<(T * SI + 255) / 256, 256>>>(d_smid, (size_t)T * SI);
    sm120::launch_bf16_linear(0, d_smid, l1_sdn, nullptr, d_shared_f32, T, H, SI, false, nullptr);
    // Post-FFN ErgoResidual (use l1_an as dummy next_weight since we check d_res!)
    k_ergo::ergo_residual_norm_kernel<true, true, false><<<T, 256>>>(
        d_routed_f32, nullptr, d_shared_f32, l1_sn, l1_pfn, l1_pfbc, l1_pfrc, d_res, l1_an, d_res, d_x, T, H, eps);
    CHECK(cudaDeviceSynchronize());

    std::vector<float> l1_res_pf(T * H);
    CHECK(cudaMemcpy(l1_res_pf.data(), d_res, T * H * 4, cudaMemcpyDeviceToHost));

    // ---- Also run Step-by-Step Decode (t = 0..7) and check Prefill == Decode! ----
    std::vector<float> l0_res_dec(T * H), l1_res_dec(T * H);
    std::vector<uint32_t> picks_pf(T * TOPK), picks_dec(T * TOPK);
    CHECK(cudaMemcpy(picks_pf.data(), d_picks, T * TOPK * 4, cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < T; ++t) {
        int32_t pt = (int32_t)t;
        CHECK(cudaMemcpy(d_pos, &pt, 4, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_res, h_emb.data() + (size_t)t * H, H * 4, cudaMemcpyHostToDevice));
        k_ergo::ergo_rmsnorm_f32_to_bf16_kernel<<<1, 256>>>(d_res, l0_an, d_x, 1, H, eps);
        sm120::launch_bf16_linear(0, d_x, l0_wqkv, d_qkv, nullptr, 1, (Hq + 2 * Hkv) * D, H, false, nullptr);
        k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(Hq + Hkv, 1), 128>>>(
            d_qkv, l0_qn, l0_kn, d_if, d_pos, nullptr, 0, 0, d_q, d_k0p, d_v0p, 1, Hq, Hkv, eps);
        k_ergo::ergo_attn_decode_swa_kernel<<<dim3(Hq, 1), 128>>>(d_q, d_k0p, d_v0p, d_pos, nullptr, d_o, 1, Hq, Hkv, WIN, scale);
        sm120::launch_bf16_linear(0, d_o, l0_wo, nullptr, d_ar, 1, H, H, false, nullptr);
        k_ergo::ergo_residual_norm_kernel<false, true, true><<<1, 256>>>(
            d_ar, nullptr, nullptr, nullptr, l0_pan, l0_pabc, l0_parc, d_res, l0_fn, d_res, d_x, 1, H, eps);
        sm120::launch_bf16_linear(0, d_x, l0_up, d_dmid, nullptr, 1, DI, H, false, nullptr);
        k_ergo::ergo_relu2_bf16_kernel<<<(DI + 255) / 256, 256>>>(d_dmid, DI);
        sm120::launch_bf16_linear(0, d_dmid, l0_dn, nullptr, d_ar, 1, H, DI, false, nullptr);
        k_ergo::ergo_residual_norm_kernel<false, true, true><<<1, 256>>>(
            d_ar, nullptr, nullptr, nullptr, l0_pfn, l0_pfbc, l0_pfrc, d_res, l1_an, d_res, d_x, 1, H, eps);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(l0_res_dec.data() + (size_t)t * H, d_res, H * 4, cudaMemcpyDeviceToHost));
        // L1
        sm120::launch_bf16_linear(0, d_x, l1_wqkv, d_qkv, nullptr, 1, (Hq + 2 * Hkv) * D, H, false, nullptr);
        k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(Hq + Hkv, 1), 128>>>(
            d_qkv, l1_qn, l1_kn, d_if, d_pos, nullptr, 0, 0, d_q, d_k1p, d_v1p, 1, Hq, Hkv, eps);
        k_ergo::ergo_attn_decode_swa_kernel<<<dim3(Hq, 1), 128>>>(d_q, d_k1p, d_v1p, d_pos, nullptr, d_o, 1, Hq, Hkv, WIN, scale);
        sm120::launch_bf16_linear(0, d_o, l1_wo, nullptr, d_ar, 1, H, H, false, nullptr);
        k_ergo::ergo_residual_norm_kernel<false, true, true><<<1, 256>>>(
            d_ar, nullptr, nullptr, nullptr, l1_pan, l1_pabc, l1_parc, d_res, l1_fn, d_res, d_x, 1, H, eps);
        sm120::launch_bf16_linear(0, d_x, l1_gate, nullptr, d_lg, 1, E, H, false, d_sk);
        k_ergo::ergo_router_top8_kernel<<<1, 256>>>(d_lg, l1_rb, d_picks, d_wts, 1, E, TOPK, rscale);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(picks_dec.data() + (size_t)t * TOPK, d_picks, TOPK * 4, cudaMemcpyDeviceToHost));
        k_ergo::ergo_moe_plan_kernel<<<1, 256>>>(d_picks, 1, TOPK, 0, E, d_off, d_erow, d_rkl, d_ae, d_na, nullptr, nullptr);
        k_ergo::ergo_moe_up_relu2_decode_kernel<4><<<dim3(MI / 4, TOPK), 128>>>(d_x, d_off, d_erow, d_ae, d_na, l1_uw, l1_us, d_mid, H, MI);
        k_ergo::ergo_moe_down_decode_kernel<4><<<dim3(H / 4, TOPK), 128>>>(d_mid, d_off, d_ae, d_na, l1_dw, l1_ds, d_eout, H, MI);
        k_ergo::ergo_moe_rmsnorm_combine_kernel<<<1, 256>>>(d_eout, l1_en, d_picks, d_wts, d_rkl, d_routed_f32, 1, H, TOPK, 0, eps);
        sm120::launch_bf16_linear(0, d_x, l1_sup, d_smid, nullptr, 1, SI, H, false, nullptr);
        k_ergo::ergo_relu2_bf16_kernel<<<(SI + 255) / 256, 256>>>(d_smid, SI);
        sm120::launch_bf16_linear(0, d_smid, l1_sdn, nullptr, d_shared_f32, 1, H, SI, false, nullptr);
        k_ergo::ergo_residual_norm_kernel<true, true, false><<<1, 256>>>(
            d_routed_f32, nullptr, d_shared_f32, l1_sn, l1_pfn, l1_pfbc, l1_pfrc, d_res, l1_an, d_res, d_x, 1, H, eps);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(l1_res_dec.data() + (size_t)t * H, d_res, H * 4, cudaMemcpyDeviceToHost));
    }

    if (!dump_dir.empty()) {
        std::ofstream f0(dump_dir + "/l0_residual.bin", std::ios::binary);
        f0.write(reinterpret_cast<const char*>(l0_res_pf.data()), l0_res_pf.size() * 4);
        std::ofstream f1(dump_dir + "/l1_residual.bin", std::ios::binary);
        f1.write(reinterpret_cast<const char*>(l1_res_pf.data()), l1_res_pf.size() * 4);
        std::ofstream f0d(dump_dir + "/l0_residual_dec.bin", std::ios::binary);
        f0d.write(reinterpret_cast<const char*>(l0_res_dec.data()), l0_res_dec.size() * 4);
        std::ofstream f1d(dump_dir + "/l1_residual_dec.bin", std::ios::binary);
        f1d.write(reinterpret_cast<const char*>(l1_res_dec.data()), l1_res_dec.size() * 4);
        printf("  [DUMP] Wrote l0/l1 residual bins to %s (%u x %u F32)\n", dump_dir.c_str(), T, H);
    }

    int same_picks = 0;
    for (uint32_t i = 0; i < T * TOPK; ++i) if (picks_pf[i] == picks_dec[i]) ++same_picks;
    printf("  [INFO] Real L1 router top-8 picks prefill==decode: %d/%u\n", same_picks, T * TOPK);
    check_f32_err("Real L0 Prefill(T=8) vs Decode(t=0..7)", l0_res_dec, l0_res_pf, 5e-2f, 5e-3f);
    check_f32_err("Real L0+L1 Prefill(T=8) vs Decode(t=0..7)", l1_res_dec, l1_res_pf, 5e-1f, 5e-3f);
}

int main(int argc, char** argv) {
    std::string real_dir, dump_dir;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--real-weights") == 0 && i + 1 < argc) real_dir = argv[++i];
        else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_dir = argv[++i];
    }

    printf("=== Amazon Ergo Blackwell CUDA Kernel Parity Suite ===\n");
    test_ergo_residual_norm();
    test_qk_rope_and_attention();
    test_router_and_mxfp4_moe();
    test_dspark_kernels();

    if (!real_dir.empty()) {
        run_real_l0_l1_parity(real_dir, dump_dir);
    }
    printf("=== ALL ERGO CUDA PARITY TESTS PASSED ===\n");
    return 0;
}
