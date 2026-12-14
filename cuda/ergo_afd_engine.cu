// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// Amazon Ergo (1.1T / 55B Active MXFP4) + Ergo-DSpark (5-Layer Qwen3-GQA)
// Blackwell CUDA (sm_120a / sm_121a) HybridAFD Engine (`libergo_hybrid_afd.so`)
//
// Features:
//   - TP=2 (with EP=2 for local MoE) and TP=1 (single GPU) support
//   - FP32 residual stream + host-RAM F32 tok_embeddings (saves 8 GiB VRAM!)
//   - 3:1 Hybrid Local SWA-512 (ring=1024, GPT-J RoPE) + Global NoPE (up to 1M KV!)
//   - Local MoE L1..L_{K-1}: EP=2 Blackwell MXFP4 ReLU^2 + per-expert RMSNorm +
//     single fused NCCL AllReduce for routed + shared
//   - Remote MoE L_K..L63 via AfdMacClient (single_10gbe, dual_10gbe_striped,
//     zstd/zlib/FP8 prefill wire) with 100% Shared-Expert + 2-MB Ping-Pong overlap
//   - Full Ergo-DSpark (5-layer Qwen3-GQA SWA-32768 + NeoX RoPE + Markov rank-256
//     + confidence head with bias)
//   - Exact host-RAM prefix cache + speculative rewind (`afd_slot_keep`/`release`)
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#ifndef HYBRIDAFD_NO_NCCL
#include <nccl.h>
#endif
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "afd_client.h"
#include "afd_engine_api.h"
#include "afd_model_spec.h"
#include "afd_protocol.h"
#include "kernels_afd_dspark.cuh"
#include "kernels_ergo.cuh"
#include "kernels_sm120_common.cuh"
#include "kernels_sm120_tc.cuh"
#include "prefix_cache_match.h"
#include "safetensors.h"

#define CUDA_CHECK(x) do { \
    cudaError_t err__ = (x); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[ergo_afd] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(err__)); \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__)); \
    } \
} while (0)

#ifndef HYBRIDAFD_NO_NCCL
#define NCCL_CHECK(x) do { \
    ncclResult_t res__ = (x); \
    if (res__ != ncclSuccess) { \
        fprintf(stderr, "[ergo_afd] NCCL error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, ncclGetErrorString(res__)); \
        throw std::runtime_error(std::string("NCCL error: ") + ncclGetErrorString(res__)); \
    } \
} while (0)
#endif

// SWA_RING=1024, local_window=512 => PREFILL_CHUNK=512 guarantees zero ring overwrite
// between scattering K/V for [c0..c0+511] and attending back to [c0-511..c0]!
static constexpr uint32_t ERGO_PREFILL_CHUNK = 512u;
static constexpr uint32_t ERGO_MAX_DEC_ROWS  = AFD_API_MAX_ROWS; // 128
static constexpr uint32_t ERGO_DSPARK_TAPS   = 5u;
static constexpr uint32_t ERGO_DSPARK_MAX_BLK = 8u;
static constexpr uint32_t ERGO_DSPARK_MAX_ROWS = 128u;
static constexpr uint32_t ERGO_MAX_CTX_CAP   = 1048576u; // 1M context!

static uint64_t read_proc_kb_ergo(const char* key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    size_t klen = strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, klen, key) == 0) {
            uint64_t kb = 0;
            sscanf(line.c_str() + klen, "%llu", (unsigned long long*)&kb);
            return kb * 1024ULL;
        }
    }
    return 0;
}

static uint64_t read_memtotal_bytes_ergo() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 9, "MemTotal:") == 0) {
            uint64_t kb = 0;
            if (sscanf(line.c_str() + 9, "%llu", (unsigned long long*)&kb) == 1) {
                return kb * 1024ULL;
            }
        }
    }
    return 0;
}

static inline float host_bf16_to_f32(uint16_t u) {
    uint32_t b = (uint32_t)u << 16;
    float f = 0.0f;
    memcpy(&f, &b, sizeof(f));
    return f;
}

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, sizeof(b));
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

static void compute_ergo_residual_coeffs(
        const std::vector<float>& scale,
        std::vector<float>& branch_coef,
        std::vector<float>& residual_coef) {
    const size_t n = scale.size();
    branch_coef.resize(n);
    residual_coef.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const float x = scale[i];
        const float s = 1.0f / (1.0f + expf(-x));
        branch_coef[i] = s;
        if (x < 1.0f) {
            residual_coef[i] = sqrtf(fmaxf(1.0f - s * s, 0.0f));
        } else {
            residual_coef[i] = s * sqrtf(2.0f * expf(-x) + expf(-2.0f * x));
        }
    }
}

// ============================================================================
// Multi-Shard SafeTensors Catalog (works with prepare_ergo.py AND raw HF dirs)
// ============================================================================
class ErgoShardCatalog {
public:
    std::string dir;
    std::unordered_map<std::string, std::string> tensor_to_file;
    std::string cached_path;
    SafeTensorsFile cached_sf;

    void index_dir(const std::string& ckpt_dir) {
        dir = ckpt_dir;
        tensor_to_file.clear();
        cached_sf.close_file();
        cached_path.clear();

        DIR* dp = opendir(ckpt_dir.c_str());
        if (!dp) throw std::runtime_error("Failed to open checkpoint directory: " + ckpt_dir);
        std::vector<std::string> files;
        while (struct dirent* de = readdir(dp)) {
            std::string fn(de->d_name);
            if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                files.push_back(ckpt_dir + "/" + fn);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            throw std::runtime_error("No .safetensors files found in " + ckpt_dir);
        }

        for (const auto& p : files) {
            SafeTensorsFile sf;
            sf.open(p);
            for (const auto& kv : sf.tensors) {
                tensor_to_file[kv.first] = p;
            }
            sf.close_file();
        }
    }

    bool has(const std::string& name) const {
        return tensor_to_file.find(name) != tensor_to_file.end();
    }

    SafeTensorsFile& open_for(const std::string& name) {
        auto it = tensor_to_file.find(name);
        if (it == tensor_to_file.end()) {
            throw std::runtime_error("Missing tensor '" + name + "' in " + dir);
        }
        if (cached_path != it->second) {
            cached_sf.tensors.clear();
            cached_sf.open(it->second);
            cached_path = it->second;
        }
        return cached_sf;
    }

    void close_cache() {
        cached_sf.close_file();
        cached_path.clear();
    }

    std::vector<float> load_f32(const std::string& name, size_t expected_elems) {
        auto& sf = open_for(name);
        const auto& t = sf.need(name);
        std::vector<float> out(expected_elems);
        if (t.dtype == "F32") {
            sf.read_full(name, out.data(), expected_elems * sizeof(float));
        } else if (t.dtype == "BF16") {
            std::vector<uint16_t> tmp(expected_elems);
            sf.read_full(name, tmp.data(), expected_elems * sizeof(uint16_t));
            for (size_t i = 0; i < expected_elems; ++i) out[i] = host_bf16_to_f32(tmp[i]);
        } else {
            throw std::runtime_error("Unsupported dtype " + t.dtype + " for F32 tensor " + name);
        }
        return out;
    }

    std::vector<uint16_t> load_bf16_full(const std::string& name, size_t expected_elems) {
        auto& sf = open_for(name);
        const auto& t = sf.need(name);
        std::vector<uint16_t> out(expected_elems);
        if (t.dtype == "BF16") {
            sf.read_full(name, out.data(), expected_elems * sizeof(uint16_t));
        } else if (t.dtype == "F32") {
            std::vector<float> tmp(expected_elems);
            sf.read_full(name, tmp.data(), expected_elems * sizeof(float));
            for (size_t i = 0; i < expected_elems; ++i) out[i] = host_f32_to_bf16(tmp[i]);
        } else {
            throw std::runtime_error("Unsupported dtype " + t.dtype + " for BF16 tensor " + name);
        }
        return out;
    }

    std::vector<uint16_t> load_bf16_rows(const std::string& name, uint64_t row0, uint64_t nrows, uint64_t cols) {
        auto& sf = open_for(name);
        const auto& t = sf.need(name);
        if (t.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + name);
        std::vector<uint16_t> out((size_t)nrows * cols);
        sf.read_rows(name, out.data(), row0, nrows, cols * sizeof(uint16_t));
        return out;
    }

    std::vector<uint16_t> load_bf16_cols(const std::string& name, uint64_t nrows, uint64_t full_cols,
                                         uint64_t col0, uint64_t ncols, std::vector<uint8_t>& scratch) {
        auto& sf = open_for(name);
        const auto& t = sf.need(name);
        if (t.dtype != "BF16") throw std::runtime_error("Expected BF16 for " + name);
        std::vector<uint16_t> out((size_t)nrows * ncols);
        sf.read_cols(name, out.data(), nrows, full_cols * sizeof(uint16_t),
                     col0 * sizeof(uint16_t), ncols * sizeof(uint16_t), scratch);
        return out;
    }

    // Load [src_rows, src_cols] BF16, cache-blocked transpose to [src_cols, src_rows] BF16
    std::vector<uint16_t> load_bf16_transposed(const std::string& name, uint64_t src_rows, uint64_t src_cols) {
        std::vector<uint16_t> raw = load_bf16_full(name, (size_t)src_rows * src_cols);
        std::vector<uint16_t> out((size_t)src_cols * src_rows);
        constexpr uint64_t BLK = 64;
        for (uint64_t r0 = 0; r0 < src_rows; r0 += BLK) {
            const uint64_t r1 = std::min(r0 + BLK, src_rows);
            for (uint64_t c0 = 0; c0 < src_cols; c0 += BLK) {
                const uint64_t c1 = std::min(c0 + BLK, src_cols);
                for (uint64_t r = r0; r < r1; ++r) {
                    const uint16_t* srow = raw.data() + (size_t)r * src_cols;
                    for (uint64_t c = c0; c < c1; ++c) {
                        out[(size_t)c * src_rows + r] = srow[c];
                    }
                }
            }
        }
        return out;
    }

    // Read axis-0 slice [e0 .. e0 + ec) of a tensor of shape [E, ...] with raw byte stride
    std::vector<uint8_t> load_raw_axis0(const std::string& name, uint64_t e0, uint64_t ec, uint64_t total_e) {
        auto& sf = open_for(name);
        const auto& t = sf.need(name);
        if (t.nbytes() % total_e != 0) {
            throw std::runtime_error("Axis-0 byte size mismatch for " + name);
        }
        const uint64_t stride = t.nbytes() / total_e;
        std::vector<uint8_t> out((size_t)(ec * stride));
        sf.read_raw(t, out.data(), e0 * stride, ec * stride);
        return out;
    }
};

// ============================================================================
// Device Structures
// ============================================================================
struct ErgoLayerWeights {
    bool is_local_attn = true;
    bool is_moe = true;
    bool has_local_experts = false;
    int  loc_idx = -1;  // 0..47 for local SWA layers
    int  glob_idx = -1; // 0..15 for global NoPE layers

    // Norms & ErgoResidual (F32)
    float* attn_norm = nullptr;       // [H]
    float* q_norm = nullptr;          // [128]
    float* k_norm = nullptr;          // [128]
    float* post_attn_norm = nullptr;  // [H]
    float* post_attn_bc = nullptr;    // [H] precomputed branch_coef
    float* post_attn_rc = nullptr;    // [H] precomputed residual_coef
    float* ffn_norm = nullptr;        // [H]
    float* post_ffn_norm = nullptr;   // [H]
    float* post_ffn_bc = nullptr;     // [H]
    float* post_ffn_rc = nullptr;     // [H]

    // Attention BF16 (TP-sharded)
    uint16_t* wqkv = nullptr; // [(Hq_local + 2*Hkv_local) * 128, H]
    uint16_t* wo = nullptr;   // [H, Hq_local * 128]

    // Dense L0 FFN BF16 (TP-sharded)
    uint16_t* dense_up = nullptr;   // [dense_inter_local, H]
    uint16_t* dense_down = nullptr; // [H, dense_inter_local]

    // MoE Router & Shared Expert (L1..L63)
    uint16_t* gate_w = nullptr;            // [E, H] BF16 (transposed from [H, E] on load!)
    float*    router_bias = nullptr;       // [E] F32
    uint16_t* shared_up = nullptr;         // [shared_inter_local, H] BF16 (transposed on load!)
    uint16_t* shared_down = nullptr;       // [H, shared_inter_local] BF16 (transposed on load!)
    float*    shared_out_norm = nullptr;   // [H] F32

    // Local EP-sharded MXFP4 Routed Experts (L1..L_{K-1} only; nullptr for remote layers!)
    uint8_t*  up_proj = nullptr;       // [E_local, moe_inter, H/2]
    uint8_t*  up_proj_scale = nullptr; // [E_local, moe_inter, H/32]
    uint8_t*  down_proj = nullptr;     // [E_local, H, moe_inter/2]
    uint8_t*  down_proj_scale = nullptr; // [E_local, H, moe_inter/32]
    float*    expert_out_norm = nullptr; // [E_local, H] F32
};

struct ErgoDsparkLayerWeights {
    uint16_t* input_ln = nullptr;    // [H] BF16
    uint16_t* post_attn_ln = nullptr;// [H] BF16
    uint16_t* q_proj = nullptr;      // [Hq_local * 128, H] BF16
    uint16_t* k_proj = nullptr;      // [Hkv_local * 128, H] BF16
    uint16_t* v_proj = nullptr;      // [Hkv_local * 128, H] BF16
    uint16_t* o_proj = nullptr;      // [H, Hq_local * 128] BF16
    uint16_t* q_norm = nullptr;      // [128] BF16
    uint16_t* k_norm = nullptr;      // [128] BF16
    uint16_t* gate_proj = nullptr;   // [ds_inter_local, H] BF16
    uint16_t* up_proj = nullptr;     // [ds_inter_local, H] BF16
    uint16_t* down_proj = nullptr;   // [H, ds_inter_local] BF16
};

struct ErgoKvSlotDev {
    std::vector<uint16_t*> k_swa;  // [n_local_layers] each [SWA_RING, Hkv_local, 128]
    std::vector<uint16_t*> v_swa;
};

struct ErgoUpperMbDev {
    float*    d_res = nullptr;        // [ERGO_MAX_DEC_ROWS, H] F32
    uint16_t* d_x = nullptr;          // [ERGO_MAX_DEC_ROWS, H] BF16
    uint16_t* d_ffn_in = nullptr;     // [ERGO_MAX_DEC_ROWS, H] BF16
    uint32_t* d_picks = nullptr;      // [ERGO_MAX_DEC_ROWS, topk]
    float*    d_wts = nullptr;        // [ERGO_MAX_DEC_ROWS, topk]
    float*    d_shared_f32 = nullptr; // [ERGO_MAX_DEC_ROWS, H] F32
    uint16_t* d_routed_bf16 = nullptr;// [ERGO_MAX_DEC_ROWS, H] BF16
    int32_t*  d_pos = nullptr;        // [ERGO_MAX_DEC_ROWS]
    int32_t*  d_row_slot = nullptr;   // [ERGO_MAX_DEC_ROWS]
    uint16_t* d_taps = nullptr;       // [ERGO_MAX_DEC_ROWS, 5, H] BF16
};

struct ErgoRankCtx {
    int rank = 0;
    int dev_id = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
#ifndef HYBRIDAFD_NO_NCCL
    ncclComm_t comm = nullptr;
#else
    void* comm = nullptr;
#endif
    uint64_t alloc_bytes = 0;
    uint64_t last_vram_used = 0;
    uint64_t peak_vram_used = 0;
    uint64_t vram_total = 0;

    float*    final_norm = nullptr;   // [H] F32
    uint16_t* head_w_local = nullptr; // [vocab_local, H] BF16
    float*    d_inv_freq = nullptr;   // [64] F32

    std::vector<ErgoLayerWeights> layers;

    // KV Cache (SWA per-slot rings + shared Paged Global KV pool)
    std::vector<ErgoKvSlotDev> slots;
    std::vector<uint16_t**> d_k_swa_ptrs;
    std::vector<uint16_t**> d_v_swa_ptrs;
    std::vector<uint16_t*>  k_glob_pool;   // [n_global_layers] each [pool_pages * 256, Hkv_local, 128]
    std::vector<uint16_t*>  v_glob_pool;
    std::vector<uint16_t**> d_k_glob_ptrs; // [n_global_layers] single-element ptr array -> k_glob_pool[i]
    std::vector<uint16_t**> d_v_glob_ptrs;
    int32_t* d_page_table = nullptr;       // [max_slots, kv_max_pages_per_slot]

    // Primary scratch (sized for ERGO_PREFILL_CHUNK = 512)
    float*    d_res = nullptr;         // [PREFILL_CHUNK, H] F32
    uint16_t* d_x = nullptr;           // [PREFILL_CHUNK, H] BF16 (normed input)
    uint16_t* d_qkv = nullptr;         // [PREFILL_CHUNK, (Hq_l + 2*Hkv_l)*128] BF16
    uint16_t* d_q = nullptr;           // [PREFILL_CHUNK, Hq_l, 128] BF16
    uint16_t* d_o = nullptr;           // [PREFILL_CHUNK, Hq_l, 128] BF16
    float*    d_attn_part_o = nullptr; // [MAX_DEC_ROWS, Hq_l, MAX_KV_SPLITS, 128] F32
    float*    d_attn_part_m = nullptr; // [MAX_DEC_ROWS, Hq_l, MAX_KV_SPLITS] F32
    float*    d_attn_part_l = nullptr; // [MAX_DEC_ROWS, Hq_l, MAX_KV_SPLITS] F32
    float*    d_ar_single = nullptr;   // [PREFILL_CHUNK, H] F32 (wo / L0 down / shared)
    float*    d_ar_dual = nullptr;     // [2 * PREFILL_CHUNK, H] F32 (fused routed + shared AR!)
    uint16_t* d_dense_mid = nullptr;   // [PREFILL_CHUNK, dense_inter_local] BF16
    uint16_t* d_shared_mid = nullptr;  // [PREFILL_CHUNK, shared_inter_local] BF16
    uint16_t* d_routed_bf16 = nullptr; // [PREFILL_CHUNK, H] BF16
    float*    d_bf16_sk = nullptr;     // [8, ERGO_MAX_DEC_ROWS, 512] F32 for router split-K decode

    // Router & Local MoE scratch
    float*    d_gate_logits = nullptr; // [PREFILL_CHUNK, E] F32
    uint32_t* d_picks = nullptr;       // [PREFILL_CHUNK, topk]
    float*    d_wts = nullptr;         // [PREFILL_CHUNK, topk]
    int32_t*  d_off = nullptr;         // [E_local + 1]
    int32_t*  d_erow = nullptr;        // [PREFILL_CHUNK * topk]
    int32_t*  d_row_k_to_loc = nullptr;// [PREFILL_CHUNK * topk]
    int32_t*  d_active_e = nullptr;    // [E_local]
    int32_t*  d_nactive = nullptr;     // [1]
    int2*     d_tiles64 = nullptr;     // [PREFILL_CHUNK * topk + E_local]
    int32_t*  d_ntiles64 = nullptr;    // [1]
    uint8_t*  d_q_fp8 = nullptr;       // [PREFILL_CHUNK, H]
    uint8_t*  d_s_fp8 = nullptr;       // [PREFILL_CHUNK, H/32]
    uint8_t*  d_q2 = nullptr;          // [PREFILL_CHUNK * topk, moe_inter]
    uint8_t*  d_s2 = nullptr;          // [PREFILL_CHUNK * topk, moe_inter/32]
    uint16_t* d_mid_bf16 = nullptr;    // [MAX_DEC_ROWS * topk, moe_inter] (decode only)
    uint16_t* d_eout_bf16 = nullptr;   // [PREFILL_CHUNK * topk, H]

    int32_t*  d_pos = nullptr;         // [MAX_DEC_ROWS]
    int32_t*  d_row_slot = nullptr;    // [MAX_DEC_ROWS]

    // Taps & Logits
    uint16_t* d_taps_pf = nullptr;     // [PREFILL_CHUNK, 5, H] BF16
    uint16_t* d_taps_win = nullptr;    // [MAX_DEC_ROWS, 5, H] BF16
    float*    d_logits_local = nullptr;// [MAX_DEC_ROWS, vocab_local] F32
    float*    d_logits_full = nullptr; // GPU0 only: [MAX_DEC_ROWS, V] F32

    // 2 independent microbatch states for upper-layer ping-pong
    ErgoUpperMbDev mb[2];

    // Ergo-DSpark weights & buffers
    bool has_dspark = false;
    uint16_t* d_ds_fc_local = nullptr;      // [H, (5*H)/TP] BF16 (col-sharded!)
    uint16_t* d_ds_hidden_norm = nullptr;   // [H] BF16
    uint16_t* d_ds_final_norm = nullptr;    // [H] BF16
    std::vector<ErgoDsparkLayerWeights> ds_layers;
    std::vector<uint16_t*> d_ds_k_ring;     // [5] each [max_slots * ds_window, Hkv_local, 128]
    std::vector<uint16_t*> d_ds_v_ring;
    uint16_t* d_ds_taps_in = nullptr;       // [ERGO_DSPARK_MAX_ROWS, (5*H)/TP] BF16
    uint16_t* d_ds_ctx_h = nullptr;         // [ERGO_DSPARK_MAX_ROWS, H] BF16
    uint16_t* d_ds_x = nullptr;             // [ERGO_DSPARK_MAX_ROWS, H] BF16
    uint16_t* d_ds_xn = nullptr;            // [ERGO_DSPARK_MAX_ROWS, H] BF16
    uint16_t* d_ds_q = nullptr;             // [ERGO_DSPARK_MAX_ROWS, Hq_local, 128] BF16
    uint16_t* d_ds_k = nullptr;             // [ERGO_DSPARK_MAX_ROWS, Hkv_local, 128] BF16
    uint16_t* d_ds_v = nullptr;             // [ERGO_DSPARK_MAX_ROWS, Hkv_local, 128] BF16
    uint16_t* d_ds_o = nullptr;             // [ERGO_DSPARK_MAX_ROWS, Hq_local, 128] BF16
    uint16_t* d_ds_g = nullptr;             // [ERGO_DSPARK_MAX_ROWS, ds_inter_local] BF16
    uint16_t* d_ds_u = nullptr;             // [ERGO_DSPARK_MAX_ROWS, ds_inter_local] BF16
    int32_t*  d_ds_pos = nullptr;           // [ERGO_DSPARK_MAX_ROWS]
    uint32_t* d_ds_ids = nullptr;           // [ERGO_DSPARK_MAX_ROWS]
    k_ergo::ErgoDsparkAttnAsk* d_ds_asks = nullptr; // [ERGO_DSPARK_MAX_ROWS]

    // GPU0 only Markov & Confidence tables/scratch
    uint16_t* d_markov_w1 = nullptr; // [V, 256] BF16
    uint16_t* d_markov_w2 = nullptr; // [V, 256] BF16
    float*    d_conf_w = nullptr;    // [H + 256] F32
    float     conf_bias = 0.0f;
    k_afd::MarkovAskDev* d_mk_asks = nullptr;
    float*    d_mk_hid = nullptr;
    float*    d_mk_ps = nullptr, *d_mk_pz = nullptr;
    uint32_t* d_mk_pid = nullptr;
    uint32_t* d_mk_drafts = nullptr;
    float*    d_mk_conf = nullptr;
    int32_t*  d_mk_cand = nullptr;
    float*    d_mk_base = nullptr;

    std::vector<void*> owned_dev_ptrs;

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 256;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        owned_dev_ptrs.push_back(p);
        alloc_bytes += bytes;
        return p;
    }

    void free_all_dev() {
        if (!owned_dev_ptrs.empty()) {
            cudaSetDevice(dev_id);
            for (void* p : owned_dev_ptrs) {
                if (p) cudaFree(p);
            }
            owned_dev_ptrs.clear();
        }
        alloc_bytes = 0;
    }

    template <typename T>
    T* dev_upload(const std::vector<T>& vec) {
        T* p = dev_alloc<T>(vec.size());
        if (!vec.empty()) {
            CUDA_CHECK(cudaMemcpy(p, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
        return p;
    }

    void update_peak_vram() {
        CUDA_CHECK(cudaSetDevice(dev_id));
        size_t free_b = 0, tot_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        uint64_t used = tot_b - free_b;
        last_vram_used = used;
        vram_total = tot_b;
        if (used > peak_vram_used) peak_vram_used = used;
    }
};

struct ErgoDsparkRun {
    uint64_t first = 0;
    uint64_t end = 0;
    void land(uint64_t start, uint64_t n) {
        if (start > end || start < first) first = start;
        end = start + n;
    }
    void cut(uint64_t p) {
        if (p >= first && p < end) end = p;
    }
};

struct ErgoSlotHostState {
    std::vector<uint32_t> tokens;
    std::vector<uint16_t> taps_prefill; // [<=128, 5 * H] BF16
    uint32_t taps_prefill_rows = 0;
    uint32_t taps_prefill_end_pos = 0;
    std::vector<uint16_t> taps_win;     // [MAX_DEC_ROWS, 5 * H] BF16
    uint32_t taps_win_rows = 0;
    uint32_t ring_hi = 0;
    ErgoDsparkRun dspark_run;
};

struct ErgoPrefixEntry {
    uint64_t id = 0;
    std::vector<uint32_t> tokens;
    uint32_t seq_len = 0;
    uint32_t ring_hi = 0;
    bool has_last_logits = false;
    std::vector<float> last_logits;
    std::vector<uint16_t> taps_prefill;
    uint32_t taps_rows = 0;
    // Per-rank KV data: [48 * 2 * SWA_RING * Hkv_l * 128 + 16 * 2 * seq_len * Hkv_l * 128] BF16
    std::vector<uint16_t> kv_rank[2];
    uint64_t bytes = 0;
};

// ============================================================================
// ErgoHybridAfdEngine
// ============================================================================
class ErgoHybridAfdEngine {
public:
    AfdConfig cfg{};
    hybridafd::ModelSpec spec;

    // Runtime geometry from config.json
    uint32_t NUM_LAYERS   = 64;
    uint32_t H_DIM        = 8192;
    uint32_t HEADS        = 64;
    uint32_t KV_HEADS     = 8;
    uint32_t HEAD_DIM     = 128;
    uint32_t DENSE_INTER  = 32768;
    uint32_t MOE_INTER    = 4096;
    uint32_t SHARED_INTER = 8192;
    uint32_t EXPERTS      = 256;
    uint32_t TOPK         = 8;
    uint32_t VOCAB_SIZE   = 262144;
    uint32_t DENSE_LAYERS = 1;
    uint32_t LOCAL_WINDOW = 512;
    uint32_t GLOBAL_EVERY = 4;
    float    RMS_EPS      = 1e-12f;
    float    ROPE_THETA   = 1000000.0f;
    float    ROUTED_SCALE = 2.8284271247461903f;
    float    GLOBAL_ATTN_SCALE = 0.0f;

    uint32_t TP_WORLD     = 2;
    uint32_t HQ_LOCAL     = 32;
    uint32_t HKV_LOCAL    = 4;
    uint32_t DENSE_INTER_L = 16384;
    uint32_t SHARED_INTER_L = 4096;
    uint32_t VOCAB_LOCAL  = 131072;
    uint32_t E_LOCAL      = 128;

    uint32_t NUM_LOC_LAYERS  = 48;
    uint32_t NUM_GLOB_LAYERS = 16;

    // DSpark geometry
    uint32_t DS_LAYERS      = 5;
    uint32_t DS_INTER       = 16384;
    uint32_t DS_INTER_LOCAL = 8192;
    uint32_t DS_WINDOW      = 32768;
    uint32_t DS_NOISE_TOK   = 4;
    uint32_t DS_TAPS[ERGO_DSPARK_TAPS] = { 1u, 16u, 31u, 46u, 61u };

    uint32_t K = 16;
    uint32_t max_slots = 4;
    uint32_t max_context = 65536;
    uint32_t dspark_block = 8;
    uint64_t prefix_bytes_cap = 32ULL << 30;

    bool has_remote_mac = false;
    AfdMacClient mac;

    ErgoRankCtx rc[2];
    std::vector<float> h_tok_embed; // [V, H] F32 in host RAM (8 GiB!)
    float*    h_embed_stage = nullptr;      // pinned [PREFILL_CHUNK, H] F32
    uint16_t* h_ds_embed_stage = nullptr;   // pinned [ERGO_DSPARK_MAX_ROWS, H] BF16
    uint16_t* h_taps_win_stage = nullptr;   // pinned [ERGO_MAX_DEC_ROWS, 5, H] BF16
    uint32_t* h_wire_ids[2] = {};           // pinned [PREFILL_CHUNK * TOPK]
    float*    h_wire_wts[2] = {};           // pinned [PREFILL_CHUNK * TOPK]
    uint16_t* h_wire_x[2] = {};             // pinned [PREFILL_CHUNK * H]
    uint16_t* h_wire_y[2] = {};             // pinned [PREFILL_CHUNK * H]
    float*    h_logits_stage = nullptr;     // pinned [MAX_DEC_ROWS, VOCAB_SIZE] F32

    // Host copies of DSpark Markov & confidence weights (C ABI accessors)
    std::vector<uint16_t> h_markov_w1;
    std::vector<uint16_t> h_markov_w2;
    std::vector<float>    h_conf_w;

    std::vector<ErgoSlotHostState> slot_host;

    // Paged Global KV Pool state (256 tokens/page, shared dynamically across all slots)
    uint32_t kv_max_pages_per_slot = 0;
    uint32_t kv_total_pool_pages = 0;
    std::vector<int32_t> h_page_table; // [max_slots * kv_max_pages_per_slot], -1 = unmapped
    std::vector<int32_t> free_kv_pages;
    std::vector<uint32_t> slot_alloc_pages; // number of mapped logical pages per slot

    // Prefix cache (LRU)
    std::mutex prefix_mu;
    std::list<ErgoPrefixEntry> prefix_lru;
    uint64_t prefix_bytes_used = 0;
    uint64_t prefix_next_id = 1;
    std::atomic<bool> prefix_cap_warned{false};

    // Runtime options (atomics shared between HTTP stats/config thread and engine thread)
    std::atomic<uint32_t> rt_transport{0};
    std::atomic<uint32_t> rt_pingpong{1};
    std::atomic<uint32_t> rt_intra_pingpong{1};
    std::atomic<bool>     pending_mac_reset_stats{false};

    // Telemetry counters
    std::atomic<uint64_t> st_window_calls{0}, st_window_rows{0}, st_pingpong_calls{0};
    std::atomic<uint64_t> st_window_row_buckets[AFD_WINDOW_ROW_BUCKETS]{{0}, {0}, {0}, {0}, {0}};
    std::atomic<uint64_t> st_prefill_calls{0}, st_dspark_calls{0};
    std::atomic<uint64_t> st_us_l0_to_k{0}, st_us_upper_total{0}, st_us_rtx_upper_only{0}, st_us_coord_shared_expert{0};
    std::atomic<uint64_t> st_us_lm_head{0}, st_us_dspark{0};
    std::atomic<uint64_t> st_us_pf_lower{0}, st_us_pf_upper_rtx{0}, st_us_pf_mac_rpc{0};
    std::atomic<uint64_t> st_us_overlap_saved{0};

    // Persistent rank-1 TP worker thread (eliminates ~160 pthread create/join syscalls per decode window)
    std::thread tp1_thread;
    std::mutex tp1_mu;
    std::condition_variable tp1_cv;
    const std::function<void(int)>* tp1_fn = nullptr;
    std::exception_ptr tp1_exc = nullptr;
    std::atomic<uint64_t> tp1_gen{0};
    std::atomic<uint64_t> tp1_done{0};
    std::atomic<bool> tp1_stop{false};
    bool tp1_running = false;

    ErgoHybridAfdEngine() = default;
    ~ErgoHybridAfdEngine() { shutdown(); }

    void start_tp1_worker() {
        if (TP_WORLD <= 1u || tp1_running) return;
        tp1_stop.store(false, std::memory_order_release);
        tp1_gen.store(0, std::memory_order_release);
        tp1_done.store(0, std::memory_order_release);
        tp1_running = true;
        tp1_thread = std::thread([this]() {
            cudaSetDevice(rc[1].dev_id);
            uint64_t seen = 0;
            while (true) {
                // Spin briefly (~200 us) for sub-microsecond wakeup across consecutive layers,
                // then sleep cleanly on condvar so idle CPU usage stays 0%.
                bool ready = false;
                for (int spin = 0; spin < 4000; ++spin) {
                    if (tp1_gen.load(std::memory_order_acquire) != seen ||
                        tp1_stop.load(std::memory_order_acquire)) {
                        ready = true;
                        break;
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
                if (!ready) {
                    std::unique_lock<std::mutex> lk(tp1_mu);
                    tp1_cv.wait(lk, [&]() {
                        return tp1_gen.load(std::memory_order_acquire) != seen ||
                               tp1_stop.load(std::memory_order_acquire);
                    });
                }
                if (tp1_stop.load(std::memory_order_acquire)) break;
                const uint64_t g = tp1_gen.load(std::memory_order_acquire);
                seen = g;
                tp1_exc = nullptr;
                try {
                    (*tp1_fn)(1);
                } catch (...) {
                    tp1_exc = std::current_exception();
                }
                tp1_done.store(g, std::memory_order_release);
            }
        });
    }

    void stop_tp1_worker() {
        if (!tp1_running) return;
        {
            std::lock_guard<std::mutex> lk(tp1_mu);
            tp1_stop.store(true, std::memory_order_release);
        }
        tp1_cv.notify_all();
        if (tp1_thread.joinable()) tp1_thread.join();
        tp1_running = false;
    }

    void run_both(const std::function<void(int)>& fn) {
        if (TP_WORLD <= 1u) {
            CUDA_CHECK(cudaSetDevice(rc[0].dev_id));
            fn(0);
            return;
        }
        if (!tp1_running) {
            std::exception_ptr ep0, ep1;
            std::thread t1([&]() {
                try {
                    CUDA_CHECK(cudaSetDevice(rc[1].dev_id));
                    fn(1);
                } catch (...) { ep1 = std::current_exception(); }
            });
            try {
                CUDA_CHECK(cudaSetDevice(rc[0].dev_id));
                fn(0);
            } catch (...) { ep0 = std::current_exception(); }
            t1.join();
            if (ep0) std::rethrow_exception(ep0);
            if (ep1) std::rethrow_exception(ep1);
            return;
        }
        const uint64_t next_g = tp1_gen.load(std::memory_order_relaxed) + 1ULL;
        tp1_fn = &fn;
        tp1_exc = nullptr;
        tp1_gen.store(next_g, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(tp1_mu);
        }
        tp1_cv.notify_one();

        std::exception_ptr ep0;
        try {
            CUDA_CHECK(cudaSetDevice(rc[0].dev_id));
            fn(0);
        } catch (...) { ep0 = std::current_exception(); }

        while (tp1_done.load(std::memory_order_acquire) != next_g) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
        std::exception_ptr ep1 = tp1_exc;
        tp1_exc = nullptr;
        if (ep0) std::rethrow_exception(ep0);
        if (ep1) std::rethrow_exception(ep1);
    }

    int dspark_tap_index(uint32_t layer_id) const {
        for (uint32_t i = 0; i < ERGO_DSPARK_TAPS; ++i) {
            if (DS_TAPS[i] == layer_id) return (int)i;
        }
        return -1;
    }

    void allreduce_f32(int r, float* buf, size_t count) {
        if (TP_WORLD <= 1u) return;
#ifndef HYBRIDAFD_NO_NCCL
        NCCL_CHECK(ncclAllReduce(buf, buf, count, ncclFloat32, ncclSum, rc[r].comm, rc[r].stream));
#endif
    }

    void init(const AfdConfig& c) {
        cfg = c;
        rt_transport.store(c.transport, std::memory_order_relaxed);
        rt_pingpong.store(c.pingpong, std::memory_order_relaxed);
        rt_intra_pingpong.store(c.intra_pingpong, std::memory_order_relaxed);
        pending_mac_reset_stats.store(false, std::memory_order_relaxed);
        prefix_cap_warned.store(false, std::memory_order_relaxed);
        if (!c.ckpt_dir || !c.ckpt_dir[0]) {
            throw std::runtime_error("AfdConfig.ckpt_dir is required");
        }
        const uint32_t req_tp = (c.tp_size == 1u) ? 1u : 2u;
        spec = hybridafd::ModelSpec::load_from_ckpt(c.ckpt_dir, req_tp);

        NUM_LAYERS   = spec.layers;
        H_DIM        = spec.hidden;
        HEADS        = spec.heads;
        KV_HEADS     = spec.kv_heads;
        HEAD_DIM     = spec.head_dim;
        DENSE_INTER  = spec.dense_inter;
        {
            std::ifstream cf(std::string(c.ckpt_dir) + "/config.json");
            if (cf.good()) {
                std::string raw((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                const size_t p = raw.find("\"first_dense_intermediate_size\"");
                if (p != std::string::npos) {
                    const size_t col = raw.find(':', p);
                    if (col != std::string::npos) {
                        const unsigned long v = std::strtoul(raw.c_str() + col + 1, nullptr, 10);
                        if (v > 0ul) DENSE_INTER = (uint32_t)v;
                    }
                }
            }
        }
        MOE_INTER    = spec.moe_inter;
        SHARED_INTER = spec.shared_inter;
        EXPERTS      = spec.experts;
        TOPK         = spec.topk;
        VOCAB_SIZE   = spec.vocab;
        DENSE_LAYERS = spec.dense_layers;
        LOCAL_WINDOW = spec.local_window ? spec.local_window : 512u;
        GLOBAL_EVERY = spec.global_every ? spec.global_every : 4u;
        RMS_EPS      = spec.rms_eps;
        ROPE_THETA   = spec.rope_theta;
        ROUTED_SCALE = spec.routed_scale;
        GLOBAL_ATTN_SCALE = spec.global_attn_scale;

        int dev_cnt = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
        TP_WORLD = (req_tp == 2u && dev_cnt >= 2) ? 2u : 1u;

        HQ_LOCAL       = HEADS / TP_WORLD;
        HKV_LOCAL      = KV_HEADS / TP_WORLD;
        DENSE_INTER_L  = DENSE_INTER / TP_WORLD;
        SHARED_INTER_L = SHARED_INTER / TP_WORLD;
        VOCAB_LOCAL    = VOCAB_SIZE / TP_WORLD;
        E_LOCAL        = EXPERTS / TP_WORLD;

        NUM_LOC_LAYERS = 0;
        NUM_GLOB_LAYERS = 0;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            if (spec.is_local_layer(l)) ++NUM_LOC_LAYERS;
            else ++NUM_GLOB_LAYERS;
        }

        K = std::min<uint32_t>(c.local_layers ? c.local_layers : 16u, NUM_LAYERS);
        max_slots = std::max<uint32_t>(1u, std::min<uint32_t>(AFD_API_MAX_SLOTS, c.max_slots ? c.max_slots : 4u));
        max_context = std::max<uint32_t>(2048u, std::min<uint32_t>(ERGO_MAX_CTX_CAP, c.max_context ? c.max_context : 65536u));
        dspark_block = (c.dspark_block >= 1u && c.dspark_block <= ERGO_DSPARK_MAX_BLK) ? c.dspark_block : 8u;
        prefix_bytes_cap = c.prefix_cache_bytes;
        {
            cudaDeviceProp prop{};
            const bool is_integrated = (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.integrated);
            if (prefix_bytes_cap == 0ULL) {
                if (is_integrated) {
                    // Unified-memory hosts (e.g. GB10 121 GiB) share CPU & GPU memory:
                    // cap default host prefix cache to 12 GiB unless explicitly overridden.
                    prefix_bytes_cap = 12ULL << 30;
                } else if (max_context >= 524288u) {
                    // 1M context global KV snapshot is ~61-64 GiB; allow 72 GiB default when host RAM >= 112 GiB.
                    const uint64_t host_ram = read_memtotal_bytes_ergo();
                    prefix_bytes_cap = (host_ram >= (112ULL << 30)) ? (72ULL << 30) : (32ULL << 30);
                } else {
                    prefix_bytes_cap = 32ULL << 30;
                }
            }
            if (const char* env_pc = getenv("AFD_PREFIX_CACHE_GIB")) {
                if (env_pc[0]) {
                    double gib = atof(env_pc);
                    if (gib >= 0.0) prefix_bytes_cap = (uint64_t)(gib * double(1ULL << 30));
                }
            }
        }

        if (spec.dspark_tap_layers.size() == ERGO_DSPARK_TAPS) {
            for (uint32_t i = 0; i < ERGO_DSPARK_TAPS; ++i) DS_TAPS[i] = spec.dspark_tap_layers[i];
        }
        uint32_t ds_win_cfg = 1024u;
        if (const char* env_dsw = getenv("AFD_DSPARK_WINDOW")) {
            if (env_dsw[0]) {
                uint32_t v = (uint32_t)atoi(env_dsw);
                if (v >= 128u && v <= 32768u) ds_win_cfg = v;
            }
        }
        DS_WINDOW = std::min<uint32_t>(ds_win_cfg, max_context);

        if (KV_HEADS == 0u || (HEADS % KV_HEADS) != 0u || (HEADS / KV_HEADS) > 8u) {
            throw std::runtime_error("Unsupported Ergo GQA ratio: heads=" + std::to_string(HEADS) +
                                     " kv_heads=" + std::to_string(KV_HEADS) + " (require 1 <= GQA <= 8)");
        }
        if (K < NUM_LAYERS && (!c.peer_host || !c.peer_host[0])) {
            throw std::runtime_error("Ergo HybridAFD with K=" + std::to_string(K) + " < " +
                                     std::to_string(NUM_LAYERS) + " requires a non-empty peer_host (--worker / AFD_PEER_HOST)");
        }

        fprintf(stderr,
                "[ergo_afd] init: layers=%u (loc=%u, glob=%u), H=%u, heads=%u/%u, E=%u top%u, "
                "TP=%u (EP=%u), local_K=%u, slots=%u, max_ctx=%u, use_dspark=%u\n",
                NUM_LAYERS, NUM_LOC_LAYERS, NUM_GLOB_LAYERS, H_DIM, HEADS, KV_HEADS,
                EXPERTS, TOPK, TP_WORLD, TP_WORLD, K, max_slots, max_context, c.use_dspark);

        // Initialize CUDA devices, streams, NCCL, and dynamic SMEM attributes
#ifndef HYBRIDAFD_NO_NCCL
        ncclComm_t comms[2] = {};
        if (TP_WORLD == 2u) {
            int devs[2] = { 0, 1 };
            NCCL_CHECK(ncclCommInitAll(comms, 2, devs));
        }
#endif
        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            rc[r].rank = (int)r;
            rc[r].dev_id = (int)r;
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            CUDA_CHECK(cudaStreamCreateWithFlags(&rc[r].stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&rc[r].copy_stream, cudaStreamNonBlocking));
#ifndef HYBRIDAFD_NO_NCCL
            if (TP_WORLD == 2u) rc[r].comm = comms[r];
#endif
            CUDA_CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            sm120::bf16_gemm::Bf16TcCfg<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            sm120::bf16_gemm::Bf16TcCfg<3>::SMEM));
        }

        // Allocate pinned host staging buffers
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaHostAlloc(&h_embed_stage, (size_t)ERGO_PREFILL_CHUNK * H_DIM * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_ds_embed_stage, (size_t)ERGO_DSPARK_MAX_ROWS * H_DIM * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_taps_win_stage, (size_t)ERGO_MAX_DEC_ROWS * ERGO_DSPARK_TAPS * H_DIM * sizeof(uint16_t), cudaHostAllocDefault));
        start_tp1_worker();
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaHostAlloc(&h_wire_ids[b], (size_t)ERGO_PREFILL_CHUNK * TOPK * sizeof(uint32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_wire_wts[b], (size_t)ERGO_PREFILL_CHUNK * TOPK * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_wire_x[b],   (size_t)ERGO_PREFILL_CHUNK * H_DIM * sizeof(uint16_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_wire_y[b],   (size_t)ERGO_PREFILL_CHUNK * H_DIM * sizeof(uint16_t), cudaHostAllocDefault));
        }
        CUDA_CHECK(cudaHostAlloc(&h_logits_stage, (size_t)ERGO_MAX_DEC_ROWS * VOCAB_SIZE * sizeof(float), cudaHostAllocDefault));

        // Load weights & allocate KV/scratch
        load_weights(c.ckpt_dir);
        if (c.use_dspark) {
            load_dspark_weights(c.ckpt_dir);
        }
        alloc_kv_and_scratch();

        slot_host.resize(max_slots);
        for (auto& s : slot_host) {
            s.taps_win.resize((size_t)ERGO_MAX_DEC_ROWS * ERGO_DSPARK_TAPS * H_DIM);
        }

        // Connect to Mac Studio MoE worker(s) if any layers are remote
        if (K < NUM_LAYERS && c.peer_host && c.peer_host[0]) {
            AfdDualNicConfig dcfg{};
            dcfg.enabled = (c.link_topology == AFD_LINK_DUAL_10GBE_STRIPED);
            if (c.nic0_iface)  dcfg.nic0_iface  = c.nic0_iface;
            if (c.nic0_src_ip) dcfg.nic0_src_ip = c.nic0_src_ip;
            if (c.nic1_iface)  dcfg.nic1_iface  = c.nic1_iface;
            if (c.nic1_src_ip) dcfg.nic1_src_ip = c.nic1_src_ip;
            if (c.peer1_host)  dcfg.peer1_host  = c.peer1_host;
            dcfg.peer1_port = c.peer1_port;

            mac.set_model_dims(H_DIM, TOPK);
            mac.wts_prescaled = false; // Ergo router emits unscaled top-k probs; Mac worker applies sqrt(8)
            mac.connect_peer(
                c.peer_host,
                c.peer_port ? c.peer_port : AFD_DEFAULT_PORT,
                c.transport,
                c.mtu ? c.mtu : 1500u,
                c.prefill_compress == 1u,
                H_DIM, TOPK,
                c.prefill_compress == 2u,
                &dcfg, MOE_INTER, EXPERTS, NUM_LAYERS, AFD_QUANT_MXFP4);
            has_remote_mac = true;
        }

        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            rc[r].update_peak_vram();
            fprintf(stderr, "[ergo_afd] GPU%u ready: alloc=%.2f GiB, vram_used=%.2f/%.2f GiB\n",
                    r, rc[r].alloc_bytes / double(1ULL << 30),
                    rc[r].last_vram_used / double(1ULL << 30),
                    rc[r].vram_total / double(1ULL << 30));
        }
    }

    void shutdown() {
        stop_tp1_worker();
        mac.disconnect();
        has_remote_mac = false;
        if (h_embed_stage)    { cudaFreeHost(h_embed_stage);    h_embed_stage = nullptr; }
        if (h_ds_embed_stage) { cudaFreeHost(h_ds_embed_stage); h_ds_embed_stage = nullptr; }
        if (h_taps_win_stage) { cudaFreeHost(h_taps_win_stage); h_taps_win_stage = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (h_wire_ids[b]) { cudaFreeHost(h_wire_ids[b]); h_wire_ids[b] = nullptr; }
            if (h_wire_wts[b]) { cudaFreeHost(h_wire_wts[b]); h_wire_wts[b] = nullptr; }
            if (h_wire_x[b])   { cudaFreeHost(h_wire_x[b]);   h_wire_x[b] = nullptr; }
            if (h_wire_y[b])   { cudaFreeHost(h_wire_y[b]);   h_wire_y[b] = nullptr; }
        }
        if (h_logits_stage) { cudaFreeHost(h_logits_stage); h_logits_stage = nullptr; }
        for (uint32_t r = 0; r < 2u; ++r) {
            const bool has_gpu_res = rc[r].stream || rc[r].copy_stream || !rc[r].owned_dev_ptrs.empty()
#ifndef HYBRIDAFD_NO_NCCL
                                  || rc[r].comm
#endif
                                  ;
            if (!has_gpu_res) continue;
            cudaSetDevice(rc[r].dev_id);
            if (rc[r].stream) {
                cudaStreamSynchronize(rc[r].stream);
                cudaStreamDestroy(rc[r].stream);
                rc[r].stream = nullptr;
            }
            if (rc[r].copy_stream) {
                cudaStreamSynchronize(rc[r].copy_stream);
                cudaStreamDestroy(rc[r].copy_stream);
                rc[r].copy_stream = nullptr;
            }
            rc[r].free_all_dev();
#ifndef HYBRIDAFD_NO_NCCL
            if (rc[r].comm) {
                ncclCommDestroy(rc[r].comm);
                rc[r].comm = nullptr;
            }
#endif
        }
    }

    void load_weights(const std::string& ckpt_dir) {
        ErgoShardCatalog cat;
        cat.index_dir(ckpt_dir);

        // 1. Host-RAM tok_embeddings.weight [V, H] F32 (saves 8 GiB VRAM/GPU!)
        h_tok_embed = cat.load_f32("tok_embeddings.weight", (size_t)VOCAB_SIZE * H_DIM);

        // 2. Final norm [H] F32 + RoPE inv_freq [64] F32
        std::vector<float> h_final_norm = cat.load_f32("norm.weight", H_DIM);
        std::vector<float> h_inv_freq(HEAD_DIM / 2u);
        for (uint32_t i = 0; i < HEAD_DIM / 2u; ++i) {
            h_inv_freq[i] = 1.0f / powf(ROPE_THETA, (float)(2u * i) / (float)HEAD_DIM);
        }

        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            rc[r].final_norm = rc[r].dev_upload(h_final_norm);
            rc[r].d_inv_freq = rc[r].dev_upload(h_inv_freq);
            auto head_slice = cat.load_bf16_rows("output.weight", (uint64_t)r * VOCAB_LOCAL, VOCAB_LOCAL, H_DIM);
            rc[r].head_w_local = rc[r].dev_upload(head_slice);
            rc[r].layers.resize(NUM_LAYERS);
        }

        std::vector<uint8_t> col_scratch;
        int loc_counter = 0;
        int glob_counter = 0;

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            const bool is_loc = spec.is_local_layer(l);
            const bool is_moe = spec.is_moe_layer(l);
            const int l_loc_idx = is_loc ? loc_counter++ : -1;
            const int l_glob_idx = is_loc ? -1 : glob_counter++;

            auto attn_norm = cat.load_f32(lp + "attention_norm.weight", H_DIM);
            auto q_norm    = cat.load_f32(lp + "attention.q_norm.weight", HEAD_DIM);
            auto k_norm    = cat.load_f32(lp + "attention.k_norm.weight", HEAD_DIM);
            auto post_an   = cat.load_f32(lp + "post_attention_norm.weight", H_DIM);
            auto post_as   = cat.load_f32(lp + "post_attention_residual.scale", H_DIM);
            auto ffn_norm  = cat.load_f32(lp + "ffn_norm.weight", H_DIM);
            auto post_fn   = cat.load_f32(lp + "post_ffn_norm.weight", H_DIM);
            auto post_fs   = cat.load_f32(lp + "post_ffn_residual.scale", H_DIM);

            std::vector<float> pa_bc, pa_rc, pf_bc, pf_rc;
            compute_ergo_residual_coeffs(post_as, pa_bc, pa_rc);
            compute_ergo_residual_coeffs(post_fs, pf_bc, pf_rc);

            // Load wqkv [10240, 8192] once and pack TP slices
            const uint32_t q_rows_full = HEADS * HEAD_DIM;
            const uint32_t kv_rows_full = KV_HEADS * HEAD_DIM;
            const uint32_t q_rows_l = HQ_LOCAL * HEAD_DIM;
            const uint32_t kv_rows_l = HKV_LOCAL * HEAD_DIM;

            // Load MoE shared & router weights (with CRITICAL transposes!)
            std::vector<uint16_t> gate_t, sh_up_t, sh_dn_t;
            std::vector<float> r_bias, sh_norm;
            if (is_moe) {
                // gate_kernel is [H, E] -> transpose to [E, H]!
                gate_t = cat.load_bf16_transposed(lp + "feed_forward.gate_kernel", H_DIM, EXPERTS);
                r_bias = cat.load_f32(lp + "feed_forward.router_bias", EXPERTS);
                // shared_up_proj [H, shared_inter] ([in, out]) -> transpose to [shared_inter, H]!
                sh_up_t = cat.load_bf16_transposed(lp + "feed_forward.shared_up_proj", H_DIM, SHARED_INTER);
                // shared_down_proj [shared_inter, H] ([in, out]) -> transpose to [H, shared_inter]!
                sh_dn_t = cat.load_bf16_transposed(lp + "feed_forward.shared_down_proj", SHARED_INTER, H_DIM);
                sh_norm = cat.load_f32(lp + "feed_forward.shared_expert_output_norm.scale", H_DIM);
            }

            for (uint32_t r = 0; r < TP_WORLD; ++r) {
                CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
                auto& lw = rc[r].layers[l];
                lw.is_local_attn = is_loc;
                lw.is_moe = is_moe;
                lw.loc_idx = l_loc_idx;
                lw.glob_idx = l_glob_idx;

                lw.attn_norm      = rc[r].dev_upload(attn_norm);
                lw.q_norm         = rc[r].dev_upload(q_norm);
                lw.k_norm         = rc[r].dev_upload(k_norm);
                lw.post_attn_norm = rc[r].dev_upload(post_an);
                lw.post_attn_bc   = rc[r].dev_upload(pa_bc);
                lw.post_attn_rc   = rc[r].dev_upload(pa_rc);
                lw.ffn_norm       = rc[r].dev_upload(ffn_norm);
                lw.post_ffn_norm  = rc[r].dev_upload(post_fn);
                lw.post_ffn_bc    = rc[r].dev_upload(pf_bc);
                lw.post_ffn_rc    = rc[r].dev_upload(pf_rc);

                // Packed wqkv_local: [Q_local, K_local, V_local]
                std::vector<uint16_t> wqkv_l((size_t)(q_rows_l + 2u * kv_rows_l) * H_DIM);
                auto q_part = cat.load_bf16_rows(lp + "attention.wqkv.weight", (uint64_t)r * q_rows_l, q_rows_l, H_DIM);
                auto k_part = cat.load_bf16_rows(lp + "attention.wqkv.weight", q_rows_full + (uint64_t)r * kv_rows_l, kv_rows_l, H_DIM);
                auto v_part = cat.load_bf16_rows(lp + "attention.wqkv.weight", q_rows_full + kv_rows_full + (uint64_t)r * kv_rows_l, kv_rows_l, H_DIM);
                memcpy(wqkv_l.data(), q_part.data(), q_part.size() * 2);
                memcpy(wqkv_l.data() + q_part.size(), k_part.data(), k_part.size() * 2);
                memcpy(wqkv_l.data() + q_part.size() + k_part.size(), v_part.data(), v_part.size() * 2);
                lw.wqkv = rc[r].dev_upload(wqkv_l);

                auto wo_l = cat.load_bf16_cols(lp + "attention.wo.weight", H_DIM, q_rows_full,
                                               (uint64_t)r * q_rows_l, q_rows_l, col_scratch);
                lw.wo = rc[r].dev_upload(wo_l);

                if (!is_moe) {
                    auto dup = cat.load_bf16_rows(lp + "feed_forward.up.weight", (uint64_t)r * DENSE_INTER_L, DENSE_INTER_L, H_DIM);
                    auto ddn = cat.load_bf16_cols(lp + "feed_forward.down.weight", H_DIM, DENSE_INTER,
                                                  (uint64_t)r * DENSE_INTER_L, DENSE_INTER_L, col_scratch);
                    lw.dense_up = rc[r].dev_upload(dup);
                    lw.dense_down = rc[r].dev_upload(ddn);
                } else {
                    lw.gate_w = rc[r].dev_upload(gate_t);
                    lw.router_bias = rc[r].dev_upload(r_bias);
                    lw.shared_out_norm = rc[r].dev_upload(sh_norm);

                    // Row-shard transposed shared_up [shared_inter, H] -> [shared_inter_local, H]
                    std::vector<uint16_t> su_l((size_t)SHARED_INTER_L * H_DIM);
                    memcpy(su_l.data(), sh_up_t.data() + (size_t)r * SHARED_INTER_L * H_DIM, su_l.size() * 2);
                    lw.shared_up = rc[r].dev_upload(su_l);

                    // Col-shard transposed shared_down [H, shared_inter] -> [H, shared_inter_local]
                    std::vector<uint16_t> sd_l((size_t)H_DIM * SHARED_INTER_L);
                    for (uint32_t row = 0; row < H_DIM; ++row) {
                        memcpy(sd_l.data() + (size_t)row * SHARED_INTER_L,
                               sh_dn_t.data() + (size_t)row * SHARED_INTER + (size_t)r * SHARED_INTER_L,
                               SHARED_INTER_L * sizeof(uint16_t));
                    }
                    lw.shared_down = rc[r].dev_upload(sd_l);

                    // Local MXFP4 experts for L1..L_{K-1} (EP=TP_WORLD: GPU0=[0..127], GPU1=[128..255])
                    // Already stored [E, out, in] in checkpoint — DO NOT transpose!
                    if (l < K) {
                        const uint64_t e0 = (uint64_t)r * E_LOCAL;
                        auto up_w  = cat.load_raw_axis0(lp + "feed_forward.up_proj", e0, E_LOCAL, EXPERTS);
                        auto up_s  = cat.load_raw_axis0(lp + "feed_forward.up_proj_scale", e0, E_LOCAL, EXPERTS);
                        auto dn_w  = cat.load_raw_axis0(lp + "feed_forward.down_proj", e0, E_LOCAL, EXPERTS);
                        auto dn_s  = cat.load_raw_axis0(lp + "feed_forward.down_proj_scale", e0, E_LOCAL, EXPERTS);
                        auto en_b  = cat.load_raw_axis0(lp + "feed_forward.expert_output_norm.scale", e0, E_LOCAL, EXPERTS);

                        lw.up_proj         = rc[r].dev_upload(up_w);
                        lw.up_proj_scale   = rc[r].dev_upload(up_s);
                        lw.down_proj       = rc[r].dev_upload(dn_w);
                        lw.down_proj_scale = rc[r].dev_upload(dn_s);
                        lw.expert_out_norm = rc[r].dev_alloc<float>((size_t)E_LOCAL * H_DIM);
                        CUDA_CHECK(cudaMemcpy(lw.expert_out_norm, en_b.data(), en_b.size(), cudaMemcpyHostToDevice));
                        lw.has_local_experts = true;
                    }
                }
            }
            if ((l + 1u) % 8u == 0u || l + 1u == K || l + 1u == NUM_LAYERS) {
                fprintf(stderr, "[ergo_afd] loaded layer %u/%u (GPU0=%.2f GiB, GPU1=%.2f GiB)\n",
                        l + 1u, NUM_LAYERS,
                        rc[0].alloc_bytes / double(1ULL << 30),
                        (TP_WORLD > 1u ? rc[1].alloc_bytes : 0ULL) / double(1ULL << 30));
            }
        }
        cat.close_cache();
    }

    void load_dspark_weights(const std::string& ckpt_dir) {
        std::string ds_dir = ckpt_dir + "/dspark";
        if (const char* env_ds = getenv("ERGO_DSPARK_DIR")) {
            if (env_ds[0]) ds_dir = env_ds;
        }
        std::string ds_path = ds_dir + "/model.safetensors";
        SafeTensorsFile sf;
        try {
            sf.open(ds_path);
        } catch (...) {
            fprintf(stderr, "[ergo_afd] WARNING: DSpark checkpoint not found at %s; disabling DSpark\n", ds_path.c_str());
            cfg.use_dspark = 0;
            return;
        }

        // Determine intermediate size from layers.0.mlp.gate_proj.weight
        const auto& gp_meta = sf.need("layers.0.mlp.gate_proj.weight");
        DS_INTER = (uint32_t)gp_meta.shape[0];
        DS_INTER_LOCAL = DS_INTER / TP_WORLD;
        const uint32_t fc_in_full = ERGO_DSPARK_TAPS * H_DIM;
        const uint32_t fc_in_local = fc_in_full / TP_WORLD;
        const uint32_t q_rows_l = HQ_LOCAL * HEAD_DIM;
        const uint32_t kv_rows_l = HKV_LOCAL * HEAD_DIM;

        std::vector<uint8_t> col_scratch;
        std::vector<uint16_t> h_hidden_norm(H_DIM), h_ds_norm(H_DIM);
        sf.read_full("hidden_norm.weight", h_hidden_norm.data(), H_DIM * 2);
        sf.read_full("norm.weight", h_ds_norm.data(), H_DIM * 2);

        // Markov & Confidence tables (GPU0 + host export)
        h_markov_w1.resize((size_t)VOCAB_SIZE * 256u);
        h_markov_w2.resize((size_t)VOCAB_SIZE * 256u);
        sf.read_full("markov_head.markov_w1.weight", h_markov_w1.data(), h_markov_w1.size() * 2);
        sf.read_full("markov_head.markov_w2.weight", h_markov_w2.data(), h_markov_w2.size() * 2);

        std::vector<uint16_t> cw_bf16(H_DIM + 256u);
        sf.read_full("confidence_head.proj.weight", cw_bf16.data(), cw_bf16.size() * 2);
        h_conf_w.resize(H_DIM + 256u);
        for (size_t i = 0; i < h_conf_w.size(); ++i) h_conf_w[i] = host_bf16_to_f32(cw_bf16[i]);

        float cb_val = 0.0f;
        if (sf.has("confidence_head.proj.bias")) {
            const auto& bm = sf.need("confidence_head.proj.bias");
            if (bm.dtype == "BF16") {
                uint16_t cb16 = 0;
                sf.read_full("confidence_head.proj.bias", &cb16, 2);
                cb_val = host_bf16_to_f32(cb16);
            } else {
                sf.read_full("confidence_head.proj.bias", &cb_val, 4);
            }
        }

        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            rc[r].has_dspark = true;
            rc[r].d_ds_hidden_norm = rc[r].dev_upload(h_hidden_norm);
            rc[r].d_ds_final_norm  = rc[r].dev_upload(h_ds_norm);

            // Col-shard fc.weight [H, 5*H] -> [H, (5*H)/TP]
            std::vector<uint16_t> fc_l((size_t)H_DIM * fc_in_local);
            sf.read_cols("fc.weight", fc_l.data(), H_DIM, fc_in_full * 2,
                         (uint64_t)r * fc_in_local * 2, fc_in_local * 2, col_scratch);
            rc[r].d_ds_fc_local = rc[r].dev_upload(fc_l);

            rc[r].ds_layers.resize(DS_LAYERS);
            for (uint32_t s = 0; s < DS_LAYERS; ++s) {
                const std::string sp = "layers." + std::to_string(s) + ".";
                auto& dl = rc[r].ds_layers[s];

                std::vector<uint16_t> iln(H_DIM), pln(H_DIM), qn(HEAD_DIM), kn(HEAD_DIM);
                sf.read_full(sp + "input_layernorm.weight", iln.data(), H_DIM * 2);
                sf.read_full(sp + "post_attention_layernorm.weight", pln.data(), H_DIM * 2);
                sf.read_full(sp + "self_attn.q_norm.weight", qn.data(), HEAD_DIM * 2);
                sf.read_full(sp + "self_attn.k_norm.weight", kn.data(), HEAD_DIM * 2);
                dl.input_ln = rc[r].dev_upload(iln);
                dl.post_attn_ln = rc[r].dev_upload(pln);
                dl.q_norm = rc[r].dev_upload(qn);
                dl.k_norm = rc[r].dev_upload(kn);

                std::vector<uint16_t> qp((size_t)q_rows_l * H_DIM), kp((size_t)kv_rows_l * H_DIM), vp((size_t)kv_rows_l * H_DIM);
                sf.read_rows(sp + "self_attn.q_proj.weight", qp.data(), (uint64_t)r * q_rows_l, q_rows_l, H_DIM * 2);
                sf.read_rows(sp + "self_attn.k_proj.weight", kp.data(), (uint64_t)r * kv_rows_l, kv_rows_l, H_DIM * 2);
                sf.read_rows(sp + "self_attn.v_proj.weight", vp.data(), (uint64_t)r * kv_rows_l, kv_rows_l, H_DIM * 2);
                dl.q_proj = rc[r].dev_upload(qp);
                dl.k_proj = rc[r].dev_upload(kp);
                dl.v_proj = rc[r].dev_upload(vp);

                std::vector<uint16_t> op((size_t)H_DIM * q_rows_l);
                sf.read_cols(sp + "self_attn.o_proj.weight", op.data(), H_DIM, (uint64_t)HEADS * HEAD_DIM * 2,
                             (uint64_t)r * q_rows_l * 2, q_rows_l * 2, col_scratch);
                dl.o_proj = rc[r].dev_upload(op);

                std::vector<uint16_t> gp((size_t)DS_INTER_LOCAL * H_DIM), up((size_t)DS_INTER_LOCAL * H_DIM);
                sf.read_rows(sp + "mlp.gate_proj.weight", gp.data(), (uint64_t)r * DS_INTER_LOCAL, DS_INTER_LOCAL, H_DIM * 2);
                sf.read_rows(sp + "mlp.up_proj.weight", up.data(), (uint64_t)r * DS_INTER_LOCAL, DS_INTER_LOCAL, H_DIM * 2);
                dl.gate_proj = rc[r].dev_upload(gp);
                dl.up_proj = rc[r].dev_upload(up);

                std::vector<uint16_t> dp((size_t)H_DIM * DS_INTER_LOCAL);
                sf.read_cols(sp + "mlp.down_proj.weight", dp.data(), H_DIM, (uint64_t)DS_INTER * 2,
                             (uint64_t)r * DS_INTER_LOCAL * 2, DS_INTER_LOCAL * 2, col_scratch);
                dl.down_proj = rc[r].dev_upload(dp);
            }

            if (r == 0u) {
                rc[0].d_markov_w1 = rc[0].dev_upload(h_markov_w1);
                rc[0].d_markov_w2 = rc[0].dev_upload(h_markov_w2);
                rc[0].d_conf_w    = rc[0].dev_upload(h_conf_w);
                rc[0].conf_bias   = cb_val;
            }
        }
        sf.close_file();
        fprintf(stderr, "[ergo_afd] Ergo-DSpark loaded (%u layers, inter=%u, win=%u, conf_bias=%.6f)\n",
                DS_LAYERS, DS_INTER, DS_WINDOW, cb_val);
    }

    struct KvPoolExhaustedError : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    void ensure_slot_pages(uint32_t slot_id, uint32_t needed_tokens) {
        if (slot_id >= max_slots || needed_tokens == 0u) return;
        const uint32_t need_pages = (needed_tokens + k_ergo::KV_PAGE_SIZE - 1u) >> k_ergo::KV_PAGE_SHIFT;
        if (need_pages > kv_max_pages_per_slot) {
            throw KvPoolExhaustedError("Slot requested tokens exceeding max_context");
        }
        uint32_t have = slot_alloc_pages[slot_id];
        if (need_pages <= have) return;
        const uint32_t add = need_pages - have;
        if (free_kv_pages.size() < add) {
            throw KvPoolExhaustedError("Paged Global KV pool exhausted (free=" +
                                       std::to_string(free_kv_pages.size()) + ", need=" + std::to_string(add) + ")");
        }
        int32_t* row = h_page_table.data() + (size_t)slot_id * kv_max_pages_per_slot;
        for (uint32_t p = have; p < need_pages; ++p) {
            row[p] = free_kv_pages.back();
            free_kv_pages.pop_back();
        }
        slot_alloc_pages[slot_id] = need_pages;
        run_both([&](int r) {
            CUDA_CHECK(cudaMemcpyAsync(
                rc[r].d_page_table + (size_t)slot_id * kv_max_pages_per_slot + have,
                row + have,
                (size_t)add * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                rc[r].stream));
        });
    }

    void release_slot_pages(uint32_t slot_id, uint32_t keep_tokens = 0u) {
        if (slot_id >= max_slots) return;
        const uint32_t keep_pages = (keep_tokens == 0u)
            ? 0u
            : ((keep_tokens + k_ergo::KV_PAGE_SIZE - 1u) >> k_ergo::KV_PAGE_SHIFT);
        uint32_t have = slot_alloc_pages[slot_id];
        if (keep_pages >= have) return;
        int32_t* row = h_page_table.data() + (size_t)slot_id * kv_max_pages_per_slot;
        for (uint32_t p = have; p > keep_pages; --p) {
            int32_t pg = row[p - 1u];
            if (pg >= 0) {
                free_kv_pages.push_back(pg);
                row[p - 1u] = -1;
            }
        }
        slot_alloc_pages[slot_id] = keep_pages;
    }

    void alloc_kv_and_scratch() {
        kv_max_pages_per_slot = (max_context + k_ergo::KV_PAGE_SIZE - 1u) >> k_ergo::KV_PAGE_SHIFT;

        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            auto& ctx = rc[r];

            // Allocate SWA ring KV caches per slot (96 MiB/slot/GPU)
            ctx.slots.resize(max_slots);
            for (uint32_t s = 0; s < max_slots; ++s) {
                ctx.slots[s].k_swa.resize(NUM_LOC_LAYERS);
                ctx.slots[s].v_swa.resize(NUM_LOC_LAYERS);
                for (uint32_t i = 0; i < NUM_LOC_LAYERS; ++i) {
                    ctx.slots[s].k_swa[i] = ctx.dev_alloc<uint16_t>((size_t)k_ergo::SWA_RING * HKV_LOCAL * HEAD_DIM);
                    ctx.slots[s].v_swa[i] = ctx.dev_alloc<uint16_t>((size_t)k_ergo::SWA_RING * HKV_LOCAL * HEAD_DIM);
                }
            }

            // SWA pointer tables on device
            ctx.d_k_swa_ptrs.resize(NUM_LOC_LAYERS);
            ctx.d_v_swa_ptrs.resize(NUM_LOC_LAYERS);
            for (uint32_t i = 0; i < NUM_LOC_LAYERS; ++i) {
                std::vector<uint16_t*> kp(max_slots), vp(max_slots);
                for (uint32_t s = 0; s < max_slots; ++s) {
                    kp[s] = ctx.slots[s].k_swa[i];
                    vp[s] = ctx.slots[s].v_swa[i];
                }
                ctx.d_k_swa_ptrs[i] = ctx.dev_upload(kp);
                ctx.d_v_swa_ptrs[i] = ctx.dev_upload(vp);
            }

            // Primary scratch
            ctx.d_res = ctx.dev_alloc<float>((size_t)ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_x   = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_qkv = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * (HQ_LOCAL + 2u * HKV_LOCAL) * HEAD_DIM);
            ctx.d_q   = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * HQ_LOCAL * HEAD_DIM);
            ctx.d_o   = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * HQ_LOCAL * HEAD_DIM);
            ctx.d_attn_part_o = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * HQ_LOCAL * k_ergo::MAX_KV_SPLITS * HEAD_DIM);
            ctx.d_attn_part_m = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * HQ_LOCAL * k_ergo::MAX_KV_SPLITS);
            ctx.d_attn_part_l = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * HQ_LOCAL * k_ergo::MAX_KV_SPLITS);
            ctx.d_ar_single   = ctx.dev_alloc<float>((size_t)ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_ar_dual     = ctx.dev_alloc<float>((size_t)2u * ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_dense_mid   = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * DENSE_INTER_L);
            ctx.d_shared_mid  = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * SHARED_INTER_L);
            ctx.d_routed_bf16 = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_bf16_sk     = ctx.dev_alloc<float>(8u * ERGO_MAX_DEC_ROWS * 512u);

            ctx.d_gate_logits = ctx.dev_alloc<float>((size_t)ERGO_PREFILL_CHUNK * EXPERTS);
            ctx.d_picks       = ctx.dev_alloc<uint32_t>((size_t)ERGO_PREFILL_CHUNK * TOPK);
            ctx.d_wts         = ctx.dev_alloc<float>((size_t)ERGO_PREFILL_CHUNK * TOPK);
            ctx.d_off         = ctx.dev_alloc<int32_t>(E_LOCAL + 1u);
            ctx.d_erow        = ctx.dev_alloc<int32_t>((size_t)ERGO_PREFILL_CHUNK * TOPK);
            ctx.d_row_k_to_loc = ctx.dev_alloc<int32_t>((size_t)ERGO_PREFILL_CHUNK * TOPK);
            ctx.d_active_e    = ctx.dev_alloc<int32_t>(E_LOCAL);
            ctx.d_nactive     = ctx.dev_alloc<int32_t>(1);
            ctx.d_tiles64     = ctx.dev_alloc<int2>((size_t)ERGO_PREFILL_CHUNK * TOPK + E_LOCAL);
            ctx.d_ntiles64    = ctx.dev_alloc<int32_t>(1);
            ctx.d_q_fp8       = ctx.dev_alloc<uint8_t>((size_t)ERGO_PREFILL_CHUNK * H_DIM);
            ctx.d_s_fp8       = ctx.dev_alloc<uint8_t>((size_t)ERGO_PREFILL_CHUNK * (H_DIM >> 5));
            ctx.d_q2          = ctx.dev_alloc<uint8_t>((size_t)ERGO_PREFILL_CHUNK * TOPK * MOE_INTER);
            ctx.d_s2          = ctx.dev_alloc<uint8_t>((size_t)ERGO_PREFILL_CHUNK * TOPK * (MOE_INTER >> 5));
            ctx.d_mid_bf16    = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * TOPK * MOE_INTER);
            ctx.d_eout_bf16   = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * TOPK * H_DIM);

            ctx.d_pos         = ctx.dev_alloc<int32_t>(ERGO_MAX_DEC_ROWS);
            ctx.d_row_slot    = ctx.dev_alloc<int32_t>(ERGO_MAX_DEC_ROWS);
            ctx.d_taps_pf     = ctx.dev_alloc<uint16_t>((size_t)ERGO_PREFILL_CHUNK * ERGO_DSPARK_TAPS * H_DIM);
            ctx.d_taps_win    = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * ERGO_DSPARK_TAPS * H_DIM);
            ctx.d_logits_local = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * VOCAB_LOCAL);
            if (r == 0u) {
                ctx.d_logits_full = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * VOCAB_SIZE);
            }

            // Ping-pong microbatch buffers
            for (int b = 0; b < 2; ++b) {
                ctx.mb[b].d_res         = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * H_DIM);
                ctx.mb[b].d_x           = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * H_DIM);
                ctx.mb[b].d_ffn_in      = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * H_DIM);
                ctx.mb[b].d_picks       = ctx.dev_alloc<uint32_t>((size_t)ERGO_MAX_DEC_ROWS * TOPK);
                ctx.mb[b].d_wts         = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * TOPK);
                ctx.mb[b].d_shared_f32  = ctx.dev_alloc<float>((size_t)ERGO_MAX_DEC_ROWS * H_DIM);
                ctx.mb[b].d_routed_bf16 = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * H_DIM);
                ctx.mb[b].d_pos         = ctx.dev_alloc<int32_t>(ERGO_MAX_DEC_ROWS);
                ctx.mb[b].d_row_slot    = ctx.dev_alloc<int32_t>(ERGO_MAX_DEC_ROWS);
                ctx.mb[b].d_taps        = ctx.dev_alloc<uint16_t>((size_t)ERGO_MAX_DEC_ROWS * ERGO_DSPARK_TAPS * H_DIM);
            }

            // DSpark buffers
            if (ctx.has_dspark) {
                ctx.d_ds_k_ring.resize(DS_LAYERS);
                ctx.d_ds_v_ring.resize(DS_LAYERS);
                for (uint32_t s = 0; s < DS_LAYERS; ++s) {
                    ctx.d_ds_k_ring[s] = ctx.dev_alloc<uint16_t>((size_t)max_slots * DS_WINDOW * HKV_LOCAL * HEAD_DIM);
                    ctx.d_ds_v_ring[s] = ctx.dev_alloc<uint16_t>((size_t)max_slots * DS_WINDOW * HKV_LOCAL * HEAD_DIM);
                }
                const uint32_t fc_in_l = (ERGO_DSPARK_TAPS * H_DIM) / TP_WORLD;
                ctx.d_ds_taps_in = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * fc_in_l);
                ctx.d_ds_ctx_h   = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * H_DIM);
                ctx.d_ds_x       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * H_DIM);
                ctx.d_ds_xn      = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * H_DIM);
                ctx.d_ds_q       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * HQ_LOCAL * HEAD_DIM);
                ctx.d_ds_k       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * HKV_LOCAL * HEAD_DIM);
                ctx.d_ds_v       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * HKV_LOCAL * HEAD_DIM);
                ctx.d_ds_o       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * HQ_LOCAL * HEAD_DIM);
                ctx.d_ds_g       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * DS_INTER_LOCAL);
                ctx.d_ds_u       = ctx.dev_alloc<uint16_t>((size_t)ERGO_DSPARK_MAX_ROWS * DS_INTER_LOCAL);
                ctx.d_ds_pos     = ctx.dev_alloc<int32_t>(ERGO_DSPARK_MAX_ROWS);
                ctx.d_ds_ids     = ctx.dev_alloc<uint32_t>(ERGO_DSPARK_MAX_ROWS);
                ctx.d_ds_asks    = ctx.dev_alloc<k_ergo::ErgoDsparkAttnAsk>(ERGO_DSPARK_MAX_ROWS);
                if (r == 0u) {
                    const uint32_t parts = 64u;
                    ctx.d_mk_asks   = ctx.dev_alloc<k_afd::MarkovAskDev>(ERGO_DSPARK_MAX_ROWS);
                    ctx.d_mk_hid    = ctx.dev_alloc<float>(ERGO_DSPARK_MAX_ROWS);
                    ctx.d_mk_ps     = ctx.dev_alloc<float>(ERGO_DSPARK_MAX_ROWS * parts);
                    ctx.d_mk_pz     = ctx.dev_alloc<float>(ERGO_DSPARK_MAX_ROWS * parts);
                    ctx.d_mk_pid    = ctx.dev_alloc<uint32_t>(ERGO_DSPARK_MAX_ROWS * parts);
                    ctx.d_mk_drafts = ctx.dev_alloc<uint32_t>(ERGO_DSPARK_MAX_ROWS);
                    ctx.d_mk_conf   = ctx.dev_alloc<float>(ERGO_DSPARK_MAX_ROWS);
                    ctx.d_mk_cand   = ctx.dev_alloc<int32_t>(ERGO_DSPARK_MAX_ROWS * AFD_API_DSPARK_CAND);
                    ctx.d_mk_base   = ctx.dev_alloc<float>(ERGO_DSPARK_MAX_ROWS * AFD_API_DSPARK_CAND);
                }
            }
        }

        // Now auto-size and allocate the shared Paged Global KV Pool from remaining free VRAM!
        // Each global page = 256 tokens across all 16 global layers (K+V BF16) = 8 MiB/GPU (TP=2).
        const uint64_t bytes_per_page_gpu =
            (uint64_t)NUM_GLOB_LAYERS * 2ULL * k_ergo::KV_PAGE_SIZE * HKV_LOCAL * HEAD_DIM * sizeof(uint16_t);
        uint64_t min_free = UINT64_MAX;
        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            size_t fb = 0, tb = 0;
            CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
            if (fb < min_free) min_free = fb;
        }
        bool is_integrated = false;
        uint64_t reserve_bytes = 1280ULL << 20; // 1.25 GiB headroom for NCCL/cuBLAS/graphs
        {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, rc[0].dev_id) == cudaSuccess && prop.integrated) {
                is_integrated = true;
                // Unified-memory GPU (e.g. DGX Spark / EdgeXpert GB10): reserve >= 28 GiB
                // for Linux OS, host F32 embeddings, and prefix-cache snapshots to prevent OOM-kill.
                reserve_bytes = 28ULL << 30;
            }
        }
        uint64_t usable_bytes = (min_free > reserve_bytes) ? (min_free - reserve_bytes) : 0ULL;
        bool has_explicit_kv_cap = false;
        if (const char* env_kv = getenv("AFD_KV_POOL_GIB")) {
            if (env_kv[0]) {
                double gib = atof(env_kv);
                if (gib > 0.0) {
                    has_explicit_kv_cap = true;
                    const uint64_t cap = (uint64_t)(gib * double(1ULL << 30));
                    if (cap < usable_bytes) usable_bytes = cap;
                }
            }
        }
        const uint32_t max_possible = (uint32_t)(usable_bytes / bytes_per_page_gpu);
        const uint32_t full_need = max_slots * kv_max_pages_per_slot;
        kv_total_pool_pages = std::min(full_need, max_possible);
        if (!is_integrated && !has_explicit_kv_cap && kv_total_pool_pages < kv_max_pages_per_slot) {
            // Try tighter 512 MiB headroom on discrete GPUs if needed for 1M context at K=10 (capped to 1 slot)
            const uint64_t tight_usable = (min_free > (512ULL << 20)) ? (min_free - (512ULL << 20)) : 0ULL;
            kv_total_pool_pages = std::min(kv_max_pages_per_slot, (uint32_t)(tight_usable / bytes_per_page_gpu));
        }
        if (kv_total_pool_pages < kv_max_pages_per_slot) {
            throw std::runtime_error(
                "Insufficient VRAM for Paged Global KV pool: need at least " +
                std::to_string(kv_max_pages_per_slot) + " pages (" +
                std::to_string((double)kv_max_pages_per_slot * bytes_per_page_gpu / double(1ULL << 30)) +
                " GiB/GPU), free=" + std::to_string((double)min_free / double(1ULL << 30)) + " GiB/GPU");
        }

        h_page_table.assign((size_t)max_slots * kv_max_pages_per_slot, -1);
        slot_alloc_pages.assign(max_slots, 0u);
        free_kv_pages.resize(kv_total_pool_pages);
        for (uint32_t p = 0; p < kv_total_pool_pages; ++p) {
            free_kv_pages[p] = (int32_t)(kv_total_pool_pages - 1u - p);
        }

        const size_t pool_tokens = (size_t)kv_total_pool_pages * k_ergo::KV_PAGE_SIZE;
        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
            auto& ctx = rc[r];
            ctx.d_page_table = ctx.dev_upload(h_page_table);
            ctx.k_glob_pool.resize(NUM_GLOB_LAYERS);
            ctx.v_glob_pool.resize(NUM_GLOB_LAYERS);
            ctx.d_k_glob_ptrs.resize(NUM_GLOB_LAYERS);
            ctx.d_v_glob_ptrs.resize(NUM_GLOB_LAYERS);
            for (uint32_t i = 0; i < NUM_GLOB_LAYERS; ++i) {
                ctx.k_glob_pool[i] = ctx.dev_alloc<uint16_t>(pool_tokens * HKV_LOCAL * HEAD_DIM);
                ctx.v_glob_pool[i] = ctx.dev_alloc<uint16_t>(pool_tokens * HKV_LOCAL * HEAD_DIM);
                std::vector<uint16_t*> kp(1, ctx.k_glob_pool[i]);
                std::vector<uint16_t*> vp(1, ctx.v_glob_pool[i]);
                ctx.d_k_glob_ptrs[i] = ctx.dev_upload(kp);
                ctx.d_v_glob_ptrs[i] = ctx.dev_upload(vp);
            }
        }
        fprintf(stderr,
                "[ergo_afd] Paged Global KV pool: %u pages (%zu tokens, %.2f GiB/GPU, max_ctx=%u, slots=%u, ds_win=%u)\n",
                kv_total_pool_pages, pool_tokens,
                (double)kv_total_pool_pages * bytes_per_page_gpu / double(1ULL << 30),
                max_context, max_slots, DS_WINDOW);
    }

    // ========================================================================
    // Core Sublayer Helpers (Attention, Dense L0, Local MoE, Shared Expert, Head)
    // ========================================================================
    float attn_scale_for_layer(bool is_local) const {
        float s = 1.0f / sqrtf((float)HEAD_DIM);
        if (!is_local && GLOBAL_ATTN_SCALE > 0.0f) s *= GLOBAL_ATTN_SCALE;
        return s;
    }

    // Gather host F32 embeddings into h_embed_stage and H2D copy to d_res[0..R)
    void embed_tokens_f32(const uint32_t* ids, uint32_t R, float* d_res_r0, float* d_res_r1) {
        for (uint32_t i = 0; i < R; ++i) {
            uint32_t id = ids[i];
            float* dst = h_embed_stage + (size_t)i * H_DIM;
            if (id < VOCAB_SIZE) {
                memcpy(dst, h_tok_embed.data() + (size_t)id * H_DIM, H_DIM * sizeof(float));
            } else {
                memset(dst, 0, H_DIM * sizeof(float));
            }
        }
        run_both([&](int r) {
            float* dst = (r == 0) ? d_res_r0 : d_res_r1;
            CUDA_CHECK(cudaMemcpyAsync(dst, h_embed_stage, (size_t)R * H_DIM * sizeof(float),
                                       cudaMemcpyHostToDevice, rc[r].stream));
            k_ergo::ergo_rmsnorm_f32_to_bf16_kernel<<<R, 256, 0, rc[r].stream>>>(
                dst, rc[r].layers[0].attn_norm, rc[r].d_x, R, H_DIM, RMS_EPS);
        });
    }

    // Attention sublayer: QKV -> QK-norm + (optional RoPE) + KV scatter -> Attention -> WO -> AllReduce -> ErgoResidual+ffn_norm
    // Verification can span more than 32 rows with a drafter. A large
    // verification window must still use the single-row reduction order.
    static void project(bool is_prefill, cudaStream_t st, const uint16_t* x, const uint16_t* w,
                        uint16_t* bf16, float* f32, int rows, int n, int k, float* scratch) {
        if (is_prefill) {
            sm120::launch_bf16_linear(st, x, w, bf16, f32, rows, n, k, rows > 32, scratch);
        } else {
            sm120::launch_bf16_decode(st, x, w, bf16, f32, rows, n, k, scratch);
        }
    }

    void run_attention_sublayer(
            int r, uint32_t l, uint32_t R, bool is_prefill,
            uint32_t pf_slot, uint32_t pf_start_pos, uint32_t max_pos_hint,
            const int32_t* d_pos, const int32_t* d_row_slot,
            float* d_res_io, const uint16_t* d_attn_in, uint16_t* d_ffn_in_out) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const uint32_t qkv_dim = (HQ_LOCAL + 2u * HKV_LOCAL) * HEAD_DIM;

        // 1. QKV projection
        project(is_prefill, st, d_attn_in, lw.wqkv, ctx.d_qkv, nullptr,
                (int)R, (int)qkv_dim, (int)H_DIM, nullptr);

        // 2. QK RMSNorm + optional GPT-J RoPE + KV scatter
        if (lw.is_local_attn) {
            k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<true><<<dim3(HQ_LOCAL + HKV_LOCAL, R), 128, 0, st>>>(
                ctx.d_qkv, lw.q_norm, lw.k_norm, ctx.d_inv_freq,
                is_prefill ? nullptr : d_pos, is_prefill ? nullptr : d_row_slot,
                pf_start_pos, pf_slot, ctx.d_q,
                ctx.d_k_swa_ptrs[lw.loc_idx], ctx.d_v_swa_ptrs[lw.loc_idx],
                R, HQ_LOCAL, HKV_LOCAL, RMS_EPS);
        } else {
            k_ergo::ergo_qk_norm_rope_kv_scatter_kernel<false><<<dim3(HQ_LOCAL + HKV_LOCAL, R), 128, 0, st>>>(
                ctx.d_qkv, lw.q_norm, lw.k_norm, ctx.d_inv_freq,
                is_prefill ? nullptr : d_pos, is_prefill ? nullptr : d_row_slot,
                pf_start_pos, pf_slot, ctx.d_q,
                ctx.d_k_glob_ptrs[lw.glob_idx], ctx.d_v_glob_ptrs[lw.glob_idx],
                R, HQ_LOCAL, HKV_LOCAL, RMS_EPS,
                ctx.d_page_table, kv_max_pages_per_slot);
        }

        // 3. Attention (FlashAttention prefill for single-slot, FlashDecoding for decode/verify)
        const float scale = attn_scale_for_layer(lw.is_local_attn);
        if (is_prefill) {
            const dim3 grid((R + 63u) / 64u, HQ_LOCAL);
            if (lw.is_local_attn) {
                k_ergo::ergo_flash_attn_prefill_kernel<true><<<grid, 128, 0, st>>>(
                    ctx.d_q, ctx.slots[pf_slot].k_swa[lw.loc_idx], ctx.slots[pf_slot].v_swa[lw.loc_idx],
                    ctx.d_o, R, pf_start_pos, HQ_LOCAL, HKV_LOCAL, LOCAL_WINDOW, scale);
            } else {
                k_ergo::ergo_flash_attn_prefill_kernel<false><<<grid, 128, 0, st>>>(
                    ctx.d_q, ctx.k_glob_pool[lw.glob_idx], ctx.v_glob_pool[lw.glob_idx],
                    ctx.d_o, R, pf_start_pos, HQ_LOCAL, HKV_LOCAL, LOCAL_WINDOW, scale,
                    ctx.d_page_table + (size_t)pf_slot * kv_max_pages_per_slot);
            }
        } else {
            // Decode / verify window (arbitrary slots & positions)
            if (lw.is_local_attn) {
                k_ergo::ergo_attn_decode_swa_kernel<<<dim3(HQ_LOCAL, R), 128, 0, st>>>(
                    ctx.d_q, ctx.d_k_swa_ptrs[lw.loc_idx], ctx.d_v_swa_ptrs[lw.loc_idx],
                    d_pos, d_row_slot, ctx.d_o, R, HQ_LOCAL, HKV_LOCAL, LOCAL_WINDOW, scale);
            } else {
                const uint32_t num_splits = k_ergo::kv_splits_at(max_pos_hint);
                k_ergo::ergo_attn_decode_global_split_kernel<<<dim3(num_splits, HKV_LOCAL, R), 128, 0, st>>>(
                    ctx.d_q, ctx.d_k_glob_ptrs[lw.glob_idx], ctx.d_v_glob_ptrs[lw.glob_idx],
                    d_pos, d_row_slot, ctx.d_attn_part_o, ctx.d_attn_part_m, ctx.d_attn_part_l,
                    ctx.d_o, R, HQ_LOCAL, HKV_LOCAL, num_splits, scale,
                    ctx.d_page_table, kv_max_pages_per_slot);
                if (num_splits > 1u) {
                    k_ergo::ergo_attn_decode_global_reduce_kernel<<<dim3(HQ_LOCAL, R), 128, 0, st>>>(
                        ctx.d_attn_part_o, ctx.d_attn_part_m, ctx.d_attn_part_l,
                        ctx.d_o, R, HQ_LOCAL, num_splits, d_pos);
                }
            }
        }

        // 4. WO projection (FP32 partial) -> NCCL AllReduce -> post_attention_norm + ErgoResidual + ffn_norm
        project(is_prefill, st, ctx.d_o, lw.wo, nullptr, ctx.d_ar_single,
                (int)R, (int)H_DIM, (int)(HQ_LOCAL * HEAD_DIM), nullptr);
        allreduce_f32(r, ctx.d_ar_single, (size_t)R * H_DIM);
        k_ergo::ergo_residual_norm_kernel<false, true, true><<<R, 256, 0, st>>>(
            ctx.d_ar_single, nullptr, nullptr, nullptr,
            lw.post_attn_norm, lw.post_attn_bc, lw.post_attn_rc,
            d_res_io, lw.ffn_norm, d_res_io, d_ffn_in_out, R, H_DIM, RMS_EPS);
    }

    // L0 Dense ReLU^2 FFN sublayer
    void run_dense_ffn_sublayer(int r, uint32_t l, uint32_t R, bool is_prefill, float* d_res_io, const uint16_t* d_ffn_in, uint16_t* d_next_in) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;

        project(is_prefill, st, d_ffn_in, lw.dense_up, ctx.d_dense_mid, nullptr,
                (int)R, (int)DENSE_INTER_L, (int)H_DIM, nullptr);
        const size_t n_mid = (size_t)R * DENSE_INTER_L;
        k_ergo::ergo_relu2_bf16_kernel<<<(n_mid + 255u) / 256u, 256, 0, st>>>(ctx.d_dense_mid, n_mid);
        project(is_prefill, st, ctx.d_dense_mid, lw.dense_down, nullptr, ctx.d_ar_single,
                (int)R, (int)H_DIM, (int)DENSE_INTER_L, nullptr);
        allreduce_f32(r, ctx.d_ar_single, (size_t)R * H_DIM);
        k_ergo::ergo_residual_norm_kernel<false, true, true><<<R, 256, 0, st>>>(
            ctx.d_ar_single, nullptr, nullptr, nullptr,
            lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
            d_res_io, next_w, d_res_io, d_next_in, R, H_DIM, RMS_EPS);
    }

    // Router sublayer: scale_out = ROUTED_SCALE for local layers, 1.0f for remote layers
    void run_router(int r, uint32_t l, uint32_t R, bool is_prefill, const uint16_t* d_ffn_in,
                    uint32_t* d_picks_out, float* d_wts_out, float scale_out) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        project(is_prefill, st, d_ffn_in, lw.gate_w, nullptr, ctx.d_gate_logits,
                (int)R, (int)EXPERTS, (int)H_DIM, ctx.d_bf16_sk);
        k_ergo::ergo_router_top8_kernel<<<R, 256, 0, st>>>(
            ctx.d_gate_logits, lw.router_bias, d_picks_out, d_wts_out, R, EXPERTS, TOPK, scale_out);
    }

    // Shared Expert partial -> writes FP32 partial into d_shared_out [R, H]
    void run_shared_expert_partial(int r, uint32_t l, uint32_t R, bool is_prefill, const uint16_t* d_ffn_in, float* d_shared_out) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        project(is_prefill, st, d_ffn_in, lw.shared_up, ctx.d_shared_mid, nullptr,
                (int)R, (int)SHARED_INTER_L, (int)H_DIM, nullptr);
        const size_t n_mid = (size_t)R * SHARED_INTER_L;
        k_ergo::ergo_relu2_bf16_kernel<<<(n_mid + 255u) / 256u, 256, 0, st>>>(ctx.d_shared_mid, n_mid);
        project(is_prefill, st, ctx.d_shared_mid, lw.shared_down, nullptr, d_shared_out,
                (int)R, (int)H_DIM, (int)SHARED_INTER_L, nullptr);
    }

    // Local MoE sublayer (L1..L_{K-1}) with EP=TP_WORLD + single fused AllReduce for routed + shared!
    void run_local_moe_sublayer(int r, uint32_t l, uint32_t R, bool is_prefill, float* d_res_io, const uint16_t* d_ffn_in, uint16_t* d_next_in) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const uint32_t e_start = (uint32_t)r * E_LOCAL;
        const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;

        // 1. Router (with ROUTED_SCALE = sqrt(8))
        run_router(r, l, R, is_prefill, d_ffn_in, ctx.d_picks, ctx.d_wts, ROUTED_SCALE);

        // 2. Plan local experts [e_start .. e_start + E_LOCAL)
        const bool use_prefill_tc = is_prefill && R > 32u;
        k_ergo::ergo_moe_plan_kernel<<<1, 256, 0, st>>>(
            ctx.d_picks, R, TOPK, e_start, E_LOCAL,
            ctx.d_off, ctx.d_erow, ctx.d_row_k_to_loc,
            ctx.d_active_e, ctx.d_nactive,
            use_prefill_tc ? ctx.d_tiles64 : nullptr,
            use_prefill_tc ? ctx.d_ntiles64 : nullptr);

        // 3. Execute local MXFP4 routed experts (Decode exact BF16 vs Prefill Blackwell MXFP4 TC)
        if (!use_prefill_tc) {
            const uint32_t max_act = std::min<uint32_t>(R * TOPK, E_LOCAL);
            k_ergo::dispatch_ergo_moe_up_decode(
                st, R, max_act,
                d_ffn_in, ctx.d_off, ctx.d_erow, ctx.d_active_e, ctx.d_nactive,
                lw.up_proj, lw.up_proj_scale, ctx.d_mid_bf16, H_DIM, MOE_INTER);
            k_ergo::dispatch_ergo_moe_down_decode(
                st, R, max_act,
                ctx.d_mid_bf16, ctx.d_off, ctx.d_active_e, ctx.d_nactive,
                lw.down_proj, lw.down_proj_scale, ctx.d_eout_bf16, H_DIM, MOE_INTER);
        } else {
            const int total_blks = (int)(R * (H_DIM >> 5));
            sm120::act_quant_fp8_g32<<<(total_blks + 31) / 32, 256, 0, st>>>(
                d_ffn_in, ctx.d_q_fp8, ctx.d_s_fp8, (int)R, (int)H_DIM);
            const uint32_t max_tiles = (R * TOPK + 63u) / 64u + E_LOCAL;
            k_ergo::ergo_moe_up_relu2_quant_prefill_kernel<<<dim3((MOE_INTER + 127u) / 128u, max_tiles), 256, 0, st>>>(
                ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_off, ctx.d_erow, ctx.d_tiles64, ctx.d_ntiles64,
                lw.up_proj, lw.up_proj_scale, ctx.d_q2, ctx.d_s2, H_DIM, MOE_INTER);
            k_ergo::ergo_moe_down_prefill_kernel<<<dim3((H_DIM + 127u) / 128u, max_tiles), 256, 0, st>>>(
                ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_tiles64, ctx.d_ntiles64,
                lw.down_proj, lw.down_proj_scale, ctx.d_eout_bf16, H_DIM, MOE_INTER);
        }

        // 4. Per-expert output RMSNorm + FP32 weighted sum into first half of d_ar_dual
        float* d_routed_part = ctx.d_ar_dual;
        float* d_shared_part = ctx.d_ar_dual + (size_t)R * H_DIM;
        k_ergo::ergo_moe_rmsnorm_combine_kernel<<<R, 256, 0, st>>>(
            ctx.d_eout_bf16, lw.expert_out_norm, ctx.d_picks, ctx.d_wts, ctx.d_row_k_to_loc,
            d_routed_part, R, H_DIM, TOPK, e_start, RMS_EPS);

        // 5. Shared expert partial into second half of d_ar_dual
        run_shared_expert_partial(r, l, R, is_prefill, d_ffn_in, d_shared_part);

        // 6. Single fused NCCL AllReduce for BOTH routed + shared!
        allreduce_f32(r, ctx.d_ar_dual, (size_t)2u * R * H_DIM);

        // 7. Fused shared RMSNorm + add + post_ffn_norm + ErgoResidual + next_norm
        k_ergo::ergo_residual_norm_kernel<true, true, false><<<R, 256, 0, st>>>(
            d_routed_part, nullptr, d_shared_part, lw.shared_out_norm,
            lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
            d_res_io, next_w, d_res_io, d_next_in, R, H_DIM, RMS_EPS);
    }

    // LM Head: X_bf16 [R, H] -> exact FP32 logits [R, VOCAB_SIZE] on host (or GPU0 d_logits_full)
    void run_lm_head(uint32_t R, const uint16_t* d_x_r0, const uint16_t* d_x_r1, float* out_host_logits, bool gather_gpu0) {
        uint64_t t0 = afd_now_ns();
        run_both([&](int r) {
            auto& ctx = rc[r];
            const uint16_t* xin = (r == 0) ? d_x_r0 : d_x_r1;
            if (!gather_gpu0 || R <= 8u) {
                k_afd::dispatch_bf16_lm_head_decode(
                    ctx.stream, xin, ctx.head_w_local, ctx.d_logits_local,
                    R, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
            } else {
                sm120::launch_bf16_linear(
                    ctx.stream, xin, ctx.head_w_local, nullptr, ctx.d_logits_local,
                    (int)R, (int)VOCAB_LOCAL, (int)H_DIM, R > 32u, nullptr);
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });

        if (gather_gpu0) {
            CUDA_CHECK(cudaSetDevice(0));
            auto st0 = rc[0].stream;
            CUDA_CHECK(cudaMemcpy2DAsync(rc[0].d_logits_full, VOCAB_SIZE * 4,
                                         rc[0].d_logits_local, VOCAB_LOCAL * 4,
                                         VOCAB_LOCAL * 4, R, cudaMemcpyDeviceToDevice, st0));
            if (TP_WORLD > 1u) {
                CUDA_CHECK(cudaMemcpy2DAsync(rc[0].d_logits_full + VOCAB_LOCAL, VOCAB_SIZE * 4,
                                             rc[1].d_logits_local, VOCAB_LOCAL * 4,
                                             VOCAB_LOCAL * 4, R, cudaMemcpyDeviceToDevice, st0));
            }
            CUDA_CHECK(cudaStreamSynchronize(st0));
        }

        if (out_host_logits) {
            for (uint32_t r = 0; r < TP_WORLD; ++r) {
                CUDA_CHECK(cudaSetDevice(rc[r].dev_id));
                CUDA_CHECK(cudaMemcpy2D(
                    out_host_logits + (size_t)r * VOCAB_LOCAL, VOCAB_SIZE * sizeof(float),
                    rc[r].d_logits_local, VOCAB_LOCAL * sizeof(float),
                    VOCAB_LOCAL * sizeof(float), R, cudaMemcpyDeviceToHost));
            }
        }
        st_us_lm_head.fetch_add((afd_now_ns() - t0) / 1000ULL, std::memory_order_relaxed);
    }

    // ========================================================================
    // Host-RAM Prefix Cache (Exact cold == warm parity)
    // ========================================================================
    size_t kv_snapshot_elems(uint32_t seq_len) const {
        const size_t swa_e  = (size_t)NUM_LOC_LAYERS * 2u * k_ergo::SWA_RING * HKV_LOCAL * HEAD_DIM;
        const size_t glob_e = (size_t)NUM_GLOB_LAYERS * 2u * seq_len * HKV_LOCAL * HEAD_DIM;
        return swa_e + glob_e;
    }

    void save_prefix_snapshot(uint32_t slot_id, const float* last_logits_opt) {
        const auto& sh = slot_host[slot_id];
        const uint32_t seq_len = (uint32_t)sh.tokens.size();
        if (seq_len < 64u || prefix_bytes_cap == 0) return;

        const size_t elems_per_rank = kv_snapshot_elems(seq_len);
        const uint64_t est_bytes = (uint64_t)TP_WORLD * elems_per_rank * sizeof(uint16_t)
                                 + (last_logits_opt ? (uint64_t)VOCAB_SIZE * sizeof(float) : 0ULL)
                                 + (uint64_t)sh.taps_prefill.size() * sizeof(uint16_t);
        if (est_bytes > prefix_bytes_cap) {
            if (!prefix_cap_warned.exchange(true, std::memory_order_relaxed)) {
                fprintf(stderr,
                        "[ergo_afd] WARNING: skipping prefix cache snapshot for seq_len=%u "
                        "(est=%.2f GiB > prefix_bytes_cap=%.2f GiB); set AFD_PREFIX_CACHE_GIB to increase.\n",
                        seq_len,
                        est_bytes / double(1ULL << 30),
                        prefix_bytes_cap / double(1ULL << 30));
            }
            return;
        }

        ErgoPrefixEntry ent{};
        ent.tokens = sh.tokens;
        ent.seq_len = seq_len;
        ent.ring_hi = std::max(sh.ring_hi, seq_len);
        ent.bytes = est_bytes;
        if (last_logits_opt) {
            ent.has_last_logits = true;
            ent.last_logits.assign(last_logits_opt, last_logits_opt + VOCAB_SIZE);
        }
        if (sh.taps_prefill_rows > 0 && sh.taps_prefill_end_pos == seq_len) {
            ent.taps_prefill = sh.taps_prefill;
            ent.taps_rows = sh.taps_prefill_rows;
        }

        const size_t swa_blk = (size_t)k_ergo::SWA_RING * HKV_LOCAL * HEAD_DIM;
        const size_t tok_elems = (size_t)HKV_LOCAL * HEAD_DIM;
        const int32_t* pt_row = h_page_table.data() + (size_t)slot_id * kv_max_pages_per_slot;
        run_both([&](int r) {
            ent.kv_rank[r].resize(elems_per_rank);
            uint16_t* dst = ent.kv_rank[r].data();
            auto& sl = rc[r].slots[slot_id];
            for (uint32_t i = 0; i < NUM_LOC_LAYERS; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(dst, sl.k_swa[i], swa_blk * 2, cudaMemcpyDeviceToHost, rc[r].copy_stream));
                dst += swa_blk;
                CUDA_CHECK(cudaMemcpyAsync(dst, sl.v_swa[i], swa_blk * 2, cudaMemcpyDeviceToHost, rc[r].copy_stream));
                dst += swa_blk;
            }
            for (uint32_t i = 0; i < NUM_GLOB_LAYERS; ++i) {
                for (uint32_t p0 = 0; p0 < seq_len; p0 += k_ergo::KV_PAGE_SIZE) {
                    const uint32_t pn = std::min<uint32_t>(k_ergo::KV_PAGE_SIZE, seq_len - p0);
                    const uint32_t phys_pg = (uint32_t)pt_row[p0 >> k_ergo::KV_PAGE_SHIFT];
                    const size_t phys_off = ((size_t)phys_pg << k_ergo::KV_PAGE_SHIFT) * tok_elems;
                    CUDA_CHECK(cudaMemcpyAsync(dst, rc[r].k_glob_pool[i] + phys_off,
                                               (size_t)pn * tok_elems * 2, cudaMemcpyDeviceToHost, rc[r].copy_stream));
                    dst += (size_t)pn * tok_elems;
                }
                for (uint32_t p0 = 0; p0 < seq_len; p0 += k_ergo::KV_PAGE_SIZE) {
                    const uint32_t pn = std::min<uint32_t>(k_ergo::KV_PAGE_SIZE, seq_len - p0);
                    const uint32_t phys_pg = (uint32_t)pt_row[p0 >> k_ergo::KV_PAGE_SHIFT];
                    const size_t phys_off = ((size_t)phys_pg << k_ergo::KV_PAGE_SHIFT) * tok_elems;
                    CUDA_CHECK(cudaMemcpyAsync(dst, rc[r].v_glob_pool[i] + phys_off,
                                               (size_t)pn * tok_elems * 2, cudaMemcpyDeviceToHost, rc[r].copy_stream));
                    dst += (size_t)pn * tok_elems;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(rc[r].copy_stream));
        });

        std::lock_guard<std::mutex> lk(prefix_mu);
        ent.id = prefix_next_id++;
        while (prefix_bytes_used + ent.bytes > prefix_bytes_cap && !prefix_lru.empty()) {
            prefix_bytes_used -= prefix_lru.back().bytes;
            prefix_lru.pop_back();
        }
        prefix_bytes_used += ent.bytes;
        prefix_lru.push_front(std::move(ent));
    }

    hybridafd::PrefixMatchResult try_restore_prefix(
            uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
            float* out_last_logits) {
        std::lock_guard<std::mutex> lk(prefix_mu);
        hybridafd::PrefixMatchResult best{};
        auto best_it = prefix_lru.end();

        int idx = 0;
        for (auto it = prefix_lru.begin(); it != prefix_lru.end(); ++it, ++idx) {
            uint32_t lcp = hybridafd::common_prefix_len_u32(ids, total_len, it->tokens.data(), it->seq_len);
            hybridafd::PrefixEntryMeta meta{};
            meta.seq_len = it->seq_len;
            meta.upper_win_valid_rows = it->seq_len;
            meta.lower_only = false;
            meta.has_last_logits = it->has_last_logits;
            meta.ring_hi = it->ring_hi;
            auto cand = hybridafd::evaluate_prefix_candidate(
                meta, lcp, total_len, k_ergo::SWA_RING, LOCAL_WINDOW, 0u, 64u);
            cand.entry_index = idx;
            if (hybridafd::prefix_match_better(cand, best)) {
                best = cand;
                best_it = it;
            }
        }
        if (!best.matched || best_it == prefix_lru.end()) return best;

        // Move matched entry to MRU front
        prefix_lru.splice(prefix_lru.begin(), prefix_lru, best_it);
        const auto& ent = prefix_lru.front();

        ensure_slot_pages(slot_id, std::max(best.cached_len, total_len));
        const size_t swa_blk = (size_t)k_ergo::SWA_RING * HKV_LOCAL * HEAD_DIM;
        const size_t tok_elems = (size_t)HKV_LOCAL * HEAD_DIM;
        const size_t ent_glob_blk = (size_t)ent.seq_len * tok_elems;
        const int32_t* pt_row = h_page_table.data() + (size_t)slot_id * kv_max_pages_per_slot;
        run_both([&](int r) {
            const uint16_t* src = ent.kv_rank[r].data();
            auto& sl = rc[r].slots[slot_id];
            for (uint32_t i = 0; i < NUM_LOC_LAYERS; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(sl.k_swa[i], src, swa_blk * 2, cudaMemcpyHostToDevice, rc[r].copy_stream));
                src += swa_blk;
                CUDA_CHECK(cudaMemcpyAsync(sl.v_swa[i], src, swa_blk * 2, cudaMemcpyHostToDevice, rc[r].copy_stream));
                src += swa_blk;
            }
            for (uint32_t i = 0; i < NUM_GLOB_LAYERS; ++i) {
                const uint16_t* k_src = src;
                const uint16_t* v_src = src + ent_glob_blk;
                for (uint32_t p0 = 0; p0 < best.cached_len; p0 += k_ergo::KV_PAGE_SIZE) {
                    const uint32_t pn = std::min<uint32_t>(k_ergo::KV_PAGE_SIZE, best.cached_len - p0);
                    const uint32_t phys_pg = (uint32_t)pt_row[p0 >> k_ergo::KV_PAGE_SHIFT];
                    const size_t phys_off = ((size_t)phys_pg << k_ergo::KV_PAGE_SHIFT) * tok_elems;
                    CUDA_CHECK(cudaMemcpyAsync(rc[r].k_glob_pool[i] + phys_off, k_src + (size_t)p0 * tok_elems,
                                               (size_t)pn * tok_elems * 2, cudaMemcpyHostToDevice, rc[r].copy_stream));
                    CUDA_CHECK(cudaMemcpyAsync(rc[r].v_glob_pool[i] + phys_off, v_src + (size_t)p0 * tok_elems,
                                               (size_t)pn * tok_elems * 2, cudaMemcpyHostToDevice, rc[r].copy_stream));
                }
                src += 2u * ent_glob_blk;
            }
            CUDA_CHECK(cudaStreamSynchronize(rc[r].copy_stream));
        });

        auto& sh = slot_host[slot_id];
        sh.tokens.assign(ids, ids + best.cached_len);
        sh.ring_hi = std::max(ent.ring_hi, best.cached_len);
        sh.dspark_run = {};
        if (best.return_exact_logits && ent.has_last_logits && out_last_logits) {
            memcpy(out_last_logits, ent.last_logits.data(), VOCAB_SIZE * sizeof(float));
        }
        if (best.return_exact_logits && ent.taps_rows > 0) {
            sh.taps_prefill = ent.taps_prefill;
            sh.taps_prefill_rows = ent.taps_rows;
            sh.taps_prefill_end_pos = total_len;
        } else {
            sh.taps_prefill_rows = 0;
            sh.taps_prefill_end_pos = 0;
        }
        return best;
    }

    void flush_pending_mac_reset_stats() {
        if (has_remote_mac && pending_mac_reset_stats.exchange(false, std::memory_order_acq_rel)) {
            mac.reset_stats();
        }
    }

    // ========================================================================
    // Prefill (Single Prompt + Batched Short Prompts)
    // ========================================================================
    int prefill(uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
        if (slot_id >= max_slots || !ids || total_len == 0 || total_len > max_context) return -1;
        flush_pending_mac_reset_stats();
        st_prefill_calls.fetch_add(1, std::memory_order_relaxed);

        auto& sh = slot_host[slot_id];
        auto pm = try_restore_prefix(slot_id, ids, total_len, out_last_logits);
        uint32_t start_pos = pm.matched ? pm.cached_len : 0u;
        if (out_resumed_len) *out_resumed_len = start_pos;

        if (pm.return_exact_logits) {
            if (out_taps_rows) *out_taps_rows = sh.taps_prefill_rows;
            return 0;
        }
        if (!pm.matched) {
            release_slot_pages(slot_id, 0u);
            sh.tokens.clear();
            sh.ring_hi = 0;
            sh.dspark_run = {};
            sh.taps_prefill_rows = 0;
            sh.taps_prefill_end_pos = 0;
        }
        ensure_slot_pages(slot_id, total_len);

        // Capture last <= 128 tokens' DSpark taps across chunks
        const uint32_t tap_keep = std::min<uint32_t>(total_len - start_pos, 128u);
        const uint32_t tap_global_beg = total_len - tap_keep;
        sh.taps_prefill.resize((size_t)tap_keep * ERGO_DSPARK_TAPS * H_DIM);
        sh.taps_prefill_rows = tap_keep;
        sh.taps_prefill_end_pos = total_len;

        for (uint32_t c0 = start_pos; c0 < total_len; c0 += ERGO_PREFILL_CHUNK) {
            const uint32_t cn = std::min<uint32_t>(ERGO_PREFILL_CHUNK, total_len - c0);
            const bool is_last_chunk = (c0 + cn == total_len);

            // Embed + L0 attn_norm
            embed_tokens_f32(ids + c0, cn, rc[0].d_res, rc[TP_WORLD > 1u ? 1 : 0].d_res);

            // Lower local layers: L0..L_{K-1}
            uint64_t t_low = afd_now_ns();
            run_both([&](int r) {
                auto& ctx = rc[r];
                for (uint32_t l = 0; l < K; ++l) {
                    const int ti = dspark_tap_index(l);
                    if (ti >= 0 && cfg.use_dspark) {
                        k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, cn), 256, 0, ctx.stream>>>(
                            ctx.d_res, ctx.d_taps_pf, cn, H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                    }
                    run_attention_sublayer(r, l, cn, true, slot_id, c0, c0 + cn, nullptr, nullptr,
                                           ctx.d_res, ctx.d_x, ctx.d_x);
                    if (!spec.is_moe_layer(l)) {
                        run_dense_ffn_sublayer(r, l, cn, true, ctx.d_res, ctx.d_x, ctx.d_x);
                    } else {
                        run_local_moe_sublayer(r, l, cn, true, ctx.d_res, ctx.d_x, ctx.d_x);
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            });
            st_us_pf_lower.fetch_add((afd_now_ns() - t_low) / 1000ULL, std::memory_order_relaxed);

            // Upper remote layers: L_K..L63
            // Use full-duplex 2-MB cross-layer pipelined prefill when cn >= 128 && has_remote_mac
            // so 10GbE TX/RX overlaps with Mac MMA64 GPU execution AND RTX Attention/Shared!
            const bool pf_pp = has_remote_mac && (K < NUM_LAYERS) && (cn >= 128u);
            if (!pf_pp) {
                for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                    uint64_t t_ur = afd_now_ns();
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        const int ti = dspark_tap_index(l);
                        if (ti >= 0 && cfg.use_dspark) {
                            k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, cn), 256, 0, ctx.stream>>>(
                                ctx.d_res, ctx.d_taps_pf, cn, H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                        }
                        run_attention_sublayer(r, l, cn, true, slot_id, c0, c0 + cn, nullptr, nullptr,
                                               ctx.d_res, ctx.d_x, ctx.d_x);
                        run_router(r, l, cn, true, ctx.d_x, ctx.d_picks, ctx.d_wts, 1.0f);
                        if (r == 0) {
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_ids[0], ctx.d_picks, (size_t)cn * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_wts[0], ctx.d_wts,   (size_t)cn * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_x[0],   ctx.d_x,     (size_t)cn * H_DIM * 2, cudaMemcpyDeviceToHost, ctx.stream));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                    });
                    st_us_pf_upper_rtx.fetch_add((afd_now_ns() - t_ur) / 1000ULL, std::memory_order_relaxed);

                    uint64_t t_rpc = afd_now_ns();
                    AfdMacClient::PendingRpc pend{};
                    if (has_remote_mac) {
                        pend = mac.send_moe(0, (uint16_t)l, cn, h_wire_ids[0], h_wire_wts[0], h_wire_x[0], true);
                    }

                    uint64_t t_sh0 = afd_now_ns();
                    run_both([&](int r) {
                        run_shared_expert_partial(r, l, cn, true, rc[r].d_x, rc[r].d_ar_single);
                        allreduce_f32(r, rc[r].d_ar_single, (size_t)cn * H_DIM);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    uint64_t us_sh = (afd_now_ns() - t_sh0) / 1000ULL;

                    if (has_remote_mac) {
                        mac.recv_moe(pend, h_wire_y[0]);
                    } else {
                        memset(h_wire_y[0], 0, (size_t)cn * H_DIM * sizeof(uint16_t));
                    }
                    uint64_t us_rpc = (afd_now_ns() - t_rpc) / 1000ULL;
                    st_us_pf_mac_rpc.fetch_add(us_rpc, std::memory_order_relaxed);
                    st_us_overlap_saved.fetch_add(std::min(us_sh, us_rpc), std::memory_order_relaxed);

                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        const auto& lw = ctx.layers[l];
                        const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_routed_bf16, h_wire_y[0], (size_t)cn * H_DIM * 2,
                                                   cudaMemcpyHostToDevice, ctx.stream));
                        k_ergo::ergo_residual_norm_kernel<true, false, false><<<cn, 256, 0, ctx.stream>>>(
                            nullptr, ctx.d_routed_bf16, ctx.d_ar_single, lw.shared_out_norm,
                            lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
                            ctx.d_res, next_w, ctx.d_res, ctx.d_x, cn, H_DIM, RMS_EPS);
                        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                    });
                }
            } else {
                // Full-duplex 2-MB cross-layer pipelined prefill (zero extra VRAM: slices d_res/d_x/d_ar_dual in place!)
                const uint32_t m_cnt[2] = { cn / 2u, cn - (cn / 2u) };
                const uint32_t m_off[2] = { 0u, m_cnt[0] };
                auto pf_attn_send = [&](uint32_t l, int b) -> AfdMacClient::PendingRpc {
                    const uint32_t n_b = m_cnt[b];
                    const uint32_t o_b = m_off[b];
                    uint64_t t_ur = afd_now_ns();
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        float* res_b = ctx.d_res + (size_t)o_b * H_DIM;
                        uint16_t* x_b = ctx.d_x + (size_t)o_b * H_DIM;
                        const int ti = dspark_tap_index(l);
                        if (ti >= 0 && cfg.use_dspark) {
                            k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, n_b), 256, 0, ctx.stream>>>(
                                res_b, ctx.d_taps_pf + (size_t)o_b * ERGO_DSPARK_TAPS * H_DIM,
                                n_b, H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                        }
                        run_attention_sublayer(r, l, n_b, true, slot_id, c0 + o_b, c0 + o_b + n_b, nullptr, nullptr,
                                               res_b, x_b, x_b);
                        run_router(r, l, n_b, true, x_b, ctx.d_picks, ctx.d_wts, 1.0f);
                        if (r == 0) {
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_ids[b], ctx.d_picks, (size_t)n_b * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_wts[b], ctx.d_wts,   (size_t)n_b * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                            CUDA_CHECK(cudaMemcpyAsync(h_wire_x[b],   x_b,         (size_t)n_b * H_DIM * 2, cudaMemcpyDeviceToHost, ctx.stream));
                        }
                        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                    });
                    st_us_pf_upper_rtx.fetch_add((afd_now_ns() - t_ur) / 1000ULL, std::memory_order_relaxed);
                    return mac.send_moe((uint32_t)b, (uint16_t)l, n_b, h_wire_ids[b], h_wire_wts[b], h_wire_x[b], true);
                };
                auto pf_enqueue_both_shared = [&](uint32_t l) {
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        run_shared_expert_partial(r, l, m_cnt[0], true, ctx.d_x, ctx.d_ar_dual);
                        allreduce_f32(r, ctx.d_ar_dual, (size_t)m_cnt[0] * H_DIM);
                        run_shared_expert_partial(r, l, m_cnt[1], true, ctx.d_x + (size_t)m_off[1] * H_DIM,
                                                  ctx.d_ar_dual + (size_t)m_off[1] * H_DIM);
                        allreduce_f32(r, ctx.d_ar_dual + (size_t)m_off[1] * H_DIM, (size_t)m_cnt[1] * H_DIM);
                    });
                };
                auto pf_enqueue_finalize = [&](uint32_t l, int b) {
                    const uint32_t n_b = m_cnt[b];
                    const uint32_t o_b = m_off[b];
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        const auto& lw = ctx.layers[l];
                        const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;
                        uint16_t* rt_b = ctx.d_routed_bf16 + (size_t)o_b * H_DIM;
                        float* sh_b = ctx.d_ar_dual + (size_t)o_b * H_DIM;
                        float* res_b = ctx.d_res + (size_t)o_b * H_DIM;
                        uint16_t* x_b = ctx.d_x + (size_t)o_b * H_DIM;
                        CUDA_CHECK(cudaMemcpyAsync(rt_b, h_wire_y[b], (size_t)n_b * H_DIM * 2,
                                                   cudaMemcpyHostToDevice, ctx.stream));
                        k_ergo::ergo_residual_norm_kernel<true, false, false><<<n_b, 256, 0, ctx.stream>>>(
                            nullptr, rt_b, sh_b, lw.shared_out_norm,
                            lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
                            res_b, next_w, res_b, x_b, n_b, H_DIM, RMS_EPS);
                    });
                };

                uint64_t t_pf_all = afd_now_ns();
                AfdMacClient::PendingRpc pend[2];
                pend[0] = pf_attn_send(K, 0);
                pend[1] = pf_attn_send(K, 1);
                pf_enqueue_both_shared(K);
                for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                    AfdMacClient::PendingRpc next_p0{};
                    mac.recv_moe(pend[0], h_wire_y[0]);
                    pf_enqueue_finalize(l, 0);
                    if (l + 1u < NUM_LAYERS) {
                        next_p0 = pf_attn_send(l + 1u, 0);
                    }
                    mac.recv_moe(pend[1], h_wire_y[1]);
                    pf_enqueue_finalize(l, 1);
                    if (l + 1u < NUM_LAYERS) {
                        pend[0] = next_p0;
                        pend[1] = pf_attn_send(l + 1u, 1);
                        pf_enqueue_both_shared(l + 1u);
                    }
                }
                run_both([&](int r) { CUDA_CHECK(cudaStreamSynchronize(rc[r].stream)); });
                st_us_pf_mac_rpc.fetch_add((afd_now_ns() - t_pf_all) / 1000ULL, std::memory_order_relaxed);
            }

            // Copy overlapping DSpark taps from this chunk to host
            if (cfg.use_dspark && c0 + cn > tap_global_beg) {
                const uint32_t ov_beg = std::max(c0, tap_global_beg);
                const uint32_t ov_cnt = (c0 + cn) - ov_beg;
                const uint32_t src_row = ov_beg - c0;
                const uint32_t dst_row = ov_beg - tap_global_beg;
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpy(
                    sh.taps_prefill.data() + (size_t)dst_row * ERGO_DSPARK_TAPS * H_DIM,
                    rc[0].d_taps_pf + (size_t)src_row * ERGO_DSPARK_TAPS * H_DIM,
                    (size_t)ov_cnt * ERGO_DSPARK_TAPS * H_DIM * sizeof(uint16_t),
                    cudaMemcpyDeviceToHost));
            }

            // Final token LM head on last chunk
            if (is_last_chunk && out_last_logits) {
                const uint16_t* last_r0 = rc[0].d_x + (size_t)(cn - 1u) * H_DIM;
                const uint16_t* last_r1 = (TP_WORLD > 1u) ? (rc[1].d_x + (size_t)(cn - 1u) * H_DIM) : last_r0;
                run_lm_head(1u, last_r0, last_r1, out_last_logits, false);
            }
        }

        sh.tokens.assign(ids, ids + total_len);
        sh.ring_hi = std::max(sh.ring_hi, total_len);
        if (out_taps_rows) *out_taps_rows = sh.taps_prefill_rows;

        save_prefix_snapshot(slot_id, out_last_logits);
        return 0;
    }

    int prefill_many(const uint32_t* slot_ids, const uint32_t* const* ids_ptrs,
                     const uint32_t* lens, uint32_t n_prompts, float* out_last_logits) {
        if (n_prompts == 0) return 0;
        uint32_t total = 0;
        for (uint32_t i = 0; i < n_prompts; ++i) total += lens[i];
        if (total > ERGO_MAX_DEC_ROWS) return 1; // caller falls back to per-prompt prefill

        // Check if any prompt would hit prefix cache
        {
            std::lock_guard<std::mutex> lk(prefix_mu);
            for (uint32_t i = 0; i < n_prompts; ++i) {
                for (const auto& ent : prefix_lru) {
                    uint32_t lcp = hybridafd::common_prefix_len_u32(ids_ptrs[i], lens[i], ent.tokens.data(), ent.seq_len);
                    if (lcp >= 64u) return 1;
                }
            }
        }

        std::vector<AfdSegIn> segs(n_prompts);
        for (uint32_t i = 0; i < n_prompts; ++i) {
            if (slot_ids[i] >= max_slots) return -1;
            release_slot_pages(slot_ids[i], 0u);
            slot_host[slot_ids[i]].tokens.clear();
            slot_host[slot_ids[i]].ring_hi = 0;
            slot_host[slot_ids[i]].dspark_run = {};
            segs[i] = {};
            segs[i].slot_id = slot_ids[i];
            segs[i].pos_start = 0;
            segs[i].n_tokens = lens[i];
            segs[i].rewind_kept = 0xFFFFFFFFu;
            segs[i].tokens = ids_ptrs[i];
        }

        std::vector<float> all_logits((size_t)total * VOCAB_SIZE);
        int rc_w = window(segs.data(), n_prompts, all_logits.data());
        if (rc_w != 0) return rc_w;

        uint32_t off = 0;
        for (uint32_t i = 0; i < n_prompts; ++i) {
            const uint32_t last_row = off + lens[i] - 1u;
            if (out_last_logits) {
                memcpy(out_last_logits + (size_t)i * VOCAB_SIZE,
                       all_logits.data() + (size_t)last_row * VOCAB_SIZE,
                       VOCAB_SIZE * sizeof(float));
            }
            slot_host[slot_ids[i]].tokens.assign(ids_ptrs[i], ids_ptrs[i] + lens[i]);
            slot_host[slot_ids[i]].ring_hi = lens[i];
            off += lens[i];
        }
        return 0;
    }

    // ========================================================================
    // Decode / Verify Window (with 100% Shared-Expert + 2-MB Ping-Pong Overlap!)
    // ========================================================================
    int window(const AfdSegIn* segs, uint32_t n_segs, float* out_logits) {
        if (!segs || n_segs == 0) return -1;
        uint32_t total_rows = 0;
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < n_segs; ++i) {
            if (segs[i].slot_id >= max_slots) return -1;
            if (segs[i].rewind_kept != 0xFFFFFFFFu) {
                slot_keep(segs[i].slot_id, segs[i].rewind_base, segs[i].rewind_kept);
            }
            total_rows += segs[i].n_tokens;
            if (segs[i].n_tokens > 0) {
                const uint32_t end_pos = segs[i].pos_start + segs[i].n_tokens;
                max_pos = std::max(max_pos, end_pos - 1u);
                ensure_slot_pages(segs[i].slot_id, end_pos);
            }
        }
        if (total_rows == 0 || total_rows > ERGO_MAX_DEC_ROWS || max_pos >= max_context) return -1;

        flush_pending_mac_reset_stats();
        st_window_calls.fetch_add(1, std::memory_order_relaxed);
        st_window_rows.fetch_add(total_rows, std::memory_order_relaxed);
        st_window_row_buckets[afd_window_row_bucket(total_rows)].fetch_add(1, std::memory_order_relaxed);

        // Flatten segment metadata
        std::vector<uint32_t> h_ids(total_rows);
        std::vector<int32_t>  h_pos(total_rows), h_slot(total_rows);
        uint32_t row_cur = 0;
        for (uint32_t i = 0; i < n_segs; ++i) {
            auto& sh = slot_host[segs[i].slot_id];
            for (uint32_t t = 0; t < segs[i].n_tokens; ++t) {
                h_ids[row_cur]  = segs[i].tokens[t];
                h_pos[row_cur]  = (int32_t)(segs[i].pos_start + t);
                h_slot[row_cur] = (int32_t)segs[i].slot_id;
                ++row_cur;
            }
            sh.ring_hi = std::max(sh.ring_hi, segs[i].pos_start + segs[i].n_tokens);
        }

        // Upload metadata & embeddings
        run_both([&](int r) {
            CUDA_CHECK(cudaMemcpyAsync(rc[r].d_pos, h_pos.data(), total_rows * 4, cudaMemcpyHostToDevice, rc[r].stream));
            CUDA_CHECK(cudaMemcpyAsync(rc[r].d_row_slot, h_slot.data(), total_rows * 4, cudaMemcpyHostToDevice, rc[r].stream));
        });
        embed_tokens_f32(h_ids.data(), total_rows, rc[0].d_res, rc[TP_WORLD > 1u ? 1 : 0].d_res);

        // 1. Lower local layers L0..L_{K-1}
        uint64_t t_low = afd_now_ns();
        run_both([&](int r) {
            auto& ctx = rc[r];
            for (uint32_t l = 0; l < K; ++l) {
                const int ti = dspark_tap_index(l);
                if (ti >= 0 && cfg.use_dspark) {
                    k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, total_rows), 256, 0, ctx.stream>>>(
                        ctx.d_res, ctx.d_taps_win, total_rows, H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                }
                run_attention_sublayer(r, l, total_rows, false, 0, 0, max_pos, ctx.d_pos, ctx.d_row_slot,
                                       ctx.d_res, ctx.d_x, ctx.d_x);
                if (!spec.is_moe_layer(l)) {
                    run_dense_ffn_sublayer(r, l, total_rows, false, ctx.d_res, ctx.d_x, ctx.d_x);
                } else {
                    run_local_moe_sublayer(r, l, total_rows, false, ctx.d_res, ctx.d_x, ctx.d_x);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });
        st_us_l0_to_k.fetch_add((afd_now_ns() - t_low) / 1000ULL, std::memory_order_relaxed);

        // 2. Upper remote layers L_K..L63 (single-MB shared overlap OR 2-MB ping-pong!)
        const uint32_t cur_pp  = rt_pingpong.load(std::memory_order_relaxed);
        const uint32_t cur_ipp = rt_intra_pingpong.load(std::memory_order_relaxed);
        const bool want_pp = (K < NUM_LAYERS) && has_remote_mac &&
                             ((cur_pp && n_segs >= 2u) || (cur_ipp && total_rows >= 4u));
        uint64_t t_up0 = afd_now_ns();

        if (!want_pp) {
            for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                uint64_t t_rtx0 = afd_now_ns();
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    const int ti = dspark_tap_index(l);
                    if (ti >= 0 && cfg.use_dspark) {
                        k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, total_rows), 256, 0, ctx.stream>>>(
                            ctx.d_res, ctx.d_taps_win, total_rows, H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                    }
                    run_attention_sublayer(r, l, total_rows, false, 0, 0, max_pos, ctx.d_pos, ctx.d_row_slot,
                                           ctx.d_res, ctx.d_x, ctx.d_x);
                    run_router(r, l, total_rows, false, ctx.d_x, ctx.d_picks, ctx.d_wts, 1.0f);
                    if (r == 0) {
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_ids[0], ctx.d_picks, (size_t)total_rows * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_wts[0], ctx.d_wts,   (size_t)total_rows * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_x[0],   ctx.d_x,     (size_t)total_rows * H_DIM * 2, cudaMemcpyDeviceToHost, ctx.stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                });
                st_us_rtx_upper_only.fetch_add((afd_now_ns() - t_rtx0) / 1000ULL, std::memory_order_relaxed);

                uint64_t t_rpc0 = afd_now_ns();
                AfdMacClient::PendingRpc pend{};
                if (has_remote_mac) {
                    pend = mac.send_moe(0, (uint16_t)l, total_rows, h_wire_ids[0], h_wire_wts[0], h_wire_x[0], false);
                }

                uint64_t t_sh0 = afd_now_ns();
                run_both([&](int r) {
                    run_shared_expert_partial(r, l, total_rows, false, rc[r].d_x, rc[r].d_ar_single);
                    allreduce_f32(r, rc[r].d_ar_single, (size_t)total_rows * H_DIM);
                    // Diagnostic replay of the asynchronous 0.3 boundary. Shared timing measures enqueue only.
                });
                uint64_t us_sh = (afd_now_ns() - t_sh0) / 1000ULL;
                st_us_coord_shared_expert.fetch_add(us_sh, std::memory_order_relaxed);

                if (has_remote_mac) {
                    mac.recv_moe(pend, h_wire_y[0]);
                } else {
                    memset(h_wire_y[0], 0, (size_t)total_rows * H_DIM * sizeof(uint16_t));
                }
                uint64_t us_rpc = (afd_now_ns() - t_rpc0) / 1000ULL;
                st_us_overlap_saved.fetch_add(std::min(us_sh, us_rpc), std::memory_order_relaxed);

                run_both([&](int r) {
                    auto& ctx = rc[r];
                    const auto& lw = ctx.layers[l];
                    const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_routed_bf16, h_wire_y[0], (size_t)total_rows * H_DIM * 2,
                                               cudaMemcpyHostToDevice, ctx.stream));
                    k_ergo::ergo_residual_norm_kernel<true, false, false><<<total_rows, 256, 0, ctx.stream>>>(
                        nullptr, ctx.d_routed_bf16, ctx.d_ar_single, lw.shared_out_norm,
                        lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
                        ctx.d_res, next_w, ctx.d_res, ctx.d_x, total_rows, H_DIM, RMS_EPS);
                    if (l + 1u == NUM_LAYERS) {
                        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                    }
                });
            }
        } else {
            // 2-Microbatch Ping-Pong across L_K..L63!
            st_pingpong_calls.fetch_add(1, std::memory_order_relaxed);
            uint32_t r0_cnt = total_rows / 2u;
            if (n_segs >= 2u) {
                uint32_t acc = 0, best_diff = total_rows;
                for (uint32_t i = 0; i + 1u < n_segs; ++i) {
                    acc += segs[i].n_tokens;
                    uint32_t diff = (acc * 2u > total_rows) ? (acc * 2u - total_rows) : (total_rows - acc * 2u);
                    if (diff < best_diff) { best_diff = diff; r0_cnt = acc; }
                }
            }
            const uint32_t mb_off[2] = { 0u, r0_cnt };
            const uint32_t mb_cnt[2] = { r0_cnt, total_rows - r0_cnt };

            // Split state into mb[0] and mb[1]
            run_both([&](int r) {
                auto& ctx = rc[r];
                for (int b = 0; b < 2; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync(ctx.mb[b].d_res, ctx.d_res + (size_t)mb_off[b] * H_DIM,
                                               (size_t)mb_cnt[b] * H_DIM * 4, cudaMemcpyDeviceToDevice, ctx.stream));
                    CUDA_CHECK(cudaMemcpyAsync(ctx.mb[b].d_x, ctx.d_x + (size_t)mb_off[b] * H_DIM,
                                               (size_t)mb_cnt[b] * H_DIM * 2, cudaMemcpyDeviceToDevice, ctx.stream));
                    CUDA_CHECK(cudaMemcpyAsync(ctx.mb[b].d_pos, ctx.d_pos + mb_off[b],
                                               mb_cnt[b] * 4, cudaMemcpyDeviceToDevice, ctx.stream));
                    CUDA_CHECK(cudaMemcpyAsync(ctx.mb[b].d_row_slot, ctx.d_row_slot + mb_off[b],
                                               mb_cnt[b] * 4, cudaMemcpyDeviceToDevice, ctx.stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            });

            // Cross-Layer Pipelined 2-Microbatch Ping-Pong across L_K..L63!
            // While MB1(layer l) executes on Mac, RTX immediately runs MB0(layer l+1) Attn+Router+Send
            // so ~100% of RTX upper-layer compute overlaps with Mac MoE execution!
            auto launch_mb_attn_send = [&](uint32_t l, int b) -> AfdMacClient::PendingRpc {
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    const int ti = dspark_tap_index(l);
                    if (ti >= 0 && cfg.use_dspark) {
                        k_ergo::ergo_tap_residual_bf16_kernel<<<dim3((H_DIM + 255u) / 256u, mb_cnt[b]), 256, 0, ctx.stream>>>(
                            ctx.mb[b].d_res, ctx.mb[b].d_taps, mb_cnt[b], H_DIM, (uint32_t)ti, ERGO_DSPARK_TAPS);
                    }
                    run_attention_sublayer(r, l, mb_cnt[b], false, 0, 0, max_pos, ctx.mb[b].d_pos, ctx.mb[b].d_row_slot,
                                           ctx.mb[b].d_res, ctx.mb[b].d_x, ctx.mb[b].d_ffn_in);
                    run_router(r, l, mb_cnt[b], false, ctx.mb[b].d_ffn_in, ctx.mb[b].d_picks, ctx.mb[b].d_wts, 1.0f);
                    if (r == 0) {
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_ids[b], ctx.mb[b].d_picks, (size_t)mb_cnt[b] * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_wts[b], ctx.mb[b].d_wts,   (size_t)mb_cnt[b] * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_wire_x[b],   ctx.mb[b].d_ffn_in,(size_t)mb_cnt[b] * H_DIM * 2, cudaMemcpyDeviceToHost, ctx.stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                });
                return mac.send_moe((uint32_t)b, (uint16_t)l, mb_cnt[b], h_wire_ids[b], h_wire_wts[b], h_wire_x[b], false);
            };
            auto enqueue_both_shared = [&](uint32_t l) {
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    run_shared_expert_partial(r, l, mb_cnt[0], false, ctx.mb[0].d_ffn_in, ctx.mb[0].d_shared_f32);
                    allreduce_f32(r, ctx.mb[0].d_shared_f32, (size_t)mb_cnt[0] * H_DIM);
                    run_shared_expert_partial(r, l, mb_cnt[1], false, ctx.mb[1].d_ffn_in, ctx.mb[1].d_shared_f32);
                    allreduce_f32(r, ctx.mb[1].d_shared_f32, (size_t)mb_cnt[1] * H_DIM);
                    // Diagnostic replay of the asynchronous 0.3 boundary. Shared timing measures enqueue only.
                });
            };
            auto enqueue_mb_finalize = [&](uint32_t l, int b) {
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    const auto& lw = ctx.layers[l];
                    const float* next_w = (l + 1u < NUM_LAYERS) ? ctx.layers[l + 1u].attn_norm : ctx.final_norm;
                    CUDA_CHECK(cudaMemcpyAsync(ctx.mb[b].d_routed_bf16, h_wire_y[b], (size_t)mb_cnt[b] * H_DIM * 2,
                                               cudaMemcpyHostToDevice, ctx.stream));
                    k_ergo::ergo_residual_norm_kernel<true, false, false><<<mb_cnt[b], 256, 0, ctx.stream>>>(
                        nullptr, ctx.mb[b].d_routed_bf16, ctx.mb[b].d_shared_f32, lw.shared_out_norm,
                        lw.post_ffn_norm, lw.post_ffn_bc, lw.post_ffn_rc,
                        ctx.mb[b].d_res, next_w, ctx.mb[b].d_res, ctx.mb[b].d_x, mb_cnt[b], H_DIM, RMS_EPS);
                });
            };

            AfdMacClient::PendingRpc pend[2];
            {
                uint64_t t_s0 = afd_now_ns();
                pend[0] = launch_mb_attn_send(K, 0);
                st_us_rtx_upper_only.fetch_add((afd_now_ns() - t_s0) / 1000ULL, std::memory_order_relaxed);
                uint64_t t_ov0 = afd_now_ns();
                pend[1] = launch_mb_attn_send(K, 1);
                uint64_t us_ov = (afd_now_ns() - t_ov0) / 1000ULL;
                uint64_t t_sh_k = afd_now_ns();
                enqueue_both_shared(K);
                uint64_t us_sh_k = (afd_now_ns() - t_sh_k) / 1000ULL;
                st_us_coord_shared_expert.fetch_add(us_sh_k, std::memory_order_relaxed);
                st_us_overlap_saved.fetch_add(us_ov + us_sh_k, std::memory_order_relaxed);
                st_us_rtx_upper_only.fetch_add(us_ov, std::memory_order_relaxed);
            }

            for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                AfdMacClient::PendingRpc next_p0{};
                // Receive MB0(l) -> finalize MB0(l) -> IMMEDIATELY launch MB0(l+1) while MB1(l) runs on Mac!
                mac.recv_moe(pend[0], h_wire_y[0]);
                uint64_t t_ov_m0 = afd_now_ns();
                enqueue_mb_finalize(l, 0);
                if (l + 1u < NUM_LAYERS) {
                    next_p0 = launch_mb_attn_send(l + 1u, 0);
                }
                uint64_t us_m0 = (afd_now_ns() - t_ov_m0) / 1000ULL;
                st_us_rtx_upper_only.fetch_add(us_m0, std::memory_order_relaxed);
                if (l + 1u < NUM_LAYERS) st_us_overlap_saved.fetch_add(us_m0, std::memory_order_relaxed);

                // Receive MB1(l) -> finalize MB1(l) -> launch MB1(l+1) + shared experts while MB0(l+1) runs on Mac!
                mac.recv_moe(pend[1], h_wire_y[1]);
                uint64_t t_ov_m1 = afd_now_ns();
                enqueue_mb_finalize(l, 1);
                if (l + 1u < NUM_LAYERS) {
                    pend[0] = next_p0;
                    pend[1] = launch_mb_attn_send(l + 1u, 1);
                }
                uint64_t us_m1 = (afd_now_ns() - t_ov_m1) / 1000ULL;
                st_us_rtx_upper_only.fetch_add(us_m1, std::memory_order_relaxed);
                if (l + 1u < NUM_LAYERS) {
                    uint64_t t_sh_n = afd_now_ns();
                    enqueue_both_shared(l + 1u);
                    uint64_t us_sh_n = (afd_now_ns() - t_sh_n) / 1000ULL;
                    st_us_coord_shared_expert.fetch_add(us_sh_n, std::memory_order_relaxed);
                    st_us_overlap_saved.fetch_add(us_m1 + us_sh_n, std::memory_order_relaxed);
                }
            }

            // Rejoin mb[0] + mb[1] into d_x and upper taps
            run_both([&](int r) {
                auto& ctx = rc[r];
                for (int b = 0; b < 2; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_x + (size_t)mb_off[b] * H_DIM, ctx.mb[b].d_x,
                                               (size_t)mb_cnt[b] * H_DIM * 2, cudaMemcpyDeviceToDevice, ctx.stream));
                    if (cfg.use_dspark && r == 0) {
                        for (uint32_t t = 0; t < ERGO_DSPARK_TAPS; ++t) {
                            if (DS_TAPS[t] >= K) {
                                CUDA_CHECK(cudaMemcpy2DAsync(
                                    ctx.d_taps_win + ((size_t)mb_off[b] * ERGO_DSPARK_TAPS + t) * H_DIM,
                                    (size_t)ERGO_DSPARK_TAPS * H_DIM * 2,
                                    ctx.mb[b].d_taps + (size_t)t * H_DIM,
                                    (size_t)ERGO_DSPARK_TAPS * H_DIM * 2,
                                    H_DIM * 2, mb_cnt[b], cudaMemcpyDeviceToDevice, ctx.stream));
                            }
                        }
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            });
        }
        st_us_upper_total.fetch_add((afd_now_ns() - t_up0) / 1000ULL, std::memory_order_relaxed);

        // Save per-slot DSpark window taps on host (pinned DMA staging)
        if (cfg.use_dspark) {
            CUDA_CHECK(cudaSetDevice(0));
            const size_t total_elems = (size_t)total_rows * ERGO_DSPARK_TAPS * H_DIM;
            CUDA_CHECK(cudaMemcpyAsync(h_taps_win_stage, rc[0].d_taps_win,
                                       total_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, rc[0].stream));
            CUDA_CHECK(cudaStreamSynchronize(rc[0].stream));
            uint32_t ro = 0;
            for (uint32_t i = 0; i < n_segs; ++i) {
                auto& sh = slot_host[segs[i].slot_id];
                const size_t elems = (size_t)segs[i].n_tokens * ERGO_DSPARK_TAPS * H_DIM;
                sh.taps_win.resize(elems);
                memcpy(sh.taps_win.data(), h_taps_win_stage + (size_t)ro * ERGO_DSPARK_TAPS * H_DIM, elems * 2);
                sh.taps_win_rows = segs[i].n_tokens;
                ro += segs[i].n_tokens;
            }
        }

        // LM Head -> exact FP32 logits [total_rows, VOCAB_SIZE]
        run_lm_head(total_rows, rc[0].d_x, rc[TP_WORLD > 1u ? 1 : 0].d_x, out_logits, false);
        return 0;
    }

    int slot_keep(uint32_t slot_id, uint32_t base_pos, uint32_t kept_count) {
        if (slot_id >= max_slots) return -1;
        auto& sh = slot_host[slot_id];
        const uint32_t new_len = base_pos + kept_count;
        if (sh.tokens.size() > new_len) sh.tokens.resize(new_len);
        sh.ring_hi = std::max(sh.ring_hi, new_len);
        sh.dspark_run.cut(new_len);
        return 0;
    }

    int slot_release(uint32_t slot_id) {
        if (slot_id >= max_slots) return -1;
        release_slot_pages(slot_id, 0u);
        auto& sh = slot_host[slot_id];
        sh.tokens.clear();
        sh.taps_prefill.clear();
        sh.taps_prefill_rows = 0;
        sh.taps_prefill_end_pos = 0;
        sh.taps_win_rows = 0;
        sh.ring_hi = 0;
        sh.dspark_run = {};
        return 0;
    }

    // ========================================================================
    // Ergo-DSpark (5-Layer Qwen3-GQA SWA-32768 + NeoX RoPE + Markov Rank-256)
    // ========================================================================
    void dspark_reset(uint32_t slot_id) {
        if (slot_id < max_slots) slot_host[slot_id].dspark_run = {};
    }

    int dspark_ingest(uint32_t slot_id, uint64_t start_pos, uint32_t row_offset, uint32_t n_rows, int from_prefill) {
        if (!cfg.use_dspark || !rc[0].has_dspark || slot_id >= max_slots || n_rows == 0) return 0;
        auto& sh = slot_host[slot_id];
        const auto& src_vec = from_prefill ? sh.taps_prefill : sh.taps_win;
        const uint32_t avail = from_prefill ? sh.taps_prefill_rows : sh.taps_win_rows;
        if (row_offset + n_rows > avail) return -1;

        uint64_t t0 = afd_now_ns();
        const uint32_t fc_in_full = ERGO_DSPARK_TAPS * H_DIM;
        const uint32_t fc_in_local = fc_in_full / TP_WORLD;
        const uint32_t kv_dim_l = HKV_LOCAL * HEAD_DIM;
        const uint32_t slot_ring_base = slot_id * DS_WINDOW;

        for (uint32_t off = 0; off < n_rows; off += ERGO_DSPARK_MAX_ROWS) {
            const uint32_t cnt = std::min<uint32_t>(ERGO_DSPARK_MAX_ROWS, n_rows - off);
            std::vector<int32_t> hpos(cnt);
            for (uint32_t i = 0; i < cnt; ++i) hpos[i] = (int32_t)(start_pos + off + i);

            // Slice taps per TP rank for col-sharded fc.weight [H, 5*H]
            std::vector<uint16_t> h_taps_rank[2];
            const uint16_t* tap_base = src_vec.data() + (size_t)(row_offset + off) * fc_in_full;
            for (uint32_t r = 0; r < TP_WORLD; ++r) {
                h_taps_rank[r].resize((size_t)cnt * fc_in_local);
                for (uint32_t row = 0; row < cnt; ++row) {
                    memcpy(h_taps_rank[r].data() + (size_t)row * fc_in_local,
                           tap_base + (size_t)row * fc_in_full + (size_t)r * fc_in_local,
                           fc_in_local * sizeof(uint16_t));
                }
            }

            run_both([&](int r) {
                auto& ctx = rc[r];
                auto st = ctx.stream;
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_taps_in, h_taps_rank[r].data(),
                                           (size_t)cnt * fc_in_local * 2, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_pos, hpos.data(), cnt * 4, cudaMemcpyHostToDevice, st));

                // ctx_hidden = rmsnorm(fc(taps), hidden_norm, eps)
                sm120::launch_bf16_linear(st, ctx.d_ds_taps_in, ctx.d_ds_fc_local, nullptr, ctx.d_ar_single,
                                               (int)cnt, (int)H_DIM, (int)fc_in_local, cnt > 32u, nullptr);
                allreduce_f32(r, ctx.d_ar_single, (size_t)cnt * H_DIM);
                sm120::f32_to_bf16_kernel<<<((size_t)cnt * H_DIM + 255u) / 256u, 256, 0, st>>>(
                    ctx.d_ar_single, ctx.d_ds_x, (size_t)cnt * H_DIM);
                k_ergo::dspark_rmsnorm_bf16w_kernel<<<cnt, 256, 0, st>>>(
                    ctx.d_ds_x, ctx.d_ds_hidden_norm, ctx.d_ds_ctx_h, cnt, H_DIM, RMS_EPS);

                // Project K, V for each of the 5 draft layers -> k_norm + NeoX RoPE -> scatter to ring
                for (uint32_t s = 0; s < DS_LAYERS; ++s) {
                    const auto& dl = ctx.ds_layers[s];
                    sm120::launch_bf16_linear(st, ctx.d_ds_ctx_h, dl.k_proj, ctx.d_ds_k, nullptr,
                                                   (int)cnt, (int)kv_dim_l, (int)H_DIM, cnt > 32u, nullptr);
                    sm120::launch_bf16_linear(st, ctx.d_ds_ctx_h, dl.v_proj, ctx.d_ds_v, nullptr,
                                                   (int)cnt, (int)kv_dim_l, (int)H_DIM, cnt > 32u, nullptr);
                    k_ergo::dspark_kv_scatter_kernel<<<dim3(HKV_LOCAL, cnt), 128, 0, st>>>(
                        ctx.d_ds_k, ctx.d_ds_v, dl.k_norm, ctx.d_inv_freq, ctx.d_ds_pos,
                        ctx.d_ds_k_ring[s], ctx.d_ds_v_ring[s],
                        slot_ring_base, DS_WINDOW, cnt, HKV_LOCAL, RMS_EPS);
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            });
        }

        sh.dspark_run.land(start_pos, n_rows);
        st_us_dspark.fetch_add((afd_now_ns() - t0) / 1000ULL, std::memory_order_relaxed);
        return 0;
    }

    int dspark_propose(
            const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
            uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
        if (!cfg.use_dspark || !rc[0].has_dspark || !asks || n_asks == 0 ||
            block_n == 0 || block_n > ERGO_DSPARK_MAX_BLK) return -1;

        const uint32_t max_per_batch = std::max<uint32_t>(1u, ERGO_DSPARK_MAX_ROWS / block_n);
        for (uint32_t at = 0; at < n_asks; at += max_per_batch) {
            const uint32_t cnt = std::min(max_per_batch, n_asks - at);
            int rc_b = dspark_propose_batch(
                asks + at, cnt, block_n,
                out_drafts + (size_t)at * block_n,
                out_conf   + (size_t)at * block_n,
                out_cand ? (out_cand + (size_t)at * block_n * AFD_API_DSPARK_CAND) : nullptr,
                out_base ? (out_base + (size_t)at * block_n * AFD_API_DSPARK_CAND) : nullptr);
            if (rc_b != 0) return rc_b;
        }
        return 0;
    }

    int dspark_propose_batch(
            const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
            uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
        uint64_t t0 = afd_now_ns();
        st_dspark_calls.fetch_add(1, std::memory_order_relaxed);
        const uint32_t R = n_asks * block_n;
        const bool any_cands = (out_cand != nullptr && out_base != nullptr);

        std::vector<uint32_t> h_ids(R);
        std::vector<int32_t>  h_pos(R);
        std::vector<k_ergo::ErgoDsparkAttnAsk> h_aasks(n_asks);
        std::vector<k_afd::MarkovAskDev> h_masks(n_asks);

        for (uint32_t j = 0; j < n_asks; ++j) {
            const auto& a = asks[j];
            if (a.slot_id >= max_slots) return -1;
            auto& run = slot_host[a.slot_id].dspark_run;
            run.cut(a.start_pos);
            uint64_t lo = std::max<uint64_t>(
                run.first,
                std::max<uint64_t>(run.end > DS_WINDOW ? run.end - DS_WINDOW : 0ULL,
                                   a.start_pos > DS_WINDOW ? a.start_pos - DS_WINDOW : 0ULL));
            uint64_t hi = std::min(a.start_pos, run.end);
            uint32_t ctx_cnt = (hi > lo) ? (uint32_t)(hi - lo) : 0u;

            h_aasks[j] = { a.slot_id * DS_WINDOW, (uint32_t)(lo % DS_WINDOW), ctx_cnt, (uint32_t)a.start_pos };
            h_masks[j] = { a.seed, a.pos0, std::max(a.temperature, 1e-6f), a.sampled };
            for (uint32_t i = 0; i < block_n; ++i) {
                h_ids[j * block_n + i] = (i == 0) ? a.anchor : DS_NOISE_TOK;
                h_pos[j * block_n + i] = (int32_t)(a.start_pos + i);
            }
        }

        // Gather target embeddings (F32 -> BF16) into pinned staging buffer
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t id = h_ids[r];
            uint16_t* dst = h_ds_embed_stage + (size_t)r * H_DIM;
            if (id < VOCAB_SIZE) {
                const float* src = h_tok_embed.data() + (size_t)id * H_DIM;
                for (uint32_t d = 0; d < H_DIM; ++d) dst[d] = host_f32_to_bf16(src[d]);
            } else {
                memset(dst, 0, H_DIM * sizeof(uint16_t));
            }
        }

        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);
        const uint32_t q_dim_l = HQ_LOCAL * HEAD_DIM;
        const uint32_t kv_dim_l = HKV_LOCAL * HEAD_DIM;

        run_both([&](int r) {
            auto& ctx = rc[r];
            auto st = ctx.stream;
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_x, h_ds_embed_stage, (size_t)R * H_DIM * 2, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_ids, h_ids.data(), R * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_ds_asks, h_aasks.data(), n_asks * sizeof(k_ergo::ErgoDsparkAttnAsk), cudaMemcpyHostToDevice, st));

            for (uint32_t s = 0; s < DS_LAYERS; ++s) {
                const auto& dl = ctx.ds_layers[s];
                k_ergo::dspark_rmsnorm_bf16w_kernel<<<R, 256, 0, st>>>(ctx.d_ds_x, dl.input_ln, ctx.d_ds_xn, R, H_DIM, RMS_EPS);

                sm120::launch_bf16_linear(st, ctx.d_ds_xn, dl.q_proj, ctx.d_ds_q, nullptr, (int)R, (int)q_dim_l, (int)H_DIM, R > 32u, nullptr);
                sm120::launch_bf16_linear(st, ctx.d_ds_xn, dl.k_proj, ctx.d_ds_k, nullptr, (int)R, (int)kv_dim_l, (int)H_DIM, R > 32u, nullptr);
                sm120::launch_bf16_linear(st, ctx.d_ds_xn, dl.v_proj, ctx.d_ds_v, nullptr, (int)R, (int)kv_dim_l, (int)H_DIM, R > 32u, nullptr);

                k_ergo::dspark_head_norm_neox_rope_kernel<<<dim3(HQ_LOCAL, R), 128, 0, st>>>(
                    ctx.d_ds_q, dl.q_norm, ctx.d_inv_freq, ctx.d_ds_pos, R, HQ_LOCAL, RMS_EPS);
                k_ergo::dspark_head_norm_neox_rope_kernel<<<dim3(HKV_LOCAL, R), 128, 0, st>>>(
                    ctx.d_ds_k, dl.k_norm, ctx.d_inv_freq, ctx.d_ds_pos, R, HKV_LOCAL, RMS_EPS);

                k_ergo::dspark_gqa_bidir_attn_kernel<<<dim3(HQ_LOCAL, R), 128, 0, st>>>(
                    ctx.d_ds_q, ctx.d_ds_k, ctx.d_ds_v,
                    ctx.d_ds_k_ring[s], ctx.d_ds_v_ring[s],
                    ctx.d_ds_asks, ctx.d_ds_o,
                    n_asks, block_n, HQ_LOCAL, HKV_LOCAL, DS_WINDOW, attn_scale);

                sm120::launch_bf16_linear(st, ctx.d_ds_o, dl.o_proj, nullptr, ctx.d_ar_single, (int)R, (int)H_DIM, (int)q_dim_l, R > 32u, nullptr);
                allreduce_f32(r, ctx.d_ar_single, (size_t)R * H_DIM);
                k_ergo::dspark_add_f32_to_bf16_kernel<<<((size_t)R * H_DIM + 255u) / 256u, 256, 0, st>>>(
                    ctx.d_ds_x, ctx.d_ar_single, (size_t)R * H_DIM);

                // Qwen3 SwiGLU MLP
                k_ergo::dspark_rmsnorm_bf16w_kernel<<<R, 256, 0, st>>>(ctx.d_ds_x, dl.post_attn_ln, ctx.d_ds_xn, R, H_DIM, RMS_EPS);
                sm120::launch_bf16_linear(st, ctx.d_ds_xn, dl.gate_proj, ctx.d_ds_g, nullptr, (int)R, (int)DS_INTER_LOCAL, (int)H_DIM, R > 32u, nullptr);
                sm120::launch_bf16_linear(st, ctx.d_ds_xn, dl.up_proj,   ctx.d_ds_u, nullptr, (int)R, (int)DS_INTER_LOCAL, (int)H_DIM, R > 32u, nullptr);
                const size_t n_mlp = (size_t)R * DS_INTER_LOCAL;
                k_ergo::dspark_swiglu_bf16_kernel<<<(n_mlp + 255u) / 256u, 256, 0, st>>>(ctx.d_ds_g, ctx.d_ds_u, ctx.d_ds_g, n_mlp);
                sm120::launch_bf16_linear(st, ctx.d_ds_g, dl.down_proj, nullptr, ctx.d_ar_single, (int)R, (int)H_DIM, (int)DS_INTER_LOCAL, R > 32u, nullptr);
                allreduce_f32(r, ctx.d_ar_single, (size_t)R * H_DIM);
                k_ergo::dspark_add_f32_to_bf16_kernel<<<((size_t)R * H_DIM + 255u) / 256u, 256, 0, st>>>(
                    ctx.d_ds_x, ctx.d_ar_single, (size_t)R * H_DIM);
            }

            // Final DSpark norm
            k_ergo::dspark_rmsnorm_bf16w_kernel<<<R, 256, 0, st>>>(ctx.d_ds_x, ctx.d_ds_final_norm, ctx.d_ds_xn, R, H_DIM, RMS_EPS);
            CUDA_CHECK(cudaStreamSynchronize(st));
        });

        // Shared target LM head -> gather full logits on GPU0
        run_lm_head(R, rc[0].d_ds_xn, rc[TP_WORLD > 1u ? 1 : 0].d_ds_xn, nullptr, true);

        // Exact GPU Markov Chain + Confidence Head (with bias!) on GPU0
        CUDA_CHECK(cudaSetDevice(0));
        auto st0 = rc[0].stream;
        const uint32_t parts = 64u;
        bool any_gpu_markov = false, any_hid_only = false;
        for (uint32_t j = 0; j < n_asks; ++j) {
            if (asks[j].need_cands == 2u) any_hid_only = true;
            else                          any_gpu_markov = true;
        }
        CUDA_CHECK(cudaMemcpyAsync(rc[0].d_mk_asks, h_masks.data(), n_asks * sizeof(k_afd::MarkovAskDev), cudaMemcpyHostToDevice, st0));
        k_afd::markov_hid_kernel<<<R, 256, 0, st0>>>(rc[0].d_ds_xn, rc[0].d_conf_w, rc[0].d_mk_hid, R, H_DIM);

        if (any_gpu_markov) {
            for (uint32_t step = 0; step < block_n; ++step) {
                k_afd::markov_z_r256_kernel<<<dim3(parts, n_asks), 256, 0, st0>>>(
                    rc[0].d_logits_full, rc[0].d_markov_w1, rc[0].d_markov_w2,
                    rc[0].d_ds_ids, rc[0].d_mk_drafts,
                    rc[0].d_mk_ps, rc[0].d_mk_pz, rc[0].d_mk_pid,
                    rc[0].d_mk_asks, VOCAB_SIZE, block_n, step, parts);
                k_ergo::dspark_markov_pick_r256_bias_kernel<<<n_asks, 32, 0, st0>>>(
                    rc[0].d_mk_ps, rc[0].d_mk_pz, rc[0].d_mk_pid,
                    rc[0].d_markov_w1, rc[0].d_conf_w, rc[0].d_mk_hid, rc[0].conf_bias,
                    rc[0].d_ds_ids, rc[0].d_mk_drafts, rc[0].d_mk_conf,
                    H_DIM, block_n, step, parts);
            }
            CUDA_CHECK(cudaMemcpyAsync(out_drafts, rc[0].d_mk_drafts, R * sizeof(uint32_t), cudaMemcpyDeviceToHost, st0));
            CUDA_CHECK(cudaMemcpyAsync(out_conf,   rc[0].d_mk_conf,   R * sizeof(float),    cudaMemcpyDeviceToHost, st0));
        }

        std::vector<float> h_mk_hid;
        if (any_hid_only) {
            h_mk_hid.resize(R);
            CUDA_CHECK(cudaMemcpyAsync(h_mk_hid.data(), rc[0].d_mk_hid, R * sizeof(float), cudaMemcpyDeviceToHost, st0));
        }

        if (any_cands) {
            k_afd::topk64_logits_kernel<<<R, 256, 0, st0>>>(
                rc[0].d_logits_full, rc[0].d_mk_cand, rc[0].d_mk_base, R, VOCAB_SIZE);
            CUDA_CHECK(cudaMemcpyAsync(out_cand, rc[0].d_mk_cand, (size_t)R * AFD_API_DSPARK_CAND * sizeof(int32_t), cudaMemcpyDeviceToHost, st0));
            CUDA_CHECK(cudaMemcpyAsync(out_base, rc[0].d_mk_base, (size_t)R * AFD_API_DSPARK_CAND * sizeof(float),   cudaMemcpyDeviceToHost, st0));
        }
        CUDA_CHECK(cudaStreamSynchronize(st0));
        if (any_hid_only) {
            const float bias = rc[0].conf_bias;
            for (uint32_t j = 0; j < n_asks; ++j) {
                if (asks[j].need_cands == 2u) {
                    const size_t base_off = (size_t)j * block_n;
                    for (uint32_t i = 0; i < block_n; ++i) {
                        out_conf[base_off + i] = h_mk_hid[base_off + i] + bias;
                    }
                }
            }
        }
        st_us_dspark.fetch_add((afd_now_ns() - t0) / 1000ULL, std::memory_order_relaxed);
        return 0;
    }

    // ========================================================================
    // Health & Model Dims
    // ========================================================================
    int get_model_dims(AfdModelDims* out) {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));
        out->layers            = NUM_LAYERS;
        out->hidden            = H_DIM;
        out->heads             = HEADS;
        out->kv_heads          = KV_HEADS;
        out->head_dim          = HEAD_DIM;
        out->moe_inter         = MOE_INTER;
        out->experts           = EXPERTS;
        out->topk              = TOPK;
        out->vocab             = VOCAB_SIZE;
        out->dense_layers      = DENSE_LAYERS;
        out->fp4_mode          = 0u; // MXFP4
        out->fp8_wire_min_rows = AFD_FP8_WIRE_MIN_ROWS;
        return 0;
    }

    int get_health(AfdHealthInfo* out) {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));
        out->ok = 1;
        out->local_layers = K;
        out->max_slots = max_slots;
        out->max_context = max_context;
        out->transport = rt_transport.load(std::memory_order_relaxed);
        out->pingpong = rt_pingpong.load(std::memory_order_relaxed);
        out->intra_pingpong = rt_intra_pingpong.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(prefix_mu);
            out->active_snapshots = (uint32_t)prefix_lru.size();
            out->snapshot_bytes = prefix_bytes_used;
        }
        for (uint32_t r = 0; r < TP_WORLD && r < 2u; ++r) {
            rc[r].update_peak_vram();
            out->gpu_alloc_bytes[r]     = rc[r].alloc_bytes;
            out->gpu_vram_used_bytes[r] = rc[r].last_vram_used;
            out->gpu_vram_peak_bytes[r] = rc[r].peak_vram_used;
            out->gpu_vram_total_bytes[r] = rc[r].vram_total;
        }
        out->host_rss_bytes = read_proc_kb_ergo("VmRSS:");
        out->host_hwm_bytes = read_proc_kb_ergo("VmHWM:");

        if (has_remote_mac) {
            const auto& hr = mac.cached_health;
            out->mac_worker_pid         = hr.worker_pid;
            out->mac_start_layer        = hr.start_layer;
            out->mac_simulate_256gb     = hr.simulate_256gb;
            out->mac_metal_active_bytes = hr.metal_active_bytes;
            out->mac_metal_peak_bytes   = hr.metal_peak_bytes;
            out->mac_metal_limit_bytes  = hr.metal_limit_bytes;
            out->mac_phys_cur_bytes     = hr.phys_cur_bytes;
            out->mac_phys_peak_bytes    = hr.phys_peak_bytes;
            out->mac_reserve_overflows  = hr.reserve_overflows;
            out->mac_max_mid_pass_growth = hr.max_mid_pass_growth;
        }

        out->window_calls         = st_window_calls.load(std::memory_order_relaxed);
        out->window_rows          = st_window_rows.load(std::memory_order_relaxed);
        for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
            out->window_row_buckets[b] = st_window_row_buckets[b].load(std::memory_order_relaxed);
        }
        out->pingpong_calls       = st_pingpong_calls.load(std::memory_order_relaxed);
        out->prefill_calls        = st_prefill_calls.load(std::memory_order_relaxed);
        out->dspark_calls         = st_dspark_calls.load(std::memory_order_relaxed);
        out->us_l0_to_k           = st_us_l0_to_k.load(std::memory_order_relaxed);
        out->us_upper_total       = st_us_upper_total.load(std::memory_order_relaxed);
        out->us_rtx_upper_only    = st_us_rtx_upper_only.load(std::memory_order_relaxed);
        out->us_coord_shared_expert = st_us_coord_shared_expert.load(std::memory_order_relaxed);
        out->us_mac_gpu           = mac.total_mac_gpu_us.load(std::memory_order_relaxed);
        out->us_mac_wall          = mac.total_mac_wall_us.load(std::memory_order_relaxed);
        out->us_wire_rtt          = mac.total_wire_rtt_us.load(std::memory_order_relaxed);
        out->us_recv_blocked      = mac.total_recv_blocked_us.load(std::memory_order_relaxed);
        out->us_lm_head           = st_us_lm_head.load(std::memory_order_relaxed);
        out->us_dspark            = st_us_dspark.load(std::memory_order_relaxed);
        out->us_prefill_lower     = st_us_pf_lower.load(std::memory_order_relaxed);
        out->us_prefill_upper_rtx = st_us_pf_upper_rtx.load(std::memory_order_relaxed);
        out->us_prefill_mac_rpc   = st_us_pf_mac_rpc.load(std::memory_order_relaxed);
        out->wire_bytes_tx        = mac.total_tx_bytes.load(std::memory_order_relaxed);
        out->wire_bytes_rx        = mac.total_rx_bytes.load(std::memory_order_relaxed);
        out->fp8_wire_calls       = mac.total_fp8_wire_calls.load(std::memory_order_relaxed);
        out->us_overlap_saved     = st_us_overlap_saved.load(std::memory_order_relaxed);
        const uint64_t up = out->us_upper_total + out->us_prefill_mac_rpc;
        out->overlap_hidden_ratio = (up > 0) ? std::min(1.0, (double)out->us_overlap_saved / (double)up) : 0.0;
        return 0;
    }

    void reset_stats() {
        st_window_calls.store(0, std::memory_order_relaxed);
        st_window_rows.store(0, std::memory_order_relaxed);
        for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
            st_window_row_buckets[b].store(0, std::memory_order_relaxed);
        }
        st_pingpong_calls.store(0, std::memory_order_relaxed);
        st_prefill_calls.store(0, std::memory_order_relaxed);
        st_dspark_calls.store(0, std::memory_order_relaxed);
        st_us_l0_to_k.store(0, std::memory_order_relaxed);
        st_us_upper_total.store(0, std::memory_order_relaxed);
        st_us_rtx_upper_only.store(0, std::memory_order_relaxed);
        st_us_coord_shared_expert.store(0, std::memory_order_relaxed);
        st_us_lm_head.store(0, std::memory_order_relaxed);
        st_us_dspark.store(0, std::memory_order_relaxed);
        st_us_pf_lower.store(0, std::memory_order_relaxed);
        st_us_pf_upper_rtx.store(0, std::memory_order_relaxed);
        st_us_pf_mac_rpc.store(0, std::memory_order_relaxed);
        st_us_overlap_saved.store(0, std::memory_order_relaxed);
        if (has_remote_mac) {
            // Zero local atomic client telemetry immediately, and defer the remote AFD_OP_RESET_STATS
            // RPC to a safe point on the engine thread so HTTP statsLoop never races live send_moe/recv_moe.
            mac.total_mac_gpu_us.store(0, std::memory_order_relaxed);
            mac.total_mac_wall_us.store(0, std::memory_order_relaxed);
            mac.total_wire_rtt_us.store(0, std::memory_order_relaxed);
            mac.total_recv_blocked_us.store(0, std::memory_order_relaxed);
            mac.total_tx_bytes.store(0, std::memory_order_relaxed);
            mac.total_rx_bytes.store(0, std::memory_order_relaxed);
            mac.total_fp8_wire_calls.store(0, std::memory_order_relaxed);
            pending_mac_reset_stats.store(true, std::memory_order_release);
        }
    }
};

// ============================================================================
// C ABI Exports (`afd_engine_api.h`)
// ============================================================================
extern "C" {

void* afd_init(const AfdConfig* cfg) {
    if (!cfg) return nullptr;
    try {
        auto eng = std::make_unique<ErgoHybridAfdEngine>();
        eng->init(*cfg);
        return eng.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_init] FATAL: %s\n", e.what());
        return nullptr;
    }
}

void afd_shutdown(void* handle) {
    if (!handle) return;
    delete static_cast<ErgoHybridAfdEngine*>(handle);
}

int afd_get_model_dims(void* handle, AfdModelDims* out) {
    if (!handle) return -1;
    return static_cast<ErgoHybridAfdEngine*>(handle)->get_model_dims(out);
}

int afd_prefill(void* handle, uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->prefill(
            slot_id, ids, total_len, out_resumed_len, out_taps_rows, out_last_logits);
    } catch (const ErgoHybridAfdEngine::KvPoolExhaustedError& e) {
        fprintf(stderr, "[ergo afd_prefill] KV_EXHAUSTED: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_prefill] ERROR: %s\n", e.what());
        return -2;
    }
}

int afd_prefill_many(void* handle, const uint32_t* slot_ids, const uint32_t* const* ids_ptrs,
                     const uint32_t* lens, uint32_t n_prompts, float* out_last_logits) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->prefill_many(
            slot_ids, ids_ptrs, lens, n_prompts, out_last_logits);
    } catch (const ErgoHybridAfdEngine::KvPoolExhaustedError& e) {
        fprintf(stderr, "[ergo afd_prefill_many] KV_EXHAUSTED: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_prefill_many] ERROR: %s\n", e.what());
        return -2;
    }
}

int afd_window(void* handle, const AfdSegIn* segs, uint32_t n_segs, float* out_logits) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->window(segs, n_segs, out_logits);
    } catch (const ErgoHybridAfdEngine::KvPoolExhaustedError& e) {
        fprintf(stderr, "[ergo afd_window] KV_EXHAUSTED: %s\n", e.what());
        return -3;
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_window] ERROR: %s\n", e.what());
        return -2;
    }
}

int afd_slot_keep(void* handle, uint32_t slot_id, uint32_t base_pos, uint32_t kept_count) {
    if (!handle) return -1;
    return static_cast<ErgoHybridAfdEngine*>(handle)->slot_keep(slot_id, base_pos, kept_count);
}

int afd_slot_release(void* handle, uint32_t slot_id) {
    if (!handle) return -1;
    return static_cast<ErgoHybridAfdEngine*>(handle)->slot_release(slot_id);
}

int afd_dspark_ingest(void* handle, uint32_t slot_id, uint64_t start_pos, uint32_t row_offset, uint32_t n_rows, int from_prefill) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->dspark_ingest(
            slot_id, start_pos, row_offset, n_rows, from_prefill);
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_dspark_ingest] ERROR: %s\n", e.what());
        return -2;
    }
}

int afd_dspark_propose(void* handle, const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
                       uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->dspark_propose(
            asks, n_asks, block_n, out_drafts, out_conf, out_cand, out_base);
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_dspark_propose] ERROR: %s\n", e.what());
        return -2;
    }
}

void afd_dspark_reset(void* handle, uint32_t slot_id) {
    if (!handle) return;
    static_cast<ErgoHybridAfdEngine*>(handle)->dspark_reset(slot_id);
}

const uint16_t* afd_dspark_markov_w1(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<ErgoHybridAfdEngine*>(handle)->h_markov_w1;
    return v.empty() ? nullptr : v.data();
}

const uint16_t* afd_dspark_markov_w2(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<ErgoHybridAfdEngine*>(handle)->h_markov_w2;
    return v.empty() ? nullptr : v.data();
}

const float* afd_dspark_conf_w(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<ErgoHybridAfdEngine*>(handle)->h_conf_w;
    return v.empty() ? nullptr : v.data();
}

int afd_health(void* handle, AfdHealthInfo* out) {
    if (!handle) return -1;
    try {
        return static_cast<ErgoHybridAfdEngine*>(handle)->get_health(out);
    } catch (const std::exception& e) {
        fprintf(stderr, "[ergo afd_health] ERROR: %s\n", e.what());
        return -2;
    }
}

void afd_reset_stats(void* handle) {
    if (!handle) return;
    static_cast<ErgoHybridAfdEngine*>(handle)->reset_stats();
}

int afd_set_runtime_opts(void* handle, int transport, int pingpong, int intra_pingpong) {
    if (!handle) return -1;
    auto* eng = static_cast<ErgoHybridAfdEngine*>(handle);
    if (transport == 0 || transport == 1) {
        eng->rt_transport.store((uint32_t)transport, std::memory_order_relaxed);
    }
    if (pingpong == 0 || pingpong == 1) {
        eng->rt_pingpong.store((uint32_t)pingpong, std::memory_order_relaxed);
    }
    if (intra_pingpong == 0 || intra_pingpong == 1) {
        eng->rt_intra_pingpong.store((uint32_t)intra_pingpong, std::memory_order_relaxed);
    }
    return 0;
}

int afd_run_rank1_daemon(const AfdConfig* cfg) {
    (void)cfg;
    fprintf(stderr, "[ergo afd_run_rank1_daemon] Multi-host rank1 daemon not enabled for Ergo (single-host TP2/TP1)\n");
    return 1;
}

} // extern "C"
