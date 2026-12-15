// SPDX-License-Identifier: Apache-2.0
// ============================================================================
// DeepSeek-V4.1-Flash-1017 Hybrid AFD Master Engine (libdsv41_hybrid_afd.so)
// Runs on rtx-host (2x NVIDIA RTX PRO 6000 Blackwell Max-Q, sm_120a TP2)
//   - L0..K-1 (K in {20,21,22}): 100% local on 2x RTX GDDR7 + Host RAM Engram
//   - LK..39: Attention + Indexers (L20 cand + L24/28/32/36 masked) + Router +
//             Shared Expert + Combine/HC_Post on 2x RTX TP2;
//             Routed MXFP4 MoE dispatched to Mac Studio M5 Ultra Metal 4 / NAX
//             with 100% Shared-Expert overlap + 2-Microbatch Ping-Pong!
//   - Final norm + exact BF16 TP2 lm_head (129,280 vocab) on 2x RTX GDDR7
//   - Full DSpark drafter (mtp.0..2 + exact GPU Markov chain) on 2x RTX GDDR7
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#ifndef HYBRIDAFD_NO_NCCL
#include <nccl.h>
#endif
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
#include "dsv41_vision_api.h"
#include "afd_model_spec.h"
#include "afd_protocol.h"
#include "engram_cpu.h"
#include "kernels_afd_dspark.cuh"
#include "kernels_dsv41_vision.cuh"
#include "kernels_sm120_common.cuh"
#include "kernels_sm120_tc.cuh"
#include "prefix_cache_match.h"
#include "prefix_mirror.h"
#include "safetensors.h"
#include "segment_graph.cuh"

#define CUDA_CHECK(x) do { \
    cudaError_t err__ = (x); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[afd_engine] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

#ifndef HYBRIDAFD_NO_NCCL
#define NCCL_CHECK(x) do { \
    ncclResult_t res__ = (x); \
    if (res__ != ncclSuccess) { \
        fprintf(stderr, "[afd_engine] NCCL error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, ncclGetErrorString(res__)); \
        exit(1); \
    } \
} while (0)
#endif

// Engine-level buffer capacities (model-agnostic; all model geometry comes from ModelSpec/config.json).
static constexpr uint32_t WIN_SLOTS        = 256;   // >= 128 window + 128 max decode rows
static constexpr uint32_t PREFILL_CHUNK    = 4096;  // chunk bound for prefill scratch
static constexpr uint32_t IX_PF_ROWS_R2    = 256;
static constexpr uint32_t IX_PF_ROWS_R1    = 64;
static constexpr uint32_t MAX_DEC_ROWS     = 128;
static constexpr uint32_t DSPARK_MAX_BLOCK = 8;
static constexpr uint32_t DSPARK_MAX_ROWS  = 128;
static constexpr uint32_t CAND_TOPK_BLOCKS = 2048;
static constexpr uint32_t CED_KEPT_ROWS    = 128;   // L39 k_span=255 covers full 128-tok backtrack with zero extra L20..39 cone rows (o_span<=2541, CED_CONE_MAX=2668)

static uint64_t read_proc_kb(const char* key) {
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

static void build_rope_tables(std::vector<float>& win_tbl, std::vector<float>& comp_tbl, uint32_t positions) {
    win_tbl.resize((size_t)positions * 64);
    comp_tbl.resize((size_t)positions * 64);
    auto fill = [&](std::vector<float>& out, bool is_comp) {
        const double dim = 64.0;
        const double base = is_comp ? 160000.0 : 10000.0;
        float f[32];
        for (int i = 0; i < 32; ++i) f[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
        if (is_comp) {
            const double orig = 65536.0, factor = 16.0, beta_fast = 32.0, beta_slow = 1.0;
            auto corrected = [&](double rot) {
                return dim * log(orig / (rot * 2.0 * M_PI)) / (2.0 * log(base));
            };
            double low = std::max(floor(corrected(beta_fast)), 0.0);
            double high = std::min(ceil(corrected(beta_slow)), dim - 1.0);
            double span = std::max(high - low, 1e-3);
            for (int i = 0; i < 32; ++i) {
                float ramp = std::min(std::max((float)((i - low) / span), 0.0f), 1.0f);
                float smooth = 1.0f - ramp;
                f[i] = f[i] / (float)factor * (1.0f - smooth) + f[i] * smooth;
            }
        }
        for (uint32_t p = 0; p < positions; ++p) {
            for (int i = 0; i < 32; ++i) {
                float ang = (float)p * f[i];
                out[(size_t)p * 64 + i] = cosf(ang);
                out[(size_t)p * 64 + 32 + i] = sinf(ang);
            }
        }
    };
    fill(win_tbl, false);
    fill(comp_tbl, true);
}

// ============================================================================
// Device Structures
// ============================================================================
struct Fp8Weight {
    uint8_t* w = nullptr;
    uint8_t* s = nullptr;
};

struct LayerWeights {
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* kv_norm = nullptr;
    float* hc_attn_fn = nullptr;
    float* hc_attn_scale = nullptr;
    float* hc_attn_base = nullptr;
    float* hc_ffn_fn = nullptr;
    float* hc_ffn_scale = nullptr;
    float* hc_ffn_base = nullptr;
    float* sink = nullptr;

    Fp8Weight wq_a, wkv, wq_b, wo_a, wo_b;
    Fp8Weight ix_wq_b;
    uint16_t* comp_wkv = nullptr;
    uint16_t* comp_wgate = nullptr;
    float*    comp_norm = nullptr;
    uint16_t* ix_wk = nullptr;
    float*    ix_k_norm = nullptr;
    uint16_t* ix_wp = nullptr;

    uint16_t* gate_w = nullptr;
    float*    gate_b = nullptr;
    float*    gate_bvl = nullptr; // optional vision-language routing bias (`ffn.gate.bias_vl`)
    Fp8Weight shared_w1, shared_w2, shared_w3;

    Fp8Weight engram_wkv;
    uint16_t* engram_q = nullptr;
    uint16_t* engram_k = nullptr;

    enum class RoutedMoEFormat : uint8_t { Mxfp4 = 0, Nvfp4 = 1 };
    RoutedMoEFormat routed_fmt = RoutedMoEFormat::Mxfp4;
    uint8_t*  experts_pack = nullptr; // non-null for L0..K-1 and DSpark stages; null for LK..39!
};

struct KvSlotDev {
    std::vector<uint16_t*> windows;     // [num_layers] of [2 * WIN_SLOTS * head_dim] BF16
    uint16_t* pools[4] = {};            // k=0,1,2 (r=2: max_ctx/2+1), k=3 (L20 r=1: max_ctx)
    uint8_t*  keys[4] = {};             // [rows * 68] u8
    float*    carries[3] = {};          // L2, L8, L14 [4 * head_dim] F32
    float*    inputs[3] = {};           // [2 * MAX_DEC_ROWS * head_dim] F32 (carry rewind)
};

// Independent per-microbatch upper-layer decode state (allows 2-MB ping-pong!)
struct UpperMbDev {
    uint16_t* d_streams[2] = {}; // [MAX_DEC_ROWS, 4, hidden]
    float*    d_pres[2] = {};    // [MAX_DEC_ROWS, 4]
    uint16_t* d_x1 = nullptr;    // [MAX_DEC_ROWS, 4, hidden]
    float*    d_mix_a_pre = nullptr, *d_mix_a_post = nullptr, *d_mix_a_comb = nullptr;
    float*    d_mix_f_post = nullptr, *d_mix_f_comb = nullptr;
    uint16_t* d_hn = nullptr;    // [MAX_DEC_ROWS, hidden]
    int32_t*  d_picks = nullptr; // [MAX_DEC_ROWS, topk]
    float*    d_wts = nullptr;   // [MAX_DEC_ROWS, topk]
    float*    d_sout_f32 = nullptr;      // [MAX_DEC_ROWS, hidden]
    float*    d_sout_peer_rx = nullptr;  // [MAX_DEC_ROWS, hidden]
    uint16_t* d_routed_bf16 = nullptr;   // [MAX_DEC_ROWS, hidden]
    int32_t*  d_sel = nullptr;           // [MAX_DEC_ROWS, 512]
    uint8_t*  d_cmask = nullptr;         // [MAX_DEC_ROWS, max_blocks]
    int32_t*  d_pos = nullptr;
    int32_t*  d_cpos = nullptr;
    int32_t*  d_dest = nullptr;
    int32_t*  d_vis = nullptr;
    int32_t*  d_vis_r2 = nullptr;
    int32_t*  d_row_slot = nullptr;
    uint32_t* d_max_vis = nullptr;
    uint32_t* d_max_vis_r2 = nullptr;
    int32_t*  d_seg_base = nullptr;
    int32_t*  d_seg_rows = nullptr;
    int32_t*  d_seg_slot = nullptr;
    uint16_t* d_taps = nullptr;          // [MAX_DEC_ROWS, dspark_layers, hidden]
};

struct DecodeMetaDev {
    uint32_t ids[MAX_DEC_ROWS];
    int32_t  pos[MAX_DEC_ROWS];
    int32_t  cpos[MAX_DEC_ROWS];
    int32_t  dest[MAX_DEC_ROWS];
    int32_t  vis_r2[MAX_DEC_ROWS];
    int32_t  vis_r1[MAX_DEC_ROWS];
    int32_t  row_slot[MAX_DEC_ROWS];
    int32_t  seg_base[AFD_API_MAX_SLOTS];
    int32_t  seg_rows[AFD_API_MAX_SLOTS];
    int32_t  seg_slot[AFD_API_MAX_SLOTS];
    uint32_t max_vis_r2;
    uint32_t max_vis_r1;
    uint32_t step_gen;
};

struct RankContext {
    int rank = 0;
    int dev_id = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    hybridafd::SegmentGraphCache<1024> seg_graphs;
#ifndef HYBRIDAFD_NO_NCCL
    ncclComm_t comm = nullptr;
#else
    void* comm = nullptr;
#endif
    uint64_t alloc_bytes = 0;
    uint64_t last_vram_used = 0;
    uint64_t peak_vram_used = 0;
    uint64_t vram_total = 0;

    uint16_t* embed_w = nullptr;      // [vocab, hidden] BF16
    float*    final_norm = nullptr;   // [hidden] F32
    uint16_t* head_w_local = nullptr; // [vocab_local, hidden] BF16 (TP2 vocab-sharded)

    std::vector<LayerWeights> layers;

    // DSpark weights
    std::vector<LayerWeights> dspark_stages;
    Fp8Weight dspark_main_proj;
    float*    dspark_main_norm = nullptr;
    float*    dspark_norm = nullptr;
    // GPU0 only Markov tables
    uint16_t* d_markov_w1 = nullptr; // [vocab, dspark_rank] BF16
    uint16_t* d_markov_w2 = nullptr; // [vocab, dspark_rank] BF16
    float*    d_conf_w = nullptr;    // [hidden + dspark_rank] F32

    // DSpark rings: [dspark_layers][max_slots * (dspark_window + 8) * head_dim] BF16
    std::vector<uint16_t*> d_dspark_rings;
    uint16_t* d_dspark_taps_in = nullptr; // [128, dspark_layers * hidden] BF16
    uint8_t*  d_dspark_taps_q = nullptr;
    uint8_t*  d_dspark_taps_s = nullptr;
    int32_t*  d_dspark_pos = nullptr;
    int32_t*  d_dspark_dest = nullptr;
    k_afd::DsparkAttnAsk* d_dspark_asks = nullptr;
    uint32_t* d_dspark_ids = nullptr;
    // GPU0 DSpark Markov scratch
    k_afd::MarkovAskDev* d_mk_asks = nullptr;
    float*    d_mk_hid = nullptr;
    float*    d_mk_ps = nullptr, *d_mk_pz = nullptr;
    uint32_t* d_mk_pid = nullptr;
    uint32_t* d_mk_drafts = nullptr;
    float*    d_mk_conf = nullptr;
    int32_t*  d_mk_cand = nullptr;
    float*    d_mk_base = nullptr;

    float* rope_win = nullptr;
    float* rope_comp = nullptr;

    uint32_t pool_r2_cap = 0;
    uint32_t pool_r1_cap = 0;
    uint32_t max_blocks = 0;
    std::vector<KvSlotDev> slots;

    std::vector<uint16_t**> d_win_ptrs;
    uint16_t** d_pool_ptrs[4] = {};
    uint8_t**  d_key_ptrs[4] = {};
    float**    d_carry_ptrs[3] = {};
    float**    d_input_ptrs[3] = {};

    // Primary scratch (sized for PREFILL_CHUNK = 4096)
    uint32_t* d_ids = nullptr;
    int32_t*  d_vis_src = nullptr;     // [PREFILL_CHUNK] merge sources (-4=text, -1..-3=delims, >=0=feat row)
    uint8_t*  d_is_image = nullptr;    // [max(PREFILL_CHUNK, CED_CONE_MAX)] per-row bias_vl flag
    uint16_t* d_vis_delims = nullptr;  // [3 * H_DIM] bf16 delimiters (start, end, newline)
    uint16_t* d_vis_feat = nullptr;    // dynamic aligner output buffer [vis_feat_cap * H_DIM] bf16
    uint32_t  vis_feat_cap = 0;
    int32_t*  d_pos = nullptr;
    int32_t*  d_cpos = nullptr;
    int32_t*  d_dest = nullptr;
    int32_t*  d_vis = nullptr;
    int32_t*  d_row_slot = nullptr;
    int32_t*  d_seg_base = nullptr;
    int32_t*  d_seg_rows = nullptr;
    int32_t*  d_seg_slot = nullptr;

    uint16_t* d_streams[2] = {};
    float*    d_pres[2] = {};
    uint16_t* d_x1 = nullptr;
    float*    d_mix_a_pre = nullptr, *d_mix_a_post = nullptr, *d_mix_a_comb = nullptr;
    float*    d_mix_f_post = nullptr, *d_mix_f_comb = nullptr;

    uint16_t* d_h = nullptr;
    uint16_t* d_hn = nullptr;
    uint8_t*  d_q_fp8 = nullptr;
    uint8_t*  d_s_fp8 = nullptr;
    uint16_t* d_qa = nullptr;
    uint8_t*  d_qr_q = nullptr;
    uint8_t*  d_qr_s = nullptr;
    uint16_t* d_q = nullptr;
    uint16_t* d_kv = nullptr;
    uint16_t* d_wlin = nullptr;
    float*    d_cf = nullptr;
    float*    d_cg = nullptr;
    uint16_t* d_lat = nullptr;
    uint16_t* d_latn = nullptr;
    uint16_t* d_latr = nullptr;
    uint16_t* d_ik = nullptr;
    uint16_t* d_ikn = nullptr;
    uint16_t* d_ixq = nullptr;
    uint8_t*  d_ixqc = nullptr;
    uint8_t*  d_ixqs = nullptr;
    uint16_t* d_ixw = nullptr;
    float*    d_scores = nullptr;
    uint32_t* d_cand_kd = nullptr;
    uint8_t*  d_cmask_pf = nullptr; // [CED_CONE_MAX, max_blocks]
    int32_t*  d_sel = nullptr;
    uint16_t* d_o = nullptr;
    uint8_t*  d_oq_q = nullptr;
    uint8_t*  d_oq_s = nullptr;
    uint16_t* d_oa = nullptr;
    float*    d_aout_f32 = nullptr;
    uint16_t* d_aout = nullptr;

    float*    d_gate_logits = nullptr;
    int32_t*  d_picks = nullptr;
    float*    d_wts = nullptr;
    int32_t*  d_off = nullptr;
    int32_t*  d_erow = nullptr;
    int32_t*  d_ek = nullptr;
    float*    d_ewt = nullptr;
    int2*     d_tiles = nullptr;
    int32_t*  d_ntiles = nullptr;
    int2*     d_tiles128 = nullptr;
    int32_t*  d_ntiles128 = nullptr;
    int32_t*  d_active_e = nullptr;
    int32_t*  d_nactive = nullptr;
    float*    d_eout_dec = nullptr;
    float*    d_hc_part = nullptr;
    float*    d_bf16_sk = nullptr;
    uint8_t*  d_q2 = nullptr;
    uint8_t*  d_s2 = nullptr;
    uint16_t* d_sg = nullptr;
    uint16_t* d_su = nullptr;
    float*    d_yr_f32 = nullptr;
    float*    d_sout_f32 = nullptr;
    uint16_t* d_mout = nullptr;
    uint16_t* d_routed_pf = nullptr; // [CED_CONE_MAX, 5120]

    // Exact CED cone tail storage for L19 -> L20..39 prefill (stored on GPU!)
    uint16_t* d_ced_tail_x = nullptr;   // [CED_CONE_MAX, 4, 5120]
    float*    d_ced_tail_pre = nullptr; // [CED_CONE_MAX, 4]
    uint16_t* d_pf_taps = nullptr;      // [128, 3, 5120]

    // Final norm & TP2 logits scratch
    uint16_t* d_hf = nullptr;
    uint16_t* d_hfn = nullptr;
    float*    d_logits_local = nullptr; // [MAX_DEC_ROWS, VOCAB_LOCAL]
    float*    d_logits_peer = nullptr;  // Multi-host GPU0 only: [MAX_DEC_ROWS, VOCAB_LOCAL] for ncclRecv
    float*    d_logits_full = nullptr;  // GPU0 only: [DSPARK_MAX_ROWS, VOCAB_SIZE] for Markov chain

    // P2P decode buffers & reset-safe flag slots (256 slots for L0..39 + MB0/1 + DSpark)
    float*    d_p2p_my[2] = {};
    float*    d_p2p_rx[2] = {};
    uint32_t* d_p2p_flags = nullptr;
    uint32_t* d_p2p_arrive = nullptr;
    DecodeMetaDev* d_dec_meta = nullptr;
    float*    d_csa_pacc = nullptr;
    float*    d_csa_pm = nullptr;
    float*    d_csa_pl = nullptr;
    uint32_t* d_csa_pcnt = nullptr;
    float*    d_pf_rx_half[4] = {};

    // Engram staging
    uint16_t* d_engram_in_l1 = nullptr;
    uint16_t* d_engram_in_l14 = nullptr;
    uint16_t* d_engram_kv = nullptr;
    float*    d_engram_gate = nullptr;

    // 2 independent upper-layer microbatch buffers for 2-MB ping-pong
    UpperMbDev mb[2];

    cudaEvent_t ev_eng_ready[2] = {};
    cudaEvent_t ev_pf_comp_ready[4] = {};
    cudaEvent_t ev_pf_p1_sent[4] = {};
    cudaEvent_t ev_pf_rx_done[4] = {};
    cudaEvent_t ev_pf_ar_done[4] = {};

    template <typename T>
    T* dev_alloc(size_t count) {
        T* p = nullptr;
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 256;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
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

struct DsparkRun {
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

struct SlotHostState {
    std::vector<uint32_t> tokens;
    std::vector<uint16_t> taps_prefill; // [<=128, 3 * 5120] BF16 covering [taps_prefill_end_pos - taps_prefill_rows .. taps_prefill_end_pos)
    uint32_t taps_prefill_rows = 0;
    uint32_t taps_prefill_end_pos = 0;
    std::vector<uint16_t> taps_win;     // [MAX_DEC_ROWS, 3 * 5120] BF16
    uint32_t taps_win_rows = 0;
    uint32_t ring_hi = 0;               // highest ring position+1 ever written to slot SWA windows (monotonic across rewinds/drafts)
    uint32_t upper_win_lo = 0;          // lowest contiguous valid position in L20..39 windows (UINT32_MAX if lower-only)
    bool     has_vision = false;        // true when slot prompt contained image spans (prevents cross-image release snapshots)
    DsparkRun dspark_run;
};

struct PrefixEntry {
    uint64_t id = 0;
    std::vector<uint32_t> tokens;
    std::vector<uint8_t> kv_data;
    std::vector<uint16_t> taps_ring;
    uint32_t taps_rows = 0;
    uint32_t taps_end_pos = 0;         // exclusive end position of taps_ring (prompt len P on release save, seq_len on prefill save)
    uint32_t upper_win_valid_rows = 0; // contiguous valid trailing rows in L20..39 SWA rings ending at seq_len (0 for lower_only)
    uint32_t ring_hi = 0;              // highest ring position+1 written across this entry's lineage
    bool     lower_only = false;       // true: only L0..CED_BOUNDARY-1 windows + pools[0..3] + keys[0..3] saved
    bool     has_last_logits = false;  // mirrors !last_logits.empty() even on Rank 1 where logits aren't stored
    std::vector<float> last_logits;    // non-empty if exact final logits saved
};

// ============================================================================
// Multi-Host 2x DGX Spark 400G RoCEv2 TP=2 Control Socket (AFD_TP_RANK=0|1)
// ============================================================================
enum Tp2Op : uint32_t {
    TP2_OP_PREFILL        = 1,
    TP2_OP_WINDOW         = 2,
    TP2_OP_PREFILL_MANY   = 3,
    TP2_OP_SLOT_KEEP      = 4,
    TP2_OP_SLOT_RELEASE   = 5,
    TP2_OP_DSPARK_INGEST  = 6,
    TP2_OP_DSPARK_PROPOSE = 7,
    TP2_OP_DSPARK_RESET   = 8,
    TP2_OP_SET_OPTS       = 9,
    TP2_OP_HEALTH_SYNC    = 10,
    TP2_OP_SHUTDOWN       = 99,
};

struct Tp2Ctrl {
    int fd = -1;
    ~Tp2Ctrl() { close_conn(); }
    void close_conn() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    static std::string resolve_tp_token() {
        for (const char* name : {"AFD_TP_TOKEN", "HYBRIDAFD_TOKEN", "AFD_TOKEN"}) {
            const char* v = getenv(name);
            if (v && v[0]) return std::string(v);
        }
        return std::string();
    }
    static bool ct_eq(const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return false;
        unsigned char diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff |= (unsigned char)(a[i] ^ b[i]);
        return diff == 0;
    }
    static bool is_loopback_ip(const std::string& ip) {
        return ip.rfind("127.", 0) == 0 || ip == "::1";
    }
    static void set_ctrl_timeouts(int s, int sec) {
        struct timeval tv{};
        tv.tv_sec = sec;
        tv.tv_usec = 0;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
    static constexpr uint32_t TP2_AUTH_MAGIC = 0x54503231u; // "TP21"
    void connect_peer(int rank, const std::string& master_ip, uint16_t port) {
        const std::string tok = resolve_tp_token();
        if (rank == 0) {
            if (!is_loopback_ip(master_ip) && tok.empty()) {
                throw std::runtime_error("Tp2Ctrl refuses non-loopback bind on " + master_ip +
                                         " without AFD_TP_TOKEN / HYBRIDAFD_TOKEN");
            }
            int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (lfd < 0) throw std::runtime_error("Tp2Ctrl socket() failed");
            int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            if (inet_pton(AF_INET, master_ip.c_str(), &addr.sin_addr) != 1) {
                ::close(lfd);
                throw std::runtime_error("Tp2Ctrl bad master IP: " + master_ip);
            }
            if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
                int e = errno;
                ::close(lfd);
                throw std::runtime_error("Tp2Ctrl bind() failed: " + std::string(strerror(e)));
            }
            if (::listen(lfd, 4) < 0) {
                ::close(lfd);
                throw std::runtime_error("Tp2Ctrl listen() failed");
            }
            fprintf(stderr, "[afd_engine] Tp2Ctrl Rank 0 listening on %s:%u (auth=%s)...\n",
                    master_ip.c_str(), port, tok.empty() ? "loopback" : "token");
            while (true) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    ::close(lfd);
                    throw std::runtime_error("Tp2Ctrl accept() failed");
                }
                setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
                set_ctrl_timeouts(cfd, 5);
                fd = cfd;
                bool authed = false;
                try {
                    uint32_t hdr[2] = {0, 0};
                    recv_all(hdr, sizeof(hdr));
                    if (hdr[0] == TP2_AUTH_MAGIC && hdr[1] <= 512) {
                        std::string got(hdr[1], '\0');
                        if (hdr[1] > 0) recv_all(got.data(), hdr[1]);
                        authed = tok.empty() ? true : ct_eq(tok, got);
                        uint32_t resp = authed ? 0u : 1u;
                        send_all(&resp, sizeof(resp));
                    }
                } catch (...) {
                    authed = false;
                }
                if (authed) {
                    set_ctrl_timeouts(cfd, 120);
                    ::close(lfd);
                    return;
                }
                fprintf(stderr, "[afd_engine] Tp2Ctrl Rank 0 rejected unauthorized connection\n");
                close_conn();
            }
        } else {
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            if (inet_pton(AF_INET, master_ip.c_str(), &addr.sin_addr) != 1) {
                throw std::runtime_error("Tp2Ctrl bad master IP: " + master_ip);
            }
            for (int attempt = 0; attempt < 300; ++attempt) {
                int s = ::socket(AF_INET, SOCK_STREAM, 0);
                if (s < 0) throw std::runtime_error("Tp2Ctrl socket() failed");
                set_ctrl_timeouts(s, 5);
                if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                    int one = 1;
                    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
                    fd = s;
                    uint32_t hdr[2] = {TP2_AUTH_MAGIC, (uint32_t)tok.size()};
                    send_all(hdr, sizeof(hdr));
                    if (!tok.empty()) send_all(tok.data(), tok.size());
                    uint32_t resp = 1u;
                    recv_all(&resp, sizeof(resp));
                    if (resp != 0u) {
                        close_conn();
                        throw std::runtime_error("Tp2Ctrl Rank 1 rejected by Rank 0 (check AFD_TP_TOKEN / HYBRIDAFD_TOKEN)");
                    }
                    set_ctrl_timeouts(s, 120);
                    return;
                }
                ::close(s);
                usleep(200000);
            }
            throw std::runtime_error("Tp2Ctrl Rank 1 connect timeout to " + master_ip + ":" + std::to_string(port));
        }
    }
    void send_all(const void* buf, size_t n) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::send(fd, p + done, n - done, MSG_NOSIGNAL);
            if (r < 0 && errno == EINTR) continue;
            if (r == 0) throw std::runtime_error("Tp2Ctrl peer closed on send");
            if (r < 0) throw std::runtime_error(std::string("Tp2Ctrl send failed: ") + strerror(errno));
            done += static_cast<size_t>(r);
        }
    }
    void recv_all(void* buf, size_t n) {
        uint8_t* p = reinterpret_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::recv(fd, p + done, n - done, 0);
            if (r < 0 && errno == EINTR) continue;
            if (r == 0) throw std::runtime_error("Tp2Ctrl peer closed on recv");
            if (r < 0) throw std::runtime_error(std::string("Tp2Ctrl recv failed: ") + strerror(errno));
            done += static_cast<size_t>(r);
        }
    }
    void recv_all_idle_aware(void* buf, size_t n) {
        uint8_t* p = reinterpret_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::recv(fd, p + done, n - done, 0);
            if (r < 0 && errno == EINTR) continue;
            // Before any byte of a new message arrives, SO_RCVTIMEO (EAGAIN/EWOULDBLOCK)
            // simply means the peer is idle between requests or still loading weights.
            if (r < 0 && done == 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (r == 0) throw std::runtime_error("Tp2Ctrl peer closed on recv");
            if (r < 0) throw std::runtime_error(std::string("Tp2Ctrl recv failed: ") + strerror(errno));
            done += static_cast<size_t>(r);
        }
    }
    template <typename T> void send_pod(const T& v) { send_all(&v, sizeof(T)); }
    template <typename T> void recv_pod(T& v) { recv_all(&v, sizeof(T)); }
    template <typename T> void recv_pod_idle_aware(T& v) { recv_all_idle_aware(&v, sizeof(T)); }
};

// ============================================================================
// Main Hybrid AFD Engine
// ============================================================================
class HybridAfdEngine {
public:
    AfdConfig cfg{};
    hybridafd::ModelSpec spec;
    sm120::ExpLayout exp_layout{};
    std::string ckpt_dir;
    std::string peer_host;
    uint32_t K = 20;
    uint32_t max_slots = 8;
    uint32_t max_context = 139264;
    uint32_t dspark_block = 7;

    // Runtime model geometry populated dynamically from config.json via ModelSpec (zero hardcoded dims)
    uint32_t NUM_LAYERS       = 0;
    uint32_t H_DIM            = 0;
    uint32_t HEADS_FULL       = 0;
    uint32_t HEADS_LOCAL      = 0;
    uint32_t HEAD_DIM         = 0;
    uint32_t Q_LORA           = 0;
    uint32_t O_GROUPS_L       = 0;
    uint32_t O_LORA           = 0;
    uint32_t IX_HEADS         = 0;
    uint32_t IX_DIM           = 0;
    uint32_t N_EXPERTS        = 0;
    uint32_t TOPK             = 0;
    uint32_t EXP_W_FULL       = 0;
    uint32_t EXP_W_LOCAL      = 0;
    uint32_t VOCAB_SIZE       = 0;
    uint32_t VOCAB_LOCAL      = 0;
    uint32_t DSPARK_LAYERS    = 0;
    uint32_t DSPARK_EXPERTS   = 0;
    uint32_t DSPARK_TOPK      = 0;
    uint32_t DSPARK_WINDOW    = 128;
    uint32_t DSPARK_RANK      = 256;
    uint32_t DSPARK_NOISE_TOK = 0;
    uint32_t CED_BOUNDARY     = 0;
    uint32_t CED_CONE_MAX     = 0;
    uint32_t ENGRAM_ROW_W     = 0;
    uint32_t ENGRAM_KV_DIM    = 0;
    uint32_t TP_WORLD         = 2;
    float    RMS_EPS          = 1e-6f;
    float    HC_EPS           = 1e-6f;
    float    HC_ALPHA         = 2.0f;
    uint32_t HC_ITERS         = 20;
    float    ROUTED_SCALE     = 1.0f;

    uint32_t compress_ratio(uint32_t l) const { return (l < 2) ? 0u : ((l < 20) ? 2u : 1u); }
    bool is_kv_source(uint32_t l) const { return l == 2 || l == 8 || l == 14 || l == 20; }
    bool is_ix_source(uint32_t l) const {
        return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
    }
    bool uses_candidates(uint32_t l) const { return l == 24 || l == 28 || l == 32 || l == 36; }
    int kv_source_layer(uint32_t l) const {
        if (l < 2) return -1;
        if (l < 8) return 2;
        if (l < 14) return 8;
        if (l < 20) return 14;
        return 20;
    }
    int kv_source_idx(uint32_t l) const {
        if (l == 2) return 0;
        if (l == 8) return 1;
        if (l == 14) return 2;
        if (l == 20) return 3;
        return -1;
    }
    int engram_idx(uint32_t l) const { return spec.engram_slot(l); }
    int dspark_tap_idx(uint32_t l) const { return spec.dspark_tap_slot(l); }

    RankContext rc[2];
    EngramHostEngine engram;
    AfdMacClient mac;

    // Host copies of DSpark Markov tables (exposed via C ABI for Zig trees/filtered fallback)
    std::vector<uint16_t> h_markov_w1;
    std::vector<uint16_t> h_markov_w2;
    std::vector<float>    h_conf_w;

    // Pinned host staging
    uint16_t* h_engram_pin[2] = {};
    uint16_t* h_engram_pin_next[2] = {};
    DecodeMetaDev* h_dec_meta_pin = nullptr;
    DecodeMetaDev* h_dec_meta_mb[2] = {};
    uint32_t* h_mb_ids[2] = {};
    float*    h_mb_wts[2] = {};
    uint16_t* h_mb_hn[2] = {};
    uint16_t* h_mb_routed[2] = {};
    uint32_t* h_pf_ids = nullptr;
    float*    h_pf_wts = nullptr;
    uint16_t* h_pf_hn = nullptr;
    uint16_t* h_pf_routed = nullptr;
    float*    h_logits_pin[2] = {}; // [2][MAX_DEC_ROWS * VOCAB_LOCAL]

    bool p2p_enabled = false;
    bool cross_overlap = false;
    uint32_t prefill_chunks_override = 0;
    uint32_t p2p_gen_counter = 1;

    // Multi-host 2x DGX Spark 400G RoCEv2 TP=2 state (AFD_TP_RANK=0|1)
    struct R1Mem { uint64_t alloc, used, peak, tot; };
    bool multi_host = false;
    int  my_rank = 0;
    bool has_engram_flag = false;
    bool l14_async_flag = false;
    bool use_dspark_flag = false;
    bool enable_vision_flag = false;
    Tp2Ctrl tp2_ctrl;
    std::mutex tp2_ctrl_mu;
    std::atomic<uint64_t> r1_alloc_bytes{0}, r1_vram_used{0}, r1_vram_peak{0}, r1_vram_total{0};

    void sync_r1_health_locked() {
        if (!multi_host || my_rank != 0 || tp2_ctrl.fd < 0) return;
        try {
            uint32_t op = TP2_OP_HEALTH_SYNC;
            tp2_ctrl.send_pod(op);
            R1Mem m{};
            tp2_ctrl.recv_pod(m);
            r1_alloc_bytes.store(m.alloc, std::memory_order_relaxed);
            r1_vram_used.store(m.used, std::memory_order_relaxed);
            uint64_t prev = r1_vram_peak.load(std::memory_order_relaxed);
            uint64_t next_peak = std::max(prev, std::max(m.peak, m.used));
            r1_vram_peak.store(next_peak, std::memory_order_relaxed);
            r1_vram_total.store(m.tot, std::memory_order_relaxed);
        } catch (...) {
            // Preserve last known Rank-1 telemetry on shutdown/disconnect
        }
    }

    inline int dev_of(int r) const { return multi_host ? 0 : r; }
    inline uint32_t rank_begin() const { return multi_host ? static_cast<uint32_t>(my_rank) : 0u; }
    inline uint32_t rank_end()   const { return multi_host ? static_cast<uint32_t>(my_rank + 1) : TP_WORLD; }

    std::vector<SlotHostState> slot_host;
    std::list<PrefixEntry> prefix_lru;
    struct FreePinned {
        void operator()(uint8_t* p) const { (void)cudaFreeHost(p); }
    };
    std::unique_ptr<uint8_t, FreePinned> prefix_pin;
    hybridafd::PrefixMirror prefix_mirror;
    uint64_t prefix_bytes_used = 0;
    uint64_t prefix_bytes_cap = 16ULL << 30;
    uint64_t next_prefix_id = 1;

    // Telemetry counters
    std::atomic<uint64_t> st_window_calls{0}, st_window_rows{0}, st_pingpong_calls{0};
    std::atomic<uint64_t> st_window_row_buckets[AFD_WINDOW_ROW_BUCKETS]{{0}, {0}, {0}, {0}, {0}};
    std::atomic<uint64_t> st_prefill_calls{0}, st_dspark_calls{0};
    std::atomic<uint64_t> st_us_engram{0}, st_us_l0_to_k{0}, st_us_upper_total{0};
    std::atomic<uint64_t> st_us_rtx_upper_only{0}, st_us_coord_shared_expert{0}, st_us_lm_head{0}, st_us_dspark{0};
    std::atomic<uint64_t> st_us_prefill_lower{0}, st_us_prefill_upper_rtx{0}, st_us_prefill_mac_rpc{0};

    // Fast 2-rank spin barrier + persistent GPU worker threads (TP=1 or multi_host runs inline on GPU 0!)
    std::atomic<int> bar_cnt{0}, bar_gen{0};
    void sync_ranks() {
        if (TP_WORLD <= 1u || multi_host) return;
        int g = bar_gen.load(std::memory_order_acquire);
        if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) == 1) {
            bar_cnt.store(0, std::memory_order_relaxed);
            bar_gen.store(g + 1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == g) {}
        }
    }

    std::thread workers[2];
    std::mutex work_mu;
    std::condition_variable work_cv, done_cv;
    std::function<void(int)> work_fn;
    std::exception_ptr work_exc[2] = { nullptr, nullptr };
    uint64_t work_gen = 0;
    int work_done_count = 0;
    bool shutdown_flag = false;

    void start_workers() {
        if (TP_WORLD <= 1u || multi_host) return;
        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            workers[r] = std::thread([this, r]() {
                CUDA_CHECK(cudaSetDevice((int)r));
                uint64_t my_gen = 0;
                while (true) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(work_mu);
                        work_cv.wait(lk, [&]() { return shutdown_flag || work_gen != my_gen; });
                        if (shutdown_flag) return;
                        my_gen = work_gen;
                        fn = work_fn;
                    }
                    try {
                        fn((int)r);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(work_mu);
                        work_exc[r] = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(work_mu);
                        if (++work_done_count == (int)TP_WORLD) done_cv.notify_one();
                    }
                }
            });
        }
    }

    void run_both(std::function<void(int)> fn) {
        if (TP_WORLD <= 1u) {
            CUDA_CHECK(cudaSetDevice(0));
            fn(0);
            return;
        }
        if (multi_host) {
            CUDA_CHECK(cudaSetDevice(0));
            fn(my_rank);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(work_mu);
            work_fn = std::move(fn);
            work_exc[0] = nullptr;
            work_exc[1] = nullptr;
            work_done_count = 0;
            ++work_gen;
        }
        work_cv.notify_all();
        std::exception_ptr first_exc = nullptr;
        {
            std::unique_lock<std::mutex> lk(work_mu);
            done_cv.wait(lk, [&]() { return work_done_count == (int)TP_WORLD; });
            for (uint32_t r = 0; r < TP_WORLD; ++r) {
                if (work_exc[r] && !first_exc) first_exc = work_exc[r];
                work_exc[r] = nullptr;
            }
        }
        if (first_exc) std::rethrow_exception(first_exc);
    }

    void bcast_engram(int which, uint32_t n_rows, cudaStream_t st) {
        auto& ctx = rc[my_rank];
        uint16_t* dst = (which == 0) ? ctx.d_engram_in_l1 : ctx.d_engram_in_l14;
        if (!multi_host || my_rank == 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst, h_engram_pin[which], (size_t)n_rows * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
        }
#ifndef HYBRIDAFD_NO_NCCL
        if (multi_host) {
            NCCL_CHECK(ncclBroadcast(dst, dst, (size_t)n_rows * ENGRAM_ROW_W, ncclBfloat16, 0, ctx.comm, st));
        }
#endif
    }

    void bcast_routed(int r, uint16_t* d_dst, const uint16_t* h_src_r0, uint32_t n_rows, cudaStream_t st) {
        if (!multi_host || r == 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src_r0, (size_t)n_rows * H_DIM * 2, cudaMemcpyHostToDevice, st));
        }
#ifndef HYBRIDAFD_NO_NCCL
        if (multi_host) {
            NCCL_CHECK(ncclBroadcast(d_dst, d_dst, (size_t)n_rows * H_DIM, ncclBfloat16, 0, rc[r].comm, st));
        }
#endif
    }

    void gather_logits_to_host(int r, uint32_t row_off, uint32_t n_rows, cudaStream_t st) {
        auto& ctx = rc[r];
        const size_t cnt = (size_t)n_rows * VOCAB_LOCAL;
        if (!multi_host) {
            CUDA_CHECK(cudaMemcpyAsync(h_logits_pin[r] + (size_t)row_off * VOCAB_LOCAL,
                                       ctx.d_logits_local + (size_t)row_off * VOCAB_LOCAL,
                                       cnt * sizeof(float), cudaMemcpyDeviceToHost, st));
            return;
        }
#ifndef HYBRIDAFD_NO_NCCL
        if (r == 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_logits_pin[0] + (size_t)row_off * VOCAB_LOCAL,
                                       ctx.d_logits_local + (size_t)row_off * VOCAB_LOCAL,
                                       cnt * sizeof(float), cudaMemcpyDeviceToHost, st));
            NCCL_CHECK(ncclGroupStart());
            NCCL_CHECK(ncclRecv(ctx.d_logits_peer + (size_t)row_off * VOCAB_LOCAL, cnt, ncclFloat32, 1, ctx.comm, st));
            NCCL_CHECK(ncclGroupEnd());
            CUDA_CHECK(cudaMemcpyAsync(h_logits_pin[1] + (size_t)row_off * VOCAB_LOCAL,
                                       ctx.d_logits_peer + (size_t)row_off * VOCAB_LOCAL,
                                       cnt * sizeof(float), cudaMemcpyDeviceToHost, st));
        } else {
            NCCL_CHECK(ncclGroupStart());
            NCCL_CHECK(ncclSend(ctx.d_logits_local + (size_t)row_off * VOCAB_LOCAL, cnt, ncclFloat32, 0, ctx.comm, st));
            NCCL_CHECK(ncclGroupEnd());
        }
#endif
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lk(work_mu);
            shutdown_flag = true;
        }
        work_cv.notify_all();
        for (int r = 0; r < 2; ++r) if (workers[r].joinable()) workers[r].join();
    }

    ~HybridAfdEngine() {
        {
            std::lock_guard<std::mutex> lk(tp2_ctrl_mu);
            if (multi_host && my_rank == 0 && tp2_ctrl.fd >= 0) {
                try {
                    uint32_t op = TP2_OP_SHUTDOWN;
                    tp2_ctrl.send_pod(op);
                } catch (...) {}
            }
            tp2_ctrl.close_conn();
        }
        stop_workers();
        vis_tower.destroy();
        for (int r = 0; r < (int)TP_WORLD; ++r) {
            if (rc[r].stream != nullptr) {
                (void)cudaSetDevice(rc[r].dev_id);
                if (rc[r].d_vis_feat) {
                    (void)cudaFree(rc[r].d_vis_feat);
                    rc[r].d_vis_feat = nullptr;
                    rc[r].vis_feat_cap = 0;
                }
                rc[r].seg_graphs.clear();
            }
        }
        if (!multi_host || my_rank == 0) mac.disconnect();
    }

    dsv41_vis::Dsv41VisionTower vis_tower;
    bool active_vis_flags = false;

    uint32_t next_p2p_gen() { return ++p2p_gen_counter; }

    // ========================================================================
    // Initialization & Weight Loading
    // ========================================================================
    void init(const AfdConfig& c) {
        cfg = c;
        ckpt_dir = c.ckpt_dir ? c.ckpt_dir : "/models/dsv41";
        peer_host = c.peer_host ? c.peer_host : "127.0.0.1";

        // Determine TP world size (1 = single-GPU 5090/6000, 2 = dual-GPU TP2 default)
        uint32_t tp_req = (c.tp_size == 1u) ? 1u : 2u;
        if (c.tp_size == 0u) {
            if (const char* tp_env = getenv("AFD_TP_SIZE")) {
                if (atoi(tp_env) == 1) tp_req = 1u;
            }
        }

        // Load runtime model geometry dynamically from config.json (zero hardcoded model dims)
        spec = hybridafd::ModelSpec::load_from_ckpt(ckpt_dir, tp_req);
        NUM_LAYERS       = spec.layers;
        H_DIM            = spec.hidden;
        HEADS_FULL       = spec.heads;
        HEADS_LOCAL      = spec.heads_local();
        HEAD_DIM         = spec.head_dim;
        Q_LORA           = spec.q_lora;
        O_GROUPS_L       = spec.o_groups_local();
        O_LORA           = spec.o_lora;
        IX_HEADS         = spec.ix_heads;
        IX_DIM           = spec.ix_dim;
        N_EXPERTS        = spec.experts;
        TOPK             = spec.topk;
        EXP_W_FULL       = spec.moe_inter;
        EXP_W_LOCAL      = spec.moe_inter_local();
        VOCAB_SIZE       = spec.vocab;
        VOCAB_LOCAL      = spec.vocab_local();
        DSPARK_LAYERS    = spec.dspark_layers;
        DSPARK_EXPERTS   = spec.dspark_experts;
        DSPARK_TOPK      = spec.dspark_topk;
        DSPARK_WINDOW    = spec.dspark_window;
        DSPARK_RANK      = spec.dspark_rank;
        DSPARK_NOISE_TOK = spec.dspark_noise_tok;
        CED_BOUNDARY     = spec.ced_boundary;
        CED_CONE_MAX     = std::max<uint32_t>(
            spec.ced_cone_max,
            CED_KEPT_ROWS + (NUM_LAYERS - CED_BOUNDARY) * 127u);
        ENGRAM_ROW_W     = spec.engram_row_width ? spec.engram_row_width : H_DIM;
        ENGRAM_KV_DIM    = spec.engram_kv_dim;
        TP_WORLD         = std::max<uint32_t>(1u, spec.tp_size);
        RMS_EPS          = spec.rms_eps;
        HC_EPS           = spec.hc_eps;
        HC_ALPHA         = spec.hc_alpha;
        HC_ITERS         = spec.hc_iters;
        ROUTED_SCALE     = spec.routed_scale;
        exp_layout       = spec.exp_layout();

        const uint32_t max_split_k = (NUM_LAYERS >= 3u) ? (NUM_LAYERS - 3u) : NUM_LAYERS;
        if (c.local_layers > max_split_k && NUM_LAYERS >= 3u) {
            throw std::runtime_error("local_layers=" + std::to_string(c.local_layers) +
                " exceeds supported split cap " + std::to_string(max_split_k) +
                " (L37..39 DSpark tap capture & remote AFD peer handshake require K <= L-3)");
        }
        K = c.local_layers;
        use_dspark_flag    = (c.use_dspark & AFD_CFG_FLAG_DSPARK) != 0u;
        enable_vision_flag = (c.use_dspark & AFD_CFG_FLAG_VISION) != 0u;
        max_slots = std::max<uint32_t>(1, std::min<uint32_t>(AFD_API_MAX_SLOTS, c.max_slots ? c.max_slots : 8));
        max_context = std::max<uint32_t>(4096, std::min<uint32_t>(266240, c.max_context ? c.max_context : 139264));
        dspark_block = (c.dspark_block >= 1 && c.dspark_block <= DSPARK_MAX_BLOCK) ? c.dspark_block : 7;
        prefix_bytes_cap = c.prefix_cache_bytes ? c.prefix_cache_bytes : (16ULL << 30);

        int ndev = 0;
        CUDA_CHECK(cudaGetDeviceCount(&ndev));

        multi_host = false;
        my_rank = 0;
        if (const char* tr = getenv("AFD_TP_RANK")) {
            if (tr[0] && TP_WORLD == 2u) {
                my_rank = atoi(tr);
                if (my_rank != 0 && my_rank != 1) throw std::runtime_error("AFD_TP_RANK must be 0 or 1");
                multi_host = true;
            }
        }
        if (multi_host && my_rank != 0) {
            // cuda/tp_rank1_main.cpp stays at v0.4.0 and passes raw AFD_USE_DSPARK without AFD_CFG_FLAG_VISION.
            use_dspark_flag    = (c.use_dspark != 0u);
            enable_vision_flag = false;
        }
        if (enable_vision_flag && multi_host) {
            throw std::runtime_error("--vision is not supported in multi-host TP=2 mode yet");
        }
        if (multi_host) {
            if (ndev < 1) throw std::runtime_error("Need at least 1 CUDA GPU per Spark node");
        } else {
            if (ndev < (int)TP_WORLD) throw std::runtime_error("Need at least tp_size RTX GPUs");
        }

        p2p_enabled = false;
        if (TP_WORLD == 2u && !multi_host) {
            bool p2p_ok[2] = {false, false};
            for (int a = 0; a < 2; ++a) {
                int can = 0;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can, a, 1 - a));
                if (can) {
                    CUDA_CHECK(cudaSetDevice(a));
                    cudaError_t pe = cudaDeviceEnablePeerAccess(1 - a, 0);
                    if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) {
                        p2p_ok[a] = true;
                        cudaGetLastError();
                    }
                }
            }
            p2p_enabled = p2p_ok[0] && p2p_ok[1];
        }
        if (const char* co = getenv("AFD_CROSS_OVERLAP")) cross_overlap = (strcmp(co, "0") != 0);
        if (multi_host) cross_overlap = false;
        if (const char* pc = getenv("AFD_PREFILL_CHUNKS")) prefill_chunks_override = (uint32_t)atoi(pc);
        if (hybridafd::cuda_tuning::init_from_env()) {
            const auto& tt = hybridafd::cuda_tuning::get_table();
            fprintf(stderr, "[afd_engine] loaded CUDA autotuning table: %s (%zu entries)\n",
                    tt.source_path().c_str(), tt.size());
        }
        fprintf(stderr, "[afd_engine] init v2 multi_host=%d rank=%d model_type=%s TP=%u L=%u H=%u I_moe=%u E=%u topk=%u V=%u K=%u max_slots=%u max_context=%u p2p=%s pingpong=%u intra_pp=%u cross_ov=%d pf_chunks=%u dspark=%d vision=%d dspark_block=%u\n",
                multi_host ? 1 : 0, my_rank, spec.model_type.c_str(), TP_WORLD, NUM_LAYERS, H_DIM, EXP_W_FULL, N_EXPERTS, TOPK, VOCAB_SIZE,
                K, max_slots, max_context, p2p_enabled ? "ON" : "OFF", cfg.pingpong, cfg.intra_pingpong,
                cross_overlap ? 1 : 0, prefill_chunks_override, use_dspark_flag ? 1 : 0, enable_vision_flag ? 1 : 0, dspark_block);

#ifndef HYBRIDAFD_NO_NCCL
        ncclComm_t comms[2] = {nullptr, nullptr};
        if (multi_host) {
            const char* mh_env = getenv("AFD_TP_MASTER");
            std::string master_ip = (mh_env && mh_env[0]) ? std::string(mh_env) : std::string("127.0.0.1");
            const char* mp_env = getenv("AFD_TP_PORT");
            uint16_t tp_port = (mp_env && mp_env[0]) ? static_cast<uint16_t>(atoi(mp_env)) : 29970u;
            tp2_ctrl.connect_peer(my_rank, master_ip, tp_port);
            CUDA_CHECK(cudaSetDevice(0));
            ncclUniqueId uid{};
            if (my_rank == 0) {
                NCCL_CHECK(ncclGetUniqueId(&uid));
                tp2_ctrl.send_pod(uid);
            } else {
                tp2_ctrl.recv_pod(uid);
            }
            NCCL_CHECK(ncclCommInitRank(&comms[my_rank], 2, uid, my_rank));
            fprintf(stderr, "[afd_engine] multi-host RoCEv2 NCCL initialized (rank=%d/2, master=%s:%u)\n",
                    my_rank, master_ip.c_str(), tp_port);
        } else if (TP_WORLD == 2u) {
            int devs[2] = {0, 1};
            NCCL_CHECK(ncclCommInitAll(comms, 2, devs));
        }
#else
        void* comms[2] = {nullptr, nullptr};
        if (multi_host) {
            throw std::runtime_error("Multi-host TP=2 requires NCCL (rebuild without -DHYBRIDAFD_NO_NCCL)");
        }
        if (TP_WORLD == 2u) {
            fprintf(stderr, "[afd_engine] built without NCCL (HYBRIDAFD_NO_NCCL); P2P direct path active\n");
        }
#endif

        for (uint32_t r = rank_begin(); r < rank_end(); ++r) {
            CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
            rc[r].rank = (int)r;
            rc[r].dev_id = dev_of((int)r);
            int cc_major = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, rc[r].dev_id));
            rc[r].seg_graphs.configure(
                hybridafd::env_segment_graphs_enabled(),
                hybridafd::env_pdl_enabled() && (cc_major >= 9)
            );
            rc[r].comm = comms[r];
            rc[r].layers.resize(NUM_LAYERS);
            rc[r].dspark_stages.resize(DSPARK_LAYERS);
            rc[r].d_dspark_rings.assign(DSPARK_LAYERS, nullptr);
            rc[r].d_win_ptrs.assign(NUM_LAYERS, nullptr);
            int lo_prio = 0, hi_prio = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
            CUDA_CHECK(cudaStreamCreateWithPriority(&rc[r].stream, cudaStreamNonBlocking, lo_prio));
            CUDA_CHECK(cudaStreamCreateWithPriority(&rc[r].copy_stream, cudaStreamNonBlocking, hi_prio));
            for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaEventCreateWithFlags(&rc[r].ev_eng_ready[k], cudaEventDisableTiming));
            for (int k = 0; k < 4; ++k) {
                CUDA_CHECK(cudaEventCreateWithFlags(&rc[r].ev_pf_comp_ready[k], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&rc[r].ev_pf_p1_sent[k], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&rc[r].ev_pf_rx_done[k], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&rc[r].ev_pf_ar_done[k], cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaFuncSetAttribute(sm120::fp8_gemm_sm120, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::fp8_cfg::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::fp8_gemm_bm128_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::Fp8TcCfg<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::fp8_gemm_bm128_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::Fp8TcCfg<3>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::fp8_shared_gu_swiglu_quant<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::SharedGuCfg<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::bf16_gemm::Bf16TcCfg<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::bf16_gemm_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::bf16_gemm::Bf16TcCfg<3>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::csa2_prefill_tc_qreg_quant, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::CSA2_QREG_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::moe_gu_prefill<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::Gu64Occ2CfgT<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::moe_gu_prefill<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::Gu64Occ2CfgT<3>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::moe_down_prefill<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::DnCfgT<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::moe_down_prefill<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::DnCfgT<3>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::mxfp4_gemm_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::DnCfgT<2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::mxfp4_gemm_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::mxfp4_gemm::DnCfgT<3>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_bf16_gemm_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<2, 1>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_bf16_gemm_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<3, 1>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_moe_gu_prefill<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<2, 2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_moe_gu_prefill<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<3, 2>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_moe_down_prefill<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<2, 1>::SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(sm120::nvfp4_moe_down_prefill<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm120::nvfp4_tc::CfgT<3, 1>::SMEM));
        }

        // Pinned host staging (Rank 1 in multi_host only needs DecodeMetaDev!)
        CUDA_CHECK(cudaSetDevice(0));
        if (!multi_host || my_rank == 0) {
            for (int i = 0; i < 2; ++i) {
                CUDA_CHECK(cudaHostAlloc(&h_engram_pin[i], (size_t)PREFILL_CHUNK * ENGRAM_ROW_W * 2, cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&h_engram_pin_next[i], (size_t)PREFILL_CHUNK * ENGRAM_ROW_W * 2, cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&h_mb_ids[i], (size_t)MAX_DEC_ROWS * TOPK * 4, cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&h_mb_wts[i], (size_t)MAX_DEC_ROWS * TOPK * 4, cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&h_mb_hn[i], (size_t)MAX_DEC_ROWS * H_DIM * 2, cudaHostAllocPortable));
                CUDA_CHECK(cudaHostAlloc(&h_mb_routed[i], (size_t)MAX_DEC_ROWS * H_DIM * 2, cudaHostAllocPortable));
                if (i < (int)TP_WORLD) {
                    CUDA_CHECK(cudaHostAlloc(&h_logits_pin[i], (size_t)MAX_DEC_ROWS * VOCAB_LOCAL * 4, cudaHostAllocPortable));
                }
            }
            CUDA_CHECK(cudaHostAlloc(&h_pf_ids, (size_t)CED_CONE_MAX * TOPK * 4, cudaHostAllocPortable));
            CUDA_CHECK(cudaHostAlloc(&h_pf_wts, (size_t)CED_CONE_MAX * TOPK * 4, cudaHostAllocPortable));
            CUDA_CHECK(cudaHostAlloc(&h_pf_hn, (size_t)CED_CONE_MAX * H_DIM * 2, cudaHostAllocPortable));
            CUDA_CHECK(cudaHostAlloc(&h_pf_routed, (size_t)CED_CONE_MAX * H_DIM * 2, cudaHostAllocPortable));
        }
        CUDA_CHECK(cudaHostAlloc(&h_dec_meta_pin, sizeof(DecodeMetaDev), cudaHostAllocPortable));
        // Allocate once, outside inference. Keep the existing pageable path
        // if the optional host reservation is unavailable.
        if (const size_t n = hybridafd::PrefixMirror::reservation(prefix_bytes_cap)) {
            uint8_t* pin = nullptr;
            const cudaError_t status = cudaHostAlloc(&pin, n, cudaHostAllocPortable);
            if (status == cudaErrorMemoryAllocation) {
                const cudaError_t last = cudaGetLastError();
                if (last != cudaSuccess && last != status) CUDA_CHECK(last);
                fprintf(stderr, "[afd_engine] prefix mirror unavailable, using pageable snapshots\n");
            } else {
                CUDA_CHECK(status);
                prefix_pin.reset(pin);
                prefix_mirror.bind(pin, n);
                fprintf(stderr, "[afd_engine] prefix mirror reserved %zu bytes within host cache\n", n);
            }
        }
        CUDA_CHECK(cudaHostAlloc(&h_dec_meta_mb[0], sizeof(DecodeMetaDev), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_dec_meta_mb[1], sizeof(DecodeMetaDev), cudaHostAllocPortable));

        slot_host.resize(max_slots);
        start_workers();

        // RoPE tables
        std::vector<float> win_tbl, comp_tbl;
        build_rope_tables(win_tbl, comp_tbl, max_context);
        run_both([&](int r) {
            auto& ctx = rc[r];
            ctx.rope_win  = ctx.dev_alloc<float>(win_tbl.size());
            ctx.rope_comp = ctx.dev_alloc<float>(comp_tbl.size());
            CUDA_CHECK(cudaMemcpy(ctx.rope_win, win_tbl.data(), win_tbl.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ctx.rope_comp, comp_tbl.data(), comp_tbl.size() * 4, cudaMemcpyHostToDevice));
        });

        allocate_kv_and_scratch();
        load_weights();

        // Load Engram host tables (Rank 0 only in multi_host; Rank 1 receives via ncclBroadcast).
        const char* skip_eng = getenv("AFD_SKIP_ENGRAM");
        if ((!multi_host || my_rank == 0) && !spec.engram_layers.empty() && (!skip_eng || strcmp(skip_eng, "1") != 0)) {
            const char* sf_dir_env = getenv("AFD_ENGRAM_SF_DIR");
            if (sf_dir_env && sf_dir_env[0]) {
                const char* map_env = getenv("AFD_ENGRAM_MAP");
                std::string map_path = (map_env && map_env[0]) ? std::string(map_env) : (ckpt_dir + "/engram-token-map.bin");
                const char* pin_env = getenv("AFD_ENGRAM_PIN_SCALES");
                bool pin_l1 = !(pin_env && strcmp(pin_env, "0") == 0);
                engram.load_safetensors_disk(sf_dir_env, map_path, pin_l1);
            } else {
                const char* offload_env = getenv("AFD_ENGRAM_OFFLOAD");
                const char* async_l14 = getenv("AFD_ENGRAM_L14_ASYNC_DISK");
                if (offload_env && offload_env[0]) {
                    engram.load_with_mode(ckpt_dir, EngramHostEngine::parse_offload_mode(offload_env), true, "");
                } else if (async_l14 && (strcmp(async_l14, "1") == 0 || strcmp(async_l14, "true") == 0)) {
                    engram.load_with_mode(ckpt_dir, EngramHostEngine::OffloadMode::L14Nvme, true, "");
                } else {
                    engram.load_with_mode(ckpt_dir, EngramHostEngine::OffloadMode::Auto, true, "");
                }
            }
        }
        has_engram_flag = engram.is_loaded();
        l14_async_flag  = engram.l14_async_disk;
        if (multi_host) {
            struct EngSync { uint8_t has_e; uint8_t l14_a; };
            if (my_rank == 0) {
                EngSync es{ static_cast<uint8_t>(has_engram_flag ? 1 : 0), static_cast<uint8_t>(l14_async_flag ? 1 : 0) };
                tp2_ctrl.send_pod(es);
            } else {
                EngSync es{};
                tp2_ctrl.recv_pod_idle_aware(es);
                has_engram_flag = (es.has_e != 0);
                l14_async_flag  = (es.l14_a != 0);
            }
        }

        // Connect to Mac Metal 4 / NAX Routed-MoE Worker (Rank 0 only in multi_host; skipped when K == NUM_LAYERS)
        if ((!multi_host || my_rank == 0) && K < NUM_LAYERS) {
            const bool want_fp8_wire = (cfg.prefill_compress == 2u);
            AfdDualNicConfig dual_cfg{};
            dual_cfg.enabled = (cfg.link_topology == AFD_LINK_DUAL_10GBE_STRIPED);
            if (cfg.nic0_iface && cfg.nic0_iface[0]) dual_cfg.nic0_iface = cfg.nic0_iface;
            if (cfg.nic0_src_ip && cfg.nic0_src_ip[0]) dual_cfg.nic0_src_ip = cfg.nic0_src_ip;
            if (cfg.nic1_iface && cfg.nic1_iface[0]) dual_cfg.nic1_iface = cfg.nic1_iface;
            if (cfg.nic1_src_ip && cfg.nic1_src_ip[0]) dual_cfg.nic1_src_ip = cfg.nic1_src_ip;
            if (cfg.peer1_host && cfg.peer1_host[0]) dual_cfg.peer1_host = cfg.peer1_host;
            dual_cfg.peer1_port = cfg.peer1_port;
            mac.connect_peer(peer_host, cfg.peer_port ? cfg.peer_port : AFD_DEFAULT_PORT,
                             cfg.transport, cfg.mtu ? cfg.mtu : 1500, cfg.prefill_compress != 0,
                             H_DIM, TOPK, want_fp8_wire, &dual_cfg, EXP_W_FULL, N_EXPERTS, NUM_LAYERS, spec.fp4_mode);
        }

        for (uint32_t s = 0; s < max_slots; ++s) reset_slot(s);

        for (uint32_t r = rank_begin(); r < rank_end(); ++r) {
            rc[r].update_peak_vram();
            size_t free_b = 0, tot_b = 0;
            CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
            CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            fprintf(stderr, "[afd_engine] GPU%u READY: alloc=%.2f GiB, driver_used=%.2f / %.2f GiB (free=%.2f GiB)\n",
                    r, rc[r].alloc_bytes / double(1ULL << 30),
                    (tot_b - free_b) / double(1ULL << 30), tot_b / double(1ULL << 30), free_b / double(1ULL << 30));
        }
        if (multi_host) {
            if (my_rank == 1) {
                R1Mem m{ rc[1].alloc_bytes, rc[1].last_vram_used, rc[1].peak_vram_used, rc[1].vram_total };
                tp2_ctrl.send_pod(m);
            } else {
                R1Mem m{};
                tp2_ctrl.recv_pod_idle_aware(m);
                r1_alloc_bytes.store(m.alloc, std::memory_order_relaxed);
                r1_vram_used.store(m.used, std::memory_order_relaxed);
                r1_vram_peak.store(m.peak, std::memory_order_relaxed);
                r1_vram_total.store(m.tot, std::memory_order_relaxed);
            }
        }
        fprintf(stderr, "[afd_engine] Host RSS=%.2f GiB (HWM=%.2f GiB)\n",
                read_proc_kb("VmRSS:") / double(1ULL << 30), read_proc_kb("VmHWM:") / double(1ULL << 30));
    }

    void allocate_kv_and_scratch() {
        run_both([&](int r) {
            auto& ctx = rc[r];
            ctx.pool_r2_cap = max_context / 2 + 1;
            ctx.pool_r1_cap = max_context;
            ctx.max_blocks  = (max_context + 7u) / 8u;
            ctx.slots.resize(max_slots);

            for (uint32_t s = 0; s < max_slots; ++s) {
                ctx.slots[s].windows.assign(NUM_LAYERS, nullptr);
                for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                    ctx.slots[s].windows[l] = ctx.dev_alloc<uint16_t>((size_t)2 * WIN_SLOTS * HEAD_DIM);
                }
                for (uint32_t k = 0; k < 3; ++k) {
                    ctx.slots[s].pools[k]   = ctx.dev_alloc<uint16_t>((size_t)ctx.pool_r2_cap * HEAD_DIM);
                    ctx.slots[s].keys[k]    = ctx.dev_alloc<uint8_t>((size_t)ctx.pool_r2_cap * 68);
                    ctx.slots[s].carries[k] = ctx.dev_alloc<float>(4 * HEAD_DIM);
                    ctx.slots[s].inputs[k]  = ctx.dev_alloc<float>(2 * MAX_DEC_ROWS * HEAD_DIM);
                }
                ctx.slots[s].pools[3] = ctx.dev_alloc<uint16_t>((size_t)ctx.pool_r1_cap * HEAD_DIM);
                ctx.slots[s].keys[3]  = ctx.dev_alloc<uint8_t>((size_t)ctx.pool_r1_cap * 68);
            }

            std::vector<uint16_t*> wptrs(max_slots), pptrs(max_slots);
            std::vector<uint8_t*>  kptrs(max_slots);
            std::vector<float*>    cptrs(max_slots), iptrs(max_slots);
            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                for (uint32_t s = 0; s < max_slots; ++s) wptrs[s] = ctx.slots[s].windows[l];
                ctx.d_win_ptrs[l] = ctx.dev_alloc<uint16_t*>(max_slots);
                CUDA_CHECK(cudaMemcpy(ctx.d_win_ptrs[l], wptrs.data(), max_slots * sizeof(uint16_t*), cudaMemcpyHostToDevice));
            }
            for (uint32_t k = 0; k < 4; ++k) {
                for (uint32_t s = 0; s < max_slots; ++s) {
                    pptrs[s] = ctx.slots[s].pools[k];
                    kptrs[s] = ctx.slots[s].keys[k];
                }
                ctx.d_pool_ptrs[k] = ctx.dev_alloc<uint16_t*>(max_slots);
                ctx.d_key_ptrs[k]  = ctx.dev_alloc<uint8_t*>(max_slots);
                CUDA_CHECK(cudaMemcpy(ctx.d_pool_ptrs[k], pptrs.data(), max_slots * sizeof(uint16_t*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ctx.d_key_ptrs[k],  kptrs.data(), max_slots * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                if (k < 3) {
                    for (uint32_t s = 0; s < max_slots; ++s) {
                        cptrs[s] = ctx.slots[s].carries[k];
                        iptrs[s] = ctx.slots[s].inputs[k];
                    }
                    ctx.d_carry_ptrs[k] = ctx.dev_alloc<float*>(max_slots);
                    ctx.d_input_ptrs[k] = ctx.dev_alloc<float*>(max_slots);
                    CUDA_CHECK(cudaMemcpy(ctx.d_carry_ptrs[k], cptrs.data(), max_slots * sizeof(float*), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(ctx.d_input_ptrs[k], iptrs.data(), max_slots * sizeof(float*), cudaMemcpyHostToDevice));
                }
            }

            const size_t R = PREFILL_CHUNK;
            ctx.d_ids      = ctx.dev_alloc<uint32_t>(R);
            ctx.d_vis_src  = ctx.dev_alloc<int32_t>(R);
            ctx.d_is_image = ctx.dev_alloc<uint8_t>(std::max<size_t>(R, CED_CONE_MAX));
            ctx.d_pos      = ctx.dev_alloc<int32_t>(R);
            ctx.d_cpos     = ctx.dev_alloc<int32_t>(R);
            ctx.d_dest     = ctx.dev_alloc<int32_t>(R);
            ctx.d_vis      = ctx.dev_alloc<int32_t>(R);
            ctx.d_row_slot = ctx.dev_alloc<int32_t>(R);
            ctx.d_seg_base = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);
            ctx.d_seg_rows = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);
            ctx.d_seg_slot = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);

            ctx.d_streams[0] = ctx.dev_alloc<uint16_t>(R * 4 * H_DIM);
            ctx.d_streams[1] = ctx.dev_alloc<uint16_t>(R * 4 * H_DIM);
            ctx.d_pres[0]    = ctx.dev_alloc<float>(R * 4);
            ctx.d_pres[1]    = ctx.dev_alloc<float>(R * 4);
            ctx.d_x1         = ctx.dev_alloc<uint16_t>(R * 4 * H_DIM);
            ctx.d_mix_a_pre  = ctx.dev_alloc<float>(R * 4);
            ctx.d_mix_a_post = ctx.dev_alloc<float>(R * 4);
            ctx.d_mix_a_comb = ctx.dev_alloc<float>(R * 16);
            ctx.d_mix_f_post = ctx.dev_alloc<float>(R * 4);
            ctx.d_mix_f_comb = ctx.dev_alloc<float>(R * 16);

            ctx.d_h     = ctx.dev_alloc<uint16_t>(R * H_DIM);
            ctx.d_hn    = ctx.dev_alloc<uint16_t>(R * H_DIM);
            const size_t q_fp8_w = std::max<size_t>(
                std::max<size_t>(H_DIM, ENGRAM_ROW_W),
                (size_t)O_GROUPS_L * O_LORA);
            ctx.d_q_fp8 = ctx.dev_alloc<uint8_t>(R * q_fp8_w);
            ctx.d_s_fp8 = ctx.dev_alloc<uint8_t>(R * (q_fp8_w / 32u));
            ctx.d_qa    = ctx.dev_alloc<uint16_t>(R * Q_LORA);
            const size_t qr_fp8_w = std::max<size_t>(Q_LORA, EXP_W_LOCAL);
            ctx.d_qr_q  = ctx.dev_alloc<uint8_t>(R * qr_fp8_w);
            ctx.d_qr_s  = ctx.dev_alloc<uint8_t>(R * (qr_fp8_w / 32u));
            ctx.d_q     = ctx.dev_alloc<uint16_t>(R * HEADS_LOCAL * HEAD_DIM);
            ctx.d_kv    = ctx.dev_alloc<uint16_t>(R * HEAD_DIM);
            ctx.d_wlin  = ctx.dev_alloc<uint16_t>((127 + R) * HEAD_DIM);
            ctx.d_cf    = ctx.dev_alloc<float>(R * HEAD_DIM);
            ctx.d_cg    = ctx.dev_alloc<float>(R * HEAD_DIM);
            ctx.d_lat   = ctx.dev_alloc<uint16_t>(R * HEAD_DIM);
            ctx.d_latn  = ctx.dev_alloc<uint16_t>(R * HEAD_DIM);
            ctx.d_latr  = ctx.dev_alloc<uint16_t>(R * HEAD_DIM);
            ctx.d_ik    = ctx.dev_alloc<uint16_t>(R * IX_DIM);
            ctx.d_ikn   = ctx.dev_alloc<uint16_t>(R * IX_DIM);
            ctx.d_ixq   = ctx.dev_alloc<uint16_t>(R * IX_HEADS * IX_DIM);
            ctx.d_ixqc  = ctx.dev_alloc<uint8_t>(R * (IX_HEADS * IX_DIM / 2));
            ctx.d_ixqs  = ctx.dev_alloc<uint8_t>(R * (IX_HEADS * IX_DIM / 32));
            ctx.d_ixw   = ctx.dev_alloc<uint16_t>(R * IX_HEADS);

            size_t score_elems = std::max<size_t>((size_t)IX_PF_ROWS_R2 * ctx.pool_r2_cap,
                                                  (size_t)MAX_DEC_ROWS * ctx.pool_r1_cap);
            ctx.d_scores   = ctx.dev_alloc<float>(score_elems);
            ctx.d_cand_kd  = ctx.dev_alloc<uint32_t>((size_t)MAX_DEC_ROWS * ctx.max_blocks);
            ctx.d_cmask_pf = ctx.dev_alloc<uint8_t>((size_t)CED_CONE_MAX * ctx.max_blocks);
            ctx.d_sel      = ctx.dev_alloc<int32_t>(R * 512);
            ctx.d_o        = ctx.dev_alloc<uint16_t>(R * HEADS_LOCAL * HEAD_DIM);
            ctx.d_oq_q     = ctx.dev_alloc<uint8_t>(O_GROUPS_L * R * 4096);
            ctx.d_oq_s     = ctx.dev_alloc<uint8_t>(O_GROUPS_L * R * 128);
            ctx.d_oa       = ctx.dev_alloc<uint16_t>(O_GROUPS_L * R * O_LORA);
            ctx.d_aout_f32 = ctx.dev_alloc<float>(R * H_DIM);
            ctx.d_aout     = ctx.dev_alloc<uint16_t>(R * H_DIM);

            ctx.d_gate_logits = ctx.dev_alloc<float>(R * N_EXPERTS);
            ctx.d_picks    = ctx.dev_alloc<int32_t>(R * TOPK);
            ctx.d_wts      = ctx.dev_alloc<float>(R * TOPK);
            ctx.d_off      = ctx.dev_alloc<int32_t>(N_EXPERTS + 1);
            ctx.d_erow     = ctx.dev_alloc<int32_t>(R * TOPK);
            ctx.d_ek       = ctx.dev_alloc<int32_t>(R * TOPK);
            ctx.d_ewt      = ctx.dev_alloc<float>(R * TOPK);
            ctx.d_tiles    = ctx.dev_alloc<int2>(R * TOPK + N_EXPERTS);
            ctx.d_ntiles   = ctx.dev_alloc<int32_t>(1);
            ctx.d_tiles128 = ctx.dev_alloc<int2>(R * TOPK + N_EXPERTS);
            ctx.d_ntiles128 = ctx.dev_alloc<int32_t>(1);
            ctx.d_active_e = ctx.dev_alloc<int32_t>(N_EXPERTS);
            ctx.d_nactive  = ctx.dev_alloc<int32_t>(1);
            ctx.d_eout_dec = ctx.dev_alloc<float>(R * TOPK * H_DIM);
            ctx.d_hc_part  = ctx.dev_alloc<float>(MAX_DEC_ROWS * 160 * 25);
            ctx.d_bf16_sk  = ctx.dev_alloc<float>(8 * MAX_DEC_ROWS * 512);
            ctx.d_q2       = ctx.dev_alloc<uint8_t>(R * TOPK * EXP_W_LOCAL);
            ctx.d_s2       = ctx.dev_alloc<uint8_t>(R * TOPK * (EXP_W_LOCAL / 32));
            ctx.d_sg       = ctx.dev_alloc<uint16_t>(R * EXP_W_LOCAL);
            ctx.d_su       = ctx.dev_alloc<uint16_t>(R * EXP_W_LOCAL);
            ctx.d_yr_f32   = ctx.dev_alloc<float>(R * H_DIM);
            ctx.d_sout_f32 = ctx.dev_alloc<float>(R * H_DIM);
            ctx.d_mout     = ctx.dev_alloc<uint16_t>(R * H_DIM);
            ctx.d_routed_pf = ctx.dev_alloc<uint16_t>((size_t)CED_CONE_MAX * H_DIM);

            ctx.d_ced_tail_x   = ctx.dev_alloc<uint16_t>((size_t)CED_CONE_MAX * 4 * H_DIM);
            ctx.d_ced_tail_pre = ctx.dev_alloc<float>((size_t)CED_CONE_MAX * 4);
            ctx.d_pf_taps      = ctx.dev_alloc<uint16_t>(128ULL * 3 * H_DIM);

            ctx.d_hf           = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * H_DIM);
            ctx.d_hfn          = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * H_DIM);
            ctx.d_logits_local = ctx.dev_alloc<float>((size_t)MAX_DEC_ROWS * VOCAB_LOCAL);
            if (r == 0) {
                if (multi_host) {
                    ctx.d_logits_peer = ctx.dev_alloc<float>((size_t)MAX_DEC_ROWS * VOCAB_LOCAL);
                }
                ctx.d_logits_full = ctx.dev_alloc<float>((size_t)DSPARK_MAX_ROWS * VOCAB_SIZE);
            }

            for (int i = 0; i < 2; ++i) {
                ctx.d_p2p_my[i] = ctx.dev_alloc<float>(MAX_DEC_ROWS * H_DIM);
                ctx.d_p2p_rx[i] = ctx.dev_alloc<float>(MAX_DEC_ROWS * H_DIM);
            }
            ctx.d_p2p_flags  = ctx.dev_alloc<uint32_t>(256);
            ctx.d_p2p_arrive = ctx.dev_alloc<uint32_t>(256);
            CUDA_CHECK(cudaMemset(ctx.d_p2p_flags, 0, 256 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(ctx.d_p2p_arrive, 0, 256 * sizeof(uint32_t)));
            ctx.d_dec_meta   = ctx.dev_alloc<DecodeMetaDev>(1);
            ctx.d_csa_pacc   = ctx.dev_alloc<float>((size_t)MAX_DEC_ROWS * HEADS_LOCAL * sm120::CSA2_SPLITS * HEAD_DIM);
            ctx.d_csa_pm     = ctx.dev_alloc<float>((size_t)MAX_DEC_ROWS * HEADS_LOCAL * sm120::CSA2_SPLITS);
            ctx.d_csa_pl     = ctx.dev_alloc<float>((size_t)MAX_DEC_ROWS * HEADS_LOCAL * sm120::CSA2_SPLITS);
            ctx.d_csa_pcnt   = ctx.dev_alloc<uint32_t>((size_t)MAX_DEC_ROWS * HEADS_LOCAL * sm120::CSA2_SPLITS);
            for (int k = 0; k < 4; ++k) ctx.d_pf_rx_half[k] = ctx.dev_alloc<float>(1024u * H_DIM);

            ctx.d_engram_in_l1  = ctx.dev_alloc<uint16_t>(R * ENGRAM_ROW_W);
            ctx.d_engram_in_l14 = ctx.dev_alloc<uint16_t>(R * ENGRAM_ROW_W);
            ctx.d_engram_kv     = ctx.dev_alloc<uint16_t>(R * (ENGRAM_KV_DIM ? ENGRAM_KV_DIM : 1u));
            ctx.d_engram_gate   = ctx.dev_alloc<float>(R * 4);

            // 2 independent upper-layer microbatch buffers
            for (int m = 0; m < 2; ++m) {
                auto& u = ctx.mb[m];
                u.d_streams[0] = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * 4 * H_DIM);
                u.d_streams[1] = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * 4 * H_DIM);
                u.d_pres[0]    = ctx.dev_alloc<float>(MAX_DEC_ROWS * 4);
                u.d_pres[1]    = ctx.dev_alloc<float>(MAX_DEC_ROWS * 4);
                u.d_x1         = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * 4 * H_DIM);
                u.d_mix_a_pre  = ctx.dev_alloc<float>(MAX_DEC_ROWS * 4);
                u.d_mix_a_post = ctx.dev_alloc<float>(MAX_DEC_ROWS * 4);
                u.d_mix_a_comb = ctx.dev_alloc<float>(MAX_DEC_ROWS * 16);
                u.d_mix_f_post = ctx.dev_alloc<float>(MAX_DEC_ROWS * 4);
                u.d_mix_f_comb = ctx.dev_alloc<float>(MAX_DEC_ROWS * 16);
                u.d_hn         = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * H_DIM);
                u.d_picks      = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS * TOPK);
                u.d_wts        = ctx.dev_alloc<float>(MAX_DEC_ROWS * TOPK);
                u.d_sout_f32     = ctx.dev_alloc<float>(MAX_DEC_ROWS * H_DIM);
                u.d_sout_peer_rx = ctx.dev_alloc<float>(MAX_DEC_ROWS * H_DIM);
                u.d_routed_bf16  = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * H_DIM);
                u.d_sel          = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS * 512);
                u.d_cmask        = ctx.dev_alloc<uint8_t>((size_t)MAX_DEC_ROWS * ctx.max_blocks);
                u.d_pos          = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_cpos         = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_dest         = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_vis          = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_vis_r2       = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_row_slot     = ctx.dev_alloc<int32_t>(MAX_DEC_ROWS);
                u.d_max_vis      = ctx.dev_alloc<uint32_t>(1);
                u.d_max_vis_r2   = ctx.dev_alloc<uint32_t>(1);
                u.d_seg_base     = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);
                u.d_seg_rows     = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);
                u.d_seg_slot     = ctx.dev_alloc<int32_t>(AFD_API_MAX_SLOTS);
                u.d_taps         = ctx.dev_alloc<uint16_t>(MAX_DEC_ROWS * 3 * H_DIM);
            }

            // DSpark rings & scratch
            if (use_dspark_flag) {
                size_t ring_rows = (size_t)max_slots * (DSPARK_WINDOW + DSPARK_MAX_BLOCK);
                for (uint32_t i = 0; i < DSPARK_LAYERS; ++i) {
                    ctx.d_dspark_rings[i] = ctx.dev_alloc<uint16_t>(ring_rows * HEAD_DIM);
                    CUDA_CHECK(cudaMemset(ctx.d_dspark_rings[i], 0, ring_rows * HEAD_DIM * 2));
                }
                ctx.d_dspark_taps_in = ctx.dev_alloc<uint16_t>(128ULL * 3 * H_DIM);
                ctx.d_dspark_taps_q  = ctx.dev_alloc<uint8_t>(128ULL * 3 * H_DIM);
                ctx.d_dspark_taps_s  = ctx.dev_alloc<uint8_t>(128ULL * (3 * H_DIM / 32));
                ctx.d_dspark_pos     = ctx.dev_alloc<int32_t>(128);
                ctx.d_dspark_dest    = ctx.dev_alloc<int32_t>(128);
                ctx.d_dspark_asks    = ctx.dev_alloc<k_afd::DsparkAttnAsk>(AFD_API_MAX_SLOTS);
                ctx.d_dspark_ids     = ctx.dev_alloc<uint32_t>(DSPARK_MAX_ROWS);
                if (r == 0) {
                    ctx.d_mk_asks   = ctx.dev_alloc<k_afd::MarkovAskDev>(AFD_API_MAX_SLOTS);
                    ctx.d_mk_hid    = ctx.dev_alloc<float>(DSPARK_MAX_ROWS);
                    ctx.d_mk_ps     = ctx.dev_alloc<float>(AFD_API_MAX_SLOTS * 256);
                    ctx.d_mk_pz     = ctx.dev_alloc<float>(AFD_API_MAX_SLOTS * 256);
                    ctx.d_mk_pid    = ctx.dev_alloc<uint32_t>(AFD_API_MAX_SLOTS * 256);
                    ctx.d_mk_drafts = ctx.dev_alloc<uint32_t>(DSPARK_MAX_ROWS);
                    ctx.d_mk_conf   = ctx.dev_alloc<float>(DSPARK_MAX_ROWS);
                    ctx.d_mk_cand   = ctx.dev_alloc<int32_t>(DSPARK_MAX_ROWS * AFD_API_DSPARK_CAND);
                    ctx.d_mk_base   = ctx.dev_alloc<float>(DSPARK_MAX_ROWS * AFD_API_DSPARK_CAND);
                }
            }
        });
    }

    float* upload_as_f32(SafeTensorsFile& sf, const std::string& name, int r, uint64_t row0 = 0, uint64_t nrows = 0, uint64_t row_elems = 0, uint64_t expected_elems = 0) {
        const auto& t = sf.need(name);
        uint64_t total_elems = 1;
        for (auto d : t.shape) {
            if (d < 0) throw std::runtime_error("Negative shape dim for " + name);
            uint64_t ud = (uint64_t)d;
            if (ud > 0 && total_elems > UINT64_MAX / ud)
                throw std::runtime_error("Shape product overflow for " + name);
            total_elems *= ud;
        }
        if (nrows > 0 && row_elems > 0 && (row0 > UINT64_MAX / row_elems || nrows > UINT64_MAX / row_elems))
            throw std::runtime_error("Slice element overflow for " + name);
        uint64_t off_elems = (nrows > 0) ? (row0 * row_elems) : 0;
        uint64_t cnt_elems = (nrows > 0) ? (nrows * row_elems) : total_elems;
        if (expected_elems > 0 && cnt_elems != expected_elems) {
            throw std::runtime_error("Element count mismatch for " + name + ": got " +
                std::to_string(cnt_elems) + ", expected " + std::to_string(expected_elems));
        }
        if (cnt_elems == 0 || cnt_elems > (1ULL << 30)) {
            throw std::runtime_error("Invalid element count for " + name);
        }
        std::vector<float> fbuf((size_t)cnt_elems);
        if (t.dtype == "F32") {
            sf.read_raw(t, fbuf.data(), off_elems * 4, cnt_elems * 4);
        } else if (t.dtype == "BF16") {
            std::vector<uint16_t> bbuf((size_t)cnt_elems);
            sf.read_raw(t, bbuf.data(), off_elems * 2, cnt_elems * 2);
            for (size_t i = 0; i < (size_t)cnt_elems; ++i) {
                uint32_t u = (uint32_t)bbuf[i] << 16;
                memcpy(&fbuf[i], &u, 4);
            }
        } else {
            throw std::runtime_error("Unsupported dtype for f32 load: " + name);
        }
        CUDA_CHECK(cudaSetDevice(dev_of(r)));
        float* d = rc[r].dev_alloc<float>((size_t)cnt_elems);
        CUDA_CHECK(cudaMemcpy(d, fbuf.data(), (size_t)cnt_elems * 4, cudaMemcpyHostToDevice));
        return d;
    }

    uint16_t* upload_bf16(SafeTensorsFile& sf, const std::string& name, int r, uint64_t expected_elems) {
        std::vector<uint16_t> buf(expected_elems);
        sf.read_full(name, buf.data(), expected_elems * 2);
        CUDA_CHECK(cudaSetDevice(dev_of(r)));
        uint16_t* d = rc[r].dev_alloc<uint16_t>(expected_elems);
        CUDA_CHECK(cudaMemcpy(d, buf.data(), expected_elems * 2, cudaMemcpyHostToDevice));
        return d;
    }

    Fp8Weight upload_fp8(SafeTensorsFile& sf, const std::string& prefix, int r, uint64_t N_full, uint64_t K_full, int mode) {
        std::string wn = prefix + ".weight", sn = prefix + ".scale";
        Fp8Weight fw;
        CUDA_CHECK(cudaSetDevice(dev_of(r)));
        std::vector<uint8_t> tmp, buf;
        const int eff_mode = (TP_WORLD == 1u) ? 0 : mode;
        if (eff_mode == 0) {
            buf.resize(N_full * K_full);
            sf.read_full(wn, buf.data(), buf.size());
            fw.w = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.w, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            buf.resize((N_full / 32) * (K_full / 32));
            sf.read_full(sn, buf.data(), buf.size());
            fw.s = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.s, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        } else if (eff_mode == 1) {
            uint64_t N_loc = N_full / 2;
            buf.resize(N_loc * K_full);
            sf.read_rows(wn, buf.data(), r * N_loc, N_loc, K_full);
            fw.w = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.w, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            uint64_t sb_loc = N_loc / 32, g = K_full / 32;
            buf.resize(sb_loc * g);
            sf.read_rows(sn, buf.data(), r * sb_loc, sb_loc, g);
            fw.s = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.s, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        } else {
            uint64_t K_loc = K_full / 2;
            buf.resize(N_full * K_loc);
            sf.read_cols(wn, buf.data(), N_full, K_full, r * K_loc, K_loc, tmp);
            fw.w = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.w, buf.data(), buf.size(), cudaMemcpyHostToDevice));
            uint64_t g_full = K_full / 32, g_loc = K_loc / 32;
            buf.resize((N_full / 32) * g_loc);
            sf.read_cols(sn, buf.data(), N_full / 32, g_full, r * g_loc, g_loc, tmp);
            fw.s = rc[r].dev_alloc<uint8_t>(buf.size());
            CUDA_CHECK(cudaMemcpy(fw.s, buf.data(), buf.size(), cudaMemcpyHostToDevice));
        }
        return fw;
    }

    void load_layer_nonrouted(SafeTensorsFile& sf, const std::string& pfx, LayerWeights& lw, int r,
                              uint32_t n_exp, bool has_kv_src, bool has_wgate, bool has_ix_src, bool has_engram) {
        lw.attn_norm = upload_as_f32(sf, pfx + ".attn_norm.weight", r, 0, 0, 0, H_DIM);
        lw.ffn_norm  = upload_as_f32(sf, pfx + ".ffn_norm.weight", r, 0, 0, 0, H_DIM);
        lw.q_norm    = upload_as_f32(sf, pfx + ".attn.q_norm.weight", r, 0, 0, 0, Q_LORA);
        lw.kv_norm   = upload_as_f32(sf, pfx + ".attn.kv_norm.weight", r, 0, 0, 0, HEAD_DIM);
        lw.hc_attn_fn    = upload_as_f32(sf, pfx + ".hc_attn_fn", r);
        lw.hc_attn_scale = upload_as_f32(sf, pfx + ".hc_attn_scale", r);
        lw.hc_attn_base  = upload_as_f32(sf, pfx + ".hc_attn_base", r);
        lw.hc_ffn_fn     = upload_as_f32(sf, pfx + ".hc_ffn_fn", r);
        lw.hc_ffn_scale  = upload_as_f32(sf, pfx + ".hc_ffn_scale", r);
        lw.hc_ffn_base   = upload_as_f32(sf, pfx + ".hc_ffn_base", r);
        lw.sink          = upload_as_f32(sf, pfx + ".attn.attn_sink", r, r * HEADS_LOCAL, HEADS_LOCAL, 1);

        lw.wq_a = upload_fp8(sf, pfx + ".attn.wq_a", r, Q_LORA, H_DIM, 0);
        lw.wkv  = upload_fp8(sf, pfx + ".attn.wkv",  r, HEAD_DIM, H_DIM, 0);
        lw.wq_b = upload_fp8(sf, pfx + ".attn.wq_b", r, HEADS_FULL * HEAD_DIM, Q_LORA, 1);
        lw.wo_a = upload_fp8(sf, pfx + ".attn.wo_a", r, 8 * O_LORA, 4096, 1);
        lw.wo_b = upload_fp8(sf, pfx + ".attn.wo_b", r, H_DIM, 8 * O_LORA, 2);

        if (has_kv_src) {
            lw.comp_wkv  = upload_bf16(sf, pfx + ".attn.compressor.wkv.weight", r, (size_t)HEAD_DIM * H_DIM);
            if (has_wgate) lw.comp_wgate = upload_bf16(sf, pfx + ".attn.compressor.wgate.weight", r, (size_t)HEAD_DIM * H_DIM);
            lw.comp_norm = upload_as_f32(sf, pfx + ".attn.compressor.norm.weight", r);
            lw.ix_wk     = upload_bf16(sf, pfx + ".attn.indexer.wk.weight", r, (size_t)IX_DIM * HEAD_DIM);
            lw.ix_k_norm = upload_as_f32(sf, pfx + ".attn.indexer.k_norm.weight", r);
        }
        if (has_ix_src) {
            lw.ix_wq_b = upload_fp8(sf, pfx + ".attn.indexer.wq_b", r, IX_HEADS * IX_DIM, Q_LORA, 0);
            lw.ix_wp   = upload_bf16(sf, pfx + ".attn.indexer.weights_proj.weight", r, (size_t)IX_HEADS * H_DIM);
        }
        lw.gate_w    = upload_bf16(sf, pfx + ".ffn.gate.weight", r, (size_t)n_exp * H_DIM);
        lw.gate_b    = upload_as_f32(sf, pfx + ".ffn.gate.bias", r);
        if (sf.has(pfx + ".ffn.gate.bias_vl")) {
            lw.gate_bvl = upload_as_f32(sf, pfx + ".ffn.gate.bias_vl", r);
        }
        lw.routed_fmt = (spec.fp4_mode == AFD_QUANT_NVFP4)
            ? LayerWeights::RoutedMoEFormat::Nvfp4
            : LayerWeights::RoutedMoEFormat::Mxfp4;
        lw.shared_w1 = upload_fp8(sf, pfx + ".ffn.shared_experts.w1", r, EXP_W_FULL, H_DIM, 1);
        lw.shared_w3 = upload_fp8(sf, pfx + ".ffn.shared_experts.w3", r, EXP_W_FULL, H_DIM, 1);
        lw.shared_w2 = upload_fp8(sf, pfx + ".ffn.shared_experts.w2", r, H_DIM, EXP_W_FULL, 2);
        if (has_engram) {
            SafeTensorsFile eng_sf;
            SafeTensorsFile* esf = &sf;
            if (!sf.has(pfx + ".engram.wkv.weight")) {
                eng_sf.open(ckpt_dir + "/model-engram-proj.safetensors");
                esf = &eng_sf;
            }
            lw.engram_wkv = upload_fp8(*esf, pfx + ".engram.wkv", r, ENGRAM_KV_DIM, ENGRAM_ROW_W, 0);
            lw.engram_q   = upload_bf16(*esf, pfx + ".engram.q_weight", r, 4 * H_DIM);
            lw.engram_k   = upload_bf16(*esf, pfx + ".engram.k_weight", r, 4 * H_DIM);
        }
    }

    void load_experts_tp(SafeTensorsFile& sf, const std::string& pfx, LayerWeights& lw0, LayerWeights* lw1_opt, uint32_t n_exp) {
        const auto& lay = exp_layout;
        const size_t h_s_row = (lay.fp4_mode == 1u) ? lay.h_s16 : lay.h_s32;
        const size_t i_s_row = (lay.fp4_mode == 1u) ? lay.i_s16 : lay.i_s32;

        if (TP_WORLD == 1u) {
            std::vector<uint8_t> stage(lay.stride);
            CUDA_CHECK(cudaSetDevice(0));
            lw0.experts_pack = rc[0].dev_alloc<uint8_t>((size_t)n_exp * lay.stride);
            for (uint32_t e = 0; e < n_exp; ++e) {
                std::string epfx = pfx + ".ffn.experts." + std::to_string(e);
                sf.read_full(epfx + ".w1.weight", stage.data() + lay.w1_off, lay.w1_bytes);
                sf.read_full(epfx + ".w1.scale",  stage.data() + lay.s1_off, lay.s1_bytes);
                sf.read_full(epfx + ".w3.weight", stage.data() + lay.w3_off, lay.w1_bytes);
                sf.read_full(epfx + ".w3.scale",  stage.data() + lay.s3_off, lay.s1_bytes);
                sf.read_full(epfx + ".w2.weight", stage.data() + lay.w2_off, lay.w2_bytes);
                sf.read_full(epfx + ".w2.scale",  stage.data() + lay.s2_off, lay.s2_bytes);
                CUDA_CHECK(cudaMemcpy(lw0.experts_pack + (size_t)e * lay.stride, stage.data(), lay.stride, cudaMemcpyHostToDevice));
            }
            return;
        }

        if (multi_host) {
            LayerWeights& lw = (my_rank == 0) ? lw0 : *lw1_opt;
            std::vector<uint8_t> stage(lay.stride);
            const size_t full_i_fp4 = (size_t)EXP_W_FULL / 2u;
            const size_t full_i_s   = (size_t)EXP_W_FULL / (lay.fp4_mode == 1u ? 16u : 32u);
            std::vector<uint8_t> full_w2((size_t)H_DIM * full_i_fp4), full_s2((size_t)H_DIM * full_i_s);
            CUDA_CHECK(cudaSetDevice(0));
            lw.experts_pack = rc[my_rank].dev_alloc<uint8_t>((size_t)n_exp * lay.stride);
            const uint64_t row_off = (my_rank == 0) ? 0ULL : static_cast<uint64_t>(EXP_W_LOCAL);
            const size_t   col_off_w = (my_rank == 0) ? 0u : lay.i_fp4;
            const size_t   col_off_s = (my_rank == 0) ? 0u : i_s_row;
            for (uint32_t e = 0; e < n_exp; ++e) {
                std::string epfx = pfx + ".ffn.experts." + std::to_string(e);
                sf.read_rows(epfx + ".w1.weight", stage.data() + lay.w1_off, row_off, EXP_W_LOCAL, lay.h_fp4);
                sf.read_rows(epfx + ".w1.scale",  stage.data() + lay.s1_off, row_off, EXP_W_LOCAL, h_s_row);
                sf.read_rows(epfx + ".w3.weight", stage.data() + lay.w3_off, row_off, EXP_W_LOCAL, lay.h_fp4);
                sf.read_rows(epfx + ".w3.scale",  stage.data() + lay.s3_off, row_off, EXP_W_LOCAL, h_s_row);
                sf.read_full(epfx + ".w2.weight", full_w2.data(), full_w2.size());
                sf.read_full(epfx + ".w2.scale",  full_s2.data(), full_s2.size());
                uint8_t* w2_d = stage.data() + lay.w2_off;
                uint8_t* s2_d = stage.data() + lay.s2_off;
                for (uint32_t row = 0; row < H_DIM; ++row) {
                    memcpy(w2_d + (size_t)row * lay.i_fp4, full_w2.data() + (size_t)row * full_i_fp4 + col_off_w, lay.i_fp4);
                    memcpy(s2_d + (size_t)row * i_s_row,   full_s2.data() + (size_t)row * full_i_s   + col_off_s, i_s_row);
                }
                // Synchronous H2D: required on Grace Blackwell (GB10) unified-memory ATS where
                // cudaMemcpyAsync from pageable host memory does not block host buffer reuse!
                CUDA_CHECK(cudaMemcpy(lw.experts_pack + (size_t)e * lay.stride, stage.data(), lay.stride, cudaMemcpyHostToDevice));
            }
            return;
        }

        LayerWeights& lw1 = *lw1_opt;
        std::vector<uint8_t> exp_stage[2];
        exp_stage[0].resize(lay.stride);
        exp_stage[1].resize(lay.stride);
        const size_t full_i_fp4 = (size_t)EXP_W_FULL / 2u;
        const size_t full_i_s   = (size_t)EXP_W_FULL / (lay.fp4_mode == 1u ? 16u : 32u);
        std::vector<uint8_t> full_w2((size_t)H_DIM * full_i_fp4), full_s2((size_t)H_DIM * full_i_s);

        CUDA_CHECK(cudaSetDevice(0)); lw0.experts_pack = rc[0].dev_alloc<uint8_t>((size_t)n_exp * lay.stride);
        CUDA_CHECK(cudaSetDevice(1)); lw1.experts_pack = rc[1].dev_alloc<uint8_t>((size_t)n_exp * lay.stride);

        for (uint32_t e = 0; e < n_exp; ++e) {
            std::string epfx = pfx + ".ffn.experts." + std::to_string(e);
            sf.read_rows(epfx + ".w1.weight", exp_stage[0].data() + lay.w1_off, 0, EXP_W_LOCAL, lay.h_fp4);
            sf.read_rows(epfx + ".w1.weight", exp_stage[1].data() + lay.w1_off, EXP_W_LOCAL, EXP_W_LOCAL, lay.h_fp4);
            sf.read_rows(epfx + ".w1.scale",  exp_stage[0].data() + lay.s1_off, 0, EXP_W_LOCAL, h_s_row);
            sf.read_rows(epfx + ".w1.scale",  exp_stage[1].data() + lay.s1_off, EXP_W_LOCAL, EXP_W_LOCAL, h_s_row);
            sf.read_rows(epfx + ".w3.weight", exp_stage[0].data() + lay.w3_off, 0, EXP_W_LOCAL, lay.h_fp4);
            sf.read_rows(epfx + ".w3.weight", exp_stage[1].data() + lay.w3_off, EXP_W_LOCAL, EXP_W_LOCAL, lay.h_fp4);
            sf.read_rows(epfx + ".w3.scale",  exp_stage[0].data() + lay.s3_off, 0, EXP_W_LOCAL, h_s_row);
            sf.read_rows(epfx + ".w3.scale",  exp_stage[1].data() + lay.s3_off, EXP_W_LOCAL, EXP_W_LOCAL, h_s_row);

            sf.read_full(epfx + ".w2.weight", full_w2.data(), full_w2.size());
            sf.read_full(epfx + ".w2.scale",  full_s2.data(), full_s2.size());
            uint8_t* w2_0 = exp_stage[0].data() + lay.w2_off;
            uint8_t* w2_1 = exp_stage[1].data() + lay.w2_off;
            uint8_t* s2_0 = exp_stage[0].data() + lay.s2_off;
            uint8_t* s2_1 = exp_stage[1].data() + lay.s2_off;
            for (uint32_t row = 0; row < H_DIM; ++row) {
                memcpy(w2_0 + (size_t)row * lay.i_fp4, full_w2.data() + (size_t)row * full_i_fp4, lay.i_fp4);
                memcpy(w2_1 + (size_t)row * lay.i_fp4, full_w2.data() + (size_t)row * full_i_fp4 + lay.i_fp4, lay.i_fp4);
                memcpy(s2_0 + (size_t)row * i_s_row,   full_s2.data() + (size_t)row * full_i_s, i_s_row);
                memcpy(s2_1 + (size_t)row * i_s_row,   full_s2.data() + (size_t)row * full_i_s + i_s_row, i_s_row);
            }
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(lw0.experts_pack + (size_t)e * lay.stride, exp_stage[0].data(), lay.stride, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(lw1.experts_pack + (size_t)e * lay.stride, exp_stage[1].data(), lay.stride, cudaMemcpyHostToDevice));
        }
    }

    void load_weights() {
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t rb = rank_begin(), re = rank_end();
        const uint32_t rlog = multi_host ? static_cast<uint32_t>(my_rank) : 0u;
        // 1. Top weights (embed, norm, vocab-sharded head) from model-top.safetensors
        {
            SafeTensorsFile sf;
            sf.open(ckpt_dir + "/model-top.safetensors");
            const auto& te = sf.need("embed.weight");
            uint64_t total = (uint64_t)VOCAB_SIZE * H_DIM * 2;
            for (uint32_t r = rb; r < re; ++r) {
                CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
                rc[r].embed_w = rc[r].dev_alloc<uint16_t>((size_t)VOCAB_SIZE * H_DIM);
                rc[r].final_norm = upload_as_f32(sf, "norm.weight", (int)r);
                rc[r].head_w_local = rc[r].dev_alloc<uint16_t>((size_t)VOCAB_LOCAL * H_DIM);
            }
            const size_t chunk = 64ULL << 20;
            std::vector<uint8_t> buf(chunk);
            for (uint64_t off = 0; off < total; off += chunk) {
                size_t len = (size_t)std::min<uint64_t>(chunk, total - off);
                sf.read_raw(te, buf.data(), off, len);
                for (uint32_t r = rb; r < re; ++r) {
                    CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
                    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(rc[r].embed_w) + off, buf.data(), len, cudaMemcpyHostToDevice));
                }
            }
            const auto& th = sf.need("head.weight");
            uint64_t half_bytes = (uint64_t)VOCAB_LOCAL * H_DIM * 2;
            for (uint32_t r = rb; r < re; ++r) {
                CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
                for (uint64_t off = 0; off < half_bytes; off += chunk) {
                    size_t len = (size_t)std::min<uint64_t>(chunk, half_bytes - off);
                    sf.read_raw(th, buf.data(), (uint64_t)r * half_bytes + off, len);
                    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(rc[r].head_w_local) + off, buf.data(), len, cudaMemcpyHostToDevice));
                }
            }
            fprintf(stderr, "[load] top (embed + norm + TP%u head) loaded (GPU%u=%.2f GiB)\n", TP_WORLD, rlog, rc[rlog].alloc_bytes / double(1ULL << 30));
        }

        // 2. Local full layers L0..K-1 (including 384 MXFP4 routed experts)
        for (uint32_t l = 0; l < K; ++l) {
            char fname[64];
            snprintf(fname, sizeof(fname), "/model-layer-%02u.safetensors", l);
            SafeTensorsFile sf;
            sf.open(ckpt_dir + fname);
            std::string pfx = "layers." + std::to_string(l);
            for (uint32_t r = rb; r < re; ++r) {
                load_layer_nonrouted(sf, pfx, rc[r].layers[l], (int)r, N_EXPERTS,
                                     is_kv_source(l), compress_ratio(l) > 1, is_ix_source(l), engram_idx(l) >= 0);
            }
            load_experts_tp(sf, pfx, rc[0].layers[l], (TP_WORLD > 1u) ? &rc[1].layers[l] : nullptr, N_EXPERTS);
            if (l == K - 1 || (l % 5 == 0)) {
                fprintf(stderr, "[load] local full layer %02u/%02u loaded (GPU%u=%.2f GiB)\n",
                        l, K - 1, rlog, rc[rlog].alloc_bytes / double(1ULL << 30));
            }
        }

        // 3. Remote non-routed layers LK..39 (from model-upper-nonrouted.safetensors if present,
        //    else per-layer model-layer-%02u.safetensors — ZERO routed experts loaded on GPU!).
        if (K < NUM_LAYERS) {
            SafeTensorsFile sf;
            bool has_upper = false;
            std::string upper_path = ckpt_dir + "/model-upper-nonrouted.safetensors";
            if (::access(upper_path.c_str(), R_OK) == 0) {
                sf.open(upper_path);
                has_upper = true;
            }
            for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                std::string pfx = "layers." + std::to_string(l);
                SafeTensorsFile layer_sf;
                SafeTensorsFile* src_sf = &sf;
                if (!has_upper || !sf.has(pfx + ".attn_norm.weight")) {
                    char fname[64];
                    snprintf(fname, sizeof(fname), "/model-layer-%02u.safetensors", l);
                    layer_sf.open(ckpt_dir + fname);
                    src_sf = &layer_sf;
                }
                for (uint32_t r = rb; r < re; ++r) {
                    load_layer_nonrouted(*src_sf, pfx, rc[r].layers[l], (int)r, N_EXPERTS,
                                         is_kv_source(l), compress_ratio(l) > 1, is_ix_source(l), engram_idx(l) >= 0);
                }
            }
            fprintf(stderr, "[load] remote non-routed layers L%u..%u loaded (GPU%u=%.2f GiB)\n",
                    K, NUM_LAYERS - 1, rlog, rc[rlog].alloc_bytes / double(1ULL << 30));
        }

        // 4. DSpark mtp.0..2 (100% resident on CUDA GPU)
        if (use_dspark_flag) {
            for (uint32_t s = 0; s < DSPARK_LAYERS; ++s) {
                char fname[64];
                snprintf(fname, sizeof(fname), "/model-mtp-%u.safetensors", s);
                SafeTensorsFile sf;
                sf.open(ckpt_dir + fname);
                std::string pfx = "mtp." + std::to_string(s);
                for (uint32_t r = rb; r < re; ++r) {
                    load_layer_nonrouted(sf, pfx, rc[r].dspark_stages[s], (int)r, DSPARK_EXPERTS, false, false, false, false);
                    if (s == 0) {
                        rc[r].dspark_main_proj = upload_fp8(sf, "mtp.0.main_proj", (int)r, H_DIM, 3 * H_DIM, 0);
                        rc[r].dspark_main_norm = upload_as_f32(sf, "mtp.0.main_norm.weight", (int)r);
                    }
                    if (s == DSPARK_LAYERS - 1) {
                        rc[r].dspark_norm = upload_as_f32(sf, pfx + ".norm.weight", (int)r);
                    }
                }
                load_experts_tp(sf, pfx, rc[0].dspark_stages[s], (TP_WORLD > 1u) ? &rc[1].dspark_stages[s] : nullptr, DSPARK_EXPERTS);
                if (s == DSPARK_LAYERS - 1 && (!multi_host || my_rank == 0)) {
                    size_t mk_elems = (size_t)VOCAB_SIZE * DSPARK_RANK;
                    h_markov_w1.resize(mk_elems);
                    h_markov_w2.resize(mk_elems);
                    sf.read_full(pfx + ".markov_head.embed.weight", h_markov_w1.data(), mk_elems * 2);
                    sf.read_full(pfx + ".markov_head.head.weight",  h_markov_w2.data(), mk_elems * 2);
                    CUDA_CHECK(cudaSetDevice(0));
                    rc[0].d_markov_w1 = rc[0].dev_alloc<uint16_t>(mk_elems);
                    rc[0].d_markov_w2 = rc[0].dev_alloc<uint16_t>(mk_elems);
                    CUDA_CHECK(cudaMemcpy(rc[0].d_markov_w1, h_markov_w1.data(), mk_elems * 2, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(rc[0].d_markov_w2, h_markov_w2.data(), mk_elems * 2, cudaMemcpyHostToDevice));

                    const auto& ct = sf.need(pfx + ".confidence_head.proj.weight");
                    size_t c_elems = H_DIM + DSPARK_RANK;
                    h_conf_w.resize(c_elems);
                    if (ct.dtype == "F32") {
                        sf.read_raw(ct, h_conf_w.data(), 0, c_elems * 4);
                    } else {
                        std::vector<uint16_t> tmp(c_elems);
                        sf.read_raw(ct, tmp.data(), 0, c_elems * 2);
                        for (size_t i = 0; i < c_elems; ++i) {
                            uint32_t u = (uint32_t)tmp[i] << 16;
                            memcpy(&h_conf_w[i], &u, 4);
                        }
                    }
                    rc[0].d_conf_w = rc[0].dev_alloc<float>(c_elems);
                    CUDA_CHECK(cudaMemcpy(rc[0].d_conf_w, h_conf_w.data(), c_elems * 4, cudaMemcpyHostToDevice));
                }
            }
            fprintf(stderr, "[load] DSpark mtp.0..2 + Markov tables loaded (GPU%u=%.2f GiB)\n",
                    rlog, rc[rlog].alloc_bytes / double(1ULL << 30));
        }

        // 5. Optional 32-layer BF16 Vision Transformer + 3x3 Aligner + Delimiters (`model-vision.safetensors`)
        // Loaded ONLY when explicitly enabled (--vision / AFD_CFG_FLAG_VISION) so text-only runs spend 0 VRAM.
        if (enable_vision_flag && spec.family == hybridafd::ModelFamily::DeepSeekV41 && !multi_host) {
            const std::string vis_path = ckpt_dir + "/model-vision.safetensors";
            if (!vis_tower.load_from_file(vis_path, dev_of(0))) {
                throw std::runtime_error("Vision enabled (--vision) but failed to load " + vis_path);
            }
            // Fail closed if any layer lacks vision router bias (`ffn.gate.bias_vl`).
            for (uint32_t r = rb; r < re; ++r) {
                for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                    if (!rc[r].layers[l].gate_bvl) {
                        vis_tower.destroy();
                        throw std::runtime_error("Vision enabled (--vision) but layers." + std::to_string(l) +
                            ".ffn.gate.bias_vl is missing from prepared checkpoint (re-run prepare_dsv41_gpu.py on 1214)");
                    }
                }
            }
            rc[0].d_vis_delims = vis_tower.delims;
            if (TP_WORLD > 1u) {
                CUDA_CHECK(cudaSetDevice(dev_of(1)));
                rc[1].d_vis_delims = rc[1].dev_alloc<uint16_t>(3ull * H_DIM);
                CUDA_CHECK(cudaMemcpyPeer(rc[1].d_vis_delims, dev_of(1), vis_tower.delims, dev_of(0), 3ull * H_DIM * 2));
            }
        }

        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[load] ALL weights loaded in %.2fs\n", sec);
    }

    // ========================================================================
    // Slot Admin & Host-RAM Prefix Cache
    // ========================================================================
    void reset_slot(uint32_t slot_id) {
        if (slot_id >= max_slots) return;
        slot_host[slot_id].tokens.clear();
        slot_host[slot_id].taps_prefill.clear();
        slot_host[slot_id].taps_prefill_rows = 0;
        slot_host[slot_id].taps_prefill_end_pos = 0;
        slot_host[slot_id].taps_win_rows = 0;
        slot_host[slot_id].ring_hi = 0;
        slot_host[slot_id].upper_win_lo = 0;
        slot_host[slot_id].has_vision = false;
        slot_host[slot_id].dspark_run = {};

        std::vector<float> init_carry(4 * HEAD_DIM, 0.0f);
        for (uint32_t i = 2 * HEAD_DIM; i < 4 * HEAD_DIM; ++i) init_carry[i] = -INFINITY;
        run_both([&](int r) {
            auto& ctx = rc[r];
            auto& sl = ctx.slots[slot_id];
            for (uint32_t l = 0; l < NUM_LAYERS; ++l)
                CUDA_CHECK(cudaMemsetAsync(sl.windows[l], 0, (size_t)2 * WIN_SLOTS * HEAD_DIM * 2, ctx.stream));
            for (uint32_t k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(sl.carries[k], init_carry.data(), 4 * HEAD_DIM * 4, cudaMemcpyHostToDevice, ctx.stream));
                CUDA_CHECK(cudaMemsetAsync(sl.inputs[k], 0, 2 * MAX_DEC_ROWS * HEAD_DIM * 4, ctx.stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });
    }

    void rewind_slot_carry(uint32_t slot_id, uint32_t base, uint32_t kept, bool sync = true) {
        if (slot_id >= max_slots || kept == 0 || kept == 0xFFFFFFFFu) return;
        if (((base + kept) & 1u) == 0u) return;
        if (kept > MAX_DEC_ROWS) return;
        run_both([&](int r) {
            auto& ctx = rc[r];
            auto& sl = ctx.slots[slot_id];
            for (uint32_t k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(sl.carries[k], sl.inputs[k] + (size_t)(kept - 1) * HEAD_DIM,
                                           HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream));
                CUDA_CHECK(cudaMemcpyAsync(sl.carries[k] + 2 * HEAD_DIM, sl.inputs[k] + (size_t)(MAX_DEC_ROWS + kept - 1) * HEAD_DIM,
                                           HEAD_DIM * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream));
            }
            if (sync) CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });
    }

    void save_prefix_snapshot(uint32_t slot_id, const std::vector<uint32_t>& toks,
                              const float* last_logits_opt, bool lower_only = false, bool mark_has_logits = false) {
        if (slot_id >= max_slots || toks.size() < 64) return;
        const uint32_t seq_len = (uint32_t)toks.size();
        const auto& sh = slot_host[slot_id];
        const bool slot_taps_valid = (!lower_only && sh.taps_prefill_rows > 0 &&
                                      sh.taps_prefill_end_pos >= sh.taps_prefill_rows &&
                                      sh.taps_prefill_end_pos <= seq_len &&
                                      sh.taps_prefill.size() >= (size_t)sh.taps_prefill_rows * 3 * H_DIM);
        // Deduplicate exact token sequence + snapshot kind
        for (auto it = prefix_lru.begin(); it != prefix_lru.end(); ++it) {
            if (it->tokens == toks && it->lower_only == lower_only) {
                if (!lower_only) {
                    if (last_logits_opt && it->last_logits.empty()) {
                        it->last_logits.assign(last_logits_opt, last_logits_opt + VOCAB_SIZE);
                        it->has_last_logits = true;
                    } else if (mark_has_logits) {
                        it->has_last_logits = true;
                    }
                    if (slot_taps_valid &&
                        (it->taps_rows == 0 || sh.taps_prefill_end_pos > it->taps_end_pos ||
                         (sh.taps_prefill_end_pos == it->taps_end_pos && sh.taps_prefill_rows > it->taps_rows))) {
                        it->taps_ring = sh.taps_prefill;
                        it->taps_rows = sh.taps_prefill_rows;
                        it->taps_end_pos = sh.taps_prefill_end_pos;
                    }
                }
                prefix_lru.splice(prefix_lru.begin(), prefix_lru, it);
                return;
            }
        }
        const uint32_t win_layers = lower_only ? std::min<uint32_t>(CED_BOUNDARY, NUM_LAYERS) : NUM_LAYERS;
        const size_t win_b   = (size_t)2 * WIN_SLOTS * HEAD_DIM * 2;
        const int rloc = multi_host ? my_rank : 0;
        const uint32_t pr2   = std::min<uint32_t>(rc[rloc].pool_r2_cap, seq_len / 2 + 1);
        const uint32_t pr1   = std::min<uint32_t>(rc[rloc].pool_r1_cap, seq_len);
        const size_t p2_b    = (size_t)pr2 * HEAD_DIM * 2;
        const size_t k2_b    = (size_t)pr2 * 68;
        const size_t p1_b    = (size_t)pr1 * HEAD_DIM * 2;
        const size_t k1_b    = (size_t)pr1 * 68;
        const size_t carry_b = 4 * HEAD_DIM * sizeof(float);
        const size_t total   = (size_t)win_layers * win_b + 3 * (p2_b + k2_b + carry_b) + (p1_b + k1_b);
        const uint64_t available = hybridafd::PrefixMirror::lru_budget(prefix_bytes_cap);
        if (total > available) return;

        while (!prefix_lru.empty() && prefix_bytes_used > available - total) {
            prefix_mirror.forget(prefix_lru.back().id);
            prefix_bytes_used -= prefix_lru.back().kv_data.size();
            prefix_lru.pop_back();
        }

        const uint32_t eff_ring_hi = std::max(sh.ring_hi, seq_len);
        const uint32_t ring_lo = (eff_ring_hi > WIN_SLOTS) ? (eff_ring_hi - WIN_SLOTS) : 0u;
        uint32_t upper_valid_rows = 0u;
        if (!lower_only && sh.upper_win_lo <= seq_len) {
            const uint32_t u_lo = std::min(seq_len, std::max(sh.upper_win_lo, ring_lo));
            upper_valid_rows = seq_len - u_lo;
        }

        PrefixEntry ent;
        ent.id = next_prefix_id++;
        ent.tokens = toks;
        uint8_t* staged = prefix_mirror.begin(total, (size_t)win_layers * win_b,
                                              !lower_only && mark_has_logits);
        if (!staged) ent.kv_data.resize(total);
        uint8_t* destination = staged ? staged : ent.kv_data.data();
        ent.lower_only = lower_only;
        ent.ring_hi = eff_ring_hi;
        ent.upper_win_valid_rows = upper_valid_rows;
        if (!lower_only) {
            if (slot_taps_valid) {
                ent.taps_ring = sh.taps_prefill;
                ent.taps_rows = sh.taps_prefill_rows;
                ent.taps_end_pos = sh.taps_prefill_end_pos;
            }
            if (last_logits_opt) {
                ent.last_logits.assign(last_logits_opt, last_logits_opt + VOCAB_SIZE);
                ent.has_last_logits = true;
            } else if (mark_has_logits) {
                ent.has_last_logits = true;
            }
        }

        CUDA_CHECK(cudaSetDevice(dev_of(rloc)));
        auto& sl = rc[rloc].slots[slot_id];
        size_t off = 0;
        for (uint32_t l = 0; l < win_layers; ++l) {
            CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.windows[l], win_b, cudaMemcpyDeviceToHost, rc[rloc].stream));
            off += win_b;
        }
        for (uint32_t k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.pools[k], p2_b, cudaMemcpyDeviceToHost, rc[rloc].stream)); off += p2_b;
            CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.keys[k],  k2_b, cudaMemcpyDeviceToHost, rc[rloc].stream)); off += k2_b;
            CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.carries[k], carry_b, cudaMemcpyDeviceToHost, rc[rloc].stream)); off += carry_b;
        }
        CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.pools[3], p1_b, cudaMemcpyDeviceToHost, rc[rloc].stream)); off += p1_b;
        CUDA_CHECK(cudaMemcpyAsync(destination + off, sl.keys[3],  k1_b, cudaMemcpyDeviceToHost, rc[rloc].stream)); off += k1_b;
        CUDA_CHECK(cudaStreamSynchronize(rc[rloc].stream));

        if (staged) prefix_mirror.publish(ent.id, ent.kv_data);
        prefix_bytes_used += total;
        prefix_lru.push_front(std::move(ent));
    }

    bool restore_prefix_best(uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                             uint32_t& out_cached_len, float* out_exact_logits,
                             bool* out_upper_valid = nullptr) {
        auto best_it = prefix_lru.end();
        hybridafd::PrefixMatchResult best_match{};
        for (auto it = prefix_lru.begin(); it != prefix_lru.end(); ++it) {
            const uint32_t seq_len = (uint32_t)it->tokens.size();
            const uint32_t lcp = hybridafd::common_prefix_len_u32(it->tokens.data(), seq_len, ids, total_len);
            hybridafd::PrefixEntryMeta meta{
                seq_len,
                it->upper_win_valid_rows,
                it->lower_only,
                it->has_last_logits,
                it->ring_hi,
            };
            auto m = hybridafd::evaluate_prefix_candidate(meta, lcp, total_len, WIN_SLOTS, 128u, CED_CONE_MAX, 64u);
            if (hybridafd::prefix_match_better(m, best_match)) {
                best_match = m;
                best_it = it;
            }
        }
        if (best_it == prefix_lru.end() || !best_match.matched) {
            out_cached_len = 0;
            if (out_upper_valid) *out_upper_valid = false;
            return false;
        }
        prefix_lru.splice(prefix_lru.begin(), prefix_lru, best_it);
        const auto& ent = prefix_lru.front();
        const uint8_t* source = prefix_mirror.source(ent.id, ent.kv_data);
        const uint32_t seq_len = (uint32_t)ent.tokens.size();
        const uint32_t cached_len = best_match.cached_len;
        const uint32_t win_layers = ent.lower_only ? std::min<uint32_t>(CED_BOUNDARY, NUM_LAYERS) : NUM_LAYERS;
        const size_t win_b   = (size_t)2 * WIN_SLOTS * HEAD_DIM * 2;
        const int rloc       = multi_host ? my_rank : 0;
        const uint32_t pr2   = std::min<uint32_t>(rc[rloc].pool_r2_cap, seq_len / 2 + 1);
        const uint32_t pr1   = std::min<uint32_t>(rc[rloc].pool_r1_cap, seq_len);
        const size_t p2_b    = (size_t)pr2 * HEAD_DIM * 2;
        const size_t k2_b    = (size_t)pr2 * 68;
        const size_t p1_b    = (size_t)pr1 * HEAD_DIM * 2;
        const size_t k1_b    = (size_t)pr1 * 68;
        const size_t carry_b = 4 * HEAD_DIM * sizeof(float);

        std::vector<float> init_carry;
        if (best_match.reset_carries) {
            init_carry.assign(4 * HEAD_DIM, 0.0f);
            for (uint32_t i = 2 * HEAD_DIM; i < 4 * HEAD_DIM; ++i) init_carry[i] = -INFINITY;
        }

        run_both([&](int r) {
            auto& ctx = rc[r];
            auto& sl = ctx.slots[slot_id];
            size_t off = 0;
            for (uint32_t l = 0; l < win_layers; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(sl.windows[l], source + off, win_b, cudaMemcpyHostToDevice, ctx.stream));
                off += win_b;
            }
            for (uint32_t l = win_layers; l < NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMemsetAsync(sl.windows[l], 0, win_b, ctx.stream));
            }
            for (uint32_t k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(sl.pools[k], source + off, p2_b, cudaMemcpyHostToDevice, ctx.stream)); off += p2_b;
                CUDA_CHECK(cudaMemcpyAsync(sl.keys[k],  source + off, k2_b, cudaMemcpyHostToDevice, ctx.stream)); off += k2_b;
                if (best_match.reset_carries) {
                    CUDA_CHECK(cudaMemcpyAsync(sl.carries[k], init_carry.data(), carry_b, cudaMemcpyHostToDevice, ctx.stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(sl.carries[k], source + off, carry_b, cudaMemcpyHostToDevice, ctx.stream));
                }
                off += carry_b;
            }
            CUDA_CHECK(cudaMemcpyAsync(sl.pools[3], source + off, p1_b, cudaMemcpyHostToDevice, ctx.stream)); off += p1_b;
            CUDA_CHECK(cudaMemcpyAsync(sl.keys[3],  source + off, k1_b, cudaMemcpyHostToDevice, ctx.stream)); off += k1_b;
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });

        // Inherit lineage ring high-water mark & upper-window validity so subsequent saves never expose stale ring slots!
        slot_host[slot_id].ring_hi = std::max(ent.ring_hi, seq_len);
        slot_host[slot_id].upper_win_lo = ent.lower_only
            ? UINT32_MAX
            : ((seq_len >= ent.upper_win_valid_rows) ? (seq_len - ent.upper_win_valid_rows) : 0u);

        // Retain valid prefix DSpark taps ONLY when cached_len falls inside [tap_pos0 + 1 .. taps_end_pos]!
        slot_host[slot_id].taps_prefill.clear();
        slot_host[slot_id].taps_prefill_rows = 0;
        slot_host[slot_id].taps_prefill_end_pos = 0;
        if (!ent.lower_only && ent.taps_rows > 0 && ent.taps_end_pos >= ent.taps_rows &&
            ent.taps_ring.size() >= (size_t)ent.taps_rows * 3 * H_DIM) {
            const uint32_t tap_pos0 = ent.taps_end_pos - ent.taps_rows;
            if (tap_pos0 < cached_len && cached_len <= ent.taps_end_pos) {
                const uint32_t valid_rows = cached_len - tap_pos0;
                slot_host[slot_id].taps_prefill.assign(
                    ent.taps_ring.begin(),
                    ent.taps_ring.begin() + (size_t)valid_rows * 3 * H_DIM);
                slot_host[slot_id].taps_prefill_rows = valid_rows;
                slot_host[slot_id].taps_prefill_end_pos = cached_len;
            }
        }
        slot_host[slot_id].tokens.assign(ids, ids + cached_len);
        out_cached_len = cached_len;
        if (out_upper_valid) *out_upper_valid = best_match.upper_windows_valid;
        if (best_match.return_exact_logits && out_exact_logits && !ent.last_logits.empty()) {
            memcpy(out_exact_logits, ent.last_logits.data(), VOCAB_SIZE * sizeof(float));
        }
        return true;
    }

    // ========================================================================
    // Exact DMA-Overlapped P2P FP32 Reduce-Scatter + BF16 All-Gather for Prefill
    // (0 bit diffs vs NCCL FP32 AllReduce; eliminates blocking PCIe NCCL stalls!)
    // ========================================================================
    void launch_prefill_p2p_ar(
            int r, int ar_slot,
            const float* my_in, uint16_t* my_out, uint16_t* peer_out,
            size_t n_elems) {
        auto& ctx = rc[r];
        auto& peer = rc[1 - r];
        const int b = ar_slot & 3;
        const size_t half = n_elems >> 1; // sub_R <= 2048 -> half <= 1024 * 5120 (divisible by 4!)

        CUDA_CHECK(cudaEventRecord(ctx.ev_pf_comp_ready[b], ctx.stream));
        CUDA_CHECK(cudaStreamWaitEvent(ctx.copy_stream, ctx.ev_pf_comp_ready[b], 0));
        if (ar_slot >= 4) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.copy_stream, peer.ev_pf_rx_done[b], 0));
        }
        const size_t send_off = (r == 0) ? half : 0;
        CUDA_CHECK(cudaMemcpyPeerAsync(peer.d_pf_rx_half[b], 1 - r, my_in + send_off, r, half * sizeof(float), ctx.copy_stream));
        CUDA_CHECK(cudaEventRecord(ctx.ev_pf_p1_sent[b], ctx.copy_stream));
        sync_ranks();

        CUDA_CHECK(cudaStreamWaitEvent(ctx.copy_stream, peer.ev_pf_p1_sent[b], 0));
        const size_t my_off = (r == 0) ? 0 : half;
        sm120::sum_f32_to_bf16_vec4<<<(half / 4 + 255) / 256, 256, 0, ctx.copy_stream>>>(
            my_in + my_off, ctx.d_pf_rx_half[b], my_out + my_off, half / 4);
        CUDA_CHECK(cudaEventRecord(ctx.ev_pf_rx_done[b], ctx.copy_stream));
        CUDA_CHECK(cudaMemcpyPeerAsync(peer_out + my_off, 1 - r, my_out + my_off, r, half * sizeof(uint16_t), ctx.copy_stream));
        CUDA_CHECK(cudaEventRecord(ctx.ev_pf_ar_done[b], ctx.copy_stream));
        sync_ranks();
    }

    void wait_prefill_p2p_ar(int r, int ar_slot) {
        auto& ctx = rc[r];
        auto& peer = rc[1 - r];
        const int b = ar_slot & 3;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream, ctx.ev_pf_ar_done[b], 0));
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream, peer.ev_pf_ar_done[b], 0));
    }

    void prefill_p2p_ar_rows(int r, float* my_in, uint16_t* my_out, uint16_t* peer_out, uint32_t n_rows) {
        if (TP_WORLD <= 1u) {
            auto& ctx = rc[r];
            sm120::f32_to_bf16_kernel<<<((size_t)n_rows * H_DIM + 255) / 256, 256, 0, ctx.stream>>>(my_in, my_out, (size_t)n_rows * H_DIM);
            return;
        }
        if (!p2p_enabled) {
#ifndef HYBRIDAFD_NO_NCCL
            auto& ctx = rc[r];
            NCCL_CHECK(ncclAllReduce(my_in, my_in, (size_t)n_rows * H_DIM, ncclFloat32, ncclSum, ctx.comm, ctx.stream));
            sm120::f32_to_bf16_kernel<<<((size_t)n_rows * H_DIM + 255) / 256, 256, 0, ctx.stream>>>(my_in, my_out, (size_t)n_rows * H_DIM);
            return;
#else
            fprintf(stderr, "[afd_engine] non-P2P TP=2 fallback requires NCCL (install libnccl-dev and rebuild)\n");
            exit(1);
#endif
        }
        int slot = 0;
        for (uint32_t off = 0; off < n_rows; off += 2048u) {
            uint32_t sub = std::min<uint32_t>(2048u, n_rows - off);
            launch_prefill_p2p_ar(r, slot, my_in + (size_t)off * H_DIM, my_out + (size_t)off * H_DIM, peer_out + (size_t)off * H_DIM, (size_t)sub * H_DIM);
            wait_prefill_p2p_ar(r, slot);
            ++slot;
        }
    }

    uint32_t calc_prefill_slices(uint32_t R, uint32_t off[4], uint32_t len[4]) const {
        if (R >= 2048 && p2p_enabled) {
            uint32_t q = ((R + 3u) / 4u + 1u) & ~1u;
            if (q > 2048u) q = 2048u;
            uint32_t cur = 0, ns = 0;
            for (int i = 0; i < 4 && cur < R; ++i) {
                uint32_t n = (i == 3) ? (R - cur) : std::min<uint32_t>(q, R - cur);
                off[ns] = cur;
                len[ns] = n;
                cur += n;
                ++ns;
            }
            return ns;
        }
        if (R >= 1024 && p2p_enabled) {
            uint32_t h0 = ((R + 1u) / 2u + 1u) & ~1u;
            if (h0 > 1024u) h0 = 1024u;
            off[0] = 0;  len[0] = h0;
            off[1] = h0; len[1] = R - h0;
            return 2;
        }
        off[0] = 0; len[0] = R;
        return 1;
    }

    // ========================================================================
    // Full Exact Prefill: L0..19 + L20 KV publish over [cached..N), then exact
    // shrinking CED cone over L20..39 (<=2,668 -> 128 rows) + lm_head + taps!
    // ========================================================================
    int prefill(uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
        return prefill_impl(slot_id, ids, total_len, nullptr, 0, out_resumed_len, out_taps_rows, out_last_logits);
    }

    int prefill_vision(uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                       const AfdImageIn* images, uint32_t n_images,
                       uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
        if (n_images > 0 && !vis_tower.loaded) {
            fprintf(stderr, "[afd_prefill_vision] ERROR: model-vision.safetensors not loaded\n");
            return -3;
        }
        if (n_images > 0 && multi_host) {
            fprintf(stderr, "[afd_prefill_vision] ERROR: multi_host TP2 vision not supported yet\n");
            return -4;
        }
        return prefill_impl(slot_id, ids, total_len, images, n_images, out_resumed_len, out_taps_rows, out_last_logits);
    }

    int prefill_impl(uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                     const AfdImageIn* images, uint32_t n_images,
                     uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
        if (slot_id >= max_slots || total_len == 0 || total_len > max_context) return -1;
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_PREFILL;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(slot_id);
            tp2_ctrl.send_pod(total_len);
            tp2_ctrl.send_all(ids, (size_t)total_len * sizeof(uint32_t));
        }
        uint64_t t_all0 = afd_now_ns();
        st_prefill_calls.fetch_add(1, std::memory_order_relaxed);

        // When images are present, cap prefix-cache matching strictly BEFORE the first image span
        // so image-conditioned KV states are never falsely shared across text/image boundaries.
        uint32_t first_img_pos = total_len;
        struct VisSpan { uint32_t at, tokens, lh, lw, feat; };
        std::vector<VisSpan> vis_spans;
        if (n_images == 0 && spec.family == hybridafd::ModelFamily::DeepSeekV41) {
            for (uint32_t i = 0; i < total_len; ++i) {
                if (ids[i] >= VOCAB_SIZE || ids[i] == dsv41_vis::VIS_IMAGE_TOKEN_ID) {
                    fprintf(stderr, "[afd_prefill] rejecting invalid/image token id=%u at pos=%u in text-only prefill\n",
                            ids[i], i);
                    return -6;
                }
            }
        }
        if (n_images > 0 && images != nullptr) {
            uint32_t prev_end = 0;
            uint32_t feat_cursor = 0;
            vis_spans.reserve(n_images);
            for (uint32_t i = 0; i < n_images; ++i) {
                const auto& im = images[i];
                const uint32_t lh = (im.gh + dsv41_vis::VIS_RATIO - 1u) / dsv41_vis::VIS_RATIO;
                const uint32_t lw = (im.gw + dsv41_vis::VIS_RATIO - 1u) / dsv41_vis::VIS_RATIO;
                const uint32_t expected_toks = lh * (lw + 1u) + 2u;
                if (!im.pixels || im.gh == 0 || im.gw == 0 || im.tokens != expected_toks ||
                    im.at < prev_end || (uint64_t)im.at + im.tokens > total_len) {
                    fprintf(stderr, "[afd_prefill_vision] invalid image span %u (at=%u tokens=%u expected=%u gh=%u gw=%u)\n",
                            i, im.at, im.tokens, expected_toks, im.gh, im.gw);
                    return -5;
                }
                if (im.at < first_img_pos) first_img_pos = im.at;
                vis_spans.push_back({ im.at, im.tokens, lh, lw, feat_cursor });
                prev_end = im.at + im.tokens;
                feat_cursor += lh * lw;
            }
        }

        uint32_t cached_len = 0;
        bool upper_valid = false;
        const uint32_t prefix_search_len = (n_images > 0) ? first_img_pos : total_len;
        bool hit = (prefix_search_len > 0) &&
            restore_prefix_best(slot_id, ids, prefix_search_len, cached_len, out_last_logits, &upper_valid);
        if (n_images > 0 && cached_len > first_img_pos) cached_len = first_img_pos;
        if (out_resumed_len) *out_resumed_len = cached_len;
        if (hit && cached_len == total_len && n_images == 0) {
            if (out_taps_rows) *out_taps_rows = slot_host[slot_id].taps_prefill_rows;
            return 0;
        }
        if (!hit) {
            reset_slot(slot_id);
            cached_len = 0;
        }
        struct PrefillRollback {
            HybridAfdEngine* self;
            uint32_t sid;
            bool committed = false;
            ~PrefillRollback() {
                self->active_vis_flags = false;
                if (!committed) {
                    try { self->reset_slot(sid); } catch (...) {}
                }
            }
        } pf_guard{this, slot_id, false};

        // Run 32-layer BF16 ViT + 3x3 aligner for all images reaching past `cached_len`
        const bool has_vision = (n_images > 0 && !vis_spans.empty());
        active_vis_flags = has_vision;
        if (has_vision) {
            uint32_t total_feat_rows = 0;
            for (const auto& sp : vis_spans) total_feat_rows += sp.lh * sp.lw;
            if (total_feat_rows > 0) {
                for (uint32_t r = rank_begin(); r < rank_end(); ++r) {
                    if (total_feat_rows > rc[r].vis_feat_cap) {
                        CUDA_CHECK(cudaSetDevice(dev_of((int)r)));
                        if (rc[r].d_vis_feat) {
                            CUDA_CHECK(cudaFree(rc[r].d_vis_feat));
                            rc[r].d_vis_feat = nullptr;
                            rc[r].vis_feat_cap = 0;
                        }
                        CUDA_CHECK(cudaMalloc(&rc[r].d_vis_feat, (size_t)total_feat_rows * H_DIM * 2));
                        rc[r].vis_feat_cap = total_feat_rows;
                    }
                }
                CUDA_CHECK(cudaSetDevice(dev_of(0)));
                for (uint32_t i = 0; i < n_images; ++i) {
                    const auto& sp = vis_spans[i];
                    if (sp.at + sp.tokens <= cached_len) continue;
                    vis_tower.encode_image(rc[0].stream, images[i].pixels, images[i].gh, images[i].gw,
                                           rc[0].d_vis_feat + (size_t)sp.feat * H_DIM);
                }
                CUDA_CHECK(cudaStreamSynchronize(rc[0].stream));
                if (TP_WORLD > 1u) {
                    CUDA_CHECK(cudaMemcpyPeer(rc[1].d_vis_feat, dev_of(1), rc[0].d_vis_feat, dev_of(0),
                                              (size_t)total_feat_rows * H_DIM * 2));
                }
            }
        }

        auto describe_vis_range = [&](uint32_t start_pos, uint32_t count,
                                      std::vector<int32_t>* out_src,
                                      std::vector<uint8_t>& out_flags) -> bool {
            bool any_img = false;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t pos = start_pos + i;
                int32_t src_val = -4;
                uint8_t flg = 0;
                for (const auto& sp : vis_spans) {
                    if (pos >= sp.at && pos < sp.at + sp.tokens) {
                        flg = 1;
                        any_img = true;
                        const uint32_t p = pos - sp.at;
                        if (p == 0) {
                            src_val = -1; // image_start
                        } else if (p + 1u == sp.tokens) {
                            src_val = -2; // image_end
                        } else {
                            const uint32_t q = p - 1u;
                            const uint32_t c = q % (sp.lw + 1u);
                            if (c == sp.lw) {
                                src_val = -3; // image_newline
                            } else {
                                src_val = (int32_t)(sp.feat + (q / (sp.lw + 1u)) * sp.lw + c);
                            }
                        }
                        break;
                    }
                }
                if (out_src) (*out_src)[i] = src_val;
                out_flags[i] = flg;
            }
            return any_img;
        };

        const bool has_engram = has_engram_flag;
        // Exact CED cone start at L20: [cone_start .. total_len), at most CED_CONE_MAX rows!
        const uint32_t cone_start = (total_len > CED_CONE_MAX) ? std::max(cached_len, total_len - CED_CONE_MAX) : cached_len;
        const uint32_t cone_rows  = total_len - cone_start;
        // Optional mid-prefill lower-only checkpoint for >128-tok suffix divergence reuse on long prompts
        const uint32_t mid_snap_pos = hybridafd::lower_snapshot_pos(total_len, CED_CONE_MAX);
        bool mid_snap_saved = false;

        std::vector<int32_t> h_pos(PREFILL_CHUNK), h_cpos(PREFILL_CHUNK), h_dest(PREFILL_CHUNK), h_vis(PREFILL_CHUNK);
        std::vector<int32_t> h_rslot(PREFILL_CHUNK, (int32_t)slot_id);
        std::vector<uint32_t> h_embed_ids;
        std::vector<int32_t>  h_vis_src;
        std::vector<uint8_t>  h_is_img;
        if (has_vision) {
            h_embed_ids.resize(PREFILL_CHUNK);
            h_vis_src.resize(PREFILL_CHUNK);
            h_is_img.resize(std::max<size_t>(PREFILL_CHUNK, CED_CONE_MAX));
        }

        // ---- Phase 1: Lower Encoder L0..19 + L20 KV/Index Publish over [cached_len .. total_len) ----
        uint64_t t_low0 = afd_now_ns();
        for (uint32_t a = cached_len; a < total_len; ) {
            uint32_t R = std::min<uint32_t>(PREFILL_CHUNK, total_len - a);
            if (!mid_snap_saved && mid_snap_pos > a && mid_snap_pos < a + R) {
                R = mid_snap_pos - a;
            }
            if (has_engram && (!multi_host || my_rank == 0)) {
                uint64_t te0 = afd_now_ns();
                uint32_t lb0 = (a >= 3) ? (a - 3) : 0;
                if (l14_async_flag) {
                    // Overlap L14 24-thread NVMe pread+scatter behind L0..L13 GPU compute!
                    engram.gather_rows(0u, ids + a, R, ids + lb0, a - lb0, h_engram_pin[0]);
                    engram.start_layer_async_prefill(1u, ids + a, R, ids + lb0, a - lb0, h_engram_pin[1]);
                } else {
                    engram.gather_both_ram(ids + a, R, ids + lb0, a - lb0, h_engram_pin[0], h_engram_pin[1]);
                }
                st_us_engram.fetch_add((afd_now_ns() - te0) / 1000ULL, std::memory_order_relaxed);
            }
            bool chunk_has_img = false;
            const uint32_t* chunk_embed_ptr = ids + a;
            if (has_vision) {
                chunk_has_img = describe_vis_range(a, R, &h_vis_src, h_is_img);
                for (uint32_t i = 0; i < R; ++i) {
                    uint32_t raw_id = ids[a + i];
                    h_embed_ids[i] = (raw_id >= dsv41_vis::VIS_VBASE) ? dsv41_vis::VIS_IMAGE_TOKEN_ID : raw_id;
                }
                chunk_embed_ptr = h_embed_ids.data();
            }
            for (uint32_t i = 0; i < R; ++i) {
                uint32_t p = a + i;
                bool done = ((p + 1) & 1u) == 0u;
                h_pos[i]  = (int32_t)p;
                h_cpos[i] = done ? (int32_t)(p - 1) : -1;
                h_dest[i] = done ? (int32_t)(p >> 1) : -1;
                h_vis[i]  = (int32_t)((p + 1) >> 1);
            }
            uint32_t sl_off[4] = {}, sl_len[4] = {};
            const uint32_t ns = (K < 20u) ? (sl_off[0] = 0u, sl_len[0] = R, 1u) : calc_prefill_slices(R, sl_off, sl_len);
            int32_t sb[4] = {}, sr[4] = {}, ss[4] = {};
            for (uint32_t s = 0; s < ns; ++s) {
                sb[s] = (int32_t)sl_off[s];
                sr[s] = (int32_t)sl_len[s];
                ss[s] = (int32_t)slot_id;
            }
            const uint32_t local_lower_end = std::min<uint32_t>(K, 20u);

            run_both([&](int r) {
                auto& ctx = rc[r];
                auto st = ctx.stream;
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_ids, chunk_embed_ptr, R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_cpos, h_cpos.data(), R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dest, h_dest.data(), R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_vis, h_vis.data(), R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_row_slot, h_rslot.data(), R * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_seg_base, sb, ns * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_seg_rows, sr, ns * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_seg_slot, ss, ns * 4, cudaMemcpyHostToDevice, st));
                if (has_vision) {
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_is_image, h_is_img.data(), R, cudaMemcpyHostToDevice, st));
                    if (chunk_has_img) {
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_vis_src, h_vis_src.data(), R * 4, cudaMemcpyHostToDevice, st));
                    }
                }

                sm120::embed_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(
                    ctx.d_ids, ctx.embed_w, ctx.d_streams[0], ctx.d_pres[0], R, H_DIM, VOCAB_SIZE);
                if (chunk_has_img) {
                    dsv41_vis::vis_merge_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(
                        ctx.d_vis_feat, ctx.d_vis_delims, ctx.d_vis_src, ctx.d_streams[0], R, H_DIM);
                }

                run_prefill_lower_chunk_rank(r, R, slot_id, a, has_engram, ns, sl_off, sl_len, local_lower_end);
                if (local_lower_end < 20u) {
                    CUDA_CHECK(cudaStreamSynchronize(st));
                    CUDA_CHECK(cudaStreamSynchronize(ctx.copy_stream));
                }
            });

            // When K < 20 (e.g. 1x RTX PRO 6000 K=9 or 1x RTX 5090 K=0), layers K..19 run
            // Attention+Engram+KVComp+Router+Shared on GPU and dispatch Routed MoE to Mac!
            for (uint32_t l = local_lower_end; l < 20u; ++l) {
                if (has_engram && l14_async_flag && l == 14u) {
                    if (!multi_host || my_rank == 0) {
                        uint64_t w_ns = engram.wait_async();
                        st_us_engram.fetch_add(w_ns / 1000ULL, std::memory_order_relaxed);
                    }
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        if (multi_host) {
                            bcast_engram(1, R, ctx.stream);
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.stream));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.copy_stream));
                        }
                    });
                }
                const int cur = l & 1;
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
                    // Run all attention slices first (so slice s>0 doesn't clobber slice 0's d_q_fp8),
                    // then run FFN pre + router slices into disjoint [ro..ro+rl) regions of d_q_fp8/d_hn/d_picks!
                    for (uint32_t s = 0; s < ns; ++s) {
                        const uint32_t ro = sl_off[s], rl = sl_len[s];
                        run_prefill_attn_slice(r, l, ro, rl, s, slot_id, a, has_engram);
                        prefill_p2p_ar_rows(r, ctx.d_aout_f32 + (size_t)ro * H_DIM,
                                            ctx.d_aout + (size_t)ro * H_DIM,
                                            peer.d_aout + (size_t)ro * H_DIM, rl);
                    }
                    for (uint32_t s = 0; s < ns; ++s) {
                        run_prefill_ffn_pre_slice(r, l, sl_off[s], sl_len[s]);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
                });
                for (uint32_t ro = 0; ro < R; ro += 2048u) {
                    const uint32_t rl = std::min<uint32_t>(2048u, R - ro);
                    AfdMacClient::PendingRpc p0{};
                    if (!multi_host || my_rank == 0) {
                        CUDA_CHECK(cudaSetDevice(0));
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_ids, rc[0].d_picks + (size_t)ro * TOPK, (size_t)rl * TOPK * 4, cudaMemcpyDeviceToHost, rc[0].stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_wts, rc[0].d_wts   + (size_t)ro * TOPK, (size_t)rl * TOPK * 4, cudaMemcpyDeviceToHost, rc[0].stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_hn,  rc[0].d_hn    + (size_t)ro * H_DIM, (size_t)rl * H_DIM * 2, cudaMemcpyDeviceToHost, rc[0].stream));
                        CUDA_CHECK(cudaStreamSynchronize(rc[0].stream));
                        const bool is_pf = (rl > MAX_DEC_ROWS);
                        p0 = mac.send_moe(0, (uint16_t)l, rl, h_pf_ids, h_pf_wts, h_pf_hn, is_pf);
                    }
                    run_both([&](int r) {
                        run_prefill_shared_only(r, l, ro, rl);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    if (!multi_host || my_rank == 0) {
                        mac.recv_moe(p0, h_pf_routed);
                    }
                    run_both([&](int r) {
                        auto& ctx = rc[r];
                        auto st = ctx.stream;
                        bcast_routed(r, ctx.d_routed_pf, h_pf_routed, rl, st);
                        dsv41_vis::dsv41_add_routed_hc_post_kernel<<<dim3((H_DIM + 255) / 256, rl), 256, 0, st>>>(
                            ctx.d_mout + (size_t)ro * H_DIM, ctx.d_routed_pf,
                            ctx.d_x1 + (size_t)ro * 4 * H_DIM,
                            ctx.d_mix_f_post + (size_t)ro * 4,
                            ctx.d_mix_f_comb + (size_t)ro * 16,
                            ctx.d_streams[1 - cur] + (size_t)ro * 4 * H_DIM, rl, H_DIM);
                        CUDA_CHECK(cudaStreamSynchronize(st));
                    });
                }
            }

            run_both([&](int r) {
                auto& ctx = rc[r];
                auto st = ctx.stream;

                // Publish boundary ratio=1 KV pool & index keys directly into slots[slot_id].pools[3] & keys[3] on GPU(s)!
                const auto& lw_ced = ctx.layers[CED_BOUNDARY];
                sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(ctx.d_streams[0], ctx.d_pres[0], ctx.d_h, R, H_DIM);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_h, lw_ced.attn_norm, ctx.d_hn, R, H_DIM, RMS_EPS);
                sm120::launch_bf16_linear(st, ctx.d_hn, lw_ced.comp_wkv, ctx.d_lat, nullptr, R, HEAD_DIM, H_DIM, true);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_lat, lw_ced.comp_norm, ctx.d_latn, R, HEAD_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, R), 64, 0, st>>>(ctx.d_latn, ctx.d_latr, ctx.d_pos, ctx.rope_comp, R, 1, HEAD_DIM);
                sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, R), 32, 0, st>>>(
                    ctx.d_latr, ctx.d_pool_ptrs[3], ctx.d_row_slot, ctx.d_pos, R, HEAD_DIM);
                sm120::launch_bf16_linear(st, ctx.d_latn, lw_ced.ix_wk, ctx.d_ik, nullptr, R, IX_DIM, HEAD_DIM, true);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_ik, lw_ced.ix_k_norm, ctx.d_ikn, R, IX_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((IX_DIM / 2 + 63) / 64, 1, R), 64, 0, st>>>(ctx.d_ikn, ctx.d_ikn, ctx.d_pos, ctx.rope_comp, R, 1, IX_DIM);
                sm120::fp4pack_kernel<<<dim3(1, R), 32, 0, st>>>(
                    ctx.d_ikn, nullptr, nullptr, ctx.d_key_ptrs[3], ctx.d_row_slot, ctx.d_pos, R, IX_DIM);

                // Stash overlapping CED cone rows into d_ced_tail_x/pre on BOTH GPUs!
                uint32_t ov_lo = std::max(a, cone_start);
                uint32_t ov_hi = std::min(a + R, total_len);
                if (ov_hi > ov_lo) {
                    uint32_t cnt = ov_hi - ov_lo;
                    uint32_t soff = ov_lo - a;
                    uint32_t doff = ov_lo - cone_start;
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_ced_tail_x + (size_t)doff * 4 * H_DIM,
                                               ctx.d_streams[0] + (size_t)soff * 4 * H_DIM,
                                               (size_t)cnt * 4 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_ced_tail_pre + (size_t)doff * 4,
                                               ctx.d_pres[0] + (size_t)soff * 4,
                                               (size_t)cnt * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaStreamSynchronize(ctx.copy_stream));
            });
            a += R;
            slot_host[slot_id].ring_hi = std::max(slot_host[slot_id].ring_hi, a);
            if (!mid_snap_saved && mid_snap_pos > 0u && a == mid_snap_pos && (!has_vision || mid_snap_pos <= first_img_pos)) {
                std::vector<uint32_t> mid_toks(ids, ids + mid_snap_pos);
                save_prefix_snapshot(slot_id, mid_toks, nullptr, true);
                mid_snap_saved = true;
            }
        }
        st_us_prefill_lower.fetch_add((afd_now_ns() - t_low0) / 1000ULL, std::memory_order_relaxed);

        // ---- Phase 2: Exact Shrinking CED Cone over L20..39 (<= 2,668 -> 128 rows!) ----
        uint64_t t_up0 = afd_now_ns();
        uint64_t mac_rpc_ns = 0;

        // Copy CED cone inputs into d_streams[0] / d_pres[0] (offset 0 = cone_start)
        std::vector<int32_t> cone_pos(cone_rows), cone_vis(cone_rows), cone_slot(cone_rows, (int32_t)slot_id);
        for (uint32_t i = 0; i < cone_rows; ++i) {
            cone_pos[i] = (int32_t)(cone_start + i);
            cone_vis[i] = (int32_t)(cone_start + i + 1); // ratio=1
        }
        if (has_vision) {
            describe_vis_range(cone_start, cone_rows, nullptr, h_is_img);
        }
        run_both([&](int r) {
            auto& ctx = rc[r];
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_streams[0], ctx.d_ced_tail_x, (size_t)cone_rows * 4 * H_DIM * 2, cudaMemcpyDeviceToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_pres[0], ctx.d_ced_tail_pre, (size_t)cone_rows * 4 * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_pos, cone_pos.data(), cone_rows * 4, cudaMemcpyHostToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_vis, cone_vis.data(), cone_rows * 4, cudaMemcpyHostToDevice, ctx.stream));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_row_slot, cone_slot.data(), cone_rows * 4, cudaMemcpyHostToDevice, ctx.stream));
            if (has_vision) {
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_is_image, h_is_img.data(), cone_rows, cudaMemcpyHostToDevice, ctx.stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });

        const uint32_t taps_n = std::min<uint32_t>(DSPARK_WINDOW, cone_rows);
        const uint32_t taps_start_in_cone = cone_rows - taps_n;

        for (uint32_t l = 20; l < NUM_LAYERS; ++l) {
            // Exact shrinking CED cone per layer:
            //   keys_start_pos = max(cone_start, total_len - (128 + (40 - l) * 127))
            //   outs_start_pos = max(cone_start, total_len - (128 + (39 - l) * 127))
            uint32_t k_span = CED_KEPT_ROWS + (NUM_LAYERS - l) * 127u;
            uint32_t o_span = CED_KEPT_ROWS + (NUM_LAYERS - 1u - l) * 127u;
            uint32_t k_pos0 = (total_len > k_span) ? std::max(cone_start, total_len - k_span) : cone_start;
            uint32_t o_pos0 = (total_len > o_span) ? std::max(cone_start, total_len - o_span) : cone_start;
            uint32_t k_off  = k_pos0 - cone_start;
            uint32_t k_len  = total_len - k_pos0;
            uint32_t o_off  = o_pos0 - cone_start;
            uint32_t o_len  = total_len - o_pos0;

            const int cur = l & 1;
            const int tap_i = dspark_tap_idx(l);

            // Capture DSpark taps BEFORE layer l (matches forward.zig / prompt.zig!)
            if (tap_i >= 0) {
                run_both([&](int r) {
                    if (r != 0) return;
                    auto& ctx = rc[0];
                    k_afd::hc_mean_tap_kernel<<<dim3((H_DIM + 255) / 256, taps_n), 256, 0, ctx.stream>>>(
                        ctx.d_streams[cur] + (size_t)taps_start_in_cone * 4 * H_DIM,
                        ctx.d_pf_taps, taps_n, H_DIM, (uint32_t)tap_i, 3u);
                });
            }

            if (l < K) {
                // Local full layer (L20 or L21 when K=21/22!)
                run_both([&](int r) {
                    run_prefill_upper_attn_and_ffn_pre(r, l, slot_id, cone_start, k_off, k_len, o_off, o_len);
                    run_prefill_local_moe_and_post(r, l, o_off, o_len);
                    CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                });
            } else {
                // Hybrid AFD layer: RTX Attn+Router -> async Mac Routed MoE (overlapped with RTX Shared!) -> Combine+HC_Post
                run_both([&](int r) {
                    run_prefill_upper_attn_and_ffn_pre(r, l, slot_id, cone_start, k_off, k_len, o_off, o_len);
                    if (r == 0) {
                        auto& ctx = rc[0];
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_ids, ctx.d_picks + (size_t)o_off * TOPK, (size_t)o_len * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_wts, ctx.d_wts + (size_t)o_off * TOPK, (size_t)o_len * TOPK * 4, cudaMemcpyDeviceToHost, ctx.stream));
                        CUDA_CHECK(cudaMemcpyAsync(h_pf_hn,  ctx.d_hn + (size_t)o_off * H_DIM, (size_t)o_len * H_DIM * 2, cudaMemcpyDeviceToHost, ctx.stream));
                    }
                    CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                });

                // Pipelined multi-chunk full-duplex Mac RPC overlapped with RTX Shared Expert & Mac dual-bank PrefillArena!
                // On 10 GbE raw BF16 (!prefill_compress), nc=2 cuts Mac weight passes 2x while overlapping chunk0 GPU + chunk1 wire!
                uint64_t tm0 = afd_now_ns();
                const bool is_pf = (o_len > MAX_DEC_ROWS);
                uint32_t nc = 1u;
                if (prefill_chunks_override >= 1u && prefill_chunks_override <= 4u) {
                    nc = (o_len >= 512u) ? prefill_chunks_override : 1u;
                } else if (!mac.prefill_compress) {
                    nc = (o_len >= 1024u) ? 2u : 1u;
                } else {
                    nc = (o_len >= 1024u) ? 4u : ((o_len >= 512u) ? 2u : 1u);
                }
                if (nc >= 2u) {
                    uint32_t coff[4] = {}, clen[4] = {};
                    for (uint32_t c = 0; c < nc; ++c) {
                        uint32_t r0 = (o_len * c) / nc;
                        uint32_t r1 = (o_len * (c + 1u)) / nc;
                        coff[c] = r0;
                        clen[c] = r1 - r0;
                    }
                    AfdMacClient::PendingRpc pend[2];
                    if (!multi_host || my_rank == 0) {
                        pend[0] = mac.send_moe(0, (uint16_t)l, clen[0],
                            h_pf_ids + (size_t)coff[0] * TOPK, h_pf_wts + (size_t)coff[0] * TOPK,
                            h_pf_hn + (size_t)coff[0] * H_DIM, is_pf);
                        pend[1] = mac.send_moe(1, (uint16_t)l, clen[1],
                            h_pf_ids + (size_t)coff[1] * TOPK, h_pf_wts + (size_t)coff[1] * TOPK,
                            h_pf_hn + (size_t)coff[1] * H_DIM, is_pf);
                    }
                    // Run Shared Expert + AllReduce WHILE chunks 0 & 1 fly to Mac & compute!
                    run_both([&](int r) {
                        run_prefill_shared_only(r, l, o_off, o_len);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    if (!multi_host || my_rank == 0) {
                        for (uint32_t c = 2; c < nc; ++c) {
                            const uint32_t m = c & 1u;
                            mac.recv_moe(pend[m], h_pf_routed + (size_t)coff[c - 2u] * H_DIM);
                            pend[m] = mac.send_moe(m, (uint16_t)l, clen[c],
                                h_pf_ids + (size_t)coff[c] * TOPK, h_pf_wts + (size_t)coff[c] * TOPK,
                                h_pf_hn + (size_t)coff[c] * H_DIM, is_pf);
                        }
                        mac.recv_moe(pend[(nc - 2u) & 1u], h_pf_routed + (size_t)coff[nc - 2u] * H_DIM);
                        mac.recv_moe(pend[(nc - 1u) & 1u], h_pf_routed + (size_t)coff[nc - 1u] * H_DIM);
                    }
                } else {
                    AfdMacClient::PendingRpc p0{};
                    if (!multi_host || my_rank == 0) {
                        p0 = mac.send_moe(0, (uint16_t)l, o_len, h_pf_ids, h_pf_wts, h_pf_hn, is_pf);
                    }
                    run_both([&](int r) {
                        run_prefill_shared_only(r, l, o_off, o_len);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    if (!multi_host || my_rank == 0) {
                        mac.recv_moe(p0, h_pf_routed);
                    }
                }
                mac_rpc_ns += (afd_now_ns() - tm0);

                // H2D (+ NCCL bcast in multi_host) Mac routed output -> Combine with shared + HC_Post!
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    auto st = ctx.stream;
                    bcast_routed(r, ctx.d_routed_pf, h_pf_routed, o_len, st);
                    dsv41_vis::dsv41_add_routed_hc_post_kernel<<<dim3((H_DIM + 255) / 256, o_len), 256, 0, st>>>(
                        ctx.d_mout + (size_t)o_off * H_DIM, ctx.d_routed_pf,
                        ctx.d_x1 + (size_t)o_off * 4 * H_DIM,
                        ctx.d_mix_f_post + (size_t)o_off * 4,
                        ctx.d_mix_f_comb + (size_t)o_off * 16,
                        ctx.d_streams[1 - cur] + (size_t)o_off * 4 * H_DIM, o_len, H_DIM);
                    CUDA_CHECK(cudaStreamSynchronize(st));
                });
            }
        }

        // ---- Phase 3: Final Norm + Exact BF16 TP2 lm_head on final row (cone_rows - 1) ----
        uint64_t th0 = afd_now_ns();
        const uint32_t last_row = cone_rows - 1u;
        // Update exact L20..39 valid window floor (narrowest layer is L39 with k_span = CED_KEPT_ROWS + 127).
        {
            auto& sh = slot_host[slot_id];
            sh.ring_hi = std::max(sh.ring_hi, total_len);
            const uint32_t ring_lo = (sh.ring_hi > WIN_SLOTS) ? (sh.ring_hi - WIN_SLOTS) : 0u;
            const uint32_t l39_k_span = CED_KEPT_ROWS + 127u;
            const uint32_t l39_k_pos0 = (total_len > l39_k_span) ? std::max(cone_start, total_len - l39_k_span) : cone_start;
            if (hit && upper_valid && l39_k_pos0 <= cached_len && sh.upper_win_lo <= cached_len) {
                sh.upper_win_lo = std::max(sh.upper_win_lo, ring_lo);
            } else {
                sh.upper_win_lo = std::max(l39_k_pos0, ring_lo);
            }
        }
        std::vector<uint16_t> prev_taps;
        uint32_t prev_taps_rows = 0;
        if (hit && upper_valid && cone_start == cached_len && taps_n < DSPARK_WINDOW &&
            slot_host[slot_id].taps_prefill_rows > 0 && slot_host[slot_id].taps_prefill_end_pos == cached_len) {
            prev_taps = std::move(slot_host[slot_id].taps_prefill);
            prev_taps_rows = slot_host[slot_id].taps_prefill_rows;
        }
        const uint32_t keep_prev_taps = (prev_taps_rows > 0 && taps_n < DSPARK_WINDOW)
            ? std::min<uint32_t>(prev_taps_rows, DSPARK_WINDOW - taps_n) : 0u;
        const uint32_t total_taps_n = keep_prev_taps + taps_n;

        run_both([&](int r) {
            auto& ctx = rc[r];
            auto st = ctx.stream;
            // After L39 (cur=1 -> out=0), output is in d_streams[0], d_pres[0]!
            sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, 1), 256, 0, st>>>(
                ctx.d_streams[0] + (size_t)last_row * 4 * H_DIM,
                ctx.d_pres[0] + (size_t)last_row * 4, ctx.d_hf, 1, H_DIM);
            sm120::rmsnorm_kernel<<<1, 256, 0, st>>>(ctx.d_hf, ctx.final_norm, ctx.d_hfn, 1, H_DIM, RMS_EPS);
            k_afd::dispatch_bf16_lm_head_decode(
                st, ctx.d_hfn, ctx.head_w_local, ctx.d_logits_local, 1, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
            gather_logits_to_host(r, 0u, 1u, st);
            if (r == 0) {
                slot_host[slot_id].taps_prefill.resize((size_t)total_taps_n * 3 * H_DIM);
                slot_host[slot_id].taps_prefill_rows = total_taps_n;
                slot_host[slot_id].taps_prefill_end_pos = total_len;
                if (keep_prev_taps > 0) {
                    const uint32_t skip_prev = prev_taps_rows - keep_prev_taps;
                    memcpy(slot_host[slot_id].taps_prefill.data(),
                           prev_taps.data() + (size_t)skip_prev * 3 * H_DIM,
                           (size_t)keep_prev_taps * 3 * H_DIM * 2);
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    slot_host[slot_id].taps_prefill.data() + (size_t)keep_prev_taps * 3 * H_DIM,
                    ctx.d_pf_taps,
                    (size_t)taps_n * 3 * H_DIM * 2, cudaMemcpyDeviceToHost, st));
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
        });
        if (!multi_host || my_rank == 0) {
            memcpy(out_last_logits, h_logits_pin[0], VOCAB_LOCAL * sizeof(float));
            if (TP_WORLD > 1u) {
                memcpy(out_last_logits + VOCAB_LOCAL, h_logits_pin[1], VOCAB_LOCAL * sizeof(float));
            }
        }
        st_us_lm_head.fetch_add((afd_now_ns() - th0) / 1000ULL, std::memory_order_relaxed);

        uint64_t up_tot = afd_now_ns() - t_up0;
        st_us_prefill_mac_rpc.fetch_add(mac_rpc_ns / 1000ULL, std::memory_order_relaxed);
        st_us_prefill_upper_rtx.fetch_add((up_tot > mac_rpc_ns ? up_tot - mac_rpc_ns : 0) / 1000ULL, std::memory_order_relaxed);

        slot_host[slot_id].tokens.assign(ids, ids + total_len);
        slot_host[slot_id].has_vision = has_vision;
        pf_guard.committed = true;
        if (out_taps_rows) *out_taps_rows = total_taps_n;
        if (!has_vision) {
            save_prefix_snapshot(slot_id, slot_host[slot_id].tokens, out_last_logits, false, true);
        }
        for (uint32_t r = rank_begin(); r < rank_end(); ++r) rc[r].update_peak_vram();
        if (multi_host && my_rank == 0) sync_r1_health_locked();
        (void)t_all0;
        return 0;
    }

    // Helper: DMA-overlapped 4-quarter P2P RS+AG local prefill slices (exact prefill path)
    void run_prefill_attn_slice(
            int r, uint32_t l, uint32_t row_off, uint32_t sub_R, uint32_t slice_idx,
            uint32_t slot_id, uint32_t chunk_start, bool has_engram) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        uint16_t* x_in = ctx.d_streams[cur] + (size_t)row_off * 4 * H_DIM;
        float*    p_in = ctx.d_pres[cur] + (size_t)row_off * 4;
        const float* rope_tbl = (compress_ratio(l) > 0) ? ctx.rope_comp : ctx.rope_win;
        const uint32_t slice_start = chunk_start + row_off;

        const int ei = engram_idx(l);
        if (has_engram && ei >= 0) {
            if (slice_idx == 0) CUDA_CHECK(cudaStreamWaitEvent(st, ctx.ev_eng_ready[ei], 0));
            const uint16_t* eng_src = (ei == 0 ? ctx.d_engram_in_l1 : ctx.d_engram_in_l14) + (size_t)row_off * ENGRAM_ROW_W;
            uint32_t nblks = (sub_R * ENGRAM_ROW_W) >> 5;
            sm120::act_quant_fp8<<<(nblks + 63) / 64, 256, 0, st>>>(eng_src, ctx.d_q_fp8, ctx.d_s_fp8, sub_R, ENGRAM_ROW_W);
            sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.engram_wkv.w, lw.engram_wkv.s, ctx.d_engram_kv, nullptr, sub_R, ENGRAM_KV_DIM, ENGRAM_ROW_W, 1, true);
            dsv41_vis::dsv41_engram_gate_kernel<<<sub_R * 4, 256, 0, st>>>(x_in, ctx.d_engram_kv, lw.engram_q, lw.engram_k, ctx.d_engram_gate, sub_R, H_DIM, RMS_EPS, 1.0f / sqrtf((float)H_DIM),
                                                                 active_vis_flags ? (ctx.d_is_image + row_off) : nullptr);
            sm120::engram_add_vec4_kernel<<<dim3((H_DIM + 255) / 256, sub_R), 256, 0, st>>>(x_in, ctx.d_engram_kv, ctx.d_engram_gate, sub_R, H_DIM);
        }

        if (sub_R >= 16) sm120::hc_mix_prefill_tc<<<(sub_R + 15) / 16, 256, 0, st>>>(
            x_in, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
            ctx.d_mix_a_pre + (size_t)row_off * 4, ctx.d_mix_a_post + (size_t)row_off * 4, ctx.d_mix_a_comb + (size_t)row_off * 16,
            sub_R, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        else             sm120::hc_mix_kernel<<<sub_R, 256, 0, st>>>(
            x_in, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
            ctx.d_mix_a_pre + (size_t)row_off * 4, ctx.d_mix_a_post + (size_t)row_off * 4, ctx.d_mix_a_comb + (size_t)row_off * 16,
            4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);

        const bool need_hn = is_kv_source(l) || is_ix_source(l);
        sm120::hc_pre_rmsnorm_quant<<<sub_R, 256, 0, st>>>(x_in, p_in, lw.attn_norm, need_hn ? ctx.d_hn : nullptr, ctx.d_q_fp8, ctx.d_s_fp8, sub_R, RMS_EPS, H_DIM);
        sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wq_a.w, lw.wq_a.s, ctx.d_qa, nullptr, sub_R, Q_LORA, H_DIM, 1, true);
        sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wkv.w,  lw.wkv.s,  ctx.d_kv, nullptr, sub_R, HEAD_DIM, H_DIM, 1, true);
        sm120::qnorm_quant_fp8_kernel<<<sub_R, 256, 0, st>>>(ctx.d_qa, lw.q_norm, ctx.d_qr_q, ctx.d_qr_s, sub_R, RMS_EPS);

        uint32_t g0 = (slice_start > 127u) ? (slice_start - 127u) : 0u;
        uint32_t prior = slice_start - g0;
        if (prior > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_wlin + (size_t)(127 - prior) * HEAD_DIM,
                                       ctx.slots[slot_id].windows[l] + (size_t)(g0 % WIN_SLOTS) * HEAD_DIM,
                                       (size_t)prior * HEAD_DIM * 2, cudaMemcpyDeviceToDevice, st));
        }
        uint32_t scat_start = (sub_R > WIN_SLOTS) ? (sub_R - WIN_SLOTS) : 0u;
        sm120::kvnorm_rope_quant_scatter_kernel<<<sub_R, 512, 0, st>>>(
            ctx.d_kv, lw.kv_norm, ctx.d_pos + row_off, rope_tbl, ctx.d_win_ptrs[l], ctx.d_row_slot + row_off,
            ctx.d_wlin + 127 * HEAD_DIM, sub_R, WIN_SLOTS, scat_start, RMS_EPS);

        sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.wq_b.w, lw.wq_b.s, ctx.d_q, nullptr, sub_R, HEADS_LOCAL * HEAD_DIM, Q_LORA, 1, true);
        sm120::rope_last64_kernel<<<dim3(HEADS_LOCAL, sub_R), 32, 0, st>>>(ctx.d_q, ctx.d_pos + row_off, rope_tbl, sub_R, HEADS_LOCAL, HEAD_DIM);

        int kidx = kv_source_idx(l);
        if (kidx >= 0) {
            sm120::launch_bf16_linear(st, ctx.d_hn, lw.comp_wkv,   nullptr, ctx.d_cf + (size_t)row_off * HEAD_DIM, sub_R, HEAD_DIM, H_DIM, true);
            sm120::launch_bf16_linear(st, ctx.d_hn, lw.comp_wgate, nullptr, ctx.d_cg + (size_t)row_off * HEAD_DIM, sub_R, HEAD_DIM, H_DIM, true);
            sm120::pool2_segs_kernel<<<dim3((HEAD_DIM + 255) / 256, 1), 256, 0, st>>>(
                ctx.d_cf, ctx.d_cg, ctx.d_carry_ptrs[kidx], nullptr,
                ctx.d_seg_base + slice_idx, ctx.d_seg_rows + slice_idx, ctx.d_seg_slot + slice_idx,
                ctx.d_pos, ctx.d_lat, 1, HEAD_DIM, MAX_DEC_ROWS);
            sm120::rmsnorm_kernel<<<sub_R, 256, 0, st>>>(ctx.d_lat + (size_t)row_off * HEAD_DIM, lw.comp_norm, ctx.d_latn + (size_t)row_off * HEAD_DIM, sub_R, HEAD_DIM, RMS_EPS);
            sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, sub_R), 64, 0, st>>>(
                ctx.d_latn + (size_t)row_off * HEAD_DIM, ctx.d_latr + (size_t)row_off * HEAD_DIM, ctx.d_cpos + row_off, rope_tbl, sub_R, 1, HEAD_DIM);
            sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, sub_R), 32, 0, st>>>(
                ctx.d_latr + (size_t)row_off * HEAD_DIM, ctx.d_pool_ptrs[kidx], ctx.d_row_slot + row_off, ctx.d_dest + row_off, sub_R, HEAD_DIM);
            sm120::launch_bf16_linear(st, ctx.d_latn + (size_t)row_off * HEAD_DIM, lw.ix_wk, ctx.d_ik + (size_t)row_off * IX_DIM, nullptr, sub_R, IX_DIM, HEAD_DIM, true);
            sm120::rmsnorm_kernel<<<sub_R, 256, 0, st>>>(ctx.d_ik + (size_t)row_off * IX_DIM, lw.ix_k_norm, ctx.d_ikn + (size_t)row_off * IX_DIM, sub_R, IX_DIM, RMS_EPS);
            sm120::rope_kernel<<<dim3((IX_DIM / 2 + 63) / 64, 1, sub_R), 64, 0, st>>>(
                ctx.d_ikn + (size_t)row_off * IX_DIM, ctx.d_ikn + (size_t)row_off * IX_DIM, ctx.d_cpos + row_off, rope_tbl, sub_R, 1, IX_DIM);
            sm120::fp4pack_kernel<<<dim3(1, sub_R), 32, 0, st>>>(
                ctx.d_ikn + (size_t)row_off * IX_DIM, nullptr, nullptr, ctx.d_key_ptrs[kidx], ctx.d_row_slot + row_off, ctx.d_dest + row_off, sub_R, IX_DIM);
        }

        if (is_ix_source(l)) {
            sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.ix_wq_b.w, lw.ix_wq_b.s, ctx.d_ixq, nullptr, sub_R, IX_HEADS * IX_DIM, Q_LORA, 1, true);
            sm120::rope_kernel<<<dim3((IX_DIM / 2 + 63) / 64, IX_HEADS, sub_R), 64, 0, st>>>(ctx.d_ixq, ctx.d_ixq, ctx.d_pos + row_off, rope_tbl, sub_R, IX_HEADS, IX_DIM);
            sm120::fp4pack_kernel<<<dim3(((IX_HEADS * IX_DIM / 32) + 31) / 32, sub_R), 32, 0, st>>>(ctx.d_ixq, ctx.d_ixqc, ctx.d_ixqs, nullptr, nullptr, nullptr, sub_R, IX_HEADS * IX_DIM);
            sm120::launch_bf16_linear(st, ctx.d_hn, lw.ix_wp, ctx.d_ixw, nullptr, sub_R, IX_HEADS, H_DIM, true);
            for (uint32_t t = 0; t < sub_R; t += IX_PF_ROWS_R2) {
                uint32_t sub = std::min<uint32_t>(IX_PF_ROWS_R2, sub_R - t);
                uint32_t nkeys = (slice_start + t + sub) / 2u;
                if (nkeys > 0) {
                    dim3 grid((nkeys + 63) / 64, (sub + 63) / 64);
                    sm120::ix_scores_prefill_tc<<<grid, 256, 0, st>>>(
                        ctx.d_ixqc + (size_t)t * 2048, ctx.d_ixqs + (size_t)t * 128,
                        ctx.d_ixw + (size_t)t * 32, ctx.slots[slot_id].keys[kidx],
                        ctx.d_scores, sub, nkeys, slice_start + t + 1, 2u, nkeys);
                }
                sm120::topk512_warp_kernel<<<sub, 1024, 0, st>>>(
                    reinterpret_cast<const uint32_t*>(ctx.d_scores), ctx.d_vis + row_off + t,
                    ctx.d_sel + (size_t)(row_off + t) * 512, std::max<uint32_t>(nkeys, 1u));
            }
        }

        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);
        int src_l = kv_source_layer(l);
        int src_kidx = (src_l >= 0) ? kv_source_idx((uint32_t)src_l) : -1;
        sm120::csa2_prefill_tc_qreg_quant<<<dim3(sub_R, HEADS_LOCAL / 32u), 256, sm120::CSA2_QREG_SMEM, st>>>(
            ctx.d_q, ctx.d_wlin, (src_kidx >= 0) ? ctx.slots[slot_id].pools[src_kidx] : nullptr,
            ctx.d_sel + (size_t)row_off * 512, ctx.d_pos + row_off, lw.sink, rope_tbl, ctx.d_oq_q, ctx.d_oq_s,
            sub_R, HEADS_LOCAL, WIN_SLOTS, (int32_t)slice_start, (src_kidx >= 0), attn_scale);
        sm120::launch_fp8_linear(st, ctx.d_oq_q, ctx.d_oq_s, lw.wo_a.w, lw.wo_a.s, ctx.d_oa, nullptr, sub_R, O_LORA, 4096, O_GROUPS_L, true);
        uint32_t blks2 = (sub_R * O_GROUPS_L * O_LORA) >> 5;
        sm120::act_quant_ungroup_wob<<<(blks2 + 63) / 64, 256, 0, st>>>(ctx.d_oa, ctx.d_q_fp8, ctx.d_s_fp8, sub_R, O_GROUPS_L, O_LORA);
        sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wo_b.w, lw.wo_b.s, nullptr,
                                      ctx.d_aout_f32 + (size_t)row_off * H_DIM, sub_R, H_DIM, O_GROUPS_L * O_LORA, 1, true);
    }

    void run_prefill_ffn_pre_slice(int r, uint32_t l, uint32_t row_off, uint32_t sub_R) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        uint16_t* x_in  = ctx.d_streams[cur] + (size_t)row_off * 4 * H_DIM;
        uint16_t* x1    = ctx.d_x1 + (size_t)row_off * 4 * H_DIM;
        float*    p_out = ctx.d_pres[1 - cur] + (size_t)row_off * 4;

        sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, sub_R), 256, 0, st>>>(
            ctx.d_aout + (size_t)row_off * H_DIM, x_in,
            ctx.d_mix_a_post + (size_t)row_off * 4, ctx.d_mix_a_comb + (size_t)row_off * 16, x1, sub_R, H_DIM);
        if (sub_R >= 16) sm120::hc_mix_prefill_tc<<<(sub_R + 15) / 16, 256, 0, st>>>(
            x1, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, p_out,
            ctx.d_mix_f_post + (size_t)row_off * 4, ctx.d_mix_f_comb + (size_t)row_off * 16,
            sub_R, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        else             sm120::hc_mix_kernel<<<sub_R, 256, 0, st>>>(
            x1, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, p_out,
            ctx.d_mix_f_post + (size_t)row_off * 4, ctx.d_mix_f_comb + (size_t)row_off * 16,
            4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        sm120::hc_pre_rmsnorm_quant<<<sub_R, 256, 0, st>>>(
            x1, ctx.d_mix_a_pre + (size_t)row_off * 4, lw.ffn_norm,
            ctx.d_hn + (size_t)row_off * H_DIM,
            ctx.d_q_fp8 + (size_t)row_off * H_DIM,
            ctx.d_s_fp8 + (size_t)row_off * (H_DIM >> 5), sub_R, RMS_EPS, H_DIM);
        sm120::launch_bf16_linear(st, ctx.d_hn + (size_t)row_off * H_DIM, lw.gate_w, nullptr,
                                       ctx.d_gate_logits + (size_t)row_off * N_EXPERTS, sub_R, N_EXPERTS, H_DIM, true);
        if (active_vis_flags) {
            dsv41_vis::dsv41_router_select_kernel<<<sub_R, 32, 0, st>>>(
                ctx.d_gate_logits + (size_t)row_off * N_EXPERTS, lw.gate_b,
                ctx.d_picks + (size_t)row_off * TOPK, ctx.d_wts + (size_t)row_off * TOPK, sub_R, ROUTED_SCALE,
                lw.gate_bvl, ctx.d_is_image + row_off);
        } else {
            sm120::router_select_kernel<<<sub_R, 32, 0, st>>>(
                ctx.d_gate_logits + (size_t)row_off * N_EXPERTS, lw.gate_b,
                ctx.d_picks + (size_t)row_off * TOPK, ctx.d_wts + (size_t)row_off * TOPK, sub_R, ROUTED_SCALE);
        }
    }

    void run_prefill_shared_slice(int r, uint32_t l, uint32_t row_off, uint32_t sub_R) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        sm120::fp8_shared_gu_swiglu_quant<2><<<dim3(EXP_W_LOCAL / 64, (sub_R + 127) / 128), 256, sm120::SharedGuCfg<2>::SMEM, st>>>(
            ctx.d_q_fp8 + (size_t)row_off * H_DIM, ctx.d_s_fp8 + (size_t)row_off * (H_DIM >> 5),
            lw.shared_w1.w, lw.shared_w1.s, lw.shared_w3.w, lw.shared_w3.s, ctx.d_qr_q, ctx.d_qr_s, sub_R, EXP_W_LOCAL, H_DIM);
        sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr,
                                      ctx.d_sout_f32 + (size_t)row_off * H_DIM, sub_R, H_DIM, EXP_W_LOCAL, 1, true);
    }

    std::exception_ptr eng_wait_exc = nullptr;
    void wait_engram_l14_synced(int r) {
        if (r == 0) {
            eng_wait_exc = nullptr;
            try {
                uint64_t w_ns = engram.wait_async();
                st_us_engram.fetch_add(w_ns / 1000ULL, std::memory_order_relaxed);
            } catch (...) {
                eng_wait_exc = std::current_exception();
            }
        }
        sync_ranks();
        if (eng_wait_exc) {
            if (r == 0) std::rethrow_exception(eng_wait_exc);
            return;
        }
    }

    void run_prefill_lower_chunk_rank(
            int r, uint32_t R, uint32_t slot_id, uint32_t chunk_start, bool has_engram,
            uint32_t ns, const uint32_t sl_off[4], const uint32_t sl_len[4], uint32_t local_end = 20u) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto st = ctx.stream;

        if (has_engram) {
            if (multi_host) {
                bcast_engram(0, R, st);
                CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[0], st));
                if (!l14_async_flag && (ns == 1 || local_end < 20u)) {
                    bcast_engram(1, R, st);
                    CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], st));
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l1, h_engram_pin[0], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[0], ctx.copy_stream));
                if (!l14_async_flag && (ns == 1 || local_end < 20u)) {
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                    CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.copy_stream));
                }
            }
        }

        if (local_end == 0u) return;

        if (ns >= 2) {
            int ar_slot = 0;
            int prev_moe_slot[4] = { -1, -1, -1, -1 };

            for (uint32_t l = 0; l < local_end; ++l) {
                int attn_slot[4] = { -1, -1, -1, -1 };
                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t ro = sl_off[s], rl = sl_len[s];
                    if (prev_moe_slot[s] >= 0) {
                        wait_prefill_p2p_ar(r, prev_moe_slot[s]);
                        const int pcur = (l - 1) & 1;
                        sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, rl), 256, 0, st>>>(
                            ctx.d_mout + (size_t)ro * H_DIM, ctx.d_x1 + (size_t)ro * 4 * H_DIM,
                            ctx.d_mix_f_post + (size_t)ro * 4, ctx.d_mix_f_comb + (size_t)ro * 16,
                            ctx.d_streams[1 - pcur] + (size_t)ro * 4 * H_DIM, rl, H_DIM);
                        prev_moe_slot[s] = -1;
                    }
                    run_prefill_attn_slice(r, l, ro, rl, s, slot_id, chunk_start, has_engram);
                    attn_slot[s] = ar_slot++;
                    launch_prefill_p2p_ar(r, attn_slot[s],
                                          ctx.d_aout_f32 + (size_t)ro * H_DIM,
                                          ctx.d_aout + (size_t)ro * H_DIM,
                                          peer.d_aout + (size_t)ro * H_DIM,
                                          (size_t)rl * H_DIM);
                }

                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t ro = sl_off[s], rl = sl_len[s];
                    wait_prefill_p2p_ar(r, attn_slot[s]);
                    if (s == ns - 1 && has_engram && !l14_async_flag && l == 2) {
                        if (multi_host) {
                            bcast_engram(1, R, st);
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], st));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.copy_stream));
                        }
                    }
                    if (s == ns - 1 && has_engram && l14_async_flag && l == 13) {
                        if (!multi_host || r == 0) {
                            wait_engram_l14_synced(r);
                            if (eng_wait_exc) return;
                        }
                        if (multi_host) {
                            bcast_engram(1, R, st);
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], st));
                        } else {
                            CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                            CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.copy_stream));
                        }
                    }
                    run_prefill_ffn_pre_slice(r, l, ro, rl);
                    if (s == 0) run_prefill_shared_slice(r, l, ro, rl);
                }

                const auto& lw = ctx.layers[l];
                sm120::moe_plan_dual_kernel<<<1, 512, 0, st>>>(
                    ctx.d_picks, ctx.d_wts, (int)(R * TOPK), ctx.d_off, ctx.d_erow, ctx.d_ewt,
                    ctx.d_tiles, ctx.d_ntiles, ctx.d_tiles128, ctx.d_ntiles128, ctx.d_active_e, ctx.d_nactive, ctx.d_ek,
                    (int)N_EXPERTS, (int)TOPK);
                uint32_t max_tiles = (R * TOPK) / 64 + N_EXPERTS;
                uint32_t max_tiles128 = (R * TOPK) / 128 + N_EXPERTS;
                sm120::dispatch_moe_gu_prefill(
                    st, (int)R, EXP_W_LOCAL, (int)max_tiles,
                    ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_off, ctx.d_erow, ctx.d_tiles, ctx.d_ntiles, lw.experts_pack, ctx.d_q2, ctx.d_s2,
                    exp_layout, (uint32_t)spec.act_mode, spec.act_limit);
                sm120::dispatch_moe_down_prefill(
                    st, (int)R, H_DIM, (int)max_tiles128,
                    ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_erow, ctx.d_ek, ctx.d_ewt, ctx.d_tiles128, ctx.d_ntiles128, lw.experts_pack, ctx.d_eout_dec,
                    exp_layout, (int)TOPK);

                for (uint32_t s = 0; s < ns; ++s) {
                    const uint32_t ro = sl_off[s], rl = sl_len[s];
                    if (s > 0) run_prefill_shared_slice(r, l, ro, rl);
                    sm120::moe_combine_local_vec4_kernel<<<((size_t)rl * (H_DIM / 4) + 255) / 256, 256, 0, st>>>(
                        ctx.d_eout_dec + (size_t)ro * TOPK * H_DIM,
                        ctx.d_sout_f32 + (size_t)ro * H_DIM,
                        ctx.d_yr_f32 + (size_t)ro * H_DIM, rl, H_DIM);
                    prev_moe_slot[s] = ar_slot++;
                    launch_prefill_p2p_ar(r, prev_moe_slot[s],
                                          ctx.d_yr_f32 + (size_t)ro * H_DIM,
                                          ctx.d_mout + (size_t)ro * H_DIM,
                                          peer.d_mout + (size_t)ro * H_DIM,
                                          (size_t)rl * H_DIM);
                }
            }
            const int pcur = (local_end - 1u) & 1;
            for (uint32_t s = 0; s < ns; ++s) {
                if (prev_moe_slot[s] >= 0) {
                    const uint32_t ro = sl_off[s], rl = sl_len[s];
                    wait_prefill_p2p_ar(r, prev_moe_slot[s]);
                    sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, rl), 256, 0, st>>>(
                        ctx.d_mout + (size_t)ro * H_DIM, ctx.d_x1 + (size_t)ro * 4 * H_DIM,
                        ctx.d_mix_f_post + (size_t)ro * 4, ctx.d_mix_f_comb + (size_t)ro * 16,
                        ctx.d_streams[1 - pcur] + (size_t)ro * 4 * H_DIM, rl, H_DIM);
                }
            }
        } else {
            for (uint32_t l = 0; l < local_end; ++l) {
                if (has_engram && l14_async_flag && l == 14u) {
                    if (!multi_host || r == 0) {
                        wait_engram_l14_synced(r);
                        if (eng_wait_exc) return;
                    }
                    if (multi_host) {
                        bcast_engram(1, R, st);
                        CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], st));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, ctx.copy_stream));
                        CUDA_CHECK(cudaEventRecord(ctx.ev_eng_ready[1], ctx.copy_stream));
                    }
                }
                const int cur = l & 1;
                run_prefill_attn_slice(r, l, 0, R, 0, slot_id, chunk_start, has_engram);
                prefill_p2p_ar_rows(r, ctx.d_aout_f32, ctx.d_aout, peer.d_aout, R);
                run_prefill_ffn_pre_slice(r, l, 0, R);
                run_prefill_shared_slice(r, l, 0, R);
                const auto& lw = ctx.layers[l];
                sm120::moe_plan_dual_kernel<<<1, 512, 0, st>>>(
                    ctx.d_picks, ctx.d_wts, (int)(R * TOPK), ctx.d_off, ctx.d_erow, ctx.d_ewt,
                    ctx.d_tiles, ctx.d_ntiles, ctx.d_tiles128, ctx.d_ntiles128, ctx.d_active_e, ctx.d_nactive, ctx.d_ek,
                    (int)N_EXPERTS, (int)TOPK);
                uint32_t max_tiles = (R * TOPK) / 64 + N_EXPERTS;
                uint32_t max_tiles128 = (R * TOPK) / 128 + N_EXPERTS;
                sm120::dispatch_moe_gu_prefill(
                    st, (int)R, EXP_W_LOCAL, (int)max_tiles,
                    ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_off, ctx.d_erow, ctx.d_tiles, ctx.d_ntiles, lw.experts_pack, ctx.d_q2, ctx.d_s2,
                    exp_layout, (uint32_t)spec.act_mode, spec.act_limit);
                sm120::dispatch_moe_down_prefill(
                    st, (int)R, H_DIM, (int)max_tiles128,
                    ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_erow, ctx.d_ek, ctx.d_ewt, ctx.d_tiles128, ctx.d_ntiles128, lw.experts_pack, ctx.d_eout_dec,
                    exp_layout, (int)TOPK);
                sm120::moe_combine_local_vec4_kernel<<<((size_t)R * (H_DIM / 4) + 255) / 256, 256, 0, st>>>(
                    ctx.d_eout_dec, ctx.d_sout_f32, ctx.d_yr_f32, R, H_DIM);
                prefill_p2p_ar_rows(r, ctx.d_yr_f32, ctx.d_mout, peer.d_mout, R);
                sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, R), 256, 0, st>>>(
                    ctx.d_mout, ctx.d_x1, ctx.d_mix_f_post, ctx.d_mix_f_comb, ctx.d_streams[1 - cur], R, H_DIM);
            }
        }
    }

    // Helper: upper prefill layer L20..39 attention + candidate/masked indexer + FFN pre + Router
    // Writes SWA keys for [k_off..k_off+k_len), runs Attn+FFN_pre+Router on [o_off..o_off+o_len)!
    void run_prefill_upper_attn_and_ffn_pre(
            int r, uint32_t l, uint32_t slot_id, uint32_t cone_start,
            uint32_t k_off, uint32_t k_len, uint32_t o_off, uint32_t o_len) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        const float* rope_tbl = ctx.rope_comp;
        const uint32_t k_pos0 = cone_start + k_off;
        const uint32_t o_pos0 = cone_start + o_off;

        uint16_t* x_k = ctx.d_streams[cur] + (size_t)k_off * 4 * H_DIM;
        float*    p_k = ctx.d_pres[cur] + (size_t)k_off * 4;
        uint16_t* x_o = ctx.d_streams[cur] + (size_t)o_off * 4 * H_DIM;
        uint16_t* x1_o = ctx.d_x1 + (size_t)o_off * 4 * H_DIM;
        float*    p_out = ctx.d_pres[1 - cur] + (size_t)o_off * 4;

        // 1. SWA keys over [k_off .. k_off + k_len)
        sm120::hc_pre_rmsnorm_quant<<<k_len, 256, 0, st>>>(
            x_k, p_k, lw.attn_norm, is_ix_source(l) ? (ctx.d_hn + (size_t)k_off * H_DIM) : nullptr,
            ctx.d_q_fp8 + (size_t)k_off * H_DIM, ctx.d_s_fp8 + (size_t)k_off * (H_DIM >> 5), k_len, RMS_EPS, H_DIM);
        sm120::launch_fp8_linear(st, ctx.d_q_fp8 + (size_t)k_off * H_DIM, ctx.d_s_fp8 + (size_t)k_off * 160,
                                      lw.wkv.w, lw.wkv.s, ctx.d_kv, nullptr, k_len, HEAD_DIM, H_DIM, 1, true);

        uint32_t g0 = (k_pos0 > 127u) ? (k_pos0 - 127u) : 0u;
        uint32_t prior = k_pos0 - g0;
        if (prior > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_wlin + (size_t)(127 - prior) * HEAD_DIM,
                                       ctx.slots[slot_id].windows[l] + (size_t)(g0 % WIN_SLOTS) * HEAD_DIM,
                                       (size_t)prior * HEAD_DIM * 2, cudaMemcpyDeviceToDevice, st));
        }
        uint32_t scat_start = (k_len > WIN_SLOTS) ? (k_len - WIN_SLOTS) : 0u;
        sm120::kvnorm_rope_quant_scatter_kernel<<<k_len, 512, 0, st>>>(
            ctx.d_kv, lw.kv_norm, ctx.d_pos + k_off, rope_tbl, ctx.d_win_ptrs[l], ctx.d_row_slot + k_off,
            ctx.d_wlin + 127 * HEAD_DIM, k_len, WIN_SLOTS, scat_start, RMS_EPS);

        // 2. Attention HC mix + Q projection over [o_off .. o_off + o_len)
        if (o_len >= 16) sm120::hc_mix_prefill_tc<<<(o_len + 15) / 16, 256, 0, st>>>(x_o, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, ctx.d_mix_a_pre + (size_t)o_off * 4, ctx.d_mix_a_post + (size_t)o_off * 4, ctx.d_mix_a_comb + (size_t)o_off * 16, o_len, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        else             sm120::hc_mix_kernel<<<o_len, 256, 0, st>>>(x_o, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, ctx.d_mix_a_pre + (size_t)o_off * 4, ctx.d_mix_a_post + (size_t)o_off * 4, ctx.d_mix_a_comb + (size_t)o_off * 16, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);

        sm120::launch_fp8_linear(st, ctx.d_q_fp8 + (size_t)o_off * H_DIM, ctx.d_s_fp8 + (size_t)o_off * 160,
                                      lw.wq_a.w, lw.wq_a.s, ctx.d_qa, nullptr, o_len, Q_LORA, H_DIM, 1, true);
        sm120::qnorm_quant_fp8_kernel<<<o_len, 256, 0, st>>>(ctx.d_qa, lw.q_norm, ctx.d_qr_q, ctx.d_qr_s, o_len, RMS_EPS);
        sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.wq_b.w, lw.wq_b.s, ctx.d_q, nullptr, o_len, HEADS_LOCAL * HEAD_DIM, Q_LORA, 1, true);
        sm120::rope_last64_kernel<<<dim3(HEADS_LOCAL, o_len), 32, 0, st>>>(ctx.d_q, ctx.d_pos + o_off, rope_tbl, o_len, HEADS_LOCAL, HEAD_DIM);

        // 3. Indexer (L20 builds CM candidate mask; L24,28,32,36 use CM candidate mask!)
        if (is_ix_source(l)) {
            sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.ix_wq_b.w, lw.ix_wq_b.s, ctx.d_ixq, nullptr, o_len, IX_HEADS * IX_DIM, Q_LORA, 1, true);
            sm120::rope_kernel<<<dim3((IX_DIM / 2 + 63) / 64, IX_HEADS, o_len), 64, 0, st>>>(ctx.d_ixq, ctx.d_ixq, ctx.d_pos + o_off, rope_tbl, o_len, IX_HEADS, IX_DIM);
            sm120::fp4pack_kernel<<<dim3(((IX_HEADS * IX_DIM / 32) + 31) / 32, o_len), 32, 0, st>>>(ctx.d_ixq, ctx.d_ixqc, ctx.d_ixqs, nullptr, nullptr, nullptr, o_len, IX_HEADS * IX_DIM);
            sm120::launch_bf16_linear(st, ctx.d_hn + (size_t)o_off * H_DIM, lw.ix_wp, ctx.d_ixw, nullptr, o_len, IX_HEADS, H_DIM, true);

            const bool masked = uses_candidates(l);
            for (uint32_t t = 0; t < o_len; t += IX_PF_ROWS_R1) {
                uint32_t sub = std::min<uint32_t>(IX_PF_ROWS_R1, o_len - t);
                uint32_t nkeys = o_pos0 + t + sub; // ratio=1
                if (nkeys > 0) {
                    dim3 grid((nkeys + 63) / 64, (sub + 63) / 64);
                    k_afd::ix_scores_prefill_masked_tc<<<grid, 256, 0, st>>>(
                        ctx.d_ixqc + (size_t)t * 2048, ctx.d_ixqs + (size_t)t * 128,
                        ctx.d_ixw + (size_t)t * 32, ctx.slots[slot_id].keys[3],
                        masked ? (ctx.d_cmask_pf + (size_t)(o_off + t) * ctx.max_blocks) : nullptr,
                        masked ? ctx.max_blocks : 0u,
                        ctx.d_scores, sub, nkeys, o_pos0 + t + 1, 1u, nkeys);
                    if (l == 20) {
                        k_afd::cand_blocks_prefill_kernel<<<sub, 1024, 0, st>>>(
                            reinterpret_cast<const uint32_t*>(ctx.d_scores), ctx.d_vis + o_off + t,
                            ctx.d_cand_kd, ctx.d_cmask_pf + (size_t)(o_off + t) * ctx.max_blocks,
                            nkeys, nkeys, ctx.max_blocks, CAND_TOPK_BLOCKS);
                    }
                }
                sm120::topk512_warp_kernel<<<sub, 1024, 0, st>>>(
                    reinterpret_cast<const uint32_t*>(ctx.d_scores), ctx.d_vis + o_off + t,
                    ctx.d_sel + (size_t)(o_off + t) * 512, std::max<uint32_t>(nkeys, 1u));
            }
        }

        // 4. CSA2 Attention over [o_off..o_off+o_len): wlin starts at k_pos0 - 127, so o_pos0 starts at offset (o_off - k_off) inside d_wlin!
        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);
        sm120::csa2_prefill_tc_qreg_quant<<<dim3(o_len, HEADS_LOCAL / 32u), 256, sm120::CSA2_QREG_SMEM, st>>>(
            ctx.d_q, ctx.d_wlin + (size_t)(o_off - k_off) * HEAD_DIM,
            ctx.slots[slot_id].pools[3], ctx.d_sel + (size_t)o_off * 512, ctx.d_pos + o_off,
            lw.sink, rope_tbl, ctx.d_oq_q, ctx.d_oq_s,
            o_len, HEADS_LOCAL, WIN_SLOTS, (int32_t)o_pos0, true, attn_scale);

        // 5. Output projections + Exact P2P RS+AG AllReduce
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        sm120::launch_fp8_linear(st, ctx.d_oq_q, ctx.d_oq_s, lw.wo_a.w, lw.wo_a.s, ctx.d_oa, nullptr, o_len, O_LORA, 4096, O_GROUPS_L, true);
        uint32_t blks2 = (o_len * O_GROUPS_L * O_LORA) >> 5;
        sm120::act_quant_ungroup_wob<<<(blks2 + 63) / 64, 256, 0, st>>>(ctx.d_oa, ctx.d_q_fp8, ctx.d_s_fp8, o_len, O_GROUPS_L, O_LORA);
        sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wo_b.w, lw.wo_b.s, nullptr, ctx.d_aout_f32 + (size_t)o_off * H_DIM, o_len, H_DIM, O_GROUPS_L * O_LORA, 1, true);
        prefill_p2p_ar_rows(r, ctx.d_aout_f32 + (size_t)o_off * H_DIM, ctx.d_aout + (size_t)o_off * H_DIM, peer.d_aout + (size_t)o_off * H_DIM, o_len);

        // 6. Attn HC_Post + FFN HC_Mix + FFN PreNorm+Quant + Router
        sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, o_len), 256, 0, st>>>(
            ctx.d_aout + (size_t)o_off * H_DIM, x_o,
            ctx.d_mix_a_post + (size_t)o_off * 4, ctx.d_mix_a_comb + (size_t)o_off * 16, x1_o, o_len, H_DIM);
        if (o_len >= 16) sm120::hc_mix_prefill_tc<<<(o_len + 15) / 16, 256, 0, st>>>(x1_o, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, p_out, ctx.d_mix_f_post + (size_t)o_off * 4, ctx.d_mix_f_comb + (size_t)o_off * 16, o_len, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        else             sm120::hc_mix_kernel<<<o_len, 256, 0, st>>>(x1_o, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, p_out, ctx.d_mix_f_post + (size_t)o_off * 4, ctx.d_mix_f_comb + (size_t)o_off * 16, 4 * H_DIM, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
        sm120::hc_pre_rmsnorm_quant<<<o_len, 256, 0, st>>>(
            x1_o, ctx.d_mix_a_pre + (size_t)o_off * 4, lw.ffn_norm,
            ctx.d_hn + (size_t)o_off * H_DIM,
            ctx.d_q_fp8 + (size_t)o_off * H_DIM,
            ctx.d_s_fp8 + (size_t)o_off * (H_DIM >> 5), o_len, RMS_EPS, H_DIM);
        sm120::launch_bf16_linear(st, ctx.d_hn + (size_t)o_off * H_DIM, lw.gate_w, nullptr,
                                       ctx.d_gate_logits + (size_t)o_off * N_EXPERTS, o_len, N_EXPERTS, H_DIM, true);
        if (active_vis_flags) {
            dsv41_vis::dsv41_router_select_kernel<<<o_len, 32, 0, st>>>(
                ctx.d_gate_logits + (size_t)o_off * N_EXPERTS, lw.gate_b,
                ctx.d_picks + (size_t)o_off * TOPK, ctx.d_wts + (size_t)o_off * TOPK, o_len, ROUTED_SCALE,
                lw.gate_bvl, ctx.d_is_image + o_off);
        } else {
            sm120::router_select_kernel<<<o_len, 32, 0, st>>>(
                ctx.d_gate_logits + (size_t)o_off * N_EXPERTS, lw.gate_b,
                ctx.d_picks + (size_t)o_off * TOPK, ctx.d_wts + (size_t)o_off * TOPK, o_len, ROUTED_SCALE);
        }
    }

    void run_prefill_shared_only(int r, uint32_t l, uint32_t o_off, uint32_t o_len) {
        auto& ctx = rc[r];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        sm120::fp8_shared_gu_swiglu_quant<2><<<dim3(EXP_W_LOCAL / 64, (o_len + 127) / 128), 256, sm120::SharedGuCfg<2>::SMEM, st>>>(
            ctx.d_q_fp8 + (size_t)o_off * H_DIM, ctx.d_s_fp8 + (size_t)o_off * (H_DIM >> 5),
            lw.shared_w1.w, lw.shared_w1.s, lw.shared_w3.w, lw.shared_w3.s,
            ctx.d_qr_q, ctx.d_qr_s, o_len, EXP_W_LOCAL, H_DIM);
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr,
                                      ctx.d_sout_f32 + (size_t)o_off * H_DIM, o_len, H_DIM, EXP_W_LOCAL, 1, true);
        prefill_p2p_ar_rows(r, ctx.d_sout_f32 + (size_t)o_off * H_DIM, ctx.d_mout + (size_t)o_off * H_DIM, peer.d_mout + (size_t)o_off * H_DIM, o_len);
    }

    void run_prefill_local_moe_and_post(int r, uint32_t l, uint32_t o_off, uint32_t o_len) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        sm120::fp8_shared_gu_swiglu_quant<2><<<dim3(EXP_W_LOCAL / 64, (o_len + 127) / 128), 256, sm120::SharedGuCfg<2>::SMEM, st>>>(
            ctx.d_q_fp8 + (size_t)o_off * H_DIM, ctx.d_s_fp8 + (size_t)o_off * (H_DIM >> 5),
            lw.shared_w1.w, lw.shared_w1.s, lw.shared_w3.w, lw.shared_w3.s,
            ctx.d_qr_q, ctx.d_qr_s, o_len, EXP_W_LOCAL, H_DIM);
        sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr,
                                      ctx.d_sout_f32 + (size_t)o_off * H_DIM, o_len, H_DIM, EXP_W_LOCAL, 1, true);
        sm120::moe_plan_dual_kernel<<<1, 512, 0, st>>>(
            ctx.d_picks + (size_t)o_off * TOPK, ctx.d_wts + (size_t)o_off * TOPK, (int)(o_len * TOPK),
            ctx.d_off, ctx.d_erow, ctx.d_ewt, ctx.d_tiles, ctx.d_ntiles, ctx.d_tiles128, ctx.d_ntiles128,
            ctx.d_active_e, ctx.d_nactive, ctx.d_ek, (int)N_EXPERTS, (int)TOPK);
        uint32_t max_tiles = (o_len * TOPK) / 64 + N_EXPERTS;
        uint32_t max_tiles128 = (o_len * TOPK) / 128 + N_EXPERTS;
        sm120::dispatch_moe_gu_prefill(
            st, (int)o_len, EXP_W_LOCAL, (int)max_tiles,
            ctx.d_q_fp8 + (size_t)o_off * H_DIM, ctx.d_s_fp8 + (size_t)o_off * (H_DIM >> 5),
            ctx.d_off, ctx.d_erow, ctx.d_tiles, ctx.d_ntiles, lw.experts_pack, ctx.d_q2, ctx.d_s2,
            exp_layout, (uint32_t)spec.act_mode, spec.act_limit);
        sm120::dispatch_moe_down_prefill(
            st, (int)o_len, H_DIM, (int)max_tiles128,
            ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_erow, ctx.d_ek, ctx.d_ewt, ctx.d_tiles128, ctx.d_ntiles128, lw.experts_pack, ctx.d_eout_dec,
            exp_layout, (int)TOPK);
        sm120::moe_combine_local_vec4_kernel<<<((size_t)o_len * (H_DIM / 4) + 255) / 256, 256, 0, st>>>(
            ctx.d_eout_dec, ctx.d_sout_f32 + (size_t)o_off * H_DIM, ctx.d_yr_f32 + (size_t)o_off * H_DIM, o_len, H_DIM);
        prefill_p2p_ar_rows(r, ctx.d_yr_f32 + (size_t)o_off * H_DIM, ctx.d_mout + (size_t)o_off * H_DIM, peer.d_mout + (size_t)o_off * H_DIM, o_len);
        sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, o_len), 256, 0, st>>>(
            ctx.d_mout + (size_t)o_off * H_DIM, ctx.d_x1 + (size_t)o_off * 4 * H_DIM,
            ctx.d_mix_f_post + (size_t)o_off * 4, ctx.d_mix_f_comb + (size_t)o_off * 16,
            ctx.d_streams[1 - cur] + (size_t)o_off * 4 * H_DIM, o_len, H_DIM);
    }

    // ========================================================================
    // Decode / Verify Window: L0..K-1 local + LK..39 AFD (1-MB or 2-MB Ping-Pong!) + lm_head
    // ========================================================================
    // A verify window may contain up to MAX_DEC_ROWS across slots. Switching
    // to prefill GEMM above 32 changes reductions for the same input when
    // unrelated requests join. Tile the decode kernels across the full window.
    void decode_hc_mix_pre_norm_quant(
            cudaStream_t st, RankContext& ctx, const uint16_t* x_in, const float* p_in,
            const float* fn, const float* sc, const float* base, const float* norm_w,
            uint16_t* hn_out, uint8_t* q_out, uint8_t* s_out,
            float* pre_out, float* post_out, float* comb_out, uint32_t R) {
        sm120::hc_mix_decode_part<<<dim3(160, (R + 31) / 32), 128, 0, st>>>(x_in, fn, ctx.d_hc_part, R);
        sm120::hc_mix_finish_plus_pre_norm_quant<<<dim3(R, 2), 512, 0, st>>>(
            x_in, p_in, norm_w, hn_out, q_out, s_out, ctx.d_hc_part, sc, base,
            pre_out, post_out, comb_out, R, HC_ITERS, RMS_EPS, HC_EPS, HC_ALPHA);
    }

    void decode_p2p_ar_hc_post(
            int r, uint32_t flag_slot, uint32_t gen,
            float* my_in, float* peer_rx, float* my_rx,
            const uint16_t* res, const float* post, const float* comb, uint16_t* y_out, uint32_t R) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto st = ctx.stream;
        if (TP_WORLD <= 1u) {
            sm120::f32_to_bf16_kernel<<<((size_t)R * H_DIM + 255) / 256, 256, 0, st>>>(my_in, ctx.d_aout, (size_t)R * H_DIM);
            sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, R), 256, 0, st>>>(ctx.d_aout, res, post, comb, y_out, R, H_DIM);
            return;
        }
        if (p2p_enabled) {
            k_afd::p2p_push_afd_kernel<<<sm120::P2P_PUSH_BLKS, 256, 0, st>>>(
                my_in, peer_rx, ctx.d_p2p_arrive + flag_slot, peer.d_p2p_flags + flag_slot, gen, R);
            k_afd::p2p_wait_afd_hc_post_kernel<<<dim3(10, R), 128, 0, st>>>(
                my_in, my_rx, res, post, comb, y_out, ctx.d_p2p_flags + flag_slot, gen, r, R);
        } else {
#ifndef HYBRIDAFD_NO_NCCL
            NCCL_CHECK(ncclAllReduce(my_in, my_in, (size_t)R * H_DIM, ncclFloat32, ncclSum, ctx.comm, st));
            sm120::f32_to_bf16_kernel<<<((size_t)R * H_DIM + 255) / 256, 256, 0, st>>>(my_in, ctx.d_aout, (size_t)R * H_DIM);
            sm120::hc_post_vec4_kernel<<<dim3((H_DIM / 4 + 255) / 256, R), 256, 0, st>>>(ctx.d_aout, res, post, comb, y_out, R, H_DIM);
#else
            fprintf(stderr, "[afd_engine] non-P2P TP=2 fallback requires NCCL (install libnccl-dev and rebuild)\n");
            exit(1);
#endif
        }
    }

    // Run one local full decode layer L in [0..K-1] on rank r
    void run_decode_local_layer(int r, uint32_t l, uint32_t R, uint32_t nsegs, bool has_engram, uint32_t gen_a, uint32_t gen_m, uint32_t in_off = 0) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto st = ctx.stream;
        auto* dm = ctx.d_dec_meta;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        uint16_t* x_in  = ctx.d_streams[cur];
        float*    p_in  = ctx.d_pres[cur];
        uint16_t* x_out = ctx.d_streams[1 - cur];
        float*    p_out = ctx.d_pres[1 - cur];
        const float* rope_tbl = (compress_ratio(l) > 0) ? ctx.rope_comp : ctx.rope_win;

        // 0. Engram (L1, L14)
        const int ei = engram_idx(l);
        if (has_engram && ei >= 0) {
            const uint16_t* eng_src = (ei == 0) ? ctx.d_engram_in_l1 : ctx.d_engram_in_l14;
            uint32_t nblks = (R * ENGRAM_ROW_W) >> 5;
            sm120::act_quant_fp8<<<(nblks + 63) / 64, 256, 0, st>>>(eng_src, ctx.d_q_fp8, ctx.d_s_fp8, R, ENGRAM_ROW_W);
            sm120::dispatch_fp8_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.engram_wkv.w, lw.engram_wkv.s, ctx.d_engram_kv, nullptr, R, ENGRAM_KV_DIM, ENGRAM_ROW_W, 1);
            sm120::engram_gate_kernel<<<R * 4, 256, 0, st>>>(x_in, ctx.d_engram_kv, lw.engram_q, lw.engram_k, ctx.d_engram_gate, R, H_DIM, RMS_EPS, 1.0f / sqrtf((float)H_DIM));
            sm120::engram_add_vec4_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(x_in, ctx.d_engram_kv, ctx.d_engram_gate, R, H_DIM);
        }

        // 1. Attention HC mix + pre + norm + FP8 quant
        const bool need_hn = is_kv_source(l) || is_ix_source(l);
        decode_hc_mix_pre_norm_quant(st, ctx, x_in, p_in, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, lw.attn_norm,
                                     need_hn ? ctx.d_hn : nullptr, ctx.d_q_fp8, ctx.d_s_fp8,
                                     ctx.d_mix_a_pre, ctx.d_mix_a_post, ctx.d_mix_a_comb, R);

        // 2. wq_a + wkv
        sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wq_a.w, lw.wq_a.s, ctx.d_qa, Q_LORA, lw.wkv.w, lw.wkv.s, ctx.d_kv, HEAD_DIM, R, H_DIM);
        sm120::qkv_norm_rope_quant_scatter<<<dim3(R, 2), 512, 0, st>>>(
            ctx.d_qa, lw.q_norm, ctx.d_qr_q, ctx.d_qr_s, ctx.d_kv, lw.kv_norm, dm->pos, rope_tbl,
            ctx.d_win_ptrs[l], dm->row_slot, R, WIN_SLOTS, RMS_EPS);

        // 3. wq_b + RoPE
        sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.wq_b.w, lw.wq_b.s, ctx.d_q, nullptr, R, HEADS_LOCAL * HEAD_DIM, Q_LORA, 1);
        sm120::rope_last64_kernel<<<dim3(HEADS_LOCAL, R), 32, 0, st>>>(ctx.d_q, dm->pos, rope_tbl, R, HEADS_LOCAL, HEAD_DIM);

        // 4. KV Source Compressor (L2, L8, L14 ratio=2; L20 ratio=1 when K>=21)
        int kidx = kv_source_idx(l);
        if (kidx >= 0) {
            if (compress_ratio(l) == 2) {
                sm120::launch_bf16_decode(st, ctx.d_hn, lw.comp_wkv,   nullptr, ctx.d_cf, R, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                sm120::launch_bf16_decode(st, ctx.d_hn, lw.comp_wgate, nullptr, ctx.d_cg, R, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                k_afd::pool2_segs_off_kernel<<<dim3((HEAD_DIM + 255) / 256, nsegs), 256, 0, st>>>(
                    ctx.d_cf, ctx.d_cg, ctx.d_carry_ptrs[kidx], ctx.d_input_ptrs[kidx],
                    dm->seg_base, dm->seg_rows, dm->seg_slot, dm->pos, ctx.d_lat, nsegs, HEAD_DIM, MAX_DEC_ROWS, in_off);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_lat, lw.comp_norm, ctx.d_latn, R, HEAD_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, R), 64, 0, st>>>(ctx.d_latn, ctx.d_latr, dm->cpos, rope_tbl, R, 1, HEAD_DIM);
                sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, R), 32, 0, st>>>(ctx.d_latr, ctx.d_pool_ptrs[kidx], dm->row_slot, dm->dest, R, HEAD_DIM);
                sm120::launch_bf16_decode(st, ctx.d_latn, lw.ix_wk, ctx.d_ik, nullptr, R, IX_DIM, HEAD_DIM);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_ik, lw.ix_k_norm, ctx.d_ikn, R, IX_DIM, RMS_EPS);
                sm120::rope_last64_kernel<<<dim3(1, R), 32, 0, st>>>(ctx.d_ikn, dm->cpos, rope_tbl, R, 1, IX_DIM);
                sm120::fp4pack_kernel<<<dim3(1, R), 32, 0, st>>>(ctx.d_ikn, nullptr, nullptr, ctx.d_key_ptrs[kidx], dm->row_slot, dm->dest, R, IX_DIM);
            } else {
                // L20 ratio=1
                sm120::launch_bf16_decode(st, ctx.d_hn, lw.comp_wkv, ctx.d_lat, nullptr, R, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_lat, lw.comp_norm, ctx.d_latn, R, HEAD_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, R), 64, 0, st>>>(ctx.d_latn, ctx.d_latr, dm->pos, rope_tbl, R, 1, HEAD_DIM);
                sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, R), 32, 0, st>>>(ctx.d_latr, ctx.d_pool_ptrs[3], dm->row_slot, dm->pos, R, HEAD_DIM);
                sm120::launch_bf16_decode(st, ctx.d_latn, lw.ix_wk, ctx.d_ik, nullptr, R, IX_DIM, HEAD_DIM);
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_ik, lw.ix_k_norm, ctx.d_ikn, R, IX_DIM, RMS_EPS);
                sm120::rope_last64_kernel<<<dim3(1, R), 32, 0, st>>>(ctx.d_ikn, dm->pos, rope_tbl, R, 1, IX_DIM);
                sm120::fp4pack_kernel<<<dim3(1, R), 32, 0, st>>>(ctx.d_ikn, nullptr, nullptr, ctx.d_key_ptrs[3], dm->row_slot, dm->pos, R, IX_DIM);
            }
        }

        // 5. Indexer (L2, L8, L14; and L20 when K>=21 -> populates d_cmask_pf[0..R)!)
        if (is_ix_source(l)) {
            const int src_k = kv_source_idx((uint32_t)kv_source_layer(l));
            const int32_t* vis_p = (compress_ratio(l) == 2) ? dm->vis_r2 : dm->vis_r1;
            const uint32_t* mv_p = (compress_ratio(l) == 2) ? &dm->max_vis_r2 : &dm->max_vis_r1;
            sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.ix_wq_b.w, lw.ix_wq_b.s, ctx.d_ixq, nullptr, R, IX_HEADS * IX_DIM, Q_LORA, 1);
            sm120::rope_last64_kernel<<<dim3(IX_HEADS, R), 32, 0, st>>>(ctx.d_ixq, dm->pos, rope_tbl, R, IX_HEADS, IX_DIM);
            sm120::fp4pack_kernel<<<dim3(((IX_HEADS * IX_DIM / 32) + 31) / 32, R), 32, 0, st>>>(ctx.d_ixq, ctx.d_ixqc, ctx.d_ixqs, nullptr, nullptr, nullptr, R, IX_HEADS * IX_DIM);
            sm120::launch_bf16_decode(st, ctx.d_hn, lw.ix_wp, ctx.d_ixw, nullptr, R, IX_HEADS, H_DIM, ctx.d_bf16_sk);
            const bool masked = uses_candidates(l);
            k_afd::ix_scores_decode_masked_tc<<<dim3(188, R), 128, 0, st>>>(
                ctx.d_ixqc, ctx.d_ixqs, ctx.d_ixw, ctx.d_key_ptrs[src_k], dm->row_slot, vis_p,
                masked ? ctx.d_cmask_pf : nullptr, masked ? ctx.max_blocks : 0u, ctx.d_scores, R, mv_p);
            if (l == 20) {
                // Save candidate blocks into mb[0].d_cmask (copied to mb[1] at handoff if ping-pong splits)
                k_afd::cand_blocks_dev_kernel<<<R, 1024, 0, st>>>(
                    reinterpret_cast<const uint32_t*>(ctx.d_scores), vis_p, ctx.d_cand_kd,
                    ctx.d_cmask_pf, mv_p, ctx.max_blocks, CAND_TOPK_BLOCKS);
            }
            sm120::topk512_dev_kernel<<<R, 1024, 0, st>>>(reinterpret_cast<const uint32_t*>(ctx.d_scores), vis_p, ctx.d_sel, mv_p);
        }

        // 6. Split-KV CSA2 + Output + P2P AR + HC_Post
        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);
        int src_l = kv_source_layer(l);
        int src_kidx = (src_l >= 0) ? kv_source_idx((uint32_t)src_l) : -1;
        const bool is_comp = (src_kidx >= 0);
        sm120::csa2_decode_split_p1<<<dim3(R, HEADS_LOCAL, is_comp ? sm120::CSA2_SPLITS : 1), 128, 0, st>>>(
            ctx.d_q, ctx.d_win_ptrs[l], is_comp ? ctx.d_pool_ptrs[src_kidx] : nullptr,
            ctx.d_sel, dm->row_slot, dm->pos, ctx.d_csa_pacc, ctx.d_csa_pm, ctx.d_csa_pl, ctx.d_csa_pcnt,
            R, HEADS_LOCAL, WIN_SLOTS, is_comp, attn_scale);
        sm120::csa2_decode_split_p2_quant<<<dim3(R, HEADS_LOCAL), 32, 0, st>>>(
            ctx.d_csa_pacc, ctx.d_csa_pm, ctx.d_csa_pl, ctx.d_csa_pcnt, dm->pos, lw.sink, rope_tbl, ctx.d_oq_q, ctx.d_oq_s, R, HEADS_LOCAL, is_comp);

        sm120::dispatch_fp8_decode(st, ctx.d_oq_q, ctx.d_oq_s, lw.wo_a.w, lw.wo_a.s, ctx.d_oa, nullptr, R, O_LORA, 4096, O_GROUPS_L);
        uint32_t blks2 = (R * O_GROUPS_L * O_LORA) >> 5;
        sm120::act_quant_ungroup_wob<<<(blks2 + 63) / 64, 256, 0, st>>>(ctx.d_oa, ctx.d_q_fp8, ctx.d_s_fp8, R, O_GROUPS_L, O_LORA);
        sm120::dispatch_fp8_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wo_b.w, lw.wo_b.s, nullptr, ctx.d_p2p_my[0], R, H_DIM, O_GROUPS_L * O_LORA, 1);
        decode_p2p_ar_hc_post(r, 2 * l, gen_a, ctx.d_p2p_my[0], peer.d_p2p_rx[0], ctx.d_p2p_rx[0],
                              x_in, ctx.d_mix_a_post, ctx.d_mix_a_comb, ctx.d_x1, R);

        // 7. FFN HC Mix + Pre/Norm/Quant + Router + Local MXFP4 MoE + Shared + P2P AR + HC_Post
        decode_hc_mix_pre_norm_quant(st, ctx, ctx.d_x1, ctx.d_mix_a_pre, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, lw.ffn_norm,
                                     ctx.d_hn, ctx.d_q_fp8, ctx.d_s_fp8, p_out, ctx.d_mix_f_post, ctx.d_mix_f_comb, R);

        {
            const int sk = sm120::dispatch_bf16_decode_sk_partial(st, ctx.d_hn, lw.gate_w, ctx.d_bf16_sk, R, N_EXPERTS, H_DIM);
            if (sk == 2)      sm120::router_reduce_select<2><<<R, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, ctx.d_picks, ctx.d_wts, R, ROUTED_SCALE);
            else if (sk == 4) sm120::router_reduce_select<4><<<R, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, ctx.d_picks, ctx.d_wts, R, ROUTED_SCALE);
            else              sm120::router_reduce_select<8><<<R, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, ctx.d_picks, ctx.d_wts, R, ROUTED_SCALE);
        }
        sm120::moe_plan_kernel<<<1, 384, 0, st>>>(
            ctx.d_picks, ctx.d_wts, (int)(R * TOPK), ctx.d_off, ctx.d_erow, ctx.d_ewt,
            ctx.d_tiles, ctx.d_ntiles, ctx.d_active_e, ctx.d_nactive, ctx.d_ek, 64);

        uint32_t max_act = std::min<uint32_t>(R * TOPK, N_EXPERTS);
        sm120::moe_gu_decode_u4_128b<2><<<dim3(EXP_W_LOCAL / 32, max_act), 128, 0, st>>>(
            ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_off, ctx.d_erow, ctx.d_active_e, ctx.d_nactive, lw.experts_pack, ctx.d_q2, ctx.d_s2,
            exp_layout, (uint32_t)spec.act_mode, spec.act_limit);
        sm120::moe_down_decode_u4_128b<<<dim3(H_DIM / 64, max_act), 128, 0, st>>>(
            ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_erow, ctx.d_ek, ctx.d_ewt, ctx.d_active_e, ctx.d_nactive, lw.experts_pack, ctx.d_eout_dec,
            exp_layout, (int)TOPK);

        sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.shared_w1.w, lw.shared_w1.s, ctx.d_sg, EXP_W_LOCAL, lw.shared_w3.w, lw.shared_w3.s, ctx.d_su, EXP_W_LOCAL, R, H_DIM);
        {
            uint32_t sblks = (R * EXP_W_LOCAL) >> 5;
            sm120::swiglu_quant_fp8_kernel<<<(sblks + 7) / 8, 256, 0, st>>>(ctx.d_sg, ctx.d_su, ctx.d_qr_q, ctx.d_qr_s, R, EXP_W_LOCAL, 10.0f);
            sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr, ctx.d_sout_f32, R, H_DIM, EXP_W_LOCAL, 1);
        }

        sm120::moe_combine_local_vec4_kernel<<<((size_t)R * (H_DIM / 4) + 255) / 256, 256, 0, st>>>(
            ctx.d_eout_dec, ctx.d_sout_f32, ctx.d_p2p_my[1], R, H_DIM);
        decode_p2p_ar_hc_post(r, 2 * l + 1, gen_m, ctx.d_p2p_my[1], peer.d_p2p_rx[1], ctx.d_p2p_rx[1],
                              ctx.d_x1, ctx.d_mix_f_post, ctx.d_mix_f_comb, x_out, R);
    }

    // Remote AFD layer (LK..39, supporting arbitrary K in [0..22]) Step A:
    // Engram (if L1/L14) + Attention + KVComp + Indexer + FFN Pre + Router + Rank0 D2H (ids, wts, hn)
    void run_upper_mb_attn_router(
            int r, uint32_t l, uint32_t m, uint32_t Rm, uint32_t gen_a,
            bool has_engram = false, uint32_t mb_row_off = 0u, uint32_t mb_nsegs = 1u, uint32_t mb_in_off = 0u) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto& u = ctx.mb[m];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];
        const int cur = l & 1;
        uint16_t* x_in = u.d_streams[cur];
        float*    p_in = u.d_pres[cur];
        float*    p_out = u.d_pres[1 - cur];
        const float* rope_tbl = (compress_ratio(l) > 0) ? ctx.rope_comp : ctx.rope_win;
        const int ei = engram_idx(l);
        const int kidx = kv_source_idx(l);

        auto body = [&]() {
        // 0. Engram (L1, L14 when K < 15)
        if (has_engram && ei >= 0) {
            const uint16_t* eng_src = ((ei == 0) ? ctx.d_engram_in_l1 : ctx.d_engram_in_l14) + (size_t)mb_row_off * ENGRAM_ROW_W;
            uint32_t nblks = (Rm * ENGRAM_ROW_W) >> 5;
            sm120::act_quant_fp8<<<(nblks + 63) / 64, 256, 0, st>>>(eng_src, ctx.d_q_fp8, ctx.d_s_fp8, Rm, ENGRAM_ROW_W);
            sm120::dispatch_fp8_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.engram_wkv.w, lw.engram_wkv.s, ctx.d_engram_kv, nullptr, Rm, ENGRAM_KV_DIM, ENGRAM_ROW_W, 1);
            sm120::engram_gate_kernel<<<Rm * 4, 256, 0, st>>>(x_in, ctx.d_engram_kv, lw.engram_q, lw.engram_k, ctx.d_engram_gate, Rm, H_DIM, RMS_EPS, 1.0f / sqrtf((float)H_DIM));
            sm120::engram_add_vec4_kernel<<<dim3((H_DIM + 255) / 256, Rm), 256, 0, st>>>(x_in, ctx.d_engram_kv, ctx.d_engram_gate, Rm, H_DIM);
        }

        // Capture DSpark taps BEFORE layer 37, 38, 39
        int tap_i = dspark_tap_idx(l);
        if (tap_i >= 0 && r == 0) {
            k_afd::hc_mean_tap_kernel<<<dim3((H_DIM + 255) / 256, Rm), 256, 0, st>>>(
                x_in, u.d_taps, Rm, H_DIM, (uint32_t)tap_i, 3u);
        }

        // 1. Attention HC mix + pre/norm/quant
        const bool need_hn = is_kv_source(l) || is_ix_source(l);
        decode_hc_mix_pre_norm_quant(st, ctx, x_in, p_in, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, lw.attn_norm,
                                     need_hn ? u.d_hn : nullptr, ctx.d_q_fp8, ctx.d_s_fp8,
                                     u.d_mix_a_pre, u.d_mix_a_post, u.d_mix_a_comb, Rm);

        // 2. wq_a + wkv + qnorm/kvnorm/rope/scatter
        sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wq_a.w, lw.wq_a.s, ctx.d_qa, Q_LORA, lw.wkv.w, lw.wkv.s, ctx.d_kv, HEAD_DIM, Rm, H_DIM);
        sm120::qkv_norm_rope_quant_scatter<<<dim3(Rm, 2), 512, 0, st>>>(
            ctx.d_qa, lw.q_norm, ctx.d_qr_q, ctx.d_qr_s, ctx.d_kv, lw.kv_norm, u.d_pos, rope_tbl,
            ctx.d_win_ptrs[l], u.d_row_slot, Rm, WIN_SLOTS, RMS_EPS);

        // 3. wq_b + RoPE
        sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.wq_b.w, lw.wq_b.s, ctx.d_q, nullptr, Rm, HEADS_LOCAL * HEAD_DIM, Q_LORA, 1);
        sm120::rope_last64_kernel<<<dim3(HEADS_LOCAL, Rm), 32, 0, st>>>(ctx.d_q, u.d_pos, rope_tbl, Rm, HEADS_LOCAL, HEAD_DIM);

        // 4. KV Source Compressor (L2, L8, L14 ratio=2 when K < 20; L20 ratio=1)
        if (kidx >= 0) {
            if (compress_ratio(l) == 2u) {
                sm120::launch_bf16_decode(st, u.d_hn, lw.comp_wkv,   nullptr, ctx.d_cf, Rm, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                sm120::launch_bf16_decode(st, u.d_hn, lw.comp_wgate, nullptr, ctx.d_cg, Rm, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                k_afd::pool2_segs_off_kernel<<<dim3((HEAD_DIM + 255) / 256, mb_nsegs), 256, 0, st>>>(
                    ctx.d_cf, ctx.d_cg, ctx.d_carry_ptrs[kidx], ctx.d_input_ptrs[kidx],
                    u.d_seg_base, u.d_seg_rows, u.d_seg_slot, u.d_pos, ctx.d_lat, mb_nsegs, HEAD_DIM, MAX_DEC_ROWS, mb_in_off);
                sm120::rmsnorm_kernel<<<Rm, 256, 0, st>>>(ctx.d_lat, lw.comp_norm, ctx.d_latn, Rm, HEAD_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, Rm), 64, 0, st>>>(ctx.d_latn, ctx.d_latr, u.d_cpos, rope_tbl, Rm, 1, HEAD_DIM);
                sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, Rm), 32, 0, st>>>(ctx.d_latr, ctx.d_pool_ptrs[kidx], u.d_row_slot, u.d_dest, Rm, HEAD_DIM);
                sm120::launch_bf16_decode(st, ctx.d_latn, lw.ix_wk, ctx.d_ik, nullptr, Rm, IX_DIM, HEAD_DIM);
                sm120::rmsnorm_kernel<<<Rm, 256, 0, st>>>(ctx.d_ik, lw.ix_k_norm, ctx.d_ikn, Rm, IX_DIM, RMS_EPS);
                sm120::rope_last64_kernel<<<dim3(1, Rm), 32, 0, st>>>(ctx.d_ikn, u.d_cpos, rope_tbl, Rm, 1, IX_DIM);
                sm120::fp4pack_kernel<<<dim3(1, Rm), 32, 0, st>>>(ctx.d_ikn, nullptr, nullptr, ctx.d_key_ptrs[kidx], u.d_row_slot, u.d_dest, Rm, IX_DIM);
            } else {
                sm120::launch_bf16_decode(st, u.d_hn, lw.comp_wkv, ctx.d_lat, nullptr, Rm, HEAD_DIM, H_DIM, ctx.d_bf16_sk);
                sm120::rmsnorm_kernel<<<Rm, 256, 0, st>>>(ctx.d_lat, lw.comp_norm, ctx.d_latn, Rm, HEAD_DIM, RMS_EPS);
                sm120::rope_kernel<<<dim3((HEAD_DIM / 2 + 63) / 64, 1, Rm), 64, 0, st>>>(ctx.d_latn, ctx.d_latr, u.d_pos, rope_tbl, Rm, 1, HEAD_DIM);
                sm120::fp4rt_segs_kernel<<<dim3((HEAD_DIM / 16 + 31) / 32, Rm), 32, 0, st>>>(ctx.d_latr, ctx.d_pool_ptrs[3], u.d_row_slot, u.d_pos, Rm, HEAD_DIM);
                sm120::launch_bf16_decode(st, ctx.d_latn, lw.ix_wk, ctx.d_ik, nullptr, Rm, IX_DIM, HEAD_DIM);
                sm120::rmsnorm_kernel<<<Rm, 256, 0, st>>>(ctx.d_ik, lw.ix_k_norm, ctx.d_ikn, Rm, IX_DIM, RMS_EPS);
                sm120::rope_last64_kernel<<<dim3(1, Rm), 32, 0, st>>>(ctx.d_ikn, u.d_pos, rope_tbl, Rm, 1, IX_DIM);
                sm120::fp4pack_kernel<<<dim3(1, Rm), 32, 0, st>>>(ctx.d_ikn, nullptr, nullptr, ctx.d_key_ptrs[3], u.d_row_slot, u.d_pos, Rm, IX_DIM);
            }
        }

        // 5. Indexer (L2, L8, L14 ratio=2; L20 builds u.d_cmask; L24,28,32,36 read u.d_cmask!)
        if (is_ix_source(l)) {
            const int src_k = kv_source_idx((uint32_t)kv_source_layer(l));
            const bool is_r2 = (compress_ratio(l) == 2u);
            const int32_t* vis_p = is_r2 ? u.d_vis_r2 : u.d_vis;
            const uint32_t* mv_p = is_r2 ? u.d_max_vis_r2 : u.d_max_vis;
            sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.ix_wq_b.w, lw.ix_wq_b.s, ctx.d_ixq, nullptr, Rm, IX_HEADS * IX_DIM, Q_LORA, 1);
            sm120::rope_last64_kernel<<<dim3(IX_HEADS, Rm), 32, 0, st>>>(ctx.d_ixq, u.d_pos, rope_tbl, Rm, IX_HEADS, IX_DIM);
            sm120::fp4pack_kernel<<<dim3(((IX_HEADS * IX_DIM / 32) + 31) / 32, Rm), 32, 0, st>>>(ctx.d_ixq, ctx.d_ixqc, ctx.d_ixqs, nullptr, nullptr, nullptr, Rm, IX_HEADS * IX_DIM);
            sm120::launch_bf16_decode(st, u.d_hn, lw.ix_wp, ctx.d_ixw, nullptr, Rm, IX_HEADS, H_DIM, ctx.d_bf16_sk);

            const bool masked = uses_candidates(l);
            k_afd::ix_scores_decode_masked_tc<<<dim3(188, Rm), 128, 0, st>>>(
                ctx.d_ixqc, ctx.d_ixqs, ctx.d_ixw, ctx.d_key_ptrs[src_k], u.d_row_slot, vis_p,
                masked ? u.d_cmask : nullptr, masked ? ctx.max_blocks : 0u,
                ctx.d_scores, Rm, mv_p);
            if (l == 20) {
                k_afd::cand_blocks_dev_kernel<<<Rm, 1024, 0, st>>>(
                    reinterpret_cast<const uint32_t*>(ctx.d_scores), vis_p, ctx.d_cand_kd,
                    u.d_cmask, mv_p, ctx.max_blocks, CAND_TOPK_BLOCKS);
            }
            sm120::topk512_dev_kernel<<<Rm, 1024, 0, st>>>(reinterpret_cast<const uint32_t*>(ctx.d_scores), vis_p, u.d_sel, mv_p);
        }

        // 6. CSA2 Decode + Output + P2P AR + HC_Post -> u.d_x1
        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);
        const int src_l = kv_source_layer(l);
        const int src_kidx = (src_l >= 0) ? kv_source_idx((uint32_t)src_l) : -1;
        const bool is_comp = (src_kidx >= 0);
        sm120::csa2_decode_split_p1<<<dim3(Rm, HEADS_LOCAL, is_comp ? sm120::CSA2_SPLITS : 1), 128, 0, st>>>(
            ctx.d_q, ctx.d_win_ptrs[l], is_comp ? ctx.d_pool_ptrs[src_kidx] : nullptr, u.d_sel, u.d_row_slot, u.d_pos,
            ctx.d_csa_pacc, ctx.d_csa_pm, ctx.d_csa_pl, ctx.d_csa_pcnt,
            Rm, HEADS_LOCAL, WIN_SLOTS, is_comp, attn_scale);
        sm120::csa2_decode_split_p2_quant<<<dim3(Rm, HEADS_LOCAL), 32, 0, st>>>(
            ctx.d_csa_pacc, ctx.d_csa_pm, ctx.d_csa_pl, ctx.d_csa_pcnt, u.d_pos, lw.sink, rope_tbl, ctx.d_oq_q, ctx.d_oq_s, Rm, HEADS_LOCAL, is_comp);

        sm120::dispatch_fp8_decode(st, ctx.d_oq_q, ctx.d_oq_s, lw.wo_a.w, lw.wo_a.s, ctx.d_oa, nullptr, Rm, O_LORA, 4096, O_GROUPS_L);
        uint32_t blks2 = (Rm * O_GROUPS_L * O_LORA) >> 5;
        sm120::act_quant_ungroup_wob<<<(blks2 + 63) / 64, 256, 0, st>>>(ctx.d_oa, ctx.d_q_fp8, ctx.d_s_fp8, Rm, O_GROUPS_L, O_LORA);
        sm120::dispatch_fp8_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wo_b.w, lw.wo_b.s, nullptr, ctx.d_p2p_my[0], Rm, H_DIM, O_GROUPS_L * O_LORA, 1);
        decode_p2p_ar_hc_post(r, 80 + 2 * m, gen_a, ctx.d_p2p_my[0], peer.d_p2p_rx[0], ctx.d_p2p_rx[0],
                              x_in, u.d_mix_a_post, u.d_mix_a_comb, u.d_x1, Rm);

        // 7. FFN HC Mix + Pre/Norm/Quant + Router (leaves d_q_fp8/d_s_fp8 ready for Shared Expert!)
        decode_hc_mix_pre_norm_quant(st, ctx, u.d_x1, u.d_mix_a_pre, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, lw.ffn_norm,
                                     u.d_hn, ctx.d_q_fp8, ctx.d_s_fp8, p_out, u.d_mix_f_post, u.d_mix_f_comb, Rm);

        {
            const int sk = sm120::dispatch_bf16_decode_sk_partial(st, u.d_hn, lw.gate_w, ctx.d_bf16_sk, Rm, N_EXPERTS, H_DIM);
            if (sk == 2)      sm120::router_reduce_select<2><<<Rm, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, u.d_picks, u.d_wts, Rm, ROUTED_SCALE);
            else if (sk == 4) sm120::router_reduce_select<4><<<Rm, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, u.d_picks, u.d_wts, Rm, ROUTED_SCALE);
            else              sm120::router_reduce_select<8><<<Rm, 384, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, u.d_picks, u.d_wts, Rm, ROUTED_SCALE);
        }

        // Rank 0 D2H of (ids, wts, hn) so host fires Mac MoE RPC immediately!
        if (r == 0) {
            void* dsts[3] = { h_mb_ids[m], h_mb_wts[m], h_mb_hn[m] };
            const void* srcs[3] = { u.d_picks, u.d_wts, u.d_hn };
            const size_t sizes[3] = { (size_t)Rm * TOPK * 4, (size_t)Rm * TOPK * 4, (size_t)Rm * H_DIM * 2 };
            CUDA_CHECK(hybridafd::memcpy_batch_or_async(dsts, srcs, sizes, 3, cudaMemcpyDeviceToHost, st));
        }
        };

        // H4 Inter-RPC Segment Graph capture/replay when all kernel args have fixed addresses (TP=1 decode).
        const bool can_seg_graph = ctx.seg_graphs.enabled() && (TP_WORLD == 1u) && !p2p_enabled &&
                                   (Rm <= 32u) && !(has_engram && ei >= 0) && !(kidx >= 0 && compress_ratio(l) == 2u);
        if (can_seg_graph) {
            hybridafd::SegmentKey skey{
                static_cast<uint16_t>(l),
                hybridafd::SegmentKind::ATTN_ROUTER,
                hybridafd::segment_batch_bucket(Rm),
                static_cast<uint8_t>(m & 1u),
                static_cast<uint32_t>(Rm),
            };
            auto psig = hybridafd::PointerSignature::from_ptrs(
                ctx.d_win_ptrs[l], u.d_streams[cur], u.d_hn, h_mb_hn[m], u.d_x1);
            ctx.seg_graphs.capture_or_replay(st, skey, psig, body);
        } else {
            body();
        }
    }

    // Upper AFD layer (LK..39) Step B: Shared Expert + P2P push (overlapped 100% behind Mac MoE RPC!)
    void run_upper_mb_shared_push(int r, uint32_t l, uint32_t m, uint32_t Rm, uint32_t gen_s) {
        auto& ctx = rc[r];
        auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
        auto& u = ctx.mb[m];
        auto st = ctx.stream;
        const auto& lw = ctx.layers[l];

        auto shared_body = [&]() {
            // Re-quant u.d_hn to FP8 cleanly (safe even if another MB ran between Attn and Shared!)
            uint32_t nblks = (Rm * H_DIM) >> 5;
            sm120::act_quant_fp8<<<(nblks + 63) / 64, 256, 0, st>>>(u.d_hn, ctx.d_q_fp8, ctx.d_s_fp8, Rm, H_DIM);
            sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.shared_w1.w, lw.shared_w1.s, ctx.d_sg, EXP_W_LOCAL, lw.shared_w3.w, lw.shared_w3.s, ctx.d_su, EXP_W_LOCAL, Rm, H_DIM);
            uint32_t sblks = (Rm * EXP_W_LOCAL) >> 5;
            sm120::swiglu_quant_fp8_kernel<<<(sblks + 7) / 8, 256, 0, st>>>(ctx.d_sg, ctx.d_su, ctx.d_qr_q, ctx.d_qr_s, Rm, EXP_W_LOCAL, 10.0f);
            sm120::dispatch_fp8_decode(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr, u.d_sout_f32, Rm, H_DIM, EXP_W_LOCAL, 1);
        };

        if (ctx.seg_graphs.enabled() && Rm <= 32u) {
            hybridafd::SegmentKey skey{
                static_cast<uint16_t>(l),
                hybridafd::SegmentKind::SHARED_EXPERT,
                hybridafd::segment_batch_bucket(Rm),
                static_cast<uint8_t>(m & 1u),
                static_cast<uint32_t>(Rm),
            };
            auto psig = hybridafd::PointerSignature::from_ptrs(
                u.d_hn, ctx.d_q_fp8, ctx.d_sg, u.d_sout_f32, lw.shared_w1.w);
            ctx.seg_graphs.capture_or_replay(st, skey, psig, shared_body);
        } else {
            shared_body();
        }

        if (TP_WORLD <= 1u) return;
        if (p2p_enabled) {
            k_afd::p2p_push_afd_kernel<<<sm120::P2P_PUSH_BLKS, 256, 0, st>>>(
                u.d_sout_f32, peer.mb[m].d_sout_peer_rx, ctx.d_p2p_arrive + 90 + m, peer.d_p2p_flags + 90 + m, gen_s, Rm);
        } else {
#ifndef HYBRIDAFD_NO_NCCL
            NCCL_CHECK(ncclAllReduce(u.d_sout_f32, u.d_sout_f32, (size_t)Rm * H_DIM, ncclFloat32, ncclSum, ctx.comm, st));
#else
            fprintf(stderr, "[afd_engine] non-P2P TP=2 fallback requires NCCL (install libnccl-dev and rebuild)\n");
            exit(1);
#endif
        }
    }

    // Upper AFD layer (LK..39) Step C: H2D Mac routed + Wait P2P Shared + Join + HC_Post!
    void run_upper_mb_combine_post(int r, uint32_t l, uint32_t m, uint32_t Rm, uint32_t gen_s) {
        auto& ctx = rc[r];
        auto& u = ctx.mb[m];
        auto st = ctx.stream;
        const int cur = l & 1;
        auto combine_single_body = [&]() {
            bcast_routed(r, u.d_routed_bf16, h_mb_routed[m], Rm, st);
            sm120::f32_to_bf16_kernel<<<((size_t)Rm * H_DIM + 255) / 256, 256, 0, st>>>(u.d_sout_f32, ctx.d_mout, (size_t)Rm * H_DIM);
            CUDA_CHECK(hybridafd::launch_with_pdl(
                st, dim3((H_DIM + 255) / 256, Rm), dim3(256), 0, ctx.seg_graphs.pdl_enabled(),
                dsv41_vis::dsv41_add_routed_hc_post_kernel,
                ctx.d_mout, u.d_routed_bf16, u.d_x1, u.d_mix_f_post, u.d_mix_f_comb, u.d_streams[1 - cur], Rm, H_DIM));
        };
        if (p2p_enabled) {
            bcast_routed(r, u.d_routed_bf16, h_mb_routed[m], Rm, st);
            k_afd::p2p_wait_afd_shared_routed_hc_post_kernel<<<dim3(10, Rm), 128, 0, st>>>(
                u.d_sout_f32, u.d_sout_peer_rx, u.d_routed_bf16,
                u.d_x1, u.d_mix_f_post, u.d_mix_f_comb, u.d_streams[1 - cur],
                ctx.d_p2p_flags + 90 + m, gen_s, r, Rm);
        } else if (ctx.seg_graphs.enabled() && TP_WORLD == 1u && Rm <= 32u) {
            hybridafd::SegmentKey skey{
                static_cast<uint16_t>(l),
                hybridafd::SegmentKind::COMBINE_POST,
                hybridafd::segment_batch_bucket(Rm),
                static_cast<uint8_t>(m & 1u),
                static_cast<uint32_t>(Rm),
            };
            auto psig = hybridafd::PointerSignature::from_ptrs(
                u.d_sout_f32, u.d_routed_bf16, u.d_x1, u.d_streams[1 - cur], h_mb_routed[m]);
            ctx.seg_graphs.capture_or_replay(st, skey, psig, combine_single_body);
        } else {
            combine_single_body();
        }
    }

    int window(const AfdSegIn* segs, uint32_t n_segs, float* out_logits) {
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_WINDOW;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(n_segs);
            for (uint32_t i = 0; i < n_segs; ++i) {
                struct SegWire {
                    uint32_t slot_id, pos_start, n_tokens, rewind_base, rewind_kept, lookback_len;
                    uint32_t lookback[3];
                };
                SegWire sw{ segs[i].slot_id, segs[i].pos_start, segs[i].n_tokens,
                            segs[i].rewind_base, segs[i].rewind_kept, segs[i].lookback_len,
                            { segs[i].lookback[0], segs[i].lookback[1], segs[i].lookback[2] } };
                tp2_ctrl.send_pod(sw);
                tp2_ctrl.send_all(segs[i].tokens, (size_t)segs[i].n_tokens * sizeof(uint32_t));
            }
        }
        return window_impl(segs, n_segs, out_logits, false);
    }

    int prefill_many(const uint32_t* slot_ids, const uint32_t* const* ids_ptrs,
                     const uint32_t* lens, uint32_t n_prompts, float* out_last_logits) {
        if (n_prompts == 0 || n_prompts > max_slots) return -1;
        uint32_t total_rows = 0;
        for (uint32_t i = 0; i < n_prompts; ++i) {
            if (slot_ids[i] >= max_slots || lens[i] == 0 || lens[i] > MAX_DEC_ROWS) return -1;
            total_rows += lens[i];
        }
        if (total_rows == 0 || total_rows > MAX_DEC_ROWS) return -1;

        // If any prompt matches a cached prefix snapshot (exact or partial-LCP), let caller use afd_prefill to resume cleanly.
        for (uint32_t i = 0; i < n_prompts; ++i) {
            for (const auto& ent : prefix_lru) {
                const uint32_t seq_len = (uint32_t)ent.tokens.size();
                const uint32_t lcp = hybridafd::common_prefix_len_u32(ent.tokens.data(), seq_len, ids_ptrs[i], lens[i]);
                hybridafd::PrefixEntryMeta meta{
                    seq_len,
                    ent.upper_win_valid_rows,
                    ent.lower_only,
                    ent.has_last_logits,
                    ent.ring_hi,
                };
                if (hybridafd::evaluate_prefix_candidate(meta, lcp, lens[i], WIN_SLOTS, 128u, CED_CONE_MAX, 64u).matched) {
                    return 1;
                }
            }
        }
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_PREFILL_MANY;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(n_prompts);
            tp2_ctrl.send_all(slot_ids, n_prompts * sizeof(uint32_t));
            tp2_ctrl.send_all(lens, n_prompts * sizeof(uint32_t));
            for (uint32_t i = 0; i < n_prompts; ++i) {
                tp2_ctrl.send_all(ids_ptrs[i], (size_t)lens[i] * sizeof(uint32_t));
            }
        }

        // Batched slot reset across all prompts in one GPU sync
        std::vector<float> init_carry(4 * HEAD_DIM, 0.0f);
        for (uint32_t i = 2 * HEAD_DIM; i < 4 * HEAD_DIM; ++i) init_carry[i] = -INFINITY;
        for (uint32_t i = 0; i < n_prompts; ++i) {
            uint32_t sl = slot_ids[i];
            slot_host[sl].tokens.clear();
            slot_host[sl].taps_prefill.clear();
            slot_host[sl].taps_prefill_rows = 0;
            slot_host[sl].taps_prefill_end_pos = 0;
            slot_host[sl].taps_win_rows = 0;
            slot_host[sl].ring_hi = 0;
            slot_host[sl].upper_win_lo = 0;
            slot_host[sl].dspark_run = {};
        }
        run_both([&](int r) {
            auto& ctx = rc[r];
            for (uint32_t i = 0; i < n_prompts; ++i) {
                auto& sl = ctx.slots[slot_ids[i]];
                for (uint32_t l = 0; l < NUM_LAYERS; ++l)
                    CUDA_CHECK(cudaMemsetAsync(sl.windows[l], 0, (size_t)2 * WIN_SLOTS * HEAD_DIM * 2, ctx.stream));
                for (uint32_t k = 0; k < 3; ++k) {
                    CUDA_CHECK(cudaMemcpyAsync(sl.carries[k], init_carry.data(), 4 * HEAD_DIM * 4, cudaMemcpyHostToDevice, ctx.stream));
                    CUDA_CHECK(cudaMemsetAsync(sl.inputs[k], 0, 2 * MAX_DEC_ROWS * HEAD_DIM * 4, ctx.stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        });

        AfdSegIn segs[AFD_API_MAX_SLOTS];
        for (uint32_t i = 0; i < n_prompts; ++i) {
            segs[i].slot_id = slot_ids[i];
            segs[i].pos_start = 0;
            segs[i].n_tokens = lens[i];
            segs[i].rewind_base = 0;
            segs[i].rewind_kept = 0xFFFFFFFFu;
            segs[i].lookback_len = 0;
            segs[i].lookback[0] = segs[i].lookback[1] = segs[i].lookback[2] = 0;
            segs[i].tokens = ids_ptrs[i];
        }
        int ret = window_impl(segs, n_prompts, out_last_logits, true);
        if (ret == 0 && multi_host && my_rank == 0) sync_r1_health_locked();
        return ret;
    }

    int window_impl(const AfdSegIn* segs, uint32_t n_segs, float* out_logits, bool last_row_only) {
        if (n_segs == 0 || n_segs > max_slots) return -1;
        uint32_t R = 0;
        for (uint32_t i = 0; i < n_segs; ++i) R += segs[i].n_tokens;
        if (R == 0 || R > MAX_DEC_ROWS) return -1;

        const uint64_t mac_gpu_0 = mac.total_mac_gpu_us.load(std::memory_order_relaxed);
        const uint64_t mac_wall_0 = mac.total_mac_wall_us.load(std::memory_order_relaxed);
        const uint64_t wire_rtt_0 = mac.total_wire_rtt_us.load(std::memory_order_relaxed);
        const uint64_t recv_blocked_0 = mac.total_recv_blocked_us.load(std::memory_order_relaxed);
        if (last_row_only) {
            st_prefill_calls.fetch_add(n_segs, std::memory_order_relaxed);
        } else {
            st_window_calls.fetch_add(1, std::memory_order_relaxed);
            st_window_rows.fetch_add(R, std::memory_order_relaxed);
            st_window_row_buckets[afd_window_row_bucket(R)].fetch_add(1, std::memory_order_relaxed);
        }
        const bool has_engram = has_engram_flag;

        // 1. Apply any piggybacked carry rewinds asynchronously
        for (uint32_t i = 0; i < n_segs; ++i) {
            if (segs[i].rewind_kept != 0xFFFFFFFFu) {
                rewind_slot_carry(segs[i].slot_id, segs[i].rewind_base, segs[i].rewind_kept, false);
            }
        }

        // 2. Gather Engram + fill DecodeMetaDev
        DecodeMetaDev& dm = *h_dec_meta_pin;
        uint32_t max_vis_r2 = 0, max_vis_r1 = 0;
        uint64_t te0 = afd_now_ns();
        uint32_t r0 = 0;
        EngramHostEngine::DecodeSegView dsegs[AFD_API_MAX_SLOTS];
        for (uint32_t si = 0; si < n_segs; ++si) {
            const auto& s = segs[si];
            uint32_t n = s.n_tokens;
            dm.seg_base[si] = (int32_t)r0;
            dm.seg_rows[si] = (int32_t)n;
            dm.seg_slot[si] = (int32_t)s.slot_id;
            dsegs[si] = { s.tokens, n, s.lookback, s.lookback_len };
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t p = s.pos_start + i;
                bool done = ((p + 1) & 1u) == 0u;
                uint32_t v2 = (p + 1) >> 1;
                uint32_t v1 = p + 1;
                if (v2 > max_vis_r2) max_vis_r2 = v2;
                if (v1 > max_vis_r1) max_vis_r1 = v1;
                dm.ids[r0 + i]      = s.tokens[i];
                dm.pos[r0 + i]      = (int32_t)p;
                dm.cpos[r0 + i]     = done ? (int32_t)(p - 1) : -1;
                dm.dest[r0 + i]     = done ? (int32_t)(p >> 1) : -1;
                dm.vis_r2[r0 + i]   = (int32_t)v2;
                dm.vis_r1[r0 + i]   = (int32_t)v1;
                dm.row_slot[r0 + i] = (int32_t)s.slot_id;
            }
            r0 += n;
        }
        if (has_engram && (!multi_host || my_rank == 0)) {
            engram.gather_decode_segs(0u, dsegs, n_segs, R, h_engram_pin[0]);
            if (l14_async_flag) {
                // Launch 24-thread L14 NVMe pread asynchronously; overlaps 100% behind L0..L13 GPU compute!
                engram.start_layer_async_decode(1u, dsegs, n_segs, R, h_engram_pin[1]);
            } else {
                engram.gather_decode_segs(1u, dsegs, n_segs, R, h_engram_pin[1]);
            }
        }
        dm.max_vis_r2 = max_vis_r2;
        dm.max_vis_r1 = max_vis_r1;
        dm.step_gen   = next_p2p_gen();
        st_us_engram.fetch_add((afd_now_ns() - te0) / 1000ULL, std::memory_order_relaxed);

        // 3. Decide 1-MB vs 2-MB Ping-Pong BEFORE L0..K-1 so cross-stage overlap can hide mb1 L0..K-1 & mb0 lm_head!
        uint32_t mb_off[2] = { 0, 0 };
        uint32_t mb_len[2] = { R, 0 };
        uint32_t mb_seg0[2] = { 0, 0 };
        uint32_t mb_nseg[2] = { n_segs, 0 };
        bool use_pp = false;
        if (n_segs >= 2 && cfg.pingpong) {
            uint32_t target = R / 2;
            uint32_t acc = 0, best_cut = segs[0].n_tokens, best_seg = 1, best_diff = 1000000;
            for (uint32_t si = 0; si + 1 < n_segs; ++si) {
                acc += segs[si].n_tokens;
                uint32_t diff = (acc > target) ? (acc - target) : (target - acc);
                if (diff < best_diff) { best_diff = diff; best_cut = acc; best_seg = si + 1; }
            }
            mb_off[0] = 0;        mb_len[0] = best_cut;     mb_seg0[0] = 0;        mb_nseg[0] = best_seg;
            mb_off[1] = best_cut; mb_len[1] = R - best_cut; mb_seg0[1] = best_seg; mb_nseg[1] = n_segs - best_seg;
            use_pp = (mb_len[0] > 0 && mb_len[1] > 0);
        } else if (n_segs == 1 && cfg.intra_pingpong && R >= 4) {
            // Exact causal 2-MB split even on C=1 batched verify (B=6 -> 3+3, B=32 -> 16+16)!
            // mb0 ALWAYS writes layer L's KV before mb1 reads it -> 100% mathematically bit-identical!
            uint32_t cut = R / 2;
            mb_off[0] = 0;   mb_len[0] = cut;     mb_seg0[0] = 0; mb_nseg[0] = 1;
            mb_off[1] = cut; mb_len[1] = R - cut; mb_seg0[1] = 0; mb_nseg[1] = 1;
            use_pp = true;
        }
        if (use_pp && !last_row_only) st_pingpong_calls.fetch_add(1, std::memory_order_relaxed);
        const uint32_t n_mb = use_pp ? 2u : 1u;
        const int k_cur = K & 1;

        uint32_t mb_mv[2] = { 0, 0 };
        uint32_t mb_mv_r2[2] = { 0, 0 };
        uint32_t mb_in_off[2] = { 0, (n_segs == 1 && use_pp) ? mb_len[0] : 0u };
        int32_t mb_sb[2][AFD_API_MAX_SLOTS] = {};
        int32_t mb_sr[2][AFD_API_MAX_SLOTS] = {};
        int32_t mb_ss[2][AFD_API_MAX_SLOTS] = {};
        for (uint32_t m = 0; m < n_mb; ++m) {
            for (uint32_t i = 0; i < mb_len[m]; ++i) {
                uint32_t v = (uint32_t)dm.vis_r1[mb_off[m] + i];
                uint32_t v2 = (uint32_t)dm.vis_r2[mb_off[m] + i];
                if (v > mb_mv[m]) mb_mv[m] = v;
                if (v2 > mb_mv_r2[m]) mb_mv_r2[m] = v2;
            }
            if (n_segs == 1) {
                mb_sb[m][0] = 0;
                mb_sr[m][0] = (int32_t)mb_len[m];
                mb_ss[m][0] = (int32_t)segs[0].slot_id;
            } else {
                for (uint32_t s = 0; s < mb_nseg[m]; ++s) {
                    uint32_t gsi = mb_seg0[m] + s;
                    mb_sb[m][s] = dm.seg_base[gsi] - (int32_t)mb_off[m];
                    mb_sr[m][s] = dm.seg_rows[gsi];
                    mb_ss[m][s] = dm.seg_slot[gsi];
                }
            }
        }

        // Use the same warp reduction for every verified token, including wide windows.
        auto launch_lm_head_slice = [&](int r, uint32_t ro, uint32_t rl, uint32_t m_src) {
            auto& ctx = rc[r];
            auto& u = ctx.mb[m_src];
            auto st = ctx.stream;
            sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, rl), 256, 0, st>>>(
                u.d_streams[0], u.d_pres[0], ctx.d_hf + (size_t)ro * H_DIM, rl, H_DIM);
            sm120::rmsnorm_kernel<<<rl, 256, 0, st>>>(
                ctx.d_hf + (size_t)ro * H_DIM, ctx.final_norm, ctx.d_hfn + (size_t)ro * H_DIM, rl, H_DIM, RMS_EPS);
            k_afd::dispatch_bf16_lm_head_decode(
                st, ctx.d_hfn + (size_t)ro * H_DIM, ctx.head_w_local,
                ctx.d_logits_local + (size_t)ro * VOCAB_LOCAL, rl, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
            gather_logits_to_host(r, ro, rl, st);
            if (r == 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    ctx.d_pf_taps + (size_t)ro * 3 * H_DIM,
                    u.d_taps, (size_t)rl * 3 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
            }
        };

        bool mb0_lm_done = false;

        if (use_pp && cross_overlap && !last_row_only && K >= 20u) {
            // ================================================================
            // Cross-Stage Pipeline Overlap (v2):
            //   1) mb0 runs L0..K-1 -> launches mb0 L=K to Mac
            //   2) mb1 runs L0..K-1 on 2x RTX 100% hidden behind mb0's Mac RPCs!
            //   3) Staggered 2-MB ping-pong across LK..39 (Mac stays 100% full!)
            //   4) mb0 runs lm_head hidden behind mb1's trailing Mac RPCs!
            // ================================================================
            for (uint32_t m = 0; m < 2; ++m) {
                DecodeMetaDev& md = *h_dec_meta_mb[m];
                uint32_t ro = mb_off[m], rl = mb_len[m];
                uint32_t mv2 = 0, mv1 = 0;
                for (uint32_t i = 0; i < rl; ++i) {
                    md.ids[i]      = dm.ids[ro + i];
                    md.pos[i]      = dm.pos[ro + i];
                    md.cpos[i]     = dm.cpos[ro + i];
                    md.dest[i]     = dm.dest[ro + i];
                    md.vis_r2[i]   = dm.vis_r2[ro + i];
                    md.vis_r1[i]   = dm.vis_r1[ro + i];
                    md.row_slot[i] = dm.row_slot[ro + i];
                    if ((uint32_t)md.vis_r2[i] > mv2) mv2 = (uint32_t)md.vis_r2[i];
                    if ((uint32_t)md.vis_r1[i] > mv1) mv1 = (uint32_t)md.vis_r1[i];
                }
                if (n_segs == 1) {
                    md.seg_base[0] = 0;
                    md.seg_rows[0] = (int32_t)rl;
                    md.seg_slot[0] = (int32_t)segs[0].slot_id;
                } else {
                    for (uint32_t s = 0; s < mb_nseg[m]; ++s) {
                        uint32_t gsi = mb_seg0[m] + s;
                        md.seg_base[s] = dm.seg_base[gsi] - (int32_t)ro;
                        md.seg_rows[s] = dm.seg_rows[gsi];
                        md.seg_slot[s] = dm.seg_slot[gsi];
                    }
                }
                md.max_vis_r2 = mv2;
                md.max_vis_r1 = mv1;
                md.step_gen   = next_p2p_gen();
            }

            const uint32_t R0 = mb_len[0], R1 = mb_len[1];
            const uint32_t in_off1 = (n_segs == 1) ? R0 : 0u;

            // Phase A: mb0 lower L0..K-1 + seed mb[0]
            uint64_t t_l0 = afd_now_ns();
            uint32_t ga0[64], gm0[64];
            for (uint32_t l = 0; l < K; ++l) { ga0[l] = next_p2p_gen(); gm0[l] = next_p2p_gen(); }
            run_both([&](int r) {
                auto& ctx = rc[r];
                auto& u = ctx.mb[0];
                auto st = ctx.stream;
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dec_meta, h_dec_meta_mb[0], sizeof(DecodeMetaDev), cudaMemcpyHostToDevice, st));
                if (has_engram) {
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l1, h_engram_pin[0], (size_t)R0 * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                    if (!engram.l14_async_disk) {
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R0 * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                    }
                }
                sm120::embed_kernel<<<dim3((H_DIM + 255) / 256, R0), 256, 0, st>>>(
                    ctx.d_dec_meta->ids, ctx.embed_w, ctx.d_streams[0], ctx.d_pres[0], R0, H_DIM, VOCAB_SIZE);
                for (uint32_t l = 0; l < K; ++l) {
                    if (has_engram && engram.l14_async_disk && l == 14u) {
                        wait_engram_l14_synced(r);
                        if (eng_wait_exc) return;
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R0 * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                    }
                    run_decode_local_layer(r, l, R0, mb_nseg[0], has_engram, ga0[l], gm0[l], 0u);
                }
                CUDA_CHECK(cudaMemcpyAsync(u.d_streams[k_cur], ctx.d_streams[k_cur], (size_t)R0 * 4 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(u.d_pres[k_cur],    ctx.d_pres[k_cur],    (size_t)R0 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(u.d_pos,      ctx.d_dec_meta->pos,      R0 * 4, cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(u.d_vis,      ctx.d_dec_meta->vis_r1,   R0 * 4, cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(u.d_row_slot, ctx.d_dec_meta->row_slot, R0 * 4, cudaMemcpyDeviceToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(u.d_max_vis,  &mb_mv[0], 4, cudaMemcpyHostToDevice, st));
                if (K > 20) {
                    CUDA_CHECK(cudaMemcpyAsync(u.d_cmask, ctx.d_cmask_pf, (size_t)R0 * ctx.max_blocks, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_sel,   ctx.d_sel,      (size_t)R0 * 512 * 4, cudaMemcpyDeviceToDevice, st));
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            });
            st_us_l0_to_k.fetch_add((afd_now_ns() - t_l0) / 1000ULL, std::memory_order_relaxed);

            // Phase B: launch mb0 L=K to Mac, prime mb1 lower + Shared(mb0, K) while mb0 flies!
            uint64_t t_up0 = afd_now_ns();
            uint64_t rtx_upper_ns = 0;
            uint64_t shared_upper_ns = 0;
            uint64_t lm_hidden_ns = 0;
            AfdMacClient::PendingRpc pend[2];
            uint32_t pend_gs[2] = { 0, 0 };
            uint32_t layer_of[2] = { K, K };
            bool has_pend[2] = { false, false };

            {
                uint32_t ga = next_p2p_gen(), gs = next_p2p_gen();
                uint64_t tr0 = afd_now_ns();
                run_both([&](int r) {
                    run_upper_mb_attn_router(r, K, 0, R0, ga);
                    CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                });
                rtx_upper_ns += (afd_now_ns() - tr0);
                pend[0] = mac.send_moe(0, (uint16_t)K, R0, h_mb_ids[0], h_mb_wts[0], h_mb_hn[0], false);
                pend_gs[0] = gs;
                layer_of[0] = K;
                has_pend[0] = true;

                // Prime Shared(mb0, K) then mb1 meta/engram/embed concurrently behind mb0 L=K Mac RPC!
                uint64_t tsh0 = afd_now_ns();
                run_both([&](int r) {
                    run_upper_mb_shared_push(r, K, 0, R0, gs);
                    CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                });
                shared_upper_ns += (afd_now_ns() - tsh0);
                run_both([&](int r) {
                    auto& ctx = rc[r];
                    auto st = ctx.stream;
                    CUDA_CHECK(cudaMemcpyAsync(ctx.d_dec_meta, h_dec_meta_mb[1], sizeof(DecodeMetaDev), cudaMemcpyHostToDevice, st));
                    if (has_engram) {
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l1,  h_engram_pin[0] + (size_t)R0 * ENGRAM_ROW_W, (size_t)R1 * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1] + (size_t)R0 * ENGRAM_ROW_W, (size_t)R1 * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                    }
                    sm120::embed_kernel<<<dim3((H_DIM + 255) / 256, R1), 256, 0, st>>>(
                        ctx.d_dec_meta->ids, ctx.embed_w, ctx.d_streams[0], ctx.d_pres[0], R1, H_DIM, VOCAB_SIZE);
                    CUDA_CHECK(cudaStreamSynchronize(st));
                });
            }

            // Phase C: Interleave mb1 L0..K-1 behind mb0's Mac RPCs until mb1 enters LK!
            const uint32_t lpr = (R1 <= 8u) ? 2u : ((R1 <= 24u) ? 3u : 4u);
            uint32_t mb1_l = 0;
            while (mb1_l < K) {
                uint32_t n_run = std::min<uint32_t>(lpr, K - mb1_l);
                uint32_t ga1[8], gm1[8];
                for (uint32_t j = 0; j < n_run; ++j) { ga1[j] = next_p2p_gen(); gm1[j] = next_p2p_gen(); }
                const bool finishing_mb1_lower = (mb1_l + n_run == K);
                uint32_t ga1_k = finishing_mb1_lower ? next_p2p_gen() : 0u;
                uint32_t gs1_k = finishing_mb1_lower ? next_p2p_gen() : 0u;

                run_both([&](int r) {
                    auto& ctx = rc[r];
                    auto st = ctx.stream;
                    for (uint32_t j = 0; j < n_run; ++j) {
                        run_decode_local_layer(r, mb1_l + j, R1, mb_nseg[1], has_engram, ga1[j], gm1[j], in_off1);
                    }
                    if (finishing_mb1_lower) {
                        auto& u = ctx.mb[1];
                        CUDA_CHECK(cudaMemcpyAsync(u.d_streams[k_cur], ctx.d_streams[k_cur], (size_t)R1 * 4 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_pres[k_cur],    ctx.d_pres[k_cur],    (size_t)R1 * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_pos,      ctx.d_dec_meta->pos,      R1 * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_vis,      ctx.d_dec_meta->vis_r1,   R1 * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_row_slot, ctx.d_dec_meta->row_slot, R1 * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_max_vis,  &mb_mv[1], 4, cudaMemcpyHostToDevice, st));
                        if (K > 20) {
                            CUDA_CHECK(cudaMemcpyAsync(u.d_cmask, ctx.d_cmask_pf, (size_t)R1 * ctx.max_blocks, cudaMemcpyDeviceToDevice, st));
                            CUDA_CHECK(cudaMemcpyAsync(u.d_sel,   ctx.d_sel,      (size_t)R1 * 512 * 4, cudaMemcpyDeviceToDevice, st));
                        }
                        run_upper_mb_attn_router(r, K, 1, R1, ga1_k);
                    }
                    CUDA_CHECK(cudaStreamSynchronize(st));
                });
                mb1_l += n_run;

                if (finishing_mb1_lower) {
                    pend[1] = mac.send_moe(1, (uint16_t)K, R1, h_mb_ids[1], h_mb_wts[1], h_mb_hn[1], false);
                    pend_gs[1] = gs1_k;
                    layer_of[1] = K;
                    has_pend[1] = true;
                    uint64_t tsh0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_shared_push(r, K, 1, R1, gs1_k);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    shared_upper_ns += (afd_now_ns() - tsh0);
                    break;
                }

                // Receive completed mb0 RPC and immediately advance mb0 to next layer!
                mac.recv_moe(pend[0], h_mb_routed[0]);
                uint32_t l0 = layer_of[0];
                if (l0 + 1 < NUM_LAYERS) {
                    uint32_t ga_n = next_p2p_gen(), gs_n = next_p2p_gen();
                    uint64_t tr0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_combine_post(r, l0, 0, R0, pend_gs[0]);
                        run_upper_mb_attn_router(r, l0 + 1, 0, R0, ga_n);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr0);
                    pend[0] = mac.send_moe(0, (uint16_t)(l0 + 1), R0, h_mb_ids[0], h_mb_wts[0], h_mb_hn[0], false);
                    pend_gs[0] = gs_n;
                    layer_of[0] = l0 + 1;
                    uint64_t tsh0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_shared_push(r, l0 + 1, 0, R0, gs_n);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    shared_upper_ns += (afd_now_ns() - tsh0);
                } else {
                    has_pend[0] = false;
                    uint64_t tr0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_combine_post(r, 39, 0, R0, pend_gs[0]);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr0);
                    uint64_t tlm0 = afd_now_ns();
                    run_both([&](int r) {
                        launch_lm_head_slice(r, 0u, R0, 0u);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    lm_hidden_ns += (afd_now_ns() - tlm0);
                    mb0_lm_done = true;
                }
            }

            // Phase D: Staggered Dual-MB Ping-Pong until both mb0 & mb1 complete L39!
            while (has_pend[0] || has_pend[1]) {
                for (uint32_t m = 0; m < 2; ++m) {
                    if (!has_pend[m]) continue;
                    mac.recv_moe(pend[m], h_mb_routed[m]);
                    uint32_t lm = layer_of[m];
                    if (lm + 1 < NUM_LAYERS) {
                        uint32_t ga_n = next_p2p_gen(), gs_n = next_p2p_gen();
                        uint64_t tr0 = afd_now_ns();
                        run_both([&](int r) {
                            run_upper_mb_combine_post(r, lm, m, mb_len[m], pend_gs[m]);
                            run_upper_mb_attn_router(r, lm + 1, m, mb_len[m], ga_n);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        rtx_upper_ns += (afd_now_ns() - tr0);
                        pend[m] = mac.send_moe(m, (uint16_t)(lm + 1), mb_len[m], h_mb_ids[m], h_mb_wts[m], h_mb_hn[m], false);
                        pend_gs[m] = gs_n;
                        layer_of[m] = lm + 1;
                        uint64_t tsh0 = afd_now_ns();
                        run_both([&](int r) {
                            run_upper_mb_shared_push(r, lm + 1, m, mb_len[m], gs_n);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        shared_upper_ns += (afd_now_ns() - tsh0);
                    } else {
                        has_pend[m] = false;
                        const bool hide_mb0_lm = (m == 0 && has_pend[1]);
                        uint64_t tr0 = afd_now_ns();
                        run_both([&](int r) {
                            run_upper_mb_combine_post(r, 39, m, mb_len[m], pend_gs[m]);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        rtx_upper_ns += (afd_now_ns() - tr0);
                        if (hide_mb0_lm) {
                            uint64_t tlm0 = afd_now_ns();
                            run_both([&](int r) {
                                launch_lm_head_slice(r, 0u, R0, 0u);
                                CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                            });
                            for (uint32_t row = 0; row < R0; ++row) {
                                float* dst = out_logits + (size_t)row * VOCAB_SIZE;
                                memcpy(dst, h_logits_pin[0] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                                if (TP_WORLD > 1u) {
                                    memcpy(dst + VOCAB_LOCAL, h_logits_pin[1] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                                }
                            }
                            lm_hidden_ns += (afd_now_ns() - tlm0);
                            mb0_lm_done = true;
                        }
                    }
                }
            }
            const uint64_t up_ns_co = afd_now_ns() - t_up0;
            const uint64_t up_no_lm_us_co = (up_ns_co > lm_hidden_ns) ? ((up_ns_co - lm_hidden_ns) / 1000ULL) : 0ULL;
            st_us_upper_total.fetch_add(up_no_lm_us_co, std::memory_order_relaxed);
            st_us_rtx_upper_only.fetch_add(rtx_upper_ns / 1000ULL, std::memory_order_relaxed);
            st_us_coord_shared_expert.fetch_add(shared_upper_ns / 1000ULL, std::memory_order_relaxed);
            st_us_lm_head.fetch_add(lm_hidden_ns / 1000ULL, std::memory_order_relaxed);
        } else {
            // Standard (1-MB or cross_overlap=0): Stage 0 L0..K-1 -> Stage 1 LK..39
            uint64_t t_l0 = afd_now_ns();
            uint32_t gen_a[64], gen_m[64];
            for (uint32_t l = 0; l < K; ++l) { gen_a[l] = next_p2p_gen(); gen_m[l] = next_p2p_gen(); }
            run_both([&](int r) {
                auto& ctx = rc[r];
                auto st = ctx.stream;
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dec_meta, h_dec_meta_pin, sizeof(DecodeMetaDev), cudaMemcpyHostToDevice, st));
                if (has_engram) {
                    if (multi_host) {
                        bcast_engram(0, R, st);
                        if (!l14_async_flag) bcast_engram(1, R, st);
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l1, h_engram_pin[0], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                        if (!l14_async_flag) {
                            CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                        }
                    }
                }
                sm120::embed_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(
                    ctx.d_dec_meta->ids, ctx.embed_w, ctx.d_streams[0], ctx.d_pres[0], R, H_DIM, VOCAB_SIZE);
                for (uint32_t l = 0; l < K; ++l) {
                    if (has_engram && l14_async_flag && l == 14u) {
                        if (!multi_host || r == 0) {
                            wait_engram_l14_synced(r);
                            if (eng_wait_exc) return;
                        }
                        if (multi_host) bcast_engram(1, R, st);
                        else CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                    }
                    run_decode_local_layer(r, l, R, n_segs, has_engram, gen_a[l], gen_m[l], 0u);
                }
                if (has_engram && l14_async_flag && K <= 14u) {
                    if (!multi_host || r == 0) {
                        wait_engram_l14_synced(r);
                        if (eng_wait_exc) return;
                    }
                    if (multi_host) bcast_engram(1, R, st);
                    else CUDA_CHECK(cudaMemcpyAsync(ctx.d_engram_in_l14, h_engram_pin[1], (size_t)R * ENGRAM_ROW_W * 2, cudaMemcpyHostToDevice, st));
                }
                for (uint32_t m = 0; m < n_mb; ++m) {
                    auto& u = ctx.mb[m];
                    uint32_t ro = mb_off[m], rl = mb_len[m];
                    CUDA_CHECK(cudaMemcpyAsync(u.d_streams[k_cur], ctx.d_streams[k_cur] + (size_t)ro * 4 * H_DIM, (size_t)rl * 4 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_pres[k_cur],    ctx.d_pres[k_cur] + (size_t)ro * 4, (size_t)rl * 4 * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_pos,      &ctx.d_dec_meta->pos[ro],      rl * 4, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_vis,      &ctx.d_dec_meta->vis_r1[ro],   rl * 4, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_row_slot, &ctx.d_dec_meta->row_slot[ro], rl * 4, cudaMemcpyDeviceToDevice, st));
                    CUDA_CHECK(cudaMemcpyAsync(u.d_max_vis,  &mb_mv[m], 4, cudaMemcpyHostToDevice, st));
                    if (K < 20u) {
                        CUDA_CHECK(cudaMemcpyAsync(u.d_cpos,       &ctx.d_dec_meta->cpos[ro],   rl * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_dest,       &ctx.d_dec_meta->dest[ro],   rl * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_vis_r2,     &ctx.d_dec_meta->vis_r2[ro], rl * 4, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_max_vis_r2, &mb_mv_r2[m], 4, cudaMemcpyHostToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_seg_base,   mb_sb[m], mb_nseg[m] * 4, cudaMemcpyHostToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_seg_rows,   mb_sr[m], mb_nseg[m] * 4, cudaMemcpyHostToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_seg_slot,   mb_ss[m], mb_nseg[m] * 4, cudaMemcpyHostToDevice, st));
                        // When kv_source_layer(K) ran locally (< K), seed u.d_sel from ctx.d_sel so remote layers K..next_src-1 read valid Top-K indices!
                        const int k_src = kv_source_layer(K);
                        if (k_src >= 0 && (uint32_t)k_src < K) {
                            CUDA_CHECK(cudaMemcpyAsync(u.d_sel, ctx.d_sel + (size_t)ro * 512, (size_t)rl * 512 * 4, cudaMemcpyDeviceToDevice, st));
                        }
                    }
                    if (K > 20) {
                        CUDA_CHECK(cudaMemcpyAsync(u.d_cmask, ctx.d_cmask_pf + (size_t)ro * ctx.max_blocks, (size_t)rl * ctx.max_blocks, cudaMemcpyDeviceToDevice, st));
                        CUDA_CHECK(cudaMemcpyAsync(u.d_sel,   ctx.d_sel + (size_t)ro * 512, (size_t)rl * 512 * 4, cudaMemcpyDeviceToDevice, st));
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            });
            const uint64_t l0_us = (afd_now_ns() - t_l0) / 1000ULL;
            if (last_row_only) st_us_prefill_lower.fetch_add(l0_us, std::memory_order_relaxed);
            else               st_us_l0_to_k.fetch_add(l0_us, std::memory_order_relaxed);

            uint64_t t_up0 = afd_now_ns();
            uint64_t rtx_upper_ns = 0;
            uint64_t shared_upper_ns = 0;
            uint64_t lm_hidden_ns = 0;
            if (!use_pp) {
                const uint32_t Rm = mb_len[0];
                for (uint32_t l = K; l < NUM_LAYERS; ++l) {
                    uint32_t ga = next_p2p_gen(), gs = next_p2p_gen();
                    uint64_t tr0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_attn_router(r, l, 0, Rm, ga, has_engram, mb_off[0], mb_nseg[0], mb_in_off[0]);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr0);
                    AfdMacClient::PendingRpc rpc{};
                    if (!multi_host || my_rank == 0) {
                        rpc = mac.send_moe(0, (uint16_t)l, Rm, h_mb_ids[0], h_mb_wts[0], h_mb_hn[0], false);
                    }
                    uint64_t tsh0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_shared_push(r, l, 0, Rm, gs);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    shared_upper_ns += (afd_now_ns() - tsh0);
                    if (!multi_host || my_rank == 0) {
                        mac.recv_moe(rpc, h_mb_routed[0]);
                    }
                    uint64_t tr1 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_combine_post(r, l, 0, Rm, gs);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr1);
                }
            } else {
                AfdMacClient::PendingRpc pend[2];
                uint32_t pend_gs[2] = { 0, 0 };
                {
                    uint32_t ga0 = next_p2p_gen(), gs0 = next_p2p_gen();
                    uint32_t ga1 = next_p2p_gen(), gs1 = next_p2p_gen();
                    uint64_t tr0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_attn_router(r, K, 0, mb_len[0], ga0, has_engram, mb_off[0], mb_nseg[0], mb_in_off[0]);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr0);
                    if (!multi_host || my_rank == 0) {
                        pend[0] = mac.send_moe(0, (uint16_t)K, mb_len[0], h_mb_ids[0], h_mb_wts[0], h_mb_hn[0], false);
                    }
                    pend_gs[0] = gs0;
                    uint64_t tsh0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_shared_push(r, K, 0, mb_len[0], gs0);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    shared_upper_ns += (afd_now_ns() - tsh0);
                    uint64_t tr1 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_attn_router(r, K, 1, mb_len[1], ga1, has_engram, mb_off[1], mb_nseg[1], mb_in_off[1]);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr1);
                    if (!multi_host || my_rank == 0) {
                        pend[1] = mac.send_moe(1, (uint16_t)K, mb_len[1], h_mb_ids[1], h_mb_wts[1], h_mb_hn[1], false);
                    }
                    pend_gs[1] = gs1;
                    uint64_t tsh1 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_shared_push(r, K, 1, mb_len[1], gs1);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    shared_upper_ns += (afd_now_ns() - tsh1);
                }
                for (uint32_t l = K; l + 1 < NUM_LAYERS; ++l) {
                    for (uint32_t m = 0; m < 2; ++m) {
                        if (!multi_host || my_rank == 0) {
                            mac.recv_moe(pend[m], h_mb_routed[m]);
                        }
                        uint32_t ga_next = next_p2p_gen(), gs_next = next_p2p_gen();
                        uint64_t tr0 = afd_now_ns();
                        run_both([&](int r) {
                            run_upper_mb_combine_post(r, l, m, mb_len[m], pend_gs[m]);
                            run_upper_mb_attn_router(r, l + 1, m, mb_len[m], ga_next, has_engram, mb_off[m], mb_nseg[m], mb_in_off[m]);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        rtx_upper_ns += (afd_now_ns() - tr0);
                        if (!multi_host || my_rank == 0) {
                            pend[m] = mac.send_moe(m, (uint16_t)(l + 1), mb_len[m], h_mb_ids[m], h_mb_wts[m], h_mb_hn[m], false);
                        }
                        pend_gs[m] = gs_next;
                        uint64_t tsh0 = afd_now_ns();
                        run_both([&](int r) {
                            run_upper_mb_shared_push(r, l + 1, m, mb_len[m], gs_next);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        shared_upper_ns += (afd_now_ns() - tsh0);
                    }
                }
                for (uint32_t m = 0; m < 2; ++m) {
                    if (!multi_host || my_rank == 0) {
                        mac.recv_moe(pend[m], h_mb_routed[m]);
                    }
                    const bool hide_mb0_lm = (!last_row_only && m == 0);
                    uint64_t tr0 = afd_now_ns();
                    run_both([&](int r) {
                        run_upper_mb_combine_post(r, 39, m, mb_len[m], pend_gs[m]);
                        CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                    });
                    rtx_upper_ns += (afd_now_ns() - tr0);
                    if (hide_mb0_lm) {
                        uint64_t tlm0 = afd_now_ns();
                        run_both([&](int r) {
                            launch_lm_head_slice(r, 0u, mb_len[0], 0u);
                            CUDA_CHECK(cudaStreamSynchronize(rc[r].stream));
                        });
                        if (!multi_host || my_rank == 0) {
                            for (uint32_t row = 0; row < mb_len[0]; ++row) {
                                float* dst = out_logits + (size_t)row * VOCAB_SIZE;
                                memcpy(dst, h_logits_pin[0] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                                if (TP_WORLD > 1u) {
                                    memcpy(dst + VOCAB_LOCAL, h_logits_pin[1] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                                }
                            }
                        }
                        lm_hidden_ns += (afd_now_ns() - tlm0);
                        mb0_lm_done = true;
                    }
                }
            }
            const uint64_t up_ns = afd_now_ns() - t_up0;
            const uint64_t up_us = up_ns / 1000ULL;
            if (last_row_only) {
                const uint64_t rtx_us = (rtx_upper_ns + shared_upper_ns) / 1000ULL;
                st_us_prefill_upper_rtx.fetch_add(rtx_us, std::memory_order_relaxed);
                st_us_prefill_mac_rpc.fetch_add(up_us > rtx_us ? (up_us - rtx_us) : 0ULL, std::memory_order_relaxed);
                mac.total_mac_gpu_us.store(mac_gpu_0, std::memory_order_relaxed);
                mac.total_mac_wall_us.store(mac_wall_0, std::memory_order_relaxed);
                mac.total_wire_rtt_us.store(wire_rtt_0, std::memory_order_relaxed);
                mac.total_recv_blocked_us.store(recv_blocked_0, std::memory_order_relaxed);
            } else {
                const uint64_t up_no_lm_us = (up_ns > lm_hidden_ns) ? ((up_ns - lm_hidden_ns) / 1000ULL) : 0ULL;
                st_us_upper_total.fetch_add(up_no_lm_us, std::memory_order_relaxed);
                st_us_rtx_upper_only.fetch_add(rtx_upper_ns / 1000ULL, std::memory_order_relaxed);
                st_us_coord_shared_expert.fetch_add(shared_upper_ns / 1000ULL, std::memory_order_relaxed);
                st_us_lm_head.fetch_add(lm_hidden_ns / 1000ULL, std::memory_order_relaxed);
            }
        }

        // 6. Final Norm + Exact BF16 TP2 lm_head + DSpark tap D2H!
        uint64_t th0 = afd_now_ns();
        const uint32_t out_n = last_row_only ? n_segs : R;
        run_both([&](int r) {
            auto& ctx = rc[r];
            auto st = ctx.stream;
            if (last_row_only) {
                for (uint32_t si = 0; si < n_segs; ++si) {
                    const uint32_t last_r = (uint32_t)dm.seg_base[si] + (uint32_t)dm.seg_rows[si] - 1u;
                    const uint32_t m_src = (use_pp && last_r >= mb_off[1]) ? 1u : 0u;
                    const uint32_t loc_r = last_r - mb_off[m_src];
                    auto& u = ctx.mb[m_src];
                    sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, 1), 256, 0, st>>>(
                        u.d_streams[0] + (size_t)loc_r * 4 * H_DIM,
                        u.d_pres[0]    + (size_t)loc_r * 4,
                        ctx.d_hf + (size_t)si * H_DIM, 1u, H_DIM);
                }
                sm120::rmsnorm_kernel<<<n_segs, 256, 0, st>>>(ctx.d_hf, ctx.final_norm, ctx.d_hfn, n_segs, H_DIM, RMS_EPS);
                k_afd::dispatch_bf16_lm_head_decode(
                    st, ctx.d_hfn, ctx.head_w_local, ctx.d_logits_local, n_segs, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
                gather_logits_to_host(r, 0u, n_segs, st);
                if (r == 0) {
                    for (uint32_t m = 0; m < n_mb; ++m) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            ctx.d_pf_taps + (size_t)mb_off[m] * 3 * H_DIM,
                            ctx.mb[m].d_taps, (size_t)mb_len[m] * 3 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                    }
                }
            } else if (mb0_lm_done) {
                launch_lm_head_slice(r, mb_off[1], mb_len[1], 1u);
            } else {
                for (uint32_t m = 0; m < n_mb; ++m) {
                    auto& u = ctx.mb[m];
                    uint32_t ro = mb_off[m], rl = mb_len[m];
                    sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, rl), 256, 0, st>>>(
                        u.d_streams[0], u.d_pres[0], ctx.d_hf + (size_t)ro * H_DIM, rl, H_DIM);
                }
                sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_hf, ctx.final_norm, ctx.d_hfn, R, H_DIM, RMS_EPS);
                k_afd::dispatch_bf16_lm_head_decode(
                    st, ctx.d_hfn, ctx.head_w_local, ctx.d_logits_local, R, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
                gather_logits_to_host(r, 0u, R, st);
                if (r == 0) {
                    for (uint32_t m = 0; m < n_mb; ++m) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            ctx.d_pf_taps + (size_t)mb_off[m] * 3 * H_DIM,
                            ctx.mb[m].d_taps, (size_t)mb_len[m] * 3 * H_DIM * 2, cudaMemcpyDeviceToDevice, st));
                    }
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
        });

        const uint32_t row_copy0 = (!last_row_only && mb0_lm_done) ? mb_len[0] : 0u;
        if (!multi_host || my_rank == 0) {
            for (uint32_t row = row_copy0; row < out_n; ++row) {
                float* dst = out_logits + (size_t)row * VOCAB_SIZE;
                memcpy(dst, h_logits_pin[0] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                if (TP_WORLD > 1u) {
                    memcpy(dst + VOCAB_LOCAL, h_logits_pin[1] + (size_t)row * VOCAB_LOCAL, VOCAB_LOCAL * sizeof(float));
                }
            }
        }

        CUDA_CHECK(cudaSetDevice(0));
        uint32_t base_r = 0;
        for (uint32_t si = 0; si < n_segs; ++si) {
            uint32_t sl_id = segs[si].slot_id;
            uint32_t nt = segs[si].n_tokens;
            auto& sh = slot_host[sl_id];
            const uint32_t seg_end = segs[si].pos_start + nt;
            sh.ring_hi = std::max(sh.ring_hi, seg_end);
            const uint32_t ring_lo = (sh.ring_hi > WIN_SLOTS) ? (sh.ring_hi - WIN_SLOTS) : 0u;
            if (last_row_only) {
                if (!multi_host || my_rank == 0) {
                    const uint32_t tkeep = std::min<uint32_t>(DSPARK_WINDOW, nt);
                    const uint32_t tskip = nt - tkeep;
                    sh.taps_prefill.resize((size_t)tkeep * 3 * H_DIM);
                    sh.taps_prefill_rows = tkeep;
                    sh.taps_prefill_end_pos = seg_end;
                    CUDA_CHECK(cudaMemcpyAsync(sh.taps_prefill.data(), rc[0].d_pf_taps + (size_t)(base_r + tskip) * 3 * H_DIM,
                                               (size_t)tkeep * 3 * H_DIM * 2, cudaMemcpyDeviceToHost, rc[0].stream));
                }
                sh.upper_win_lo = ring_lo;
                sh.tokens.assign(segs[si].tokens, segs[si].tokens + nt);
            } else {
                sh.upper_win_lo = std::max(sh.upper_win_lo, ring_lo);
                if (!multi_host || my_rank == 0) {
                    sh.taps_win.resize((size_t)nt * 3 * H_DIM);
                    sh.taps_win_rows = nt;
                    CUDA_CHECK(cudaMemcpyAsync(sh.taps_win.data(), rc[0].d_pf_taps + (size_t)base_r * 3 * H_DIM,
                                               (size_t)nt * 3 * H_DIM * 2, cudaMemcpyDeviceToHost, rc[0].stream));
                }
                if (sh.tokens.size() >= segs[si].pos_start) sh.tokens.resize(segs[si].pos_start);
                sh.tokens.insert(sh.tokens.end(), segs[si].tokens, segs[si].tokens + nt);
            }
            base_r += nt;
        }
        if (!multi_host || my_rank == 0) {
            CUDA_CHECK(cudaStreamSynchronize(rc[0].stream));
        }
        if (last_row_only) {
            st_us_prefill_upper_rtx.fetch_add((afd_now_ns() - th0) / 1000ULL, std::memory_order_relaxed);
            for (uint32_t r = rank_begin(); r < rank_end(); ++r) rc[r].update_peak_vram();
        } else {
            st_us_lm_head.fetch_add((afd_now_ns() - th0) / 1000ULL, std::memory_order_relaxed);
            if ((st_window_calls.load(std::memory_order_relaxed) & 15ULL) == 1ULL) {
                for (uint32_t r = rank_begin(); r < rank_end(); ++r) rc[r].update_peak_vram();
            }
        }
        return 0;
    }

    int slot_keep(uint32_t slot_id, uint32_t base_pos, uint32_t kept_count) {
        if (slot_id >= max_slots) return -1;
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_SLOT_KEEP;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(slot_id);
            tp2_ctrl.send_pod(base_pos);
            tp2_ctrl.send_pod(kept_count);
        }
        rewind_slot_carry(slot_id, base_pos, kept_count, false);
        auto& sh = slot_host[slot_id];
        if (sh.tokens.size() > base_pos + kept_count) {
            sh.tokens.resize(base_pos + kept_count);
        }
        // Keep ring_hi monotonic (rejected draft rows already wrote to the GPU ring); clamp upper_win_lo accordingly.
        const uint32_t ring_lo = (sh.ring_hi > WIN_SLOTS) ? (sh.ring_hi - WIN_SLOTS) : 0u;
        sh.upper_win_lo = std::max(sh.upper_win_lo, ring_lo);
        return 0;
    }

    int slot_release(uint32_t slot_id) {
        if (slot_id >= max_slots) return -1;
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_SLOT_RELEASE;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(slot_id);
        }
        // Save full conversation prefix snapshot to host RAM for multi-turn cache hits!
        // Never snapshot vision slots (image-conditioned KV cannot be safely shared across requests).
        if (!slot_host[slot_id].has_vision && slot_host[slot_id].tokens.size() >= 64) {
            save_prefix_snapshot(slot_id, slot_host[slot_id].tokens, nullptr);
        }
        slot_host[slot_id].has_vision = false;
        slot_host[slot_id].dspark_run = {};
        return 0;
    }

    // ========================================================================
    // Full DSpark Drafter (100% Resident on CUDA GPU!)
    // ========================================================================
    void dspark_reset(uint32_t slot_id) {
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_DSPARK_RESET;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(slot_id);
        }
        if (slot_id < max_slots) slot_host[slot_id].dspark_run = {};
    }

    int dspark_ingest_raw(uint32_t slot_id, uint64_t p0, uint32_t keep, const uint16_t* tap_ptr) {
        if (!use_dspark_flag || slot_id >= max_slots || keep == 0) return 0;
        std::vector<int32_t> hpos(keep), hdest(keep);
        uint32_t ring_stride = DSPARK_WINDOW + DSPARK_MAX_BLOCK;
        for (uint32_t i = 0; i < keep; ++i) {
            hpos[i]  = (int32_t)(p0 + i);
            hdest[i] = (int32_t)(slot_id * ring_stride + ((p0 + i) % DSPARK_WINDOW));
        }

        uint64_t t0 = afd_now_ns();
        run_both([&](int r) {
            auto& ctx = rc[r];
            auto st = ctx.stream;
            // Chunk in slices of <= 32 rows so dspark_main_proj (K=15360, G=480 > 256)
            // ALWAYS uses batch-invariant fp8_decode_tc_u4_128b (never overflowing GEMM wss[4*256]!)
            for (uint32_t off = 0; off < keep; off += 32u) {
                const uint32_t sub = std::min<uint32_t>(32u, keep - off);
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_taps_in, tap_ptr + (size_t)off * 3 * H_DIM, (size_t)sub * 3 * H_DIM * 2, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_pos,  hpos.data() + off,  sub * 4, cudaMemcpyHostToDevice, st));
                CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_dest, hdest.data() + off, sub * 4, cudaMemcpyHostToDevice, st));

                uint32_t nblks = (sub * 3 * H_DIM) >> 5;
                sm120::act_quant_fp8<<<(nblks + 63) / 64, 256, 0, st>>>(ctx.d_dspark_taps_in, ctx.d_dspark_taps_q, ctx.d_dspark_taps_s, sub, 3 * H_DIM);
                sm120::launch_fp8_linear(st, ctx.d_dspark_taps_q, ctx.d_dspark_taps_s,
                                              ctx.dspark_main_proj.w, ctx.dspark_main_proj.s,
                                              ctx.d_h, nullptr, sub, H_DIM, 3 * H_DIM, 1, false);
                sm120::rmsnorm_kernel<<<sub, 256, 0, st>>>(ctx.d_h, ctx.dspark_main_norm, ctx.d_hn, sub, H_DIM, RMS_EPS);
                uint32_t hblks = (sub * H_DIM) >> 5;
                sm120::act_quant_fp8<<<(hblks + 63) / 64, 256, 0, st>>>(ctx.d_hn, ctx.d_q_fp8, ctx.d_s_fp8, sub, H_DIM);

                for (uint32_t s = 0; s < DSPARK_LAYERS; ++s) {
                    const auto& lw = ctx.dspark_stages[s];
                    sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wkv.w, lw.wkv.s, ctx.d_kv, nullptr, sub, HEAD_DIM, H_DIM, 1, false);
                    k_afd::dspark_key_scatter_kernel<<<sub, 256, 0, st>>>(
                        ctx.d_kv, lw.kv_norm, ctx.d_dspark_pos, ctx.d_dspark_dest, ctx.rope_win, ctx.d_dspark_rings[s], sub, RMS_EPS);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
        });
        slot_host[slot_id].dspark_run.land(p0, keep);
        st_us_dspark.fetch_add((afd_now_ns() - t0) / 1000ULL, std::memory_order_relaxed);
        return 0;
    }

    int dspark_ingest(uint32_t slot_id, uint64_t start_pos, uint32_t row_offset, uint32_t n_rows, int from_prefill) {
        if (!use_dspark_flag || slot_id >= max_slots || n_rows == 0) return 0;
        const auto& sh = slot_host[slot_id];
        const auto& src_vec = from_prefill ? sh.taps_prefill : sh.taps_win;
        const uint32_t avail = from_prefill ? sh.taps_prefill_rows : sh.taps_win_rows;
        if (row_offset + n_rows > avail) return -1;

        uint32_t skip = (n_rows > DSPARK_WINDOW) ? (n_rows - DSPARK_WINDOW) : 0u;
        uint32_t keep = n_rows - skip;
        uint64_t p0 = start_pos + skip;
        const uint16_t* tap_ptr = src_vec.data() + (size_t)(row_offset + skip) * 3 * H_DIM;
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_DSPARK_INGEST;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(slot_id);
            tp2_ctrl.send_pod(p0);
            tp2_ctrl.send_pod(keep);
            tp2_ctrl.send_all(tap_ptr, (size_t)keep * 3 * H_DIM * sizeof(uint16_t));
        }
        return dspark_ingest_raw(slot_id, p0, keep, tap_ptr);
    }

    int dspark_propose(
            const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
            uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
        if (!use_dspark_flag || n_asks == 0 || block_n == 0 || block_n > DSPARK_MAX_BLOCK) return -1;
        uint32_t max_per_batch = std::max<uint32_t>(1, DSPARK_MAX_ROWS / block_n);
        for (uint32_t at = 0; at < n_asks; at += max_per_batch) {
            uint32_t cnt = std::min(max_per_batch, n_asks - at);
            int rc_sub = dspark_propose_batch(
                asks + at, cnt, block_n,
                out_drafts + (size_t)at * block_n,
                out_conf   + (size_t)at * block_n,
                out_cand ? (out_cand + (size_t)at * block_n * AFD_API_DSPARK_CAND) : nullptr,
                out_base ? (out_base + (size_t)at * block_n * AFD_API_DSPARK_CAND) : nullptr);
            if (rc_sub != 0) return rc_sub;
        }
        return 0;
    }

    int dspark_propose_batch(
            const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
            uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
        std::unique_lock<std::mutex> tp2_lk(tp2_ctrl_mu, std::defer_lock);
        if (multi_host && my_rank == 0) {
            tp2_lk.lock();
            uint32_t op = TP2_OP_DSPARK_PROPOSE;
            tp2_ctrl.send_pod(op);
            tp2_ctrl.send_pod(n_asks);
            tp2_ctrl.send_pod(block_n);
            tp2_ctrl.send_all(asks, (size_t)n_asks * sizeof(AfdDsparkAsk));
        }
        uint64_t t0 = afd_now_ns();
        st_dspark_calls.fetch_add(1, std::memory_order_relaxed);
        const uint32_t R = n_asks * block_n;
        const uint32_t ring_stride = DSPARK_WINDOW + DSPARK_MAX_BLOCK;

        std::vector<uint32_t> h_ids(R);
        std::vector<int32_t>  h_pos(R), h_dest(R);
        std::vector<k_afd::DsparkAttnAsk> h_aasks(n_asks);
        std::vector<k_afd::MarkovAskDev>  h_masks(n_asks);
        bool any_cands = (out_cand != nullptr && out_base != nullptr);

        for (uint32_t j = 0; j < n_asks; ++j) {
            const auto& a = asks[j];
            if (a.slot_id >= max_slots) return -1;
            auto& run = slot_host[a.slot_id].dspark_run;
            run.cut(a.start_pos);
            uint64_t lo = std::max<uint64_t>(run.first, std::max<uint64_t>(run.end > DSPARK_WINDOW ? run.end - DSPARK_WINDOW : 0,
                                                                           a.start_pos > DSPARK_WINDOW ? a.start_pos - DSPARK_WINDOW : 0));
            uint64_t hi = std::min(a.start_pos, run.end);
            uint32_t ctx_cnt = (hi > lo) ? (uint32_t)(hi - lo) : 0u;

            h_aasks[j] = { a.slot_id * ring_stride, (uint32_t)(lo % DSPARK_WINDOW), ctx_cnt, (uint32_t)a.start_pos };
            h_masks[j] = { a.seed, a.pos0, std::max(a.temperature, 1e-6f), a.sampled };
            for (uint32_t i = 0; i < block_n; ++i) {
                h_ids[j * block_n + i]  = (i == 0) ? a.anchor : DSPARK_NOISE_TOK;
                h_pos[j * block_n + i]  = (int32_t)(a.start_pos + i);
                h_dest[j * block_n + i] = (int32_t)(a.slot_id * ring_stride + DSPARK_WINDOW + i);
            }
        }

        uint32_t ga[DSPARK_LAYERS], gm[DSPARK_LAYERS];
        for (uint32_t s = 0; s < DSPARK_LAYERS; ++s) { ga[s] = next_p2p_gen(); gm[s] = next_p2p_gen(); }
        const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);

        run_both([&](int r) {
            auto& ctx = rc[r];
            auto& peer = rc[(TP_WORLD > 1u) ? (1 - r) : 0];
            auto st = ctx.stream;
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_ids,  h_ids.data(),   R * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_pos,  h_pos.data(),   R * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_dest, h_dest.data(),  R * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(ctx.d_dspark_asks, h_aasks.data(), n_asks * sizeof(k_afd::DsparkAttnAsk), cudaMemcpyHostToDevice, st));

            sm120::embed_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(
                ctx.d_dspark_ids, ctx.embed_w, ctx.d_streams[0], ctx.d_pres[0], R, H_DIM, VOCAB_SIZE);

            for (uint32_t s = 0; s < DSPARK_LAYERS; ++s) {
                const auto& lw = ctx.dspark_stages[s];
                const int cur = s & 1;
                uint16_t* x_in  = ctx.d_streams[cur];
                float*    p_in  = ctx.d_pres[cur];
                uint16_t* x_out = ctx.d_streams[1 - cur];
                float*    p_out = ctx.d_pres[1 - cur];

                decode_hc_mix_pre_norm_quant(st, ctx, x_in, p_in, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base, lw.attn_norm,
                                             nullptr, ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_mix_a_pre, ctx.d_mix_a_post, ctx.d_mix_a_comb, R);
                if (R <= 32) {
                    sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wq_a.w, lw.wq_a.s, ctx.d_qa, Q_LORA, lw.wkv.w, lw.wkv.s, ctx.d_kv, HEAD_DIM, R, H_DIM);
                } else {
                    sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wq_a.w, lw.wq_a.s, ctx.d_qa, nullptr, R, Q_LORA, H_DIM, 1, true);
                    sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wkv.w,  lw.wkv.s,  ctx.d_kv, nullptr, R, HEAD_DIM, H_DIM, 1, true);
                }
                sm120::qnorm_quant_fp8_kernel<<<R, 256, 0, st>>>(ctx.d_qa, lw.q_norm, ctx.d_qr_q, ctx.d_qr_s, R, RMS_EPS);
                k_afd::dspark_key_scatter_kernel<<<R, 256, 0, st>>>(
                    ctx.d_kv, lw.kv_norm, ctx.d_dspark_pos, ctx.d_dspark_dest, ctx.rope_win, ctx.d_dspark_rings[s], R, RMS_EPS);

                sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.wq_b.w, lw.wq_b.s, ctx.d_q, nullptr, R, HEADS_LOCAL * HEAD_DIM, Q_LORA, 1, R > 32);
                sm120::rope_last64_kernel<<<dim3(HEADS_LOCAL, R), 32, 0, st>>>(ctx.d_q, ctx.d_dspark_pos, ctx.rope_win, R, HEADS_LOCAL, HEAD_DIM);

                k_afd::dspark_bidir_attn_kernel<<<dim3(HEADS_LOCAL, n_asks), 32 * block_n, 0, st>>>(
                    ctx.d_q, ctx.d_dspark_rings[s], ctx.d_dspark_asks, lw.sink, ctx.rope_win, ctx.d_o,
                    n_asks, block_n, HEADS_LOCAL, DSPARK_WINDOW, attn_scale);

                // Grouped act_quant of d_o -> wo_a -> ungroup -> wo_b -> P2P AR + HC_Post
                uint32_t ob_n = (R * HEADS_LOCAL * HEAD_DIM) >> 5;
                sm120::act_quant_grouped_woa_kernel<<<(ob_n + 7) / 8, 256, 0, st>>>(ctx.d_o, ctx.d_oq_q, ctx.d_oq_s, R, O_GROUPS_L, 4096);
                sm120::launch_fp8_linear(st, ctx.d_oq_q, ctx.d_oq_s, lw.wo_a.w, lw.wo_a.s, ctx.d_oa, nullptr, R, O_LORA, 4096, O_GROUPS_L, R > 32);
                uint32_t blks2 = (R * O_GROUPS_L * O_LORA) >> 5;
                sm120::act_quant_ungroup_wob<<<(blks2 + 63) / 64, 256, 0, st>>>(ctx.d_oa, ctx.d_q_fp8, ctx.d_s_fp8, R, O_GROUPS_L, O_LORA);
                sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.wo_b.w, lw.wo_b.s, nullptr, ctx.d_p2p_my[0], R, H_DIM, O_GROUPS_L * O_LORA, 1, R > 32);
                decode_p2p_ar_hc_post(r, 100 + 2 * s, ga[s], ctx.d_p2p_my[0], peer.d_p2p_rx[0], ctx.d_p2p_rx[0],
                                      x_in, ctx.d_mix_a_post, ctx.d_mix_a_comb, ctx.d_x1, R);

                // FFN (128 experts, top-3!) + Shared + P2P AR + HC_Post
                decode_hc_mix_pre_norm_quant(st, ctx, ctx.d_x1, ctx.d_mix_a_pre, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base, lw.ffn_norm,
                                             ctx.d_hn, ctx.d_q_fp8, ctx.d_s_fp8, p_out, ctx.d_mix_f_post, ctx.d_mix_f_comb, R);
                if (R <= 32) {
                    const int sk = sm120::dispatch_bf16_decode_sk_partial(st, ctx.d_hn, lw.gate_w, ctx.d_bf16_sk, R, DSPARK_EXPERTS, H_DIM);
                    k_afd::dspark_router_top3_kernel<<<R, 128, 0, st>>>(ctx.d_bf16_sk, lw.gate_b, reinterpret_cast<uint32_t*>(ctx.d_picks), ctx.d_wts, R, static_cast<uint32_t>(sk), ROUTED_SCALE);
                } else {
                    sm120::launch_bf16_linear(st, ctx.d_hn, lw.gate_w, nullptr, ctx.d_gate_logits, R, DSPARK_EXPERTS, H_DIM, true);
                    k_afd::dspark_router_top3_kernel<<<R, 128, 0, st>>>(ctx.d_gate_logits, lw.gate_b, reinterpret_cast<uint32_t*>(ctx.d_picks), ctx.d_wts, R, 1u, ROUTED_SCALE);
                }
                k_afd::dspark_moe_plan_kernel<<<1, 128, 0, st>>>(
                    reinterpret_cast<uint32_t*>(ctx.d_picks), ctx.d_wts, (int)(R * DSPARK_TOPK),
                    ctx.d_off, ctx.d_erow, ctx.d_ewt, ctx.d_active_e, ctx.d_nactive, ctx.d_ek);

                uint32_t max_act = std::min<uint32_t>(R * DSPARK_TOPK, DSPARK_EXPERTS);
                sm120::moe_gu_decode_u4_128b<2><<<dim3(EXP_W_LOCAL / 32, max_act), 128, 0, st>>>(
                    ctx.d_q_fp8, ctx.d_s_fp8, ctx.d_off, ctx.d_erow, ctx.d_active_e, ctx.d_nactive, lw.experts_pack, ctx.d_q2, ctx.d_s2,
                    exp_layout, (uint32_t)spec.act_mode, spec.act_limit);
                sm120::moe_down_decode_u4_128b<<<dim3(H_DIM / 64, max_act), 128, 0, st>>>(
                    ctx.d_q2, ctx.d_s2, ctx.d_off, ctx.d_erow, ctx.d_ek, ctx.d_ewt, ctx.d_active_e, ctx.d_nactive, lw.experts_pack, ctx.d_eout_dec,
                    exp_layout, (int)TOPK);

                if (R <= 32) {
                    sm120::launch_fp8_dual_decode(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.shared_w1.w, lw.shared_w1.s, ctx.d_sg, EXP_W_LOCAL, lw.shared_w3.w, lw.shared_w3.s, ctx.d_su, EXP_W_LOCAL, R, H_DIM);
                } else {
                    sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.shared_w1.w, lw.shared_w1.s, ctx.d_sg, nullptr, R, EXP_W_LOCAL, H_DIM, 1, true);
                    sm120::launch_fp8_linear(st, ctx.d_q_fp8, ctx.d_s_fp8, lw.shared_w3.w, lw.shared_w3.s, ctx.d_su, nullptr, R, EXP_W_LOCAL, H_DIM, 1, true);
                }
                uint32_t sblks = (R * EXP_W_LOCAL) >> 5;
                sm120::swiglu_quant_fp8_kernel<<<(sblks + 7) / 8, 256, 0, st>>>(ctx.d_sg, ctx.d_su, ctx.d_qr_q, ctx.d_qr_s, R, EXP_W_LOCAL, 10.0f);
                sm120::launch_fp8_linear(st, ctx.d_qr_q, ctx.d_qr_s, lw.shared_w2.w, lw.shared_w2.s, nullptr, ctx.d_sout_f32, R, H_DIM, EXP_W_LOCAL, 1, R > 32);

                k_afd::dspark_moe_combine_top3_kernel<<<((size_t)R * H_DIM + 255) / 256, 256, 0, st>>>(ctx.d_eout_dec, ctx.d_sout_f32, ctx.d_p2p_my[1], R, H_DIM);
                decode_p2p_ar_hc_post(r, 100 + 2 * s + 1, gm[s], ctx.d_p2p_my[1], peer.d_p2p_rx[1], ctx.d_p2p_rx[1],
                                      ctx.d_x1, ctx.d_mix_f_post, ctx.d_mix_f_comb, x_out, R);
            }

            // Final DSpark norm + TP2 vocab-sharded head -> gather into GPU0's d_logits_full[R, 129280]!
            const int last = DSPARK_LAYERS & 1; // 3 -> 1
            sm120::hc_pre_kernel<<<dim3((H_DIM + 255) / 256, R), 256, 0, st>>>(ctx.d_streams[last], ctx.d_pres[last], ctx.d_hf, R, H_DIM);
            sm120::rmsnorm_kernel<<<R, 256, 0, st>>>(ctx.d_hf, ctx.dspark_norm, ctx.d_hfn, R, H_DIM, RMS_EPS);
            if (R <= 32u) {
                k_afd::dispatch_bf16_lm_head_decode(
                    st, ctx.d_hfn, ctx.head_w_local, ctx.d_logits_local, R, VOCAB_LOCAL, H_DIM, VOCAB_LOCAL);
            } else {
                sm120::launch_bf16_linear(
                    st, ctx.d_hfn, ctx.head_w_local, nullptr, ctx.d_logits_local,
                    (int)R, (int)VOCAB_LOCAL, (int)H_DIM, R > 32u, nullptr);
            }
#ifndef HYBRIDAFD_NO_NCCL
            if (multi_host) {
                if (r == 0) {
                    NCCL_CHECK(ncclGroupStart());
                    NCCL_CHECK(ncclRecv(ctx.d_logits_peer, (size_t)R * VOCAB_LOCAL, ncclFloat32, 1, ctx.comm, st));
                    NCCL_CHECK(ncclGroupEnd());
                } else {
                    NCCL_CHECK(ncclGroupStart());
                    NCCL_CHECK(ncclSend(ctx.d_logits_local, (size_t)R * VOCAB_LOCAL, ncclFloat32, 0, ctx.comm, st));
                    NCCL_CHECK(ncclGroupEnd());
                }
            }
#endif
            CUDA_CHECK(cudaStreamSynchronize(st));
        });
        if (multi_host && my_rank == 1) {
            return 0;
        }

        // Gather logits into GPU0 d_logits_full[R, VOCAB_SIZE]
        CUDA_CHECK(cudaSetDevice(0));
        auto st0 = rc[0].stream;
        CUDA_CHECK(cudaMemcpy2DAsync(rc[0].d_logits_full, VOCAB_SIZE * 4, rc[0].d_logits_local, VOCAB_LOCAL * 4, VOCAB_LOCAL * 4, R, cudaMemcpyDeviceToDevice, st0));
        if (TP_WORLD > 1u) {
            const float* r1_src = multi_host ? rc[0].d_logits_peer : rc[1].d_logits_local;
            CUDA_CHECK(cudaMemcpy2DAsync(rc[0].d_logits_full + VOCAB_LOCAL, VOCAB_SIZE * 4, r1_src, VOCAB_LOCAL * 4, VOCAB_LOCAL * 4, R, cudaMemcpyDeviceToDevice, st0));
        }

        // Exact GPU Markov Chain on GPU0 (1:1 port of markov.metal!)
        bool any_gpu_markov = false, any_hid_only = false;
        for (uint32_t j = 0; j < n_asks; ++j) {
            if (asks[j].need_cands == 2u) any_hid_only = true;
            else                          any_gpu_markov = true;
        }
        CUDA_CHECK(cudaMemcpyAsync(rc[0].d_mk_asks, h_masks.data(), n_asks * sizeof(k_afd::MarkovAskDev), cudaMemcpyHostToDevice, st0));
        k_afd::markov_hid_kernel<<<R, 256, 0, st0>>>(rc[0].d_hf, rc[0].d_conf_w, rc[0].d_mk_hid, R, H_DIM);
        if (any_gpu_markov) {
            for (uint32_t step = 0; step < block_n; ++step) {
                k_afd::markov_z_r256_kernel<<<dim3(256, n_asks), 256, 0, st0>>>(
                    rc[0].d_logits_full, rc[0].d_markov_w1, rc[0].d_markov_w2,
                    rc[0].d_dspark_ids, rc[0].d_mk_drafts,
                    rc[0].d_mk_ps, rc[0].d_mk_pz, rc[0].d_mk_pid,
                    rc[0].d_mk_asks, VOCAB_SIZE, block_n, step, 256u);
                k_afd::markov_pick_r256_kernel<<<n_asks, 32, 0, st0>>>(
                    rc[0].d_mk_ps, rc[0].d_mk_pz, rc[0].d_mk_pid,
                    rc[0].d_markov_w1, rc[0].d_conf_w, rc[0].d_mk_hid,
                    rc[0].d_dspark_ids, rc[0].d_mk_drafts, rc[0].d_mk_conf,
                    H_DIM, block_n, step, 256u);
            }
            CUDA_CHECK(cudaMemcpyAsync(out_drafts, rc[0].d_mk_drafts, R * 4, cudaMemcpyDeviceToHost, st0));
            CUDA_CHECK(cudaMemcpyAsync(out_conf,   rc[0].d_mk_conf,   R * 4, cudaMemcpyDeviceToHost, st0));
        }
        std::vector<float> h_mk_hid;
        if (any_hid_only) {
            h_mk_hid.resize(R);
            CUDA_CHECK(cudaMemcpyAsync(h_mk_hid.data(), rc[0].d_mk_hid, R * 4, cudaMemcpyDeviceToHost, st0));
        }

        if (any_cands) {
            k_afd::topk64_logits_kernel<<<R, 256, 0, st0>>>(rc[0].d_logits_full, rc[0].d_mk_cand, rc[0].d_mk_base, R, VOCAB_SIZE);
            CUDA_CHECK(cudaMemcpyAsync(out_cand, rc[0].d_mk_cand, (size_t)R * AFD_API_DSPARK_CAND * 4, cudaMemcpyDeviceToHost, st0));
            CUDA_CHECK(cudaMemcpyAsync(out_base, rc[0].d_mk_base, (size_t)R * AFD_API_DSPARK_CAND * 4, cudaMemcpyDeviceToHost, st0));
        }
        CUDA_CHECK(cudaStreamSynchronize(st0));
        if (any_hid_only) {
            for (uint32_t j = 0; j < n_asks; ++j) {
                if (asks[j].need_cands == 2u) {
                    memcpy(out_conf + (size_t)j * block_n, h_mk_hid.data() + (size_t)j * block_n, block_n * sizeof(float));
                }
            }
        }
        st_us_dspark.fetch_add((afd_now_ns() - t0) / 1000ULL, std::memory_order_relaxed);
        return 0;
    }

    int get_health(AfdHealthInfo* out) {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));
        out->ok = 1;
        out->local_layers = K;
        out->max_slots = max_slots;
        out->max_context = max_context;
        out->transport = cfg.transport;
        out->pingpong = cfg.pingpong;
        out->intra_pingpong = cfg.intra_pingpong;
        out->active_snapshots = (uint32_t)prefix_lru.size();
        if (multi_host && my_rank == 0) {
            std::unique_lock<std::mutex> lk(tp2_ctrl_mu, std::try_to_lock);
            if (lk.owns_lock()) {
                sync_r1_health_locked();
            }
        }
        for (uint32_t r = 0; r < TP_WORLD; ++r) {
            if (multi_host && r == 1u) {
                out->gpu_alloc_bytes[1]      = r1_alloc_bytes.load(std::memory_order_relaxed);
                out->gpu_vram_used_bytes[1]  = r1_vram_used.load(std::memory_order_relaxed);
                out->gpu_vram_peak_bytes[1]  = r1_vram_peak.load(std::memory_order_relaxed);
                out->gpu_vram_total_bytes[1] = r1_vram_total.load(std::memory_order_relaxed);
            } else {
                out->gpu_alloc_bytes[r]      = rc[r].alloc_bytes;
                out->gpu_vram_used_bytes[r]  = rc[r].last_vram_used;
                out->gpu_vram_peak_bytes[r]  = rc[r].peak_vram_used;
                out->gpu_vram_total_bytes[r] = rc[r].vram_total;
            }
        }
        out->host_rss_bytes = read_proc_kb("VmRSS:");
        out->host_hwm_bytes = read_proc_kb("VmHWM:");
        out->engram_bytes   = engram.total_engram_bytes;
        out->snapshot_bytes = prefix_bytes_used + prefix_mirror.capacity();

        // Lock-free snapshot from initial Mac handshake (zero shared-socket traffic mid-decode;
        // live Mac telemetry is polled independently on Mac's dedicated AFD_OP_HEALTH socket).
        const AfdHealthResp& mh = mac.cached_health;
        out->mac_worker_pid          = mh.worker_pid;
        out->mac_start_layer         = mh.start_layer;
        out->mac_simulate_256gb      = mh.simulate_256gb;
        out->mac_metal_active_bytes  = mh.metal_active_bytes;
        out->mac_metal_peak_bytes    = mh.metal_peak_bytes;
        out->mac_metal_limit_bytes   = mh.metal_limit_bytes;
        out->mac_phys_cur_bytes      = mh.phys_cur_bytes;
        out->mac_phys_peak_bytes     = mh.phys_peak_bytes;
        out->mac_reserve_overflows   = mh.reserve_overflows;
        out->mac_max_mid_pass_growth = mh.max_mid_pass_growth;

        out->window_calls         = st_window_calls.load(std::memory_order_relaxed);
        out->window_rows          = st_window_rows.load(std::memory_order_relaxed);
        for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
            out->window_row_buckets[b] = st_window_row_buckets[b].load(std::memory_order_relaxed);
        }
        out->pingpong_calls       = st_pingpong_calls.load(std::memory_order_relaxed);
        out->prefill_calls        = st_prefill_calls.load(std::memory_order_relaxed);
        out->dspark_calls         = st_dspark_calls.load(std::memory_order_relaxed);
        out->us_engram            = st_us_engram.load(std::memory_order_relaxed);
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
        out->us_prefill_lower     = st_us_prefill_lower.load(std::memory_order_relaxed);
        out->us_prefill_upper_rtx = st_us_prefill_upper_rtx.load(std::memory_order_relaxed);
        out->us_prefill_mac_rpc   = st_us_prefill_mac_rpc.load(std::memory_order_relaxed);
        out->wire_bytes_tx        = mac.total_tx_bytes.load(std::memory_order_relaxed);
        out->wire_bytes_rx        = mac.total_rx_bytes.load(std::memory_order_relaxed);
        out->fp8_wire_calls       = mac.total_fp8_wire_calls.load(std::memory_order_relaxed);
        const uint64_t serial_upper = out->us_rtx_upper_only + out->us_coord_shared_expert + out->us_mac_wall;
        out->us_overlap_saved     = (serial_upper > out->us_upper_total) ? (serial_upper - out->us_upper_total) : 0ULL;
        out->overlap_hidden_ratio = (out->us_mac_wall > 0ULL)
            ? std::min(1.0, (double)out->us_overlap_saved / (double)out->us_mac_wall) : 0.0;
        return 0;
    }

    int get_model_dims(AfdModelDims* out) const {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));
        out->layers            = NUM_LAYERS;
        out->hidden            = H_DIM;
        out->heads             = HEADS_FULL;
        out->kv_heads          = spec.kv_heads;
        out->head_dim          = HEAD_DIM;
        out->q_lora            = Q_LORA;
        out->kv_lora           = spec.kv_lora;
        out->moe_inter         = EXP_W_FULL;
        out->experts           = N_EXPERTS;
        out->topk              = TOPK;
        out->vocab             = VOCAB_SIZE;
        out->dense_layers      = spec.dense_layers;
        out->fp4_mode          = spec.fp4_mode;
        out->fp8_wire_min_rows = AFD_FP8_WIRE_MIN_ROWS;
        return 0;
    }

    void reset_stats() {
        st_window_calls = 0; st_window_rows = 0; st_pingpong_calls = 0;
        for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
            st_window_row_buckets[b].store(0, std::memory_order_relaxed);
        }
        st_prefill_calls = 0; st_dspark_calls = 0;
        st_us_engram = 0; st_us_l0_to_k = 0; st_us_upper_total = 0;
        st_us_rtx_upper_only = 0; st_us_coord_shared_expert = 0; st_us_lm_head = 0; st_us_dspark = 0;
        st_us_prefill_lower = 0; st_us_prefill_upper_rtx = 0; st_us_prefill_mac_rpc = 0;
        // Zero coordinator-local and client-side wire atomics without touching active decode sockets
        // from the HTTP sidecar thread (avoids racing send_moe/recv_moe on tcp_fd[0]).
        mac.total_mac_gpu_us.store(0, std::memory_order_relaxed);
        mac.total_mac_wall_us.store(0, std::memory_order_relaxed);
        mac.total_wire_rtt_us.store(0, std::memory_order_relaxed);
        mac.total_recv_blocked_us.store(0, std::memory_order_relaxed);
        mac.total_tx_bytes.store(0, std::memory_order_relaxed);
        mac.total_rx_bytes.store(0, std::memory_order_relaxed);
        mac.total_fp8_wire_calls.store(0, std::memory_order_relaxed);
    }

    void run_rank1_daemon_loop() {
        fprintf(stderr, "[tp-rank1] READY and waiting for Rank 0 RPCs!\n");
        while (true) {
            uint32_t op = 0;
            tp2_ctrl.recv_pod_idle_aware(op);
            if (op == TP2_OP_SHUTDOWN) {
                rc[1].update_peak_vram();
                fprintf(stderr, "[tp-rank1] received SHUTDOWN, exiting cleanly (peak_vram=%.2f GiB, last_used=%.2f / %.2f GiB).\n",
                        rc[1].peak_vram_used / double(1ULL << 30),
                        rc[1].last_vram_used / double(1ULL << 30),
                        rc[1].vram_total / double(1ULL << 30));
                return;
            } else if (op == TP2_OP_HEALTH_SYNC) {
                rc[1].update_peak_vram();
                R1Mem m{ rc[1].alloc_bytes, rc[1].last_vram_used, rc[1].peak_vram_used, rc[1].vram_total };
                tp2_ctrl.send_pod(m);
            } else if (op == TP2_OP_PREFILL) {
                uint32_t slot_id = 0, total_len = 0;
                tp2_ctrl.recv_pod(slot_id);
                tp2_ctrl.recv_pod(total_len);
                if (slot_id >= max_slots || total_len > max_context)
                    throw std::runtime_error("Tp2Ctrl invalid PREFILL bounds");
                std::vector<uint32_t> ids(total_len);
                tp2_ctrl.recv_all(ids.data(), (size_t)total_len * sizeof(uint32_t));
                prefill(slot_id, ids.data(), total_len, nullptr, nullptr, nullptr);
            } else if (op == TP2_OP_PREFILL_MANY) {
                uint32_t n_prompts = 0;
                tp2_ctrl.recv_pod(n_prompts);
                if (n_prompts > max_slots)
                    throw std::runtime_error("Tp2Ctrl invalid PREFILL_MANY count");
                std::vector<uint32_t> slot_ids(n_prompts), lens(n_prompts);
                tp2_ctrl.recv_all(slot_ids.data(), n_prompts * sizeof(uint32_t));
                tp2_ctrl.recv_all(lens.data(), n_prompts * sizeof(uint32_t));
                std::vector<std::vector<uint32_t>> bufs(n_prompts);
                std::vector<const uint32_t*> ptrs(n_prompts);
                for (uint32_t i = 0; i < n_prompts; ++i) {
                    if (slot_ids[i] >= max_slots || lens[i] > max_context)
                        throw std::runtime_error("Tp2Ctrl invalid PREFILL_MANY prompt bounds");
                    bufs[i].resize(lens[i]);
                    tp2_ctrl.recv_all(bufs[i].data(), (size_t)lens[i] * sizeof(uint32_t));
                    ptrs[i] = bufs[i].data();
                }
                prefill_many(slot_ids.data(), ptrs.data(), lens.data(), n_prompts, nullptr);
            } else if (op == TP2_OP_WINDOW) {
                uint32_t n_segs = 0;
                tp2_ctrl.recv_pod(n_segs);
                if (n_segs > AFD_API_MAX_SLOTS)
                    throw std::runtime_error("Tp2Ctrl invalid WINDOW segment count");
                struct SegWire {
                    uint32_t slot_id, pos_start, n_tokens, rewind_base, rewind_kept, lookback_len;
                    uint32_t lookback[3];
                };
                std::vector<AfdSegIn> segs(n_segs);
                std::vector<std::vector<uint32_t>> tok_bufs(n_segs);
                for (uint32_t i = 0; i < n_segs; ++i) {
                    SegWire sw{};
                    tp2_ctrl.recv_pod(sw);
                    if (sw.slot_id >= max_slots || sw.n_tokens > 4096 || sw.lookback_len > 3)
                        throw std::runtime_error("Tp2Ctrl invalid WINDOW segment bounds");
                    tok_bufs[i].resize(sw.n_tokens);
                    tp2_ctrl.recv_all(tok_bufs[i].data(), (size_t)sw.n_tokens * sizeof(uint32_t));
                    segs[i].slot_id = sw.slot_id;
                    segs[i].pos_start = sw.pos_start;
                    segs[i].n_tokens = sw.n_tokens;
                    segs[i].rewind_base = sw.rewind_base;
                    segs[i].rewind_kept = sw.rewind_kept;
                    segs[i].lookback_len = sw.lookback_len;
                    segs[i].lookback[0] = sw.lookback[0];
                    segs[i].lookback[1] = sw.lookback[1];
                    segs[i].lookback[2] = sw.lookback[2];
                    segs[i].tokens = tok_bufs[i].data();
                }
                window_impl(segs.data(), n_segs, nullptr, false);
            } else if (op == TP2_OP_SLOT_KEEP) {
                uint32_t slot_id = 0, base_pos = 0, kept_count = 0;
                tp2_ctrl.recv_pod(slot_id);
                tp2_ctrl.recv_pod(base_pos);
                tp2_ctrl.recv_pod(kept_count);
                slot_keep(slot_id, base_pos, kept_count);
            } else if (op == TP2_OP_SLOT_RELEASE) {
                uint32_t slot_id = 0;
                tp2_ctrl.recv_pod(slot_id);
                slot_release(slot_id);
            } else if (op == TP2_OP_DSPARK_INGEST) {
                uint32_t slot_id = 0, keep = 0;
                uint64_t p0 = 0;
                tp2_ctrl.recv_pod(slot_id);
                tp2_ctrl.recv_pod(p0);
                tp2_ctrl.recv_pod(keep);
                if (slot_id >= max_slots || keep > 4096)
                    throw std::runtime_error("Tp2Ctrl invalid DSPARK_INGEST bounds");
                std::vector<uint16_t> taps((size_t)keep * 3 * H_DIM);
                tp2_ctrl.recv_all(taps.data(), taps.size() * sizeof(uint16_t));
                dspark_ingest_raw(slot_id, p0, keep, taps.data());
            } else if (op == TP2_OP_DSPARK_PROPOSE) {
                uint32_t n_asks = 0, block_n = 0;
                tp2_ctrl.recv_pod(n_asks);
                tp2_ctrl.recv_pod(block_n);
                if (n_asks > AFD_API_MAX_SLOTS || block_n > 32)
                    throw std::runtime_error("Tp2Ctrl invalid DSPARK_PROPOSE bounds");
                std::vector<AfdDsparkAsk> asks(n_asks);
                tp2_ctrl.recv_all(asks.data(), (size_t)n_asks * sizeof(AfdDsparkAsk));
                dspark_propose_batch(asks.data(), n_asks, block_n, nullptr, nullptr, nullptr, nullptr);
            } else if (op == TP2_OP_DSPARK_RESET) {
                uint32_t slot_id = 0;
                tp2_ctrl.recv_pod(slot_id);
                dspark_reset(slot_id);
            } else if (op == TP2_OP_SET_OPTS) {
                int32_t tr = 0, pp = 0, ipp = 0;
                tp2_ctrl.recv_pod(tr);
                tp2_ctrl.recv_pod(pp);
                tp2_ctrl.recv_pod(ipp);
                if (pp == 0 || pp == 1) cfg.pingpong = (uint32_t)pp;
                if (ipp == 0 || ipp == 1) cfg.intra_pingpong = (uint32_t)ipp;
            } else {
                throw std::runtime_error("Unknown Tp2Op: " + std::to_string(op));
            }
        }
    }
};

// ============================================================================
// C ABI Exports
// ============================================================================
extern "C" {

void* afd_init(const AfdConfig* cfg) {
    HybridAfdEngine* eng = nullptr;
    try {
        eng = new HybridAfdEngine();
        eng->init(*cfg);
        return eng;
    } catch (const std::exception& e) {
        delete eng;
        fprintf(stderr, "[afd_init] FATAL: %s\n", e.what());
        return nullptr;
    } catch (...) {
        delete eng;
        fprintf(stderr, "[afd_init] FATAL: unknown exception\n");
        return nullptr;
    }
}

void afd_shutdown(void* handle) {
    if (!handle) return;
    try { delete static_cast<HybridAfdEngine*>(handle); } catch (...) {}
}

int afd_prefill(void* handle, uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->prefill(slot_id, ids, total_len, out_resumed_len, out_taps_rows, out_last_logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_prefill] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_prefill_vision(void* handle, uint32_t slot_id, const uint32_t* ids, uint32_t total_len,
                       const AfdImageIn* images, uint32_t n_images,
                       uint32_t* out_resumed_len, uint32_t* out_taps_rows, float* out_last_logits) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->prefill_vision(
            slot_id, ids, total_len, images, n_images, out_resumed_len, out_taps_rows, out_last_logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_prefill_vision] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_has_vision(void* handle) {
    if (!handle) return 0;
    return static_cast<HybridAfdEngine*>(handle)->vis_tower.loaded ? 1 : 0;
}

int afd_prefill_many(void* handle, const uint32_t* slot_ids, const uint32_t* const* ids_ptrs,
                     const uint32_t* lens, uint32_t n_prompts, float* out_last_logits) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->prefill_many(slot_ids, ids_ptrs, lens, n_prompts, out_last_logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_prefill_many] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_window(void* handle, const AfdSegIn* segs, uint32_t n_segs, float* out_logits) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->window(segs, n_segs, out_logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_window] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_slot_keep(void* handle, uint32_t slot_id, uint32_t base_pos, uint32_t kept_count) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->slot_keep(slot_id, base_pos, kept_count);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_slot_keep] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_slot_release(void* handle, uint32_t slot_id) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->slot_release(slot_id);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_slot_release] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_dspark_ingest(void* handle, uint32_t slot_id, uint64_t start_pos, uint32_t row_offset, uint32_t n_rows, int from_prefill) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->dspark_ingest(slot_id, start_pos, row_offset, n_rows, from_prefill);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_dspark_ingest] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_dspark_propose(void* handle, const AfdDsparkAsk* asks, uint32_t n_asks, uint32_t block_n,
                       uint32_t* out_drafts, float* out_conf, int32_t* out_cand, float* out_base) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->dspark_propose(asks, n_asks, block_n, out_drafts, out_conf, out_cand, out_base);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_dspark_propose] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

void afd_dspark_reset(void* handle, uint32_t slot_id) {
    if (!handle) return;
    try {
        static_cast<HybridAfdEngine*>(handle)->dspark_reset(slot_id);
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_dspark_reset] ERROR: %s\n", e.what());
    } catch (...) {}
}

const uint16_t* afd_dspark_markov_w1(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<HybridAfdEngine*>(handle)->h_markov_w1;
    return v.empty() ? nullptr : v.data();
}

const uint16_t* afd_dspark_markov_w2(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<HybridAfdEngine*>(handle)->h_markov_w2;
    return v.empty() ? nullptr : v.data();
}

const float* afd_dspark_conf_w(void* handle) {
    if (!handle) return nullptr;
    auto& v = static_cast<HybridAfdEngine*>(handle)->h_conf_w;
    return v.empty() ? nullptr : v.data();
}

int afd_health(void* handle, AfdHealthInfo* out) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->get_health(out);
    } catch (...) {
        return -2;
    }
}

int afd_get_model_dims(void* handle, AfdModelDims* out) {
    if (!handle) return -1;
    try {
        return static_cast<HybridAfdEngine*>(handle)->get_model_dims(out);
    } catch (...) {
        return -2;
    }
}

void afd_reset_stats(void* handle) {
    if (!handle) return;
    try {
        static_cast<HybridAfdEngine*>(handle)->reset_stats();
    } catch (...) {}
}

int afd_set_runtime_opts(void* handle, int transport, int pingpong, int intra_pingpong) {
    if (!handle) return -1;
    try {
        auto* eng = static_cast<HybridAfdEngine*>(handle);
        if (eng->multi_host && eng->my_rank == 0) {
            std::lock_guard<std::mutex> lk(eng->tp2_ctrl_mu);
            uint32_t op = TP2_OP_SET_OPTS;
            int32_t tr = transport, pp = pingpong, ipp = intra_pingpong;
            eng->tp2_ctrl.send_pod(op);
            eng->tp2_ctrl.send_pod(tr);
            eng->tp2_ctrl.send_pod(pp);
            eng->tp2_ctrl.send_pod(ipp);
        }
        if (transport == 0 || transport == 1) {
            eng->cfg.transport = (uint16_t)transport;
            eng->mac.transport = (uint16_t)transport;
        }
        if (pingpong == 0 || pingpong == 1) eng->cfg.pingpong = (uint32_t)pingpong;
        if (intra_pingpong == 0 || intra_pingpong == 1) eng->cfg.intra_pingpong = (uint32_t)intra_pingpong;
        fprintf(stderr, "[afd_engine] runtime opts updated: transport=%s pingpong=%u intra_pp=%u\n",
                "tcp", eng->cfg.pingpong, eng->cfg.intra_pingpong);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[afd_set_runtime_opts] ERROR: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}

int afd_run_rank1_daemon(const AfdConfig* cfg) {
    try {
        HybridAfdEngine eng;
        eng.init(*cfg);
        eng.run_rank1_daemon_loop();
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[tp-rank1] FATAL: %s\n", e.what());
        return 1;
    } catch (...) {
        fprintf(stderr, "[tp-rank1] FATAL: unknown exception\n");
        return 1;
    }
}

} // extern "C"
