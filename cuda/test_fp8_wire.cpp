// SPDX-License-Identifier: Apache-2.0
// Standalone C++17 unit test for Opt 1: Prefill-Only FP8 E4M3FN Wire Compression
// Verifies:
//   1. Exact OCP FP8 E4M3FN round-trip accuracy bounds (max_rel_err <= 6.5%, zero NaN/Inf)
//   2. Edge cases: all-zero rows, subnormals, extreme dynamic range, NaN/Inf sanitization
//   3. Protocol contract: AFD_FLAG_FP8_WIRE strictly forbidden for decode (n_rows <= 32),
//      allowed for prefill (n_rows >= 33), wire volume reduction ~2.0x vs BF16
//   4. Backward-compatibility when AFD_FLAG_FP8_WIRE is off
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// GCC 13 -Wextra flags `enum : 0u` inside afd_client.h under -Werror; keep
// afd_client.h untouched here to preserve locked kernel fingerprints.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#endif
#include "afd_client.h"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "afd_engine_api.h"
#include "afd_model_spec.h"

static void test_protocol_contract() {
    // Decode rows (1..32) must NEVER allow AFD_FLAG_FP8_WIRE
    for (uint32_t r = 0; r <= 32; ++r) {
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_FP8_WIRE) == 0);
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_PREFILL | AFD_FLAG_FP8_WIRE) == 0);
    }
    // Prefill rows (>= 33) allow AFD_FLAG_FP8_WIRE ONLY when flag is set
    for (uint32_t r : {33u, 64u, 256u, 1024u, 2688u}) {
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_NONE) == 0);
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_PREFILL) == 0);
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_FP8_WIRE) == 1);
        assert(afd_wire_fp8_allowed(r, AFD_FLAG_PREFILL | AFD_FLAG_FP8_WIRE) == 1);
    }
    // Wire volume reduction >= 1.99x across arbitrary hidden dims
    for (uint32_t hidden : {4096u, 5120u, 6144u, 7168u}) {
        size_t bf16_b = afd_wire_bf16_bytes(256, hidden);
        size_t fp8_b  = afd_wire_fp8_bytes(256, hidden);
        double ratio = static_cast<double>(bf16_b) / static_cast<double>(fp8_b);
        assert(ratio >= 1.99 && ratio <= 2.00);
    }
    // Struct sizes & exact field offsets (H9 regression guard!)
    assert(sizeof(AfdWireHdr) == 16);
    assert(offsetof(AfdWireHdr, magic) == 0);
    assert(offsetof(AfdWireHdr, op) == 4);
    assert(offsetof(AfdWireHdr, flags) == 6);
    assert(offsetof(AfdWireHdr, seq_id) == 8);
    assert(offsetof(AfdWireHdr, payload_len) == 12);

    assert(sizeof(AfdMoeReqMeta) == 8);
    assert(offsetof(AfdMoeReqMeta, layer_id) == 0);
    assert(offsetof(AfdMoeReqMeta, mb_id) == 2);
    assert(offsetof(AfdMoeReqMeta, n_rows) == 4);

    assert(sizeof(AfdMoeRespMeta) == 20);
    assert(offsetof(AfdMoeRespMeta, layer_id) == 0);
    assert(offsetof(AfdMoeRespMeta, mb_id) == 2);
    assert(offsetof(AfdMoeRespMeta, n_rows) == 4);
    assert(offsetof(AfdMoeRespMeta, status) == 8);
    assert(offsetof(AfdMoeRespMeta, mac_gpu_us) == 12);
    assert(offsetof(AfdMoeRespMeta, mac_wall_us) == 16);

    assert(sizeof(AfdHealthResp) == 144);

    assert(sizeof(AfdModelInfoResp) == 32);
    assert(sizeof(AfdExpertContractResp) == 112);
    assert(offsetof(AfdExpertContractResp, mask_lo) == 32);
    assert(offsetof(AfdExpertContractResp, tokenizer_sha256) == 48);
    assert(offsetof(AfdExpertContractResp, routers_sha256) == 80);
    assert(AFD_OP_EXPERT_CONTRACT == 11 && AFD_CAP_EXPERT_CONTRACT == (1u << 9));
    assert(offsetof(AfdModelInfoResp, hidden_dim) == 0);
    assert(offsetof(AfdModelInfoResp, inter_dim) == 4);
    assert(offsetof(AfdModelInfoResp, num_experts) == 8);
    assert(offsetof(AfdModelInfoResp, topk) == 12);
    assert(offsetof(AfdModelInfoResp, total_layers) == 16);
    assert(offsetof(AfdModelInfoResp, fp4_mode) == 20);
    assert(offsetof(AfdModelInfoResp, cap_flags) == 24);
    assert(offsetof(AfdModelInfoResp, wire_version) == 28);

    // Deterministic binary serialization round-trip check
    AfdModelInfoResp sample{ 1024u, 2688u, 512u, 22u, 88u, 1u, 0x0Fu, AFD_PROTO_VERSION };
    uint32_t words[8] = {};
    memcpy(words, &sample, sizeof(sample));
    assert(words[0] == 1024u);
    assert(words[1] == 2688u);
    assert(words[2] == 512u);
    assert(words[3] == 22u);
    assert(words[4] == 88u);
    assert(words[5] == 1u);
    assert(words[6] == 0x0Fu);
    assert(words[7] == AFD_PROTO_VERSION);
    printf("[PASS] protocol_contract (decode<=32 BF16-only, prefill>=33 FP8 2.0x, health=144B, ModelInfoResp offsets exact)\n");
}

static void test_fp8_e4m3_codec_exhaustive() {
    // Every non-NaN 8-bit code decodes to a finite value, and re-encodes identically
    for (int c = 0; c < 256; ++c) {
        uint8_t code = static_cast<uint8_t>(c);
        float v = afd_fp8_wire::e4m3_to_f32(code);
        assert(std::isfinite(v));
        if ((code & 0x7Fu) == 0x7Fu) {
            assert(v == 0.0f); // NaN sanitized to 0
            continue;
        }
        uint8_t re = afd_fp8_wire::f32_to_e4m3(v);
        if ((code & 0x7Fu) == 0u) {
            assert(re == 0u); // -0 canonicalizes to +0
        } else {
            assert(re == code);
        }
    }
    // Encoder must NEVER emit 0x7F or 0xFF for any input including NaN/Inf/huge
    const float specials[] = {
        0.0f, -0.0f, 1e-38f, -1e-38f, 448.0f, -448.0f, 1e6f, -1e6f,
        INFINITY, -INFINITY, NAN, -NAN
    };
    for (float x : specials) {
        uint8_t q = afd_fp8_wire::f32_to_e4m3(x);
        assert((q & 0x7Fu) != 0x7Fu);
        float d = afd_fp8_wire::e4m3_to_f32(q);
        assert(std::isfinite(d));
    }
    printf("[PASS] fp8_e4m3_codec_exhaustive (256 codes exact, zero NaN/Inf)\n");
}

static void test_row_roundtrip_accuracy() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    const uint32_t rows = 64;
    const uint32_t hidden = 6144;
    std::vector<uint16_t> src(rows * hidden);
    std::vector<float> scales(rows);
    std::vector<uint8_t> fp8(rows * hidden);
    std::vector<uint16_t> dst(rows * hidden);

    for (uint32_t r = 0; r < rows; ++r) {
        float row_scale = (r == 0) ? 0.0f : ((r == 1) ? 1e-4f : ((r == 2) ? 250.0f : 1.0f));
        for (uint32_t c = 0; c < hidden; ++c) {
            float v = (r == 0) ? 0.0f : dist(rng) * row_scale;
            src[r * hidden + c] = afd_fp8_wire::f32_to_bf16(v);
        }
    }
    // Inject non-finite BF16 values into last row to verify sanitization
    src[(rows - 1) * hidden + 0] = 0x7F80u; // +Inf
    src[(rows - 1) * hidden + 1] = 0xFF80u; // -Inf
    src[(rows - 1) * hidden + 2] = 0x7FC0u; // NaN

    afd_fp8_wire::quant_rows_range(src.data(), hidden, 0, rows, scales.data(), fp8.data());
    afd_fp8_wire::dequant_rows_range(scales.data(), fp8.data(), hidden, 0, rows, dst.data());

    double worst_norm_err = 0.0;
    double worst_rel_l2 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        assert(std::isfinite(scales[r]) && scales[r] > 0.0f);
        double row_amax = 0.0;
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        double row_max_err = 0.0;
        for (uint32_t c = 0; c < hidden; ++c) {
            uint8_t q = fp8[r * hidden + c];
            assert((q & 0x7Fu) != 0x7Fu);
            float out = afd_fp8_wire::bf16_to_f32(dst[r * hidden + c]);
            assert(std::isfinite(out));
            if (r == rows - 1 && c < 3) {
                assert(out == 0.0f);
                continue;
            }
            float ref = afd_fp8_wire::bf16_to_f32(src[r * hidden + c]);
            double err = std::fabs(static_cast<double>(out) - static_cast<double>(ref));
            if (std::fabs(ref) > row_amax) row_amax = std::fabs(ref);
            if (err > row_max_err) row_max_err = err;
            sum_sq_err += err * err;
            sum_sq_ref += static_cast<double>(ref) * static_cast<double>(ref);
        }
        if (r == 0) {
            assert(row_max_err == 0.0);
        } else if (row_amax > 0.0) {
            // E4M3FN has 3 mantissa bits -> max relative step is 6.25% (half-ULP 3.125%), RMS ~2.55%
            double norm_err = row_max_err / row_amax;
            double rel_l2 = std::sqrt(sum_sq_err / sum_sq_ref);
            if (norm_err > worst_norm_err) worst_norm_err = norm_err;
            if (rel_l2 > worst_rel_l2) worst_rel_l2 = rel_l2;
            assert(norm_err <= 0.045);
            assert(rel_l2 <= 0.032);
        }
    }
    printf("[PASS] row_roundtrip_accuracy (rows=%u hidden=%u worst_max_err/amax=%.4f worst_rel_l2=%.4f)\n",
           rows, hidden, worst_norm_err, worst_rel_l2);
}

static void test_nemotron_h_model_spec() {
    const std::string cfg = R"({
      "architectures": ["NemotronHForCausalLM"],
      "model_type": "nemotron_h",
      "num_hidden_layers": 88,
      "hidden_size": 4096,
      "num_attention_heads": 32,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "moe_latent_size": 1024,
      "moe_intermediate_size": 2688,
      "moe_shared_expert_intermediate_size": 5376,
      "n_routed_experts": 512,
      "num_experts_per_tok": 22,
      "mlp_hidden_act": "relu2",
      "routed_scaling_factor": 5.0,
      "vocab_size": 131072,
      "hybrid_override_pattern": "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME",
      "quantization_config": {"quant_algo": "MIXED_PRECISION", "NVFP4": true}
    })";
    hybridafd::ModelSpec spec = hybridafd::ModelSpec::load_from_json_string(cfg, 1);
    assert(spec.family == hybridafd::ModelFamily::NemotronH);
    assert(spec.act_mode == hybridafd::ActMode::ReLU2);
    assert(!spec.has_gate_proj);
    assert(spec.fp4_mode == 1u);
    assert(spec.hidden == 4096u);
    assert(spec.moe_latent_size == 1024u);
    assert(spec.moe_hidden() == 1024u);
    assert(spec.moe_inter == 2688u);
    assert(spec.shared_inter == 5376u);
    assert(spec.experts == 512u);
    assert(spec.topk == 22u);
    assert(!spec.is_moe_layer(0));
    assert(spec.is_moe_layer(1));
    assert(!spec.is_moe_layer(7));
    assert(spec.is_moe_layer(87));
    uint32_t e_cnt = 0;
    for (uint32_t l = 0; l < spec.layers; ++l) if (spec.is_moe_layer(l)) ++e_cnt;
    assert(e_cnt == 40u);
    hybridafd::ExpLayout lay = spec.exp_layout();
    assert(lay.hidden == 1024u);
    assert(lay.scale_group == 16u);
    assert(lay.w3_off == 0u);
    assert(lay.w2_off == lay.w1_bytes + lay.s1_bytes);
    printf("[PASS] nemotron_h_model_spec (LatentMoE 1024, ReLU2 no-gate, 40/88 E-layers, NVFP4 g16)\n");
}

static void test_dsv41_model_spec() {
    const std::string cfg = R"({
      "architectures": ["DeepseekV41ForCausalLM"],
      "model_type": "deepseek_v41",
      "quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
      "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "routed_scaling_factor": 1.5,
        "sliding_window": 128,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-06,
        "engram_layer_ids": [1, 14],
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 16000000,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "num_nextn_predict_layers": 3,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [37, 38, 39],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3
      }
    })";
    hybridafd::ModelSpec spec = hybridafd::ModelSpec::load_from_json_string(cfg, 2);
    assert(spec.family == hybridafd::ModelFamily::DeepSeekV41);
    assert(spec.has_engram);
    assert(spec.engram_layers.size() == 2u && spec.engram_layers[0] == 1u && spec.engram_layers[1] == 14u);
    assert(spec.engram_row_width == 6144u);
    assert(spec.engram_kv_dim == 25600u);
    assert(spec.dspark_tap_layers.size() == 3u && spec.dspark_tap_layers[0] == 37u);
    assert(spec.dspark_experts == 128u);
    assert(spec.dspark_topk == 3u);
    assert(spec.dspark_rank == 256u);
    assert(spec.dspark_noise_tok == 128799u);
    assert(spec.routed_scale > 1.49f && spec.routed_scale < 1.51f);
    printf("[PASS] dsv41_model_spec (engram_layer_ids=[1,14], row_w=6144, kv_dim=25600, dspark=128/3)\n");
}

static void test_thread_pool_without_libzstd_and_reentrancy() {
    // Regression test for zstd_wire.h deadlock when libzstd.so.1 is absent AND
    // concurrent + re-entrant run_parallel() safety for >= 64 row FP8 wire codec.
    AfdMacClient cli;
    cli.set_model_dims(1024u, 22u);
    assert(cli.zstd.pool_started);

    const uint32_t rows = 128; // >= 64 triggers multi-threaded quantize/dequantize
    const uint32_t hidden = 1024;
    std::vector<uint16_t> src(rows * hidden);
    for (uint32_t i = 0; i < rows * hidden; ++i) {
        float v = std::sin(static_cast<float>(i) * 0.017f) * 3.0f;
        src[i] = afd_fp8_wire::f32_to_bf16(v);
    }

    // Run 2 concurrent microbatch threads simultaneously without deadlocking or corrupting state
    std::atomic<int> passed{ 0 };
    auto worker = [&]() {
        std::vector<float> sc(rows);
        std::vector<uint8_t> fp8(rows * hidden);
        std::vector<uint16_t> dst(rows * hidden);
        for (int iter = 0; iter < 4; ++iter) {
            cli.quantize_fp8_rows(rows, src.data(), sc.data(), fp8.data());
            cli.dequantize_fp8_rows(rows, sc.data(), fp8.data(), dst.data());
            for (uint32_t r = 0; r < rows; ++r) {
                assert(std::isfinite(sc[r]) && sc[r] > 0.0f);
            }
        }
        passed.fetch_add(1, std::memory_order_relaxed);
    };
    std::thread t0(worker);
    std::thread t1(worker);
    t0.join();
    t1.join();
    assert(passed.load() == 2);

    // Verify nested re-entrant run_parallel() never deadlocks
    std::atomic<uint32_t> nested_sum{ 0 };
    cli.zstd.run_parallel(4, [&](uint32_t outer) {
        cli.zstd.run_parallel(4, [&](uint32_t inner) {
            nested_sum.fetch_add(outer * 10u + inner + 1u, std::memory_order_relaxed);
        });
    });
    // sum_{o=0..3} sum_{i=0..3} (10*o + i + 1) = 4*(1+2+3+4) + 4*10*(0+1+2+3) = 40 + 240 = 280
    assert(nested_sum.load() == 280u);
    printf("[PASS] thread_pool_without_libzstd_and_reentrancy (zstd_avail=%d, concurrent>=64 rows + nested OK)\n",
           cli.zstd.available ? 1 : 0);
}

static void test_dual_10gbe_reduce_bit_exact() {
    // Exact IEEE-754 RNE edge cases matching metal/ep_rdma.zig::bf16RoundScalar bit-for-bit
    auto from_bits = [](uint32_t u) -> float {
        float f = 0.0f;
        memcpy(&f, &u, sizeof(f));
        return f;
    };
    // Tie-to-even: 0x3F808000 (1.0 + 0.5 ULP, LSB=0 -> rounds down to 0x3F80)
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0x3F808000u)) == 0x3F80u);
    // Tie-to-even: 0x3F818000 (LSB=1 -> rounds up to 0x3F82)
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0x3F818000u)) == 0x3F82u);
    // +Inf, -Inf, QNaN, -0.0
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0x7F800000u)) == 0x7F80u);
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0xFF800000u)) == 0xFF80u);
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0x7FC00001u)) == 0x7FC0u);
    assert(afd_dual_reduce::f32_to_bf16_rne(from_bits(0x80000000u)) == 0x8000u);

    // Deterministic Rank 0 + Rank 1 pair reduction
    const size_t n = 64;
    std::vector<float> y0(n), y1(n);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        y0[i] = static_cast<float>(i) * 0.125f - 2.0f;
        y1[i] = static_cast<float>(i) * -0.0625f + 1.5f;
    }
    afd_dual_reduce::reduce_f32_pair_to_bf16(y0.data(), y1.data(), out.data(), n);
    for (size_t i = 0; i < n; ++i) {
        assert(out[i] == afd_dual_reduce::f32_to_bf16_rne(y0[i] + y1[i]));
    }
    assert(afd_wire_f32_bytes(8u, 5120u) == 8u * 5120u * 4u);
    assert(AFD_FLAG_DUAL_STRIPED == 0x0020u);
    assert(AFD_FLAG_PARTIAL_ALL_ZERO == 0x0080u);
    assert(AFD_CAP_DUAL_STRIPED == 0x00000020u);
    static_assert(sizeof(AfdConfig) == 112, "AfdConfig ABI mismatch vs coordinators/deepseek_v41/c_abi.zig");
    printf("[PASS] dual_10gbe_reduce_bit_exact (IEEE-754 RNE ties/Inf/NaN/Rank0+Rank1 0-ULP exact, AfdConfig=112B)\n");
}

static void test_dual_10gbe_loopback_roundtrip() {
    // Spin up two mock loopback TCP servers simulating EP=2 Rank 0 and Rank 1 Mac workers
    // in dual_10gbe_striped mode, and exercise AfdMacClient parallel TX/RX + 0-ULP reduction!
    const uint32_t H = 64;
    const uint32_t K = 4;
    const std::string tok = "dual-test-token-42";
    setenv("HYBRIDAFD_TOKEN", tok.c_str(), 1);

    auto start_mock = [&](int rank, uint16_t& out_port, std::atomic<bool>& stop_flag) -> std::thread {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        assert(bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        socklen_t alen = sizeof(addr);
        assert(getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
        out_port = ntohs(addr.sin_port);
        assert(listen(lfd, 4) == 0);

        return std::thread([lfd, rank, tok, &stop_flag]() {
            auto serve_conn = [&](int cfd) {
                bool authed = false;
                while (!stop_flag.load(std::memory_order_relaxed)) {
                    AfdWireHdr h{};
                    ssize_t r = recv(cfd, &h, sizeof(h), MSG_WAITALL);
                    if (r != (ssize_t)sizeof(h)) break;
                    if (h.op == AFD_OP_HELLO) {
                        std::string got(h.payload_len, '\0');
                        if (h.payload_len > 0) AfdMacClient::recv_all(cfd, &got[0], h.payload_len);
                        authed = (got == tok);
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_HELLO, 0, h.seq_id, sizeof(AfdHelloResp) };
                        AfdHelloResp hr{ authed ? AFD_STATUS_OK : AFD_STATUS_UNAUTHORIZED, AFD_PROTO_VERSION };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &hr, sizeof(hr));
                    } else if (h.op == AFD_OP_HEALTH) {
                        AfdHealthResp hr{};
                        hr.status = AFD_STATUS_OK;
                        hr.start_layer = 20;
                        hr.num_layers = 20;
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_HEALTH, 0, h.seq_id, sizeof(hr) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &hr, sizeof(hr));
                    } else if (h.op == AFD_OP_MODEL_INFO) {
                        AfdModelInfoResp mi{ H, 128u, 384u, K, 40u, 0u, AFD_CAP_DUAL_STRIPED | AFD_CAP_AUTH_REQUIRED, AFD_PROTO_VERSION };
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_MODEL_INFO, 0, h.seq_id, sizeof(mi) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &mi, sizeof(mi));
                    } else if (h.op == AFD_OP_RESET_STATS) {
                        AfdHealthResp hr{};
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_RESET_STATS, 0, h.seq_id, sizeof(hr) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &hr, sizeof(hr));
                    } else if (h.op == AFD_OP_MOE_REQ) {
                        assert(authed);
                        assert((h.flags & AFD_FLAG_DUAL_STRIPED) != 0u);
                        AfdMoeReqMeta meta{};
                        AfdMacClient::recv_all(cfd, &meta, sizeof(meta));
                        const size_t ids_b = (size_t)meta.n_rows * K * sizeof(uint32_t);
                        const size_t wts_b = (size_t)meta.n_rows * K * sizeof(float);
                        const size_t x_b   = afd_wire_bf16_bytes(meta.n_rows, H);
                        std::vector<uint32_t> ids(meta.n_rows * K);
                        std::vector<float> wts(meta.n_rows * K);
                        std::vector<uint16_t> x(meta.n_rows * H);
                        AfdMacClient::recv_all(cfd, ids.data(), ids_b);
                        AfdMacClient::recv_all(cfd, wts.data(), wts_b);
                        AfdMacClient::recv_all(cfd, x.data(), x_b);

                        // Rank 0 owns experts [0..192), Rank 1 owns [192..384)
                        bool has_local = false;
                        for (uint32_t e : ids) {
                            if (rank == 0 ? (e < 192u) : (e >= 192u)) { has_local = true; break; }
                        }
                        AfdMoeRespMeta rm{ meta.layer_id, meta.mb_id, meta.n_rows, 0u, (uint32_t)(100 + rank * 25), (uint32_t)(120 + rank * 25) };
                        if (!has_local) {
                            AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_MOE_RESP,
                                           static_cast<uint16_t>(AFD_FLAG_DUAL_STRIPED | AFD_FLAG_PARTIAL_ALL_ZERO),
                                           h.seq_id, sizeof(rm) };
                            AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                            AfdMacClient::send_all(cfd, &rm, sizeof(rm));
                        } else {
                            std::vector<float> y_f32((size_t)meta.n_rows * H);
                            for (size_t i = 0; i < y_f32.size(); ++i) {
                                float xv = afd_fp8_wire::bf16_to_f32(x[i]);
                                y_f32[i] = (rank == 0) ? (xv * 0.75f + 0.125f) : (xv * 0.25f - 0.0625f);
                            }
                            AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_MOE_RESP, AFD_FLAG_DUAL_STRIPED, h.seq_id,
                                           static_cast<uint32_t>(sizeof(rm) + y_f32.size() * sizeof(float)) };
                            AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                            AfdMacClient::send_all(cfd, &rm, sizeof(rm));
                            AfdMacClient::send_all(cfd, y_f32.data(), y_f32.size() * sizeof(float));
                        }
                    } else {
                        break;
                    }
                }
                close(cfd);
            };
            // Accept both NUM_SOCKS=2 connections concurrently
            std::thread ct[2];
            for (int i = 0; i < 2; ++i) {
                int cfd = accept(lfd, nullptr, nullptr);
                if (cfd < 0) break;
                ct[i] = std::thread(serve_conn, cfd);
            }
            for (int i = 0; i < 2; ++i) if (ct[i].joinable()) ct[i].join();
            close(lfd);
        });
    };

    uint16_t port0 = 0, port1 = 0;
    std::atomic<bool> stop_flag{ false };
    std::thread s0 = start_mock(0, port0, stop_flag);
    std::thread s1 = start_mock(1, port1, stop_flag);

    {
        AfdMacClient cli;
        AfdDualNicConfig dcfg{};
        dcfg.enabled = true;
        dcfg.peer1_host = "127.0.0.1";
        dcfg.peer1_port = port1;
        cli.connect_peer("127.0.0.1", port0, 0, 1500, false, H, K, false, &dcfg);
        assert(cli.dual_striped);
        assert(!cli.fp8_wire_prefill);

        // Case 1: Both Rank 0 and Rank 1 have active experts (8-row DSpark-7 decode!)
        const uint32_t R = 8;
        std::vector<uint32_t> ids(R * K);
        std::vector<float> wts(R * K, 0.25f);
        std::vector<uint16_t> x(R * H), y(R * H, 0);
        for (uint32_t i = 0; i < R * K; ++i) ids[i] = (i & 1u) ? 250u : 10u;
        for (uint32_t i = 0; i < R * H; ++i) x[i] = afd_dual_reduce::f32_to_bf16_rne(std::sin(static_cast<float>(i) * 0.1f));

        auto p = cli.send_moe(0, 20, R, ids.data(), wts.data(), x.data(), false);
        auto rm = cli.recv_moe(p, y.data());
        assert(rm.status == 0 && rm.mac_gpu_us == 125u); // max(100, 125)
        for (size_t i = 0; i < y.size(); ++i) {
            float xv = afd_fp8_wire::bf16_to_f32(x[i]);
            float y0 = xv * 0.75f + 0.125f;
            float y1 = xv * 0.25f - 0.0625f;
            assert(y[i] == afd_dual_reduce::f32_to_bf16_rne(y0 + y1));
        }

        // Case 2: Only Rank 0 owns active experts (Rank 1 returns AFD_FLAG_PARTIAL_ALL_ZERO!)
        // Simulate overlapped peer CUDA work (15 ms) between send_moe and recv_moe to verify
        // total_recv_blocked_us stays uncensored and strictly below total_wire_rtt_us!
        static_assert(sizeof(AfdHealthInfo) == 432, "AfdHealthInfo ABI size mismatch");
        std::fill(ids.begin(), ids.end(), 12u);
        const uint64_t rtt_before = cli.total_wire_rtt_us.load(std::memory_order_relaxed);
        const uint64_t blk_before = cli.total_recv_blocked_us.load(std::memory_order_relaxed);
        auto p2 = cli.send_moe(1, 21, R, ids.data(), wts.data(), x.data(), false);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto rm2 = cli.recv_moe(p2, y.data());
        const uint64_t rtt_delta = cli.total_wire_rtt_us.load(std::memory_order_relaxed) - rtt_before;
        const uint64_t blk_delta = cli.total_recv_blocked_us.load(std::memory_order_relaxed) - blk_before;
        assert(rtt_delta >= 12000u);
        assert(blk_delta <= rtt_delta);
        assert(blk_delta < rtt_delta - 5000u);
        assert(rm2.status == 0);
        for (size_t i = 0; i < y.size(); ++i) {
            float xv = afd_fp8_wire::bf16_to_f32(x[i]);
            assert(y[i] == afd_dual_reduce::f32_to_bf16_rne(xv * 0.75f + 0.125f));
        }

        cli.reset_stats();
        assert(cli.total_recv_blocked_us.load(std::memory_order_relaxed) == 0u);
        assert(cli.health().status == AFD_STATUS_OK);
        stop_flag.store(true, std::memory_order_relaxed);
        cli.disconnect();
    }

    s0.join();
    s1.join();
    unsetenv("HYBRIDAFD_TOKEN");
    printf("[PASS] dual_10gbe_loopback_roundtrip (2-rank parallel TX/RX, HELLO auth, ALL_ZERO fast path, 0-ULP parity)\n");
}

static void test_wire_version_mismatch_fails_closed() {
    setenv("HYBRIDAFD_TOKEN", "ver-check-tok", 1);
    auto run_bad_version = [](uint32_t hello_ver, uint32_t model_info_ver) {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(lfd >= 0);
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in sin{};
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = 0;
        assert(bind(lfd, reinterpret_cast<sockaddr*>(&sin), sizeof(sin)) == 0);
        socklen_t slen = sizeof(sin);
        assert(getsockname(lfd, reinterpret_cast<sockaddr*>(&sin), &slen) == 0);
        uint16_t port = ntohs(sin.sin_port);
        assert(listen(lfd, 4) == 0);

        const int expect_socks = (hello_ver == AFD_PROTO_VERSION) ? 2 : 1;
        std::thread srv([lfd, hello_ver, model_info_ver, expect_socks]() {
            auto serve_one = [hello_ver, model_info_ver](int cfd) {
                while (true) {
                    AfdWireHdr h{};
                    if (recv(cfd, &h, sizeof(h), MSG_WAITALL) != (ssize_t)sizeof(h)) break;
                    if (h.payload_len) {
                        std::vector<uint8_t> skip(h.payload_len);
                        if (recv(cfd, skip.data(), skip.size(), MSG_WAITALL) != (ssize_t)skip.size()) break;
                    }
                    if (h.op == AFD_OP_HELLO) {
                        AfdHelloResp hr{ AFD_STATUS_OK, hello_ver };
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_HELLO, 0, h.seq_id, sizeof(hr) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &hr, sizeof(hr));
                    } else if (h.op == AFD_OP_HEALTH) {
                        AfdHealthResp hr{};
                        hr.status = AFD_STATUS_OK;
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_HEALTH, 0, h.seq_id, sizeof(hr) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &hr, sizeof(hr));
                    } else if (h.op == AFD_OP_MODEL_INFO) {
                        AfdModelInfoResp mi{};
                        mi.hidden_dim = 64;
                        mi.inter_dim = 128;
                        mi.num_experts = 384;
                        mi.topk = 4;
                        mi.total_layers = 40;
                        mi.wire_version = model_info_ver;
                        AfdWireHdr rh{ AFD_WIRE_MAGIC, AFD_OP_MODEL_INFO, 0, h.seq_id, sizeof(mi) };
                        AfdMacClient::send_all(cfd, &rh, sizeof(rh));
                        AfdMacClient::send_all(cfd, &mi, sizeof(mi));
                    } else {
                        break;
                    }
                }
                close(cfd);
            };
            std::thread ct[2];
            for (int i = 0; i < expect_socks; ++i) {
                int cfd = accept(lfd, nullptr, nullptr);
                if (cfd < 0) break;
                ct[i] = std::thread(serve_one, cfd);
            }
            for (int i = 0; i < expect_socks; ++i) if (ct[i].joinable()) ct[i].join();
            close(lfd);
        });

        bool threw = false;
        try {
            AfdMacClient cli;
            cli.connect_peer("127.0.0.1", port, 0, 1500, false, 64, 4, false, nullptr);
        } catch (const std::runtime_error& e) {
            threw = (std::string(e.what()).find("AFD protocol v") != std::string::npos);
        }
        srv.join();
        assert(threw);
    };

    run_bad_version(2u, AFD_PROTO_VERSION);
    run_bad_version(AFD_PROTO_VERSION, 99u);
    unsetenv("HYBRIDAFD_TOKEN");
    printf("[PASS] wire_version_mismatch_fails_closed (HELLO v2 + MODEL_INFO v99 rejected)\n");
}

static void test_window_row_buckets_contract() {
    static_assert(AFD_WINDOW_ROW_BUCKETS == 5u, "Expected 5 window_row_buckets");
    static_assert(sizeof(AfdHealthInfo) == 432, "AfdHealthInfo ABI size mismatch");
    // Boundary checks splitting cleanly at <4 (serial) vs >=4 (staggered 2-MB ping-pong)
    assert(afd_window_row_bucket(0u) == 0u);
    assert(afd_window_row_bucket(1u) == 0u);
    assert(afd_window_row_bucket(2u) == 1u);
    assert(afd_window_row_bucket(3u) == 1u);
    assert(afd_window_row_bucket(4u) == 2u);
    assert(afd_window_row_bucket(7u) == 2u);
    assert(afd_window_row_bucket(8u) == 3u);
    assert(afd_window_row_bucket(15u) == 3u);
    assert(afd_window_row_bucket(16u) == 4u);
    assert(afd_window_row_bucket(128u) == 4u);

    // Verify C++17 direct-list-init zeroing, relaxed increment, export, and reset.
    std::atomic<uint64_t> st_buckets[AFD_WINDOW_ROW_BUCKETS]{{0}, {0}, {0}, {0}, {0}};
    for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
        assert(st_buckets[b].load(std::memory_order_relaxed) == 0u);
    }
    const uint32_t sample_rows[] = { 1u, 2u, 3u, 4u, 6u, 7u, 8u, 15u, 16u, 32u };
    for (uint32_t r : sample_rows) {
        st_buckets[afd_window_row_bucket(r)].fetch_add(1u, std::memory_order_relaxed);
    }
    AfdHealthInfo hi{};
    for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
        hi.window_row_buckets[b] = st_buckets[b].load(std::memory_order_relaxed);
    }
    assert(hi.window_row_buckets[0] == 1u); // b1: {1}
    assert(hi.window_row_buckets[1] == 2u); // b2_3: {2, 3}
    assert(hi.window_row_buckets[2] == 3u); // b4_7: {4, 6, 7}
    assert(hi.window_row_buckets[3] == 2u); // b8_15: {8, 15}
    assert(hi.window_row_buckets[4] == 2u); // b16p: {16, 32}

    for (uint32_t b = 0; b < AFD_WINDOW_ROW_BUCKETS; ++b) {
        st_buckets[b].store(0u, std::memory_order_relaxed);
        assert(st_buckets[b].load(std::memory_order_relaxed) == 0u);
    }
    printf("[PASS] window_row_buckets_contract (sizeof(AfdHealthInfo)==432, 5-bucket boundaries, C++17 atomics)\n");
}

int main() {
    test_protocol_contract();
    test_window_row_buckets_contract();
    test_fp8_e4m3_codec_exhaustive();
    test_row_roundtrip_accuracy();
    test_nemotron_h_model_spec();
    test_dsv41_model_spec();
    test_thread_pool_without_libzstd_and_reentrancy();
    test_dual_10gbe_reduce_bit_exact();
    test_dual_10gbe_loopback_roundtrip();
    test_wire_version_mismatch_fails_closed();
    printf("ALL FP8 WIRE TESTS PASSED!\n");
    return 0;
}
