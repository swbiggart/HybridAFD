// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// HybridAFD Runtime ModelSpec (Loaded Dynamically from Checkpoint config.json)
//
// Eliminates all compile-time model dimension hardcodes across CUDA & wire
// layers so DeepSeek-V4.1, MiniMax-M3, Nemotron-3-Super, and Qwen3.5
// all share the unified Blackwell FP4 + 2-MB Ping-Pong HybridAFD engine.
// ============================================================================
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hybridafd {

// Runtime packed-expert memory layout (replaces compile-time EXP_STRIDE hardcodes).
// Layout per expert e:
//   [w1_bytes][s1_bytes][w3_bytes][s3_bytes][w2_bytes][s2_bytes]
// where w1/w3 have shape [inter_local, hidden/2], w2 has [hidden, inter_local/2],
// and scales have group size 32 (MXFP4 UE8M0) or 16 (NVFP4 FP8 E4M3).
struct ExpLayout {
    uint32_t hidden      = 0;
    uint32_t inter_local = 0;
    uint32_t inter       = 0;  // alias for inter_local
    uint32_t fp4_mode    = 0;  // 0 = MXFP4 (UE8M0 g32), 1 = NVFP4 (FP8 E4M3 g16)
    uint32_t scale_group = 32; // 32 for MXFP4 (UE8M0), 16 for NVFP4 (FP8 E4M3)
    uint32_t hidden_s    = 0;  // hidden / scale_group
    uint32_t inter_s     = 0;  // inter_local / scale_group
    uint32_t h_fp4       = 0;  // hidden / 2
    uint32_t i_fp4       = 0;  // inter_local / 2
    uint32_t h_s32       = 0;  // hidden / 32
    uint32_t i_s32       = 0;  // inter_local / 32
    uint32_t h_s16       = 0;  // hidden / 16
    uint32_t i_s16       = 0;  // inter_local / 16
    size_t   w1_bytes    = 0;
    size_t   s1_bytes    = 0;
    size_t   w2_bytes    = 0;
    size_t   s2_bytes    = 0;
    size_t   stride      = 0;
    size_t   w1_off      = 0;
    size_t   s1_off      = 0;
    size_t   w3_off      = 0;
    size_t   s3_off      = 0;
    size_t   w2_off      = 0;
    size_t   s2_off      = 0;

    static inline ExpLayout from_dims(uint32_t hidden_dim, uint32_t moe_inter_local, uint32_t mode = 0, bool has_gate = true) {
        ExpLayout l{};
        l.hidden      = hidden_dim;
        l.inter_local = moe_inter_local;
        l.inter       = moe_inter_local;
        l.fp4_mode    = mode;
        l.scale_group = (mode == 1u) ? 16u : 32u;
        l.hidden_s    = hidden_dim / l.scale_group;
        l.inter_s     = moe_inter_local / l.scale_group;
        l.h_fp4       = hidden_dim / 2u;
        l.i_fp4       = moe_inter_local / 2u;
        l.h_s32       = hidden_dim / 32u;
        l.i_s32       = moe_inter_local / 32u;
        l.h_s16       = hidden_dim / 16u;
        l.i_s16       = moe_inter_local / 16u;
        l.w1_bytes    = static_cast<size_t>(moe_inter_local) * l.h_fp4;
        l.s1_bytes    = static_cast<size_t>(moe_inter_local) * l.hidden_s;
        l.w2_bytes    = static_cast<size_t>(hidden_dim) * l.i_fp4;
        l.s2_bytes    = static_cast<size_t>(hidden_dim) * l.inter_s;
        if (has_gate) {
            l.w1_off = 0;
            l.s1_off = l.w1_bytes;
            l.w3_off = l.w1_bytes + l.s1_bytes;
            l.s3_off = l.w3_off + l.w1_bytes;
            l.w2_off = 2ull * (l.w1_bytes + l.s1_bytes);
        } else {
            l.w1_off = 0;
            l.s1_off = 0;
            l.w3_off = 0;
            l.s3_off = l.w1_bytes;
            l.w2_off = l.w1_bytes + l.s1_bytes;
        }
        l.s2_off      = l.w2_off + l.w2_bytes;
        l.stride      = l.s2_off + l.s2_bytes;
        return l;
    }
};

enum class ModelFamily : uint32_t {
    DeepSeekV41   = 0,
    MiniMaxM3     = 2,
    Qwen3Moe      = 4,
    NemotronH       = 5,
    GenericFp4Moe   = 6,
    Fp8Block128Moe  = 7,
    Ergo            = 8,
};

enum class ActMode : uint32_t {
    SwiGLU           = 0, // Standard SiLU(gate) * up
    ClampedSwiGLU    = 1, // Clamped gate<=limit, |up|<=limit (DeepSeek-V4.1 limit=10.0)
    SwiGLUOai        = 2, // SwiGLU-OAI alpha=1.702, limit=7.0
    ReLU2            = 3, // Squared ReLU: max(up, 0)^2, no gate_proj (LatentMoE)
    SoftcappedSwiGLU = 4, // Softcapped SwiGLU: gate_cap=act_limit, up_cap=act_alpha
};

struct ModelSpec {
    std::string model_type;
    std::string architecture;
    ModelFamily family = ModelFamily::GenericFp4Moe;

    // Core geometry (populated strictly from config.json)
    uint32_t layers            = 0;
    uint32_t hidden            = 0;
    uint32_t heads             = 0;
    uint32_t kv_heads          = 0;
    uint32_t head_dim          = 0;
    uint32_t q_lora            = 0;
    uint32_t kv_lora           = 0;
    uint32_t o_lora            = 0;
    uint32_t o_groups          = 0;
    uint32_t ix_heads          = 0;
    uint32_t ix_dim            = 0;
    uint32_t moe_inter         = 0;
    uint32_t moe_latent_size   = 0; // Optional latent projection dim for routed experts (0 = hidden)
    uint32_t routed_expert_hidden_size = 0; // Optional explicit routed expert input hidden dim (0 = moe_latent_size/hidden)
    uint32_t dense_inter       = 0;
    uint32_t shared_inter      = 0;
    uint32_t experts           = 0;
    uint32_t topk              = 0;
    uint32_t vocab             = 0;
    uint32_t dense_layers      = 0;
    bool     has_gate_proj     = true; // false for non-gated activations (e.g. ReLU^2)
    std::string hybrid_override_pattern; // Optional per-layer pattern ('M'=Mamba-2, '*'=Attn, 'E'=MoE)
    uint32_t ced_boundary      = 0;
    uint32_t ced_kept_rows     = 128;
    uint32_t ced_cone_max      = 0;
    uint32_t engram_row_width  = 0;
    uint32_t engram_kv_dim     = 0;
    uint32_t dspark_layers     = 0;
    uint32_t dspark_experts    = 0;
    uint32_t dspark_topk       = 0;
    uint32_t dspark_window     = 128;
    uint32_t dspark_rank       = 256;
    uint32_t dspark_noise_tok  = 0;
    uint32_t cand_topk_blocks  = 2048;
    uint32_t fp4_mode          = 0; // AFD_QUANT_*: 0 = MXFP4 (UE8M0 g32), 1 = NVFP4 (E4M3 g16), 2 = FP8B128
    uint32_t tp_size           = 2;
    ActMode  act_mode          = ActMode::SwiGLU;
    float    act_limit         = 0.0f;
    float    act_alpha         = 1.702f;
    float    rms_eps           = 1e-6f;
    float    hc_eps            = 1e-6f;
    float    hc_alpha          = 2.0f;
    uint32_t hc_iters          = 20;
    float    routed_scale      = 1.0f;
    uint32_t local_window      = 0;     // Optional sliding-window size (e.g. 512 for Ergo)
    uint32_t global_every      = 0;     // Optional global attention period (e.g. 4 for Ergo: (l+1)%4==0)
    float    global_attn_scale = 0.0f;  // Optional multiplier on global attention softmax scale (0 = none)
    float    rope_theta        = 1000000.0f;
    bool     moe_expert_output_rms_norm = false;
    bool     has_hc            = false;
    bool     has_ced           = false;
    bool     has_engram        = false;
    std::vector<uint32_t> engram_layers;
    std::vector<uint32_t> dspark_tap_layers;

    // Derived per-TP-rank dimensions & expert layout
    uint32_t heads_local() const { return (tp_size > 0) ? (heads / tp_size) : heads; }
    uint32_t o_groups_local() const { return (tp_size > 0 && o_groups > 0) ? (o_groups / tp_size) : o_groups; }
    uint32_t moe_inter_local() const { return (tp_size > 0) ? (moe_inter / tp_size) : moe_inter; }
    uint32_t moe_hidden() const {
        if (routed_expert_hidden_size > 0) return routed_expert_hidden_size;
        return (moe_latent_size > 0) ? moe_latent_size : hidden;
    }
    uint32_t vocab_local() const { return (tp_size > 0) ? (vocab / tp_size) : vocab; }
    ExpLayout exp_layout() const { return ExpLayout::from_dims(moe_hidden(), moe_inter_local(), fp4_mode, has_gate_proj); }
    bool is_local_layer(uint32_t l) const {
        if (global_every == 0) return false;
        return ((l + 1u) % global_every) != 0u;
    }
    bool is_moe_layer(uint32_t l) const {
        if (!hybrid_override_pattern.empty()) {
            return (l < hybrid_override_pattern.size()) && (hybrid_override_pattern[l] == 'E');
        }
        return l >= dense_layers;
    }

    bool is_engram_layer(uint32_t l) const {
        for (uint32_t el : engram_layers) if (el == l) return true;
        return false;
    }
    int engram_slot(uint32_t l) const {
        for (size_t i = 0; i < engram_layers.size(); ++i) if (engram_layers[i] == l) return static_cast<int>(i);
        return -1;
    }
    int dspark_tap_slot(uint32_t l) const {
        for (size_t i = 0; i < dspark_tap_layers.size(); ++i) if (dspark_tap_layers[i] == l) return static_cast<int>(i);
        return -1;
    }

    static ModelSpec load_from_json_string(const std::string& raw, uint32_t tp = 2) {
        ModelSpec s;
        s.tp_size = (tp > 0) ? tp : 1u;
        // Prefer nested "text_config" object when present (VLM/multimodal checkpoints), falling back to root.
        std::string sub = extract_object(raw, "text_config");
        const std::string& cfg = sub.empty() ? raw : sub;

        s.model_type = extract_str(cfg, "model_type");
        if (s.model_type.empty()) s.model_type = extract_str(raw, "model_type");
        s.architecture = extract_first_array_str(raw, "architectures");

        s.layers       = extract_u32(cfg, "num_hidden_layers", extract_u32(raw, "num_hidden_layers", 0));
        s.hidden       = extract_u32(cfg, "hidden_size", extract_u32(raw, "hidden_size", 0));
        s.heads        = extract_u32(cfg, "num_attention_heads", extract_u32(raw, "num_attention_heads", 0));
        s.kv_heads     = extract_u32(cfg, "num_key_value_heads", extract_u32(raw, "num_key_value_heads", s.heads));
        s.q_lora       = extract_u32(cfg, "q_lora_rank", extract_u32(raw, "q_lora_rank", 0));
        s.kv_lora      = extract_u32(cfg, "kv_lora_rank", extract_u32(raw, "kv_lora_rank", 0));
        s.o_lora       = extract_u32(cfg, "o_lora_rank", extract_u32(raw, "o_lora_rank", 0));
        s.o_groups     = extract_u32(cfg, "o_groups", extract_u32(raw, "o_groups", 0));
        s.ix_heads     = extract_u32(cfg, "index_n_heads", extract_u32(cfg, "indexer_n_heads", 0));
        s.ix_dim       = extract_u32(cfg, "index_head_dim", extract_u32(cfg, "indexer_head_dim", 0));
        s.moe_inter    = extract_u32(cfg, "moe_intermediate_size", extract_u32(raw, "moe_intermediate_size", 0));
        s.moe_latent_size = extract_u32(cfg, "moe_latent_size", extract_u32(raw, "moe_latent_size", 0));
        s.routed_expert_hidden_size = extract_u32(cfg, "routed_expert_hidden_size", extract_u32(raw, "routed_expert_hidden_size", 0));
        s.dense_inter  = extract_u32(cfg, "intermediate_size",
                         extract_u32(raw, "intermediate_size",
                         extract_u32(cfg, "first_dense_intermediate_size",
                         extract_u32(raw, "first_dense_intermediate_size", s.moe_inter))));
        s.hybrid_override_pattern = extract_str(cfg, "hybrid_override_pattern");
        if (s.hybrid_override_pattern.empty()) s.hybrid_override_pattern = extract_str(raw, "hybrid_override_pattern");
        s.experts      = extract_u32(cfg, "n_routed_experts",
                         extract_u32(raw, "n_routed_experts",
                         extract_u32(cfg, "num_experts",
                         extract_u32(raw, "num_experts",
                         extract_u32(cfg, "num_local_experts",
                         extract_u32(raw, "num_local_experts", 0))))));
        s.topk         = extract_u32(cfg, "num_experts_per_tok", extract_u32(raw, "num_experts_per_tok", 0));
        s.vocab        = extract_u32(cfg, "vocab_size", extract_u32(raw, "vocab_size", 0));
        s.dense_layers = extract_u32(cfg, "first_k_dense_replace",
                         extract_u32(raw, "first_k_dense_replace",
                         extract_u32(cfg, "num_dense_blocks",
                         extract_u32(raw, "num_dense_blocks", 0))));
        s.rms_eps      = extract_f32(cfg, "rms_norm_eps", extract_f32(raw, "rms_norm_eps", 1e-6f));
        s.routed_scale = extract_f32(cfg, "routed_scaling_factor",
                         extract_f32(raw, "routed_scaling_factor",
                         extract_f32(cfg, "route_scale",
                         extract_f32(raw, "route_scale",
                         extract_f32(cfg, "moe_routed_scaling_factor",
                         extract_f32(raw, "moe_routed_scaling_factor", 1.0f))))));
        s.local_window = extract_u32(cfg, "local_attention_window", extract_u32(raw, "local_attention_window", 0));
        s.global_every = extract_u32(cfg, "global_attention_every_n_layers", extract_u32(raw, "global_attention_every_n_layers", 0));
        s.global_attn_scale = extract_f32(cfg, "global_attention_scale", extract_f32(raw, "global_attention_scale", 0.0f));
        s.rope_theta   = extract_f32(cfg, "rope_theta", extract_f32(raw, "rope_theta", 1000000.0f));
        {
            const size_t pos = cfg.find("\"moe_expert_output_rms_norm\"");
            if (pos != std::string::npos) {
                const size_t t_pos = cfg.find("true", pos);
                const size_t f_pos = cfg.find("false", pos);
                s.moe_expert_output_rms_norm = (t_pos != std::string::npos && (f_pos == std::string::npos || t_pos < f_pos));
            }
        }
        s.hc_eps       = extract_f32(cfg, "hc_eps", 1e-6f);
        s.hc_alpha     = extract_f32(cfg, "hc_alpha", 2.0f);
        s.hc_iters     = extract_u32(cfg, "hc_sinkhorn_iters", 20);

        uint32_t hd = extract_u32(cfg, "head_dim", 0);
        if (hd == 0) {
            uint32_t qk_nope = extract_u32(cfg, "qk_nope_head_dim", 0);
            uint32_t qk_rope = extract_u32(cfg, "qk_rope_head_dim", 0);
            if (qk_nope + qk_rope > 0) hd = qk_nope + qk_rope;
            else if (s.heads > 0) hd = s.hidden / s.heads;
        }
        s.head_dim = hd;

        uint32_t n_sh = extract_u32(cfg, "n_shared_experts", 1);
        s.shared_inter = extract_u32(cfg, "shared_expert_intermediate_size",
                         extract_u32(cfg, "shared_intermediate_size",
                         extract_u32(cfg, "moe_shared_expert_intermediate_size",
                         extract_u32(raw, "shared_intermediate_size",
                         extract_u32(raw, "moe_shared_expert_intermediate_size", s.moe_inter * n_sh)))));

        // Detect quantization mode (0 = MXFP4 UE8M0 g32, 1 = NVFP4 E4M3 g16, 2 = FP8 block-128)
        std::string qcfg = extract_object(raw, "quantization_config");
        std::vector<uint32_t> wbs = extract_u32_array(qcfg, "weight_block_size");
        bool is_block128 = (wbs.size() == 2 && wbs[0] == 128u && wbs[1] == 128u);
        if (qcfg.find("NVFP4") != std::string::npos || qcfg.find("nvfp4") != std::string::npos ||
            raw.find("NVFP4") != std::string::npos) {
            s.fp4_mode = 1u;
        } else if (is_block128 &&
                   (qcfg.find("\"fp8\"") != std::string::npos || qcfg.find("\"FP8\"") != std::string::npos)) {
            s.fp4_mode = 2u;
        } else {
            s.fp4_mode = 0u;
        }

        // Parse optional arrays (engram_layer_ids / engram_layers, dspark_target_layer_ids / dspark_tap_layers)
        s.engram_layers = extract_u32_array(cfg, "engram_layer_ids");
        if (s.engram_layers.empty()) s.engram_layers = extract_u32_array(cfg, "engram_layers");
        if (s.engram_layers.empty()) s.engram_layers = extract_u32_array(raw, "engram_layer_ids");
        if (s.engram_layers.empty()) s.engram_layers = extract_u32_array(raw, "engram_layers");
        s.dspark_tap_layers = extract_u32_array(cfg, "dspark_target_layer_ids");
        if (s.dspark_tap_layers.empty()) s.dspark_tap_layers = extract_u32_array(cfg, "dspark_tap_layers");

        // Declarative non-config.json architecture defaults table (replaces inline string ladder)
        struct ModelExpertRule {
            const char* hint_a;
            const char* hint_b;
            bool match_hc_lora;
            ModelFamily family;
            ActMode act_mode;
            bool has_gate_proj;
            bool expert_output_rms_norm;
            bool read_swiglu_limit;
            float default_act_limit;
            bool check_mlp_relu2;
            bool enable_hc_ced_engram;
            uint32_t default_global_every;
            uint32_t default_local_window;
            uint32_t default_dspark_layers;
            uint32_t default_dspark_rank;
            uint32_t default_dspark_noise_tok;
            uint32_t tap_count;
            uint32_t default_taps[8];
        };
        static const ModelExpertRule kModelExpertRules[] = {
            {"deepseek_v4", "dsv4", true, ModelFamily::DeepSeekV41, ActMode::ClampedSwiGLU,
             true, false, true, 10.0f, false, true, 0u, 0u, 3u, 256u, 0u, 0u, {}},
            {"minimax", nullptr, false, ModelFamily::MiniMaxM3, ActMode::SwiGLUOai,
             true, false, true, 7.0f, false, false, 0u, 0u, 0u, 0u, 0u, 0u, {}},
            {"qwen", nullptr, false, ModelFamily::Qwen3Moe, ActMode::SwiGLU,
             true, false, false, 0.0f, false, false, 0u, 0u, 0u, 0u, 0u, 0u, {}},
            {"ergo", nullptr, false, ModelFamily::Ergo, ActMode::ReLU2,
             false, true, false, 0.0f, false, false, 4u, 512u, 5u, 256u, 4u, 5u, {1u, 16u, 31u, 46u, 61u}},
            {"nemotron", nullptr, false, ModelFamily::NemotronH, ActMode::SwiGLU,
             true, false, false, 0.0f, true, false, 0u, 0u, 0u, 0u, 0u, 0u, {}},
            {"fp8_block128_moe", nullptr, false, ModelFamily::Fp8Block128Moe, ActMode::SwiGLU,
             true, false, false, 0.0f, false, false, 0u, 0u, 0u, 0u, 0u, 0u, {}},
        };

        std::string fam_hint = s.model_type + " " + s.architecture;
        for (char& c : fam_hint) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const bool hc_lora = (extract_u32(cfg, "hc_mult", 0) > 1 && extract_u32(cfg, "o_lora_rank", 0) > 0);
        const ModelExpertRule* matched = nullptr;
        for (const auto& rule : kModelExpertRules) {
            bool hit = (rule.hint_a && fam_hint.find(rule.hint_a) != std::string::npos) ||
                       (rule.hint_b && fam_hint.find(rule.hint_b) != std::string::npos) ||
                       (rule.match_hc_lora && hc_lora);
            if (hit) {
                matched = &rule;
                break;
            }
        }
        if (matched) {
            s.family = matched->family;
            s.act_mode = matched->act_mode;
            s.has_gate_proj = matched->has_gate_proj;
            if (matched->expert_output_rms_norm) {
                s.moe_expert_output_rms_norm = true;
            }
            if (matched->read_swiglu_limit) {
                s.act_limit = extract_f32(cfg, "swiglu_limit", matched->default_act_limit);
            }
            if (matched->check_mlp_relu2) {
                std::string mlp_act = extract_str(cfg, "mlp_hidden_act");
                if (mlp_act.empty()) mlp_act = extract_str(raw, "mlp_hidden_act");
                if (mlp_act == "relu2") {
                    s.act_mode = ActMode::ReLU2;
                    s.has_gate_proj = false;
                }
            }
            if (matched->default_global_every != 0u && s.global_every == 0u) s.global_every = matched->default_global_every;
            if (matched->default_local_window != 0u && s.local_window == 0u) s.local_window = matched->default_local_window;
            if (matched->tap_count > 0u && s.dspark_tap_layers.empty()) {
                s.dspark_tap_layers.assign(matched->default_taps, matched->default_taps + matched->tap_count);
            }
            if (matched->enable_hc_ced_engram) {
                s.has_hc = true;
                s.has_ced = true;
                s.has_engram = !s.engram_layers.empty() || (extract_u32(cfg, "engram_vocab_size", 0) > 0);
                s.ced_boundary = extract_u32(cfg, "ced_boundary", s.layers / 2u);
                s.ced_kept_rows = extract_u32(cfg, "ced_kept_rows", 128u);
                s.ced_cone_max = s.ced_kept_rows + (s.layers - s.ced_boundary) * (s.ced_kept_rows - 1u);
                uint32_t eng_order = extract_u32(cfg, "engram_max_ngram_size", 4u);
                uint32_t eng_heads = extract_u32(cfg, "engram_n_heads", 8u);
                uint32_t eng_hdim  = extract_u32(cfg, "engram_head_dim", 256u);
                uint32_t eng_cols  = (eng_order > 1u) ? ((eng_order - 1u) * eng_heads) : eng_heads;
                uint32_t default_row_w = s.has_engram ? (eng_cols * eng_hdim) : 0u;
                uint32_t hc_m = extract_u32(cfg, "hc_mult", 4u);
                uint32_t default_kv_dim = s.has_engram ? ((hc_m + 1u) * s.hidden) : 0u;
                s.engram_row_width = extract_u32(cfg, "engram_row_width", default_row_w);
                s.engram_kv_dim = extract_u32(cfg, "engram_kv_dim", default_kv_dim);
                s.dspark_layers = extract_u32(cfg, "num_nextn_predict_layers", matched->default_dspark_layers);
                s.dspark_experts = extract_u32(cfg, "dspark_n_routed_experts", extract_u32(cfg, "dspark_experts", 128u));
                s.dspark_topk = extract_u32(cfg, "dspark_num_experts_per_tok", extract_u32(cfg, "dspark_topk", 3u));
                s.dspark_window = extract_u32(cfg, "sliding_window", 128u);
                s.dspark_rank = extract_u32(cfg, "dspark_markov_rank", extract_u32(cfg, "dspark_rank", matched->default_dspark_rank));
                s.dspark_noise_tok = extract_u32(cfg, "dspark_noise_token_id", matched->default_dspark_noise_tok);
                if (s.dspark_tap_layers.empty() && s.layers >= 3u) {
                    s.dspark_tap_layers = { s.layers - 3u, s.layers - 2u, s.layers - 1u };
                }
            } else if (matched->default_dspark_layers > 0u) {
                s.dspark_layers = matched->default_dspark_layers;
                s.dspark_rank = matched->default_dspark_rank;
                s.dspark_noise_tok = matched->default_dspark_noise_tok;
            }
        } else {
            s.family = ModelFamily::GenericFp4Moe;
            std::string mlp_act = extract_str(cfg, "mlp_hidden_act");
            if (mlp_act.empty()) mlp_act = extract_str(cfg, "hidden_act");
            if (mlp_act == "relu2") {
                s.act_mode = ActMode::ReLU2;
                s.has_gate_proj = false;
            } else if (mlp_act.find("softcap") != std::string::npos ||
                       fam_hint.find("softcapped_moe") != std::string::npos) {
                s.act_mode = ActMode::SoftcappedSwiGLU;
                s.act_limit = extract_f32(cfg, "gate_softcap", 4.0f);
                s.act_alpha = extract_f32(cfg, "up_softcap", 25.0f);
            } else {
                s.act_mode = ActMode::SwiGLU;
            }
        }

        return s;
    }

    static ModelSpec load_from_ckpt(const std::string& ckpt_dir, uint32_t tp = 2) {
        std::string path = ckpt_dir + "/config.json";
        std::ifstream ifs(path, std::ios::in | std::ios::binary);
        if (!ifs) {
            throw std::runtime_error("ModelSpec: failed to open " + path);
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        ModelSpec spec = load_from_json_string(oss.str(), tp);
        if (spec.layers == 0 || spec.hidden == 0 || spec.vocab == 0) {
            throw std::runtime_error("ModelSpec: missing required layers/hidden/vocab in " + path);
        }
        return spec;
    }

private:
    static size_t find_matching(const std::string& s, size_t open_pos, char oc, char cc) {
        int depth = 0;
        bool in_str = false, esc = false;
        for (size_t i = open_pos; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == oc) ++depth;
            else if (c == cc) {
                --depth;
                if (depth == 0) return i;
            }
        }
        return std::string::npos;
    }

    static size_t find_key_colon(const std::string& s, const std::string& key) {
        std::string pat = "\"" + key + "\"";
        size_t pos = 0;
        while (true) {
            size_t k = s.find(pat, pos);
            if (k == std::string::npos) return std::string::npos;
            size_t i = k + pat.size();
            while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
            if (i < s.size() && s[i] == ':') return i;
            pos = k + pat.size();
        }
    }

    static std::string extract_object(const std::string& s, const std::string& key) {
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return "";
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || s[i] != '{') return "";
        size_t end = find_matching(s, i, '{', '}');
        return (end == std::string::npos) ? "" : s.substr(i, end - i + 1);
    }

    static std::string extract_str(const std::string& s, const std::string& key) {
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return "";
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || s[i] != '"') return "";
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) ++i;
            out.push_back(s[i++]);
        }
        return out;
    }

    static std::string extract_first_array_str(const std::string& s, const std::string& key) {
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return "";
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || s[i] != '[') return "";
        size_t q1 = s.find('"', i + 1);
        if (q1 == std::string::npos) return "";
        size_t q2 = s.find('"', q1 + 1);
        return (q2 == std::string::npos) ? "" : s.substr(q1 + 1, q2 - q1 - 1);
    }

    static uint32_t extract_u32(const std::string& s, const std::string& key, uint32_t def) {
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return def;
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return def;
        uint64_t val = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            val = val * 10u + static_cast<uint64_t>(s[i++] - '0');
        }
        return static_cast<uint32_t>(val);
    }

    static float extract_f32(const std::string& s, const std::string& key, float def) {
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return def;
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size()) return def;
        char* endp = nullptr;
        float v = std::strtof(s.c_str() + i, &endp);
        return (endp && endp > s.c_str() + i) ? v : def;
    }

    static std::vector<uint32_t> extract_u32_array(const std::string& s, const std::string& key) {
        std::vector<uint32_t> out;
        size_t col = find_key_colon(s, key);
        if (col == std::string::npos) return out;
        size_t i = col + 1;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= s.size() || s[i] != '[') return out;
        size_t end = find_matching(s, i, '[', ']');
        if (end == std::string::npos) return out;
        ++i;
        while (i < end) {
            while (i < end && !std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
            if (i >= end) break;
            uint32_t v = 0;
            while (i < end && std::isdigit(static_cast<unsigned char>(s[i]))) {
                v = v * 10u + static_cast<uint32_t>(s[i++] - '0');
            }
            out.push_back(v);
        }
        return out;
    }
};

} // namespace hybridafd
