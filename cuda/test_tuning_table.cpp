// SPDX-License-Identifier: Apache-2.0
// Host-side C++17 unit test for cuda/tuning_table.cuh (runs without nvcc/GPU).
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tuning_table.cuh"

using namespace hybridafd::cuda_tuning;

int main() {
  // 1. Unloaded table must fall back to exact hardcoded defaults for all 9 ops.
  {
    TuningTable tbl;
    assert(!tbl.loaded());
    auto c1 = tbl.lookup("fp8_decode_tc", 1, 1280, 5120);
    assert(c1.nw == 8 && c1.mt == 1);
    auto c2 = tbl.lookup("fp8_decode_tc", 12, 5120, 5120);
    assert(c2.nw == 4 && c2.mt == 2);
    auto c3 = tbl.lookup("fp8_decode_tc", 24, 5120, 2304);
    assert(c3.nw == 2 && c3.mt == 4);
    auto c4 = tbl.lookup("fp8_decode_dual_tc", 4, 2560, 5120);
    assert(c4.nw == 8 && c4.mt == 1);
    auto c5 = tbl.lookup("bf16_decode_tc", 16, 1280, 5120);
    assert(c5.nw == 8 && c5.mt == 2);
    auto c6 = tbl.lookup("bf16_decode_tc", 8, 1280, 2048);
    assert(c6.nw == 4 && c6.mt == 1);
    auto c6q = tbl.lookup("q4_gemv_bf16_rows", 1, 2048, 2048);
    assert(c6q.nw == 4 && c6q.mt == 1);
    auto c6q_hi = tbl.lookup("q4_gemv_bf16_rows", 1, 2048, 4096);
    assert(c6q_hi.nw == 8 && c6q_hi.mt == 1);
    auto c7 = tbl.lookup("bf16_decode_splitk_tc", 8, 384, 5120);
    assert(c7.sk == 8 && c7.mt == 1);
    auto c8 = tbl.lookup("fp8_gemm_bm128_tc", 256, 5120, 5120);
    assert(c8.stages == 3);
    auto c9 = tbl.lookup("bf16_gemm_tc", 256, 1280, 5120);
    assert(c9.stages == 3);
    auto c10 = tbl.lookup("moe_gu_prefill", 128, 1152, 5120);
    assert(c10.stages == 2);
    auto c11 = tbl.lookup("moe_down_prefill", 128, 5120, 1152);
    assert(c11.stages == 3);
    auto c12 = tbl.lookup("bf16_lm_head_decode", 4, 64640, 5120);
    assert(c12.nw == 4 && c12.chunk_r == 4);
    auto c13 = tbl.lookup("fp4_decode", 8, 2560, 6144);
    assert(c13.nw == 8 && c13.mt == 1);
  }

  // 2. Load real live-tuned tuning/sm_120_mxfp4.json and tuning/sm_121_mxfp4.json.
  {
    TuningTable sm120;
    assert(sm120.load_from_file("tuning/sm_120_mxfp4.json"));
    assert(sm120.loaded());
    assert(sm120.schema_version() == "hybridafd.tuning.v1");
    assert(sm120.size() >= 27);

    auto a = sm120.lookup("fp8_decode_tc", 4, 1280, 5120);
    assert((a.nw == 2 || a.nw == 4 || a.nw == 8) && a.mt == 1);
    auto b = sm120.lookup("fp8_decode_tc", 10, 5120, 5120);
    assert((b.nw == 2 || b.nw == 4 || b.nw == 8) && b.mt == 2);
    auto c = sm120.lookup("fp8_decode_tc", 20, 5120, 2304);
    assert((c.nw == 2 || c.nw == 4 || c.nw == 8) && c.mt == 4);
    auto c_b8 = sm120.lookup("fp8_decode_tc", 4, 5120, 2304);
    assert(c_b8.nw == c.nw && c_b8.mt == 1);  // batch-invariant K-reduction nw
    auto d = sm120.lookup("bf16_decode_splitk_tc", 6, 384, 5120);
    assert((d.sk == 2 || d.sk == 4 || d.sk == 8) && d.mt == 1);
    auto s1 = sm120.lookup("fp8_gemm_bm128_tc", 256, 5120, 5120);
    assert(s1.stages == 2 || s1.stages == 3);
    auto s2 = sm120.lookup("bf16_gemm_tc", 256, 1280, 5120);
    assert(s2.stages == 2 || s2.stages == 3);
    auto s3 = sm120.lookup("moe_gu_prefill", 128, 1152, 5120);
    assert(s3.stages == 2 || s3.stages == 3);
    auto s4 = sm120.lookup("moe_down_prefill", 128, 5120, 1152);
    assert(s4.stages == 2 || s4.stages == 3);
    auto lm120 = sm120.lookup("bf16_lm_head_decode", 1, 64640, 5120);
    assert((lm120.nw == 4 || lm120.nw == 8) && (lm120.chunk_r == 4 || lm120.chunk_r == 8));
    auto lm120_b8 = sm120.lookup("bf16_lm_head_decode", 8, 64640, 5120);
    assert(lm120_b8.nw == lm120.nw && (lm120_b8.chunk_r == 4 || lm120_b8.chunk_r == 8));
    auto nv120 = sm120.lookup("fp4_decode", 12, 2560, 5120);
    assert((nv120.nw == 2 || nv120.nw == 4 || nv120.nw == 8) && nv120.mt == 2);
    auto nv120_b32 = sm120.lookup("fp4_decode", 32, 2560, 5120);
    assert(nv120_b32.nw == nv120.nw && nv120_b32.mt == 4);
    // Hero routed-MoE decode entries (qwen4_35b, dsv41, nemotron3_super, minimax_m3)
    auto q4_bf16 = sm120.lookup("bf16_decode_tc", 8, 512, 2048);
    assert((q4_bf16.nw == 4 || q4_bf16.nw == 8) && q4_bf16.mt == 1);
    auto q4_gemv_lo = sm120.lookup("q4_gemv_bf16_rows", 1, 2048, 2048);
    assert((q4_gemv_lo.nw == 4 || q4_gemv_lo.nw == 8) && q4_gemv_lo.mt == 1);
    auto q4_gemv_hi = sm120.lookup("q4_gemv_bf16_rows", 1, 2048, 4096);
    assert((q4_gemv_hi.nw == 4 || q4_gemv_hi.nw == 8) && q4_gemv_hi.mt == 1);
    auto q4_fp8 = sm120.lookup("fp8_decode_tc", 8, 512, 2048);
    assert((q4_fp8.nw == 2 || q4_fp8.nw == 4 || q4_fp8.nw == 8) && q4_fp8.mt == 1);
    auto nemo_fp4 = sm120.lookup("fp4_decode", 8, 2688, 1024);
    assert((nemo_fp4.nw == 2 || nemo_fp4.nw == 4 || nemo_fp4.nw == 8) && nemo_fp4.mt == 1);
    auto mm_fp4 = sm120.lookup("fp4_decode", 8, 3072, 6144);
    assert((mm_fp4.nw == 2 || mm_fp4.nw == 4 || mm_fp4.nw == 8) && mm_fp4.mt == 1);

    TuningTable sm121;
    assert(sm121.load_from_file("tuning/sm_121_mxfp4.json"));
    assert(sm121.size() >= 27);
    auto e = sm121.lookup("fp8_decode_dual_tc", 4, 2560, 5120);
    assert((e.nw == 2 || e.nw == 4 || e.nw == 8) && e.mt == 1);
    auto f = sm121.lookup("bf16_decode_tc", 12, 1280, 5120);
    assert((f.nw == 4 || f.nw == 8) && f.mt == 2);
    auto f_b8 = sm121.lookup("bf16_decode_tc", 4, 1280, 5120);
    assert(f_b8.nw == f.nw && f_b8.mt == 1);
    auto g = sm121.lookup("bf16_decode_splitk_tc", 8, 384, 5120);
    assert((g.sk == 2 || g.sk == 4 || g.sk == 8) && g.mt == 1);
    assert(sm121.lookup("fp8_gemm_bm128_tc", 256, 5120, 5120).stages >= 2);
    assert(sm121.lookup("bf16_gemm_tc", 256, 1280, 5120).stages >= 2);
    assert(sm121.lookup("moe_gu_prefill", 128, 1152, 5120).stages >= 2);
    assert(sm121.lookup("moe_down_prefill", 128, 5120, 1152).stages >= 2);
    auto lm121 = sm121.lookup("bf16_lm_head_decode", 1, 64640, 5120);
    assert((lm121.nw == 4 || lm121.nw == 8) && (lm121.chunk_r == 4 || lm121.chunk_r == 8));
    auto lm121_b8 = sm121.lookup("bf16_lm_head_decode", 8, 64640, 5120);
    assert(lm121_b8.nw == lm121.nw && (lm121_b8.chunk_r == 4 || lm121_b8.chunk_r == 8));
    auto nv121 = sm121.lookup("fp4_decode", 16, 2560, 5120);
    assert((nv121.nw == 2 || nv121.nw == 4 || nv121.nw == 8) && nv121.mt == 2);
  }

  // 3. Load tuning/defaults_mxfp4.json (Metal mxfp4 + all CUDA op defaults).
  {
    TuningTable defs;
    assert(defs.load_from_file("tuning/defaults_mxfp4.json"));
    auto c = defs.lookup("bf16_decode_splitk_tc", 1, 384, 5120);
    assert(c.sk == 8 && c.mt == 1);
    assert(defs.lookup("fp8_gemm_bm128_tc", 128, 5120, 5120).stages == 3);
    assert(defs.lookup("bf16_gemm_tc", 128, 1280, 5120).stages == 3);
    assert(defs.lookup("moe_gu_prefill", 128, 1152, 5120).stages == 2);
    assert(defs.lookup("moe_down_prefill", 128, 5120, 1152).stages == 3);
    auto lm = defs.lookup("bf16_lm_head_decode", 8, 64640, 5120);
    assert(lm.nw == 4 && lm.chunk_r == 4);
    auto nv = defs.lookup("fp4_decode", 8, 2560, 5120);
    assert(nv.nw == 8 && nv.mt == 1);
  }

  // 4. Safety clamping on MT, parity_ok=false rejection, invalid nw/sk/stages/chunk_r fallback, specificity.
  {
    const std::string custom = R"({
      "schema": "hybridafd.tuning.v1",
      "entries": [
        {"op": "fp8_decode_tc", "batch": 8, "N": 0, "K": 0, "cfg": {"nw": 2, "mt": 1, "sk": 1}, "parity_ok": true},
        {"op": "fp8_decode_tc", "batch": 8, "N": 5120, "K": 5120, "cfg": {"nw": 8, "mt": 1, "sk": 1}, "parity_ok": true},
        {"op": "fp8_decode_tc", "batch": 8, "N": 1280, "K": 5120, "cfg": {"nw": 2, "mt": 1, "sk": 1}, "parity_ok": false},
        {"op": "bf16_decode_splitk_tc", "batch": 8, "N": 384, "K": 5120, "cfg": {"nw": 2, "mt": 1, "sk": 99}, "parity_ok": true},
        {"op": "fp8_gemm_bm128_tc", "batch": 256, "N": 0, "K": 0, "cfg": {"nw": 8, "mt": 4, "sk": 1, "stages": 2}, "parity_ok": true},
        {"op": "moe_gu_prefill", "batch": 128, "N": 1152, "K": 5120, "cfg": {"nw": 8, "mt": 4, "sk": 1, "stages": 7}, "parity_ok": true},
        {"op": "bf16_lm_head_decode", "batch": 8, "N": 0, "K": 5120, "cfg": {"nw": 8, "mt": 1, "sk": 1, "chunk_r": 8}, "parity_ok": true},
        {"op": "bf16_lm_head_decode", "batch": 1, "N": 0, "K": 5120, "cfg": {"nw": 99, "mt": 1, "sk": 1, "chunk_r": 99}, "parity_ok": true}
      ]
    })";
    TuningTable tbl;
    assert(tbl.load_from_json_string(custom));

    // Exact (N,K) beats wildcard:
    auto exact = tbl.lookup("fp8_decode_tc", 4, 5120, 5120);
    assert(exact.nw == 8 && exact.mt == 1);
    // MT clamps upward when M=20 exceeds largest batch=8 entry's mt=1:
    auto clamped = tbl.lookup("fp8_decode_tc", 20, 5120, 5120);
    assert(clamped.nw == 8 && clamped.mt == 4);
    // parity_ok=false entry for (1280, 5120) skipped -> falls back to wildcard nw=2:
    auto skipped = tbl.lookup("fp8_decode_tc", 4, 1280, 5120);
    assert(skipped.nw == 2 && skipped.mt == 1);
    // Invalid sk=99 sanitizes back to default sk=8:
    auto bad_sk = tbl.lookup("bf16_decode_splitk_tc", 4, 384, 5120);
    assert(bad_sk.sk == 8 && bad_sk.mt == 1);
    // Valid stages=2 override honored:
    assert(tbl.lookup("fp8_gemm_bm128_tc", 128, 5120, 5120).stages == 2);
    // Invalid stages=7 sanitizes back to default stages=2 for moe_gu_prefill:
    assert(tbl.lookup("moe_gu_prefill", 64, 1152, 5120).stages == 2);
    // Valid lm_head override (nw=8, chunk_r=8) for batch=8:
    auto lm_ok = tbl.lookup("bf16_lm_head_decode", 4, 64640, 5120);
    assert(lm_ok.nw == 8 && lm_ok.chunk_r == 8);
    // Invalid lm_head values (nw=99, chunk_r=99) sanitize back to defaults (4, 4):
    auto lm_bad = tbl.lookup("bf16_lm_head_decode", 1, 64640, 5120);
    assert(lm_bad.nw == 4 && lm_bad.chunk_r == 4);
  }

  // 5. Reject wrong, unknown v0/v99, or missing schema safely (fail closed).
  {
    TuningTable bad;
    assert(!bad.load_from_json_string(R"({"schema":"wrong.v0","entries":[]})"));
    assert(!bad.loaded());
    assert(!bad.load_from_json_string(R"({"schema":"hybridafd.tuning.v0","entries":[{"op":"fp8_decode_tc","batch":8,"cfg":{"nw":8,"mt":1,"sk":1},"parity_ok":true}]})"));
    assert(!bad.loaded());
    assert(!bad.load_from_json_string(R"({"schema":"hybridafd.tuning.v99","entries":[{"op":"fp8_decode_tc","batch":8,"cfg":{"nw":8,"mt":1,"sk":1},"parity_ok":true}]})"));
    assert(!bad.loaded());
    assert(!bad.load_from_json_string(R"({"entries":[{"op":"fp8_decode_tc","batch":8,"cfg":{"nw":8,"mt":1,"sk":1},"parity_ok":true}]})"));
    assert(!bad.loaded());
  }

  // 6. HYBRIDAFD_TUNING_JSON env var integration.
  {
    assert(setenv("HYBRIDAFD_TUNING_JSON", "tuning/sm_121_mxfp4.json", 1) == 0);
    assert(init_from_env());
    const auto& gt = get_table();
    assert(gt.loaded());
    auto c = gt.lookup("bf16_decode_splitk_tc", 8, 384, 5120);
    assert(c.sk == 8 && c.mt == 1);
    auto g = gt.lookup("moe_gu_prefill", 128, 1152, 5120);
    assert(g.stages == 2);
    auto lm = gt.lookup("bf16_lm_head_decode", 1, 64640, 5120);
    assert(lm.nw == 4 && lm.chunk_r == 4);
    auto nv = gt.lookup("fp4_decode", 32, 2560, 5120);
    assert(nv.nw == 8 && nv.mt == 4);
    unsetenv("HYBRIDAFD_TUNING_JSON");
  }

  // 7. Extra top-level `provenance` and per-entry `stats` (including adversarial nested keys) are ignored cleanly.
  {
    const std::string with_prov_stats = R"({
      "schema": "hybridafd.tuning.v1",
      "stability_runs": 3,
      "stability_verified": true,
      "provenance": {
        "shader_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "warmup_cv_pct": 0.42,
        "interleaved_rounds": 15,
        "hysteresis_pct": 1.5,
        "entries": "nested_decoy_not_top_level"
      },
      "entries": [
        {
          "shape": "dsv41_decode",
          "op": "fp8_decode_tc",
          "batch": 8,
          "N": 5120,
          "K": 5120,
          "stats": {
            "iqr_us": 0.14,
            "cv_pct": 0.35,
            "paired_wins": 14,
            "paired_rounds": 15,
            "tie_break_reason": "clear_winner",
            "parity_ok": false,
            "N": 9999
          },
          "cfg": {"nw": 8, "mt": 1, "sk": 1},
          "parity_ok": true
        }
      ],
      "trailing_provenance": {"schema": "decoy.v0", "array": [1, 2, 3]}
    })";
    TuningTable tbl;
    assert(tbl.load_from_json_string(with_prov_stats));
    assert(tbl.schema_version() == "hybridafd.tuning.v1");
    assert(tbl.size() == 1);
    auto c = tbl.lookup("fp8_decode_tc", 4, 5120, 5120);
    assert(c.nw == 8 && c.mt == 1 && c.sk == 1);
  }

  std::printf("CUDA tuning_table.cuh host C++17 unit tests PASSED (all assertions ok)\n");
  return 0;
}
