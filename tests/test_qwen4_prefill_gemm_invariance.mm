// SPDX-License-Identifier: Apache-2.0
// Standalone Metal 4 row-count & tile-position bit-identity test for
// `metal/kernels/qwen4_prefill_gemm.metal` (BF16 + FP8-B128 grouped MMA prefill).
//
// Proves that every row produces bit-identical (0-ULP, exact uint16_t BF16) output
// whether evaluated alone (m_cnt=1), inside a partial tile (m_cnt=5,7,8,9,15), a full
// tile (m_cnt=16), or across multi-tile shuffled permutations at real Qwen4 dimensions
// (hidden=2048, inter=512).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct GroupedTile {
  uint32_t expert;
  uint32_t offset;
  uint32_t count;
  uint32_t pad;
};

struct GroupedArgs {
  uint32_t hidden, inter, e_start, e_count, topk, n_rows, n_tiles, act_mode;
  float scale_g, scale_u, scale_d, act_limit;
  float act_alpha, pad0, pad1, pad2;
};

static uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static uint16_t float_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

static float rand_uniform(uint64_t& rng, float lo, float hi) {
  double u = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>(lo + (hi - lo) * u);
}

static std::string read_file_str(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  NSString* fnName = [NSString stringWithUTF8String:name];
  id<MTLFunction> fn = [lib newFunctionWithName:fnName];
  if (!fn) {
    std::fprintf(stderr, "ERROR: Metal function not found: %s\n", name);
    std::exit(2);
  }
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso || err) {
    std::fprintf(stderr, "ERROR: PSO failed for %s: %s\n", name,
                 err ? err.localizedDescription.UTF8String : "unknown");
    std::exit(2);
  }
  return pso;
}

static void dispatch_gu_and_down(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_gu,
    id<MTLComputePipelineState> pso_down,
    id<MTLBuffer> buf_x,
    id<MTLBuffer> buf_wg,
    id<MTLBuffer> buf_sg,
    id<MTLBuffer> buf_wu,
    id<MTLBuffer> buf_su,
    id<MTLBuffer> buf_wd,
    id<MTLBuffer> buf_sd,
    id<MTLBuffer> buf_tiles,
    id<MTLBuffer> buf_slots,
    id<MTLBuffer> buf_act,
    id<MTLBuffer> buf_out,
    const GroupedArgs& args,
    uint32_t bn_gu = 32u,
    uint32_t bn_dn = 32u,
    uint32_t tg_threads = 128u) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  // 1. Gate + Up + SwiGLU
  [enc setComputePipelineState:pso_gu];
  [enc setBuffer:buf_x offset:0 atIndex:0];
  [enc setBuffer:buf_wg offset:0 atIndex:1];
  [enc setBuffer:buf_sg offset:0 atIndex:2];
  [enc setBuffer:buf_wu offset:0 atIndex:3];
  [enc setBuffer:buf_su offset:0 atIndex:4];
  [enc setBuffer:buf_tiles offset:0 atIndex:5];
  [enc setBuffer:buf_slots offset:0 atIndex:6];
  [enc setBuffer:buf_act offset:0 atIndex:7];
  [enc setBytes:&args length:sizeof(args) atIndex:8];
  MTLSize grid_gu = MTLSizeMake((args.inter + bn_gu - 1u) / bn_gu, args.n_tiles, 1);
  MTLSize tg = MTLSizeMake(tg_threads, 1, 1);
  [enc dispatchThreadgroups:grid_gu threadsPerThreadgroup:tg];

  // 2. Down projection
  [enc setComputePipelineState:pso_down];
  [enc setBuffer:buf_act offset:0 atIndex:0];
  [enc setBuffer:buf_wd offset:0 atIndex:1];
  [enc setBuffer:buf_sd offset:0 atIndex:2];
  [enc setBuffer:buf_tiles offset:0 atIndex:3];
  [enc setBuffer:buf_slots offset:0 atIndex:4];
  [enc setBuffer:buf_out offset:0 atIndex:5];
  [enc setBytes:&args length:sizeof(args) atIndex:6];
  MTLSize grid_dn = MTLSizeMake((args.hidden + bn_dn - 1u) / bn_dn, args.n_tiles, 1);
  [enc dispatchThreadgroups:grid_dn threadsPerThreadgroup:tg];

  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    std::fprintf(stderr, "ERROR: Metal command buffer failed (status=%ld)\n", (long)cb.status);
    std::exit(2);
  }
}

static float bf16_to_float(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static uint32_t detect_gpu_gen(id<MTLDevice> dev) {
  if (![dev respondsToSelector:@selector(architecture)]) return 0u;
  id arch = [dev performSelector:@selector(architecture)];
  if (!arch || ![arch respondsToSelector:@selector(name)]) return 0u;
  NSString* ns = [arch performSelector:@selector(name)];
  if (!ns) return 0u;
  std::string s = ns.UTF8String;
  size_t pos = s.find("applegpu_g");
  if (pos == std::string::npos) return 0u;
  uint32_t gen = 0u;
  for (size_t i = pos + 10; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
    gen = gen * 10u + uint32_t(s[i] - '0');
  }
  return gen;
}

static int run_family_test(
    const char* label,
    bool is_fp8,
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso_gu,
    id<MTLComputePipelineState> pso_down,
    uint32_t tile_bm = 16u,
    uint32_t bn_gu = 32u,
    uint32_t bn_dn = 32u,
    std::vector<uint16_t>* out_ref_capture = nullptr) {
  constexpr uint32_t HIDDEN = 2048;
  constexpr uint32_t INTER = 512;
  constexpr uint32_t N_EXPERTS = 4;
  constexpr uint32_t TOPK = 8;
  const uint32_t N_TOKENS = (tile_bm >= 64u) ? 40u : 16u;
  const uint32_t N_SLOTS = N_TOKENS * TOPK; // 128 (32/expert) or 320 (80/expert for BM=64)

  uint64_t rng = is_fp8 ? 0xF08B128ULL : 0xBF160042ULL;

  // Deterministic high-entropy BF16 input activations (16 tokens, top-8 routed -> 128 slots)
  std::vector<uint16_t> h_x(size_t(N_TOKENS) * HIDDEN);
  for (auto& v : h_x) v = float_to_bf16(rand_uniform(rng, -2.5f, 2.5f));

  id<MTLBuffer> buf_x = [dev newBufferWithBytes:h_x.data()
                                         length:h_x.size() * sizeof(uint16_t)
                                        options:MTLResourceStorageModeShared];

  id<MTLBuffer> buf_wg = nil, buf_wu = nil, buf_wd = nil;
  id<MTLBuffer> buf_sg = nil, buf_su = nil, buf_sd = nil;

  if (!is_fp8) {
    std::vector<uint16_t> h_wg(size_t(N_EXPERTS) * INTER * HIDDEN);
    std::vector<uint16_t> h_wu(size_t(N_EXPERTS) * INTER * HIDDEN);
    std::vector<uint16_t> h_wd(size_t(N_EXPERTS) * HIDDEN * INTER);
    for (auto& v : h_wg) v = float_to_bf16(rand_uniform(rng, -0.15f, 0.15f));
    for (auto& v : h_wu) v = float_to_bf16(rand_uniform(rng, -0.15f, 0.15f));
    for (auto& v : h_wd) v = float_to_bf16(rand_uniform(rng, -0.15f, 0.15f));
    float dummy_s = 1.0f;
    buf_wg = [dev newBufferWithBytes:h_wg.data() length:h_wg.size() * 2 options:MTLResourceStorageModeShared];
    buf_wu = [dev newBufferWithBytes:h_wu.data() length:h_wu.size() * 2 options:MTLResourceStorageModeShared];
    buf_wd = [dev newBufferWithBytes:h_wd.data() length:h_wd.size() * 2 options:MTLResourceStorageModeShared];
    buf_sg = [dev newBufferWithBytes:&dummy_s length:sizeof(float) options:MTLResourceStorageModeShared];
    buf_su = [dev newBufferWithBytes:&dummy_s length:sizeof(float) options:MTLResourceStorageModeShared];
    buf_sd = [dev newBufferWithBytes:&dummy_s length:sizeof(float) options:MTLResourceStorageModeShared];
  } else {
    std::vector<uint8_t> h_wg(size_t(N_EXPERTS) * INTER * HIDDEN);
    std::vector<uint8_t> h_wu(size_t(N_EXPERTS) * INTER * HIDDEN);
    std::vector<uint8_t> h_wd(size_t(N_EXPERTS) * HIDDEN * INTER);
    auto gen_fp8 = [&]() -> uint8_t {
      uint8_t b = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
      // Avoid NaN code (mag == 0x7F)
      if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
      return b;
    };
    for (auto& v : h_wg) v = gen_fp8();
    for (auto& v : h_wu) v = gen_fp8();
    for (auto& v : h_wd) v = gen_fp8();
    std::vector<float> h_sg(size_t(N_EXPERTS) * (INTER / 128) * (HIDDEN / 128));
    std::vector<float> h_su(size_t(N_EXPERTS) * (INTER / 128) * (HIDDEN / 128));
    std::vector<float> h_sd(size_t(N_EXPERTS) * (HIDDEN / 128) * (INTER / 128));
    for (auto& v : h_sg) v = rand_uniform(rng, 1e-4f, 5e-3f);
    for (auto& v : h_su) v = rand_uniform(rng, 1e-4f, 5e-3f);
    for (auto& v : h_sd) v = rand_uniform(rng, 1e-4f, 5e-3f);
    buf_wg = [dev newBufferWithBytes:h_wg.data() length:h_wg.size() options:MTLResourceStorageModeShared];
    buf_wu = [dev newBufferWithBytes:h_wu.data() length:h_wu.size() options:MTLResourceStorageModeShared];
    buf_wd = [dev newBufferWithBytes:h_wd.data() length:h_wd.size() options:MTLResourceStorageModeShared];
    buf_sg = [dev newBufferWithBytes:h_sg.data() length:h_sg.size() * 4 options:MTLResourceStorageModeShared];
    buf_su = [dev newBufferWithBytes:h_su.data() length:h_su.size() * 4 options:MTLResourceStorageModeShared];
    buf_sd = [dev newBufferWithBytes:h_sd.data() length:h_sd.size() * 4 options:MTLResourceStorageModeShared];
  }

  id<MTLBuffer> buf_act = [dev newBufferWithLength:size_t(N_SLOTS) * INTER * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_out = [dev newBufferWithLength:size_t(N_SLOTS) * HIDDEN * sizeof(uint16_t)
                                           options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_tiles = [dev newBufferWithLength:size_t(N_SLOTS) * sizeof(GroupedTile)
                                             options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_slots = [dev newBufferWithLength:size_t(N_SLOTS) * sizeof(uint32_t)
                                             options:MTLResourceStorageModeShared];

  // Assign each routed slot s = tok * TOPK + k an expert e = (tok + k) % N_EXPERTS (32 slots/expert)
  std::vector<uint32_t> slot_expert(N_SLOTS);
  for (uint32_t s = 0; s < N_SLOTS; ++s) {
    slot_expert[s] = ((s / TOPK) + (s % TOPK)) % N_EXPERTS;
  }

  // Step 1: Compute m_cnt=1 single-slot reference outputs for every slot s in [0..N_SLOTS)
  std::vector<uint16_t> ref_act(size_t(N_SLOTS) * INTER);
  std::vector<uint16_t> ref_out(size_t(N_SLOTS) * HIDDEN);
  for (uint32_t s = 0; s < N_SLOTS; ++s) {
    GroupedTile t{slot_expert[s], 0u, 1u, 0u};
    uint32_t slot = s;
    std::memcpy(buf_tiles.contents, &t, sizeof(t));
    std::memcpy(buf_slots.contents, &slot, sizeof(slot));
    std::memset(buf_act.contents, 0xA5, buf_act.length);
    std::memset(buf_out.contents, 0x5A, buf_out.length);

    GroupedArgs args{};
    args.hidden = HIDDEN;
    args.inter = INTER;
    args.e_start = 0;
    args.e_count = N_EXPERTS;
    args.topk = TOPK;
    args.n_rows = 1;
    args.n_tiles = 1;
    args.act_mode = 0;
    args.scale_g = args.scale_u = args.scale_d = 1.0f;
    args.act_limit = 0.0f;
    args.act_alpha = 1.702f;

    dispatch_gu_and_down(queue, pso_gu, pso_down, buf_x, buf_wg, buf_sg, buf_wu, buf_su,
                         buf_wd, buf_sd, buf_tiles, buf_slots, buf_act, buf_out, args, bn_gu, bn_dn,
                         (bn_gu >= 64u) ? 256u : 128u);
    const uint16_t* act_ptr = static_cast<const uint16_t*>(buf_act.contents);
    const uint16_t* out_ptr = static_cast<const uint16_t*>(buf_out.contents);
    std::memcpy(&ref_act[size_t(s) * INTER], &act_ptr[size_t(s) * INTER], INTER * sizeof(uint16_t));
    std::memcpy(&ref_out[size_t(s) * HIDDEN], &out_ptr[size_t(s) * HIDDEN], HIDDEN * sizeof(uint16_t));
  }
  if (out_ref_capture) *out_ref_capture = ref_out;

  // Step 2: Test tile counts spanning every SIMDgroup & BM boundary plus shuffled permutations.
  const std::vector<std::vector<uint32_t>> tile_patterns = (tile_bm >= 64u)
      ? std::vector<std::vector<uint32_t>>{
            {1, 15, 64},                  // single-row + 15-row + full BM=64 tile
            {5, 17, 31, 27},              // straddling 16-row and 32-row NAX boundaries
            {16, 16, 16, 32},             // exact NAX 16/32 boundaries
            {64, 16},                     // full BM=64 + tail
            {3, 19, 33, 25},              // odd cross-boundary chunks
            {63, 17},                     // BM-1 edge case
        }
      : std::vector<std::vector<uint32_t>>{
            {1, 15, 16},                  // single-row + 15-row remainder + full tile
            {5, 11, 7, 9},                // 5-token warm-chunk size + straddling 8-row SIMDgroup split
            {8, 8, 8, 8},                 // exact 8-row SIMDgroup boundaries
            {16, 16},                     // full BM=16 tiles
            {3, 5, 1, 7, 9, 2, 5},        // irregular multi-tile chunks
            {13, 4, 15},                  // cross-boundary + tail
            {6, 10, 14, 2},               // mixed even/odd tile sizes
        };

  size_t total_rows_checked = 0;
  size_t act_mismatches = 0;
  size_t out_mismatches = 0;

  for (size_t pi = 0; pi < tile_patterns.size(); ++pi) {
    const auto& pat = tile_patterns[pi];
    std::vector<GroupedTile> tiles;
    std::vector<uint32_t> slots;

    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
      std::vector<uint32_t> eslots;
      for (uint32_t s = 0; s < N_SLOTS; ++s) {
        if (slot_expert[s] == e) eslots.push_back(s);
      }
      // Deterministically permute slot ordering across every position 0..15
      for (size_t k = eslots.size(); k > 1; --k) {
        size_t j = static_cast<size_t>(splitmix64(rng) % k);
        std::swap(eslots[k - 1], eslots[j]);
      }
      uint32_t pos = 0;
      for (uint32_t cnt : pat) {
        uint32_t off = static_cast<uint32_t>(slots.size());
        tiles.push_back(GroupedTile{e, off, cnt, 0u});
        for (uint32_t c = 0; c < cnt; ++c) slots.push_back(eslots[pos++]);
      }
    }

    std::memcpy(buf_tiles.contents, tiles.data(), tiles.size() * sizeof(GroupedTile));
    std::memcpy(buf_slots.contents, slots.data(), slots.size() * sizeof(uint32_t));
    std::memset(buf_act.contents, 0xCC, buf_act.length);
    std::memset(buf_out.contents, 0x33, buf_out.length);

    GroupedArgs args{};
    args.hidden = HIDDEN;
    args.inter = INTER;
    args.e_start = 0;
    args.e_count = N_EXPERTS;
    args.topk = TOPK;
    args.n_rows = N_TOKENS;
    args.n_tiles = static_cast<uint32_t>(tiles.size());
    args.act_mode = 0;
    args.scale_g = args.scale_u = args.scale_d = 1.0f;
    args.act_limit = 0.0f;
    args.act_alpha = 1.702f;

    dispatch_gu_and_down(queue, pso_gu, pso_down, buf_x, buf_wg, buf_sg, buf_wu, buf_su,
                         buf_wd, buf_sd, buf_tiles, buf_slots, buf_act, buf_out, args, bn_gu, bn_dn,
                         (bn_gu >= 64u) ? 256u : 128u);

    const uint16_t* act_ptr = static_cast<const uint16_t*>(buf_act.contents);
    const uint16_t* out_ptr = static_cast<const uint16_t*>(buf_out.contents);

    for (uint32_t s = 0; s < N_SLOTS; ++s) {
      total_rows_checked++;
      for (uint32_t j = 0; j < INTER; ++j) {
        if (act_ptr[size_t(s) * INTER + j] != ref_act[size_t(s) * INTER + j]) {
          act_mismatches++;
        }
      }
      for (uint32_t j = 0; j < HIDDEN; ++j) {
        if (out_ptr[size_t(s) * HIDDEN + j] != ref_out[size_t(s) * HIDDEN + j]) {
          out_mismatches++;
        }
      }
    }
  }

  std::printf("[PASS=%s] %s: checked %zu permuted row evaluations across %zu tile patterns "
              "(hidden=%u, inter=%u): act_bit_mismatches=%zu, out_bit_mismatches=%zu\n",
              (act_mismatches == 0 && out_mismatches == 0) ? "true" : "false",
              label, total_rows_checked, tile_patterns.size(), HIDDEN, INTER,
              act_mismatches, out_mismatches);
  return (act_mismatches == 0 && out_mismatches == 0) ? 0 : 1;
}

struct GemvArgs {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t dst_stride;
  uint32_t col_off;
  uint32_t split_k;
};

struct HcOpsArgs {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t cols;
  uint32_t flag;
  uint32_t gate_stride;
  uint32_t gate_dim;
  float eps;
};

struct QsaFlashArgs {
  uint32_t rows;
  uint32_t heads;
  uint32_t kvh;
  uint32_t ids_stride;
  float scale;
  uint32_t pad[3];
};

struct IdxScoreArgs {
  uint32_t rows;
  uint32_t nb;
  uint32_t hi;
  uint32_t top;
};

struct GdnPrefillArgs {
  uint32_t rows;
  uint32_t nk;
  uint32_t nv;
  uint32_t norm_round;
  uint32_t conv_round;
  uint32_t gate_is_sigmoid;
  float eps;
  uint32_t pad;
};

struct GdnWyArgs {
  uint32_t rows;
  uint32_t nk;
  uint32_t nv;
  uint32_t n_chunks;
  uint32_t norm_round;
  uint32_t conv_round;
  uint32_t gate_is_sigmoid;
  float eps;
};

static int compare_bf16_vec(const char* name,
                            const uint16_t* got,
                            const uint16_t* ref,
                            size_t n,
                            double min_cos,
                            float max_abs_tol) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  float max_diff = 0.0f;
  size_t exact = 0;
  for (size_t i = 0; i < n; ++i) {
    if (got[i] == ref[i]) exact++;
    float a = bf16_to_float(got[i]);
    float b = bf16_to_float(ref[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "ERROR: [%s] non-finite at %zu: got=%g ref=%g\n", name, i, a, b);
      return 1;
    }
    max_diff = std::max(max_diff, std::fabs(a - b));
    dot += double(a) * double(b);
    na += double(a) * double(a);
    nb += double(b) * double(b);
  }
  double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  bool ok = (cos_sim >= min_cos) && (max_diff <= max_abs_tol);
  std::printf("[PASS=%s] %s: n=%zu exact=%zu (%.1f%%) max_abs=%.6f cos=%.8f\n",
              ok ? "true" : "false", name, n, exact, 100.0 * double(exact) / double(n), max_diff, cos_sim);
  if (!ok) {
    int shown = 0;
    for (size_t i = 0; i < n && shown < 8; ++i) {
      if (got[i] != ref[i]) {
        std::printf("  diff[%zu]: got=%.6f (0x%04x) ref=%.6f (0x%04x)\n",
                    i, bf16_to_float(got[i]), got[i], bf16_to_float(ref[i]), ref[i]);
        shown++;
      }
    }
  }
  return ok ? 0 : 1;
}

static int compare_f32_vec(const char* name,
                           const float* got,
                           const float* ref,
                           size_t n,
                           double min_cos,
                           float max_abs_tol) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  float max_diff = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float a = got[i], b = ref[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "ERROR: [%s] non-finite at %zu: got=%g ref=%g\n", name, i, a, b);
      return 1;
    }
    max_diff = std::max(max_diff, std::fabs(a - b));
    dot += double(a) * double(b);
    na += double(a) * double(a);
    nb += double(b) * double(b);
  }
  double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
  bool ok = (cos_sim >= min_cos) && (max_diff <= max_abs_tol);
  std::printf("[PASS=%s] %s: n=%zu max_abs=%.6f cos=%.8f\n",
              ok ? "true" : "false", name, n, max_diff, cos_sim);
  return ok ? 0 : 1;
}

static int run_standalone_kernel_parity_tests(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    MTLCompileOptions* opts,
    const std::string& repo_root,
    bool hw_has_nax) {
  int rc = 0;
  std::string q4_base = read_file_str(repo_root + "/metal/kernels/common/nax_frag.metal") + "\n" +
                        read_file_str(repo_root + "/coordinators/qwen4/qwen4_metal_kernels.metal");

  // Always verify non-NAX (M4 Pro fallback) compilation of qwen4_metal_kernels.metal!
  NSError* err = nil;
  id<MTLLibrary> fb_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:q4_base.c_str()]
                                            options:opts
                                              error:&err];
  if (!fb_lib) {
    std::fprintf(stderr, "ERROR: qwen4_metal_kernels.metal non-NAX compile failed: %s\n",
                 err ? err.localizedDescription.UTF8String : "unknown");
    return 1;
  }
  std::printf("[PASS=true] qwen4_metal_kernels(non-NAX fallback compile)\n");

  // Universal Wave-2 fused kernel: q4_metal_hc_wb_norm_inject (flag=7: wb + round_mid + inject)
  {
    id<MTLComputePipelineState> pso = make_pso(dev, fb_lib, "q4_metal_hc_wb_norm_inject");
    constexpr uint32_t R = 17, D = 256, S = 4;
    uint64_t rng = 0x48435742ULL;
    std::vector<uint16_t> h(R * S * D), br(R * D), inj_prev(R * S), inj_w(S * S * D);
    std::vector<float> nw(S * D);
    for (auto& v : h) v = float_to_bf16(rand_uniform(rng, -1.5f, 1.5f));
    for (auto& v : br) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
    for (auto& v : inj_prev) v = float_to_bf16(rand_uniform(rng, 0.1f, 1.8f));
    for (auto& v : inj_w) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
    for (auto& v : nw) v = rand_uniform(rng, 0.5f, 1.5f);

    std::vector<uint16_t> ref_h = h, ref_normed(R * S * D), ref_inj(R * S);
    const float eps = 1e-6f;
    for (uint32_t r = 0; r < R; ++r) {
      for (uint32_t s = 0; s < S; ++s) {
        float g = bf16_to_float(inj_prev[r * S + s]);
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
          float res = bf16_to_float(ref_h[(r * S + s) * D + d]);
          float x = bf16_to_float(br[r * D + d]);
          uint16_t hbf = float_to_bf16(res + bf16_to_float(float_to_bf16(x * g)));
          ref_h[(r * S + s) * D + d] = hbf;
          float hv = bf16_to_float(hbf);
          ss += double(hv) * double(hv);
        }
        float rv = 1.0f / std::sqrt(float(ss) / float(D) + eps);
        for (uint32_t d = 0; d < D; ++d) {
          float hv = bf16_to_float(ref_h[(r * S + s) * D + d]);
          ref_normed[(r * S + s) * D + d] = float_to_bf16((hv * rv) * nw[s * D + d]);
        }
      }
      for (uint32_t o = 0; o < S; ++o) {
        float acc = 0.0f;
        for (uint32_t c = 0; c < S * D; ++c) {
          acc += bf16_to_float(ref_normed[r * S * D + c]) * bf16_to_float(inj_w[o * S * D + c]);
        }
        float raw_bf = bf16_to_float(float_to_bf16(acc));
        float divided = bf16_to_float(float_to_bf16(raw_bf * 0.25f));
        float e = std::exp(-std::fabs(divided));
        float val = 2.0f * bf16_to_float(float_to_bf16((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        ref_inj[r * S + o] = float_to_bf16(val);
      }
    }

    id<MTLBuffer> b_h = [dev newBufferWithBytes:h.data() length:h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_br = [dev newBufferWithBytes:br.data() length:br.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ip = [dev newBufferWithBytes:inj_prev.data() length:inj_prev.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_nw = [dev newBufferWithBytes:nw.data() length:nw.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_no = [dev newBufferWithLength:ref_normed.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_iw = [dev newBufferWithBytes:inj_w.data() length:inj_w.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_io = [dev newBufferWithLength:ref_inj.size() * 2 options:MTLResourceStorageModeShared];
    HcOpsArgs a{R, D, S, S * D, 7u, 0u, 0u, eps};
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_h offset:0 atIndex:0];
    [enc setBuffer:b_br offset:0 atIndex:1];
    [enc setBuffer:b_ip offset:0 atIndex:2];
    [enc setBuffer:b_nw offset:0 atIndex:3];
    [enc setBuffer:b_no offset:0 atIndex:4];
    [enc setBuffer:b_iw offset:0 atIndex:5];
    [enc setBuffer:b_io offset:0 atIndex:6];
    [enc setBytes:&a length:sizeof(a) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    rc |= compare_bf16_vec("hc_wb_norm_inject.H", (const uint16_t*)b_h.contents, ref_h.data(), ref_h.size(), 0.999999, 1e-4f);
    rc |= compare_bf16_vec("hc_wb_norm_inject.NORMED", (const uint16_t*)b_no.contents, ref_normed.data(), ref_normed.size(), 0.99999, 2e-2f);
    rc |= compare_bf16_vec("hc_wb_norm_inject.INJ", (const uint16_t*)b_io.contents, ref_inj.data(), ref_inj.size(), 0.99999, 2e-2f);
  }

  if (!hw_has_nax) return rc;

  // NAX compilation of qwen4_metal_kernels.metal
  std::string q4_nax = "#define HYBRIDAFD_USE_NAX 1\n" + q4_base;
  id<MTLLibrary> nlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:q4_nax.c_str()]
                                          options:opts
                                            error:&err];
  if (!nlib) {
    std::fprintf(stderr, "ERROR: qwen4_metal_kernels.metal NAX compile failed: %s\n",
                 err ? err.localizedDescription.UTF8String : "unknown");
    return 1;
  }

  // A. Dense NAX 64x128 (SWIZ=4 path: 512x1024x256 + tail path: 67x192x256) and 32x64 (35x128x128)
  {
    id<MTLComputePipelineState> p64 = make_pso(dev, nlib, "q4_metal_gemm_bf16_nax_64x128");
    id<MTLComputePipelineState> p32 = make_pso(dev, nlib, "q4_metal_gemm_bf16_nax_32x64");
    auto run_gemm = [&](const char* name, id<MTLComputePipelineState> pso, uint32_t M, uint32_t N, uint32_t K, uint32_t bm, uint32_t bn) {
      uint64_t rng = 0x64128000ULL ^ (uint64_t(M) << 16) ^ N;
      std::vector<uint16_t> x(size_t(M) * K), w(size_t(N) * K), ref(size_t(M) * N);
      for (auto& v : x) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : w) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          for (uint32_t k = 0; k < K; ++k) acc += bf16_to_float(x[size_t(m) * K + k]) * bf16_to_float(w[size_t(n) * K + k]);
          ref[size_t(m) * N + n] = float_to_bf16(acc);
        }
      }
      id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> by = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      GemvArgs a{M, N, K, N, 0u, 1u};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx offset:0 atIndex:0];
      [enc setBuffer:bw offset:0 atIndex:1];
      [enc setBuffer:by offset:0 atIndex:2];
      [enc setBytes:&a length:sizeof(a) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1) / bn, (M + bm - 1) / bm, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      return compare_bf16_vec(name, (const uint16_t*)by.contents, ref.data(), ref.size(), 0.99999, 5e-2f);
    };
    rc |= run_gemm("gemm_bf16_nax_64x128(swiz4_512x1024x256)", p64, 512, 1024, 256, 64, 128);
    rc |= run_gemm("gemm_bf16_nax_64x128(tail_67x192x256)", p64, 67, 192, 256, 64, 128);
    rc |= run_gemm("gemm_bf16_nax_32x64(tail_35x128x128)", p32, 35, 128, 128, 32, 64);
  }

  // B. Wave-2 NAX Fused Kernels: dense_gu_swiglu, hc_down_act, hc_up_mix, small_n_pair_nax
  {
    id<MTLComputePipelineState> p_gu = make_pso(dev, nlib, "q4_metal_dense_gu_swiglu_nax");
    id<MTLComputePipelineState> p_hd = make_pso(dev, nlib, "q4_metal_hc_down_act_nax");
    id<MTLComputePipelineState> p_hu = make_pso(dev, nlib, "q4_metal_hc_up_mix_nax");
    id<MTLComputePipelineState> p_pr = make_pso(dev, nlib, "q4_metal_gemm_bf16_small_n_pair_nax");

    // B1: dense_gu_swiglu_nax (M=67 covers both full 64-row fast path and 3-row tail!)
    {
      constexpr uint32_t M = 67, N = 128, K = 128;
      uint64_t rng = 0x517101ULL;
      std::vector<uint16_t> x(M * K), wg(N * K), wu(N * K), ref(M * N);
      for (auto& v : x) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : wg) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (auto& v : wu) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          float ag = 0.0f, au = 0.0f;
          for (uint32_t k = 0; k < K; ++k) {
            float xv = bf16_to_float(x[m * K + k]);
            ag += xv * bf16_to_float(wg[n * K + k]);
            au += xv * bf16_to_float(wu[n * K + k]);
          }
          float gv = bf16_to_float(float_to_bf16(ag));
          float uv = bf16_to_float(float_to_bf16(au));
          float silu = bf16_to_float(float_to_bf16(gv / (1.0f + std::exp(-gv))));
          ref[m * N + n] = float_to_bf16(silu * uv);
        }
      }
      id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bwg = [dev newBufferWithBytes:wg.data() length:wg.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bwu = [dev newBufferWithBytes:wu.data() length:wu.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> by = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      GemvArgs a{M, N, K, N, 0u, 1u};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_gu];
      [enc setBuffer:bx offset:0 atIndex:0];
      [enc setBuffer:bwg offset:0 atIndex:1];
      [enc setBuffer:bwu offset:0 atIndex:2];
      [enc setBuffer:by offset:0 atIndex:3];
      [enc setBytes:&a length:sizeof(a) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(N / 128, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      rc |= compare_bf16_vec("dense_gu_swiglu_nax(67x128x128)", (const uint16_t*)by.contents, ref.data(), ref.size(), 0.99999, 5e-2f);
    }

    // B2: hc_down_act_nax (M=67, N=64, K=128, streams=4)
    {
      constexpr uint32_t M = 67, N = 64, K = 128, S = 4;
      uint64_t rng = 0x4843444EULL;
      std::vector<uint16_t> x(M * K), w(N * K), ref(M * N);
      for (auto& v : x) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : w) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          for (uint32_t k = 0; k < K; ++k) acc += bf16_to_float(x[m * K + k]) * bf16_to_float(w[n * K + k]);
          float div = bf16_to_float(float_to_bf16(bf16_to_float(float_to_bf16(acc)) * (1.0f / float(S))));
          float e = std::exp(-std::fabs(div));
          ref[m * N + n] = float_to_bf16((div < 0.0f ? div * e : div) / (1.0f + e));
        }
      }
      id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> by = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      GemvArgs a{M, N, K, N, 0u, S};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_hd];
      [enc setBuffer:bx offset:0 atIndex:0];
      [enc setBuffer:bw offset:0 atIndex:1];
      [enc setBuffer:by offset:0 atIndex:2];
      [enc setBytes:&a length:sizeof(a) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      rc |= compare_bf16_vec("hc_down_act_nax(67x64x128)", (const uint16_t*)by.contents, ref.data(), ref.size(), 0.99999, 2e-2f);
    }

    // B3: hc_up_mix_nax (M=67, D=128, K=128, streams=4)
    {
      constexpr uint32_t M = 67, D = 128, K = 128, S = 4;
      uint64_t rng = 0x48435550ULL;
      std::vector<uint16_t> low(M * K), wup(S * D * K), normed(M * S * D), ref(M * D);
      for (auto& v : low) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : wup) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (auto& v : normed) v = float_to_bf16(rand_uniform(rng, -1.5f, 1.5f));
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
          float tot = 0.0f;
          for (uint32_t s = 0; s < S; ++s) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_float(low[m * K + k]) * bf16_to_float(wup[(s * D + d) * K + k]);
            float u = bf16_to_float(float_to_bf16(acc));
            float sig = bf16_to_float(float_to_bf16(1.0f / (1.0f + std::exp(-u))));
            tot += bf16_to_float(float_to_bf16(sig * bf16_to_float(normed[(m * S + s) * D + d])));
          }
          ref[m * D + d] = float_to_bf16(tot / float(S));
        }
      }
      id<MTLBuffer> bl = [dev newBufferWithBytes:low.data() length:low.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw = [dev newBufferWithBytes:wup.data() length:wup.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bn = [dev newBufferWithBytes:normed.data() length:normed.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bm = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      GemvArgs a{M, D, K, D, 0u, S};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_hu];
      [enc setBuffer:bl offset:0 atIndex:0];
      [enc setBuffer:bw offset:0 atIndex:1];
      [enc setBuffer:bn offset:0 atIndex:2];
      [enc setBuffer:bm offset:0 atIndex:3];
      [enc setBytes:&a length:sizeof(a) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(D / 128, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      rc |= compare_bf16_vec("hc_up_mix_nax(67x128x128)", (const uint16_t*)bm.contents, ref.data(), ref.size(), 0.99999, 2e-2f);
    }

    // B4: gemm_bf16_small_n_pair_nax (M=67, N=32 each, K=128)
    {
      constexpr uint32_t M = 67, N = 32, K = 128;
      uint64_t rng = 0x50414952ULL;
      std::vector<uint16_t> x(M * K), w0(N * K), w1(N * K), ref(M * 2 * N);
      for (auto& v : x) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : w0) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (auto& v : w1) v = float_to_bf16(rand_uniform(rng, -0.2f, 0.2f));
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          float a0 = 0.0f, a1 = 0.0f;
          for (uint32_t k = 0; k < K; ++k) {
            float xv = bf16_to_float(x[m * K + k]);
            a0 += xv * bf16_to_float(w0[n * K + k]);
            a1 += xv * bf16_to_float(w1[n * K + k]);
          }
          ref[m * (2 * N) + n] = float_to_bf16(a0);
          ref[m * (2 * N) + N + n] = float_to_bf16(a1);
        }
      }
      id<MTLBuffer> bx = [dev newBufferWithBytes:x.data() length:x.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw0 = [dev newBufferWithBytes:w0.data() length:w0.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bw1 = [dev newBufferWithBytes:w1.data() length:w1.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> by = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      GemvArgs a{M, N, K, 2 * N, 0u, 1u};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_pr];
      [enc setBuffer:bx offset:0 atIndex:0];
      [enc setBuffer:bw0 offset:0 atIndex:1];
      [enc setBuffer:bw1 offset:0 atIndex:2];
      [enc setBuffer:by offset:0 atIndex:3];
      [enc setBytes:&a length:sizeof(a) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(1, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      rc |= compare_bf16_vec("gemm_bf16_small_n_pair_nax(67x64x128)", (const uint16_t*)by.contents, ref.data(), ref.size(), 0.99999, 5e-2f);
    }
  }

  // C. NAX QSA Flash (G=8, D=256, dense + sparse) & Indexer Scores NAX
  {
    id<MTLComputePipelineState> p_qsa = make_pso(dev, nlib, "q4_metal_qsa_flash_nax");
    id<MTLComputePipelineState> p_idx = make_pso(dev, nlib, "q4_metal_idx_scores_nax");

    // C1: q4_metal_qsa_flash_nax (rows=4, heads=16, kvh=2 -> G=8, D=256, kv_len=529)
    {
      constexpr uint32_t R = 4, H = 16, KVH = 2, D = 256, KVLEN = 529, IDS_STRIDE = 288;
      const float scale = 1.0f / std::sqrt(float(D));
      uint64_t rng = 0x51534100ULL;
      std::vector<uint16_t> q(R * H * D), kc(KVLEN * KVH * D), vc(KVLEN * KVH * D), ref(R * H * D);
      for (auto& v : q) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : kc) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : vc) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      std::vector<int32_t> nk = {17, 257, 45, 79};
      std::vector<int32_t> sparse = {0, 0, 1, 1};
      std::vector<int32_t> ids(R * IDS_STRIDE, 0);
      for (uint32_t r = 0; r < R; ++r) {
        for (int32_t j = 0; j < nk[r]; ++j) {
          ids[r * IDS_STRIDE + j] = int32_t((j * 7 + r * 13) % KVLEN);
        }
      }
      for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t h = 0; h < H; ++h) {
          uint32_t kvh = h / (H / KVH);
          std::vector<float> scores(nk[r]);
          float mx = -1e30f;
          for (int32_t j = 0; j < nk[r]; ++j) {
            int32_t kp = sparse[r] ? ids[r * IDS_STRIDE + j] : j;
            float s = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
              float qv = bf16_to_float(float_to_bf16(bf16_to_float(q[(r * H + h) * D + d]) * scale));
              s += qv * bf16_to_float(kc[(size_t(kp) * KVH + kvh) * D + d]);
            }
            scores[j] = s;
            mx = std::max(mx, s);
          }
          float sum_p = 0.0f;
          std::vector<float> probs(nk[r]);
          for (int32_t j = 0; j < nk[r]; ++j) {
            probs[j] = std::exp(scores[j] - mx);
            sum_p += probs[j];
          }
          for (uint32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int32_t j = 0; j < nk[r]; ++j) {
              int32_t kp = sparse[r] ? ids[r * IDS_STRIDE + j] : j;
              acc += probs[j] * bf16_to_float(vc[(size_t(kp) * KVH + kvh) * D + d]);
            }
            ref[(r * H + h) * D + d] = float_to_bf16(acc / sum_p);
          }
        }
      }
      id<MTLBuffer> bq = [dev newBufferWithBytes:q.data() length:q.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bk = [dev newBufferWithBytes:kc.data() length:kc.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bv = [dev newBufferWithBytes:vc.data() length:vc.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithBytes:ids.data() length:ids.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bnk = [dev newBufferWithBytes:nk.data() length:nk.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bsp = [dev newBufferWithBytes:sparse.data() length:sparse.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bo = [dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];
      QsaFlashArgs a{R, H, KVH, IDS_STRIDE, scale, {0, 0, 0}};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_qsa];
      [enc setBuffer:bq offset:0 atIndex:0];
      [enc setBuffer:bk offset:0 atIndex:1];
      [enc setBuffer:bv offset:0 atIndex:2];
      [enc setBuffer:bi offset:0 atIndex:3];
      [enc setBuffer:bnk offset:0 atIndex:4];
      [enc setBuffer:bsp offset:0 atIndex:5];
      [enc setBuffer:bo offset:0 atIndex:6];
      [enc setBytes:&a length:sizeof(a) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(KVH, R, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      rc |= compare_bf16_vec("qsa_flash_nax(G=8_dense+sparse)", (const uint16_t*)bo.contents, ref.data(), ref.size(), 0.9999, 2e-2f);

      // Pack only this layer into a permuted slot, leaving guard space around
      // both regions. Include a dense page crossing and a sparse 32-key tail.
      if (cb.status != MTLCommandBufferStatusCompleted) return 1;
      auto paged = make_pso(dev, nlib, "q4_metal_qsa_flash_nax_paged");
      constexpr size_t row_bytes = KVH * D * sizeof(uint16_t), key_off = 256;
      constexpr size_t val_off = key_off + 256 * row_bytes + 256;
      const uint64_t page_bytes = val_off + 256 * row_bytes + 512;
      const uint32_t page_ids[] = {2, 0, 3};
      id<MTLBuffer> pages = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
      std::memset(pages.contents, 0xff, pages.length);
      std::memcpy((uint8_t*)pages.contents + 256, page_ids, sizeof(page_ids));
      id<MTLBuffer> pool = [dev newBufferWithLength:4 * page_bytes options:MTLResourceStorageModeShared];
      std::memset(pool.contents, 0xff, pool.length);
      for (size_t row = 0; row < KVLEN; ++row) {
        uint8_t* at = (uint8_t*)pool.contents + page_ids[row / 256] * page_bytes + row % 256 * row_bytes;
        std::memcpy(at + key_off, kc.data() + row * KVH * D, row_bytes);
        std::memcpy(at + val_off, vc.data() + row * KVH * D, row_bytes);
      }
      id<MTLBuffer> result = [dev newBufferWithLength:bo.length options:MTLResourceStorageModeShared];
      std::memset(result.contents, 0xff, result.length);
      cb = [queue commandBuffer];
      enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:paged];
      [enc setBuffer:bq offset:0 atIndex:0];
      [enc setBuffer:pool offset:key_off atIndex:1];
      [enc setBuffer:pool offset:val_off atIndex:2];
      [enc setBuffer:bi offset:0 atIndex:3];
      [enc setBuffer:bnk offset:0 atIndex:4];
      [enc setBuffer:bsp offset:0 atIndex:5];
      [enc setBuffer:result offset:0 atIndex:6];
      [enc setBytes:&a length:sizeof(a) atIndex:7];
      [enc setBuffer:pages offset:256 atIndex:8];
      [enc setBytes:&page_bytes length:sizeof(page_bytes) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(KVH, R, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      const bool same = cb.status == MTLCommandBufferStatusCompleted &&
                        std::memcmp(result.contents, bo.contents, bo.length) == 0;
      std::printf("[PASS=%s] qsa_flash_nax_paged 0-ULP contiguous equality\n", same ? "true" : "false");
      if (!same) return 1;

    }

    // C2: q4_metal_idx_scores_nax (rows=65, nb=130, hi=4, top=16)
    {
      constexpr uint32_t R = 65, NB = 130, HI = 4, TOP = 16, ID = 128;
      uint64_t rng = 0x1D5C02EULL;
      std::vector<uint16_t> q(R * HI * ID), pooled(NB * ID);
      std::vector<int32_t> comp(R);
      std::vector<float> ref(R * NB, 0.0f);
      for (auto& v : q) v = float_to_bf16(rand_uniform(rng, -1.0f, 1.0f));
      for (auto& v : pooled) v = float_to_bf16(rand_uniform(rng, -0.5f, 0.5f));
      for (uint32_t r = 0; r < R; ++r) comp[r] = int32_t(20 + r); // > TOP=16, <= NB
      const float inv_s = 1.0f / std::sqrt(float(ID));
      for (uint32_t r = 0; r < R; ++r) {
        for (int32_t b = 0; b < comp[r]; ++b) {
          float s = 0.0f;
          for (uint32_t h = 0; h < HI; ++h) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < ID; ++d) {
              dot += bf16_to_float(q[(r * HI + h) * ID + d]) * bf16_to_float(pooled[size_t(b) * ID + d]);
            }
            if (dot > 0.0f) s += dot;
          }
          ref[r * NB + b] = s * inv_s;
        }
      }
      id<MTLBuffer> bq = [dev newBufferWithBytes:q.data() length:q.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bp = [dev newBufferWithBytes:pooled.data() length:pooled.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bc = [dev newBufferWithBytes:comp.data() length:comp.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bs = [dev newBufferWithLength:ref.size() * 4 options:MTLResourceStorageModeShared];
      std::memset(bs.contents, 0, bs.length);
      IdxScoreArgs a{R, NB, HI, TOP};
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_idx];
      [enc setBuffer:bq offset:0 atIndex:0];
      [enc setBuffer:bp offset:0 atIndex:1];
      [enc setBuffer:bc offset:0 atIndex:2];
      [enc setBuffer:bs offset:0 atIndex:3];
      [enc setBytes:&a length:sizeof(a) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NB + 127) / 128, (R + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      // Compare valid prefix [0..comp[r]) per row
      std::vector<float> got_v, ref_v;
      const float* sc_ptr = (const float*)bs.contents;
      for (uint32_t r = 0; r < R; ++r) {
        for (int32_t b = 0; b < comp[r]; ++b) {
          got_v.push_back(sc_ptr[r * NB + b]);
          ref_v.push_back(ref[r * NB + b]);
        }
      }
      rc |= compare_f32_vec("idx_scores_nax(65x130x4)", got_v.data(), ref_v.data(), got_v.size(), 0.99999, 5e-2f);

      // Only 84 out of 130 pooled rows exist. The unallocated suffix has
      // invalid page IDs, so an over-read cannot accidentally pass as padding.
      if (cb.status != MTLCommandBufferStatusCompleted) return 1;
      auto paged = make_pso(dev, nlib, "q4_metal_idx_scores_nax_paged");
      constexpr uint32_t per_page = 32;
      const uint64_t page_bytes = 256 + per_page * ID * 2 + 1024;
      const uint32_t page_ids[] = {3, 1, 0};
      id<MTLBuffer> pages = [dev newBufferWithLength:512 options:MTLResourceStorageModeShared];
      std::memset(pages.contents, 0xff, pages.length);
      std::memcpy((uint8_t*)pages.contents + 256, page_ids, sizeof(page_ids));
      id<MTLBuffer> pool = [dev newBufferWithLength:4 * page_bytes options:MTLResourceStorageModeShared];
      std::memset(pool.contents, 0xff, pool.length);
      for (int32_t row = 0; row < comp.back(); ++row) {
        uint8_t* at = (uint8_t*)pool.contents + page_bytes * page_ids[row / per_page] + 256;
        std::memcpy(at + row % per_page * ID * 2, pooled.data() + row * ID, ID * 2);
      }
      id<MTLBuffer> result = [dev newBufferWithLength:bs.length options:MTLResourceStorageModeShared];
      std::memset(result.contents, 0, result.length);
      cb = [queue commandBuffer];
      enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:paged];
      [enc setBuffer:bq offset:0 atIndex:0];
      [enc setBuffer:pool offset:256 atIndex:1];
      [enc setBuffer:bc offset:0 atIndex:2];
      [enc setBuffer:result offset:0 atIndex:3];
      [enc setBytes:&a length:sizeof(a) atIndex:4];
      [enc setBuffer:pages offset:256 atIndex:5];
      [enc setBytes:&page_bytes length:sizeof(page_bytes) atIndex:6];
      [enc setBytes:&per_page length:sizeof(per_page) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake((NB + 127) / 128, (R + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      const bool same = cb.status == MTLCommandBufferStatusCompleted &&
                        std::memcmp(result.contents, bs.contents, bs.length) == 0;
      std::printf("[PASS=%s] idx_scores_nax_paged 0-ULP contiguous equality\n", same ? "true" : "false");
      if (!same) return 1;

    }
  }

  // D. BF16 WY-NAX GDN v3 (rows=135 -> 64+64+7) vs Exact Scalar q4_metal_gdn_prefill
  {
    id<MTLComputePipelineState> p_ref  = make_pso(dev, nlib, "q4_metal_gdn_prefill");
    id<MTLComputePipelineState> p_prep = make_pso(dev, nlib, "q4_metal_gdn_wy_prep");
    id<MTLComputePipelineState> p_rec  = make_pso(dev, nlib, "q4_metal_gdn_wy_recur");
    id<MTLComputePipelineState> p_ng   = make_pso(dev, nlib, "q4_metal_gdn_wy_norm_gate");

    constexpr uint32_t R = 135, NK = 2, NV = 4, DK = 128, DV = 128, TAPS = 4, C_SZ = 64;
    const uint32_t NC = (R + C_SZ - 1) / C_SZ;
    const uint32_t C = 2 * NK * DK + NV * DV;
    const uint32_t PW = C + NV * DV + 2 * NV;
    uint64_t rng = 0x6D646E7633ULL;

    std::vector<uint16_t> P(size_t(R) * PW), CS(size_t(TAPS - 1) * C);
    std::vector<float> SIN(size_t(NV) * DV * DK), CW(size_t(C) * TAPS), ALOG(NV), DT(NV), NW(DV);
    for (auto& v : P) v = float_to_bf16(rand_uniform(rng, -0.35f, 0.35f));
    for (auto& v : CS) v = float_to_bf16(rand_uniform(rng, -0.25f, 0.25f));
    for (auto& v : SIN) v = rand_uniform(rng, -0.05f, 0.05f);
    for (auto& v : CW) v = rand_uniform(rng, -0.4f, 0.4f);
    for (auto& v : ALOG) v = rand_uniform(rng, -2.0f, -0.5f);
    for (auto& v : DT) v = rand_uniform(rng, -1.5f, 0.2f);
    for (auto& v : NW) v = rand_uniform(rng, 0.5f, 1.5f);

    id<MTLBuffer> bP = [dev newBufferWithBytes:P.data() length:P.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCS = [dev newBufferWithBytes:CS.data() length:CS.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSIN = [dev newBufferWithBytes:SIN.data() length:SIN.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCW = [dev newBufferWithBytes:CW.data() length:CW.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bALOG = [dev newBufferWithBytes:ALOG.data() length:ALOG.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bDT = [dev newBufferWithBytes:DT.data() length:DT.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bNW = [dev newBufferWithBytes:NW.data() length:NW.size() * 4 options:MTLResourceStorageModeShared];

    id<MTLBuffer> bOUT_ref = [dev newBufferWithLength:size_t(R) * NV * DV * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCSO_ref = [dev newBufferWithLength:CS.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSO_ref  = [dev newBufferWithLength:SIN.size() * 4 options:MTLResourceStorageModeShared];

    id<MTLBuffer> bOUT_wy = [dev newBufferWithLength:size_t(R) * NV * DV * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCSO_wy = [dev newBufferWithLength:CS.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSO_wy  = [dev newBufferWithLength:SIN.size() * 4 options:MTLResourceStorageModeShared];

    const size_t nblk = size_t(NV) * NC;
    id<MTLBuffer> bW   = [dev newBufferWithLength:nblk * C_SZ * DK * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bU   = [dev newBufferWithLength:nblk * C_SZ * DV * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQS  = [dev newBufferWithLength:nblk * C_SZ * DK * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bKE  = [dev newBufferWithLength:nblk * C_SZ * DK * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQK  = [dev newBufferWithLength:nblk * C_SZ * C_SZ * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bGE  = [dev newBufferWithLength:nblk * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bTMP = [dev newBufferWithLength:nblk * 2 * C_SZ * DK * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bYR  = [dev newBufferWithLength:size_t(R) * NV * DV * 2 options:MTLResourceStorageModeShared];

    GdnPrefillArgs pa{R, NK, NV, 1u, 1u, 0u, 1e-6f, 0u};
    GdnWyArgs wa{R, NK, NV, NC, 1u, 1u, 0u, 1e-6f};

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_ref];
      [enc setBuffer:bP offset:0 atIndex:0];
      [enc setBuffer:bCS offset:0 atIndex:1];
      [enc setBuffer:bSIN offset:0 atIndex:2];
      [enc setBuffer:bCW offset:0 atIndex:3];
      [enc setBuffer:bALOG offset:0 atIndex:4];
      [enc setBuffer:bDT offset:0 atIndex:5];
      [enc setBuffer:bNW offset:0 atIndex:6];
      [enc setBuffer:bOUT_ref offset:0 atIndex:7];
      [enc setBuffer:bCSO_ref offset:0 atIndex:8];
      [enc setBuffer:bSO_ref offset:0 atIndex:9];
      [enc setBytes:&pa length:sizeof(pa) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake(NV, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      [enc endEncoding];
    }
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_prep];
      [enc setBuffer:bP offset:0 atIndex:0];
      [enc setBuffer:bCS offset:0 atIndex:1];
      [enc setBuffer:bCW offset:0 atIndex:2];
      [enc setBuffer:bALOG offset:0 atIndex:3];
      [enc setBuffer:bDT offset:0 atIndex:4];
      [enc setBuffer:bCSO_wy offset:0 atIndex:5];
      [enc setBuffer:bW offset:0 atIndex:6];
      [enc setBuffer:bU offset:0 atIndex:7];
      [enc setBuffer:bQS offset:0 atIndex:8];
      [enc setBuffer:bKE offset:0 atIndex:9];
      [enc setBuffer:bQK offset:0 atIndex:10];
      [enc setBuffer:bGE offset:0 atIndex:11];
      [enc setBuffer:bTMP offset:0 atIndex:12];
      [enc setBytes:&wa length:sizeof(wa) atIndex:13];
      [enc dispatchThreadgroups:MTLSizeMake(NC, NV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:p_rec];
      [enc setBuffer:bSIN offset:0 atIndex:0];
      [enc setBuffer:bW offset:0 atIndex:1];
      [enc setBuffer:bU offset:0 atIndex:2];
      [enc setBuffer:bQS offset:0 atIndex:3];
      [enc setBuffer:bKE offset:0 atIndex:4];
      [enc setBuffer:bQK offset:0 atIndex:5];
      [enc setBuffer:bGE offset:0 atIndex:6];
      [enc setBuffer:bYR offset:0 atIndex:7];
      [enc setBuffer:bSO_wy offset:0 atIndex:8];
      [enc setBytes:&wa length:sizeof(wa) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake(NV, DV / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc setComputePipelineState:p_ng];
      [enc setBuffer:bYR offset:0 atIndex:0];
      [enc setBuffer:bP offset:0 atIndex:1];
      [enc setBuffer:bNW offset:0 atIndex:2];
      [enc setBuffer:bOUT_wy offset:0 atIndex:3];
      [enc setBytes:&wa length:sizeof(wa) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(NV, (R + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];

    rc |= compare_bf16_vec("gdn_wy_nax_v3.CSO(rows=135)", (const uint16_t*)bCSO_wy.contents, (const uint16_t*)bCSO_ref.contents, CS.size(), 0.999999, 1e-4f);
    rc |= compare_bf16_vec("gdn_wy_nax_v3.OUT(rows=135)", (const uint16_t*)bOUT_wy.contents, (const uint16_t*)bOUT_ref.contents, size_t(R) * NV * DV, 0.9995, 5e-2f);
    rc |= compare_f32_vec("gdn_wy_nax_v3.SO(rows=135)", (const float*)bSO_wy.contents, (const float*)bSO_ref.contents, SIN.size(), 0.9995, 5e-2f);
  }

  return rc;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string repo_root = (argc >= 2) ? argv[1] : ".";
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "SKIP: no Metal device available\n");
      return 0;
    }
    std::printf("Metal device: %s\n", dev.name.UTF8String);

    std::string common_src = read_file_str(repo_root + "/metal/kernels/fp4_common.metal") + "\n" +
                             read_file_str(repo_root + "/metal/kernels/common/nax_frag.metal") + "\n" +
                             read_file_str(repo_root + "/metal/kernels/qwen4_prefill_gemm.metal");

    // 1. Always verify simdgroup fallback compilation & 0-ULP invariance (no HYBRIDAFD_USE_NAX).
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
    }
    if (@available(macOS 26.0, *)) {
      opts.languageVersion = MTLLanguageVersion4_0;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:common_src.c_str()]
                                           options:opts
                                             error:&err];
    if (!lib) {
      std::fprintf(stderr, "ERROR: Metal fallback compile failed: %s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
      return 2;
    }

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLComputePipelineState> bf16_gu = make_pso(dev, lib, "qwen4_bf16_gate_up_glu_mma_prefill");
    id<MTLComputePipelineState> bf16_dn = make_pso(dev, lib, "qwen4_bf16_down_proj_mma_prefill");
    id<MTLComputePipelineState> fp8_gu  = make_pso(dev, lib, "qwen4_fp8_gate_up_glu_mma_prefill");
    id<MTLComputePipelineState> fp8_dn  = make_pso(dev, lib, "qwen4_fp8_down_proj_mma_prefill");

    int rc = 0;
    std::vector<uint16_t> simd_bf16_ref, simd_fp8_ref;
    rc |= run_family_test("qwen4_bf16_mma_prefill(simdgroup)", false, dev, queue, bf16_gu, bf16_dn, 16u, 32u, 32u, &simd_bf16_ref);
    rc |= run_family_test("qwen4_fp8_mma_prefill(simdgroup)", true, dev, queue, fp8_gu, fp8_dn, 16u, 32u, 32u, &simd_fp8_ref);

    // 2. On Apple M5+ (applegpu_g17+) with Metal 4, also verify Metal 4 NAX BM=64 path + accuracy vs simdgroup!
    const uint32_t gpu_gen = detect_gpu_gen(dev);
    const bool hw_has_nax = (gpu_gen >= 17u) && [dev respondsToSelector:@selector(newMTL4CommandQueue)];
    if (hw_has_nax) {
      std::string nax_src = "#define HYBRIDAFD_USE_NAX 1\n" + common_src;
      NSError* nerr = nil;
      id<MTLLibrary> nlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:nax_src.c_str()]
                                              options:opts
                                                error:&nerr];
      if (!nlib) {
        std::fprintf(stderr, "ERROR: Metal 4 NAX compile failed: %s\n",
                     nerr ? nerr.localizedDescription.UTF8String : "unknown");
        return 2;
      }
      id<MTLComputePipelineState> nax_bf16_gu = make_pso(dev, nlib, "qwen4_bf16_gate_up_glu_nax_prefill");
      id<MTLComputePipelineState> nax_bf16_dn = make_pso(dev, nlib, "qwen4_bf16_down_proj_nax_prefill");
      id<MTLComputePipelineState> nax_fp8_gu  = make_pso(dev, nlib, "qwen4_fp8_gate_up_glu_nax_prefill");
      id<MTLComputePipelineState> nax_fp8_dn  = make_pso(dev, nlib, "qwen4_fp8_down_proj_nax_prefill");

      std::vector<uint16_t> nax_bf16_ref, nax_fp8_ref;
      rc |= run_family_test("qwen4_bf16_nax_prefill(BM64)", false, dev, queue, nax_bf16_gu, nax_bf16_dn, 64u, 64u, 128u, &nax_bf16_ref);
      rc |= run_family_test("qwen4_fp8_nax_prefill(BM64)", true, dev, queue, nax_fp8_gu, nax_fp8_dn, 64u, 64u, 128u, &nax_fp8_ref);

      // Cross-check NAX vs simdgroup reference on identical first 16 tokens (same RNG seed!)
      auto check_equiv = [&](const char* name, bool is_fp8, id<MTLComputePipelineState> ngu, id<MTLComputePipelineState> ndn,
                             const std::vector<uint16_t>& simd_ref) {
        std::vector<uint16_t> nax16;
        (void)run_family_test(name, is_fp8, dev, queue, ngu, ndn, 16u, 64u, 128u, &nax16);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        size_t exact = 0;
        for (size_t i = 0; i < simd_ref.size(); ++i) {
          if (nax16[i] == simd_ref[i]) exact++;
          float a = bf16_to_float(nax16[i]);
          float b = bf16_to_float(simd_ref[i]);
          max_diff = std::max(max_diff, std::fabs(a - b));
          dot += double(a) * double(b);
          na += double(a) * double(a);
          nb += double(b) * double(b);
        }
        double cos_sim = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        std::printf("[EQUIV] %s vs simdgroup: exact=%zu/%zu (%.2f%%), max_abs_diff=%.6f, cosine=%.8f\n",
                    name, exact, simd_ref.size(), 100.0 * double(exact) / double(simd_ref.size()), max_diff, cos_sim);
        if (cos_sim < 0.99999) {
          std::fprintf(stderr, "ERROR: NAX vs simdgroup cosine similarity too low: %.8f\n", cos_sim);
          rc |= 1;
        }
      };
      check_equiv("nax_vs_simd_bf16", false, nax_bf16_gu, nax_bf16_dn, simd_bf16_ref);
      check_equiv("nax_vs_simd_fp8", true, nax_fp8_gu, nax_fp8_dn, simd_fp8_ref);
    } else {
      std::printf("[INFO] Non-NAX device (gen=%u): verified simdgroup fallback path.\n", gpu_gen);
    }

    // 3. Standalone qwen4_metal_kernels.metal parity suite (non-NAX compile + Wave-2 fused + NAX dense/QSA/GDN)
    rc |= run_standalone_kernel_parity_tests(dev, queue, opts, repo_root, hw_has_nax);
    return rc;
  }
}
