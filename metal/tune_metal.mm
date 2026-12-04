// SPDX-License-Identifier: Apache-2.0
// Unified Objective-C++ Metal 4 Autotuning and Structural Search referee backend for HybridAFD.
//
// Supports production Metal 4 quantization families:
//   --quant affine4|affine8|mxfp4|nvfp4
//
// Build (< 1s):
//   /usr/bin/clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     metal/tune_metal.mm -o .local/tune_metal
//
// Modes:
//   --mode verify-zero-overhead --quant <q> [--shape <slug>] [--batches 1,2,4,8,16] [--out <json>]
//   --mode tune                 --quant <q> [--shape <slug>] [--batches 1,2,4,8,16] [--out <json>]
//   --mode eval-candidate       --quant <q> --candidate <path.metal> [--shape <slug>] [--batches 1,2,4,8,16] [--json]
//   --mode replay-tuning        --quant <q> --tuning <json> [--out <json>]
//
// Strictly bounds synthetic GPU memory footprint to <= 512 MiB so live inference is unaffected.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

enum class QuantKind {
  Affine4,
  Affine8,
  Mxfp4,
  Nvfp4,
};

struct FusedArgs {
  uint32_t hidden;
  uint32_t inter;
  uint32_t e_start;
  uint32_t e_count;
  uint32_t topk;
  uint32_t n_rows;
  float scale_g;
  float scale_u;
  float scale_d;
};

struct Fp4ExpertPtrs {
  uint64_t wg;
  uint64_t sg;
  uint64_t wu;
  uint64_t su;
  uint64_t wd;
  uint64_t sd;
  float s2_g;
  float s2_u;
  float s2_d;
  float pad;
};
static_assert(sizeof(Fp4ExpertPtrs) == 64, "Fp4ExpertPtrs must be 64 bytes");

struct GroupedArgs {
  uint32_t hidden;
  uint32_t inter;
  uint32_t e_start;
  uint32_t e_count;
  uint32_t topk;
  uint32_t n_rows;
  uint32_t n_tiles;
  uint32_t act_mode;
  float scale_g;
  float scale_u;
  float scale_d;
  float act_limit;
  float act_alpha;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(GroupedArgs) == 64, "GroupedArgs must be 64 bytes");

struct ShapeSpec {
  std::string name;
  uint32_t hidden;
  uint32_t inter;
  uint32_t topk;
  uint32_t num_experts;
  uint32_t k2;  // Reserved (0 for affine/FP4)
  bool use_ptrs = false;
  bool no_gate = false;
  uint32_t act_mode = 0;  // 0=SwiGLU, 1=ClampedSwiGLU, 2=SwiGLUOai, 3=ReLU2
  float act_limit = 0.0f;
  float act_alpha = 1.702f;
  float routed_scale = 1.0f;
  std::string model_id;
};

struct Tier1Config {
  uint32_t sg_per_tg;
  uint32_t rps;
  uint32_t k_unroll;
  uint32_t stage_x;

  bool operator==(const Tier1Config& o) const {
    return sg_per_tg == o.sg_per_tg && rps == o.rps &&
           k_unroll == o.k_unroll && stage_x == o.stage_x;
  }
  std::string key() const {
    std::ostringstream os;
    os << "sg" << sg_per_tg << "_rps" << rps << "_ku" << k_unroll << "_sx" << stage_x;
    return os.str();
  }
};

struct ParityResult {
  bool ok = false;
  bool dispatch_ok = true;
  uint64_t total_elements = 0;
  uint64_t mismatches = 0;
  uint64_t sentinel_untouched = 0;
  uint32_t max_ulp = 0;
  double exact_bf16_pct = 0.0;
  double max_abs_diff = 0.0;
};

struct BenchMetrics {
  double median_us = 0.0;
  double min_us = 0.0;
  double p90_us = 0.0;
  double q1_us = 0.0;
  double q3_us = 0.0;
  double iqr_us = 0.0;
  double mean_us = 0.0;
  double cv_pct = 0.0;
  double achieved_gbps = 0.0;
  double pct_of_memcpy = 0.0;
  double speedup_vs_baseline = 0.0;
  uint64_t active_bytes = 0;
  uint32_t n_uniq = 0;
};

struct SampleStats {
  double median_us = 0.0;
  double min_us = 0.0;
  double p90_us = 0.0;
  double q1_us = 0.0;
  double q3_us = 0.0;
  double iqr_us = 0.0;
  double mean_us = 0.0;
  double cv_pct = 0.0;
};

struct TournamentCandidate {
  Tier1Config cfg;
  std::vector<double> round_us;
};

struct TournamentDecision {
  size_t winner_idx = 0;
  SampleStats winner_stats;
  uint32_t paired_wins = 0;
  uint32_t paired_rounds = 0;
  std::string tie_break_reason = "clear_winner";
};

// Canonical permutation-invariant tie-break key: simpler configs win on ties.
static inline std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> canonical_cfg_tuple(const Tier1Config& c) {
  return std::make_tuple(c.stage_x, c.k_unroll, c.sg_per_tg, c.rps);
}

static double compute_percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  double pos = p * static_cast<double>(sorted.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(pos));
  size_t hi = static_cast<size_t>(std::ceil(pos));
  if (hi >= sorted.size()) hi = sorted.size() - 1;
  double frac = pos - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static SampleStats compute_sample_stats(const std::vector<double>& samples) {
  SampleStats st;
  std::vector<double> vals;
  vals.reserve(samples.size());
  for (double v : samples) {
    if (std::isfinite(v) && v > 0.0) vals.push_back(v);
  }
  if (vals.empty()) return st;
  std::sort(vals.begin(), vals.end());
  st.min_us = vals.front();
  st.median_us = compute_percentile(vals, 0.50);
  st.p90_us = compute_percentile(vals, 0.90);
  st.q1_us = compute_percentile(vals, 0.25);
  st.q3_us = compute_percentile(vals, 0.75);
  st.iqr_us = std::max(0.0, st.q3_us - st.q1_us);
  double sum = 0.0;
  for (double v : vals) sum += v;
  st.mean_us = sum / static_cast<double>(vals.size());
  if (vals.size() > 1 && st.mean_us > 0.0) {
    double sq = 0.0;
    for (double v : vals) {
      double d = v - st.mean_us;
      sq += d * d;
    }
    double sd = std::sqrt(sq / static_cast<double>(vals.size() - 1));
    st.cv_pct = 100.0 * sd / st.mean_us;
  }
  return st;
}

static uint32_t min_paired_wins_for_rounds(uint32_t rounds) {
  if (rounds == 0u) return 0u;
  uint32_t req = static_cast<uint32_t>(std::ceil(11.0 * static_cast<double>(rounds) / 15.0));
  return std::min(rounds, std::max(1u, req));
}

static uint32_t count_paired_wins(const std::vector<double>& cand, const std::vector<double>& inc) {
  const size_t n = std::min(cand.size(), inc.size());
  uint32_t wins = 0;
  for (size_t r = 0; r < n; ++r) {
    if (cand[r] > 0.0 && inc[r] > 0.0 && cand[r] < inc[r]) ++wins;
  }
  return wins;
}

static bool beats_significantly(
    const std::vector<double>& cand_us,
    const SampleStats& cand_st,
    const std::vector<double>& inc_us,
    const SampleStats& inc_st,
    double epsilon_us,
    double hysteresis_pct) {
  const size_t n = std::min(cand_us.size(), inc_us.size());
  if (n == 0u || cand_st.median_us <= 0.0 || inc_st.median_us <= 0.0) return false;
  std::vector<double> diffs;
  diffs.reserve(n);
  uint32_t wins = 0;
  for (size_t r = 0; r < n; ++r) {
    if (cand_us[r] > 0.0 && inc_us[r] > 0.0) {
      double d = inc_us[r] - cand_us[r];
      diffs.push_back(d);
      if (d > 0.0) ++wins;
    }
  }
  if (diffs.empty()) return false;
  std::sort(diffs.begin(), diffs.end());
  const double paired_med_us = compute_percentile(diffs, 0.50);
  const double paired_iqr_us = std::max(0.0, compute_percentile(diffs, 0.75) - compute_percentile(diffs, 0.25));
  const uint32_t req_wins = min_paired_wins_for_rounds(static_cast<uint32_t>(diffs.size()));
  const double rel_floor_us = (hysteresis_pct / 100.0) * inc_st.median_us;
  const double se_scale = std::sqrt(15.0 / std::max<double>(15.0, static_cast<double>(diffs.size())));
  const double iqr_floor_us = 1.5 * paired_iqr_us * se_scale;
  const double noise_floor_us = std::max(epsilon_us, std::max(rel_floor_us, iqr_floor_us));
  return (paired_med_us > noise_floor_us) && (wins >= req_wins);
}

// Permutation-invariant tournament winner selection with noise-floor hysteresis and
// canonical tie-breaking tuple (stage_x, k_unroll, sg_per_tg, rps).
static TournamentDecision select_tournament_winner(
    const std::vector<TournamentCandidate>& cands,
    const Tier1Config* default_cfg,
    double epsilon_us = 0.5,
    double hysteresis_pct = 1.5) {
  TournamentDecision out;
  if (cands.empty()) return out;

  std::vector<SampleStats> stats(cands.size());
  for (size_t i = 0; i < cands.size(); ++i) {
    stats[i] = compute_sample_stats(cands[i].round_us);
  }

  size_t def_idx = cands.size();
  if (default_cfg != nullptr) {
    for (size_t i = 0; i < cands.size(); ++i) {
      if (cands[i].cfg == *default_cfg) {
        def_idx = i;
        break;
      }
    }
  }

  auto faster_order = [&](size_t a, size_t b) {
    if (std::abs(stats[a].median_us - stats[b].median_us) > 1e-12) {
      return stats[a].median_us < stats[b].median_us;
    }
    return canonical_cfg_tuple(cands[a].cfg) < canonical_cfg_tuple(cands[b].cfg);
  };

  std::vector<size_t> pool;
  if (def_idx < cands.size()) {
    for (size_t i = 0; i < cands.size(); ++i) {
      if (i == def_idx) continue;
      if (beats_significantly(cands[i].round_us, stats[i],
                              cands[def_idx].round_us, stats[def_idx],
                              epsilon_us, hysteresis_pct)) {
        pool.push_back(i);
      }
    }
    if (pool.empty()) {
      out.winner_idx = def_idx;
      out.winner_stats = stats[def_idx];
      out.paired_rounds = static_cast<uint32_t>(cands[def_idx].round_us.size());
      size_t best_other = cands.size();
      for (size_t i = 0; i < cands.size(); ++i) {
        if (i == def_idx) continue;
        if (best_other == cands.size() || faster_order(i, best_other)) best_other = i;
      }
      if (best_other < cands.size()) {
        out.paired_wins = count_paired_wins(cands[def_idx].round_us, cands[best_other].round_us);
        out.tie_break_reason = (stats[def_idx].median_us <= stats[best_other].median_us + 1e-12)
            ? "default_is_fastest"
            : "kept_default_within_hysteresis";
      } else {
        out.paired_wins = out.paired_rounds;
        out.tie_break_reason = "default_is_fastest";
      }
      return out;
    }
  } else {
    pool.resize(cands.size());
    std::iota(pool.begin(), pool.end(), 0u);
  }

  size_t fast_idx = pool[0];
  for (size_t idx : pool) {
    if (faster_order(idx, fast_idx)) fast_idx = idx;
  }

  // Equivalence cluster: only candidates in `pool` (which ALREADY significantly beat default)
  // whose median is actually within max(epsilon_us, hysteresis_pct) of fast_idx.
  // Using median gap (not negated IQR/wins) prevents slower, jittery candidates from
  // sneaking into `equiv` and stealing the win via smaller canonical tuple.
  const double equiv_margin_us = std::max(epsilon_us, (hysteresis_pct / 100.0) * stats[fast_idx].median_us);
  std::vector<size_t> equiv;
  for (size_t idx : pool) {
    if (idx == fast_idx || (stats[idx].median_us - stats[fast_idx].median_us) <= equiv_margin_us) {
      equiv.push_back(idx);
    }
  }

  size_t win_idx = equiv[0];
  for (size_t idx : equiv) {
    if (canonical_cfg_tuple(cands[idx].cfg) < canonical_cfg_tuple(cands[win_idx].cfg)) {
      win_idx = idx;
    }
  }

  out.winner_idx = win_idx;
  out.winner_stats = stats[win_idx];
  out.paired_rounds = static_cast<uint32_t>(cands[win_idx].round_us.size());
  if (def_idx < cands.size()) {
    out.paired_wins = count_paired_wins(cands[win_idx].round_us, cands[def_idx].round_us);
  } else if (cands.size() > 1) {
    size_t best_other = cands.size();
    for (size_t i = 0; i < cands.size(); ++i) {
      if (i == win_idx) continue;
      if (best_other == cands.size() || faster_order(i, best_other)) best_other = i;
    }
    out.paired_wins = (best_other < cands.size())
        ? count_paired_wins(cands[win_idx].round_us, cands[best_other].round_us)
        : out.paired_rounds;
  } else {
    out.paired_wins = out.paired_rounds;
  }
  out.tie_break_reason = (equiv.size() > 1) ? "canonical_tie_break" : "clear_winner";
  return out;
}

// Self-contained FIPS 180-4 SHA-256 (zero external libs, zero macOS deprecations).
static std::string sha256_hex(const std::string& input) {
  static constexpr uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  uint32_t H[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };

  std::vector<uint8_t> msg(input.begin(), input.end());
  const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
  msg.push_back(0x80u);
  while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
  for (int i = 7; i >= 0; --i) {
    msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
  }

  for (size_t off = 0; off < msg.size(); off += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      const size_t j = off + static_cast<size_t>(i) * 4u;
      w[i] = (static_cast<uint32_t>(msg[j]) << 24) |
             (static_cast<uint32_t>(msg[j + 1]) << 16) |
             (static_cast<uint32_t>(msg[j + 2]) << 8) |
             static_cast<uint32_t>(msg[j + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
    uint32_t e = H[4], f = H[5], g = H[6], h = H[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d;
    H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }

  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (int i = 0; i < 8; ++i) oss << std::setw(8) << H[i];
  return oss.str();
}

static QuantKind parse_quant(const std::string& q) {
  if (q == "affine4" || q == "affine4_g64") return QuantKind::Affine4;
  if (q == "affine8" || q == "affine8_g64") return QuantKind::Affine8;
  if (q == "mxfp4" || q == "mxfp4_g32") return QuantKind::Mxfp4;
  if (q == "nvfp4" || q == "nvfp4_g16") return QuantKind::Nvfp4;
  std::cerr << "Unknown --quant: " << q << " (expected affine4|affine8|mxfp4|nvfp4)\n";
  std::exit(2);
}

static std::string quant_short_name(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "affine4";
    case QuantKind::Affine8: return "affine8";
    case QuantKind::Mxfp4:   return "mxfp4";
    case QuantKind::Nvfp4:   return "nvfp4";
  }
  return "affine4";
}

static std::string quant_schema_tag(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "affine4_g64";
    case QuantKind::Affine8: return "affine8_g64";
    case QuantKind::Mxfp4:   return "mxfp4_g32";
    case QuantKind::Nvfp4:   return "nvfp4_g16";
  }
  return "affine4_g64";
}

static std::string default_baseline_path(QuantKind q) {
  return "metal/kernels/baselines/" + quant_short_name(q) + "_baseline.metal";
}

static std::string default_tier1_path(QuantKind q) {
  return "metal/kernels/" + quant_short_name(q) + "_moe.metal";
}

static std::string default_shape_for_quant(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "moe_d4096_i1024_g64";
    case QuantKind::Affine8: return "qwen35_122b";
    case QuantKind::Mxfp4:   return "dsv41";
    case QuantKind::Nvfp4:   return "minimax_m3";
  }
  return "moe_d4096_i1024_g64";
}

static Tier1Config default_cfg_for(QuantKind q, const std::string& op) {
  if (op == "gate_up_glu") return {2, 2, 1, 0};
  switch (q) {
    case QuantKind::Affine4: return {4, 4, 1, 0};
    case QuantKind::Affine8: return {8, 4, 1, 0};
    case QuantKind::Mxfp4:   return {4, 4, 1, 0};
    case QuantKind::Nvfp4:   return {4, 4, 1, 0};
  }
  return {4, 4, 1, 0};
}

static std::string kernel_fn_name(QuantKind q, const std::string& op) {
  switch (q) {
    case QuantKind::Affine4:
      return (op == "gate_up_glu") ? "q35_q4_gate_up_glu" : "q35_q4_down_combine";
    case QuantKind::Affine8:
      return (op == "gate_up_glu") ? "q35_q8_gate_up_glu" : "q35_q8_down_combine";
    case QuantKind::Mxfp4:
      return (op == "gate_up_glu") ? "mxfp4_gate_up_glu" : "mxfp4_down_combine";
    case QuantKind::Nvfp4:
      return (op == "gate_up_glu") ? "nvfp4_gate_up_glu" : "nvfp4_down_combine";
  }
  return "q35_q4_gate_up_glu";
}

static std::string kernel_fn_name_for_shape(QuantKind q, const ShapeSpec& sp, const std::string& op) {
  if ((q == QuantKind::Nvfp4 || q == QuantKind::Mxfp4) && sp.use_ptrs) {
    if (q == QuantKind::Nvfp4) {
      if (op == "gate_up_glu") {
        return (sp.no_gate && sp.hidden <= 2048u) ? "nvfp4_up_relu2_narrow_dec" : "nvfp4_gate_up_glu_ptrs_dec";
      }
      return "nvfp4_down_combine_ptrs_dec";
    }
    return (op == "gate_up_glu") ? "mxfp4_gate_up_glu_ptrs_dec" : "mxfp4_down_combine_ptrs_dec";
  }
  return kernel_fn_name(q, op);
}

static std::string baseline_ptrs_fn_name(QuantKind q, const std::string& op) {
  if (q == QuantKind::Mxfp4) {
    return (op == "gate_up_glu") ? "mxfp4_gate_up_glu_ptrs_dec" : "mxfp4_down_combine_ptrs_dec";
  }
  return (op == "gate_up_glu") ? "nvfp4_gate_up_glu_ptrs_dec" : "nvfp4_down_combine_ptrs_dec";
}

static std::string mem_copy_fn_name(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "afd_affine_mem_copy";
    case QuantKind::Affine8: return "afd_affine_mem_copy";
    case QuantKind::Mxfp4:   return "afd_mxfp4_mem_copy";
    case QuantKind::Nvfp4:   return "afd_mxfp4_mem_copy";
  }
  return "afd_affine_mem_copy";
}

static ShapeSpec get_shape(QuantKind q, const std::string& name_in) {
  std::string name = (name_in.empty() || name_in == "auto") ? default_shape_for_quant(q) : name_in;
  if (name == "moe_d4096_i1024_g64") return {"moe_d4096_i1024_g64", 4096u, 1024u, 10u, 64u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "generic/moe-4096x1024"};
  if (name == "moe_d3072_i1536_g64") return {"moe_d3072_i1536_g64", 3072u, 1536u,  8u, 64u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "generic/moe-3072x1536"};
  if (name == "qwen35_122b")         return {"qwen35_122b",         3072u, 1024u,  8u, 48u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "Qwen/Qwen3.5-122B"};
  if (name == "minimax_m3") {
    bool ptrs = (q == QuantKind::Nvfp4);
    return {"minimax_m3", 6144u, 3072u, 4u, 16u, 8u, ptrs, false, 2u, 7.0f, 1.702f, 2.0f, "nvidia/MiniMax-M3-NVFP4"};
  }
  if (name == "nemotron3_super") {
    return {"nemotron3_super", 1024u, 2688u, 22u, 96u, 8u, true, true, 3u, 0.0f, 1.702f, 1.0f, "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"};
  }
  if (name == "moe_d2304_i1152_softcap") {
    return {"moe_d2304_i1152_softcap", 2304u, 1152u, 8u, 64u, 8u, true, false, 4u, 4.0f, 25.0f, 1.0f, "generic/moe-2304x1152-softcap"};
  }
  if (name == "mxfp4_ptrs_swiglu") {
    return {"mxfp4_ptrs_swiglu", 2048u, 1024u, 8u, 32u, 8u, true, false, 0u, 0.0f, 1.702f, 1.0f, "generic/mxfp4-ptrs-swiglu"};
  }
  if (name == "mxfp4_ptrs_clamped") {
    return {"mxfp4_ptrs_clamped", 2048u, 1024u, 8u, 32u, 8u, true, false, 1u, 10.0f, 1.702f, 1.0f, "generic/mxfp4-ptrs-clamped"};
  }
  if (name == "mxfp4_ptrs_oai") {
    return {"mxfp4_ptrs_oai", 2048u, 1024u, 8u, 32u, 8u, true, false, 2u, 7.0f, 1.702f, 1.0f, "generic/mxfp4-ptrs-oai"};
  }
  if (name == "mxfp4_ptrs_relu2") {
    return {"mxfp4_ptrs_relu2", 2048u, 1024u, 8u, 32u, 8u, true, true, 3u, 0.0f, 1.702f, 1.0f, "generic/mxfp4-ptrs-relu2"};
  }
  if (name == "dsv41")               return {"dsv41",               5120u, 2304u,  6u, 24u, 8u, false, false, 1u, 10.0f, 1.702f, 1.0f, "deepseek-ai/DeepSeek-V4.1"};
  if (name == "moe_d6144_i2560_g16") return {"moe_d6144_i2560_g16", 6144u, 2560u,  8u, 16u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "generic/moe-6144x2560"};
  std::cerr << "Unknown shape: " << name
            << " (expected moe_d4096_i1024_g64|moe_d3072_i1536_g64|qwen35_122b|minimax_m3|nemotron3_super|moe_d2304_i1152_softcap|mxfp4_ptrs_swiglu|mxfp4_ptrs_clamped|mxfp4_ptrs_oai|mxfp4_ptrs_relu2|dsv41|moe_d6144_i2560_g16)\n";
  std::exit(2);
}

static GroupedArgs make_grouped_args(const ShapeSpec& sp, uint32_t es, uint32_t ec, uint32_t B) {
  return {
      sp.hidden, sp.inter, es, ec, sp.topk, B, 0u, sp.act_mode,
      1.0f, 1.0f, sp.routed_scale, sp.act_limit, sp.act_alpha, 0u, 0u, 0u,
  };
}

static FusedArgs make_fused_args(QuantKind q, const ShapeSpec& sp, uint32_t es, uint32_t ec, uint32_t B) {
  if (q == QuantKind::Nvfp4) {
    return {sp.hidden, sp.inter, es, ec, sp.topk, B, 0.75f, 0.875f, 0.625f};
  }
  return {sp.hidden, sp.inter, es, ec, sp.topk, B, 1.0f, 1.0f, 1.0f};
}

static inline uint64_t splitmix64(uint64_t& x) {
  uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint16_t float_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static inline float bf16_to_float(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float fp16_to_float(uint16_t bits) {
  __fp16 h;
  std::memcpy(&h, &bits, sizeof(bits));
  return static_cast<float>(h);
}

static ParityResult compare_16bit(const uint16_t* ref, const uint16_t* got, uint64_t n, bool is_fp16) {
  ParityResult res;
  res.total_elements = n;
  uint64_t mismatches = 0;
  uint32_t max_ulp = 0;
  double max_abs = 0.0;
  const uint16_t inf_mask = is_fp16 ? 0x7C00u : 0x7F80u;
  for (uint64_t i = 0; i < n; ++i) {
    uint16_t a = ref[i];
    uint16_t b = got[i];
    bool a_nan = (a & 0x7FFFu) > inf_mask;
    bool b_nan = (b & 0x7FFFu) > inf_mask;
    if (a_nan || b_nan) {
      ++mismatches;
      max_ulp = std::max<uint32_t>(max_ulp, 65535u);
      max_abs = std::max(max_abs, 1e9);
      continue;
    }
    if (a == b) continue;
    ++mismatches;
    int32_t oa = (a & 0x8000u) ? -static_cast<int32_t>(a & 0x7FFFu) : static_cast<int32_t>(a & 0x7FFFu);
    int32_t ob = (b & 0x8000u) ? -static_cast<int32_t>(b & 0x7FFFu) : static_cast<int32_t>(b & 0x7FFFu);
    uint32_t ulp = static_cast<uint32_t>(std::abs(oa - ob));
    if (ulp == 0) ulp = 1u;
    if (ulp > max_ulp) max_ulp = ulp;
    double fa = is_fp16 ? static_cast<double>(fp16_to_float(a)) : static_cast<double>(bf16_to_float(a));
    double fb = is_fp16 ? static_cast<double>(fp16_to_float(b)) : static_cast<double>(bf16_to_float(b));
    double ad = std::abs(fa - fb);
    if (ad > max_abs) max_abs = ad;
  }
  res.mismatches = mismatches;
  res.max_ulp = max_ulp;
  res.max_abs_diff = max_abs;
  res.exact_bf16_pct = n > 0 ? (100.0 * static_cast<double>(n - mismatches) / static_cast<double>(n)) : 100.0;
  res.ok = (mismatches == 0 && max_ulp == 0);
  return res;
}

static std::string json_escape(const std::string& s) {
  std::ostringstream os;
  for (char c : s) {
    switch (c) {
      case '"': os << "\\\""; break;
      case '\\': os << "\\\\"; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          os << "\\u" << std::hex << std::setw(4) << std::setfill('0')
             << static_cast<int>(static_cast<unsigned char>(c)) << std::dec;
        } else {
          os << c;
        }
    }
  }
  return os.str();
}

static std::string cfg_to_json(const Tier1Config& c) {
  std::ostringstream os;
  os << "{\"sg_per_tg\": " << c.sg_per_tg
     << ", \"rps\": " << c.rps
     << ", \"k_unroll\": " << c.k_unroll
     << ", \"stage_x\": " << c.stage_x << "}";
  return os.str();
}

static std::string read_text_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::in | std::ios::binary);
  if (!ifs) return "";
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

static std::vector<uint32_t> parse_batches(const std::string& s) {
  std::vector<uint32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      uint32_t v = static_cast<uint32_t>(std::stoul(item));
      if (v > 0) out.push_back(v);
    }
  }
  if (out.empty()) out = {1, 2, 4, 8, 16};
  return out;
}

static std::string read_metal_source(const std::string& path, int depth = 0) {
  if (depth > 4) return "";
  std::string raw = read_text_file(path);
  if (raw.empty()) return "";
  std::filesystem::path base_dir = std::filesystem::path(path).parent_path();
  std::istringstream iss(raw);
  std::ostringstream out;
  std::string line;
  while (std::getline(iss, line)) {
    std::string trimmed = line;
    size_t first = trimmed.find_first_not_of(" \t");
    if (first != std::string::npos) trimmed = trimmed.substr(first);
    if (trimmed.rfind("#include \"", 0) == 0) {
      size_t q_end = trimmed.find('"', 10);
      if (q_end != std::string::npos) {
        std::string rel = trimmed.substr(10, q_end - 10);
        std::filesystem::path inc_path = base_dir / rel;
        if (!std::filesystem::exists(inc_path)) {
          std::filesystem::path fallback = std::filesystem::path("metal/kernels") / std::filesystem::path(rel).filename();
          if (std::filesystem::exists(fallback)) inc_path = fallback;
        }
        std::string inc_src = read_metal_source(inc_path.string(), depth + 1);
        if (!inc_src.empty()) {
          out << inc_src << "\n";
          continue;
        }
      }
    }
    out << line << "\n";
  }
  return out.str();
}

static id<MTLLibrary> compile_metal_library(
    id<MTLDevice> device,
    const std::string& path,
    std::string& err_out,
    double& compile_ms_out) {
  auto t0 = std::chrono::steady_clock::now();
  std::string src = read_metal_source(path);
  if (src.empty()) {
    err_out = "Failed to read Metal source file: " + path;
    return nil;
  }
  NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }
  NSError* err = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:ns_src options:opts error:&err];
  auto t1 = std::chrono::steady_clock::now();
  compile_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (!lib) {
    err_out = err ? std::string([[err localizedDescription] UTF8String]) : "Unknown Metal compile error";
    return nil;
  }
  return lib;
}

static id<MTLComputePipelineState> make_pipeline(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    const std::string& fn_name,
    const Tier1Config* cfg,
    std::string& err_out,
    double& create_ms_out,
    int extra_c4 = -1,
    int extra_c5 = -1,
    float extra_c6 = -1.0f) {
  auto t0 = std::chrono::steady_clock::now();
  NSString* name = [NSString stringWithUTF8String:fn_name.c_str()];
  NSError* err = nil;
  id<MTLFunction> fn = nil;
  if (cfg != nullptr || extra_c4 >= 0 || extra_c5 >= 0 || extra_c6 >= 0.0f) {
    MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
    if (cfg != nullptr) {
      uint32_t v0 = cfg->sg_per_tg;
      uint32_t v1 = cfg->rps;
      uint32_t v2 = cfg->k_unroll;
      uint32_t v3 = cfg->stage_x;
      [cv setConstantValue:&v0 type:MTLDataTypeUInt atIndex:0];
      [cv setConstantValue:&v1 type:MTLDataTypeUInt atIndex:1];
      [cv setConstantValue:&v2 type:MTLDataTypeUInt atIndex:2];
      [cv setConstantValue:&v3 type:MTLDataTypeUInt atIndex:3];
    }
    if (extra_c4 >= 0) {
      uint32_t v4 = static_cast<uint32_t>(extra_c4);
      [cv setConstantValue:&v4 type:MTLDataTypeUInt atIndex:4];
    }
    if (extra_c5 >= 0) {
      uint32_t v5 = static_cast<uint32_t>(extra_c5);
      [cv setConstantValue:&v5 type:MTLDataTypeUInt atIndex:5];
    }
    if (extra_c6 >= 0.0f) {
      float v6 = extra_c6;
      [cv setConstantValue:&v6 type:MTLDataTypeFloat atIndex:6];
    }
    fn = [lib newFunctionWithName:name constantValues:cv error:&err];
  } else {
    fn = [lib newFunctionWithName:name];
  }
  if (!fn) {
    err_out = err ? std::string([[err localizedDescription] UTF8String]) : ("Function not found: " + fn_name);
    return nil;
  }
  id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
  auto t1 = std::chrono::steady_clock::now();
  create_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (!pso) {
    err_out = err ? std::string([[err localizedDescription] UTF8String]) : ("Pipeline creation failed: " + fn_name);
    return nil;
  }
  return pso;
}

struct TuneWorkspace {
  QuantKind quant = QuantKind::Affine4;
  ShapeSpec shape;
  uint32_t max_batch = 16;
  uint32_t align_offset = 0;
  static constexpr uint32_t N_ROT = 8;
  static constexpr uint64_t MAX_FOOTPRINT_BYTES = 512ULL * 1024ULL * 1024ULL;
  uint64_t total_gpu_bytes = 0;

  // Affine4 / Affine8 / MXFP4 / NVFP4 weight buffers
  id<MTLBuffer> wg = nil;
  id<MTLBuffer> sg = nil;
  id<MTLBuffer> bg = nil;
  id<MTLBuffer> wu = nil;
  id<MTLBuffer> su = nil;
  id<MTLBuffer> bu = nil;
  id<MTLBuffer> wd = nil;
  id<MTLBuffer> sd = nil;
  id<MTLBuffer> bd = nil;

  // Shared activations & routing
  id<MTLBuffer> x = nil;
  id<MTLBuffer> act_ref = nil;
  id<MTLBuffer> act_cand = nil;
  id<MTLBuffer> y_ref = nil;
  id<MTLBuffer> y_cand = nil;
  id<MTLBuffer> wts = nil;
  id<MTLBuffer> sink = nil;
  id<MTLBuffer> uniq_all = nil;
  id<MTLBuffer> ids_partial = nil;
  id<MTLBuffer> fp4_ptrs = nil;

  std::map<uint32_t, std::vector<id<MTLBuffer>>> ids_by_batch;
  std::map<uint32_t, uint32_t> uniq_by_batch;
  std::map<uint32_t, id<MTLBuffer>> uniq_ids_by_batch;

  void release() {
    wg = nil; sg = nil; bg = nil;
    wu = nil; su = nil; bu = nil;
    wd = nil; sd = nil; bd = nil;
    x = nil; act_ref = nil; act_cand = nil;
    y_ref = nil; y_cand = nil; wts = nil;
    sink = nil; uniq_all = nil; ids_partial = nil;
    fp4_ptrs = nil;
    ids_by_batch.clear();
    uniq_by_batch.clear();
    uniq_ids_by_batch.clear();
    total_gpu_bytes = 0;
  }

  id<MTLBuffer> alloc_buf(id<MTLDevice> device, size_t bytes) {
    size_t sz = std::max<size_t>(bytes, 256);
    total_gpu_bytes += sz;
    return [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
  }

  bool init(id<MTLDevice> device, QuantKind q, const ShapeSpec& sp, const std::vector<uint32_t>& batches, uint64_t footprint_cap_bytes = MAX_FOOTPRINT_BYTES, uint32_t align_off = 0u) {
    release();
    quant = q;
    shape = sp;
    align_offset = (sp.use_ptrs && align_off == 8u) ? 8u : 0u;
    max_batch = 1;
    for (uint32_t b : batches) max_batch = std::max(max_batch, b);
    max_batch = std::max<uint32_t>(max_batch, 4u);

    const size_t E = shape.num_experts;
    const size_t H = shape.hidden;
    const size_t I = shape.inter;
    const size_t max_slots = size_t(max_batch) * shape.topk;

    size_t bytes_wg = 0, bytes_sg = 0, bytes_wd = 0, bytes_sd = 0;
    if (q == QuantKind::Affine4) {
      bytes_wg = E * I * (H / 32) * 16;
      bytes_sg = E * I * (H / 64) * 2;
      bytes_wd = E * H * (I / 32) * 16;
      bytes_sd = E * H * (I / 64) * 2;
    } else if (q == QuantKind::Affine8) {
      bytes_wg = E * I * (H / 16) * 16;
      bytes_sg = E * I * (H / 64) * 2;
      bytes_wd = E * H * (I / 16) * 16;
      bytes_sd = E * H * (I / 64) * 2;
    } else if (q == QuantKind::Mxfp4) {
      bytes_wg = E * I * (H / 32) * 16;
      bytes_sg = E * I * (H / 32) * 1;
      bytes_wd = E * H * (I / 32) * 16;
      bytes_sd = E * H * (I / 32) * 1;
    } else {
      bytes_wg = E * I * (H / 32) * 16;
      bytes_sg = E * I * (H / 16) * 1;
      bytes_wd = E * H * (I / 32) * 16;
      bytes_sd = E * H * (I / 16) * 1;
    }

    const bool is_fp4 = (q == QuantKind::Nvfp4 || q == QuantKind::Mxfp4);
    const size_t extra = static_cast<size_t>(align_offset);
    wg = (is_fp4 && sp.no_gate) ? alloc_buf(device, 256) : alloc_buf(device, bytes_wg + extra);
    wu = alloc_buf(device, bytes_wg + extra);
    wd = alloc_buf(device, bytes_wd + extra);

    if (q == QuantKind::Affine4 || q == QuantKind::Affine8) {
      sg = alloc_buf(device, bytes_sg);
      bg = alloc_buf(device, bytes_sg);
      su = alloc_buf(device, bytes_sg);
      bu = alloc_buf(device, bytes_sg);
      sd = alloc_buf(device, bytes_sd);
      bd = alloc_buf(device, bytes_sd);
    } else {
      sg = (is_fp4 && sp.no_gate) ? alloc_buf(device, 256) : alloc_buf(device, bytes_sg + extra);
      su = alloc_buf(device, bytes_sg + extra);
      sd = alloc_buf(device, bytes_sd + extra);
      if (sp.use_ptrs) {
        fp4_ptrs = alloc_buf(device, E * sizeof(Fp4ExpertPtrs));
      }
    }

    x = alloc_buf(device, size_t(max_batch) * H * 2);
    act_ref = alloc_buf(device, max_slots * I * 2);
    act_cand = alloc_buf(device, max_slots * I * 2);
    y_ref = alloc_buf(device, size_t(max_batch) * H * 2);
    y_cand = alloc_buf(device, size_t(max_batch) * H * 2);
    wts = alloc_buf(device, max_slots * 4);
    sink = alloc_buf(device, 256);
    uniq_all = alloc_buf(device, E * 4);
    ids_partial = alloc_buf(device, max_slots * 4);

    if (!wg || !wu || !wd || !x || !act_ref || !act_cand || !y_ref || !y_cand || !wts || !sink || !uniq_all || !ids_partial) {
      return false;
    }

    // Deterministic synthetic weight/activation initialization.
    uint64_t rng = 0x517cc1b727220a95ULL ^ (H << 16) ^ I ^ (static_cast<uint64_t>(q) << 40);
    auto fill_u32 = [&](id<MTLBuffer> buf, size_t n_u32, size_t byte_off) {
      uint8_t* raw = reinterpret_cast<uint8_t*>([buf contents]);
      if (byte_off > 0) std::memset(raw, 0, byte_off);
      uint32_t* p = reinterpret_cast<uint32_t*>(raw + byte_off);
      for (size_t i = 0; i < n_u32; i += 2) {
        uint64_t r = splitmix64(rng);
        p[i] = static_cast<uint32_t>(r & 0xFFFFFFFFu);
        if (i + 1 < n_u32) p[i + 1] = static_cast<uint32_t>(r >> 32);
      }
    };
    if (!(is_fp4 && sp.no_gate)) {
      fill_u32(wg, bytes_wg / 4, extra);
    }
    fill_u32(wu, bytes_wg / 4, extra);
    fill_u32(wd, bytes_wd / 4, extra);

    if (q == QuantKind::Affine4 || q == QuantKind::Affine8) {
      auto fill_sb = [&](id<MTLBuffer> sbuf, id<MTLBuffer> bbuf, size_t n_bf16) {
        uint16_t* sp = reinterpret_cast<uint16_t*>([sbuf contents]);
        uint16_t* bp = reinterpret_cast<uint16_t*>([bbuf contents]);
        uint16_t s_lut[64], b_lut[64];
        const float s_scale = (q == QuantKind::Affine8) ? 0.0015f : 0.024f;
        const float b_center = (q == QuantKind::Affine8) ? -127.5f : -7.5f;
        for (int i = 0; i < 64; ++i) {
          float sv = 0.0005f + s_scale * (static_cast<float>(i) / 63.0f);
          float bv = b_center * sv + 0.005f * std::sin(static_cast<float>(i));
          s_lut[i] = float_to_bf16_rne(sv);
          b_lut[i] = float_to_bf16_rne(bv);
        }
        for (size_t i = 0; i < n_bf16; ++i) {
          uint32_t idx = static_cast<uint32_t>((i * 2654435761u) >> 26) & 63u;
          sp[i] = s_lut[idx];
          bp[i] = b_lut[(idx * 7u + 13u) & 63u];
        }
      };
      fill_sb(sg, bg, bytes_sg / 2);
      fill_sb(su, bu, bytes_sg / 2);
      fill_sb(sd, bd, bytes_sd / 2);
    } else if (q == QuantKind::Mxfp4) {
      // Realistic UE8M0 exponents around 2^-6 .. 2^-2 (121..125)
      auto fill_ue8m0 = [&](id<MTLBuffer> sbuf, size_t n_bytes, size_t byte_off) {
        uint8_t* raw = reinterpret_cast<uint8_t*>([sbuf contents]);
        if (byte_off > 0) std::memset(raw, 0, byte_off);
        uint8_t* sp = raw + byte_off;
        for (size_t i = 0; i < n_bytes; ++i) {
          sp[i] = static_cast<uint8_t>(118u + (((i * 2654435761u) >> 29) & 7u));
        }
      };
      if (!sp.no_gate) fill_ue8m0(sg, bytes_sg, extra);
      fill_ue8m0(su, bytes_sg, extra);
      fill_ue8m0(sd, bytes_sd, extra);
    } else {
      // Realistic finite FP8 E4M3FN block-16 scales (0x18..0x37: 0.0625 .. 0.9375, zero NaNs).
      auto fill_e4m3 = [&](id<MTLBuffer> sbuf, size_t n_bytes, size_t byte_off) {
        uint8_t* raw = reinterpret_cast<uint8_t*>([sbuf contents]);
        if (byte_off > 0) std::memset(raw, 0, byte_off);
        uint8_t* sp = raw + byte_off;
        for (size_t i = 0; i < n_bytes; ++i) {
          uint32_t h = static_cast<uint32_t>((i * 2654435761u) >> 26);
          sp[i] = static_cast<uint8_t>(0x18u + (h & 0x1Fu));
        }
      };
      if (!sp.no_gate) fill_e4m3(sg, bytes_sg, extra);
      fill_e4m3(su, bytes_sg, extra);
      fill_e4m3(sd, bytes_sd, extra);
    }
    if (is_fp4 && sp.use_ptrs && fp4_ptrs) {
      const size_t w_per_e = bytes_wg / E;
      const size_t s_per_e = bytes_sg / E;
      const size_t wd_per_e = bytes_wd / E;
      const size_t sd_per_e = bytes_sd / E;
      const uint64_t wg_base = sp.no_gate ? 0ULL : ([wg gpuAddress] + extra);
      const uint64_t sg_base = sp.no_gate ? 0ULL : ([sg gpuAddress] + extra);
      const uint64_t wu_base = [wu gpuAddress] + extra;
      const uint64_t su_base = [su gpuAddress] + extra;
      const uint64_t wd_base = [wd gpuAddress] + extra;
      const uint64_t sd_base = [sd gpuAddress] + extra;
      Fp4ExpertPtrs* ep = reinterpret_cast<Fp4ExpertPtrs*>([fp4_ptrs contents]);
      for (size_t e = 0; e < E; ++e) {
        ep[e].wg = sp.no_gate ? 0ULL : (wg_base + e * w_per_e);
        ep[e].sg = sp.no_gate ? 0ULL : (sg_base + e * s_per_e);
        ep[e].wu = wu_base + e * w_per_e;
        ep[e].su = su_base + e * s_per_e;
        ep[e].wd = wd_base + e * wd_per_e;
        ep[e].sd = sd_base + e * sd_per_e;
        ep[e].s2_g = sp.no_gate ? 0.0f : ((q == QuantKind::Mxfp4) ? 1.0f : 0.75f);
        ep[e].s2_u = (q == QuantKind::Mxfp4) ? 1.0f : 0.875f;
        ep[e].s2_d = (q == QuantKind::Mxfp4) ? 1.0f : 0.625f;
        ep[e].pad = 0.0f;
      }
    }

    // Fill X with zero-centered BF16 activations.
    {
      uint16_t* xp = reinterpret_cast<uint16_t*>([x contents]);
      for (size_t i = 0; i < size_t(max_batch) * H; ++i) {
        int32_t v = static_cast<int32_t>((i * 131u + 17u) % 199u) - 99;
        xp[i] = float_to_bf16_rne(static_cast<float>(v) * 0.018f);
      }
    }
    // Fill WTS with deterministic normalized router weights.
    {
      float* wp = reinterpret_cast<float*>([wts contents]);
      for (uint32_t r = 0; r < max_batch; ++r) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < shape.topk; ++k) {
          float w = 0.05f + 0.15f * static_cast<float>(((r * 13u + k * 7u) % 17u) + 1u) / 17.0f;
          wp[r * shape.topk + k] = w;
          sum += w;
        }
        for (uint32_t k = 0; k < shape.topk; ++k) wp[r * shape.topk + k] /= sum;
      }
    }
    // Fill uniq_all = [0..E-1]
    {
      uint32_t* up = reinterpret_cast<uint32_t*>([uniq_all contents]);
      for (uint32_t e = 0; e < E; ++e) up[e] = e;
    }
    // Partial-ownership parity routing (e_start = E/4, e_count = E/2).
    {
      const uint32_t es = static_cast<uint32_t>(E / 4);
      const uint32_t ec = static_cast<uint32_t>(E / 2);
      uint32_t* ip = reinterpret_cast<uint32_t*>([ids_partial contents]);
      for (uint32_t r = 0; r < max_batch; ++r) {
        for (uint32_t k = 0; k < shape.topk; ++k) {
          uint32_t val = 0;
          if (r == 0) {
            val = (k % 2 == 0) ? (es + (k * 3u) % ec) : (k % std::max(1u, es));
          } else if (r == 1) {
            val = (k % std::max(1u, es));  // all unowned
          } else if (r == 2) {
            val = es + (k * 3u) % ec;  // all owned
          } else {
            val = (k == shape.topk - 1) ? (es + 1u) : 0u;
          }
          ip[r * shape.topk + k] = val;
        }
      }
    }

    // Generate N_ROT rotated routing tables per batch B so DRAM stays cold.
    for (uint32_t B : batches) {
      std::vector<uint32_t> base_ids(size_t(B) * shape.topk);
      uint64_t rseed = 42ULL + B * 1009ULL + shape.topk * 37ULL;
      std::vector<uint8_t> seen(E, 0);
      std::vector<uint32_t> uniq_list;
      for (uint32_t r = 0; r < B; ++r) {
        std::vector<uint8_t> used(E, 0);
        for (uint32_t k = 0; k < shape.topk; ++k) {
          uint32_t e = static_cast<uint32_t>(splitmix64(rseed) % E);
          while (used[e]) e = (e + 1u) % static_cast<uint32_t>(E);
          used[e] = 1;
          base_ids[r * shape.topk + k] = e;
          if (!seen[e]) {
            seen[e] = 1;
            uniq_list.push_back(e);
          }
        }
      }
      uniq_by_batch[B] = static_cast<uint32_t>(uniq_list.size());
      id<MTLBuffer> ubuf = alloc_buf(device, uniq_list.size() * 4);
      std::memcpy([ubuf contents], uniq_list.data(), uniq_list.size() * 4);
      uniq_ids_by_batch[B] = ubuf;

      std::vector<id<MTLBuffer>> rots;
      for (uint32_t rot = 0; rot < N_ROT; ++rot) {
        std::vector<uint32_t> shifted(base_ids.size());
        uint32_t shift = (rot * shape.topk) % static_cast<uint32_t>(E);
        for (size_t i = 0; i < base_ids.size(); ++i) {
          shifted[i] = (base_ids[i] + shift) % static_cast<uint32_t>(E);
        }
        id<MTLBuffer> ibuf = alloc_buf(device, shifted.size() * 4);
        std::memcpy([ibuf contents], shifted.data(), shifted.size() * 4);
        rots.push_back(ibuf);
      }
      ids_by_batch[B] = rots;
    }

    if (total_gpu_bytes > footprint_cap_bytes) {
      std::cerr << "ERROR: Synthetic GPU footprint " << (total_gpu_bytes / (1024.0 * 1024.0))
                << " MiB exceeds " << (footprint_cap_bytes / (1024.0 * 1024.0)) << " MiB cap!\n";
      return false;
    }
    return true;
  }

  uint64_t weight_bytes_per_mat() const {
    const uint64_t P = uint64_t(shape.hidden) * uint64_t(shape.inter);
    switch (quant) {
      case QuantKind::Affine4: return (P * 9ULL) / 16ULL;   // 0.5625 B/param
      case QuantKind::Affine8: return (P * 17ULL) / 16ULL;  // 1.0625 B/param
      case QuantKind::Mxfp4:   return (P * 17ULL) / 32ULL;  // 0.53125 B/param
      case QuantKind::Nvfp4:   return (P * 9ULL) / 16ULL;   // 0.5625 B/param (E2M1 + E4M3 g16)
    }
    return (P * 9ULL) / 16ULL;
  }

  uint32_t u4_per_expert() const {
    const uint64_t P = uint64_t(shape.hidden) * uint64_t(shape.inter);
    if (quant == QuantKind::Affine8) return static_cast<uint32_t>(P / 16ULL);
    return static_cast<uint32_t>(P / 32ULL);
  }
};

struct AuxPipes {};

static void fp4_ptrs_use_resources(id<MTLComputeCommandEncoder> enc, const TuneWorkspace& ws) {
  if (!ws.shape.no_gate) {
    if (ws.wg) [enc useResource:ws.wg usage:MTLResourceUsageRead];
    if (ws.sg) [enc useResource:ws.sg usage:MTLResourceUsageRead];
  }
  if (ws.wu) [enc useResource:ws.wu usage:MTLResourceUsageRead];
  if (ws.su) [enc useResource:ws.su usage:MTLResourceUsageRead];
  if (ws.wd) [enc useResource:ws.wd usage:MTLResourceUsageRead];
  if (ws.sd) [enc useResource:ws.sd usage:MTLResourceUsageRead];
}

static id<MTLCommandBuffer> enqueue_gate_up_async(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t rot_idx,
    id<MTLBuffer> ids_override,
    id<MTLBuffer> act_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  (void)aux;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  if ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.use_ptrs) {
    id<MTLBuffer> ids_buf = ids_override ? ids_override : ws.ids_by_batch.at(B)[rot_idx];
    const uint32_t rows_per_tg = cfg.sg_per_tg * cfg.rps;
    const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
    const uint32_t gy = args.n_rows * args.topk;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    const GroupedArgs gargs = make_grouped_args(ws.shape, args.e_start, args.e_count, args.n_rows);

    fp4_ptrs_use_resources(enc, ws);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:ws.x offset:0 atIndex:0];
    [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
    [enc setBuffer:ids_buf offset:0 atIndex:2];
    [enc setBuffer:act_out offset:0 atIndex:3];
    [enc setBytes:&gargs length:sizeof(gargs) atIndex:4];
    size_t tg_bytes = (cfg.stage_x != 0u) ? (256u * 8u) : 16u;
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  } else {
    id<MTLBuffer> ids_buf = ids_override ? ids_override : ws.ids_by_batch.at(B)[rot_idx];
    const uint32_t rows_per_tg = cfg.sg_per_tg * cfg.rps;
    const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
    const uint32_t gy = args.n_rows * args.topk;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;

    [enc setComputePipelineState:pipe];
    if (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) {
      [enc setBuffer:ws.x offset:0 atIndex:0];
      [enc setBuffer:ws.wg offset:0 atIndex:1];
      [enc setBuffer:ws.sg offset:0 atIndex:2];
      [enc setBuffer:ws.wu offset:0 atIndex:3];
      [enc setBuffer:ws.su offset:0 atIndex:4];
      [enc setBuffer:ids_buf offset:0 atIndex:5];
      [enc setBuffer:act_out offset:0 atIndex:6];
      [enc setBytes:&args length:sizeof(args) atIndex:7];
    } else {
      [enc setBuffer:ws.x offset:0 atIndex:0];
      [enc setBuffer:ws.wg offset:0 atIndex:1];
      [enc setBuffer:ws.sg offset:0 atIndex:2];
      [enc setBuffer:ws.bg offset:0 atIndex:3];
      [enc setBuffer:ws.wu offset:0 atIndex:4];
      [enc setBuffer:ws.su offset:0 atIndex:5];
      [enc setBuffer:ws.bu offset:0 atIndex:6];
      [enc setBuffer:ids_buf offset:0 atIndex:7];
      [enc setBuffer:act_out offset:0 atIndex:8];
      [enc setBytes:&args length:sizeof(args) atIndex:9];
    }
    if (has_tg_arg) {
      size_t tg_bytes = (cfg.stage_x != 0u)
          ? ((ws.quant == QuantKind::Affine8) ? (128u * 8u) : (256u * 8u))
          : 16u;
      [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  }

  [enc endEncoding];
  [cb commit];
  return cb;
}

static double dispatch_gate_up_once(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t rot_idx,
    id<MTLBuffer> ids_override,
    id<MTLBuffer> act_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = enqueue_gate_up_async(
        queue, pipe, aux, ws, B, rot_idx, ids_override, act_out, args, cfg, has_tg_arg);
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
  }
}

static id<MTLCommandBuffer> enqueue_down_combine_async(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t rot_idx,
    id<MTLBuffer> act_in,
    id<MTLBuffer> ids_override,
    id<MTLBuffer> y_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  (void)aux;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  if ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.use_ptrs) {
    id<MTLBuffer> ids_buf = ids_override ? ids_override : ws.ids_by_batch.at(B)[rot_idx];
    const uint32_t gx = (args.hidden + cfg.rps - 1u) / cfg.rps;
    const uint32_t gy = args.n_rows;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    const GroupedArgs gargs = make_grouped_args(ws.shape, args.e_start, args.e_count, args.n_rows);

    fp4_ptrs_use_resources(enc, ws);
    [enc setComputePipelineState:pipe];
    [enc setBuffer:act_in offset:0 atIndex:0];
    [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
    [enc setBuffer:ids_buf offset:0 atIndex:2];
    [enc setBuffer:ws.wts offset:0 atIndex:3];
    [enc setBuffer:y_out offset:0 atIndex:4];
    [enc setBytes:&gargs length:sizeof(gargs) atIndex:5];
    size_t raw_tg = size_t(args.topk) * (cfg.rps + 1u) * sizeof(float);
    size_t tg_bytes = (cfg.sg_per_tg > 1u)
        ? std::max<size_t>(16u, (raw_tg + 15u) & ~size_t(15u))
        : 16u;
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  } else {
    id<MTLBuffer> ids_buf = ids_override ? ids_override : ws.ids_by_batch.at(B)[rot_idx];
    const uint32_t gx = (args.hidden + cfg.rps - 1u) / cfg.rps;
    const uint32_t gy = args.n_rows;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;

    [enc setComputePipelineState:pipe];
    if (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) {
      [enc setBuffer:act_in offset:0 atIndex:0];
      [enc setBuffer:ws.wd offset:0 atIndex:1];
      [enc setBuffer:ws.sd offset:0 atIndex:2];
      [enc setBuffer:ids_buf offset:0 atIndex:3];
      [enc setBuffer:ws.wts offset:0 atIndex:4];
      [enc setBuffer:y_out offset:0 atIndex:5];
      [enc setBytes:&args length:sizeof(args) atIndex:6];
      if (has_tg_arg) {
        size_t raw_tg = size_t(args.topk) * (cfg.rps + 1u) * sizeof(float);
        size_t tg_bytes = (cfg.sg_per_tg > 1u)
            ? std::max<size_t>(16u, (raw_tg + 15u) & ~size_t(15u))
            : 16u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      }
    } else {
      [enc setBuffer:act_in offset:0 atIndex:0];
      [enc setBuffer:ws.wd offset:0 atIndex:1];
      [enc setBuffer:ws.sd offset:0 atIndex:2];
      [enc setBuffer:ws.bd offset:0 atIndex:3];
      [enc setBuffer:ids_buf offset:0 atIndex:4];
      [enc setBuffer:ws.wts offset:0 atIndex:5];
      [enc setBuffer:y_out offset:0 atIndex:6];
      [enc setBytes:&args length:sizeof(args) atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  }

  [enc endEncoding];
  [cb commit];
  return cb;
}

static double dispatch_gate_up_burst(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t start_rot,
    uint32_t n_rots,
    uint32_t n_inner,
    id<MTLBuffer> act_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  (void)aux;
  if (n_inner <= 1u) {
    return dispatch_gate_up_once(queue, pipe, aux, ws, B, start_rot % n_rots, nil, act_out, args, cfg, has_tg_arg);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t rows_per_tg = cfg.sg_per_tg * cfg.rps;
    const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
    const uint32_t gy = args.n_rows * args.topk;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    if ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.use_ptrs) {
      const GroupedArgs gargs = make_grouped_args(ws.shape, args.e_start, args.e_count, args.n_rows);
      fp4_ptrs_use_resources(enc, ws);
      [enc setComputePipelineState:pipe];
      [enc setBuffer:ws.x offset:0 atIndex:0];
      [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
      [enc setBuffer:act_out offset:0 atIndex:3];
      [enc setBytes:&gargs length:sizeof(gargs) atIndex:4];
      size_t tg_bytes = (cfg.stage_x != 0u) ? (256u * 8u) : 16u;
      [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    } else {
      [enc setComputePipelineState:pipe];
      if (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) {
        [enc setBuffer:ws.x offset:0 atIndex:0];
        [enc setBuffer:ws.wg offset:0 atIndex:1];
        [enc setBuffer:ws.sg offset:0 atIndex:2];
        [enc setBuffer:ws.wu offset:0 atIndex:3];
        [enc setBuffer:ws.su offset:0 atIndex:4];
        [enc setBuffer:act_out offset:0 atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
      } else {
        [enc setBuffer:ws.x offset:0 atIndex:0];
        [enc setBuffer:ws.wg offset:0 atIndex:1];
        [enc setBuffer:ws.sg offset:0 atIndex:2];
        [enc setBuffer:ws.bg offset:0 atIndex:3];
        [enc setBuffer:ws.wu offset:0 atIndex:4];
        [enc setBuffer:ws.su offset:0 atIndex:5];
        [enc setBuffer:ws.bu offset:0 atIndex:6];
        [enc setBuffer:act_out offset:0 atIndex:8];
        [enc setBytes:&args length:sizeof(args) atIndex:9];
      }
      if (has_tg_arg) {
        size_t tg_bytes = (cfg.stage_x != 0u)
            ? ((ws.quant == QuantKind::Affine8) ? (128u * 8u) : (256u * 8u))
            : 16u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      }
      const uint32_t ids_idx = (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) ? 5u : 7u;
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:ids_idx];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
    return ((cb.GPUEndTime - cb.GPUStartTime) * 1e6) / static_cast<double>(n_inner);
  }
}

static double dispatch_down_combine_once(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t rot_idx,
    id<MTLBuffer> act_in,
    id<MTLBuffer> ids_override,
    id<MTLBuffer> y_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = enqueue_down_combine_async(
        queue, pipe, aux, ws, B, rot_idx, act_in, ids_override, y_out, args, cfg, has_tg_arg);
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
  }
}

static double dispatch_down_combine_burst(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    uint32_t start_rot,
    uint32_t n_rots,
    uint32_t n_inner,
    id<MTLBuffer> act_in,
    id<MTLBuffer> y_out,
    const FusedArgs& args,
    const Tier1Config& cfg,
    bool has_tg_arg) {
  (void)aux;
  if (n_inner <= 1u) {
    return dispatch_down_combine_once(queue, pipe, aux, ws, B, start_rot % n_rots, act_in, nil, y_out, args, cfg, has_tg_arg);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t gx = (args.hidden + cfg.rps - 1u) / cfg.rps;
    const uint32_t gy = args.n_rows;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    if ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.use_ptrs) {
      const GroupedArgs gargs = make_grouped_args(ws.shape, args.e_start, args.e_count, args.n_rows);
      fp4_ptrs_use_resources(enc, ws);
      [enc setComputePipelineState:pipe];
      [enc setBuffer:act_in offset:0 atIndex:0];
      [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
      [enc setBuffer:ws.wts offset:0 atIndex:3];
      [enc setBuffer:y_out offset:0 atIndex:4];
      [enc setBytes:&gargs length:sizeof(gargs) atIndex:5];
      size_t raw_tg = size_t(args.topk) * (cfg.rps + 1u) * sizeof(float);
      size_t tg_bytes = (cfg.sg_per_tg > 1u)
          ? std::max<size_t>(16u, (raw_tg + 15u) & ~size_t(15u))
          : 16u;
      [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    } else {
      [enc setComputePipelineState:pipe];
      if (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) {
        [enc setBuffer:act_in offset:0 atIndex:0];
        [enc setBuffer:ws.wd offset:0 atIndex:1];
        [enc setBuffer:ws.sd offset:0 atIndex:2];
        [enc setBuffer:ws.wts offset:0 atIndex:4];
        [enc setBuffer:y_out offset:0 atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        if (has_tg_arg) {
          size_t raw_tg = size_t(args.topk) * (cfg.rps + 1u) * sizeof(float);
          size_t tg_bytes = (cfg.sg_per_tg > 1u)
              ? std::max<size_t>(16u, (raw_tg + 15u) & ~size_t(15u))
              : 16u;
          [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        }
      } else {
        [enc setBuffer:act_in offset:0 atIndex:0];
        [enc setBuffer:ws.wd offset:0 atIndex:1];
        [enc setBuffer:ws.sd offset:0 atIndex:2];
        [enc setBuffer:ws.bd offset:0 atIndex:3];
        [enc setBuffer:ws.wts offset:0 atIndex:5];
        [enc setBuffer:y_out offset:0 atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
      }
      const uint32_t ids_idx = (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) ? 3u : 4u;
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:ids_idx];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
    return ((cb.GPUEndTime - cb.GPUStartTime) * 1e6) / static_cast<double>(n_inner);
  }
}

static double measure_memcpy_gbps(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    const TuneWorkspace& ws,
    id<MTLBuffer> uniq_buf,
    uint32_t n_uniq,
    double& floor_us_out) {
  std::vector<double> times;
  const int warmup = 3;
  const int iters = 11;
  uint64_t bytes = 0;

  const uint32_t u4_e = ws.u4_per_expert();
  const uint64_t n_mats = ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate) ? 2ULL : 3ULL;
  bytes = uint64_t(n_uniq) * n_mats * uint64_t(u4_e) * 16ULL;
  for (int it = 0; it < warmup + iters; ++it) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:mem_pipe];
      [enc setBuffer:uniq_buf offset:0 atIndex:1];
      [enc setBuffer:ws.sink offset:0 atIndex:2];
      [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
      [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
      if (!((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate)) {
        [enc setBuffer:ws.wg offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc setBuffer:ws.wu offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setBuffer:ws.wd offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (it >= warmup) {
        double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        if (dt > 0.0) times.push_back(dt);
      }
    }
  }

  std::sort(times.begin(), times.end());
  floor_us_out = times.empty() ? 1.0 : times.front();
  return (static_cast<double>(bytes) / 1e9) / (floor_us_out * 1e-6);
}

static Tier1Config default_cfg_for_shape(QuantKind q, const ShapeSpec& sp, const std::string& op) {
  if ((q == QuantKind::Nvfp4 || q == QuantKind::Mxfp4) && sp.use_ptrs) {
    return (op == "gate_up_glu") ? Tier1Config{4, 2, 1, 0} : Tier1Config{4, 4, 1, 0};
  }
  return default_cfg_for(q, op);
}

static id<MTLCommandBuffer> enqueue_slc_flush_async(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    const TuneWorkspace& ws,
    bool evict_wd = false) {
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();
  const bool has_wg = !((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate);
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:mem_pipe];
  [enc setBuffer:ws.uniq_all offset:0 atIndex:1];
  [enc setBuffer:ws.sink offset:0 atIndex:2];
  [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
  [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
  if (evict_wd) {
    // Flush wd first and stream wg+wu last so wd is genuinely evicted from Apple Silicon SLC
    // before down_combine runs (instead of being prefetched into SLC!).
    [enc setBuffer:ws.wd offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (has_wg) {
      [enc setBuffer:ws.wg offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setBuffer:ws.wu offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    if (has_wg) {
      [enc setBuffer:ws.wg offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setBuffer:ws.wu offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setBuffer:ws.wd offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  [enc endEncoding];
  [cb commit];
  return cb;
}

static double probe_memcpy_gbps_once(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    const TuneWorkspace& ws,
    bool evict_wd = false) {
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();
  const uint64_t n_mats = ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate) ? 2ULL : 3ULL;
  const uint64_t bytes = uint64_t(n_uniq) * n_mats * uint64_t(u4_e) * 16ULL;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = enqueue_slc_flush_async(queue, mem_pipe, ws, evict_wd);
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 0.0;
    double dt_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    if (dt_us <= 0.0) return 0.0;
    return (static_cast<double>(bytes) / 1e9) / (dt_us * 1e-6);
  }
}

static double run_gpu_warmup(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    id<MTLComputePipelineState> gu_pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    bool gu_is_ptrs = false) {
  (void)aux;
  const uint32_t B_max = ws.ids_by_batch.rbegin()->first;
  const FusedArgs args = make_fused_args(ws.quant, ws.shape, 0u, ws.shape.num_experts, B_max);
  const Tier1Config def_gu = gu_is_ptrs
      ? default_cfg_for_shape(ws.quant, ws.shape, "gate_up_glu")
      : default_cfg_for(ws.quant, "gate_up_glu");
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();

  // Sustain combined compute (gu_pipe) + memory (mem_pipe) load across ALL shapes
  // (including pointer-table FP4 shapes like ergo, minimax_m3, nemotron3_super)
  // until rolling memcpy_floor_gbps CV < 1.0% (min 650 ms, max 3000 ms cap).
  constexpr size_t ROLLING_W = 6;
  constexpr double MIN_WARMUP_MS = 650.0;
  constexpr double MAX_WARMUP_MS = 3000.0;
  constexpr double TARGET_CV_PCT = 1.0;
  std::deque<double> rolling_gbps;
  double last_cv_pct = 0.0;

  auto t_start = std::chrono::steady_clock::now();
  for (int it = 0; it < 4000; ++it) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      id<MTLBuffer> ids_warm = ws.ids_by_batch.at(B_max)[static_cast<size_t>(it) % ws.ids_by_batch.at(B_max).size()];
      const uint32_t rows_per_tg = def_gu.sg_per_tg * def_gu.rps;
      const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
      const uint32_t gy = args.n_rows * args.topk;
      const uint32_t tg_x = def_gu.sg_per_tg * 32u;

      if (gu_is_ptrs) {
        const GroupedArgs gargs = make_grouped_args(ws.shape, 0u, ws.shape.num_experts, B_max);
        fp4_ptrs_use_resources(enc, ws);
        [enc setComputePipelineState:gu_pipe];
        [enc setBuffer:ws.x offset:0 atIndex:0];
        [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
        [enc setBuffer:ids_warm offset:0 atIndex:2];
        [enc setBuffer:ws.act_cand offset:0 atIndex:3];
        [enc setBytes:&gargs length:sizeof(gargs) atIndex:4];
        [enc setThreadgroupMemoryLength:16u atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      } else {
        [enc setComputePipelineState:gu_pipe];
        if (ws.quant == QuantKind::Mxfp4 || ws.quant == QuantKind::Nvfp4) {
          [enc setBuffer:ws.x offset:0 atIndex:0];
          [enc setBuffer:ws.wg offset:0 atIndex:1];
          [enc setBuffer:ws.sg offset:0 atIndex:2];
          [enc setBuffer:ws.wu offset:0 atIndex:3];
          [enc setBuffer:ws.su offset:0 atIndex:4];
          [enc setBuffer:ids_warm offset:0 atIndex:5];
          [enc setBuffer:ws.act_cand offset:0 atIndex:6];
          [enc setBytes:&args length:sizeof(args) atIndex:7];
        } else {
          [enc setBuffer:ws.x offset:0 atIndex:0];
          [enc setBuffer:ws.wg offset:0 atIndex:1];
          [enc setBuffer:ws.sg offset:0 atIndex:2];
          [enc setBuffer:ws.bg offset:0 atIndex:3];
          [enc setBuffer:ws.wu offset:0 atIndex:4];
          [enc setBuffer:ws.su offset:0 atIndex:5];
          [enc setBuffer:ws.bu offset:0 atIndex:6];
          [enc setBuffer:ids_warm offset:0 atIndex:7];
          [enc setBuffer:ws.act_cand offset:0 atIndex:8];
          [enc setBytes:&args length:sizeof(args) atIndex:9];
        }
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }

      [enc setComputePipelineState:mem_pipe];
      [enc setBuffer:ws.uniq_all offset:0 atIndex:1];
      [enc setBuffer:ws.sink offset:0 atIndex:2];
      [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
      [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
      if (!((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate)) {
        [enc setBuffer:ws.wg offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc setBuffer:ws.wu offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setBuffer:ws.wd offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(64, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    if ((it % 4) == 3) {
      double gbps = probe_memcpy_gbps_once(queue, mem_pipe, ws);
      if (gbps > 0.0) {
        rolling_gbps.push_back(gbps);
        if (rolling_gbps.size() > ROLLING_W) rolling_gbps.pop_front();
        if (rolling_gbps.size() >= ROLLING_W) {
          std::vector<double> wv(rolling_gbps.begin(), rolling_gbps.end());
          last_cv_pct = compute_sample_stats(wv).cv_pct;
        }
      }
    }

    auto elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    if (elapsed_ms >= MAX_WARMUP_MS) break;
    if (it >= 24 && elapsed_ms >= MIN_WARMUP_MS &&
        rolling_gbps.size() >= ROLLING_W && last_cv_pct < TARGET_CV_PCT) {
      break;
    }
  }
  return last_cv_pct;
}

static ParityResult verify_gate_up_parity(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> base_pipe,
    id<MTLComputePipelineState> cand_pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    const Tier1Config& cand_cfg,
    bool cand_has_tg) {
  const Tier1Config base_cfg = default_cfg_for_shape(ws.quant, ws.shape, "gate_up_glu");
  const FusedArgs args_full = make_fused_args(ws.quant, ws.shape, 0u, ws.shape.num_experts, B);
  const size_t n_el = size_t(B) * ws.shape.topk * ws.shape.inter;
  std::memset([ws.act_ref contents], 0x5A, n_el * 2);
  std::memset([ws.act_cand contents], 0xA5, n_el * 2);

  double t_ref = dispatch_gate_up_once(queue, base_pipe, aux, ws, B, 0u, nil, ws.act_ref, args_full, base_cfg, false);
  double t_cand = dispatch_gate_up_once(queue, cand_pipe, aux, ws, B, 0u, nil, ws.act_cand, args_full, cand_cfg, cand_has_tg);
  if (t_ref < 0.0 || t_cand < 0.0) {
    ParityResult fail;
    fail.dispatch_ok = false;
    fail.total_elements = n_el;
    fail.mismatches = n_el;
    fail.max_ulp = 65535;
    return fail;
  }
  const uint16_t* ref_ptr = reinterpret_cast<const uint16_t*>([ws.act_ref contents]);
  const uint16_t* cand_ptr = reinterpret_cast<const uint16_t*>([ws.act_cand contents]);
  uint64_t untouched = 0;
  for (size_t i = 0; i < n_el; ++i) {
    if (cand_ptr[i] == 0xA5A5u && ref_ptr[i] != 0xA5A5u) ++untouched;
  }
  ParityResult p_full = compare_16bit(ref_ptr, cand_ptr, n_el, false);
  p_full.dispatch_ok = true;
  p_full.sentinel_untouched = untouched;
  if (!p_full.ok) return p_full;

  {
    const uint32_t B_part = std::min<uint32_t>(ws.max_batch, 4u);
    const uint32_t es = ws.shape.num_experts / 4u;
    const uint32_t ec = ws.shape.num_experts / 2u;
    const FusedArgs args_part = make_fused_args(ws.quant, ws.shape, es, ec, B_part);
    const size_t n_part = size_t(B_part) * ws.shape.topk * ws.shape.inter;
    std::memset([ws.act_ref contents], 0x00, n_part * 2);
    std::memset([ws.act_cand contents], 0x00, n_part * 2);
    t_ref = dispatch_gate_up_once(queue, base_pipe, aux, ws, B_part, 0u, ws.ids_partial, ws.act_ref, args_part, base_cfg, false);
    t_cand = dispatch_gate_up_once(queue, cand_pipe, aux, ws, B_part, 0u, ws.ids_partial, ws.act_cand, args_part, cand_cfg, cand_has_tg);
    if (t_ref < 0.0 || t_cand < 0.0) {
      p_full.ok = false;
      p_full.mismatches = n_part;
      p_full.max_ulp = 65535;
      return p_full;
    }
    ParityResult p_part = compare_16bit(
        reinterpret_cast<const uint16_t*>([ws.act_ref contents]),
        reinterpret_cast<const uint16_t*>([ws.act_cand contents]),
        n_part, false);
    if (!p_part.ok) return p_part;
    // Restore act_ref for full B.
    dispatch_gate_up_once(queue, base_pipe, aux, ws, B, 0u, nil, ws.act_ref, args_full, base_cfg, false);
  }
  return p_full;
}

static ParityResult verify_down_combine_parity(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> base_gu_pipe,
    id<MTLComputePipelineState> base_dc_pipe,
    id<MTLComputePipelineState> cand_dc_pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    uint32_t B,
    const Tier1Config& cand_cfg,
    bool cand_has_tg) {
  const Tier1Config base_gu_cfg = default_cfg_for_shape(ws.quant, ws.shape, "gate_up_glu");
  const Tier1Config base_dc_cfg = default_cfg_for_shape(ws.quant, ws.shape, "down_combine");
  const FusedArgs args_full = make_fused_args(ws.quant, ws.shape, 0u, ws.shape.num_experts, B);

  dispatch_gate_up_once(queue, base_gu_pipe, aux, ws, B, 0u, nil, ws.act_ref, args_full, base_gu_cfg, false);

  const size_t n_el = size_t(B) * ws.shape.hidden;
  std::memset([ws.y_ref contents], 0x5A, n_el * 2);
  std::memset([ws.y_cand contents], 0xA5, n_el * 2);

  double t_ref = dispatch_down_combine_once(queue, base_dc_pipe, aux, ws, B, 0u, ws.act_ref, nil, ws.y_ref, args_full, base_dc_cfg, false);
  double t_cand = dispatch_down_combine_once(queue, cand_dc_pipe, aux, ws, B, 0u, ws.act_ref, nil, ws.y_cand, args_full, cand_cfg, cand_has_tg);
  if (t_ref < 0.0 || t_cand < 0.0) {
    ParityResult fail;
    fail.total_elements = n_el;
    fail.mismatches = n_el;
    fail.max_ulp = 65535;
    return fail;
  }
  ParityResult p_full = compare_16bit(
      reinterpret_cast<const uint16_t*>([ws.y_ref contents]),
      reinterpret_cast<const uint16_t*>([ws.y_cand contents]),
      n_el, false);
  if (!p_full.ok) return p_full;

  {
    const uint32_t B_part = std::min<uint32_t>(ws.max_batch, 4u);
    const uint32_t es = ws.shape.num_experts / 4u;
    const uint32_t ec = ws.shape.num_experts / 2u;
    const FusedArgs args_part = make_fused_args(ws.quant, ws.shape, es, ec, B_part);
    dispatch_gate_up_once(queue, base_gu_pipe, aux, ws, B_part, 0u, ws.ids_partial, ws.act_ref, args_part, base_gu_cfg, false);
    const size_t n_part = size_t(B_part) * ws.shape.hidden;
    std::memset([ws.y_ref contents], 0x5A, n_part * 2);
    std::memset([ws.y_cand contents], 0xA5, n_part * 2);
    t_ref = dispatch_down_combine_once(queue, base_dc_pipe, aux, ws, B_part, 0u, ws.act_ref, ws.ids_partial, ws.y_ref, args_part, base_dc_cfg, false);
    t_cand = dispatch_down_combine_once(queue, cand_dc_pipe, aux, ws, B_part, 0u, ws.act_ref, ws.ids_partial, ws.y_cand, args_part, cand_cfg, cand_has_tg);
    if (t_ref < 0.0 || t_cand < 0.0) {
      p_full.ok = false;
      p_full.mismatches = n_part;
      p_full.max_ulp = 65535;
      return p_full;
    }
    ParityResult p_part = compare_16bit(
        reinterpret_cast<const uint16_t*>([ws.y_ref contents]),
        reinterpret_cast<const uint16_t*>([ws.y_cand contents]),
        n_part, false);
    if (!p_part.ok) return p_part;
    dispatch_gate_up_once(queue, base_gu_pipe, aux, ws, B, 0u, nil, ws.act_ref, args_full, base_gu_cfg, false);
  }
  return p_full;
}

static BenchMetrics make_bench_metrics_from_stats(
    const SampleStats& st,
    uint64_t active_bytes,
    uint32_t n_uniq,
    double dram_floor_gbps,
    double baseline_us_ref) {
  BenchMetrics m;
  m.active_bytes = active_bytes;
  m.n_uniq = n_uniq;
  m.min_us = st.min_us;
  m.median_us = st.median_us;
  m.p90_us = st.p90_us;
  m.q1_us = st.q1_us;
  m.q3_us = st.q3_us;
  m.iqr_us = st.iqr_us;
  m.mean_us = st.mean_us;
  m.cv_pct = st.cv_pct;
  if (m.median_us > 0.0) {
    m.achieved_gbps = (static_cast<double>(active_bytes) / 1e9) / (m.median_us * 1e-6);
    m.pct_of_memcpy = dram_floor_gbps > 0.0 ? (100.0 * m.achieved_gbps / dram_floor_gbps) : 0.0;
    m.speedup_vs_baseline = baseline_us_ref > 0.0 ? (baseline_us_ref / m.median_us) : 1.0;
  }
  return m;
}

static uint64_t active_bytes_for_op(const TuneWorkspace& ws, const std::string& op, uint32_t B) {
  const uint32_t n_uniq = ws.uniq_by_batch.at(B);
  const uint64_t mat_bytes = ws.weight_bytes_per_mat();
  const uint64_t gu_mats = (ws.quant == QuantKind::Nvfp4 && ws.shape.no_gate) ? 1ULL : 2ULL;
  return (op == "gate_up_glu")
      ? (uint64_t(n_uniq) * gu_mats * mat_bytes)
      : (uint64_t(n_uniq) * 1ULL * mat_bytes);
}

static BenchMetrics bench_op(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    const AuxPipes& aux,
    const std::string& op,
    const TuneWorkspace& ws,
    uint32_t B,
    const Tier1Config& cfg,
    bool has_tg_arg,
    double dram_floor_gbps,
    double baseline_us_ref,
    int warmup = 3,
    int iters = 11) {
  const FusedArgs args = make_fused_args(ws.quant, ws.shape, 0u, ws.shape.num_experts, B);
  const uint32_t n_rots = static_cast<uint32_t>(ws.ids_by_batch.at(B).size());
  const uint32_t n_uniq = ws.uniq_by_batch.at(B);
  const uint64_t active_bytes = active_bytes_for_op(ws, op, B);

  std::vector<double> times;
  times.reserve(iters);
  for (int it = 0; it < warmup + iters; ++it) {
    uint32_t ridx = static_cast<uint32_t>(it) % n_rots;
    double dt = (op == "gate_up_glu")
        ? dispatch_gate_up_once(queue, pipe, aux, ws, B, ridx, nil, ws.act_cand, args, cfg, has_tg_arg)
        : dispatch_down_combine_once(queue, pipe, aux, ws, B, ridx, ws.act_ref, nil, ws.y_cand, args, cfg, has_tg_arg);
    if (it >= warmup && dt > 0.0) times.push_back(dt);
  }

  SampleStats st = compute_sample_stats(times);
  return make_bench_metrics_from_stats(st, active_bytes, n_uniq, dram_floor_gbps, baseline_us_ref);
}

static std::vector<Tier1Config> generate_sweep_grid(QuantKind q, const std::string& op, bool guided = false) {
  (void)q;
  std::vector<Tier1Config> grid;
  const uint32_t sgs[] = {1, 2, 4, 8};
  const uint32_t rpss[] = {1, 2, 4, 8};
  if (guided) {
    // 16-point guided grid: sg in {1,2,4,8} x rps in {1,2,4,8}, k_unroll=1, stage_x=0.
    for (uint32_t sg : sgs) {
      for (uint32_t rps : rpss) {
        grid.push_back({sg, rps, 1u, 0u});
      }
    }
    return grid;
  }
  const uint32_t kus[] = {1, 2};
  if (op == "gate_up_glu") {
    for (uint32_t sg : sgs) {
      for (uint32_t rps : rpss) {
        for (uint32_t ku : kus) {
          grid.push_back({sg, rps, ku, 0});
          if (sg >= 2) grid.push_back({sg, rps, ku, 1});
        }
      }
    }
  } else {
    for (uint32_t sg : sgs) {
      for (uint32_t rps : rpss) {
        for (uint32_t ku : kus) {
          grid.push_back({sg, rps, ku, 0});
        }
      }
    }
  }
  return grid;
}

static void write_output(const std::string& out_path, const std::string& content) {
  if (out_path.empty()) {
    std::cout << content << "\n";
  } else {
    std::ofstream ofs(out_path, std::ios::out | std::ios::binary);
    ofs << content << "\n";
  }
}

static size_t find_matching_bracket(const std::string& s, size_t open_pos, char open_c, char close_c) {
  int depth = 0;
  bool in_str = false;
  bool escaped = false;
  for (size_t i = open_pos; i < s.size(); ++i) {
    char c = s[i];
    if (in_str) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == open_c) {
      ++depth;
    } else if (c == close_c) {
      --depth;
      if (depth == 0) return i;
    }
  }
  return std::string::npos;
}

static std::string find_top_level_str(const std::string& obj, const std::string& key) {
  int brace_depth = 0;
  int bracket_depth = 0;
  size_t i = 0;
  while (i < obj.size()) {
    char c = obj[i];
    if (c == '"') {
      size_t s_start = i + 1;
      ++i;
      bool esc = false;
      while (i < obj.size()) {
        if (esc) {
          esc = false;
        } else if (obj[i] == '\\') {
          esc = true;
        } else if (obj[i] == '"') {
          break;
        }
        ++i;
      }
      size_t s_end = i;
      if (i < obj.size()) ++i;
      if (brace_depth == 1 && bracket_depth == 0) {
        size_t j = i;
        while (j < obj.size() && std::isspace(static_cast<unsigned char>(obj[j]))) ++j;
        if (j < obj.size() && obj[j] == ':' &&
            (s_end - s_start) == key.size() &&
            obj.compare(s_start, key.size(), key) == 0) {
          size_t v = j + 1;
          while (v < obj.size() && std::isspace(static_cast<unsigned char>(obj[v]))) ++v;
          if (v >= obj.size() || obj[v] != '"') return "";
          ++v;
          std::string out;
          while (v < obj.size() && obj[v] != '"') {
            if (obj[v] == '\\' && v + 1 < obj.size()) ++v;
            out.push_back(obj[v++]);
          }
          return out;
        }
      }
      continue;
    }
    if (c == '{') ++brace_depth;
    else if (c == '}') --brace_depth;
    else if (c == '[') ++bracket_depth;
    else if (c == ']') --bracket_depth;
    ++i;
  }
  return "";
}

static std::vector<std::tuple<std::string, std::string, uint32_t, Tier1Config>> parse_tuning_entries(const std::string& json_text) {
  std::vector<std::tuple<std::string, std::string, uint32_t, Tier1Config>> out;
  auto find_str = [](const std::string& obj, const std::string& key) -> std::string {
    std::string pat = "\"" + key + "\"";
    size_t k = obj.find(pat);
    if (k == std::string::npos) return "";
    size_t c = obj.find(':', k + pat.size());
    if (c == std::string::npos) return "";
    size_t q1 = obj.find('"', c + 1);
    if (q1 == std::string::npos) return "";
    size_t q2 = obj.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return obj.substr(q1 + 1, q2 - q1 - 1);
  };
  // Strict TOP-LEVEL schema gate: fail closed on missing, unknown, or nested-decoy schemas.
  if (find_top_level_str(json_text, "schema") != "hybridafd.tuning.v1") {
    return out;
  }
  size_t pos = json_text.find("\"entries\"");
  if (pos == std::string::npos) return out;
  size_t arr_start = json_text.find('[', pos);
  if (arr_start == std::string::npos) return out;
  size_t arr_end = find_matching_bracket(json_text, arr_start, '[', ']');
  if (arr_end == std::string::npos || arr_end <= arr_start) return out;
  std::string body = json_text.substr(arr_start, arr_end - arr_start + 1);
  auto find_uint = [](const std::string& obj, const std::string& key) -> uint32_t {
    std::string pat = "\"" + key + "\"";
    size_t k = obj.find(pat);
    if (k == std::string::npos) return 0;
    size_t c = obj.find(':', k + pat.size());
    if (c == std::string::npos) return 0;
    size_t p = c + 1;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    if (p >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[p]))) return 0;
    return static_cast<uint32_t>(std::stoul(obj.substr(p)));
  };

  size_t cur = 1;
  while (cur < body.size()) {
    size_t b1 = body.find('{', cur);
    if (b1 == std::string::npos) break;
    size_t b2 = find_matching_bracket(body, b1, '{', '}');
    if (b2 == std::string::npos) break;
    std::string obj = body.substr(b1, b2 - b1 + 1);
    std::string sh = find_str(obj, "shape");
    std::string op = find_str(obj, "op");
    uint32_t batch = find_uint(obj, "batch");
    std::string cfg_scope = obj;
    size_t cfg_pos = obj.find("\"cfg\"");
    if (cfg_pos != std::string::npos) {
      size_t c1 = obj.find('{', cfg_pos);
      if (c1 != std::string::npos) {
        size_t c2 = find_matching_bracket(obj, c1, '{', '}');
        if (c2 != std::string::npos) cfg_scope = obj.substr(c1, c2 - c1 + 1);
      }
    }
    Tier1Config cfg{
        find_uint(cfg_scope, "sg_per_tg"),
        find_uint(cfg_scope, "rps"),
        find_uint(cfg_scope, "k_unroll"),
        find_uint(cfg_scope, "stage_x"),
    };
    if (!sh.empty() && !op.empty() && batch > 0 && cfg.sg_per_tg > 0 && cfg.rps > 0) {
      out.emplace_back(sh, op, batch, cfg);
    }
    cur = b2 + 1;
  }
  return out;
}

// Zero-GPU host self-test verifying SHA-256, noise-floor hysteresis, 20-shuffle
// permutation-invariant canonical tie-breaking, paired-wins gate, and JSON parser.
static int run_host_self_test() {
  // 1. SHA-256 NIST vectors.
  if (sha256_hex("") != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") {
    std::cerr << "self-test FAILED: sha256('') mismatch\n";
    return 1;
  }
  if (sha256_hex("abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
    std::cerr << "self-test FAILED: sha256('abc') mismatch\n";
    return 1;
  }

  // 2. Hysteresis keeps default when challenger is only 0.8% faster (< 1.5% floor).
  {
    const Tier1Config def_cfg{2, 2, 1, 0};
    const Tier1Config cand_cfg{4, 4, 2, 1};
    std::vector<double> def_t(15, 100.0);
    std::vector<double> cand_t(15, 99.2);
    auto dec = select_tournament_winner({{def_cfg, def_t}, {cand_cfg, cand_t}}, &def_cfg, 0.5, 1.5);
    if (!(dec.winner_idx == 0 && dec.tie_break_reason == "kept_default_within_hysteresis")) {
      std::cerr << "self-test FAILED: hysteresis did not keep default\n";
      return 1;
    }
  }

  // 3. Genuine 10% speedup winning 14/15 rounds overrides default.
  {
    const Tier1Config def_cfg{2, 2, 1, 0};
    const Tier1Config fast_cfg{4, 2, 1, 0};
    std::vector<double> def_t(15, 100.0);
    std::vector<double> fast_t(15, 90.0);
    fast_t[0] = 101.0;  // 14/15 wins
    auto dec = select_tournament_winner({{def_cfg, def_t}, {fast_cfg, fast_t}}, &def_cfg, 0.5, 1.5);
    if (!(dec.winner_idx == 1 && dec.paired_wins == 14 && dec.tie_break_reason == "clear_winner")) {
      std::cerr << "self-test FAILED: genuine speedup did not pass paired gate\n";
      return 1;
    }
  }

  // 4. Permutation invariance across 20 deterministic shuffles for tied winners.
  {
    const Tier1Config def_cfg{4, 4, 1, 0};
    std::vector<TournamentCandidate> base_cands = {
        {def_cfg, std::vector<double>(15, 120.0)},
        {{8, 4, 2, 1}, std::vector<double>(15, 90.0)},
        {{2, 2, 1, 0}, std::vector<double>(15, 90.4)},  // simplest canonical tuple, within 0.44% of fastest
        {{4, 2, 1, 0}, std::vector<double>(15, 90.2)},
        {{2, 4, 2, 0}, std::vector<double>(15, 90.1)},
    };
    const Tier1Config expected{2, 2, 1, 0};
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int s = 0; s < 20; ++s) {
      std::vector<TournamentCandidate> perm = base_cands;
      for (size_t i = perm.size() - 1; i > 0; --i) {
        size_t j = static_cast<size_t>(splitmix64(rng) % (i + 1));
        std::swap(perm[i], perm[j]);
      }
      auto dec = select_tournament_winner(perm, &def_cfg, 0.5, 1.5);
      if (!(perm[dec.winner_idx].cfg == expected) || dec.tie_break_reason != "canonical_tie_break") {
        std::cerr << "self-test FAILED: permutation invariance broken on shuffle " << s << "\n";
        return 1;
      }
    }
  }

  // 5. parse_tuning_entries enforces hybridafd.tuning.v1 and handles provenance + per-entry stats cleanly.
  {
    const std::string doc = R"({
      "schema": "hybridafd.tuning.v1",
      "provenance": {"shader_sha256": "abc", "warmup_cv_pct": 0.4, "interleaved_rounds": 15, "hysteresis_pct": 1.5},
      "entries": [
        {
          "shape": "minimax_m3",
          "op": "gate_up_glu",
          "batch": 1,
          "cfg": {"sg_per_tg": 2, "rps": 1, "k_unroll": 1, "stage_x": 0},
          "stats": {"iqr_us": 0.25, "cv_pct": 0.31, "paired_wins": 15, "tie_break_reason": "clear_winner"}
        }
      ],
      "extra_array": [1, 2, 3]
    })";
    auto ents = parse_tuning_entries(doc);
    if (ents.size() != 1 || std::get<0>(ents[0]) != "minimax_m3" ||
        !(std::get<3>(ents[0]) == Tier1Config{2, 1, 1, 0})) {
      std::cerr << "self-test FAILED: parse_tuning_entries failed with provenance/stats\n";
      return 1;
    }
    const std::string bad_v0 = R"({"schema":"hybridafd.tuning.v0","entries":[{"shape":"dsv41","op":"gate_up_glu","batch":1,"cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]})";
    if (!parse_tuning_entries(bad_v0).empty()) {
      std::cerr << "self-test FAILED: parse_tuning_entries accepted v0 schema\n";
      return 1;
    }
    const std::string bad_v99 = R"({"schema":"hybridafd.tuning.v99","entries":[{"shape":"dsv41","op":"gate_up_glu","batch":1,"cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]})";
    if (!parse_tuning_entries(bad_v99).empty()) {
      std::cerr << "self-test FAILED: parse_tuning_entries accepted v99 schema\n";
      return 1;
    }
    const std::string decoy_doc = R"({"provenance":{"schema":"hybridafd.tuning.v1"},"schema":"hybridafd.tuning.v99","entries":[{"shape":"dsv41","op":"gate_up_glu","batch":1,"cfg":{"sg_per_tg":2,"rps":2,"k_unroll":1,"stage_x":0}}]})";
    if (!parse_tuning_entries(decoy_doc).empty()) {
      std::cerr << "self-test FAILED: parse_tuning_entries accepted nested schema decoy\n";
      return 1;
    }
    if (generate_sweep_grid(QuantKind::Mxfp4, "gate_up_glu", true).size() != 16) {
      std::cerr << "self-test FAILED: guided grid must have exactly 16 candidates\n";
      return 1;
    }
  }

  std::cout << "{\"ok\": true, \"mode\": \"self-test\", \"checks\": 5}\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string mode;
    std::string quant_str = "affine4";
    std::string baseline_path;
    std::string tier1_path;
    std::string candidate_path;
    std::string tuning_path;
    std::string shape_name = "auto";
    std::string batches_str = "1,2,4,8,16";
    std::string out_path;
    int warmup = 3;
    int iters = 11;
    uint32_t pool_experts_override = 0;
    bool deterministic = true;
    bool guided = false;
    int interleaved_rounds = 15;
    double hysteresis_pct = 1.5;
    double epsilon_us = 0.5;
    uint32_t align_offset = 0;
    bool run_self_test = false;
    std::string sha256_shader_path;
    std::string controls_path = "metal/kernels/contract_controls.metal";

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) {
          std::cerr << "Missing value for " << arg << "\n";
          std::exit(2);
        }
        return argv[++i];
      };
      if (arg == "--version" || arg == "-V") {
        std::cout << "hybridafd-tune-metal 0.1.0 (proto=v1, target=darwin-arm64)\n";
        return 0;
      }
      if (arg == "--mode") mode = next();
      else if (arg == "--quant") quant_str = next();
      else if (arg == "--baseline") baseline_path = next();
      else if (arg == "--tier1") tier1_path = next();
      else if (arg == "--candidate") candidate_path = next();
      else if (arg == "--tuning") tuning_path = next();
      else if (arg == "--shape") shape_name = next();
      else if (arg == "--batches") batches_str = next();
      else if (arg == "--out") out_path = next();
      else if (arg == "--warmup") warmup = std::stoi(next());
      else if (arg == "--iters") iters = std::stoi(next());
      else if (arg == "--pool-experts") pool_experts_override = static_cast<uint32_t>(std::stoul(next()));
      else if (arg == "--deterministic") deterministic = true;
      else if (arg == "--no-deterministic") deterministic = false;
      else if (arg == "--guided") guided = true;
      else if (arg == "--exhaustive") guided = false;
      else if (arg == "--rounds") interleaved_rounds = std::max(1, std::stoi(next()));
      else if (arg == "--hysteresis-pct") hysteresis_pct = std::max(0.0, std::stod(next()));
      else if (arg == "--epsilon-us") epsilon_us = std::max(0.0, std::stod(next()));
      else if (arg == "--align-offset") {
        align_offset = static_cast<uint32_t>(std::stoul(next()));
        if (align_offset != 0u && align_offset != 8u) {
          std::cerr << "Invalid --align-offset: " << align_offset << " (expected 0 or 8)\n";
          return 2;
        }
      }
      else if (arg == "--self-test") run_self_test = true;
      else if (arg == "--sha256-shader") sha256_shader_path = next();
      else if (arg == "--controls") controls_path = next();
      else if (arg == "--json") { /* JSON is always emitted */ }
      else {
        std::cerr << "Unknown argument: " << arg << "\n";
        return 2;
      }
    }

    // Zero-GPU host-only helpers (executed before touching any Metal device).
    if (run_self_test) {
      return run_host_self_test();
    }
    if (!sha256_shader_path.empty()) {
      std::string expanded = read_metal_source(sha256_shader_path);
      if (expanded.empty()) {
        std::cerr << "Failed to read shader: " << sha256_shader_path << "\n";
        return 1;
      }
      std::cout << "{\"ok\": true, \"path\": \"" << json_escape(sha256_shader_path)
                << "\", \"shader_sha256\": \"" << sha256_hex(expanded) << "\"}\n";
      return 0;
    }

    if (mode.empty()) {
      std::cerr << "Usage: tune_metal --quant affine4|affine8|mxfp4|nvfp4 --mode verify-zero-overhead|tune|eval-candidate|replay-tuning ...\n";
      return 2;
    }

    const QuantKind quant = parse_quant(quant_str);
    if (baseline_path.empty()) baseline_path = default_baseline_path(quant);
    if (tier1_path.empty()) tier1_path = default_tier1_path(quant);

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::cerr << "No Metal GPU device available.\n";
      return 1;
    }
    std::string gpu_name = [[device name] UTF8String];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) {
      std::cerr << "Failed to create Metal command queue.\n";
      return 1;
    }

    // =========================================================================
    // MODE 6: verify-controls (positive controls + negative-control falsification
    //         + full CFG_STAGE_X / CFG_K_UNROLL / K-tail specialization matrix)
    // =========================================================================
    if (mode == "verify-controls") {
      if (!std::filesystem::exists(controls_path)) {
        std::ostringstream ej;
        ej << "{\"mode\": \"verify-controls\", \"ok\": false, \"error\": \"Contract controls shader not found ("
           << json_escape(controls_path)
           << "); verify-controls is a lab-only falsification harness.\"}";
        write_output(out_path, ej.str());
        return 2;
      }
      std::string err_c;
      double ctrl_compile_ms = 0.0;
      id<MTLLibrary> ctrl_lib = compile_metal_library(device, controls_path, err_c, ctrl_compile_ms);
      if (!ctrl_lib) {
        std::cerr << "Contract controls Metal compile failed (" << controls_path << "): " << err_c << "\n";
        return 1;
      }
      double b_ms = 0.0;
      id<MTLLibrary> mx_base_lib = compile_metal_library(device, default_baseline_path(QuantKind::Mxfp4), err_c, b_ms);
      id<MTLLibrary> nv_base_lib = compile_metal_library(device, default_baseline_path(QuantKind::Nvfp4), err_c, b_ms);
      id<MTLLibrary> mx_t1_lib = compile_metal_library(device, default_tier1_path(QuantKind::Mxfp4), err_c, b_ms);
      id<MTLLibrary> nv_t1_lib = compile_metal_library(device, default_tier1_path(QuantKind::Nvfp4), err_c, b_ms);
      if (!mx_base_lib || !nv_base_lib || !mx_t1_lib || !nv_t1_lib) {
        std::cerr << "Metal compile failed in verify-controls: " << err_c << "\n";
        return 1;
      }
      double p_ms_c = 0.0;
      id<MTLComputePipelineState> mx_base_gu = make_pipeline(
          device, mx_base_lib, "mxfp4_gate_up_glu", nullptr, err_c, p_ms_c, -1, 0, 0.0f);
      id<MTLComputePipelineState> mx_base_dc = make_pipeline(
          device, mx_base_lib, "mxfp4_down_combine", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> mx_base_ptrs_gu = make_pipeline(
          device, mx_base_lib, "mxfp4_gate_up_glu_ptrs_dec", nullptr, err_c, p_ms_c, -1, 0);
      id<MTLComputePipelineState> mx_base_ptrs_dc = make_pipeline(
          device, mx_base_lib, "mxfp4_down_combine_ptrs_dec", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> nv_base_gu = make_pipeline(
          device, nv_base_lib, "nvfp4_gate_up_glu", nullptr, err_c, p_ms_c, -1, 0, 0.0f);
      id<MTLComputePipelineState> nv_base_dc = make_pipeline(
          device, nv_base_lib, "nvfp4_down_combine", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> nv_base_ptrs_gu = make_pipeline(
          device, nv_base_lib, "nvfp4_gate_up_glu_ptrs_dec", nullptr, err_c, p_ms_c, -1, 3);
      if (!mx_base_gu || !mx_base_dc || !mx_base_ptrs_gu || !mx_base_ptrs_dc || !nv_base_gu || !nv_base_dc || !nv_base_ptrs_gu) {
        std::cerr << "Baseline pipeline creation failed in verify-controls: " << err_c << "\n";
        return 1;
      }

      const Tier1Config ctrl_cfg{2u, 2u, 1u, 0u};
      AuxPipes aux_c;

      // 1. MXFP4 non-1024-multiple K control shape (K=2304 -> 2304 % 1024 = 256 tail)
      ShapeSpec sp_mx{"mxfp4_control_tail", 2304u, 1344u, 4u, 8u, 4u, false, false, 0u, 0.0f, 1.702f, 1.0f, "control/mxfp4-tail"};
      TuneWorkspace ws_mx;
      if (!ws_mx.init(device, QuantKind::Mxfp4, sp_mx, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;

      // 2. NVFP4 narrow-K non-1024-multiple control shape (K=1344 -> 1344 % 1024 = 320 tail)
      ShapeSpec sp_nv{"nvfp4_control_narrow", 1344u, 2304u, 4u, 8u, 4u, true, true, 3u, 0.0f, 1.702f, 1.0f, "control/nvfp4-narrow"};
      TuneWorkspace ws_nv;
      if (!ws_nv.init(device, QuantKind::Nvfp4, sp_nv, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;

      // 3. MXFP4 pointer-table non-1024-multiple K control shape (H=1344, I=1344 -> 320 tail on BOTH gu & dc)
      ShapeSpec sp_mx_ptrs{"mxfp4_control_ptrs_tail", 1344u, 1344u, 4u, 8u, 4u, true, false, 0u, 0.0f, 1.702f, 1.0f, "control/mxfp4-ptrs-tail"};
      TuneWorkspace ws_mx_ptrs;
      if (!ws_mx_ptrs.init(device, QuantKind::Mxfp4, sp_mx_ptrs, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;

      // Positive controls: real refactored production kernels MUST match 0-ULP on all control shapes!
      struct PosResult {
        std::string name;
        std::string shape;
        Tier1Config cfg;
        ParityResult pr;
      };
      std::vector<PosResult> positives;
      {
        double cms = 0.0;
        id<MTLComputePipelineState> p_mx = make_pipeline(device, mx_t1_lib, "mxfp4_gate_up_glu", &ctrl_cfg, err_c, cms, -1, 0, 0.0f);
        id<MTLComputePipelineState> p_nv = make_pipeline(device, nv_t1_lib, "nvfp4_up_relu2_narrow_dec", &ctrl_cfg, err_c, cms, 0, 3);
        id<MTLComputePipelineState> p_mx_pgu = make_pipeline(device, mx_t1_lib, "mxfp4_gate_up_glu_ptrs_dec", &ctrl_cfg, err_c, cms, 1, 0);
        id<MTLComputePipelineState> p_mx_pdc = make_pipeline(device, mx_t1_lib, "mxfp4_down_combine_ptrs_dec", &ctrl_cfg, err_c, cms);
        if (!p_mx || !p_nv || !p_mx_pgu || !p_mx_pdc) {
          std::cerr << "Positive control pipeline creation failed: " << err_c << "\n";
          return 1;
        }
        positives.push_back({"mxfp4_gate_up_glu", sp_mx.name, ctrl_cfg,
            verify_gate_up_parity(queue, mx_base_gu, p_mx, aux_c, ws_mx, 1u, ctrl_cfg, true)});
        positives.push_back({"nvfp4_up_relu2_narrow_dec", sp_nv.name, ctrl_cfg,
            verify_gate_up_parity(queue, nv_base_ptrs_gu, p_nv, aux_c, ws_nv, 1u, ctrl_cfg, true)});
        positives.push_back({"mxfp4_gate_up_glu_ptrs_dec", sp_mx_ptrs.name, ctrl_cfg,
            verify_gate_up_parity(queue, mx_base_ptrs_gu, p_mx_pgu, aux_c, ws_mx_ptrs, 1u, ctrl_cfg, true)});
        positives.push_back({"mxfp4_down_combine_ptrs_dec", sp_mx_ptrs.name, ctrl_cfg,
            verify_down_combine_parity(queue, mx_base_ptrs_gu, mx_base_ptrs_dc, p_mx_pdc, aux_c, ws_mx_ptrs, 1u, ctrl_cfg, true)});
      }
      bool all_positives_ok = true;
      for (const auto& pr : positives) {
        if (!pr.pr.ok || !pr.pr.dispatch_ok || pr.pr.mismatches != 0u || pr.pr.max_ulp != 0u) {
          all_positives_ok = false;
        }
      }

      // Specialization matrix: verify CFG_STAGE_X=1, CFG_K_UNROLL=2, and CFG_SG_PER_TG=1 across all available Family-1 quants
      std::vector<PosResult> spec_checks;
      const std::vector<Tier1Config> gu_specs = {
          {2u, 2u, 2u, 0u}, // CFG_K_UNROLL=2
          {2u, 2u, 1u, 1u}, // CFG_STAGE_X=1
          {4u, 2u, 2u, 1u}, // CFG_K_UNROLL=2 + CFG_STAGE_X=1
          {8u, 2u, 2u, 1u}, // M4 Pro specialization
      };
      const std::vector<Tier1Config> dc_specs = {
          {1u, 4u, 2u, 0u}, // CFG_SG_PER_TG=1 zero-barrier + CFG_K_UNROLL=2
          {4u, 4u, 2u, 0u}, // CFG_SG_PER_TG>1 padded TG + CFG_K_UNROLL=2
      };
      // MXFP4 fused + ptrs + NVFP4 narrow
      for (const auto& sc : gu_specs) {
        double cms = 0.0;
        id<MTLComputePipelineState> pmx = make_pipeline(device, mx_t1_lib, "mxfp4_gate_up_glu", &sc, err_c, cms, -1, 0, 0.0f);
        id<MTLComputePipelineState> pmxp = make_pipeline(device, mx_t1_lib, "mxfp4_gate_up_glu_ptrs_dec", &sc, err_c, cms, 1, 0);
        id<MTLComputePipelineState> pnv = make_pipeline(device, nv_t1_lib, "nvfp4_up_relu2_narrow_dec", &sc, err_c, cms, 0, 3);
        if (!pmx || !pmxp || !pnv) {
          std::cerr << "Specialization GU pipeline creation failed: " << err_c << "\n";
          return 1;
        }
        spec_checks.push_back({"mxfp4_gate_up_glu", sp_mx.name, sc,
            verify_gate_up_parity(queue, mx_base_gu, pmx, aux_c, ws_mx, 1u, sc, true)});
        spec_checks.push_back({"mxfp4_gate_up_glu_ptrs_dec", sp_mx_ptrs.name, sc,
            verify_gate_up_parity(queue, mx_base_ptrs_gu, pmxp, aux_c, ws_mx_ptrs, 1u, sc, true)});
        spec_checks.push_back({"nvfp4_up_relu2_narrow_dec", sp_nv.name, sc,
            verify_gate_up_parity(queue, nv_base_ptrs_gu, pnv, aux_c, ws_nv, 1u, sc, true)});
      }
      for (const auto& sc : dc_specs) {
        double cms = 0.0;
        id<MTLComputePipelineState> pmxd = make_pipeline(device, mx_t1_lib, "mxfp4_down_combine", &sc, err_c, cms);
        id<MTLComputePipelineState> pmxpd = make_pipeline(device, mx_t1_lib, "mxfp4_down_combine_ptrs_dec", &sc, err_c, cms);
        if (!pmxd || !pmxpd) {
          std::cerr << "Specialization DC pipeline creation failed: " << err_c << "\n";
          return 1;
        }
        spec_checks.push_back({"mxfp4_down_combine", sp_mx.name, sc,
            verify_down_combine_parity(queue, mx_base_gu, mx_base_dc, pmxd, aux_c, ws_mx, 1u, sc, true)});
        spec_checks.push_back({"mxfp4_down_combine_ptrs_dec", sp_mx_ptrs.name, sc,
            verify_down_combine_parity(queue, mx_base_ptrs_gu, mx_base_ptrs_dc, pmxpd, aux_c, ws_mx_ptrs, 1u, sc, true)});
      }
      // NVFP4 fused
      {
        ShapeSpec sp_nv_fused{"nvfp4_control_fused", 2304u, 1344u, 4u, 8u, 4u, false, false, 0u, 0.0f, 1.702f, 1.0f, "control/nvfp4-fused"};
        TuneWorkspace ws_nvf;
        if (!ws_nvf.init(device, QuantKind::Nvfp4, sp_nv_fused, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;
        for (const auto& sc : gu_specs) {
          double cms = 0.0;
          id<MTLComputePipelineState> p = make_pipeline(device, nv_t1_lib, "nvfp4_gate_up_glu", &sc, err_c, cms, -1, 0, 0.0f);
          if (!p) return 1;
          spec_checks.push_back({"nvfp4_gate_up_glu", sp_nv_fused.name, sc,
              verify_gate_up_parity(queue, nv_base_gu, p, aux_c, ws_nvf, 1u, sc, true)});
        }
        for (const auto& sc : dc_specs) {
          double cms = 0.0;
          id<MTLComputePipelineState> p = make_pipeline(device, nv_t1_lib, "nvfp4_down_combine", &sc, err_c, cms);
          if (!p) return 1;
          spec_checks.push_back({"nvfp4_down_combine", sp_nv_fused.name, sc,
              verify_down_combine_parity(queue, nv_base_gu, nv_base_dc, p, aux_c, ws_nvf, 1u, sc, true)});
        }
      }
      // Affine4 & Affine8 (when present in lab checkout)
      for (QuantKind aq : {QuantKind::Affine4, QuantKind::Affine8}) {
        const std::string abase = default_baseline_path(aq);
        const std::string at1 = default_tier1_path(aq);
        if (!std::filesystem::exists(abase) || !std::filesystem::exists(at1)) continue;
        id<MTLLibrary> ab_lib = compile_metal_library(device, abase, err_c, b_ms);
        id<MTLLibrary> at_lib = compile_metal_library(device, at1, err_c, b_ms);
        if (!ab_lib || !at_lib) {
          std::cerr << "Affine compile failed in verify-controls: " << err_c << "\n";
          return 1;
        }
        const std::string gu_fn = kernel_fn_name(aq, "gate_up_glu");
        const std::string dc_fn = kernel_fn_name(aq, "down_combine");
        id<MTLComputePipelineState> ab_gu = make_pipeline(device, ab_lib, gu_fn, nullptr, err_c, p_ms_c);
        id<MTLComputePipelineState> ab_dc = make_pipeline(device, ab_lib, dc_fn, nullptr, err_c, p_ms_c);
        if (!ab_gu || !ab_dc) return 1;
        ShapeSpec sp_aff{(aq == QuantKind::Affine4 ? "affine4_control_tail" : "affine8_control_tail"),
                         2304u, 1344u, 4u, 8u, 4u, false, false, 0u, 0.0f, 1.702f, 1.0f, "control/affine-tail"};
        TuneWorkspace ws_aff;
        if (!ws_aff.init(device, aq, sp_aff, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;
        for (const auto& sc : gu_specs) {
          double cms = 0.0;
          id<MTLComputePipelineState> p = make_pipeline(device, at_lib, gu_fn, &sc, err_c, cms);
          if (!p) return 1;
          spec_checks.push_back({gu_fn, sp_aff.name, sc,
              verify_gate_up_parity(queue, ab_gu, p, aux_c, ws_aff, 1u, sc, true)});
        }
        for (const auto& sc : dc_specs) {
          double cms = 0.0;
          id<MTLComputePipelineState> p = make_pipeline(device, at_lib, dc_fn, &sc, err_c, cms);
          if (!p) return 1;
          spec_checks.push_back({dc_fn, sp_aff.name, sc,
              verify_down_combine_parity(queue, ab_gu, ab_dc, p, aux_c, ws_aff, 1u, sc, true)});
        }
      }
      bool all_specs_ok = true;
      for (const auto& sr : spec_checks) {
        if (!sr.pr.ok || !sr.pr.dispatch_ok || sr.pr.mismatches != 0u || sr.pr.max_ulp != 0u) {
          all_specs_ok = false;
        }
      }

      struct ControlCase {
        std::string name;
        std::string quant;
        std::string defect;
        bool is_nvfp4;
      };
      const std::vector<ControlCase> cases = {
          {"mxfp4_gate_up_glu_bad_scale", "mxfp4", "scale", false},
          {"mxfp4_gate_up_glu_bad_tail", "mxfp4", "tail", false},
          {"mxfp4_gate_up_glu_bad_rounding", "mxfp4", "rounding", false},
          {"nvfp4_up_relu2_narrow_dec_bad_scale", "nvfp4", "scale", true},
          {"nvfp4_up_relu2_narrow_dec_bad_tail", "nvfp4", "tail", true},
          {"nvfp4_up_relu2_narrow_dec_bad_rounding", "nvfp4", "rounding", true},
      };

      bool all_caught = true;
      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"verify-controls\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"controls_shader\": \"" << json_escape(controls_path) << "\",\n";
      js << "  \"compile_ms\": " << ctrl_compile_ms << ",\n";
      js << "  \"positive_controls\": [\n";
      for (size_t i = 0; i < positives.size(); ++i) {
        const auto& pr = positives[i];
        if (i > 0) js << ",\n";
        js << "    {\"name\": \"" << pr.name
           << "\", \"shape\": \"" << pr.shape
           << "\", \"cfg\": " << cfg_to_json(pr.cfg)
           << ", \"dispatch_ok\": " << (pr.pr.dispatch_ok ? "true" : "false")
           << ", \"parity_ok\": " << (pr.pr.ok ? "true" : "false")
           << ", \"mismatches\": " << pr.pr.mismatches
           << ", \"max_ulp\": " << pr.pr.max_ulp
           << "}";
      }
      js << "\n  ],\n";
      js << "  \"all_positives_ok\": " << (all_positives_ok ? "true" : "false") << ",\n";
      js << "  \"specialization_matrix\": [\n";
      for (size_t i = 0; i < spec_checks.size(); ++i) {
        const auto& sr = spec_checks[i];
        if (i > 0) js << ",\n";
        js << "    {\"name\": \"" << sr.name
           << "\", \"shape\": \"" << sr.shape
           << "\", \"cfg\": " << cfg_to_json(sr.cfg)
           << ", \"dispatch_ok\": " << (sr.pr.dispatch_ok ? "true" : "false")
           << ", \"parity_ok\": " << (sr.pr.ok ? "true" : "false")
           << ", \"mismatches\": " << sr.pr.mismatches
           << ", \"max_ulp\": " << sr.pr.max_ulp
           << "}";
      }
      js << "\n  ],\n";
      js << "  \"all_specializations_ok\": " << (all_specs_ok ? "true" : "false") << ",\n";
      js << "  \"controls\": [\n";
      for (size_t i = 0; i < cases.size(); ++i) {
        const auto& cc = cases[i];
        double cms = 0.0;
        id<MTLComputePipelineState> pso = make_pipeline(device, ctrl_lib, cc.name, &ctrl_cfg, err_c, cms);
        if (!pso) {
          std::cerr << "Control pipeline creation failed for " << cc.name << ": " << err_c << "\n";
          return 1;
        }
        ParityResult pr = cc.is_nvfp4
            ? verify_gate_up_parity(queue, nv_base_ptrs_gu, pso, aux_c, ws_nv, 1u, ctrl_cfg, true)
            : verify_gate_up_parity(queue, mx_base_gu, pso, aux_c, ws_mx, 1u, ctrl_cfg, true);
        // Non-vacuous signature checks: must dispatch cleanly, overwrite every sentinel,
        // and match the expected defect class (small ULP for rounding; large ULP < 65535 for scale/tail).
        const bool wrote_all = (pr.dispatch_ok && pr.sentinel_untouched == 0u);
        const bool sig_ok = (cc.defect == "rounding")
            ? (pr.max_ulp >= 1u && pr.max_ulp <= 64u && pr.mismatches > 0u && pr.mismatches < pr.total_elements)
            : (pr.max_ulp >= 16u && pr.max_ulp < 65535u && pr.mismatches > 0u);
        const bool caught = (!pr.ok && wrote_all && sig_ok);
        if (!caught) all_caught = false;
        if (i > 0) js << ",\n";
        js << "    {\"name\": \"" << cc.name
           << "\", \"quant\": \"" << cc.quant
           << "\", \"defect\": \"" << cc.defect
           << "\", \"dispatch_ok\": " << (pr.dispatch_ok ? "true" : "false")
           << ", \"sentinel_untouched\": " << pr.sentinel_untouched
           << ", \"signature_ok\": " << (sig_ok ? "true" : "false")
           << ", \"caught\": " << (caught ? "true" : "false")
           << ", \"mismatches\": " << pr.mismatches
           << ", \"total_elements\": " << pr.total_elements
           << ", \"max_ulp\": " << pr.max_ulp
           << ", \"exact_bf16_pct\": " << pr.exact_bf16_pct
           << "}";
      }
      js << "\n  ],\n";
      const bool overall_ok = (all_positives_ok && all_specs_ok && all_caught);
      js << "  \"all_controls_caught\": " << (all_caught ? "true" : "false") << ",\n";
      js << "  \"ok\": " << (overall_ok ? "true" : "false") << "\n";
      js << "}";
      write_output(out_path, js.str());
      return overall_ok ? 0 : 1;
    }

    std::string err;
    double base_compile_ms = 0.0;
    id<MTLLibrary> base_lib = compile_metal_library(device, baseline_path, err, base_compile_ms);
    if (!base_lib) {
      std::cerr << "Baseline Metal compile failed (" << baseline_path << "): " << err << "\n";
      return 1;
    }
    double p_ms = 0.0;
    id<MTLComputePipelineState> base_gu_pipe = (quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4)
        ? make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, p_ms, -1, 0, 0.0f)
        : make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, p_ms);
    id<MTLComputePipelineState> base_dc_pipe = make_pipeline(device, base_lib, kernel_fn_name(quant, "down_combine"), nullptr, err, p_ms);
    id<MTLComputePipelineState> mem_copy_pipe = make_pipeline(device, base_lib, mem_copy_fn_name(quant), nullptr, err, p_ms);
    if (!base_gu_pipe || !base_dc_pipe || !mem_copy_pipe) {
      std::cerr << "Baseline pipeline creation failed: " << err << "\n";
      return 1;
    }
    AuxPipes aux;

    const std::vector<uint32_t> batches = parse_batches(batches_str);

    // =========================================================================
    // MODE 1: verify-zero-overhead
    // =========================================================================
    if (mode == "verify-zero-overhead") {
      ShapeSpec sp = get_shape(quant, shape_name);
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, TuneWorkspace::MAX_FOOTPRINT_BYTES, align_offset)) return 1;

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed (" << tier1_path << "): " << err << "\n";
        return 1;
      }

      const Tier1Config def_gu = default_cfg_for_shape(quant, sp, "gate_up_glu");
      const Tier1Config def_dc = default_cfg_for_shape(quant, sp, "down_combine");
      const bool eff_ptrs = ((quant == QuantKind::Nvfp4 || quant == QuantKind::Mxfp4) && sp.use_ptrs);
      const int c4_gu = eff_ptrs ? (sp.no_gate ? 0 : 1) : -1;
      const int c5_gu = (eff_ptrs || quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) ? static_cast<int>(sp.act_mode) : -1;
      const float c6_gu = (quant == QuantKind::Mxfp4 || (!eff_ptrs && quant == QuantKind::Nvfp4)) ? sp.act_limit : -1.0f;
      double gu_pso_ms = 0.0, dc_pso_ms = 0.0;
      id<MTLComputePipelineState> eff_base_gu = base_gu_pipe;
      id<MTLComputePipelineState> eff_base_dc = base_dc_pipe;
      if (eff_ptrs) {
        double bms = 0.0;
        eff_base_gu = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu);
        eff_base_dc = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "down_combine"), nullptr, err, bms);
        if (!eff_base_gu || !eff_base_dc) {
          std::cerr << "Independent pointer-table baseline pipeline failed: " << err << "\n";
          return 1;
        }
      } else if ((quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) && c5_gu >= 0) {
        double bms = 0.0;
        eff_base_gu = make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu, c6_gu);
        if (!eff_base_gu) {
          std::cerr << "FP4 baseline pipeline failed: " << err << "\n";
          return 1;
        }
      }
      id<MTLComputePipelineState> t1_gu_pipe = make_pipeline(device, t1_lib, kernel_fn_name_for_shape(quant, sp, "gate_up_glu"), &def_gu, err, gu_pso_ms, c4_gu, c5_gu, c6_gu);
      id<MTLComputePipelineState> t1_dc_pipe = make_pipeline(device, t1_lib, kernel_fn_name_for_shape(quant, sp, "down_combine"), &def_dc, err, dc_pso_ms);
      if (!t1_gu_pipe || !t1_dc_pipe) {
        std::cerr << "Autotuned default pipeline failed: " << err << "\n";
        return 1;
      }

      const double warmup_cv_pct = run_gpu_warmup(queue, mem_copy_pipe, eff_base_gu, aux, ws, eff_ptrs);

      double mem_us = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_all, sp.num_experts, mem_us);

      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"verify-zero-overhead\",\n";
      js << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"shape\": \"" << sp.name << "\",\n";
      js << "  \"gpu_footprint_mib\": " << (static_cast<double>(ws.total_gpu_bytes) / (1024.0 * 1024.0)) << ",\n";
      js << "  \"warmup_cv_pct\": " << warmup_cv_pct << ",\n";
      js << "  \"align_offset\": " << ws.align_offset << ",\n";
      js << "  \"memcpy_floor_gbps\": " << dram_floor_gbps << ",\n";
      js << "  \"memcpy_floor_us\": " << mem_us << ",\n";
      js << "  \"baseline_compile_ms\": " << base_compile_ms << ",\n";
      js << "  \"tier1_compile_ms\": " << t1_compile_ms << ",\n";
      js << "  \"tier1_default_pso_ms\": {\"gate_up_glu\": " << gu_pso_ms << ", \"down_combine\": " << dc_pso_ms << ", \"total\": " << (gu_pso_ms + dc_pso_ms) << "},\n";
      js << "  \"results\": [\n";

      bool all_ok = true;
      bool first = true;
      for (uint32_t B : batches) {
        for (const std::string& op : {std::string("gate_up_glu"), std::string("down_combine")}) {
          const Tier1Config& def_cfg = (op == "gate_up_glu") ? def_gu : def_dc;
          id<MTLComputePipelineState> bpipe = (op == "gate_up_glu") ? eff_base_gu : eff_base_dc;
          id<MTLComputePipelineState> tpipe = (op == "gate_up_glu") ? t1_gu_pipe : t1_dc_pipe;
          ParityResult pr = (op == "gate_up_glu")
              ? verify_gate_up_parity(queue, eff_base_gu, t1_gu_pipe, aux, ws, B, def_cfg, true)
              : verify_down_combine_parity(queue, eff_base_gu, eff_base_dc, t1_dc_pipe, aux, ws, B, def_cfg, true);
          if (!pr.ok) all_ok = false;

          BenchMetrics mb = bench_op(queue, bpipe, aux, op, ws, B, def_cfg, sp.use_ptrs, dram_floor_gbps, 0.0, warmup, iters);
          BenchMetrics mt = bench_op(queue, tpipe, aux, op, ws, B, def_cfg, true, dram_floor_gbps, mb.median_us, warmup, iters);
          double overhead_pct = mb.median_us > 0.0 ? (100.0 * (mt.median_us - mb.median_us) / mb.median_us) : 0.0;

          if (!first) js << ",\n";
          first = false;
          js << "    {\"op\": \"" << op << "\", \"batch\": " << B
             << ", \"cfg\": " << cfg_to_json(def_cfg)
             << ", \"parity_ok\": " << (pr.ok ? "true" : "false")
             << ", \"exact_bf16_pct\": " << pr.exact_bf16_pct
             << ", \"mismatches\": " << pr.mismatches
             << ", \"max_ulp\": " << pr.max_ulp
             << ", \"baseline_us\": " << mb.median_us
             << ", \"tier1_us\": " << mt.median_us
             << ", \"baseline_gbps\": " << mb.achieved_gbps
             << ", \"tier1_gbps\": " << mt.achieved_gbps
             << ", \"overhead_pct\": " << overhead_pct
             << "}";
        }
      }
      js << "\n  ],\n";
      js << "  \"all_parity_ok\": " << (all_ok ? "true" : "false") << "\n";
      js << "}";
      write_output(out_path, js.str());
      return all_ok ? 0 : 1;
    }

    // =========================================================================
    // MODE 2: tune
    // =========================================================================
    if (mode == "tune") {
      ShapeSpec sp = get_shape(quant, shape_name);
      uint64_t fp_cap = TuneWorkspace::MAX_FOOTPRINT_BYTES;
      if (pool_experts_override > 0) {
        sp.num_experts = pool_experts_override;
        fp_cap = 4096ULL * 1024ULL * 1024ULL;
      }
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, fp_cap, align_offset)) return 1;

      const std::string expanded_t1_src = read_metal_source(tier1_path);
      const std::string shader_sha256 = sha256_hex(expanded_t1_src);

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed (" << tier1_path << "): " << err << "\n";
        return 1;
      }

      const Tier1Config def_gu = default_cfg_for_shape(quant, sp, "gate_up_glu");
      const Tier1Config def_dc = default_cfg_for_shape(quant, sp, "down_combine");
      const bool eff_ptrs = ((quant == QuantKind::Nvfp4 || quant == QuantKind::Mxfp4) && sp.use_ptrs);
      const int c4_gu = eff_ptrs ? (sp.no_gate ? 0 : 1) : -1;
      const int c5_gu = (eff_ptrs || quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) ? static_cast<int>(sp.act_mode) : -1;
      const float c6_gu = (quant == QuantKind::Mxfp4 || (!eff_ptrs && quant == QuantKind::Nvfp4)) ? sp.act_limit : -1.0f;

      // Always verify against independent reference kernels compiled from base_lib (never t1_lib!).
      id<MTLComputePipelineState> eff_base_gu = base_gu_pipe;
      id<MTLComputePipelineState> eff_base_dc = base_dc_pipe;
      if (eff_ptrs) {
        double bms = 0.0;
        eff_base_gu = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu);
        eff_base_dc = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "down_combine"), nullptr, err, bms);
        if (!eff_base_gu || !eff_base_dc) {
          std::cerr << "Independent pointer-table baseline pipeline failed: " << err << "\n";
          return 1;
        }
      } else if ((quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) && c5_gu >= 0) {
        double bms = 0.0;
        eff_base_gu = make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu, c6_gu);
        if (!eff_base_gu) {
          std::cerr << "FP4 baseline pipeline failed: " << err << "\n";
          return 1;
        }
      }

      const double warmup_cv_pct = run_gpu_warmup(queue, mem_copy_pipe, eff_base_gu, aux, ws, eff_ptrs);

      double mem_full_us = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_all, sp.num_experts, mem_full_us);

      std::map<std::pair<std::string, uint32_t>, BenchMetrics> base_metrics;
      std::map<uint32_t, double> batch_memcpy_gbps;
      for (uint32_t B : batches) {
        double bus = 0.0;
        batch_memcpy_gbps[B] = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_ids_by_batch.at(B), ws.uniq_by_batch.at(B), bus);
        const FusedArgs args = make_fused_args(quant, sp, 0u, sp.num_experts, B);
        dispatch_gate_up_once(queue, eff_base_gu, aux, ws, B, 0u, nil, ws.act_ref, args, def_gu, sp.use_ptrs);
        base_metrics[{"gate_up_glu", B}] = bench_op(queue, eff_base_gu, aux, "gate_up_glu", ws, B, def_gu, sp.use_ptrs, dram_floor_gbps, 0.0, warmup, iters);
        base_metrics[{"down_combine", B}] = bench_op(queue, eff_base_dc, aux, "down_combine", ws, B, def_dc, sp.use_ptrs, dram_floor_gbps, 0.0, warmup, iters);
      }

      struct CandTiming {
        Tier1Config cfg;
        double median_us = 0.0;
        bool in_stage2 = false;
        bool in_guided_16 = false;
      };
      struct Winner {
        Tier1Config cfg;
        BenchMetrics metrics;
        ParityResult parity;
        double pso_ms = 0.0;
        uint32_t configs_tested = 0;
        uint32_t configs_parity_rejected = 0;
        uint32_t paired_wins = 0;
        uint32_t paired_rounds = 0;
        std::string tie_break_reason = "clear_winner";
        double guided_16_regret_us = 0.0;
        std::vector<CandTiming> candidates;
      };
      std::map<std::pair<std::string, uint32_t>, Winner> winners;

      constexpr size_t STAGE2_TOP_K = 24;
      constexpr uint64_t SLC_FLUSH_THRESHOLD_BYTES = 384ULL * 1024ULL * 1024ULL;

      for (const std::string& op : {std::string("gate_up_glu"), std::string("down_combine")}) {
        const std::string fn = kernel_fn_name_for_shape(quant, sp, op);
        const Tier1Config def_cfg = (op == "gate_up_glu") ? def_gu : def_dc;
        const int ec4 = (op == "gate_up_glu") ? c4_gu : -1;
        const int ec5 = (op == "gate_up_glu") ? c5_gu : -1;
        const float ec6 = (op == "gate_up_glu") ? c6_gu : -1.0f;
        std::vector<Tier1Config> grid = generate_sweep_grid(quant, op, guided);

        struct CompiledCand {
          Tier1Config cfg;
          id<MTLComputePipelineState> pipe;
          double pso_ms;
        };
        std::vector<CompiledCand> compiled;
        for (const auto& cfg : grid) {
          double cms = 0.0;
          std::string perr;
          id<MTLComputePipelineState> pso = make_pipeline(device, t1_lib, fn, &cfg, perr, cms, ec4, ec5, ec6);
          if (pso) compiled.push_back({cfg, pso, cms});
        }

        for (uint32_t B : batches) {
          const BenchMetrics& bbase = base_metrics.at({op, B});
          const FusedArgs args = make_fused_args(quant, sp, 0u, sp.num_experts, B);
          const uint32_t n_rots = static_cast<uint32_t>(ws.ids_by_batch.at(B).size());
          const uint32_t n_uniq = ws.uniq_by_batch.at(B);
          const uint64_t active_bytes = active_bytes_for_op(ws, op, B);

          if (!deterministic) {
            Winner best;
            bool have_best = false;
            uint32_t tested = 0;
            uint32_t rejected = 0;
            for (const auto& cc : compiled) {
              ++tested;
              ParityResult pr = (op == "gate_up_glu")
                  ? verify_gate_up_parity(queue, eff_base_gu, cc.pipe, aux, ws, B, cc.cfg, true)
                  : verify_down_combine_parity(queue, eff_base_gu, eff_base_dc, cc.pipe, aux, ws, B, cc.cfg, true);
              if (!pr.ok) {
                ++rejected;
                continue;
              }
              BenchMetrics bm = bench_op(queue, cc.pipe, aux, op, ws, B, cc.cfg, true, dram_floor_gbps, bbase.median_us, warmup, iters);
              if (!have_best || bm.median_us < best.metrics.median_us) {
                have_best = true;
                best.cfg = cc.cfg;
                best.metrics = bm;
                best.parity = pr;
                best.pso_ms = cc.pso_ms;
              }
            }
            best.configs_tested = tested;
            best.configs_parity_rejected = rejected;
            best.paired_wins = 0;
            best.paired_rounds = static_cast<uint32_t>(iters);
            best.tie_break_reason = "legacy_min_median";
            winners[{op, B}] = best;
            continue;
          }

          // Stage 1: Fast screen across all 0-ULP parity-passing candidates.
          struct ScreenedCand {
            size_t compiled_idx;
            ParityResult parity;
            double screen_us;
          };
          std::vector<ScreenedCand> screened;
          uint32_t tested = 0;
          uint32_t rejected = 0;
          const int screen_warmup = std::min(warmup, 2);
          const int screen_iters = std::min(iters, 5);

          for (size_t ci = 0; ci < compiled.size(); ++ci) {
            const auto& cc = compiled[ci];
            ++tested;
            ParityResult pr = (op == "gate_up_glu")
                ? verify_gate_up_parity(queue, eff_base_gu, cc.pipe, aux, ws, B, cc.cfg, true)
                : verify_down_combine_parity(queue, eff_base_gu, eff_base_dc, cc.pipe, aux, ws, B, cc.cfg, true);
            if (!pr.ok) {
              ++rejected;
              continue;
            }
            BenchMetrics bm = bench_op(queue, cc.pipe, aux, op, ws, B, cc.cfg, true, dram_floor_gbps, bbase.median_us, screen_warmup, screen_iters);
            if (bm.median_us > 0.0) {
              screened.push_back({ci, pr, bm.median_us});
            }
          }

          std::sort(screened.begin(), screened.end(), [&](const ScreenedCand& a, const ScreenedCand& b) {
            if (std::abs(a.screen_us - b.screen_us) > 1e-12) return a.screen_us < b.screen_us;
            return canonical_cfg_tuple(compiled[a.compiled_idx].cfg) < canonical_cfg_tuple(compiled[b.compiled_idx].cfg);
          });

          // Build Stage 2 finalists: [baseline_default (if parity-ok), top K=6 distinct candidates].
          std::vector<ScreenedCand> finalists;
          for (const auto& sc : screened) {
            if (compiled[sc.compiled_idx].cfg == def_cfg) {
              finalists.push_back(sc);
              break;
            }
          }
          size_t added_non_def = 0;
          bool has_guided_in_finalists = false;
          auto is_guided_16 = [](const Tier1Config& c) -> bool {
            return c.k_unroll == 1u && c.stage_x == 0u;
          };
          for (const auto& f : finalists) {
            if (is_guided_16(compiled[f.compiled_idx].cfg)) has_guided_in_finalists = true;
          }
          for (const auto& sc : screened) {
            if (compiled[sc.compiled_idx].cfg == def_cfg) continue;
            if (added_non_def >= STAGE2_TOP_K) break;
            finalists.push_back(sc);
            if (is_guided_16(compiled[sc.compiled_idx].cfg)) has_guided_in_finalists = true;
            ++added_non_def;
          }
          if (!has_guided_in_finalists) {
            for (const auto& sc : screened) {
              if (is_guided_16(compiled[sc.compiled_idx].cfg)) {
                finalists.push_back(sc);
                break;
              }
            }
          }

          if (finalists.empty()) {
            Winner empty_w;
            empty_w.configs_tested = tested;
            empty_w.configs_parity_rejected = rejected;
            winners[{op, B}] = empty_w;
            continue;
          }

          // Stage 2: Interleaved ABBA round-robin (R=15 paired rounds, alternating order)
          // with explicit SLC cache-flush between rounds when working set < 192 MiB.
          if (op == "down_combine") {
            dispatch_gate_up_once(queue, eff_base_gu, aux, ws, B, 0u, nil, ws.act_ref, args, def_gu, sp.use_ptrs);
          }

          const size_t M = finalists.size();
          std::vector<TournamentCandidate> t_cands(M);
          for (size_t fi = 0; fi < M; ++fi) {
            t_cands[fi].cfg = compiled[finalists[fi].compiled_idx].cfg;
            t_cands[fi].round_us.reserve(static_cast<size_t>(interleaved_rounds));
          }

          // Single untimed warm dispatch per finalist so PSOs are resident.
          for (size_t fi = 0; fi < M; ++fi) {
            const auto& cc = compiled[finalists[fi].compiled_idx];
            if (op == "gate_up_glu") {
              (void)dispatch_gate_up_once(queue, cc.pipe, aux, ws, B, 0u, nil, ws.act_cand, args, cc.cfg, true);
            } else {
              (void)dispatch_down_combine_once(queue, cc.pipe, aux, ws, B, 0u, ws.act_ref, nil, ws.y_cand, args, cc.cfg, true);
            }
          }

          const bool need_slc_flush = (active_bytes < SLC_FLUSH_THRESHOLD_BYTES);
          // Size burst count so each Metal command buffer sustains >= 600 us on GPU
          // without ever repeating a rotation within one burst (n_inner <= n_rots).
          const double est_us = std::max(bbase.median_us, 10.0);
          const uint32_t n_inner = std::min<uint32_t>(
              n_rots, std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(600.0 / est_us))));
          for (int r = 0; r < interleaved_rounds; ++r) {
            const uint32_t ridx = static_cast<uint32_t>(r) % n_rots;
            const size_t shift = static_cast<size_t>(r / 2) % M;
            const bool rev = ((r % 2) == 1);
            for (size_t j = 0; j < M; ++j) {
              const size_t fi = rev ? ((shift + (M - 1u - j)) % M) : ((shift + j) % M);
              const auto& cc = compiled[finalists[fi].compiled_idx];
              if (need_slc_flush) {
                (void)probe_memcpy_gbps_once(queue, mem_copy_pipe, ws, op == "down_combine");
              }
              double dt = (op == "gate_up_glu")
                  ? dispatch_gate_up_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_cand, args, cc.cfg, true)
                  : dispatch_down_combine_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_ref, ws.y_cand, args, cc.cfg, true);
              t_cands[fi].round_us.push_back(dt > 0.0 ? dt : 0.0);
            }
          }

          TournamentDecision dec = select_tournament_winner(t_cands, &def_cfg, epsilon_us, hysteresis_pct);
          const ScreenedCand& win_sc = finalists[dec.winner_idx];
          const CompiledCand& win_cc = compiled[win_sc.compiled_idx];

          // Match baseline_us to the paired Stage-2 baseline finalist when present so
          // baseline_us and tuned_us reflect identical cold-SLC tournament conditions.
          double eff_base_us = bbase.median_us;
          for (size_t fi = 0; fi < M; ++fi) {
            if (t_cands[fi].cfg == def_cfg) {
              SampleStats bst = compute_sample_stats(t_cands[fi].round_us);
              if (bst.median_us > 0.0) {
                BenchMetrics paired_base = make_bench_metrics_from_stats(bst, active_bytes, n_uniq, dram_floor_gbps, 0.0);
                base_metrics[{op, B}] = paired_base;
                eff_base_us = paired_base.median_us;
              }
              break;
            }
          }

          Winner best;
          best.cfg = win_cc.cfg;
          best.metrics = make_bench_metrics_from_stats(
              dec.winner_stats, active_bytes, n_uniq, dram_floor_gbps, eff_base_us);
          best.parity = win_sc.parity;
          best.pso_ms = win_cc.pso_ms;
          best.configs_tested = tested;
          best.configs_parity_rejected = rejected;
          best.paired_wins = dec.paired_wins;
          best.paired_rounds = dec.paired_rounds;
          best.tie_break_reason = dec.tie_break_reason;

          // Persist per-candidate timings (Stage-2 paired median for finalists, Stage-1 screen for rest)
          // and compute exact 16-pt guided regret (us lost vs exhaustive winner).
          std::map<std::string, double> stage2_med;
          double best_guided_us = -1.0;
          for (size_t fi = 0; fi < M; ++fi) {
            SampleStats fst = compute_sample_stats(t_cands[fi].round_us);
            stage2_med[t_cands[fi].cfg.key()] = fst.median_us;
            if (t_cands[fi].cfg.k_unroll == 1u && t_cands[fi].cfg.stage_x == 0u && fst.median_us > 0.0) {
              if (best_guided_us < 0.0 || fst.median_us < best_guided_us) {
                best_guided_us = fst.median_us;
              }
            }
          }
          if (best_guided_us > 0.0 && best.metrics.median_us > 0.0) {
            best.guided_16_regret_us = std::max(0.0, best_guided_us - best.metrics.median_us);
          }
          for (const auto& sc : screened) {
            const Tier1Config& c = compiled[sc.compiled_idx].cfg;
            auto it = stage2_med.find(c.key());
            const bool in_s2 = (it != stage2_med.end());
            const double med = in_s2 ? it->second : sc.screen_us;
            best.candidates.push_back({c, med, in_s2, c.k_unroll == 1u && c.stage_x == 0u});
          }
          std::sort(best.candidates.begin(), best.candidates.end(), [](const CandTiming& a, const CandTiming& b) {
            if (a.in_stage2 != b.in_stage2) return a.in_stage2 > b.in_stage2;
            return a.median_us < b.median_us;
          });
          winners[{op, B}] = best;
        }
      }

      const double gpu_footprint_mib = static_cast<double>(ws.total_gpu_bytes) / (1024.0 * 1024.0);
      const uint32_t used_align_offset = ws.align_offset;
      ws.release();

      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"tune\",\n";
      js << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"shape\": \"" << sp.name << "\",\n";
      const std::string sp_variant = (quant == QuantKind::Nvfp4 && sp.no_gate && sp.hidden <= 2048u)
          ? "narrow"
          : (sp.use_ptrs ? "ptrs_dec" : "fused");
      js << "  \"shape_spec\": {\"hidden\": " << sp.hidden << ", \"inter\": " << sp.inter
         << ", \"topk\": " << sp.topk << ", \"num_experts\": " << sp.num_experts
         << ", \"no_gate\": " << (sp.no_gate ? "true" : "false")
         << ", \"use_ptrs\": " << (sp.use_ptrs ? "true" : "false")
         << ", \"kernel_variant\": \"" << sp_variant << "\"},\n";
      js << "  \"gpu_footprint_mib\": " << gpu_footprint_mib << ",\n";
      js << "  \"memcpy_floor_gbps\": " << dram_floor_gbps << ",\n";
      js << "  \"memcpy_floor_us\": " << mem_full_us << ",\n";
      js << "  \"tier1_compile_ms\": " << t1_compile_ms << ",\n";
      js << "  \"provenance\": {\n";
      js << "    \"shader_sha256\": \"" << shader_sha256 << "\",\n";
      js << "    \"warmup_cv_pct\": " << warmup_cv_pct << ",\n";
      js << "    \"interleaved_rounds\": " << (deterministic ? interleaved_rounds : iters) << ",\n";
      js << "    \"hysteresis_pct\": " << hysteresis_pct << ",\n";
      js << "    \"epsilon_us\": " << epsilon_us << ",\n";
      js << "    \"align_offset\": " << used_align_offset << ",\n";
      js << "    \"deterministic\": " << (deterministic ? "true" : "false") << "\n";
      js << "  },\n";
      js << "  \"results\": [\n";

      bool first = true;
      for (uint32_t B : batches) {
        for (const std::string& op : {std::string("gate_up_glu"), std::string("down_combine")}) {
          const BenchMetrics& mb = base_metrics.at({op, B});
          const Winner& w = winners.at({op, B});
          if (!first) js << ",\n";
          first = false;
          js << "    {\n";
          js << "      \"op\": \"" << op << "\", \"batch\": " << B << ", \"n_uniq\": " << mb.n_uniq << ",\n";
          js << "      \"batch_memcpy_gbps\": " << batch_memcpy_gbps.at(B) << ",\n";
          js << "      \"baseline_us\": " << mb.median_us << ", \"baseline_gbps\": " << mb.achieved_gbps
             << ", \"baseline_pct_memcpy\": " << mb.pct_of_memcpy << ",\n";
          js << "      \"tuned_cfg\": " << cfg_to_json(w.cfg) << ",\n";
          js << "      \"tuned_us\": " << w.metrics.median_us << ", \"tuned_gbps\": " << w.metrics.achieved_gbps
             << ", \"tuned_pct_memcpy\": " << w.metrics.pct_of_memcpy << ",\n";
          js << "      \"speedup_vs_baseline\": " << w.metrics.speedup_vs_baseline << ",\n";
          js << "      \"parity_ok\": " << (w.parity.ok ? "true" : "false")
             << ", \"exact_bf16_pct\": " << w.parity.exact_bf16_pct
             << ", \"max_ulp\": " << w.parity.max_ulp
             << ", \"mismatches\": " << w.parity.mismatches << ",\n";
          js << "      \"pso_create_ms\": " << w.pso_ms
             << ", \"configs_tested\": " << w.configs_tested
             << ", \"configs_parity_rejected\": " << w.configs_parity_rejected << ",\n";
          js << "      \"stats\": {\"iqr_us\": " << w.metrics.iqr_us
             << ", \"cv_pct\": " << w.metrics.cv_pct
             << ", \"paired_wins\": " << w.paired_wins
             << ", \"paired_rounds\": " << w.paired_rounds
             << ", \"guided_16_regret_us\": " << w.guided_16_regret_us
             << ", \"tie_break_reason\": \"" << json_escape(w.tie_break_reason) << "\"},\n";
          js << "      \"candidates\": [";
          for (size_t ci = 0; ci < w.candidates.size(); ++ci) {
            const auto& ct = w.candidates[ci];
            if (ci > 0) js << ", ";
            js << "{\"sg_per_tg\": " << ct.cfg.sg_per_tg
               << ", \"rps\": " << ct.cfg.rps
               << ", \"k_unroll\": " << ct.cfg.k_unroll
               << ", \"stage_x\": " << ct.cfg.stage_x
               << ", \"median_us\": " << ct.median_us
               << ", \"stage2\": " << (ct.in_stage2 ? "true" : "false")
               << ", \"guided_16\": " << (ct.in_guided_16 ? "true" : "false") << "}";
          }
          js << "]\n";
          js << "    }";
        }
      }
      js << "\n  ]\n";
      js << "}";
      write_output(out_path, js.str());
      return 0;
    }

    // =========================================================================
    // MODE 3: eval-candidate (Multi-Quant Structural Search Referee Backend)
    // =========================================================================
    if (mode == "eval-candidate") {
      if (candidate_path.empty()) {
        std::cerr << "--candidate <path.metal> is required for eval-candidate mode.\n";
        return 2;
      }
      ShapeSpec sp = get_shape(quant, shape_name);
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, TuneWorkspace::MAX_FOOTPRINT_BYTES, align_offset)) return 1;
      const double warmup_cv_pct = run_gpu_warmup(queue, mem_copy_pipe, base_gu_pipe, aux, ws, false);
      double mem_full_us = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_all, sp.num_experts, mem_full_us);
      const std::string cand_shader_sha256 = sha256_hex(read_metal_source(candidate_path));

      double cand_compile_ms = 0.0;
      std::string comp_err;
      id<MTLLibrary> cand_lib = compile_metal_library(device, candidate_path, comp_err, cand_compile_ms);
      if (!cand_lib) {
        std::ostringstream js;
        js << std::fixed << std::setprecision(4);
        js << "{\n"
           << "  \"mode\": \"eval-candidate\",\n"
           << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n"
           << "  \"candidate\": \"" << json_escape(candidate_path) << "\",\n"
           << "  \"shape\": \"" << sp.name << "\",\n"
           << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n"
           << "  \"compile_ok\": false,\n"
           << "  \"compile_error\": \"" << json_escape(comp_err) << "\",\n"
           << "  \"parity_ok\": false,\n"
           << "  \"exact_bf16_pct\": 0.0,\n"
           << "  \"max_ulp\": 65535,\n"
           << "  \"memcpy_gbps\": " << dram_floor_gbps << ",\n"
           << "  \"results\": []\n"
           << "}";
        write_output(out_path, js.str());
        return 0;
      }

      const Tier1Config def_gu = default_cfg_for(quant, "gate_up_glu");
      const Tier1Config def_dc = default_cfg_for(quant, "down_combine");

      std::map<std::pair<std::string, uint32_t>, BenchMetrics> base_metrics;
      for (uint32_t B : batches) {
        const FusedArgs args = make_fused_args(quant, sp, 0u, sp.num_experts, B);
        dispatch_gate_up_once(queue, base_gu_pipe, aux, ws, B, 0u, nil, ws.act_ref, args, def_gu, false);
        base_metrics[{"gate_up_glu", B}] = bench_op(queue, base_gu_pipe, aux, "gate_up_glu", ws, B, def_gu, false, dram_floor_gbps, 0.0, warmup, iters);
        base_metrics[{"down_combine", B}] = bench_op(queue, base_dc_pipe, aux, "down_combine", ws, B, def_dc, false, dram_floor_gbps, 0.0, warmup, iters);
      }

      bool stage_a_parity_ok = true;
      double worst_exact_pct = 100.0;
      uint32_t worst_max_ulp = 0;
      uint64_t total_mismatches = 0;

      struct OpBatchOut {
        std::string op;
        uint32_t batch;
        bool parity_ok = false;
        double exact_bf16_pct = 0.0;
        uint32_t max_ulp = 0;
        uint64_t mismatches = 0;
        Tier1Config best_cfg{2, 2, 1, 0};
        BenchMetrics base_m;
        BenchMetrics cand_m;
      };
      std::vector<OpBatchOut> outs;

      for (const std::string& op : {std::string("gate_up_glu"), std::string("down_combine")}) {
        const std::string fn = kernel_fn_name(quant, op);
        const Tier1Config& def_cfg = (op == "gate_up_glu") ? def_gu : def_dc;
        std::string perr;
        double pms = 0.0;
        id<MTLComputePipelineState> def_pipe = make_pipeline(device, cand_lib, fn, &def_cfg, perr, pms);
        if (!def_pipe) {
          stage_a_parity_ok = false;
          worst_exact_pct = 0.0;
          worst_max_ulp = 65535;
          continue;
        }

        bool op_def_parity_ok = true;
        for (uint32_t B : batches) {
          ParityResult pr = (op == "gate_up_glu")
              ? verify_gate_up_parity(queue, base_gu_pipe, def_pipe, aux, ws, B, def_cfg, true)
              : verify_down_combine_parity(queue, base_gu_pipe, base_dc_pipe, def_pipe, aux, ws, B, def_cfg, true);
          if (!pr.ok) {
            op_def_parity_ok = false;
            stage_a_parity_ok = false;
          }
          worst_exact_pct = std::min(worst_exact_pct, pr.exact_bf16_pct);
          worst_max_ulp = std::max(worst_max_ulp, pr.max_ulp);
          total_mismatches += pr.mismatches;
          if (!pr.ok) {
            BenchMetrics mb = base_metrics.at({op, B});
            BenchMetrics mc = bench_op(queue, def_pipe, aux, op, ws, B, def_cfg, true, dram_floor_gbps, mb.median_us, warmup, iters);
            OpBatchOut row;
            row.op = op;
            row.batch = B;
            row.parity_ok = false;
            row.exact_bf16_pct = pr.exact_bf16_pct;
            row.max_ulp = pr.max_ulp;
            row.mismatches = pr.mismatches;
            row.best_cfg = def_cfg;
            row.base_m = mb;
            row.cand_m = mc;
            outs.push_back(row);
          }
        }
        if (!op_def_parity_ok) continue;

        std::vector<Tier1Config> grid = generate_sweep_grid(quant, op, guided);
        struct CC {
          Tier1Config cfg;
          id<MTLComputePipelineState> pipe;
        };
        std::vector<CC> compiled;
        for (const auto& cfg : grid) {
          double cms = 0.0;
          std::string cerr;
          id<MTLComputePipelineState> pso = make_pipeline(device, cand_lib, fn, &cfg, cerr, cms);
          if (pso) compiled.push_back({cfg, pso});
        }

        for (uint32_t B : batches) {
          const BenchMetrics& mb = base_metrics.at({op, B});
          const FusedArgs args = make_fused_args(quant, sp, 0u, sp.num_experts, B);
          const uint32_t n_rots = static_cast<uint32_t>(ws.ids_by_batch.at(B).size());
          const uint32_t n_uniq = ws.uniq_by_batch.at(B);
          const uint64_t active_bytes = active_bytes_for_op(ws, op, B);
          OpBatchOut best_row;
          best_row.op = op;
          best_row.batch = B;
          best_row.base_m = mb;
          bool have_best = false;

          if (deterministic) {
            struct ScreenedCand {
              size_t idx;
              ParityResult parity;
              double screen_us;
            };
            std::vector<ScreenedCand> screened;
            const int screen_warmup = std::min(warmup, 2);
            const int screen_iters = std::min(iters, 5);
            for (size_t ci = 0; ci < compiled.size(); ++ci) {
              const auto& cc = compiled[ci];
              ParityResult pr = (op == "gate_up_glu")
                  ? verify_gate_up_parity(queue, base_gu_pipe, cc.pipe, aux, ws, B, cc.cfg, true)
                  : verify_down_combine_parity(queue, base_gu_pipe, base_dc_pipe, cc.pipe, aux, ws, B, cc.cfg, true);
              if (!pr.ok) continue;
              BenchMetrics mc = bench_op(queue, cc.pipe, aux, op, ws, B, cc.cfg, true, dram_floor_gbps, mb.median_us, screen_warmup, screen_iters);
              if (mc.median_us > 0.0) screened.push_back({ci, pr, mc.median_us});
            }
            std::sort(screened.begin(), screened.end(), [&](const ScreenedCand& a, const ScreenedCand& b) {
              if (std::abs(a.screen_us - b.screen_us) > 1e-12) return a.screen_us < b.screen_us;
              return canonical_cfg_tuple(compiled[a.idx].cfg) < canonical_cfg_tuple(compiled[b.idx].cfg);
            });
            std::vector<ScreenedCand> finalists;
            for (const auto& sc : screened) {
              if (compiled[sc.idx].cfg == def_cfg) {
                finalists.push_back(sc);
                break;
              }
            }
            size_t added = 0;
            for (const auto& sc : screened) {
              if (compiled[sc.idx].cfg == def_cfg) continue;
              if (added >= 12u) break;
              finalists.push_back(sc);
              ++added;
            }
            if (!finalists.empty()) {
              if (op == "down_combine") {
                dispatch_gate_up_once(queue, base_gu_pipe, aux, ws, B, 0u, nil, ws.act_ref, args, def_gu, false);
              }
              const size_t M = finalists.size();
              std::vector<TournamentCandidate> t_cands(M);
              for (size_t fi = 0; fi < M; ++fi) {
                t_cands[fi].cfg = compiled[finalists[fi].idx].cfg;
                t_cands[fi].round_us.reserve(static_cast<size_t>(interleaved_rounds));
              }
              const bool need_slc_flush = (active_bytes < 384ULL * 1024ULL * 1024ULL);
              const double est_us = std::max(mb.median_us, 10.0);
              const uint32_t n_inner = std::min<uint32_t>(
                  n_rots, std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(600.0 / est_us))));
              for (int r = 0; r < interleaved_rounds; ++r) {
                const uint32_t ridx = static_cast<uint32_t>(r) % n_rots;
                const size_t shift = static_cast<size_t>(r / 2) % M;
                const bool rev = ((r % 2) == 1);
                for (size_t j = 0; j < M; ++j) {
                  const size_t fi = rev ? ((shift + (M - 1u - j)) % M) : ((shift + j) % M);
                  const auto& cc = compiled[finalists[fi].idx];
                  if (need_slc_flush) (void)probe_memcpy_gbps_once(queue, mem_copy_pipe, ws, op == "down_combine");
                  double dt = (op == "gate_up_glu")
                      ? dispatch_gate_up_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_cand, args, cc.cfg, true)
                      : dispatch_down_combine_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_ref, ws.y_cand, args, cc.cfg, true);
                  t_cands[fi].round_us.push_back(dt > 0.0 ? dt : 0.0);
                }
              }
              TournamentDecision dec = select_tournament_winner(t_cands, &def_cfg, epsilon_us, hysteresis_pct);
              const ScreenedCand& wsc = finalists[dec.winner_idx];
              have_best = true;
              best_row.parity_ok = true;
              best_row.exact_bf16_pct = wsc.parity.exact_bf16_pct;
              best_row.max_ulp = wsc.parity.max_ulp;
              best_row.mismatches = wsc.parity.mismatches;
              best_row.best_cfg = compiled[wsc.idx].cfg;
              best_row.cand_m = make_bench_metrics_from_stats(
                  dec.winner_stats, active_bytes, n_uniq, dram_floor_gbps, mb.median_us);
            }
          } else {
            for (const auto& cc : compiled) {
              ParityResult pr = (op == "gate_up_glu")
                  ? verify_gate_up_parity(queue, base_gu_pipe, cc.pipe, aux, ws, B, cc.cfg, true)
                  : verify_down_combine_parity(queue, base_gu_pipe, base_dc_pipe, cc.pipe, aux, ws, B, cc.cfg, true);
              if (!pr.ok) continue;
              BenchMetrics mc = bench_op(queue, cc.pipe, aux, op, ws, B, cc.cfg, true, dram_floor_gbps, mb.median_us, warmup, iters);
              if (!have_best || mc.median_us < best_row.cand_m.median_us) {
                have_best = true;
                best_row.parity_ok = true;
                best_row.exact_bf16_pct = pr.exact_bf16_pct;
                best_row.max_ulp = pr.max_ulp;
                best_row.mismatches = pr.mismatches;
                best_row.best_cfg = cc.cfg;
                best_row.cand_m = mc;
              }
            }
          }
          if (!have_best) {
            stage_a_parity_ok = false;
            best_row.parity_ok = false;
            best_row.max_ulp = 65535;
          }
          outs.push_back(best_row);
        }
      }

      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"eval-candidate\",\n";
      js << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
      js << "  \"candidate\": \"" << json_escape(candidate_path) << "\",\n";
      js << "  \"shape\": \"" << sp.name << "\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"gpu_footprint_mib\": " << (static_cast<double>(ws.total_gpu_bytes) / (1024.0 * 1024.0)) << ",\n";
      js << "  \"compile_ok\": true,\n";
      js << "  \"compile_ms\": " << cand_compile_ms << ",\n";
      js << "  \"parity_ok\": " << (stage_a_parity_ok ? "true" : "false") << ",\n";
      js << "  \"exact_bf16_pct\": " << worst_exact_pct << ",\n";
      js << "  \"max_ulp\": " << worst_max_ulp << ",\n";
      js << "  \"total_mismatches\": " << total_mismatches << ",\n";
      js << "  \"memcpy_gbps\": " << dram_floor_gbps << ",\n";
      js << "  \"provenance\": {\"shader_sha256\": \"" << cand_shader_sha256
         << "\", \"warmup_cv_pct\": " << warmup_cv_pct
         << ", \"interleaved_rounds\": " << (deterministic ? interleaved_rounds : iters)
         << ", \"hysteresis_pct\": " << hysteresis_pct << "},\n";
      js << "  \"results\": [\n";
      for (size_t i = 0; i < outs.size(); ++i) {
        const auto& r = outs[i];
        if (i > 0) js << ",\n";
        js << "    {\"op\": \"" << r.op << "\", \"batch\": " << r.batch
           << ", \"parity_ok\": " << (r.parity_ok ? "true" : "false")
           << ", \"exact_bf16_pct\": " << r.exact_bf16_pct
           << ", \"max_ulp\": " << r.max_ulp
           << ", \"mismatches\": " << r.mismatches
           << ", \"best_cfg\": " << cfg_to_json(r.best_cfg)
           << ", \"baseline_us\": " << r.base_m.median_us
           << ", \"candidate_us\": " << r.cand_m.median_us
           << ", \"baseline_gbps\": " << r.base_m.achieved_gbps
           << ", \"candidate_gbps\": " << r.cand_m.achieved_gbps
           << ", \"pct_of_memcpy\": " << r.cand_m.pct_of_memcpy
           << ", \"speedup_vs_baseline\": " << r.cand_m.speedup_vs_baseline
           << "}";
      }
      js << "\n  ]\n";
      js << "}";
      write_output(out_path, js.str());
      return 0;
    }

    // =========================================================================
    // MODE 4: replay-tuning
    // =========================================================================
    if (mode == "replay-tuning") {
      if (tuning_path.empty()) {
        std::cerr << "--tuning <json> is required for replay-tuning mode.\n";
        return 2;
      }
      std::string tuning_text = read_text_file(tuning_path);
      if (tuning_text.empty()) {
        std::cerr << "Failed to read tuning file: " << tuning_path << "\n";
        return 1;
      }
      auto entries = parse_tuning_entries(tuning_text);
      if (entries.empty()) {
        std::cerr << "No tuning entries parsed from: " << tuning_path << "\n";
        return 1;
      }

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed: " << err << "\n";
        return 1;
      }

      std::map<std::string, id<MTLComputePipelineState>> pso_cache;
      double total_pso_ms = 0.0;
      uint32_t unique_psos = 0;
      auto t_spec0 = std::chrono::steady_clock::now();
      for (const auto& tup : entries) {
        const std::string& sh = std::get<0>(tup);
        const std::string& op = std::get<1>(tup);
        const Tier1Config& cfg = std::get<3>(tup);
        const ShapeSpec sp_e = get_shape(quant, sh);
        const std::string fn = kernel_fn_name_for_shape(quant, sp_e, op);
        const int ec4 = (quant == QuantKind::Nvfp4 && sp_e.use_ptrs && op == "gate_up_glu") ? (sp_e.no_gate ? 0 : 1) : -1;
        const int ec5 = (((quant == QuantKind::Nvfp4 && sp_e.use_ptrs) || quant == QuantKind::Mxfp4) && op == "gate_up_glu") ? static_cast<int>(sp_e.act_mode) : -1;
        const float ec6 = (quant == QuantKind::Mxfp4 && op == "gate_up_glu") ? sp_e.act_limit : -1.0f;
        std::string key = sh + ":" + fn + ":" + cfg.key();
        if (pso_cache.count(key)) continue;
        double cms = 0.0;
        std::string perr;
        id<MTLComputePipelineState> pso = make_pipeline(device, t1_lib, fn, &cfg, perr, cms, ec4, ec5, ec6);
        if (!pso) {
          std::cerr << "Replay pipeline creation failed for " << key << ": " << perr << "\n";
          return 1;
        }
        pso_cache[key] = pso;
        total_pso_ms += cms;
        ++unique_psos;
      }
      auto t_spec1 = std::chrono::steady_clock::now();
      double wall_pso_ms = std::chrono::duration<double, std::milli>(t_spec1 - t_spec0).count();

      std::map<std::string, std::vector<std::tuple<std::string, uint32_t, Tier1Config>>> by_shape;
      for (const auto& tup : entries) {
        by_shape[std::get<0>(tup)].emplace_back(std::get<1>(tup), std::get<2>(tup), std::get<3>(tup));
      }

      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"replay-tuning\",\n";
      js << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"tuning_file\": \"" << json_escape(tuning_path) << "\",\n";
      js << "  \"tier1_compile_ms\": " << t1_compile_ms << ",\n";
      js << "  \"unique_winning_pipelines\": " << unique_psos << ",\n";
      js << "  \"winning_pso_wall_ms\": " << wall_pso_ms << ",\n";
      js << "  \"winning_pso_sum_ms\": " << total_pso_ms << ",\n";
      js << "  \"under_50ms_target\": " << (wall_pso_ms < 50.0 ? "true" : "false") << ",\n";
      js << "  \"replayed\": [\n";

      bool all_ok = true;
      bool first = true;
      for (const auto& kv : by_shape) {
        ShapeSpec sp = get_shape(quant, kv.first);
        std::vector<uint32_t> sbatches;
        for (const auto& item : kv.second) {
          uint32_t b = std::get<1>(item);
          if (std::find(sbatches.begin(), sbatches.end(), b) == sbatches.end()) sbatches.push_back(b);
        }
        TuneWorkspace ws;
        if (!ws.init(device, quant, sp, sbatches, TuneWorkspace::MAX_FOOTPRINT_BYTES, align_offset)) return 1;
        id<MTLComputePipelineState> eff_bgu = base_gu_pipe;
        id<MTLComputePipelineState> eff_bdc = base_dc_pipe;
        const bool eff_ptrs = ((quant == QuantKind::Nvfp4 || quant == QuantKind::Mxfp4) && sp.use_ptrs);
        if (eff_ptrs) {
          double bms = 0.0;
          eff_bgu = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, static_cast<int>(sp.act_mode));
          eff_bdc = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "down_combine"), nullptr, err, bms);
        } else if (quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) {
          double bms = 0.0;
          eff_bgu = make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, static_cast<int>(sp.act_mode), sp.act_limit);
        }
        (void)run_gpu_warmup(queue, mem_copy_pipe, eff_bgu, aux, ws, eff_ptrs);
        double mus = 0.0;
        double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_all, sp.num_experts, mus);

        for (const auto& item : kv.second) {
          const std::string& op = std::get<0>(item);
          uint32_t B = std::get<1>(item);
          const Tier1Config& cfg = std::get<2>(item);
          std::string key = sp.name + ":" + kernel_fn_name_for_shape(quant, sp, op) + ":" + cfg.key();
          id<MTLComputePipelineState> pso = pso_cache.at(key);
          ParityResult pr = (op == "gate_up_glu")
              ? verify_gate_up_parity(queue, eff_bgu, pso, aux, ws, B, cfg, true)
              : verify_down_combine_parity(queue, eff_bgu, eff_bdc, pso, aux, ws, B, cfg, true);
          if (!pr.ok) all_ok = false;
          BenchMetrics bm = bench_op(queue, pso, aux, op, ws, B, cfg, true, dram_floor_gbps, 0.0, warmup, iters);
          if (!first) js << ",\n";
          first = false;
          js << "    {\"shape\": \"" << sp.name << "\", \"op\": \"" << op << "\", \"batch\": " << B
             << ", \"cfg\": " << cfg_to_json(cfg)
             << ", \"parity_ok\": " << (pr.ok ? "true" : "false")
             << ", \"max_ulp\": " << pr.max_ulp
             << ", \"replayed_us\": " << bm.median_us
             << ", \"replayed_gbps\": " << bm.achieved_gbps
             << ", \"pct_of_memcpy\": " << bm.pct_of_memcpy
             << "}";
        }
      }
      js << "\n  ],\n";
      js << "  \"all_parity_ok\": " << (all_ok ? "true" : "false") << "\n";
      js << "}";
      write_output(out_path, js.str());
      return all_ok ? 0 : 1;
    }

    // =========================================================================
    // MODE 5: bench-parity-cost (Real per-model, per-chip Roofline Floor Probe)
    // =========================================================================
    if (mode == "bench-parity-cost") {
      ShapeSpec sp = get_shape(quant, shape_name);
      // Use a non-saturating synthetic expert pool so t_mem_copy grows cleanly across batches!
      if (pool_experts_override > 0) {
        sp.num_experts = pool_experts_override;
      } else if (sp.name == "minimax_m3") {
        sp.num_experts = 64u;
      } else if (sp.name == "nemotron3_super") {
        sp.num_experts = 128u;
      }
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, 4096ULL * 1024ULL * 1024ULL, align_offset)) return 1;

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed (" << tier1_path << "): " << err << "\n";
        return 1;
      }

      // Load per-batch tuned configs from --tuning (if provided) matching this shape
      std::map<std::pair<std::string, uint32_t>, Tier1Config> tuned_cfgs;
      if (!tuning_path.empty()) {
        std::string txt = read_text_file(tuning_path);
        for (const auto& tup : parse_tuning_entries(txt)) {
          if (std::get<0>(tup) == sp.name) {
            tuned_cfgs[{std::get<1>(tup), std::get<2>(tup)}] = std::get<3>(tup);
          }
        }
      }
      auto pick_cfg = [&](const std::string& op, uint32_t B) -> Tier1Config {
        auto it = tuned_cfgs.find({op, B});
        if (it != tuned_cfgs.end()) return it->second;
        Tier1Config best = default_cfg_for_shape(quant, sp, op);
        uint32_t best_b = 0;
        for (const auto& kv : tuned_cfgs) {
          if (kv.first.first == op && kv.first.second >= B && (best_b == 0 || kv.first.second < best_b)) {
            best = kv.second;
            best_b = kv.first.second;
          }
        }
        return best;
      };

      const Tier1Config def_gu = default_cfg_for_shape(quant, sp, "gate_up_glu");
      const Tier1Config def_dc = default_cfg_for_shape(quant, sp, "down_combine");
      const bool eff_ptrs = ((quant == QuantKind::Nvfp4 || quant == QuantKind::Mxfp4) && sp.use_ptrs);
      const int c4_gu = eff_ptrs ? (sp.no_gate ? 0 : 1) : -1;
      const int c5_gu = (eff_ptrs || quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) ? static_cast<int>(sp.act_mode) : -1;
      const float c6_gu = (quant == QuantKind::Mxfp4 || (!eff_ptrs && quant == QuantKind::Nvfp4)) ? sp.act_limit : -1.0f;
      id<MTLComputePipelineState> eff_bgu = base_gu_pipe;
      id<MTLComputePipelineState> eff_bdc = base_dc_pipe;
      if (eff_ptrs) {
        double bms = 0.0;
        eff_bgu = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu);
        eff_bdc = make_pipeline(device, base_lib, baseline_ptrs_fn_name(quant, "down_combine"), nullptr, err, bms);
      } else if (quant == QuantKind::Mxfp4 || quant == QuantKind::Nvfp4) {
        double bms = 0.0;
        eff_bgu = make_pipeline(device, base_lib, kernel_fn_name(quant, "gate_up_glu"), nullptr, err, bms, -1, c5_gu, c6_gu);
      }

      (void)run_gpu_warmup(queue, mem_copy_pipe, eff_bgu, aux, ws, eff_ptrs);
      double mem_full_us = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_all, sp.num_experts, mem_full_us);

      // Derive chip_slug from gpu_name (e.g. "Apple M5 Ultra" -> "apple_m5_ultra")
      std::string chip_slug;
      for (char ch : gpu_name) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
          chip_slug.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        } else if (!chip_slug.empty() && chip_slug.back() != '_') {
          chip_slug.push_back('_');
        }
      }
      while (!chip_slug.empty() && chip_slug.back() == '_') chip_slug.pop_back();

      const std::string gu_fn = kernel_fn_name_for_shape(quant, sp, "gate_up_glu");
      const std::string dc_fn = kernel_fn_name_for_shape(quant, sp, "down_combine");

      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"bench-parity-cost\",\n";
      js << "  \"source\": \"measured\",\n";
      js << "  \"model_id\": \"" << json_escape(sp.model_id) << "\",\n";
      js << "  \"shape\": \"" << sp.name << "\",\n";
      js << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"chip_slug\": \"" << json_escape(chip_slug) << "\",\n";
      js << "  \"kernel_entry\": \"" << gu_fn << "+" << dc_fn << "\",\n";
      js << "  \"gu_kernel\": \"" << gu_fn << "\",\n";
      js << "  \"dc_kernel\": \"" << dc_fn << "\",\n";
      js << "  \"tuning_file\": \"" << json_escape(tuning_path) << "\",\n";
      js << "  \"pool_experts\": " << sp.num_experts << ",\n";
      js << "  \"memcpy_floor_gbps\": " << dram_floor_gbps << ",\n";
      js << "  \"batch_points\": [\n";

      bool all_ok = true;
      for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t B = batches[bi];
        const Tier1Config gu_cfg = pick_cfg("gate_up_glu", B);
        const Tier1Config dc_cfg = pick_cfg("down_combine", B);
        double cms = 0.0;
        id<MTLComputePipelineState> gu_pso = make_pipeline(device, t1_lib, gu_fn, &gu_cfg, err, cms, c4_gu, c5_gu, c6_gu);
        id<MTLComputePipelineState> dc_pso = make_pipeline(device, t1_lib, dc_fn, &dc_cfg, err, cms);
        if (!gu_pso || !dc_pso) {
          std::cerr << "bench-parity-cost pipeline build failed: " << err << "\n";
          return 1;
        }
        ParityResult pr_gu = verify_gate_up_parity(queue, eff_bgu, gu_pso, aux, ws, B, gu_cfg, true);
        ParityResult pr_dc = verify_down_combine_parity(queue, eff_bgu, eff_bdc, dc_pso, aux, ws, B, dc_cfg, true);
        if (!pr_gu.ok || !pr_dc.ok) all_ok = false;

        double t_mem_us = 0.0;
        double batch_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, ws, ws.uniq_ids_by_batch.at(B), ws.uniq_by_batch.at(B), t_mem_us);
        BenchMetrics m_gu = bench_op(queue, gu_pso, aux, "gate_up_glu", ws, B, gu_cfg, true, dram_floor_gbps, 0.0, warmup, iters);
        BenchMetrics m_dc = bench_op(queue, dc_pso, aux, "down_combine", ws, B, dc_cfg, true, dram_floor_gbps, 0.0, warmup, iters);
        const double t_exact_us = m_gu.median_us + m_dc.median_us;
        const double exact_pct = std::min(pr_gu.exact_bf16_pct, pr_dc.exact_bf16_pct);
        const uint32_t max_ulp = std::max(pr_gu.max_ulp, pr_dc.max_ulp);
        const uint64_t total_bytes = m_gu.active_bytes + m_dc.active_bytes;
        const double eff_gbps = (static_cast<double>(total_bytes) / 1e9) / (t_exact_us * 1e-6);

        if (bi > 0) js << ",\n";
        js << "    {"
           << "\"batch\": " << B
           << ", \"n_uniq\": " << m_gu.n_uniq
           << ", \"active_bytes\": " << total_bytes
           << ", \"t_mem_copy_us\": " << t_mem_us
           << ", \"t_relaxed_us\": " << t_exact_us
           << ", \"t_exact_us\": " << t_exact_us
           << ", \"gu_us\": " << m_gu.median_us
           << ", \"dc_us\": " << m_dc.median_us
           << ", \"memcpy_gbps\": " << batch_gbps
           << ", \"achieved_gbps\": " << eff_gbps
           << ", \"exact_bf16_pct\": " << exact_pct
           << ", \"max_ulp\": " << max_ulp
           << ", \"gu_cfg\": " << cfg_to_json(gu_cfg)
           << ", \"dc_cfg\": " << cfg_to_json(dc_cfg)
           << "}";
      }
      js << "\n  ],\n";
      js << "  \"all_parity_ok\": " << (all_ok ? "true" : "false") << "\n";
      js << "}";
      write_output(out_path, js.str());
      return all_ok ? 0 : 1;
    }

    std::cerr << "Unknown --mode: " << mode << "\n";
    return 2;
  }
}
