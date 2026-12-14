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
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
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
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

enum class QuantKind {
  Affine4,
  Affine8,
  Mxfp4,
  Nvfp4,
  Mxfp8,
  Fp8,
  Bf16,
};

static inline bool is_fp4_or_fp8_or_bf16(QuantKind q) {
  return q == QuantKind::Mxfp4 || q == QuantKind::Nvfp4 || q == QuantKind::Mxfp8 || q == QuantKind::Fp8 || q == QuantKind::Bf16;
}

static inline size_t stage_x_bytes_for(QuantKind q) {
  switch (q) {
    case QuantKind::Affine8:
    case QuantKind::Mxfp8:
    case QuantKind::Fp8:  return 128u * 8u;
    case QuantKind::Bf16: return 64u * 8u;
    default:              return 256u * 8u;
  }
}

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
  float gate_softcap;
  float up_softcap;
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
  if (q == "mxfp8" || q == "mxfp8_g32") return QuantKind::Mxfp8;
  if (q == "fp8" || q == "fp8b128" || q == "fp8_b128") return QuantKind::Fp8;
  if (q == "bf16") return QuantKind::Bf16;
  std::cerr << "Unknown --quant: " << q << " (expected affine4|affine8|mxfp4|nvfp4|mxfp8|fp8|bf16)\n";
  std::exit(2);
}

static std::string quant_short_name(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "affine4";
    case QuantKind::Affine8: return "affine8";
    case QuantKind::Mxfp4:   return "mxfp4";
    case QuantKind::Nvfp4:   return "nvfp4";
    case QuantKind::Mxfp8:   return "mxfp8";
    case QuantKind::Fp8:     return "fp8";
    case QuantKind::Bf16:    return "bf16";
  }
  return "affine4";
}

static std::string quant_schema_tag(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "affine4_g64";
    case QuantKind::Affine8: return "affine8_g64";
    case QuantKind::Mxfp4:   return "mxfp4_g32";
    case QuantKind::Nvfp4:   return "nvfp4_g16";
    case QuantKind::Mxfp8:   return "mxfp8_g32";
    case QuantKind::Fp8:     return "fp8_b128";
    case QuantKind::Bf16:    return "bf16";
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
    case QuantKind::Mxfp8:   return "inkling2_mxfp8";
    case QuantKind::Fp8:     return "qwen4_35b";
    case QuantKind::Bf16:    return "qwen4_35b";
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
    case QuantKind::Mxfp8:   return {4, 4, 1, 0};
    case QuantKind::Fp8:     return {4, 4, 1, 0};
    case QuantKind::Bf16:    return {4, 4, 1, 0};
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
    case QuantKind::Mxfp8:
      return (op == "gate_up_glu") ? "mxfp8_gate_up_glu" : "mxfp8_down_combine";
    case QuantKind::Fp8:
      return (op == "gate_up_glu") ? "fp8_gate_up_glu" : "fp8_down_combine";
    case QuantKind::Bf16:
      return (op == "gate_up_glu") ? "bf16_gate_up_glu" : "bf16_down_combine";
  }
  return "q35_q4_gate_up_glu";
}

static std::string kernel_fn_name_for_shape(QuantKind q, const ShapeSpec& sp, const std::string& op) {
  if (is_fp4_or_fp8_or_bf16(q) && sp.use_ptrs) {
    if (q == QuantKind::Nvfp4) {
      if (op == "gate_up_glu") {
        return (sp.no_gate && sp.hidden <= 2048u) ? "nvfp4_up_relu2_narrow_dec" : "nvfp4_gate_up_glu_ptrs_dec";
      }
      return "nvfp4_down_combine_ptrs_dec";
    }
    if (q == QuantKind::Mxfp8) {
      return (op == "gate_up_glu") ? "mxfp8_gate_up_glu_ptrs_dec" : "mxfp8_down_combine_ptrs_dec";
    }
    if (q == QuantKind::Fp8) {
      return (op == "gate_up_glu") ? "fp8_gate_up_glu_ptrs_dec" : "fp8_down_combine_ptrs_dec";
    }
    if (q == QuantKind::Bf16) {
      return (op == "gate_up_glu") ? "bf16_gate_up_glu_ptrs_dec" : "bf16_down_combine_ptrs_dec";
    }
    return (op == "gate_up_glu") ? "mxfp4_gate_up_glu_ptrs_dec" : "mxfp4_down_combine_ptrs_dec";
  }
  return kernel_fn_name(q, op);
}

static std::string baseline_ptrs_fn_name(QuantKind q, const std::string& op) {
  if (q == QuantKind::Mxfp4) {
    return (op == "gate_up_glu") ? "mxfp4_gate_up_glu_ptrs_dec" : "mxfp4_down_combine_ptrs_dec";
  }
  if (q == QuantKind::Mxfp8) {
    return (op == "gate_up_glu") ? "mxfp8_gate_up_glu_ptrs_dec" : "mxfp8_down_combine_ptrs_dec";
  }
  if (q == QuantKind::Fp8) {
    return (op == "gate_up_glu") ? "fp8_gate_up_glu_ptrs_dec" : "fp8_down_combine_ptrs_dec";
  }
  if (q == QuantKind::Bf16) {
    return (op == "gate_up_glu") ? "bf16_gate_up_glu_ptrs_dec" : "bf16_down_combine_ptrs_dec";
  }
  return (op == "gate_up_glu") ? "nvfp4_gate_up_glu_ptrs_dec" : "nvfp4_down_combine_ptrs_dec";
}

static std::string mem_copy_fn_name(QuantKind q) {
  switch (q) {
    case QuantKind::Affine4: return "afd_affine_mem_copy";
    case QuantKind::Affine8: return "afd_affine_mem_copy";
    case QuantKind::Mxfp4:   return "afd_mxfp4_mem_copy";
    case QuantKind::Nvfp4:   return "afd_mxfp4_mem_copy";
    case QuantKind::Mxfp8:   return "afd_mxfp4_mem_copy";
    case QuantKind::Fp8:     return "afd_mxfp4_mem_copy";
    case QuantKind::Bf16:    return "afd_mxfp4_mem_copy";
  }
  return "afd_affine_mem_copy";
}

static std::string act_mode_slug(uint32_t act_mode) {
  switch (act_mode) {
    case 0u: return "swiglu";
    case 1u: return "clamped";
    case 2u: return "oai";
    case 3u: return "relu2";
    case 4u: return "softcap";
    default: return "swiglu";
  }
}

static uint32_t parse_act_mode_token(const std::string& tok) {
  if (tok == "0" || tok == "swiglu" || tok == "silu") return 0u;
  if (tok == "1" || tok == "clamped" || tok == "clamped_swiglu") return 1u;
  if (tok == "2" || tok == "oai" || tok == "swiglu_oai") return 2u;
  if (tok == "3" || tok == "relu2" || tok == "relu_squared") return 3u;
  if (tok == "4" || tok == "softcap" || tok == "softcapped_swiglu") return 4u;
  std::cerr << "Invalid act_mode: " << tok << " (expected 0..4 or swiglu|clamped|oai|relu2|softcap)\n";
  std::exit(2);
}

static std::string variant_slug_for(QuantKind q, const ShapeSpec& sp) {
  if (q == QuantKind::Nvfp4 && sp.no_gate && sp.hidden <= 2048u) return "narrow";
  if (sp.use_ptrs) return "ptrs_dec";
  return "fused";
}

static std::string canonical_geometry_slug(QuantKind q, const ShapeSpec& sp) {
  std::ostringstream os;
  os << "geo_h" << sp.hidden
     << "_i" << sp.inter
     << "_tk" << sp.topk
     << "_e" << sp.num_experts
     << "_" << variant_slug_for(q, sp)
     << "_" << act_mode_slug(sp.act_mode);
  return os.str();
}

static bool validate_recipe_layout(QuantKind q, const ShapeSpec& sp, std::string& err) {
  if (sp.hidden == 0u || sp.inter == 0u || sp.topk == 0u || sp.num_experts == 0u) {
    err = "InvalidDimensions: hidden, inter, topk, and num_experts must be > 0";
    return false;
  }
  uint32_t lane_width = 32u;
  uint32_t group_size = 32u;
  uint32_t down_max_topk = 0u;
  switch (q) {
    case QuantKind::Mxfp4:   lane_width = 32u; group_size = 32u; break;
    case QuantKind::Nvfp4:   lane_width = 32u; group_size = 16u; break;
    case QuantKind::Mxfp8:   lane_width = 16u; group_size = 32u; break;
    case QuantKind::Affine4: lane_width = 32u; group_size = 64u; down_max_topk = 10u; break;
    case QuantKind::Affine8: lane_width = 16u; group_size = 64u; down_max_topk = 10u; break;
    case QuantKind::Fp8:     lane_width = 16u; group_size = 128u; break;
    case QuantKind::Bf16:    lane_width = 8u;  group_size = 8u; break;
  }
  if ((sp.hidden % lane_width) != 0u || (sp.inter % lane_width) != 0u) {
    err = "LaneAlignmentViolation: hidden and inter must be divisible by lane_width=" + std::to_string(lane_width);
    return false;
  }
  if ((sp.hidden % group_size) != 0u || (sp.inter % group_size) != 0u) {
    err = "GroupAlignmentViolation: hidden and inter must be divisible by group_size=" + std::to_string(group_size);
    return false;
  }
  if (down_max_topk > 0u && sp.topk > down_max_topk) {
    err = "AffineTopkOverflow: topk=" + std::to_string(sp.topk) + " exceeds down_max_topk=" + std::to_string(down_max_topk);
    return false;
  }
  const std::string var = variant_slug_for(q, sp);
  if (var == "narrow") {
    if (q != QuantKind::Nvfp4 || sp.act_mode != 3u || !sp.no_gate || sp.hidden > 2048u) {
      err = "NarrowGateViolation: narrow variant requires nvfp4, relu2 (act_mode=3), no_gate=true, hidden<=2048";
      return false;
    }
  }
  if (sp.no_gate && !(q == QuantKind::Nvfp4 || q == QuantKind::Mxfp4 || q == QuantKind::Mxfp8)) {
    err = "UnsupportedCombination: no_gate is only supported for mxfp4, nvfp4, and mxfp8";
    return false;
  }
  if ((q == QuantKind::Affine4 || q == QuantKind::Affine8) && (sp.use_ptrs || sp.act_mode != 0u)) {
    err = "UnsupportedCombination: affine4/affine8 require fused variant and swiglu act_mode=0";
    return false;
  }
  if ((q == QuantKind::Fp8 || q == QuantKind::Bf16) && sp.act_mode > 1u) {
    err = "UnsupportedCombination: fp8/bf16 support only swiglu/clamped act_mode";
    return false;
  }
  if ((q == QuantKind::Fp8 || q == QuantKind::Bf16) && !sp.use_ptrs && sp.act_mode != 0u) {
    err = "UnsupportedCombination: fused fp8/bf16 requires swiglu act_mode=0";
    return false;
  }
  return true;
}

static uint64_t bytes_per_expert_for_shape(QuantKind q, const ShapeSpec& sp) {
  const uint64_t H = sp.hidden;
  const uint64_t I = sp.inter;
  uint64_t b_wg = 0, b_sg = 0, b_wd = 0, b_sd = 0;
  if (q == QuantKind::Affine4) {
    b_wg = I * (H / 32ULL) * 16ULL;
    b_sg = I * (H / 64ULL) * 2ULL;
    b_wd = H * (I / 32ULL) * 16ULL;
    b_sd = H * (I / 64ULL) * 2ULL;
    return 2ULL * (b_wg + 2ULL * b_sg) + (b_wd + 2ULL * b_sd);
  }
  if (q == QuantKind::Affine8) {
    b_wg = I * (H / 16ULL) * 16ULL;
    b_sg = I * (H / 64ULL) * 2ULL;
    b_wd = H * (I / 16ULL) * 16ULL;
    b_sd = H * (I / 64ULL) * 2ULL;
    return 2ULL * (b_wg + 2ULL * b_sg) + (b_wd + 2ULL * b_sd);
  }
  if (q == QuantKind::Mxfp4) {
    b_wg = I * (H / 32ULL) * 16ULL;
    b_sg = I * (H / 32ULL);
    b_wd = H * (I / 32ULL) * 16ULL;
    b_sd = H * (I / 32ULL);
    uint64_t gu_mult = sp.no_gate ? 1ULL : 2ULL;
    return gu_mult * (b_wg + b_sg) + (b_wd + b_sd) + (sp.use_ptrs ? 64ULL : 0ULL);
  }
  if (q == QuantKind::Nvfp4) {
    b_wg = I * (H / 32ULL) * 16ULL;
    b_sg = I * (H / 16ULL);
    b_wd = H * (I / 32ULL) * 16ULL;
    b_sd = H * (I / 16ULL);
    uint64_t gu_mult = sp.no_gate ? 1ULL : 2ULL;
    return gu_mult * (b_wg + b_sg) + (b_wd + b_sd) + (sp.use_ptrs ? 64ULL : 0ULL);
  }
  if (q == QuantKind::Mxfp8) {
    b_wg = I * H;
    b_sg = I * (H / 32ULL);
    b_wd = H * I;
    b_sd = H * (I / 32ULL);
    uint64_t gu_mult = sp.no_gate ? 1ULL : 2ULL;
    return gu_mult * (b_wg + b_sg) + (b_wd + b_sd) + (sp.use_ptrs ? 64ULL : 0ULL);
  }
  if (q == QuantKind::Fp8) {
    b_wg = I * H;
    b_sg = ((I + 127ULL) / 128ULL) * ((H + 127ULL) / 128ULL) * 4ULL;
    b_wd = H * I;
    b_sd = ((H + 127ULL) / 128ULL) * ((I + 127ULL) / 128ULL) * 4ULL;
    return 2ULL * (b_wg + b_sg) + (b_wd + b_sd);
  }
  // BF16
  b_wg = I * H * 2ULL;
  b_wd = H * I * 2ULL;
  return 2ULL * b_wg + b_wd;
}

static uint32_t compute_capped_e_pool(
    QuantKind q,
    const ShapeSpec& sp,
    uint32_t max_batch,
    uint64_t footprint_cap_bytes) {
  const uint64_t H = sp.hidden;
  const uint64_t I = sp.inter;
  const uint64_t max_slots = uint64_t(std::max<uint32_t>(max_batch, 4u)) * uint64_t(sp.topk);
  const uint64_t fixed_overhead =
      uint64_t(std::max<uint32_t>(max_batch, 4u)) * H * 6ULL
      + max_slots * I * 4ULL
      + max_slots * 40ULL
      + 4ULL * 1024ULL * 1024ULL;
  const uint64_t budget = (footprint_cap_bytes > fixed_overhead)
      ? (footprint_cap_bytes - fixed_overhead)
      : (16ULL * 1024ULL * 1024ULL);
  const uint64_t bpe = std::max<uint64_t>(1ULL, bytes_per_expert_for_shape(q, sp));
  const uint32_t fit = static_cast<uint32_t>(budget / bpe);
  const uint32_t e_pool = std::min<uint32_t>(sp.num_experts, fit);
  return e_pool;
}

static bool try_parse_geo_slug(QuantKind q, const std::string& name, ShapeSpec& out) {
  // Format: geo_h{H}_i{I}_tk{topk}_e{E}_{variant}_{act}
  if (name.rfind("geo_h", 0) != 0) return false;
  size_t p_i = name.find("_i", 5);
  size_t p_tk = (p_i != std::string::npos) ? name.find("_tk", p_i + 2) : std::string::npos;
  size_t p_e = (p_tk != std::string::npos) ? name.find("_e", p_tk + 3) : std::string::npos;
  size_t p_v = (p_e != std::string::npos) ? name.find('_', p_e + 2) : std::string::npos;
  if (p_i == std::string::npos || p_tk == std::string::npos || p_e == std::string::npos || p_v == std::string::npos) {
    return false;
  }
  try {
    uint32_t H = static_cast<uint32_t>(std::stoul(name.substr(5, p_i - 5)));
    uint32_t I = static_cast<uint32_t>(std::stoul(name.substr(p_i + 2, p_tk - (p_i + 2))));
    uint32_t tk = static_cast<uint32_t>(std::stoul(name.substr(p_tk + 3, p_e - (p_tk + 3))));
    uint32_t E = static_cast<uint32_t>(std::stoul(name.substr(p_e + 2, p_v - (p_e + 2))));
    std::string rest = name.substr(p_v + 1);
    bool use_ptrs = false;
    bool no_gate = false;
    std::string act_tok;
    if (rest.rfind("ptrs_dec_", 0) == 0) {
      use_ptrs = true;
      act_tok = rest.substr(9);
    } else if (rest.rfind("narrow_", 0) == 0) {
      use_ptrs = true;
      no_gate = true;
      act_tok = rest.substr(7);
    } else if (rest.rfind("fused_", 0) == 0) {
      use_ptrs = false;
      act_tok = rest.substr(6);
    } else {
      return false;
    }
    uint32_t act_mode = parse_act_mode_token(act_tok);
    if (act_mode == 3u && (q == QuantKind::Nvfp4 || q == QuantKind::Mxfp4)) {
      no_gate = true;
    }
    float act_limit = (act_mode == 1u) ? 10.0f : (act_mode == 2u ? 7.0f : (act_mode == 4u ? 4.0f : 0.0f));
    float act_alpha = (act_mode == 4u) ? 25.0f : 1.702f;
    out = {name, H, I, tk, E, 8u, use_ptrs, no_gate, act_mode, act_limit, act_alpha, 1.0f, "custom/geo"};
    return true;
  } catch (...) {
    return false;
  }
}

static ShapeSpec parse_dims_shape(QuantKind q, const std::string& dims_str) {
  std::vector<std::string> parts;
  std::stringstream ss(dims_str);
  std::string item;
  while (std::getline(ss, item, ':')) parts.push_back(item);
  if (parts.size() < 4 || parts.size() > 7) {
    std::cerr << "Invalid --dims spec: " << dims_str
              << " (expected <H>:<I>:<topk>:<E>[:act_mode[:no_gate[:use_ptrs]]])\n";
    std::exit(2);
  }
  ShapeSpec sp{};
  sp.hidden = static_cast<uint32_t>(std::stoul(parts[0]));
  sp.inter = static_cast<uint32_t>(std::stoul(parts[1]));
  sp.topk = static_cast<uint32_t>(std::stoul(parts[2]));
  sp.num_experts = static_cast<uint32_t>(std::stoul(parts[3]));
  sp.k2 = 8u;
  sp.act_mode = (parts.size() >= 5 && !parts[4].empty()) ? parse_act_mode_token(parts[4]) : 0u;
  auto parse_bool_tok = [](const std::string& s) -> bool {
    return s == "1" || s == "true" || s == "True" || s == "yes";
  };
  sp.no_gate = (parts.size() >= 6 && !parts[5].empty()) ? parse_bool_tok(parts[5]) : (sp.act_mode == 3u);
  sp.use_ptrs = (parts.size() >= 7 && !parts[6].empty())
      ? parse_bool_tok(parts[6])
      : (sp.no_gate || sp.act_mode >= 2u);
  sp.act_limit = (sp.act_mode == 1u) ? 10.0f : (sp.act_mode == 2u ? 7.0f : (sp.act_mode == 4u ? 4.0f : 0.0f));
  sp.act_alpha = (sp.act_mode == 4u) ? 25.0f : 1.702f;
  sp.routed_scale = 1.0f;
  sp.model_id = "custom/dims";
  sp.name = canonical_geometry_slug(q, sp);
  std::string verr;
  if (!validate_recipe_layout(q, sp, verr)) {
    std::cerr << "RecipeLayout validation failed for --dims " << dims_str << ": " << verr << "\n";
    std::exit(2);
  }
  return sp;
}

static bool extract_json_uint_field(const std::string& txt, const std::string& key, uint32_t& out) {
  std::string pat = "\"" + key + "\"";
  size_t pos = txt.find(pat);
  if (pos == std::string::npos) return false;
  size_t colon = txt.find(':', pos + pat.size());
  if (colon == std::string::npos) return false;
  size_t i = colon + 1;
  while (i < txt.size() && (txt[i] == ' ' || txt[i] == '\t' || txt[i] == '\n' || txt[i] == '\r')) ++i;
  size_t s = i;
  while (i < txt.size() && txt[i] >= '0' && txt[i] <= '9') ++i;
  if (i == s) return false;
  out = static_cast<uint32_t>(std::stoul(txt.substr(s, i - s)));
  return true;
}

static std::string extract_json_str_field(const std::string& txt, const std::string& key) {
  std::string pat = "\"" + key + "\"";
  size_t pos = txt.find(pat);
  if (pos == std::string::npos) return "";
  size_t colon = txt.find(':', pos + pat.size());
  if (colon == std::string::npos) return "";
  size_t q1 = txt.find('"', colon + 1);
  if (q1 == std::string::npos) return "";
  size_t q2 = txt.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return txt.substr(q1 + 1, q2 - q1 - 1);
}

static ShapeSpec parse_config_json_shape(QuantKind q, const std::string& config_path) {
  std::ifstream ifs(config_path, std::ios::in | std::ios::binary);
  if (!ifs) {
    std::cerr << "Failed to open --config file: " << config_path << "\n";
    std::exit(2);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  std::string raw = oss.str();
  // Scope to text_config if present
  std::string scope = raw;
  size_t tc_pos = raw.find("\"text_config\"");
  if (tc_pos != std::string::npos) {
    size_t b1 = raw.find('{', tc_pos);
    if (b1 != std::string::npos) {
      int depth = 0;
      for (size_t i = b1; i < raw.size(); ++i) {
        if (raw[i] == '{') ++depth;
        else if (raw[i] == '}') {
          --depth;
          if (depth == 0) { scope = raw.substr(b1, i - b1 + 1); break; }
        }
      }
    }
  }
  uint32_t H = 0, I = 0, topk = 0, E = 0;
  extract_json_uint_field(scope, "moe_latent_size", H);
  if (H == 0) extract_json_uint_field(scope, "hidden_size", H);
  extract_json_uint_field(scope, "moe_intermediate_size", I);
  if (I == 0) extract_json_uint_field(scope, "intermediate_size", I);
  extract_json_uint_field(scope, "num_experts_per_tok", topk);
  if (topk == 0) extract_json_uint_field(scope, "top_k", topk);
  if (topk == 0) topk = 2u;
  extract_json_uint_field(scope, "n_routed_experts", E);
  if (E == 0) extract_json_uint_field(scope, "num_routed_experts", E);
  if (E == 0) extract_json_uint_field(scope, "num_local_experts", E);
  if (E == 0) extract_json_uint_field(scope, "num_experts", E);
  if (E == 0) E = 16u;

  std::string act_str = extract_json_str_field(scope, "hidden_act");
  std::string mtype = extract_json_str_field(scope, "model_type");
  uint32_t act_mode = 0u;
  bool no_gate = false;
  bool use_ptrs = false;
  if (act_str == "relu2" || act_str == "relu_squared" || mtype.find("nemotron") != std::string::npos) {
    act_mode = 3u;
    no_gate = true;
    use_ptrs = true;
  } else if (mtype.find("minimax") != std::string::npos) {
    act_mode = 2u;
    use_ptrs = (q == QuantKind::Nvfp4);
  }

  ShapeSpec sp{};
  sp.hidden = H;
  sp.inter = I;
  sp.topk = topk;
  sp.num_experts = E;
  sp.k2 = 8u;
  sp.use_ptrs = use_ptrs;
  sp.no_gate = no_gate;
  sp.act_mode = act_mode;
  sp.act_limit = (act_mode == 1u) ? 10.0f : (act_mode == 2u ? 7.0f : 0.0f);
  sp.act_alpha = 1.702f;
  sp.routed_scale = 1.0f;
  sp.model_id = config_path;
  sp.name = canonical_geometry_slug(q, sp);
  std::string verr;
  if (!validate_recipe_layout(q, sp, verr)) {
    std::cerr << "RecipeLayout validation failed for --config " << config_path << ": " << verr << "\n";
    std::exit(2);
  }
  return sp;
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
  if (name == "moe_d2304_i1152_softcap" || name == "inkling2_mxfp8") {
    return {name, 2304u, 1152u, 8u, 64u, 8u, true, false, 4u, 4.0f, 25.0f, 1.0f,
            q == QuantKind::Nvfp4 ? "thinkingmachines/Inkling-2-Mini" : "generic/moe-2304x1152-softcap"};
  }
  if (name == "inkling2_small" || name == "inkling2_small_mxfp8") {
    return {name, 4608u, 2304u, 8u, 32u, 8u, true, false, 4u, 4.0f, 25.0f, 8.0f,
            q == QuantKind::Nvfp4 ? "thinkingmachines/Inkling-2-Small" : "inkling2/small"};
  }
  if (name == "ergo" || name == "ergo_1t") {
    return {name, 8192u, 4096u, 8u, 12u, 8u, true, true, 3u, 0.0f, 1.702f, 2.8284271247f, "Amazon-FMR/Ergo"};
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
  if (name == "qwen4_35b")           return {"qwen4_35b",           2048u,  512u,  8u, 64u, 8u, false, false, 0u,  0.0f, 1.702f, 1.0f, (q == QuantKind::Bf16) ? "Qwen/Qwen4-35B-A3B" : "Qwen/Qwen4-35B-A3B-FP8"};
  if (name == "hy4_flash")           return {"hy4_flash",           1536u, 1536u, 16u, 64u, 8u, true,  false, 1u, 10.0f, 1.702f, 1.0f, "tencent/Hy4-flash-FP8"};
  if (name == "glm53_flash")         return {"glm53_flash",         4096u, 2048u,  8u, 16u, 8u, true,  false, 1u, 10.0f, 1.702f, 1.0f, "zai-org/GLM-5.3-Flash"};
  if (name == "moe_d6144_i2560_g16") return {"moe_d6144_i2560_g16", 6144u, 2560u,  8u, 16u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "generic/moe-6144x2560"};
  ShapeSpec dyn{};
  if (try_parse_geo_slug(q, name, dyn)) {
    std::string verr;
    if (!validate_recipe_layout(q, dyn, verr)) {
      std::cerr << "RecipeLayout validation failed for " << name << ": " << verr << "\n";
      std::exit(2);
    }
    return dyn;
  }
  std::cerr << "Unknown shape: " << name
            << " (pass a named alias, geo_h{H}_i{I}_tk{topk}_e{E}_{variant}_{act}, --dims, or --config)\n";
  std::exit(2);
}

static GroupedArgs make_grouped_args(const ShapeSpec& sp, uint32_t es, uint32_t ec, uint32_t B) {
  return {
      sp.hidden, sp.inter, es, ec, sp.topk, B, 0u, sp.act_mode,
      1.0f, 1.0f, sp.routed_scale, sp.act_limit, sp.act_alpha,
      (sp.act_mode == 4u) ? sp.act_limit : 0.0f,
      (sp.act_mode == 4u) ? sp.act_alpha : 0.0f,
      0u,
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

enum class ProbeMath { Exact, Relaxed };

static id<MTLLibrary> compile_metal_library(
    id<MTLDevice> device,
    const std::string& path,
    std::string& err_out,
    double& compile_ms_out,
    ProbeMath math = ProbeMath::Exact) {
  auto t0 = std::chrono::steady_clock::now();
  std::string src = read_metal_source(path);
  if (src.empty()) {
    err_out = "Failed to read Metal source file: " + path;
    return nil;
  }
  NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (@available(macOS 15.0, *)) {
    // The only non-default caller is the offline parity-cost probe. Keep
    // transcendental functions identical so only arithmetic relaxation varies.
    opts.mathMode = math == ProbeMath::Exact ? MTLMathModeSafe : MTLMathModeRelaxed;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else {
    if (math != ProbeMath::Exact) {
      err_out = "Paired arithmetic measurements require macOS 15 or later";
      return nil;
    }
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

static id<MTLLibrary> compile_metal_library_nax(
    id<MTLDevice> device,
    const std::string& path,
    std::string& err_out,
    double& compile_ms_out) {
  auto t0 = std::chrono::steady_clock::now();
  std::string nax_src = read_metal_source("metal/kernels/common/nax_frag.metal");
  std::string body_src = read_metal_source(path);
  if (nax_src.empty() || body_src.empty()) {
    err_out = "Failed to read NAX/Metal source file: " + path;
    return nil;
  }
  std::string src = "#define HYBRIDAFD_USE_NAX 1\n" + nax_src + "\n" + body_src;
  NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (@available(macOS 26.0, *)) {
    opts.languageVersion = MTLLanguageVersion4_0;
  } else {
    err_out = "Metal 4.0 NAX requires macOS 26.0+";
    return nil;
  }
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  }
  NSError* err = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:ns_src options:opts error:&err];
  auto t1 = std::chrono::steady_clock::now();
  compile_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (!lib) {
    err_out = err ? std::string([[err localizedDescription] UTF8String]) : "Unknown Metal 4.0 NAX compile error";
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

    // Enforce strict <= footprint_cap_bytes (512 MiB default) synthetic expert pool cap.
    const uint32_t e_pool = compute_capped_e_pool(q, shape, max_batch, footprint_cap_bytes);
    if (e_pool < shape.num_experts) {
      shape.num_experts = e_pool;
    }
    if (shape.num_experts < shape.topk) {
      const uint64_t bpe = bytes_per_expert_for_shape(q, shape);
      const double bpe_mib = static_cast<double>(bpe) / (1024.0 * 1024.0);
      const double cap_mib = static_cast<double>(footprint_cap_bytes) / (1024.0 * 1024.0);
      std::cerr << "{\"ok\":false,\"code\":\"ERR_FOOTPRINT_CAP_EXCEEDED\","
                << "\"shape\":\"" << shape.name << "\","
                << "\"e_pool\":" << shape.num_experts << ","
                << "\"topk\":" << shape.topk << ","
                << "\"bytes_per_expert_mib\":" << std::fixed << std::setprecision(2) << bpe_mib << ","
                << "\"footprint_cap_mib\":" << cap_mib << ","
                << "\"message\":\"Capped synthetic expert pool e_pool=" << shape.num_experts
                << " < topk=" << shape.topk
                << " under " << cap_mib << " MiB budget; cannot sample distinct experts.\"}\n";
      return false;
    }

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
    } else if (q == QuantKind::Mxfp8) {
      bytes_wg = E * I * H;
      bytes_sg = E * I * (H / 32);
      bytes_wd = E * H * I;
      bytes_sd = E * H * (I / 32);
    } else if (q == QuantKind::Fp8) {
      bytes_wg = E * I * H;
      bytes_sg = E * ((I + 127) / 128) * ((H + 127) / 128) * 4;
      bytes_wd = E * H * I;
      bytes_sd = E * ((H + 127) / 128) * ((I + 127) / 128) * 4;
    } else if (q == QuantKind::Bf16) {
      bytes_wg = E * I * H * 2;
      bytes_sg = 256;
      bytes_wd = E * H * I * 2;
      bytes_sd = 256;
    } else {
      bytes_wg = E * I * (H / 32) * 16;
      bytes_sg = E * I * (H / 16) * 1;
      bytes_wd = E * H * (I / 32) * 16;
      bytes_sd = E * H * (I / 16) * 1;
    }

    const bool is_fp4 = is_fp4_or_fp8_or_bf16(q);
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
    if (q == QuantKind::Fp8 || q == QuantKind::Mxfp8) {
      auto fill_fp8_w = [&](id<MTLBuffer> buf, size_t n_bytes, size_t byte_off) {
        uint8_t* raw = reinterpret_cast<uint8_t*>([buf contents]);
        if (byte_off > 0) std::memset(raw, 0, byte_off);
        uint8_t* p = raw + byte_off;
        for (size_t i = 0; i < n_bytes; i += 8) {
          uint64_t r = splitmix64(rng);
          for (size_t b = 0; b < 8 && (i + b) < n_bytes; ++b) {
            uint8_t v = static_cast<uint8_t>((r >> (b * 8)) & 0xFFu);
            if ((v & 0x7Fu) == 0x7Fu) v ^= 0x01u;
            p[i + b] = v;
          }
        }
      };
      if (!sp.no_gate) fill_fp8_w(wg, bytes_wg, extra);
      fill_fp8_w(wu, bytes_wg, extra);
      fill_fp8_w(wd, bytes_wd, extra);
    } else if (q == QuantKind::Bf16) {
      auto fill_bf16_w = [&](id<MTLBuffer> buf, size_t n_bf16, size_t byte_off) {
        uint8_t* raw = reinterpret_cast<uint8_t*>([buf contents]);
        if (byte_off > 0) std::memset(raw, 0, byte_off);
        uint16_t* p = reinterpret_cast<uint16_t*>(raw + byte_off);
        for (size_t i = 0; i < n_bf16; ++i) {
          int32_t v = static_cast<int32_t>(((i * 2654435761u) >> 24) % 199u) - 99;
          p[i] = float_to_bf16_rne(static_cast<float>(v) * 0.0012f);
        }
      };
      if (!sp.no_gate) fill_bf16_w(wg, bytes_wg / 2, extra);
      fill_bf16_w(wu, bytes_wg / 2, extra);
      fill_bf16_w(wd, bytes_wd / 2, extra);
    } else {
      if (!(is_fp4 && sp.no_gate)) {
        fill_u32(wg, bytes_wg / 4, extra);
      }
      fill_u32(wu, bytes_wg / 4, extra);
      fill_u32(wd, bytes_wd / 4, extra);
    }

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
    } else if (q == QuantKind::Mxfp4 || q == QuantKind::Mxfp8) {
      // Realistic UE8M0 exponents around 2^-9 .. 2^-2 (118..125)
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
    } else if (q == QuantKind::Fp8) {
      auto fill_f32_s = [&](id<MTLBuffer> sbuf, size_t n_floats, size_t byte_off) {
        uint8_t* raw = reinterpret_cast<uint8_t*>([sbuf contents]);
        if (byte_off > 0) std::memset(raw, 0, byte_off);
        float* sp_f = reinterpret_cast<float*>(raw + byte_off);
        for (size_t i = 0; i < n_floats; ++i) {
          uint32_t h = static_cast<uint32_t>((i * 2654435761u) >> 26) & 63u;
          sp_f[i] = 0.002f + 0.0005f * static_cast<float>(h);
        }
      };
      if (!sp.no_gate) fill_f32_s(sg, bytes_sg / 4, extra);
      fill_f32_s(su, bytes_sg / 4, extra);
      fill_f32_s(sd, bytes_sd / 4, extra);
    } else if (q == QuantKind::Bf16) {
      std::memset([sg contents], 0, bytes_sg);
      std::memset([su contents], 0, bytes_sg);
      std::memset([sd contents], 0, bytes_sd);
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
        const bool unit_s2 = (q == QuantKind::Mxfp4 || q == QuantKind::Mxfp8 || q == QuantKind::Fp8 || q == QuantKind::Bf16);
        ep[e].s2_g = sp.no_gate ? 0.0f : (unit_s2 ? 1.0f : 0.75f);
        ep[e].s2_u = unit_s2 ? 1.0f : 0.875f;
        ep[e].s2_d = unit_s2 ? 1.0f : 0.625f;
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
    // Partial-ownership parity routing (e_start = E/4, e_count = max(1, E/2)).
    {
      const uint32_t es = (E >= 4) ? static_cast<uint32_t>(E / 4) : 0u;
      const uint32_t ec = std::max<uint32_t>(1u, static_cast<uint32_t>(E / 2));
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
            val = (k == shape.topk - 1) ? std::min<uint32_t>(static_cast<uint32_t>(E - 1), es + 1u) : 0u;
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
      case QuantKind::Mxfp8:   return (P * 33ULL) / 32ULL;  // 1.03125 B/param (FP8 + UE8M0 g32)
      case QuantKind::Fp8:     return P + ((uint64_t(shape.hidden) + 127ULL) / 128ULL) * ((uint64_t(shape.inter) + 127ULL) / 128ULL) * 4ULL;
      case QuantKind::Bf16:    return P * 2ULL;             // 2.0 B/param
    }
    return (P * 9ULL) / 16ULL;
  }

  uint32_t u4_per_expert() const {
    const uint64_t P = uint64_t(shape.hidden) * uint64_t(shape.inter);
    if (quant == QuantKind::Bf16) return static_cast<uint32_t>(P / 8ULL);
    if (quant == QuantKind::Affine8 || quant == QuantKind::Mxfp8 || quant == QuantKind::Fp8) return static_cast<uint32_t>(P / 16ULL);
    return static_cast<uint32_t>(P / 32ULL);
  }
};

static const char* TUNE_AUX_MSL = R"(
#include <metal_stdlib>
using namespace metal;

// Apple Silicon DVFS clock-pinning keep-hot kernel (matches metal/common/keep_hot.zig).
// Prevents IOGPU/PMGR from downclocking pure memory-bound / low-ALU sweeps on M5 Ultra/Max.
kernel void tf_afd_keep_hot(
    device float* out [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  float a = float(tid & 63u) * 0.001f + 1.0f;
  float b = 1.0001f;
  float c = 0.9999f;
  for (uint i = 0; i < iters; ++i) {
    a = fma(a, b, c);
    b = fma(b, c, 1e-4f);
  }
  if (tid < 1024u) out[tid] = a + b;
}

// Coalesced, 4x-unrolled multi-expert DRAM bandwidth floor streamer.
// Dispatched as 2D grid (chunks, n_uniq, 1) x (256, 1, 1) with dynamic chunks so
// total threadgroups stay near ~4096 across both small and large expert counts.
kernel void afd_dram_floor_stream(
    const device uint4* W [[buffer(0)]],
    const device uint* UNIQ_IDS [[buffer(1)]],
    device uint* SINK [[buffer(2)]],
    constant uint& u4_per_expert [[buffer(3)]],
    constant uint& n_uniq [[buffer(4)]],
    constant uint& chunks [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint uidx = tg.y;
  if (uidx >= n_uniq) return;
  const uint eid = UNIQ_IDS[uidx];
  const size_t chunk = (size_t(u4_per_expert) + size_t(chunks) - 1u) / size_t(chunks);
  const size_t base = size_t(eid) * size_t(u4_per_expert) + size_t(tg.x) * chunk;
  const size_t end = min(size_t(eid + 1u) * size_t(u4_per_expert), base + chunk);
  uint4 acc0 = uint4(0u), acc1 = uint4(0u), acc2 = uint4(0u), acc3 = uint4(0u);
  size_t i = base + tid;
  for (; i + 768u < end; i += 1024u) {
    acc0 ^= W[i];
    acc1 ^= W[i + 256u];
    acc2 ^= W[i + 512u];
    acc3 ^= W[i + 768u];
  }
  for (; i < end; i += 256u) {
    acc0 ^= W[i];
  }
  const uint4 acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
  const uint v = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (v == 0xdeadbeefu) SINK[0] = v;
}
)";

struct AuxPipes {
  id<MTLDevice> dev = nil;
  id<MTLComputePipelineState> keep_hot = nil;
  id<MTLComputePipelineState> dram_floor = nil;
  id<MTLBuffer> kh_buf = nil;
  mutable id<MTLEvent> sync_event = nil;
  mutable uint64_t sync_seq = 0;
  uint32_t kh_groups = 2048u;
  double kh_iters_per_ms = 0.0;

  bool init(id<MTLDevice> device, std::string& err_out) {
    dev = device;
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:TUNE_AUX_MSL]
                                              options:opts
                                                error:&err];
    if (!lib) {
      err_out = err ? std::string([[err localizedDescription] UTF8String]) : "Aux MSL compile failed";
      return false;
    }
    double ms = 0.0;
    keep_hot = make_pipeline(device, lib, "tf_afd_keep_hot", nullptr, err_out, ms);
    dram_floor = make_pipeline(device, lib, "afd_dram_floor_stream", nullptr, err_out, ms);
    if (!keep_hot || !dram_floor) return false;
    kh_buf = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    if (!kh_buf) {
      err_out = "Failed to allocate keep_hot scratch buffer";
      return false;
    }
    sync_event = [device newEvent];
    sync_seq = 0;
    kh_iters_per_ms = 0.0;
    return true;
  }

  void reset_sync_on_error() const {
    if (dev) {
      sync_event = [dev newEvent];
    }
    sync_seq = 0;
  }

  void signal_on_gpu(id<MTLCommandBuffer> cb) const {
    if (sync_event && cb) {
      [cb encodeSignalEvent:sync_event value:++sync_seq];
    }
  }

  void wait_pending_on_gpu(id<MTLCommandBuffer> cb) const {
    if (sync_event && cb && sync_seq > 0) {
      [cb encodeWaitForEvent:sync_event value:sync_seq];
    }
  }

  uint32_t iters_for_ms(double target_ms) const {
    if (target_ms <= 0.0) return 0u;
    const double rate = (kh_iters_per_ms > 10.0) ? kh_iters_per_ms : 4000.0;
    const double raw = rate * target_ms;
    return static_cast<uint32_t>(std::clamp(raw, 256.0, 200000.0));
  }

  double run_keephot_sync_us(id<MTLCommandQueue> queue, uint32_t iters, bool zero_period = false) const {
    if (!keep_hot || !kh_buf || iters == 0u) return 0.0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      wait_pending_on_gpu(cb);
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:keep_hot];
      [enc setBuffer:kh_buf offset:0 atIndex:0];
      [enc setBytes:&iters length:sizeof(iters) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      if (zero_period) {
        // Match finishClockGuard. Never queue a second dispatch before retirement.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(250);
        while (std::chrono::steady_clock::now() < deadline) {
          const auto status = cb.status;
          if (status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError) break;
        }
      }
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        reset_sync_on_error();
        return -1.0;
      }
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    }
  }

  void enqueue_keephot_async(id<MTLCommandQueue> queue, double target_ms) const {
    if (!keep_hot || !kh_buf || target_ms <= 0.0) return;
    const uint32_t iters = iters_for_ms(target_ms);
    if (iters == 0u) return;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      wait_pending_on_gpu(cb);
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:keep_hot];
      [enc setBuffer:kh_buf offset:0 atIndex:0];
      [enc setBytes:&iters length:sizeof(iters) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      signal_on_gpu(cb);
      [cb commit];
    }
  }

  void ensure_dvfs_warm_and_calibrated(id<MTLCommandQueue> queue, double min_warmup_ms = 650.0) {
    if (!keep_hot || !kh_buf) return;
    if (kh_iters_per_ms > 0.0) return;
    auto t0 = std::chrono::steady_clock::now();
    constexpr uint32_t cal_iters = 2000u;
    // Pipeline two command buffers in flight during warmup so the GPU stays
    // continuously active (>95% duty) and deterministically clears Apple M5
    // Ultra's ~88% P3->P13 up-clock hysteresis threshold after idle blocks.
    auto submit_one = [&](bool wait_pending) -> id<MTLCommandBuffer> {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (wait_pending) wait_pending_on_gpu(cb);
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:keep_hot];
      [enc setBuffer:kh_buf offset:0 atIndex:0];
      [enc setBytes:&cal_iters length:sizeof(cal_iters) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc endEncoding];
      [cb commit];
      return cb;
    };
    bool ok = true;
    id<MTLCommandBuffer> prev = nil;
    @autoreleasepool {
      prev = submit_one(true);
    }
    while (true) {
      bool done = false;
      @autoreleasepool {
        id<MTLCommandBuffer> next = submit_one(false);
        [prev waitUntilCompleted];
        if (prev.status != MTLCommandBufferStatusCompleted) {
          reset_sync_on_error();
          ok = false;
          prev = next;
          done = true;
        } else {
          prev = next;
          double elapsed_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count();
          if (elapsed_ms >= min_warmup_ms) done = true;
        }
      }
      if (done) break;
    }
    @autoreleasepool {
      [prev waitUntilCompleted];
      if (prev.status != MTLCommandBufferStatusCompleted) {
        reset_sync_on_error();
        ok = false;
      }
      prev = nil;
    }
    if (!ok) return;
    std::vector<double> cal_us;
    for (int i = 0; i < 5; ++i) {
      double dt = run_keephot_sync_us(queue, cal_iters);
      if (dt > 1.0) cal_us.push_back(dt);
    }
    if (!cal_us.empty()) {
      std::sort(cal_us.begin(), cal_us.end());
      double med_us = cal_us[cal_us.size() / 2];
      kh_iters_per_ms = static_cast<double>(cal_iters) * 1000.0 / std::max(med_us, 10.0);
    }
  }
};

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
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  aux.wait_pending_on_gpu(cb);
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  if (is_fp4_or_fp8_or_bf16(ws.quant) && ws.shape.use_ptrs) {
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
    size_t tg_bytes = (cfg.stage_x != 0u) ? stage_x_bytes_for(ws.quant) : 16u;
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  } else {
    id<MTLBuffer> ids_buf = ids_override ? ids_override : ws.ids_by_batch.at(B)[rot_idx];
    const uint32_t rows_per_tg = cfg.sg_per_tg * cfg.rps;
    const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
    const uint32_t gy = args.n_rows * args.topk;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;

    [enc setComputePipelineState:pipe];
    if (is_fp4_or_fp8_or_bf16(ws.quant)) {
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
      size_t tg_bytes = (cfg.stage_x != 0u) ? stage_x_bytes_for(ws.quant) : 16u;
      [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
    }
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
  }

  [enc endEncoding];
  aux.signal_on_gpu(cb);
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
    if (cb.status != MTLCommandBufferStatusCompleted) {
      aux.reset_sync_on_error();
      return -1.0;
    }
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
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  aux.wait_pending_on_gpu(cb);
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  if (is_fp4_or_fp8_or_bf16(ws.quant) && ws.shape.use_ptrs) {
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
    if (is_fp4_or_fp8_or_bf16(ws.quant)) {
      [enc setBuffer:act_in offset:0 atIndex:0];
      [enc setBuffer:ws.wd offset:0 atIndex:1];
      [enc setBuffer:ws.sd offset:0 atIndex:2];
      [enc setBuffer:ids_buf offset:0 atIndex:3];
      [enc setBuffer:ws.wts offset:0 atIndex:4];
      [enc setBuffer:y_out offset:0 atIndex:5];
      [enc setBytes:&args length:sizeof(args) atIndex:6];
      if (has_tg_arg || ws.quant == QuantKind::Mxfp8 || ws.quant == QuantKind::Fp8 || ws.quant == QuantKind::Bf16) {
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
  aux.signal_on_gpu(cb);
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
  if (n_inner <= 1u) {
    return dispatch_gate_up_once(queue, pipe, aux, ws, B, start_rot % n_rots, nil, act_out, args, cfg, has_tg_arg);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    aux.wait_pending_on_gpu(cb);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t rows_per_tg = cfg.sg_per_tg * cfg.rps;
    const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
    const uint32_t gy = args.n_rows * args.topk;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    if (is_fp4_or_fp8_or_bf16(ws.quant) && ws.shape.use_ptrs) {
      const GroupedArgs gargs = make_grouped_args(ws.shape, args.e_start, args.e_count, args.n_rows);
      fp4_ptrs_use_resources(enc, ws);
      [enc setComputePipelineState:pipe];
      [enc setBuffer:ws.x offset:0 atIndex:0];
      [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
      [enc setBuffer:act_out offset:0 atIndex:3];
      [enc setBytes:&gargs length:sizeof(gargs) atIndex:4];
      size_t tg_bytes = (cfg.stage_x != 0u) ? stage_x_bytes_for(ws.quant) : 16u;
      [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    } else {
      [enc setComputePipelineState:pipe];
      if (is_fp4_or_fp8_or_bf16(ws.quant)) {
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
        size_t tg_bytes = (cfg.stage_x != 0u) ? stage_x_bytes_for(ws.quant) : 16u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
      }
      const uint32_t ids_idx = is_fp4_or_fp8_or_bf16(ws.quant) ? 5u : 7u;
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:ids_idx];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      aux.reset_sync_on_error();
      return -1.0;
    }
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
    if (cb.status != MTLCommandBufferStatusCompleted) {
      aux.reset_sync_on_error();
      return -1.0;
    }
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
  if (n_inner <= 1u) {
    return dispatch_down_combine_once(queue, pipe, aux, ws, B, start_rot % n_rots, act_in, nil, y_out, args, cfg, has_tg_arg);
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    aux.wait_pending_on_gpu(cb);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const uint32_t gx = (args.hidden + cfg.rps - 1u) / cfg.rps;
    const uint32_t gy = args.n_rows;
    const uint32_t tg_x = cfg.sg_per_tg * 32u;
    if (is_fp4_or_fp8_or_bf16(ws.quant) && ws.shape.use_ptrs) {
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
      if (is_fp4_or_fp8_or_bf16(ws.quant)) {
        [enc setBuffer:act_in offset:0 atIndex:0];
        [enc setBuffer:ws.wd offset:0 atIndex:1];
        [enc setBuffer:ws.sd offset:0 atIndex:2];
        [enc setBuffer:ws.wts offset:0 atIndex:4];
        [enc setBuffer:y_out offset:0 atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        if (has_tg_arg || ws.quant == QuantKind::Mxfp8 || ws.quant == QuantKind::Fp8 || ws.quant == QuantKind::Bf16) {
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
      const uint32_t ids_idx = is_fp4_or_fp8_or_bf16(ws.quant) ? 3u : 4u;
      for (uint32_t k = 0; k < n_inner; ++k) {
        id<MTLBuffer> ids_buf = ws.ids_by_batch.at(B)[(start_rot + k) % n_rots];
        [enc setBuffer:ids_buf offset:0 atIndex:ids_idx];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
      }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      aux.reset_sync_on_error();
      return -1.0;
    }
    return ((cb.GPUEndTime - cb.GPUStartTime) * 1e6) / static_cast<double>(n_inner);
  }
}

static uint32_t floor_chunks_for(uint32_t u4_e, uint32_t n_uniq) {
  const uint32_t max_chunks = std::max<uint32_t>(1u, u4_e / 1024u);
  const uint32_t cap = std::min<uint32_t>(256u, max_chunks);
  const uint32_t lo = std::min<uint32_t>(16u, cap);
  const uint32_t want = (4096u + std::max<uint32_t>(1u, n_uniq) - 1u) / std::max<uint32_t>(1u, n_uniq);
  return std::clamp<uint32_t>(want, lo, cap);
}

struct CopyWindow {
  uint64_t bytes = 0;
  std::vector<double> durations_us;
};

static double measure_memcpy_gbps(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    AuxPipes& aux,
    const TuneWorkspace& ws,
    id<MTLBuffer> uniq_buf,
    uint32_t n_uniq,
    double& floor_us_out,
    double* floor_cv_pct_out = nullptr,
    double* cb_ms_out = nullptr,
    CopyWindow* window = nullptr) {
  // Ensure GPU DVFS P-state has been warmed (>= 650 ms) and keep-hot rate calibrated.
  aux.ensure_dvfs_warm_and_calibrated(queue, 650.0);

  const uint32_t u4_e = ws.u4_per_expert();
  const bool has_wg = !((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate);
  const uint64_t n_mats = has_wg ? 3ULL : 2ULL;
  const uint64_t bytes_one_pass = uint64_t(n_uniq) * n_mats * uint64_t(u4_e) * 16ULL;
  const bool use_floor_stream = (aux.dram_floor != nil);
  const uint32_t chunks = use_floor_stream ? floor_chunks_for(u4_e, n_uniq) : 64u;
  id<MTLComputePipelineState> pipe = use_floor_stream ? aux.dram_floor : mem_pipe;

  auto run_multipass_cb_us = [&](uint32_t n_passes, double kh_ms) -> double {
    @autoreleasepool {
      // Queue async keep-hot CB right ahead on the same serial queue (zero CPU gap;
      // cb.GPUEndTime - cb.GPUStartTime measures strictly the DRAM floor CB).
      if (kh_ms > 0.0) {
        aux.enqueue_keephot_async(queue, kh_ms);
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      aux.wait_pending_on_gpu(cb);
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:uniq_buf offset:0 atIndex:1];
      [enc setBuffer:ws.sink offset:0 atIndex:2];
      [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
      [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
      if (use_floor_stream) {
        [enc setBytes:&chunks length:sizeof(chunks) atIndex:5];
      }
      for (uint32_t p = 0; p < n_passes; ++p) {
        if (has_wg) {
          [enc setBuffer:ws.wg offset:0 atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setBuffer:ws.wu offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setBuffer:ws.wd offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        aux.reset_sync_on_error();
        return -1.0;
      }
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    }
  };

  // Calibrate pass count so every single-CB measurement window sustains >= 5.0 ms on GPU,
  // eliminating 24 MHz sub-ms tick quantization and single-pass boundary bias.
  // Fail closed when a timed command buffer fails (never fall back silently to 500 us or 1 us).
  double cal_us = run_multipass_cb_us(1u, 3.0);
  if (cal_us <= 0.0) {
    std::cerr << "ERROR: measure_memcpy_gbps calibration CB failed (status != Completed)\n";
    floor_us_out = 0.0;
    if (floor_cv_pct_out) *floor_cv_pct_out = 0.0;
    if (cb_ms_out) *cb_ms_out = 0.0;
    return -1.0;
  }
  const uint32_t n_passes = std::clamp<uint32_t>(
      static_cast<uint32_t>(std::ceil(5600.0 / std::max(cal_us, 10.0))), 1u, 512u);

  const int warmup_cbs = 2;
  const int timed_cbs = 11;
  std::vector<double> cb_times_us;
  cb_times_us.reserve(timed_cbs);
  for (int it = 0; it < warmup_cbs + timed_cbs; ++it) {
    double dt = run_multipass_cb_us(n_passes, 3.5);
    if (dt <= 0.0) {
      std::cerr << "ERROR: measure_memcpy_gbps timed CB failed at iter " << it << "\n";
      floor_us_out = 0.0;
      if (floor_cv_pct_out) *floor_cv_pct_out = 0.0;
      if (cb_ms_out) *cb_ms_out = 0.0;
      return -1.0;
    }
    if (it >= warmup_cbs) {
      cb_times_us.push_back(dt);
    }
  }

  SampleStats st = compute_sample_stats(cb_times_us);
  if (cb_times_us.empty() || st.median_us <= 0.0) {
    std::cerr << "ERROR: measure_memcpy_gbps collected zero valid timed CB samples\n";
    floor_us_out = 0.0;
    if (floor_cv_pct_out) *floor_cv_pct_out = 0.0;
    if (cb_ms_out) *cb_ms_out = 0.0;
    return -1.0;
  }
  if (window != nullptr) {
    window->bytes = bytes_one_pass * n_passes;
    window->durations_us = cb_times_us;
  }
  const double med_cb_us = st.median_us;
  floor_us_out = med_cb_us / static_cast<double>(n_passes);
  if (floor_cv_pct_out) *floor_cv_pct_out = st.cv_pct;
  if (cb_ms_out) *cb_ms_out = med_cb_us / 1000.0;
  const double total_bytes = static_cast<double>(bytes_one_pass) * static_cast<double>(n_passes);
  return (total_bytes / 1e9) / (med_cb_us * 1e-6);
}

static Tier1Config default_cfg_for_shape(QuantKind q, const ShapeSpec& sp, const std::string& op) {
  if (is_fp4_or_fp8_or_bf16(q) && sp.use_ptrs) {
    return (op == "gate_up_glu") ? Tier1Config{4, 2, 1, 0} : Tier1Config{4, 4, 1, 0};
  }
  return default_cfg_for(q, op);
}

static id<MTLCommandBuffer> enqueue_slc_flush_async(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    bool evict_wd = false,
    double keephot_ms = 0.0) {
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();
  const bool has_wg = !((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate);
  const bool use_floor_stream = (aux.dram_floor != nil);
  const uint32_t chunks = use_floor_stream ? floor_chunks_for(u4_e, n_uniq) : 64u;
  id<MTLComputePipelineState> pipe = use_floor_stream ? aux.dram_floor : mem_pipe;

  id<MTLCommandBuffer> cb = [queue commandBuffer];
  aux.wait_pending_on_gpu(cb);
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pipe];
  [enc setBuffer:ws.uniq_all offset:0 atIndex:1];
  [enc setBuffer:ws.sink offset:0 atIndex:2];
  [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
  [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
  if (use_floor_stream) {
    [enc setBytes:&chunks length:sizeof(chunks) atIndex:5];
  }
  if (evict_wd) {
    // Flush wd first and stream wg+wu last so wd is genuinely evicted from Apple Silicon SLC
    // before down_combine runs (instead of being prefetched into SLC!).
    [enc setBuffer:ws.wd offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (has_wg) {
      [enc setBuffer:ws.wg offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setBuffer:ws.wu offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    if (has_wg) {
      [enc setBuffer:ws.wg offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setBuffer:ws.wu offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setBuffer:ws.wd offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  // Optional unmeasured keep-hot pulse appended inside the flush CB so SLC eviction
  // never drags Apple Silicon DVFS down to a low-power P-state before timed bursts.
  if (keephot_ms > 0.0 && aux.keep_hot && aux.kh_buf) {
    const uint32_t kh_iters = aux.iters_for_ms(keephot_ms);
    if (kh_iters > 0u) {
      [enc setComputePipelineState:aux.keep_hot];
      [enc setBuffer:aux.kh_buf offset:0 atIndex:0];
      [enc setBytes:&kh_iters length:sizeof(kh_iters) atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(aux.kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }
  [enc endEncoding];
  aux.signal_on_gpu(cb);
  [cb commit];
  return cb;
}

static double probe_memcpy_gbps_once(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    const AuxPipes& aux,
    const TuneWorkspace& ws,
    bool evict_wd = false) {
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();
  const uint64_t n_mats = ((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate) ? 2ULL : 3ULL;
  const uint64_t bytes = uint64_t(n_uniq) * n_mats * uint64_t(u4_e) * 16ULL;
  @autoreleasepool {
    aux.enqueue_keephot_async(queue, 2.0);
    id<MTLCommandBuffer> cb = enqueue_slc_flush_async(queue, mem_pipe, aux, ws, evict_wd, 0.0);
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      aux.reset_sync_on_error();
      return 0.0;
    }
    double dt_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    if (dt_us <= 0.0) return 0.0;
    return (static_cast<double>(bytes) / 1e9) / (dt_us * 1e-6);
  }
}

static double run_gpu_warmup(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> mem_pipe,
    id<MTLComputePipelineState> gu_pipe,
    AuxPipes& aux,
    const TuneWorkspace& ws,
    bool gu_is_ptrs = false) {
  const uint32_t B_max = ws.ids_by_batch.rbegin()->first;
  const FusedArgs args = make_fused_args(ws.quant, ws.shape, 0u, ws.shape.num_experts, B_max);
  const Tier1Config def_gu = gu_is_ptrs
      ? default_cfg_for_shape(ws.quant, ws.shape, "gate_up_glu")
      : default_cfg_for(ws.quant, "gate_up_glu");
  const uint32_t n_uniq = ws.shape.num_experts;
  const uint32_t u4_e = ws.u4_per_expert();
  const bool use_floor_stream = (aux.dram_floor != nil);
  const uint32_t chunks = use_floor_stream ? floor_chunks_for(u4_e, n_uniq) : 64u;
  id<MTLComputePipelineState> fpipe = use_floor_stream ? aux.dram_floor : mem_pipe;

  // Phase 1: Ramp GPU DVFS cleanly to peak P-state (>= 650 ms) and calibrate keep-hot rate.
  aux.ensure_dvfs_warm_and_calibrated(queue, 650.0);

  // Phase 2: Sustain combined compute (keep_hot + gu_pipe) + memory (dram_floor) load across ALL
  // shapes until rolling DRAM floor CV < 1.0% (max 3000 ms total cap).
  constexpr size_t ROLLING_W = 6;
  constexpr double MIN_PHASE2_MS = 150.0;
  constexpr double MAX_PHASE2_MS = 2350.0;
  constexpr double TARGET_CV_PCT = 1.0;
  std::deque<double> rolling_gbps;
  double last_cv_pct = 0.0;

  auto t_start = std::chrono::steady_clock::now();
  for (int it = 0; it < 2000; ++it) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      id<MTLBuffer> ids_warm = ws.ids_by_batch.at(B_max)[static_cast<size_t>(it) % ws.ids_by_batch.at(B_max).size()];
      const uint32_t rows_per_tg = def_gu.sg_per_tg * def_gu.rps;
      const uint32_t gx = (args.inter + rows_per_tg - 1u) / rows_per_tg;
      const uint32_t gy = args.n_rows * args.topk;
      const uint32_t tg_x = def_gu.sg_per_tg * 32u;

      if (aux.keep_hot && aux.kh_buf) {
        const uint32_t kh_iters = aux.iters_for_ms(1.0);
        [enc setComputePipelineState:aux.keep_hot];
        [enc setBuffer:aux.kh_buf offset:0 atIndex:0];
        [enc setBytes:&kh_iters length:sizeof(kh_iters) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(aux.kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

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
        if (is_fp4_or_fp8_or_bf16(ws.quant)) {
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

      [enc setComputePipelineState:fpipe];
      [enc setBuffer:ws.uniq_all offset:0 atIndex:1];
      [enc setBuffer:ws.sink offset:0 atIndex:2];
      [enc setBytes:&u4_e length:sizeof(u4_e) atIndex:3];
      [enc setBytes:&n_uniq length:sizeof(n_uniq) atIndex:4];
      if (use_floor_stream) {
        [enc setBytes:&chunks length:sizeof(chunks) atIndex:5];
      }
      if (!((ws.quant == QuantKind::Nvfp4 || ws.quant == QuantKind::Mxfp4) && ws.shape.no_gate)) {
        [enc setBuffer:ws.wg offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc setBuffer:ws.wu offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setBuffer:ws.wd offset:0 atIndex:0];
      [enc dispatchThreadgroups:MTLSizeMake(chunks, n_uniq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    if ((it % 4) == 3) {
      double gbps = probe_memcpy_gbps_once(queue, mem_pipe, aux, ws);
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
    if (elapsed_ms >= MAX_PHASE2_MS) break;
    if (it >= 24 && elapsed_ms >= MIN_PHASE2_MS &&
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
    const uint32_t es = (ws.shape.num_experts >= 4u) ? (ws.shape.num_experts / 4u) : 0u;
    const uint32_t ec = std::max<uint32_t>(1u, ws.shape.num_experts / 2u);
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
    const uint32_t es = (ws.shape.num_experts >= 4u) ? (ws.shape.num_experts / 4u) : 0u;
    const uint32_t ec = std::max<uint32_t>(1u, ws.shape.num_experts / 2u);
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
  aux.enqueue_keephot_async(queue, 0.75);
  double since_kh_us = 0.0;
  for (int it = 0; it < warmup + iters; ++it) {
    if (since_kh_us >= 2500.0) {
      aux.enqueue_keephot_async(queue, 0.75);
      since_kh_us = 0.0;
    }
    uint32_t ridx = static_cast<uint32_t>(it) % n_rots;
    double dt = (op == "gate_up_glu")
        ? dispatch_gate_up_once(queue, pipe, aux, ws, B, ridx, nil, ws.act_cand, args, cfg, has_tg_arg)
        : dispatch_down_combine_once(queue, pipe, aux, ws, B, ridx, ws.act_ref, nil, ws.y_cand, args, cfg, has_tg_arg);
    if (dt > 0.0) {
      since_kh_us += dt;
      if (it >= warmup) times.push_back(dt);
    }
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

static bool write_output(const std::string& out_path, const std::string& content) {
  if (out_path.empty()) {
    std::cout << content << "\n";
    std::cout.flush();
    if (!std::cout.good()) {
      std::cerr << "Error: failed writing output to stdout\n";
      return false;
    }
    return true;
  }
  std::ofstream ofs(out_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    std::cerr << "Error: failed to open output file for writing: " << out_path << "\n";
    return false;
  }
  ofs << content << "\n";
  ofs.flush();
  bool write_ok = static_cast<bool>(ofs);
  ofs.close();
  if (!write_ok || ofs.fail()) {
    std::cerr << "Error: failed to write/flush/close output file: " << out_path << "\n";
    return false;
  }
  return true;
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

bool g_progress_jsonl = false;

void emit_prog_phase(const std::string& quant, const std::string& kernel, size_t idx, size_t total, double ms) {
  if (!g_progress_jsonl) return;
  std::fprintf(stderr,
      "{\"event\":\"phase\",\"stage\":\"pso_compile\",\"quant\":\"%s\",\"kernel\":\"%s\","
      "\"idx\":%zu,\"total\":%zu,\"compile_ms\":%.3f,\"slow\":%s}\n",
      json_escape(quant).c_str(), json_escape(kernel).c_str(), idx, total, ms, ms > 250.0 ? "true" : "false");
  std::fflush(stderr);
}

void emit_prog_abba(const std::string& quant, const std::string& kernel, const std::string& cand,
                    int round, int total_rounds, double inc_us, double cand_us,
                    const char* outcome, int wins, int gate_wins) {
  if (!g_progress_jsonl) return;
  std::fprintf(stderr,
      "{\"event\":\"abba_round\",\"quant\":\"%s\",\"kernel\":\"%s\",\"candidate\":\"%s\","
      "\"round\":%d,\"total_rounds\":%d,\"inc_us\":%.4f,\"cand_us\":%.4f,"
      "\"outcome\":\"%s\",\"wins\":%d,\"gate_wins\":%d}\n",
      json_escape(quant).c_str(), json_escape(kernel).c_str(), json_escape(cand).c_str(),
      round, total_rounds, inc_us, cand_us, outcome, wins, gate_wins);
  std::fflush(stderr);
}

void emit_prog_done(const std::string& quant, const std::string& kernel, const std::string& winner,
                    double speedup_pct, bool parity_0ulp_ok) {
  if (!g_progress_jsonl) return;
  std::fprintf(stderr,
      "{\"event\":\"kernel_done\",\"quant\":\"%s\",\"kernel\":\"%s\",\"winner\":\"%s\","
      "\"speedup_pct\":%.3f,\"parity_0ulp_ok\":%s}\n",
      json_escape(quant).c_str(), json_escape(kernel).c_str(), json_escape(winner).c_str(),
      speedup_pct, parity_0ulp_ok ? "true" : "false");
  std::fflush(stderr);
}

// ============================================================================
// H0 Measure-First Hop-Latency Microbenchmark (--mode hop-latency)
// ============================================================================
struct HopStats {
  double p50_us = 0.0;
  double p90_us = 0.0;
  double min_us = 0.0;
  double gpu_p50_us = 0.0;
  double non_gpu_p50_us = 0.0;
  double encode_p50_us = 0.0;
  double commit_p50_us = 0.0;
  double wait_p50_us = 0.0;
};

static inline void cpu_spin_hint() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  asm volatile("pause" ::: "memory");
#endif
}

static double pct_of(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(std::min(
      static_cast<double>(v.size() - 1),
      std::max(0.0, q * static_cast<double>(v.size() - 1))));
  return v[idx];
}

static HopStats summarize_hop(const std::vector<double>& wall,
                              const std::vector<double>& gpu,
                              const std::vector<double>& enc,
                              const std::vector<double>& com,
                              const std::vector<double>& wt) {
  HopStats s;
  s.p50_us = pct_of(wall, 0.50);
  s.p90_us = pct_of(wall, 0.90);
  s.min_us = pct_of(wall, 0.0);
  s.gpu_p50_us = pct_of(gpu, 0.50);
  s.encode_p50_us = pct_of(enc, 0.50);
  s.commit_p50_us = pct_of(com, 0.50);
  s.wait_p50_us = pct_of(wt, 0.50);
  s.non_gpu_p50_us = std::max(0.0, s.p50_us - s.gpu_p50_us);
  return s;
}

static bool recv_all_block(int fd, void* dst, size_t len) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::recv(fd, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

static bool recv_all_spin(int fd, void* dst, size_t len, uint64_t spin_us) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t off = 0;
  auto t0 = std::chrono::steady_clock::now();
  while (off < len) {
    ssize_t n = ::recv(fd, p + off, len - off, MSG_DONTWAIT);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) return false;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      auto elapsed_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - t0).count());
      if (elapsed_us < spin_us) {
        cpu_spin_hint();
        continue;
      }
      return recv_all_block(fd, p + off, len - off);
    }
    return false;
  }
  return true;
}

static bool send_all_loop(int fd, const void* src, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(src);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, p + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

struct SockBenchResult {
  double split_block_p50_us = 0.0;
  double coalesced_spin_p50_us = 0.0;
  double saved_us = 0.0;
};

static SockBenchResult bench_loopback_recv(size_t payload_bytes, int warmup, int iters) {
  SockBenchResult res;
  int sv[2] = {-1, -1};
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) return res;
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd, 2) != 0) {
    ::close(listen_fd);
    return res;
  }
  socklen_t alen = sizeof(addr);
  ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen);
  sv[0] = ::socket(AF_INET, SOCK_STREAM, 0);
  ::setsockopt(sv[0], IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  if (::connect(sv[0], reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(sv[0]);
    ::close(listen_fd);
    return res;
  }
  sv[1] = ::accept(listen_fd, nullptr, nullptr);
  ::close(listen_fd);
  if (sv[1] < 0) {
    ::close(sv[0]);
    return res;
  }
  ::setsockopt(sv[1], IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

  const size_t hdr_len = 16;
  const size_t meta_len = 8;
  const size_t req_len = hdr_len + meta_len + payload_bytes;
  const size_t resp_len = hdr_len + 24 + payload_bytes;

  auto run_mode = [&](bool spin_coalesced) -> double {
    std::vector<uint8_t> tx_req(req_len, 0x5A);
    std::vector<uint8_t> rx_resp(resp_len, 0);
    std::atomic<bool> ok{true};
    int total = warmup + iters;
    std::thread server([&]() {
      std::vector<uint8_t> buf_hdr(hdr_len + meta_len);
      std::vector<uint8_t> buf_body(payload_bytes);
      std::vector<uint8_t> buf_reply(resp_len, 0x3C);
      for (int i = 0; i < total; ++i) {
        if (spin_coalesced) {
          if (!recv_all_spin(sv[1], buf_hdr.data(), hdr_len + meta_len, 400)) { ok = false; break; }
          if (!recv_all_spin(sv[1], buf_body.data(), payload_bytes, 400)) { ok = false; break; }
        } else {
          if (!recv_all_block(sv[1], buf_hdr.data(), hdr_len)) { ok = false; break; }
          if (!recv_all_block(sv[1], buf_hdr.data() + hdr_len, meta_len)) { ok = false; break; }
          if (!recv_all_block(sv[1], buf_body.data(), payload_bytes)) { ok = false; break; }
        }
        if (!send_all_loop(sv[1], buf_reply.data(), resp_len)) { ok = false; break; }
      }
    });
    std::vector<double> rtts;
    rtts.reserve(iters);
    for (int i = 0; i < total; ++i) {
      // Simulate ~150 us client GPU work between hops so server blocks/spins realistically
      auto gap_end = std::chrono::steady_clock::now() + std::chrono::microseconds(150);
      while (std::chrono::steady_clock::now() < gap_end) cpu_spin_hint();
      auto t0 = std::chrono::steady_clock::now();
      if (!send_all_loop(sv[0], tx_req.data(), req_len)) break;
      if (!recv_all_block(sv[0], rx_resp.data(), resp_len)) break;
      auto t1 = std::chrono::steady_clock::now();
      if (i >= warmup) {
        rtts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
    }
    server.join();
    return ok ? pct_of(rtts, 0.50) : 0.0;
  };

  res.split_block_p50_us = run_mode(false);
  res.coalesced_spin_p50_us = run_mode(true);
  res.saved_us = res.split_block_p50_us - res.coalesced_spin_p50_us;
  ::close(sv[0]);
  ::close(sv[1]);
  return res;
}

static int run_hop_latency_mode(id<MTLDevice> device, id<MTLCommandQueue> queue3,
                                const std::string& gpu_name,
                                int warmup, int iters,
                                const std::string& out_path) {
  int eff_warmup = std::max(warmup, 20);
  int eff_iters = std::max(iters, 100);

  NSString* src = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void hop_null(device uint* out [[buffer(0)]],
                     constant uint& tag [[buffer(1)]],
                     uint tid [[thread_position_in_grid]]) {
  if (tid == 0) out[0] = tag;
}
kernel void hop_stream(const device float4* in_buf [[buffer(0)]],
                       device float* out_buf [[buffer(1)]],
                       constant uint& vec_count [[buffer(2)]],
                       uint tid [[thread_position_in_grid]],
                       uint tgs [[threads_per_grid]]) {
  float4 acc = float4(0.0f);
  for (uint i = tid; i < vec_count; i += tgs) {
    acc += in_buf[i];
  }
  if (tid < 256u) out_buf[tid] = acc.x + acc.y + acc.z + acc.w;
}
)";
  NSError* err = nil;
  MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
  id<MTLLibrary> lib = [device newLibraryWithSource:src options:copts error:&err];
  if (!lib) {
    std::cerr << "hop-latency shader compile failed: " << (err ? [[err localizedDescription] UTF8String] : "unknown") << "\n";
    return 1;
  }
  id<MTLFunction> fn_null = [lib newFunctionWithName:@"hop_null"];
  id<MTLFunction> fn_stream = [lib newFunctionWithName:@"hop_stream"];
  id<MTLComputePipelineState> pso_null = [device newComputePipelineStateWithFunction:fn_null error:&err];
  id<MTLComputePipelineState> pso_stream = [device newComputePipelineStateWithFunction:fn_stream error:&err];
  if (!pso_null || !pso_stream) {
    std::cerr << "hop-latency PSO creation failed\n";
    return 1;
  }

  // 128 MiB synthetic weight stream buffer (<= 512 MiB cap)
  const size_t stream_bytes = 128ull * 1024ull * 1024ull;
  id<MTLBuffer> in_buf = [device newBufferWithLength:stream_bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> out_buf = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
  id<MTLBuffer> tag_buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
  id<MTLBuffer> ind_buf = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
  if (!in_buf || !out_buf || !tag_buf || !ind_buf) {
    std::cerr << "hop-latency buffer alloc failed\n";
    return 1;
  }
  std::memset([in_buf contents], 0, stream_bytes);
  std::memset([out_buf contents], 0, 4096);
  std::memset([tag_buf contents], 0, 256);
  std::memset([ind_buf contents], 0, 256);

  struct Workload {
    const char* name;
    uint32_t vec_count;  // 0 = null kernel; >0 = float4 elements read (~16B each)
    uint32_t groups;
  };
  const std::array<Workload, 3> workloads = {{
      {"null_kernel", 0u, 1u},
      {"qwen4_c1_36mb", static_cast<uint32_t>((36ull * 1024ull * 1024ull) / 16ull), 256u},
      {"minimax_c1_100mb", static_cast<uint32_t>((100ull * 1024ull * 1024ull) / 16ull), 256u},
  }};

  auto bench_mtl3 = [&](const Workload& wl, bool spin_status) -> HopStats {
    std::vector<double> wall, gpu, enc, com, wt;
    wall.reserve(eff_iters); gpu.reserve(eff_iters); enc.reserve(eff_iters); com.reserve(eff_iters); wt.reserve(eff_iters);
    for (int i = 0; i < eff_warmup + eff_iters; ++i) {
      @autoreleasepool {
        uint32_t tag = static_cast<uint32_t>(i + 1);
        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [queue3 commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        if (wl.vec_count == 0) {
          [e setComputePipelineState:pso_null];
          [e setBuffer:out_buf offset:0 atIndex:0];
          [e setBytes:&tag length:sizeof(tag) atIndex:1];
          [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          uint32_t vc = wl.vec_count;
          [e setComputePipelineState:pso_stream];
          [e setBuffer:in_buf offset:0 atIndex:0];
          [e setBuffer:out_buf offset:0 atIndex:1];
          [e setBytes:&vc length:sizeof(vc) atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(wl.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [e endEncoding];
        auto t1 = std::chrono::steady_clock::now();
        [cb commit];
        auto t2 = std::chrono::steady_clock::now();
        if (spin_status) {
          auto deadline = t2 + std::chrono::microseconds(2000);
          while ([cb status] < MTLCommandBufferStatusCompleted) {
            if (std::chrono::steady_clock::now() >= deadline) {
              [cb waitUntilCompleted];
              break;
            }
            cpu_spin_hint();
          }
        } else {
          [cb waitUntilCompleted];
        }
        auto t3 = std::chrono::steady_clock::now();
        if (i >= eff_warmup) {
          wall.push_back(std::chrono::duration<double, std::micro>(t3 - t0).count());
          enc.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          com.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
          wt.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
          double g = ([cb GPUEndTime] > [cb GPUStartTime]) ? (([cb GPUEndTime] - [cb GPUStartTime]) * 1e6) : 0.0;
          gpu.push_back(g);
        }
      }
    }
    return summarize_hop(wall, gpu, enc, com, wt);
  };

  bool has_mtl4 = false;
  id<MTL4CommandQueue> q4 = nil;
  id<MTLResidencySet> rset = nil;
  id<MTL4CommandAllocator> allocs[4] = {nil, nil, nil, nil};
  id<MTL4CommandBuffer> cbs[4] = {nil, nil, nil, nil};
  id<MTL4ArgumentTable> tables[4] = {nil, nil, nil, nil};
  id<MTLSharedEvent> done_ev = [device newSharedEvent];
  id<MTLSharedEvent> gate_ev = [device newSharedEvent];

  if (@available(macOS 26.0, *)) {
    q4 = [device newMTL4CommandQueue];
    if (q4) {
      MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
      rdesc.initialCapacity = 16;
      rset = [device newResidencySetWithDescriptor:rdesc error:&err];
      [rset addAllocation:in_buf];
      [rset addAllocation:out_buf];
      [rset addAllocation:tag_buf];
      [rset addAllocation:ind_buf];
      [rset commit];
      [rset requestResidency];
      [q4 addResidencySet:rset];

      MTL4ArgumentTableDescriptor* tdesc = [[MTL4ArgumentTableDescriptor alloc] init];
      tdesc.maxBufferBindCount = 8;
      has_mtl4 = true;
      for (int s = 0; s < 4; ++s) {
        allocs[s] = [device newCommandAllocator];
        cbs[s] = [device newCommandBuffer];
        tables[s] = [device newArgumentTableWithDescriptor:tdesc error:&err];
        if (!allocs[s] || !cbs[s] || !tables[s]) has_mtl4 = false;
      }
    }
  }

  uint64_t done_tick = 0;
  uint64_t gate_tick = 0;

  auto bench_mtl4 = [&](const Workload& wl, bool spin_event, bool with_opts) -> HopStats {
    if (!has_mtl4) return HopStats{};
    std::vector<double> wall, gpu, enc, com, wt;
    wall.reserve(eff_iters); gpu.reserve(eff_iters); enc.reserve(eff_iters); com.reserve(eff_iters); wt.reserve(eff_iters);
    if (@available(macOS 26.0, *)) {
      auto last_gpu_ptr = std::make_shared<std::atomic<double>>(0.0);
      for (int i = 0; i < eff_warmup + eff_iters; ++i) {
        @autoreleasepool {
          int slot = i & 3;
          auto t0 = std::chrono::steady_clock::now();
          [allocs[slot] reset];
          id<MTL4CommandBuffer> cb = cbs[slot];
          [cb beginCommandBufferWithAllocator:allocs[slot]];
          id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
          id<MTL4ArgumentTable> tbl = tables[slot];
          if (wl.vec_count == 0) {
            uint32_t* p = static_cast<uint32_t*>([tag_buf contents]);
            p[0] = static_cast<uint32_t>(i + 1);
            [tbl setAddress:[out_buf gpuAddress] atIndex:0];
            [tbl setAddress:[tag_buf gpuAddress] atIndex:1];
            [e setArgumentTable:tbl];
            [e setComputePipelineState:pso_null];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          } else {
            uint32_t* p = static_cast<uint32_t*>([tag_buf contents]);
            p[0] = wl.vec_count;
            [tbl setAddress:[in_buf gpuAddress] atIndex:0];
            [tbl setAddress:[out_buf gpuAddress] atIndex:1];
            [tbl setAddress:[tag_buf gpuAddress] atIndex:2];
            [e setArgumentTable:tbl];
            [e setComputePipelineState:pso_stream];
            [e dispatchThreadgroups:MTLSizeMake(wl.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          [e endEncoding];
          [cb endCommandBuffer];
          auto t1 = std::chrono::steady_clock::now();
          id<MTL4CommandBuffer> list[1] = {cb};
          if (with_opts) {
            MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
              double dt = (fb.GPUEndTime > fb.GPUStartTime) ? ((fb.GPUEndTime - fb.GPUStartTime) * 1e6) : 0.0;
              last_gpu_ptr->store(dt, std::memory_order_release);
            }];
            [q4 commit:list count:1 options:opts];
          } else {
            [q4 commit:list count:1];
          }
          ++done_tick;
          [q4 signalEvent:done_ev value:done_tick];
          auto t2 = std::chrono::steady_clock::now();
          if (spin_event) {
            auto deadline = t2 + std::chrono::microseconds(2000);
            while ([done_ev signaledValue] < done_tick) {
              if (std::chrono::steady_clock::now() >= deadline) {
                [done_ev waitUntilSignaledValue:done_tick timeoutMS:1000];
                break;
              }
              cpu_spin_hint();
            }
          } else {
            [done_ev waitUntilSignaledValue:done_tick timeoutMS:1000];
          }
          auto t3 = std::chrono::steady_clock::now();
          if (i >= eff_warmup) {
            wall.push_back(std::chrono::duration<double, std::micro>(t3 - t0).count());
            enc.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            com.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            wt.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count());
            gpu.push_back(with_opts ? last_gpu_ptr->load(std::memory_order_acquire) : 0.0);
          }
        }
      }
    }
    return summarize_hop(wall, gpu, enc, com, wt);
  };

  auto bench_mtl4_prearmed = [&](const Workload& wl, bool spin_event, bool use_indirect_verify) -> HopStats {
    if (!has_mtl4) return HopStats{};
    std::vector<double> wall, gpu, enc, com, wt;
    wall.reserve(eff_iters); gpu.reserve(eff_iters); enc.reserve(eff_iters); com.reserve(eff_iters); wt.reserve(eff_iters);
    if (@available(macOS 26.0, *)) {
      auto last_gpu_ptr = std::make_shared<std::atomic<double>>(0.0);
      for (int i = 0; i < eff_warmup + eff_iters; ++i) {
        @autoreleasepool {
          int slot = i & 3;
          // Pre-encode & pre-commit BEFORE the simulated hop arrival!
          [allocs[slot] reset];
          id<MTL4CommandBuffer> cb = cbs[slot];
          [cb beginCommandBufferWithAllocator:allocs[slot]];
          id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
          id<MTL4ArgumentTable> tbl = tables[slot];
          if (wl.vec_count == 0) {
            [tbl setAddress:[out_buf gpuAddress] atIndex:0];
            [tbl setAddress:[tag_buf gpuAddress] atIndex:1];
            [e setArgumentTable:tbl];
            [e setComputePipelineState:pso_null];
            if (use_indirect_verify) {
              [e dispatchThreadgroupsWithIndirectBuffer:[ind_buf gpuAddress] threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
              [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
          } else {
            [tbl setAddress:[in_buf gpuAddress] atIndex:0];
            [tbl setAddress:[out_buf gpuAddress] atIndex:1];
            [tbl setAddress:[tag_buf gpuAddress] atIndex:2];
            [e setArgumentTable:tbl];
            [e setComputePipelineState:pso_stream];
            if (use_indirect_verify) {
              [e dispatchThreadgroupsWithIndirectBuffer:[ind_buf gpuAddress] threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
              [e dispatchThreadgroups:MTLSizeMake(wl.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
          }
          [e endEncoding];
          [cb endCommandBuffer];
          ++gate_tick;
          ++done_tick;
          [q4 waitForEvent:gate_ev value:gate_tick];
          id<MTL4CommandBuffer> list[1] = {cb};
          if (use_indirect_verify) {
            MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
              double dt = (fb.GPUEndTime > fb.GPUStartTime) ? ((fb.GPUEndTime - fb.GPUStartTime) * 1e6) : 0.0;
              last_gpu_ptr->store(dt, std::memory_order_release);
            }];
            [q4 commit:list count:1 options:opts];
          } else {
            [q4 commit:list count:1];
          }
          [q4 signalEvent:done_ev value:done_tick];
          // Give GPU 150 us to reach waitForEvent (simulating GPU-attention window on peer)
          auto prep_end = std::chrono::steady_clock::now() + std::chrono::microseconds(150);
          while (std::chrono::steady_clock::now() < prep_end) cpu_spin_hint();

          // Critical path: host writes args + indirect grid, releases gate_ev, and waits!
          uint32_t expected_tag = static_cast<uint32_t>(i + 100);
          auto t0 = std::chrono::steady_clock::now();
          uint32_t* p = static_cast<uint32_t*>([tag_buf contents]);
          p[0] = (wl.vec_count == 0) ? expected_tag : wl.vec_count;
          if (use_indirect_verify) {
            uint32_t* ind = static_cast<uint32_t*>([ind_buf contents]);
            ind[0] = (wl.vec_count == 0) ? 1u : wl.groups;
            ind[1] = 1u;
            ind[2] = 1u;
          }
          [gate_ev setSignaledValue:gate_tick];
          auto t1 = std::chrono::steady_clock::now();
          if (spin_event) {
            auto deadline = t1 + std::chrono::microseconds(2000);
            while ([done_ev signaledValue] < done_tick) {
              if (std::chrono::steady_clock::now() >= deadline) {
                [done_ev waitUntilSignaledValue:done_tick timeoutMS:1000];
                break;
              }
              cpu_spin_hint();
            }
          } else {
            [done_ev waitUntilSignaledValue:done_tick timeoutMS:1000];
          }
          auto t2 = std::chrono::steady_clock::now();
          if (use_indirect_verify && wl.vec_count == 0) {
            uint32_t got = static_cast<uint32_t*>([out_buf contents])[0];
            if (got != expected_tag) {
              std::cerr << "ERROR: prearmed coherency mismatch got=" << got << " expected=" << expected_tag << "\n";
              return HopStats{};
            }
          }
          if (i >= eff_warmup) {
            wall.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
            enc.push_back(0.0);
            com.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            wt.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            gpu.push_back(use_indirect_verify ? last_gpu_ptr->load(std::memory_order_acquire) : 0.0);
          }
        }
      }
      // Verify {0,0,0} indirect disarm does not modify out_buf and produces no GPU error
      if (use_indirect_verify && wl.vec_count == 0) {
        static_cast<uint32_t*>([out_buf contents])[0] = 0xDEADBEEFu;
        static_cast<uint32_t*>([tag_buf contents])[0] = 0x12345678u;
        uint32_t* ind = static_cast<uint32_t*>([ind_buf contents]);
        ind[0] = 0u; ind[1] = 0u; ind[2] = 0u;
        [allocs[0] reset];
        [cbs[0] beginCommandBufferWithAllocator:allocs[0]];
        id<MTL4ComputeCommandEncoder> e = [cbs[0] computeCommandEncoder];
        [tables[0] setAddress:[out_buf gpuAddress] atIndex:0];
        [tables[0] setAddress:[tag_buf gpuAddress] atIndex:1];
        [e setArgumentTable:tables[0]];
        [e setComputePipelineState:pso_null];
        [e dispatchThreadgroupsWithIndirectBuffer:[ind_buf gpuAddress] threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
        [cbs[0] endCommandBuffer];
        ++gate_tick;
        ++done_tick;
        [q4 waitForEvent:gate_ev value:gate_tick];
        id<MTL4CommandBuffer> list[1] = {cbs[0]};
        [q4 commit:list count:1];
        [q4 signalEvent:done_ev value:done_tick];
        [gate_ev setSignaledValue:gate_tick];
        [done_ev waitUntilSignaledValue:done_tick timeoutMS:1000];
        if (static_cast<uint32_t*>([out_buf contents])[0] != 0xDEADBEEFu) {
          std::cerr << "ERROR: indirect {0,0,0} disarm modified output buffer!\n";
          return HopStats{};
        }
      }
    }
    return summarize_hop(wall, gpu, enc, com, wt);
  };

  auto fmt_stats = [](const HopStats& s) -> std::string {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "{\"p50_us\": " << s.p50_us
      << ", \"p90_us\": " << s.p90_us
      << ", \"min_us\": " << s.min_us
      << ", \"gpu_p50_us\": " << s.gpu_p50_us
      << ", \"non_gpu_p50_us\": " << s.non_gpu_p50_us
      << ", \"encode_p50_us\": " << s.encode_p50_us
      << ", \"commit_p50_us\": " << s.commit_p50_us
      << ", \"wait_p50_us\": " << s.wait_p50_us << "}";
    return o.str();
  };

  SockBenchResult sock_4k = bench_loopback_recv(4096, 20, 100);
  SockBenchResult sock_28k = bench_loopback_recv(28672, 20, 100);

  std::ostringstream js;
  js << std::fixed << std::setprecision(2);
  js << "{\n";
  js << "  \"mode\": \"hop-latency\",\n";
  js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
  js << "  \"metal4_available\": " << (has_mtl4 ? "true" : "false") << ",\n";
  js << "  \"warmup\": " << eff_warmup << ",\n";
  js << "  \"iters\": " << eff_iters << ",\n";
  js << "  \"workloads\": {\n";
  for (size_t wi = 0; wi < workloads.size(); ++wi) {
    const auto& wl = workloads[wi];
    HopStats m3_blk = bench_mtl3(wl, false);
    HopStats m3_spn = bench_mtl3(wl, true);
    HopStats m4_blk = bench_mtl4(wl, false, true);
    HopStats m4_spn = bench_mtl4(wl, true, true);
    HopStats m4_noopt = bench_mtl4(wl, true, false);
    HopStats m4_pre_blk = bench_mtl4_prearmed(wl, false, false);
    HopStats m4_pre_spn = bench_mtl4_prearmed(wl, true, false);
    HopStats m4_pre_ind = bench_mtl4_prearmed(wl, true, true);
    if (wi > 0) js << ",\n";
    js << "    \"" << wl.name << "\": {\n";
    js << "      \"mtl3_blocking\": " << fmt_stats(m3_blk) << ",\n";
    js << "      \"mtl3_spin_status\": " << fmt_stats(m3_spn) << ",\n";
    js << "      \"mtl4_blocking_opts\": " << fmt_stats(m4_blk) << ",\n";
    js << "      \"mtl4_spin_event_opts\": " << fmt_stats(m4_spn) << ",\n";
    js << "      \"mtl4_spin_event_no_opts\": " << fmt_stats(m4_noopt) << ",\n";
    js << "      \"mtl4_prearmed_blocking\": " << fmt_stats(m4_pre_blk) << ",\n";
    js << "      \"mtl4_prearmed_spin\": " << fmt_stats(m4_pre_spn) << ",\n";
    js << "      \"mtl4_prearmed_indirect_verified\": " << fmt_stats(m4_pre_ind) << ",\n";
    js << "      \"delta_mtl4_spin_vs_block_us\": " << (m4_blk.p50_us - m4_spn.p50_us) << ",\n";
    js << "      \"delta_mtl4_noopt_vs_block_us\": " << (m4_blk.p50_us - m4_noopt.p50_us) << ",\n";
    js << "      \"delta_mtl4_prearmed_spin_vs_block_us\": " << (m4_blk.p50_us - m4_pre_spn.p50_us) << ",\n";
    js << "      \"delta_mtl4_prearmed_ind_vs_block_us\": " << (m4_blk.p50_us - m4_pre_ind.p50_us) << "\n";
    js << "    }";
  }
  js << "\n  },\n";
  js << "  \"loopback_socket\": {\n";
  js << "    \"payload_4kb\": {\"split_block_p50_us\": " << sock_4k.split_block_p50_us
     << ", \"coalesced_spin_p50_us\": " << sock_4k.coalesced_spin_p50_us
     << ", \"saved_us\": " << sock_4k.saved_us << "},\n";
  js << "    \"payload_28kb\": {\"split_block_p50_us\": " << sock_28k.split_block_p50_us
     << ", \"coalesced_spin_p50_us\": " << sock_28k.coalesced_spin_p50_us
     << ", \"saved_us\": " << sock_28k.saved_us << "}\n";
  js << "  }\n";
  js << "}";
  if (!write_output(out_path, js.str())) return 1;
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
    std::string config_path;
    std::string dims_spec;
    std::string batches_str = "1,2,4,8,16";
    std::string out_path;
    std::string sweep_log_path;
    int warmup = 3;
    int iters = 11;
    bool explicit_iters = false;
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
#ifndef HYBRIDAFD_VERSION
#define HYBRIDAFD_VERSION "0.0.0-dev"
#endif

      if (arg == "--version" || arg == "-V") {
        std::cout << "hybridafd-tune-metal " << HYBRIDAFD_VERSION << " (proto=v1, target=darwin-arm64)\n";
        return 0;
      }
      if (arg == "--mode") mode = next();
      else if (arg == "--quant") quant_str = next();
      else if (arg == "--baseline") baseline_path = next();
      else if (arg == "--tier1") tier1_path = next();
      else if (arg == "--candidate") candidate_path = next();
      else if (arg == "--tuning") tuning_path = next();
      else if (arg == "--shape") shape_name = next();
      else if (arg == "--config") config_path = next();
      else if (arg == "--dims") dims_spec = next();
      else if (arg == "--batches") batches_str = next();
      else if (arg == "--out") out_path = next();
      else if (arg == "--sweep-log") sweep_log_path = next();
      else if (arg == "--warmup") warmup = std::stoi(next());
      else if (arg == "--iters") { iters = std::stoi(next()); explicit_iters = true; }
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
      else if (arg == "--verify-only") mode = "verify-zero-overhead";
      else if (arg == "--progress-jsonl") g_progress_jsonl = true;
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

    if (mode == "hop-latency") {
      return run_hop_latency_mode(device, queue, gpu_name, warmup, iters, out_path);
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
        if (!write_output(out_path, ej.str())) return 1;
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
      // FP8 (Block-128x128) & Native BF16 positive + specialization + negative controls
      id<MTLLibrary> fp8_base_lib = compile_metal_library(device, default_baseline_path(QuantKind::Fp8), err_c, b_ms);
      id<MTLLibrary> fp8_t1_lib = compile_metal_library(device, default_tier1_path(QuantKind::Fp8), err_c, b_ms);
      id<MTLLibrary> bf16_base_lib = compile_metal_library(device, default_baseline_path(QuantKind::Bf16), err_c, b_ms);
      id<MTLLibrary> bf16_t1_lib = compile_metal_library(device, default_tier1_path(QuantKind::Bf16), err_c, b_ms);
      if (!fp8_base_lib || !fp8_t1_lib || !bf16_base_lib || !bf16_t1_lib) {
        std::cerr << "FP8/BF16 compile failed in verify-controls: " << err_c << "\n";
        return 1;
      }
      id<MTLComputePipelineState> fp8_base_gu = make_pipeline(device, fp8_base_lib, "fp8_gate_up_glu", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> fp8_base_dc = make_pipeline(device, fp8_base_lib, "fp8_down_combine", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> bf16_base_gu = make_pipeline(device, bf16_base_lib, "bf16_gate_up_glu", nullptr, err_c, p_ms_c);
      id<MTLComputePipelineState> bf16_base_dc = make_pipeline(device, bf16_base_lib, "bf16_down_combine", nullptr, err_c, p_ms_c);
      if (!fp8_base_gu || !fp8_base_dc || !bf16_base_gu || !bf16_base_dc) return 1;
      // Non-K_STEP-multiple shapes: FP8 H=1280 (256 tail), I=640 (128 tail); BF16 H=1408 (128 tail), I=640 (128 tail)
      ShapeSpec sp_fp8_ctrl{"fp8_control_tail", 1280u, 640u, 8u, 16u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "control/fp8-tail"};
      TuneWorkspace ws_fp8;
      if (!ws_fp8.init(device, QuantKind::Fp8, sp_fp8_ctrl, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;
      ShapeSpec sp_bf16_ctrl{"bf16_control_tail", 1408u, 640u, 8u, 16u, 8u, false, false, 0u, 0.0f, 1.702f, 1.0f, "control/bf16-tail"};
      TuneWorkspace ws_bf16;
      if (!ws_bf16.init(device, QuantKind::Bf16, sp_bf16_ctrl, {1u}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;
      {
        double cms = 0.0;
        id<MTLComputePipelineState> p_fp8_gu = make_pipeline(device, fp8_t1_lib, "fp8_gate_up_glu", &ctrl_cfg, err_c, cms);
        id<MTLComputePipelineState> p_fp8_dc = make_pipeline(device, fp8_t1_lib, "fp8_down_combine", &ctrl_cfg, err_c, cms);
        id<MTLComputePipelineState> p_bf16_gu = make_pipeline(device, bf16_t1_lib, "bf16_gate_up_glu", &ctrl_cfg, err_c, cms);
        id<MTLComputePipelineState> p_bf16_dc = make_pipeline(device, bf16_t1_lib, "bf16_down_combine", &ctrl_cfg, err_c, cms);
        if (!p_fp8_gu || !p_fp8_dc || !p_bf16_gu || !p_bf16_dc) return 1;
        positives.push_back({"fp8_gate_up_glu", sp_fp8_ctrl.name, ctrl_cfg,
            verify_gate_up_parity(queue, fp8_base_gu, p_fp8_gu, aux_c, ws_fp8, 1u, ctrl_cfg, true)});
        positives.push_back({"fp8_down_combine", sp_fp8_ctrl.name, ctrl_cfg,
            verify_down_combine_parity(queue, fp8_base_gu, fp8_base_dc, p_fp8_dc, aux_c, ws_fp8, 1u, ctrl_cfg, true)});
        positives.push_back({"bf16_gate_up_glu", sp_bf16_ctrl.name, ctrl_cfg,
            verify_gate_up_parity(queue, bf16_base_gu, p_bf16_gu, aux_c, ws_bf16, 1u, ctrl_cfg, true)});
        positives.push_back({"bf16_down_combine", sp_bf16_ctrl.name, ctrl_cfg,
            verify_down_combine_parity(queue, bf16_base_gu, bf16_base_dc, p_bf16_dc, aux_c, ws_bf16, 1u, ctrl_cfg, true)});
        for (const auto& pr : positives) {
          if (!pr.pr.ok || !pr.pr.dispatch_ok || pr.pr.mismatches != 0u || pr.pr.max_ulp != 0u) all_positives_ok = false;
        }
        for (const auto& sc : gu_specs) {
          id<MTLComputePipelineState> pf = make_pipeline(device, fp8_t1_lib, "fp8_gate_up_glu", &sc, err_c, cms);
          id<MTLComputePipelineState> pb = make_pipeline(device, bf16_t1_lib, "bf16_gate_up_glu", &sc, err_c, cms);
          if (!pf || !pb) return 1;
          spec_checks.push_back({"fp8_gate_up_glu", sp_fp8_ctrl.name, sc,
              verify_gate_up_parity(queue, fp8_base_gu, pf, aux_c, ws_fp8, 1u, sc, true)});
          spec_checks.push_back({"bf16_gate_up_glu", sp_bf16_ctrl.name, sc,
              verify_gate_up_parity(queue, bf16_base_gu, pb, aux_c, ws_bf16, 1u, sc, true)});
        }
        for (const auto& sc : dc_specs) {
          id<MTLComputePipelineState> pf = make_pipeline(device, fp8_t1_lib, "fp8_down_combine", &sc, err_c, cms);
          id<MTLComputePipelineState> pb = make_pipeline(device, bf16_t1_lib, "bf16_down_combine", &sc, err_c, cms);
          if (!pf || !pb) return 1;
          spec_checks.push_back({"fp8_down_combine", sp_fp8_ctrl.name, sc,
              verify_down_combine_parity(queue, fp8_base_gu, fp8_base_dc, pf, aux_c, ws_fp8, 1u, sc, true)});
          spec_checks.push_back({"bf16_down_combine", sp_bf16_ctrl.name, sc,
              verify_down_combine_parity(queue, bf16_base_gu, bf16_base_dc, pb, aux_c, ws_bf16, 1u, sc, true)});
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
        int kind; // 0=mxfp4, 1=nvfp4, 2=fp8, 3=bf16
      };
      const std::vector<ControlCase> cases = {
          {"mxfp4_gate_up_glu_bad_scale", "mxfp4", "scale", 0},
          {"mxfp4_gate_up_glu_bad_tail", "mxfp4", "tail", 0},
          {"mxfp4_gate_up_glu_bad_rounding", "mxfp4", "rounding", 0},
          {"nvfp4_up_relu2_narrow_dec_bad_scale", "nvfp4", "scale", 1},
          {"nvfp4_up_relu2_narrow_dec_bad_tail", "nvfp4", "tail", 1},
          {"nvfp4_up_relu2_narrow_dec_bad_rounding", "nvfp4", "rounding", 1},
          {"fp8_gate_up_glu_bad_scale", "fp8", "scale", 2},
          {"fp8_gate_up_glu_bad_tail", "fp8", "tail", 2},
          {"fp8_gate_up_glu_bad_rounding", "fp8", "rounding", 2},
          {"bf16_gate_up_glu_bad_scale", "bf16", "scale", 3},
          {"bf16_gate_up_glu_bad_tail", "bf16", "tail", 3},
          {"bf16_gate_up_glu_bad_rounding", "bf16", "rounding", 3},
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
        ParityResult pr = (cc.kind == 1)
            ? verify_gate_up_parity(queue, nv_base_ptrs_gu, pso, aux_c, ws_nv, 1u, ctrl_cfg, true)
            : (cc.kind == 2)
                ? verify_gate_up_parity(queue, fp8_base_gu, pso, aux_c, ws_fp8, 1u, ctrl_cfg, true)
                : (cc.kind == 3)
                    ? verify_gate_up_parity(queue, bf16_base_gu, pso, aux_c, ws_bf16, 1u, ctrl_cfg, true)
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
      if (!write_output(out_path, js.str())) return 1;
      return overall_ok ? 0 : 1;
    }

    // =========================================================================
    // MODE 7: verify-nax-prefill (Metal 4 NAX MXFP4/NVFP4/MXFP8 Grouped-MoE Prefill
    //         parity vs scalar reference, 0-ULP chunk-invariance, Ergo RMSNorm, & speedup)
    // =========================================================================
    if (mode == "verify-nax-prefill") {
      struct TileSpecHost {
        uint32_t expert;
        uint32_t offset;
        uint32_t count;
        uint32_t pad;
      };
      struct NaxCase {
        std::string name;
        QuantKind quant;
        ShapeSpec shape;
        bool contig;
        bool test_ergo_rmsnorm;
      };
      const std::vector<NaxCase> cases = {
          {"mxfp4_contig_dsv41", QuantKind::Mxfp4,
           {"dsv41_nax", 2048u, 1024u, 6u, 16u, 8u, false, false, 1u, 10.0f, 1.702f, 1.0f, "deepseek-ai/DeepSeek-V4.1"},
           true, false},
          {"mxfp4_ptrs_ergo", QuantKind::Mxfp4,
           {"ergo_nax", 2048u, 1024u, 8u, 16u, 8u, true, true, 3u, 0.0f, 1.702f, 1.0f, "amazon/ergo-1.1t"},
           false, true},
          {"nvfp4_ptrs_minimax", QuantKind::Nvfp4,
           {"minimax_nax", 2048u, 1024u, 4u, 16u, 8u, true, false, 2u, 7.0f, 1.702f, 2.0f, "nvidia/MiniMax-M3-NVFP4"},
           false, false},
          {"nvfp4_ptrs_nemotron", QuantKind::Nvfp4,
           {"nemotron_nax", 1024u, 2688u, 8u, 16u, 8u, true, true, 3u, 0.0f, 1.702f, 1.0f, "nvidia/Nemotron-3-Super"},
           false, false},
          {"nvfp4_ptrs_inkling2", QuantKind::Nvfp4,
           {"inkling2_nvfp4_nax", 2304u, 1152u, 8u, 16u, 8u, true, false, 4u, 4.0f, 25.0f, 1.0f, "inkling2/nvfp4"},
           false, false},
          {"mxfp8_ptrs_inkling2", QuantKind::Mxfp8,
           {"inkling2_mxfp8_nax", 2304u, 1152u, 8u, 16u, 8u, true, false, 4u, 4.0f, 25.0f, 1.0f, "inkling2/mxfp8"},
           false, false},
          {"mxfp8_ptrs_ragged_tail", QuantKind::Mxfp8,
           {"ragged_mxfp8_nax", 1344u, 1344u, 8u, 16u, 8u, true, false, 4u, 4.0f, 25.0f, 2.0f, "control/ragged-tail"},
           false, false},
      };

      std::string nerr;
      double cms_mx = 0.0, cms_nv = 0.0, cms_m8 = 0.0;
      id<MTLLibrary> lib_mx = compile_metal_library_nax(device, default_tier1_path(QuantKind::Mxfp4), nerr, cms_mx);
      id<MTLLibrary> lib_nv = lib_mx ? compile_metal_library_nax(device, default_tier1_path(QuantKind::Nvfp4), nerr, cms_nv) : nil;
      id<MTLLibrary> lib_m8 = lib_nv ? compile_metal_library_nax(device, default_tier1_path(QuantKind::Mxfp8), nerr, cms_m8) : nil;
      if (!lib_mx || !lib_nv || !lib_m8) {
        std::ostringstream ej;
        ej << "{\"mode\": \"verify-nax-prefill\", \"ok\": false, \"error\": \"" << json_escape(nerr) << "\"}";
        if (!write_output(out_path, ej.str())) return 1;
        return 1;
      }

      auto build_tiles = [](const uint32_t* ids, uint32_t M, uint32_t tk, uint32_t E, uint32_t max_tile_m,
                            std::vector<TileSpecHost>& tiles,
                            std::vector<uint32_t>& sorted_slots) {
        std::vector<std::vector<uint32_t>> by_e(E);
        for (uint32_t r = 0; r < M; ++r) {
          for (uint32_t k = 0; k < tk; ++k) {
            uint32_t slot = r * tk + k;
            uint32_t e = ids[slot];
            if (e < E) by_e[e].push_back(slot);
          }
        }
        tiles.clear();
        sorted_slots.clear();
        for (uint32_t e = 0; e < E; ++e) {
          const auto& v = by_e[e];
          uint32_t base_off = static_cast<uint32_t>(sorted_slots.size());
          for (uint32_t s : v) sorted_slots.push_back(s);
          uint32_t rem = static_cast<uint32_t>(v.size());
          uint32_t cur = 0u;
          while (rem > 0u) {
            uint32_t chunk = std::min(rem, max_tile_m);
            tiles.push_back({e, base_off + cur, chunk, 0u});
            cur += chunk;
            rem -= chunk;
          }
        }
      };

      bool all_ok = true;
      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"verify-nax-prefill\",\n";
      js << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
      js << "  \"compile_ms\": {\"mxfp4\": " << cms_mx << ", \"nvfp4\": " << cms_nv << ", \"mxfp8\": " << cms_m8 << "},\n";
      js << "  \"cases\": [\n";

      for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& tc = cases[ci];
        id<MTLLibrary> lib = (tc.quant == QuantKind::Mxfp4) ? lib_mx :
                             ((tc.quant == QuantKind::Nvfp4) ? lib_nv : lib_m8);
        const uint32_t M_full = (tc.name == "mxfp8_ptrs_ragged_tail") ? 78u : 128u;
        const uint32_t M_bench = 256u;
        TuneWorkspace ws;
        if (!ws.init(device, tc.quant, tc.shape, {M_full, M_bench}, TuneWorkspace::MAX_FOOTPRINT_BYTES, 0u)) return 1;
        const ShapeSpec& sp = ws.shape;
        const uint32_t H = sp.hidden, I = sp.inter, TK = sp.topk, E = sp.num_experts;

        double pms = 0.0;
        const std::string qname = quant_short_name(tc.quant);
        std::string nax_gu_fn = tc.contig ? "mxfp4_contig_gate_up_glu_nax_prefill" : (qname + "_gate_up_glu_nax_prefill");
        std::string nax_dn_fn = tc.contig ? "mxfp4_contig_down_proj_nax_prefill" : (qname + "_down_proj_nax_prefill");
        std::string ref_gu_fn = tc.contig ? "mxfp4_gate_up_glu" : (qname + "_gate_up_glu_ptrs_grouped");
        std::string ref_dn_fn = tc.contig ? "mxfp4_down_combine" : (qname + "_down_proj_ptrs_grouped");
        std::string mma_gu_fn = tc.contig ? "" : (qname + "_gate_up_glu_mma_prefill");
        std::string mma_dn_fn = tc.contig ? "" : (qname + "_down_proj_mma_prefill");

        id<MTLComputePipelineState> p_nax_gu = make_pipeline(device, lib, nax_gu_fn, nullptr, nerr, pms);
        id<MTLComputePipelineState> p_nax_dn = make_pipeline(device, lib, nax_dn_fn, nullptr, nerr, pms);
        Tier1Config def_gu = default_cfg_for(tc.quant, "gate_up_glu");
        Tier1Config def_dc = default_cfg_for(tc.quant, "down_combine");
        id<MTLComputePipelineState> p_ref_gu = tc.contig
            ? make_pipeline(device, lib, ref_gu_fn, &def_gu, nerr, pms, -1, static_cast<int>(sp.act_mode), sp.act_limit)
            : make_pipeline(device, lib, ref_gu_fn, nullptr, nerr, pms);
        id<MTLComputePipelineState> p_ref_dn = tc.contig
            ? make_pipeline(device, lib, ref_dn_fn, &def_dc, nerr, pms)
            : make_pipeline(device, lib, ref_dn_fn, nullptr, nerr, pms);
        id<MTLComputePipelineState> p_comb = make_pipeline(device, lib, "fp4_weighted_combine", nullptr, nerr, pms);
        id<MTLComputePipelineState> p_mma_gu = mma_gu_fn.empty() ? nil : make_pipeline(device, lib, mma_gu_fn, nullptr, nerr, pms);
        id<MTLComputePipelineState> p_mma_dn = mma_dn_fn.empty() ? nil : make_pipeline(device, lib, mma_dn_fn, nullptr, nerr, pms);
        id<MTLComputePipelineState> p_rms_rstd = tc.test_ergo_rmsnorm ? make_pipeline(device, lib, "fp4_rmsnorm_slot_rstd", nullptr, nerr, pms) : nil;
        id<MTLComputePipelineState> p_rms_comb = tc.test_ergo_rmsnorm ? make_pipeline(device, lib, "fp4_rmsnorm_apply_combine", nullptr, nerr, pms) : nil;
        if (!p_nax_gu || !p_nax_dn || !p_ref_gu || !p_ref_dn || !p_comb) {
          std::cerr << "verify-nax-prefill pipeline build failed for " << tc.name << ": " << nerr << "\n";
          return 1;
        }

        const size_t max_slots = size_t(M_bench) * TK;
        id<MTLBuffer> buf_tiles = [device newBufferWithLength:std::max<size_t>((max_slots + E) * sizeof(TileSpecHost), 256) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_slots = [device newBufferWithLength:max_slots * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_down_ref = [device newBufferWithLength:max_slots * H * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_down_nax = [device newBufferWithLength:max_slots * H * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_act_chunk = [device newBufferWithLength:max_slots * I * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y_chunk = [device newBufferWithLength:size_t(M_bench) * H * 2 options:MTLResourceStorageModeShared];

        auto run_nax_dispatch = [&](uint32_t M, id<MTLBuffer> ids_buf, id<MTLBuffer> x_buf, size_t x_off,
                                    id<MTLBuffer> act_buf, id<MTLBuffer> down_buf, id<MTLBuffer> y_buf,
                                    size_t y_off, size_t wts_off, bool use_mma, bool use_scalar) -> double {
          std::vector<TileSpecHost> tiles;
          std::vector<uint32_t> sslots;
          const uint32_t* ids_ptr = reinterpret_cast<const uint32_t*>([ids_buf contents]);
          const uint32_t tile_cap = use_scalar ? 8u : (use_mma ? 16u : 64u);
          build_tiles(ids_ptr, M, TK, E, tile_cap, tiles, sslots);
          if (tiles.empty()) return 0.0;
          std::memcpy([buf_tiles contents], tiles.data(), tiles.size() * sizeof(TileSpecHost));
          std::memcpy([buf_slots contents], sslots.data(), sslots.size() * 4);
          GroupedArgs ga = make_grouped_args(sp, 0u, E, M);
          ga.n_tiles = static_cast<uint32_t>(tiles.size());

          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!tc.contig) fp4_ptrs_use_resources(enc, ws);
            if (use_scalar) {
              if (tc.contig) {
                FusedArgs fa = make_fused_args(tc.quant, sp, 0u, E, M);
                [enc setComputePipelineState:p_ref_gu];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:ws.wg offset:0 atIndex:1];
                [enc setBuffer:ws.sg offset:0 atIndex:2];
                [enc setBuffer:ws.wu offset:0 atIndex:3];
                [enc setBuffer:ws.su offset:0 atIndex:4];
                [enc setBuffer:ids_buf offset:0 atIndex:5];
                [enc setBuffer:act_buf offset:0 atIndex:6];
                [enc setBytes:&fa length:sizeof(fa) atIndex:7];
                [enc setThreadgroupMemoryLength:16u atIndex:0];
                uint32_t rptg = def_gu.sg_per_tg * def_gu.rps;
                [enc dispatchThreadgroups:MTLSizeMake((I + rptg - 1u) / rptg, M * TK, 1)
                    threadsPerThreadgroup:MTLSizeMake(def_gu.sg_per_tg * 32u, 1, 1)];
                [enc setComputePipelineState:p_ref_dn];
                [enc setBuffer:act_buf offset:0 atIndex:0];
                [enc setBuffer:ws.wd offset:0 atIndex:1];
                [enc setBuffer:ws.sd offset:0 atIndex:2];
                [enc setBuffer:ids_buf offset:0 atIndex:3];
                [enc setBuffer:ws.wts offset:wts_off atIndex:4];
                [enc setBuffer:y_buf offset:y_off atIndex:5];
                [enc setBytes:&fa length:sizeof(fa) atIndex:6];
                size_t tg_dc = std::max<size_t>(16u, ((size_t(TK) * (def_dc.rps + 1u) * 4u) + 15u) & ~size_t(15u));
                [enc setThreadgroupMemoryLength:tg_dc atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((H + def_dc.rps - 1u) / def_dc.rps, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(def_dc.sg_per_tg * 32u, 1, 1)];
              } else {
                const uint32_t dn_cols = (tc.quant == QuantKind::Mxfp8) ? 4u : 8u;
                [enc setComputePipelineState:p_ref_gu];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
                [enc setBuffer:buf_tiles offset:0 atIndex:2];
                [enc setBuffer:buf_slots offset:0 atIndex:3];
                [enc setBuffer:act_buf offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((I + 3u) / 4u, ga.n_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_ref_dn];
                [enc setBuffer:act_buf offset:0 atIndex:0];
                [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
                [enc setBuffer:buf_tiles offset:0 atIndex:2];
                [enc setBuffer:buf_slots offset:0 atIndex:3];
                [enc setBuffer:down_buf offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((H + dn_cols - 1u) / dn_cols, ga.n_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              }
            } else if (use_mma && p_mma_gu && p_mma_dn) {
              [enc setComputePipelineState:p_mma_gu];
              [enc setBuffer:x_buf offset:x_off atIndex:0];
              [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
              [enc setBuffer:buf_tiles offset:0 atIndex:2];
              [enc setBuffer:buf_slots offset:0 atIndex:3];
              [enc setBuffer:act_buf offset:0 atIndex:4];
              [enc setBytes:&ga length:sizeof(ga) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, ga.n_tiles, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              [enc setComputePipelineState:p_mma_dn];
              [enc setBuffer:act_buf offset:0 atIndex:0];
              [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
              [enc setBuffer:buf_tiles offset:0 atIndex:2];
              [enc setBuffer:buf_slots offset:0 atIndex:3];
              [enc setBuffer:down_buf offset:0 atIndex:4];
              [enc setBytes:&ga length:sizeof(ga) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, ga.n_tiles, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              // NAX path (BM=64, BN_GU=64, BN_DN=128, TG=256)
              [enc setComputePipelineState:p_nax_gu];
              if (tc.contig) {
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:ws.wg offset:0 atIndex:1];
                [enc setBuffer:ws.sg offset:0 atIndex:2];
                [enc setBuffer:ws.wu offset:0 atIndex:3];
                [enc setBuffer:ws.su offset:0 atIndex:4];
                [enc setBuffer:buf_tiles offset:0 atIndex:5];
                [enc setBuffer:buf_slots offset:0 atIndex:6];
                [enc setBuffer:act_buf offset:0 atIndex:7];
                [enc setBytes:&ga length:sizeof(ga) atIndex:8];
              } else {
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
                [enc setBuffer:buf_tiles offset:0 atIndex:2];
                [enc setBuffer:buf_slots offset:0 atIndex:3];
                [enc setBuffer:act_buf offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
              }
              [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, ga.n_tiles, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

              [enc setComputePipelineState:p_nax_dn];
              if (tc.contig) {
                [enc setBuffer:act_buf offset:0 atIndex:0];
                [enc setBuffer:ws.wd offset:0 atIndex:1];
                [enc setBuffer:ws.sd offset:0 atIndex:2];
                [enc setBuffer:buf_tiles offset:0 atIndex:3];
                [enc setBuffer:buf_slots offset:0 atIndex:4];
                [enc setBuffer:down_buf offset:0 atIndex:5];
                [enc setBytes:&ga length:sizeof(ga) atIndex:6];
              } else {
                [enc setBuffer:act_buf offset:0 atIndex:0];
                [enc setBuffer:ws.fp4_ptrs offset:0 atIndex:1];
                [enc setBuffer:buf_tiles offset:0 atIndex:2];
                [enc setBuffer:buf_slots offset:0 atIndex:3];
                [enc setBuffer:down_buf offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
              }
              [enc dispatchThreadgroups:MTLSizeMake((H + 127u) / 128u, ga.n_tiles, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (!(use_scalar && tc.contig)) {
              FusedArgs fa_comb = make_fused_args(tc.quant, sp, 0u, E, M);
              fa_comb.scale_d = sp.routed_scale;
              [enc setComputePipelineState:p_comb];
              [enc setBuffer:down_buf offset:0 atIndex:0];
              [enc setBuffer:ids_buf offset:0 atIndex:1];
              [enc setBuffer:ws.wts offset:wts_off atIndex:2];
              [enc setBuffer:y_buf offset:y_off atIndex:3];
              [enc setBytes:&fa_comb length:sizeof(fa_comb) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((H + 255u) / 256u, M, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
          }
        };

        // 1. Parity: NAX vs exact scalar reference at M = 128
        id<MTLBuffer> ids_full = ws.ids_by_batch.at(M_full)[0];
        double ref_t = run_nax_dispatch(M_full, ids_full, ws.x, 0, ws.act_ref, buf_down_ref, ws.y_ref, 0, 0, false, true);
        double nax_t = run_nax_dispatch(M_full, ids_full, ws.x, 0, ws.act_cand, buf_down_nax, ws.y_cand, 0, 0, false, false);
        ParityResult pr_act = compare_16bit(
            reinterpret_cast<const uint16_t*>([ws.act_ref contents]),
            reinterpret_cast<const uint16_t*>([ws.act_cand contents]),
            uint64_t(M_full) * TK * I, false);
        ParityResult pr_y = compare_16bit(
            reinterpret_cast<const uint16_t*>([ws.y_ref contents]),
            reinterpret_cast<const uint16_t*>([ws.y_cand contents]),
            uint64_t(M_full) * H, false);
        // Compute relative L2 error on ACT and cosine similarity + relative L2 error on Y
        double act_diff_sq = 0.0, act_ref_sq = 0.0;
        const uint16_t* ar = reinterpret_cast<const uint16_t*>([ws.act_ref contents]);
        const uint16_t* ag = reinterpret_cast<const uint16_t*>([ws.act_cand contents]);
        for (size_t i = 0; i < size_t(M_full) * TK * I; ++i) {
          double a = bf16_to_float(ar[i]);
          double b = bf16_to_float(ag[i]);
          act_diff_sq += (a - b) * (a - b);
          act_ref_sq += a * a;
        }
        double act_rel_l2 = (act_ref_sq > 1e-6) ? std::sqrt(act_diff_sq / act_ref_sq) : 1.0;

        double dot_yy = 0.0, n_ref = 0.0, n_got = 0.0, diff_sq = 0.0;
        const uint16_t* yr = reinterpret_cast<const uint16_t*>([ws.y_ref contents]);
        const uint16_t* yg = reinterpret_cast<const uint16_t*>([ws.y_cand contents]);
        for (size_t i = 0; i < size_t(M_full) * H; ++i) {
          double a = bf16_to_float(yr[i]);
          double b = bf16_to_float(yg[i]);
          double d = a - b;
          dot_yy += a * b;
          n_ref += a * a;
          n_got += b * b;
          diff_sq += d * d;
        }
        double cos_sim = (n_ref > 1e-6 && n_got > 1e-6) ? (dot_yy / (std::sqrt(n_ref) * std::sqrt(n_got))) : 0.0;
        double rel_l2 = (n_ref > 1e-6) ? std::sqrt(diff_sq / n_ref) : 1.0;

        // 2. 0-ULP Chunk Invariance: M=128 single pass vs two M=64 chunks (must be 0 mismatches, 0 ULP!)
        const uint32_t M_half = M_full / 2u;
        id<MTLBuffer> ids_c0 = [device newBufferWithLength:size_t(M_half) * TK * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ids_c1 = [device newBufferWithLength:size_t(M_half) * TK * 4 options:MTLResourceStorageModeShared];
        const uint32_t* ids_full_p = reinterpret_cast<const uint32_t*>([ids_full contents]);
        std::memcpy([ids_c0 contents], ids_full_p, size_t(M_half) * TK * 4);
        std::memcpy([ids_c1 contents], ids_full_p + size_t(M_half) * TK, size_t(M_half) * TK * 4);
        id<MTLBuffer> buf_down_chunk = [device newBufferWithLength:max_slots * H * 2 options:MTLResourceStorageModeShared];
        (void)run_nax_dispatch(M_half, ids_c0, ws.x, 0, buf_act_chunk, buf_down_chunk, buf_y_chunk, 0, 0, false, false);
        (void)run_nax_dispatch(M_half, ids_c1, ws.x, size_t(M_half) * H * 2, buf_act_chunk, buf_down_chunk, buf_y_chunk,
                               size_t(M_half) * H * 2, size_t(M_half) * TK * 4, false, false);
        ParityResult pr_chunk = compare_16bit(
            reinterpret_cast<const uint16_t*>([ws.y_cand contents]),
            reinterpret_cast<const uint16_t*>([buf_y_chunk contents]),
            uint64_t(M_full) * H, false);

        // 3. Optional Ergo RMSNorm + combine parity check against host FP32 reference
        bool rms_ok = true;
        uint32_t rms_max_ulp = 0u;
        if (tc.test_ergo_rmsnorm && p_rms_rstd && p_rms_comb) {
          id<MTLBuffer> buf_rstd = [device newBufferWithLength:size_t(M_full) * TK * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> buf_nw = [device newBufferWithLength:size_t(E) * H * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> buf_y_rms = [device newBufferWithLength:size_t(M_full) * H * 2 options:MTLResourceStorageModeShared];
          float* nwp = reinterpret_cast<float*>([buf_nw contents]);
          for (size_t i = 0; i < size_t(E) * H; ++i) nwp[i] = 0.85f + 0.3f * static_cast<float>(i % 13u) / 13.0f;
          const float eps = 1e-6f;
          FusedArgs fa_rms = make_fused_args(tc.quant, sp, 0u, E, M_full);
          @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rms_rstd];
            [enc setBuffer:buf_down_nax offset:0 atIndex:0];
            [enc setBuffer:ids_full offset:0 atIndex:1];
            [enc setBuffer:buf_rstd offset:0 atIndex:2];
            [enc setBytes:&fa_rms length:sizeof(fa_rms) atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, M_full * TK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_rms_comb];
            [enc setBuffer:buf_down_nax offset:0 atIndex:0];
            [enc setBuffer:buf_nw offset:0 atIndex:1];
            [enc setBuffer:buf_rstd offset:0 atIndex:2];
            [enc setBuffer:ids_full offset:0 atIndex:3];
            [enc setBuffer:ws.wts offset:0 atIndex:4];
            [enc setBuffer:buf_y_rms offset:0 atIndex:5];
            [enc setBytes:&fa_rms length:sizeof(fa_rms) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((H + 255u) / 256u, M_full, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
          }
          // Host reference
          std::vector<uint16_t> host_y(size_t(M_full) * H);
          const uint16_t* dp = reinterpret_cast<const uint16_t*>([buf_down_nax contents]);
          const float* wp = reinterpret_cast<const float*>([ws.wts contents]);
          for (uint32_t r = 0; r < M_full; ++r) {
            std::vector<float> rstds(TK, 0.0f);
            for (uint32_t k = 0; k < TK; ++k) {
              uint32_t slot = r * TK + k;
              double ss = 0.0;
              for (uint32_t h = 0; h < H; ++h) {
                double v = bf16_to_float(dp[size_t(slot) * H + h]);
                ss += v * v;
              }
              rstds[k] = 1.0f / std::sqrt(static_cast<float>(ss / double(H)) + eps);
            }
            for (uint32_t h = 0; h < H; ++h) {
              float acc = 0.0f;
              for (uint32_t k = 0; k < TK; ++k) {
                uint32_t slot = r * TK + k;
                uint32_t e = ids_full_p[slot];
                float v = bf16_to_float(float_to_bf16_rne(bf16_to_float(dp[size_t(slot) * H + h]) * rstds[k] * nwp[size_t(e) * H + h]));
                acc = std::fma(wp[slot], v, acc);
              }
              host_y[size_t(r) * H + h] = float_to_bf16_rne(acc * fa_rms.scale_d);
            }
          }
          ParityResult pr_rms = compare_16bit(host_y.data(), reinterpret_cast<const uint16_t*>([buf_y_rms contents]),
                                              uint64_t(M_full) * H, false);
          double r_diff = 0.0, r_norm = 0.0;
          const uint16_t* yrms = reinterpret_cast<const uint16_t*>([buf_y_rms contents]);
          for (size_t i = 0; i < size_t(M_full) * H; ++i) {
            double a = bf16_to_float(host_y[i]);
            double b = bf16_to_float(yrms[i]);
            r_diff += (a - b) * (a - b);
            r_norm += a * a;
          }
          double rms_rel_l2 = (r_norm > 1e-6) ? std::sqrt(r_diff / r_norm) : 1.0;
          rms_max_ulp = pr_rms.max_ulp;
          rms_ok = (pr_rms.max_ulp <= 4u && rms_rel_l2 <= 0.001);
        }

        // 4. Speedup benchmark at M_bench = 256 (median of 7 runs after 3 warmups)
        id<MTLBuffer> ids_b = ws.ids_by_batch.at(M_bench)[0];
        auto median_us = [&](bool use_mma, bool use_scalar) -> double {
          std::vector<double> ts;
          for (int w = 0; w < 3; ++w)
            (void)run_nax_dispatch(M_bench, ids_b, ws.x, 0, ws.act_cand, buf_down_nax, ws.y_cand, 0, 0, use_mma, use_scalar);
          for (int it = 0; it < 7; ++it)
            ts.push_back(run_nax_dispatch(M_bench, ids_b, ws.x, 0, ws.act_cand, buf_down_nax, ws.y_cand, 0, 0, use_mma, use_scalar));
          std::sort(ts.begin(), ts.end());
          return ts[ts.size() / 2];
        };
        double us_nax = median_us(false, false);
        double us_scalar = median_us(false, true);
        double us_mma = (!tc.contig && p_mma_gu && p_mma_dn) ? median_us(true, false) : 0.0;
        double sp_scalar = (us_nax > 0.0) ? (us_scalar / us_nax) : 0.0;
        double sp_mma = (us_nax > 0.0 && us_mma > 0.0) ? (us_mma / us_nax) : 0.0;

        bool case_ok = (ref_t > 0.0 && nax_t > 0.0 && cos_sim >= 0.9999 &&
                        act_rel_l2 <= 0.005 && rel_l2 <= 0.005 && pr_chunk.ok && rms_ok);
        if (!case_ok) all_ok = false;

        if (ci > 0) js << ",\n";
        js << "    {"
           << "\"name\": \"" << tc.name << "\""
           << ", \"quant\": \"" << qname << "\""
           << ", \"ok\": " << (case_ok ? "true" : "false")
           << ", \"act_rel_l2\": " << act_rel_l2
           << ", \"y_cosine\": " << cos_sim
           << ", \"y_rel_l2\": " << rel_l2
           << ", \"y_max_abs_diff\": " << pr_y.max_abs_diff
           << ", \"chunk_invariance_mismatches\": " << pr_chunk.mismatches
           << ", \"chunk_invariance_ok\": " << (pr_chunk.ok ? "true" : "false")
           << ", \"ergo_rmsnorm_ok\": " << (rms_ok ? "true" : "false")
           << ", \"ergo_rmsnorm_max_ulp\": " << rms_max_ulp
           << ", \"m256_nax_us\": " << us_nax
           << ", \"m256_mma_us\": " << us_mma
           << ", \"m256_scalar_us\": " << us_scalar
           << ", \"speedup_vs_mma\": " << sp_mma
           << ", \"speedup_vs_scalar\": " << sp_scalar
           << "}";
      }
      js << "\n  ],\n";
      js << "  \"ok\": " << (all_ok ? "true" : "false") << "\n";
      js << "}";
      if (!write_output(out_path, js.str())) return 1;
      return all_ok ? 0 : 1;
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
    if (!aux.init(device, err)) {
      std::cerr << "Aux pipeline creation failed: " << err << "\n";
      return 1;
    }

    const std::vector<uint32_t> batches = parse_batches(batches_str);

    auto resolve_shape = [&](const std::string& fallback_name) -> ShapeSpec {
      if (!config_path.empty()) return parse_config_json_shape(quant, config_path);
      if (!dims_spec.empty()) return parse_dims_shape(quant, dims_spec);
      return get_shape(quant, fallback_name);
    };

    // =========================================================================
    // MODE 1: verify-zero-overhead
    // =========================================================================
    if (mode == "verify-zero-overhead") {
      ShapeSpec sp = resolve_shape(shape_name);
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, TuneWorkspace::MAX_FOOTPRINT_BYTES, align_offset)) return 1;
      sp = ws.shape;

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed (" << tier1_path << "): " << err << "\n";
        return 1;
      }

      const Tier1Config def_gu = default_cfg_for_shape(quant, sp, "gate_up_glu");
      const Tier1Config def_dc = default_cfg_for_shape(quant, sp, "down_combine");
      const bool eff_ptrs = (is_fp4_or_fp8_or_bf16(quant) && sp.use_ptrs);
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
      emit_prog_phase(quant_schema_tag(quant), "gate_up_glu", 1u, 2u, gu_pso_ms);
      id<MTLComputePipelineState> t1_dc_pipe = make_pipeline(device, t1_lib, kernel_fn_name_for_shape(quant, sp, "down_combine"), &def_dc, err, dc_pso_ms);
      emit_prog_phase(quant_schema_tag(quant), "down_combine", 2u, 2u, dc_pso_ms);
      if (!t1_gu_pipe || !t1_dc_pipe) {
        std::cerr << "Autotuned default pipeline failed: " << err << "\n";
        return 1;
      }

      const double warmup_cv_pct = run_gpu_warmup(queue, mem_copy_pipe, eff_base_gu, aux, ws, eff_ptrs);

      double mem_us = 0.0, mem_cv_pct = 0.0, mem_cb_ms = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_all, sp.num_experts, mem_us, &mem_cv_pct, &mem_cb_ms);
      if (dram_floor_gbps <= 0.0) {
        std::cerr << "ERROR: DRAM floor measurement failed closed in verify-zero-overhead\n";
        return 1;
      }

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
      js << "  \"memcpy_floor_cv_pct\": " << mem_cv_pct << ",\n";
      js << "  \"memcpy_floor_cb_ms\": " << mem_cb_ms << ",\n";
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
          emit_prog_done(quant_schema_tag(quant), op + " b" + std::to_string(B), def_cfg.key(), -overhead_pct, pr.ok && pr.max_ulp == 0u);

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
      if (!write_output(out_path, js.str())) return 1;
      return all_ok ? 0 : 1;
    }

    // =========================================================================
    // MODE 2: tune
    // =========================================================================
    if (mode == "tune") {
      ShapeSpec sp = resolve_shape(shape_name);
      const uint32_t orig_num_experts = sp.num_experts;
      uint64_t fp_cap = TuneWorkspace::MAX_FOOTPRINT_BYTES;
      if (pool_experts_override > 0) {
        sp.num_experts = pool_experts_override;
        fp_cap = 4096ULL * 1024ULL * 1024ULL;
      }
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, fp_cap, align_offset)) return 1;
      sp = ws.shape;
      (void)orig_num_experts;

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
      const bool eff_ptrs = (is_fp4_or_fp8_or_bf16(quant) && sp.use_ptrs);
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

      double mem_full_us = 0.0, mem_full_cv_pct = 0.0, mem_full_cb_ms = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_all, sp.num_experts, mem_full_us, &mem_full_cv_pct, &mem_full_cb_ms);
      if (dram_floor_gbps <= 0.0) {
        std::cerr << "ERROR: DRAM floor measurement failed closed in tune mode\n";
        return 1;
      }

      std::map<std::pair<std::string, uint32_t>, BenchMetrics> base_metrics;
      std::map<uint32_t, double> batch_memcpy_gbps;
      for (uint32_t B : batches) {
        double bus = 0.0;
        double bg = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_ids_by_batch.at(B), ws.uniq_by_batch.at(B), bus);
        if (bg <= 0.0) {
          std::cerr << "ERROR: Batch DRAM floor measurement failed closed for B=" << B << "\n";
          return 1;
        }
        batch_memcpy_gbps[B] = bg;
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
        for (size_t gi = 0; gi < grid.size(); ++gi) {
          const auto& cfg = grid[gi];
          double cms = 0.0;
          std::string perr;
          id<MTLComputePipelineState> pso = make_pipeline(device, t1_lib, fn, &cfg, perr, cms, ec4, ec5, ec6);
          emit_prog_phase(quant_schema_tag(quant), op, gi + 1u, grid.size(), cms);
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
          const int gate_wins = static_cast<int>(std::ceil(11.0 * static_cast<double>(interleaved_rounds) / 15.0));
          size_t def_fi = M;
          for (size_t fi = 0; fi < M; ++fi) {
            if (t_cands[fi].cfg == def_cfg) { def_fi = fi; break; }
          }
          for (int r = 0; r < interleaved_rounds; ++r) {
            const uint32_t ridx = static_cast<uint32_t>(r) % n_rots;
            const size_t shift = static_cast<size_t>(r / 2) % M;
            const bool rev = ((r % 2) == 1);
            for (size_t j = 0; j < M; ++j) {
              const size_t fi = rev ? ((shift + (M - 1u - j)) % M) : ((shift + j) % M);
              const auto& cc = compiled[finalists[fi].compiled_idx];
              if (need_slc_flush) {
                (void)enqueue_slc_flush_async(queue, mem_copy_pipe, aux, ws, op == "down_combine", 0.75);
              } else {
                aux.enqueue_keephot_async(queue, 0.75);
              }
              double dt = (op == "gate_up_glu")
                  ? dispatch_gate_up_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_cand, args, cc.cfg, true)
                  : dispatch_down_combine_burst(queue, cc.pipe, aux, ws, B, ridx, n_rots, n_inner, ws.act_ref, ws.y_cand, args, cc.cfg, true);
              t_cands[fi].round_us.push_back(dt > 0.0 ? dt : 0.0);
            }
            if (g_progress_jsonl) {
              size_t lead_fi = (def_fi == 0 && M > 1) ? 1u : 0u;
              double lead_sum = 1e30;
              for (size_t fi = 0; fi < M; ++fi) {
                if (M > 1 && fi == def_fi) continue;
                double s = std::accumulate(t_cands[fi].round_us.begin(), t_cands[fi].round_us.end(), 0.0);
                if (s < lead_sum) { lead_sum = s; lead_fi = fi; }
              }
              double inc_r = (def_fi < M) ? t_cands[def_fi].round_us[r] : bbase.median_us;
              double cand_r = t_cands[lead_fi].round_us[r];
              double dpct = (inc_r > 0.0) ? ((inc_r - cand_r) / inc_r * 100.0) : 0.0;
              const char* oc = (std::abs(dpct) <= hysteresis_pct) ? "floor" : (cand_r < inc_r ? "win" : "loss");
              int wcnt = 0;
              for (int k = 0; k <= r; ++k) {
                double ik = (def_fi < M) ? t_cands[def_fi].round_us[k] : bbase.median_us;
                if (t_cands[lead_fi].round_us[k] < ik) ++wcnt;
              }
              emit_prog_abba(quant_schema_tag(quant), op + " b" + std::to_string(B), t_cands[lead_fi].cfg.key(),
                             r + 1, interleaved_rounds, inc_r, cand_r, oc, wcnt, gate_wins);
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
          emit_prog_done(quant_schema_tag(quant), op + " b" + std::to_string(B), best.cfg.key(),
                         (best.metrics.speedup_vs_baseline - 1.0) * 100.0, best.parity.ok && best.parity.max_ulp == 0u);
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
      js << "  \"memcpy_floor_cv_pct\": " << mem_full_cv_pct << ",\n";
      js << "  \"memcpy_floor_cb_ms\": " << mem_full_cb_ms << ",\n";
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
          js << "      \"op\": \"" << op << "\", \"batch\": " << B
             << ", \"n_uniq\": " << mb.n_uniq
             << ", \"pairs\": " << (B * sp.topk) << ",\n";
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
             << ", \"tie_break_reason\": \"" << json_escape(w.tie_break_reason) << "\"}\n";
          js << "    }";
        }
      }
      js << "\n  ]\n";
      js << "}";
      if (!write_output(out_path, js.str())) return 1;

      if (!sweep_log_path.empty()) {
        std::ostringstream sl;
        sl << std::fixed << std::setprecision(4);
        sl << "{\n";
        sl << "  \"schema\": \"hybridafd.tuning_sweep_log.v1\",\n";
        sl << "  \"mode\": \"tune\",\n";
        sl << "  \"quant\": \"" << quant_schema_tag(quant) << "\",\n";
        sl << "  \"shape\": \"" << sp.name << "\",\n";
        sl << "  \"gpu\": \"" << json_escape(gpu_name) << "\",\n";
        sl << "  \"shader_sha256\": \"" << shader_sha256 << "\",\n";
        sl << "  \"results\": [\n";
        bool first_sl = true;
        for (uint32_t B : batches) {
          for (const std::string& op : {std::string("gate_up_glu"), std::string("down_combine")}) {
            const Winner& w = winners.at({op, B});
            if (!first_sl) sl << ",\n";
            first_sl = false;
            sl << "    {\"op\": \"" << op << "\", \"batch\": " << B
               << ", \"tuned_cfg\": " << cfg_to_json(w.cfg)
               << ", \"candidates\": [";
            for (size_t ci = 0; ci < w.candidates.size(); ++ci) {
              const auto& ct = w.candidates[ci];
              if (ci > 0) sl << ", ";
              sl << "{\"sg_per_tg\": " << ct.cfg.sg_per_tg
                 << ", \"rps\": " << ct.cfg.rps
                 << ", \"k_unroll\": " << ct.cfg.k_unroll
                 << ", \"stage_x\": " << ct.cfg.stage_x
                 << ", \"median_us\": " << ct.median_us
                 << ", \"stage2\": " << (ct.in_stage2 ? "true" : "false")
                 << ", \"guided_16\": " << (ct.in_guided_16 ? "true" : "false") << "}";
            }
            sl << "]}";
          }
        }
        sl << "\n  ]\n";
        sl << "}";
        if (!write_output(sweep_log_path, sl.str())) return 1;
      }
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
      ShapeSpec sp = resolve_shape(shape_name);
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, TuneWorkspace::MAX_FOOTPRINT_BYTES, align_offset)) return 1;
      sp = ws.shape;
      const double warmup_cv_pct = run_gpu_warmup(queue, mem_copy_pipe, base_gu_pipe, aux, ws, false);
      double mem_full_us = 0.0;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_all, sp.num_experts, mem_full_us);
      if (dram_floor_gbps <= 0.0) {
        std::cerr << "ERROR: DRAM floor measurement failed closed in eval-candidate\n";
        return 1;
      }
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
        if (!write_output(out_path, js.str())) return 1;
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
                  if (need_slc_flush) {
                    (void)enqueue_slc_flush_async(queue, mem_copy_pipe, aux, ws, op == "down_combine", 0.75);
                  } else {
                    aux.enqueue_keephot_async(queue, 0.75);
                  }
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
      if (!write_output(out_path, js.str())) return 1;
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
        const int ec4 = (is_fp4_or_fp8_or_bf16(quant) && sp_e.use_ptrs && op == "gate_up_glu") ? (sp_e.no_gate ? 0 : 1) : -1;
        const int ec5 = (((is_fp4_or_fp8_or_bf16(quant) && sp_e.use_ptrs) || quant == QuantKind::Mxfp4) && op == "gate_up_glu") ? static_cast<int>(sp_e.act_mode) : -1;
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
        sp = ws.shape;
        id<MTLComputePipelineState> eff_bgu = base_gu_pipe;
        id<MTLComputePipelineState> eff_bdc = base_dc_pipe;
        const bool eff_ptrs = (is_fp4_or_fp8_or_bf16(quant) && sp.use_ptrs);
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
        double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_all, sp.num_experts, mus);
        if (dram_floor_gbps <= 0.0) {
          std::cerr << "ERROR: DRAM floor measurement failed closed in replay-tuning\n";
          return 1;
        }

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
          emit_prog_done(quant_schema_tag(quant), op + " b" + std::to_string(B), cfg.key(), 0.0, pr.ok && pr.max_ulp == 0u);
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
      if (!write_output(out_path, js.str())) return 1;
      return all_ok ? 0 : 1;
    }

    // =========================================================================
    // MODE 5: bench-parity-cost (Real per-model, per-chip Roofline Floor Probe)
    // =========================================================================
    if (mode == "bench-parity-cost") {
      if (!explicit_iters) iters = 20;
      // Accept the worker's controls for replay, and record the effective
      // values. Never silently time an unrelated keep-hot policy.
      auto read_control = [](const char* name, uint32_t& value, uint32_t min_value, uint32_t max_value) {
        const char* raw = std::getenv(name);
        if (!raw) return true;
        uint64_t n = 0;
        if (!*raw) return false;
        for (const char* p = raw; *p; ++p) {
          if (*p < '0' || *p > '9') return false;
          n = n * 10 + (*p - '0');
          if (n > max_value) return false;
        }
        if (n < min_value) return false;
        value = static_cast<uint32_t>(n);
        return true;
      };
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

      const bool ultra_m4_worker = is_fp4_or_fp8_or_bf16(quant) &&
                                   (chip_slug.find("_ultra") != std::string::npos);
      uint32_t kh_groups = ultra_m4_worker ? 1024 : 512;
      uint32_t kh_iters = ultra_m4_worker ? 1024 : 512;
      uint32_t kh_period_us = ultra_m4_worker ? 0 : 50;
      uint32_t kh_gap_us = 1100, kh_window_ms = 2000;
      const char* enabled = std::getenv("TF_AFD_KEEPHOT");
      if ((enabled && std::strcmp(enabled, "1") && std::strcmp(enabled, "true")) ||
          !read_control("TF_AFD_KEEPHOT_GROUPS", kh_groups, 1, 4096) ||
          !read_control("TF_AFD_KEEPHOT_ITERS", kh_iters, 1, 8192) ||
          !read_control("TF_AFD_KEEPHOT_PERIOD_US", kh_period_us, 0, 1000) ||
          !read_control("TF_AFD_KEEPHOT_MIN_GAP_US", kh_gap_us, 0, 10000) ||
          !read_control("TF_AFD_KEEPHOT_WINDOW_MS", kh_window_ms, 20, UINT32_MAX)) {
        std::cerr << "bench-parity-cost requires an enabled, bounded TF_AFD_KEEPHOT policy covering 20 ms\n";
        return 2;
      }
      // Half the observations of each mode must be first in a pair. With
      // an odd sample the median could fall in opposite cache regimes.
      if (iters < 2 || iters % 2 != 0) {
        std::cerr << "bench-parity-cost requires an even --iters value >= 2\n";
        return 2;
      }
      ShapeSpec sp = resolve_shape(shape_name);
      // Use a non-saturating synthetic expert pool so t_mem_copy grows cleanly across batches!
      if (pool_experts_override > 0) {
        sp.num_experts = pool_experts_override;
      } else if (sp.name == "minimax_m3") {
        sp.num_experts = 64u;
      } else if (sp.name == "nemotron3_super") {
        sp.num_experts = 128u;
      } else if (sp.name == "qwen4_35b") {
        sp.num_experts = 256u;
      }
      TuneWorkspace ws;
      if (!ws.init(device, quant, sp, batches, 4096ULL * 1024ULL * 1024ULL, align_offset)) return 1;
      sp = ws.shape;

      double t1_compile_ms = 0.0;
      id<MTLLibrary> t1_lib = compile_metal_library(device, tier1_path, err, t1_compile_ms);
      if (!t1_lib) {
        std::cerr << "Autotuned Metal compile failed (" << tier1_path << "): " << err << "\n";
        return 1;
      }

      double probe_compile_ms = 0.0;
      id<MTLLibrary> relaxed_lib = compile_metal_library(device, tier1_path, err, probe_compile_ms, ProbeMath::Relaxed);
      if (!relaxed_lib || iters < 2 || warmup < 0) {
        std::cerr << "Paired parity-cost probe needs a relaxed pipeline and at least two samples: " << err << "\n";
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
      const bool eff_ptrs = (is_fp4_or_fp8_or_bf16(quant) && sp.use_ptrs);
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
      CopyWindow copy;
      double dram_floor_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_all, sp.num_experts, mem_full_us, nullptr, nullptr, &copy);
      if (!(dram_floor_gbps > 0.0) || copy.bytes == 0 || copy.durations_us.size() != 11) {
        std::cerr << "ERROR: incomplete DRAM timing window\n";
        return 1;
      }

      const std::string gu_fn = kernel_fn_name_for_shape(quant, sp, "gate_up_glu");
      const std::string dc_fn = kernel_fn_name_for_shape(quant, sp, "down_combine");

      std::vector<double> hot_us, cold_us, idle_hot_us, idle_cold_us, keep_hot_calls;
      std::vector<double> active_us, guard_sum_us, guard_peak_us, guard_elapsed_us;
      std::vector<double> conditioning_us, idle_conditioning_us;
      constexpr int settle = 20;
      std::vector<double> repeat_us, idle_repeat_us, active_repeat_us;
      std::ostringstream js;
      js << std::fixed << std::setprecision(4);
      js << "{\n";
      js << "  \"mode\": \"bench-parity-cost\",\n";
      js << "  \"timing_method\": \"paired_metal_math_v1\",\n";
      js << "  \"weights\": \"synthetic\",\n";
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
      js << "  \"copy_window\": {\"bytes_per_sample\":" << copy.bytes << ",\"durations_us\":[";
      for (size_t i = 0; i < copy.durations_us.size(); ++i) js << (i ? "," : "") << copy.durations_us[i];
      js << "]},\n";
      js << "  \"batch_points\": [\n";

      bool all_ok = true;
      for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t B = batches[bi];
        const Tier1Config gu_cfg = pick_cfg("gate_up_glu", B);
        const Tier1Config dc_cfg = pick_cfg("down_combine", B);
        double cms = 0.0;
        id<MTLComputePipelineState> gu_pso = make_pipeline(device, t1_lib, gu_fn, &gu_cfg, err, cms, c4_gu, c5_gu, c6_gu);
        id<MTLComputePipelineState> dc_pso = make_pipeline(device, t1_lib, dc_fn, &dc_cfg, err, cms);
        auto relaxed_gu = make_pipeline(device, relaxed_lib, gu_fn, &gu_cfg, err, cms, c4_gu, c5_gu, c6_gu);
        auto relaxed_dc = make_pipeline(device, relaxed_lib, dc_fn, &dc_cfg, err, cms);
        if (!gu_pso || !dc_pso || !relaxed_gu || !relaxed_dc) {
          std::cerr << "bench-parity-cost pipeline build failed: " << err << "\n";
          return 1;
        }
        ParityResult pr_gu = verify_gate_up_parity(queue, eff_bgu, gu_pso, aux, ws, B, gu_cfg, true);
        ParityResult pr_dc = verify_down_combine_parity(queue, eff_bgu, eff_bdc, dc_pso, aux, ws, B, dc_cfg, true);
        if (!pr_gu.ok || !pr_dc.ok) all_ok = false;

        double t_mem_us = 0.0;
        double batch_gbps = measure_memcpy_gbps(queue, mem_copy_pipe, aux, ws, ws.uniq_ids_by_batch.at(B), ws.uniq_by_batch.at(B), t_mem_us);
        // Replay the same rotated IDs in both modes. Alternate the order on
        // successive pairs to balance cache residency and clock ramp effects.
        const auto args = make_fused_args(ws.quant, sp, 0u, sp.num_experts, B);
        const size_t rotations = ws.ids_by_batch.at(B).size();
        if (!rotations || !(t_mem_us > 0) || !std::isfinite(t_mem_us)) return 1;
        std::vector<double> gu[2], dc[2];
        aux.enqueue_keephot_async(queue, 0.75);
        double elapsed_us = 0.0;
        for (int it = -warmup; it < iters; ++it) {
          if (elapsed_us >= 2500.0) {
            aux.enqueue_keephot_async(queue, 0.75);
            elapsed_us = 0;
          }
          const uint32_t rot = static_cast<uint32_t>((it + warmup) % rotations);
          for (int j = 0; j < 2; ++j) {
            const int relaxed = (it + warmup + j) & 1;
            double g = dispatch_gate_up_once(queue, relaxed ? relaxed_gu : gu_pso, aux,
                                            ws, B, rot, nil, ws.act_cand, args, gu_cfg, true);
            // Both down projections consume the same verified reference activations.
            double d = dispatch_down_combine_once(queue, relaxed ? relaxed_dc : dc_pso, aux,
                                                ws, B, rot, ws.act_ref, nil, ws.y_cand, args, dc_cfg, true);
            if (!(g > 0 && d > 0) || !std::isfinite(g + d)) {
              std::cerr << "Paired parity-cost dispatch failed at batch " << B << "\n";
              return 1;
            }
            elapsed_us += g + d;
            if (it >= 0) {
              gu[relaxed].push_back(g);
              dc[relaxed].push_back(d);
            }
          }
        }
        // Match Worker.keepHotLoop. Only the two expert dispatches
        // contribute to the GPU timing. Never switch policies in the
        // middle of a sampled idle sequence.
        if (B == 1) {
          using namespace std::chrono;
          id<MTLCommandQueue> kh_queue = [device newCommandQueue];
          if (!kh_queue) return 1;
          AuxPipes gap_aux;
          if (!gap_aux.init(device, err)) return 1;
          gap_aux.kh_groups = kh_groups;
          // Comparing a fresh rotation with immediate reuse rewards a warm
          // cache as if it were a faster clock. Give every measured first
          // pass the same preceding sequence of other expert rotations.
          if (rotations != TuneWorkspace::N_ROT || rotations < 2) return 1;
          const auto exact = [&](uint32_t r) {
            const double g = dispatch_gate_up_once(queue, gu_pso, aux, ws, B, r,
                                                   nil, ws.act_cand, args, gu_cfg, true);
            const double d = dispatch_down_combine_once(queue, dc_pso, aux, ws, B, r,
                                                        ws.act_cand, nil, ws.y_cand, args, dc_cfg, true);
            return (g > 0 && d > 0 && std::isfinite(g + d)) ? g + d : -1.0;
          };
          const auto history = [&](uint32_t r) {
            for (uint32_t step = 1; step < rotations; ++step)
              if (exact(static_cast<uint32_t>((r + step) % rotations)) <= 0) return false;
            return true;
          };
          // Active controls run before any idle trials, to prevent a run
          // with slow clocks in both legs from passing on the ratio alone.
          for (int it = -warmup; it < iters; ++it) {
            const uint32_t rot = static_cast<uint32_t>((it < 0 ? it + warmup : it) % rotations);
            if (!history(rot)) return 1;
            const double first = exact(rot);
            const double again = exact(rot);
            if (!(first > 0 && again > 0)) return 1;
            if (it >= 0) {
              active_us.push_back(first);
              active_repeat_us.push_back(again);
            }
          }
          // A real worker uses one policy throughout a sequence. Interleaving
          // 20 ms of fully idle time every other sample changes the clock
          // history of the guarded arm. Use an order-balanced ABBA crossover.
          // Reset each block identically, then condition on that arm alone.
          // Affine workers retain their blocking wait and zero-length sleep.
          const bool poll_guard = is_fp4_or_fp8_or_bf16(quant) && kh_period_us == 0;
          auto restart = [&]() {
            gap_aux.kh_iters_per_ms = 0.0;
            const auto saved_groups = gap_aux.kh_groups;
            gap_aux.kh_groups = 2048u;
            gap_aux.ensure_dvfs_warm_and_calibrated(kh_queue);
            gap_aux.kh_groups = saved_groups;
            return gap_aux.kh_iters_per_ms > 0.0;
          };
          for (int block = 0; block < 4; ++block) {
            const bool guarded = block == 0 || block == 3;
            if (!restart()) return 1;
            for (int step = -settle; step < iters / 2; ++step) {
              const int it = (block / 2) * (iters / 2) + step;
              const uint32_t rot = static_cast<uint32_t>((it + settle * rotations) % rotations);
              if (!history(rot)) return 1;
              const auto now = steady_clock::now();
              const auto deadline = now + milliseconds(20);
              if (guarded) {
                std::this_thread::sleep_until(now + microseconds(kh_gap_us));
                double total = 0, peak = 0;
                unsigned calls = 0;
                if (poll_guard) {
                  // Match Worker.keepHotLoop zero-period mode: pipeline at most two
                  // command buffers in flight and drain immediately at the deadline.
                  auto submit_kh = [&]() -> id<MTLCommandBuffer> {
                    id<MTLCommandBuffer> cb = [kh_queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:gap_aux.keep_hot];
                    [enc setBuffer:gap_aux.kh_buf offset:0 atIndex:0];
                    [enc setBytes:&kh_iters length:sizeof(kh_iters) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(gap_aux.kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    return cb;
                  };
                  bool pipe_ok = true;
                  double last_gpu_end = -1.0;
                  auto record_cb = [&](id<MTLCommandBuffer> cb) -> bool {
                    if (cb.status != MTLCommandBufferStatusCompleted) return false;
                    const double start_s = cb.GPUStartTime;
                    const double end_s = cb.GPUEndTime;
                    const double dt = (end_s - start_s) * 1e6;
                    if (!(dt > 0.0) || !std::isfinite(dt) || (last_gpu_end > 0.0 && start_s + 1e-9 < last_gpu_end)) {
                      return false;
                    }
                    last_gpu_end = end_s;
                    total += dt;
                    peak = std::max(peak, dt);
                    ++calls;
                    return true;
                  };
                  id<MTLCommandBuffer> prev = nil;
                  @autoreleasepool {
                    prev = submit_kh();
                  }
                  while (steady_clock::now() < deadline) {
                    @autoreleasepool {
                      id<MTLCommandBuffer> next = submit_kh();
                      [prev waitUntilCompleted];
                      if (!record_cb(prev)) {
                        pipe_ok = false;
                        prev = next;
                      } else {
                        prev = next;
                      }
                    }
                    if (!pipe_ok) break;
                  }
                  @autoreleasepool {
                    [prev waitUntilCompleted];
                    if (pipe_ok && !record_cb(prev)) pipe_ok = false;
                    prev = nil;
                  }
                  if (!pipe_ok) return 1;
                } else {
                  while (steady_clock::now() < deadline) {
                    const double dt = gap_aux.run_keephot_sync_us(kh_queue, kh_iters, false);
                    if (!(dt > 0.0) || !std::isfinite(dt)) return 1;
                    total += dt;
                    peak = std::max(peak, dt);
                    ++calls;
                    const timespec pause = {0, static_cast<long>(kh_period_us) * 1000L};
                    if (nanosleep(&pause, nullptr) != 0) return 1;
                  }
                }
                if (!calls) return 1;
                if (step >= 0) {
                  keep_hot_calls.push_back(calls);
                  guard_sum_us.push_back(total);
                  guard_peak_us.push_back(peak);
                  guard_elapsed_us.push_back(duration<double, std::micro>(steady_clock::now() - now).count());
                }
              } else {
                std::this_thread::sleep_until(deadline);
              }
              const double first = exact(rot);
              const double again = exact(rot);
              if (!history(rot)) return 1;
              const double warmed = exact(rot);
              if (!(first > 0 && again > 0 && warmed > 0)) return 1;
              if (step < 0) {
                (guarded ? conditioning_us : idle_conditioning_us).push_back(first);
                continue;
              }
              (guarded ? cold_us : idle_cold_us).push_back(first);
              (guarded ? hot_us : idle_hot_us).push_back(warmed);
              (guarded ? repeat_us : idle_repeat_us).push_back(again);
            }
          }
          // Restore the active regime for subsequent paired batch timings.
          if (!restart()) return 1;
        }
        const auto m_gu = compute_sample_stats(gu[0]), m_dc = compute_sample_stats(dc[0]);
        const auto r_gu = compute_sample_stats(gu[1]), r_dc = compute_sample_stats(dc[1]);
        const double t_exact_us = m_gu.median_us + m_dc.median_us;
        const double t_relaxed_us = r_gu.median_us + r_dc.median_us;
        const double exact_pct = std::min(pr_gu.exact_bf16_pct, pr_dc.exact_bf16_pct);
        const uint32_t max_ulp = std::max(pr_gu.max_ulp, pr_dc.max_ulp);
        if (max_ulp != 0 || exact_pct != 100.0) all_ok = false;
        const uint64_t total_bytes = active_bytes_for_op(ws, "gate_up_glu", B)
                                   + active_bytes_for_op(ws, "down_combine", B);
        const double eff_gbps = (static_cast<double>(total_bytes) / 1e9) / (t_exact_us * 1e-6);

        if (bi > 0) js << ",\n";
        js << "    {"
           << "\"batch\": " << B
           << ", \"n_uniq\": " << ws.uniq_by_batch.at(B)
           << ", \"active_bytes\": " << total_bytes
           << ", \"t_mem_copy_us\": " << t_mem_us
           << ", \"timing_method\": \"paired_metal_math_v1\""
           << ", \"pairs\": " << iters
           << ", \"relaxed_gu_us\": " << r_gu.median_us
           << ", \"relaxed_dc_us\": " << r_dc.median_us
           << ", \"t_relaxed_us\": " << t_relaxed_us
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
      if (!cold_us.empty()) {
        const auto emit_us = [&](const std::vector<double>& times) {
          js << "[";
          for (size_t i = 0; i < times.size(); ++i) js << (i ? "," : "") << times[i];
          js << "]";
        };
        js << "  \"dvfs_idle_control\": {\"gap_ms\":20,\"batch\":1,\"cold_us\":";
        emit_us(idle_cold_us);
        js << ",\"hot_us\":";
        emit_us(idle_hot_us);
        js << ",\"repeat_us\":";
        emit_us(idle_repeat_us);
        js << ",\"conditioning_us\":";
        emit_us(idle_conditioning_us);
        js << "},\n  \"dvfs\": {\"gap_ms\":20,\"batch\":1,\"keep_hot\":true,"
              "\"min_gap_us\":" << kh_gap_us << ",\"period_us\":" << kh_period_us
           << ",\"groups\":" << kh_groups << ",\"iters\":" << kh_iters
           << ",\"window_ms\":" << kh_window_ms << ",\"dispatches\":";
        emit_us(keep_hot_calls);
        js << ",\"method\":\"rotated_exact_v3\",\"rotations\":" << TuneWorkspace::N_ROT
           << ",\"order\":\"guard_idle_idle_guard\",\"settle_gaps\":" << settle
           << ",\"conditioning_us\":";
        emit_us(conditioning_us);
        js << ",\"repeat_us\":";
        emit_us(repeat_us);
        js << ",\"active_repeat_us\":";
        emit_us(active_repeat_us);
        js << ",\"guard_elapsed_us\":";
        emit_us(guard_elapsed_us);
        js << ",\"guard_sum_us\":";
        emit_us(guard_sum_us);
        js << ",\"guard_peak_us\":";
        emit_us(guard_peak_us);
        js << ",\"active_us\":";
        emit_us(active_us);
        js << ",\"cold_us\":";
        emit_us(cold_us);
        js << ",\"hot_us\":";
        emit_us(hot_us);
        // Gate both fresh rotations and immediate weight reuse. Neither
        // may be compared to a different cache pattern.
        const double reference_us = std::min(compute_sample_stats(hot_us).median_us,
                                             compute_sample_stats(active_us).median_us);
        js << "},\n  \"dvfs_droop_ratio\": "
           << std::max(compute_sample_stats(cold_us).median_us / reference_us,
                       compute_sample_stats(repeat_us).median_us /
                           compute_sample_stats(active_repeat_us).median_us) << ",\n";
      }
      js << "  \"all_parity_ok\": " << (all_ok ? "true" : "false") << "\n";
      js << "}";
      if (!write_output(out_path, js.str())) return 1;
      return all_ok ? 0 : 1;
    }

    std::cerr << "Unknown --mode: " << mode << "\n";
    return 2;
  }
}
