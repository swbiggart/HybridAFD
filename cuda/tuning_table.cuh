// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// HybridAFD CUDA Autotuning Template Table (`hybridafd.tuning.v1`)
//
// Self-contained C++17 / CUDA header (zero external JSON dependencies).
// Maps `(op, M, N, K)` -> compiled template config `(nw, mt, sk)` with exact
// fallback to existing hardcoded sm_120/sm_121 defaults when no tuning JSON
// is loaded or no matching entry exists.
//
// Env var auto-discovery:
//   HYBRIDAFD_TUNING_JSON=/path/to/tuning/sm_120_mxfp4.json
//
// ZERO runtime branches inside any __global__ CUDA kernel: dispatchers switch
// on the host over the compiled template instantiations so device SASS stays
// 100% identical to hardcoded launches.
// ============================================================================

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace hybridafd {
namespace cuda_tuning {

struct CudaTemplateCfg {
  int nw = 4;       // warps per CTA (2, 4, 8)
  int mt = 1;       // M-tile count (1 -> M<=8, 2 -> M<=16, 4 -> M<=32)
  int sk = 8;       // split-K factor for bf16_decode_splitk (2, 4, 8)
  int stages = 3;   // cp.async pipeline stages for prefill GEMM/MoE (2, 3)
  int chunk_r = 8;  // row chunk size for bf16_lm_head_decode (4, 8)
};

struct TuningEntry {
  std::string op;
  int batch = 0;  // M upper bound for this bucket
  int N = 0;      // 0 = wildcard across N
  int K = 0;      // 0 = wildcard across K
  int nw = 0;
  int mt = 0;
  int sk = 0;
  int stages = 0;
  int chunk_r = 0;
};

inline int min_mt_for_m(int M) {
  if (M <= 8) return 1;
  if (M <= 16) return 2;
  return 4;
}

inline int sanitize_mt(int mt, int M) {
  int req = min_mt_for_m(M);
  int v = (mt == 1 || mt == 2 || mt == 4) ? mt : req;
  return std::max(v, req);
}

inline int sanitize_fp8_nw(int nw, int fallback) {
  return (nw == 2 || nw == 4 || nw == 8) ? nw : fallback;
}

inline int sanitize_bf16_nw(int nw, int fallback) {
  return (nw == 4 || nw == 8) ? nw : fallback;
}

inline int sanitize_sk(int sk, int fallback) {
  return (sk == 2 || sk == 4 || sk == 8) ? sk : fallback;
}

inline int sanitize_stages(int stages, int fallback) {
  return (stages == 2 || stages == 3) ? stages : fallback;
}

inline int sanitize_chunk_r(int chunk_r, int fallback) {
  return (chunk_r == 4 || chunk_r == 8) ? chunk_r : fallback;
}

inline CudaTemplateCfg default_cfg_for(const std::string& op, int M, int N, int K) {
  CudaTemplateCfg c;
  c.mt = min_mt_for_m(M);
  if (op == "fp8_decode_tc") {
    c.nw = (N <= 1280) ? 8 : ((K >= 4096) ? 4 : 2);
    c.sk = 1;
  } else if (op == "fp8_decode_dual_tc") {
    c.nw = 8;
    c.sk = 1;
  } else if (op == "bf16_decode_tc") {
    c.nw = (K >= 4096) ? 8 : 4;
    c.sk = 1;
  } else if (op == "q4_gemv_bf16_rows") {
    c.nw = (K >= 4096) ? 8 : 4;
    c.sk = 1;
  } else if (op == "bf16_decode_splitk_tc") {
    c.nw = 2;
    c.sk = 8;
  } else if (op == "fp8_gemm_bm128_tc") {
    c.nw = 8;
    c.sk = 1;
    c.stages = 3;
  } else if (op == "bf16_gemm_tc") {
    c.nw = 8;
    c.sk = 1;
    c.stages = 3;
  } else if (op == "moe_gu_prefill") {
    c.nw = 8;
    c.sk = 1;
    c.stages = 2;
  } else if (op == "moe_down_prefill") {
    c.nw = 8;
    c.sk = 1;
    c.stages = 3;
  } else if (op == "bf16_lm_head_decode") {
    c.nw = 4;
    c.sk = 1;
    c.chunk_r = 4;
  } else if (op == "fp4_decode") {
    c.nw = 8;
    c.sk = 1;
  } else {
    c.nw = 4;
    c.sk = 1;
  }
  return c;
}

class TuningTable {
 public:
  bool loaded() const { return loaded_; }
  const std::string& source_path() const { return source_path_; }
  const std::string& schema_version() const { return schema_version_; }
  size_t size() const { return entries_.size(); }

  void clear() {
    entries_.clear();
    loaded_ = false;
    source_path_.clear();
    schema_version_.clear();
  }

  bool load_from_json_string(const std::string& text, const std::string& label = "<memory>") {
    clear();
    if (text.empty()) return false;

    schema_version_ = extract_str_field(text, "schema");
    if (schema_version_ != "hybridafd.tuning.v1") {
      clear();
      return false;
    }

    size_t entries_colon = find_key_colon(text, "entries");
    if (entries_colon == std::string::npos) {
      return false;
    }
    size_t arr_start = text.find('[', entries_colon + 1);
    if (arr_start == std::string::npos) return false;

    // Match closing ']' for the entries array (handles nested objects cleanly).
    size_t arr_end = find_matching_bracket(text, arr_start, '[', ']');
    if (arr_end == std::string::npos) return false;

    size_t cur = arr_start + 1;
    while (cur < arr_end) {
      size_t obj_start = text.find('{', cur);
      if (obj_start == std::string::npos || obj_start >= arr_end) break;
      size_t obj_end = find_matching_bracket(text, obj_start, '{', '}');
      if (obj_end == std::string::npos || obj_end > arr_end) break;

      std::string obj = text.substr(obj_start, obj_end - obj_start + 1);
      TuningEntry ent;
      ent.op = extract_str_field(obj, "op");
      ent.batch = extract_int_field(obj, "batch", 0);
      if (ent.batch <= 0) ent.batch = extract_int_field(obj, "M", 0);
      ent.N = extract_int_field(obj, "N", 0);
      ent.K = extract_int_field(obj, "K", 0);

      // Parse nested "cfg": { ... } at depth 1 if present, else fall back to flat fields.
      std::string cfg_scope = obj;
      size_t cfg_colon = find_key_colon(obj, "cfg");
      if (cfg_colon != std::string::npos) {
        size_t c1 = obj.find('{', cfg_colon + 1);
        if (c1 != std::string::npos) {
          size_t c2 = find_matching_bracket(obj, c1, '{', '}');
          if (c2 != std::string::npos) {
            cfg_scope = obj.substr(c1, c2 - c1 + 1);
          }
        }
      }
      ent.nw = extract_int_field(cfg_scope, "nw", 0);
      ent.mt = extract_int_field(cfg_scope, "mt", 0);
      ent.sk = extract_int_field(cfg_scope, "sk", 0);
      ent.stages = extract_int_field(cfg_scope, "stages", 0);
      ent.chunk_r = extract_int_field(cfg_scope, "chunk_r", 0);

      // Skip entries explicitly marked failed parity.
      if (has_bool_false(obj, "parity_ok")) {
        cur = obj_end + 1;
        continue;
      }

      if (!ent.op.empty() && ent.batch > 0 &&
          (ent.nw > 0 || ent.mt > 0 || ent.sk > 0 || ent.stages > 0 || ent.chunk_r > 0)) {
        entries_.push_back(ent);
      }
      cur = obj_end + 1;
    }

    if (!entries_.empty()) {
      loaded_ = true;
      source_path_ = label;
    }
    return loaded_;
  }

  bool load_from_file(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_from_json_string(oss.str(), path);
  }

  // Resolve `(op, M, N, K)` -> compiled `(nw, mt, sk)` with exact fallback.
  CudaTemplateCfg lookup(const std::string& op, int M, int N, int K) const {
    CudaTemplateCfg def = default_cfg_for(op, M, N, K);
    if (!loaded_ || entries_.empty()) return def;

    // Specificity tiers:
    //   tier 2: exact (N, K) match
    //   tier 1: one of N or K exact, other wildcard (0)
    //   tier 0: wildcard (N == 0 && K == 0)
    int best_tier = -1;
    const TuningEntry* best_ge = nullptr;
    const TuningEntry* best_max = nullptr;

    for (const auto& e : entries_) {
      if (e.op != op) continue;
      if (e.N != 0 && e.N != N) continue;
      if (e.K != 0 && e.K != K) continue;
      int tier = (e.N != 0 ? 1 : 0) + (e.K != 0 ? 1 : 0);
      if (tier < best_tier) continue;
      if (tier > best_tier) {
        best_tier = tier;
        best_ge = nullptr;
        best_max = nullptr;
      }
      if (!best_max || e.batch > best_max->batch) {
        best_max = &e;
      }
      if (e.batch >= M) {
        if (!best_ge || e.batch < best_ge->batch) {
          best_ge = &e;
        }
      }
    }

    const TuningEntry* chosen = best_ge ? best_ge : best_max;
    if (!chosen) return def;

    CudaTemplateCfg out = def;
    out.mt = sanitize_mt(chosen->mt > 0 ? chosen->mt : def.mt, M);
    if (op == "fp8_decode_tc" || op == "fp8_decode_dual_tc" || op == "fp4_decode") {
      out.nw = sanitize_fp8_nw(chosen->nw, def.nw);
    } else if (op == "bf16_decode_tc" || op == "q4_gemv_bf16_rows") {
      out.nw = sanitize_bf16_nw(chosen->nw, def.nw);
    } else if (op == "bf16_decode_splitk_tc") {
      out.sk = sanitize_sk(chosen->sk, def.sk);
    } else if (op == "fp8_gemm_bm128_tc" || op == "bf16_gemm_tc" ||
               op == "moe_gu_prefill" || op == "moe_down_prefill") {
      out.stages = sanitize_stages(chosen->stages, def.stages);
    } else if (op == "bf16_lm_head_decode") {
      out.nw = sanitize_bf16_nw(chosen->nw, def.nw);
      out.chunk_r = sanitize_chunk_r(chosen->chunk_r, def.chunk_r);
    }
    return out;
  }

 private:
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

  static size_t find_key_colon(const std::string& obj, const std::string& key) {
    int brace_depth = 0;
    int bracket_depth = 0;
    size_t i = 0;
    while (i < obj.size()) {
      char c = obj[i];
      if (c == '"') {
        size_t s_start = i + 1;
        ++i;
        bool escaped = false;
        while (i < obj.size()) {
          if (escaped) {
            escaped = false;
          } else if (obj[i] == '\\') {
            escaped = true;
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
          if (j < obj.size() && obj[j] == ':') {
            if ((s_end - s_start) == key.size() &&
                obj.compare(s_start, key.size(), key) == 0) {
              return j;
            }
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
    return std::string::npos;
  }

  static std::string extract_str_field(const std::string& obj, const std::string& key) {
    size_t colon = find_key_colon(obj, key);
    if (colon == std::string::npos) return "";
    size_t i = colon + 1;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '"') return "";
    ++i;
    std::string out;
    while (i < obj.size() && obj[i] != '"') {
      if (obj[i] == '\\' && i + 1 < obj.size()) {
        ++i;
      }
      out.push_back(obj[i++]);
    }
    return out;
  }

  static int extract_int_field(const std::string& obj, const std::string& key, int def_val) {
    size_t colon = find_key_colon(obj, key);
    if (colon == std::string::npos) return def_val;
    size_t i = colon + 1;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size()) return def_val;
    bool neg = false;
    if (obj[i] == '-') {
      neg = true;
      ++i;
    }
    if (i >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[i]))) return def_val;
    int val = 0;
    while (i < obj.size() && std::isdigit(static_cast<unsigned char>(obj[i]))) {
      val = val * 10 + (obj[i] - '0');
      ++i;
    }
    return neg ? -val : val;
  }

  static bool has_bool_false(const std::string& obj, const std::string& key) {
    size_t colon = find_key_colon(obj, key);
    if (colon == std::string::npos) return false;
    size_t i = colon + 1;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    return obj.compare(i, 5, "false") == 0;
  }

  bool loaded_ = false;
  std::string source_path_;
  std::string schema_version_;
  std::vector<TuningEntry> entries_;
};

// Process-wide singleton table initialized lazily from HYBRIDAFD_TUNING_JSON or explicitly via init().
inline TuningTable& global_table() {
  static TuningTable tbl;
  return tbl;
}

inline bool init_from_env(const char* explicit_path = nullptr) {
  auto& tbl = global_table();
  if (explicit_path && explicit_path[0] != '\0') {
    return tbl.load_from_file(explicit_path);
  }
  const char* env_p = std::getenv("HYBRIDAFD_TUNING_JSON");
  if (env_p && env_p[0] != '\0') {
    return tbl.load_from_file(env_p);
  }
  return false;
}

inline const TuningTable& get_table() {
  static bool auto_inited = false;
  auto& tbl = global_table();
  if (!auto_inited) {
    auto_inited = true;
    if (!tbl.loaded()) {
      init_from_env(nullptr);
    }
  }
  return tbl;
}

}  // namespace cuda_tuning
}  // namespace hybridafd
