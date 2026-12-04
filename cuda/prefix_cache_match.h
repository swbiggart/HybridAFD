// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// Exact Host-RAM Prefix-Cache Matching & Resume-Point Selection for DS4.1 CED
//
// Shared between `cuda/hybrid_afd_engine.cu` and `cuda/test_prefix_cache.cpp`.
// Proves every restored position R preserves 0-ULP bit-exact SWA rings,
// r=2/r=1 compressed KV pools, index keys, and r=2 compressor carries.
// ============================================================================
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hybridafd {

struct PrefixEntryMeta {
    uint32_t seq_len = 0;
    uint32_t upper_win_valid_rows = 0; // contiguous valid trailing rows in L20..39 ending at seq_len (0 for lower_only)
    bool     lower_only = false;       // true: only L0..19 windows + pools[0..3] + keys[0..3] saved
    bool     has_last_logits = false;
    uint32_t ring_hi = 0;              // highest ring position+1 ever written to windows (0 => defaults to seq_len)
};

struct PrefixMatchResult {
    bool     matched = false;
    uint32_t cached_len = 0;
    bool     upper_windows_valid = false; // false => Phase 2 must run full self-contained CED cone
    bool     reset_carries = false;       // true => reset r=2 carries (always at EVEN cached_len)
    bool     return_exact_logits = false; // true => cached_len == total_len && exact logits copied
    int      entry_index = -1;
};

inline uint32_t common_prefix_len_u32(const uint32_t* a, uint32_t a_len,
                                      const uint32_t* b, uint32_t b_len) {
    const uint32_t lim = std::min(a_len, b_len);
    uint32_t i = 0;
    while (i < lim && a[i] == b[i]) ++i;
    return i;
}

inline PrefixMatchResult evaluate_prefix_candidate(
        const PrefixEntryMeta& cand,
        uint32_t lcp,
        uint32_t total_len,
        uint32_t win_slots = 256u,
        uint32_t swa_window = 128u,
        uint32_t ced_cone_max = 2668u,
        uint32_t min_cached_tokens = 64u) {
    PrefixMatchResult out{};
    if (total_len == 0 || cand.seq_len == 0 || lcp == 0) return out;
    if (win_slots < swa_window || swa_window == 0) return out;
    // Causal SWA window of size `swa_window` at position R reads prior positions [max(0, R-(swa_window-1)) .. R-1].
    const uint32_t prior_need = swa_window - 1u;
    // Effective high-water mark of positions written into the WIN_SLOTS ring across this entry's lineage
    // (including shrinking edit chains, rejected DSpark drafts, and >WIN_SLOTS ancestors).
    // Any position < ring_lo has been overwritten by wraparound in the ring buffer.
    const uint32_t eff_ring_hi = std::max(cand.ring_hi, cand.seq_len);
    const uint32_t ring_lo = (eff_ring_hi > win_slots) ? (eff_ring_hi - win_slots) : 0u;
    const uint32_t valid_lo = (cand.seq_len > cand.upper_win_valid_rows)
        ? (cand.seq_len - cand.upper_win_valid_rows) : 0u;

    if (!cand.lower_only) {
        // 1. Exact full prompt match with cached final logits (0-compute instant hit)
        if (cand.seq_len == total_len && lcp == total_len && cand.has_last_logits) {
            out.matched = true;
            out.cached_len = total_len;
            out.upper_windows_valid = true;
            out.reset_carries = false;
            out.return_exact_logits = true;
            return out;
        }
        // 2. Exact full-entry prefix match (query extends saved snapshot verbatim)
        if (cand.seq_len < total_len && lcp == cand.seq_len && cand.seq_len >= min_cached_tokens) {
            const uint32_t need_lo = (cand.seq_len > prior_need) ? (cand.seq_len - prior_need) : 0u;
            const bool lower_intact = (need_lo >= ring_lo);
            const bool upper_intact = (need_lo >= valid_lo) && lower_intact;
            if (upper_intact) {
                out.matched = true;
                out.cached_len = cand.seq_len;
                out.upper_windows_valid = true;
                out.reset_carries = false;
                out.return_exact_logits = false;
                return out;
            }
        }
        // 3. Exact partial-LCP restore at largest EVEN position R <= min(lcp, total_len - 1)
        //    Requires:
        //      - R is even => r=2 compressor carry is completely overwritten at pos = R (0-ULP exact)
        //      - L0..39 WIN_SLOTS ring buffers still contain [need_lo .. R-1] unoverwritten by eff_ring_hi
        //      - L20..39 upper windows had at least [need_lo .. R-1] populated (valid_lo <= need_lo)
        if (total_len > 1u) {
            const uint32_t r = std::min(lcp, total_len - 1u) & ~1u;
            if (r >= min_cached_tokens && cand.seq_len >= r) {
                const uint32_t need_lo = (r > prior_need) ? (r - prior_need) : 0u;
                const bool lower_intact = (need_lo >= ring_lo);
                const bool upper_intact = (need_lo >= valid_lo) && lower_intact;
                if (upper_intact) {
                    out.matched = true;
                    out.cached_len = r;
                    out.upper_windows_valid = true;
                    out.reset_carries = true;
                    out.return_exact_logits = false;
                    return out;
                }
            }
        }
        return out;
    }

    // 4. Lower-only snapshot fallback (handles >128-token suffix divergence on long prompts):
    //    Valid whenever R <= total_len - ced_cone_max so Phase 1 produces the entire
    //    self-contained CED cone [total_len - ced_cone_max .. total_len) for L20..39.
    if (total_len <= ced_cone_max) return out;
    const uint32_t max_r = total_len - ced_cone_max;
    if (lcp == cand.seq_len && cand.seq_len <= max_r && cand.seq_len >= min_cached_tokens) {
        const uint32_t need_lo = (cand.seq_len > prior_need) ? (cand.seq_len - prior_need) : 0u;
        if (need_lo >= ring_lo) {
            out.matched = true;
            out.cached_len = cand.seq_len;
            out.upper_windows_valid = false;
            out.reset_carries = false;
            out.return_exact_logits = false;
            return out;
        }
    }
    const uint32_t r = std::min(lcp, max_r) & ~1u;
    if (r >= min_cached_tokens && cand.seq_len >= r) {
        const uint32_t need_lo = (r > prior_need) ? (r - prior_need) : 0u;
        if (need_lo >= ring_lo) {
            out.matched = true;
            out.cached_len = r;
            out.upper_windows_valid = false;
            out.reset_carries = true;
            out.return_exact_logits = false;
            return out;
        }
    }
    return out;
}

// Preference order when choosing between two valid matches:
//   1. Instant exact full-logits hit beats everything
//   2. Full restore (upper_windows_valid = true) beats lower-only restore if it skips more work
//      (specifically, upper_windows_valid skips the ~2,668-row L20..39 Mac cone too!)
//   3. Larger cached_len wins.
inline bool prefix_match_better(const PrefixMatchResult& a, const PrefixMatchResult& b) {
    if (!a.matched) return false;
    if (!b.matched) return true;
    if (a.return_exact_logits != b.return_exact_logits) return a.return_exact_logits;
    if (a.upper_windows_valid != b.upper_windows_valid) {
        // Full restore skips both lower AND upper cone; prefer it unless lower-only somehow cached far more
        if (a.upper_windows_valid && a.cached_len >= b.cached_len) return true;
        if (b.upper_windows_valid && b.cached_len >= a.cached_len) return false;
    }
    return a.cached_len > b.cached_len;
}

// Compute the deterministic mid-prefill lower-only checkpoint position for a cold prompt.
// Returns 0 if total_len is too short to benefit from a lower-only snapshot.
inline uint32_t lower_snapshot_pos(uint32_t total_len, uint32_t ced_cone_max = 2668u, uint32_t min_len = 3072u) {
    if (total_len < min_len || total_len <= ced_cone_max + 64u) return 0u;
    return (total_len - ced_cone_max) & ~1u;
}

} // namespace hybridafd
