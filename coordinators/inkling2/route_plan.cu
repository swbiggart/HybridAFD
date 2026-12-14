// SPDX-License-Identifier: Apache-2.0
// Stable Inkling expert routing for the ModelOpt planner's one-warp ABI.
#include <stdint.h>

extern "C" __global__ void __launch_bounds__(32) afd_inkling_route_plan(
    const int32_t* __restrict__ pick, int* __restrict__ items,
    int* __restrict__ members, int* __restrict__ item_count,
    int rows, int slots, int experts, int tile) {
  // The launcher uses one full warp and checks experts <= 512. Emit the same
  // expert-major list, with increasing row/slot indices within each expert.
  if (blockIdx.x) return;
  constexpr unsigned full = 0xffffffffu;
  const int lane = threadIdx.x;
  const int pairs = rows * slots;
  __shared__ int cursor[512];
  for (int e = lane; e < experts; e += 32) cursor[e] = 0;
  __syncwarp();

  // Count each distinct valid ID once per group of 32 consecutive picks.
  // The barrier separates updates even when the leader changes between groups.
  for (int base = 0; base < pairs; base += 32) {
    const int pair = base + lane;
    const int e = pair < pairs ? pick[pair] : -1;
    const unsigned group = __match_any_sync(full, e);
    if (e >= 0 && e < experts && lane == __ffs(group) - 1)
      cursor[e] += __popc(group);
    __syncwarp();
  }

  // Two inclusive scans give the end of each expert's member and tile ranges.
  int used = 0, at = 0;
  for (int base = 0; base < experts; base += 32) {
    const int e = base + lane;
    const int count = e < experts ? cursor[e] : 0;
    const int tiles = (count + tile - 1) / tile;
    int end = count, tile_end = tiles;
    for (int d = 1; d < 32; d *= 2) {
      const int n = __shfl_up_sync(full, end, d);
      const int t = __shfl_up_sync(full, tile_end, d);
      if (lane >= d) {
        end += n;
        tile_end += t;
      }
    }
    const int first = used + end - count;
    const int start = at + tile_end - tiles;
    if (e < experts) cursor[e] = first;
    for (int j = 0; j < tiles; ++j) {
      const int off = j * tile;
      items[3 * (start + j)] = e;
      items[3 * (start + j) + 1] = first + off;
      items[3 * (start + j) + 2] = (count - off < tile) ? count - off : tile;
    }
    used += __shfl_sync(full, end, 31);
    at += __shfl_sync(full, tile_end, 31);
  }
  if (lane == 0) *item_count = at;
  __syncwarp();

  // Reserve a consecutive slice per group. Only its leader reads and advances
  // the cursor. Lower-numbered lanes have smaller original pair indices.
  const unsigned lower = (1u << lane) - 1;
  for (int base = 0; base < pairs; base += 32) {
    const int pair = base + lane;
    const int e = pair < pairs ? pick[pair] : -1;
    const unsigned group = __match_any_sync(full, e);
    const int leader = __ffs(group) - 1;
    int first = 0;
    if (e >= 0 && e < experts && lane == leader) {
      first = cursor[e];
      cursor[e] = first + __popc(group);
    }
    first = __shfl_sync(full, first, leader);
    if (e >= 0 && e < experts) members[first + __popc(group & lower)] = pair;
    __syncwarp();
  }
}
