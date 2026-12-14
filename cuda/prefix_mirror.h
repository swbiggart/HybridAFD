// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hybridafd {

// The LRU owns every snapshot. One bounded, page-locked landing area can
// also serve the last large prompt directly to both ranks. The engine
// serializes replacement with restore and joins both streams before reuse.
class PrefixMirror {
    uint8_t* storage_ = nullptr;
    size_t capacity_ = 0;
    uint64_t id_ = 0;
    size_t bytes_ = 0;

public:
    static constexpr size_t reservation(uint64_t budget) {
        constexpr size_t max_bytes = size_t{128} << 20;
        // Reserve at most 1/32 of the cache, and nothing on small caches.
        return budget / 32 >= max_bytes ? max_bytes : 0;
    }

    // Ranks must make the same eviction decision if only one pin succeeds.
    static constexpr uint64_t lru_budget(uint64_t budget) {
        return budget - reservation(budget);
    }

    void bind(uint8_t* storage, size_t capacity) {
        storage_ = storage;
        capacity_ = storage ? capacity : 0;
        id_ = 0;
        bytes_ = 0;
    }

    size_t capacity() const { return capacity_; }

    // Do not let short requests, lower-only snapshots or slot release
    // displace the prompt. Zero is reserved for an unpublished transfer.
    uint8_t* begin(size_t bytes, size_t windows, bool full_prompt) {
        if (!full_prompt || bytes / 2 < windows || !bytes || bytes > capacity_) return nullptr;
        id_ = 0;
        bytes_ = bytes;
        return storage_;
    }

    // Called only after the complete device-to-host copy has synchronized.
    void publish(uint64_t id, std::vector<uint8_t>& owned) {
        owned.assign(storage_, storage_ + bytes_);
        id_ = id;
    }

    void forget(uint64_t id) {
        if (id_ == id) id_ = 0;
    }

    const uint8_t* source(uint64_t id, const std::vector<uint8_t>& owned) const {
        return id && id == id_ && bytes_ == owned.size() ? storage_ : owned.data();
    }
};

}  // namespace hybridafd
