// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "afd_protocol.h"

using CompressedBlockHdr = AfdCompHdr;
using CompressedBlockDesc = AfdCompBlock;

// Multi-threaded lossless BF16 2-byte shuffle + zstd level-1 compressor (dlopen libzstd.so.1)
class ZstdWireCompressor {
public:
    static constexpr uint32_t MAX_THREADS = 16;

    using ZSTD_CCtx = void;
    using fn_create_cctx = ZSTD_CCtx* (*)();
    using fn_free_cctx   = size_t (*)(ZSTD_CCtx*);
    using fn_compress_cctx = size_t (*)(ZSTD_CCtx*, void*, size_t, const void*, size_t, int);
    using fn_compress_bound = size_t (*)(size_t);
    using fn_is_error = unsigned (*)(size_t);

    void* dl_handle = nullptr;
    fn_create_cctx p_create = nullptr;
    fn_free_cctx p_free = nullptr;
    fn_compress_cctx p_compress = nullptr;
    fn_compress_bound p_bound = nullptr;
    fn_is_error p_is_error = nullptr;
    bool available = false;

    ZSTD_CCtx* cctxs[MAX_THREADS] = {};
    std::vector<uint8_t> shuf_bufs[MAX_THREADS];
    std::vector<uint8_t> comp_bufs[MAX_THREADS];

    // Persistent worker pool for zero thread-spawn overhead on every chunk.
    // Initialized unconditionally (decoupled from libzstd availability) so
    // FP8 wire quant/dequant and zlib decompress never deadlock when libzstd is absent.
    std::thread pool[MAX_THREADS];
    bool pool_started = false;
    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    uint64_t gen = 0;
    uint32_t active_n = 0;
    uint32_t done_n = 0;
    bool stop = false;
    std::function<void(uint32_t)> job_fn;

    static inline thread_local ZstdWireCompressor* tls_worker_owner = nullptr;

    void start_pool() {
        if (pool_started) return;
        for (uint32_t i = 0; i < MAX_THREADS; ++i) {
            pool[i] = std::thread([this, i]() {
                tls_worker_owner = this;
                uint64_t my_gen = 0;
                while (true) {
                    std::function<void(uint32_t)> fn;
                    bool run_me = false;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) {
                            tls_worker_owner = nullptr;
                            return;
                        }
                        my_gen = gen;
                        if (i < active_n) {
                            fn = job_fn;
                            run_me = true;
                        }
                    }
                    if (run_me) {
                        fn(i);
                        std::lock_guard<std::mutex> lk(mu);
                        if (++done_n == active_n) cv_done.notify_one();
                    }
                }
            });
        }
        pool_started = true;
    }

    ZstdWireCompressor() {
        start_pool();
        dl_handle = dlopen("libzstd.so.1", RTLD_NOW);
        if (!dl_handle) dl_handle = dlopen("/usr/lib/x86_64-linux-gnu/libzstd.so.1", RTLD_NOW);
        if (!dl_handle) {
            fprintf(stderr, "[zstd] WARNING: libzstd.so.1 not found; zstd wire compression disabled (worker pool active)\n");
            return;
        }
        p_create   = reinterpret_cast<fn_create_cctx>(dlsym(dl_handle, "ZSTD_createCCtx"));
        p_free     = reinterpret_cast<fn_free_cctx>(dlsym(dl_handle, "ZSTD_freeCCtx"));
        p_compress = reinterpret_cast<fn_compress_cctx>(dlsym(dl_handle, "ZSTD_compressCCtx"));
        p_bound    = reinterpret_cast<fn_compress_bound>(dlsym(dl_handle, "ZSTD_compressBound"));
        p_is_error = reinterpret_cast<fn_is_error>(dlsym(dl_handle, "ZSTD_isError"));
        if (!p_create || !p_free || !p_compress || !p_bound || !p_is_error) {
            fprintf(stderr, "[zstd] WARNING: libzstd symbols missing (worker pool active)\n");
            return;
        }
        for (uint32_t i = 0; i < MAX_THREADS; ++i) {
            cctxs[i] = p_create();
        }
        available = true;
        fprintf(stderr, "[zstd] initialized libzstd.so.1 with %u persistent threads (level 1 + BF16 byte-shuffle)\n", MAX_THREADS);
    }

    ~ZstdWireCompressor() {
        if (pool_started) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (uint32_t i = 0; i < MAX_THREADS; ++i) {
                if (pool[i].joinable()) pool[i].join();
            }
            pool_started = false;
        }
        for (uint32_t i = 0; i < MAX_THREADS; ++i) {
            if (cctxs[i] && p_free) {
                p_free(cctxs[i]);
                cctxs[i] = nullptr;
            }
        }
        if (dl_handle) dlclose(dl_handle);
    }

    void run_parallel(uint32_t n, std::function<void(uint32_t)> fn) {
        if (n == 0) return;
        if (n == 1 || !pool_started || tls_worker_owner == this) {
            for (uint32_t i = 0; i < n; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu);
        uint32_t launched = std::min<uint32_t>(n, MAX_THREADS);
        {
            std::lock_guard<std::mutex> lk(mu);
            job_fn = [&](uint32_t i) {
                for (uint32_t idx = i; idx < n; idx += launched) {
                    fn(idx);
                }
            };
            active_n = launched;
            done_n = 0;
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done_n == active_n; });
        job_fn = nullptr;
    }

    // Lossless BF16 2-byte shuffle: separates high bytes (sign + 7 exp bits) from low bytes (1 exp + 7 mantissa bits)
    static inline void shuffle_bf16(const uint16_t* __restrict__ src, uint8_t* __restrict__ hi, uint8_t* __restrict__ lo, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint16_t v = src[i];
            hi[i] = static_cast<uint8_t>(v >> 8);
            lo[i] = static_cast<uint8_t>(v & 0xFFu);
        }
    }

    // Compress [bf16_data(rows * bf16_per_row), aux_data(rows * aux_bytes_per_row)] into framed multi-block zstd L1
    // Appends to `out` (starting at `out_start_off`), returning total bytes appended.
    size_t compress_rows(
            uint32_t rows,
            const uint16_t* bf16_data, size_t bf16_per_row,
            const uint8_t* aux_data, size_t aux_bytes_per_row,
            uint32_t max_blocks, int level,
            std::vector<uint8_t>& out, size_t out_start_off) {
        if (!available) throw std::runtime_error("libzstd not available");
        const uint32_t nb = std::max<uint32_t>(1u, std::min<uint32_t>({rows, max_blocks, MAX_THREADS}));
        CompressedBlockDesc descs[MAX_THREADS];

        run_parallel(nb, [&](uint32_t bi) {
            uint32_t r0 = (rows * bi) / nb;
            uint32_t r1 = (rows * (bi + 1)) / nb;
            uint32_t rc = r1 - r0;
            size_t bf_cnt = (size_t)rc * bf16_per_row;
            size_t aux_b  = (size_t)rc * aux_bytes_per_row;
            size_t raw_b  = bf_cnt * 2 + aux_b;

            auto& sb = shuf_bufs[bi];
            if (sb.size() < raw_b) sb.resize(raw_b);
            shuffle_bf16(bf16_data + (size_t)r0 * bf16_per_row, sb.data(), sb.data() + bf_cnt, bf_cnt);
            if (aux_b > 0) {
                memcpy(sb.data() + bf_cnt * 2, aux_data + (size_t)r0 * aux_bytes_per_row, aux_b);
            }

            size_t bound = p_bound(raw_b);
            auto& cb = comp_bufs[bi];
            if (cb.size() < bound) cb.resize(bound);
            size_t csz = p_compress(cctxs[bi], cb.data(), bound, sb.data(), raw_b, level);
            if (p_is_error(csz)) {
                fprintf(stderr, "[zstd] compress error code=%zu\n", csz);
                exit(1);
            }
            descs[bi] = { r0, rc, (uint32_t)raw_b, (uint32_t)csz };
        });

        size_t total_comp = 0;
        for (uint32_t bi = 0; bi < nb; ++bi) total_comp += descs[bi].comp_bytes;
        size_t hdr_bytes = sizeof(CompressedBlockHdr) + nb * sizeof(CompressedBlockDesc);
        size_t need = hdr_bytes + total_comp;
        out.resize(out_start_off + need);

        size_t at = out_start_off;
        CompressedBlockHdr ch{ nb, rows };
        memcpy(out.data() + at, &ch, sizeof(ch)); at += sizeof(ch);
        memcpy(out.data() + at, descs, nb * sizeof(CompressedBlockDesc)); at += nb * sizeof(CompressedBlockDesc);
        for (uint32_t bi = 0; bi < nb; ++bi) {
            memcpy(out.data() + at, comp_bufs[bi].data(), descs[bi].comp_bytes);
            at += descs[bi].comp_bytes;
        }
        return need;
    }
};
