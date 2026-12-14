// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "safetensors.h"

// Exact DeepSeek-V4.1 Engram CPU Host Engine (shared across GPU0 & GPU1)
// Supports three modes (via AFD_ENGRAM_OFFLOAD=auto|rtx_ram|nvme|l14_nvme):
//   1. rtx_ram (host RAM >= 220 GiB): L1 + L14 both mmap'd & prefaulted (188.83 GiB resident).
//   2. nvme (low-RAM host, <= 8 GiB RSS): BOTH L1 + L14 served from NVMe via 24-thread bounded pread.
//   3. l14_nvme (legacy AFD_ENGRAM_L14_ASYNC_DISK=1): L1 pinned in RAM (94.42 GiB), L14 async-disk.
class EngramHostEngine {
public:
    enum class OffloadMode : uint32_t {
        Auto    = 0,
        RtxRam  = 1,
        Nvme    = 2,
        L14Nvme = 3,
    };

    static OffloadMode parse_offload_mode(const char* raw) {
        if (!raw || !raw[0]) return OffloadMode::Auto;
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(tolower(static_cast<unsigned char>(ch)));
        if (s == "rtx_ram" || s == "ram" || s == "mmap") return OffloadMode::RtxRam;
        if (s == "nvme" || s == "disk" || s == "async_nvme" || s == "async-disk") return OffloadMode::Nvme;
        if (s == "l14_nvme" || s == "l14_disk") return OffloadMode::L14Nvme;
        return OffloadMode::Auto;
    }

    static uint64_t detect_host_ram_bytes() {
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.compare(0, 9, "MemTotal:") == 0) {
                unsigned long long kb = 0;
                if (sscanf(line.c_str() + 9, "%llu", &kb) == 1) {
                    return static_cast<uint64_t>(kb) * 1024ULL;
                }
            }
        }
        return 0ULL;
    }
    static constexpr uint32_t NUM_LAYERS = 2;
    static constexpr uint32_t ORDER = 4;
    static constexpr uint32_t HEADS = 8;
    static constexpr uint32_t COLS = 24;
    static constexpr uint32_t HEAD_DIM = 256;
    static constexpr uint32_t ROW_WIDTH = COLS * HEAD_DIM; // 6144 bf16 values
    static constexpr uint64_t SHARD_HEADER_BYTES = 4096;
    static constexpr uint64_t SHARD_ROW_BYTES = 264;       // 256 E4M3 + 8 UE8M0
    static constexpr uint32_t RAW_VOCAB = 129280;
    static constexpr uint32_t COMP_VOCAB = 99092;
    static constexpr uint32_t PAD_ID = 2;
    static constexpr uint64_t SHARD_MAGIC = 0x31344E4531565344ULL; // "DSV41EN1"
    static constexpr uint32_t PREFETCH_THREADS = 24;

    struct LayerMeta {
        uint32_t layer_id = 0;
        uint32_t rows = 0;
        uint64_t mult[ORDER] = {};
        uint32_t primes[COLS] = {};
        uint32_t offsets[COLS] = {};
        int fd = -1;
        uint8_t* mmap_base = nullptr;
        size_t mmap_size = 0;
        const uint8_t* data = nullptr;
        bool disk_mode = false;
        // Direct Hugging Face safetensors disk mode (separate E4M3 weight + UE8M0 scale tensors)
        bool sf_mode = false;
        uint64_t sf_w_off = 0;
        uint64_t sf_s_off = 0;
        std::vector<uint8_t> sf_scale_pin;
    };

    LayerMeta layers[NUM_LAYERS];
    std::vector<uint32_t> token_map;
    uint16_t lut[65536]; // [scale << 8 | e4m3_byte] -> bf16 bits
    uint64_t total_engram_bytes = 0;
    bool loaded = false;
    bool l1_async_disk = false;
    bool l14_async_disk = false;

    bool is_loaded() const { return loaded; }
    bool any_disk_mode() const { return l1_async_disk || l14_async_disk; }

    // Persistent 24-thread async-disk prefetch pool (zero thread-creation latency; serves L1 and/or L14!)
    struct AsyncDiskJob {
        uint32_t layer_idx = 1;
        std::vector<uint32_t> row_ids;        // [n * COLS]
        std::vector<uint32_t> uniq_rows;      // sorted unique row_ids (for prefill dedup!)
        std::vector<uint8_t>  uniq_buf;       // [uniq_rows.size() * SHARD_ROW_BYTES]
        uint32_t n_tokens = 0;
        uint16_t* out_bf16 = nullptr;
        bool use_dedup = false;
        uint64_t start_ns = 0;
        uint64_t finish_ns = 0;
    };

    AsyncDiskJob disk_job;
    std::thread pf_threads[PREFETCH_THREADS];
    std::mutex pf_mu;
    std::condition_variable pf_cv_work, pf_cv_done;
    uint64_t pf_gen = 0;
    uint32_t pf_active = 0;
    uint32_t pf_done = 0;
    bool pf_in_flight = false;
    bool pf_stop = false;
    bool pf_started = false;
    int pf_phase = 0; // 0 = direct pread+dequant (decode), 1 = dedup pread (prefill), 2 = dedup scatter+dequant (prefill)
    std::atomic<bool> pf_failed{false};
    std::string pf_error; // protected by pf_mu; rethrown on caller thread in wait_async()
    std::atomic<uint64_t> l14_total_reads{0};
    std::atomic<uint64_t> l14_total_wait_ns{0};
    std::atomic<uint64_t> l14_total_io_ns{0};

    EngramHostEngine() { build_lut(); }
    ~EngramHostEngine() {
        stop_prefetch_pool();
        close_all();
    }

    static inline uint64_t steady_ns() {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    void close_all() {
        for (uint32_t i = 0; i < NUM_LAYERS; ++i) {
            if (layers[i].mmap_base && layers[i].mmap_base != MAP_FAILED) {
                munmap(layers[i].mmap_base, layers[i].mmap_size);
                layers[i].mmap_base = nullptr;
            }
            if (layers[i].fd >= 0) {
                ::close(layers[i].fd);
                layers[i].fd = -1;
            }
            layers[i].sf_scale_pin.clear();
            layers[i].sf_scale_pin.shrink_to_fit();
            layers[i].sf_mode = false;
        }
    }

    static inline bool read_disk_row(const LayerMeta& L, uint32_t rid, uint8_t* dst264, std::string* err_out = nullptr) {
        if (!L.sf_mode) {
            off_t off = static_cast<off_t>(SHARD_HEADER_BYTES + static_cast<uint64_t>(rid) * SHARD_ROW_BYTES);
            return pread_full(L.fd, dst264, SHARD_ROW_BYTES, off, err_out);
        }
        off_t woff = static_cast<off_t>(L.sf_w_off + static_cast<uint64_t>(rid) * HEAD_DIM);
        if (!pread_full(L.fd, dst264, HEAD_DIM, woff, err_out)) return false;
        if (!L.sf_scale_pin.empty()) {
            memcpy(dst264 + HEAD_DIM, L.sf_scale_pin.data() + static_cast<size_t>(rid) * 8u, 8u);
            return true;
        }
        off_t soff = static_cast<off_t>(L.sf_s_off + static_cast<uint64_t>(rid) * 8ULL);
        return pread_full(L.fd, dst264 + HEAD_DIM, 8u, soff, err_out);
    }

    static float e4m3_to_f32(uint8_t b) {
        uint32_t w = static_cast<uint32_t>(b) << 24;
        uint32_t sign = w & 0x80000000u;
        uint32_t nonsign = w & 0x7FFFFFFFu;
        uint32_t shift = (nonsign == 0) ? 32u : static_cast<uint32_t>(__builtin_clz(nonsign));
        shift = (shift > 4u) ? (shift - 4u) : 0u;
        uint32_t inf_nan = static_cast<uint32_t>(
            (static_cast<int32_t>(nonsign + 0x01000000u) >> 8) & 0x7F800000);
        uint32_t zero = static_cast<uint32_t>(
            static_cast<int32_t>(nonsign - 1u) >> 31);
        uint32_t r = sign | (((((nonsign << shift) >> 4) + ((0x78u - shift) << 23)) | inf_nan) & ~zero);
        float f;
        memcpy(&f, &r, 4);
        return f;
    }

    static float e8m0_to_f32(uint8_t code) {
        if (code == 255) return NAN;
        if (code == 0) return ldexpf(1.0f, -127);
        uint32_t u = static_cast<uint32_t>(code) << 23;
        float f;
        memcpy(&f, &u, 4);
        return f;
    }

    static uint16_t f32_to_bf16_rn(float x) {
        if (isnan(x)) return 0xFFFFu;
        uint32_t u;
        memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + (0x7FFFu + ((u >> 16) & 1u))) >> 16);
    }

    void build_lut() {
        for (uint32_t s = 0; s < 256; ++s) {
            float mul = e8m0_to_f32(static_cast<uint8_t>(s));
            for (uint32_t b = 0; b < 256; ++b) {
                lut[(s << 8) | b] = f32_to_bf16_rn(e4m3_to_f32(static_cast<uint8_t>(b)) * mul);
            }
        }
    }

    inline void dequant_row(const uint8_t* src, uint16_t* dst) const {
        const uint8_t* sc = src + HEAD_DIM;
        for (uint32_t g = 0; g < 8; ++g) {
            const uint16_t* t_s = lut + (static_cast<uint32_t>(sc[g]) << 8);
            const uint8_t* w = src + g * 32;
            uint16_t* o = dst + g * 32;
            for (uint32_t j = 0; j < 32; ++j) o[j] = t_s[w[j]];
        }
    }

    static inline bool pread_full(int fd, void* dst, size_t len, off_t off, std::string* err_out = nullptr) {
        uint8_t* p = reinterpret_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < len) {
            ssize_t r = ::pread(fd, p + got, len - got, off + static_cast<off_t>(got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) {
                if (err_out) {
                    const int e = (r < 0) ? errno : 0;
                    *err_out = "Engram pread failed at off=" + std::to_string(off) +
                               (r == 0 ? " (unexpected EOF)" : (" (" + std::string(strerror(e)) + ")"));
                }
                return false;
            }
            got += static_cast<size_t>(r);
        }
        return true;
    }

    void record_pf_error(const std::string& msg) {
        std::lock_guard<std::mutex> lk(pf_mu);
        if (pf_error.empty()) pf_error = msg;
        pf_failed.store(true, std::memory_order_release);
    }

    void start_prefetch_pool() {
        if (pf_started) return;
        pf_started = true;
        for (uint32_t tid = 0; tid < PREFETCH_THREADS; ++tid) {
            pf_threads[tid] = std::thread([this, tid]() {
                uint64_t my_gen = 0;
                uint8_t local_row[SHARD_ROW_BYTES];
                while (true) {
                    int phase = 0;
                    uint32_t nthr = 0;
                    bool run = false;
                    {
                        std::unique_lock<std::mutex> lk(pf_mu);
                        pf_cv_work.wait(lk, [&]() { return pf_stop || pf_gen != my_gen; });
                        if (pf_stop) return;
                        my_gen = pf_gen;
                        phase = pf_phase;
                        nthr = pf_active;
                        run = (tid < nthr);
                    }
                    if (run) {
                        const auto& L = layers[disk_job.layer_idx];
                        std::string local_err;
                        if (phase == 0) {
                            // Direct decode pread+dequant: split total_lookups = n_tokens * COLS across threads
                            size_t total = (size_t)disk_job.n_tokens * COLS;
                            size_t a = total * tid / nthr;
                            size_t b = total * (tid + 1) / nthr;
                            for (size_t idx = a; idx < b; ++idx) {
                                if (pf_failed.load(std::memory_order_relaxed)) break;
                                uint32_t rid = disk_job.row_ids[idx];
                                if (!read_disk_row(L, rid, local_row, &local_err)) {
                                    record_pf_error(local_err);
                                    break;
                                }
                                uint32_t tok = (uint32_t)(idx / COLS);
                                uint32_t col = (uint32_t)(idx % COLS);
                                dequant_row(local_row, disk_job.out_bf16 + (size_t)tok * ROW_WIDTH + (size_t)col * HEAD_DIM);
                            }
                        } else if (phase == 1) {
                            // Prefill phase: read deduplicated sorted unique rows in ascending file-offset order
                            size_t nu = disk_job.uniq_rows.size();
                            size_t a = nu * tid / nthr;
                            size_t b = nu * (tid + 1) / nthr;
                            for (size_t ui = a; ui < b; ++ui) {
                                if (pf_failed.load(std::memory_order_relaxed)) break;
                                uint32_t rid = disk_job.uniq_rows[ui];
                                if (!read_disk_row(L, rid, disk_job.uniq_buf.data() + ui * SHARD_ROW_BYTES, &local_err)) {
                                    record_pf_error(local_err);
                                    break;
                                }
                            }
                        } else if (phase == 2) {
                            // Prefill scatter + dequant from uniq_buf -> out_bf16
                            uint32_t n = disk_job.n_tokens;
                            uint32_t a = n * tid / nthr;
                            uint32_t b = n * (tid + 1) / nthr;
                            const auto& u = disk_job.uniq_rows;
                            for (uint32_t t = a; t < b; ++t) {
                                uint16_t* dst_row = disk_job.out_bf16 + (size_t)t * ROW_WIDTH;
                                for (uint32_t col = 0; col < COLS; ++col) {
                                    uint32_t rid = disk_job.row_ids[(size_t)t * COLS + col];
                                    auto it = std::lower_bound(u.begin(), u.end(), rid);
                                    size_t ui = (size_t)(it - u.begin());
                                    dequant_row(disk_job.uniq_buf.data() + ui * SHARD_ROW_BYTES, dst_row + (size_t)col * HEAD_DIM);
                                }
                            }
                        }

                        std::lock_guard<std::mutex> lk(pf_mu);
                        if (++pf_done == nthr) {
                            if (phase == 1 && !pf_failed.load(std::memory_order_acquire)) {
                                // Chain immediately into phase 2 (scatter+dequant) without waking main thread!
                                pf_phase = 2;
                                pf_done = 0;
                                ++pf_gen;
                                pf_cv_work.notify_all();
                            } else {
                                disk_job.finish_ns = steady_ns();
                                pf_in_flight = false;
                                pf_cv_done.notify_one();
                            }
                        }
                    }
                }
            });
        }
    }

    void stop_prefetch_pool() {
        if (!pf_started) return;
        wait_async(false);
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
        }
        pf_cv_work.notify_all();
        for (uint32_t i = 0; i < PREFETCH_THREADS; ++i) {
            if (pf_threads[i].joinable()) pf_threads[i].join();
        }
        pf_started = false;
    }

    void load_with_mode(const std::string& dir, OffloadMode mode, bool prefault = true, const std::string& l14_override_path = "") {
        bool d_l1 = false, d_l14 = false;
        if (mode == OffloadMode::Auto) {
            const uint64_t host_ram = detect_host_ram_bytes();
            const uint64_t threshold = 220ULL << 30;
            if (host_ram > 0 && host_ram < threshold) {
                d_l1 = true;
                d_l14 = true;
                fprintf(stderr, "[engram] auto offload: host RAM %.1f GiB < 220 GiB -> selecting L1+L14 async-NVMe (<=8 GiB RSS)\n",
                        host_ram / double(1ULL << 30));
            } else {
                d_l1 = false;
                d_l14 = false;
            }
        } else if (mode == OffloadMode::Nvme) {
            d_l1 = true;
            d_l14 = true;
        } else if (mode == OffloadMode::L14Nvme) {
            d_l1 = false;
            d_l14 = true;
        }
        load(dir, prefault, d_l14, l14_override_path, d_l1);
    }

    void parse_token_map(const std::string& map_path) {
        int mfd = ::open(map_path.c_str(), O_RDONLY);
        if (mfd < 0) throw std::runtime_error("Cannot open " + map_path);
        struct stat mst{};
        fstat(mfd, &mst);
        const size_t header_sz = 96;
        const size_t layer_sz = 232;
        const size_t map_off = header_sz + NUM_LAYERS * layer_sz;
        const size_t expected_sz = map_off + RAW_VOCAB * 4;
        if (static_cast<size_t>(mst.st_size) != expected_sz) {
            ::close(mfd);
            throw std::runtime_error("Unexpected engram-token-map.bin size: " + std::to_string(mst.st_size));
        }
        std::vector<uint8_t> blob(expected_sz);
        std::string err;
        if (!pread_full(mfd, blob.data(), expected_sz, 0, &err)) {
            ::close(mfd);
            throw std::runtime_error("Failed reading " + map_path + ": " + err);
        }
        ::close(mfd);
        if (memcmp(blob.data(), "DSENGR01", 8) != 0)
            throw std::runtime_error("Bad magic in engram-token-map.bin");

        auto rd32 = [&](size_t at) -> uint32_t {
            uint32_t v; memcpy(&v, blob.data() + at, 4); return v;
        };
        auto rd64 = [&](size_t at) -> uint64_t {
            uint64_t v; memcpy(&v, blob.data() + at, 8); return v;
        };
        if (rd32(8) != RAW_VOCAB || rd32(12) != COMP_VOCAB || rd32(16) != PAD_ID ||
            rd32(20) != ORDER || rd32(24) != HEADS || rd32(28) != NUM_LAYERS) {
            throw std::runtime_error("Invalid header fields in engram-token-map.bin");
        }
        for (uint32_t i = 0; i < NUM_LAYERS; ++i) {
            size_t at = header_sz + i * layer_sz;
            layers[i].layer_id = rd32(at);
            layers[i].rows = rd32(at + 4);
            for (uint32_t j = 0; j < ORDER; ++j) layers[i].mult[j] = rd64(at + 8 + j * 8);
            for (uint32_t j = 0; j < COLS; ++j) layers[i].primes[j] = rd32(at + 40 + j * 4);
            for (uint32_t j = 0; j < COLS; ++j) layers[i].offsets[j] = rd32(at + 136 + j * 4);
        }
        token_map.resize(RAW_VOCAB);
        memcpy(token_map.data(), blob.data() + map_off, RAW_VOCAB * 4);
    }

    // Load L1 + L14 directly from Hugging Face safetensors shards (model-00047/00048) in 24T async-NVMe disk mode!
    void load_safetensors_disk(const std::string& sf_dir, const std::string& map_path, bool pin_l1_scales = true) {
        close_all();
        l1_async_disk = true;
        l14_async_disk = true;
        loaded = false;
        parse_token_map(map_path);
        total_engram_bytes = 0;
        const char* shard_names[2] = {
            "/model-00047-of-00048.safetensors",
            "/model-00048-of-00048.safetensors"
        };
        for (uint32_t i = 0; i < NUM_LAYERS; ++i) {
            std::string spath = sf_dir + shard_names[i];
            SafeTensorsFile sf;
            sf.open(spath);
            std::string pfx = "layers." + std::to_string(layers[i].layer_id) + ".engram.embed";
            const auto& tw = sf.need(pfx + ".weight");
            const auto& ts = sf.need(pfx + ".scale");
            uint64_t exp_w = static_cast<uint64_t>(layers[i].rows) * HEAD_DIM;
            uint64_t exp_s = static_cast<uint64_t>(layers[i].rows) * 8ULL;
            if (tw.nbytes() != exp_w || ts.nbytes() != exp_s) {
                throw std::runtime_error("Engram safetensors tensor size mismatch in " + spath);
            }
            int fd = ::open(spath.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open Engram safetensors: " + spath);
#ifdef POSIX_FADV_RANDOM
            posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            layers[i].fd = fd;
            layers[i].disk_mode = true;
            layers[i].sf_mode = true;
            layers[i].sf_w_off = sf.data_base + tw.offset_start;
            layers[i].sf_s_off = sf.data_base + ts.offset_start;
            layers[i].mmap_base = nullptr;
            layers[i].mmap_size = exp_w + exp_s;
            layers[i].data = nullptr;
            if (i == 0 && pin_l1_scales) {
                auto t0 = std::chrono::steady_clock::now();
                layers[i].sf_scale_pin.resize(exp_s);
                const int nth = 16;
                std::vector<std::thread> ths;
                std::atomic<bool> ok{true};
                for (int t = 0; t < nth; ++t) {
                    size_t beg = exp_s * t / nth;
                    size_t end = (t + 1 == nth) ? exp_s : (exp_s * (t + 1) / nth);
                    ths.emplace_back([&, beg, end]() {
                        if (!pread_full(fd, layers[i].sf_scale_pin.data() + beg, end - beg,
                                        static_cast<off_t>(layers[i].sf_s_off + beg))) {
                            ok.store(false, std::memory_order_relaxed);
                        }
                    });
                }
                for (auto& th : ths) th.join();
                if (!ok.load()) throw std::runtime_error("Failed pinning L1 Engram scales from " + spath);
                total_engram_bytes += exp_s;
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "[engram] L%u SF-ASYNC-DISK + PINNED SCALES: %.2f GiB disk (%.2f GiB scales pinned in %.2fs, %u threads)\n",
                        layers[i].layer_id, (exp_w + exp_s) / double(1ULL << 30), exp_s / double(1ULL << 30), sec, PREFETCH_THREADS);
            } else {
                fprintf(stderr, "[engram] L%u SF-ASYNC-DISK mode: %.2f GiB (%u rows, path=%s, %u threads)\n",
                        layers[i].layer_id, (exp_w + exp_s) / double(1ULL << 30), layers[i].rows, spath.c_str(), PREFETCH_THREADS);
            }
        }
        start_prefetch_pool();
        loaded = true;
    }

    // A sequential scan can evict its own earlier pages before the first
    // token. Survey all resident tables together after the last scan. This
    // is a page-cache snapshot, not a guarantee against later eviction.
    struct PageSurvey {
        uint64_t pages = 0;
        uint64_t missing = 0;
    };

    // Count what mincore observed before any repair. Only an independent
    // read-only survey can confirm that the requested pages stayed resident.
    bool survey_resident_tables(PageSurvey& out, uint64_t refault_limit = 0) const {
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) return false;
        const size_t stride = static_cast<size_t>(page);
        PageSurvey sample;
#if defined(__APPLE__)
        char flags[4096];
#else
        unsigned char flags[4096];
#endif
        for (const LayerMeta& layer : layers) {
            if (layer.disk_mode || !layer.mmap_base) continue;
            for (size_t start = 0; start < layer.mmap_size; start += sizeof(flags) * stride) {
                const size_t bytes = std::min(sizeof(flags) * stride, layer.mmap_size - start);
                if (::mincore(layer.mmap_base + start, bytes, flags) != 0) return false;
                const size_t n = (bytes + stride - 1) / stride;
                sample.pages += n;
                for (size_t j = 0; j < n; ++j) {
                    if (flags[j] & 1u) continue;
                    if (sample.missing < refault_limit) {
                        const volatile uint8_t* base = layer.mmap_base;
                        (void)base[start + j * stride];
                    }
                    ++sample.missing;
                }
            }
        }
        out = sample;
        return true;
    }

    void load(const std::string& dir, bool prefault = true, bool async_l14_disk = false,
              const std::string& l14_override_path = "", bool async_l1_disk = false) {
        close_all();
        l1_async_disk = async_l1_disk;
        l14_async_disk = async_l14_disk;
        loaded = false;
        // 1. Parse engram-token-map.bin ("DSENGR01")
        const char* map_env = getenv("AFD_ENGRAM_MAP");
        std::string map_path = (map_env && map_env[0]) ? std::string(map_env) : (dir + "/engram-token-map.bin");
        parse_token_map(map_path);

        // 2. Open L1 and L14 (RAM mmap OR bounded async-disk pread per layer)
        total_engram_bytes = 0;
        for (uint32_t i = 0; i < NUM_LAYERS; ++i) {
            std::string spath = (i == 1 && !l14_override_path.empty())
                ? l14_override_path
                : (dir + "/engram-l" + std::to_string(layers[i].layer_id) + "-r0of1.bin");
            int fd = ::open(spath.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open Engram table: " + spath);
            struct stat st{};
            fstat(fd, &st);
            uint64_t hdr[6];
            if (::pread(fd, hdr, 48, 0) != 48) {
                ::close(fd);
                throw std::runtime_error("Failed reading Engram header: " + spath);
            }
            if (hdr[0] != SHARD_MAGIC || hdr[1] != layers[i].layer_id || hdr[2] != 0 ||
                hdr[3] != layers[i].rows || hdr[4] != layers[i].rows || hdr[5] != SHARD_ROW_BYTES) {
                ::close(fd);
                throw std::runtime_error("Engram shard header mismatch: " + spath);
            }
            uint64_t expected_file = SHARD_HEADER_BYTES + static_cast<uint64_t>(layers[i].rows) * SHARD_ROW_BYTES;
            if (static_cast<uint64_t>(st.st_size) != expected_file) {
                ::close(fd);
                throw std::runtime_error("Engram shard size mismatch: " + spath);
            }
            layers[i].fd = fd;
            layers[i].disk_mode = (i == 0) ? l1_async_disk : l14_async_disk;
            if (layers[i].disk_mode) {
#ifdef POSIX_FADV_RANDOM
                posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
                layers[i].mmap_base = nullptr;
                layers[i].mmap_size = expected_file;
                layers[i].data = nullptr;
                fprintf(stderr, "[engram] L%u ASYNC-DISK mode: %.2f GiB (%u rows, path=%s, %u prefetch threads)\n",
                        layers[i].layer_id, expected_file / double(1ULL << 30), layers[i].rows,
                        spath.c_str(), PREFETCH_THREADS);
            } else {
                void* p = mmap(nullptr, expected_file, PROT_READ, MAP_SHARED, fd, 0);
                if (p == MAP_FAILED) {
                    ::close(fd);
                    throw std::runtime_error("mmap failed for " + spath);
                }
                madvise(p, expected_file, MADV_RANDOM);
                layers[i].mmap_base = reinterpret_cast<uint8_t*>(p);
                layers[i].mmap_size = expected_file;
                layers[i].data = layers[i].mmap_base + SHARD_HEADER_BYTES;
                total_engram_bytes += expected_file;
                fprintf(stderr, "[engram] mapped L%u in RAM: %.2f GiB (%u rows)\n",
                        layers[i].layer_id, expected_file / double(1ULL << 30), layers[i].rows);
            }
        }

        if (prefault && total_engram_bytes > 0) {
            auto t0 = std::chrono::steady_clock::now();
            // Keep normal readahead while faulting in. MADV_SEQUENTIAL
            // invites immediate reclaim of L1 as we walk L14. Restore
            // random access before serving the indexed lookups.
            const auto visit = [](LayerMeta& layer) {
                const size_t sz = layer.mmap_size;
                const uint8_t* base = layer.mmap_base;
                (void)::madvise(layer.mmap_base, sz, MADV_NORMAL);
                std::atomic<uint64_t> sum{0};
                std::vector<std::thread> ths;
                for (uint32_t t = 0; t < PREFETCH_THREADS; ++t) {
                    const size_t beg = (sz * t / PREFETCH_THREADS) & ~4095ULL;
                    const size_t end = (t + 1 == PREFETCH_THREADS) ? sz :
                        ((sz * (t + 1) / PREFETCH_THREADS) & ~4095ULL);
                    ths.emplace_back([&, beg, end]() {
                        uint64_t s = 0;
                        for (size_t off = beg; off < end; off += 4096) s += base[off];
                        sum.fetch_add(s, std::memory_order_relaxed);
                    });
                }
                for (auto& th : ths) th.join();
                (void)::madvise(layer.mmap_base, sz, MADV_RANDOM);
                return sum.load(std::memory_order_relaxed);
            };
            uint64_t checksum = 0;
            for (LayerMeta& layer : layers) {
                if (!layer.disk_mode) checksum += visit(layer);
            }
            PageSurvey sample;
            bool measured = survey_resident_tables(sample);
            const bool revisit = measured && sample.missing > 0;
            // A second full scan can itself displace a few sparse pages.
            // Reserve the parallel walk for large gaps, then read only
            // missing pages under MADV_RANDOM, bounded across both tables.
            constexpr uint64_t sparse_limit = 8192;
            if (revisit && sample.missing > sparse_limit) {
                for (LayerMeta& layer : layers) {
                    if (!layer.disk_mode) (void)visit(layer);
                }
                measured = survey_resident_tables(sample);
            }
            if (measured && sample.missing && sample.missing <= sparse_limit) {
                PageSurvey before;
                measured = survey_resident_tables(before, sparse_limit) && survey_resident_tables(sample);
            }
            if (measured) {
                fprintf(stderr, "[engram] after prefault: pages=%llu missing=%llu retry=%d\n",
                        (unsigned long long)sample.pages, (unsigned long long)sample.missing, int(revisit));
            } else {
                fprintf(stderr, "[engram] page residency unavailable\n");
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[engram] pre-faulted %.2f GiB into host RAM in %.2fs (chk=%llu)\n",
                    total_engram_bytes / double(1ULL << 30), sec, (unsigned long long)checksum);
        }
        if (any_disk_mode()) {
            start_prefetch_pool();
        }
        loaded = true;
    }

    void drop_l14_cache() {
#ifdef POSIX_FADV_DONTNEED
        if (layers[1].fd >= 0) {
            posix_fadvise(layers[1].fd, 0, 0, POSIX_FADV_DONTNEED);
            fprintf(stderr, "[engram] dropped OS page cache for L14 (POSIX_FADV_DONTNEED)\n");
        }
#endif
    }

    inline void hash_token_rows(const LayerMeta& L, const uint32_t* ids, uint32_t t,
                                const uint32_t* lookback, uint32_t nb, uint32_t* out_ids) const {
        uint32_t toks[ORDER];
        bool blocked = false;
        for (uint32_t shift = 0; shift < ORDER; ++shift) {
            int64_t j = static_cast<int64_t>(t + nb) - static_cast<int64_t>(shift);
            int64_t v = -1;
            if (j >= 0) {
                uint32_t raw_id = (j < static_cast<int64_t>(nb)) ? lookback[j] : ids[j - nb];
                v = (raw_id < RAW_VOCAB) ? static_cast<int64_t>(token_map[raw_id]) : -1;
            }
            blocked = blocked || (j < 0) || (v < 0);
            toks[shift] = blocked ? PAD_ID : static_cast<uint32_t>(v);
        }
        uint64_t rolling = 0;
        for (uint32_t shift = 0; shift < ORDER; ++shift) {
            rolling ^= static_cast<uint64_t>(toks[shift]) * L.mult[shift];
            if (shift == 0) continue;
            for (uint32_t h = 0; h < HEADS; ++h) {
                uint32_t col = (shift - 1) * HEADS + h;
                out_ids[col] = static_cast<uint32_t>(rolling % L.primes[col]) + L.offsets[col];
            }
        }
    }

    // Launch async disk prefetch for layer `li` (0 = L1, 1 = L14) on a prefill chunk
    void start_layer_async_prefill(uint32_t li, const uint32_t* ids, uint32_t n,
                                   const uint32_t* lookback, uint32_t nb, uint16_t* out_bf16) {
        if (!layers[li].disk_mode) {
            gather_rows_ram(li, ids, n, lookback, nb, out_bf16);
            return;
        }
        wait_async();
        const auto& L = layers[li];
        disk_job.layer_idx = li;
        disk_job.start_ns = steady_ns();
        disk_job.n_tokens = n;
        disk_job.out_bf16 = out_bf16;
        disk_job.row_ids.resize((size_t)n * COLS);
        for (uint32_t t = 0; t < n; ++t) {
            hash_token_rows(L, ids, t, lookback, nb, disk_job.row_ids.data() + (size_t)t * COLS);
        }
        // Sort + deduplicate unique row_ids (cuts physical SSD/NVMe IOPS by ~35-50% & orders ascending!)
        disk_job.uniq_rows = disk_job.row_ids;
        std::sort(disk_job.uniq_rows.begin(), disk_job.uniq_rows.end());
        disk_job.uniq_rows.erase(std::unique(disk_job.uniq_rows.begin(), disk_job.uniq_rows.end()), disk_job.uniq_rows.end());
        disk_job.uniq_buf.resize(disk_job.uniq_rows.size() * SHARD_ROW_BYTES);
        l14_total_reads.fetch_add(disk_job.uniq_rows.size(), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_error.clear();
            pf_failed.store(false, std::memory_order_relaxed);
            pf_phase = 1;
            pf_active = std::min<uint32_t>(PREFETCH_THREADS, std::max<uint32_t>(1u, (uint32_t)disk_job.uniq_rows.size()));
            pf_done = 0;
            pf_in_flight = true;
            ++pf_gen;
        }
        pf_cv_work.notify_all();
    }

    void start_l14_async_prefill(const uint32_t* ids, uint32_t n,
                                 const uint32_t* lookback, uint32_t nb, uint16_t* out_bf16) {
        start_layer_async_prefill(1u, ids, n, lookback, nb, out_bf16);
    }

    // Launch async disk prefetch for a multi-segment decode step on layer `li` (0 = L1, 1 = L14)
    struct DecodeSegView {
        const uint32_t* tokens;
        uint32_t n;
        const uint32_t* lookback;
        uint32_t nb;
    };
    void start_layer_async_decode(uint32_t li, const DecodeSegView* segs, size_t nsegs, uint32_t total_rows, uint16_t* out_bf16) {
        if (!layers[li].disk_mode) {
            uint32_t r0 = 0;
            for (size_t si = 0; si < nsegs; ++si) {
                gather_rows_ram(li, segs[si].tokens, segs[si].n, segs[si].lookback, segs[si].nb, out_bf16 + (size_t)r0 * ROW_WIDTH);
                r0 += segs[si].n;
            }
            return;
        }
        wait_async();
        const auto& L = layers[li];
        disk_job.layer_idx = li;
        disk_job.start_ns = steady_ns();
        disk_job.n_tokens = total_rows;
        disk_job.out_bf16 = out_bf16;
        disk_job.row_ids.resize((size_t)total_rows * COLS);
        uint32_t r0 = 0;
        for (size_t si = 0; si < nsegs; ++si) {
            for (uint32_t t = 0; t < segs[si].n; ++t) {
                hash_token_rows(L, segs[si].tokens, t, segs[si].lookback, segs[si].nb,
                                disk_job.row_ids.data() + (size_t)(r0 + t) * COLS);
            }
            r0 += segs[si].n;
        }
        const bool use_dedup = (total_rows >= 2u);
        if (use_dedup) {
            // Deduplicate & sort ascending to cut duplicate n-gram/pad SSD IOPS and eliminate
            // concurrent 4 KB page-lock contention across C>=2/4 batched decode rows.
            disk_job.uniq_rows = disk_job.row_ids;
            std::sort(disk_job.uniq_rows.begin(), disk_job.uniq_rows.end());
            disk_job.uniq_rows.erase(std::unique(disk_job.uniq_rows.begin(), disk_job.uniq_rows.end()), disk_job.uniq_rows.end());
            disk_job.uniq_buf.resize(disk_job.uniq_rows.size() * SHARD_ROW_BYTES);
            l14_total_reads.fetch_add(disk_job.uniq_rows.size(), std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_error.clear();
                pf_failed.store(false, std::memory_order_relaxed);
                pf_phase = 1;
                pf_active = std::min<uint32_t>(PREFETCH_THREADS, std::max<uint32_t>(1u, (uint32_t)disk_job.uniq_rows.size()));
                pf_done = 0;
                pf_in_flight = true;
                ++pf_gen;
            }
        } else {
            l14_total_reads.fetch_add((size_t)total_rows * COLS, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_error.clear();
                pf_failed.store(false, std::memory_order_relaxed);
                pf_phase = 0;
                pf_active = std::min<uint32_t>(PREFETCH_THREADS, std::max<uint32_t>(1u, total_rows * COLS));
                pf_done = 0;
                pf_in_flight = true;
                ++pf_gen;
            }
        }
        pf_cv_work.notify_all();
    }

    void start_l14_async_decode(const DecodeSegView* segs, size_t nsegs, uint32_t total_rows, uint16_t* out_bf16) {
        start_layer_async_decode(1u, segs, nsegs, total_rows, out_bf16);
    }

    // Wait for any in-flight async-disk prefetch; returns exposed stall ns.
    // Rethrows any worker-thread pread error on the caller thread (never std::terminate).
    uint64_t wait_async(bool throw_on_error = true) {
        if (!any_disk_mode()) return 0;
        uint64_t tw0 = steady_ns();
        std::string err;
        {
            std::unique_lock<std::mutex> lk(pf_mu);
            if (!pf_in_flight) {
                err = std::move(pf_error);
                pf_error.clear();
                pf_failed.store(false, std::memory_order_relaxed);
                if (throw_on_error && !err.empty()) throw std::runtime_error(err);
                return 0;
            }
            pf_cv_done.wait(lk, [&]() { return !pf_in_flight; });
            err = std::move(pf_error);
            pf_error.clear();
            pf_failed.store(false, std::memory_order_relaxed);
        }
        uint64_t tw = steady_ns() - tw0;
        l14_total_wait_ns.fetch_add(tw, std::memory_order_relaxed);
        if (disk_job.finish_ns > disk_job.start_ns) {
            l14_total_io_ns.fetch_add(disk_job.finish_ns - disk_job.start_ns, std::memory_order_relaxed);
        }
        if (throw_on_error && !err.empty()) throw std::runtime_error(err);
        return tw;
    }

    uint64_t wait_l14_async() { return wait_async(); }

    // Synchronous RAM gather helper
    void gather_rows_ram(uint32_t li, const uint32_t* ids, uint32_t n,
                         const uint32_t* lookback, uint32_t nb, uint16_t* out_bf16) const {
        const auto& L = layers[li];
        auto work = [&](uint32_t t0, uint32_t t1) {
            uint32_t row_ids[COLS];
            for (uint32_t t = t0; t < t1; ++t) {
                hash_token_rows(L, ids, t, lookback, nb, row_ids);
                uint16_t* dst_row = out_bf16 + static_cast<size_t>(t) * ROW_WIDTH;
                for (uint32_t col = 0; col < COLS; ++col) {
                    const uint8_t* src = L.data + static_cast<size_t>(row_ids[col]) * SHARD_ROW_BYTES;
                    dequant_row(src, dst_row + static_cast<size_t>(col) * HEAD_DIM);
                }
            }
        };

        if (n <= 32) {
            work(0, n);
        } else {
            const uint32_t nthreads = std::min<uint32_t>(24, (n + 31) / 32);
            std::vector<std::thread> ths;
            ths.reserve(nthreads);
            for (uint32_t tid = 0; tid < nthreads; ++tid) {
                uint32_t a = n * tid / nthreads;
                uint32_t b = n * (tid + 1) / nthreads;
                ths.emplace_back(work, a, b);
            }
            for (auto& th : ths) th.join();
        }
    }

    // Unified synchronous gather (works transparently in BOTH RAM-mmap and async-NVMe disk modes!)
    void gather_rows(uint32_t li, const uint32_t* ids, uint32_t n,
                     const uint32_t* lookback, uint32_t nb, uint16_t* out_bf16) {
        if (n == 0) return;
        if (!layers[li].disk_mode) {
            gather_rows_ram(li, ids, n, lookback, nb, out_bf16);
            return;
        }
        if (n > 32u) {
            start_layer_async_prefill(li, ids, n, lookback, nb, out_bf16);
            wait_async();
        } else {
            DecodeSegView seg{ ids, n, lookback, nb };
            start_layer_async_decode(li, &seg, 1, n, out_bf16);
            wait_async();
        }
    }

    // Multi-segment decode gather (transparent across RAM-mmap & 24-thread NVMe pread)
    void gather_decode_segs(uint32_t li, const DecodeSegView* segs, size_t nsegs,
                            uint32_t total_rows, uint16_t* out_bf16) {
        if (total_rows == 0 || nsegs == 0) return;
        start_layer_async_decode(li, segs, nsegs, total_rows, out_bf16);
        wait_async();
    }

    // Gather BOTH L1 and L14 for a prefill chunk (transparently supports RAM-mmap and L1/L14 async-NVMe!)
    void gather_both_ram(const uint32_t* ids, uint32_t n,
                         const uint32_t* lookback, uint32_t nb,
                         uint16_t* out_l1, uint16_t* out_l14) {
        gather_rows(0u, ids, n, lookback, nb, out_l1);
        gather_rows(1u, ids, n, lookback, nb, out_l14);
    }
};
