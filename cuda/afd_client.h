// SPDX-License-Identifier: Apache-2.0
#pragma once
// Dual-socket TCP (TCP_NODELAY + TCP_QUICKACK + SO_BUSY_POLL) client
// to Apple Silicon Metal 4 / NAX Routed-MoE Worker (`hybridafd-mac-worker`).
//
// Features:
//   - TCP-only transport with shared-secret `AFD_OP_HELLO` token auth
//   - Runtime-negotiated model geometry (`hidden_dim`, `topk`, `cap_flags`) via `AFD_OP_MODEL_INFO`
//   - Lossless raw BF16 default wire format (decode `n_rows <= 32` is always 100% bit-exact)
//   - Opt-in lossy prefill-only (`n_rows > 32`) `AFD_FLAG_FP8_WIRE` (enabled only via `--wire-fp8` / `AFD_FP8_WIRE=1`)
//   - Optional lossless BF16 byte-shuffle + zstd-1 / zlib-1 prefill compression fallback
//   - Split-phase async `send_moe` / `recv_moe` for 100% 2-Microbatch Ping-Pong overlap
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "afd_protocol.h"
#include "zstd_wire.h"

static inline uint64_t afd_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

// ============================================================================
// Prefill-Only OCP FP8 E4M3FN Per-Row Wire Codec (Zero NaN / Zero Inf)
// Strictly for prefill chunks (n_rows >= AFD_FP8_WIRE_MIN_ROWS == 33).
// Decode (n_rows <= 32) NEVER invokes this codec and stays 100% raw BF16.
// ============================================================================
namespace afd_fp8_wire {

static constexpr float FP8_E4M3_MAX = 448.0f;
static constexpr float SCALE_FLOOR  = 1e-30f;

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return 0; // Sanitize non-finite values to 0 on wire
    }
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// Exact OCP FP8 E4M3FN decode (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF sanitized to 0.0f)
static inline float e4m3_to_f32(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    if (mag == 0x7Fu) return 0.0f; // Never emit NaN on wire decode
    const uint32_t exp = (mag >> 3) & 0x0Fu;
    const uint32_t mant = mag & 0x07u;
    float v = 0.0f;
    if (exp == 0u) {
        v = static_cast<float>(mant) * (1.0f / 512.0f); // subnormal: mant * 2^-9
    } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return (code & 0x80u) ? -v : v;
}

static inline const float* e4m3_lut() {
    static const struct Lut {
        float table[256];
        Lut() {
            for (int i = 0; i < 256; ++i) {
                table[i] = e4m3_to_f32(static_cast<uint8_t>(i));
            }
        }
    } lut;
    return lut.table;
}

// Exact round-to-nearest-even FP32 -> OCP FP8 E4M3FN (clamped to [-448, +448], NEVER emits 0x7F/0xFF)
static inline uint8_t f32_to_e4m3(float x) {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const bool neg = std::signbit(x);
    float a = std::fabs(x);
    if (a >= FP8_E4M3_MAX) {
        return neg ? 0xFEu : 0x7Eu;
    }
    uint32_t mag = 0u;
    if (a < 0.015625f) { // < 2^-6: subnormal region (step = 2^-9 = 1/512)
        float scaled = a * 512.0f;
        uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
        if (q > 8u) q = 8u; // 8 == 0x08 (2^-6 normal)
        mag = q;
    } else {
        uint32_t bits = 0;
        memcpy(&bits, &a, sizeof(bits));
        // Round-to-nearest-even on the top 3 mantissa bits (bits 22..20)
        bits += 0x0007FFFFu + ((bits >> 20) & 1u);
        int exp = static_cast<int>((bits >> 23) & 0xFFu) - 120; // (e_f32 - 127) + 7
        uint32_t mant = (bits >> 20) & 0x07u;
        if (exp <= 0) {
            mag = 0u;
        } else if (exp >= 15) {
            mag = (exp == 15 && mant <= 6u) ? ((15u << 3) | mant) : 0x7Eu;
        } else {
            mag = (static_cast<uint32_t>(exp) << 3) | mant;
        }
    }
    if (mag == 0u) return 0u;
    if (mag > 0x7Eu) mag = 0x7Eu;
    return static_cast<uint8_t>(neg ? (mag | 0x80u) : mag);
}

static inline void quant_row_bf16_to_fp8(
        const uint16_t* src_bf16, uint32_t hidden_dim,
        float* out_scale, uint8_t* dst_fp8) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < hidden_dim; ++i) {
        float v = bf16_to_f32(src_bf16[i]);
        if (std::isfinite(v)) {
            float av = std::fabs(v);
            if (av > amax) amax = av;
        }
    }
    if (amax <= SCALE_FLOOR) {
        *out_scale = 1.0f;
        memset(dst_fp8, 0, hidden_dim);
        return;
    }
    const float scale = amax / FP8_E4M3_MAX;
    const float inv_scale = FP8_E4M3_MAX / amax;
    *out_scale = scale;
    for (uint32_t i = 0; i < hidden_dim; ++i) {
        float v = bf16_to_f32(src_bf16[i]);
        dst_fp8[i] = std::isfinite(v) ? f32_to_e4m3(v * inv_scale) : 0u;
    }
}

static inline void dequant_row_fp8_to_bf16(
        float scale, const uint8_t* src_fp8, uint32_t hidden_dim,
        uint16_t* dst_bf16) {
    const float* lut = e4m3_lut();
    const float s = std::isfinite(scale) ? scale : 0.0f;
    for (uint32_t i = 0; i < hidden_dim; ++i) {
        dst_bf16[i] = f32_to_bf16(lut[src_fp8[i]] * s);
    }
}

static inline void quant_rows_range(
        const uint16_t* src_bf16, uint32_t hidden_dim,
        uint32_t r0, uint32_t r1,
        float* out_scales, uint8_t* dst_fp8) {
    for (uint32_t r = r0; r < r1; ++r) {
        quant_row_bf16_to_fp8(
            src_bf16 + (size_t)r * hidden_dim, hidden_dim,
            out_scales + r, dst_fp8 + (size_t)r * hidden_dim);
    }
}

static inline void dequant_rows_range(
        const float* in_scales, const uint8_t* src_fp8, uint32_t hidden_dim,
        uint32_t r0, uint32_t r1, uint16_t* dst_bf16) {
    for (uint32_t r = r0; r < r1; ++r) {
        dequant_row_fp8_to_bf16(
            in_scales[r], src_fp8 + (size_t)r * hidden_dim, hidden_dim,
            dst_bf16 + (size_t)r * hidden_dim);
    }
}

} // namespace afd_fp8_wire

// ============================================================================
// Deterministic Rank 0 + Rank 1 FP32 Partial -> BF16 RNE Reducer
// Exact 0-ULP match to metal/ep_rdma.zig (`bf16RoundScalar` / `reduceF32PairToBf16`)
// so `dual_10gbe_striped` produces bit-exact parity vs 1-Mac and `single_10gbe`.
// ============================================================================
namespace afd_dual_reduce {

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, sizeof(b));
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // Canonical QNaN
    return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

static inline void reduce_f32_pair_to_bf16(
        const float* y0_rank0, const float* y1_rank1, uint16_t* dst_bf16, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst_bf16[i] = f32_to_bf16_rne(y0_rank0[i] + y1_rank1[i]);
    }
}

static inline void convert_f32_to_bf16(const float* y_f32, uint16_t* dst_bf16, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst_bf16[i] = f32_to_bf16_rne(y_f32[i]);
    }
}

} // namespace afd_dual_reduce

struct AfdDualNicConfig {
    bool enabled = false;
    std::string nic0_iface;
    std::string nic0_src_ip;
    std::string nic1_iface;
    std::string nic1_src_ip;
    std::string peer1_host;
    uint16_t peer1_port = 0;
};

class AfdMacClient {
public:
    static constexpr uint32_t NUM_SOCKS = 2;
    static constexpr uint32_t AFD_CAP_PROBE_ONLY = 0x00000100u;
    static_assert(AFD_CAP_PROBE_ONLY == static_cast<uint32_t>(::AFD_CAP_PROBE_ONLY),
                  "AfdMacClient::AFD_CAP_PROBE_ONLY must match proto/afd_protocol.h");

    std::string host;
    uint16_t port = AFD_DEFAULT_PORT;
    uint16_t transport = 0; // TCP only
    uint32_t mtu = 1500;
    bool prefill_compress = true;
    bool fp8_wire_prefill = false; // Strictly opt-in (BF16 raw wire default; FP8 wire is lossy)
    bool wts_prescaled = true;     // Default true (DS41/MiniMax/Nemotron/Inkling2 pre-scale router weights); Ergo sets false so Mac applies sqrt(8).
    bool dual_striped = false;     // Dual 10GbE striped direct RTX <-> Rank 0 & Rank 1 EP=2
    std::string peer1_host;
    uint16_t peer1_port = AFD_DEFAULT_PORT;
    std::string nic0_iface;
    std::string nic0_src_ip;
    std::string nic1_iface;
    std::string nic1_src_ip;

    // Runtime model geometry (set by ModelSpec or negotiated via AFD_OP_MODEL_INFO)
    uint32_t hidden_dim = 0;
    uint32_t topk = 0;
    uint32_t peer_cap_flags = AFD_CAP_NONE;
    uint32_t peer1_cap_flags = AFD_CAP_NONE;

    int tcp_fd[NUM_SOCKS] = { -1, -1 };
    int tcp_fd_peer1[NUM_SOCKS] = { -1, -1 };
    sockaddr_in peer_addr{};
    std::mutex sock_mu[NUM_SOCKS];
    std::atomic<uint32_t> seq_gen{ 1 };

    // Lossless BF16 byte-shuffle + zstd-1 compressor (RTX -> Mac prefill fallback)
    ZstdWireCompressor zstd;

    // Dynamic libz uncompress for Mac -> RTX prefill (AFD_FLAG_ZLIB_SHUFFLE)
    using fn_uncompress = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long);
    void* zlib_dl = nullptr;
    fn_uncompress p_uncompress = nullptr;

    // Preallocated per-microbatch wire staging buffers
    std::vector<uint8_t> tx_buf[NUM_SOCKS];
    std::vector<uint8_t> rx_buf[NUM_SOCKS];
    std::vector<float>   peer0_y_f32[NUM_SOCKS];
    std::vector<float>   peer1_y_f32[NUM_SOCKS];
    std::vector<uint8_t> decomp_raw[8];

    // Persistent per-microbatch Rank 1 leg worker for zero-spawn parallel dual-10GbE TX + RX
    struct DualLegJob {
        int fd = -1;
        uint32_t seq_id = 0;
        uint16_t flags = 0;
        uint16_t layer_id = 0;
        uint16_t mb_id = 0;
        uint32_t n_rows = 0;
        uint32_t hidden_dim = 0;
        const uint32_t* ids = nullptr;
        size_t ids_b = 0;
        const float* wts = nullptr;
        size_t wts_b = 0;
        const void* x_ptr = nullptr;
        size_t x_b = 0;
        const uint8_t* raw_tx_buf = nullptr; // non-null for zstd pre-serialized frame
        size_t raw_tx_len = 0;
        std::vector<float>* y_f32_dst = nullptr;
        // Outputs written by worker before rx_done = true
        AfdMoeRespMeta rmeta{};
        bool all_zero = false;
        size_t tx_bytes = 0;
        size_t rx_bytes = 0;
    };

    struct DualLegWorker {
        std::mutex mu;
        std::condition_variable cv_worker;
        std::condition_variable cv_caller;
        std::thread thr;
        bool started = false;
        bool stop = false;
        bool has_job = false;
        bool tx_done = true;
        bool rx_done = true;
        std::string tx_err;
        std::string rx_err;
        DualLegJob job{};

        void start() {
            if (started) return;
            stop = false;
            has_job = false;
            tx_done = true;
            rx_done = true;
            thr = std::thread([this]() { loop(); });
            started = true;
        }

        void shutdown() {
            if (!started) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_worker.notify_one();
            if (thr.joinable()) thr.join();
            started = false;
        }

        void submit(const DualLegJob& j) {
            {
                std::lock_guard<std::mutex> lk(mu);
                job = j;
                tx_done = false;
                rx_done = false;
                tx_err.clear();
                rx_err.clear();
                has_job = true;
            }
            cv_worker.notify_one();
        }

        std::string wait_tx() {
            std::unique_lock<std::mutex> lk(mu);
            cv_caller.wait(lk, [this]() { return tx_done; });
            return tx_err;
        }

        std::string wait_rx(DualLegJob& out) {
            std::unique_lock<std::mutex> lk(mu);
            cv_caller.wait(lk, [this]() { return rx_done; });
            out = job;
            return rx_err;
        }

        void loop() {
            while (true) {
                DualLegJob cur{};
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_worker.wait(lk, [this]() { return stop || has_job; });
                    if (stop) return;
                    cur = job;
                }
                std::string te;
                std::string re;
                try {
                    if (cur.raw_tx_buf != nullptr) {
                        AfdMacClient::send_all(cur.fd, cur.raw_tx_buf, cur.raw_tx_len);
                        cur.tx_bytes = cur.raw_tx_len;
                    } else {
                        AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, cur.flags, cur.seq_id,
                                        static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + cur.ids_b + cur.wts_b + cur.x_b) };
                        AfdMoeReqMeta meta{ cur.layer_id, cur.mb_id, cur.n_rows };
                        struct iovec iov[5];
                        iov[0] = { &hdr, sizeof(hdr) };
                        iov[1] = { &meta, sizeof(meta) };
                        iov[2] = { const_cast<uint32_t*>(cur.ids), cur.ids_b };
                        iov[3] = { const_cast<float*>(cur.wts), cur.wts_b };
                        iov[4] = { const_cast<void*>(cur.x_ptr), cur.x_b };
                        cur.tx_bytes = sizeof(hdr) + sizeof(meta) + cur.ids_b + cur.wts_b + cur.x_b;
                        AfdMacClient::writev_all(cur.fd, iov, 5);
                    }
                } catch (const std::exception& e) {
                    te = std::string("Rank 1 dual-10GbE TX failed: ") + e.what();
                }

                {
                    std::lock_guard<std::mutex> lk(mu);
                    tx_err = te;
                    tx_done = true;
                }
                cv_caller.notify_one();

                if (te.empty()) {
                    try {
                        AfdWireHdr rh{};
                        AfdMoeRespMeta rmeta{};
                        AfdMacClient::recv_all(cur.fd, &rh, sizeof(rh));
                        if (rh.magic != AFD_WIRE_MAGIC || rh.op != AFD_OP_MOE_RESP || rh.seq_id != cur.seq_id) {
                            throw std::runtime_error("bad Rank 1 AFD_OP_MOE_RESP header");
                        }
                        if ((rh.flags & AFD_FLAG_DUAL_STRIPED) == 0u) {
                            throw std::runtime_error("Rank 1 response missing AFD_FLAG_DUAL_STRIPED");
                        }
                        if (rh.payload_len < sizeof(AfdMoeRespMeta)) {
                            throw std::runtime_error("Rank 1 AFD MoE resp truncated payload");
                        }
                        AfdMacClient::recv_all(cur.fd, &rmeta, sizeof(rmeta));
                        if (rmeta.status != 0 || rmeta.n_rows != cur.n_rows) {
                            throw std::runtime_error("Rank 1 AFD Mac worker returned error status");
                        }
                        const size_t body_len = rh.payload_len - sizeof(AfdMoeRespMeta);
                        const bool is_zero = (rh.flags & AFD_FLAG_PARTIAL_ALL_ZERO) != 0u;
                        const size_t exp_f32_b = afd_wire_f32_bytes(cur.n_rows, cur.hidden_dim);
                        if (is_zero) {
                            if (body_len != 0) throw std::runtime_error("Rank 1 ALL_ZERO resp had non-zero body");
                        } else {
                            if (body_len != exp_f32_b) throw std::runtime_error("Rank 1 FP32 partial resp length mismatch");
                            const size_t elems = static_cast<size_t>(cur.n_rows) * static_cast<size_t>(cur.hidden_dim);
                            if (cur.y_f32_dst->size() < elems) cur.y_f32_dst->resize(elems);
                            AfdMacClient::recv_all(cur.fd, cur.y_f32_dst->data(), exp_f32_b);
                        }
                        cur.rmeta = rmeta;
                        cur.all_zero = is_zero;
                        cur.rx_bytes = sizeof(rh) + rh.payload_len;
                    } catch (const std::exception& e) {
                        re = std::string("Rank 1 dual-10GbE RX failed: ") + e.what();
                    }
                } else {
                    re = te;
                }

                {
                    std::lock_guard<std::mutex> lk(mu);
                    job = cur;
                    rx_err = re;
                    rx_done = true;
                    has_job = false;
                }
                cv_caller.notify_one();
            }
        }
    };
    DualLegWorker peer1_worker[NUM_SOCKS];

    // Cumulative wire & Mac telemetry
    std::atomic<uint64_t> total_mac_gpu_us{ 0 };
    std::atomic<uint64_t> total_mac_wall_us{ 0 };
    std::atomic<uint64_t> total_wire_rtt_us{ 0 };
    std::atomic<uint64_t> total_recv_blocked_us{ 0 };
    std::atomic<uint64_t> total_tx_bytes{ 0 };
    std::atomic<uint64_t> total_rx_bytes{ 0 };
    std::atomic<uint64_t> total_fp8_wire_calls{ 0 };
    // Cached Mac worker health from initial handshake (keeps /afd_stats 100% lock-free mid-decode)
    AfdHealthResp cached_health{};
    AfdHealthResp cached_health_peer1{};
    AfdModelInfoResp cached_model_info{};
    AfdModelInfoResp cached_model_info_peer1{};

    AfdMacClient() {
        zlib_dl = dlopen("libz.so.1", RTLD_NOW);
        if (!zlib_dl) zlib_dl = dlopen("/lib/x86_64-linux-gnu/libz.so.1", RTLD_NOW);
        if (!zlib_dl) zlib_dl = dlopen("/usr/lib/x86_64-linux-gnu/libz.so.1", RTLD_NOW);
        if (!zlib_dl) zlib_dl = dlopen("/lib/aarch64-linux-gnu/libz.so.1", RTLD_NOW);
        if (!zlib_dl) zlib_dl = dlopen("/usr/lib/aarch64-linux-gnu/libz.so.1", RTLD_NOW);
        if (zlib_dl) {
            p_uncompress = reinterpret_cast<fn_uncompress>(dlsym(zlib_dl, "uncompress"));
        }
        for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
            tx_buf[i].reserve(32 * 1024 * 1024);
            rx_buf[i].reserve(32 * 1024 * 1024);
        }
    }

    ~AfdMacClient() {
        disconnect();
        if (zlib_dl) dlclose(zlib_dl);
    }

    void set_model_dims(uint32_t hidden, uint32_t k_active) {
        hidden_dim = hidden;
        topk = k_active;
    }

    void disconnect() {
        // Shut down peer-1 sockets BEFORE joining leg threads so a dead/stalled Rank 1
        // unblocks any in-flight send()/recv() immediately without fd-reuse races.
        for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
            if (tcp_fd_peer1[i] >= 0) ::shutdown(tcp_fd_peer1[i], SHUT_RDWR);
        }
        for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
            peer1_worker[i].shutdown();
        }
        for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
            if (tcp_fd[i] >= 0) { close(tcp_fd[i]); tcp_fd[i] = -1; }
            if (tcp_fd_peer1[i] >= 0) { close(tcp_fd_peer1[i]); tcp_fd_peer1[i] = -1; }
        }
        dual_striped = false;
    }

    static int connect_one_tcp(const std::string& ip, uint16_t p,
                               const std::string& iface = "",
                               const std::string& src_ip = "") {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) throw std::runtime_error("socket() failed");
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
        setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
#ifdef SO_BUSY_POLL
        int busy_us = 50;
        if (setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_us, sizeof(busy_us)) != 0) {
            static std::atomic<bool> warned_bp{ false };
            if (!warned_bp.exchange(true, std::memory_order_relaxed)) {
                fprintf(stderr, "[afd_client] WARNING: setsockopt(SO_BUSY_POLL=%d) failed: %s (pass --cap-add=NET_ADMIN in Docker to activate low-latency busy-poll)\n",
                        busy_us, strerror(errno));
            }
        }
#endif
        if (!iface.empty()) {
#ifdef SO_BINDTODEVICE
            if (iface.size() >= 32) {
                close(fd);
                throw std::runtime_error("SO_BINDTODEVICE interface name too long: " + iface);
            }
            char ifbuf[32] = {};
            memcpy(ifbuf, iface.data(), iface.size());
            if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, ifbuf, static_cast<socklen_t>(iface.size() + 1)) != 0) {
                int e = errno;
                close(fd);
                throw std::runtime_error("setsockopt(SO_BINDTODEVICE=" + iface + ") failed: " + strerror(e));
            }
#else
            fprintf(stderr, "[afd_client] NOTE: SO_BINDTODEVICE unsupported on this OS; ignoring iface=%s\n", iface.c_str());
#endif
        }
        int bsz = 8 * 1024 * 1024;
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bsz, sizeof(bsz));
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bsz, sizeof(bsz));

        if (!src_ip.empty()) {
            sockaddr_in src_addr{};
            src_addr.sin_family = AF_INET;
            src_addr.sin_port = 0;
            if (inet_pton(AF_INET, src_ip.c_str(), &src_addr.sin_addr) != 1) {
                close(fd);
                throw std::runtime_error("invalid NIC source IP: " + src_ip);
            }
            if (bind(fd, reinterpret_cast<sockaddr*>(&src_addr), sizeof(src_addr)) != 0) {
                int e = errno;
                close(fd);
                throw std::runtime_error("bind(src_ip=" + src_ip + ") failed: " + strerror(e));
            }
        }

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(p);
        if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) {
            close(fd);
            throw std::runtime_error("invalid peer IP: " + ip);
        }
        if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            int e = errno;
            close(fd);
            throw std::runtime_error("TCP connect to " + ip + ":" + std::to_string(p) + " failed: " + strerror(e));
        }
        return fd;
    }

    bool query_model_info_fd(int fd, AfdModelInfoResp& out) {
        uint32_t seq = seq_gen.fetch_add(1, std::memory_order_relaxed);
        AfdWireHdr h{ AFD_WIRE_MAGIC, AFD_OP_MODEL_INFO, 0, seq, 0 };
        send_all(fd, &h, sizeof(h));
        AfdWireHdr rh{};
        recv_all(fd, &rh, sizeof(rh));
        if (rh.magic != AFD_WIRE_MAGIC || rh.op != AFD_OP_MODEL_INFO || rh.seq_id != seq || rh.flags != 0 || rh.payload_len != sizeof(AfdModelInfoResp)) {
            if (rh.payload_len > 0 && rh.payload_len <= 65536) {
                std::vector<uint8_t> drain(rh.payload_len);
                recv_all(fd, drain.data(), rh.payload_len);
            }
            return false;
        }
        recv_all(fd, &out, sizeof(out));
        return true;
    }

    bool query_model_info(AfdModelInfoResp& out) {
        std::lock_guard<std::mutex> lk(sock_mu[0]);
        return query_model_info_fd(tcp_fd[0], out);
    }

    static void authenticate_socket(int fd, uint32_t seq, const std::string& token) {
        if (token.empty()) return;
        if (token.size() > AFD_HELLO_MAX_TOKEN_LEN) {
            throw std::runtime_error("AFD auth token exceeds AFD_HELLO_MAX_TOKEN_LEN");
        }
        AfdWireHdr h{ AFD_WIRE_MAGIC, AFD_OP_HELLO, 0, seq, static_cast<uint32_t>(token.size()) };
        send_all(fd, &h, sizeof(h));
        send_all(fd, token.data(), token.size());
        AfdWireHdr rh{};
        recv_all(fd, &rh, sizeof(rh));
        if (rh.magic != AFD_WIRE_MAGIC || rh.op != AFD_OP_HELLO || rh.seq_id != seq || rh.flags != 0 || rh.payload_len != sizeof(AfdHelloResp)) {
            throw std::runtime_error("AFD_OP_HELLO handshake failed (unexpected response)");
        }
        AfdHelloResp resp{};
        recv_all(fd, &resp, sizeof(resp));
        if (resp.status != AFD_STATUS_OK) {
            throw std::runtime_error("AFD_OP_HELLO authentication rejected (token mismatch)");
        }
        if (resp.wire_version != AFD_PROTO_VERSION) {
            throw std::runtime_error("Mac worker speaks AFD protocol v" + std::to_string(resp.wire_version) +
                                     ", coordinator requires v" + std::to_string(AFD_PROTO_VERSION) +
                                     " — upgrade both hosts to matching HybridAFD release");
        }
    }

    static AfdDualNicConfig resolve_dual_nic_config(const AfdDualNicConfig* explicit_cfg, uint16_t default_port) {
        AfdDualNicConfig out{};
        if (explicit_cfg) out = *explicit_cfg;
        if (!out.enabled) {
            if (const char* ev = getenv("AFD_LINK_TOPOLOGY")) {
                if (strcmp(ev, "dual_10gbe_striped") == 0 || strcmp(ev, "1") == 0) {
                    out.enabled = true;
                }
            }
        }
        auto fill_env = [](std::string& dst, const char* name) {
            if (dst.empty()) {
                if (const char* ev = getenv(name)) {
                    if (ev[0] != '\0') dst = ev;
                }
            }
        };
        fill_env(out.nic0_iface, "AFD_NIC0_IFACE");
        fill_env(out.nic0_src_ip, "AFD_NIC0_SRC_IP");
        fill_env(out.nic1_iface, "AFD_NIC1_IFACE");
        fill_env(out.nic1_src_ip, "AFD_NIC1_SRC_IP");
        fill_env(out.peer1_host, "AFD_PEER1_HOST");
        if (out.peer1_port == 0) {
            if (const char* ev = getenv("AFD_PEER1_PORT")) {
                int pv = atoi(ev);
                if (pv > 0 && pv <= 65535) out.peer1_port = static_cast<uint16_t>(pv);
            }
        }
        if (out.peer1_port == 0) out.peer1_port = default_port;
        return out;
    }

    void connect_peer(const std::string& ip, uint16_t p, uint16_t tr, uint32_t m, bool comp,
                      uint32_t req_hidden = 0, uint32_t req_topk = 0, bool want_fp8_wire = false,
                      const AfdDualNicConfig* explicit_dual = nullptr,
                      uint32_t req_inter = 0, uint32_t req_experts = 0, uint32_t req_layers = 0,
                      uint32_t req_quant = AFD_QUANT_MXFP4) {
        (void)tr;
        disconnect();
        host = ip;
        port = p;
        transport = 0; // TCP only
        mtu = m;
        prefill_compress = comp;
        if (req_hidden > 0) hidden_dim = req_hidden;
        if (req_topk > 0) topk = req_topk;

        const AfdDualNicConfig dcfg = resolve_dual_nic_config(explicit_dual, p);
        dual_striped = dcfg.enabled;
        nic0_iface = dcfg.nic0_iface;
        nic0_src_ip = dcfg.nic0_src_ip;
        nic1_iface = dcfg.nic1_iface;
        nic1_src_ip = dcfg.nic1_src_ip;
        peer1_host = dcfg.peer1_host;
        peer1_port = dcfg.peer1_port;

        if (dual_striped && peer1_host.empty()) {
            throw std::runtime_error("dual_10gbe_striped requires AFD_PEER1_HOST / peer1_host (Rank 1 Mac IP)");
        }

        memset(&peer_addr, 0, sizeof(peer_addr));
        peer_addr.sin_family = AF_INET;
        peer_addr.sin_port = htons(p);
        inet_pton(AF_INET, ip.c_str(), &peer_addr.sin_addr);

        std::string token;
        if (const char* ev = getenv("HYBRIDAFD_TOKEN")) {
            token = ev;
        } else if (const char* ev2 = getenv("AFD_TOKEN")) {
            token = ev2;
        }

        for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
            tcp_fd[i] = connect_one_tcp(ip, p, nic0_iface, nic0_src_ip);
            authenticate_socket(tcp_fd[i], seq_gen.fetch_add(1, std::memory_order_relaxed), token);
        }
        if (dual_striped) {
            for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
                tcp_fd_peer1[i] = connect_one_tcp(peer1_host, peer1_port, nic1_iface, nic1_src_ip);
                authenticate_socket(tcp_fd_peer1[i], seq_gen.fetch_add(1, std::memory_order_relaxed), token);
            }
        }

        AfdHealthResp hr = health_fd(tcp_fd[0]);
        cached_health = hr;
        if (hr.status != AFD_STATUS_OK) {
            throw std::runtime_error("AFD Rank 0 Mac worker reported unhealthy status=" + std::to_string(hr.status));
        }

        // Negotiate model dimensions, capabilities, and protocol version via mandatory AFD_OP_MODEL_INFO
        AfdModelInfoResp mi{};
        if (!query_model_info(mi)) {
            throw std::runtime_error("AFD Rank 0 Mac worker failed mandatory AFD_OP_MODEL_INFO handshake");
        }
        if (mi.wire_version != AFD_PROTO_VERSION) {
            throw std::runtime_error("Mac worker speaks AFD protocol v" + std::to_string(mi.wire_version) +
                                     ", coordinator requires v" + std::to_string(AFD_PROTO_VERSION) +
                                     " — upgrade both hosts to matching HybridAFD release");
        }
        if ((mi.cap_flags & AFD_CAP_PROBE_ONLY) != 0u) {
            throw std::runtime_error("AFD Rank 0 Mac worker is running in weightless --probe-only mode "
                                     "(AFD_CAP_PROBE_ONLY=0x100 set) — restart worker with model weights before serving");
        }
        const auto validate_lanes = [&](const AfdModelInfoResp& model, const int* sockets) {
            if (req_quant > AFD_QUANT_NVFP4 || model.fp4_mode != req_quant ||
                !model.inter_dim || !model.num_experts || !model.total_layers ||
                !model.topk || model.topk > model.num_experts || !model.hidden_dim ||
                (req_inter && model.inter_dim != req_inter) ||
                (req_experts && model.num_experts != req_experts) ||
                (req_layers && model.total_layers != req_layers) ||
                (req_hidden && model.hidden_dim != req_hidden) ||
                (req_topk && model.topk != req_topk))
                throw std::runtime_error("AFD worker model geometry or expert quantization mismatch");
            if (const char* q = getenv("AFD_REMOTE_QUANT")) {
                const char* local = req_quant == AFD_QUANT_MXFP4 ? "mxfp4" : "nvfp4";
                if (*q && std::string(q) != local)
                    throw std::runtime_error("AFD_REMOTE_QUANT mixed precision is unsupported for this model");
            }
            for (uint32_t i = 1; i < NUM_SOCKS; ++i) {
                AfdModelInfoResp lane{};
                if (!query_model_info_fd(sockets[i], lane) || memcmp(&model, &lane, sizeof(lane)) != 0)
                    throw std::runtime_error("AFD data lanes disagree on model identity");
            }
        };
        validate_lanes(mi, tcp_fd);
        cached_model_info = mi;
        if (hidden_dim == 0) hidden_dim = mi.hidden_dim;
        if (topk == 0) topk = mi.topk;
        peer_cap_flags = mi.cap_flags;
        if (mi.hidden_dim != 0 && hidden_dim != mi.hidden_dim) {
            throw std::runtime_error("AFD peer hidden_dim mismatch: local=" + std::to_string(hidden_dim) +
                                     " peer=" + std::to_string(mi.hidden_dim));
        }
        if (mi.topk != 0 && topk != mi.topk) {
            throw std::runtime_error("AFD peer topk mismatch: local=" + std::to_string(topk) +
                                     " peer=" + std::to_string(mi.topk));
        }
        if (hidden_dim == 0 || topk == 0) {
            throw std::runtime_error("AFD client hidden_dim/topk uninitialized (supply via ModelSpec or AFD_OP_MODEL_INFO)");
        }

        if (dual_striped) {
            AfdHealthResp hr1 = health_fd(tcp_fd_peer1[0]);
            cached_health_peer1 = hr1;
            if (hr1.status != AFD_STATUS_OK) {
                throw std::runtime_error("AFD Rank 1 Mac worker reported unhealthy status=" + std::to_string(hr1.status));
            }
            if (hr1.start_layer != hr.start_layer || hr1.num_layers != hr.num_layers) {
                throw std::runtime_error("AFD Rank 0 / Rank 1 layer range mismatch in dual_10gbe_striped mode");
            }
            AfdModelInfoResp mi1{};
            if (!query_model_info_fd(tcp_fd_peer1[0], mi1)) {
                throw std::runtime_error("dual_10gbe_striped requires AFD_OP_MODEL_INFO support on both Mac ranks");
            }
            if (mi1.wire_version != AFD_PROTO_VERSION) {
                throw std::runtime_error("Mac worker speaks AFD protocol v" + std::to_string(mi1.wire_version) +
                                         ", coordinator requires v" + std::to_string(AFD_PROTO_VERSION) +
                                         " — upgrade both hosts to matching HybridAFD release");
            }
            if ((mi1.cap_flags & AFD_CAP_PROBE_ONLY) != 0u) {
                throw std::runtime_error("AFD Rank 1 Mac worker is running in weightless --probe-only mode "
                                         "(AFD_CAP_PROBE_ONLY=0x100 set) — restart worker with model weights before serving");
            }
            validate_lanes(mi1, tcp_fd_peer1);
            if (mi1.fp4_mode != mi.fp4_mode || mi1.inter_dim != mi.inter_dim || mi1.total_layers != mi.total_layers ||
                mi1.num_experts != mi.num_experts || mi1.hidden_dim != mi.hidden_dim || mi1.topk != mi.topk)
                throw std::runtime_error("AFD worker ranks disagree on model identity");
            cached_model_info_peer1 = mi1;
            peer1_cap_flags = mi1.cap_flags;
            if ((peer_cap_flags & AFD_CAP_DUAL_STRIPED) == 0u || (peer1_cap_flags & AFD_CAP_DUAL_STRIPED) == 0u) {
                throw std::runtime_error("Both Mac workers must be launched with --ep-world 2 --link-topology dual_10gbe_striped");
            }
            if (mi1.hidden_dim != hidden_dim || mi1.topk != topk || mi1.total_layers != mi.total_layers) {
                throw std::runtime_error("AFD Rank 1 model geometry mismatch vs Rank 0");
            }
            // Start persistent zero-spawn Rank 1 worker threads & pre-reserve FP32 partial buffers
            const size_t reserve_f32 = static_cast<size_t>(AFD_MAX_DECODE_ROWS) * static_cast<size_t>(hidden_dim);
            for (uint32_t i = 0; i < NUM_SOCKS; ++i) {
                peer0_y_f32[i].reserve(reserve_f32);
                peer1_y_f32[i].reserve(reserve_f32);
                peer1_worker[i].start();
            }
        }

        // Default BF16 raw lossless wire; FP8 wire is strictly opt-in (forbidden in dual_10gbe_striped)
        if (dual_striped) {
            fp8_wire_prefill = false;
        } else {
            bool peer_fp8 = (peer_cap_flags & AFD_CAP_FP8_WIRE) != 0u;
            fp8_wire_prefill = want_fp8_wire && peer_fp8;
            if (const char* ev = getenv("AFD_FP8_WIRE")) {
                fp8_wire_prefill = (atoi(ev) != 0) && peer_fp8;
            }
        }

        if (dual_striped) {
            fprintf(stderr,
                    "[afd_client] connected dual_10gbe_striped: Rank0=%s:%u (nic0=%s/%s) + Rank1=%s:%u (nic1=%s/%s) "
                    "(layers=[%u..%u), hidden=%u, topk=%u, wire=bf16+f32-partial-exact, auth=%s, zstd=%d)\n",
                    ip.c_str(), p,
                    nic0_iface.empty() ? "auto" : nic0_iface.c_str(),
                    nic0_src_ip.empty() ? "auto" : nic0_src_ip.c_str(),
                    peer1_host.c_str(), peer1_port,
                    nic1_iface.empty() ? "auto" : nic1_iface.c_str(),
                    nic1_src_ip.empty() ? "auto" : nic1_src_ip.c_str(),
                    hr.start_layer, hr.start_layer + hr.num_layers,
                    hidden_dim, topk,
                    token.empty() ? "none" : "token",
                    zstd.available ? 1 : 0);
        } else {
            fprintf(stderr,
                    "[afd_client] connected to Mac worker %s:%u (transport=tcp, mtu=%u, layers=[%u..%u), "
                    "hidden=%u, topk=%u, wire=%s, auth=%s, metal=%.2f GiB, sim256=%u, zstd=%d, zlib=%d)\n",
                    ip.c_str(), p, mtu,
                    hr.start_layer, hr.start_layer + hr.num_layers,
                    hidden_dim, topk, fp8_wire_prefill ? "fp8-optin" : "bf16",
                    token.empty() ? "none" : "token",
                    hr.metal_active_bytes / double(1ULL << 30), hr.simulate_256gb,
                    zstd.available ? 1 : 0, p_uncompress != nullptr ? 1 : 0);
        }
    }

    static void send_all(int fd, const void* data, size_t len) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("send() failed: ") + strerror(errno));
            }
            if (n == 0) throw std::runtime_error("send() peer closed");
            off += (size_t)n;
        }
    }

    static void writev_all(int fd, struct iovec* iov, int iovcnt) {
        int idx = 0;
        while (idx < iovcnt) {
            ssize_t n = writev(fd, iov + idx, iovcnt - idx);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("writev() failed: ") + strerror(errno));
            }
            if (n == 0) throw std::runtime_error("writev() peer closed");
            size_t rem = (size_t)n;
            while (idx < iovcnt && rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                ++idx;
            }
            if (idx < iovcnt && rem > 0) {
                iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + rem;
                iov[idx].iov_len -= rem;
            }
        }
    }

    static void recv_all(int fd, void* data, size_t len) {
        uint8_t* p = reinterpret_cast<uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            ssize_t n = recv(fd, p + off, len - off, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("recv() failed: ") + strerror(errno));
            }
            if (n == 0) throw std::runtime_error("recv() peer closed");
            off += (size_t)n;
#ifdef TCP_QUICKACK
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
        }
    }

    AfdHealthResp health_fd(int fd) {
        uint32_t seq = seq_gen.fetch_add(1, std::memory_order_relaxed);
        AfdWireHdr h{ AFD_WIRE_MAGIC, AFD_OP_HEALTH, 0, seq, 0 };
        send_all(fd, &h, sizeof(h));
        AfdWireHdr rh{};
        recv_all(fd, &rh, sizeof(rh));
        if (rh.magic != AFD_WIRE_MAGIC || rh.op != AFD_OP_HEALTH || rh.payload_len != sizeof(AfdHealthResp)) {
            throw std::runtime_error("bad AFD_OP_HEALTH response");
        }
        AfdHealthResp resp{};
        recv_all(fd, &resp, sizeof(resp));
        return resp;
    }

    AfdHealthResp health() {
        std::lock_guard<std::mutex> lk(sock_mu[0]);
        AfdHealthResp r0 = health_fd(tcp_fd[0]);
        if (dual_striped && tcp_fd_peer1[0] >= 0) {
            AfdHealthResp r1 = health_fd(tcp_fd_peer1[0]);
            if (r1.status != AFD_STATUS_OK) r0.status = r1.status;
        }
        return r0;
    }

    void reset_stats() {
        total_mac_gpu_us.store(0, std::memory_order_relaxed);
        total_mac_wall_us.store(0, std::memory_order_relaxed);
        total_wire_rtt_us.store(0, std::memory_order_relaxed);
        total_recv_blocked_us.store(0, std::memory_order_relaxed);
        total_tx_bytes.store(0, std::memory_order_relaxed);
        total_rx_bytes.store(0, std::memory_order_relaxed);
        total_fp8_wire_calls.store(0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(sock_mu[0]);
        auto reset_one = [&](int fd) {
            uint32_t seq = seq_gen.fetch_add(1, std::memory_order_relaxed);
            AfdWireHdr h{ AFD_WIRE_MAGIC, AFD_OP_RESET_STATS, 0, seq, 0 };
            send_all(fd, &h, sizeof(h));
            AfdWireHdr rh{};
            recv_all(fd, &rh, sizeof(rh));
            AfdHealthResp resp{};
            if (rh.payload_len == sizeof(resp)) recv_all(fd, &resp, sizeof(resp));
        };
        reset_one(tcp_fd[0]);
        if (dual_striped && tcp_fd_peer1[0] >= 0) {
            reset_one(tcp_fd_peer1[0]);
        }
    }

    static inline void unshuffle_bf16(const uint8_t* hi, const uint8_t* lo, uint16_t* dst, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<uint16_t>((uint16_t(hi[i]) << 8) | uint16_t(lo[i]));
        }
    }

    void decompress_zlib_rows(const uint8_t* comp, size_t comp_len, uint32_t n_rows, uint16_t* y_dst) {
        if (!p_uncompress || comp_len < sizeof(AfdCompHdr)) throw std::runtime_error("zlib uncompress unavailable");
        AfdCompHdr ch{};
        memcpy(&ch, comp, sizeof(ch));
        if (ch.num_blocks == 0 || ch.num_blocks > 8 || ch.total_rows != n_rows) throw std::runtime_error("bad zlib CompHdr");
        size_t descs_off = sizeof(AfdCompHdr);
        size_t data_off = descs_off + (size_t)ch.num_blocks * sizeof(AfdCompBlock);
        if (data_off > comp_len) throw std::runtime_error("zlib CompBlock table truncated");
        AfdCompBlock blks[8];
        memcpy(blks, comp + descs_off, (size_t)ch.num_blocks * sizeof(AfdCompBlock));
        size_t blk_offs[8];
        size_t covered_rows = 0;
        for (uint32_t bi = 0; bi < ch.num_blocks; ++bi) {
            const auto& b = blks[bi];
            if (b.row_count == 0 || (size_t)b.row_offset > (size_t)n_rows || (size_t)b.row_count > (size_t)n_rows - (size_t)b.row_offset) {
                throw std::runtime_error("zlib CompBlock row range out of bounds");
            }
            size_t expect_raw = (size_t)b.row_count * (size_t)hidden_dim * 2u;
            if ((size_t)b.raw_bytes != expect_raw) throw std::runtime_error("zlib CompBlock raw_bytes mismatch");
            if ((size_t)b.comp_bytes > comp_len - data_off) throw std::runtime_error("zlib CompBlock payload out of bounds");
            for (uint32_t bj = 0; bj < bi; ++bj) {
                size_t o0 = blks[bj].row_offset;
                size_t o1 = o0 + blks[bj].row_count;
                size_t r0 = b.row_offset;
                size_t r1 = r0 + b.row_count;
                if (r0 < o1 && o0 < r1) throw std::runtime_error("zlib CompBlock overlapping row range");
            }
            blk_offs[bi] = data_off;
            data_off += b.comp_bytes;
            covered_rows += b.row_count;
        }
        if (covered_rows != (size_t)n_rows || data_off != comp_len) {
            throw std::runtime_error("zlib CompBlock row coverage or payload length mismatch");
        }
        std::atomic<bool> decomp_failed{false};
        auto run_blk = [&](uint32_t bi) {
            const auto& b = blks[bi];
            if (decomp_raw[bi].size() < b.raw_bytes) decomp_raw[bi].resize(b.raw_bytes);
            unsigned long dst_len = b.raw_bytes;
            int rc = p_uncompress(decomp_raw[bi].data(), &dst_len, comp + blk_offs[bi], b.comp_bytes);
            if (rc != 0 || dst_len != b.raw_bytes) {
                decomp_failed.store(true, std::memory_order_relaxed);
                return;
            }
            size_t cnt = (size_t)b.row_count * hidden_dim;
            unshuffle_bf16(decomp_raw[bi].data(), decomp_raw[bi].data() + cnt, y_dst + (size_t)b.row_offset * hidden_dim, cnt);
        };
        if (ch.num_blocks == 1) {
            run_blk(0);
        } else {
            zstd.run_parallel(ch.num_blocks, run_blk);
        }
        if (decomp_failed.load(std::memory_order_relaxed)) {
            throw std::runtime_error("zlib uncompress failed");
        }
    }

    void quantize_fp8_rows(uint32_t n_rows, const uint16_t* x_bf16, float* scales, uint8_t* dst_fp8) {
        uint32_t nt = (n_rows >= 64u) ? std::min<uint32_t>(8u, n_rows / 8u) : 1u;
        if (nt <= 1u) {
            afd_fp8_wire::quant_rows_range(x_bf16, hidden_dim, 0, n_rows, scales, dst_fp8);
            return;
        }
        zstd.run_parallel(nt, [&](uint32_t bi) {
            uint32_t r0 = (n_rows * bi) / nt;
            uint32_t r1 = (n_rows * (bi + 1u)) / nt;
            afd_fp8_wire::quant_rows_range(x_bf16, hidden_dim, r0, r1, scales, dst_fp8);
        });
    }

    void dequantize_fp8_rows(uint32_t n_rows, const float* scales, const uint8_t* src_fp8, uint16_t* y_bf16) {
        uint32_t nt = (n_rows >= 64u) ? std::min<uint32_t>(8u, n_rows / 8u) : 1u;
        if (nt <= 1u) {
            afd_fp8_wire::dequant_rows_range(scales, src_fp8, hidden_dim, 0, n_rows, y_bf16);
            return;
        }
        zstd.run_parallel(nt, [&](uint32_t bi) {
            uint32_t r0 = (n_rows * bi) / nt;
            uint32_t r1 = (n_rows * (bi + 1u)) / nt;
            afd_fp8_wire::dequant_rows_range(scales, src_fp8, hidden_dim, r0, r1, y_bf16);
        });
    }

    // Async split-phase TCP RPC (send_moe + recv_moe) so RTX compute & 2-MB ping-pong overlap 100%!
    struct PendingRpc {
        uint32_t mb = 0;
        uint32_t seq_id = 0;
        uint32_t n_rows = 0;
        uint16_t layer_id = 0;
        bool is_prefill = false;
        uint64_t t_send_ns = 0;
    };

    PendingRpc send_moe(
            uint32_t mb_id, uint16_t layer_id, uint32_t n_rows,
            const uint32_t* ids, const float* wts, const uint16_t* x_bf16,
            bool is_prefill) {
        const uint32_t mb = mb_id & 1u;
        const uint32_t seq = seq_gen.fetch_add(1, std::memory_order_relaxed);
        const size_t ids_b = (size_t)n_rows * topk * sizeof(uint32_t);
        const size_t wts_b = (size_t)n_rows * topk * sizeof(float);
        const size_t x_b   = afd_wire_bf16_bytes(n_rows, hidden_dim);

        // Coordinator router pre-multiplies weights by routed_scaling_factor before RPC dispatch
        // unless disabled via wts_prescaled=false (e.g. Ergo delegates sqrt(8) to Mac worker).
        uint16_t flags = wts_prescaled ? AFD_FLAG_WTS_PRESCALED : 0u;
        if (is_prefill) flags |= AFD_FLAG_PREFILL;
        if (dual_striped) flags |= AFD_FLAG_DUAL_STRIPED;

        // Opt-in prefill-only FP8 E4M3FN wire compression: STRICTLY n_rows >= AFD_FP8_WIRE_MIN_ROWS (n_rows > 32).
        // Default wire format is lossless BF16; decode (n_rows <= 32) and dual_10gbe_striped ALWAYS stay 100% lossless!
        const bool do_fp8_wire = !dual_striped && is_prefill && fp8_wire_prefill && (n_rows >= AFD_FP8_WIRE_MIN_ROWS);
        const bool do_zstd = !do_fp8_wire && is_prefill && prefill_compress && n_rows >= 256 && zstd.available;
        if (do_fp8_wire) {
            flags |= AFD_FLAG_FP8_WIRE;
            total_fp8_wire_calls.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (do_zstd) flags |= AFD_FLAG_ZSTD_SHUFFLE;
            if (!dual_striped && is_prefill && prefill_compress && n_rows >= 256 && p_uncompress != nullptr) {
                flags |= AFD_FLAG_ZLIB_SHUFFLE;
            }
        }

        // Dual 10GbE striped path: parallel TX on NIC0 (Rank 0) + NIC1 (Rank 1), with Rank 1
        // immediately entering RX while RTX overlaps Shared Expert / ping-pong compute!
        if (dual_striped) {
            uint64_t t0 = afd_now_ns();
            DualLegJob job{};
            job.fd = tcp_fd_peer1[mb];
            job.seq_id = seq;
            job.flags = flags;
            job.layer_id = layer_id;
            job.mb_id = static_cast<uint16_t>(mb);
            job.n_rows = n_rows;
            job.hidden_dim = hidden_dim;
            job.y_f32_dst = &peer1_y_f32[mb];

            if (!do_zstd) {
                job.ids = ids;
                job.ids_b = ids_b;
                job.wts = wts;
                job.wts_b = wts_b;
                job.x_ptr = x_bf16;
                job.x_b = x_b;
                peer1_worker[mb].submit(job);

                AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, flags, seq,
                                static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + ids_b + wts_b + x_b) };
                AfdMoeReqMeta meta{ layer_id, static_cast<uint16_t>(mb), n_rows };
                struct iovec iov[5];
                iov[0] = { &hdr, sizeof(hdr) };
                iov[1] = { &meta, sizeof(meta) };
                iov[2] = { const_cast<uint32_t*>(ids), ids_b };
                iov[3] = { const_cast<float*>(wts), wts_b };
                iov[4] = { const_cast<uint16_t*>(x_bf16), x_b };
                const size_t leg_bytes = sizeof(hdr) + sizeof(meta) + ids_b + wts_b + x_b;
                std::string nic0_err;
                try {
                    writev_all(tcp_fd[mb], iov, 5);
                } catch (const std::exception& e) {
                    nic0_err = std::string("Rank 0 dual-10GbE TX failed: ") + e.what();
                }
                std::string nic1_err = peer1_worker[mb].wait_tx();
                if (!nic0_err.empty() || !nic1_err.empty()) {
                    DualLegJob drained{};
                    (void)peer1_worker[mb].wait_rx(drained);
                    throw std::runtime_error(!nic0_err.empty() ? nic0_err : nic1_err);
                }
                if (!is_prefill) total_tx_bytes.fetch_add(leg_bytes * 2u, std::memory_order_relaxed);
                return PendingRpc{ mb, seq, n_rows, layer_id, is_prefill, t0 };
            }

            // Prefill zstd-shuffled lossless frame sent identically over both NICs in parallel
            auto& tb = tx_buf[mb];
            size_t meta_off = sizeof(AfdWireHdr);
            size_t ids_off  = meta_off + sizeof(AfdMoeReqMeta);
            size_t wts_off  = ids_off + ids_b;
            size_t x_off    = wts_off + wts_b;
            tb.resize(x_off);
            size_t x_wire_len = zstd.compress_rows(n_rows, x_bf16, hidden_dim, nullptr, 0, 8, 1, tb, x_off);
            AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, flags, seq,
                            static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + ids_b + wts_b + x_wire_len) };
            AfdMoeReqMeta meta{ layer_id, static_cast<uint16_t>(mb), n_rows };
            memcpy(tb.data(), &hdr, sizeof(hdr));
            memcpy(tb.data() + meta_off, &meta, sizeof(meta));
            memcpy(tb.data() + ids_off, ids, ids_b);
            memcpy(tb.data() + wts_off, wts, wts_b);

            job.raw_tx_buf = tb.data();
            job.raw_tx_len = tb.size();
            peer1_worker[mb].submit(job);

            std::string nic0_err;
            try {
                send_all(tcp_fd[mb], tb.data(), tb.size());
            } catch (const std::exception& e) {
                nic0_err = std::string("Rank 0 dual-10GbE zstd TX failed: ") + e.what();
            }
            std::string nic1_err = peer1_worker[mb].wait_tx();
            if (!nic0_err.empty() || !nic1_err.empty()) {
                DualLegJob drained{};
                (void)peer1_worker[mb].wait_rx(drained);
                throw std::runtime_error(!nic0_err.empty() ? nic0_err : nic1_err);
            }
            return PendingRpc{ mb, seq, n_rows, layer_id, is_prefill, t0 };
        }

        // Opt-in prefill FP8 E4M3FN wire path (2.0x lower 10 GbE volume, lossy)
        if (do_fp8_wire) {
            const size_t scales_b = (size_t)n_rows * sizeof(float);
            const size_t fp8_b    = (size_t)n_rows * hidden_dim;
            const size_t x_wire_b = scales_b + fp8_b;
            auto& tb = tx_buf[mb];
            tb.resize(x_wire_b);
            float* scales_ptr = reinterpret_cast<float*>(tb.data());
            uint8_t* fp8_ptr  = tb.data() + scales_b;
            quantize_fp8_rows(n_rows, x_bf16, scales_ptr, fp8_ptr);

            AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, flags, seq,
                            static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + ids_b + wts_b + x_wire_b) };
            AfdMoeReqMeta meta{ layer_id, static_cast<uint16_t>(mb), n_rows };
            struct iovec iov[5];
            iov[0] = { &hdr, sizeof(hdr) };
            iov[1] = { &meta, sizeof(meta) };
            iov[2] = { const_cast<uint32_t*>(ids), ids_b };
            iov[3] = { const_cast<float*>(wts), wts_b };
            iov[4] = { tb.data(), x_wire_b };
            uint64_t t0 = afd_now_ns();
            writev_all(tcp_fd[mb], iov, 5);
            return PendingRpc{ mb, seq, n_rows, layer_id, is_prefill, t0 };
        }

        // Zero-copy raw BF16 TCP path (default): 1 writev syscall, 0 host memcpys!
        if (!do_zstd) {
            AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, flags, seq, static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + ids_b + wts_b + x_b) };
            AfdMoeReqMeta meta{ layer_id, static_cast<uint16_t>(mb), n_rows };
            struct iovec iov[5];
            iov[0] = { &hdr, sizeof(hdr) };
            iov[1] = { &meta, sizeof(meta) };
            iov[2] = { const_cast<uint32_t*>(ids), ids_b };
            iov[3] = { const_cast<float*>(wts), wts_b };
            iov[4] = { const_cast<uint16_t*>(x_bf16), x_b };
            size_t tot_bytes = sizeof(hdr) + sizeof(meta) + ids_b + wts_b + x_b;
            uint64_t t0 = afd_now_ns();
            if (!is_prefill) total_tx_bytes.fetch_add(tot_bytes, std::memory_order_relaxed);
            writev_all(tcp_fd[mb], iov, 5);
            return PendingRpc{ mb, seq, n_rows, layer_id, is_prefill, t0 };
        }

        auto& tb = tx_buf[mb];
        size_t meta_off = sizeof(AfdWireHdr);
        size_t ids_off  = meta_off + sizeof(AfdMoeReqMeta);
        size_t wts_off  = ids_off + ids_b;
        size_t x_off    = wts_off + wts_b;

        tb.resize(x_off);
        size_t x_wire_len = zstd.compress_rows(n_rows, x_bf16, hidden_dim, nullptr, 0, 8, 1, tb, x_off);

        AfdWireHdr hdr{ AFD_WIRE_MAGIC, AFD_OP_MOE_REQ, flags, seq, static_cast<uint32_t>(sizeof(AfdMoeReqMeta) + ids_b + wts_b + x_wire_len) };
        AfdMoeReqMeta meta{ layer_id, static_cast<uint16_t>(mb), n_rows };
        memcpy(tb.data(), &hdr, sizeof(hdr));
        memcpy(tb.data() + meta_off, &meta, sizeof(meta));
        memcpy(tb.data() + ids_off, ids, ids_b);
        memcpy(tb.data() + wts_off, wts, wts_b);

        uint64_t t0 = afd_now_ns();
        if (!is_prefill) total_tx_bytes.fetch_add(tb.size(), std::memory_order_relaxed);
        send_all(tcp_fd[mb], tb.data(), tb.size());
        return PendingRpc{ mb, seq, n_rows, layer_id, is_prefill, t0 };
    }

    AfdMoeRespMeta recv_moe(const PendingRpc& p, uint16_t* y_bf16_dst) {
        const uint32_t mb = p.mb;
        const uint64_t t_recv_enter_ns = afd_now_ns();
        if (dual_striped) {
            const size_t total_elems = static_cast<size_t>(p.n_rows) * static_cast<size_t>(hidden_dim);
            const size_t exp_f32_b = afd_wire_f32_bytes(p.n_rows, hidden_dim);
            AfdWireHdr rh0{};
            AfdMoeRespMeta rmeta0{};
            bool r0_zero = false;
            size_t r0_rx_bytes = 0;
            std::string nic0_err;

            try {
                recv_all(tcp_fd[mb], &rh0, sizeof(rh0));
                if (rh0.magic != AFD_WIRE_MAGIC || rh0.op != AFD_OP_MOE_RESP || rh0.seq_id != p.seq_id) {
                    throw std::runtime_error("bad Rank 0 AFD_OP_MOE_RESP header");
                }
                if ((rh0.flags & AFD_FLAG_DUAL_STRIPED) == 0u) {
                    throw std::runtime_error("Rank 0 response missing AFD_FLAG_DUAL_STRIPED");
                }
                if (rh0.payload_len < sizeof(AfdMoeRespMeta)) {
                    throw std::runtime_error("Rank 0 AFD MoE resp truncated payload");
                }
                recv_all(tcp_fd[mb], &rmeta0, sizeof(rmeta0));
                if (rmeta0.status != 0 || rmeta0.n_rows != p.n_rows) {
                    throw std::runtime_error("Rank 0 AFD Mac worker returned error status");
                }
                const size_t body_len = rh0.payload_len - sizeof(AfdMoeRespMeta);
                r0_zero = (rh0.flags & AFD_FLAG_PARTIAL_ALL_ZERO) != 0u;
                if (r0_zero) {
                    if (body_len != 0) throw std::runtime_error("Rank 0 ALL_ZERO resp had non-zero body");
                } else {
                    if (body_len != exp_f32_b) throw std::runtime_error("Rank 0 FP32 partial resp length mismatch");
                    if (peer0_y_f32[mb].size() < total_elems) peer0_y_f32[mb].resize(total_elems);
                    recv_all(tcp_fd[mb], peer0_y_f32[mb].data(), exp_f32_b);
                }
                r0_rx_bytes = sizeof(rh0) + rh0.payload_len;
            } catch (const std::exception& e) {
                nic0_err = std::string("Rank 0 dual-10GbE RX failed: ") + e.what();
            }

            // Always join Rank 1 leg before rethrowing so worker thread never touches buffers after error
            DualLegJob r1_res{};
            std::string nic1_err = peer1_worker[mb].wait_rx(r1_res);
            if (!nic0_err.empty() || !nic1_err.empty()) {
                throw std::runtime_error(!nic0_err.empty() ? nic0_err : nic1_err);
            }

            // Deterministic Rank 0 + Rank 1 FP32 -> BF16 RNE reduction (0-ULP bit-exact vs 1-Mac & single_10gbe!)
            const bool r1_zero = r1_res.all_zero;
            if (!r0_zero && !r1_zero) {
                const float* y0 = peer0_y_f32[mb].data();
                const float* y1 = peer1_y_f32[mb].data();
                if (total_elems >= 256u * 5120u) {
                    const uint32_t nt = 4u;
                    zstd.run_parallel(nt, [&](uint32_t bi) {
                        const size_t s0 = (total_elems * bi) / nt;
                        const size_t s1 = (total_elems * (bi + 1u)) / nt;
                        afd_dual_reduce::reduce_f32_pair_to_bf16(y0 + s0, y1 + s0, y_bf16_dst + s0, s1 - s0);
                    });
                } else {
                    afd_dual_reduce::reduce_f32_pair_to_bf16(y0, y1, y_bf16_dst, total_elems);
                }
            } else if (!r0_zero) {
                afd_dual_reduce::convert_f32_to_bf16(peer0_y_f32[mb].data(), y_bf16_dst, total_elems);
            } else if (!r1_zero) {
                afd_dual_reduce::convert_f32_to_bf16(peer1_y_f32[mb].data(), y_bf16_dst, total_elems);
            } else {
                memset(y_bf16_dst, 0, total_elems * sizeof(uint16_t));
            }

            AfdMoeRespMeta combined = rmeta0;
            combined.mac_gpu_us  = std::max(rmeta0.mac_gpu_us, r1_res.rmeta.mac_gpu_us);
            combined.mac_wall_us = std::max(rmeta0.mac_wall_us, r1_res.rmeta.mac_wall_us);
            const uint64_t t_recv_done_ns = afd_now_ns();
            const uint64_t rtt_us = (t_recv_done_ns - p.t_send_ns) / 1000ULL;
            const uint64_t recv_blocked_us = (t_recv_done_ns >= t_recv_enter_ns)
                ? ((t_recv_done_ns - t_recv_enter_ns) / 1000ULL) : 0ULL;
            if (!p.is_prefill) {
                total_rx_bytes.fetch_add(r0_rx_bytes + r1_res.rx_bytes, std::memory_order_relaxed);
                total_mac_gpu_us.fetch_add(combined.mac_gpu_us, std::memory_order_relaxed);
                total_mac_wall_us.fetch_add(combined.mac_wall_us, std::memory_order_relaxed);
                total_wire_rtt_us.fetch_add(rtt_us, std::memory_order_relaxed);
                total_recv_blocked_us.fetch_add(recv_blocked_us, std::memory_order_relaxed);
            }
            return combined;
        }

        const size_t y_b = afd_wire_bf16_bytes(p.n_rows, hidden_dim);
        AfdWireHdr rh{};
        AfdMoeRespMeta rmeta{};

        recv_all(tcp_fd[mb], &rh, sizeof(rh));
        if (rh.magic != AFD_WIRE_MAGIC || rh.op != AFD_OP_MOE_RESP) {
            throw std::runtime_error("bad AFD_OP_MOE_RESP header");
        }
        recv_all(tcp_fd[mb], &rmeta, sizeof(rmeta));
        if (rmeta.status != 0 || rmeta.n_rows != p.n_rows) {
            throw std::runtime_error("AFD Mac worker returned error status");
        }
        if (rh.payload_len < sizeof(AfdMoeRespMeta)) {
            throw std::runtime_error("AFD MoE resp truncated payload");
        }
        size_t body_len = rh.payload_len - sizeof(AfdMoeRespMeta);
        if (!p.is_prefill) total_rx_bytes.fetch_add(sizeof(rh) + rh.payload_len, std::memory_order_relaxed);
        if (rh.flags & AFD_FLAG_FP8_WIRE) {
            if (p.n_rows < AFD_FP8_WIRE_MIN_ROWS) {
                throw std::runtime_error("AFD_FLAG_FP8_WIRE forbidden for decode n_rows <= 32");
            }
            const size_t scales_b = (size_t)p.n_rows * sizeof(float);
            const size_t expected_b = afd_wire_fp8_bytes(p.n_rows, hidden_dim);
            if (body_len != expected_b) {
                throw std::runtime_error("AFD FP8 wire resp length mismatch");
            }
            rx_buf[mb].resize(expected_b);
            recv_all(tcp_fd[mb], rx_buf[mb].data(), expected_b);
            const float* scales_ptr = reinterpret_cast<const float*>(rx_buf[mb].data());
            const uint8_t* fp8_ptr  = rx_buf[mb].data() + scales_b;
            dequantize_fp8_rows(p.n_rows, scales_ptr, fp8_ptr, y_bf16_dst);
        } else if (rh.flags & AFD_FLAG_ZLIB_SHUFFLE) {
            const size_t max_zlib_b = y_b + (y_b / 8u) + 65536u;
            if (body_len > max_zlib_b || body_len > (256u << 20)) {
                throw std::runtime_error("AFD zlib wire resp exceeds max size");
            }
            rx_buf[mb].resize(body_len);
            recv_all(tcp_fd[mb], rx_buf[mb].data(), body_len);
            decompress_zlib_rows(rx_buf[mb].data(), body_len, p.n_rows, y_bf16_dst);
        } else {
            if (body_len != y_b) throw std::runtime_error("AFD MoE resp length mismatch");
            recv_all(tcp_fd[mb], y_bf16_dst, y_b);
        }

        const uint64_t t_recv_done_ns = afd_now_ns();
        const uint64_t rtt_us = (t_recv_done_ns - p.t_send_ns) / 1000ULL;
        const uint64_t recv_blocked_us = (t_recv_done_ns >= t_recv_enter_ns)
            ? ((t_recv_done_ns - t_recv_enter_ns) / 1000ULL) : 0ULL;
        if (!p.is_prefill) {
            total_mac_gpu_us.fetch_add(rmeta.mac_gpu_us, std::memory_order_relaxed);
            total_mac_wall_us.fetch_add(rmeta.mac_wall_us, std::memory_order_relaxed);
            total_wire_rtt_us.fetch_add(rtt_us, std::memory_order_relaxed);
            total_recv_blocked_us.fetch_add(recv_blocked_us, std::memory_order_relaxed);
        }
        return rmeta;
    }
};
