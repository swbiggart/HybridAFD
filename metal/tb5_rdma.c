// SPDX-License-Identifier: Apache-2.0
// Striped Thunderbolt 5 RDMA (Apple librdma / ibverbs UC) transport for 2-Mac HybridAFD EP=2.
#include "tb5_rdma.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__) && __has_include(<infiniband/verbs.h>)
#define HYBRIDAFD_HAS_APPLE_RDMA 1
#include <infiniband/verbs.h>
#else
#define HYBRIDAFD_HAS_APPLE_RDMA 0
#endif

static void set_err(char* buf, size_t cap, const char* fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

#if !HYBRIDAFD_HAS_APPLE_RDMA

int tb5_rdma_available(void) { return 0; }
int tb5_check_devices_gid(const char* const* dev_names, uint32_t num_devs, int32_t gid_index, char* err_buf, size_t err_cap) {
    (void)dev_names; (void)num_devs; (void)gid_index;
    set_err(err_buf, err_cap, "Apple TB5 RDMA headers (<infiniband/verbs.h>) unavailable on this SDK/OS");
    return -ENOTSUP;
}
int tb5_check_devices(const char* const* dev_names, uint32_t num_devs, char* err_buf, size_t err_cap) {
    return tb5_check_devices_gid(dev_names, num_devs, -1, err_buf, err_cap);
}
int tb5_fabric_open(const Tb5Config* cfg, Tb5Fabric** out_fab, char* err_buf, size_t err_cap) {
    (void)cfg; (void)out_fab;
    set_err(err_buf, err_cap, "Apple TB5 RDMA headers (<infiniband/verbs.h>) unavailable on this SDK/OS");
    return -ENOTSUP;
}
void tb5_fabric_close(Tb5Fabric* fab) { (void)fab; }
void tb5_fabric_mark_dead(Tb5Fabric* fab) { (void)fab; }
uint32_t tb5_fabric_num_devs(const Tb5Fabric* fab) { (void)fab; return 0; }
uint32_t tb5_fabric_num_lanes(const Tb5Fabric* fab) { (void)fab; return 0; }
int tb5_fabric_peer_alive(Tb5Fabric* fab) { (void)fab; return 0; }
int tb5_send_start(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov, Tb5SendState* st) {
    (void)fab; (void)lane; (void)iovs; (void)niov; (void)st; return -ENOTSUP;
}
int tb5_send_finish(Tb5Fabric* fab, Tb5SendState* st) { (void)fab; (void)st; return -ENOTSUP; }
int tb5_send_iov(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov) {
    (void)fab; (void)lane; (void)iovs; (void)niov; return -ENOTSUP;
}
int tb5_recv_iov(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov, uint32_t* out_bytes, int idle_wait) {
    (void)fab; (void)lane; (void)iovs; (void)niov; (void)out_bytes; (void)idle_wait; return -ENOTSUP;
}

#else // HYBRIDAFD_HAS_APPLE_RDMA

// ============================================================================
// Runtime dlopen("/usr/lib/librdma.dylib") control-plane loader
// ============================================================================
typedef struct RdmaSym {
    void* dl;
    struct ibv_device** (*get_device_list)(int* num_devices);
    void (*free_device_list)(struct ibv_device** list);
    const char* (*get_device_name)(struct ibv_device* device);
    struct ibv_context* (*open_device)(struct ibv_device* device);
    int (*close_device)(struct ibv_context* context);
    int (*query_port_compat)(struct ibv_context* context, uint8_t port_num, struct _compat_ibv_port_attr* attr);
    int (*query_gid)(struct ibv_context* context, uint8_t port_num, int index, union ibv_gid* gid);
    struct ibv_pd* (*alloc_pd)(struct ibv_context* context);
    int (*dealloc_pd)(struct ibv_pd* pd);
    struct ibv_cq* (*create_cq)(struct ibv_context* context, int cqe, void* cq_context, struct ibv_comp_channel* ch, int comp_vector);
    int (*destroy_cq)(struct ibv_cq* cq);
    struct ibv_mr* (*reg_mr)(struct ibv_pd* pd, void* addr, size_t length, int access);
    int (*dereg_mr)(struct ibv_mr* mr);
    struct ibv_qp* (*create_qp)(struct ibv_pd* pd, struct ibv_qp_init_attr* init_attr);
    int (*modify_qp)(struct ibv_qp* qp, struct ibv_qp_attr* attr, int attr_mask);
    int (*destroy_qp)(struct ibv_qp* qp);
    const char* (*wc_status_str)(enum ibv_wc_status status);
} RdmaSym;

static RdmaSym g_rdma = {0};
static int g_rdma_init_state = 0; // 0 = untried, 1 = ok, -1 = failed

static int rdma_load_syms(void) {
    if (g_rdma_init_state != 0) return g_rdma_init_state == 1 ? 0 : -1;
    // Absolute system path only (never dlopen relative cwd librdma.dylib).
    void* h = dlopen("/usr/lib/librdma.dylib", RTLD_NOW);
    if (!h) {
        g_rdma_init_state = -1;
        return -1;
    }
#define LOAD_SYM(field, symname) \
    do { \
        *(void**)(&g_rdma.field) = dlsym(h, symname); \
        if (!g_rdma.field) { dlclose(h); g_rdma_init_state = -1; return -1; } \
    } while (0)
    g_rdma.dl = h;
    LOAD_SYM(get_device_list,   "ibv_get_device_list");
    LOAD_SYM(free_device_list,  "ibv_free_device_list");
    LOAD_SYM(get_device_name,   "ibv_get_device_name");
    LOAD_SYM(open_device,       "ibv_open_device");
    LOAD_SYM(close_device,      "ibv_close_device");
    LOAD_SYM(query_port_compat, "ibv_query_port");
    LOAD_SYM(query_gid,         "ibv_query_gid");
    LOAD_SYM(alloc_pd,          "ibv_alloc_pd");
    LOAD_SYM(dealloc_pd,        "ibv_dealloc_pd");
    LOAD_SYM(create_cq,         "ibv_create_cq");
    LOAD_SYM(destroy_cq,        "ibv_destroy_cq");
    LOAD_SYM(reg_mr,            "ibv_reg_mr");
    LOAD_SYM(dereg_mr,          "ibv_dereg_mr");
    LOAD_SYM(create_qp,         "ibv_create_qp");
    LOAD_SYM(modify_qp,         "ibv_modify_qp");
    LOAD_SYM(destroy_qp,        "ibv_destroy_qp");
    LOAD_SYM(wc_status_str,     "ibv_wc_status_str");
#undef LOAD_SYM
    g_rdma_init_state = 1;
    return 0;
}

static int rdma_query_port_dyn(struct ibv_context* ctx, uint8_t port_num, struct ibv_port_attr* attr) {
    memset(attr, 0, sizeof(*attr));
    struct verbs_context* vctx = verbs_get_ctx_op(ctx, query_port);
    if (vctx) {
        return vctx->query_port(ctx, port_num, attr, sizeof(*attr));
    }
    return g_rdma.query_port_compat(ctx, port_num, (struct _compat_ibv_port_attr*)attr);
}

int tb5_rdma_available(void) {
    return rdma_load_syms() == 0 ? 1 : 0;
}

static int check_unique_dev_names(const char* const* dev_names, uint32_t num_devs, char* err_buf, size_t err_cap) {
    if (!dev_names || num_devs == 0 || num_devs > TB5_MAX_DEVS) {
        set_err(err_buf, err_cap, "invalid RDMA device count %u (must be 1..%u)", num_devs, TB5_MAX_DEVS);
        return -EINVAL;
    }
    for (uint32_t i = 0; i < num_devs; ++i) {
        if (!dev_names[i] || dev_names[i][0] == '\0') {
            set_err(err_buf, err_cap, "empty RDMA device name at index %u", i);
            return -EINVAL;
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (strcmp(dev_names[i], dev_names[j]) == 0) {
                set_err(err_buf, err_cap, "duplicate RDMA device '%s' in --rdma-devs", dev_names[i]);
                return -EINVAL;
            }
        }
    }
    return 0;
}

static int gid_is_zero(const union ibv_gid* g) {
    for (int i = 0; i < 16; ++i) {
        if (g->raw[i] != 0) return 0;
    }
    return 1;
}

static int gid_is_ipv4_mapped(const union ibv_gid* g) {
    for (int i = 0; i < 10; ++i) {
        if (g->raw[i] != 0) return 0;
    }
    if (g->raw[10] != 0xff || g->raw[11] != 0xff) return 0;
    // Reject 0.0.0.0 and 127.x.x.x loopback
    if (g->raw[12] == 0 && g->raw[13] == 0 && g->raw[14] == 0 && g->raw[15] == 0) return 0;
    if (g->raw[12] == 127) return 0;
    return 1;
}

static int gid_is_ipv4_link_local(const union ibv_gid* g) {
    return gid_is_ipv4_mapped(g) && g->raw[12] == 169 && g->raw[13] == 254;
}

static int select_hca_gid(
    struct ibv_context* ctx,
    const char* dev_name,
    const struct ibv_port_attr* pattr,
    int32_t requested_gid_index,
    uint8_t* out_sgid_index,
    union ibv_gid* out_gid,
    const char** out_reason,
    char* err_buf,
    size_t err_cap
) {
    int tbl_len = pattr->gid_tbl_len;
    if (tbl_len <= 0) tbl_len = 16;
    if (requested_gid_index >= 0) {
        if (requested_gid_index > 255 || requested_gid_index >= tbl_len) {
            set_err(err_buf, err_cap, "RDMA GID index %d out of range for %s (gid_tbl_len=%d, max=255)",
                    requested_gid_index, dev_name, tbl_len);
            return -EINVAL;
        }
        union ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (g_rdma.query_gid(ctx, 1, requested_gid_index, &g) != 0) {
            set_err(err_buf, err_cap, "ibv_query_gid(%s, %d) failed: %s",
                    dev_name, requested_gid_index, strerror(errno));
            return -EIO;
        }
        if (gid_is_zero(&g)) {
            set_err(err_buf, err_cap, "RDMA device %s GID[%d] is all-zero (not configured)",
                    dev_name, requested_gid_index);
            return -EINVAL;
        }
        *out_sgid_index = (uint8_t)requested_gid_index;
        *out_gid = g;
        if (out_reason) *out_reason = "explicit";
        return 0;
    }

    // Auto mode (-1): inspect up to min(tbl_len, 32) non-zero GIDs.
    // Priority:
    //   1. Non-link-local IPv4-mapped RoCEv2 GID (::ffff:a.b.c.d) for out-of-bridge /30 ports (e.g. rdma_en2 GID[2])
    //   2. Link-local IPv4-mapped RoCEv2 GID (::ffff:169.254.x.x)
    //   3. First non-zero GID (e.g. GID[0] native Thunderbolt GID inside bridge0 or unaddressed ports)
    int scan_max = tbl_len < 32 ? tbl_len : 32;
    int best_ipv4_idx = -1;
    union ibv_gid best_ipv4_gid;
    int best_ll_ipv4_idx = -1;
    union ibv_gid best_ll_ipv4_gid;
    int first_nz_idx = -1;
    union ibv_gid first_nz_gid;
    memset(&best_ipv4_gid, 0, sizeof(best_ipv4_gid));
    memset(&best_ll_ipv4_gid, 0, sizeof(best_ll_ipv4_gid));
    memset(&first_nz_gid, 0, sizeof(first_nz_gid));

    for (int idx = 0; idx < scan_max; ++idx) {
        union ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (g_rdma.query_gid(ctx, 1, idx, &g) != 0) continue;
        if (gid_is_zero(&g)) continue;
        if (first_nz_idx < 0) {
            first_nz_idx = idx;
            first_nz_gid = g;
        }
        if (gid_is_ipv4_mapped(&g)) {
            if (!gid_is_ipv4_link_local(&g)) {
                if (best_ipv4_idx < 0) {
                    best_ipv4_idx = idx;
                    best_ipv4_gid = g;
                }
            } else if (best_ll_ipv4_idx < 0) {
                best_ll_ipv4_idx = idx;
                best_ll_ipv4_gid = g;
            }
        }
    }

    if (best_ipv4_idx >= 0) {
        *out_sgid_index = (uint8_t)best_ipv4_idx;
        *out_gid = best_ipv4_gid;
        if (out_reason) *out_reason = "auto:rocev2-ipv4";
        return 0;
    }
    if (best_ll_ipv4_idx >= 0) {
        *out_sgid_index = (uint8_t)best_ll_ipv4_idx;
        *out_gid = best_ll_ipv4_gid;
        if (out_reason) *out_reason = "auto:rocev2-ipv4-ll";
        return 0;
    }
    if (first_nz_idx >= 0) {
        *out_sgid_index = (uint8_t)first_nz_idx;
        *out_gid = first_nz_gid;
        if (out_reason) *out_reason = (first_nz_idx == 0) ? "auto:tb-native" : "auto:first-nonzero";
        return 0;
    }
    set_err(err_buf, err_cap, "RDMA device %s has no non-zero GIDs in [0..%d)", dev_name, scan_max);
    return -ENOENT;
}

int tb5_check_devices_gid(const char* const* dev_names, uint32_t num_devs, int32_t gid_index, char* err_buf, size_t err_cap) {
    int rc = check_unique_dev_names(dev_names, num_devs, err_buf, err_cap);
    if (rc != 0) return rc;
    if (rdma_load_syms() != 0) {
        set_err(err_buf, err_cap, "dlopen(/usr/lib/librdma.dylib) failed");
        return -ENOTSUP;
    }
    int ndev = 0;
    struct ibv_device** dev_list = g_rdma.get_device_list(&ndev);
    if (!dev_list || ndev <= 0) {
        if (dev_list) g_rdma.free_device_list(dev_list);
        set_err(err_buf, err_cap, "no Apple RDMA devices found (check `rdma_ctl status`)");
        return -ENODEV;
    }
    for (uint32_t i = 0; i < num_devs; ++i) {
        struct ibv_device* found = NULL;
        for (int j = 0; j < ndev; ++j) {
            if (strcmp(g_rdma.get_device_name(dev_list[j]), dev_names[i]) == 0) {
                found = dev_list[j];
                break;
            }
        }
        if (!found) {
            set_err(err_buf, err_cap, "RDMA device '%s' not found", dev_names[i]);
            g_rdma.free_device_list(dev_list);
            return -ENODEV;
        }
        struct ibv_context* ctx = g_rdma.open_device(found);
        if (!ctx) {
            set_err(err_buf, err_cap, "ibv_open_device(%s) failed: %s", dev_names[i], strerror(errno));
            g_rdma.free_device_list(dev_list);
            return -EIO;
        }
        struct ibv_port_attr pattr;
        int qrc = rdma_query_port_dyn(ctx, 1, &pattr);
        int qerr = errno;
        if (qrc != 0) {
            g_rdma.close_device(ctx);
            set_err(err_buf, err_cap, "ibv_query_port(%s) failed: %s", dev_names[i], strerror(qerr));
            g_rdma.free_device_list(dev_list);
            return -EIO;
        }
        if (pattr.state != IBV_PORT_ACTIVE) {
            g_rdma.close_device(ctx);
            set_err(err_buf, err_cap, "RDMA port %s is not ACTIVE (state=%d)", dev_names[i], pattr.state);
            g_rdma.free_device_list(dev_list);
            return -ENETDOWN;
        }
        uint8_t sgid_idx = 0;
        union ibv_gid gid;
        int grc = select_hca_gid(ctx, dev_names[i], &pattr, gid_index, &sgid_idx, &gid, NULL, err_buf, err_cap);
        g_rdma.close_device(ctx);
        if (grc != 0) {
            g_rdma.free_device_list(dev_list);
            return grc;
        }
    }
    g_rdma.free_device_list(dev_list);
    return 0;
}

int tb5_check_devices(const char* const* dev_names, uint32_t num_devs, char* err_buf, size_t err_cap) {
    return tb5_check_devices_gid(dev_names, num_devs, -1, err_buf, err_cap);
}

// ============================================================================
// Wire handshake & internal structs
// ============================================================================
#define TB5_BOOT_MAGIC       0x54354550u // "T5EP"
#define TB5_BOOT_VERSION     2u

#define TB5_CHUNK_HDR_BYTES  16u
#define TB5_TAG_DATA         0x54354441u // "T5DA"
#define TB5_TAG_ACK          0x5435414Bu // "T5AK"
#define TB5_TAG_PROBE        0x54355052u // "T5PR"
#define TB5_PROBE_MAGIC      0x50524F42u // "PROB"
#define TB5_WR_RX_BASE       0x00000000ULL // [0 .. RING_SLOTS-1]
#define TB5_WR_TX_DATA       0x10000000ULL // data send completion
#define TB5_WR_TX_ACK        0x20000000ULL // credit ack send completion
#define TB5_WR_TX_PROBE      0x30000000ULL // startup probe send completion

typedef struct __attribute__((packed)) ChunkHdr {
    uint32_t tag;
    uint32_t val;       // total_bytes (DATA), granted_credits (ACK), dev_idx (PROBE)
    uint32_t msg_id;    // per-lane monotonic message id
    uint32_t chunk_idx; // global chunk index (DATA), ack_seq (ACK), TB5_PROBE_MAGIC (PROBE)
} ChunkHdr;

typedef struct __attribute__((packed)) BootHello {
    uint32_t       magic;
    uint32_t       version;
    uint32_t       num_devs;
    uint32_t       num_lanes;
    uint32_t       token_len;
    uint32_t       reserved;
    Tb5ModelCompat compat;
} BootHello;

typedef struct __attribute__((packed)) BootResp {
    uint32_t status;    // 0 = OK, 1 = UNAUTHORIZED, 2 = DEV/LANE MISMATCH, 3 = MODEL/COMPAT MISMATCH
    uint32_t num_lanes; // negotiated lane count (2 or 3)
} BootResp;

typedef struct __attribute__((packed)) QpWireInfo {
    uint32_t qpn;
    uint32_t psn;
    uint16_t lid;
    uint16_t pad;
    uint8_t  gid[16];
} QpWireInfo;

typedef struct Tb5RxStashEntry {
    uint32_t slot;
} Tb5RxStashEntry;

typedef struct Tb5QpLane {
    struct ibv_cq*  cq;
    struct ibv_qp*  qp;
    uint8_t*        tx_buf;    // RING_SLOTS * slot_bytes (+ 1 extra slot for ACK/probe send)
    uint8_t*        rx_buf;    // RING_SLOTS * slot_bytes
    struct ibv_mr*  tx_mr;
    struct ibv_mr*  rx_mr;
    uint32_t        slot_bytes;
    uint32_t        tx_cursor; // monotonic ring slot [0..RING_SLOTS-1]
    uint32_t        rx_expected;
    uint32_t        psn;
    // Early-arrival data RX stash (when peer responds before local send_finish polls CQ)
    Tb5RxStashEntry rx_stash[TB5_RING_SLOTS];
    uint32_t        rx_stash_head;
    uint32_t        rx_stash_count;
} Tb5QpLane;

typedef struct Tb5Dev {
    char                name[64];
    struct ibv_context* ctx;
    struct ibv_pd*      pd;
    uint16_t            lid;
    uint8_t             sgid_index;
    union ibv_gid       gid;
    Tb5QpLane           lanes[TB5_MAX_LANES];
} Tb5Dev;

struct Tb5Fabric {
    uint32_t    num_devs;
    uint32_t    num_lanes;
    uint32_t    timeout_ms;
    int         boot_sock;
    _Atomic int peer_dead;
    uint32_t    lane_tx_msg_id[TB5_MAX_LANES];
    Tb5Dev      devs[TB5_MAX_DEVS];
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int ct_token_eq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen == 0 && blen == 0) return 1;
    if (alen != blen || !a || !b) return 0;
    uint8_t diff = 0;
    for (uint32_t i = 0; i < alen; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

static int compat_equal(const Tb5ModelCompat* a, const Tb5ModelCompat* b) {
    return a->hidden == b->hidden &&
           a->inter == b->inter &&
           a->experts == b->experts &&
           a->topk == b->topk &&
           a->start_layer == b->start_layer &&
           a->num_layers == b->num_layers &&
           a->compat_flags == b->compat_flags &&
           a->remote_mask_lo == b->remote_mask_lo &&
           a->remote_mask_hi == b->remote_mask_hi;
}

static void apply_boot_sock_opts(int fd, int timeout_sec) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#ifdef TCP_KEEPALIVE
    int idle = 5;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
#elif defined(TCP_KEEPIDLE)
    int idle = 5;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    int intvl = 2;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#ifdef TCP_KEEPCNT
    int cnt = 3;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
    struct timeval tv = { .tv_sec = timeout_sec, .tv_usec = 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static int tcp_listen_bind(const char* bind_ip, uint16_t port, char* err_buf, size_t err_cap) {
    if (!bind_ip || bind_ip[0] == '\0') {
        set_err(err_buf, err_cap, "Rank 1 requires an explicit non-empty --rdma-bind IPv4 address");
        return -1;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, bind_ip, &addr.sin_addr) != 1) {
        set_err(err_buf, err_cap, "invalid rdma bind_ip '%s'", bind_ip);
        return -1;
    }
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        set_err(err_buf, err_cap, "socket failed: %s", strerror(errno));
        return -1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        set_err(err_buf, err_cap, "bind(%s:%u) failed: %s", bind_ip, port, strerror(errno));
        close(lfd);
        return -1;
    }
    if (listen(lfd, 8) < 0) {
        set_err(err_buf, err_cap, "listen failed: %s", strerror(errno));
        close(lfd);
        return -1;
    }
    return lfd;
}

static int tcp_connect_once_bounded(const struct addrinfo* ai, int timeout_ms, int* out_err) {
    int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) { *out_err = errno; return -1; }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        *out_err = errno;
        close(fd);
        return -1;
    }
    int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
    if (rc < 0 && errno != EINPROGRESS) {
        *out_err = errno;
        close(fd);
        return -1;
    }
    if (rc < 0) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) {
            *out_err = (pr == 0) ? ETIMEDOUT : errno;
            close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
            *out_err = so_err ? so_err : errno;
            close(fd);
            return -1;
        }
    }
    if (fcntl(fd, F_SETFL, flags) < 0) {
        *out_err = errno;
        close(fd);
        return -1;
    }
    *out_err = 0;
    return fd;
}

static int tcp_connect_retry(const char* host, uint16_t port, char* err_buf, size_t err_cap) {
    if (!host || host[0] == '\0') {
        set_err(err_buf, err_cap, "Rank 0 requires a non-empty --rdma-peer host/IP");
        return -1;
    }
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char ps[16];
    snprintf(ps, sizeof(ps), "%u", port);
    int gai = getaddrinfo(host, ps, &hints, &res);
    if (gai != 0 || !res) {
        set_err(err_buf, err_cap, "getaddrinfo(%s:%u): %s", host, port, gai_strerror(gai));
        return -1;
    }
    int fd = -1;
    int last_err = ETIMEDOUT;
    const uint64_t deadline = now_ns() + 15000000000ULL; // bounded 15s total wall timeout
    while (now_ns() < deadline) {
        uint64_t rem_ms = (deadline - now_ns()) / 1000000ULL;
        int attempt_ms = (rem_ms > 1000ULL) ? 1000 : (int)(rem_ms > 0 ? rem_ms : 1);
        fd = tcp_connect_once_bounded(res, attempt_ms, &last_err);
        if (fd >= 0) break;
        if (now_ns() >= deadline) break;
        usleep(100000);
    }
    freeaddrinfo(res);
    if (fd < 0) {
        set_err(err_buf, err_cap, "connect(%s:%u) failed: %s", host, port, strerror(last_err));
        return -1;
    }
    apply_boot_sock_opts(fd, 2); // 2s pre-auth timeout
    return fd;
}

static uint32_t lane_slot_bytes(uint32_t lane) {
    return (lane == TB5_LANE_PREFILL) ? TB5_PF_SLOT_BYTES : TB5_DEC_SLOT_BYTES;
}

static void destroy_lane(Tb5QpLane* ln) {
    if (ln->qp) g_rdma.destroy_qp(ln->qp);
    if (ln->cq) g_rdma.destroy_cq(ln->cq);
    if (ln->tx_mr) g_rdma.dereg_mr(ln->tx_mr);
    if (ln->rx_mr) g_rdma.dereg_mr(ln->rx_mr);
    free(ln->tx_buf);
    free(ln->rx_buf);
    memset(ln, 0, sizeof(*ln));
}

static int create_lane(Tb5Dev* d, uint32_t lane, uint32_t dev_idx, char* err_buf, size_t err_cap) {
    Tb5QpLane* ln = &d->lanes[lane];
    memset(ln, 0, sizeof(*ln));
    const uint32_t sbytes = lane_slot_bytes(lane);
    ln->slot_bytes = sbytes;
    ln->psn = 0x102030u + (dev_idx * 0x1000u) + (lane * 0x100u);

    ln->cq = g_rdma.create_cq(d->ctx, 256, NULL, NULL, 0);
    if (!ln->cq) {
        set_err(err_buf, err_cap, "ibv_create_cq(%s lane %u) failed: %s", d->name, lane, strerror(errno));
        return -1;
    }

    // TX buffer holds TB5_RING_SLOTS data slots + 2 double-buffered ACK/probe slots
    // (W=24, B=12 => at most 2 ACKs in flight per cable; ACK k+2 requires sender to receive ACK k first).
    size_t tx_bytes = ((size_t)(TB5_RING_SLOTS + 2u) * sbytes + 16383ULL) & ~16383ULL;
    size_t rx_bytes = ((size_t)TB5_RING_SLOTS * sbytes + 16383ULL) & ~16383ULL;
    if (posix_memalign((void**)&ln->tx_buf, 16384, tx_bytes) != 0 ||
        posix_memalign((void**)&ln->rx_buf, 16384, rx_bytes) != 0) {
        set_err(err_buf, err_cap, "posix_memalign failed (%zu/%zu)", tx_bytes, rx_bytes);
        destroy_lane(ln);
        return -1;
    }
    memset(ln->tx_buf, 0, tx_bytes);
    memset(ln->rx_buf, 0, rx_bytes);

    // Two-sided IBV_WR_SEND / ibv_post_recv only needs IBV_ACCESS_LOCAL_WRITE.
    const int acc = IBV_ACCESS_LOCAL_WRITE;
    ln->tx_mr = g_rdma.reg_mr(d->pd, ln->tx_buf, tx_bytes, acc);
    ln->rx_mr = g_rdma.reg_mr(d->pd, ln->rx_buf, rx_bytes, acc);
    if (!ln->tx_mr || !ln->rx_mr) {
        set_err(err_buf, err_cap, "ibv_reg_mr(%s lane %u) failed: %s", d->name, lane, strerror(errno));
        destroy_lane(ln);
        return -1;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = ln->cq;
    qia.recv_cq = ln->cq;
    qia.qp_type = IBV_QPT_UC;
    qia.cap.max_send_wr = 64;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.sq_sig_all = 1;
    ln->qp = g_rdma.create_qp(d->pd, &qia);
    if (!ln->qp) {
        set_err(err_buf, err_cap, "ibv_create_qp(UC %s lane %u) failed: %s", d->name, lane, strerror(errno));
        destroy_lane(ln);
        return -1;
    }

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_INIT;
    qa.pkey_index = 0;
    qa.port_num = 1;
    qa.qp_access_flags = acc;
    if (g_rdma.modify_qp(ln->qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        set_err(err_buf, err_cap, "modify_qp(INIT %s lane %u) failed: %s", d->name, lane, strerror(errno));
        destroy_lane(ln);
        return -1;
    }
    return 0;
}

static int post_recv_slot(Tb5QpLane* ln, uint32_t slot) {
    struct ibv_sge sge = {
        .addr = (uintptr_t)(ln->rx_buf + (size_t)slot * ln->slot_bytes),
        .length = ln->slot_bytes,
        .lkey = ln->rx_mr->lkey,
    };
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = TB5_WR_RX_BASE + (uint64_t)slot;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_recv_wr* bad = NULL;
    return ibv_post_recv(ln->qp, &wr, &bad);
}

static int connect_lane(Tb5Dev* d, uint32_t lane, const QpWireInfo* rem, char* err_buf, size_t err_cap) {
    Tb5QpLane* ln = &d->lanes[lane];
    for (uint32_t s = 0; s < TB5_RING_SLOTS; ++s) {
        if (post_recv_slot(ln, s) != 0) {
            set_err(err_buf, err_cap, "pre-post recv(%s lane %u slot %u) failed: %s", d->name, lane, s, strerror(errno));
            return -1;
        }
    }

    struct ibv_qp_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTR;
    qa.path_mtu = IBV_MTU_4096;
    qa.dest_qp_num = rem->qpn;
    qa.rq_psn = rem->psn;
    qa.ah_attr.is_global = 1;
    qa.ah_attr.dlid = rem->lid;
    qa.ah_attr.port_num = 1;
    memcpy(qa.ah_attr.grh.dgid.raw, rem->gid, 16);
    qa.ah_attr.grh.sgid_index = d->sgid_index;
    qa.ah_attr.grh.hop_limit = 1;
    if (g_rdma.modify_qp(ln->qp, &qa,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN) != 0) {
        set_err(err_buf, err_cap, "modify_qp(RTR %s lane %u) failed: %s", d->name, lane, strerror(errno));
        return -1;
    }

    memset(&qa, 0, sizeof(qa));
    qa.qp_state = IBV_QPS_RTS;
    qa.sq_psn = ln->psn;
    if (g_rdma.modify_qp(ln->qp, &qa, IBV_QP_STATE | IBV_QP_SQ_PSN) != 0) {
        set_err(err_buf, err_cap, "modify_qp(RTS %s lane %u) failed: %s", d->name, lane, strerror(errno));
        return -1;
    }
    return 0;
}

// Per-cable startup data-path probe on lane 0: immediately catches mis-ordered --rdma-devs
// or broken cables in < 2s instead of stalling for 15s on the first MoE RPC.
static int run_rdma_startup_probe(Tb5Fabric* fab, uint32_t is_rank0, char* err_buf, size_t err_cap) {
    const uint64_t probe_timeout_ns = 2000000000ULL; // 2s per cable
    for (uint32_t d = 0; d < fab->num_devs; ++d) {
        Tb5QpLane* ln = &fab->devs[d].lanes[TB5_LANE_DEC0];
        const uint32_t sbytes = ln->slot_bytes;
        uint8_t* tx_ptr = ln->tx_buf + (size_t)TB5_RING_SLOTS * sbytes;
        ChunkHdr phdr = {
            .tag = TB5_TAG_PROBE,
            .val = d,
            .msg_id = 0u,
            .chunk_idx = TB5_PROBE_MAGIC,
        };
        struct ibv_sge sge = {
            .addr = (uintptr_t)tx_ptr,
            .length = sbytes,
            .lkey = ln->tx_mr->lkey,
        };
        struct ibv_send_wr wr;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = TB5_WR_TX_PROBE;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;

        int tx_done = 0;
        int rx_done = 0;
        if (is_rank0) {
            memset(tx_ptr, 0, sbytes);
            memcpy(tx_ptr, &phdr, TB5_CHUNK_HDR_BYTES);
            struct ibv_send_wr* bad = NULL;
            if (ibv_post_send(ln->qp, &wr, &bad) != 0) {
                set_err(err_buf, err_cap, "RDMA probe send(%s) failed: %s", fab->devs[d].name, strerror(errno));
                return -EIO;
            }
        }

        const uint64_t deadline = now_ns() + probe_timeout_ns;
        while (!rx_done || !tx_done) {
            struct ibv_wc wcs[8];
            int n = ibv_poll_cq(ln->cq, 8, wcs);
            if (n < 0) {
                set_err(err_buf, err_cap, "RDMA probe poll_cq(%s) failed", fab->devs[d].name);
                return -EIO;
            }
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    set_err(err_buf, err_cap, "RDMA probe WC err(%s): status=%d (%s)",
                            fab->devs[d].name, wcs[i].status, g_rdma.wc_status_str(wcs[i].status));
                    return -EIO;
                }
                if (wcs[i].wr_id == TB5_WR_TX_PROBE) {
                    tx_done = 1;
                } else if (wcs[i].wr_id < TB5_RING_SLOTS) {
                    uint32_t slot = (uint32_t)wcs[i].wr_id;
                    ChunkHdr got;
                    memcpy(&got, ln->rx_buf + (size_t)slot * sbytes, TB5_CHUNK_HDR_BYTES);
                    ln->rx_expected = (slot + 1u) % TB5_RING_SLOTS;
                    if (post_recv_slot(ln, slot) != 0) {
                        set_err(err_buf, err_cap, "RDMA probe re-post recv(%s) failed", fab->devs[d].name);
                        return -EIO;
                    }
                    if (got.tag != TB5_TAG_PROBE || got.chunk_idx != TB5_PROBE_MAGIC || got.val != d) {
                        set_err(err_buf, err_cap,
                                "RDMA cable probe mismatch on index %u (%s): got tag=0x%x val=%u (check --rdma-devs order on both Macs)",
                                d, fab->devs[d].name, got.tag, got.val);
                        return -EPROTO;
                    }
                    rx_done = 1;
                    if (!is_rank0) {
                        memset(tx_ptr, 0, sbytes);
                        memcpy(tx_ptr, &phdr, TB5_CHUNK_HDR_BYTES);
                        struct ibv_send_wr* bad = NULL;
                        if (ibv_post_send(ln->qp, &wr, &bad) != 0) {
                            set_err(err_buf, err_cap, "RDMA probe echo(%s) failed: %s", fab->devs[d].name, strerror(errno));
                            return -EIO;
                        }
                    }
                }
            }
            if (now_ns() > deadline) {
                set_err(err_buf, err_cap,
                        "RDMA cable probe timed out on index %u (%s) — check TB5 cable seating and --rdma-devs order on both Macs",
                        d, fab->devs[d].name);
                return -ETIMEDOUT;
            }
        }
    }
    return 0;
}

void tb5_fabric_close(Tb5Fabric* fab) {
    if (!fab) return;
    for (uint32_t d = 0; d < fab->num_devs; ++d) {
        for (uint32_t l = 0; l < TB5_MAX_LANES; ++l) {
            destroy_lane(&fab->devs[d].lanes[l]);
        }
        if (fab->devs[d].pd) g_rdma.dealloc_pd(fab->devs[d].pd);
        if (fab->devs[d].ctx) g_rdma.close_device(fab->devs[d].ctx);
    }
    if (fab->boot_sock >= 0) close(fab->boot_sock);
    free(fab);
}

int tb5_fabric_open(const Tb5Config* cfg, Tb5Fabric** out_fab, char* err_buf, size_t err_cap) {
    if (!cfg || !out_fab) {
        set_err(err_buf, err_cap, "invalid Tb5Config (null pointer)");
        return -EINVAL;
    }
    int uniq_rc = check_unique_dev_names(cfg->dev_names, cfg->num_devs, err_buf, err_cap);
    if (uniq_rc != 0) return uniq_rc;
    if (rdma_load_syms() != 0) {
        set_err(err_buf, err_cap, "dlopen(/usr/lib/librdma.dylib) failed");
        return -ENOTSUP;
    }

    struct in_addr allowed_addr;
    int has_allowed_peer = 0;
    if (!cfg->is_rank0 && cfg->allowed_peer_ip && cfg->allowed_peer_ip[0] != '\0') {
        if (inet_pton(AF_INET, cfg->allowed_peer_ip, &allowed_addr) != 1) {
            set_err(err_buf, err_cap, "invalid allowed_peer_ip '%s'", cfg->allowed_peer_ip);
            return -EINVAL;
        }
        has_allowed_peer = 1;
    }

    Tb5Fabric* fab = (Tb5Fabric*)calloc(1, sizeof(Tb5Fabric));
    if (!fab) return -ENOMEM;
    fab->num_devs = cfg->num_devs;
    fab->num_lanes = TB5_MAX_LANES;
    fab->timeout_ms = cfg->timeout_ms ? cfg->timeout_ms : 15000u;
    fab->boot_sock = -1;

    int ndev = 0;
    struct ibv_device** dev_list = g_rdma.get_device_list(&ndev);
    if (!dev_list || ndev <= 0) {
        if (dev_list) g_rdma.free_device_list(dev_list);
        set_err(err_buf, err_cap, "no Apple RDMA devices found (check `rdma_ctl status`)");
        free(fab);
        return -ENODEV;
    }

    for (uint32_t i = 0; i < cfg->num_devs; ++i) {
        const char* want = cfg->dev_names[i];
        struct ibv_device* found = NULL;
        for (int j = 0; j < ndev; ++j) {
            if (want && strcmp(g_rdma.get_device_name(dev_list[j]), want) == 0) {
                found = dev_list[j];
                break;
            }
        }
        if (!found) {
            set_err(err_buf, err_cap, "RDMA device '%s' not found", want ? want : "(null)");
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return -ENODEV;
        }
        Tb5Dev* d = &fab->devs[i];
        snprintf(d->name, sizeof(d->name), "%s", want);
        d->ctx = g_rdma.open_device(found);
        if (!d->ctx) {
            set_err(err_buf, err_cap, "ibv_open_device(%s) failed: %s", d->name, strerror(errno));
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return -EIO;
        }
        struct ibv_port_attr pattr;
        if (rdma_query_port_dyn(d->ctx, 1, &pattr) != 0) {
            set_err(err_buf, err_cap, "ibv_query_port(%s) failed: %s", d->name, strerror(errno));
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return -EIO;
        }
        if (pattr.state != IBV_PORT_ACTIVE) {
            set_err(err_buf, err_cap, "RDMA port %s is not ACTIVE (state=%d)", d->name, pattr.state);
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return -ENETDOWN;
        }
        const char* gid_reason = NULL;
        int grc = select_hca_gid(d->ctx, d->name, &pattr, cfg->gid_index, &d->sgid_index, &d->gid, &gid_reason, err_buf, err_cap);
        if (grc != 0) {
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return grc;
        }
        char gid_str[INET6_ADDRSTRLEN] = {0};
        inet_ntop(AF_INET6, d->gid.raw, gid_str, sizeof(gid_str));
        fprintf(stderr, "[tb5_rdma] %s: selected sgid_index=%u gid=%s (%s)\n",
                d->name, (unsigned)d->sgid_index, gid_str, gid_reason ? gid_reason : "auto");
        d->lid = pattr.lid;
        d->pd = g_rdma.alloc_pd(d->ctx);
        if (!d->pd) {
            set_err(err_buf, err_cap, "ibv_alloc_pd(%s) failed: %s", d->name, strerror(errno));
            g_rdma.free_device_list(dev_list);
            tb5_fabric_close(fab);
            return -ENOMEM;
        }
    }
    g_rdma.free_device_list(dev_list);

    // Create decode lanes (0 and 1) on every device, plus prefill lane (2) if HCA supports 3 QPs.
    uint32_t local_lanes = TB5_MAX_LANES;
    for (uint32_t i = 0; i < fab->num_devs; ++i) {
        for (uint32_t l = 0; l < 2u; ++l) {
            if (create_lane(&fab->devs[i], l, i, err_buf, err_cap) != 0) {
                tb5_fabric_close(fab);
                return -EIO;
            }
        }
    }
    // Attempt 3rd QP (prefill lane 2); gracefully fall back to 2 lanes if max_qp < 3.
    char pf_err[128] = {0};
    for (uint32_t i = 0; i < fab->num_devs; ++i) {
        if (create_lane(&fab->devs[i], TB5_LANE_PREFILL, i, pf_err, sizeof(pf_err)) != 0) {
            local_lanes = 2u;
            for (uint32_t j = 0; j <= i; ++j) destroy_lane(&fab->devs[j].lanes[TB5_LANE_PREFILL]);
            break;
        }
    }
    fab->num_lanes = local_lanes;

    // Bootstrap TCP connection + constant-time shared-secret auth + model/compat handshake.
    int sock = -1;
    if (cfg->is_rank0) {
        sock = tcp_connect_retry(cfg->peer_ip, cfg->port, err_buf, err_cap);
        if (sock < 0) {
            tb5_fabric_close(fab);
            return -ECONNREFUSED;
        }
        fab->boot_sock = sock;

        BootHello hi;
        memset(&hi, 0, sizeof(hi));
        hi.magic = TB5_BOOT_MAGIC;
        hi.version = TB5_BOOT_VERSION;
        hi.num_devs = fab->num_devs;
        hi.num_lanes = fab->num_lanes;
        hi.token_len = cfg->auth_token_len;
        hi.compat = cfg->compat;
        if (send_all(sock, &hi, sizeof(hi)) != 0 ||
            (hi.token_len > 0 && send_all(sock, cfg->auth_token, hi.token_len) != 0)) {
            set_err(err_buf, err_cap, "bootstrap hello send failed");
            tb5_fabric_close(fab);
            return -EIO;
        }
        BootResp resp;
        if (recv_all(sock, &resp, sizeof(resp)) != 0) {
            set_err(err_buf, err_cap, "bootstrap hello response failed (Rank 1 closed connection — check --allow-peer and shared --token)");
            tb5_fabric_close(fab);
            return -EIO;
        }
        if (resp.status == 1u) {
            set_err(err_buf, err_cap, "RDMA peer rejected shared-secret auth token");
            tb5_fabric_close(fab);
            return -EACCES;
        }
        if (resp.status == 3u) {
            set_err(err_buf, err_cap, "RDMA peer model/layer/kernel config mismatch (verify identical checkpoint, --start-layer, and env flags on both Macs)");
            tb5_fabric_close(fab);
            return -EINVAL;
        }
        if (resp.status != 0u || resp.num_lanes < 2u || resp.num_lanes > fab->num_lanes) {
            set_err(err_buf, err_cap, "RDMA peer dev/lane config mismatch (status=%u peer_lanes=%u)", resp.status, resp.num_lanes);
            tb5_fabric_close(fab);
            return -EINVAL;
        }
        if (resp.num_lanes < fab->num_lanes) {
            for (uint32_t i = 0; i < fab->num_devs; ++i) destroy_lane(&fab->devs[i].lanes[TB5_LANE_PREFILL]);
            fab->num_lanes = resp.num_lanes;
        }
        apply_boot_sock_opts(sock, 30);
    } else {
        int lfd = tcp_listen_bind(cfg->bind_ip, cfg->port, err_buf, err_cap);
        if (lfd < 0) {
            tb5_fabric_close(fab);
            return -EADDRNOTAVAIL;
        }
        // Loop on accept() until an authenticated Rank 0 handshake succeeds so stray port scans
        // or unauthorized probes never kill Rank 1 after loading 138 GiB of wired Metal weights.
        for (;;) {
            struct sockaddr_in peer_addr;
            socklen_t peer_len = sizeof(peer_addr);
            int cfd = accept(lfd, (struct sockaddr*)&peer_addr, &peer_len);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                set_err(err_buf, err_cap, "bootstrap accept failed: %s", strerror(errno));
                close(lfd);
                tb5_fabric_close(fab);
                return -EIO;
            }
            if (has_allowed_peer && peer_addr.sin_addr.s_addr != allowed_addr.s_addr) {
                char ip_s[INET_ADDRSTRLEN] = {0};
                inet_ntop(AF_INET, &peer_addr.sin_addr, ip_s, sizeof(ip_s));
                fprintf(stderr, "[tb5_rdma] ignored bootstrap connect from disallowed peer %s\n", ip_s);
                close(cfd);
                continue;
            }
            apply_boot_sock_opts(cfd, 2); // strict 2s pre-auth read timeout

            BootHello hi;
            if (recv_all(cfd, &hi, sizeof(hi)) != 0 || hi.magic != TB5_BOOT_MAGIC || hi.version != TB5_BOOT_VERSION || hi.token_len > 256u) {
                fprintf(stderr, "[tb5_rdma] ignored malformed/probe bootstrap connection (continuing to listen)\n");
                close(cfd);
                continue;
            }
            char got_tok[256] = {0};
            if (hi.token_len > 0 && recv_all(cfd, got_tok, hi.token_len) != 0) {
                fprintf(stderr, "[tb5_rdma] ignored truncated bootstrap token (continuing to listen)\n");
                close(cfd);
                continue;
            }
            BootResp resp = { .status = 0u, .num_lanes = 0u };
            if (!ct_token_eq(cfg->auth_token, cfg->auth_token_len, got_tok, hi.token_len)) {
                resp.status = 1u;
                (void)send_all(cfd, &resp, sizeof(resp));
                fprintf(stderr, "[tb5_rdma] rejected unauthorized bootstrap attempt (continuing to listen)\n");
                close(cfd);
                continue;
            }
            // Authenticated Rank 0 peer: enforce strict dev/lane & model compatibility.
            if (hi.num_devs != fab->num_devs || hi.num_lanes < 2u) {
                resp.status = 2u;
                (void)send_all(cfd, &resp, sizeof(resp));
                set_err(err_buf, err_cap, "Rank 0 dev/lane mismatch (got devs=%u lanes=%u, local devs=%u lanes=%u)",
                        hi.num_devs, hi.num_lanes, fab->num_devs, fab->num_lanes);
                close(cfd);
                close(lfd);
                tb5_fabric_close(fab);
                return -EINVAL;
            }
            Tb5ModelCompat peer_compat = hi.compat;
            if (!compat_equal(&peer_compat, &cfg->compat)) {
                resp.status = 3u;
                (void)send_all(cfd, &resp, sizeof(resp));
                set_err(err_buf, err_cap,
                        "Rank 0 model/kernel config mismatch (peer H=%u I=%u E=%u K=%u start=%u layers=%u flags=0x%x vs local H=%u I=%u E=%u K=%u start=%u layers=%u flags=0x%x)",
                        hi.compat.hidden, hi.compat.inter, hi.compat.experts, hi.compat.topk,
                        hi.compat.start_layer, hi.compat.num_layers, hi.compat.compat_flags,
                        cfg->compat.hidden, cfg->compat.inter, cfg->compat.experts, cfg->compat.topk,
                        cfg->compat.start_layer, cfg->compat.num_layers, cfg->compat.compat_flags);
                close(cfd);
                close(lfd);
                tb5_fabric_close(fab);
                return -EINVAL;
            }
            uint32_t neg_lanes = (hi.num_lanes < fab->num_lanes) ? hi.num_lanes : fab->num_lanes;
            if (neg_lanes < fab->num_lanes) {
                for (uint32_t i = 0; i < fab->num_devs; ++i) destroy_lane(&fab->devs[i].lanes[TB5_LANE_PREFILL]);
                fab->num_lanes = neg_lanes;
            }
            resp.status = 0u;
            resp.num_lanes = neg_lanes;
            apply_boot_sock_opts(cfd, 30);
            if (send_all(cfd, &resp, sizeof(resp)) != 0) {
                set_err(err_buf, err_cap, "failed sending bootstrap response");
                close(cfd);
                close(lfd);
                tb5_fabric_close(fab);
                return -EIO;
            }
            close(lfd);
            sock = cfd;
            fab->boot_sock = sock;
            break;
        }
    }

    // Exchange QpWireInfo[num_devs][num_lanes]
    QpWireInfo loc[TB5_MAX_DEVS][TB5_MAX_LANES];
    QpWireInfo rem[TB5_MAX_DEVS][TB5_MAX_LANES];
    memset(loc, 0, sizeof(loc));
    memset(rem, 0, sizeof(rem));
    for (uint32_t i = 0; i < fab->num_devs; ++i) {
        for (uint32_t l = 0; l < fab->num_lanes; ++l) {
            loc[i][l].qpn = fab->devs[i].lanes[l].qp->qp_num;
            loc[i][l].psn = fab->devs[i].lanes[l].psn;
            loc[i][l].lid = fab->devs[i].lid;
            memcpy(loc[i][l].gid, fab->devs[i].gid.raw, 16);
        }
    }
    const size_t xchg_bytes = (size_t)fab->num_devs * TB5_MAX_LANES * sizeof(QpWireInfo);
    if (cfg->is_rank0) {
        if (send_all(sock, loc, xchg_bytes) != 0 || recv_all(sock, rem, xchg_bytes) != 0) {
            set_err(err_buf, err_cap, "QP wire info exchange failed");
            tb5_fabric_close(fab);
            return -EIO;
        }
    } else {
        if (recv_all(sock, rem, xchg_bytes) != 0 || send_all(sock, loc, xchg_bytes) != 0) {
            set_err(err_buf, err_cap, "QP wire info exchange failed");
            tb5_fabric_close(fab);
            return -EIO;
        }
    }

    for (uint32_t i = 0; i < fab->num_devs; ++i) {
        for (uint32_t l = 0; l < fab->num_lanes; ++l) {
            if (connect_lane(&fab->devs[i], l, &rem[i][l], err_buf, err_cap) != 0) {
                tb5_fabric_close(fab);
                return -EIO;
            }
        }
    }

    // Final TCP barrier so both sides are in RTS with all 32 recvs pre-posted per QP
    uint8_t ok = 1u;
    if (cfg->is_rank0) {
        if (send_all(sock, &ok, 1) != 0 || recv_all(sock, &ok, 1) != 0 || ok != 1u) {
            set_err(err_buf, err_cap, "RDMA RTS barrier failed");
            tb5_fabric_close(fab);
            return -EIO;
        }
    } else {
        if (recv_all(sock, &ok, 1) != 0 || ok != 1u || send_all(sock, &ok, 1) != 0) {
            set_err(err_buf, err_cap, "RDMA RTS barrier failed");
            tb5_fabric_close(fab);
            return -EIO;
        }
    }

    // Live per-cable RDMA data-path probe (verifies exact --rdma-devs order & active UC traffic).
    int probe_rc = run_rdma_startup_probe(fab, cfg->is_rank0, err_buf, err_cap);
    if (probe_rc != 0) {
        tb5_fabric_close(fab);
        return probe_rc;
    }

    *out_fab = fab;
    return 0;
}

uint32_t tb5_fabric_num_devs(const Tb5Fabric* fab) { return fab ? fab->num_devs : 0; }
uint32_t tb5_fabric_num_lanes(const Tb5Fabric* fab) { return fab ? fab->num_lanes : 0; }

static inline void mark_peer_dead(Tb5Fabric* fab) {
    atomic_store_explicit(&fab->peer_dead, 1, memory_order_release);
}

static inline int is_peer_dead(const Tb5Fabric* fab) {
    return atomic_load_explicit(&fab->peer_dead, memory_order_acquire) != 0;
}

void tb5_fabric_mark_dead(Tb5Fabric* fab) {
    if (fab) mark_peer_dead(fab);
}

int tb5_fabric_peer_alive(Tb5Fabric* fab) {
    if (!fab || is_peer_dead(fab) || fab->boot_sock < 0) return 0;
    struct pollfd pfd = { .fd = fab->boot_sock, .events = POLLIN, .revents = 0 };
    int r = poll(&pfd, 1, 0);
    if (r > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            mark_peer_dead(fab);
            return 0;
        }
        if (pfd.revents & POLLIN) {
            char b;
            ssize_t n = recv(fab->boot_sock, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                mark_peer_dead(fab);
                return 0;
            }
        }
    }
    return 1;
}

// ============================================================================
// Scatter-Gather Byte Copy Helpers
// ============================================================================
static void copy_from_iovs(const Tb5Iov* iovs, uint32_t niov, size_t byte_off, uint8_t* dst, size_t len) {
    size_t skip = byte_off;
    size_t rem = len;
    size_t out_at = 0;
    for (uint32_t i = 0; i < niov && rem > 0; ++i) {
        if (skip >= iovs[i].len) {
            skip -= iovs[i].len;
            continue;
        }
        size_t avail = iovs[i].len - skip;
        size_t take = (avail < rem) ? avail : rem;
        memcpy(dst + out_at, (const uint8_t*)iovs[i].base + skip, take);
        skip = 0;
        out_at += take;
        rem -= take;
    }
}

static void copy_to_iovs(const Tb5Iov* iovs, uint32_t niov, size_t byte_off, const uint8_t* src, size_t len) {
    size_t skip = byte_off;
    size_t rem = len;
    size_t in_at = 0;
    for (uint32_t i = 0; i < niov && rem > 0; ++i) {
        if (skip >= iovs[i].len) {
            skip -= iovs[i].len;
            continue;
        }
        size_t avail = iovs[i].len - skip;
        size_t take = (avail < rem) ? avail : rem;
        memcpy((uint8_t*)iovs[i].base + skip, src + in_at, take);
        skip = 0;
        in_at += take;
        rem -= take;
    }
}

static uint32_t calc_need_acks(uint32_t chunks_on_dev) {
    if (chunks_on_dev <= TB5_WINDOW_SLOTS) return 0u;
    return (chunks_on_dev - TB5_WINDOW_SLOTS + TB5_ACK_BATCH - 1u) / TB5_ACK_BATCH;
}

static int post_data_chunk(Tb5Fabric* fab, Tb5SendState* st, uint32_t dev_idx, uint32_t chunk_global) {
    Tb5QpLane* ln = &fab->devs[dev_idx].lanes[st->lane];
    const uint32_t sbytes = ln->slot_bytes;
    const uint32_t pbytes = sbytes - TB5_CHUNK_HDR_BYTES;
    const size_t byte_off = (size_t)chunk_global * pbytes;
    const size_t copy_len = ((size_t)st->total_bytes - byte_off < pbytes)
        ? ((size_t)st->total_bytes - byte_off)
        : (size_t)pbytes;
    const uint32_t slot = ln->tx_cursor;
    ln->tx_cursor = (slot + 1u) % TB5_RING_SLOTS;
    uint8_t* dst = ln->tx_buf + (size_t)slot * sbytes;
    ChunkHdr chdr = {
        .tag = TB5_TAG_DATA,
        .val = st->total_bytes,
        .msg_id = st->msg_id,
        .chunk_idx = chunk_global,
    };
    memcpy(dst, &chdr, TB5_CHUNK_HDR_BYTES);
    copy_from_iovs(st->iovs, st->niov, byte_off, dst + TB5_CHUNK_HDR_BYTES, copy_len);
    if (copy_len < pbytes) memset(dst + TB5_CHUNK_HDR_BYTES + copy_len, 0, pbytes - copy_len);

    struct ibv_sge sge = {
        .addr = (uintptr_t)dst,
        .length = sbytes, // Exact send.length == recv.length required by Apple librdma
        .lkey = ln->tx_mr->lkey,
    };
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = TB5_WR_TX_DATA;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    struct ibv_send_wr* bad = NULL;
    if (ibv_post_send(ln->qp, &wr, &bad) != 0) {
        mark_peer_dead(fab);
        return -EIO;
    }
    st->sent_on_dev[dev_idx]++;
    st->credits[dev_idx]--;
    st->send_inflight[dev_idx]++;
    return 0;
}

int tb5_send_start(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov, Tb5SendState* st) {
    if (!fab || !iovs || !st || niov == 0 || niov > 8u || lane >= fab->num_lanes) return -EINVAL;
    if (is_peer_dead(fab)) return -EPIPE;

    size_t total = 0;
    for (uint32_t i = 0; i < niov; ++i) total += iovs[i].len;
    if (total == 0 || total > TB5_MAX_MSG_BYTES) return -EINVAL;

    memset(st, 0, sizeof(*st));
    st->lane = lane;
    fab->lane_tx_msg_id[lane]++;
    if (fab->lane_tx_msg_id[lane] == 0u) fab->lane_tx_msg_id[lane] = 1u;
    st->msg_id = fab->lane_tx_msg_id[lane];
    st->total_bytes = (uint32_t)total;
    st->niov = niov;
    for (uint32_t i = 0; i < niov; ++i) st->iovs[i] = iovs[i];

    const uint32_t nd = fab->num_devs;
    const uint32_t pbytes = fab->devs[0].lanes[lane].slot_bytes - TB5_CHUNK_HDR_BYTES;
    st->total_chunks = (uint32_t)((total + pbytes - 1u) / pbytes);

    for (uint32_t d = 0; d < nd; ++d) {
        uint32_t c = (st->total_chunks > d) ? ((st->total_chunks - 1u - d) / nd + 1u) : 0u;
        st->chunks_per_dev[d] = c;
        st->credits[d] = TB5_WINDOW_SLOTS;
        st->need_acks[d] = calc_need_acks(c);
    }
    st->active = 1u;

    // Immediately post up to TB5_WINDOW_SLOTS chunks per cable round-robin across all cables.
    // For all decode RPCs (<= 24 chunks/cable = 1.5 MiB across 4 cables), this posts 100% of the message!
    for (uint32_t round = 0; round < TB5_WINDOW_SLOTS; ++round) {
        int posted_any = 0;
        for (uint32_t d = 0; d < nd; ++d) {
            if (st->sent_on_dev[d] < st->chunks_per_dev[d] && st->credits[d] > 0) {
                uint32_t chunk_global = st->sent_on_dev[d] * nd + d;
                int rc = post_data_chunk(fab, st, d, chunk_global);
                if (rc != 0) { st->active = 0; return rc; }
                posted_any = 1;
            }
        }
        if (!posted_any) break;
    }
    return 0;
}

int tb5_send_finish(Tb5Fabric* fab, Tb5SendState* st) {
    if (!fab || !st || !st->active) return -EINVAL;
    const uint32_t nd = fab->num_devs;
    const uint64_t deadline = now_ns() + (uint64_t)fab->timeout_ms * 1000000ULL;
    uint64_t spin_polls = 0;

    for (;;) {
        int all_done = 1;
        int progressed = 0;
        for (uint32_t d = 0; d < nd; ++d) {
            if (st->chunks_per_dev[d] == 0) continue;
            Tb5QpLane* ln = &fab->devs[d].lanes[st->lane];

            // Poll CQ for send completions and incoming credit ACKs (or early peer response chunks)
            struct ibv_wc wcs[32];
            int n = ibv_poll_cq(ln->cq, 32, wcs);
            if (n < 0) { mark_peer_dead(fab); st->active = 0; return -EIO; }
            if (n > 0) progressed = 1;
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[tb5_rdma] send WC err dev=%s lane=%u status=%d (%s) wr_id=0x%llx\n",
                            fab->devs[d].name, st->lane, wcs[i].status,
                            g_rdma.wc_status_str(wcs[i].status), (unsigned long long)wcs[i].wr_id);
                    mark_peer_dead(fab);
                    st->active = 0;
                    return -EIO;
                }
                if (wcs[i].wr_id == TB5_WR_TX_DATA) {
                    if (st->send_inflight[d] > 0) st->send_inflight[d]--;
                } else if (wcs[i].wr_id < TB5_RING_SLOTS) {
                    uint32_t slot = (uint32_t)wcs[i].wr_id;
                    const uint8_t* ptr = ln->rx_buf + (size_t)slot * ln->slot_bytes;
                    ChunkHdr chdr;
                    memcpy(&chdr, ptr, TB5_CHUNK_HDR_BYTES);
                    if (chdr.tag == TB5_TAG_DATA) {
                        // Peer response arrived early while draining local TX CQ; stash for tb5_recv_iov
                        if (ln->rx_stash_count >= TB5_RING_SLOTS) {
                            fprintf(stderr, "[tb5_rdma] rx_stash overflow dev=%s lane=%u\n", fab->devs[d].name, st->lane);
                            mark_peer_dead(fab);
                            st->active = 0;
                            return -EOVERFLOW;
                        }
                        uint32_t idx = (ln->rx_stash_head + ln->rx_stash_count) % TB5_RING_SLOTS;
                        ln->rx_stash[idx].slot = slot;
                        ln->rx_stash_count++;
                        continue;
                    }
                    if (chdr.tag != TB5_TAG_ACK ||
                        chdr.val != TB5_ACK_BATCH ||
                        chdr.msg_id != st->msg_id ||
                        st->got_acks[d] >= st->need_acks[d] ||
                        chdr.chunk_idx != st->got_acks[d]) {
                        fprintf(stderr, "[tb5_rdma] invalid ACK during send_finish dev=%s lane=%u tag=0x%x val=%u msg=%u!=%u seq=%u!=%u\n",
                                fab->devs[d].name, st->lane, chdr.tag, chdr.val,
                                chdr.msg_id, st->msg_id, chdr.chunk_idx, st->got_acks[d]);
                        mark_peer_dead(fab);
                        st->active = 0;
                        return -EPROTO;
                    }
                    st->credits[d] += chdr.val;
                    st->got_acks[d]++;
                    ln->rx_expected = (slot + 1u) % TB5_RING_SLOTS;
                    if (post_recv_slot(ln, slot) != 0) {
                        mark_peer_dead(fab);
                        st->active = 0;
                        return -EIO;
                    }
                }
            }

            // Stream remaining chunks when credits and TX ring space allow
            while (st->sent_on_dev[d] < st->chunks_per_dev[d] &&
                   st->credits[d] > 0 &&
                   st->send_inflight[d] < TB5_RING_SLOTS) {
                uint32_t chunk_global = st->sent_on_dev[d] * nd + d;
                int rc = post_data_chunk(fab, st, d, chunk_global);
                if (rc != 0) { st->active = 0; return rc; }
                progressed = 1;
            }

            if (st->sent_on_dev[d] < st->chunks_per_dev[d] ||
                st->send_inflight[d] > 0 ||
                st->got_acks[d] < st->need_acks[d]) {
                all_done = 0;
            }
        }
        if (all_done) {
            st->active = 0;
            return 0;
        }
        if (progressed) {
            spin_polls = 0;
        } else {
            spin_polls++;
            if ((spin_polls & 4095ULL) == 0ULL) {
                if (now_ns() > deadline || !tb5_fabric_peer_alive(fab)) {
                    mark_peer_dead(fab);
                    st->active = 0;
                    return -ETIMEDOUT;
                }
            } else if (is_peer_dead(fab)) {
                st->active = 0;
                return -EPIPE;
            }
        }
    }
}

int tb5_send_iov(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov) {
    Tb5SendState st;
    int rc = tb5_send_start(fab, lane, iovs, niov, &st);
    if (rc != 0) return rc;
    return tb5_send_finish(fab, &st);
}

static int consume_rx_chunk(
    Tb5Fabric* fab,
    uint32_t d,
    uint32_t lane,
    uint32_t slot,
    const Tb5Iov* iovs,
    uint32_t niov,
    size_t cap_bytes,
    int* have_meta,
    uint32_t* msg_id,
    uint32_t* total_bytes,
    uint32_t* total_chunks,
    uint32_t* chunks_per_dev,
    uint32_t* got_on_dev,
    uint32_t* need_acks,
    uint32_t* sent_acks,
    uint32_t* ack_inflight,
    uint32_t* total_got,
    uint64_t* deadline
) {
    const uint32_t nd = fab->num_devs;
    Tb5QpLane* ln = &fab->devs[d].lanes[lane];
    const uint32_t sbytes = ln->slot_bytes;
    const uint32_t pbytes = sbytes - TB5_CHUNK_HDR_BYTES;
    const uint8_t* src = ln->rx_buf + (size_t)slot * sbytes;
    ChunkHdr chdr;
    memcpy(&chdr, src, TB5_CHUNK_HDR_BYTES);

    if (chdr.tag != TB5_TAG_DATA) {
        fprintf(stderr, "[tb5_rdma] unexpected chunk tag 0x%x during recv dev=%s lane=%u\n",
                chdr.tag, fab->devs[d].name, lane);
        mark_peer_dead(fab);
        return -EPROTO;
    }
    if (!(*have_meta)) {
        *total_bytes = chdr.val;
        *msg_id = chdr.msg_id;
        if (*total_bytes == 0 || *total_bytes > cap_bytes || *total_bytes > TB5_MAX_MSG_BYTES) {
            fprintf(stderr, "[tb5_rdma] bad recv msg size %u (cap=%zu)\n", *total_bytes, cap_bytes);
            mark_peer_dead(fab);
            return -EMSGSIZE;
        }
        *total_chunks = (*total_bytes + pbytes - 1u) / pbytes;
        for (uint32_t k = 0; k < nd; ++k) {
            chunks_per_dev[k] = (*total_chunks > k) ? ((*total_chunks - 1u - k) / nd + 1u) : 0u;
            need_acks[k] = calc_need_acks(chunks_per_dev[k]);
        }
        *have_meta = 1;
        *deadline = now_ns() + (uint64_t)fab->timeout_ms * 1000000ULL;
    } else if (chdr.val != *total_bytes || chdr.msg_id != *msg_id) {
        fprintf(stderr, "[tb5_rdma] inconsistent chunk meta bytes=%u!=%u msg_id=%u!=%u dev=%s lane=%u\n",
                chdr.val, *total_bytes, chdr.msg_id, *msg_id, fab->devs[d].name, lane);
        mark_peer_dead(fab);
        return -EPROTO;
    }

    if (got_on_dev[d] >= chunks_per_dev[d]) {
        fprintf(stderr, "[tb5_rdma] extra chunk on dev=%s lane=%u (got=%u >= expected=%u)\n",
                fab->devs[d].name, lane, got_on_dev[d], chunks_per_dev[d]);
        mark_peer_dead(fab);
        return -EPROTO;
    }

    uint32_t local_idx = got_on_dev[d];
    uint32_t chunk_global = local_idx * nd + d;
    if (chdr.chunk_idx != chunk_global || chunk_global >= *total_chunks) {
        fprintf(stderr, "[tb5_rdma] out-of-order/dropped chunk on dev=%s lane=%u got_idx=%u expected=%u\n",
                fab->devs[d].name, lane, chdr.chunk_idx, chunk_global);
        mark_peer_dead(fab);
        return -EPROTO;
    }

    size_t byte_off = (size_t)chunk_global * pbytes;
    size_t copy_len = ((size_t)(*total_bytes) - byte_off < pbytes)
        ? ((size_t)(*total_bytes) - byte_off)
        : (size_t)pbytes;

    copy_to_iovs(iovs, niov, byte_off, src + TB5_CHUNK_HDR_BYTES, copy_len);

    // Re-post recv slot immediately before sending any credit ACK or returning
    ln->rx_expected = (slot + 1u) % TB5_RING_SLOTS;
    if (post_recv_slot(ln, slot) != 0) {
        mark_peer_dead(fab);
        return -EIO;
    }

    got_on_dev[d]++;
    (*total_got)++;

    // Send deterministic credit ACK every TB5_ACK_BATCH chunks up to need_acks[d]
    // Double-buffered across slots [RING_SLOTS, RING_SLOTS+1] so ACK k+1 never overwrites in-flight ACK k.
    if (sent_acks[d] < need_acks[d] &&
        got_on_dev[d] >= (sent_acks[d] + 1u) * TB5_ACK_BATCH) {
        uint8_t* ack_ptr = ln->tx_buf + (size_t)(TB5_RING_SLOTS + (sent_acks[d] & 1u)) * sbytes;
        ChunkHdr ahdr = {
            .tag = TB5_TAG_ACK,
            .val = TB5_ACK_BATCH,
            .msg_id = *msg_id,
            .chunk_idx = sent_acks[d],
        };
        memcpy(ack_ptr, &ahdr, TB5_CHUNK_HDR_BYTES);
        struct ibv_sge asge = {
            .addr = (uintptr_t)ack_ptr,
            .length = sbytes, // Exact send.length == recv.length
            .lkey = ln->tx_mr->lkey,
        };
        struct ibv_send_wr awr;
        memset(&awr, 0, sizeof(awr));
        awr.wr_id = TB5_WR_TX_ACK;
        awr.sg_list = &asge;
        awr.num_sge = 1;
        awr.opcode = IBV_WR_SEND;
        awr.send_flags = IBV_SEND_SIGNALED;
        struct ibv_send_wr* bad = NULL;
        if (ibv_post_send(ln->qp, &awr, &bad) != 0) {
            mark_peer_dead(fab);
            return -EIO;
        }
        sent_acks[d]++;
        ack_inflight[d]++;
    }
    return 0;
}

int tb5_recv_iov(
    Tb5Fabric* fab,
    uint32_t lane,
    const Tb5Iov* iovs,
    uint32_t niov,
    uint32_t* out_bytes,
    int idle_wait
) {
    if (!fab || !iovs || niov == 0 || niov > 8u || lane >= fab->num_lanes) return -EINVAL;
    if (is_peer_dead(fab)) return idle_wait ? 1 : -EPIPE;

    size_t cap_bytes = 0;
    for (uint32_t i = 0; i < niov; ++i) cap_bytes += iovs[i].len;

    const uint32_t nd = fab->num_devs;

    int have_meta = 0;
    uint32_t msg_id = 0;
    uint32_t total_bytes = 0;
    uint32_t total_chunks = 0;
    uint32_t chunks_per_dev[TB5_MAX_DEVS] = {0};
    uint32_t got_on_dev[TB5_MAX_DEVS] = {0};
    uint32_t need_acks[TB5_MAX_DEVS] = {0};
    uint32_t sent_acks[TB5_MAX_DEVS] = {0};
    uint32_t ack_inflight[TB5_MAX_DEVS] = {0};
    uint32_t total_got = 0;

    uint64_t deadline = idle_wait ? 0ULL : (now_ns() + (uint64_t)fab->timeout_ms * 1000000ULL);
    uint64_t idle_start_ns = idle_wait ? now_ns() : 0ULL;
    uint64_t idle_polls = 0;
    uint64_t active_polls = 0;

    for (;;) {
        int progressed = 0;
        for (uint32_t d = 0; d < nd; ++d) {
            if (have_meta && got_on_dev[d] >= chunks_per_dev[d] && ack_inflight[d] == 0) continue;
            Tb5QpLane* ln = &fab->devs[d].lanes[lane];

            // First drain any early-arriving RX chunks stashed during tb5_send_finish
            while (ln->rx_stash_count > 0 && (!have_meta || got_on_dev[d] < chunks_per_dev[d])) {
                Tb5RxStashEntry e = ln->rx_stash[ln->rx_stash_head];
                ln->rx_stash_head = (ln->rx_stash_head + 1u) % TB5_RING_SLOTS;
                ln->rx_stash_count--;
                progressed = 1;
                int rc = consume_rx_chunk(fab, d, lane, e.slot, iovs, niov, cap_bytes,
                                          &have_meta, &msg_id, &total_bytes, &total_chunks,
                                          chunks_per_dev, got_on_dev, need_acks, sent_acks,
                                          ack_inflight, &total_got, &deadline);
                if (rc != 0) return rc;
            }
            if (have_meta && got_on_dev[d] >= chunks_per_dev[d] && ack_inflight[d] == 0) continue;

            struct ibv_wc wcs[32];
            int n = ibv_poll_cq(ln->cq, 32, wcs);
            if (n < 0) { mark_peer_dead(fab); return -EIO; }
            if (n == 0) continue;
            progressed = 1;

            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[tb5_rdma] recv WC err dev=%s lane=%u status=%d (%s) wr_id=0x%llx\n",
                            fab->devs[d].name, lane, wcs[i].status,
                            g_rdma.wc_status_str(wcs[i].status), (unsigned long long)wcs[i].wr_id);
                    mark_peer_dead(fab);
                    return -EIO;
                }
                if (wcs[i].wr_id == TB5_WR_TX_ACK) {
                    if (ack_inflight[d] > 0) ack_inflight[d]--;
                    continue;
                }
                if (wcs[i].wr_id >= TB5_RING_SLOTS) continue;

                uint32_t slot = (uint32_t)wcs[i].wr_id;
                int rc = consume_rx_chunk(fab, d, lane, slot, iovs, niov, cap_bytes,
                                          &have_meta, &msg_id, &total_bytes, &total_chunks,
                                          chunks_per_dev, got_on_dev, need_acks, sent_acks,
                                          ack_inflight, &total_got, &deadline);
                if (rc != 0) return rc;
            }
        }

        if (have_meta && total_got == total_chunks) {
            int acks_clear = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                if (ack_inflight[d] > 0) { acks_clear = 0; break; }
            }
            if (acks_clear) {
                if (out_bytes) *out_bytes = total_bytes;
                return 0;
            }
        }

        if (!progressed) {
            if (!have_meta && idle_wait) {
                if (is_peer_dead(fab)) return 1;
                idle_polls++;
                if ((idle_polls & 4095ULL) == 0ULL) {
                    if (!tb5_fabric_peer_alive(fab)) return 1; // clean peer disconnect
                    uint64_t idle_ns = now_ns() - idle_start_ns;
                    // Stay hot across RTX C=1..16 (20-67 ms) and DGX Spark C=1..8 (~95 ms) inter-window gaps
                    // to avoid macOS nanosleep wake-up penalties, then back off when genuinely idle.
                    static uint64_t spin_limit_ns = 0;
                    if (spin_limit_ns == 0) {
                        uint64_t ms = 250;
                        const char* env_ms = getenv("HYBRIDAFD_RDMA_IDLE_SPIN_MS");
                        if (env_ms && env_ms[0]) {
                            long v = strtol(env_ms, NULL, 10);
                            if (v >= 1 && v <= 5000) ms = (uint64_t)v;
                        }
                        spin_limit_ns = ms * 1000000ULL;
                    }
                    if (idle_ns > spin_limit_ns) {
                        struct timespec ts = {
                            .tv_sec = 0,
                            .tv_nsec = (idle_ns > (spin_limit_ns + 750000000ULL)) ? 1000000L : 200000L, // 200 us -> 1 ms
                        };
                        nanosleep(&ts, NULL);
                        if (!tb5_fabric_peer_alive(fab)) return 1;
                        // Keep sleeping on every subsequent idle check without spinning 4096 polls again.
                        idle_polls = 4095ULL;
                    }
                }
            } else {
                active_polls++;
                if ((active_polls & 4095ULL) == 0ULL) {
                    if (now_ns() > deadline || !tb5_fabric_peer_alive(fab)) {
                        mark_peer_dead(fab);
                        return -ETIMEDOUT;
                    }
                } else if (is_peer_dead(fab)) {
                    return -EPIPE;
                }
            }
        } else {
            idle_polls = 0;
            active_polls = 0;
            if (idle_wait) idle_start_ns = now_ns();
        }
    }
}

#endif // HYBRIDAFD_HAS_APPLE_RDMA
