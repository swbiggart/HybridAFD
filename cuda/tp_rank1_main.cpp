// SPDX-License-Identifier: Apache-2.0
// Multi-host 2x DGX Spark 400G RoCEv2 TP=2 Rank 1 Daemon
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "afd_engine_api.h"
#include "../proto/afd_protocol.h"

#ifndef HYBRIDAFD_VERSION
#define HYBRIDAFD_VERSION "0.0.0-dev"
#endif

#if defined(__aarch64__)
#define HYBRIDAFD_TARGET_ARCH "linux-aarch64"
#elif defined(__x86_64__)
#define HYBRIDAFD_TARGET_ARCH "linux-x86_64"
#else
#define HYBRIDAFD_TARGET_ARCH "linux"
#endif

static uint32_t env_u32(const char* name, uint32_t def) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def;
    return (uint32_t)strtoul(v, nullptr, 10);
}

static uint64_t env_u64(const char* name, uint64_t def) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def;
    return (uint64_t)strtoull(v, nullptr, 10);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--version") == 0 || strcmp(argv[i], "-V") == 0) {
            printf("hybridafd-dsv41-rank1 %s (proto=v%u, target=%s)\n",
                   HYBRIDAFD_VERSION,
                   (unsigned)AFD_PROTO_VERSION, HYBRIDAFD_TARGET_ARCH);
            return 0;
        }
    }
    setenv("AFD_TP_RANK", "1", 1);

    AfdConfig cfg{};
    const char* ckpt = getenv("AFD_CKPT_DIR");
    cfg.ckpt_dir = (ckpt && ckpt[0]) ? ckpt : "/tmp/dsv41_spark_ckpt";
    const char* peer = getenv("AFD_PEER_HOST");
    cfg.peer_host = (peer && peer[0]) ? peer : "127.0.0.1";
    cfg.peer_port = (uint16_t)env_u32("AFD_PEER_PORT", 29950);
    cfg.transport = 0;
    cfg.mtu = env_u32("AFD_MTU", 1500);
    cfg.local_layers = env_u32("AFD_LOCAL_LAYERS", 25);
    cfg.max_slots = env_u32("AFD_MAX_SLOTS", 16);
    cfg.max_context = env_u32("AFD_MAX_CONTEXT", 131072);
    cfg.pingpong = env_u32("AFD_PINGPONG", 1);
    cfg.intra_pingpong = env_u32("AFD_INTRA_PINGPONG", 1);
    cfg.use_dspark = env_u32("AFD_USE_DSPARK", 1);
    cfg.prefill_compress = env_u32("AFD_PREFILL_COMPRESS", 0);
    cfg.dspark_block = env_u32("AFD_DSPARK_BLOCK", 7);
    uint64_t pc_gib = env_u64("AFD_PREFIX_CACHE_GIB", 8);
    cfg.prefix_cache_bytes = pc_gib << 30;
    cfg.tp_size = 2;

    fprintf(stderr, "[tp-rank1] starting K=%u slots=%u ctx=%u dspark=%u block=%u ckpt=%s\n",
            cfg.local_layers, cfg.max_slots, cfg.max_context, cfg.use_dspark, cfg.dspark_block, cfg.ckpt_dir);
    return afd_run_rank1_daemon(&cfg);
}
