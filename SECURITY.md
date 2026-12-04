# Security Policy

## Threat Model & LAN Trust Boundary

HybridAFD disaggregates Attention and KV cache on a Linux NVIDIA Blackwell GPU host (`sm_120` / `sm_121`) from routed MoE execution on an Apple Silicon Mac over a private local network (10GbE / 2.5GbE TCP).

The AFD binary wire protocol (`proto/afd_protocol.h`) runs over **plaintext TCP** and is designed strictly for **private, trusted LAN links** (such as a direct Mac-to-GPU 10GbE cable, an isolated switch VLAN, or a WireGuard/TLS VPN tunnel). It does **not** provide transport encryption and must **not** be exposed directly to untrusted networks or the public internet.

### Default Security Controls (`v0.1.0`)

#### 1. Coordinator HTTP API & `:28131` Stats Sidecar (`./hybridafd serve`)

- The OpenAI-compatible HTTP API binds `127.0.0.1:28130` by default (`0x0AFD` port block; auto-derives `AFD_STATS_PORT = api_port + 1`) and refuses any non-loopback bind (`0.0.0.0`, LAN IP) unless `--api-key` / `HYBRIDAFD_API_KEY` is configured (or `--unsafe-no-auth` / `HYBRIDAFD_ALLOW_UNAUTHENTICATED_LAN=1` is explicitly passed).
- Passes `HYBRIDAFD_API_KEY` and `HYBRIDAFD_TOKEN` to child coordinator processes via environment variables rather than `ps`-visible CLI arguments.
- DeepSeek-V4.1 exposes live AFD telemetry and runtime controls (`/afd_stats`, `/afd_reset_stats`, `/afd_config`) on a dedicated sidecar (`:28131`, or `api_port + 1`). It binds **loopback-only** (`127.0.0.1:28131`) by default (even when `HYBRIDAFD_API_KEY` is set alongside `--host 127.0.0.1`), and binds `0.0.0.0:28131` only when both `HYBRIDAFD_API_KEY` is configured and `AFD_STATS_BIND_LAN=1` is exported (set automatically by `./hybridafd serve` and `docker/entrypoint.sh` only when the API host is non-loopback). Every route enforces constant-time Bearer `HYBRIDAFD_API_KEY` verification whenever a key is configured or the peer is non-loopback; unauthenticated loopback mode rejects incomplete/oversized headers (`400`/`431`), non-loopback or malformed `Host` headers (`403`), and cross-origin `POST` requests carrying an `Origin` header (`403`).
- Multi-host TP=2 (2× DGX Spark) control traffic on `:29970` (`AFD_TP_MASTER`:`AFD_TP_PORT`) requires shared-secret token authentication (`AFD_TP_TOKEN` / `HYBRIDAFD_TOKEN`) on any non-loopback bind and validates wire bounds on every RPC.
- Note on Docker (`docker/docker-compose.yml`): the GPU container uses `network_mode: host` and `ipc: host` for NCCL/RDMA and low-latency 10GbE wire access on trusted private LANs; keep `:28130` behind `HYBRIDAFD_API_KEY` and LAN firewall rules.

#### 2. Mac Metal 4 Worker (`./hybridafd worker` — `hybridafd-mac-worker`)

- Uses TCP only (legacy UDP transport paths are removed).
- Requires a non-empty shared-secret handshake token (`AFD_OP_HELLO`, `HYBRIDAFD_TOKEN` / `--token`, constant-time verification; empty `--token ""` is treated as unset) on any non-loopback bind unless `--unsafe-no-auth` is explicitly passed; `./hybridafd worker` passes the token to child processes via `HYBRIDAFD_TOKEN` env rather than CLI argv.
- Supports `--allow-peer <ipv4>` to restrict TCP connections to a single peer IP (GPU coordinator IP on 1-Mac / EP Rank 0; Rank 0 Mac IP for the TB5 RDMA bootstrap listener on `--ep-rank 1`), rejects unknown CLI flags explicitly, caps concurrent connections (`16`), and enforces `SO_RCVTIMEO` / `SO_SNDTIMEO` plus a 3-second absolute pre-auth deadline.
- Validates all wire frame bounds (`payload_len`, `mb_id`, `n_rows`, `layer_id`, routed expert IDs, compressed block descriptors, and bounded decompression output) at runtime in both Debug and `-OReleaseFast` builds (`metal/afd_moe_worker.zig` and `metal/wire_safety.zig`).

#### 3. Zero-SSH Per-Machine CLI & Zero Outbound Telemetry

- `./hybridafd` never probes remote machines over SSH, never touches `~/.ssh/config`, and never invokes `sudo` automatically.
- **Zero outbound telemetry / offline-first after weight download:** HybridAFD collects and transmits **zero** telemetry, usage analytics, crash reports, or update-check pings. Once model weights (`./hybridafd download`) or prebuilt release tarballs (`scripts/fetch_binaries.py`) are present locally, the CLI, Metal worker, CUDA coordinator, autotuner, and `./hybridafd monitor` TUI (zero listening ports) operate 100% offline with no internet access required.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories on the repository where you obtained this source rather than opening a public issue. Include:

- Affected component (`metal/`, `coordinators/`, `cuda/`, `proto/`, or `cli/`)
- Commit SHA or release tag
- Minimal reproduction steps and expected vs. observed behavior

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
