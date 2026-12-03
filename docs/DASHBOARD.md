# HybridAFD Dashboard (`v0.1.0`)

[← Back to README](../README.md)

<p align="center">
  <img src="assets/dashboard-hero.png" width="100%" alt="HybridAFD Dashboard — 2× RTX PRO 6000 + 2× M5 Ultra (96+ GB) EP=2 live AFD fabric and 253.2 tok/s telemetry">
</p>

**HybridAFD Dashboard** is a zero-dependency, pure-Python stdlib (`http.server` + ES modules) real-time telemetry and benchmark explorer (`dashboard/server.py`, `dashboard/schema.py`, `dashboard/card_svg.py`, and `dashboard/ui/` — `~460 KiB` total) for monitoring a running HybridAFD CUDA coordinator and Apple Silicon Metal 4 worker.

It polls the coordinator's `/afd_stats` (`:8091`), `/health` + Prometheus `/metrics` (`:8090`, 1 Hz for live `tok/s` and active slots), and optional Metal worker `AFD_OP_HEALTH` sockets (`AFD_OP_HELLO` authenticated via `HYBRIDAFD_TOKEN`) in a bounded `2400`-sample server ring buffer so telemetry never interferes with inference latency.

---

## 1. Quick Start

### Launch via `./hybridafd dashboard` (Recommended)

```bash
# Auto-connects to DeepSeek-V4.1's :8091 stats sidecar + :8090 API/metrics and binds 127.0.0.1:8088
./hybridafd dashboard --model deepseek-v41-flash

# Include authenticated live Metal worker AFD_OP_HEALTH telemetry
HYBRIDAFD_TOKEN="<worker-token>" ./hybridafd dashboard \
  --model deepseek-v41-flash \
  --worker-health mac=<mac-ip>:29950

# Preview the resolved launch command without starting the server
./hybridafd dashboard --model deepseek-v41-flash --dry-run --json
```

Open **http://127.0.0.1:8088** in your browser (append `?theme=dark` or `?theme=light` to override your OS color scheme).

### Launch `dashboard/server.py` Directly

```bash
python3 dashboard/server.py \
  --host 127.0.0.1 \
  --port 8088 \
  --coordinator-stats http://127.0.0.1:8091/afd_stats \
  --coordinator-api http://127.0.0.1:8090/health \
  --coordinator-metrics http://127.0.0.1:8090/metrics
```

---

## 2. Live Console & Benchmarks Explorer

HybridAFD Dashboard provides two interactive tabs (with dark/light `THEME` toggle and an inline `API Key` Bearer auth button for `--allow-lan`):

1. **`01 Live Console` — Real-Time AFD Telemetry**
   - **Live Performance KPI Strip:** Active throughput (`tok/s` from `/health` or 1 Hz `/metrics` delta), step wall time & active slot count (`C`), Adaptive DSpark-7 rows→tokens acceptance, overlap hidden ratio, wire rate (`Gbps`), and live residency guards (explicitly showing `unmonitored` rather than false-OK when worker health or local Mac swap isn't connected).
   - **Animated AFD Fabric & CED Cone Canvas:** Interactive topology graph showing the live split between the **CUDA Coordinator** (`Local Attention + KV + Prefix MoE + Engram`) and **Apple Silicon Metal 4 Worker(s)** — automatically splitting into **Rank 0 (`E 0–191`)** and **Rank 1 (`E 192–383`)** with the active peer fabric (`4× TB5 RDMA`, `TB5 Plain TCP`, or `Dual 10GbE Striped`) when `EP=2` is active. Click **Animate** to toggle token packet flow animation along the wire.
   - **Step Anatomy Waterfall & Layer Split:** Real-time per-layer breakdown (`L0..K-1` local GPU vs `L_K..39` remote Metal 4 MoE, ping-pong overlap hidden ratio, Adaptive DSpark-7 depth, and Async-NVMe Engram timing).
   - **5-Channel Live Oscilloscope:** Rolling SVG trace plotting `TOK/S`, bidirectional `WIRE` (`Gbps`), `DSPARK` kept/rows, `BOUND BY` coordinator share, and worker GPU `µs/RPC` (`60 s` / `300 s` window, `H` to hold).
2. **`02 Benchmarks` — Receipt Explorer, CLI Runner Command & SVG Card Renderer**
   - Browse and compare all committed Gate 5 receipts in `benchmarks/receipts/` side-by-side (`C=1`, `C=2/4/8/16`, `2K/8K/32K/80K` prefill, memory residency, and parity proofs), copy the 1-command `bench/run_bench.py` CLI snippet (and click **Refresh receipts** to load your new `hybridafd.bench_run.v1` run), and export publication-grade SVG summary cards via `/api/card/<id>.svg`.

---

## 3. CLI Flags & HTTP Endpoints

### Flags (`./hybridafd dashboard` / `dashboard/server.py`)

| Flag | Default | Description |
|---|---|---|
| `--model <slug>` | *(none)* | Auto-splits coordinator endpoints for `deepseek-v41-flash` (`:8091/afd_stats` + `:8090/health` + `:8090/metrics`). |
| `--coordinator <url>` | `http://127.0.0.1:8090` | Coordinator base URL; `:8091` auto-derives API/metrics on `:8090`. |
| `--coordinator-stats <url>` | *(derived)* | Explicit coordinator `/afd_stats` URL. |
| `--coordinator-api <url>` | *(derived)* | Explicit coordinator `/health` URL. |
| `--coordinator-metrics <url>` | *(derived)* | Explicit coordinator Prometheus `/metrics` URL (1 Hz live `tok/s` + slot counts). |
| `--worker-health [id=]host:port` | *(none)* | Repeatable Metal worker `AFD_OP_HEALTH` TCP target (authenticated via `AFD_OP_HELLO` + `HYBRIDAFD_TOKEN`). |
| `--host <addr>` | `127.0.0.1` | Bind address for HybridAFD Dashboard (loopback-only unless `--allow-lan` is explicitly set; IPv6 `::1` supported). |
| `--port <port>` | `8088` | TCP listen port for the web UI and JSON API. |
| `--allow-lan` | `false` | Permits non-loopback binds on a trusted private LAN (**requires** `HYBRIDAFD_API_KEY`). |
| `--dry-run` | `false` | Prints the resolved URL, coordinator endpoints, and command without starting the server (`./hybridafd dashboard`). |

### HTTP Endpoints

| Route | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the HybridAFD Dashboard web UI (`dashboard/ui/index.html` + ES modules). |
| `/api/telemetry` | `GET` | JSON polling endpoint (`?limit=240&static=1` on initial load, then `?since=<seq>&limit=240&topo_ver=<v>` every `500 ms`) returning incremental samples and auto-refreshing topology whenever `topo_ver` changes. |
| `/api/snapshot` & `/api/live` | `GET` | Returns the latest coordinator `/afd_stats`, `/health`, connection status, and rolling telemetry ring buffer. |
| `/api/benchmarks` | `GET` | Returns compact JSON of all validated Gate 5 benchmark receipts loaded from `benchmarks/receipts/`. |
| `/api/card/<id>.svg` | `GET` | Renders the pure-SVG summary card for any loaded receipt on demand (`dashboard/card_svg.py`); fetched via `Authorization: Bearer` in the browser so cards render under `--allow-lan`. |
| `/api/health` | `GET` | Lightweight liveness probe (`{"ok": true, "dashboard": "live"}`). |

---

## 4. Security Defaults & Private LAN Access

HybridAFD Dashboard enforces the same fail-closed defaults as `./hybridafd serve` (see [`SECURITY.md`](../SECURITY.md)):

- **Loopback by default:** Binds `127.0.0.1:8088` and rejects non-loopback `--host` values unless `--allow-lan` is passed.
- **Mandatory Bearer auth on LAN:** Both `./hybridafd dashboard` and `dashboard/server.py` refuse `--allow-lan` unless a non-empty `HYBRIDAFD_API_KEY` is set; the key is forwarded strictly via environment variable (never `ps`-visible argv) and validated in constant time on all `/api/*` endpoints (except `/api/health`). On `401`, the top-bar button highlights as **API Key!** — click it to store your key in `sessionStorage` so all API and summary-card requests send `Authorization: Bearer <key>`.
- **Separate outbound coordinator key:** Set `HYBRIDAFD_COORDINATOR_API_KEY` to authenticate outbound polls to an authenticated coordinator (`:8090` / `:8091`) without sharing the inference API key with Dashboard LAN viewers (falls back to `HYBRIDAFD_API_KEY` when unset; cross-host redirects strip `Authorization`).
- **Host & Origin validation:** Rejects mismatched `Host` and cross-origin `Origin` headers (`403`) to prevent DNS-rebinding or cross-site local telemetry reads, and emits `X-Content-Type-Options: nosniff` + strict `Content-Security-Policy`.

To view HybridAFD Dashboard from another machine on a private LAN (SSH local port-forward is recommended over exposing LAN ports directly, or use explicit authenticated `--allow-lan`):

```bash
# Recommended: SSH local port-forward (keeps HybridAFD Dashboard strictly on 127.0.0.1)
ssh -L 8088:127.0.0.1:8088 <gpu-host>

# Or explicit authenticated LAN bind:
HYBRIDAFD_API_KEY="<your-secret-key>" ./hybridafd dashboard \
  --model deepseek-v41-flash --host 0.0.0.0 --port 8088 --allow-lan
```
