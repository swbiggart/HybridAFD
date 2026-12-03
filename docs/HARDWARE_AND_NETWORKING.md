# Hardware & Networking Setup (`v0.1.0`)

## 1. Interconnect & Link Topologies

HybridAFD runs over standard TCP/IP. For full attention/MoE overlap with sub-millisecond RTT:

### 1.1 Single-Mac Link Requirements

- **Recommended:** Direct 10GbE Ethernet (Cat6a / SFP+ DAC) between the Apple Silicon Mac and the Linux GPU host, or a dedicated 10GbE LAN switch.
- **Explicit NIC binding (`--bind`):** By default, `./hybridafd worker` binds the IP of the Mac's default-route interface (often Wi-Fi or general LAN). If you use a dedicated point-to-point 10GbE, TB5, or USB4 subnet, pass `--bind <10gbe-ip>` to `./hybridafd worker` so traffic stays on the fast link and the printed `--worker` address matches.
- **Supported minimum:** 2.5GbE LAN (verified live on `2× DGX Spark` + `128 GB M5 Max` / `256+ GB` / `2× 96+ GB` / `2× 256+ GB`; emits a soft warning under `./hybridafd serve`, escalated under `--strict`).
- **MTU:** Standard 1500-byte MTU works cleanly; 9000-byte jumbo frames can further lower prefill TCP overhead on direct links.
- **Automatic RTT check:** `./hybridafd serve` probes `AFD_OP_PING` RTT before starting and warns if round-trip latency exceeds `1.0 ms`.

### 1.2 Multi-Mac `EP=2` Topologies (`DeepSeek-V4.1-Flash`)

| Topology | Interconnect & Flags | Notes |
|---|---|---|
| **10GbE / 2.5GbE + `4×` TB5 RDMA** | `--ep-world 2 --ep-rank 0/1 --rdma-peer <RANK1_IP>` | Supports both macOS `bridge0` in-bridge RDMA and **out-of-bridge RoCEv2 GID** discovery across unbridged `PORT_ACTIVE` TB5 ports (`MTU 4096`). |
| **Plain TCP over TB5** | `--ep-world 2 --ep-rank 0/1 --ep-transport tcp` | Runs `EP=2` over standard macOS Thunderbolt Bridge IPv4/TCP with **zero macOS Recovery mode** or `rdma_ctl` enablement required. |
| **Dual 10GbE Striped** | `--link-topology dual_10gbe_striped --worker-peer1 <RANK1_IP>:29950` | Connects two Linux 10GbE NICs directly to two Mac Studios (**zero TB5 cables**). |
| **Dual 40 Gbps USB4** | `--link-topology dual_40g_usb4 --worker <IP0>:29950 --worker-peer1 <IP1>:29950` | Direct peer-to-peer USB4 IPv4/TCP (`40 Gbps`/cable) with static `/30` subnets on each USB4 Ethernet interface. |

---

## 2. Apple Silicon Mac Setup

### 2.1 Prerequisites

- **Prebuilt binaries (recommended):** Apple Silicon Mac running **macOS `26.0+` (Metal 4)**, Python `3.9+`, and `hf` CLI (`pip install huggingface-hub`). No Xcode or Zig required when fetching release tarballs via `python3 scripts/fetch_binaries.py --version v0.1.0`.
- **Source builds (optional):** **Full Xcode + Metal Toolchain component** (`xcrun metal`, `xcrun metallib`, `clang++` — Command Line Tools alone do not include `xcrun metal`) and **Zig `0.17.0`**.

### 2.2 Install & One-Time Boot Configuration

1. **Unlock the Metal wired memory cap** (required once per reboot to maintain `0.00 MB` swap):

```bash
sudo sysctl iogpu.wired_limit_mb=0
```

2. **Install prebuilt binaries** (or build the native Metal 4 worker & autotuner from source):

```bash
# Prebuilt binaries:
python3 scripts/fetch_binaries.py --version v0.1.0

# Or build from source (requires git clone --recurse-submodules):
bash scripts/build_mac.sh
```

3. **Run per-chip Autotuning** *(optional; generates `tuning/<chip>_mxfp4.json` with `<= 512 MiB` synthetic GPU footprint)*:

```bash
./hybridafd tune --quant mxfp4
```

### 2.3 Apple Silicon Memory Tiers (`DeepSeek-V4.1-Flash`)

| Mac Tier (Wired Cap) | Verified Splits & Memory Residency (`0.00 MB` Swap) |
|---|---|
| **`512 GB Mac Studio`** (`440 GiB` cap) | Unlocks single-GPU `K=0` (`SIM 1× RTX 5090`, `276.2 GiB` wired) and ultra-long-context headroom (`262K`, `16` slots). |
| **`256 GB Mac Studio`** (`215 GiB` cap) | Runs `K=20` with `2× RTX PRO 6000` or `2× DGX Spark` (`138.2 GiB` wired), `K=10` with `1× RTX PRO 6000` (`207.2 GiB` measured wired, `L10..39` sliced), or `EP=2` with `2× 256 GB` at `K=8` (`108.2 GiB`/Mac). |
| **`128 GB M5 Max`** (`104 GiB` cap) | Runs `K=25` with `2× DGX Spark` (`101.4 GiB` wired, `0.00 MB` swap), or `EP=2` with `2× 96–128 GB` Macs (`67.9 GiB`/Mac inside the `78 GiB` cap on `96 GB` Macs). |

---

## 3. Linux GPU Coordinator Setup

### 3.1 Supported GPUs (`v0.1.0`)

- **`x86_64` NVIDIA Blackwell (`sm_120`):** `1×` or `2×` RTX PRO 6000 Blackwell (`96 GiB` each), `1×` RTX 5090 (`32 GiB`, verified via `31.8 GiB` SIM cap).
- **`aarch64` NVIDIA Blackwell (`sm_121`):** `2×` DGX Spark GB10 (`243.4 GiB` usable / `256 GB` nominal combined unified memory over 400G RoCEv2 TP=2).

### 3.2 Prebuilt Binaries vs. Source Toolchain

- **Prebuilt Linux release tarballs (`scripts/fetch_binaries.py`):** Require **Ubuntu `24.04+` (`glibc >= 2.38`)**, **NVIDIA Blackwell driver**, **CUDA `13.3` runtime**, and **`libnccl2`**, plus Python `3.9+` and `hf` CLI.
- **Native source build (`scripts/build_cuda.sh`):** Requires `git clone --recurse-submodules`, CUDA `13.3` (or CUDA `13.0+` on DGX Spark `aarch64`), Zig `0.17.0`, Python `3.9+`, and `hf` CLI. **`libnccl2` / `libnccl-dev` is optional for source builds** — `scripts/build_cuda.sh` auto-detects and compiles with `-DHYBRIDAFD_NO_NCCL` when absent.
- **Prebuilt multi-arch Docker image:** Pull `ghcr.io/swbiggart/hybridafd:0.1.0` (`linux/amd64` RTX `sm_120` + `linux/arm64` DGX Spark `sm_121`) via Docker + NVIDIA Container Toolkit, or build locally from `docker/Dockerfile` and `docker/docker-compose.yml` (`--recurse-submodules` checkout).

### 3.3 Host RAM & Engram Offload (`--engram-offload`)

| Mode | Behavior & Measured Host RSS |
|---|---|
| **`auto` *(default)*** | Pins both `L1 + L14` Engram tables (`188.8 GiB`) in host RAM when `>= 220 GiB` host RAM is available; automatically switches to 24-thread async-NVMe offload on smaller hosts (`~0.9–1.8 GiB` RTX host RSS at `C=1`, `1.4–5.5 GiB` peak after `80K` prefill; `3.96–4.00 GiB` on DGX Spark). |
| **`nvme`** | Forces `L1 + L14` async-NVMe offload (`~0.9–1.8 GiB` C=1 / `1.4–5.5 GiB` peak after `80K` prefill on RTX; `~4.0 GiB` DGX Spark; `0.4%–1.4%` `C=1` decode overhead on Gen4/Gen5 NVMe, `124.9` vs `126.0 tok/s` on 1-Mac and `134.5` vs `135.0 tok/s` on 2-Mac TB5 RDMA). |
| **`l14_nvme`** | Pins `L1` (`~94.4 GiB`) in host RAM and streams `L14` from NVMe (`>= 128 GB` host RAM). |
| **`rtx_ram`** | Maps both `L1 + L14` Engram tables (`188.8 GiB`) directly in host RAM (`>= 220 GiB` host RAM required). |

### 3.4 Zero-SSH Workflow (Optional Manual SSH Tip)

`./hybridafd` never invokes SSH or touches `~/.ssh/config`. Power users who prefer starting the Linux coordinator from their Mac terminal may wrap the printed command in their own SSH call:

```bash
ssh <gpu-host> 'HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve ...'
```

---

## 4. Windows 11 via WSL2 (Experimental / Untested)

Native Win32 is **not** supported. Windows 11 users with an NVIDIA Blackwell GPU can run the standard Linux `x86_64` coordinator path inside **Ubuntu WSL2** using Windows NVIDIA drivers + Docker Desktop (WSL2 backend) or a native WSL2 CUDA build.

> **Status:** WSL2 has **not yet been hardware-benchmarked in our lab** and is **experimental / untested**.

### 4.1 Recommended `%USERPROFILE%\.wslconfig`

```ini
[wsl2]
networkingMode=mirrored
memory=48GB
```

### 4.2 Key WSL2 Caveats

- **Networking:** Set `networkingMode=mirrored` so WSL2 shares the Windows host's 10GbE LAN interface directly (default NAT mode adds latency and breaks direct peer visibility).
- **Storage:** Keep model checkpoints strictly inside the WSL2 Linux ext4 filesystem (e.g., `~/models/...`) — **never** under `/mnt/c` (9P filesystem overhead severely degrades checkpoint load times). `./hybridafd serve` emits a soft warning when running under WSL2 (especially for `/mnt/` checkpoint paths).
- **Multi-GPU limit:** Expect **single-GPU RTX** operation under WSL2 (`--gpus 1` with a `256+ GB` / `512 GB Mac Studio`); `2×` GPU PCIe P2P / NCCL TP=2 support is limited in WSL2 compared to bare-metal Linux.
