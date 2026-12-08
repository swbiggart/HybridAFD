# HybridAFD Architecture (`v0.2.0`)

## 1. Attention-FFN Disaggregation (AFD)

Frontier Mixture-of-Experts models like **[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md) (`685B` total / `37B` active, MXFP4)** and **[Qwen4-35B-A3B](models/qwen4-35b.md) (`35B` / `3B` active, FP8-B128 & lossless BF16)** are bottlenecked by two opposite hardware traits:

- **Attention, KV cache, shared experts, embeddings, and prefix layers (`L0..K-1`)** need high compute density and fast KV bandwidth — ideal for NVIDIA Blackwell GPUs (`RTX PRO 6000`, `RTX 5090`, or `DGX Spark GB10`).
- **Sparse routed MoE weights (`L_K..L_N`)** need large unified memory capacity with high memory bandwidth per active token — ideal for Apple Silicon unified memory (`64 GB`–`512 GB`) running custom Metal 4 / NAX kernels.

HybridAFD also supports **first-class single-machine `--standalone` serving** (`1× Mac` via `hybridafd-mac-server` or `1× Blackwell GPU` via `hybridafd-server`) on `Qwen4-35B-A3B`, reusing the exact same kernels, zero-conversion HF loader, and `./hybridafd monitor` TUI.

On each remote MoE layer `l >= K`:
1. The CUDA coordinator computes attention, RMSNorm, routing (`top-6` expert IDs & weights), and launches the local shared expert asynchronously.
2. Over a persistent dual-socket TCP (`TCP_NODELAY`) link, the coordinator sends `[ids, wts, hidden_bf16]` to the Apple Silicon Metal 4 worker (overlapped with local shared-expert compute and 2-microbatch ping-pong during concurrency and prefill).
3. The Mac worker executes only the routed experts (`w1/w3/w2`) directly from zero-copy mmap'd Metal 4 residency buffers (never loading embeddings, attention, or `L0..K-1`), and returns `y_routed_bf16`.
4. The coordinator combines `y_routed + y_shared` and advances to layer `l + 1`.

### Multi-Mac Expert Parallelism (`EP=2`) & Async-NVMe Engram

#### 2-Mac Expert Parallelism (`EP=2`)

Split the `384` routed experts evenly across two Apple Silicon Macs (`192` experts per Mac, halving per-Mac wired residency down to `67.9–108.2 GiB/Mac`) using any of four supported fabrics:

- **4× Thunderbolt 5 RDMA** (`metal/tb5_rdma.c` + `metal/ep_rdma.zig`, supporting both in-bridge and out-of-bridge RoCEv2 GID discovery, with a single 10GbE or 2.5GbE link to the GPU host).
- **Plain TCP over Thunderbolt 5** (`--ep-transport tcp`, zero macOS Recovery mode required).
- **Dual 10GbE Striped** (`--link-topology dual_10gbe_striped`, zero Thunderbolt cables required — the GPU coordinator stripes `EP=2` directly across two 10GbE NICs).
- **Dual 40 Gbps USB4** (peer-to-peer USB4 IPv4/TCP links for high-bandwidth Mac↔Mac or GPU↔Mac setups; see [`docs/HARDWARE_AND_NETWORKING.md`](HARDWARE_AND_NETWORKING.md)).

#### Engram Offload & Adaptive DSpark-7

- **L1 + L14 Async-NVMe Engram (`--engram-offload auto|rtx_ram|nvme|l14_nvme`):** DeepSeek-V4.1-Flash includes `188.8 GiB` of Engram tables (`L1` + `L14`). With `--engram-offload auto`, GPU hosts with **`>= 220 GiB` host RAM** pin both tables in host RAM (`rtx_ram`); smaller GPU hosts automatically stream both tables via 24-thread asynchronous NVMe `pread` (`--engram-offload nvme`), using **`~1.0–1.7 GiB` host RSS at `C=1`** (`2.1–4.8 GiB` peak; `~6.8 GiB` on DGX Spark) at **`~0.6%–1.2%` `C=1` decode overhead** (`124.8` vs `126.3 tok/s`, `98.8%` on 1-Mac; `133.6` vs `134.4 tok/s`, `99.4%` on 2-Mac TB5 RDMA).
- **Adaptive DSpark-7 Speculative Decoding:** Uses DeepSeek-V4.1-Flash's bundled multi-token predictor with per-position EMA depth adaptation (`K = 1..7`, `AFD_DSPARK_POLICY=adaptive`) for **`>2×`** lossless greedy decode speedup with exact parity vs. undrafted decode.

## 2. Single-Source-of-Truth Build Layout

HybridAFD `v0.2.0` imports upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`v1.3.8`, commit `fb00ac31e`, verified via `third_party/TENSORFOLD_PIN`) as a thin Zig module (`build.zig` + single `270`-line module-export patch) and keeps all HybridAFD code owned in-tree:

| Path | Ownership |
|---|---|
| `proto/afd_protocol.h` | Single source of truth for the TCP wire protocol (`AFD_OP_HELLO`, `AFD_OP_MODEL_INFO`, `AFD_OP_MOE_REQ/RESP`, `AFD_OP_PING`, `AFD_OP_HEALTH`) |
| `coordinators/deepseek_v41/`, `coordinators/qwen4/`, `coordinators/common/` | DeepSeek-V4.1-Flash & Qwen4-35B-A3B CUDA/Metal AFD coordinators, `--standalone` engines, shared `adaptive_draft.zig` & `afd_client.zig` |
| `cuda/` | Blackwell `sm_120a` / `sm_121a` master engine (`hybrid_afd_engine.cu`, `kernels_sm120_common.cuh`, `kernels_sm120_tc.cuh`, `kernels_afd_dspark.cuh`, `engram_cpu.h`, `afd_client.h`; supports `TP=1` and `TP=2`, compiles cleanly with or without `libnccl-dev` via `-DHYBRIDAFD_NO_NCCL`) |
| `metal/` | Apple Silicon Metal 4 / NAX routed-MoE worker (`afd_moe_worker.zig`, `ep_rdma.zig`, `tb5_rdma.c`, `wire_safety.zig`, `qwen4_hf_loader.zig`) + MXFP4/FP8/BF16 kernels + Autotuning driver (`tune_metal.mm`) |
| `patches/0001-tensorfold-afd-core.patch` | Thin `270`-line module-export hook patch wiring the coordinators, CLI flags, HTTP auth checks, and `/afd_stats` telemetry into TensorFold `v1.3.8` (`fb00ac31e`) |
| `scripts/bootstrap.sh`, `build_mac.sh`, `build_cuda.sh` | Reproducible staging and native builds for macOS `arm64` (`hybridafd-mac-worker`, `hybridafd-mac-server`, `hybridafd-tune-metal`), Linux `x86_64` (`sm_120a`), and Linux `aarch64` (`sm_121a`) |

## 3. Wire Format & Precision Policy

- **Default ("Exact"):** Raw lossless **BF16** over TCP (`AFD_FLAG_NONE` for decode; lossless byte-shuffle zstd/zlib optional for prefill). Greedy drafted decode (`Adaptive DSpark-7`, bundled `MTP-1`, and opt-in `Adaptive DFlash2`) is verified SHA-256 bit-for-bit identical to undrafted decode on the same engine and `K` split across every verified `v0.2.0` receipt and standalone baseline, plus identical-prompt `cold == warm` prefix-cache exactness (`8K` and `32K`).
- **Lossless BF16 wire:** All decode and prefill activations transfer in raw lossless BF16 over TCP (`proto/afd_protocol.h`).
- **TCP-only transport:** All GPU↔Mac AFD control and activation traffic runs strictly over authenticated TCP sockets.

*More model families and hardware profiles are planned for later releases.*
