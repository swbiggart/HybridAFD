# HybridAFD Architecture (`v0.1.0`)

## 1. Attention-FFN Disaggregation (AFD)

Frontier Mixture-of-Experts models like **[DeepSeek-V4.1-Flash](models/deepseek-v41-flash.md) (`685B` total / `37B` active, MXFP4)** are bottlenecked by two opposite hardware traits:

- **Attention, KV cache, shared experts, embeddings, and prefix layers (`L0..K-1`)** need high compute density and fast KV bandwidth — ideal for NVIDIA Blackwell GPUs (`RTX 5090`, `RTX PRO 6000`, or `DGX Spark GB10`).
- **Sparse routed MoE weights (`L_K..L39`, `384` experts × top-6)** need hundreds of gigabytes of memory capacity with high memory bandwidth per active token — ideal for Apple Silicon unified memory (`96 GB`–`512 GB Mac Studio` / `128 GB M5 Max`) running Metal 4 / NAX kernels.

On each remote MoE layer `l >= K`:
1. The CUDA coordinator computes attention, RMSNorm, routing (`top-6` expert IDs & weights), and launches the local shared expert asynchronously.
2. Over a persistent dual-socket TCP (`TCP_NODELAY`) link, the coordinator sends `[ids, wts, hidden_bf16]` to the Apple Silicon Metal 4 worker (overlapped with local shared-expert compute and 2-microbatch ping-pong during concurrency and prefill).
3. The Mac worker executes only the routed experts (`w1/w3/w2`) directly from zero-copy mmap'd Metal 4 residency buffers (never loading embeddings, attention, or `L0..K-1`), and returns `y_routed_bf16`.
4. The coordinator combines `y_routed + y_shared` and advances to layer `l + 1`.

### Multi-Mac Expert Parallelism (`EP=2`) & Async-NVMe Engram

- **2-Mac Expert Parallelism (`EP=2`):** Split the `384` routed experts evenly across two Apple Silicon Macs (`192` experts per Mac, halving per-Mac wired residency down to `67.9–108.2 GiB/Mac`) using:
  - **4× Thunderbolt 5 RDMA** (`metal/tb5_rdma.c` + `metal/ep_rdma.zig`, supporting both in-bridge and out-of-bridge RoCEv2 GID discovery, with a single 10GbE or 2.5GbE link to the GPU host),
  - **Plain TCP over Thunderbolt 5** (`--ep-transport tcp`, zero macOS Recovery mode required),
  - **Dual 10GbE Striped** (`--link-topology dual_10gbe_striped`, zero Thunderbolt cables required — the GPU coordinator stripes `EP=2` directly across two 10GbE NICs), or
  - **Dual 40 Gbps USB4** (peer-to-peer USB4 IPv4/TCP links for high-bandwidth Mac↔Mac or GPU↔Mac setups; see [`docs/HARDWARE_AND_NETWORKING.md`](HARDWARE_AND_NETWORKING.md)).
- **L1 + L14 Async-NVMe Engram (`--engram-offload auto|rtx_ram|nvme|l14_nvme`):** DeepSeek-V4.1-Flash includes `188.8 GiB` of Engram tables (`L1` + `L14`). With `--engram-offload auto`, GPU hosts with **`>= 220 GiB` host RAM** pin both tables in host RAM (`rtx_ram`); smaller GPU hosts automatically stream both tables via 24-thread asynchronous NVMe `pread` (`--engram-offload nvme`), using **`~0.9–1.8 GiB` host RSS at `C=1`** (`1.4–5.5 GiB` peak after `80K` prefill; `3.96–4.00 GiB` on DGX Spark) at **`0.4%–1.4%` `C=1` decode overhead** (`124.9` vs `126.0 tok/s`, `99.1%` on 1-Mac; `134.5` vs `135.0 tok/s`, `99.6%` on 2-Mac TB5 RDMA).
- **Adaptive DSpark-7 Speculative Decoding:** Uses DeepSeek-V4.1-Flash's bundled multi-token predictor with per-position EMA depth adaptation (`K = 1..7`, `AFD_DSPARK_POLICY=adaptive`) for **`2.1×–2.5×`** (`2.10×–2.53×` measured across all 13 receipts) lossless greedy decode speedup.

## 2. Single-Source-of-Truth Build Layout

HybridAFD `v0.1.0` pins upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) at commit `95ae40817` via `third_party/tensorfold` and keeps all HybridAFD code owned in-tree:

| Path | Ownership |
|---|---|
| `proto/afd_protocol.h` | Single source of truth for the TCP wire protocol (`AFD_OP_HELLO`, `AFD_OP_MODEL_INFO`, `AFD_OP_MOE_REQ/RESP`, `AFD_OP_PING`, `AFD_OP_HEALTH`) |
| `coordinators/deepseek_v41/` | DeepSeek-V4.1-Flash CUDA AFD coordinator & Adaptive DSpark-7 controller overlaid onto TensorFold at build time |
| `cuda/` | Blackwell `sm_120a` / `sm_121a` master engine (`hybrid_afd_engine.cu`, `kernels_sm120_common.cuh`, `kernels_sm120_v3.cuh`, `kernels_afd_dspark.cuh`, `engram_cpu.h`, `afd_client.h`; supports `TP=1` and `TP=2`, compiles cleanly with or without `libnccl-dev` via `-DHYBRIDAFD_NO_NCCL`) |
| `metal/` | Apple Silicon Metal 4 / NAX routed-MoE worker (`afd_moe_worker.zig`, `ep_rdma.zig`, `tb5_rdma.c`, `wire_safety.zig`) + MXFP4 kernels + Autotuning driver (`tune_metal.mm`) |
| `patches/0001-tensorfold-afd-hooks.patch` | Surgical hook patch wiring the coordinator, CLI flags, HTTP auth checks, and `/afd_stats` telemetry into TensorFold `95ae40817` |
| `scripts/bootstrap.sh`, `build_mac.sh`, `build_cuda.sh` | Reproducible staging and native builds for macOS `arm64`, Linux `x86_64` (`sm_120a`), and Linux `aarch64` (`sm_121a`) |

## 3. Wire Format & Precision Policy

- **Default ("Exact"):** Raw lossless **BF16** over TCP (`AFD_FLAG_NONE` for decode; lossless byte-shuffle zstd/zlib optional for prefill). Greedy drafted decode (`Adaptive DSpark-7`) is verified SHA-256 bit-for-bit identical to undrafted decode on the same HybridAFD engine and `K` split across all `13/13` receipts (`8/8` incl. `512`-token copy-rewrite on the `9` RTX profiles; `7/7` `C=1` prompts + `512`-token copy-rewrite on the `4` DGX Spark profiles), plus `cold == warm` prefix cache on `10/13` receipts (all `5` enforced-cap RTX Async-NVMe + `SIM 1× RTX 5090` + all `4` DGX Spark profiles) and `partial-LCP` prefix cache on the `2` TP=1 profiles (`2/13`).
- **Lossless BF16 wire:** All decode and prefill activations transfer in raw lossless BF16 over TCP (`proto/afd_protocol.h`).
- **TCP-only transport:** All GPU↔Mac AFD control and activation traffic runs strictly over authenticated TCP sockets.

*More model families and hardware profiles are planned for fast-follow `v0.1.x` releases.*
