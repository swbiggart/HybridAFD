# Qwen4-35B-A3B (`FP8-B128` & Lossless `BF16` + Official `MTP-1` + Opt-In `DFlash2`)

HybridAFD provides full Attention-FFN Disaggregation **and first-class single-machine `--standalone` serving** for Alibaba's **Qwen4-35B-A3B** hybrid `GDN + QSA` Mixture-of-Experts architecture (`40` backbone layers: `30` Gated DeltaNet + `10` Quadratic Softmax Attention, `256` routed experts, top-8, `4`-stream hyper-connections, `1M` native context, bundled `MTP-1` speculative drafter, and `L2` Per-Layer Embeddings) across **NVIDIA Blackwell GPUs (`sm_120` RTX + `sm_121` DGX Spark)** and **Apple Silicon Macs (`48 GB`–`512 GB`, Metal 4)**.

- **Direct Unmodified Official Checkpoints (Zero Conversion on Both Mac & Linux):**
  - `qwen4-35b-fp8` — [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`FP8-B128`, `56.0 GiB` total, `19.1 GiB` L2 PLE, `0.75 GiB`/MoE layer)
  - `qwen4-35b-bf16` — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Lossless `BF16`, `105.0 GiB` total, `38.1 GiB` L2 PLE, `1.50 GiB`/MoE layer)
  - Both the Linux CUDA coordinator and Apple Silicon Metal 4 worker/server (`metal/qwen4_hf_loader.zig`, `coordinators/qwen4/metal_moe.zig`) load unmodified official Hugging Face checkpoints directly (`F_NOCACHE` positional `pread`, zero `mmap` over-wiring, 0 MB macOS swap growth / `0.00 MB` Δswap). Optional `slicer/prepare_qwen4.py` remains available for minimal per-machine disk footprints.
- **Supported CUDA Targets:** Blackwell `sm_120` (`RTX PRO 6000`, `RTX 5090`) and `sm_121` (`DGX Spark GB10`).
- **Standalone Hardware Floors (Empirically Verified):**
  - `qwen4-35b-fp8`: `1× CUDA GPU >= 48 GiB` (`43.9 GiB` peak VRAM) or `1× Apple Silicon Mac >= 64 GB` (`48 GiB` wired cap with `nvme` PLE; `78 GiB` cap / `96 GB+` Mac with `rtx_ram` PLE).
  - `qwen4-35b-bf16`: `1× CUDA GPU >= 80 GiB` (`74.7 GiB` peak VRAM) or `1× Apple Silicon Mac >= 128 GB` (`104 GiB` wired cap with `nvme` PLE; `120 GiB` total with `rtx_ram` PLE).

---

## Key Engine Capabilities

1. **CUDA Graphs, 188-SM Split-K Decode & Batched Tensor-Core Prefill (`coordinators/qwen4/qwen4_afd.cu`):** Phase-keyed kernel dispatch runs CUDA Graph-captured decode + 188-SM Split-K FP8/BF16 GEMV + fused HC RMSNorm (`179.1 tok/s` undrafted / `251.9 tok/s` MTP-1 / `334.1 tok/s` opt-in DFlash2 / `439.3 tok/s` `C=8` MTP-1 standalone on `1× RTX PRO 6000`, `C=1 == C=4 == C=8` bit-exact) and batched cuBLASLt/Tensor-Core prefill (`15,059 tok/s` MTP-1 / `15,639 tok/s` DFlash2 at `32K`).
2. **Official Bundled `MTP-1` Default + Opt-In `Adaptive DFlash2` Speculative Drafter (`cuda_mtp.zig`, `cuda_dflash2.zig`, `metal_dflash2.zig`, `coordinators/common/adaptive_draft.zig`):**
   - **Default (`MTP-1`):** Runs the checkpoint's bundled `mtp.layers.0` with **`+25%` to `+58%`** `C=1` decode speedup and **`100%` SHA-256 bit-exact** `MTP-1 ON == OFF` parity across every verified profile.
   - **Opt-In (`Adaptive DFlash2`):** Pass `--drafter <path>` pointing to pinned third-party [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`5`-layer block-8 drafter, adaptive per-slot depth up to `7`, fixed `10 MiB`/stream sliding-window ring buffer instead of MTP-1's full-context KV allocation, SHA-256 verified by `./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter-id dflash2`). Fails closed (`Qwen4DrafterAdmissionFailed`) if VRAM/Metal capacity cannot admit the requested drafter.
3. **Zero-VRAM Host-RAM Prompt Cache:** Stores GDN+QSA+drafter prefix snapshots in pinned Host RAM (`2–8 GiB`, `0 GiB` GPU VRAM) via async D2H/H2D DMA, cutting `32K` warm TTFT to **`0.11–0.26 s`** on `MTP-1` (`0.85 s` on M5 Max NVMe PLE) and **`0.04–0.15 s`** in CUDA `DFlash2` runs (`cuda_dflash2.zig` restores a fixed `10 MiB`/stream ring rather than `cuda_mtp.zig`'s prefix-sized KV snapshot, contributing alongside a largely context-independent warm-path difference; `cold == warm` bit-exact).
4. **Async-NVMe `L2` PLE Offload (`--ple-offload auto|nvme|rtx_ram`):** Streams `19.1 GiB` (FP8) or `38.1 GiB` (BF16) `L2` Per-Layer Embedding shards directly from NVMe with verified SHA-256 bit-exact parity against `rtx_ram`.
5. **Autotuned Metal 4 NAX & `FP8-B128` / `BF16` Decode:** Swizzled bank-alias-free `0-ULP` Metal 4 decode kernels + live-tuned per-chip tables (`apple_m4_pro`, `apple_m5_max`, `apple_m5_ultra`), with shared growing paged KV across both hybrid and standalone modes.

---

## Verified `v0.3.0` Blackwell Split Profiles

Primary metrics reflect out-of-the-box official **MTP-1**; opt-in third-party **Adaptive DFlash2** (`--drafter`) is listed alongside it where measured. For `25GbE` / `100GbE` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [High-Speed Fabric Guide](../HIGH_SPEED_FABRIC.md).

| Card | Hardware & Link | Quant & Split | Context | C=1 (`MTP-1` / OFF) | Opt-In `DFlash2` C=1 | Peak Batch | 32K Cold → Warm TTFT (`MTP-1`) | Peak GPU / Mac (`MTP-1`) | Receipt |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| <a href="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="150" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra 25G+ TB5 NIC"></a> | **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`: ConnectX-5 via TB5 PCIe, `MTU 2034`) | **BF16** `K=32`, Paged KV, `rtx_ram` PLE | **`4× 491K`** | **150.20** / 94.94 tok/s (`1.58×`) | **202.41 tok/s** (`2.13×`) | **291.9** (`C=8` DF2) / 256.0 (`C=8` MTP) | 3.79s (`9,757 tok/s`) → **0.17s** (`23×`; DF2 `0.06s`) | `92.15 GiB` / `12.22 GiB` *(DF2 `92.17`)* | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg" width="150" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra"></a> | **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `10GbE`, archived `v0.2.2`) | **BF16** `K=20`, `rtx_ram` PLE | **`2× 1M`** | **118.52** / 77.23 tok/s | **156.44 tok/s** | **186.0** (`C=2` DF2) / 151.7 (`C=4` MTP) | 8.01s (`4,040 tok/s`) → **0.17s** (`46×`) | `93.65 GiB` / `30.23 GiB` | [JSON](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg" width="150" alt="Qwen4 BF16 SIM 1x RTX 5090 + sim-96G M5 Ultra"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `10GbE`, archived `v0.2.2`) | **BF16** `K=10`, `nvme` PLE | `4× 36K` | **103.61** / 65.40 tok/s | **128.08 tok/s** | **165.8** (`C=4` MTP) / 157.3 (`C=8` DF2) | 11.14s (`2,906 tok/s`) → **0.17s** (`64×`) | `31.60 GiB` / `45.23 GiB` | [JSON](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/qwen4_35b_bf16_sim5090_m5ultra_10gbe.json) |
| <a href="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="150" alt="Qwen4 FP8 SIM 1x RTX 5090 + 48G M4 Pro"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **Real 48 GB M4 Pro** (`2.5GbE`, OOM+OOM unlock) | **FP8** `K=21`, Paged KV, `rtx_ram` PLE | `4× 40K` | **98.08** / 75.01 tok/s (`1.31×`) | **118.63 tok/s** (`1.58×`) | **131.5** (`C=8` MTP) / 127.5 (`C=8` DF2) | 29.73s (`1,244 tok/s`) → **0.26s** (`113×`; DF2 `0.15s`) | `31.19 GiB` / `14.48 GiB` *(DF2 `30.77`)* | [JSON](../../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="150" alt="Qwen4 FP8 SIM 1x RTX 5090 + 128G M5 Max"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **128 GB M5 Max** (`2.5GbE`, archived `v0.2.2`) | **FP8** `K=21`, `nvme` PLE | `4× 36K` | **95.71** / 73.12 tok/s | **143.80 tok/s** | **177.0** (`C=8` DF2) | 25.47s (`1,452 tok/s`) → **0.11s** (`230×`) | `31.60 GiB` / `14.48 GiB` | [JSON](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg" width="150" alt="Qwen4 FP8 1x RTX PRO 6000 + 128G M5 Max"></a> | **1× RTX PRO 6000** (`96 GiB`) + **128 GB M5 Max** (`2.5GbE`, archived `v0.2.2`) | **FP8** `K=20`, `rtx_ram` PLE | **`4× 648K`** | **94.71** / 73.76 tok/s | **146.98 tok/s** | **188.3** (`C=8` DF2) / 167.8 (`C=8` MTP) | 23.14s (`1,407 tok/s`) → **0.20s** (`116×`) | `93.54 GiB` / `15.23 GiB` | [JSON](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/qwen4_35b_fp8_1x6000_m5max128.json) |

All split receipts pass `bench/validate_receipts.py` on their primary `MTP-1` blocks (`0.00 MB` Δswap, `7/7` SHA-256 bit-exact `MTP-1 == Undrafted`, and `2/2` `8K` + `32K` cold/warm prefix-cache verification), and additionally record full `7/7` per-prompt `opt_in_drafter` SHA-256 digests (`opt_in_drafter.c1.prompts`) matching primary `MTP-1` and `Undrafted` under the canonical `bench/run_bench.py` (`bench/prompts.json`) harness.

---

## Single-Machine `--standalone` Baselines & Like-for-Like Comparison

| Single-Machine `--standalone` Host | Quant & PLE | Context | C=1 (`DFlash2` / `MTP-1` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill (`MTP-1`) | 32K Warm TTFT (`MTP-1`) | Footprint (`MTP-1`) | Baseline JSON |
|---|---|---:|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`, CUDA Graphs) | **FP8**, `rtx_ram` PLE | `4× 160K` | **334.09** / `251.87` / 179.11 tok/s | `324.8 / 376.3 /` **439.3** *(MTP; DF2 420.9)* | `13,028` / **15,059 tok/s** | `0.114s` *(DF2 `0.042s`)* | `63.47 GiB` VRAM *(DF2 `58.01`)* | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX, Paged KV) | **FP8**, `rtx_ram` PLE | `4× 160K` | **179.21** / `140.02` / 108.96 tok/s | `168.3 /` **218.6** `/ 211.3` *(DF2; MTP 206.5)* | `2,256` / **2,184 tok/s** | `0.107s` | `85.07 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX, Paged KV) | **BF16**, `rtx_ram` PLE | `4× 160K` | **134.39** / `119.50` / 90.01 tok/s | `129.6 / 156.8 /` **179.6** *(MTP; DF2 174.9)* | `2,266` / **2,224 tok/s** | `0.107s` | `135.15 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| **128 GB M5 Max** (Metal 4 NAX, Paged KV) | **FP8**, `nvme` PLE | `4× 36K` *(DF2 `40K`)* | **133.65** / `100.55` / 73.15 tok/s | `124.1 /` **162.2** `/ 152.4` *(DF2; MTP 150.9)* | `997` / `932 tok/s` | `0.847s` | `44.70 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |

- Pairing a real **48 GB M4 Pro** (`14.48 GiB` wired, `0.00 MB` Δswap) with **SIM 1× RTX 5090** (`31.19 GiB` MTP-1 / `30.77 GiB` DFlash2 `<= 31.8 GiB`, `K=21`, `2.5GbE`) unlocks `Qwen4-35B-A3B-FP8` on two machines that **both OOM standalone** (`32 GiB` GPU and `48 GB` Mac rejected by `./hybridafd plan --standalone`), delivering **`118.63 tok/s`** opt-in `DFlash2` / **`98.08 tok/s`** bundled `MTP-1`, **`131.5 tok/s`** `C=8` `MTP-1` (`127.5` `C=8` `DFlash2`), and **`1,244 tok/s`** `32K` cold prefill (`0.263s` `MTP-1` / `0.149s` `DFlash2` warm). Note that at `32K` long context, `DFlash2` decode is slower than `MTP-1` on `sim-5090 + 48 GB M4 Pro` (`67.1–70.0` vs `91.6–91.7 tok/s`) and slightly slower on `128 GB M5 Max` warm (`76.7` vs `79.2 tok/s`), whereas `1× RTX PRO 6000` (`316.9` vs `252.4`) and `BF16` hybrid (`205.7` vs `156.4`) remain faster with `DFlash2`.
- Pairing a **`96 GB+` M5 Ultra** with **1× RTX PRO 6000** (`96 GiB`, `K=32` unlocked by **shared growing paged KV**, `25G+ TB5 NIC`: ConnectX-5 over TB5 PCIe, **`4× 491K`**) boosts `C=1` decode to **`202.41 tok/s`** with opt-in `Adaptive DFlash2` (**`1.51×`** vs `512 GB M5 Ultra` standalone BF16 `DFlash2` `134.39 tok/s`) and **`150.20 tok/s`** on bundled `MTP-1` (**`1.26×`** vs standalone BF16 `MTP-1`), **`291.9 tok/s`** `C=8` `DFlash2` wall (**`1.63×`** vs standalone M5 Ultra BF16 `179.6 tok/s` `MTP-1`), and **`9,757 tok/s`** `32K` cold prefill (`MTP-1`, `0.168s` warm; `10,224 tok/s` / `0.061s` warm on `DFlash2`) while cutting Mac memory residency **`11.1×`** (`135.15 → 12.22 GiB`, fitting `24 GB+` Macs).
- *Standalone Metal paged-KV prefill note:* In `v0.3.0`, standalone Metal Qwen4 uses the shared growing paged-KV attention path (`coordinators/qwen4/metal_gpu.zig:indexedPaged`), which improves `C=8` batch throughput (`161.5 → 179.6 tok/s` BF16 on M5 Ultra; `138.2 → 150.9 tok/s` FP8 on M5 Max) and enables prefix page deduplication, while cold long-context prefill runs through a 128-row-chunked Metal paged attention kernel (`~2,184–2,224 tok/s` on M5 Ultra, `~932 tok/s` on M5 Max vs `~9,000` / `~3,845 tok/s` on contiguous `v0.2.2`). Tiled Metal paged-KV prefill is planned for a follow-up release.

---

## Quick Start (Split AFD, Single-Machine `--standalone`, and Opt-In `DFlash2`)

```bash
# 1. Inspect a certified split or standalone plan offline (zero SSH, read-only)
./hybridafd plan --preset 1x-rtx5090-48g-qwen4-fp8
./hybridafd plan --preset 1x-rtx5090-128g-qwen4-fp8
./hybridafd plan --preset 1x-rtx5090-512g-qwen4-bf16
./hybridafd plan --preset 1x-rtx6000-512g-qwen4-bf16-2x1m
./hybridafd plan --standalone mac --mac-ram 128 --model qwen4-35b-fp8 --json

# 2a. Split AFD (Mac Worker + Linux Blackwell GPU Coordinator — unmodified HF weights)
./hybridafd worker --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --local-layers 21 --dry-run
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --worker <mac-ip>:29950 --local-layers 21 --ple-offload nvme --skip-worker-probe --dry-run

# 2b. Single-Machine --standalone (1x Mac 64 GB+ OR 1x Blackwell GPU 48 GiB+)
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --standalone --dry-run

# 3. Optional: Download & enable third-party RadixArk DFlash2 drafter (pinned SHA-256 verified)
./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter-id dflash2 --dir ./Qwen4-35B-A3B-Dflash2
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --worker <mac-ip>:29950 --local-layers 21 --drafter ./Qwen4-35B-A3B-Dflash2 --skip-worker-probe --dry-run
```
