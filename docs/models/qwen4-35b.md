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

1. **CUDA Graphs, 188-SM Split-K Decode & Batched Tensor-Core Prefill (`coordinators/qwen4/qwen4_afd.cu`):** Phase-keyed kernel dispatch runs CUDA Graph-captured decode + 188-SM Split-K FP8/BF16 GEMV + fused HC RMSNorm (`180.5 tok/s` undrafted on `1× RTX PRO 6000`, `C=1 == C=4 == C=8` bit-exact) and batched cuBLASLt/Tensor-Core prefill (`18,506 tok/s` at `32K`, `43 ms` warm TTFT).
2. **Official Bundled `MTP-1` Default + Opt-In `Adaptive DFlash2` Speculative Drafter (`cuda_mtp.zig`, `cuda_dflash2.zig`, `metal_dflash2.zig`, `coordinators/common/adaptive_draft.zig`):**
   - **Default (`MTP-1`):** Runs the checkpoint's bundled `mtp.layers.0` with **`+25%` to `+68%`** `C=1` decode speedup and **`100%` SHA-256 bit-exact** `MTP-1 ON == OFF` parity across every verified profile.
   - **Opt-In (`Adaptive DFlash2`):** Pass `--drafter <path>` pointing to pinned third-party [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`5`-layer block-8 drafter, adaptive per-slot depth up to `7`, `~0.9 GiB` VRAM, SHA-256 verified by `./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter dflash2`). Fails closed (`Qwen4DrafterAdmissionFailed`) if VRAM/Metal capacity cannot admit the requested drafter. Reaches **`350.11 tok/s`** pooled (**`390.5 tok/s` `C=4`** / `375.0 tok/s` `C=8`) standalone on `1× RTX PRO 6000`, **`158.82 tok/s`** (`25G+ TB5 NIC`: ConnectX-5 via TB5 PCIe, `MTU 2034`) / **`156.44 tok/s`** (`10GbE`) on `1× RTX PRO 6000 + M5 Ultra` BF16, and **`143.83–146.98 tok/s`** on `128 GB M5 Max` FP8 hybrids — all **`100%` SHA-256 bit-exact** vs undrafted decode.
3. **Zero-VRAM Host-RAM Prompt Cache:** Stores GDN+QSA+MTP prefix snapshots in pinned Host RAM (`6 GiB` default, `0 GiB` GPU VRAM) via async D2H/H2D DMA, cutting `32K` warm TTFT to **`0.04–0.20 s`** (`46×–119×` speedup, bit-exact `cold == warm`).
4. **Async-NVMe `L2` PLE Offload (`--ple-offload auto|nvme|rtx_ram`):** Streams `19.1 GiB` (FP8) or `38.1 GiB` (BF16) `L2` Per-Layer Embedding shards directly from NVMe with verified SHA-256 bit-exact parity against `rtx_ram`.
5. **Autotuned Metal 4 NAX Prefill & `FP8-B128` / `BF16` Decode:** Metal 4 NAX prefill (`10,243 tok/s` BF16 / `9,242 tok/s` FP8 on `512 GB M5 Ultra`) + swizzled bank-alias-free `0-ULP` decode kernels + live-tuned per-chip tables (`apple_m4_pro`, `apple_m5_max`, `apple_m5_ultra`).

---

## Verified `v0.2.2` Blackwell Split Profiles

Primary metrics reflect out-of-the-box official **MTP-1**; opt-in third-party **Adaptive DFlash2** (`--drafter`) is listed alongside it where measured. For `25GbE` / `100GbE` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [High-Speed Fabric Guide](../HIGH_SPEED_FABRIC.md).

| Card | Hardware & Link | Quant & Split | Context | C=1 (`MTP-1` / OFF) | Opt-In `DFlash2` C=1 | Peak Batch | 32K Cold → Warm TTFT | Peak GPU / Mac | Receipt |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| <a href="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="150" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra 25G+ TB5 NIC"></a> | **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`: ConnectX-5 via TB5 PCIe, `MTU 2034`) | **BF16** `K=20`, `rtx_ram` PLE | **`4× 480K`** | **112.35** / 73.10 tok/s | **158.82 tok/s** | **240.2** (`C=4` DF2) / 200.4 (`C=8` MTP) | 5.49s (`5,957` MTP) / 5.04s (**`6,486`** DF2) → **0.15s** / **0.07s** | `92.56 GiB` / `30.23 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) |
| <a href="../assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg"><img src="../assets/cards/qwen4-35b-a3b-rtx-6000-max-q-96g-ultra/card.svg" width="150" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra"></a> | **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `10GbE`) | **BF16** `K=20`, `rtx_ram` PLE | **`2× 1M`** | **118.52** / 77.23 tok/s | **156.44 tok/s** | **186.0** (`C=2` DF2) / 151.7 (`C=4` MTP) | 8.01s (`4,040 tok/s`) → **0.17s** (`46×`) | `93.65 GiB` / `30.23 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_1m.json) |
| <a href="../assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg"><img src="../assets/cards/qwen4-35b-a3b-sim-5090-96g-ultra-10g/card.svg" width="150" alt="Qwen4 BF16 SIM 1x RTX 5090 + sim-96G M5 Ultra"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `10GbE`) | **BF16** `K=10`, `nvme` PLE | `4× 36K` | **103.61** / 65.40 tok/s | **128.08 tok/s** | **165.8** (`C=4` MTP) / 157.3 (`C=8` DF2) | 11.14s (`2,906 tok/s`) → **0.17s** (`64×`) | `31.60 GiB` / `45.23 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_sim5090_m5ultra_10gbe.json) |
| <a href="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="150" alt="Qwen4 FP8 SIM 1x RTX 5090 + 48G M4 Pro"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **Real 48 GB M4 Pro** (`2.5GbE`, OOM+OOM unlock) | **FP8** `K=21`, `nvme` PLE | `4× 36K` | **97.11** / 76.07 tok/s | **114.33 tok/s** | **130.8** (`C=4` MTP) / 116.2 (`C=2` DF2) | 33.80s (`958` MTP) / 31.05s (`1,043` DF2) → **0.23s** / **0.22s** | `31.57 GiB` / `14.48 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |
| <a href="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg"><img src="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-128g-max/card.svg" width="150" alt="Qwen4 FP8 SIM 1x RTX 5090 + 128G M5 Max"></a> | **SIM 1× RTX 5090** (`31.8 GiB`) + **128 GB M5 Max** (`2.5GbE`) | **FP8** `K=21`, `nvme` PLE | `4× 36K` | **95.74** / 75.20 tok/s | **143.83 tok/s** | **177.0** (`C=8` DF2) / 168.4 (`C=8` MTP) | 22.43s (`1,452 tok/s`) → **0.19s** (`119×`) | `31.60 GiB` / `14.48 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_fp8_sim5090_m5max128.json) |
| <a href="../assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg"><img src="../assets/cards/qwen4-35b-a3b-fp8-1-6000-128g-max/card.svg" width="150" alt="Qwen4 FP8 1x RTX PRO 6000 + 128G M5 Max"></a> | **1× RTX PRO 6000** (`96 GiB`) + **128 GB M5 Max** (`2.5GbE`) | **FP8** `K=20`, `rtx_ram` PLE | **`4× 648K`** | **94.71** / 73.76 tok/s | **146.98 tok/s** | **188.3** (`C=8` DF2) / 167.8 (`C=8` MTP) | 23.14s (`1,407 tok/s`) → **0.20s** (`116×`) | `93.54 GiB` / `15.23 GiB` | [JSON](../../benchmarks/receipts/qwen4_35b_fp8_1x6000_m5max128.json) |

All split receipts pass `bench/validate_receipts.py` with `0.00 MB` Δswap, `100%` SHA-256 bit-exact `Undrafted == MTP-1 == Adaptive DFlash2` parity (`8/8`–`10/10` prompts), and `2/2` bit-exact `8K` + `32K` `cold == warm` prefix-cache verification. *Concurrency prompt-set note:* every row uses end-to-end wall throughput (`total_out_tokens / wall_s`), and `v0.2.1`+ profiles (`25G+ TB5 NIC`, `128 GB M5 Max` FP8, and `48 GB M4 Pro` FP8) use balanced `256`-token technical prompts (`agg_method: "wall"`), whereas the `v0.2.0` `10GbE` profiles and standalone baselines used the original `128`-token mixed concurrency prompts — concurrency figures are not directly cross-comparable across those two prompt sets.

---

## Single-Machine `--standalone` Baselines & Like-for-Like Comparison

| Single-Machine `--standalone` Host | Quant & PLE | Context | C=1 (`MTP-1` / OFF / DFlash2) | 8K / 32K Cold Prefill | 32K Warm TTFT | Footprint | Baseline JSON |
|---|---|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`, CUDA Graphs) | **FP8**, `rtx_ram` PLE | `4× 139K` | **252.42** / 180.54 / **350.11 tok/s** | `16,230` / **18,506 tok/s** (`1.75s`) | **0.04s** | `63.07 GiB` VRAM | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX) | **FP8**, `rtx_ram` PLE | `4× 139K` | **140.74** / 109.94 / **174.44 tok/s** | `8,487` / **9,242 tok/s** (`3.53s`) | **0.10s** | `83.07 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX) | **BF16**, `rtx_ram` PLE | `4× 139K` | **118.84** / 86.46 / **142.42 tok/s** | `8,827` / **10,243 tok/s** (`3.16s`) | **0.10s** | `115.15 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| **128 GB M5 Max** (Metal 4 NAX) | **FP8**, `nvme` PLE | `4× 36K` | **99.05** / 74.08 / **123.55 tok/s** | **4,613** / `4,340 tok/s` (`7.50s`) | **0.11s** | `44.70 GiB` unified | [JSON](../../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |

- Pairing a real **48 GB M4 Pro** (`14.48 GiB` wired, `0.00 MB` Δswap) with **SIM 1× RTX 5090** (`31.8 GiB`, `K=21`, `2.5GbE`) unlocks `Qwen4-35B-A3B-FP8` on two machines that **both OOM standalone** (`32 GiB` GPU and `48 GB` Mac rejected by `./hybridafd plan --standalone`), delivering **`97.11 tok/s`** bundled `MTP-1` (`114.33 tok/s` opt-in Adaptive DFlash2, `130.8 tok/s` `C=4` MTP-1 wall).
- Pairing a **128 GB M5 Max** with **SIM 1× RTX 5090** (`31.8 GiB`, `K=21`, `2.5GbE`) boosts opt-in **Adaptive DFlash2** `C=1` decode by **`1.16×`** (`123.55 → 143.83 tok/s`), reaches **`177.0 tok/s`** `C=8` DFlash2 wall (`168.4 tok/s` `C=8` MTP-1), and cuts Mac memory residency **`3.1×`** (`44.70 → 14.48 GiB`, fitting `24 GB+` Macs).
- Pairing a **`96 GB+` M5 Ultra** with **1× RTX PRO 6000** (`96 GiB`, `K=20`, `25G+ TB5 NIC`: ConnectX-5 over TB5 PCIe, **`4× 480K`**) boosts **Adaptive DFlash2** `C=1` decode to **`158.82 tok/s`** (`1.12×` vs 512 GB M5 Ultra standalone BF16; `156.44 tok/s` / `1.10×` at `10GbE 2× 1M`) and reaches **`240.2 tok/s`** `C=4` DFlash2 wall (`200.4` `C=8` MTP-1) while cutting Mac memory residency **`3.8×`** (`115.15 → 30.23 GiB`).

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
./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter dflash2 --dir ./Qwen4-35B-A3B-Dflash2
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --worker <mac-ip>:29950 --local-layers 21 --drafter ./Qwen4-35B-A3B-Dflash2 --skip-worker-probe --dry-run
```
