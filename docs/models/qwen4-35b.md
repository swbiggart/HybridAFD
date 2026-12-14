# Qwen4-35B-A3B (`FP8-B128`, Lossless `BF16`, & Official-Weights `BF16+FP8` Dual-Quant Sandwiches + Official `MTP-1` + Opt-In `DFlash2`)

HybridAFD provides full Attention-FFN Disaggregation, **official-weights dual-quant `BF16+FP8` sandwiches** (`--remote-quant fp8 --local-layer-mask ...`), and **first-class single-machine `--standalone` serving** for Alibaba's **Qwen4-35B-A3B** hybrid `GDN + QSA` Mixture-of-Experts architecture (`40` backbone layers: `30` Gated DeltaNet + `10` Quadratic Softmax Attention, `256` routed experts, top-8, `4`-stream hyper-connections, `1M` native context, bundled `MTP-1` speculative drafter, and `L2` Per-Layer Embeddings) across **NVIDIA Blackwell GPUs (`sm_120` RTX + `sm_121` DGX Spark)** and **Apple Silicon Macs (`48 GB`–`512 GB`, Metal 4)**.

- **Direct Unmodified Official Checkpoints (Zero Conversion on Both Mac & Linux):**
  - `qwen4-35b-fp8` — [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`FP8-B128`, `56.0 GiB` total, `19.1 GiB` L2 PLE, `0.75 GiB`/MoE layer)
  - `qwen4-35b-bf16` — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Lossless `BF16`, `105.0 GiB` total, `38.1 GiB` L2 PLE, `1.50 GiB`/MoE layer)
  - Both the Linux CUDA coordinator and Apple Silicon Metal 4 worker/server (`metal/qwen4_hf_loader.zig`, `coordinators/qwen4/metal_moe.zig`) load unmodified official Hugging Face checkpoints directly (`F_NOCACHE` positional `pread`, zero `mmap` over-wiring, `0.00 MB` macOS Δswap). Optional `slicer/prepare_qwen4.py` remains available for minimal per-machine disk footprints.
- **Supported CUDA Targets:** Blackwell `sm_120` (`RTX PRO 6000`, `RTX 5090`) and `sm_121` (`DGX Spark GB10`).
- **Standalone Hardware Floors (Empirically Verified):**
  - `qwen4-35b-fp8`: `1× CUDA GPU >= 48 GiB` (`54.99 GiB` peak VRAM at `8× 40K`) or `1× Apple Silicon Mac >= 64 GB` (`54.58 GiB` wired peak with `nvme` PLE; `78.55 GiB` wired peak with `rtx_ram` PLE at `8× 160K`).
  - `qwen4-35b-bf16` + `--fp8-weights` (`K=8` single-GPU local `BF16+FP8` sandwich): `1× CUDA GPU >= 80 GiB` (`61.58 GiB` peak VRAM MTP-1 / `59.98 GiB` DFlash2 at `8× 40K`, leaving `~35 GiB` headroom for exact BF16 paged KV).
  - `qwen4-35b-bf16`: `1× CUDA GPU >= 80 GiB` or `1× Apple Silicon Mac >= 128 GB` (`109.29 GiB` wired peak with `rtx_ram` PLE at `8× 160K`).

---

## Key Engine Capabilities

1. **CUDA Graphs, 188-SM Split-K Decode, Fused `FP8` SwiGLU & Batched Tensor-Core Prefill (`coordinators/qwen4/qwen4_afd.cu`, `qwen4_bf16_experts_swiglu.cu`):** Phase-keyed kernel dispatch runs CUDA Graph-captured decode + `0-ULP` fused `FP8` decode up/SwiGLU + batch-consensus multi-stream DFlash2 (`174.37 tok/s` undrafted / `253.34 tok/s` MTP-1 / `333.85 tok/s` opt-in DFlash2 / **`484.6 tok/s`** `C=4` wall / **`507.7 tok/s`** `C=8` wall DFlash2 standalone FP8 on `1× RTX PRO 6000`, `C=1 == C=4 == C=8` bit-exact) and batched cuBLASLt/Tensor-Core prefill (`15,136 tok/s` MTP-1 at `32K`).
2. **Official Bundled `MTP-1` Default + Opt-In `Adaptive DFlash2` Speculative Drafter (`cuda_mtp.zig`, `cuda_dflash2.zig`, `metal_dflash2.zig`, `coordinators/common/adaptive_draft.zig`):**
   - **Default (`MTP-1`):** Runs the checkpoint's bundled `mtp.layers.0` with **`+30%` to `+62%`** `C=1` decode speedup and **`100%` SHA-256 bit-exact** `MTP-1 ON == OFF` parity across every verified profile.
   - **Opt-In (`Adaptive DFlash2`):** Pass `--drafter <path>` pointing to pinned third-party [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`5`-layer block-8 drafter, adaptive per-slot depth up to `7`, fixed `10 MiB`/stream sliding-window ring buffer instead of MTP-1's full-context KV allocation, SHA-256 verified by `./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter-id dflash2`). Fails closed (`Qwen4DrafterAdmissionFailed`) if VRAM/Metal capacity cannot admit the requested drafter.
3. **Zero-VRAM Host-RAM Prompt Cache:** Stores GDN+QSA+drafter prefix snapshots in pinned Host RAM (`0.5–2 GiB`, `0 GiB` GPU VRAM) via async D2H/H2D DMA, cutting `32K` warm TTFT to **`0.047–0.154 s`** on `MTP-1` and **`0.039–0.139 s`** on `DFlash2` (`cold == warm` bit-exact).
4. **Official-Weights Dual-Quant `BF16+FP8` Sandwiches (Both Hybrid AFD & Single-GPU `--standalone --fp8-weights`):**
   - **Hybrid Split (`--remote-quant fp8 --local-layer-mask ...`):** Runs unmodified official `Qwen/Qwen4-35B-A3B` (`BF16`, `1.50 GiB`/layer) for selected layers on the Linux CUDA coordinator while serving unmodified official `Qwen/Qwen4-35B-A3B-FP8` (`FP8-B128`, `0.75 GiB`/layer) on Apple Silicon over a lossless `BF16` wire (`HYBRIDAFD_WIRE_FP8=0`).
   - **Single-GPU Local Sandwich (`--standalone --fp8-weights <fp8-dir> --local-layer-mask 0-7`):** Keeps the highest-sensitivity `K=8` layers (`0–7`) in lossless official `BF16` alongside `32` native official `FP8-B128` layers, `BF16` `lm_head`, and exact `BF16` paged KV all inside `1× RTX PRO 6000` (`59.98 GiB` DFlash2 / `61.58 GiB` MTP-1 peak VRAM), delivering **`317.45 tok/s`** `C=1`, **`484.3 tok/s`** `C=4` wall (`544.8` steady), and **`506.8 tok/s`** `C=8` wall (`558.0` steady) while cutting full-vocab 248K FP64 KL by **`-12.0%`** below pure official `FP8-B128` (`0.02061 → 0.01814`).
   - Fail-closed startup `expert_contract` hashing verifies `tokenizer.json` and all 40 physical BF16 routers across both checkpoints in both modes.
5. **Tiled Metal 4 NAX Paged-KV Prefill & Autotuned Decode:** `v0.4.0` adds tiled Metal 4 NAX paged-KV prefill (lifting standalone `512 GB M5 Ultra` `32K` cold prefill to **`9,830 tok/s`** BF16 and **`9,095 tok/s`** FP8, and `128 GB M5 Max` to **`3,397 tok/s`**) alongside `0-ULP` autotuned decode tables (`apple_m4_pro`, `apple_m5_max`, `apple_m5_ultra`).

---

## Verified `v0.4.0` Blackwell Split Profiles (Including Official-Weights `BF16+FP8` Sandwiches)

Primary metrics reflect out-of-the-box official **MTP-1**; opt-in third-party **Adaptive DFlash2** (`--drafter`) is listed alongside it where measured. For `25G+ TB5 NIC` Mac + Linux fabric tuning (`./hybridafd tune --check-fabric`), see [High-Speed Fabric Guide](../HIGH_SPEED_FABRIC.md).

| Card | Hardware & Link | Quant & Split | Context | C=1 (`MTP-1` / OFF) | Opt-In `DFlash2` C=1 | Peak Batch | 32K Cold → Warm TTFT (`MTP-1`) | Peak GPU / Mac (`MTP-1`) | Receipt |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| <a href="../assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/card.svg"><img src="../assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/card.svg" width="150" alt="Qwen4 BF16+FP8 K=8 Sandwich sim-1x RTX 5090 + sim-96G M5 Ultra"></a> | **SIM 1× RTX 5090** (`31.8 GiB` cap) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`, 5090 OOM unlock) | **BF16+FP8** `K=8` (`0-1,3-5,7,9-10`), Paged KV, `rtx_ram` PLE | **`4× 131K`** | **116.79** / 73.59 tok/s (`1.59×`) | **175.02 tok/s** (`2.38×`) | **283.2** (`C=8` DF2) / 243.2 (`C=4` MTP) | 5.78s (`6,392 tok/s`) → **0.093s** (`62×`; DF2 `0.083s`) | `30.94 GiB` / `24.23 GiB` *(DF2 `30.79`)* | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_fp8_knapsack_k8_sim5090_sim96g_m5ultra.json) · [Fidelity SVG](../assets/cards/qwen4-35b-a3b-sim-rtx-5090-96g-ultra-bf16-fp8-k-8-sandwich/fidelity.svg) |
| <a href="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg"><img src="../assets/cards/qwen4-35b-a3b-fp8-sim-5090-48g-m4-pro/card.svg" width="150" alt="Qwen4 FP8 SIM 1x RTX 5090 + 48G M4 Pro"></a> | **SIM 1× RTX 5090** (`31.8 GiB` cap) + **Real 48 GB M4 Pro** (`2.5GbE`, OOM+OOM unlock) | **FP8** `K=21`, Paged KV, `rtx_ram` PLE | `4× 40K` | **97.89** / 75.57 tok/s (`1.30×`) | **121.40 tok/s** (`1.61×`) | **163.1** (`C=8` MTP) / 161.5 (`C=8` DF2) | 29.75s (`1,243 tok/s`) → **0.154s** (`193×`; DF2 `0.139s`) | `31.20 GiB` / `14.48 GiB` *(DF2 `30.77`)* | [JSON](../../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json) |
| <a href="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg"><img src="../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/card.svg" width="150" alt="Qwen4 BF16 1x RTX PRO 6000 + sim-96G M5 Ultra 25G+ TB5 NIC"></a> | **1× RTX PRO 6000** (`96 GiB`) + **sim-96 GB M5 Ultra** (`78G` cap, `25G+ TB5 NIC`, lossless BF16 long-context) | **BF16** `K=32`, Paged KV, `rtx_ram` PLE | **`4× 491K`** | **154.91** / 95.81 tok/s (`1.62×`) | **212.80 tok/s** (`2.22×`) | **333.5** (`C=8` DF2) / 297.8 (`C=8` MTP) | 3.44s (`10,760 tok/s`) → **0.068s** (`50×`; DF2 `0.062s`) | `92.15 GiB` / `12.23 GiB` *(DF2 `92.17`)* | [JSON](../../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json) · [Fidelity SVG](../assets/cards/qwen4-35b-a3b-rtx-pro-6000-96g-ultra-25g-tb5-nic/fidelity.svg) |

> **Recommendation for `1× RTX PRO 6000` (`96 GiB`) owners:** Run **Single-GPU `BF16+FP8 K=8` (`--standalone`)** below rather than adding a Mac — it is **`+49%` faster at `C=1`** (`317.45` vs `212.80 tok/s`), **`+52%` faster at `C=8`** (`506.8` vs `333.5 tok/s`), and **`+42%` faster on `32K` prefill** (`15,234` vs `10,760 tok/s`) at statistically indistinguishable Stage 2 accuracy (`Holm p = 1.000`). Only add a Mac on a `96 GiB` GPU if you specifically require strict `0.0000` KL lossless `BF16` at `4× 491K` KV (`K=32`).

All split receipts pass `bench/validate_receipts.py` on their primary `MTP-1` blocks (`0.00 MB` swap, `7/7` SHA-256 bit-exact `MTP-1 == Undrafted`, and `2/2` `8K` + `32K` cold/warm prefix-cache verification), and additionally record full `7/7` per-prompt `opt_in_drafter` SHA-256 digests (`opt_in_drafter.c1.prompts`) matching primary `MTP-1` and `Undrafted` under the canonical `bench/run_bench.py` (`bench/prompts.json`) harness.

---

## Official-Weights `BF16+FP8` Dual-Quant Sandwich Accuracy (248K FP64 KL & Stage 2 Standard Suite)

<p align="center">
  <a href="../assets/models/qwen4-35b-fidelity.svg"><img src="../assets/models/qwen4-35b-fidelity.svg" width="920" alt="Qwen4-35B-A3B Fidelity &amp; Stage 2 Suite Card"></a>
</p>

All 7 arms below were evaluated live on HybridAFD (`--no-thinking` verified before each arm) using the full Stage 2 Standard Suite (`IFEval` `n=541`, `GSM8K` `n=250`, Docker-sandboxed `ganler/evalplus:v0.3.1` `HumanEval+` `n=164` & `MBPP+` `n=378`), paired with exact full-vocab `248K` FP64 KL divergence measured over a `32×1024` corpus against the unmodified `BF16` teacher (`BF16` `lm_head`, exact `BF16` KV).

| Configuration | Quant & Local Mask | Mean KL (248K FP64) | Top-1 | IFEval (`n=541`) | GSM8K (`n=250`) | HumanEval+ (`n=164`) | MBPP+ (`n=378`) | Min Holm `p` vs `BF16` Full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid `BF16` Full** *(reference)* | `BF16` (`K=32`, `0-31`) | `0.0000` | `100.0%` | `79.30%` (429) | `92.40%` (231) | `90.24%` (148) | `76.72%` (290) | — |
| **1× RTX PRO 6000 Single-GPU `BF16+FP8` `K=8` Prefix** *(promoted)* | `BF16` `0-7` + `FP8` (`100%` GPU) | **`0.0181`** | **`95.22%`** | **`79.85%`** (432) | `92.40%` (231) | **`92.68%`** (152) | `75.93%` (287) | `1.000` |
| **1× RTX PRO 6000 Standalone `FP8`** *(promoted)* | Official `FP8` (`100%` GPU) | `0.0206` | `94.89%` | `77.08%` (417) | `92.00%` (230) | `91.46%` (150) | `76.98%` (291) | `1.000` |
| **Hybrid `BF16+FP8` `K=8` Sandwich (`sim-5090`)** *(promoted)* | `BF16` `0-1,3-5,7,9-10` + `FP8` | `0.0195` | `95.00%` | `75.60%` (409) | `90.40%` (226) | `86.59%` (142) | `76.98%` (291) | `0.373` |
| Hybrid `BF16+FP8` `K=20` Sandwich *(ablation)* | `BF16` `0-11,13,15-16,20-21,29,31-32` + `FP8` | `0.0164` | `95.37%` | `78.56%` (425) | `93.20%` (233) | `89.02%` (146) | `75.40%` (285) | `1.000` |
| Hybrid `BF16+FP8` `K=20` Prefix *(ablation)* | `BF16` `0-19` + `FP8` | — | — | `76.34%` (413) | `93.60%` (234) | `89.63%` (147) | `76.72%` (290) | `1.000` |
| Hybrid `BF16+FP8` `K=8` Prefix *(ablation)* | `BF16` `0-7` + `FP8` | `0.0181` | `95.22%` | `77.26%` (418) | `92.80%` (232) | `90.24%` (148) | `77.78%` (294) | `1.000` |

- **Statistical takeaway:** Across all planned paired McNemar comparisons (Holm-corrected across the hybrid and single-GPU evaluation families) against `qwen4_hybrid_bf16_full`, no arm showed statistically significant degradation (`Holm p >= 0.373`, with standard finite-sample CI widths of `±3.3` to `±7.0 pp`). *(Provenance note: Stage 1 KL and Stage 2 accuracy runs were captured on the pre-seal Qwen4 engine commit with zero Qwen4 kernel changes between pre-seal and the sealed `v0.4.0` engine; `7/7` per-prompt greedy output hashes match across engines on 4 of 5 arms, and single-GPU `K=8` matched on the 2 prompts sharing identical token limits.)*
- **Practical takeaway:**
  - **Single-GPU `BF16+FP8` `K=8` Prefix (`0-7`) on `1× RTX PRO 6000` (best `96 GiB` GPU config):** Promoting the first 8 MoE layers to lossless official `BF16` inside a single `96 GiB` GPU cuts full-vocab 248K FP64 KL by **`-12.0%`** (`0.02061 → 0.01814`, `95.22%` Top-1), tracks or edges `100%` BF16 on 3 of 4 Stage 2 suites (`79.85%` IFEval, `92.40%` GSM8K, `92.68%` HumanEval+), and matches standalone FP8 on multi-stream throughput (**`484.3 tok/s`** `C=4` wall / **`544.8`** steady; **`506.8 tok/s`** `C=8` wall / **`558.0`** steady) at `59.98 GiB` DFlash2 VRAM (`~35 GiB` free for exact BF16 paged KV). Because it dominates the `K=20` hybrid ablation on speed (`+62%` C=1, `+34%` C=8, `+89%` prefill) at statistically equivalent Stage 2 accuracy, `K=20` is kept as an ablation reference rather than promoted as a hybrid receipt.
  - **Hybrid `K=8` on `sim-1× RTX 5090` (`31.8 GiB` cap) + `sim-96 GB M5 Ultra` (best `32 GiB` GPU OOM-unlock sandwich):** Unlocks `4× 131K` mixed `BF16+FP8` serving inside `30.94 GiB` VRAM (`175.02 tok/s` `DFlash2` / `116.79 tok/s` `MTP-1`, **`283.2 tok/s`** `C=8` `DFlash2` — `+25%` faster batch than standalone `512 GB M5 Ultra` FP8 while using `3.2×` less Mac RAM).

---

## Single-Machine `--standalone` Baselines & Like-for-Like Comparison

| Single-Machine `--standalone` Host | Quant & PLE | Context | C=1 (`DFlash2` / `MTP-1` / OFF) | Peak Batch (`C=2 / 4 / 8`) | 8K / 32K Cold Prefill (`MTP-1`) | 32K Warm TTFT (`MTP-1`) | Footprint (`MTP-1`) | Baseline JSON |
|---|---|---:|---:|---:|---:|---:|---|---|
| **1× RTX PRO 6000** (`96 GiB`, CUDA Graphs) | **FP8**, `rtx_ram` PLE | `8× 40K` | **333.85** / `253.34` / 174.37 tok/s | `362.4 / 484.6 /` **507.7** *(DF2; MTP 474.3)* | `13,769` / **15,136 tok/s** | `0.047s` *(DF2 `0.039s`)* | `54.99 GiB` VRAM *(DF2 `56.94`)* | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_qwen4_fp8.json) |
| **1× RTX PRO 6000** (`96 GiB`, Single-GPU Sandwich) | **BF16+FP8** `K=8` (`0-7`), `rtx_ram` PLE | `8× 40K` | **317.45** / `233.47` / 162.83 tok/s | `384.6 / 484.3 /` **506.8** *(DF2; MTP 460.1)* | `13,861` / **15,234 tok/s** | `0.049s` *(DF2 `0.042s`)* | `61.58 GiB` VRAM *(DF2 `59.98`)* | [JSON](../../benchmarks/baselines/standalone_rtx6000_96g_qwen4_bf16_fp8_k8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX, Paged KV) | **FP8**, `rtx_ram` PLE | `8× 160K` | **168.86** / `135.42` / 104.28 tok/s | `181.3 / 223.3 /` **226.5** *(DF2; MTP 227.3)* | `8,048` / **9,095 tok/s** | `0.096s` *(DF2 `0.090s`)* | `78.55 GiB` wired *(DF2 `56.79`)* | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json) |
| **512 GB M5 Ultra** (Metal 4 NAX, Paged KV) | **BF16**, `rtx_ram` PLE | `8× 160K` | **138.16** / `119.30` / 86.74 tok/s | `159.3 / 209.1 /` **218.1** *(DF2; MTP 206.2)* | `8,635` / **9,830 tok/s** | `0.099s` *(DF2 `0.094s`)* | `109.29 GiB` wired *(DF2 `86.78`)* | [JSON](../../benchmarks/baselines/standalone_m5ultra_512g_qwen4_bf16.json) |
| **128 GB M5 Max** (Metal 4 NAX, Paged KV) | **FP8**, `nvme` PLE | `8× 40K` | **110.98** / `97.75` / 72.60 tok/s | `132.2 / 150.2 /` **175.8** *(MTP; DF2 147.8)* | `3,286` / **3,397 tok/s** | `0.108s` *(DF2 `0.114s`)* | `54.58 GiB` wired *(DF2 `46.01`)* | [JSON](../../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json) |

- Pairing a real **48 GB M4 Pro** (`14.48 GiB` wired, `0.00 MB` swap) with **SIM 1× RTX 5090** (`31.20 GiB` MTP-1 / `30.77 GiB` DFlash2 `<= 31.8 GiB`, `K=21`, `2.5GbE`) unlocks `Qwen4-35B-A3B-FP8` on two machines that **both OOM standalone** (`32 GiB` GPU and `48 GB` Mac rejected by `./hybridafd plan --standalone`), delivering **`121.40 tok/s`** opt-in `DFlash2` / **`97.89 tok/s`** bundled `MTP-1` and **`163.1 tok/s`** `C=8` `MTP-1`.
- Pairing a **`96 GB+` M5 Ultra** with **1× RTX PRO 6000** (`96 GiB`, `K=32`, `25G+ TB5 NIC`, **`4× 491K`**) boosts lossless `BF16` `C=1` decode to **`212.80 tok/s`** with opt-in `Adaptive DFlash2` (**`1.54×`** vs `512 GB M5 Ultra` standalone BF16 `138.16 tok/s`) and **`154.91 tok/s`** on bundled `MTP-1`, **`333.5 tok/s`** `C=8` `DFlash2` (**`1.53×`** vs standalone M5 Ultra BF16 `218.1 tok/s`), and **`10,760 tok/s`** `32K` cold prefill (`0.068s` warm) while cutting Mac memory residency **`8.9×`** (`109.29 → 12.23 GiB`).

---

## Quick Start (Split AFD, Official-Weights `BF16+FP8` Sandwich, `--standalone`, and Opt-In `DFlash2`)

```bash
# 1. Inspect a certified split or standalone plan offline (zero SSH, read-only)
./hybridafd plan --preset 1x-rtx5090-48g-qwen4-fp8
./hybridafd plan --preset 1x-rtx6000-512g-qwen4-bf16-2x1m
./hybridafd plan --standalone mac --mac-ram 128 --model qwen4-35b-fp8 --json

# 2a. Split AFD (Mac Worker + Linux Blackwell GPU Coordinator — unmodified HF weights)
./hybridafd worker --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --local-layers 21 --dry-run
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --worker <mac-ip>:29950 --local-layers 21 --ple-offload nvme --skip-worker-probe --dry-run

# 2b. Official-Weights BF16+FP8 Dual-Quant Sandwich (K=8 on 1x RTX 5090 + Mac)
#     Mac serves unmodified official Qwen4-35B-A3B-FP8; GPU runs official Qwen4-35B-A3B (BF16) locally
./hybridafd worker --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --local-layer-mask 0-1,3-5,7,9-10 --dry-run
./hybridafd serve --model qwen4-35b-bf16 --remote-quant fp8 --weights ./Qwen4-35B-A3B --worker <mac-ip>:29950 --local-layer-mask 0-1,3-5,7,9-10 --context 131072 --parallel 4 --ple-offload rtx_ram --skip-worker-probe --dry-run

# 2c. Single-GPU Local BF16+FP8 Sandwich (1x RTX PRO 6000 96 GiB, K=8 layers 0-7 in BF16, 8-39 in FP8)
./hybridafd serve --model qwen4-35b-bf16 --weights ./Qwen4-35B-A3B --fp8-weights ./Qwen4-35B-A3B-FP8 --local-layer-mask 0-7 --standalone --drafter ./Qwen4-35B-A3B-Dflash2 --dry-run

# 2d. Single-Machine --standalone (1x Mac 64 GB+ OR 1x Blackwell GPU 48 GiB+)
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --standalone --dry-run

# 3. Optional: Download & enable third-party RadixArk DFlash2 drafter (pinned SHA-256 verified)
./hybridafd download --model qwen4-35b-fp8 --role drafter --drafter-id dflash2 --dir ./Qwen4-35B-A3B-Dflash2
./hybridafd serve --model qwen4-35b-fp8 --weights ./Qwen4-35B-A3B-FP8 --worker <mac-ip>:29950 --local-layers 21 --drafter ./Qwen4-35B-A3B-Dflash2 --skip-worker-probe --dry-run
```
