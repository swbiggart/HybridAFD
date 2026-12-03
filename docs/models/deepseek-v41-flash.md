# DeepSeek-V4.1-Flash (`685B` / `37B` Active, MXFP4)

Complete HybridAFD `v0.1.0` deployment, benchmark, and parity guide for [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).

---

## 1. Model Specifications

| Property | Value |
|---|---|
| **Upstream Checkpoint** | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (Hugging Face) |
| **Total / Active Parameters** | `685B` total / `37B` active per token |
| **Quantization** | `MXFP4` (`UE8M0 g32`) routed MoE + `FP8` attention / shared experts |
| **Backbone Layers** | `40` layers (`L0..L39`, natural `L0..19` / `L20..39` CED split) |
| **MoE Routing** | `384` routed experts per layer, `top-6` active (`+` shared expert) |
| **Engram Tables** | `188.8 GiB` total (`L1` + `L14`, offloaded via Async-NVMe or GPU-host RAM) |
| **Checkpoint Footprint** | `475.0 GiB` total (`284.2 GiB` backbone weights + `188.8 GiB` Engram + `~2.0 GiB` metadata/head) |
| **Vocabulary / Context** | `129,280` vocab · `131K` default context (`262K` / `16` slots on `512 GB` Mac Studio) |
| **Bundled Drafter** | **Adaptive DSpark-7** (`3.45 GiB`, bundled in checkpoint; `2.10×–2.53×` lossless decode speedup) |

---

## 2. How HybridAFD Serves DeepSeek-V4.1-Flash

- **Prefix-Split Attention-FFN Disaggregation (`K` Local / `40 - K` Remote):**
  - Layers `L0..K-1`, all attention/MLA projections, KV cache, embeddings, shared experts, and Adaptive DSpark-7 run on the Linux NVIDIA Blackwell GPU(s) (`RTX PRO 6000`, `RTX 5090`, or `2× DGX Spark GB10`).
  - Remote routed MoE layers `L_K..L39` (`384` experts/layer) run on Apple Silicon (`96 GB`–`512 GB Mac Studio` or `128 GB M5 Max`) via custom Metal 4 / NAX MXFP4 kernels (`metal/afd_moe_worker.zig`, `metal/kernels/mxfp4_moe.metal`).
- **Lossless BF16 TCP Wire:** All decode and prefill activations transfer in lossless raw BF16 over persistent `TCP_NODELAY` sockets (`proto/afd_protocol.h`), overlapped with local shared-expert compute and 2-microbatch ping-pong during concurrency and prefill.
- **Adaptive DSpark-7 + Optional Copy-Drafter Diagnostic:** Uses DeepSeek-V4.1-Flash's bundled multi-token predictor with per-position EMA depth adaptation (`K = 1..7`) for `2.10×–2.53×` lossless greedy decode speedup. Optional copy-drafter rewrite verification (`512`-token rewrite) is available as a diagnostic via `bench/run_bench.py --verify-copy-rewrite`.
- **Async-NVMe vs. RTX RAM Engram (`--engram-offload auto|rtx_ram|nvme|l14_nvme`):**
  - `--engram-offload auto` maps both `L1 + L14` Engram tables (`188.8 GiB`) in host RAM (`rtx_ram`) when `>= 220 GiB` host RAM is available, and automatically switches to 24-thread async NVMe `pread` (`nvme`) on smaller hosts (`~0.9–1.8 GiB` host RSS at `C=1`, `1.4–5.5 GiB` peak after `80K` prefill; `~4.0 GiB` on DGX Spark; `0.4%–1.4%` `C=1` decode overhead: `124.9` vs `126.0 tok/s` on 1-Mac and `134.5` vs `135.0 tok/s` on 2-Mac TB5 RDMA).
- **2-Mac Expert Parallelism (`EP=2`):** Splits the `384` routed experts (`192` per Mac), halving per-Mac wired residency down to `67.9–108.2 GiB/Mac`. Supported Mac-to-Mac / GPU-to-Mac fabrics:
  - **4× Thunderbolt 5 RDMA** (in-bridge or out-of-bridge RoCEv2 GID),
  - **Plain TCP over TB5** (`--ep-transport tcp`, zero macOS Recovery mode required),
  - **Dual 10GbE Striped** (`--link-topology dual_10gbe_striped`, zero TB5 cables), and
  - **Dual 40 Gbps USB4** (see [`docs/HARDWARE_AND_NETWORKING.md`](../HARDWARE_AND_NETWORKING.md)).

---

## 3. Shard Download & GPU Preparation

Role-specific downloads pull **only** the shards needed by each machine for your chosen `--local-layers <K>` split:

```bash
# 1. On the Apple Silicon Mac — download routed MoE shards L_K..L39 only (example: K=20)
./hybridafd download --model deepseek-v41-flash --role mac --local-layers 20 \
  --dir ~/models/deepseek-v41-flash-mac

# 2. On the Linux GPU host — download attention, shared experts, prefix layers L0..K-1, DSpark & Engram
./hybridafd download --model deepseek-v41-flash --role gpu --local-layers 20 \
  --dir /srv/models/deepseek-v41-flash-gpu

# 3. On the Linux GPU host — pack GPU layout & binary L1/L14 Engram tables for Async-NVMe / RTX RAM
python3 slicer/prepare_dsv41_gpu.py \
  --src /srv/models/deepseek-v41-flash-gpu \
  --dst /srv/models/deepseek-v41-flash-gpu-prepared \
  --local-layers 20 --pack-engram
```

Adjust `--local-layers` (`20`, `10`, `0`, `25`, or `8`) to match the hardware profile below. Already have weights on disk? Validate them offline with `./hybridafd download --model deepseek-v41-flash --role mac --weights ~/models/deepseek-v41-flash-mac`.

> **Disk Space & Staging Budget (GPU Host):** Upstream Hugging Face layer shards bundle attention/shared weights and routed experts in the same `.safetensors` files. As a result, `--role gpu` downloads the full `~475 GiB` HF checkpoint before `slicer/prepare_dsv41_gpu.py --pack-engram` extracts your `K`-layer GPU slice plus the `188.8 GiB` L1/L14 Engram binaries into `--dst`. Plan for **`~818 GiB` temporary staging disk** at `K=20` (`~475 GiB` raw + `~343 GiB` prepared; `~680 GiB` at `K=0`, `~852 GiB` at `K=25`). Once `prepare_dsv41_gpu.py` finishes cleanly, you can remove the raw `--src` directory to reclaim `~475 GiB`. On the **Mac**, `--role mac` pulls only the `L_K..L39` routed MoE shards (`~135 GiB` at `K=20`, `~202 GiB` at `K=10`, `~269 GiB` at `K=0`).

---

## 4. Supported Hardware Profiles & Benchmarks (`13` Gate 5 Receipts)

Every row links directly to its exported SVG summary card and Gate 5 JSON receipt (empirical DRAM/wire/DVFS roofline + concurrency scaling + warm-prefix cache bounds validated by [`bench/validate_receipts.py`](../../bench/validate_receipts.py)). All runs recorded `0.00 MB` Mac swap on lossless BF16 TCP wire.

### Async-NVMe Engram Profiles (`10` Profiles — Recommended Default)

<table>
<thead>
<tr>
<th width="58%" align="left">Hardware Profile &amp; Measured Performance</th>
<th width="42%" align="right">Summary Card</th>
</tr>
</thead>
<tbody>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 RDMA Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>10GbE + 4× TB5 RDMA auto-GID EP=2 · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.7</code> C=1 / <code>5.3 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>134.5 tok/s</strong> (<code>2.36×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 152.2 / 185.5 / 198.5 / <strong>250.1 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,886 / 9,497 / <strong>11,558 tok/s</strong> (<code>0.15s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 RDMA Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra Dual 10GbE Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>Dual 10GbE Striped, zero TB5, EP=2 · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.8</code> C=1 / <code>5.5 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>130.0 tok/s</strong> (<code>2.29×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 171.4 / 200.2 / 208.8 / <strong>252.4 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 5,328 / 9,886 / <strong>11,837 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra Dual 10GbE Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 256+ GB M5 Ultra Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>10GbE · <code>138.2 GiB</code> Mac (<code>215 GiB</code> cap)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.6</code> C=1 / <code>2.4 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>124.9 tok/s</strong> (<code>2.24×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 162.6 / 182.4 / 184.4 / <strong>221.1 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,629 / 9,345 / <strong>11,418 tok/s</strong> (<code>0.15s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 256+ GB M5 Ultra Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 Plain TCP Async-NVMe cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 96+ GB M5 Ultra</strong><br>
<em>10GbE + TB5 Plain TCP (<code>--ep-transport tcp</code>, zero <code>rdma_ctl</code>) · <code>67.9 GiB</code>/Mac (<code>78 GiB</code> cap)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>1.8</code> C=1 / <code>5.4 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>124.1 tok/s</strong> (<code>2.29×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 184.7 / 182.9 / 200.4 / <strong>254.0 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,932 / 9,558 / <strong>11,562 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 96+ GB M5 Ultra TB5 Plain TCP Async-NVMe card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/fabric.svg" width="100%" alt="1x RTX PRO 6000 + 256+ GB M5 Ultra cluster fabric"><br>
<strong>1× RTX PRO 6000</strong> (<code>96 GiB</code>, TP=1) + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>10GbE · <code>207.2 GiB</code> Mac wired (<code>L10..39</code> sliced, <code>215 GiB</code> cap)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=10</code> (10/30) · <strong>Engram:</strong> Async-NVMe (<code>0.9</code> C=1 / <code>1.4 GiB</code> peak)</li>
<li><strong>C=1 Decode:</strong> <strong>94.7 tok/s</strong> (<code>2.22×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 120.4 / 147.3 / <strong>148.0 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 1,295 / 1,472 / <strong>1,515 tok/s</strong> (<code>0.15s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-1-rtx-6000-256-gb-ultra-k-10-nvme/card.svg" width="400" alt="1x RTX PRO 6000 + 256+ GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/fabric.svg" width="100%" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra cluster fabric"><br>
<strong>SIM 1× RTX 5090</strong> (<code>31.8 GiB</code> CAP, TP=1) + <strong>1× 512 GB M5 Ultra</strong><br>
<em>10GbE · <code>22.14 GiB</code> peak VRAM · <code>276.2 GiB</code> Mac</em> · <a href="../../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=0</code> (0/40) · <strong>Engram:</strong> Async-NVMe (<code>1.35 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>85.4 tok/s</strong> (<code>2.30×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 109.1 / 130.2 / <strong>131.9 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 759 / <strong>825 tok/s</strong> (<code>0.16s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="400" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/fabric.svg" width="100%" alt="2x DGX Spark + 128 GB M5 Max cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> (<code>243.4 GiB</code> usable) + <strong>128 GB M5 Max MacBook Pro</strong><br>
<em>2.5GbE · native OOM+OOM unlock · <code>101.4 GiB</code> Mac</em> · <a href="../../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=25</code> (25/15) · <strong>Engram:</strong> Async-NVMe (<code>3.96 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>37.2 tok/s</strong> (<code>2.10×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 53.1 / 53.1 / <strong>63.6 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,721 / <strong>2,272 tok/s</strong> (<code>0.03s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="400" alt="2x DGX Spark + 128 GB M5 Max card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/fabric.svg" width="100%" alt="2x DGX Spark + 256+ GB M5 Ultra cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> + <strong>1× 256+ GB M5 Ultra</strong><br>
<em>2.5GbE · <code>138.2 GiB</code> Mac</em> · <a href="../../benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>3.96 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>40.7 tok/s</strong> (<code>2.19×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 60.1 / 57.4 / <strong>66.4 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 663 / <strong>2,803 tok/s</strong> (<code>0.02s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg" width="400" alt="2x DGX Spark + 256+ GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/fabric.svg" width="100%" alt="2x DGX Spark + 2x 96+ GB Mac cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> + <strong>2× 96+ GB Mac</strong><br>
<em>2.5GbE + 4× TB5 RDMA EP=2 · <code>67.9 GiB</code>/Mac</em> · <a href="../../benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> Async-NVMe (<code>3.96 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>39.8 tok/s</strong> (<code>2.18×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 61.1 / 56.5 / <strong>67.4 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,570 / <strong>2,760 tok/s</strong> (<code>0.03s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg" width="400" alt="2x DGX Spark + 2x 96+ GB Mac card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-256g-ultra-tb5-rdma/fabric.svg" width="100%" alt="2x DGX Spark + 2x 256+ GB M5 Ultra cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> + <strong>2× 256+ GB M5 Ultra</strong><br>
<em>2.5GbE + 4× TB5 RDMA EP=2 · <code>108.2 GiB</code>/Mac</em> · <a href="../../benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=8</code> (8/32) · <strong>Engram:</strong> Async-NVMe (<code>4.00 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>39.6 tok/s</strong> (<code>2.53×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8:</strong> 56.9 / 57.1 / <strong>70.2 tok/s</strong></li>
<li><strong>8K / 32K / 127.5K Prefill:</strong> 596 / <strong>875 tok/s</strong> (<code>0.03s</code> / <code>0.12s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-256g-ultra-tb5-rdma/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-256g-ultra-tb5-rdma/card.svg" width="400" alt="2x DGX Spark + 2x 256+ GB M5 Ultra card"></a></td>
</tr>
</tbody>
</table>

### High-RAM Workstation Archive (`3` Uncapped RTX RAM Engram Profiles — `>= 220 GiB` Host RAM, `512 GB M5 Ultra`)

<table>
<thead>
<tr>
<th width="58%" align="left">Hardware Profile &amp; Measured Performance</th>
<th width="42%" align="right">Summary Card</th>
</tr>
</thead>
<tbody>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 512 GB M5 Ultra TB5 RDMA RTX RAM cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 512 GB M5 Ultra</strong><br>
<em>10GbE + 4× TB5 RDMA EP=2 · <code>67.9 GiB</code>/Mac (uncapped)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> RTX RAM (<code>194.3 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>135.0 tok/s</strong> (<code>2.36×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 149.5 / 165.8 / 198.7 / <strong>253.1 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,945 / 9,727 / <strong>11,882 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 512 GB M5 Ultra TB5 RDMA RTX RAM card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-dual-10gbe/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x 512 GB M5 Ultra Dual 10GbE RTX RAM cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× 512 GB M5 Ultra</strong><br>
<em>Dual 10GbE Striped, zero TB5, EP=2 · <code>67.9 GiB</code>/Mac (uncapped)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> RTX RAM (<code>192.5 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>131.8 tok/s</strong> (<code>2.33×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 171.3 / 187.7 / 204.5 / <strong>268.5 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,928 / 10,023 / <strong>12,081 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-dual-10gbe/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-dual-10gbe/card.svg" width="400" alt="2x RTX PRO 6000 + 2x 512 GB M5 Ultra Dual 10GbE RTX RAM card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-512g-ultra-dspark-7/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 1x 512 GB M5 Ultra RTX RAM cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>1× 512 GB M5 Ultra</strong><br>
<em>10GbE · <code>138.2 GiB</code> Mac (uncapped)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=20</code> (20/20) · <strong>Engram:</strong> RTX RAM (<code>194.2 GiB</code>)</li>
<li><strong>C=1 Decode:</strong> <strong>126.0 tok/s</strong> (<code>2.26×</code> DSpark-7)</li>
<li><strong>C=2 / 4 / 8 / 16:</strong> 158.1 / 189.6 / 180.7 / <strong>227.8 tok/s</strong></li>
<li><strong>8K / 32K / 80K Prefill:</strong> 4,710 / 9,524 / <strong>11,522 tok/s</strong> (<code>0.14s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-512g-ultra-dspark-7/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-512g-ultra-dspark-7/card.svg" width="400" alt="2x RTX PRO 6000 + 1x 512 GB M5 Ultra RTX RAM card"></a></td>
</tr>
</tbody>
</table>

*Methodology note: Every Async-NVMe profile labeled `96+ GB` or `256+ GB` ran with a hard worker-enforced wired memory cap (`78.0 GiB` or `215.0 GiB`, `0.00 MB` swap, `0` overflows; `67.9 GiB`/Mac on `2× 96+ GB`, `138.2 GiB` on `1× 256+ GB` `K=20`, and `207.2 GiB` active `L10..39` slice on `1× RTX PRO 6000` `K=10`) on `512 GB M5 Ultra` hardware sharing the identical `1,228 GB/s` unified memory bus. The three archived `RTX RAM` profiles ran uncapped on `512 GB M5 Ultra` hardware. `SIM 1× RTX 5090` is an explicitly capped `31.8 GiB` VRAM measurement on Blackwell GB202 hardware (`22.14 GiB` peak VRAM). `128 GB M5 Max` is native hardware. Exact cap metadata is recorded in each linked JSON receipt. Dual 40 Gbps USB4 benchmarks will be added once the new workstation is online.*

---

## 5. Copy-Paste Launch Commands by Hardware Profile

Run `sudo sysctl iogpu.wired_limit_mb=0` once per reboot on each Apple Silicon Mac before starting `./hybridafd worker`. Replace `<MAC_LAN_IP>`, `<RANK0_MAC_IP>`, `<RANK1_MAC_IP>`, `<SPARK0_IP>`, and `<WORKER_TOKEN>` with your host IPs and shared session token (`openssl rand -hex 24`). If a Mac has both Wi-Fi/LAN and a dedicated direct 10GbE/TB5/USB4 cable, pass `--bind <10gbe-ip>` to `./hybridafd worker` so it binds the high-speed interface instead of the default route.

### 5.1 `2× RTX PRO 6000` + `1× 256+ GB M5 Ultra` (`K=20`, Async-NVMe or Auto)

```bash
# Mac Studio (10GbE):
./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950

# Linux GPU host (use --engram-offload auto to use RTX RAM on >= 220 GiB hosts):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --engram-offload nvme --worker <MAC_LAN_IP>:29950
```

### 5.2 `2× RTX PRO 6000` + `2× 96+ GB M5 Ultra` (`K=20`, `4× TB5 RDMA` EP=2)

Generate one shared `<WORKER_TOKEN>` (`openssl rand -hex 24`) and pass it via `HYBRIDAFD_TOKEN` to both Mac ranks and the Linux coordinator:

```bash
# Mac Rank 1 (EP1, experts 192..383):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 1

# Mac Rank 0 (EP0, experts 0..191; connects to Rank 1 over TB5 RDMA):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 0 --rdma-peer <RANK1_MAC_IP>

# Linux GPU host:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --engram-offload auto --worker <RANK0_MAC_IP>:29950
```

*(For plain TCP over TB5 without macOS Recovery `rdma_ctl`, pass `--ep-transport tcp` on both Mac ranks — measured `124.1 tok/s` C=1 / `254.0 tok/s` C=16 / `11,562 tok/s` 80K true-cold prefill at `67.9 GiB`/Mac inside a `78 GiB` cap. See [`docs/HARDWARE_AND_NETWORKING.md`](../HARDWARE_AND_NETWORKING.md).)*

### 5.3 `2× RTX PRO 6000` + `2× 96+ GB M5 Ultra` (`K=20`, Dual 10GbE Striped, Zero TB5)

```bash
# Mac Rank 0 (NIC 0):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 0 --link-topology dual_10gbe_striped

# Mac Rank 1 (NIC 1):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 1 --link-topology dual_10gbe_striped

# Linux GPU host (stripes EP=2 directly across both 10GbE NICs):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --engram-offload auto --link-topology dual_10gbe_striped \
  --worker <RANK0_MAC_IP>:29950 --worker-peer1 <RANK1_MAC_IP>:29950
```

### 5.4 `1× RTX PRO 6000` (`K=10`) or `1× RTX 5090` (`K=0`) + Mac Studio

```bash
# 1x RTX PRO 6000 (96 GiB, TP=1, K=10) + 256+ GB M5 Ultra:
# Mac:
./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 10 --gpus 1 --port 29950
# Linux GPU host:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 10 --gpus 1 \
  --engram-offload nvme --worker <MAC_LAN_IP>:29950

# 1x RTX 5090 (32 GiB, TP=1, K=0) + 512 GB M5 Ultra (verified via 31.8 GiB SIM cap):
# Mac:
./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 0 --gpus 1 --port 29950
# Linux GPU host:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 0 --gpus 1 \
  --engram-offload nvme --worker <MAC_LAN_IP>:29950
```

### 5.5 `2× DGX Spark GB10` + Mac (`128 GB M5 Max`, `256+ GB`, `2× 96+ GB`, `2× 256+ GB`)

A `2× DGX Spark` cluster runs **two separate Linux `aarch64` hosts** linked over 400G RoCEv2 (`NCCL` TP=2): **Spark Rank 0** runs the HTTP coordinator (`--tp-rank 0`) and **Spark Rank 1** runs the `hybridafd-dsv41-rank1` peer daemon (`--tp-rank 1`). Both hosts must have the prepared GPU checkpoint at `--weights` and share `HYBRIDAFD_TOKEN` (which also authenticates the `:29970` inter-Spark control socket, or override separately with `AFD_TP_TOKEN`). Set `NCCL_SOCKET_IFNAME` / `NCCL_IB_HCA` if your Sparks have multiple NICs.

```bash
# --- Example A: 2x DGX Spark + 128 GB M5 Max (K=25, native OOM+OOM unlock) ---
# Mac:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 25 --gpus 2 --port 29950
# DGX Spark Rank 1 (start first or alongside Rank 0):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 25 --gpus 2 \
  --tp-rank 1 --tp-master <SPARK0_IP> --tp-port 29970
# DGX Spark Rank 0 (coordinator):
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 25 --gpus 2 \
  --tp-rank 0 --tp-master <SPARK0_IP> --tp-port 29970 \
  --engram-offload nvme --worker <MAC_LAN_IP>:29950

# --- Example B: 2x DGX Spark + 256+ GB M5 Ultra (K=20) ---
# Mac:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950
# DGX Spark Rank 1:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --tp-rank 1 --tp-master <SPARK0_IP> --tp-port 29970
# DGX Spark Rank 0:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --tp-rank 0 --tp-master <SPARK0_IP> --tp-port 29970 \
  --engram-offload nvme --worker <MAC_LAN_IP>:29950

# --- Example C: 2x DGX Spark + 2x 96+ GB Mac (K=20, EP=2 TB5 RDMA) ---
# (Change --local-layers 20 -> 8 on all four nodes for 2x 256+ GB Macs / 131K context.)
# Mac Rank 1:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 1
# Mac Rank 0:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd worker --model deepseek-v41-flash --weights ~/models/deepseek-v41-flash-mac \
  --local-layers 20 --gpus 2 --port 29950 --ep-world 2 --ep-rank 0 --rdma-peer <RANK1_MAC_IP>
# DGX Spark Rank 1:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --tp-rank 1 --tp-master <SPARK0_IP> --tp-port 29970
# DGX Spark Rank 0:
HYBRIDAFD_TOKEN=<WORKER_TOKEN> ./hybridafd serve --model deepseek-v41-flash \
  --weights /srv/models/deepseek-v41-flash-gpu-prepared --local-layers 20 --gpus 2 \
  --tp-rank 0 --tp-master <SPARK0_IP> --tp-port 29970 \
  --engram-offload nvme --worker <RANK0_MAC_IP>:29950
```

---

## 6. Receipt-Exact Parity Matrix

Every `v0.1.0` receipt verifies **SHA-256 bit-exact greedy parity** between **Adaptive DSpark-7** and **undrafted decode** on the same HybridAFD engine and `K` split (lossless BF16 TCP wire, `0.00 MB` Mac swap). The table below records the exact parity checks present in each JSON receipt — never over-claiming fields that were not run on a given profile:

| Profile | Receipt | `parity.matched` | `512`-Tok Copy-Rewrite | `cold == warm` Prefix Cache | `partial-LCP` Prefix Cache | Kernel Fingerprint |
|---|---|---:|---:|---:|---:|---|
| 2× RTX PRO 6000 + 2× 96+ GB (TB5 RDMA, Async-NVMe) | [`2mac_tb5_rdma_nvme.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 2× 96+ GB (Dual 10GbE, Async-NVMe) | [`2mac_dual10gbe_nvme.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 2× 96+ GB (TB5 Plain TCP, Async-NVMe) | [`2mac_tb5_tcp_nvme.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 2× 512 GB (TB5 RDMA, RTX RAM) | [`2mac_tb5_rdma_v2.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 2× 512 GB (Dual 10GbE, RTX RAM) | [`2mac_dual10gbe_dspark7.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 1× 512 GB (RTX RAM) | [`1mac_dspark7.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 2× RTX PRO 6000 + 1× 256+ GB (Async-NVMe, `215 GiB` cap) | [`nvme_engram.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json) | `8/8` (`7` C=1 + rewrite) | Exact (`sha=21e97f5b...`) | **Exact** (`11.6K` tok) | — | `95fb8c381713b4e6` |
| 1× RTX PRO 6000 (TP=1, K=10) + 256+ GB (`215 GiB` cap) | [`1x6000_tp1.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) | `8/8 own-K` | Exact (`sha=5e1b00da...`) | **Exact** (`11.6K` tok) | **Exact** (`774/788` tok, prior `d746f76e`) | `95fb8c381713b4e6` |
| SIM 1× RTX 5090 (31.8G CAP, K=0) + 512 GB | [`sim5090_tp1.json`](../../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) | `8/8 own-K` | Exact (`sha=70781add...`) | **Exact** (`11.6K` tok) | **Exact** (`604/619` tok, prior `66a544df`) | `95fb8c381713b4e6` |
| 2× DGX Spark + 128 GB M5 Max (K=25) | [`2spark_128g_m5max_v2.json`](../../benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) | `7/7` (`C=1`) | Exact (`sha=89044711...`) | **Exact** (`11.6K`, `46.4K`) | — | `bc2ebbab9703c726` |
| 2× DGX Spark + 256+ GB (K=20) | [`2spark_256g_v2.json`](../../benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json) | `7/7` (`C=1`) | Exact (`sha=9e1256ce...`) | **Exact** (`11.6K`, `46.4K`, `127.5K`) | — | `bc2ebbab9703c726` |
| 2× DGX Spark + 2× 96+ GB (K=20, TB5 RDMA) | [`2spark_2x96g_tb5_v2.json`](../../benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json) | `7/7` (`C=1`) | Exact (`sha=9e1256ce...`) | **Exact** (`11.6K`, `46.4K`) | — | `bc2ebbab9703c726` |
| 2× DGX Spark + 2× 256+ GB (K=8, TB5 RDMA) | [`2spark_2x256g_tb5_v2.json`](../../benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json) | `7/7` (`C=1`) | Exact (`sha=e4c7fca5...`) | **Exact** (`11.6K`, `46.4K`, `127.5K`) | — | `bc2ebbab9703c726` |

> **Arithmetic & Cross-Topology Caveat:** Because NVIDIA CUDA and Apple Silicon Metal execute floating-point FMA and reduction operations in different orders, HybridAFD is **not** bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`) or `TP=1` vs. `TP=2` can shift greedy argmax on near-tie logits.
