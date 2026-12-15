# DeepSeek-V4.1-Flash-1214 (`685B` / `37B` Active, MXFP4)

Complete HybridAFD `v0.4.1` deployment, benchmark, and parity guide for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (pinned commit `1589ebaad349c28fa53ee02584ff0b48c1728522`).

---

## 1. Model Specifications

| Property | Value |
|---|---|
| **Upstream Checkpoint** | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (Hugging Face, MIT license) |
| **Total / Active Parameters** | `685B` total / `37B` active per token |
| **Quantization** | `MXFP4` (`UE8M0 g32`) routed MoE + `FP8` attention / shared experts |
| **Backbone Layers** | `40` layers (`L0..L39`, natural `L0..19` / `L20..39` CED split) |
| **MoE Routing** | `384` routed experts per layer, `top-6` active (`+` shared expert + per-layer `bias_vl` vision routing) |
| **Vision Tower (`--vision`)** | `32`-layer BF16 ViT + `3×3` patch aligner (`925.8 MiB` weights, `1.3 GiB` budgeted w/ scratch on GPU 0 / Metal; supported across standalone Mac and split CUDA+Mac) |
| **Engram Tables** | `188.8 GiB` total (`L1` + `L14`, offloaded via 24-thread Async-NVMe `1.86–2.53 GiB` host RSS or GPU-host RAM) |
| **Checkpoint Footprint** | `475.0 GiB` total (`284.2 GiB` backbone weights + `188.8 GiB` Engram + `~2.0 GiB` metadata/head/ViT) |
| **Vocabulary / Context** | `129,280` vocab · `131K` default context (`262K` / `16` slots on `512 GB` Mac Studio) |
| **Bundled Drafter** | **Adaptive DSpark-7** (`3.45 GiB`, bundled in checkpoint; `1.82×`–`2.38×` lossless decode speedup) |
| **Standalone Mac Support** | Native `hybridafd-dsv41-mac-server` (`512 GB` Mac Studio, Metal 4 NAX + Disk-Cached Engram + DSpark-7 + `--vision`) |

---

## 2. How HybridAFD Serves DeepSeek-V4.1-Flash

### Prefix-Split Attention-FFN Disaggregation (`K` Local / `40 - K` Remote)

- **Linux Blackwell GPU(s):** Layers `L0..K-1`, all attention/MLA projections, KV cache, embeddings, shared experts, and Adaptive DSpark-7 run on the Linux NVIDIA Blackwell GPU(s) (`RTX PRO 6000`, `RTX 5090`, or `2× DGX Spark GB10`).
- **Apple Silicon Mac(s):** Remote routed MoE layers `L_K..L39` (`384` experts/layer) run on Apple Silicon (`96 GB`–`512 GB Mac Studio` or `128 GB M5 Max`) via custom Metal 4 / NAX MXFP4 kernels (`metal/afd_moe_worker.zig`, `metal/kernels/mxfp4_moe.metal`).
- **Lossless BF16 TCP Wire:** All decode and prefill activations transfer in lossless raw BF16 over persistent `TCP_NODELAY` sockets (`proto/afd_protocol.h`), overlapped with local shared-expert compute and 2-microbatch ping-pong during concurrency and prefill.
- **Adaptive DSpark-7 + Optional Copy-Drafter Diagnostic:** Uses DeepSeek-V4.1-Flash's bundled multi-token predictor with per-position EMA depth adaptation (`K = 1..7`) for `>2×` lossless greedy decode speedup with bit-exact parity vs. undrafted decode. Optional copy-drafter rewrite verification (`512`-token rewrite) is available as a diagnostic via `bench/run_bench.py --verify-copy-rewrite`.

### Async-NVMe vs. RTX RAM Engram (`--engram-offload auto|rtx_ram|nvme|l14_nvme`)

`--engram-offload auto` maps both `L1 + L14` Engram tables (`188.8 GiB`) in host RAM (`rtx_ram`) when `>= 220 GiB` host RAM is available, and automatically switches to 24-thread async NVMe `pread` (`nvme`) on smaller hosts (`1.85–2.54 GiB` peak host RSS on RTX workstations; `2.68 GiB` on `2× DGX Spark`; always back `--engram-offload nvme` with genuine PCIe NVMe storage, not SATA/HDD). All three active hybrid profiles run PCIe Gen5 Async-NVMe Engram on uncompressed lossless BF16 TCP (`AFD_PREFILL_COMPRESS=0`, `MTU 2034`) (`163.20 tok/s` C=1 / `399.17` C=8 / `508.05` C=16 / `12,467 tok/s` 32K prefill on `2× RTX PRO 6000 + 2× sim-96 GB M5 Ultra` `25G+ TB5 NIC + 4× TB5 RDMA`; `112.63 tok/s` C=1 / `287.07` C=16 / `3,918 tok/s` 32K prefill on `1× RTX PRO 6000 + sim-256 GB M5 Ultra`; `92.97 tok/s` C=1 / `198.43` C=16 / `2,512 tok/s` 32K prefill on `SIM 1× RTX 5090 + 512 GB M5 Ultra`), paired with the `93.61 tok/s` C=1 / `134.75` C=8 standalone `512 GB M5 Ultra` baseline and 4-way bit-exact `--vision` (`32`-layer BF16 ViT, SHA `eea4f2dc0642b08c`) + DSML parallel tool calling verification across all four profiles.

### 2-Mac Expert Parallelism (`EP=2`)

Splits the `384` routed experts (`192` per Mac), halving per-Mac wired residency down to `67.9–108.2 GiB/Mac`, across four supported fabrics:

- **4× Thunderbolt 5 RDMA** (in-bridge or out-of-bridge RoCEv2 GID).
- **Plain TCP over TB5** (`--ep-transport tcp`, zero macOS Recovery mode required).
- **Dual 10GbE Striped** (`--link-topology dual_10gbe_striped`, zero TB5 cables).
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

## 4. Verified Hardware Profiles & Benchmarks (`3` Active Hybrid + `1` Standalone Baseline + Archived Reference Setups)

Every active row links directly to its exported SVG summary card and Roofline-verified JSON receipt (`DeepSeek-V4.1-Flash-1214`, empirical DRAM/wire/DVFS roofline + concurrency scaling + warm-prefix cache bounds validated by [`bench/validate_receipts.py`](../../bench/validate_receipts.py)). All three active hybrid runs use **PCIe Gen5 Async-NVMe Engram** (`1.86–2.53 GiB` peak host RSS), uncompressed lossless BF16 TCP wire (`AFD_PREFILL_COMPRESS=0`, `64.34 µs` median BF16 echo), and **0 MB macOS swap growth (`0.00 MB` Δswap)**; opt-in **`--vision`** (`32`-layer BF16 ViT, `925.8 MiB` weights / `1.3 GiB` budgeted on GPU 0) + **DSML parallel tool calling** are bundled directly in the standalone baseline and separately verified 4-way bit-exact (`eea4f2dc0642b08c`, `0.546–1.026 s` ViT TTFT) on the same build. For `25G+ TB5 NIC` / `25GbE–100GbE` Mac + Linux fabric tuning, see [High-Speed Fabric Guide](../HIGH_SPEED_FABRIC.md).

> **Certification scope note (`--certified-engine`):** The standalone `512 GB M5 Ultra` baseline passes `bench/validate_receipts.py --certified-engine` with **exit 0 (0 warnings, 0 failures)**. All three hybrid Async-NVMe receipts pass default `validate_receipts.py --check-fingerprints` plus full matched-session `controls["reference"]` (`C=1`, `C=2/4/8/16`, `8K`/`32K` `100%` ON==OFF), native `telemetry_v2`, DVFS, and roofline checks; the paired `controls["resident"]` (`188.8 GiB` `rtx_ram`) replay required by `--certified-engine` for `engram_offload: "nvme"` is not included because the dual-GPU host used here has `183 GiB` host RAM (`< 220 GiB` required for `rtx_ram`).

- **Standalone `512 GB M5 Ultra` Baseline (`hybridafd-dsv41-mac-server`, Metal 4 NAX + Disk-Cached Engram + DSpark-7 + `--vision`):** **93.61 tok/s** C=1 (`code=110.37`, `math=111.25`, `prose=62.36`, vs `51.42 tok/s` live OFF = `1.82×`, `7/7` exact), **107.4 / 106.7 / 134.8 tok/s** (`C=2 / 4 / 8`), **1,362 / 1,544 tok/s** `8K/32K` cold (`0.014s` / `0.031s` warm), `296.42 GiB` Metal (`318.67 GiB` combined phys / `440 GiB` cap, `0.00 MB` Δswap) · [Baseline JSON](../../benchmarks/baselines/standalone_m5ultra_512g_deepseek_v41_flash.json).
  - *HybridAFD speedup vs. Standalone `512 GB M5 Ultra`:* `1× RTX PRO 6000 (K=10) + sim-256G` lifts `C=1` by **`1.20×`** (`112.63` vs `93.61`), `C=8` by **`1.62×`** (`218.5` vs `134.8`, scaling to **`287.1 tok/s`** at `C=16`), and `32K` cold prefill by **`2.54×`** (`3,918` vs `1,544 tok/s`) while fitting on a **`256 GB` Mac**; `2× RTX PRO 6000 (K=22) + 2× sim-96G` lifts `C=1` by **`1.74×`** (`163.20`), `C=8` by **`2.96×`** (`399.2`, scaling to **`508.1 tok/s`** at `C=16`), and `32K` cold prefill by **`8.08×`** (`12,467` vs `1,544 tok/s`).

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
<img src="../assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/fabric.svg" width="100%" alt="2x RTX PRO 6000 + 2x sim-96 GB M5 Ultra 25G+ TB5 NIC + TB5 RDMA cluster fabric"><br>
<strong>2× RTX PRO 6000</strong> (<code>192 GiB</code>, TP=2) + <strong>2× sim-96 GB M5 Ultra</strong> (<code>78G</code> cap, <code>25G+ TB5 NIC + 4× TB5 RDMA</code>)<br>
<em>ConnectX-7 ↔ ConnectX-6 Dx TB5 (MTU 2034, <code>64.34 µs</code> echo) + 4× TB5 RDMA EP=2 · <code>61.2 GiB</code>/Mac (<code>&lt;= 78 GiB</code> cap) · Async-NVMe Engram (<code>2.54 GiB</code> RSS)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=22</code> (22/18) · <strong>GPU VRAM:</strong> <code>93.28 + 93.09 GiB</code> (<code>131K</code> ctx; opt-in <code>--vision</code> adds <code>+0.95 GiB</code> weights / <code>1.3 GiB</code> budgeted on GPU 0)</li>
<li><strong>C=1 Decode:</strong> <strong>163.20 tok/s</strong> (<code>code=211.2</code>, <code>math=191.9</code>, <code>prose=94.7</code>; <code>68.43</code> OFF, <strong>2.38×</strong>, <code>7/7</code> exact)</li>
<li><strong>C=2 / 4 / 8 / 16 (wall):</strong> 235.1 / 298.1 / 399.2 / <strong>508.1 tok/s</strong> (<code>512.3</code> decode-span, <code>256</code> tok/slot)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>8,814</strong> / <strong>12,467 tok/s</strong> (<code>0.011s</code> / <code>0.035s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-2-rtx-pro-6000-2-sim-96g-ultra-25g-tb5-nic-tb5-rdma/card.svg" width="400" alt="2x RTX PRO 6000 + 2x sim-96 GB M5 Ultra 25G+ TB5 NIC + TB5 RDMA card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-1-rtx-pro-6000-sim-256g-ultra-tp-1-k-10/fabric.svg" width="100%" alt="1x RTX PRO 6000 + sim-256 GB M5 Ultra cluster fabric"><br>
<strong>1× RTX PRO 6000</strong> (<code>96 GiB</code>, TP=1) + <strong>sim-256 GB M5 Ultra</strong> (<code>215G</code> cap, <code>25G+ TB5 NIC</code>)<br>
<em>ConnectX-7 ↔ ConnectX-6 Dx TB5 (MTU 2034, <code>64.34 µs</code> echo) · <code>202.2 GiB</code> Mac (<code>&lt;= 215 GiB</code> cap) · Async-NVMe Engram (<code>1.85 GiB</code> RSS)</em> · <a href="../../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=10</code> (10/30) · <strong>GPU VRAM:</strong> <code>93.86 GiB</code> (<code>131K</code> ctx)</li>
<li><strong>C=1 Decode:</strong> <strong>112.63 tok/s</strong> (<code>code=133.2</code>, <code>math=136.7</code>, <code>prose=70.2</code>; <code>50.74</code> OFF, <strong>2.22×</strong>, <code>7/7</code> exact)</li>
<li><strong>C=2 / 4 / 8 / 16 (wall):</strong> 152.3 / 186.9 / 218.5 / <strong>287.1 tok/s</strong> (<code>288.7</code> decode-span, <code>256</code> tok/slot)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>3,250</strong> / <strong>3,918 tok/s</strong> (<code>0.014s</code> / <code>0.035s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-1-rtx-pro-6000-sim-256g-ultra-tp-1-k-10/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-1-rtx-pro-6000-sim-256g-ultra-tp-1-k-10/card.svg" width="400" alt="1x RTX PRO 6000 + sim-256 GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/fabric.svg" width="100%" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra cluster fabric"><br>
<strong>SIM 1× RTX 5090</strong> (<code>31.8 GiB</code> CAP, TP=1) + <strong>512 GB M5 Ultra</strong><br>
<em>ConnectX-7 ↔ ConnectX-6 Dx TB5 (MTU 2034, <code>64.34 µs</code> echo) · <code>269.5 GiB</code> Mac · Async-NVMe Engram (<code>1.86 GiB</code> RSS)</em> · <a href="../../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=0</code> (0/40) · <strong>GPU VRAM:</strong> <code>23.87 GiB</code> (<code>64K</code> ctx; opt-in <code>--vision</code> adds <code>+0.95 GiB</code> weights / <code>1.3 GiB</code> budgeted)</li>
<li><strong>C=1 Decode:</strong> <strong>92.97 tok/s</strong> (<code>code=106.2</code>, <code>math=111.7</code>, <code>prose=58.5</code>; <code>40.83</code> OFF, <strong>2.28×</strong>, <code>7/7</code> exact)</li>
<li><strong>C=2 / 4 / 8 / 16 (wall):</strong> 117.9 / 149.8 / 169.9 / <strong>198.4 tok/s</strong> (<code>199.3</code> decode-span, <code>256</code> tok/slot)</li>
<li><strong>8K / 32K Prefill:</strong> <strong>2,076</strong> / <strong>2,512 tok/s</strong> (<code>0.012s</code> / <code>0.049s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg"><img src="../assets/cards/deepseek-v4-1-flash-sim-5090-31-8g-512g-ultra-tp-1-k-0/card.svg" width="400" alt="SIM 1x RTX 5090 + 512 GB M5 Ultra card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<strong>Standalone 512 GB M5 Ultra</strong> (<code>--standalone</code>, Metal 4 NAX + Disk-Cached Engram + <code>--vision</code>)<br>
<em>Single-host Apple Silicon baseline (<code>hybridafd-dsv41-mac-server</code>) · <code>296.42 GiB</code> wired Metal (<code>318.67 GiB</code> combined / <code>440 GiB</code> cap, <code>0.00 MB</code> Δswap)</em> · <a href="../../benchmarks/baselines/standalone_m5ultra_512g_deepseek_v41_flash.json">Baseline JSON</a>
<ul>
<li><strong>Split:</strong> Solo <code>40L</code> local · <strong>Context:</strong> <code>40K</code> × <code>8</code> slots · <strong>Multimodal:</strong> <code>--vision</code> (<code>eea4f2dc0642b08c</code>) + <code>4/4</code> DSML tools</li>
<li><strong>C=1 Decode:</strong> <strong>93.61 tok/s</strong> (<code>code=110.4</code>, <code>math=111.3</code>, <code>prose=62.4</code>; <code>51.42</code> OFF, <strong>1.82×</strong>, <code>7/7</code> exact)</li>
<li><strong>C=2 / 4 / 8 (wall):</strong> 107.4 / 106.7 / <strong>134.8 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> <strong>1,362</strong> / <strong>1,544 tok/s</strong> (<code>0.014s</code> / <code>0.031s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="../assets/cards/standalone-m5ultra-512g-deepseek-v41-flash/card.svg"><img src="../assets/cards/standalone-m5ultra-512g-deepseek-v41-flash/card.svg" width="400" alt="Standalone 512 GB M5 Ultra DeepSeek-V4.1-Flash-1214 card"></a></td>
</tr>
<tr>
<td width="58%" valign="top">
<img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/fabric.svg" width="100%" alt="2x DGX Spark + 128 GB M5 Max cluster fabric"><br>
<strong>2× DGX Spark GB10</strong> (<code>243.4 GiB</code>, 400G RoCEv2 TP=2) + <strong>128 GB M5 Max</strong> (archived <code>v0.2.2</code>)<br>
<em>2.5GbE · <code>101.4 GiB</code> Mac (OOM+OOM unlock) · Async-NVMe Engram</em> · <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json">Receipt JSON</a>
<ul>
<li><strong>Split:</strong> <code>K=25</code> (25/15) · <strong>GPU Unified:</strong> <code>115.59 + 116.04 GiB</code> (<code><= 117.69 GiB</code>/rank)</li>
<li><strong>C=1 Decode:</strong> <strong>37.11 tok/s</strong> (<code>15.97</code> OFF, <code>8/8</code> exact)</li>
<li><strong>C=2 / 4 / 8:</strong> 50.6 / 53.3 / <strong>65.0 tok/s</strong></li>
<li><strong>8K / 32K Prefill:</strong> 1,410 / <strong>2,080 tok/s</strong> (<code>0.23s</code> / <code>0.27s</code> warm)</li>
</ul>
</td>
<td width="42%" align="right" valign="middle"><a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-128g-m5-max/card.svg" width="400" alt="2x DGX Spark + 128 GB M5 Max card"></a></td>
</tr>
</tbody>
</table>

*Methodology note: `1× RTX PRO 6000` `K=10` ran with a hard worker-enforced `215.0 GiB` wired cap (`202.24 GiB` active `L10..39` slice, 0 MB macOS swap growth / `0.00 MB` Δswap) on `512 GB M5 Ultra` hardware sharing the identical `1,228 GB/s` bus. `SIM 1× RTX 5090` enforces a hard `31.8 GiB` VRAM cap on Blackwell GB202 hardware (`23.87 GiB` text-only peak VRAM at `max_slots=16`; opt-in `--vision` adds `+0.95 GiB` on GPU 0). `2× RTX PRO 6000 + 2× sim-96 GB M5 Ultra` enforces `TF_AFD_METAL_LIMIT_GIB=78` on both Mac EP ranks (`61.16 GiB`/Mac <= `78.0 GiB` cap, `0.00 MB` Δswap, identical `1,228 GB/s` M5 Ultra bus). `128 GB M5 Max` and `2× DGX Spark GB10` are native hardware.*

---

## 4b. Interconnect Scaling Ladder (`1GbE` → `2.5GbE` → `10GbE` → `25G+ TB5 NIC`)

Controlled 4-point interconnect scaling sweep holding the entire rig, split, and prompt suite constant: **`2× RTX PRO 6000 Max-Q` (`192 GiB`, TP=2, `186.11 GiB` peak VRAM) + `1× sim-256 GB M5 Ultra` (`215 GiB` hard wired cap, `124.44 GiB` wired, `EP=1` single Mac)** at **`K=22`**, **Async-NVMe Engram** (`1.59 GiB` C=1 / `2.66–2.83 GiB` peak host RSS), lossless BF16 TCP wire (`AFD_PREFILL_COMPRESS=0`), balanced `256`-token concurrency (`agg_method: "wall"`), **`0.00 MB` Δswap**, and **`8/8` SHA-256 bit-exact parity** (live DSpark-7 ON vs live `--no-drafts` OFF) + **`2/2` `8K`/`32K` cold==warm bit-exact parity** on every rung.

| Card | Link (PHY) | `C=1` DSpark-7 ON (`OFF`, gain) | Rewrite (`512`t) | `C=2 / 4 / 8 / 16` (`256`t wall) | `8K` Cold (`8.6K` tok) | `32K` Cold (`34.2K` tok) | `32K` Warm TTFT | Receipt |
|---|---|---:|---:|---|---:|---:|---:|---|
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-1gbe/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-1gbe/card.svg" width="175" alt="2x RTX PRO 6000 + sim-256 GB M5 Ultra 1GbE"></a> | **`1GbE`** (`1000Mb/s` PHY, MTU `1500`) | **102.05 tok/s** (`46.06`, `2.22×`) | `138.84 tok/s` | `106.0` / `122.6` / `120.9` / **156.8 tok/s** | `1,792 tok/s` (`4.79s`) | `5,248 tok/s` (`6.52s`) | `0.066s` | [`1gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_1gbe.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-2-5gbe/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-2-5gbe/card.svg" width="175" alt="2x RTX PRO 6000 + sim-256 GB M5 Ultra 2.5GbE"></a> | **`2.5GbE`** (`2500Mb/s` PHY, MTU `1500`) | **119.43 tok/s** (`50.87`, `2.35×`) | `188.88 tok/s` | `149.0` / `192.8` / `189.9` / **258.6 tok/s** | `3,131 tok/s` (`2.74s`) | `7,512 tok/s` (`4.56s`) | `0.070s` | [`2p5gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_2p5gbe.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-10gbe/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-10gbe/card.svg" width="175" alt="2x RTX PRO 6000 + sim-256 GB M5 Ultra 10GbE"></a> | **`10GbE`** (`10000Mb/s` PHY, MTU `1500`) | **130.51 tok/s** (`59.58`, `2.19×`) | `214.22 tok/s` | `169.7` / `220.2` / `228.0` / **297.2 tok/s** | `4,490 tok/s` (`1.91s`) | `8,199 tok/s` (`4.17s`) | `0.065s` | [`10gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_10gbe.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-25g-tb5-nic/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.2.2/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-sim-256g-ultra-25g-tb5-nic/card.svg" width="175" alt="2x RTX PRO 6000 + sim-256 GB M5 Ultra 25G+ TB5 NIC"></a> | **`25G+ TB5 NIC`** (ConnectX-5 TB5 PCIe, MTU `2034`) | **138.00 tok/s** (`59.01`, `2.34×`) | `226.64 tok/s` | `191.6` / `234.4` / `237.7` / **303.5 tok/s** | **7,248 tok/s** (`1.19s`) | **11,389 tok/s** (`3.01s`) | `0.066s` | [`tb5nic.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_tb5nic.json) |

*Scaling notes & disclosure: `1GbE`, `2.5GbE`, and `10GbE` all ran over the same LAN switch (`enp74s0` ↔ switch ↔ Mac Studio `en0` `10Gbase-T`, MTU `1500`, zero cabling swap), with `1GbE` and `2.5GbE` negotiated at the physical NIC layer via `ethtool` on the Linux Aquantia `atlantic` `enp74s0` port (`1000Mb/s` and `2500Mb/s` full-duplex; all RTX ↔ Mac packets traverse the `enp74s0` PHY bottleneck, zero software `tc` shaping). `25G+ TB5 NIC` ran direct over ConnectX-5 (`MTU 2034`, `~21–28.5 Gb/s` TCP). Single-stream `C=1` decode reaches **102.05 tok/s** on `1GbE` (`74%` of `25G+ TB5 NIC`), while `2.5GbE` lifts `C=16` by **`+64.9%`** (`156.8` → `258.6 tok/s`) and `25G+ TB5 NIC` cuts cold `8K`/`32K` TTFT by **`4.0×` / `2.2×`** (`4.79s` → `1.19s`, `6.52s` → `3.01s`). Warm `32K` stays flat at `0.065–0.070s` across all four links. Mac residency ran on a `512 GB M5 Ultra` with a hard `--simulate-256gb-studio` (`215.0 GiB`) wired cap (`124.44 GiB` active, identical `1,228 GB/s` bus).*

---

## 4c. Additional Measured Topologies (`v0.1.0` Historical Reference)

> [!NOTE]
> These additional topologies were measured on **`v0.1.0`** and are kept as archived historical reference (Section 4 above holds the active `DeepSeek-V4.1-Flash-1214` receipts). Across the freshly verified setups, throughput improved **`+8%` to `+24%`** at `C=1` over earlier `v0.1.0`-era baselines thanks to Metal 4 NAX and CUDA Blackwell kernel refinements.

| Card | Rig & Interconnect | Split & Engram | `C=1` (`v0.1.0` mixed) | Peak Batch | `32K` Cold / Warm | GPU / Mac Peak | `v0.1.0` Receipt |
|---|---|---|---:|---:|---:|---|---|
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-dual-10gbe-nvme/card.svg" width="175" alt="2x RTX PRO 6000 + 2x 96GB M5 Ultra Dual 10GbE NVMe"></a> | **2× RTX PRO 6000 + 2× 96+ GB M5 Ultra** *(Dual 10GbE Striped, zero TB5)* | `K=20`, Async-NVMe | `130.82 tok/s` | `266.61` (`C=16`) | `9,658 tok/s` / `0.19s` | `173.3 GiB` / `67.9 GiB`/Mac | [`2mac_dual10gbe_nvme.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_nvme.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-dual-10gbe/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-dual-10gbe/card.svg" width="175" alt="2x RTX PRO 6000 + 2x 512GB M5 Ultra Dual 10GbE"></a> | **2× RTX PRO 6000 + 2× 512 GB M5 Ultra** *(Dual 10GbE Striped, zero TB5)* | `K=20`, RTX RAM | `130.57 tok/s` | `262.48` (`C=16`) | `9,778 tok/s` / `0.19s` | `173.3 GiB` / `67.9 GiB`/Mac | [`2mac_dual10gbe_dspark7.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_2mac_dual10gbe_dspark7.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-tcp-nvme/card.svg" width="175" alt="2x RTX PRO 6000 + 2x 96GB M5 Ultra TB5 Plain TCP NVMe"></a> | **2× RTX PRO 6000 + 2× 96+ GB M5 Ultra** *(TB5 Plain TCP, zero `rdma_ctl`)* | `K=20`, Async-NVMe | `124.32 tok/s` | `260.13` (`C=16`) | `10,267 tok/s` / `0.19s` | `173.3 GiB` / `67.9 GiB`/Mac | [`2mac_tb5_tcp_nvme.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_tcp_nvme.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-2-512g-ultra-tb5-rdma-v2/card.svg" width="175" alt="2x RTX PRO 6000 + 2x 512GB M5 Ultra TB5 RDMA v2"></a> | **2× RTX PRO 6000 + 2× 512 GB M5 Ultra** *(4× TB5 RDMA, RTX-RAM Engram)* | `K=20`, RTX RAM | `134.42 tok/s` | `256.97` (`C=16`) | `10,698 tok/s` / `0.19s` | `173.3 GiB` / `67.9 GiB`/Mac | [`2mac_tb5_rdma_v2.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_v2.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-2-96-gb-ultra-tb5-rdma-nvme/card.svg" width="175" alt="2x RTX PRO 6000 + 2x 96GB M5 Ultra TB5 RDMA NVMe"></a> | **2× RTX PRO 6000 + 2× 96+ GB M5 Ultra** *(4× TB5 RDMA, `K=20` NVMe)* | `K=20`, Async-NVMe | `133.59 tok/s` | `250.40` (`C=16`) | `10,459 tok/s` / `0.20s` | `173.3 GiB` / `67.9 GiB`/Mac | [`2mac_tb5_rdma_nvme.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_2mac_tb5_rdma_nvme.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-512g-ultra-dspark-7/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-max-q-512g-ultra-dspark-7/card.svg" width="175" alt="2x RTX PRO 6000 + 1x 256GB M5 Ultra RTX RAM"></a> | **2× RTX PRO 6000 + 1× 256+ GB M5 Ultra** *(10GbE, RTX-RAM Engram)* | `K=20`, RTX RAM | `126.26 tok/s` | `234.13` (`C=16`) | `10,492 tok/s` / `0.19s` | `173.3 GiB` / `138.2 GiB` Mac | [`1mac_dspark7.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_1mac_dspark7.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-rtx-6000-256-gb-ultra-nvme/card.svg" width="175" alt="2x RTX PRO 6000 + 1x 256GB M5 Ultra Async-NVMe"></a> | **2× RTX PRO 6000 + 1× 256+ GB M5 Ultra** *(10GbE, Async-NVMe Engram)* | `K=20`, Async-NVMe | `124.80 tok/s` | `233.44` (`C=16`) | `10,115 tok/s` / `0.19s` | `173.3 GiB` / `138.2 GiB` Mac | [`nvme_engram.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_deepseek_v41_flash_nvme_engram.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-sim-256g-ultra-v2/card.svg" width="175" alt="2x DGX Spark GB10 + sim-256GB M5 Ultra"></a> | **2× DGX Spark GB10 + sim-256 GB M5 Ultra** *(400G RoCEv2 + 2.5GbE)* | `K=20`, Async-NVMe | `40.16 tok/s` | `68.77` (`C=8`) | `2,335 tok/s` / `0.24s` | `187.8 GiB` / `138.2 GiB` Mac | [`2spark_256g_v2.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_2spark_256g_deepseek_v41_flash_v2.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-96g-ultra-tb5-rdma/card.svg" width="175" alt="2x DGX Spark GB10 + 2x sim-96GB M5 Ultra TB5 RDMA"></a> | **2× DGX Spark GB10 + 2× sim-96 GB M5 Ultra** *(4× TB5 RDMA EP=2)* | `K=20`, Async-NVMe | `41.10 tok/s` | `69.70` (`C=8`) | `2,410 tok/s` / `0.24s` | `184.3 GiB` / `67.9 GiB`/Mac | [`2spark_2x96g_tb5_v2.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_2spark_2x96g_tb5_rdma_deepseek_v41_flash_v2.json) |
| <a href="https://github.com/swbiggart/HybridAFD/blob/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-256g-ultra-tb5-rdma/card.svg"><img src="https://raw.githubusercontent.com/swbiggart/HybridAFD/v0.1.0/docs/assets/cards/deepseek-v4-1-flash-2-dgx-spark-2-sim-256g-ultra-tb5-rdma/card.svg" width="175" alt="2x DGX Spark GB10 + 2x sim-256GB M5 Ultra TB5 RDMA"></a> | **2× DGX Spark GB10 + 2× sim-256 GB M5 Ultra** *(4× TB5 RDMA EP=2, `131K`)* | `K=8`, Async-NVMe | `39.63 tok/s` | `65.79` (`C=8`) | `703 tok/s` / `0.25s` | `105.8 GiB` / `108.2 GiB`/Mac | [`2spark_2x256g_tb5_v2.json`](https://github.com/swbiggart/HybridAFD/blob/v0.1.0/benchmarks/receipts/workstation_2spark_2x256g_tb5_rdma_deepseek_v41_flash_v2.json) |

*Also explored in `v0.1.0`-era lab runs: `SIM 1× RTX 5090 (K=0)` paired with `2× sim-256 GB M5 Ultra` (`EP=2`, `135.1 GiB`/Mac) — reaching `85.0 tok/s` `C=1` / `148.2 tok/s` `C=8` over `4× TB5 RDMA`, and `79.1 tok/s` `C=1` / `152.1 tok/s` `C=8` over Dual 10GbE Striped.*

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

*(Verified `v0.2.0` TB5 RDMA setup measures **`142.08 tok/s`** C=1 / **`213.75 tok/s`** 512-token rewrite / **`284.07 tok/s`** C=16 / **`11,470 tok/s`** 32K prefill at `K=22` and `61.2 GiB`/Mac. For plain TCP over TB5 without macOS Recovery `rdma_ctl`, pass `--ep-transport tcp` on both Mac ranks — see [`docs/HARDWARE_AND_NETWORKING.md`](../HARDWARE_AND_NETWORKING.md).)*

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

Every active receipt verifies **SHA-256 bit-exact greedy parity** between **Adaptive DSpark-7** and **undrafted decode** on the same HybridAFD engine and `K` split (`7/7` C=1 prompts + identical-request `8K`/`32K` `cold == warm == undrafted`, lossless BF16 TCP wire, 0 MB macOS swap growth / `0.00 MB` Δswap). Opt-in `--vision` (`32`-layer BF16 ViT, `vision_4quad` SHA `eea4f2dc0642b08c`) and `4/4` DSML parallel tool calling are bundled directly in the standalone `512 GB M5 Ultra` baseline and separately verified 4-way bit-exact across all three split profiles on the same build:

| Profile | Receipt | `parity.matched` | `cold == warm` Prefix Cache | Kernel Fingerprint |
|---|---|---:|---:|---|
| 2× RTX PRO 6000 + 2× sim-96 GB M5 Ultra (`25G+ TB5 NIC + 4× TB5 RDMA`, Async-NVMe, text-only) | [`2mac_100gbe_tb5_rdma.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_2mac_100gbe_tb5_rdma.json) | `7/7` (C=1) + `C=2..16` | **Exact** (`8K` + `32K`) | `2d689f8ec27eddd2` |
| 1× RTX PRO 6000 (TP=1, K=10) + sim-256 GB M5 Ultra (`215 GiB` cap, `25G+ TB5 NIC`, Async-NVMe, text-only) | [`1x6000_tp1.json`](../../benchmarks/receipts/workstation_deepseek_v41_flash_1x6000_tp1.json) | `7/7` (C=1) + `C=2..16` | **Exact** (`8K` + `32K`) | `2d689f8ec27eddd2` |
| SIM 1× RTX 5090 (31.8G CAP, K=0) + 512 GB M5 Ultra (`25G+ TB5 NIC`, Async-NVMe, text-only) | [`sim5090_tp1.json`](../../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json) | `7/7` (C=1) + `C=2..16` | **Exact** (`8K` + `32K`) | `2d689f8ec27eddd2` |
| Standalone 512 GB M5 Ultra (`hybridafd-dsv41-mac-server`, Disk-Cached Engram, `--vision`) | [`standalone_m5ultra_512g.json`](../../benchmarks/baselines/standalone_m5ultra_512g_deepseek_v41_flash.json) | `7/7` (C=1) + `C=2..8` | **Exact** (`8K` + `32K`) | `e1bf8f778be99151` |
| 2× DGX Spark + 128 GB M5 Max (K=25, archived `v0.2.2`) | [`2spark_128g_m5max_v2.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_2spark_128g_m5max_deepseek_v41_flash_v2.json) | `8/8` (`7` C=1 + rewrite) | **Exact** (`8K` + `32K`) | `29a57aac0937fd21` |
| 2× RTX PRO 6000 + sim-256 GB M5 Ultra (25G+ TB5 NIC, K=22, EP=1) | [`2x6000_1mac256_tb5nic.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_tb5nic.json) | `8/8` (`7` C=1 + rewrite) | **Exact** (`8K` + `32K`) | `86a09ebe94684748` |
| 2× RTX PRO 6000 + sim-256 GB M5 Ultra (10GbE, K=22, EP=1) | [`2x6000_1mac256_10gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_10gbe.json) | `8/8` (`7` C=1 + rewrite) | **Exact** (`8K` + `32K`) | `86a09ebe94684748` |
| 2× RTX PRO 6000 + sim-256 GB M5 Ultra (2.5GbE, K=22, EP=1) | [`2x6000_1mac256_2p5gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_2p5gbe.json) | `8/8` (`7` C=1 + rewrite) | **Exact** (`8K` + `32K`) | `86a09ebe94684748` |
| 2× RTX PRO 6000 + sim-256 GB M5 Ultra (1GbE, K=22, EP=1) | [`2x6000_1mac256_1gbe.json`](https://github.com/swbiggart/HybridAFD/blob/v0.2.2/benchmarks/receipts/workstation_deepseek_v41_flash_2x6000_1mac256_1gbe.json) | `8/8` (`7` C=1 + rewrite) | **Exact** (`8K` + `32K`) | `86a09ebe94684748` |

> **Arithmetic & Cross-Topology Caveat:** Because NVIDIA CUDA and Apple Silicon Metal execute floating-point FMA and reduction operations in different orders, HybridAFD is **not** bit-identical to an all-CUDA or all-Metal single-machine run, and changing `--local-layers` (`K`), `TP=1` vs. `TP=2`, or re-tuned batch-invariant CUDA schedules (`sm_120_mxfp4.json`, which shifted `TP=1` greedy numerics in `v0.1.0` while maintaining live-verified `--no-drafts` `dspark_calls=0` `8/8` bit-exact parity at `2.27×` on `1× RTX PRO 6000` and `2.20×` on `SIM 1× RTX 5090`) can shift greedy argmax on near-tie logits.
