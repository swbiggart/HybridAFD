# Benchmark findings for v0.4.1

The table below each profile records measurements that triggered review. The first run remains the published result. Follow-up measurements help explain the difference.

Throughput is in tokens per second, time to first token is in seconds and memory is in GiB. A positive percentage is a slowdown or an increase in memory use.

## [standalone_m5max_128g_qwen4_fp8](../benchmarks/baselines/standalone_m5max_128g_qwen4_fp8.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| `opt_in_drafter.c1.pooled_tok_s` | 133.65 | 110.98 | +16.96% | 3% |

Recertified on 128 GB M5 Max at 0.00 MB macOS swap; primary MTP-1 C=8 improved +16.5% (150.91 -> 175.81 tok/s) and 32K cold TTFT improved 3.6x (39.66s -> 10.88s), while opt-in DFlash2 C=1 measured 110.98 vs 133.65 tok/s (C=8 147.81 tok/s) under v0.4.0 exact block-8 verification (dflash_max_k=7, 64.50% acceptance across 268 rounds, 7/7 SHA-256 bit-exact).

## [standalone_m5ultra_512g_inkling2_mini_nvfp4](../benchmarks/baselines/standalone_m5ultra_512g_inkling2_mini_nvfp4.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| DRAM efficiency | — | 21.6% | — | Below 50% |
| `primary.memory.metal.mac0.peak_gib` | 19.22 | 25.484 | +32.59% | 3% |

Non-anchor Inkling2-Mini (active_params_b=4.0 NVFP4) is bounded at C=1 (39.22 tok/s undrafted, 61.18 tok/s drafted) by per-layer kernel launch and attention dispatch latency relative to the measured unified memory bandwidth floor; C=8 reaches 155.23 tok/s aggregate.

v0.4.0 records macOS process lifetime physical footprint (ri_lifetime_max_phys_footprint) across the full 8x40K concurrency and context sweep rather than post-run resident weight size, capturing transient KV/scratch headroom (25.48 GiB peak, 0.00 MB swap) while primary C=1 (60.77 -> 61.18 tok/s) and C=8 (152.46 -> 155.23 tok/s) both improved.

## [standalone_m5ultra_512g_qwen4_fp8](../benchmarks/baselines/standalone_m5ultra_512g_qwen4_fp8.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| `opt_in_drafter.c1.pooled_tok_s` | 179.21 | 168.86 | +5.78% | 3% |
| `primary.c1.pooled_tok_s` | 140.02 | 135.42 | +3.29% | 3% |

Opt-in DFlash2 C=8 improved +7.2% (211.34 -> 226.46 tok/s) and 32K cold TTFT improved 4.2x (16.93s -> 4.07s); opt-in DFlash2 C=1 measured 168.86 vs 179.21 tok/s under v0.4.0 exact block-8 verification (dflash_max_k=7, 64.64% acceptance across 268 rounds, 7/7 SHA-256 bit-exact).

Primary MTP-1 C=8 improved +10.1% (206.50 -> 227.30 tok/s), opt-in DFlash2 C=8 improved +7.2% (211.34 -> 226.46 tok/s), and 32K cold TTFT improved 4.2x (16.93s -> 4.07s); primary MTP-1 C=1 measured 135.42 vs 140.02 tok/s (undrafted control 104.28 tok/s, 7/7 SHA-256 bit-exact, 0.00 MB swap).

## [standalone_rtx6000_96g_inkling2_mini_nvfp4](../benchmarks/baselines/standalone_rtx6000_96g_inkling2_mini_nvfp4.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| DRAM efficiency | — | 28.2% | — | Below 50% |

Non-anchor Inkling2-Mini (active_params_b=4.0 NVFP4) is launch-latency bounded at C=1 (74.47 tok/s undrafted, 112.87 tok/s drafted) relative to the measured GDDR7 memory bandwidth floor; C=8 reaches 237.97 tok/s aggregate.

## [minimax_m3_nvfp4_1x6000_maxq_256g](../benchmarks/receipts/minimax_m3_nvfp4_1x6000_maxq_256g.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| `primary.memory.cuda.rtx0.peak_gib` | 89.9 | 92.775 | +3.20% | 3% |
| `primary.memory.cuda.rtx0.peak_gib.gpu0` | 89.9 | 92.775 | +3.20% | 3% |

v0.3.0 reported 89.90 GiB as a component sum (vram_provenance: 78.83 GiB weights + 5.07 GiB KV/stream + 6.00 GiB GPU prompt cache, post-run nvidia-smi 85.08 GiB) with kv_pages_total=730 and peak_active_streams=8; v0.4.0 records 92.78 GiB (+3.20%, <= 95.59 GiB RTX PRO 6000 budget) from 428 continuous per-device peak samples across the full sweep with the same kv_pages_total=730, while primary C=1 improved +32.0% (42.27 -> 55.78 tok/s) and C=8 held at 85.94 vs 87.28 tok/s.

## [qwen4_35b_bf16_1x6000_m5ultra_100gbe](../benchmarks/receipts/qwen4_35b_bf16_1x6000_m5ultra_100gbe.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| `opt_in_drafter.context.8k.warm_ttft_s` | 0.0377 | 0.0409 | +8.49% | 5% |

Primary C=1 improved 150.20 -> 154.91 tok/s, C=8 jumped +16.3% (255.96 -> 297.78 tok/s), opt-in DFlash2 C=1 improved 202.41 -> 212.80 tok/s, and opt-in DFlash2 C=8 improved +14.2% (291.92 -> 333.46 tok/s); 8K warm TTFT moved +3.2 ms absolute (0.0377s -> 0.0409s; 9,290 prompt tokens, 9,280 cached tokens).

## [qwen4_35b_fp8_sim5090_m4pro48](../benchmarks/receipts/qwen4_35b_fp8_sim5090_m4pro48.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| [Worker outside GPU](RPC_TIMING.md) | — | 227.73 µs | — | 180 µs |

Worker non-GPU interval of 227.73 us on 48 GB M4 Pro over 2.5 GbE reflects 2.5 GbE body receive plus M4 Pro single-queue command scheduling with spin disabled; transport (253.59 <= 719.69 us) and combined (481.32 <= 899.69 us) limits both pass.

## [sim5090_deepseek_v41_flash_tp1](../benchmarks/receipts/sim5090_deepseek_v41_flash_tp1.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| [Worker outside GPU](RPC_TIMING.md) | — | 188.39 µs | — | 180 µs |

Worker non-GPU interval of 188.39 us on single-Mac K=0 two-lane staggered ping-pong (avg_inflight_rpcs=1.54, avg_queue_wait_us=167.71 us) reflects sibling-lane Metal queue wait plus non-gated command submit (down from 213.22 us in v0.4.0); transport (136.87 <= 168.26 us) and combined residual (325.27 <= 348.26 us, payload_extra_us=2.96 us) both pass.

## [workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_1xstudio512_k16_100gbe.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| [Worker outside GPU](RPC_TIMING.md) | — | 269.89 µs | — | 180 µs |

Worker non-GPU interval of 269.89 us on single-Mac two-lane staggered ping-pong (avg_inflight_rpcs=1.91, avg_queue_wait_us=258.90 us) includes 103.99 us of verified single-queue GPU-busy sibling overlap; deducting provable overlap lowers combined residual from 433.54 to 329.56 us (limit 392.69 us) while lifting C=1 +9.8% over v0.3.0 (33.49 -> 36.76 tok/s).

## [workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma](../benchmarks/receipts/workstation_ergo_1.1t_2x6000_2xstudio512_k9_1m_tb5_rdma.json)

| Run and measure | Reference | Measured | Change | Review threshold |
| --- | ---: | ---: | ---: | ---: |
| [Worker outside GPU](RPC_TIMING.md) | — | 196.29 µs | — | 180 µs |

Worker non-GPU interval of 196.29 us on dual-Mac EP=2 TB5 RDMA includes rank-0 waiting for rank-1 RDMA all-gather completion inside the measured rank-0 service window; transport (165.15 <= 249.32 us) and combined (361.43 <= 429.32 us) limits pass with zero overlap deduction.
