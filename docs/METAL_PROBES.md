# Metal timing after idle gaps

The probe runs one expert kernel pair at batch size one. It measures how quickly the GPU responds after a 20 ms pause in requests. A value of 1.35× means 35% more kernel time than the active control. Model throughput also depends on scheduling, communication, and other kernels, so this ratio cannot predict the change in tokens per second.

The worker uses its default clock guard (two-deep pipelined 1024×1024 guard on Ultra GPUs; 512×512 / 50 µs periodic guard on Max and Pro GPUs). Each run has two blocks of 50 guarded gaps, separated by two unguarded blocks. The pulse columns show the median duration of one guard dispatch in each guarded block, in microseconds. The first and last columns compare each guarded block with its active controls. The pooled result uses the same calculation across all 100 guarded gaps.

| Shape | Mac | Format | Attempt | First | Last | Pooled | Pulse, first | Pulse, last |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4.1 | M5 Ultra | MXFP4 | Initial | 1.006× | 1.038× | 1.017× | 96.5 | 96.4 |
| Ergo | M5 Ultra | MXFP4 | Initial | 1.006× | 1.007× | 1.006× | 96.5 | 96.5 |
| GLM-5.3-Flash | M5 Ultra | FP8 | Initial | 1.011× | 1.016× | 1.013× | 96.5 | 96.5 |
| Hy4-flash | M5 Max | FP8 | Initial | 1.211× | 1.196× | 1.204× | 50.3 | 50.2 |
| Hy4-flash | M5 Ultra | FP8 | Initial | 1.017× | 1.016× | 1.017× | 96.5 | 96.5 |
| Inkling 2 Mini | M5 Ultra | NVFP4 | Initial | 1.006× | 0.997× | 1.001× | 96.5 | 96.5 |
| Inkling 2 Small | M5 Ultra | NVFP4 | Initial | 1.009× | 1.005× | 1.007× | 96.5 | 96.5 |
| MiniMax M3 | M5 Ultra | NVFP4 | Initial | 1.005× | 1.009× | 1.007× | 96.5 | 96.5 |
| Nemotron 3 Super | M5 Ultra | NVFP4 | Initial | 1.009× | 1.011× | 1.011× | 96.5 | 96.5 |
| Qwen4 35B | M4 Pro | FP8 | Initial | 1.010× | 1.010× | 1.010× | 96.8 | 96.7 |
| Qwen4 35B | M5 Ultra | BF16 | Initial | 1.006× | 1.102× | 1.048× | 96.5 | 96.4 |
| Qwen4 35B | M5 Ultra | FP8 | Initial | 1.044× | 1.068× | 1.060× | 96.4 | 96.4 |

## Interpreting the results

A pooled result or guarded block ratio above 1.35× triggers investigation. Across all 12 sealed Metal probes covering the 19 hybrid receipts, every pooled ratio (1.001×–1.204×) and every individual guarded block (0.997×–1.211×) remained below the 1.35× threshold, so no repeat probes were required.

All attempts had zero ULP error on the paired Metal math check at batch sizes 1, 2, 4, 8, and 16. The measurements use synthetic weights. The separate serving runs cover output parity on model requests.

## Calculation

Compute the median kernel time for each series. Divide the first post-gap time by the smaller of the immediate hot time and the active control time. Divide the replay time by its own active control time. Report the larger of these two ratios. For each gap, divide the guard's accumulated GPU time by its dispatch count before taking the median pulse duration.
