# Third-Party Notices & Attributions

HybridAFD is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)).

This project builds directly on upstream open-source software and draws architectural, algorithmic, and benchmarking inspiration from the research works and projects listed below.

---

## Upstream Software Dependencies

### TensorFold
- **Upstream:** https://github.com/ashhart/TensorFold (pinned at `v1.3.8`, commit `fb00ac31e`)
- **License:** Apache License 2.0
- **Usage:** Included as a pinned git submodule (`third_party/tensorfold`, verified against `third_party/TENSORFOLD_PIN`) providing the native Zig + Metal 4 / NAX host runtime, OpenAI-compatible HTTP server, continuous-batching lane scheduler, `DeepSeek-V4.1` exact CED suffix-cone math (`ced.zig`), DSpark speculative drafting, and Apple Silicon Metal 4.1 kernels. HybridAFD applies its extensions cleanly at build time via `patches/0001-tensorfold-afd-core.patch` without modifying upstream history.

### XGrammar (Optional Structured Output / Strict Tool-Call Runtime)
- **Upstream:** https://github.com/mlc-ai/xgrammar (pinned at tag `v0.2.8`)
- **License:** Apache License 2.0
- **Usage:** Optional structured-output grammar runtime supported by upstream TensorFold (`docker/Dockerfile` builds the CUDA coordinator stack on top of pinned TensorFold) for constrained JSON output (`response_format`) and strict `tool_choice: "required"` enforcement.

---

## Architectural, Systems & Research Inspirations

### CuteAFD
- **Upstream:** https://github.com/tpurtell/cuteafd
- **Attribution:** Direct inspiration for applying Attention–FFN Disaggregation (AFD) to heterogeneous local workstation deployments (NVIDIA RTX attention coordinator + disaggregated MoE workers), prefix-local expert placement, role-sliced checkpoint workflows, and benchmark card / console UX. HybridAFD is an independent clean-room implementation targeting heterogeneous NVIDIA RTX CUDA + Apple Silicon Metal 4 over standard 10 GbE / 2.5 GbE Ethernet.

### MegaScale-Infer
- **Paper:** Ruidong Zhu, Ziheng Jiang, Chao Jin, et al. (ByteDance Seed & Peking University), *"MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism"*, https://arxiv.org/abs/2504.02263
- **Attribution:** Foundational blueprint for Attention–FFN Disaggregation (AFD) and **2-microbatch ping-pong pipeline parallelism** to overlap attention computation, network dispatch/combine, and disaggregated MoE expert execution.

### Step-3 & StepMesh
- **Paper:** StepFun, *"Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding"*, https://arxiv.org/abs/2507.19427
- **Repositories:** https://github.com/stepfun-ai/StepMesh · https://github.com/stepfun-ai/Step3
- **Attribution:** Inspiration for sub-millisecond bipartite AFD communication design and model-system co-design under tight per-layer interconnect latency budgets.

### DeepSeek-V4.1-Flash-1017
- **Model:** DeepSeek AI, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
- **Attribution:** Official `FP8` + `MXFP4` + `Engram` model architecture whose natural Layer 20 CED encoder/decoder split (`L0..19` encoder + `L1`/`L14` Engram vs. `L20..39` decoder + `2,668`-row exact suffix cone + `L37..39` DSpark/MTP) enables CED-Aware HybridAFD across heterogeneous NVIDIA Blackwell CUDA + Apple Silicon Metal 4 workstations.

### Ciru Inference Lab / Pico
- **Report:** Ciru Inference Lab, *"2× M5 Ultra Mac Studio vs. 4× DGX Spark with Pico"*, https://llm.ciru.ai/research/deepseek-v41-flash-pico/
- **Attribution:** Inspiration for bounded-replay prefill analysis (§3.2.2) and comparative Apple M5 Ultra vs. NVIDIA Blackwell benchmarking methodology.

### mlx-serve PR #1256
- **Pull Request:** https://github.com/ddalcu/mlx-serve/pull/1256
- **Attribution:** Inspiration for macOS / Apple Silicon long-context memory-management discipline (byte-bounded Metal prompt-pass reserve guards preventing XNU allocator churn and swap) and strict separation of default lossless BF16 wire execution vs. opt-in lossy wire modes.
