// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash vision & feature-flag C ABI extensions (scoped strictly to deepseek_v41).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Feature bitflags carried in AfdConfig.use_dspark (preserves 112-byte ABI across all coordinators).
#define AFD_CFG_FLAG_DSPARK         (1u << 0)
#define AFD_CFG_FLAG_VISION         (1u << 1)

typedef struct AfdImageIn {
    uint32_t     at;       // start token position in prompt ids
    uint32_t     tokens;   // span token count: lh * (lw + 1) + 2
    uint32_t     gh;       // ViT patch grid height
    uint32_t     gw;       // ViT patch grid width
    const float* pixels;   // [gh * gw * 3 * 14 * 14] bf16-exact f32 patches
} AfdImageIn;

// Prefill a multimodal prompt with `n_images` prepared ViT image spans into `slot_id`.
// Prefix caching stops strictly before the first image span; image rows use `ffn.gate.bias_vl`.
int afd_prefill_vision(
    void* handle,
    uint32_t slot_id,
    const uint32_t* ids,
    uint32_t total_len,
    const AfdImageIn* images,
    uint32_t n_images,
    uint32_t* out_resumed_len,
    uint32_t* out_taps_rows,
    float* out_last_logits);

// Returns 1 if the 32-layer BF16 ViT (`model-vision.safetensors`) is loaded, 0 otherwise.
int afd_has_vision(void* handle);

#ifdef __cplusplus
}
#endif
