#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_e3_mat_desc;

typedef struct {
    int width, heads, kv_heads, head_dim, ff, draft_vocab, target_vocab, max_pos;
    int aux_layer[3];
    uint32_t flags;
    float eps, rope_theta, rope_mscale, embed_scale;
    const float *input_norm;
    const float *l0_in_norm;
    const float *l0_hidden_norm;
    const float *l0_post_norm;
    const float *norm;
    const int32_t *d2t;
    al_e3_mat_desc fc;
    al_e3_mat_desc qkv;
    al_e3_mat_desc o;
    al_e3_mat_desc gate_up;
    al_e3_mat_desc down;
    al_e3_mat_desc lm_head;
} al_e3_desc;

typedef struct {
    int total_emitted;
    int verify_steps;
    int draft_proposed;
    int draft_accepted;
} al_e3_stats;

#ifdef __cplusplus
}
#endif
