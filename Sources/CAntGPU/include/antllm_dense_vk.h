#pragma once
#include <stddef.h>
#include <stdint.h>
#include "antllm_eagle3_vk.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_dense al_dense;

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_dense_mat_desc;

typedef struct {
    const float *in_norm;
    const float *ff_norm;
    al_dense_mat_desc qkv;
    al_dense_mat_desc o;
    al_dense_mat_desc gate_up;
    al_dense_mat_desc down;
} al_dense_layer_desc;

typedef struct {
    int layers, width, vocab, max_ctx, heads, kv_heads;
    int head_dim, rope_dims, ff, has_log_attn_scale;
    float eps, rope_mscale, attn_scale_beta, attn_scale_floor;
    const float *inv_freq;
    const float *final_norm;
    al_dense_mat_desc head;
    al_dense_mat_desc embed;
    const al_dense_layer_desc *layer_descs;
} al_dense_desc;

al_dense *al_dense_open(int device_index, const al_dense_desc *desc, int *code, char *err, int errlen);
void al_dense_close(al_dense *d);
void al_dense_reset(al_dense *d);
int al_dense_position(const al_dense *d);
const char *al_dense_device_name(const al_dense *d);
int al_dense_step(al_dense *d, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_dense_prefill_batch(al_dense *d, const float *h_in, int count);

int al_dense_load_eagle3(al_dense *d, const al_e3_desc *desc, char *err, int errlen);
int al_dense_load_eagle3_file(al_dense *d, const char *path, char *err, int errlen);
int al_dense_has_eagle3(const al_dense *d);
int al_dense_eagle3_prefill(al_dense *d, const int32_t *prompt_ids, int count, int *out_first_tok);
int al_dense_eagle3_step(al_dense *d, int anchor_tok, int draft_k, int tree_nodes, int max_depth, int beam_w,
                         int32_t *out_tokens, int *out_count, al_e3_stats *stats);

#ifdef __cplusplus
}
#endif
