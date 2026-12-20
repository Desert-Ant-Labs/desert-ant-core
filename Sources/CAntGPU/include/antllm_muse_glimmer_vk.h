#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_mg al_mg;

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    float outer_scale;
} al_mg_mat_desc;

typedef struct {
    int is_global;
    const float *in_norm;
    const float *post_att_norm;
    const float *pre_ff_norm;
    const float *post_ff_norm;
    al_mg_mat_desc qkv;
    al_mg_mat_desc o;
    al_mg_mat_desc gate_up;
    al_mg_mat_desc down;
} al_mg_layer_desc;

typedef struct {
    int is_causal;
    int is_sliding;
    const float *in_norm;
    const float *post_norm;
    const float *q_norm;
    const float *k_norm;
    al_mg_mat_desc q, k, v, o, gate, up, down;
    const float *aconv_base;
    al_mg_mat_desc aconv_proj;
    const float *mconv_base;
    al_mg_mat_desc mconv_proj;
} al_mg_df_layer_desc;

typedef struct {
    int layers, hidden, heads, kv_heads, head_dim, ff, block, n_taps;
    int mask_token, conv_kernel, conv_group, sel_rank, sel_topk, window, vocab, is_dflash2, softcap_mode, input_norm;
    float eps, rope_theta, embed_scale, output_multiplier, softcap;
    const int32_t *taps;
    al_mg_mat_desc fc;
    const float *hidden_norm;
    const float *norm;
    const al_mg_df_layer_desc *layer_descs;
    al_mg_mat_desc sel_proj;
    const void *sel_pred;
    size_t sel_pred_bytes;
    const void *sel_succ;
    size_t sel_succ_bytes;
} al_mg_dflash_desc;

typedef struct {
    int layers, width, vocab, max_ctx, heads, kv_heads, head_dim, rope_dims, ff, slide_window, eos;
    float rms_eps, post_eps, rope_theta, qk_scale, output_multiplier, softcap;
    const float *inv_freq;
    const float *final_norm;
    al_mg_mat_desc embed;
    al_mg_mat_desc head;
    const al_mg_layer_desc *layer_descs;
    const al_mg_dflash_desc *dflash; // NULL if no baked-in DFlash-2
} al_mg_desc;

typedef struct {
    int64_t rounds;
    int64_t drafted;
    int64_t accepted;
} al_mg_spec_stats;

al_mg *al_mg_open(int device_index, const al_mg_desc *desc, int *code, char *err, int errlen);
void al_mg_close(al_mg *m);
void al_mg_reset(al_mg *m);
int al_mg_position(const al_mg *m);
const char *al_mg_device_name(const al_mg *m);
int al_mg_has_dflash(const al_mg *m);
int al_mg_dflash_ready(const al_mg *m);
int al_mg_prefill(al_mg *m, const int32_t *tokens, int count, int use_dflash, int *out_argmax, float *out_logits);
int al_mg_step(al_mg *m, int32_t token, int use_dflash, int *out_argmax, float *out_logits);
int al_mg_dflash_verify(al_mg *m, int32_t anchor, int max_draft, int32_t *out_tokens, int *out_accepted, int *out_drafted);
int al_mg_dflash_commit(al_mg *m, int commit_count);
int al_mg_dflash_round(al_mg *m, int32_t anchor, int max_draft, int32_t *out_tokens, int *out_count, al_mg_spec_stats *stats);

#ifdef __cplusplus
}
#endif
