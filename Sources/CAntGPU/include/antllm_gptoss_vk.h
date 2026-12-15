#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_gpt al_gpt;

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
    const float *outer_scales;
    int outer_count;
} al_gpt_mat_desc;

typedef struct {
    int is_global;
    const float *in_norm;
    const float *qkv_bias;
    const float *sinks;
    const float *o_bias;
    const float *ff_norm;
    const float *router_bias;
    const float *gate_up_bias;
    const float *down_bias;
    al_gpt_mat_desc qkv;
    al_gpt_mat_desc o;
    al_gpt_mat_desc router;
    al_gpt_mat_desc gate_up;
    al_gpt_mat_desc down;
} al_gpt_layer_desc;

typedef struct {
    int layers, width, vocab, max_ctx, heads, kv_heads;
    int head_dim, ff, experts, top_k, slide_window;
    float eps, swiglu_alpha, swiglu_limit, rope_mscale;
    const float *inv_freq;
    const float *final_norm;
    al_gpt_mat_desc head;
    const al_gpt_layer_desc *layer_descs;
} al_gpt_desc;

al_gpt *al_gpt_open(int device_index, const al_gpt_desc *desc, int *code, char *err, int errlen);
void al_gpt_close(al_gpt *g);
void al_gpt_reset(al_gpt *g);
int al_gpt_position(const al_gpt *g);
const char *al_gpt_device_name(const al_gpt *g);
int al_gpt_step(al_gpt *g, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_gpt_prefill_batch(al_gpt *g, const float *h_in, int count);

#ifdef __cplusplus
}
#endif
