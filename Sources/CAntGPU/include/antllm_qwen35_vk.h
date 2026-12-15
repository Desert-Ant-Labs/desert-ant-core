#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_q35 al_q35;

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_q35_mat_desc;

typedef struct {
    int is_full_attn;
    const float *norm1;
    const float *norm2;
    al_q35_mat_desc qkv;
    al_q35_mat_desc z;
    al_q35_mat_desc ba;
    al_q35_mat_desc out;
    const float *conv;
    const float *decay;
    const float *dt_bias;
    const float *gnorm;
    al_q35_mat_desc q;
    al_q35_mat_desc kv;
    al_q35_mat_desc o;
    const float *q_norm;
    const float *k_norm;
    al_q35_mat_desc gate_up;
    al_q35_mat_desc down;
} al_q35_layer_desc;

typedef struct {
    int layers, width, vocab, max_ctx;
    int heads, kv_heads, head_dim, rope_dims;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel;
    int ff;
    float eps;
    const float *inv_freq;
    const float *final_norm;
    al_q35_mat_desc head;
    const al_q35_layer_desc *layer_descs;
} al_q35_desc;

al_q35 *al_q35_open(int device_index, const al_q35_desc *desc, int *code, char *err, int errlen);
void al_q35_close(al_q35 *q);
void al_q35_reset(al_q35 *q);
int al_q35_position(const al_q35 *q);
const char *al_q35_device_name(const al_q35 *q);
int al_q35_step(al_q35 *q, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_q35_prefill_batch(al_q35 *q, const float *h_in, int count);

#ifdef __cplusplus
}
#endif
