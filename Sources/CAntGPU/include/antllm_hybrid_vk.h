#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_hyb al_hyb;

typedef void (*al_hyb_cpu_moe_fn)(void *ctx, int layer, int tokens,
                                  const float *mix_in, const int32_t *eids, const float *ewts,
                                  float *y_io);

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_hyb_mat_desc;

typedef struct {
    int is_full_attention;
    const float *hca_norm;
    const float *hcm_norm;
    al_hyb_mat_desc hca_down;
    al_hyb_mat_desc hca_up;
    al_hyb_mat_desc hca_inject;
    al_hyb_mat_desc hcm_down;
    al_hyb_mat_desc hcm_up;
    al_hyb_mat_desc hcm_inject;
    // DeltaNet linear attention (when is_full_attention == 0)
    al_hyb_mat_desc qkv;
    al_hyb_mat_desc z;
    al_hyb_mat_desc ba;
    al_hyb_mat_desc out;
    const float *conv;
    const float *decay;
    const float *dt_bias;
    const float *gnorm;
    // Full GQA + RoPE attention (when is_full_attention != 0)
    al_hyb_mat_desc q;
    al_hyb_mat_desc kv;
    al_hyb_mat_desc o;
    const float *q_norm;
    const float *k_norm;
    // MoE + shared expert
    al_hyb_mat_desc router;
    al_hyb_mat_desc experts_up;
    al_hyb_mat_desc experts_down;
    al_hyb_mat_desc shared_up;
    al_hyb_mat_desc shared_down;
    const float *shared_gate;
} al_hyb_layer_desc;

typedef struct {
    int layers, width, vocab, max_ctx, hc, hc_rank;
    int heads, kv_heads, head_dim, rope_dims;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel;
    int experts, top_k, expert_ff, shared_ff;
    int ple_layer, ngram, ngram_heads, ngram_dim, ple_conv;
    float eps;
    const float *inv_freq;
    const float *mix_norm;
    const float *ple_norm_key;
    const float *ple_norm_query;
    const float *ple_norm_conv;
    const float *ple_conv_w;
    al_hyb_mat_desc mix_down;
    al_hyb_mat_desc mix_up;
    al_hyb_mat_desc ple_key;
    al_hyb_mat_desc ple_value;
    al_hyb_mat_desc head;
    const al_hyb_layer_desc *layer_descs;
    al_hyb_cpu_moe_fn cpu_moe_cb;
    void *cpu_moe_ctx;
} al_hyb_desc;

al_hyb *al_hyb_open(int device_index, const al_hyb_desc *desc, int *code, char *err, int errlen);
void al_hyb_close(al_hyb *g);
void al_hyb_reset(al_hyb *g);
int al_hyb_position(const al_hyb *g);
const char *al_hyb_device_name(const al_hyb *g);
int al_hyb_host_head(const al_hyb *g);
int al_hyb_cpu_moe_layers(const al_hyb *g);
int al_hyb_step(al_hyb *g, const float *h_in, const float *ng_emb_in,
                int compute_logits, float *out_logits, int *out_argmax);
int al_hyb_step_hidden(al_hyb *g, const float *h_in, const float *ng_emb_in, float *out_hidden);
int al_hyb_prefill_batch(al_hyb *g, const float *h_in, const float *ng_emb_in, int count);

#ifdef __cplusplus
}
#endif
