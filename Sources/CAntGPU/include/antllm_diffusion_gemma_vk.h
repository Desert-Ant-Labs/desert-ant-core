#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_dg al_dg;

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_dg_mat_desc;

typedef struct {
    int is_global;
    int head_dim;
    int kv_heads;
    float scalar;
    const float *in_norm;
    const float *post_att_norm;
    const float *pre_ff_norm;
    const float *post_ff_norm_1;
    const float *pre_ff_norm_2;
    const float *post_ff_norm_2;
    const float *post_ff_norm;
    const float *q_norm;
    const float *k_norm;
    const float *router_scale;
    const float *router_per_expert_scale;
    al_dg_mat_desc qkv;
    al_dg_mat_desc o;
    al_dg_mat_desc mlp_gate_up;
    al_dg_mat_desc mlp_down;
    al_dg_mat_desc router_proj;
    al_dg_mat_desc experts_gate_up;
    al_dg_mat_desc experts_down;
} al_dg_layer_desc;

typedef void (*al_dg_cpu_moe_fn)(void *ctx, int layer, int tokens,
                                 const float *hn2, const int32_t *top_idx,
                                 float *moe_out);

typedef struct {
    int layers, width, vocab, max_ctx;
    int heads, slide_kv_heads, full_kv_heads;
    int slide_head_dim, full_head_dim;
    int shared_ff, moe_ff, experts, top_k;
    int slide_window, canvas_length;
    float eps, softcap, embed_scale;
    const float *inv_slide;
    const float *inv_global;
    const float *final_norm;
    const float *sc_pre_norm;
    al_dg_mat_desc head;
    al_dg_mat_desc sc_gate_up;
    al_dg_mat_desc sc_down;
    const al_dg_layer_desc *layer_descs;
    al_dg_cpu_moe_fn cpu_moe_cb;
    void *cpu_moe_ctx;
} al_dg_desc;

al_dg *al_dg_open(int device_index, const al_dg_desc *desc, int *code, char *err, int errlen);
void al_dg_close(al_dg *g);
void al_dg_reset(al_dg *g);
int al_dg_rewind(al_dg *g, int new_pos, char *err, int errlen);
int al_dg_position(const al_dg *g);
int al_dg_kv_capacity(const al_dg *g);
int al_dg_set_kv_capacity_for_testing(al_dg *g, int cap);
const char *al_dg_last_error(const al_dg *g);
const char *al_dg_device_name(const al_dg *g);
int al_dg_host_head(const al_dg *g);
int al_dg_cpu_moe_layers(const al_dg *g);
int al_dg_encode(al_dg *g, const float *emb_in, int count);
int al_dg_read_final_normed_hidden(al_dg *g, int count, float *out_hidden);
int al_dg_denoise_step(al_dg *g, const float *emb_in, int count,
                       int has_self_cond, const float *host_soft_emb_in,
                       float temperature, uint64_t rng_seed,
                       int compute_next_soft_embed,
                       int32_t *out_argmax, int32_t *out_sampled, float *out_entropies,
                       float *out_logits_opt, float *out_final_hn_opt);

#ifdef __cplusplus
}
#endif
