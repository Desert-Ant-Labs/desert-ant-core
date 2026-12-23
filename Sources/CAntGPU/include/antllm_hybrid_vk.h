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
    int has_indexer;
    al_hyb_mat_desc idx_qk;
    const float *idx_q_norm;
    const float *idx_k_norm;
    // MoE + shared expert
    al_hyb_mat_desc router;
    al_hyb_mat_desc experts_up;
    al_hyb_mat_desc experts_down;
    al_hyb_mat_desc shared_up;
    al_hyb_mat_desc shared_down;
    const float *shared_gate;
} al_hyb_layer_desc;

/* The multi-token prediction head: one full-attention MoE layer that drafts the tokens after the next. */
typedef struct {
    const float *enorm;          // [width]
    const float *hnorm;          // [hc * width]
    al_hyb_mat_desc fc_emb;      // [width, width]
    al_hyb_mat_desc fc_hid;      // [width, width]
    const float *mix_norm;       // [hc * width]
    al_hyb_mat_desc mix_down;
    al_hyb_mat_desc mix_up;
    al_hyb_layer_desc layer;     // full attention
    al_hyb_mat_desc embed;       // the token embedding; drafts read its first draft_vocab rows
    int draft_vocab;             // the drafts pick from the head's first draft_vocab rows (a multiple of 16)
    int draft_extra;             // and from up to this many more rows (a multiple of 16), the tokens the context holds
} al_hyb_mtp_desc;

typedef struct {
    int layers, width, vocab, max_ctx, hc, hc_rank;
    int heads, kv_heads, head_dim, rope_dims;
    int lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel;
    int experts, top_k, expert_ff, shared_ff;
    int idx_heads, idx_dim, idx_budget, idx_group;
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
    al_hyb_cpu_moe_fn cpu_moe_cb;   // layer == layers is the MTP layer
    void *cpu_moe_ctx;
    const al_hyb_mtp_desc *mtp;     // NULL: no draft head
    int gpu_budget_mb;              // > 0: the GPU memory in MB to plan for, over ANT_VK_GPU_BUDGET_MB and the device
    int host_head;                  // 1: the head's logits run on the host, wherever it would fit
} al_hyb_desc;

/* Most positions one verify takes: the root and up to AL_HYB_MTP_MAX_TV - 1 drafts. */
#define AL_HYB_MTP_MAX_TV 5

al_hyb *al_hyb_open(int device_index, const al_hyb_desc *desc, int *code, char *err, int errlen);
void al_hyb_close(al_hyb *g);
void al_hyb_reset(al_hyb *g);
int al_hyb_position(const al_hyb *g);
int al_hyb_kv_capacity(const al_hyb *g);
int al_hyb_set_kv_capacity_for_testing(al_hyb *g, int cap);
const char *al_hyb_last_error(const al_hyb *g);
const char *al_hyb_device_name(const al_hyb *g);
int al_hyb_host_head(const al_hyb *g);
/* The subgroup size the DeltaNet and PLE decode and verify copies are pinned to; 0 when the driver picks. */
int al_hyb_state_subgroup(const al_hyb *g);
int al_hyb_cpu_moe_layers(const al_hyb *g);
/* Where the model's work runs and each fallback a failed allocation or pipeline build made, as one line for logs and
 * for tests that compare two models: experts and head placement and why, coopmat on or off, the state kernels' subgroup
 * size, the prefill batch rows, then each fallback (a kernel at the driver's subgroup size, an optional kernel whose
 * build failed, a batch arena shrunk after a failed allocation). Kernels a device or build never offers (a module left
 * out, too little shared memory) aren't listed: two models on one device skip the same ones. The batch rows change only
 * when the first batch prefill's arena shrinks. Writes at most len bytes with the NUL; returns the full length, as
 * snprintf does, so a caller sees truncation. */
int al_hyb_placement(const al_hyb *g, char *out, int len);
int al_hyb_step(al_hyb *g, const float *h_in, const float *ng_emb_in,
                int compute_logits, float *out_logits, int *out_argmax);
int al_hyb_step_hidden(al_hyb *g, const float *h_in, const float *ng_emb_in, float *out_hidden);
int al_hyb_prefill_batch(al_hyb *g, const float *h_in, const float *ng_emb_in, int count);
void al_hyb_set_mrope_delta(al_hyb *g, int32_t delta);
int al_hyb_step_mrope(al_hyb *g, const float *h_in, const float *ng_emb_in,
                      int compute_logits, float *out_logits, int *out_argmax, const int32_t *pos3);
int al_hyb_step_hidden_mrope(al_hyb *g, const float *h_in, const float *ng_emb_in,
                             float *out_hidden, const int32_t *pos3);
int al_hyb_prefill_batch_mrope(al_hyb *g, const float *h_in, const float *ng_emb_in, int count,
                               const int32_t *pos3_interleaved);

/* Native MTP speculation. With the draft head on, every prefill also writes the head's rows, and the head is in step
 * with the cache while al_hyb_mtp_synced says so; a plain al_hyb_step leaves it behind.
 *
 * A round: al_hyb_mtp_draft runs the head over the positions it has not seen up to the root (the next position to
 * feed, whose token embedding is root_emb) and drafts K tokens. al_hyb_verify then runs the model over T = K + 1
 * positions from the root without touching its recurrent state, with each position's arithmetic exactly plain
 * decoding's: out_argmax gets each position's greedy token, or *out_logits T rows of vocab logits, or (on a host head,
 * al_hyb_host_head) out_hidden T rows of the width floats the head reads. al_hyb_accept(m) commits the first m
 * positions. al_hyb_mtp_flush brings the state and the head up to date; generate calls it before it returns. */
int al_hyb_has_mtp(const al_hyb *g);
void al_hyb_mtp_set_enabled(al_hyb *g, int enabled);
int al_hyb_mtp_synced(const al_hyb *g);
int al_hyb_mtp_draft(al_hyb *g, const float *root_emb, int K, int *out_drafts);
/* Lets the drafts pick these tokens from now on, when the head's first draft_vocab rows lack them; up to draft_extra
 * rows. Verify and plain decoding read the whole head regardless. Reset forgets them. */
void al_hyb_mtp_add_tokens(al_hyb *g, const int *tokens, int n);
int al_hyb_verify(al_hyb *g, const float *h_in, const float *ng_emb_in, int T,
                  int *out_argmax, const float **out_logits, float *out_hidden);
int al_hyb_accept(al_hyb *g, int m);
int al_hyb_mtp_flush(al_hyb *g);

#ifdef __cplusplus
}
#endif
