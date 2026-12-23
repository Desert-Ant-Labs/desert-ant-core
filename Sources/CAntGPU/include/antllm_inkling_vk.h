#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_ink al_ink;

typedef void (*al_ink_cpu_moe_fn)(void *ctx, int layer, int tokens,
                                  const float *ffn_x, const int32_t *eids, const float *ewts,
                                  float *moe_out);

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
    const float *outer_scales;
    size_t outer_scales_bytes;
} al_ink_mat_desc;

typedef struct {
    al_ink_mat_desc down;
    al_ink_mat_desc gain;
    al_ink_mat_desc forget;
} al_ink_ctrl_desc;

typedef struct {
    int is_swa;
    int has_ctrl;
    const float *attn_res_q;     // NULL for layer 0; (is_swa ? 1 : 3) * width floats
    const float *mlp_res_q;      // width floats
    const float *attn_norm;      // is_swa ? width floats : NULL
    const float *q_norm;         // !is_swa ? width floats : NULL
    const float *k_norm;         // !is_swa ? width floats : NULL
    const float *v_norm;         // !is_swa ? width floats : NULL
    al_ink_mat_desc k_conv_proj; // !is_swa
    al_ink_mat_desc v_conv_proj; // !is_swa
    const float *k_conv;         // kv_heads * head_dim * sconv_k floats
    const float *v_conv;         // kv_heads * head_dim * sconv_k floats
    const float *attn_conv;      // width * sconv_k floats
    const float *mlp_conv;       // width * sconv_k floats
    al_ink_mat_desc wqgr;
    al_ink_mat_desc wk;
    al_ink_mat_desc wv;
    al_ink_mat_desc wo;
    al_ink_mat_desc wsink;
    const float *q_clip;         // heads * head_dim floats
    const float *rel_clip;       // heads * d_rel floats
    const float *rel_bias;       // rel_extent * d_rel floats
    const float *mlp_norm;       // width floats
    al_ink_mat_desc router;
    const float *router_bias;    // experts floats
    al_ink_mat_desc eup;
    al_ink_mat_desc edown;
    const float *msg_q;          // has_ctrl ? 4 * width floats : NULL
    al_ink_ctrl_desc ctrl[4];    // used when has_ctrl != 0
} al_ink_layer_desc;

typedef struct {
    int is_local;
    const float *dflare_norm;    // width floats
    const float *in_norm;        // width floats
    const float *post_norm;      // width floats
    const float *q_norm;         // head_dim floats
    const float *k_norm;         // head_dim floats
    const float *k_norm_ctx;     // head_dim floats
    al_ink_mat_desc wq;
    al_ink_mat_desc wk;
    al_ink_mat_desc wv;
    al_ink_mat_desc wk_ctx;
    al_ink_mat_desc wv_ctx;
    al_ink_mat_desc wo;
    al_ink_mat_desc wg;
    al_ink_mat_desc wu;
    al_ink_mat_desc wd;
} al_ink_mtp_layer_desc;

typedef struct {
    int layers, width, heads, kv_heads, head_dim, inter_dim;
    int block_size, swa_window, rank, n_taps, taps[4];
    float rms_eps, rope_theta;
    const float *fuse_alpha;     // (layers + 1) * n_taps floats
    const float *mask_embed;     // width floats
    const float *norm;           // width floats
    const al_ink_mtp_layer_desc *layer_descs;
    const float *mh_dflare_norm; // width floats
    const void *mh_w1_codes;     // vocab_pad * rank int8
    size_t mh_w1_codes_bytes;
    const void *mh_w1_scales;    // vocab_pad * (rank / 32) fp16
    size_t mh_w1_scales_bytes;
    al_ink_mat_desc mh_rnn_w;    // [3*rank, 2*rank + 2*width] F16
    const float *mh_rnn_b;       // 3*rank floats
    al_ink_mat_desc mh_fold_w;   // [vocab_pad, rank] NL4 or Q8
    const float *mh_fold_b;      // vocab_pad floats
    int embed_is_q8;
    const void *embed_codes;     // Q8 int8[vocab_pad, width] or F16[vocab_pad, width]
    size_t embed_codes_bytes;
    const void *embed_scales;    // Q8 fp16[vocab_pad, width/32] or NULL
    size_t embed_scales_bytes;
} al_ink_mtp_desc;

typedef struct {
    int layers, width, vocab_pad, vocab_unpad, max_ctx;
    int heads, kv_heads, head_dim, d_rel, rel_extent, swa_window;
    int sconv_k, attn_res_block, experts, top_k, expert_ff;
    int core_start, core_end, num_passes, gate_rank;
    float rms_eps, qk_clip, rel_clip, log_floor, log_alpha;
    float route_scale, gate_softcap, up_softcap, logit_softcap;
    const float *embed_norm;
    const float *out_res_query;
    const float *out_norm;
    al_ink_mat_desc unembed;
    const al_ink_layer_desc *layer_descs;
    const al_ink_mtp_desc *mtp;
    al_ink_cpu_moe_fn cpu_moe_cb;
    void *cpu_moe_ctx;
} al_ink_desc;

al_ink *al_ink_open(int device_index, const al_ink_desc *desc, int *code, char *err, int errlen);
void al_ink_close(al_ink *g);
void al_ink_reset(al_ink *g);
int al_ink_position(const al_ink *g);
int al_ink_kv_capacity(const al_ink *g);
int al_ink_set_kv_capacity_for_testing(al_ink *g, int cap);
const char *al_ink_last_error(const al_ink *g);
const char *al_ink_device_name(const al_ink *g);
int al_ink_host_unembed(const al_ink *g);
int al_ink_cpu_moe_layers(const al_ink *g);
uint64_t al_ink_gpu_alloc_bytes(const al_ink *g);
int al_ink_has_mtp(const al_ink *g);
/* Where the model's work runs and each fallback a failed allocation or pipeline build made, as one line for logs and
 * for tests that compare two models: experts and unembedding placement and why, coopmat on or off, the prefill batch
 * rows, then each fallback (a kernel at the driver's subgroup size, an optional kernel whose build failed, a batch arena
 * shrunk or a draft head dropped after a failed allocation). Kernels a device or build never offers aren't listed: two
 * models on one device skip the same ones. The batch rows change only when the first batch prefill's arena shrinks.
 * Writes at most len bytes with the NUL; returns the full length, as snprintf does. */
int al_ink_placement(const al_ink *g, char *out, int len);
void al_ink_mtp_set_enabled(al_ink *g, int enabled);
int al_ink_mtp_set_shortlist(al_ink *g, const uint32_t *cand_g, int n_cand_g);
int al_ink_mtp_flush(al_ink *g);
void al_ink_mtp_trim(al_ink *g, int keep_m);
int al_ink_mtp_step(al_ink *g, int anchor_tok, int K,
                    int *out_tokens, int *out_emitted, int *out_accepted,
                    double *draft_ms, double *verify_ms);
/* For sampling: drafts up to K tokens after anchor_tok and runs the target over the anchor and the drafts without
 * committing them. out_drafts gets the drafts, *out_K their count, *out_logits the *out_K + 1 positions' logits,
 * *out_stride floats apart (the first vocab_unpad of each), soft-capped as al_ink_step's. The logits stay valid until
 * the next call. al_ink_mtp_accept then commits the first m positions: the anchor and the m - 1 drafts accepted. */
/* Whether al_ink_mtp_verify_logits can run: the draft head loaded and an unembed the verify head reads exactly. */
int al_ink_mtp_sampled_ok(const al_ink *g);
int al_ink_mtp_verify_logits(al_ink *g, int anchor_tok, int K, int *out_drafts, int *out_K,
                             const float **out_logits, int *out_stride);
int al_ink_mtp_accept(al_ink *g, int m);
int al_ink_step(al_ink *g, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_ink_step_hidden(al_ink *g, const float *h_in, float *out_hidden);
int al_ink_prefill_batch(al_ink *g, const float *h_in, int count);
/* Multimodal prefill variants where h_in already holds post-embed_norm hidden vectors (e.g. text rows normalized on
 * host interleaved with raw vision projector embeddings). */
int al_ink_step_normed(al_ink *g, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_ink_step_hidden_normed(al_ink *g, const float *h_in, float *out_hidden);
int al_ink_prefill_batch_normed(al_ink *g, const float *h_in, int count);

#ifdef __cplusplus
}
#endif
