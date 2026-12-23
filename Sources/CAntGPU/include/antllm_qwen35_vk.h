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

/* The MTP draft head: enorm/hnorm normalize the next token's embedding and the hidden state before it, fc joins them,
 * one full-attention layer follows, then norm and the shared head. `embed` is the embedding the drafts come from. */
typedef struct {
    const float *enorm, *hnorm, *norm;
    al_q35_mat_desc fc;
    const float *norm1, *norm2, *q_norm, *k_norm;
    al_q35_mat_desc q, kv, o, gate_up, down;
    al_q35_mat_desc embed;
} al_q35_mtp_desc;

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
    const al_q35_mtp_desc *mtp; /* NULL without a draft head */
} al_q35_desc;

al_q35 *al_q35_open(int device_index, const al_q35_desc *desc, int *code, char *err, int errlen);
void al_q35_close(al_q35 *q);
void al_q35_reset(al_q35 *q);
int al_q35_position(const al_q35 *q);
const char *al_q35_device_name(const al_q35 *q);
int al_q35_step(al_q35 *q, const float *h_in, int compute_logits, float *out_logits, int *out_argmax);
int al_q35_prefill_batch(al_q35 *q, const float *h_in, int count);
void al_q35_set_mrope_delta(al_q35 *q, int32_t delta);
int al_q35_step_mrope(al_q35 *q, const float *h_in, int compute_logits, float *out_logits, int *out_argmax,
                      const int32_t *pos3);
int al_q35_prefill_batch_mrope(al_q35 *q, const float *h_in, int count, const int32_t *pos3_interleaved);

/* MTP speculation. The draft head is in step with the cache when it has a row for every position: prefill keeps it
 * there while enabled, and so does a round with its accept. A plain step leaves it one position behind, which the next
 * round catches up; further behind, it starts over at the current position and drafts from less context. */
int al_q35_has_mtp(const al_q35 *q);
void al_q35_mtp_set_enabled(al_q35 *q, int enabled);
/* The token groups (token / 4) the draft head proposes from. A call with a list that starts with the one set before
 * copies only what follows. Returns the count kept. */
int al_q35_mtp_set_shortlist(al_q35 *q, const int32_t *groups, int n);
/* One round: drafts up to K tokens after the root token at the current position, then runs the model over the root
 * and the drafts without committing them. `root_embed` is the root's embedding and `prev_embed` that of the token fed
 * before it. out_drafts gets the drafts and *out_K their count; with want_logits, *out_logits points at the *out_K + 1
 * positions' logits, *out_stride floats apart, until the next call; else out_argmax gets their argmaxes. The rows use
 * plain decoding's kernels and arithmetic, so each matches a plain step's bit for bit. */
int al_q35_mtp_round(al_q35 *q, const float *prev_embed, const float *root_embed, int K, int want_logits,
                     int *out_drafts, int *out_K, int *out_argmax, const float **out_logits, int *out_stride);
/* Commits the first m positions of the last round: the root and the m - 1 drafts accepted. */
int al_q35_mtp_accept(al_q35 *q, int m);
/* Finishes the last accepted round now rather than at the next call. */
int al_q35_mtp_flush(al_q35 *q);

#ifdef __cplusplus
}
#endif
