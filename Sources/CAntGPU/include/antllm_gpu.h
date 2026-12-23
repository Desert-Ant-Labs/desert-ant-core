#pragma once
#include <stddef.h>
#include <stdint.h>
#include "antgpu.h"
#include "antllm_eagle3_vk.h"
#include "antllm_g4a_vk.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct al_ctx al_ctx;
typedef struct al_mat al_mat;
typedef struct al_g4 al_g4;

/// Why an LLM never runs on this device unless it is chosen by index, NULL when automatic selection may pick it. Only
/// AMD, NVIDIA and Intel GPUs qualify: CPU implementations of Vulkan (llvmpipe, lavapipe), Broadcom's V3D (Raspberry
/// Pi 5, whose prefill outlasts the submit timeout) and every other vendor (Qualcomm, Arm, Samsung, Imagination) are
/// refused. al_open with index -1 then reports no device, so a caller asking whether LLMs run on Vulkan hears no.
const char *al_auto_refusal(const ag_device *d);
/// The device every LLM opens: `index` when it is one of the `n` listed; with index -1 the first discrete GPU, else the
/// first other GPU, skipping devices the kernels can't run on and those al_auto_refusal names. -1 with the reason in err
/// when none qualifies.
int al_pick_device(const ag_device *list, int n, int index, char *err, int errlen);

al_ctx *al_open(int index, int *code, char *err, int errlen);
void al_close(al_ctx *c);
const char *al_device_name(const al_ctx *c);

al_mat *al_upload_mat(al_ctx *c, int kind, int rows, int cols,
                      const void *codes, size_t codes_bytes,
                      const void *scales, size_t scales_bytes,
                      const uint32_t *high, size_t high_bytes,
                      float outer_scale, int *code);
/* Uploads a matrix repacked for batched llm_mm4 GEMM when Q8 (kind 1) or NL4 (kind 5) with rows % 4 == 0 and
 * cols % 32 == 0; falls back to standard row-major upload for other kinds. */
al_mat *al_upload_mat_mm4(al_ctx *c, int kind, int rows, int cols,
                          const void *codes, size_t codes_bytes,
                          const void *scales, size_t scales_bytes,
                          const uint32_t *high, size_t high_bytes,
                          float outer_scale, int *code);
void al_free_mat(al_ctx *c, al_mat *m);

int al_matvec_uploaded(al_ctx *c, const al_mat *m, const float *x, float *y, int accumulate);
/* Batched Y[tokens, rows] = X[tokens, cols] @ W^T. Uses llm_mm4 when m was uploaded with al_upload_mat_mm4. */
int al_matmul_uploaded(al_ctx *c, const al_mat *m, const float *x, int tokens, float *y, int accumulate);
int al_matvec(al_ctx *c, int kind, int rows, int cols,
              const void *codes, size_t codes_bytes,
              const void *scales, size_t scales_bytes,
              const uint32_t *high, size_t high_bytes,
              float outer_scale, const float *x, float *y, int accumulate);
int al_rms_norm(al_ctx *c, const float *x, const float *w, float w_offset, float eps, int n, float *out);

typedef struct {
    int kind, rows, cols;
    const void *codes;
    size_t codes_bytes;
    const void *scales;
    size_t scales_bytes;
    const void *high;
    size_t high_bytes;
} al_g4_mat_desc;

typedef struct {
    int is_global, has_kv, prev_kv, head_dim, layer_ff;
    float scalar;
    const float *in_norm;
    const float *q_norm;
    const float *k_norm;
    const float *post_att_norm;
    const float *pre_ff_norm;
    const float *post_ff_norm;
    const float *post_ple_norm;
    al_g4_mat_desc qkv_or_q;
    al_g4_mat_desc o;
    al_g4_mat_desc gate_up;
    al_g4_mat_desc down;
    al_g4_mat_desc ple_gate;
    al_g4_mat_desc ple_proj;
} al_g4_layer_desc;

typedef struct {
    int layers, width, vocab, max_ctx, heads, kv_heads;
    int slide_hd, global_hd, slide_window, ple_dim, first_kv_shared;
    float eps, softcap;
    const float *inv_slide;
    const float *inv_global;
    const float *ple_norm;
    const float *final_norm;
    al_g4_mat_desc ple_proj_global;
    al_g4_mat_desc head;
    const int8_t *ple_embed_q8;
    const uint16_t *ple_embed_scales;
    const al_g4_layer_desc *layer_descs;
} al_g4_desc;

al_g4 *al_g4_open(int device_index, const al_g4_desc *desc, int *code, char *err, int errlen);
void al_g4_close(al_g4 *g);
void al_g4_reset(al_g4 *g);
int al_g4_position(const al_g4 *g);
const char *al_g4_device_name(const al_g4 *g);
int al_g4_step(al_g4 *g, const float *h_in, const float *ple_raw_in,
               int compute_logits, float *out_logits, int *out_argmax);
int al_g4_prefill_batch(al_g4 *g, const float *h_in, const float *ple_raw_in, int count);
int al_g4_prefill_tokens(al_g4 *g, const int32_t *token_ids, int count);

int al_g4_load_eagle3(al_g4 *g, const al_e3_desc *desc, char *err, int errlen);
int al_g4_load_eagle3_file(al_g4 *g, const char *path, char *err, int errlen);
int al_g4_has_eagle3(const al_g4 *g);
int al_g4_eagle3_prefill(al_g4 *g, const int32_t *prompt_ids, int count, int *out_first_tok);
int al_g4_eagle3_step(al_g4 *g, int anchor_tok, int draft_k, int tree_nodes, int max_depth, int beam_w,
                      int32_t *out_tokens, int *out_count, al_e3_stats *stats);

int al_g4_load_assistant(al_g4 *g, const al_g4a_desc *desc, char *err, int errlen);
int al_g4_load_assistant_file(al_g4 *g, const char *path, char *err, int errlen);
int al_g4_has_assistant(const al_g4 *g);
int al_g4_assistant_prefill(al_g4 *g, const int32_t *prompt_ids, int count, int *out_first_tok);
int al_g4_assistant_step(al_g4 *g, int anchor_tok, int draft_k,
                         int32_t *out_tokens, int *out_count, al_e3_stats *stats);

/* Speculation the caller picks from, greedy or sampled. A prefill_begin call runs the prompt and returns the last
 * position's logits (out_logits, vocab floats, softcapped) or its argmax. Each round, a draft call lays out the nodes
 * from the anchor (node 0) and verify_nodes runs the target over them without moving the position; with want_logits
 * the nodes' logits are read with verify_logits_row, otherwise out_argmax holds each node's argmax. commit then keeps
 * `used` nodes (path, root first, and the token picked at each) and moves the position by `used`. plain_step decodes
 * one token the plain way and keeps the draft in step. eagle3_finish ends a call, leaving the last position's draft
 * entry for the next call's first prompt token, so a follow-up call keeps drafting from where this one stopped. */
int al_g4_eagle3_prefill_begin(al_g4 *g, const int32_t *prompt_ids, int count, float *out_logits, int *out_first_tok);
int al_g4_eagle3_draft(al_g4 *g, int anchor_tok, int draft_k, int tree_nodes, int max_depth, int beam_w,
                       int32_t *out_toks, int32_t *out_parents, int *out_n);
int al_g4_verify_nodes(al_g4 *g, const int32_t *toks, int n, int want_logits, int32_t *out_argmax);
int al_g4_verify_logits_row(const al_g4 *g, int row, float *out_logits);
int al_g4_eagle3_commit(al_g4 *g, const int32_t *path, const int32_t *tokens, int used);
int al_g4_eagle3_plain_step(al_g4 *g, int tok, float *out_logits, int *out_argmax);
int al_g4_eagle3_finish(al_g4 *g);
int al_g4_assistant_prefill_begin(al_g4 *g, const int32_t *prompt_ids, int count, float *out_logits,
                                  int *out_first_tok);
/* Returns the node count (draft_k + 1, the anchor first) or a negative status. */
int al_g4_assistant_draft(al_g4 *g, int anchor_tok, int draft_k, int32_t *out_toks);
int al_g4_assistant_commit(al_g4 *g, int used);
int al_g4_assistant_plain_step(al_g4 *g, int tok, float *out_logits, int *out_argmax);

#ifdef __cplusplus
}
#endif
