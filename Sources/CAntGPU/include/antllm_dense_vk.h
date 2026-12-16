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

/* Speculation the caller picks from, greedy or sampled; the same calls and contract as the al_g4_eagle3_* ones in
 * antllm_gpu.h. */
int al_dense_eagle3_prefill_begin(al_dense *d, const int32_t *prompt_ids, int count, float *out_logits,
                                  int *out_first_tok);
int al_dense_eagle3_draft(al_dense *d, int anchor_tok, int draft_k, int tree_nodes, int max_depth, int beam_w,
                          int32_t *out_toks, int32_t *out_parents, int *out_n);
int al_dense_verify_nodes(al_dense *d, const int32_t *toks, int n, int want_logits, int32_t *out_argmax);
int al_dense_verify_logits_row(const al_dense *d, int row, float *out_logits);
/// Tests only: one matvec op over `tokens` rows of x on this model's device, through decode's own shader a row at a
/// time (y_dec) and through the verify path (y_ver). op 0 is the plain matvec, 1 SwiGLU, 2 GeGLU, 3 the PLE gate;
/// mode 0 runs the multi-row kernels in verify's chunks of at most 8 rows (up to 16 rows), 1 a multi-row kernel off by
/// one rounding (3 rows, from al_dense_test_spirv_modules), 2 research's multi-row kernel (op 0), 3 decode's shader
/// once per row in one dispatch (*_xt). rows is a multiple of 4 (8 for SwiGLU and GeGLU) and cols of 64.
/// AG_UNSUPPORTED when the device can't pin decode's subgroup size.
int al_dense_test_matvec(al_dense *d, int op, int kind, int rows, int cols, int tokens, const void *codes,
                         size_t codes_bytes, const void *scales, size_t scales_bytes, const void *high, size_t high_bytes,
                         const float *x, const float *ple, float *y_dec, float *y_ver, int mode);
/// Tests only: bit 0 when this device and driver may run the multi-row twins, bit 1 when the loaded draft's verify
/// runs them (they passed the load-time check against decode's shader).
int al_dense_test_mr_state(const al_dense *d);
/// Tests only, on the calling thread: makes the draft loads this thread runs check decode against a twin that is off by
/// one rounding, so the twins must turn off and verify run decode's shader once per row. Draft loads on other threads,
/// such as other tests' models, check as usual.
void al_dense_test_break_mr_check(int on);
/// Tests only: hands CAntGPU the modules only the tests load (al_gpu_test_spirv_modules from CAntGPUTestShaders), the
/// twins off by one rounding that al_dense_test_break_mr_check and al_dense_test_matvec's mode 1 run. NULL drops them.
void al_dense_test_spirv_modules(const void *modules);
/// Tests only: milliseconds per verify matvec of `tokens` rows; see e3_vk_time_matvec.
double al_dense_time_matvec(al_dense *d, int op, int kind, int rows, int cols, int tokens, int mode, int reps);
int al_dense_eagle3_commit(al_dense *d, const int32_t *path, const int32_t *tokens, int used);
int al_dense_eagle3_plain_step(al_dense *d, int tok, float *out_logits, int *out_argmax);
int al_dense_eagle3_finish(al_dense *d);

#ifdef __cplusplus
}
#endif
