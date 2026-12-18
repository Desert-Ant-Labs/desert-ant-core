#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ant_llm_quant {
    ANT_LLM_Q4 = 0,
    ANT_LLM_Q8 = 1,
    ANT_LLM_F16 = 2,
    ANT_LLM_F32 = 3,
    ANT_LLM_Q5 = 4,
    ANT_LLM_NL4 = 5,
    ANT_LLM_NL3 = 6,
    ANT_LLM_NL2 = 7,
    ANT_LLM_NV4 = 8,
    ANT_LLM_MX8 = 9
} ant_llm_quant;

typedef struct ant_llm_mat {
    int kind;
    int rows;
    int cols;
    const void *codes;
    const void *scales;
    const uint32_t *high;
    float outer_scale;
} ant_llm_mat;

extern const float ant_llm_nl4_lut[16];
extern const float ant_llm_nl3_lut[8];
extern const float ant_llm_nl2_lut[4];
extern const float ant_llm_nv4_lut[16];

float ant_llm_e4m3_to_f32(uint8_t b);
float ant_llm_ue8m0_to_f32(uint8_t b);
void ant_llm_dequant_block(const ant_llm_mat *m, int r, int b, float *out);
void ant_llm_dequant_row(const ant_llm_mat *m, int r, float *out);
void ant_llm_dequant_row_q8(const int8_t *codes, const uint16_t *scales, int cols, int r, float *out);
// r0 must be a multiple of 4 for block-quantized formats.
ant_llm_mat ant_llm_mat_slice(const ant_llm_mat *m, int r0, int rows, float outer_scale);
void ant_llm_matmul_rows(const ant_llm_mat *m, const float *x, int n, float *y, int ldy, int r0, int r1, int accumulate);
void ant_llm_quant_x(const float *x, int n, int cols, int8_t *xq, float *xs);
void ant_llm_matmul_rows_q8x(const ant_llm_mat *m, const float *x, const int8_t *xq, const float *xs,
                             int n, float *y, int ldy, int r0, int r1, int accumulate);
// Row-wise variants for MTP verify: row t of an n-row call equals, bit for bit, a one-row ant_llm_quant_x plus
// ant_llm_matmul_rows_q8x on that row, on every ISA. xq holds n * cols bytes and xs n * (cols / 32) floats.
void ant_llm_quant_x_rowwise(const float *x, int n, int cols, int8_t *xq, float *xs);
void ant_llm_matmul_rows_q8x_rowwise(const ant_llm_mat *m, const float *x, const int8_t *xq, const float *xs,
                                     int n, float *y, int ldy, int r0, int r1, int accumulate);
// Test hook: this thread's LLM matmuls run as on `isa` (one this CPU runs; -1 for the process's ISA) with ANT_CPU_F32
// forced on (1), off (0) or left to the environment (-1). Returns 0 and changes nothing for an ISA this CPU can't run.
int ant_llm_select_for_testing(int isa, int f32);
void ant_llm_head_argmax_groups(const ant_llm_mat *m, const float *x, const int8_t *xq, const float *xs,
                                const int *groups, int n_groups, int *out_tok, float *out_val);
void ant_llm_attn_decode_range(const float *q, const float *k_cache, const float *v_cache,
                               const float *qg, float *out, float *scores,
                               int heads, int kv_heads, int hd, int first, int span, int kv_cap,
                               float scale, int h0, int h1);
void ant_llm_attn_prefill_range(const float *q, const float *k_cache, const float *v_cache,
                                const float *qg, float *out, float *scores,
                                int T, int pos0, int heads, int kv_heads, int hd, int window, int kv_cap,
                                float scale, int h0, int h1);
void ant_llm_delta_step_range(const float *q, const float *k, const float *v, const float *beta_raw, const float *alpha_raw,
                              const float *decay, const float *dt_bias, int k_heads, int v_heads, int dk, int dv,
                              float *state, float *out, int vh0, int vh1);
void ant_llm_delta_batch_range(const float *conv_out, const float *ba,
                               const float *decay, const float *dt_bias,
                               int T, int k_heads, int v_heads, int dk, int dv, int qkvr,
                               const float *state_src, float *state_dst, float *out, int vh0, int vh1);
void ant_llm_delta_replay_range(const float *conv_save, const float *ba_save,
                                const float *decay, const float *dt_bias,
                                int n_acc, int k_heads, int v_heads, int dk, int dv, int qkvr,
                                const float *state_src, float *state_dst, int vh0, int vh1);
void ant_llm_conv1d_silu_rollback(const float *qkv_save, const float *state_src, float *state_dst,
                                  int n_acc, int channels, int taps);
void ant_llm_rms_norm(const float *x, const float *w, float w_offset, float eps, int n, float *out);
void ant_llm_rope_apply(float *vec, int head_dim, int rope_dims, const float *inv_freq, int pos);
void ant_llm_conv1d_silu_step(const float *x, float *state, const float *w, int channels, int taps, float *out);
void ant_llm_delta_step(const float *q, const float *k, const float *v, const float *beta_raw, const float *alpha_raw,
                        const float *decay, const float *dt_bias, int k_heads, int v_heads, int dk, int dv,
                        float *state, float *out);
void ant_llm_swiglu(const float *gu, float *y, int n, int ff);
void ant_llm_geglu(const float *gu, float *y, int n, int ff);
void ant_llm_topk_route(const float *logits, int experts, int k, int renorm, int *ids, float *wts);
void ant_llm_idx_score_range(const float *q, const float *k_cache, float *scores,
                             int g0, int g1, int idx_heads, int idx_dim, float scale);
void ant_llm_q8_quantize(const float *src, int n, int8_t *dst_q, uint16_t *dst_s);
void ant_llm_idx_score_range_q8(const float *q, const int8_t *k_q, const uint16_t *k_s, float *scores,
                                int g0, int g1, int idx_heads, int idx_dim, float scale);
float ant_llm_q8_dot(const float *q, const int8_t *k_q, const uint16_t *k_s, int n);
void ant_llm_q8_axpy(float *acc, float w, const int8_t *v_q, const uint16_t *v_s, int n);

#ifdef __cplusplus
}
#endif
