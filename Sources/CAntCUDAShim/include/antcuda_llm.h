#ifndef ANTCUDA_LLM_H
#define ANTCUDA_LLM_H

#include "antcuda.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AKC_LLM_ABI_VERSION 1

#define AKC_LLM_FAMILY_HYBRID  0x80000006u
#define AKC_LLM_FAMILY_INKLING 0x80000007u
#define AKC_LLM_FAMILY_QWEN35  0x80000008u
#define AKC_LLM_FAMILY_GEMMA4  0x80000009u
#define AKC_LLM_FAMILY_DENSE           0x8000000Au
#define AKC_LLM_FAMILY_GPTOSS          0x8000000Bu
#define AKC_LLM_FAMILY_DIFFUSION_GEMMA 0x8000000Cu

typedef struct akc_llm akc_llm;

typedef struct {
    int struct_size;
    int device;
    const char *path;
    int context;
    int open_timeout_ms;
} akc_llm_options;

typedef struct {
    uint32_t family;
    int vocab;
    int context;
    int layers;
    int eos;
    uint64_t device_bytes;
} akc_llm_info;

typedef struct {
    int struct_size;
    int canvas_length;
    int max_denoising_steps;
    float entropy_bound;
    float temperature_start;
    float temperature_end;
    float confidence_threshold;
    int stability_threshold;
    int early_eos_stop;
    uint64_t seed;
} akc_llm_diffusion_options;

typedef struct {
    int struct_size;
    int canvas_index;
    int step;
    int max_steps;
    const int32_t *committed_tokens;
    int committed_count;
    const int32_t *draft_tokens;
    const uint8_t *accepted_mask;
    int canvas_length;
    float mean_entropy;
    int tokens_accepted_this_step;
    int is_final_step;
} akc_llm_diffusion_event;

typedef struct {
    int struct_size;
    int canvases_completed;
    int denoising_steps;
    double prefill_seconds;
    double decode_seconds;
} akc_llm_diffusion_stats;

// Return nonzero to continue, 0 to stop early.
typedef int (*akc_llm_token_cb)(int32_t token_id, void *user_ctx);
typedef int (*akc_llm_diffusion_step_cb)(const akc_llm_diffusion_event *event, void *user_ctx);

int akc_llm_abi_version(void);
akc_status akc_llm_open(const akc_llm_options *o, akc_llm **out, akc_llm_info *info);
akc_status akc_llm_reset(akc_llm *m);
akc_status akc_llm_rewind(akc_llm *m, int pos);
akc_status akc_llm_generate(akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                            const int32_t *stops, int nstops, int32_t *tokens, int *count, int *stopped,
                            akc_llm_token_cb cb, void *user_ctx, int timeout_ms);
akc_status akc_llm_generate_diffusion(akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                                      const int32_t *stops, int nstops,
                                      const akc_llm_diffusion_options *diff_opts,
                                      int32_t *tokens, int *count, int *stopped,
                                      akc_llm_diffusion_stats *stats_out,
                                      akc_llm_token_cb token_cb, akc_llm_diffusion_step_cb step_cb,
                                      void *user_ctx, int timeout_ms);
void akc_llm_close(akc_llm *m);

#ifdef __cplusplus
}
#endif

#endif
