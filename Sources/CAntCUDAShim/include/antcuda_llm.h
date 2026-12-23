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
#define AKC_LLM_FAMILY_MUSE_GLIMMER    0x8000000Du
#define AKC_LLM_FAMILY_VISION_ENCODER  0x800000E6u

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

/* How akc_llm_generate_sampled picks each token, by the SDK's top-k, top-p rule: the top_k most likely tokens (higher
   logit first, then lower id), then the fewest of those whose probabilities at `temperature` reach top_p, one of them
   drawn by a SplitMix64 generator that starts at `seed` on every call. top_k at most AKC_LLM_MAX_TOP_K. */
typedef struct {
    int struct_size;
    int top_k;
    float top_p;
    float temperature;
    uint64_t seed;
} akc_llm_sampling;

#define AKC_LLM_MAX_TOP_K 1024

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
/* Optional exports, absent from kernels releases up to v0.1.1: resolve them at run time and treat a missing one as
   "greedy only". akc_llm_can_sample says whether this model draws with `s` on the GPU (1) or not (0).
   akc_llm_generate_sampled is akc_llm_generate with each token drawn by `s`; top_k <= 1 or temperature <= 0 is
   akc_llm_generate itself. A model that speculates draws one draw per token it emits, so a seed gives the tokens it
   gives without speculation. */
int akc_llm_can_sample(akc_llm *m, const akc_llm_sampling *s);
akc_status akc_llm_generate_sampled(akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                                    const int32_t *stops, int nstops, const akc_llm_sampling *s,
                                    int32_t *tokens, int *count, int *stopped,
                                    akc_llm_token_cb cb, void *user_ctx, int timeout_ms);
/* Optional exports, absent from kernels releases up to v0.1.1: resolve both or neither. A model with a draft (an
   EAGLE-3 draft baked into a Gemma 4 or dense file) speculates unless akc_llm_set_speculative turned it off; the
   setting holds from the next call on, and akc_llm_open sets it back to on. akc_llm_last_spec_stats gives what the
   last generate call's speculation did: its verify rounds, the tokens it drafted and the drafts it accepted, all zero
   when that call did not speculate. A call that stops drafting partway, once its rounds stop paying, counts only the
   rounds before. */
typedef struct {
    int struct_size;
    int64_t rounds;
    int64_t drafted;
    int64_t accepted;
} akc_llm_spec_stats;

akc_status akc_llm_set_speculative(akc_llm *m, int enabled);
akc_status akc_llm_last_spec_stats(akc_llm *m, akc_llm_spec_stats *out);

/* Optional multimodal exports (absent from kernels releases up to v0.1.7). */
typedef struct {
    int token_offset;
    int token_count;
    const float *embeddings;   /* token_count * model_width floats */
    int bidirectional;         /* nonzero for Gemma 4 local sliding-window spans */
} akc_llm_mm_span;

typedef struct {
    int struct_size;
    const int32_t *prompt;
    int prompt_len;
    const akc_llm_mm_span *spans;
    int nspans;
    const int32_t *mrope_pos;  /* optional [3 * prompt_len] T/H/W planes, NULL for 1D */
    int mrope_delta;           /* added to 1D decode positions after prefill */
} akc_llm_mm_input;

int akc_llm_has_vision(akc_llm *m);
akc_status akc_llm_encode_vision(akc_llm *m, const float *patches, int total_patches,
                                 const int32_t *grid_thw, int n_grids,
                                 float *out_embeddings, int out_floats);
akc_status akc_llm_generate_multimodal(akc_llm *m, const akc_llm_mm_input *mm, int max_new,
                                       const int32_t *stops, int nstops, const akc_llm_sampling *s,
                                       int32_t *tokens, int *count, int *stopped,
                                       akc_llm_token_cb cb, void *user_ctx, int timeout_ms);
void akc_llm_close(akc_llm *m);

#ifdef __cplusplus
}
#endif

#endif
