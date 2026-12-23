/* antcuda_shim.h: libantcuda.so loaded at run time, never linked.
 *
 * acs_open_library dlopens the library, resolves every akc_* symbol (the akc_decoder_* ones as optional) and refuses a library whose akc_abi_version()
 * differs from the AKC_ABI_VERSION in antcuda.h. A missing library, a missing symbol or an ABI mismatch returns
 * AKC_NO_LIBRARY with the reason in err; a missing or old NVIDIA driver comes back from the library's own calls as
 * AKC_NO_DRIVER. Only Linux and Windows load the library; every other platform gets AKC_NO_LIBRARY.
 *
 * Once any call returns AKC_DEVICE_LOST or AKC_TIMEOUT, the handle counts as lost: every later call returns
 * AKC_DEVICE_LOST without entering the library, and teardown leaks instead of calling it, so nothing waits on a dead
 * context. acs_device_count runs on a thread of its own with a deadline, because cuInit has no timeout of its own.
 *
 * acs_open_resolver and acs_open_llm_resolver build a handle from a symbol lookup instead of dlopen: the tests' fake
 * libraries use them to inject each failure.
 */
#ifndef ANTCUDA_SHIM_H
#define ANTCUDA_SHIM_H

#include "antcuda.h"
#include "antcuda_llm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct acs_lib acs_lib;
typedef void *(*acs_resolve)(void *ctx, const char *symbol);

/* path NULL searches for libantcuda.so (antcuda.dll on Windows): the running executable's folder, then
 * LD_LIBRARY_PATH's folders and the usual library folders (PATH's absolute folders on Windows), then the loader's own
 * search by name, which on Windows skips the working directory. On Linux the executable's folder counts only when no
 * other user can have put the file there: a folder every user can write, a group-writable folder another user owns,
 * a file another user owns, or a file its group or every user can write is skipped. A copy that is damaged, of
 * another ABI or skipped moves the search to the next place; when none loads, err gives the first such reason, with
 * the file's path. Returns AKC_OK or AKC_NO_LIBRARY. */
int acs_open_library(const char *path, acs_lib **out, char *err, int errlen);
int acs_open_resolver(acs_resolve resolve, void *ctx, acs_lib **out, char *err, int errlen);
/* Frees the handle, and dlcloses the library unless it is lost. */
void acs_release(acs_lib *l);

/* 1 once a call on this handle, or any call in the process (akc_process_lost), lost the device. */
int acs_lost(acs_lib *l);
const char *acs_build_info(acs_lib *l);

int acs_device_count(acs_lib *l, int timeout_ms, int *n, char *err, int errlen);
int acs_device_info(acs_lib *l, int device, akc_device_info *out, char *err, int errlen);
/* The kernel driver's version string, such as "580.95.05", from /sys/module/nvidia/version; 0 when unreadable. */
int acs_driver_build(char *out, int len);

int acs_model_open(acs_lib *l, const akc_options *o, akc_model **out, char *err, int errlen);
void acs_model_close(acs_lib *l, akc_model *m);
/* The batch akc_model_open settled on to fit free memory; 0 on a lost handle. */
int acs_model_max_windows(acs_lib *l, const akc_model *m);
int acs_stream_create(acs_lib *l, akc_model *m, akc_stream **out, char *err, int errlen);
/* A stream with its own numerics on the model's weights: the self-test's lin=q canary. */
int acs_stream_create_numerics(acs_lib *l, akc_model *m, const char *numerics, akc_stream **out, char *err, int errlen);
void acs_stream_destroy(acs_lib *l, akc_stream *s);
int acs_encode(acs_lib *l, akc_stream *s, const float *feats, int nwin, const int *mel_frames, const int *keys, float *out,
               int timeout_ms, char *err, int errlen);
int acs_decode(acs_lib *l, akc_stream *s, const float *proj, int nwin, const int *valid, int max_tokens, int *counts,
               int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen);
int acs_encode_audio(acs_lib *l, akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                     const int *samples, float *out, int timeout_ms, char *err, int errlen);
int acs_transcribe(acs_lib *l, akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                   const int *samples, int max_tokens, int *counts, int *tokens, int *token_frames, int *token_durations,
                   int timeout_ms, char *err, int errlen);
int acs_transcribe_windows(acs_lib *l, akc_stream *s, int nwin, const float *const *windows, const int *samples, int max_tokens,
                           int *counts, int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen);
/* A staging (antcuda.h): acs_stage_audio and acs_stage_mel may run on two threads at once on one stream. */
int acs_stage_begin(acs_lib *l, akc_stream *s, long audio_samples, int timeout_ms, char *err, int errlen);
int acs_stage_audio(acs_lib *l, akc_stream *s, const float *audio, int timeout_ms, char *err, int errlen);
int acs_stage_mel(acs_lib *l, akc_stream *s, int first, int nwin, const long *starts, const int *samples, char *err, int errlen);
int acs_transcribe_staged(acs_lib *l, akc_stream *s, int nwin, const long *starts, const int *samples, int max_tokens, int *counts,
                          int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen);
int acs_mel_frames(acs_lib *l, int samples);
int acs_valid_frames(acs_lib *l, int samples);
int acs_attended_frames(acs_lib *l, int samples);
int acs_encoder_frames(acs_lib *l, int mel_frames);
int acs_projection_width(acs_lib *l);
/* count 0 and stage "" on a lost handle. */
void acs_stream_progress(acs_lib *l, const akc_stream *s, uint64_t *count, const char **stage);

/* The text decoder, optional: 1 when the library has the akc_decoder_* calls. Without them, open and generate return
 * AKC_NO_LIBRARY with the reason, and close does nothing. A lost handle closes nothing, as with streams. */
int acs_has_decoder(acs_lib *l);
int acs_decoder_open(acs_lib *l, const akc_decoder_options *o, akc_decoder **out, akc_decoder_info *info, char *err,
                     int errlen);
int acs_decoder_generate(acs_lib *l, akc_decoder *d, const int32_t *prompt, int prompt_len, int max_new,
                         const int32_t *stops, int nstops, int32_t *tokens, int *count, int *stopped, int timeout_ms,
                         char *err, int errlen);
void acs_decoder_close(acs_lib *l, akc_decoder *d);

/* path, else $ANT_CUDA_LLM_LIB, loads that file alone. Without either, searches as acs_open_library does for
 * libantcuda_llm.so (antcuda_llm.dll), then for libantcuda.so (antcuda.dll), which carries the same calls. */
int acs_open_llm_library(const char *path, acs_lib **out, char *err, int errlen);
int acs_open_llm_resolver(acs_resolve resolve, void *ctx, acs_lib **out, char *err, int errlen);
int acs_has_llm(acs_lib *l);
int acs_has_llm_diffusion(acs_lib *l);
int acs_has_llm_rewind(acs_lib *l);
/* 1 when the library draws top-k, top-p tokens on the GPU (kernels releases after v0.1.1) */
int acs_has_llm_sampling(acs_lib *l);
int acs_llm_open(acs_lib *l, const akc_llm_options *o, akc_llm **out, akc_llm_info *info, char *err, int errlen);
int acs_llm_reset(acs_lib *l, akc_llm *m, char *err, int errlen);
int acs_llm_rewind(acs_lib *l, akc_llm *m, int pos, char *err, int errlen);
int acs_llm_generate(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                     const int32_t *stops, int nstops, int32_t *tokens, int *count, int *stopped,
                     akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen);
int acs_llm_generate_diffusion(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                               const int32_t *stops, int nstops, const akc_llm_diffusion_options *diff_opts,
                               int32_t *tokens, int *count, int *stopped, akc_llm_diffusion_stats *stats_out,
                               akc_llm_token_cb token_cb, akc_llm_diffusion_step_cb step_cb, void *user_ctx,
                               int timeout_ms, char *err, int errlen);
/* 1 when model `m` draws with `s` on the GPU, 0 when it cannot or the library has no GPU sampling */
int acs_llm_can_sample(acs_lib *l, akc_llm *m, const akc_llm_sampling *s);
int acs_llm_generate_sampled(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                             const int32_t *stops, int nstops, const akc_llm_sampling *s, int32_t *tokens, int *count,
                             int *stopped, akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen);
/* 1 when the library switches speculation per call and reports what it did (both exports) */
int acs_has_llm_speculation(acs_lib *l);
/* takes effect on the next generate call; AKC_NO_LIBRARY when the library has no switch */
int acs_llm_set_speculative(acs_lib *l, akc_llm *m, int enabled, char *err, int errlen);
/* the last generate call's rounds, drafted and accepted tokens, all zero when it did not speculate; *out is zeroed
   first, so a library without the export reads as no speculation */
int acs_llm_last_spec_stats(acs_lib *l, akc_llm *m, akc_llm_spec_stats *out, char *err, int errlen);
/* 1 when the library exports multimodal vision encoding and multimodal generation */
int acs_has_llm_vision(acs_lib *l);
int acs_llm_has_vision(acs_lib *l, akc_llm *m);
int acs_llm_encode_vision(acs_lib *l, akc_llm *m, const float *patches, int total_patches,
                          const int32_t *grid_thw, int n_grids,
                          float *out_embeddings, int out_floats, char *err, int errlen);
int acs_llm_generate_multimodal(acs_lib *l, akc_llm *m, const akc_llm_mm_input *mm, int max_new,
                                const int32_t *stops, int nstops, const akc_llm_sampling *s,
                                int32_t *tokens, int *count, int *stopped,
                                akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen);
void acs_llm_close(acs_lib *l, akc_llm *m);

#ifdef __cplusplus
}
#endif

#endif
