/* A fake libantcuda.so for the shim's tests: acs_fake_resolve hands acs_open_resolver the akc_* functions below, and
 * acs_fake_set picks the failure they inject. */
#ifndef ANTCUDA_FAKE_H
#define ANTCUDA_FAKE_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ACS_FAKE_OK = 0,
    ACS_FAKE_MISSING_SYMBOL,  /* resolves no akc_encode */
    ACS_FAKE_OLD_ABI,         /* akc_abi_version() returns 0 */
    ACS_FAKE_NO_DRIVER,       /* akc_device_count: no libcuda.so.1 */
    ACS_FAKE_OLD_DRIVER,      /* akc_device_count: a driver older than the build needs */
    ACS_FAKE_NO_DEVICE,       /* akc_device_count: 0 devices, AKC_NO_DEVICE */
    ACS_FAKE_HANG_INIT,       /* akc_device_count waits until acs_fake_release */
    ACS_FAKE_BAD_WEIGHTS,     /* akc_model_open fails its checks */
    ACS_FAKE_OPEN_TIMEOUT,    /* akc_model_open passes its deadline */
    ACS_FAKE_STREAM_OOM,      /* the second akc_stream_create runs out of memory */
    ACS_FAKE_ENCODE_LOST,     /* akc_encode hits a sticky error */
    ACS_FAKE_ENCODE_TIMEOUT,  /* akc_encode passes its deadline */
    ACS_FAKE_TURING,          /* device 1 is a Tesla T4, compute capability 7.5 */
    ACS_FAKE_LOW_MEMORY,      /* akc_model_open settles on 2 windows to fit free memory */
    ACS_FAKE_LUT_NOISE,       /* streams with the lut negate their projections; lin=q streams don't */
    ACS_FAKE_NO_CANARY,       /* akc_stream_create_numerics refuses its numerics (AKC_BAD_ARGUMENT) */
    ACS_FAKE_TRANSCRIBE_LOST, /* akc_transcribe hits a sticky error; akc_encode still works */
    ACS_FAKE_NO_DECODER,      /* a library from before the decoder: no akc_decoder_* symbols */
    ACS_FAKE_DECODER_BAD_FILE, /* akc_decoder_open refuses the file */
    ACS_FAKE_DECODER_NON_FINITE, /* akc_decoder_generate: step 2's logits aren't finite */
    ACS_FAKE_DECODER_TIMEOUT, /* akc_decoder_generate passes its deadline */
    ACS_FAKE_DECODER_LOST,    /* akc_decoder_generate hits a sticky error */
    ACS_FAKE_DECODER_WRONG,   /* akc_decoder_generate's replies differ from acs_fake_reply's */
    ACS_FAKE_DECODER_SLOW,    /* akc_decoder_generate takes 300ms, or acs_fake_set_decoder_slow's */
    ACS_FAKE_STAGE_LOST,      /* akc_stage_audio hits a sticky error */
    ACS_FAKE_TRANSCRIBE_OOM,  /* akc_transcribe and akc_transcribe_windows run out of device memory; akc_encode still works */
    ACS_FAKE_PREV_ABI,        /* akc_abi_version() returns the ABI before this SDK's */
    ACS_FAKE_NEXT_ABI,        /* akc_abi_version() returns the ABI after this SDK's */
};

/* The fake decoder's vocabulary and context, and its greedy reply: token i is (the prompt's sum + 7 i) mod the
 * vocabulary, up to max_new, a stop token or the context's end. Returns the count; *stopped as the library sets it. */
#define ACS_FAKE_VOCAB 1000
#define ACS_FAKE_CONTEXT 256
int acs_fake_reply(const int *prompt, int n, int max_new, const int *stops, int nstops, int *out, int *stopped);
int acs_fake_decoder_opens(void);
int acs_fake_decoder_closes(void);
int acs_fake_decoder_generates(void);

/* A fake libantcuda_llm.so for acs_open_llm_resolver, apart from acs_fake_set's mode so it can't race the tests of
 * the fake libantcuda.so. ctx points at one of these, which picks the sampling exports it has. akc_llm_generate replies
 * as acs_fake_reply does. akc_llm_generate_sampled refuses settings past the library's limits (top_k above
 * AKC_LLM_MAX_TOP_K, a temperature that isn't finite) as the real one does, and otherwise replies with token
 * i = (seed + top_k + 7 i) mod the vocabulary, calling the callback for each. */
enum {
    ACS_FAKE_LLM_SAMPLES = 0,     /* akc_llm_can_sample and akc_llm_generate_sampled */
    ACS_FAKE_LLM_NO_SAMPLING,     /* a library from before GPU sampling: neither */
    ACS_FAKE_LLM_HALF_SAMPLING,   /* akc_llm_can_sample without akc_llm_generate_sampled */
    ACS_FAKE_LLM_NO_SPECULATION,  /* both sampling exports, a library from before the speculation switch */
    ACS_FAKE_LLM_HALF_SPECULATION, /* both sampling exports, akc_llm_set_speculative without akc_llm_last_spec_stats */
};
void *acs_fake_llm_resolve(void *ctx, const char *symbol);
int acs_fake_llm_sampled_calls(void);
/* The fake's speculation switch, which akc_llm_set_speculative sets: 1 (the default) on, 0 off. With it on, a generate
 * call that emits n tokens reports n / 2 verify rounds, two drafted tokens and one accepted draft each; with it off,
 * or under two tokens, none. ACS_FAKE_LLM_SAMPLES exports the switch and the report; ACS_FAKE_LLM_NO_SAMPLING,
 * ACS_FAKE_LLM_HALF_SAMPLING and ACS_FAKE_LLM_NO_SPECULATION export neither. */
int acs_fake_llm_speculative(void);
void acs_fake_llm_set_speculative(int enabled);
/* 1: akc_llm_last_spec_stats fails with AKC_INTERNAL, as a library whose report broke would; 0 (the default): it answers. */
void acs_fake_llm_fail_spec_stats(int fail);
/* The settings of the last akc_llm_generate_sampled the fake ran; zeros before any. */
void acs_fake_llm_last_sampling(int *top_k, float *top_p, float *temperature, unsigned long long *seed);

void acs_fake_set(int mode);
/* Ends an ACS_FAKE_HANG_INIT wait. */
void acs_fake_release(void);
void *acs_fake_resolve(void *ctx, const char *symbol);

/* Calls the shim made into the fake since the last acs_fake_set. */
int acs_fake_closes(void);
int acs_fake_destroys(void);
int acs_fake_encodes(void);
int acs_fake_transcribes(void);
int acs_fake_window_calls(void);  /* akc_transcribe_windows calls since the last acs_fake_set */
int acs_fake_widest_call(void);   /* the most windows one of them took */
int acs_fake_stagings(void);      /* akc_stage_begin calls */
int acs_fake_staged_calls(void);  /* akc_transcribe_staged calls, also counted in acs_fake_transcribes */
int acs_fake_staged_mels(void);   /* windows akc_stage_mel took */
void acs_fake_set_build(const char *build);  /* what akc_build_info returns, copied; the default again at acs_fake_set */
void acs_fake_set_call_delay(int ms);  /* every transcribe call takes this long first; 0 again at acs_fake_set */
void acs_fake_set_decoder_slow(int ms);  /* how long ACS_FAKE_DECODER_SLOW's generate takes; 300ms again at acs_fake_set */
int acs_fake_most_at_once(void);     /* the most transcribe calls inside their delay at the same time */
/* The decode flag of the last akc_model_open. */
int acs_fake_last_decode(void);
/* The options of the last akc_model_open; device -1 before any. */
int acs_fake_last_device(void);
int acs_fake_last_max_windows(void);
const char *acs_fake_last_numerics(void);
const char *acs_fake_last_weights(void);
/* The numerics of the last akc_stream_create_numerics, or "" before any. */
const char *acs_fake_last_stream_numerics(void);

#ifdef __cplusplus
}
#endif

#endif
