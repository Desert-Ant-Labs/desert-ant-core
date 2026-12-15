#include "antcuda_fake.h"
#include "antcuda.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif

/* The fake's encoder: an encoder frame for every 8 mel frames, rounded up, and 4 values a frame. Value j of frame t of
 * a window is the sum of the window's first mel row plus t + j, so a test can tell windows and rows apart. */
#define FAKE_WIDTH 4
#define FAKE_MELS 128

static atomic_int mode, released, lost, closes, destroys, encodes, streams_made, transcribes, window_calls, widest_call, call_delay_ms, at_once, most_at_once;
static atomic_int stagings, staged_calls, staged_mels;
static atomic_int dec_opens, dec_closes, dec_generates;
static const char *const default_build = "fake CUDA 12.9, sm_90a sm_120";
static char build[128] = "fake CUDA 12.9, sm_90a sm_120";
static int last_device, last_max_windows, last_decode;
static char last_numerics[64], last_weights[512], last_stream_numerics[64];
static _Thread_local char error_text[256];

struct akc_model { int device, max_windows, lut; };
/* A stream's staging: the recording as akc_stage_audio copied it, and the windows akc_stage_mel took. */
struct akc_stream {
    atomic_ullong count;
    int lut;
    atomic_int staging;  /* 1 after akc_stage_begin, 2 once akc_stage_audio returned: akc_stage_mel reads it on another thread */
    long n;
    float *audio;
    int known;
    long starts[AKC_MAX_WINDOWS];
    int samples[AKC_MAX_WINDOWS];
};

void acs_fake_set(int m) {
    atomic_store(&mode, m);
    atomic_store(&released, 0);
    atomic_store(&lost, 0);
    atomic_store(&closes, 0);
    atomic_store(&destroys, 0);
    atomic_store(&encodes, 0);
    atomic_store(&transcribes, 0);
    atomic_store(&window_calls, 0);
    atomic_store(&call_delay_ms, 0);
    atomic_store(&widest_call, 0);
    atomic_store(&at_once, 0);
    atomic_store(&most_at_once, 0);
    atomic_store(&streams_made, 0);
    atomic_store(&stagings, 0);
    atomic_store(&staged_calls, 0);
    atomic_store(&staged_mels, 0);
    atomic_store(&dec_opens, 0);
    atomic_store(&dec_closes, 0);
    atomic_store(&dec_generates, 0);
    snprintf(build, sizeof build, "%s", default_build);
    last_device = -1;
    last_max_windows = 0;
    last_stream_numerics[0] = 0;
}
void acs_fake_release(void) { atomic_store(&released, 1); }
int acs_fake_closes(void) { return atomic_load(&closes); }
int acs_fake_destroys(void) { return atomic_load(&destroys); }
int acs_fake_encodes(void) { return atomic_load(&encodes); }
int acs_fake_transcribes(void) { return atomic_load(&transcribes); }
int acs_fake_window_calls(void) { return atomic_load(&window_calls); }
int acs_fake_stagings(void) { return atomic_load(&stagings); }
int acs_fake_staged_calls(void) { return atomic_load(&staged_calls); }
int acs_fake_staged_mels(void) { return atomic_load(&staged_mels); }
void acs_fake_set_call_delay(int ms) { atomic_store(&call_delay_ms, ms); }
static void call_delay(void) {
    const int n = atomic_fetch_add(&at_once, 1) + 1;
    for (int m = atomic_load(&most_at_once); n > m && !atomic_compare_exchange_weak(&most_at_once, &m, n);) {}
#if !defined(_WIN32)
    const int ms = atomic_load(&call_delay_ms);
    if (ms > 0) usleep((useconds_t)ms * 1000);
#endif
    atomic_fetch_sub(&at_once, 1);
}
int acs_fake_most_at_once(void) { return atomic_load(&most_at_once); }
int acs_fake_widest_call(void) { return atomic_load(&widest_call); }
int acs_fake_last_decode(void) { return last_decode; }
int acs_fake_last_device(void) { return last_device; }
int acs_fake_last_max_windows(void) { return last_max_windows; }
const char *acs_fake_last_numerics(void) { return last_numerics; }
const char *acs_fake_last_weights(void) { return last_weights; }
const char *acs_fake_last_stream_numerics(void) { return last_stream_numerics; }

static akc_status fail(akc_status s, const char *text) {
    snprintf(error_text, sizeof error_text, "%s", text);
    if (s == AKC_DEVICE_LOST || s == AKC_TIMEOUT) atomic_store(&lost, 1);  /* as libantcuda.so: a timeout loses the process */
    return s;
}

static int fake_abi(void) {
    switch (atomic_load(&mode)) {
    case ACS_FAKE_OLD_ABI: return 0;
    case ACS_FAKE_PREV_ABI: return AKC_ABI_VERSION - 1;
    case ACS_FAKE_NEXT_ABI: return AKC_ABI_VERSION + 1;
    default: return AKC_ABI_VERSION;
    }
}
static const char *fake_build(void) { return build; }
void acs_fake_set_build(const char *b) { snprintf(build, sizeof build, "%s", b ? b : default_build); }
static int fake_process_lost(void) { return atomic_load(&lost); }
static const char *fake_last_error(void) { return error_text; }

static akc_status fake_device_count(int *n) {
    *n = 0;
    switch (atomic_load(&mode)) {
    case ACS_FAKE_NO_DRIVER: return fail(AKC_NO_DRIVER, "libcuda.so.1: cannot open shared object file");
    case ACS_FAKE_OLD_DRIVER: return fail(AKC_NO_DRIVER, "the driver supports CUDA 11080, this build needs 12000");
    case ACS_FAKE_NO_DEVICE: return fail(AKC_NO_DEVICE, "no CUDA device");  /* as libantcuda.so: n = 0 and NO_DEVICE */
    case ACS_FAKE_HANG_INIT:
        while (!atomic_load(&released)) {
#if defined(_WIN32)
            ;
#else
            usleep(1000);
#endif
        }
        return AKC_OK;
    default: *n = 2; return AKC_OK;
    }
}

static akc_status fake_device_info(int device, akc_device_info *out) {
    if (device < 0 || device > 1) return fail(AKC_NO_DEVICE, "no such device");
    memset(out, 0, sizeof *out);
    int turing = device == 1 && atomic_load(&mode) == ACS_FAKE_TURING;
    out->cc_major = device == 0 ? 12 : turing ? 7 : 9;
    out->cc_minor = turing ? 5 : 0;
    out->sm_count = device == 0 ? 170 : 132;
    out->driver_version = 12090;
    out->runtime_version = 12090;
    out->memory_bytes = (uint64_t)32 << 30;
    snprintf(out->name, sizeof out->name, "%s", device == 0 ? "NVIDIA GeForce RTX 5090" : turing ? "Tesla T4" : "NVIDIA H200");
    for (int i = 0; i < 16; i++) out->uuid[i] = (unsigned char)(device * 16 + i);
    return AKC_OK;
}

static akc_status fake_model_open(const akc_options *o, akc_model **out) {
    *out = NULL;
    last_device = o->device;
    last_max_windows = o->max_windows;
    snprintf(last_numerics, sizeof last_numerics, "%s", o->numerics ? o->numerics : "(default)");
    snprintf(last_weights, sizeof last_weights, "%s", o->weights_path ? o->weights_path : "");
    if (atomic_load(&mode) == ACS_FAKE_BAD_WEIGHTS) return fail(AKC_BAD_WEIGHTS, "encoder.antk: bad magic");
    if (atomic_load(&mode) == ACS_FAKE_OPEN_TIMEOUT) return fail(AKC_TIMEOUT, "weight upload passed 60000ms");
    akc_model *m = calloc(1, sizeof *m);
    m->device = o->device;
    last_decode = o->decode;
    m->max_windows = o->max_windows > 0 ? o->max_windows : AKC_MAX_WINDOWS;
    m->lut = !o->numerics || strstr(o->numerics, "lut") != NULL;
    if (atomic_load(&mode) == ACS_FAKE_LOW_MEMORY && m->max_windows > 2) m->max_windows = 2;
    *out = m;
    return AKC_OK;
}

static void fake_model_close(akc_model *m) { atomic_fetch_add(&closes, 1); free(m); }
static int fake_model_max_windows(const akc_model *m) { return m->max_windows; }

static akc_status fake_stream_create(akc_model *m, akc_stream **out) {
    *out = NULL;
    if (atomic_fetch_add(&streams_made, 1) == 1 && atomic_load(&mode) == ACS_FAKE_STREAM_OOM)
        return fail(AKC_OUT_OF_MEMORY, "out of memory for the second stream's workspace");
    *out = calloc(1, sizeof **out);
    (*out)->lut = m->lut;
    return AKC_OK;
}

static akc_status fake_stream_create_numerics(akc_model *m, const char *numerics, akc_stream **out) {
    *out = NULL;
    snprintf(last_stream_numerics, sizeof last_stream_numerics, "%s", numerics ? numerics : "(model)");
    if (atomic_load(&mode) == ACS_FAKE_NO_CANARY) return fail(AKC_BAD_ARGUMENT, "unknown numerics");
    *out = calloc(1, sizeof **out);
    (*out)->lut = numerics ? strstr(numerics, "lut") != NULL : m->lut;
    return AKC_OK;
}

static void fake_stream_destroy(akc_stream *s) { atomic_fetch_add(&destroys, 1); free(s->audio); free(s); }

static int fake_frames(int mel_frames) { return (mel_frames + 7) / 8; }
static int fake_width(void) { return FAKE_WIDTH; }

static akc_status fake_encode(akc_stream *s, const float *feats, int nwin, const int *mel_frames, const int *keys, float *out,
                              int timeout_ms) {
    (void)keys;
    (void)timeout_ms;
    atomic_fetch_add(&encodes, 1);
    atomic_fetch_add(&s->count, 1);
    if (atomic_load(&mode) == ACS_FAKE_ENCODE_LOST) return fail(AKC_DEVICE_LOST, "an illegal memory access was encountered");
    if (atomic_load(&mode) == ACS_FAKE_ENCODE_TIMEOUT) return fail(AKC_TIMEOUT, "encoder passed 10000ms");
    const float sign = s->lut && atomic_load(&mode) == ACS_FAKE_LUT_NOISE ? -1.0f : 1.0f;
    for (int w = 0; w < nwin; w++) {
        float sum = 0;
        for (int i = 0; i < FAKE_MELS; i++) sum += feats[i];
        int k = fake_frames(mel_frames[w]);
        for (int t = 0; t < k; t++)
            for (int j = 0; j < FAKE_WIDTH; j++) out[t * FAKE_WIDTH + j] = sign * (sum + (float)(t + j));
        feats += (size_t)mel_frames[w] * FAKE_MELS;
        out += (size_t)k * FAKE_WIDTH;
    }
    atomic_fetch_add(&s->count, 1);
    return AKC_OK;
}

static int fake_mel_frames(int samples) { return samples < 1 ? 0 : (samples / 160 + 1 < 1500 ? samples / 160 + 1 : 1500); }
static int fake_valid_frames(int samples) { int v = (fake_mel_frames(samples) + 7) / 8; return v < 188 ? v : 188; }
static int fake_attended_frames(int samples) { int a = (samples + 1279) / 1280; return a < 1 ? 1 : a > 188 ? 188 : a; }

/* Each window's tokens: one a second of audio, token t at frame 12t lasting 3 frames, its id the window's sample count
 * modulo 100 plus t plus 1000 times a number from the window's first sample (0 for silence), so a test can tell windows
 * and their audio apart. */
static akc_status fake_transcribe(akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                                  const int *samples, int max_tokens, int *counts, int *tokens, int *frames, int *durations,
                                  int timeout_ms) {
    for (int w = 0; w < nwin; w++)
        if (starts[w] < 0 || starts[w] + samples[w] > audio_samples) return fail(AKC_BAD_ARGUMENT, "a window past the span");
    (void)timeout_ms;
    call_delay();
    atomic_fetch_add(&transcribes, 1);
    atomic_fetch_add(&s->count, 1);
    if (atomic_load(&mode) == ACS_FAKE_TRANSCRIBE_LOST) return fail(AKC_DEVICE_LOST, "an illegal memory access was encountered");
    if (atomic_load(&mode) == ACS_FAKE_TRANSCRIBE_OOM) return fail(AKC_OUT_OF_MEMORY, "CUDA out of memory at voz.cu:1: cudaGraphInstantiate");
    for (int w = 0; w < nwin; w++) {
        int n = samples[w] / 16000;
        if (n > max_tokens) n = max_tokens;
        const int id = 1000 * ((int)(audio[starts[w]] * 64.f) & 7);
        counts[w] = n;
        for (int t = 0; t < n; t++) {
            tokens[w * max_tokens + t] = id + samples[w] % 100 + t;
            frames[w * max_tokens + t] = 12 * t;
            durations[w * max_tokens + t] = 3;
        }
    }
    atomic_fetch_add(&s->count, 1);
    return AKC_OK;
}

/* fake_transcribe's tokens, with each id plus 1000 times a number from the window's first sample, so a window's tokens
 * also tell which audio it read (0 for silence, so then they are fake_transcribe's) */
static akc_status fake_transcribe_windows(akc_stream *s, int nwin, const float *const *windows, const int *samples, int max_tokens,
                                          int *counts, int *tokens, int *frames, int *durations, int timeout_ms) {
    (void)timeout_ms;
    call_delay();
    atomic_fetch_add(&window_calls, 1);
    for (int w = atomic_load(&widest_call); nwin > w && !atomic_compare_exchange_weak(&widest_call, &w, nwin);) {}
    atomic_fetch_add(&s->count, 1);
    if (atomic_load(&mode) == ACS_FAKE_TRANSCRIBE_LOST) return fail(AKC_DEVICE_LOST, "an illegal memory access was encountered");
    if (atomic_load(&mode) == ACS_FAKE_TRANSCRIBE_OOM) return fail(AKC_OUT_OF_MEMORY, "CUDA out of memory at voz.cu:1: cudaGraphInstantiate");
    for (int w = 0; w < nwin; w++) {
        if (!windows[w] || samples[w] < 1 || samples[w] > 240000) return fail(AKC_BAD_ARGUMENT, "a bad window");
        int n = samples[w] / 16000;
        if (n > max_tokens) n = max_tokens;
        const int id = 1000 * ((int)(windows[w][0] * 64.f) & 7);
        counts[w] = n;
        for (int t = 0; t < n; t++) {
            tokens[w * max_tokens + t] = id + samples[w] % 100 + t;
            frames[w * max_tokens + t] = 12 * t;
            durations[w * max_tokens + t] = 3;
        }
    }
    atomic_fetch_add(&s->count, 1);
    return AKC_OK;
}

/* A staging: akc_stage_audio copies the recording, akc_stage_mel checks and keeps the windows, and akc_transcribe_staged
 * gives fake_transcribe's tokens from the copy, so a test can tell a staged transcription from the recording it came from.
 * Any other call on the stream would drop it; the fake's other calls ignore it. */
static akc_status fake_stage_begin(akc_stream *s, long audio_samples, int timeout_ms) {
    (void)timeout_ms;
    if (audio_samples < 1) return fail(AKC_BAD_ARGUMENT, "audio_samples");
    free(s->audio);
    s->audio = NULL;
    s->n = audio_samples;
    s->known = 0;
    atomic_store(&s->staging, 1);
    atomic_fetch_add(&stagings, 1);
    return AKC_OK;
}

static akc_status fake_stage_audio(akc_stream *s, const float *audio, int timeout_ms) {
    (void)timeout_ms;
    if (atomic_load(&s->staging) != 1 || s->audio) return fail(AKC_BAD_ARGUMENT, "akc_stage_audio needs akc_stage_begin first");
    call_delay();
    float *copy = malloc((size_t)s->n * sizeof *copy);
    if (!copy) return fail(AKC_OUT_OF_MEMORY, "out of host memory");
    memcpy(copy, audio, (size_t)s->n * sizeof *copy);
    s->audio = copy;
    atomic_fetch_add(&s->count, 1);
    if (atomic_load(&mode) == ACS_FAKE_STAGE_LOST) return fail(AKC_DEVICE_LOST, "an illegal memory access was encountered");
    atomic_store(&s->staging, 2);
    return AKC_OK;
}

static akc_status fake_stage_mel(akc_stream *s, int first, int nwin, const long *starts, const int *samples) {
    if (atomic_load(&s->staging) < 1) return fail(AKC_BAD_ARGUMENT, "no staging");
    if (first != s->known || nwin < 1 || first + nwin > AKC_MAX_WINDOWS) return fail(AKC_BAD_ARGUMENT, "windows out of order");
    for (int w = 0; w < nwin; w++) {
        if (starts[w] < 0 || samples[w] < 1 || samples[w] > 240000 || starts[w] + samples[w] > s->n)
            return fail(AKC_BAD_ARGUMENT, "a window past the recording");
        s->starts[first + w] = starts[w];
        s->samples[first + w] = samples[w];
    }
    s->known = first + nwin;
    atomic_fetch_add(&staged_mels, nwin);
    return AKC_OK;
}

static akc_status fake_transcribe_staged(akc_stream *s, int nwin, const long *starts, const int *samples, int max_tokens,
                                         int *counts, int *tokens, int *frames, int *durations, int timeout_ms) {
    if (atomic_load(&s->staging) != 2) return fail(AKC_BAD_ARGUMENT, "akc_transcribe_staged needs the staged audio up");
    if (nwin < s->known) return fail(AKC_BAD_ARGUMENT, "fewer windows than staged");
    for (int w = 0; w < s->known; w++)
        if (starts[w] != s->starts[w] || samples[w] != s->samples[w]) return fail(AKC_BAD_ARGUMENT, "a window changed");
    atomic_store(&s->staging, 0);
    atomic_fetch_add(&staged_calls, 1);
    return fake_transcribe(s, s->audio, s->n, nwin, starts, samples, max_tokens, counts, tokens, frames, durations, timeout_ms);
}

static akc_status fake_encode_audio(akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                                    const int *samples, float *out, int timeout_ms) {
    (void)audio; (void)audio_samples; (void)starts;
    (void)timeout_ms;
    atomic_fetch_add(&s->count, 1);
    for (int w = 0; w < nwin; w++) {
        int k = fake_frames(fake_mel_frames(samples[w]));
        for (int t = 0; t < k; t++)
            for (int j = 0; j < FAKE_WIDTH; j++) out[t * FAKE_WIDTH + j] = (float)(t + j);
        out += (size_t)k * FAKE_WIDTH;
    }
    return AKC_OK;
}

static akc_status fake_decode(akc_stream *s, const float *proj, int nwin, const int *valid, int max_tokens, int *counts,
                              int *tokens, int *frames, int *durations, int timeout_ms) {
    (void)s; (void)proj; (void)valid; (void)max_tokens; (void)tokens; (void)frames; (void)durations; (void)timeout_ms;
    for (int w = 0; w < nwin; w++) counts[w] = 0;
    return AKC_OK;
}

static void fake_progress(const akc_stream *s, uint64_t *count, const char **stage) {
    *count = atomic_load(&((akc_stream *)s)->count);
    *stage = "encoder";
}

struct akc_decoder { int device; };

int acs_fake_decoder_opens(void) { return atomic_load(&dec_opens); }
int acs_fake_decoder_closes(void) { return atomic_load(&dec_closes); }
int acs_fake_decoder_generates(void) { return atomic_load(&dec_generates); }

int acs_fake_reply(const int *prompt, int n, int max_new, const int *stops, int nstops, int *out, int *stopped) {
    long sum = 0;
    for (int i = 0; i < n; i++) sum += prompt[i];
    *stopped = 0;
    int k = 0;
    for (int i = 0; i < max_new && n + i <= ACS_FAKE_CONTEXT; i++) {
        int t = (int)((sum + 7L * i) % ACS_FAKE_VOCAB);
        for (int s = 0; s < nstops; s++)
            if (stops[s] == t) { *stopped = 1; return k; }
        out[k++] = t;
    }
    return k;
}

static akc_status fake_decoder_open(const akc_decoder_options *o, akc_decoder **out, akc_decoder_info *info) {
    *out = NULL;
    if (info) memset(info, 0, sizeof *info);
    if (!o || o->struct_size < (int)sizeof *o || !o->path) return fail(AKC_BAD_ARGUMENT, "bad options");
    if (atomic_load(&mode) == ACS_FAKE_NO_DRIVER) return fail(AKC_NO_DRIVER, "libcuda.so.1: cannot open shared object file");
    if (atomic_load(&mode) == ACS_FAKE_DECODER_BAD_FILE) return fail(AKC_BAD_WEIGHTS, "title.antk is family 1, not a decoder");
    if (o->device == 1 && atomic_load(&mode) == ACS_FAKE_TURING) return fail(AKC_ARCH_UNSUPPORTED, "compute capability 7.5");
    atomic_fetch_add(&dec_opens, 1);
    last_device = o->device;
    snprintf(last_weights, sizeof last_weights, "%s", o->path);
    *out = calloc(1, sizeof **out);
    (*out)->device = o->device;
    if (info) { info->vocab = ACS_FAKE_VOCAB; info->context = ACS_FAKE_CONTEXT; info->layers = 2; info->max_stops = 8; }
    return AKC_OK;
}

static akc_status fake_decoder_generate(akc_decoder *d, const int32_t *prompt, int n, int max_new, const int32_t *stops,
                                        int nstops, int32_t *tokens, int *count, int *stopped, int timeout_ms) {
    (void)d;
    (void)timeout_ms;
    *count = 0;
    *stopped = 0;
    atomic_fetch_add(&dec_generates, 1);
    if (n < 1 || n > ACS_FAKE_CONTEXT || max_new < 0) return fail(AKC_BAD_ARGUMENT, "bad prompt");
    for (int i = 0; i < n; i++)
        if (prompt[i] < 0 || prompt[i] >= ACS_FAKE_VOCAB) return fail(AKC_BAD_ARGUMENT, "a token past the vocabulary");
    switch (atomic_load(&mode)) {
    case ACS_FAKE_DECODER_TIMEOUT: return fail(AKC_TIMEOUT, "the GPU passed the call's deadline");
    case ACS_FAKE_DECODER_LOST: return fail(AKC_DEVICE_LOST, "an illegal memory access was encountered");
    case ACS_FAKE_DECODER_SLOW:
#if !defined(_WIN32)
        usleep(300 * 1000);
#endif
        break;
    default: break;
    }
    int file_stop = 0;
    int k = acs_fake_reply(prompt, n, max_new, stops ? stops : &file_stop, stops ? nstops : 1, tokens, stopped);
    if (atomic_load(&mode) == ACS_FAKE_DECODER_WRONG && k > 0) tokens[0] = (tokens[0] + 1) % ACS_FAKE_VOCAB;
    if (atomic_load(&mode) == ACS_FAKE_DECODER_NON_FINITE && k > 2) {
        *count = 2;
        *stopped = 0;
        return fail(AKC_NON_FINITE, "a non-finite logit at step 2");
    }
    *count = k;
    return AKC_OK;
}

static void fake_decoder_close(akc_decoder *d) { atomic_fetch_add(&dec_closes, 1); free(d); }

void *acs_fake_resolve(void *ctx, const char *symbol) {
    (void)ctx;
    static const struct { const char *name; void *fn; } table[] = {
        {"akc_abi_version", (void *)fake_abi},
        {"akc_build_info", (void *)fake_build},
        {"akc_process_lost", (void *)fake_process_lost},
        {"akc_last_error", (void *)fake_last_error},
        {"akc_device_count", (void *)fake_device_count},
        {"akc_device_info_get", (void *)fake_device_info},
        {"akc_model_open", (void *)fake_model_open},
        {"akc_model_close", (void *)fake_model_close},
        {"akc_model_max_windows", (void *)fake_model_max_windows},
        {"akc_stream_create", (void *)fake_stream_create},
        {"akc_stream_create_numerics", (void *)fake_stream_create_numerics},
        {"akc_stream_destroy", (void *)fake_stream_destroy},
        {"akc_encode", (void *)fake_encode},
        {"akc_encoder_frames", (void *)fake_frames},
        {"akc_projection_width", (void *)fake_width},
        {"akc_stream_progress", (void *)fake_progress},
        {"akc_decode", (void *)fake_decode},
        {"akc_encode_audio", (void *)fake_encode_audio},
        {"akc_transcribe", (void *)fake_transcribe},
        {"akc_transcribe_windows", (void *)fake_transcribe_windows},
        {"akc_stage_begin", (void *)fake_stage_begin},
        {"akc_stage_audio", (void *)fake_stage_audio},
        {"akc_stage_mel", (void *)fake_stage_mel},
        {"akc_transcribe_staged", (void *)fake_transcribe_staged},
        {"akc_mel_frames", (void *)fake_mel_frames},
        {"akc_valid_frames", (void *)fake_valid_frames},
        {"akc_attended_frames", (void *)fake_attended_frames},
        {"akc_decoder_open", (void *)fake_decoder_open},
        {"akc_decoder_generate", (void *)fake_decoder_generate},
        {"akc_decoder_close", (void *)fake_decoder_close},
    };
    if (atomic_load(&mode) == ACS_FAKE_MISSING_SYMBOL && strcmp(symbol, "akc_encode") == 0) return NULL;
    if (atomic_load(&mode) == ACS_FAKE_NO_DECODER && strncmp(symbol, "akc_decoder_", 12) == 0) return NULL;
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (strcmp(table[i].name, symbol) == 0) return table[i].fn;
    return NULL;
}
