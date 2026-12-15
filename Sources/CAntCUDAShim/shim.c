#include "antcuda_shim.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__) && !defined(__ANDROID__)
#define ACS_DLOPEN 1
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#define ACS_WIN32_DL 1
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#endif
#if !defined(_WIN32)
#define ACS_THREADS 1
#include <errno.h>
#include <pthread.h>
#include <time.h>
#endif

#define ACS_FNS(X)                                                                                                      \
    X(int, akc_abi_version, (void))                                                                                     \
    X(const char *, akc_build_info, (void))                                                                             \
    X(int, akc_process_lost, (void))                                                                                    \
    X(const char *, akc_last_error, (void))                                                                             \
    X(akc_status, akc_device_count, (int *))                                                                            \
    X(akc_status, akc_device_info_get, (int, akc_device_info *))                                                        \
    X(akc_status, akc_model_open, (const akc_options *, akc_model **))                                                  \
    X(void, akc_model_close, (akc_model *))                                                                             \
    X(int, akc_model_max_windows, (const akc_model *))                                                                  \
    X(akc_status, akc_stream_create, (akc_model *, akc_stream **))                                                      \
    X(akc_status, akc_stream_create_numerics, (akc_model *, const char *, akc_stream **))                               \
    X(void, akc_stream_destroy, (akc_stream *))                                                                         \
    X(akc_status, akc_encode, (akc_stream *, const float *, int, const int *, const int *, float *, int))               \
    X(int, akc_encoder_frames, (int))                                                                                   \
    X(int, akc_projection_width, (void))                                                                                \
    X(akc_status, akc_decode, (akc_stream *, const float *, int, const int *, int, int *, int *, int *, int *, int))    \
    X(akc_status, akc_encode_audio, (akc_stream *, const float *, long, int, const long *, const int *, float *, int)) \
    X(akc_status, akc_transcribe, (akc_stream *, const float *, long, int, const long *, const int *, int, int *, int *, \
                                   int *, int *, int))                                                                  \
    X(akc_status, akc_transcribe_windows, (akc_stream *, int, const float *const *, const int *, int, int *, int *, int *, \
                                           int *, int))                                                                 \
    X(akc_status, akc_stage_begin, (akc_stream *, long, int))                                                           \
    X(akc_status, akc_stage_audio, (akc_stream *, const float *, int))                                                  \
    X(akc_status, akc_stage_mel, (akc_stream *, int, int, const long *, const int *))                                   \
    X(akc_status, akc_transcribe_staged, (akc_stream *, int, const long *, const int *, int, int *, int *, int *, int *, int)) \
    X(int, akc_mel_frames, (int))                                                                                       \
    X(int, akc_valid_frames, (int))                                                                                     \
    X(int, akc_attended_frames, (int))                                                                                  \
    X(void, akc_stream_progress, (const akc_stream *, uint64_t *, const char **))

/* The text decoder's calls came after ABI 3: a library from before them lacks them, and the shim still loads it. */
#define ACS_OPTIONAL_FNS(X)                                                                                             \
    X(akc_status, akc_decoder_open, (const akc_decoder_options *, akc_decoder **, akc_decoder_info *))                  \
    X(akc_status, akc_decoder_generate,                                                                                 \
      (akc_decoder *, const int32_t *, int, int, const int32_t *, int, int32_t *, int *, int *, int))                   \
    X(void, akc_decoder_close, (akc_decoder *))                                                                         \
    X(int, akc_llm_abi_version, (void))                                                                                 \
    X(akc_status, akc_llm_open, (const akc_llm_options *, akc_llm **, akc_llm_info *))                                  \
    X(akc_status, akc_llm_reset, (akc_llm *))                                                                           \
    X(akc_status, akc_llm_rewind, (akc_llm *, int))                                                                     \
    X(akc_status, akc_llm_generate,                                                                                     \
      (akc_llm *, const int32_t *, int, int, const int32_t *, int, int32_t *, int *, int *, akc_llm_token_cb, void *, int)) \
    X(akc_status, akc_llm_generate_diffusion,                                                                           \
      (akc_llm *, const int32_t *, int, int, const int32_t *, int, const akc_llm_diffusion_options *, int32_t *, int *, \
       int *, akc_llm_diffusion_stats *, akc_llm_token_cb, akc_llm_diffusion_step_cb, void *, int))                     \
    X(void, akc_llm_close, (akc_llm *))

struct acs_lib {
#define ACS_FIELD(ret, name, args) ret(*name) args;
    ACS_FNS(ACS_FIELD)
    ACS_OPTIONAL_FNS(ACS_FIELD)
#undef ACS_FIELD
    void *dl;
    atomic_int lost;  // written by a timed-out call or a listing's deadline, read by every stream and progress check
};

static void say(char *err, int errlen, const char *fmt, const char *a, const char *b) {
    if (err && errlen > 0) snprintf(err, (size_t)errlen, fmt, a ? a : "", b ? b : "");
}

static int resolve_all(acs_lib *l, acs_resolve resolve, void *ctx, char *err, int errlen) {
#define ACS_RESOLVE(ret, name, args)                                                                                    \
    l->name = (ret(*) args)resolve(ctx, #name);                                                                         \
    if (!l->name) { say(err, errlen, "libantcuda.so has no %s%s", #name, NULL); return AKC_NO_LIBRARY; }
    ACS_FNS(ACS_RESOLVE)
#undef ACS_RESOLVE
#define ACS_RESOLVE_OPTIONAL(ret, name, args) l->name = (ret(*) args)resolve(ctx, #name);
    ACS_OPTIONAL_FNS(ACS_RESOLVE_OPTIONAL)
#undef ACS_RESOLVE_OPTIONAL
    /* all three or none: a library with only some of them is treated as one without the decoder */
    if (!l->akc_decoder_open || !l->akc_decoder_generate || !l->akc_decoder_close) {
        l->akc_decoder_open = NULL;
        l->akc_decoder_generate = NULL;
        l->akc_decoder_close = NULL;
    }
    if (!l->akc_llm_abi_version || !l->akc_llm_open || !l->akc_llm_reset || !l->akc_llm_generate || !l->akc_llm_close ||
        l->akc_llm_abi_version() != AKC_LLM_ABI_VERSION) {
        l->akc_llm_abi_version = NULL;
        l->akc_llm_open = NULL;
        l->akc_llm_reset = NULL;
        l->akc_llm_rewind = NULL;
        l->akc_llm_generate = NULL;
        l->akc_llm_generate_diffusion = NULL;
        l->akc_llm_close = NULL;
    }
    int abi = l->akc_abi_version();
    if (abi != AKC_ABI_VERSION) {
        char have[16], want[16];
        snprintf(have, sizeof have, "%d", abi);
        snprintf(want, sizeof want, "%d", AKC_ABI_VERSION);
        say(err, errlen, "libantcuda.so has ABI %s, this SDK needs %s", have, want);
        return AKC_NO_LIBRARY;
    }
    return AKC_OK;
}

int acs_open_resolver(acs_resolve resolve, void *ctx, acs_lib **out, char *err, int errlen) {
    *out = NULL;
    acs_lib *l = calloc(1, sizeof *l);
    if (!l) { say(err, errlen, "out of memory%s%s", NULL, NULL); return AKC_OUT_OF_MEMORY; }
    atomic_init(&l->lost, 0);
    int r = resolve_all(l, resolve, ctx, err, errlen);
    if (r != AKC_OK) { free(l); return r; }
    *out = l;
    return AKC_OK;
}

#if ACS_DLOPEN
static void *dl_resolve(void *ctx, const char *symbol) { return dlsym(ctx, symbol); }

/* Where dlopen would find libantcuda.so: LD_LIBRARY_PATH's folders, then the usual library folders. 0 when none holds
 * it; dlopen then searches its own cache by name. */
static int find_library_named(const char *soname, char *out, size_t size) {
    static const char *const usual[] = {"/usr/local/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64",
                                        "/usr/lib", "/lib/x86_64-linux-gnu", "/lib/aarch64-linux-gnu", "/lib64", "/lib"};
    const char *env = getenv("LD_LIBRARY_PATH");
    for (const char *d = env; d && *d;) {
        const char *end = strchr(d, ':');
        size_t n = end ? (size_t)(end - d) : strlen(d);
        if (n > 0 && (size_t)snprintf(out, size, "%.*s/%s", (int)n, d, soname) < size && access(out, F_OK) == 0) return 1;
        d = end ? end + 1 : NULL;
    }
    for (size_t i = 0; i < sizeof usual / sizeof usual[0]; i++) {
        if ((size_t)snprintf(out, size, "%s/%s", usual[i], soname) < size && access(out, F_OK) == 0) return 1;
    }
    return 0;
}
static int find_library(char *out, size_t size) { return find_library_named("libantcuda.so", out, size); }

/* Whether the file at `p` holds every byte its loaded segments name. dlopen maps a shared object's segments by their
 * headers, so one cut short (a partial copy, a full disk) maps past the end of its file, and the first touch there
 * raises SIGBUS inside dlopen: the process dies instead of getting an error. 0 and why when it's damaged; 1 when it's
 * whole, or when it can't be read, which dlopen then reports itself. */
static int elf_whole(const char *p, char *why, size_t size) {
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 1;
    struct stat st;
    Elf64_Ehdr h;
    int ok = 1;
    if (fstat(fd, &st) != 0) { close(fd); return 1; }
    const uint64_t bytes = (uint64_t)st.st_size;
    if (pread(fd, &h, sizeof h, 0) != (ssize_t)sizeof h || memcmp(h.e_ident, ELFMAG, SELFMAG) != 0 ||
        h.e_ident[EI_CLASS] != ELFCLASS64 || h.e_phentsize != sizeof(Elf64_Phdr)) {
        snprintf(why, size, "not a 64-bit ELF shared object (%llu bytes)", (unsigned long long)bytes);
        ok = 0;
    } else if (h.e_phoff > bytes || (uint64_t)h.e_phnum * sizeof(Elf64_Phdr) > bytes - h.e_phoff) {
        snprintf(why, size, "its program headers run past its %llu bytes", (unsigned long long)bytes);
        ok = 0;
    } else {
        for (int i = 0; ok && i < h.e_phnum; i++) {
            Elf64_Phdr ph;
            if (pread(fd, &ph, sizeof ph, (off_t)(h.e_phoff + (uint64_t)i * sizeof ph)) != (ssize_t)sizeof ph) { ok = 0; break; }
            if ((ph.p_type == PT_LOAD || ph.p_type == PT_DYNAMIC) && (ph.p_offset > bytes || ph.p_filesz > bytes - ph.p_offset)) {
                snprintf(why, size, "its segments need %llu bytes and the file has %llu",
                         (unsigned long long)(ph.p_offset + ph.p_filesz), (unsigned long long)bytes);
                ok = 0;
            }
        }
        if (!ok && !*why) snprintf(why, size, "its program headers can't be read");
    }
    close(fd);
    return ok;
}
#elif ACS_WIN32_DL
static void *win_resolve(void *ctx, const char *symbol) { return (void *)GetProcAddress((HMODULE)ctx, symbol); }
#endif

static int resolve_llm_only(acs_lib *l, acs_resolve resolve, void *ctx, char *err, int errlen) {
    l->akc_last_error = (const char *(*)(void))resolve(ctx, "akc_last_error");
    l->akc_process_lost = (int (*)(void))resolve(ctx, "akc_process_lost");
    l->akc_llm_abi_version = (int (*)(void))resolve(ctx, "akc_llm_abi_version");
    l->akc_llm_open = (akc_status (*)(const akc_llm_options *, akc_llm **, akc_llm_info *))resolve(ctx, "akc_llm_open");
    l->akc_llm_reset = (akc_status (*)(akc_llm *))resolve(ctx, "akc_llm_reset");
    l->akc_llm_rewind = (akc_status (*)(akc_llm *, int))resolve(ctx, "akc_llm_rewind");
    l->akc_llm_generate = (akc_status (*)(akc_llm *, const int32_t *, int, int, const int32_t *, int, int32_t *, int *, int *,
                                          akc_llm_token_cb, void *, int))resolve(ctx, "akc_llm_generate");
    l->akc_llm_generate_diffusion = (akc_status (*)(akc_llm *, const int32_t *, int, int, const int32_t *, int,
                                                    const akc_llm_diffusion_options *, int32_t *, int *, int *,
                                                    akc_llm_diffusion_stats *, akc_llm_token_cb,
                                                    akc_llm_diffusion_step_cb, void *, int))resolve(ctx, "akc_llm_generate_diffusion");
    l->akc_llm_close = (void (*)(akc_llm *))resolve(ctx, "akc_llm_close");
    if (!l->akc_last_error || !l->akc_process_lost || !l->akc_llm_abi_version || !l->akc_llm_open ||
        !l->akc_llm_reset || !l->akc_llm_generate || !l->akc_llm_close) {
        say(err, errlen, "CUDA LLM library is missing required akc_llm_* exports%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    int abi = l->akc_llm_abi_version();
    if (abi != AKC_LLM_ABI_VERSION) {
        char have[16], want[16];
        snprintf(have, sizeof have, "%d", abi);
        snprintf(want, sizeof want, "%d", AKC_LLM_ABI_VERSION);
        say(err, errlen, "CUDA LLM library has ABI %s, this SDK needs %s", have, want);
        return AKC_NO_LIBRARY;
    }
    return AKC_OK;
}

int acs_open_library(const char *path, acs_lib **out, char *err, int errlen) {
    *out = NULL;
#if ACS_DLOPEN
    /* The file dlopen will map, checked first: a damaged one is an error here rather than a crash in dlopen. */
    char found[4096], why[160] = "";
    const int named = path && *path, have = named || find_library(found, sizeof found);
    const char *p = named ? path : have ? found : "libantcuda.so";
    if (have && !elf_whole(p, why, sizeof why)) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "libantcuda.so at %s is damaged: %s", p, why);
        return AKC_NO_LIBRARY;
    }
    void *dl = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        const char *why = dlerror();
        say(err, errlen, "can't load libantcuda.so: %s%s", why ? why : p, NULL);
        return AKC_NO_LIBRARY;
    }
    int r = acs_open_resolver(dl_resolve, dl, out, err, errlen);
    if (r != AKC_OK) { dlclose(dl); return r; }
    (*out)->dl = dl;
    return AKC_OK;
#elif ACS_WIN32_DL
    const char *p = (path && *path) ? path : "antcuda.dll";
    HMODULE hm = LoadLibraryA(p);
    if (!hm) {
        char code[32];
        snprintf(code, sizeof code, "error %lu", (unsigned long)GetLastError());
        say(err, errlen, "can't load %s: %s", p, code);
        return AKC_NO_LIBRARY;
    }
    int r = acs_open_resolver(win_resolve, (void *)hm, out, err, errlen);
    if (r != AKC_OK) { FreeLibrary(hm); return r; }
    (*out)->dl = (void *)hm;
    return AKC_OK;
#else
    (void)path;
    say(err, errlen, "CUDA runs only on Linux and Windows%s%s", NULL, NULL);
    return AKC_NO_LIBRARY;
#endif
}

int acs_open_llm_library(const char *path, acs_lib **out, char *err, int errlen) {
    *out = NULL;
    const char *envPath = (!path || !*path) ? getenv("ANT_CUDA_LLM_LIB") : NULL;
    const char *req = (path && *path) ? path : (envPath && *envPath ? envPath : NULL);
#if ACS_DLOPEN
    const char *candidates[2] = {req ? req : "libantcuda_llm.so", req ? NULL : "libantcuda.so"};
    for (int i = 0; i < 2 && candidates[i]; i++) {
        char found[4096], why[160] = "";
        int named = (i == 0 && req != NULL);
        int have = named || find_library_named(candidates[i], found, sizeof found);
        const char *p = named ? candidates[i] : (have ? found : candidates[i]);
        if (have && !elf_whole(p, why, sizeof why)) {
            if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s is damaged: %s", p, why);
            continue;
        }
        void *dl = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        if (!dl) {
            const char *dlerr = dlerror();
            say(err, errlen, "can't load %s: %s", p, dlerr ? dlerr : "not found");
            continue;
        }
        acs_lib *l = calloc(1, sizeof *l);
        if (!l) { dlclose(dl); return AKC_OUT_OF_MEMORY; }
        atomic_init(&l->lost, 0);
        int r = resolve_llm_only(l, dl_resolve, dl, err, errlen);
        if (r == AKC_OK) {
            l->dl = dl;
            *out = l;
            return AKC_OK;
        }
        free(l);
        dlclose(dl);
    }
    return AKC_NO_LIBRARY;
#elif ACS_WIN32_DL
    const char *candidates[2] = {req ? req : "antcuda_llm.dll", req ? NULL : "antcuda.dll"};
    for (int i = 0; i < 2 && candidates[i]; i++) {
        HMODULE hm = LoadLibraryA(candidates[i]);
        if (!hm) {
            char code[32];
            snprintf(code, sizeof code, "error %lu", (unsigned long)GetLastError());
            say(err, errlen, "can't load %s: %s", candidates[i], code);
            continue;
        }
        acs_lib *l = calloc(1, sizeof *l);
        if (!l) { FreeLibrary(hm); return AKC_OUT_OF_MEMORY; }
        atomic_init(&l->lost, 0);
        int r = resolve_llm_only(l, win_resolve, (void *)hm, err, errlen);
        if (r == AKC_OK) {
            l->dl = (void *)hm;
            *out = l;
            return AKC_OK;
        }
        free(l);
        FreeLibrary(hm);
    }
    return AKC_NO_LIBRARY;
#else
    (void)req;
    say(err, errlen, "CUDA LLM runs only on Linux and Windows%s%s", NULL, NULL);
    return AKC_NO_LIBRARY;
#endif
}

void acs_release(acs_lib *l) {
    if (!l) return;
#if ACS_DLOPEN
    // A lost library may still have a thread inside it (a hung cuInit or kernel): keep its code mapped.
    if (l->dl && !acs_lost(l)) dlclose(l->dl);
#elif ACS_WIN32_DL
    if (l->dl && !acs_lost(l)) FreeLibrary((HMODULE)l->dl);
#endif
    free(l);
}

int acs_lost(acs_lib *l) {
    if (atomic_load(&l->lost)) return 1;
    if (l->akc_process_lost()) { atomic_store(&l->lost, 1); return 1; }
    return 0;
}

const char *acs_build_info(acs_lib *l) {
    const char *s = l->akc_build_info();
    return s ? s : "";
}

/* A status from the library: copies its error text, and marks the handle lost on a lost device or a timeout. */
static int status(acs_lib *l, int r, const char *call, char *err, int errlen) {
    if (r == AKC_OK) return r;
    if (r == AKC_DEVICE_LOST || r == AKC_TIMEOUT) atomic_store(&l->lost, 1);
    const char *why = l->akc_last_error();
    say(err, errlen, "%s: %s", call, why && *why ? why : "failed");
    return r;
}

#define ACS_GUARD(l, err, errlen)                                                                                       \
    if (acs_lost(l)) { say(err, errlen, "the CUDA device is lost for this process%s%s", NULL, NULL); return AKC_DEVICE_LOST; }

#if ACS_THREADS
/* akc_device_count on its own thread. On a timeout the caller returns and the thread keeps the job, freed by
 * whichever side finishes last. */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    /* The functions, not the handle: the caller may release the handle while this thread still waits in cuInit. */
    akc_status (*count)(int *);
    const char *(*last_error)(void);
    int n, r, done, refs;
    char text[256];
} count_job;

static void job_unref(count_job *j) {
    pthread_mutex_lock(&j->mu);
    int last = --j->refs == 0;
    pthread_mutex_unlock(&j->mu);
    if (last) { pthread_mutex_destroy(&j->mu); pthread_cond_destroy(&j->cv); free(j); }
}

static void *count_main(void *p) {
    count_job *j = p;
    int n = 0;
    int r = j->count(&n);
    const char *why = r == AKC_OK ? NULL : j->last_error();
    pthread_mutex_lock(&j->mu);
    j->n = n;
    j->r = r;
    if (why) snprintf(j->text, sizeof j->text, "%s", why);
    j->done = 1;
    pthread_cond_broadcast(&j->cv);
    pthread_mutex_unlock(&j->mu);
    job_unref(j);
    return NULL;
}
#endif

int acs_device_count(acs_lib *l, int timeout_ms, int *n, char *err, int errlen) {
    *n = 0;
    ACS_GUARD(l, err, errlen)
#if ACS_THREADS
    count_job *j = calloc(1, sizeof *j);
    if (!j) return AKC_OUT_OF_MEMORY;
    pthread_mutex_init(&j->mu, NULL);
    pthread_cond_init(&j->cv, NULL);
    j->count = l->akc_device_count;
    j->last_error = l->akc_last_error;
    j->refs = 2;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t t;
    int started = pthread_create(&t, &attr, count_main, j) == 0;
    pthread_attr_destroy(&attr);
    if (!started) {
        j->refs = 1;
        job_unref(j);
        say(err, errlen, "can't start a thread to list CUDA devices%s%s", NULL, NULL);
        return AKC_INTERNAL;
    }
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    int ms = timeout_ms > 0 ? timeout_ms : 10000;
    until.tv_sec += ms / 1000;
    until.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (until.tv_nsec >= 1000000000L) { until.tv_sec++; until.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&j->mu);
    while (!j->done) {
        if (pthread_cond_timedwait(&j->cv, &j->mu, &until) == ETIMEDOUT && !j->done) break;
    }
    int done = j->done, r = j->r, count = j->n;
    char text[256];
    snprintf(text, sizeof text, "%s", j->text);
    pthread_mutex_unlock(&j->mu);
    job_unref(j);
    if (!done) {
        atomic_store(&l->lost, 1);
        char limit[16];
        snprintf(limit, sizeof limit, "%d", ms);
        say(err, errlen, "listing CUDA devices took over %sms%s", limit, NULL);
        return AKC_TIMEOUT;
    }
    if (r == AKC_DEVICE_LOST || r == AKC_TIMEOUT) atomic_store(&l->lost, 1);
    if (r != AKC_OK) { say(err, errlen, "akc_device_count: %s%s", text[0] ? text : "failed", NULL); return r; }
    *n = count;
    return AKC_OK;
#else
    (void)timeout_ms;
    return status(l, l->akc_device_count(n), "akc_device_count", err, errlen);
#endif
}

int acs_device_info(acs_lib *l, int device, akc_device_info *out, char *err, int errlen) {
    memset(out, 0, sizeof *out);
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_device_info_get(device, out), "akc_device_info_get", err, errlen);
    out->name[sizeof out->name - 1] = 0;
    return r;
}

int acs_driver_build(char *out, int len) {
    if (len <= 0) return 0;
    out[0] = 0;
#if ACS_DLOPEN
    FILE *f = fopen("/sys/module/nvidia/version", "r");
    if (!f) return 0;
    int ok = fgets(out, len, f) != NULL;
    fclose(f);
    if (!ok) { out[0] = 0; return 0; }
    out[strcspn(out, " \r\n")] = 0;
    return out[0] != 0;
#else
    return 0;
#endif
}

int acs_model_open(acs_lib *l, const akc_options *o, akc_model **out, char *err, int errlen) {
    *out = NULL;
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_model_open(o, out), "akc_model_open", err, errlen);
    if (r != AKC_OK) *out = NULL;
    return r;
}

void acs_model_close(acs_lib *l, akc_model *m) {
    if (m && !acs_lost(l)) l->akc_model_close(m);
}

int acs_model_max_windows(acs_lib *l, const akc_model *m) { return m && !acs_lost(l) ? l->akc_model_max_windows(m) : 0; }

int acs_stream_create(acs_lib *l, akc_model *m, akc_stream **out, char *err, int errlen) {
    *out = NULL;
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_stream_create(m, out), "akc_stream_create", err, errlen);
    if (r != AKC_OK) *out = NULL;
    return r;
}

int acs_stream_create_numerics(acs_lib *l, akc_model *m, const char *numerics, akc_stream **out, char *err, int errlen) {
    *out = NULL;
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_stream_create_numerics(m, numerics, out), "akc_stream_create_numerics", err, errlen);
    if (r != AKC_OK) *out = NULL;
    return r;
}

void acs_stream_destroy(acs_lib *l, akc_stream *s) {
    if (s && !acs_lost(l)) l->akc_stream_destroy(s);
}

int acs_encode(acs_lib *l, akc_stream *s, const float *feats, int nwin, const int *mel_frames, const int *keys, float *out,
               int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_encode(s, feats, nwin, mel_frames, keys, out, timeout_ms), "akc_encode", err, errlen);
}

int acs_decode(acs_lib *l, akc_stream *s, const float *proj, int nwin, const int *valid, int max_tokens, int *counts,
               int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_decode(s, proj, nwin, valid, max_tokens, counts, tokens, token_frames, token_durations, timeout_ms),
                  "akc_decode", err, errlen);
}

int acs_encode_audio(acs_lib *l, akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                     const int *samples, float *out, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_encode_audio(s, audio, audio_samples, nwin, starts, samples, out, timeout_ms), "akc_encode_audio", err, errlen);
}

int acs_transcribe(acs_lib *l, akc_stream *s, const float *audio, long audio_samples, int nwin, const long *starts,
                   const int *samples, int max_tokens, int *counts, int *tokens, int *token_frames, int *token_durations,
                   int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_transcribe(s, audio, audio_samples, nwin, starts, samples, max_tokens, counts, tokens, token_frames,
                                       token_durations, timeout_ms),
                  "akc_transcribe", err, errlen);
}

int acs_transcribe_windows(acs_lib *l, akc_stream *s, int nwin, const float *const *windows, const int *samples, int max_tokens,
                           int *counts, int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_transcribe_windows(s, nwin, windows, samples, max_tokens, counts, tokens, token_frames, token_durations,
                                               timeout_ms),
                  "akc_transcribe_windows", err, errlen);
}

int acs_stage_begin(acs_lib *l, akc_stream *s, long audio_samples, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_stage_begin(s, audio_samples, timeout_ms), "akc_stage_begin", err, errlen);
}

int acs_stage_audio(acs_lib *l, akc_stream *s, const float *audio, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_stage_audio(s, audio, timeout_ms), "akc_stage_audio", err, errlen);
}

int acs_stage_mel(acs_lib *l, akc_stream *s, int first, int nwin, const long *starts, const int *samples, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_stage_mel(s, first, nwin, starts, samples), "akc_stage_mel", err, errlen);
}

int acs_transcribe_staged(acs_lib *l, akc_stream *s, int nwin, const long *starts, const int *samples, int max_tokens, int *counts,
                          int *tokens, int *token_frames, int *token_durations, int timeout_ms, char *err, int errlen) {
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_transcribe_staged(s, nwin, starts, samples, max_tokens, counts, tokens, token_frames, token_durations,
                                              timeout_ms),
                  "akc_transcribe_staged", err, errlen);
}

int acs_encoder_frames(acs_lib *l, int mel_frames) { return l->akc_encoder_frames(mel_frames); }
int acs_mel_frames(acs_lib *l, int samples) { return l->akc_mel_frames(samples); }
int acs_valid_frames(acs_lib *l, int samples) { return l->akc_valid_frames(samples); }
int acs_attended_frames(acs_lib *l, int samples) { return l->akc_attended_frames(samples); }
int acs_projection_width(acs_lib *l) { return l->akc_projection_width(); }

void acs_stream_progress(acs_lib *l, const akc_stream *s, uint64_t *count, const char **stage) {
    *count = 0;
    *stage = "";
    if (!s || atomic_load(&l->lost)) return;
    const char *st = NULL;
    l->akc_stream_progress(s, count, &st);
    if (st) *stage = st;
}

int acs_has_decoder(acs_lib *l) { return l->akc_decoder_open != NULL; }

#define ACS_NEED_DECODER(l, err, errlen)                                                                                \
    if (!acs_has_decoder(l)) {                                                                                          \
        say(err, errlen, "this libantcuda.so has no text decoder (akc_decoder_open)%s%s", NULL, NULL);                  \
        return AKC_NO_LIBRARY;                                                                                          \
    }

int acs_decoder_open(acs_lib *l, const akc_decoder_options *o, akc_decoder **out, akc_decoder_info *info, char *err,
                     int errlen) {
    *out = NULL;
    if (info) memset(info, 0, sizeof *info);
    ACS_NEED_DECODER(l, err, errlen)
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_decoder_open(o, out, info), "akc_decoder_open", err, errlen);
    if (r != AKC_OK) *out = NULL;
    return r;
}

int acs_decoder_generate(acs_lib *l, akc_decoder *d, const int32_t *prompt, int prompt_len, int max_new,
                         const int32_t *stops, int nstops, int32_t *tokens, int *count, int *stopped, int timeout_ms,
                         char *err, int errlen) {
    *count = 0;
    *stopped = 0;
    ACS_NEED_DECODER(l, err, errlen)
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_decoder_generate(d, prompt, prompt_len, max_new, stops, nstops, tokens, count, stopped, timeout_ms),
                  "akc_decoder_generate", err, errlen);
}

void acs_decoder_close(acs_lib *l, akc_decoder *d) {
    if (d && acs_has_decoder(l) && !acs_lost(l)) l->akc_decoder_close(d);
}

int acs_has_llm(acs_lib *l) { return l && l->akc_llm_open != NULL; }
int acs_has_llm_diffusion(acs_lib *l) { return acs_has_llm(l) && l->akc_llm_generate_diffusion != NULL; }
int acs_has_llm_rewind(acs_lib *l) { return acs_has_llm(l) && l->akc_llm_rewind != NULL; }

#define ACS_NEED_LLM(l, err, errlen)                                                                                    \
    if (!acs_has_llm(l)) {                                                                                              \
        say(err, errlen, "this CUDA library has no LLM backend (akc_llm_open)%s%s", NULL, NULL);                        \
        return AKC_NO_LIBRARY;                                                                                          \
    }

int acs_llm_open(acs_lib *l, const akc_llm_options *o, akc_llm **out, akc_llm_info *info, char *err, int errlen) {
    *out = NULL;
    if (info) memset(info, 0, sizeof *info);
    ACS_NEED_LLM(l, err, errlen)
    ACS_GUARD(l, err, errlen)
    int r = status(l, l->akc_llm_open(o, out, info), "akc_llm_open", err, errlen);
    if (r != AKC_OK) *out = NULL;
    return r;
}

int acs_llm_reset(acs_lib *l, akc_llm *m, char *err, int errlen) {
    ACS_NEED_LLM(l, err, errlen)
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_reset(m), "akc_llm_reset", err, errlen);
}

int acs_llm_rewind(acs_lib *l, akc_llm *m, int pos, char *err, int errlen) {
    if (!acs_has_llm_rewind(l)) {
        say(err, errlen, "this CUDA library has no LLM rewind support (akc_llm_rewind)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_rewind(m, pos), "akc_llm_rewind", err, errlen);
}

int acs_llm_generate(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                     const int32_t *stops, int nstops, int32_t *tokens, int *count, int *stopped,
                     akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen) {
    if (count) *count = 0;
    if (stopped) *stopped = 0;
    ACS_NEED_LLM(l, err, errlen)
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_generate(m, prompt, prompt_len, max_new, stops, nstops, tokens, count, stopped, cb, user_ctx, timeout_ms),
                  "akc_llm_generate", err, errlen);
}

int acs_llm_generate_diffusion(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                               const int32_t *stops, int nstops, const akc_llm_diffusion_options *diff_opts,
                               int32_t *tokens, int *count, int *stopped, akc_llm_diffusion_stats *stats_out,
                               akc_llm_token_cb token_cb, akc_llm_diffusion_step_cb step_cb, void *user_ctx,
                               int timeout_ms, char *err, int errlen) {
    if (count) *count = 0;
    if (stopped) *stopped = 0;
    if (stats_out) memset(stats_out, 0, sizeof *stats_out);
    if (!acs_has_llm_diffusion(l)) {
        say(err, errlen, "this CUDA library has no diffusion LLM backend (akc_llm_generate_diffusion)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l,
                  l->akc_llm_generate_diffusion(m, prompt, prompt_len, max_new, stops, nstops, diff_opts, tokens, count,
                                                stopped, stats_out, token_cb, step_cb, user_ctx, timeout_ms),
                  "akc_llm_generate_diffusion", err, errlen);
}

void acs_llm_close(acs_lib *l, akc_llm *m) {
    if (m && acs_has_llm(l) && !acs_lost(l)) l->akc_llm_close(m);
}
