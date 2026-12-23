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
    X(int, akc_llm_can_sample, (akc_llm *, const akc_llm_sampling *))                                                   \
    X(akc_status, akc_llm_generate_sampled,                                                                             \
      (akc_llm *, const int32_t *, int, int, const int32_t *, int, const akc_llm_sampling *, int32_t *, int *, int *,   \
       akc_llm_token_cb, void *, int))                                                                                  \
    X(akc_status, akc_llm_set_speculative, (akc_llm *, int))                                                            \
    X(akc_status, akc_llm_last_spec_stats, (akc_llm *, akc_llm_spec_stats *))                                           \
    X(int, akc_llm_has_vision, (akc_llm *))                                                                             \
    X(akc_status, akc_llm_encode_vision, (akc_llm *, const float *, int, const int32_t *, int, float *, int))           \
    X(akc_status, akc_llm_generate_multimodal,                                                                          \
      (akc_llm *, const akc_llm_mm_input *, int, const int32_t *, int, const akc_llm_sampling *, int32_t *, int *,      \
       int *, akc_llm_token_cb, void *, int))                                                                           \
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
        l->akc_llm_can_sample = NULL;
        l->akc_llm_generate_sampled = NULL;
        l->akc_llm_set_speculative = NULL;
        l->akc_llm_last_spec_stats = NULL;
        l->akc_llm_has_vision = NULL;
        l->akc_llm_encode_vision = NULL;
        l->akc_llm_generate_multimodal = NULL;
        l->akc_llm_close = NULL;
    }
    /* both or neither, like the sampling pair */
    if (!l->akc_llm_set_speculative || !l->akc_llm_last_spec_stats) {
        l->akc_llm_set_speculative = NULL;
        l->akc_llm_last_spec_stats = NULL;
    }
    if (!l->akc_llm_has_vision || !l->akc_llm_encode_vision || !l->akc_llm_generate_multimodal) {
        l->akc_llm_has_vision = NULL;
        l->akc_llm_encode_vision = NULL;
        l->akc_llm_generate_multimodal = NULL;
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
    l->akc_llm_can_sample = (int (*)(akc_llm *, const akc_llm_sampling *))resolve(ctx, "akc_llm_can_sample");
    l->akc_llm_generate_sampled = (akc_status (*)(akc_llm *, const int32_t *, int, int, const int32_t *, int,
                                                  const akc_llm_sampling *, int32_t *, int *, int *, akc_llm_token_cb,
                                                  void *, int))resolve(ctx, "akc_llm_generate_sampled");
    /* both or neither: a library with one of them samples on the host like one without either */
    if (!l->akc_llm_can_sample || !l->akc_llm_generate_sampled) {
        l->akc_llm_can_sample = NULL;
        l->akc_llm_generate_sampled = NULL;
    }
    l->akc_llm_set_speculative = (akc_status (*)(akc_llm *, int))resolve(ctx, "akc_llm_set_speculative");
    l->akc_llm_last_spec_stats = (akc_status (*)(akc_llm *, akc_llm_spec_stats *))resolve(ctx, "akc_llm_last_spec_stats");
    /* both or neither: a library with one of them reports and switches no speculation, like one without either */
    if (!l->akc_llm_set_speculative || !l->akc_llm_last_spec_stats) {
        l->akc_llm_set_speculative = NULL;
        l->akc_llm_last_spec_stats = NULL;
    }
    l->akc_llm_has_vision = (int (*)(akc_llm *))resolve(ctx, "akc_llm_has_vision");
    l->akc_llm_encode_vision = (akc_status (*)(akc_llm *, const float *, int, const int32_t *, int, float *, int))
        resolve(ctx, "akc_llm_encode_vision");
    l->akc_llm_generate_multimodal = (akc_status (*)(akc_llm *, const akc_llm_mm_input *, int, const int32_t *, int,
                                                     const akc_llm_sampling *, int32_t *, int *, int *,
                                                     akc_llm_token_cb, void *, int))
        resolve(ctx, "akc_llm_generate_multimodal");
    if (!l->akc_llm_has_vision || !l->akc_llm_encode_vision || !l->akc_llm_generate_multimodal) {
        l->akc_llm_has_vision = NULL;
        l->akc_llm_encode_vision = NULL;
        l->akc_llm_generate_multimodal = NULL;
    }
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

int acs_open_llm_resolver(acs_resolve resolve, void *ctx, acs_lib **out, char *err, int errlen) {
    *out = NULL;
    acs_lib *l = calloc(1, sizeof *l);
    if (!l) { say(err, errlen, "out of memory%s%s", NULL, NULL); return AKC_OUT_OF_MEMORY; }
    atomic_init(&l->lost, 0);
    int r = resolve_llm_only(l, resolve, ctx, err, errlen);
    if (r != AKC_OK) { free(l); return r; }
    *out = l;
    return AKC_OK;
}

#if ACS_DLOPEN || ACS_WIN32_DL
/* Loading a library by path or by search. Each platform below gives is_file, open_at (load one file or name, then
 * bind it), open_searched (try each place in turn) and open_named (a path the caller chose, no search). */
typedef int (*acs_bind)(acs_lib *l, acs_resolve resolve, void *ctx, char *err, int errlen);

#define ACS_REASON 512
/* What a search reports when nothing loads: the first reason about a file that was there (damaged, another ABI, not
 * trusted), since it names the file to fix, and only failing that the first "not found". */
typedef struct {
    char specific[ACS_REASON];
    char generic[ACS_REASON];
} acs_reasons;

static void keep(char *slot, const char *why) {
    if (!*slot && why && *why) snprintf(slot, ACS_REASON, "%s", why);
}

static int give_reasons(const acs_reasons *why, char *err, int errlen) {
    say(err, errlen, "%s%s", *why->specific ? why->specific : why->generic, NULL);
    return AKC_NO_LIBRARY;
}

/* A handle around the loaded library `dl`, bound by `bind`. On failure `unload` drops the library and err names
 * `where`. */
static int bind_loaded(void *dl, acs_resolve resolve, void (*unload)(void *), const char *where, acs_bind bind,
                       acs_lib **out, char *err, int errlen) {
    acs_lib *l = calloc(1, sizeof *l);
    if (!l) {
        unload(dl);
        say(err, errlen, "out of memory%s%s", NULL, NULL);
        return AKC_OUT_OF_MEMORY;
    }
    atomic_init(&l->lost, 0);
    char why[384] = "";
    int r = bind(l, resolve, dl, why, (int)sizeof why);
    if (r != AKC_OK) {
        free(l);
        unload(dl);
        say(err, errlen, "%s: %s", where, why);
        return r;
    }
    l->dl = dl;
    *out = l;
    return AKC_OK;
}
#endif

#if ACS_DLOPEN
#define ACS_ASR_NAME "libantcuda.so"
#define ACS_LLM_NAME "libantcuda_llm.so"
#define ACS_PATH 4096

static void dl_unload(void *dl) { dlclose(dl); }

static int is_file(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

/* The running executable's folder; 0 when /proc/self/exe can't be read. The kernel resolves symlinks there, so a link
 * to the executable still names the folder the executable sits in. */
static int exe_folder(char *out, size_t size) {
    ssize_t n = readlink("/proc/self/exe", out, size - 1);
    if (n <= 0 || (size_t)n >= size - 1) return 0;
    out[n] = 0;
    char *slash = strrchr(out, '/');
    if (!slash) return 0;
    *slash = 0;
    return 1;
}

/* Whether `file` in the executable's folder `dir` may load without anyone naming it: only its owner or root may have
 * put it there. A folder every user can write (an executable copied into /tmp), a group-writable folder another user
 * owns, a file another user owns, a file every user can write and a file its group can write each let someone else
 * plant the library, so each is skipped. 0 and why when it isn't trusted. */
static int trusted_beside(const char *dir, const char *file, char *why, size_t size) {
    struct stat d, f;
    const uid_t me = geteuid();
    if (stat(dir, &d) != 0 || stat(file, &f) != 0) {
        snprintf(why, size, "its owner can't be read");
        return 0;
    }
    if (d.st_mode & S_IWOTH) {
        snprintf(why, size, "its folder is writable by every user");
        return 0;
    }
    if ((d.st_mode & S_IWGRP) && d.st_uid != me && d.st_uid != 0) {
        snprintf(why, size, "its folder is group-writable and owned by uid %u", (unsigned)d.st_uid);
        return 0;
    }
    if (f.st_uid != me && f.st_uid != 0) {
        snprintf(why, size, "it is owned by uid %u", (unsigned)f.st_uid);
        return 0;
    }
    if (f.st_mode & S_IWOTH) {
        snprintf(why, size, "it is writable by every user");
        return 0;
    }
    if (f.st_mode & S_IWGRP) {
        snprintf(why, size, "it is writable by its group");
        return 0;
    }
    return 1;
}

/* Loads `p`, a path or a bare name for dlopen's own search, and binds it. `label` names the library in messages;
 * `check` runs elf_whole first. *found is 0 only when dlopen found no file for a bare name. */
static int open_at(const char *label, const char *p, int check, acs_bind bind, acs_lib **out, char *err, int errlen,
                   int *found) {
    char why[160] = "";
    *found = 1;
    if (check && !elf_whole(p, why, sizeof why)) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s at %s is damaged: %s", label, p, why);
        return AKC_NO_LIBRARY;
    }
    void *dl = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        const char *dlerr = dlerror();
        *found = check;
        say(err, errlen, "can't load %s: %s", label, dlerr ? dlerr : p);
        return AKC_NO_LIBRARY;
    }
    return bind_loaded(dl, dl_resolve, dl_unload, p, bind, out, err, errlen);
}

/* The copy of `name` at `p`, when there is one. AKC_NO_LIBRARY keeps its reason and sends the search on. */
static int try_copy(const char *name, const char *p, acs_bind bind, acs_lib **out, acs_reasons *why, int *seen) {
    if (!is_file(p)) return AKC_NO_LIBRARY;
    *seen = 1;
    char err[ACS_REASON] = "";
    int found;
    int r = open_at(name, p, 1, bind, out, err, (int)sizeof err, &found);
    if (r == AKC_NO_LIBRARY) keep(why->specific, err);
    return r;
}

/* `name` from the first place holding a copy that loads: the executable's folder when trusted_beside allows it,
 * LD_LIBRARY_PATH's folders, the usual library folders, and last, when none of those holds the file, dlopen's own
 * search by name. A copy that fails (damaged, another ABI, not trusted) sends the search on to the next place. */
static int open_searched(const char *name, acs_bind bind, acs_lib **out, acs_reasons *why) {
    static const char *const usual[] = {"/usr/local/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu",
                                        "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu", "/lib/aarch64-linux-gnu",
                                        "/lib64", "/lib"};
    char dir[ACS_PATH], p[ACS_PATH + 64];
    int seen = 0, r;
    if (exe_folder(dir, sizeof dir) && (size_t)snprintf(p, sizeof p, "%s/%s", dir, name) < sizeof p && is_file(p)) {
        char untrusted[160];
        if (trusted_beside(dir, p, untrusted, sizeof untrusted)) {
            if ((r = try_copy(name, p, bind, out, why, &seen)) != AKC_NO_LIBRARY) return r;
        } else {
            char skipped[ACS_PATH + 256];
            seen = 1;
            snprintf(skipped, sizeof skipped, "skipped %s: %s", p, untrusted);
            keep(why->specific, skipped);
        }
    }
    for (const char *d = getenv("LD_LIBRARY_PATH"); d && *d;) {
        const char *end = strchr(d, ':');
        size_t n = end ? (size_t)(end - d) : strlen(d);
        if (n > 0 && (size_t)snprintf(p, sizeof p, "%.*s/%s", (int)n, d, name) < sizeof p &&
            (r = try_copy(name, p, bind, out, why, &seen)) != AKC_NO_LIBRARY)
            return r;
        d = end ? end + 1 : NULL;
    }
    for (size_t i = 0; i < sizeof usual / sizeof usual[0]; i++) {
        if ((size_t)snprintf(p, sizeof p, "%s/%s", usual[i], name) < sizeof p &&
            (r = try_copy(name, p, bind, out, why, &seen)) != AKC_NO_LIBRARY)
            return r;
    }
    /* dlopen's search by name would reach a file already refused above, through LD_LIBRARY_PATH or the executable's
     * run path, and map a damaged one unchecked */
    if (seen) return AKC_NO_LIBRARY;
    char err[ACS_REASON] = "";
    int found;
    r = open_at(name, name, 0, bind, out, err, (int)sizeof err, &found);
    if (r == AKC_NO_LIBRARY) keep(found ? why->specific : why->generic, err);
    return r;
}

static int open_named(const char *label, const char *path, acs_bind bind, acs_lib **out, char *err, int errlen) {
    int found;
    return open_at(label, path, 1, bind, out, err, errlen, &found);
}
#elif ACS_WIN32_DL
#define ACS_ASR_NAME "antcuda.dll"
#define ACS_LLM_NAME "antcuda_llm.dll"
#define ACS_WPATH 4096

static void win_unload(void *hm) { FreeLibrary((HMODULE)hm); }

/* UTF-8, as every path and name reaches the shim, to UTF-16 for the W calls, so an install folder outside the ANSI
 * code page still loads. 0 when it doesn't fit. */
static int widen(const char *s, wchar_t *out, int n) { return MultiByteToWideChar(CP_UTF8, 0, s, -1, out, n) > 0; }

static void narrow(const wchar_t *s, char *out, int n) {
    if (WideCharToMultiByte(CP_UTF8, 0, s, -1, out, n, NULL, NULL) <= 0) snprintf(out, (size_t)n, "a path too long to show");
}

static int is_file(const wchar_t *p) {
    DWORD attrs = GetFileAttributesW(p);
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

static int is_absolute(const wchar_t *p, size_t n) {
    return (n >= 3 && p[1] == L':' && (p[2] == L'\\' || p[2] == L'/')) ||
           (n >= 2 && (p[0] == L'\\' || p[0] == L'/') && (p[1] == L'\\' || p[1] == L'/'));
}

/* `dir` (its first n characters) joined with `name` into out; 0 when it doesn't fit. */
static int join(wchar_t *out, size_t size, const wchar_t *dir, size_t n, const char *name) {
    wchar_t wname[MAX_PATH];
    if (!widen(name, wname, MAX_PATH)) return 0;
    while (n > 0 && (dir[n - 1] == L'\\' || dir[n - 1] == L'/')) n--;
    const size_t m = wcslen(wname);
    if (n + 1 + m + 1 > size) return 0;
    memmove(out, dir, n * sizeof *out);
    out[n] = L'\\';
    memcpy(out + n + 1, wname, (m + 1) * sizeof *out);
    return 1;
}

/* Loads `p` and binds it. A full path loads with LOAD_WITH_ALTERED_SEARCH_PATH, so the library's own dependencies
 * resolve from its folder; a bare name searches only the application's folder, System32 and AddDllDirectory's
 * folders, never the working directory that LoadLibrary's default search reaches. *found is 0 only when a bare name
 * found no file. */
static int open_at(const wchar_t *p, int full, acs_bind bind, acs_lib **out, char *err, int errlen, int *found) {
    char where[ACS_WPATH];
    narrow(p, where, (int)sizeof where);
    HMODULE hm = LoadLibraryExW(p, NULL, full ? LOAD_WITH_ALTERED_SEARCH_PATH : LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    *found = 1;
    if (!hm) {
        const DWORD code = GetLastError();
        char text[32];
        *found = full || code != ERROR_MOD_NOT_FOUND;
        snprintf(text, sizeof text, "error %lu", (unsigned long)code);
        say(err, errlen, "can't load %s: %s", where, text);
        return AKC_NO_LIBRARY;
    }
    return bind_loaded((void *)hm, win_resolve, win_unload, where, bind, out, err, errlen);
}

/* The copy at `p`, when there is one. AKC_NO_LIBRARY keeps its reason and sends the search on. */
static int try_copy(const wchar_t *p, acs_bind bind, acs_lib **out, acs_reasons *why, int *seen) {
    if (!is_file(p)) return AKC_NO_LIBRARY;
    *seen = 1;
    char err[ACS_REASON] = "";
    int found;
    int r = open_at(p, 1, bind, out, err, (int)sizeof err, &found);
    if (r == AKC_NO_LIBRARY) keep(why->specific, err);
    return r;
}

/* `name` from the first place holding a copy that loads: the executable's folder, then PATH's absolute folders, then,
 * when none holds the file, LoadLibraryEx's safe search by name. LoadLibrary always searched the application's folder
 * first, so loading from there adds nothing a user could plant; a relative PATH entry, "." included, is skipped,
 * since it would search the working directory. A copy that fails sends the search on to the next place. */
static int open_searched(const char *name, acs_bind bind, acs_lib **out, acs_reasons *why) {
    wchar_t exe[ACS_WPATH], p[ACS_WPATH];
    int seen = 0, r;
    const DWORD n = GetModuleFileNameW(NULL, exe, ACS_WPATH);
    if (n > 0 && n < ACS_WPATH) {
        wchar_t *slash = wcsrchr(exe, L'\\'), *fwd = wcsrchr(exe, L'/');
        if (fwd && (!slash || fwd > slash)) slash = fwd;
        if (slash && join(p, ACS_WPATH, exe, (size_t)(slash - exe), name) &&
            (r = try_copy(p, bind, out, why, &seen)) != AKC_NO_LIBRARY)
            return r;
    }
    const DWORD len = GetEnvironmentVariableW(L"PATH", NULL, 0);
    wchar_t *path = len ? malloc(len * sizeof *path) : NULL;
    if (path && GetEnvironmentVariableW(L"PATH", path, len) < len) {
        for (const wchar_t *d = path; d && *d;) {
            const wchar_t *end = wcschr(d, L';'), *e = d;
            size_t m = end ? (size_t)(end - d) : wcslen(d);
            if (m >= 2 && e[0] == L'"' && e[m - 1] == L'"') { e++; m -= 2; }
            if (is_absolute(e, m) && join(p, ACS_WPATH, e, m, name) &&
                (r = try_copy(p, bind, out, why, &seen)) != AKC_NO_LIBRARY) {
                free(path);
                return r;
            }
            d = end ? end + 1 : NULL;
        }
    }
    free(path);
    if (seen) return AKC_NO_LIBRARY;
    wchar_t wname[MAX_PATH];
    char err[ACS_REASON] = "";
    int found = 0;
    if (!widen(name, wname, MAX_PATH)) return AKC_NO_LIBRARY;
    r = open_at(wname, 0, bind, out, err, (int)sizeof err, &found);
    if (r == AKC_NO_LIBRARY) keep(found ? why->specific : why->generic, err);
    return r;
}

/* A path the caller chose. One with a folder in it loads as a full path; a bare name gets the safe search. */
static int open_named(const char *label, const char *path, acs_bind bind, acs_lib **out, char *err, int errlen) {
    wchar_t w[ACS_WPATH], full[ACS_WPATH];
    int found;
    if (!widen(path, w, ACS_WPATH)) {
        say(err, errlen, "can't load %s: its path is too long%s", label, NULL);
        return AKC_NO_LIBRARY;
    }
    const DWORD n = (wcschr(w, L'\\') || wcschr(w, L'/')) ? GetFullPathNameW(w, ACS_WPATH, full, NULL) : 0;
    return n > 0 && n < ACS_WPATH ? open_at(full, 1, bind, out, err, errlen, &found)
                                  : open_at(w, 0, bind, out, err, errlen, &found);
}
#endif

/* path NULL searches; see antcuda_shim.h for the order. */
int acs_open_library(const char *path, acs_lib **out, char *err, int errlen) {
    *out = NULL;
#if ACS_DLOPEN || ACS_WIN32_DL
    if (path && *path) return open_named("libantcuda.so", path, resolve_all, out, err, errlen);
    acs_reasons why = {"", ""};
    const int r = open_searched(ACS_ASR_NAME, resolve_all, out, &why);
    return r == AKC_NO_LIBRARY ? give_reasons(&why, err, errlen) : r;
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
#if ACS_DLOPEN || ACS_WIN32_DL
    if (req) return open_named("CUDA LLM library", req, resolve_llm_only, out, err, errlen);
    /* the LLM library first, then libantcuda.so, which carries the same calls; each searched in every place */
    static const char *const names[] = {ACS_LLM_NAME, ACS_ASR_NAME};
    acs_reasons why = {"", ""};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        const int r = open_searched(names[i], resolve_llm_only, out, &why);
        if (r != AKC_NO_LIBRARY) return r;
    }
    return give_reasons(&why, err, errlen);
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
int acs_has_llm_sampling(acs_lib *l) {
    return acs_has_llm(l) && l->akc_llm_can_sample != NULL && l->akc_llm_generate_sampled != NULL;
}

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

int acs_llm_can_sample(acs_lib *l, akc_llm *m, const akc_llm_sampling *s) {
    if (!m || !acs_has_llm_sampling(l) || acs_lost(l)) return 0;
    return l->akc_llm_can_sample(m, s) != 0;
}

int acs_llm_generate_sampled(acs_lib *l, akc_llm *m, const int32_t *prompt, int prompt_len, int max_new,
                             const int32_t *stops, int nstops, const akc_llm_sampling *s, int32_t *tokens, int *count,
                             int *stopped, akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen) {
    if (count) *count = 0;
    if (stopped) *stopped = 0;
    if (!acs_has_llm_sampling(l)) {
        say(err, errlen, "this CUDA library samples on the host only (no akc_llm_generate_sampled)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l,
                  l->akc_llm_generate_sampled(m, prompt, prompt_len, max_new, stops, nstops, s, tokens, count, stopped,
                                              cb, user_ctx, timeout_ms),
                  "akc_llm_generate_sampled", err, errlen);
}

int acs_has_llm_speculation(acs_lib *l) {
    return acs_has_llm(l) && l->akc_llm_set_speculative != NULL && l->akc_llm_last_spec_stats != NULL;
}

int acs_llm_set_speculative(acs_lib *l, akc_llm *m, int enabled, char *err, int errlen) {
    if (!acs_has_llm_speculation(l)) {
        say(err, errlen, "this CUDA library has no speculation switch (akc_llm_set_speculative)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_set_speculative(m, enabled), "akc_llm_set_speculative", err, errlen);
}

int acs_llm_last_spec_stats(acs_lib *l, akc_llm *m, akc_llm_spec_stats *out, char *err, int errlen) {
    if (out) {
        memset(out, 0, sizeof *out);
        out->struct_size = (int)sizeof *out;
    }
    if (!acs_has_llm_speculation(l)) {
        say(err, errlen, "this CUDA library reports no speculation (akc_llm_last_spec_stats)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_last_spec_stats(m, out), "akc_llm_last_spec_stats", err, errlen);
}

int acs_has_llm_vision(acs_lib *l) {
    return acs_has_llm(l) && l->akc_llm_has_vision != NULL && l->akc_llm_encode_vision != NULL
        && l->akc_llm_generate_multimodal != NULL;
}

int acs_llm_has_vision(acs_lib *l, akc_llm *m) {
    if (!m || !acs_has_llm_vision(l) || acs_lost(l)) return 0;
    return l->akc_llm_has_vision(m) != 0;
}

int acs_llm_encode_vision(acs_lib *l, akc_llm *m, const float *patches, int total_patches,
                          const int32_t *grid_thw, int n_grids,
                          float *out_embeddings, int out_floats, char *err, int errlen) {
    if (!acs_has_llm_vision(l)) {
        say(err, errlen, "this CUDA library has no vision encoder support (akc_llm_encode_vision)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l, l->akc_llm_encode_vision(m, patches, total_patches, grid_thw, n_grids, out_embeddings, out_floats),
                  "akc_llm_encode_vision", err, errlen);
}

int acs_llm_generate_multimodal(acs_lib *l, akc_llm *m, const akc_llm_mm_input *mm, int max_new,
                                const int32_t *stops, int nstops, const akc_llm_sampling *s,
                                int32_t *tokens, int *count, int *stopped,
                                akc_llm_token_cb cb, void *user_ctx, int timeout_ms, char *err, int errlen) {
    if (count) *count = 0;
    if (stopped) *stopped = 0;
    if (!acs_has_llm_vision(l)) {
        say(err, errlen, "this CUDA library has no multimodal LLM support (akc_llm_generate_multimodal)%s%s", NULL, NULL);
        return AKC_NO_LIBRARY;
    }
    ACS_GUARD(l, err, errlen)
    return status(l,
                  l->akc_llm_generate_multimodal(m, mm, max_new, stops, nstops, s, tokens, count, stopped, cb, user_ctx,
                                                 timeout_ms),
                  "akc_llm_generate_multimodal", err, errlen);
}

void acs_llm_close(acs_lib *l, akc_llm *m) {
    if (m && acs_has_llm(l) && !acs_lost(l)) l->akc_llm_close(m);
}
