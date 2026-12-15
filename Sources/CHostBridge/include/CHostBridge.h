#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Generic host-callback bridge. On platforms with no in-process regex/JSON
// available to a pure-Swift library (e.g. Android, where linking Foundation is
// too heavy), the runtime installs callbacks that delegate to the host's own
// facilities (java.util.regex, the platform JSON parser). Regex and
// JSON call these; a runtime shim (e.g. a JNI layer) sets them. Each
// returns a malloc'd buffer the caller frees with host_free (NULL on failure).
//
// This target is model-agnostic and reusable across projects.

// Regex: newline-separated matches, each "g0s,g0e;g1s,g1e;..." of UTF-16 group
// offsets ("-1,-1" for an unmatched group). Text is length-delimited UTF-8.
typedef char *(*HostRegexMatchesFn)(const char *pattern, int32_t case_insensitive,
                                    const char *text, int32_t text_length, int32_t first_only);
void host_set_regex_matches(HostRegexMatchesFn fn);
char *host_regex_matches(const char *pattern, int32_t case_insensitive,
                         const char *text, int32_t text_length, int32_t first_only);
// Whether a host registered its regex engine: without one, host_regex_matches answers nothing at all.
int32_t host_has_regex_matches(void);

// JSON: parse a JSON document into the length-prefixed binary value tree that
// JSON decodes (big-endian uint32 payload length, then the tree).
typedef char *(*HostJSONParseFn)(const char *json);
void host_set_json_parse(HostJSONParseFn fn);
char *host_json_parse(const char *json);

// NFKC normalization (Android): the host normalizes text with its own
// java.text.Normalizer, so the Swift core links no ICU (see TextNormalization's
// AndroidNormalization.swift for why). Returns a malloc'd,
// UTF-8 buffer (result_length bytes) the caller frees with host_free; NULL means "not
// installed / failed", which the caller treats as "leave the text unchanged".
typedef char *(*HostNormalizeFn)(const char *text, int32_t text_length, int32_t *result_length);
void host_set_normalize(HostNormalizeFn fn);
// Unicode default case folding, with the same length-delimited buffer contract.
void host_set_case_fold(HostNormalizeFn fn);
char *host_case_fold(const char *text, int32_t text_length, int32_t *result_length);
char *host_normalize(const char *text, int32_t text_length, int32_t *result_length);

// NFC, on the same contract. A host that installs no NFC callback returns NULL.
void host_set_normalize_nfc(HostNormalizeFn fn);
char *host_normalize_nfc(const char *text, int32_t text_length, int32_t *result_length);

// HTTP (Android): the host performs the request off the pure-Swift library.
// tree GETs the Hub tree API and returns a malloc'd listing, one file per line
// as "path\tsize\tsha256" (empty sha256 for non-LFS files), NULL on failure.
// The same limits as download below hold: stall_ms without a byte, remaining_ms
// in all (-1: no limit).
typedef char *(*HostHttpTreeFn)(const char *url, int64_t stall_ms, int64_t remaining_ms);
void host_set_http_tree(HostHttpTreeFn fn);
char *host_http_tree(const char *url, int64_t stall_ms, int64_t remaining_ms);

// download writes the body to dest_path. It fails when stall_ms pass without a
// byte (headers included) or remaining_ms pass in all (-1: no limit), and
// returns NULL when the file arrived, else why it did not (malloc'd; free with
// host_free). For streaming progress the host calls `progress(ctx,
// bytes_written)` with the cumulative byte count as it goes (pass a
// NULL-tolerant progress; ctx is opaque).
typedef void (*HostProgressFn)(void *ctx, int64_t bytes_written);
typedef char *(*HostHttpDownloadFn)(const char *url, const char *dest_path, int64_t stall_ms,
                                    int64_t remaining_ms, void *ctx, HostProgressFn progress);
void host_set_http_download(HostHttpDownloadFn fn);
char *host_http_download(const char *url, const char *dest_path, int64_t stall_ms,
                         int64_t remaining_ms, void *ctx, HostProgressFn progress);

// Download limits (Android): the host's DesertAnt.stallSeconds and
// .fetchSeconds. Returns 0 when no host set them.
typedef int32_t (*HostDownloadLimitsFn)(double *stall_seconds, double *fetch_seconds);
void host_set_download_limits(HostDownloadLimitsFn fn);
int32_t host_download_limits(double *stall_seconds, double *fetch_seconds);

// Generic HTTP request (Android): the host performs `method url` with an optional
// body, content type and headers, returning a malloc'd buffer laid out as:
//   4-byte big-endian status, 4-byte big-endian body length, body bytes, then
//   the Retry-After value (empty when absent), NUL-terminated.
// Returns NULL on transport failure. `body`/`content_type`/`headers` may be
// NULL; `headers` is "Name: value" lines separated by '\n'.
typedef char *(*HostHttpRequestFn)(const char *method, const char *url,
                                   const uint8_t *body, int32_t body_len,
                                   const char *content_type, const char *headers);
void host_set_http_request(HostHttpRequestFn fn);
char *host_http_request(const char *method, const char *url,
                        const uint8_t *body, int32_t body_len,
                        const char *content_type, const char *headers);

// Preferences (Android): the host persists small string values keyed by name,
// backed by SharedPreferences. get returns a malloc'd value string (NULL if
// absent or no host); set stores value under key. Used for the install id and stored licenses.
typedef char *(*HostPrefsGetFn)(const char *key);
void host_set_prefs_get(HostPrefsGetFn fn);
char *host_prefs_get(const char *key);

typedef void (*HostPrefsSetFn)(const char *key, const char *value);
void host_set_prefs_set(HostPrefsSetFn fn);
void host_prefs_set(const char *key, const char *value);

// License record lock (Android): one lock in the host for the stored license,
// which every model library writes. lock returns 1 when held, 0 when the wait
// ran out, -1 with no host. Only a lock that returned 1 is unlocked.
typedef int32_t (*HostLicenseRecordLockFn)(void);
typedef void (*HostLicenseRecordUnlockFn)(void);
void host_set_license_record_lock(HostLicenseRecordLockFn lock, HostLicenseRecordUnlockFn unlock);
int32_t host_license_record_lock(void);
void host_license_record_unlock(void);

// App identity (Android): the host returns its package name (context.packageName)
// as a malloc'd string (NULL if unset). Sent as the license grant's app id.
typedef char *(*HostAppIdFn)(void);
void host_set_app_id(HostAppIdFn fn);
char *host_app_id(void);

// API key (Android): the key the host app set in code (Kotlin's
// DesertAnt.configure), as a malloc'd string, empty when unset (NULL if not
// installed). Read on each license request.
typedef char *(*HostApiKeyFn)(void);
void host_set_api_key(HostApiKeyFn fn);
char *host_api_key(void);

// Audio decode (Android / hosts with no in-process audio decoder): the host
// decodes the file at `path` (or, when `path` is NULL, the `byte_count` bytes at
// `bytes`) to mono PCM at `target_sample_rate`, mixing channels down and
// resampling as needed. It returns a malloc'd, length-prefixed FFI buffer the
// caller frees with host_free: a big-endian uint32 body length, then a uint32
// sample rate, then a float32 array (uint32 count, then that many big-endian
// floats). NULL means "not installed / decode failed"; host_has_audio_decode
// tells the two apart.
typedef char *(*HostAudioDecodeFn)(const char *path, const unsigned char *bytes,
                                   int64_t byte_count, double target_sample_rate);
void host_set_audio_decode(HostAudioDecodeFn fn);
int host_has_audio_decode(void);
char *host_audio_decode(const char *path, const unsigned char *bytes,
                        int64_t byte_count, double target_sample_rate);

// License signature (Android): 1 when an ES256 R||S signature verifies against an X9.63 P-256 key, 0 when not, -1 with no host.
typedef int32_t (*HostLicenseVerifyFn)(const uint8_t *signature, int32_t signature_len,
                                       const uint8_t *message, int32_t message_len,
                                       const uint8_t *public_key, int32_t public_key_len);
void host_set_license_verify(HostLicenseVerifyFn fn);
int32_t host_license_verify(const uint8_t *signature, int32_t signature_len,
                            const uint8_t *message, int32_t message_len,
                            const uint8_t *public_key, int32_t public_key_len);

// Logging (Android): the level the host set (a LogLevel raw value, -1 for
// none) and the host's logger. host_log returns 1 when the host took the
// message, 0 with no host, so the core can fall back to the platform's log.
typedef int32_t (*HostLogLevelFn)(void);
void host_set_log_level(HostLogLevelFn fn);
int32_t host_log_level(void);

typedef void (*HostLogFn)(int32_t level, const char *source, const char *message);
void host_set_log(HostLogFn fn);
int32_t host_log(int32_t level, const char *source, const char *message);

void host_free(char *ptr);

#ifdef __cplusplus
}
#endif
