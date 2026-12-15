#include "include/CHostBridge.h"
#include <stdlib.h>
#include <string.h>

static HostRegexMatchesFn g_regex_matches = 0;
static HostJSONParseFn g_json_parse = 0;

void host_set_regex_matches(HostRegexMatchesFn fn) { g_regex_matches = fn; }

char *host_regex_matches(const char *pattern, int32_t case_insensitive,
                         const char *text, int32_t text_length, int32_t first_only) {
    return g_regex_matches ? g_regex_matches(pattern, case_insensitive, text, text_length, first_only) : 0;
}

int32_t host_has_regex_matches(void) { return g_regex_matches != 0; }

void host_set_json_parse(HostJSONParseFn fn) { g_json_parse = fn; }

char *host_json_parse(const char *json) {
    return g_json_parse ? g_json_parse(json) : 0;
}

static HostNormalizeFn g_normalize = 0;

void host_set_normalize(HostNormalizeFn fn) { g_normalize = fn; }

char *host_normalize(const char *text, int32_t text_length, int32_t *result_length) {
    return g_normalize ? g_normalize(text, text_length, result_length) : 0;
}

static HostNormalizeFn g_normalize_nfc = 0;

void host_set_normalize_nfc(HostNormalizeFn fn) { g_normalize_nfc = fn; }

char *host_normalize_nfc(const char *text, int32_t text_length, int32_t *result_length) {
    return g_normalize_nfc ? g_normalize_nfc(text, text_length, result_length) : 0;
}

static HostHttpTreeFn g_http_tree = 0;
static HostHttpDownloadFn g_http_download = 0;

void host_set_http_tree(HostHttpTreeFn fn) { g_http_tree = fn; }
char *host_http_tree(const char *url, int64_t stall_ms, int64_t remaining_ms) {
    return g_http_tree ? g_http_tree(url, stall_ms, remaining_ms) : 0;
}

void host_set_http_download(HostHttpDownloadFn fn) { g_http_download = fn; }
char *host_http_download(const char *url, const char *dest_path, int64_t stall_ms,
                         int64_t remaining_ms, void *ctx, HostProgressFn progress) {
    if (!g_http_download) return strdup("no HTTP host is installed");
    return g_http_download(url, dest_path, stall_ms, remaining_ms, ctx, progress);
}

static HostDownloadLimitsFn g_download_limits = 0;

void host_set_download_limits(HostDownloadLimitsFn fn) { g_download_limits = fn; }
int32_t host_download_limits(double *stall_seconds, double *fetch_seconds) {
    return g_download_limits ? g_download_limits(stall_seconds, fetch_seconds) : 0;
}

static HostHttpRequestFn g_http_request = 0;

void host_set_http_request(HostHttpRequestFn fn) { g_http_request = fn; }
char *host_http_request(const char *method, const char *url,
                        const uint8_t *body, int32_t body_len,
                        const char *content_type, const char *headers) {
    return g_http_request ? g_http_request(method, url, body, body_len, content_type, headers) : 0;
}

static HostPrefsGetFn g_prefs_get = 0;
static HostPrefsSetFn g_prefs_set = 0;

void host_set_prefs_get(HostPrefsGetFn fn) { g_prefs_get = fn; }
char *host_prefs_get(const char *key) { return g_prefs_get ? g_prefs_get(key) : 0; }

void host_set_prefs_set(HostPrefsSetFn fn) { g_prefs_set = fn; }
void host_prefs_set(const char *key, const char *value) { if (g_prefs_set) g_prefs_set(key, value); }

static HostLicenseRecordLockFn g_license_record_lock = 0;
static HostLicenseRecordUnlockFn g_license_record_unlock = 0;

void host_set_license_record_lock(HostLicenseRecordLockFn lock, HostLicenseRecordUnlockFn unlock) {
    g_license_record_lock = lock;
    g_license_record_unlock = unlock;
}
int32_t host_license_record_lock(void) { return g_license_record_lock ? g_license_record_lock() : -1; }
void host_license_record_unlock(void) { if (g_license_record_unlock) g_license_record_unlock(); }

static HostAppIdFn g_app_id = 0;

void host_set_app_id(HostAppIdFn fn) { g_app_id = fn; }
char *host_app_id(void) { return g_app_id ? g_app_id() : 0; }

static HostApiKeyFn g_api_key = 0;

void host_set_api_key(HostApiKeyFn fn) { g_api_key = fn; }
char *host_api_key(void) { return g_api_key ? g_api_key() : 0; }

static HostAudioDecodeFn g_audio_decode = 0;

void host_set_audio_decode(HostAudioDecodeFn fn) { g_audio_decode = fn; }
int host_has_audio_decode(void) { return g_audio_decode != 0; }
char *host_audio_decode(const char *path, const unsigned char *bytes,
                        int64_t byte_count, double target_sample_rate) {
    return g_audio_decode ? g_audio_decode(path, bytes, byte_count, target_sample_rate) : 0;
}

static HostLicenseVerifyFn g_license_verify = 0;

void host_set_license_verify(HostLicenseVerifyFn fn) { g_license_verify = fn; }
int32_t host_license_verify(const uint8_t *signature, int32_t signature_len,
                            const uint8_t *message, int32_t message_len,
                            const uint8_t *public_key, int32_t public_key_len) {
    return g_license_verify
        ? g_license_verify(signature, signature_len, message, message_len, public_key, public_key_len)
        : -1;
}

void host_free(char *ptr) { free(ptr); }

static HostLogLevelFn g_log_level = 0;
static HostLogFn g_log = 0;

void host_set_log_level(HostLogLevelFn fn) { g_log_level = fn; }
int32_t host_log_level(void) { return g_log_level ? g_log_level() : -1; }

void host_set_log(HostLogFn fn) { g_log = fn; }
int32_t host_log(int32_t level, const char *source, const char *message) {
    if (!g_log) return 0;
    g_log(level, source, message);
    return 1;
}

static HostNormalizeFn g_case_fold = 0;
void host_set_case_fold(HostNormalizeFn fn) { g_case_fold = fn; }
char *host_case_fold(const char *text, int32_t text_length, int32_t *result_length) {
    return g_case_fold ? g_case_fold(text, text_length, result_length) : 0;
}
