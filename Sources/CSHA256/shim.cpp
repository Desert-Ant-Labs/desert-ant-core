// The C interface to Bitcoin Core's CSHA256 (include/csha256.h). Linux and Android only.
#if defined(__linux__)
#include "options.h"
#include "csha256.h"
#include <crypto/sha256.h>

#include <mutex>
#include <new>
#include <string>
#if defined(__x86_64__)
#include <cpuid.h>
#elif defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1 << 6)
#endif
#endif

static_assert(sizeof(CSHA256) <= sizeof(csha256_ctx), "csha256_ctx holds a CSHA256");
static_assert(alignof(CSHA256) <= 8, "csha256_ctx is 8-byte aligned");

namespace {
std::mutex selecting;
std::string selected;
std::once_flag first;

CSHA256 *hasher(csha256_ctx *ctx) { return std::launder(reinterpret_cast<CSHA256 *>(ctx->opaque)); }
}

extern "C" int csha256_hardware_available(void) {
#if defined(__x86_64__)
    // Bitcoin Core's own test for its SHA-NI path: SSE4.1 (leaf 1, ECX bit 19), then SHA (leaf 7, EBX bit 29).
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 19) & 1)) return 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 29) & 1);
#elif defined(__aarch64__)
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#else
    return 0;
#endif
}

extern "C" const char *csha256_use(csha256_path path) {
    std::lock_guard<std::mutex> lock(selecting);
    using namespace sha256_implementation;
    // Without the instructions Bitcoin Core's x86 selection would take its SSE4 assembly; ask for the portable code.
    UseImplementation use = path == CSHA256_HARDWARE && csha256_hardware_available() ? USE_SSE4_AND_SHANI : STANDARD;
    selected = SHA256AutoDetect(use);
    return selected.c_str();
}

extern "C" void csha256_init(csha256_ctx *ctx) {
    std::call_once(first, [] { csha256_use(CSHA256_HARDWARE); });
    new (ctx->opaque) CSHA256();
}

extern "C" void csha256_write(csha256_ctx *ctx, const uint8_t *data, size_t count) { hasher(ctx)->Write(data, count); }

extern "C" void csha256_finalize(csha256_ctx *ctx, uint8_t out[32]) { hasher(ctx)->Finalize(out); }
#endif
