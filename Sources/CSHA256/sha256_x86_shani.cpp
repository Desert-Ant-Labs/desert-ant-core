// Bitcoin Core's SHA-NI compression, built for SSE4.1 and SHA as its build builds it; run only where the CPU check
// finds both.
#if defined(__linux__) && defined(__x86_64__)
#include "options.h"
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <attributes.h>
#pragma clang attribute push(__attribute__((target("sse4.1,sha"))), apply_to = function)
#include "bitcoin/crypto/sha256_x86_shani.cpp"
#pragma clang attribute pop
#endif
