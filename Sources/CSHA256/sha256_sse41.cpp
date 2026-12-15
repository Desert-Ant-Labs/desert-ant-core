// Bitcoin Core's SSE4.1 4-way double hash, built for SSE4.1 as its build builds it. sha256.cpp links it whenever SHA-NI
// is on; plain hashing never calls it.
#if defined(__linux__) && defined(__x86_64__)
#include "options.h"
#include <cstdint>
#include <immintrin.h>
// Its shared inline helpers stay built for any x86-64, as the portable path calls them too.
#include <attributes.h>
#include <crypto/common.h>
#pragma clang attribute push(__attribute__((target("sse4.1"))), apply_to = function)
#include "bitcoin/crypto/sha256_sse41.cpp"
#pragma clang attribute pop
#endif
