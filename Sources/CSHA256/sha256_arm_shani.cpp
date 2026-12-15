// Bitcoin Core's Armv8 SHA-2 compression, built with the SHA-2 extension as its build builds it; run only where the
// CPU check finds it.
#if defined(__linux__) && defined(__aarch64__)
#include "options.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <arm_neon.h>
#pragma clang attribute push(__attribute__((target("sha2"))), apply_to = function)
#include "bitcoin/crypto/sha256_arm_shani.cpp"
#pragma clang attribute pop
#endif
