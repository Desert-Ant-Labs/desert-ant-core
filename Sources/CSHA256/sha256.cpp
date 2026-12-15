// Bitcoin Core's sha256.cpp with the options its build sets: SSE4.1 and SHA-NI on x86-64, the SHA-2 extension on Arm64
// (both picked at run time by its CPU check). Linux and Android only.
#if defined(__linux__)
#include "options.h"
#include "bitcoin/crypto/sha256.cpp"
#endif
