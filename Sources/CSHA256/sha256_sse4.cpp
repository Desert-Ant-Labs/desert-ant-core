// Bitcoin Core's SSE4 assembly compression, which sha256.cpp links on x86-64. The selection here never picks it: x86
// runs SHA-NI or the portable code.
#if defined(__linux__) && defined(__x86_64__)
#include "bitcoin/crypto/sha256_sse4.cpp"
#endif
