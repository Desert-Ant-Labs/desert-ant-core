// The options Bitcoin Core's build passes when it compiles its SHA-256 files, shared by every wrapper here.
#if defined(__x86_64__)
#define ENABLE_SSE41 1
#define ENABLE_X86_SHANI 1
#elif defined(__aarch64__)
#define ENABLE_ARM_SHANI 1
#endif
