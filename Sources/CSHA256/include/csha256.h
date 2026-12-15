#ifndef CSHA256_H
#define CSHA256_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// SHA-256 from Bitcoin Core (bitcoin/README.md), for Linux and Android, where the OS has no hash the SDK can call.
/// Its compression runs on the CPU's SHA instructions (x86 SHA-NI, Armv8 SHA-2) where a CPU check finds them, and on
/// Bitcoin Core's portable code elsewhere; every selection runs Bitcoin Core's own self-test first.

/// A hasher's state (Bitcoin Core's CSHA256), copied by value.
typedef struct { uint64_t opaque[14]; } csha256_ctx;

/// Which compression a selection asks for.
typedef enum { CSHA256_PORTABLE = 0, CSHA256_HARDWARE = 1 } csha256_path;

/// Whether this CPU has the SHA instructions the hardware path runs on.
int csha256_hardware_available(void);
/// Selects the compression every hasher in the process runs from now on: the hardware path where the CPU has it,
/// else the portable one. Returns Bitcoin Core's name for what runs ("x86_shani(1way;2way)", "arm_shani(1way;2way)",
/// "standard"). The first hasher selects the hardware path on its own; tests select each path in turn. Every path
/// gives the same digest, so a hasher running while another thread selects stays correct.
const char *csha256_use(csha256_path path);

void csha256_init(csha256_ctx *ctx);
void csha256_write(csha256_ctx *ctx, const uint8_t *data, size_t count);
/// The 32-byte digest; the context is spent.
void csha256_finalize(csha256_ctx *ctx, uint8_t out[32]);

#ifdef __cplusplus
}
#endif
#endif
