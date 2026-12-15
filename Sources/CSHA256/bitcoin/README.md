# Bitcoin Core SHA-256

Bitcoin Core's SHA-256, copied unmodified from release v32.1 (commit f0de87f040621468b956f01f526a43a010310501), MIT
License (`COPYING`). Source: https://github.com/bitcoin/bitcoin/tree/v32.1/src

Files, each at the same path under `src/` upstream: `crypto/sha256.h`, `crypto/sha256.cpp`, `crypto/sha256_x86_shani.cpp`,
`crypto/sha256_arm_shani.cpp`, `crypto/sha256_sse41.cpp`, `crypto/sha256_sse4.cpp`, `crypto/common.h`, `compat/cpuid.h`,
`compat/endian.h`, `compat/byteswap.h` and `attributes.h`.

Nothing here is compiled directly. The wrappers one folder up set the build options Bitcoin Core's build sets per file
(`ENABLE_SSE41`, `ENABLE_X86_SHANI`, `ENABLE_ARM_SHANI`, and the instruction sets each file is built for), then include
these files. To update, copy the same files from a newer tag, record its version and commit here and in `manifest.json`,
and run PlatformSupportTests on an x86-64 and an Arm Linux host.

`SHA256SUMS` lists each file's SHA-256 as copied, so `shasum -a 256 -c SHA256SUMS` here shows they are still unmodified.
