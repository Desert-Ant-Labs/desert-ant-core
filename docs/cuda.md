# Voz on NVIDIA GPUs

On Linux, Voz can run its encoder and decoder on an NVIDIA GPU through `libantcuda.so`, built for x86_64 and arm64.

## Requirements

- An H200 or an RTX 5090. Voz uses CUDA only on those two GPUs.
- An NVIDIA driver from the R525 branch or later.
- glibc 2.35 or later, as on Ubuntu 22.04.
- In a container with a CPU limit, give Voz its own limit of at least 4 CPUs; other processes sharing the limit can stall it.

## Install

Each Ant Kernels release has `libantcuda-linux-x86_64.tar.xz` and `libantcuda-linux-arm64.tar.xz`, pinned by sha256 in [`kernels.lock.json`](../kernels.lock.json). Put `lib/libantcuda.so` from the tarball beside your executable or in a folder on `LD_LIBRARY_PATH`. Beside the executable, core skips a copy that another user, the file's group or every user can write. Title's CUDA decoder loads the same library.

## CUDA runtime license

`libantcuda.so` includes the CUDA runtime, linked statically, under the NVIDIA CUDA Toolkit End User License Agreement, listed in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) with its full text in [`LICENSES/LicenseRef-NVIDIA-CUDA-EULA.txt`](../LICENSES/LicenseRef-NVIDIA-CUDA-EULA.txt) and beside the library in each libantcuda tarball.
