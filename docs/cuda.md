# Voz on NVIDIA GPUs

On Linux, Voz can run its encoder and decoder on an NVIDIA GPU through `libantcuda.so`, built for x86_64 and arm64.

## Requirements

- An H200 or an RTX 5090. Voz uses CUDA only on those two GPUs.
- An NVIDIA driver from the R525 branch or later.
- glibc 2.35 or later, as on Ubuntu 22.04.
- In a container with a CPU limit, give Voz its own limit of at least 4 CPUs; other processes sharing the limit can stall it.

## CUDA runtime license

`libantcuda.so` includes the CUDA runtime, linked statically, under the NVIDIA CUDA Toolkit End User License Agreement, listed in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) with its full text in [`LICENSES/LicenseRef-NVIDIA-CUDA-EULA.txt`](../LICENSES/LicenseRef-NVIDIA-CUDA-EULA.txt) and beside the library in each libantcuda tarball.
