# Moderator on the Ant Kernels on x86-64

Evidence for running `ant/moderator.antk` on Linux and Windows x86-64 in place of `moderator.tflite`. Apple platforms, Intel Macs included, keep Core ML.

The x86 image kernels reproduce the arm64 dot product lane's arithmetic: int8 activations per block of K with the same scale and round-to-nearest-even and the same order of fused multiply-adds. The gate compares each x86 lane's per-crop scores with the recorded arm64 Ant Kernels run behind the Ant Kernels column of [moderator.md](../models/moderator.md#evaluation). Zero flag flips at 0.5, under both the default policy and allow-topless, means every count in that column holds.

## What ran

- Head: commit 79f83b58 for the gate and the speed rounds. Commit 2d05a20b, which follows it, changes only how many threads an image network takes on x86 (one per physical core, up to 8), and a crop's scores do not depend on the thread count: the same test set at 4 and 8 threads is byte-identical.
- Model: `ant/moderator.antk` sha256 a29b97a99615ed225ba324fa1e3a5cf02255a69018dfe15e753e4d5c20cef03e, `moderator.tflite` sha256 e507ed5fb0d95ede016c2dc45feb6bb34e1251d80999483332d13df66ea0f3e4.
- Runner: a release build of the SDK's vision path, its sha256 checked against the head before every run.
- Crops: decoded and cropped as the evaluation does (Pillow 12.3.0), streamed to the runner. Every run's crop stream has the same md5 as the arm64 record's, so both scored the same pixels.

## Gate

| Set | Images | Crops | CPU, OS | Lanes | max \|d\| | Flag flips |
|---|---:|---:|---|---|---:|---:|
| Held-out test | 464 | 6,032 | Ryzen 7 255, Ubuntu 26.04 | AVX-512, AVX2 |
| Held-out test | 464 | 6,032 | Ryzen 7 255 and Ryzen 7 250, Ubuntu 26.04 | scalar | 1.2e-7 | 0 |
| Held-out test | 464 | 6,032 | Ryzen 9 9950X3D, Ubuntu 26.04 | AVX-VNNI | 1.2e-7 | 0 |
| Held-out test | 464 | 6,032 | Ryzen AI 5 330, Windows 11 | AVX-512, AVX-VNNI, AVX2 | 1.2e-7 | 0 |
| Validation | 309 | 4,017 | Ryzen 7 255, Ubuntu 26.04 | AVX-512, AVX2 | 1.2e-7 | 0 |
| Validation | 309 | 4,017 | Ryzen 9 9950X3D, Ubuntu 26.04 | AVX-VNNI | 1.2e-7 | 0 |
| Validation | 309 | 4,017 | Ryzen AI 5 330, Windows 11 | AVX-512 | 1.2e-7 | 0 |
| deepghs benchmark | 8,950 | 116,350 | Ryzen 7 255 and Ryzen 7 250, Ubuntu 26.04 | AVX-512 | 1.2e-7 | 0 |
| Animals benchmark | 3,602 | 46,826 | Ryzen 9 9950X3D, Ubuntu 26.04 | AVX-512 | 1.2e-7 | 0 |

The held-out test set gives the same counts as the arm64 record on every lane: at `accurate`, 97 true positives, 18 false negatives, 18 false positives and 331 true negatives (84.3% recall, 94.8% specificity).

The scalar lane ran in 6 parts of up to 78 images on two machines; joined in order, they cover the test set and are byte-identical to the AVX-512 run.

## Byte identity

The x86 scores are not byte-identical to arm64's, and Windows's are not byte-identical to Linux's: the sigmoid calls the platform's `expf`, which differs in the last bit between glibc, the Windows CRT and Apple's libm. The products under it match bit for bit:

- The kernel tests compare every x86 lane (scalar, AVX2, AVX-VNNI, AVX-512) with the scalar reference bit for bit, and the image networks' output hashes on x86 equal the ones recorded on arm64.
- Within one C library, every lane gives the same bytes: on Linux, scalar, AVX2, AVX-VNNI and AVX-512 are byte-identical across the Ryzen 7 255, Ryzen 7 250 and Ryzen 9 9950X3D; on Windows, AVX2, AVX-VNNI and AVX-512 are.
- Commit 79f83b58 keeps int8 codes in range for tokens whose largest value is tiny, NaN or infinite. On every real crop its scores are byte-identical to the commit before it.

## Speed

The speed table is in [moderator.md](../models/moderator.md#speed-on-x86-64). On a Ryzen 7 255, 8 threads run a crop in 4.85ms against 7.86ms on 4; on a Ryzen 9 9950X3D, 3.56ms against 5.04ms. Hence one thread per physical core, up to 8.

The Ryzen AI 5 330 has 4 cores with 2 hardware threads each, so the SDK runs it on 4 threads at 9.31ms. Its 8 hardware threads run a crop in 8.41ms. The Windows timings come from a laptop with other work in the background, so its rounds vary more than the Linux ones.
