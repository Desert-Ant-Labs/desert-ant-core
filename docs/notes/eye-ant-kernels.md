# Eye on the Ant Kernels

How `ant/eye.antk` runs on the CPU, how close it comes to the float model and to `eye.tflite`, and how fast it is on
three arm64 devices. Eye runs on it on Android, Linux, Windows and the browser, on arm64 and x86_64, with nothing
standing in for it.

## The file

`ant/eye.antk` is family 5 (image transformer) at container version 3, written by ml-eye's `antk` stage (ml-eye
084ed6b, ml-core 69feb15) and frozen at sha256 `965d93eca0da175d61569ea88524f847aa54b58f5755b6e80f8be6f5861efe5c`,
77MB. It holds `photo_peak`, `spatial`, `faces_analyze` and the four `sharp_` shapes; the SDK runs only these.
Each part keeps the narrowest precision that passes the bar on 200 calibration photos:

| Part | Weights | Inputs to its products |
|---|---|---|
| Trunk, layers 4-15 | int8 | int8 per 32, f32 for `photo_peak` |
| Trunk, layers 0-3 | f16 | f32 |
| `spatial` heads | f16 | f32 |
| `faces_analyze`, `sharp_` | f16 | f32 |

## The runner

`ViTModel` (Sources/AntKernels/ViT) reads the file and runs a function over NHWC f32 tensors. The int8 trunk goes
through the CPU backend's block-scaled int8 product. Where the CPU has Armv8.2 FP16 (`ant_vit_fp16`), f16
convolutions and the f32-input and f16 trunk layers run on an f16 product with f32 sums every 32 inputs:
`ant_vit_gemm_h` for 1x1 convolutions and trunk matrices, `ant_vit_conv_h` for k x k convolutions, read in place
from one padded f16 copy of the input. An input past a matrix's f16 limit (32 products under 60000) sends that
block back to the f32 product. Without FP16 every non-int8 product runs in f32.

| Runner | Change | eyerun macOS | eyerun Android |
|---|---|---|---|
| de472ffa | reader and f32 runner | 78ef4d27 | c41c697f |
| 5cf0424a | FP16 product | 89440bba | 4eb3ad62 |
| c88c0c80 | direct FP16 convolution | 08b2118b | 800a090f |

c88c0c80 gives the same bytes as 5cf0424a on all 933 calibration requests: the direct convolution sums the same
products in the same order.

## Against the float model

Worst output's nrmse against build_eye's float functions on the 200 calibration photos (933 requests), through the
runner. The Galaxy S26, Phone (4a) Pro, Pi 5 and a Mac give the same worst values to four places.

| Function | de472ffa | 5cf0424a, c88c0c80 | Bar (eye.tflite's worst) |
|---|---:|---:|---:|
| `photo_peak` | 0.1503 | 0.1511 | 0.170 |
| `spatial` | 0.2130 | 0.2133 | 0.246 |
| `faces_analyze` | 0.0019 | 0.0035 | 0.076 |
| `sharp_` | 0.0028-0.0032 | 0.0035-0.0044 | none |

## Against eye.tflite

All 20 benchmarks in ml-eye's `configs/benchmark`, the Ant file through eyerun and `eye.tflite` through LiteRT, by
the same scorer: 67 of 70 metrics within 0.01 at de472ffa, 5cf0424a and c88c0c80. The three past it (c88c0c80 matches 5cf0424a):

| Metric | eye.tflite | de472ffa | 5cf0424a |
|---|---:|---:|---:|
| COCO val2017 dog AP50 | 0.6751 | 0.6597 | 0.6607 |
| COCO pet degraded pairs, overexposed clean wins | 0.8628 | 0.8761 | 0.8761 |
| COCO val2017 shot balanced accuracy | 0.5625 | 0.5755 | 0.5773 |

Dog AP50 and the overexposed pairs are pet metrics, inside the 0.02-0.04 spread between training seeds. Shot balanced
accuracy is over 0.01 in the Ant file's favor, and the bar does not name its kind of metric.

## Speed

Median ms per call at 4 threads. On the S26, the Ant file (c88c0c80) and LiteRT ran alternately, each after a 90s
rest, because the phone slows as it warms: run straight after the Ant file's other functions, `photo_peak` took 357ms
at 5cf0424a. The (4a) Pro row is c88c0c80 from a cool start against LiteRT's earlier run; the Pi 5 is de472ffa, since
the board was busy with farm benchmarks for the later runners.

| Function | S26 Ant | S26 LiteRT | (4a) Pro Ant | (4a) Pro LiteRT | Pi 5 Ant | Pi 5 LiteRT |
|---|---:|---:|---:|---:|---:|---:|
| `photo_peak` | 194 | 133 | 329 | 433 | 561 | 972 |
| `spatial` | 296 | 196 | 265 | 441 | 451 | 937 |
| `faces_analyze` | 7.9-9.3 | 2.9 | 10.1 | 6.2 | 14.6 | 9.8 |
| `sharp_4x3` | 56-66 | 33-34 | 83 | 50.4 | 141 | 114 |

The Ant file is faster on `photo_peak` and `spatial` on the (4a) Pro and the Pi 5, and slower on every function on
the S26 and on `faces_analyze` and `sharp_` everywhere. The S26 `spatial` figures come from single runs (the
Ant file at c88c0c80, LiteRT from the first S26 run), not the alternated ones.

The S26 gap is not thread placement. The pool pins its 4 workers to cpu9 (3.80GHz), cpu6, cpu7 and cpu8 (3.26GHz), the
four fastest cores by `cpu_capacity`, and LiteRT runs on cpu0, 6, 8 and 9. `taskset` does not move the Ant threads,
because each worker sets its own affinity.

On the (4a) Pro, `sharp_4x3` spends 57ms in 3x3 convolutions (50ms on the direct one), 15ms in depthwise and 15ms in
1x1 convolutions; `faces_analyze` spends 8ms in 1x1 convolutions. LiteRT runs those parts in int8, at twice the
throughput f16 reaches on the same cores. An f16 depthwise was slower than f32 (20ms against 15ms) and was dropped.
