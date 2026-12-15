# vulkan.float on the Radeon 780M

Evidence for Eye's vulkan.float entry on the Radeon 780M class. The entry is on; see README.md for the policy.

## What ran

The SDK's kernels at commit d0a2c4fa on a Radeon 780M (Ryzen 7 255), Mesa 26.0.8 RADV, Linux. The file is Eye's Ant Kernels file, sha256 965d93ec; the runner
is eyegpu, built from that commit. The CPU kernels are the CPU work's runner at 8c5242b7 (4 threads) and LiteRT is
2.3.0 with XNNPACK on 4 threads, all three in one session, each block after a 60s rest.

## Accuracy

The gate's 933 requests from the 200 calibration photos: photo_peak worst 0.1503 (bar 0.17), spatial 0.2115 (bar
0.246), faces_analyze 0.0019 (bar 0.076). The self-test's lowest cosine is 0.99994. Three GPU runs of the gate give the same 36,912,273 bytes.

## Speed

The per-photo sequence (3 photos, 5 faces), 20 runs after 3 warm-ups, over 3; each function alone, median of 15.

| | GPU | CPU kernels | LiteRT |
|---|---|---|---|
| Per photo, median (p10-p90) | 101.0ms (100.6-103.9) | 334.5ms (332.3-340.0) | 328.9ms (266.0-498.1) |
| photo_peak | 49.8ms | 154.6ms | 110.5ms |
| spatial | 45.7ms | 120.6ms | 114.7ms |
| faces_analyze | 2.1ms | 7.1ms | 2.6ms |
| sharp_4x3 | 13.6ms | 46.7ms | 25.1ms |

Peak RSS 377MB (CPU kernels 414MB, LiteRT 1,069MB); the GPU holds 296MB. LiteRT's sequence varied run to run in this
session (266-498ms a photo); its functions alone did not.
