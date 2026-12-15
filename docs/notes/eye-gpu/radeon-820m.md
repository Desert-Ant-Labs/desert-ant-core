# vulkan.float on the Radeon 820M

Evidence for Eye's vulkan.float entry on the Radeon 820M class. The entry is on; see README.md for the policy.

## What ran

The SDK's kernels at commit d0a2c4fa on a Radeon 820M (Ryzen AI 5 330), AMD's own driver 25.20.32.03 (LLPC), Windows
11. The file is Eye's Ant Kernels file, sha256 965d93ec; the runner is eyegpu, built from that commit. The CPU kernels
are the CPU work's runner at 8c5242b7 (4 threads) and LiteRT is 2.3.0 with XNNPACK on 4 threads, all three in one
session, each block after a 60s rest.

## Accuracy

The gate's 933 requests from the 200 calibration photos: photo_peak worst 0.1503 (bar 0.17), spatial 0.2115 (bar
0.246), faces_analyze 0.0019 (bar 0.076). The self-test's lowest cosine is 0.99994. Three GPU runs of the gate in a
second session give the same 36,912,263 bytes.

## Speed

The per-photo sequence (3 photos, 5 faces), 20 runs after 3 warm-ups, over 3; each function alone, median of 15.

| | GPU | CPU kernels | LiteRT |
|---|---|---|---|
| Per photo, median (p10-p90) | 349.1ms (348.9-350.7) | 396.2ms (393.9-403.0) | 596.7ms (589.4-601.8) |
| photo_peak | 152.9ms | 180.1ms | 189.6ms |
| spatial | 159.1ms | 144.1ms | 273.1ms |
| faces_analyze | 3.8ms | 8.3ms | 4.6ms |
| sharp_4x3 | 30.9ms | 58.1ms | 42.4ms |

The GPU takes the photo 1.13x faster than the CPU kernels. spatial alone still loses to them (159.1ms against 144.1ms): its attention products take 31ms of it.
The fused attention is 4-5x slower on this driver, so the class keeps the three-step attention.

Peak working set 478MB (CPU kernels 412MB, LiteRT 1,236MB); the GPU holds 296MB.
