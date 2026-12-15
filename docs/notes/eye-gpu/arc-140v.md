# vulkan.float on the Arc 140V

Evidence for Eye's vulkan.float entry on the Arc 140V class. The entry is on; see README.md for the policy.

## What ran

The SDK's kernels at commit d0a2c4fa on an Arc 140V (Core Ultra 7 256V), Intel driver 101.8860, Windows 11. The file
is Eye's Ant Kernels file, sha256 965d93ec; the runner is eyegpu, built from that commit. The CPU kernels are the CPU
work's runner at 8c5242b7 (4 threads) and LiteRT is 2.3.0 with XNNPACK on 4 threads, all three in one session, each
block after a 60s rest.

## Accuracy

The gate's 933 requests from the 200 calibration photos: photo_peak worst 0.1503 (bar 0.17), spatial 0.2115 (bar
0.246), faces_analyze 0.0019 (bar 0.076). The self-test's lowest cosine is 0.99994. Three GPU runs of the gate in a
second session, at 0ced0f1b, give the same 36,912,266 bytes.

## Speed

The per-photo sequence (3 photos, 5 faces), 20 runs after 3 warm-ups, over 3; each function alone, median of 15.

| | GPU | CPU kernels | LiteRT |
|---|---|---|---|
| Per photo, median (p10-p90) | 135.1ms (125.2-169.9) | 638.3ms (597.8-661.5) | 1,261.5ms (1,234.3-1,272.0) |
| photo_peak | 53.3ms | 282.7ms | 557.2ms |
| spatial | 64.6ms | 209.6ms | 573.8ms |
| faces_analyze | 2.1ms | 8.0ms | 10.9ms |
| sharp_4x3 | 16.5ms | 68.7ms | 70.7ms |

The GPU takes the photo 4.7x faster than the CPU kernels and 9.3x faster than LiteRT.

Peak working set 657MB (CPU kernels 413MB, LiteRT 1,235MB); the GPU holds 304MB.
