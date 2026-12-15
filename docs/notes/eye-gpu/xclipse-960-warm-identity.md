# vulkan.float on the Xclipse 960, warm identity

Evidence for Eye's vulkan.float entry on the Xclipse 960 class (Galaxy S26), including the long warm run-to-run
identity result that `EyeRuntimePolicyTests` asks of every phone class. The entry is on; see README.md for the policy.

## What ran

A Galaxy S26 (SM-S942B, Exynos 2600, Xclipse 960), Android, on charge. The file is Eye's Ant Kernels file, sha256
965d93ec; the runner is eyegpu, built for Android from each commit named below.

## Accuracy

The gate's 933 requests from the 200 calibration photos, at commits 610c8e32, ce6054b0 and d0a2c4fa: photo_peak worst
0.1503 (bar 0.17), spatial 0.2115 (bar 0.246), faces_analyze 0.0019 (bar 0.076), on all three. The self-test's lowest cosine is
0.99994.

## Warm identity

At ce6054b0: the 933 requests once, then 10 more times back to back on the now warm phone, 12 minutes of GPU work with
the phone at thermal status 2 (moderate) from the second run on. Every run's 36,912,253 output bytes are the same as
the first's. At 610c8e32 the same check, the bar and 2 runs more, gave the same. At d0a2c4fa, whose kernels batch
faces_analyze's branches and submit in parts, the bar and 3 runs more back to back give the same 36,912,253 bytes,
the same as the speed session's run of the gate an hour earlier.

## Speed

At d0a2c4fa, the CPU kernels at 8c5242b7 (4 threads, i8mm) and LiteRT 2.3.0 with XNNPACK on 4 threads in one session,
each block after a cool-down: the per-photo sequence (3 photos, 5 faces), 20 runs after 3 warm-ups, over 3; each
function alone, median of 15.

| | GPU | CPU kernels | LiteRT |
|---|---|---|---|
| Per photo, median (p10-p90) | 255.3ms (252.1-259.4) | 554.5ms (400.0-623.9) | 436.5ms (345.9-531.7) |
| photo_peak | 118.7ms | 269.7ms | 182.9ms |
| spatial | 127.8ms | 250.3ms | 185.4ms |
| faces_analyze | 2.6ms | 7.2ms | 4.5ms |
| sharp_4x3 | 20.8ms | 55.6ms | 44.5ms |

The CPU kernels' and LiteRT's sequences varied with the phone's heat in this session; their functions alone did not.
Submissions go in parts of about a billion multiply-adds on phones: the longest part here took 40.6ms. The first load
takes 1.6s, recording every function's command buffers.

Peak RSS 481MB (CPU kernels 496MB, LiteRT 1,079MB); the GPU holds 296MB.
