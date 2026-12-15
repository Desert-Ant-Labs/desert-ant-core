# Eye on the GPU

Eye's Ant Kernels file runs on a GPU through Vulkan where its class is listed in `EyeModel.antRuntimePolicy`, and on
the CPU kernels everywhere else. This folder holds the gate evidence for each class that is on.

## What runs

`ViTVulkan` runs every op of the image transformer file on the GPU: the trunk, the patch embedding, the pooling head
and the vision heads. Weights stay as the file stores them; activations and sums are f32. Each function is recorded
once into a reusable command buffer. Phones submit each function in parts, so no one submission runs long (the longest
measured, 114ms on an Adreno 810).

## How a class is chosen

`ViTGPU.select` (Sources/Inference/ViTGPU.swift) runs when a caller passes `AntOptions.gpu`. It walks the policy as
Title's and Voz's selection does, under the crash guard: the device's class must be listed with its entry on, the
device must open, and the self-test must pass. The self-test runs every function on a fixed smooth image on the GPU
and on the CPU kernels and holds each output's cosine to 0.999 (`EyeModel.vulkanCosine`); the lowest measured on
every gated class is 0.99994, spatial's crop scores. A GPU that fails at run time hands the session back to the CPU
kernels.

## The bar

The gate's 200 calibration photos (933 requests), each output's nrmse against the float model, worst per function:
photo_peak 0.17, spatial 0.246, faces_analyze 0.076. Every gated class gives the same worst values, since the GPU
computes the same float arithmetic in a different order:

| Function | Bar | GPU worst | CPU kernels worst |
|---|---|---|---|
| photo_peak | 0.17 | 0.1503 (keeper) | 0.1511 |
| spatial | 0.246 | 0.2115 (pet_offset) | 0.2133 |
| faces_analyze | 0.076 | 0.0019 | 0.0035 |
| sharp_* | none | 0.0028-0.0032 | 0.0035-0.0044 |

Two runs on one device give the same bytes for every output.

## Speed

Per photo: the per-photo sequence (3 photos, 5 faces: photo_peak, spatial, faces_analyze twice, sharp_4x3, three times
over with one face less on the last), 20 runs after 3 warm-ups, over 3. Every engine ran in one session on each
machine at d0a2c4fa: the GPU, the CPU kernels at 8c5242b7 (4 threads) and LiteRT with XNNPACK (4 threads), each block
after a rest.

| Class | GPU per photo, median (p10-p90) | CPU kernels | LiteRT | faces_analyze GPU / LiteRT | Peak RSS GPU / CPU / LiteRT |
|---|---|---|---|---|---|
| RTX 5090 | 14.2ms (14.2-14.3) | 231.1ms | 111.1ms | 0.3 / 0.9ms | 476 / 415 / 1,068MB |
| Radeon 780M | 101.0ms (100.6-103.9) | 334.5ms | 328.9ms | 2.1 / 2.6ms | 377 / 414 / 1,069MB |
| Arc 140V | 135.1ms (125.2-169.9) | 638.3ms | 1,261.5ms | 2.1 / 10.9ms | 657 / 413 / 1,235MB |
| Xclipse 960 (Galaxy S26) | 255.3ms (252.1-259.4) | 554.5ms | 436.5ms | 2.6 / 4.5ms | 481 / 496 / 1,079MB |
| Radeon 820M | 349.1ms (348.9-350.7) | 396.2ms | 596.7ms | 3.8 / 4.6ms | 478 / 412 / 1,236MB |

The GPU's own memory is 296-304MB on every class: the weights as stored (77MB), the activations and the scratch.

## Classes not on

Measured at d0a2c4fa, per photo against the same phone's CPU kernels and LiteRT:

| GPU (phone) | GPU per photo | CPU kernels | LiteRT | Why off |
|---|---|---|---|---|
| Adreno 722 (Phone (4a) Pro) | 1,283.5ms | 675.3ms | 923.8ms | slower; the bar passes |
| Adreno 810 (Phone (3a), two phones) | 2,774.3ms, 2,755.4ms | 716.2ms, 716.6ms | 1,089.7ms, 1,084.4ms | slower, and the bar fails: photo_peak worst 3.38, spatial 2.78 on both, from the fused attention |
| Adreno 540 (Galaxy S8+) | none | 3,712.9ms | 3,441.2ms | no Vulkan 1.1 instance (vkCreateInstance -9) |

No farm phone has a Mali. Phone classes also need a long warm run-to-run identity result before an entry may run
(`EyeRuntimePolicyTests`), as Title's phone entries do; the Xclipse 960's is in xclipse-960-warm-identity.md.
