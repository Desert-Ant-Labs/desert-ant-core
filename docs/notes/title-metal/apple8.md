# metal.q4 on Apple8

Evidence for Title's metal.q4 entry on Apple GPU family 8 (MTLGPUFamily 1008): the M2 Macs and the A15 and A16
iPhones. metal.q4 is on for this family; see README.md for the policy.

## What runs

The kernels are the prototype's at a37ff42c, at M2: float product inputs, with the
choices for Apple8 and later (no split norm, 256-thread attention). The matrix units are off below Apple10. The model
file is Title's shipped file, sha256 855ecfed.

## SDK checks on a device farm

The SDK harness's checks at 0160d58d as an XCTest bundle (TitleGateTests), on an iPhone 14 (A15) on iOS 18.6.2 in a
device farm: 15 of 15 passed in 112s. The device reports family 1008; the compiled policy plans metal.q4, then the CPU
kernels; Metal serves after its self-test; the matrix units are off (0 prefill products on them). A self-test against a
wrong reference, an injected non-finite step, a GPU error, a memory warning, a suspended GPU and a non-finite weight
each end on the CPU kernels as designed. The phone's thermal state read serious at the end of the run.

No M2 Mac or A16 has run these checks, and no Apple8 device has run the kernel gate's sweeps (591 prompts, 30 edge
prompts at M0, M1 and M2).

## Logits against the CPU kernels

The cosine of Metal's logits against the CPU kernels' after the same tokens, on the 19 public passages (sha256
de915004) and the self-test passage. Prefill is the prompt's logits; decode is after 16 greedy steps.

| Device | Prefill min | Decode min |
|---|---|---|
| iPhone 14 (A15) | 0.99841261 | 0.99903898 |

Both equal Apple9's to eight places (M3 Ultra, A17 Pro), as the same kernel choices predict.

## Cards against the CPU kernels

The 19 public passages' cards on Metal and on the CPU kernels, from the SDK prompt ids (sha256 ff2f0139): all 19 parse,
7 are identical token for token, and the other 12 part at tokens 2 to 58, as M2's float inputs predict.

## Tolerance

1 minus twice the worst distance from 1, rounded down to four places: 1 - 2 x 0.00158739 = 0.99682522, so 0.9968, as
for Apple9. The self-test runs at the policy's 0.9967.
