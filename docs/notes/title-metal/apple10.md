# metal.q4 on Apple10

Evidence for Title's metal.q4 entry on Apple GPU family 10 (MTLGPUFamily 1010): the M5 Macs and iPads and the A19 and
A19 Pro iPhones. metal.q4 is on for this family; see README.md for the policy.

## What runs

The kernels are the prototype's at a37ff42c, at M2: float product inputs, with the
choices for Apple10 and later, including the prefill product on Metal 4's matrix units from macOS 26.2 and iOS 26.2.
The model file is Title's shipped file, sha256 855ecfed.

## Title's gate on a device farm

The SDK at c4ca23a5, built into the SDK harness with an XCTest bundle (TitleGateTests) that runs
`TitleMetalDeviceTests` and `DecoderSweepTests` as one pass, twice in one process. Each pass loads Title under the
compiled policy, sweeps the prompt lengths on the CPU kernels and on Metal, and writes the 19 public cards on both.

| Device | OS | Family | Self-test prefill | Self-test decode | Matrix-unit prefill products |
|---|---|---|---|---|---|
| iPhone 17 Pro (A19 Pro) | iOS 26.3.1 | 1010 | 0.99899361 | 0.99956471 | 112 |
| iPad Pro 13-inch, 2025 (M5) | iPadOS 26.4 | 1010 | 0.99899361 | 0.99956471 | 112 |

On both, the load-time self-test passed at the policy's 0.9967 and Metal served every pass, with no memory warning and
no step sent to the CPU kernels. The self-test cosines are the self-test passage's, prefill and after 16 greedy steps.

### Prompt lengths

The 93 lengths `DecoderSweepTests` builds at stride 512, from 1 to 2,048 tokens.

- CPU kernels (the dotprod lane on both): all 93 lines, the hash of the prompt's logits, the greedy token and the hash
  after one step, are identical to the Ant Kernels' reference sweep (`title-native.txt`, sha256 891812a1).
- Metal: 91 lengths; at 2,047 and 2,048 the two steps don't fit Title's 2,048 positions, so the test leaves them out.
  All 91 lines, both cosines against the CPU kernels and all four greedy tokens, are identical to the reference Metal
  sweep (`title-metal.txt`, sha256 beaa09d0). Metal's first token equals the CPU kernels' at 87 of 91 lengths; at 12,
  50, 57 and 577 the two pick different tokens, the lengths where the CPU kernels also part from PyTorch on the RTX
  5090. The lowest cosine is 0.998717 from 79 tokens, Title's shortest prompt, and 0.994330 below it (1 token).

### Cards

The 19 public passages' cards from the SDK prompt ids (sha256 ff2f0139), on Metal and on the CPU kernels: 19 of 19
well-formed on each (the TITLE and DESC lines, not empty, stopped within 96 tokens). Every card's tokens are identical
to the reference cards (`cards.jsonl`, sha256 1bb578f5) on both backends; 7 of 19 are identical between Metal and the
CPU kernels, as M2's float inputs predict.

| Device | Metal per card, median | CPU kernels per card, median |
|---|---|---|
| iPhone 17 Pro (A19 Pro) | 300ms (191-460ms) | 1,003ms |
| iPad Pro 13-inch, 2025 (M5) | 192ms (126-300ms) | 453ms |

From the first pass; the second is within 4ms on Metal. The iPhone's thermal state read fair at the end of the run.

### Determinism

The two passes on each device give the same self-test cosines, the same CPU and Metal sweeps (Metal's logits hashes
included) and the same cards, byte for byte. The iPhone and the iPad give the same Metal sweep, logits hashes and cards
as each other.

No M5 Mac and no OS 26.0 or 26.1 device has run these checks.

## SDK checks on a device farm

The SDK harness's checks at 0160d58d as an XCTest bundle (TitleGateTests), in a device farm, 15 of 15 on each device:

| Device | OS | Time | Matrix-unit prefill products in the self-test |
|---|---|---|---|
| iPhone 17 (A19) | iOS 26.3.1 | 61s | 112 |
| iPhone 17 Pro (A19 Pro) | iOS 26.3.1 | 53s | 112 |
| iPad Pro 13-inch, 2025 (M5) | iPadOS 26.4 | 27s | 112 |

Each reports family 1010; the compiled policy plans metal.q4, then the CPU kernels; Metal serves after its self-test,
whose prefill runs on the matrix units. A self-test against a wrong reference, an injected non-finite step, a GPU error,
a memory warning, a suspended GPU and a non-finite weight each end on the CPU kernels as designed.

## Logits against the CPU kernels

The cosine of Metal's logits against the CPU kernels' after the same tokens, on the 19 public passages (sha256
de915004) and the self-test passage. Prefill is the prompt's logits; decode is after 16 greedy steps.

| Device | Prefill min | Decode min |
|---|---|---|
| iPhone 17 (A19) | 0.99839573 | 0.99903394 |
| iPhone 17 Pro (A19 Pro) | 0.99839573 | 0.99903394 |
| iPad Pro 13-inch, 2025 (M5) | 0.99839573 | 0.99903394 |

Both equal the A20 Pro's (Apple11) to eight places, as the same matrix-unit path predicts.

## Tolerance

1 minus twice the worst distance from 1, rounded down to four places: 1 - 2 x 0.00160427 = 0.99679146, so 0.9967.
