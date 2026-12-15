# metal.q4 on Apple9

Evidence for Title's metal.q4 entry on Apple GPU family 9 (MTLGPUFamily 1009): the M3 and M4 Macs and the A17 Pro and
A18 iPhones. metal.q4 is on for this family; see README.md for the policy.

## What runs

The kernels are the prototype's at a37ff42c, at M2: float product inputs, with
Apple9's fixed choices. The model file is Title's shipped file, sha256 855ecfed.

## Kernel gate at a37ff42c

On an M3 Ultra Mac Studio, each of three Title files at M0, M1 and M2: 591 sweep prompts and 30 edge prompts, with
tokens and logits identical bit for bit to the gate run at 9a780f10 (14 of 14 comparisons), 28 of 28 sweeps, 7 of 7
selftests, 42 of 42 model checks, no refusals, and M2 under shader validation with no validation lines. The M4 Max
MacBook Pro passed the 9a780f10 gate; its a37ff42c run waits for the laptop to go idle.

## Logits against the CPU kernels

`TitleMetalDeviceTests.logitsAgainstTheCPUKernels` at 41918355: the cosine of Metal's logits against the CPU kernels'
after the same tokens, on the 19 public passages (sha256 de915004) and the self-test passage. Prefill is the prompt's
logits; decode is after 16 greedy steps.

| Device | Prefill min | Decode min |
|---|---|---|
| M3 Ultra | 0.99841261 | 0.99903898 |
| iPhone 15 Pro (A17 Pro) | 0.99841261 | 0.99903898 |

Controls on the CPU kernels alone, on the self-test prompt: another passage 0.99341823, one token short 0.42214775, a
decode step apart 0.89761215.

## Tolerance

1 minus twice the worst distance from 1, rounded down to four places: 1 - 2 x 0.00158739 = 0.99682522, so 0.9968. The
nearest control, another passage, scores 0.99341823, below it.

Replies match the CPU kernels' on 2 of 4 test passages and part at tokens 18 and 15 on the other two, on every device
measured, as M2's float inputs predict.
