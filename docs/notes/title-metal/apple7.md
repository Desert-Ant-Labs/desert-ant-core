# metal.q4 on Apple7

Evidence for Title's metal.q4 entry on Apple GPU family 7 (MTLGPUFamily 1007): the M1 Macs and the A14 iPhones, the
oldest GPUs the kernels run on. metal.q4 is on for this family; see README.md for the policy.

## What runs

The kernels are the prototype's at a37ff42c, at M2: float product inputs, with
Apple7's fixed choices: decode attention in chunks of 32 positions, prefill attention for four query heads at once, and
the norm and SwiGLU in their own dispatches. The model file is Title's shipped file, sha256 855ecfed.

## Wide-lane decode products

Apple7 runs its decode products through wider kernels of its own, which compute the same values in the same order, so
the tokens and logits are the gated kernels' bit for bit.

On the M1, at decode position 200, the Q4 products went from 27-37GB/s to 38-53GB/s and a step from 7.0ms to 5.5ms.
Three alternating rounds on the 19 public passages, each started at load under 1.5:

| Path | Per title | Decode at 160 tokens | Prefill at 160 tokens |
|---|---:|---:|---:|
| Metal, wide lanes | 370.3-375.6ms | 180-182 tok/s | 2,165-2,186 tok/s |
| Metal at a37ff42c's kernels | 448.4-452.1ms | 136-143 tok/s | 2,166-2,190 tok/s |
| CPU kernels | 378.3-388.5ms | 188-197 tok/s | 1,483-1,486 tok/s |

Cards and tokens match a37ff42c's kernels on 19 of 19 in every round, and the logits after 1, 16 and 64 steps of the
160-token prompt hash the same. On the M3 Ultra and the M6 the kernels and timings are unchanged (115.3-117.5 against
116.6-118.2ms a title on the M3 Ultra, 135.6-136.1 against 136.1-138.0ms on the M6), with cards identical on 19 of 19.

## Kernel gate at a37ff42c

On an M1 Mac mini (16GB), each of three Title files at M0, M1 and M2: 591 sweep prompts and 30 edge prompts, with
tokens and logits identical bit for bit to the gate run at 9a780f10 (14 of 14 comparisons), 28 of 28 sweeps, 7 of 7
selftests, 42 of 42 model checks, no refusals, and M2 under shader validation with no validation lines.

## Logits against the CPU kernels

`TitleMetalDeviceTests.logitsAgainstTheCPUKernels` at 41918355: the cosine of Metal's logits against the CPU kernels'
after the same tokens, on the 19 public passages (sha256 de915004) and the self-test passage. Prefill is the prompt's
logits; decode is after 16 greedy steps.

| Device | Prefill min | Decode min |
|---|---|---|
| M1 | 0.99839064 | 0.99903193 |

Controls on the CPU kernels alone, on the self-test prompt: another passage 0.99341823, one token short 0.42214775, a
decode step apart 0.89761215.

## Tolerance

1 minus twice the worst distance from 1, rounded down to four places: 1 - 2 x 0.00160936 = 0.99678128, so 0.9967. The
nearest control, another passage, scores 0.99341823, below it.

Replies match the CPU kernels' on 2 of 4 test passages and part at tokens 18 and 15 on the other two, as on every other
device measured.

## Memory warnings

In 2 of 4 runs of the serving test on the M1, the system sent a memory warning partway through (unified log,
`ai.desertant:title`: "Title moves to the CPU kernels on a memory warning"), and Title finished those runs on the CPU
kernels, as designed. The test now accepts that exit and says so in its output.
