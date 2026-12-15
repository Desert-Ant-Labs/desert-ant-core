# metal.q4: Title on Apple GPUs

Title's runtime policy (`TitleModel.runtimePolicy`) turns metal.q4 on for every Apple GPU of the Apple7 family or
later: M1 and A14 and every later Mac and iPhone GPU. The device class names the lowest family, MTLGPUFamily 1007,
rather than a list, so a family released after Apple11 runs metal.q4 the same way. Nor does it bound the OS: a family
or OS released after the gate runs metal.q4 with the self-test below as its only gate.

## The guard on every device

Before Metal writes a title, a self-test at load compares the cosine of Metal's logits on a fixed prompt against the
CPU kernels' logits for the same prompt. The tolerance is 0.9967, the lowest floor the measured families' runs gave.
A device below it keeps the CPU kernels for the life of the model. After load, the CPU kernels write any text the GPU
fails on (a non-finite step, or GPU work the system refuses in the background), and Metal stops for the model on any
other GPU error or on the system's memory warning.

## Families and their evidence

| Family | Devices | Evidence | Own floor |
|---|---|---|---|
| Apple7 | M1, A14 | [apple7.md](apple7.md) | 0.9967 |
| Apple8 | M2, A15, A16 | [apple8.md](apple8.md) | 0.9968 |
| Apple9 | M3, M4, A17 Pro, A18 | [apple9.md](apple9.md) | 0.9968 |
| Apple10 | M5, A19 | [apple10.md](apple10.md) | 0.9967 |
| Apple11 | M6, A20 Pro | [apple11.md](apple11.md) | 0.9967 |
| Later | | None: on through the self-test | |

Apple8 has the SDK's checks from a device farm (an iPhone 14), but not the kernel gate's sweeps. Apple10 has the full
gate from a device farm (an iPhone 17 Pro and an M5 iPad Pro; see apple10.md). An M2 or M5 Mac has run neither.
