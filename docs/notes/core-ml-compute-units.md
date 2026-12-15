# Core ML compute units

On Apple platforms, the SDK builds Core ML programs from Ant Kernels weights and caches them on the device. Opening a program runs no predictions. Core ML can still take time to prepare a program for the Neural Engine on the first prediction.

## Choosing compute units

Pass `computeUnits:` to the model's initializer, for example `Toxic(directory:computeUnits:)`.

- `.all` uses the model's preferred compute units. If the program fails to open, the SDK tries the CPU.
- `.cpuOnly` uses the CPU alone.
- `.cpuAndGPU` and `.cpuAndNPU` try the GPU or Neural Engine first. If that fails to open, the SDK tries the model's usual order.

Programs that open together use the same compute units. If one fails to open, the SDK retries the whole group on the next choice. If all choices fail, the SDK reports the load error. It doesn't switch processors based on prediction results.

The Simulator and the `DAL_COREML_COMPUTE_UNITS` environment variable pin one configuration. The SDK tries it once.
