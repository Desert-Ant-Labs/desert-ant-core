# cuda.q4: Title on NVIDIA GPUs

Title's runtime policy (`TitleModel.runtimePolicy`) turns cuda.q4 on for the device classes below, on Linux, where
libantcuda.so loads. cuda.q4 runs Title's shipped 4-bit file through the library's text decoder, ahead of Vulkan's
vulkan.float on the same GPU.

## The guard on every device

Before CUDA writes a title, a self-test at load writes a 16-token reply to a fixed passage on CUDA and on the CPU
kernels and requires the same tokens. A device that fails it, or a library without the decoder's calls, keeps the CPU
kernels for the life of the model. After load, the CPU kernels write any text whose logits aren't finite on CUDA, and
CUDA stops for the model on any other error, and for the process on a lost device.

## Classes and their evidence

| Class | Devices | Evidence |
|---|---|---|
| nvidia-rtx5090 | GeForce RTX 5090 | [rtx5090.md](rtx5090.md) |

Every other NVIDIA GPU runs the CPU kernels until its class has its own evidence here. No class bounds the driver: a
driver released after the gate runs cuda.q4 with the self-test above as its only gate, run again for each new driver.
