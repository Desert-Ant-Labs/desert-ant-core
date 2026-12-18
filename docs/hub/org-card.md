# Little brains in every product.

A European AI lab building opinionated on-device models and SDKs.

We build the intelligence layer for the devices people already own: small, specialized models that run inside every app, on any chip, and open-weight LLMs that run on device through the same SDK. Nothing leaves the device. No cloud, no account, no bill per use.

## Specialized models

Models for speech, vision and text, each built for one job. On an iPhone 18 Pro, Voz transcribes 10 minutes of speech in under a second.

<!-- models:start -->
<!-- models:end -->

## Open-weight LLMs

LLMs from the Qwen team at Alibaba Cloud, Thinking Machines Lab, Google DeepMind and Mistral AI, converted to run on Apple silicon with Metal, on NVIDIA GPUs with CUDA and on other GPUs with Vulkan. Each lab trained its own model; we convert the weights to run on Ant Kernels.

<!-- llms:start -->
<!-- llms:end -->

## Ant Kernels

[Ant Kernels](https://desertant.com/kernels) is our own engine for running AI on device. With the SDK's default drafting, Qwen4-35B-A3B writes 112 tok/s on a 32GB Mac mini M6 and 724 tok/s on an NVIDIA RTX 5090. On a Mac mini M6, our LLMs hold a quarter of MLX's active memory or less, up to 20x less, because Ant Kernels maps the weights from the model file instead of copying them into the app.

## Try it

Chat with an LLM or benchmark your own machine from the terminal with the [Desert Ant CLI](https://github.com/Desert-Ant-Labs/desert-ant-cli). To add a model to an app, use the SDKs for Swift, Kotlin and JavaScript.

Docs for every model and platform: <https://desertant.com/docs>

Free for up to 100,000 monthly active devices across models, with unlimited inference.

Email [contact@desertant.com](mailto:contact@desertant.com) to tell us what you're building.
