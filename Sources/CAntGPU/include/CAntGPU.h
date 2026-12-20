// CAntGPU's umbrella header: the module is exactly the headers listed here. With an umbrella directory instead, a
// module cached before a header was added still validates in a reused build directory and hides that header's
// declarations. Listing them makes a new header an edit to this file, which rebuilds the module.
#pragma once
#include "antgpu.h"
#include "antops.h"
#include "antvit.h"
#include "antllm_eagle3_vk.h"
#include "antllm_g4a_vk.h"
#include "antllm_gpu.h"
#include "antllm_dense_vk.h"
#include "antllm_qwen35_vk.h"
#include "antllm_gptoss_vk.h"
#include "antllm_hybrid_vk.h"
#include "antllm_inkling_vk.h"
#include "antllm_diffusion_gemma_vk.h"
#include "antllm_muse_glimmer_vk.h"
