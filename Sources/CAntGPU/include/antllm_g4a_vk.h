#pragma once
#include <stddef.h>
#include <stdint.h>
#include "antllm_eagle3_vk.h"
#ifdef __cplusplus
extern "C" {
#endif

#define AL_G4A_FAMILY_ID 0x800000E4u
#define AL_G4A_MAX_DRAFT_K 7

typedef struct {
    int is_global;
    int head_dim;
    float scalar;
    const float *in_norm;
    const float *post_att_norm;
    const float *pre_ff_norm;
    const float *post_ff_norm;
    const float *q_norm;
    al_e3_mat_desc q;
    al_e3_mat_desc o;
    al_e3_mat_desc gate_up;
    al_e3_mat_desc down;
} al_g4a_layer_desc;

typedef struct {
    int layers;
    int width;
    int backbone_width;
    int vocab;
    int heads;
    int kv_heads;
    int slide_hd;
    int global_hd;
    int ff;
    int slide_window;
    int num_centroids;
    int centroid_topk;
    uint32_t flags;
    float eps;
    float slide_theta;
    float global_theta;
    float global_partial;
    al_e3_mat_desc pre_proj;
    al_e3_mat_desc post_proj;
    const al_g4a_layer_desc *layer_descs;
    const float *norm;
    al_e3_mat_desc centroids;
    const int32_t *token_ordering;
    al_e3_mat_desc lm_head;
} al_g4a_desc;

#ifdef __cplusplus
}
#endif
