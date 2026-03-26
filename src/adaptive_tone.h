#pragma once
#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct ClaheParams {
    int grid_w      = 8;
    int grid_h      = 8;
    int num_bins    = 1024;
    float clip_limit = 3.0f;
};

// Core CLAHE engine. Input/output are float [0,1] arrays of size width*height.
// Output must be pre-allocated. OpenMP-parallelized.
void clahe(const float* input, float* output, int width, int height,
           const ClaheParams& params);

// Adaptive Contrast: blend CLAHE output with original.
// strength in [-1.0, +1.0]. No-op when strength == 0.
void apply_adaptive_contrast(MonoImage& img, float strength);

} // namespace raw_mono
