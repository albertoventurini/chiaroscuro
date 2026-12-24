#pragma once

#include "raw_mono/bayer_to_mono.h"  // MonoImage
#include "raw_mono/progress.h"

namespace raw_mono {

// GPU-accelerated BM3D denoising via SDL3 compute.
// Returns denoised MonoImage, or empty MonoImage on failure
// (caller should fall back to CPU BM3D).
MonoImage denoise_bm3d_gpu(const MonoImage& input, float sigma, int pstep = 3,
                           const Progress& progress = {});

// Check if GPU BM3D is available (SDL3 linked, GPU device can be created).
bool bm3d_gpu_available();

} // namespace raw_mono
