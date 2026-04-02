#pragma once

#include "raw_mono/demosaic_common.h"

namespace raw_mono {

// GPU-accelerated chroma denoise (edge-aware wavelet BayesShrink in YCbCr).
// Falls back to CPU chroma_denoise_rgb() if GPU is unavailable.
void chroma_denoise_rgb_gpu(DemosaicRgbImage& rgb, float strength = 1.5f);

// Check if GPU chroma denoise is available.
bool chroma_denoise_gpu_available();

} // namespace raw_mono
