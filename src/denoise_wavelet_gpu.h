#pragma once

#include "raw_mono/progress.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise_wavelet.h"

namespace raw_mono {

// GPU-accelerated wavelet denoise (edge-aware à-trous + BayesShrink).
// Shared GPU engine used by both chroma (YCbCr) and mono denoise paths.

// GPU-accelerated chroma denoise in YCbCr space.
// Falls back to CPU chroma_denoise_rgb() if GPU is unavailable.
void chroma_denoise_rgb_gpu(DemosaicRgbImage& rgb, float strength = 1.5f,
                            const Progress& progress = {});

// Check if GPU wavelet denoise is available.
bool wavelet_gpu_available();

// GPU-accelerated wavelet denoise for a mono image.
// sigma: raw noise estimate (not scaled by strength).
// Returns empty MonoImage if GPU is unavailable.
MonoImage denoise_wavelet_gpu(const MonoImage& input, float sigma,
                              const WaveletDenoiseParams& params = {},
                              const Progress& progress = {});

} // namespace raw_mono
