#ifndef RAW_MONO_WAVELET_UTILS_H
#define RAW_MONO_WAVELET_UTILS_H

#include "raw_mono/bayer_to_mono.h"  // NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {
namespace detail {

// Mirror-reflect position into [0, size-1].
int mirror(int pos, int size);

// Smoothstep interpolation: 0 when x <= lo, 1 when x >= hi.
float smoothstep(float lo, float hi, float x);

// Separable à trous convolution with B3-spline kernel at given spacing.
// src → horizontal pass → tmp → vertical pass → dst.
void atrous_blur(const float* src, float* dst, float* tmp,
                 int width, int height, int spacing);

// Separable 3-tap notch filter: [1/4, 1/2, 1/4].
// Unity gain at DC, zero at Nyquist (π).
// src → horizontal pass → tmp → vertical pass → dst.
void notch_filter_3tap(const float* src, float* dst, float* tmp,
                       int width, int height);

// Compute per-pixel colour-strength alpha map from the Bayer mosaic.
// Same 2×2 cell metric as Level 2 adaptive fusion.
// Each 2×2 cell gets a single alpha value shared by all 4 pixels.
void compute_alpha_map(const ProcessingBuffer& buf,
                       float* alpha_map,
                       float lo, float hi, float eps,
                       const NoiseAwareParams* noise_aware);

} // namespace detail
} // namespace raw_mono

#endif // RAW_MONO_WAVELET_UTILS_H
