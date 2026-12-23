#ifndef RAW_MONO_WAVELET_UTILS_H
#define RAW_MONO_WAVELET_UTILS_H

#include "raw_mono/bayer_to_mono.h"  // NoiseAwareParams
#include "raw_mono/denoise_wavelet.h" // LayerNoise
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

// Edge-aware à trous convolution with bilateral range weights.
// Non-separable 2D B3-spline kernel (5×5 taps at dyadic spacing).
// Each tap is weighted by a range penalty based on intensity distance
// between centre and neighbour, preventing smoothing across edges.
// inv_range_sigma_sq = 1 / (range_sigma^2), where range_sigma is the
// noise sigma at the current decomposition scale.
void atrous_blur_eaw(const float* src, float* dst,
                     int width, int height, int spacing,
                     float inv_range_sigma_sq);

// Noise sigma of the detail in wavelet layer `scale` (0 = finest).
// from_pixel_sigma: relative to the noise of the image (a noise profile);
// otherwise relative to the finest layer (a MAD estimate).
float wavelet_layer_noise(LayerNoise kind, int scale, bool from_pixel_sigma);

// Noise sigma of the image that layer `scale` is split from, i.e. what is left
// after `scale` blurs: the range sigma of the edge-aware blur.  Relative to
// the same sigma as wavelet_layer_noise().
float wavelet_range_noise(LayerNoise kind, int scale, bool from_pixel_sigma);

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
