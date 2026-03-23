#ifndef RAW_MONO_DEMOSAIC_COMMON_H
#define RAW_MONO_DEMOSAIC_COMMON_H

#include <cstdint>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// Apply a colour filter to a MonoImage via direct (unsmoothed) gain map.
// Computes the per-pixel ratio (filtered / neutral luminance) from demosaiced
// RGB, applies strength exponent, then multiplies. No guided filter, no
// spatial smoothing — relies on the input RGB being pixel-accurate.
// No-op if filter_weights are neutral (all equal) or strength is 0.
void apply_direct_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength = 1.0f,
                           const float* channel_brightness = nullptr);

// Apply strength exponent to a gain map: gain[i] = pow(gain[i], strength).
// No-op if strength == 1.0. Strength 0.0 resets all gains to 1.0.
void apply_gain_strength(std::vector<float>& gain, float strength);

// Desaturate interleaved float RGB to mono.
// rgb_data: interleaved [R,G,B,...] floats in range [0, white_level].
// channel_weights: {R, G, B} (3 elements), normalised internally so sum=1.
// nullptr = Rec.709 luminance weights.
MonoImage desaturate_float(const float* rgb_data, int width, int height,
                           float white_level,
                           const float* channel_weights = nullptr);

// Desaturate float RGB to mono.
// channel_weights: {R, G, B} (3 elements), normalised internally so sum=1.
// nullptr = Rec.709 luminance weights.
MonoImage desaturate_rgb(const DemosaicRgbImage& rgb,
                         const float* channel_weights = nullptr);

// Compute per-pixel colour gain from demosaiced RGB + filter weights.
// filter_weights: {R, G, B} (3 elements) -- normalised internally so sum=1.
// Returns gain vector: exactly 1.0 for neutral filter (all weights equal),
// varies for non-neutral.
std::vector<float> compute_colour_gain_map(
    const DemosaicRgbImage& rgb,
    const float filter_weights[3],
    const float* channel_brightness = nullptr,
    float epsilon = 1e-6f);

// Denoise demosaiced RGB in-place using wavelet BayesShrink in YCbCr space.
// Converts to YCbCr, denoises all three channels, reconstructs RGB.
// Used to produce clean gain maps for the colour filter — the denoised RGB
// is NOT used for the base mono image (which comes from bayer_to_mono).
void chroma_denoise_rgb(DemosaicRgbImage& rgb, float strength = 1.5f);

// AMaZE demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses clean-room AMaZE operating on the in-memory buffer, so virtual
// colour filters applied in the Bayer domain are visible to the demosaicer.
// Returns DemosaicResult with mono (Rec.709 desaturation) and rgb.
DemosaicResult amaze_demosaic_native(const ProcessingBuffer& buf);

// AHD demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses native AHD operating on the in-memory buffer with CIELab homogeneity.
// cam_xyz is needed for CIELab conversion (may be nullptr for luma-only).
// Returns DemosaicResult with mono (Rec.709 desaturation) and rgb.
DemosaicResult ahd_demosaic_native(const ProcessingBuffer& buf,
                                   const float cam_xyz[4][3]);

} // namespace raw_mono

#endif // RAW_MONO_DEMOSAIC_COMMON_H
