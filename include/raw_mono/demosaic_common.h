#ifndef RAW_MONO_DEMOSAIC_COMMON_H
#define RAW_MONO_DEMOSAIC_COMMON_H

#include <cstdint>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// RGB intermediate from demosaicing (LibRaw or native).
struct DemosaicRgbImage {
    std::vector<uint16_t> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width = 0;
    int height = 0;
};

// Combined result from any demosaic that produces both mono + RGB.
struct DemosaicResult {
    MonoImage mono;
    DemosaicRgbImage rgb;
};

// Apply a colour filter to a MonoImage via guided-filter-smoothed gain map.
// Computes the per-pixel ratio (filtered / neutral luminance) from demosaiced
// RGB, smooths it with a guided filter using the mono image as guide, then
// multiplies. No-op if filter_weights are neutral (all equal).
// strength: power curve exponent on the gain (1.0 = normal, 0.0 = no effect,
// >1.0 = exaggerated).
void apply_guided_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength = 1.0f);

// Apply a colour filter to a MonoImage via direct (unsmoothed) gain map.
// Computes the per-pixel ratio (filtered / neutral luminance) from demosaiced
// RGB, applies strength exponent, then multiplies. No guided filter, no
// spatial smoothing — relies on the input RGB being pixel-accurate.
// No-op if filter_weights are neutral (all equal) or strength is 0.
void apply_direct_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength = 1.0f);

// Apply strength exponent to a gain map: gain[i] = pow(gain[i], strength).
// No-op if strength == 1.0. Strength 0.0 resets all gains to 1.0.
void apply_gain_strength(std::vector<float>& gain, float strength);

// Desaturate RGB to mono.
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
    float epsilon = 1e-6f);

// Denoise demosaiced RGB in-place using wavelet BayesShrink in YCbCr space.
// Converts to YCbCr, denoises all three channels, reconstructs RGB.
// Used to produce clean gain maps for the colour filter — the denoised RGB
// is NOT used for the base mono image (which comes from bayer_to_mono).
void chroma_denoise_rgb(DemosaicRgbImage& rgb);

// AMaZE demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses clean-room AMaZE operating on the in-memory buffer, so virtual
// colour filters applied in the Bayer domain are visible to the demosaicer.
DemosaicRgbImage amaze_demosaic_native(const ProcessingBuffer& buf);

// AHD demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses native AHD operating on the in-memory buffer with CIELab homogeneity.
// cam_xyz is needed for CIELab conversion (may be nullptr for luma-only).
DemosaicRgbImage ahd_demosaic_native(const ProcessingBuffer& buf,
                                     const float cam_xyz[4][3]);

} // namespace raw_mono

#endif // RAW_MONO_DEMOSAIC_COMMON_H
