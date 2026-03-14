#ifndef RAW_MONO_BAYER_TO_MONO_H
#define RAW_MONO_BAYER_TO_MONO_H

#include <cstdint>
#include <vector>

#include "raw_mono/noise_profile.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// Output of the Bayer-to-mono conversion: a single-channel monochrome image.
struct MonoImage {
    std::vector<float> data;   // [row * width + col]
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;
};

// RGB intermediate from demosaicing (LibRaw or native).
struct DemosaicRgbImage {
    std::vector<uint16_t> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width = 0;
    int height = 0;
};

// Combined result from any fusion/demosaic function.
struct DemosaicResult {
    MonoImage mono;
    DemosaicRgbImage rgb;
    bool has_rgb() const { return !rgb.data.empty(); }
};

// ── Stage 7: Bayer-to-mono direct readout ────────────────────────────────
// Convert a gain-normalised, filter-weighted Bayer mosaic into a single-
// channel monochrome image at full sensor resolution.  Each Bayer pixel
// is copied as-is as a luminance sample (direct readout).  Used internally
// as a baseline by other fusion modes.
DemosaicResult bayer_to_mono(const ProcessingBuffer& buf);

// ── Stage 7 Level 2: Adaptive grid suppression ───────────────────────
// Suppress the Bayer-pattern grid artifact using edge-directed cross-
// channel blending, with intensity adapted to local colour content.
//
// Two layers of grid suppression:
//   1. Base blend (base_blend): always-on edge-directed cross-channel
//      average that suppresses the base Bayer grid (small inter-channel
//      residuals present even after WB normalisation).
//   2. Colour blend (grid_suppress): additional suppression ramped up
//      in coloured areas where the grid is stronger.
//
// Effective blend = base_blend + (1 - base_blend) * alpha * grid_suppress
//   where alpha = smoothstep(lo, hi, colour_strength).
//
// Edge-directed weighting (same-channel gradients at distance 2) ensures
// blending follows edges rather than crossing them, preserving detail.
//
// Colour metric: max fractional deviation of R/G/B values in the local
// 2×2 Bayer cell from their mean.  Using the 2×2 cell (not a large
// window) ensures that sharp edges in neutral scenes are NOT mistaken
// for colour.
//
// Border pixels (within 2 pixels of image edge) use direct readout.
// Noise-aware threshold parameters.  When provided to bayer_to_mono_adaptive,
// replaces the fixed lo_threshold with a per-pixel noise-derived threshold.
struct NoiseAwareParams {
    NoiseCoeffs coeffs;              // from match_noise_profile()
    float raw_white_level = 0.0f;   // buf.white_level BEFORE WB/filter gains
    float eff_gain[4] = {1,1,1,1};  // wb_gain[ch] * filter_weight[ch]
    float sigma_factor = 3.0f;      // threshold = sigma_factor * noise_sigma
};

struct AdaptiveFusionParams {
    float lo_threshold   = 0.05f;  // colour_strength below → base blend only
    float hi_threshold   = 0.20f;  // colour_strength above → full suppression
    float grid_suppress  = 0.5f;   // Additional cross-channel blend for colour (0–1)
    float base_blend     = 0.0f;   // Always-on base grid suppression (0–1)
    float epsilon        = 1e-6f;  // Numerical stability term
    float range_sigma    = 0.01f;  // Bilateral range sigma (fraction of white_level). 0 = disabled.
    const NoiseAwareParams* noise_aware = nullptr;  // null = use fixed lo/hi
};

DemosaicResult bayer_to_mono_adaptive(const ProcessingBuffer& buf,
                                      const AdaptiveFusionParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_BAYER_TO_MONO_H
