#ifndef RAW_MONO_BAYER_TO_MONO_H
#define RAW_MONO_BAYER_TO_MONO_H

#include <vector>

#include "raw_mono/pipeline.h"

namespace raw_mono {

// Output of the Bayer-to-mono conversion: a single-channel monochrome image.
struct MonoImage {
    std::vector<float> data;   // [row * width + col]
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;
};

// ── Stage 7: Bayer-to-mono conversion ───────────────────────────────────
// Convert a gain-normalised, filter-weighted Bayer mosaic into a single-
// channel monochrome image at full sensor resolution.
//
// Level 1 (MVP): Direct readout — each Bayer pixel is used as-is as a
// luminance sample.  After channel normalisation and colour filtering,
// every pixel is already a comparable luminance estimate.
//
// Optional anti-grid filter suppresses the subtle Bayer-pattern grid
// texture that appears on strongly coloured subjects (where different
// CFA channels produce different values even after normalisation).
//
// Parameters:
//   buf           Input ProcessingBuffer (after stages 3-6).
//   strength      Anti-grid suppression: 0.0 = off (pure direct readout),
//                 1.0 = full filter.  Default 0.0.
//   kernel_size   Filter kernel: 3 (3×3) or 5 (5×5).  Default 3.
//   centre_w      Kernel weight for the centre pixel.       Default 0.50.
//   same_w        Kernel weight for same-channel neighbours. Default 0.15.
//   cross_w       Kernel weight for cross-channel neighbours. Default 0.05.
MonoImage bayer_to_mono(const ProcessingBuffer& buf,
                        float strength    = 0.0f,
                        int   kernel_size = 3,
                        float centre_w    = 0.50f,
                        float same_w      = 0.15f,
                        float cross_w     = 0.05f);

// ── Stage 7 Level 2: Adaptive local fusion ───────────────────────────
// Adapt the pixel-combining strategy based on local image content.
// Neutral areas: Gaussian-weighted averaging of all channels for ~2×
// SNR improvement.  Coloured edges: edge-directed same-channel
// interpolation to suppress grid artifacts while preserving detail.
//
// Border pixels (within window_radius of image edge) fall back to
// direct readout (Level 1 with no anti-grid filter).
//
// See PLAN.md §3.7 Level 2 for full algorithm description.
struct AdaptiveFusionParams {
    int   window_radius = 3;      // Analysis/averaging window radius (7×7)
    float sigma_stats   = 1.2f;   // Gaussian sigma for statistics weighting
    float lo_threshold  = 2.0f;   // colour_ratio below this → fully neutral
    float hi_threshold  = 8.0f;   // colour_ratio above this → fully edge-directed
    float epsilon       = 1e-6f;  // Numerical stability term
};

MonoImage bayer_to_mono_adaptive(const ProcessingBuffer& buf,
                                 const AdaptiveFusionParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_BAYER_TO_MONO_H
