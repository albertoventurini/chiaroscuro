#ifndef RAW_MONO_LOCAL_LAPLACIAN_H
#define RAW_MONO_LOCAL_LAPLACIAN_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct LocalLaplacianParams {
    float alpha       = 0.5f;   // detail enhancement exponent
                                // < 1 = enhance (smaller = stronger)
                                // = 1 = identity (no change)
                                // > 1 = smooth
    float sigma_r     = 0.2f;   // detail/edge threshold as fraction of
                                // white_level (unitless, range ~0.05-0.5)
    int   num_samples = 40;     // intensity quantisation levels (S)
    int   num_levels  = 0;      // pyramid levels (0 = auto from image size)
    int   detail_levels = 3;    // only enhance the finest N pyramid levels
                                // (coarser levels preserve tonal structure)
    bool  verbose     = false;
};

// Halo-free detail enhancement via Local Laplacian Filters.
// Modifies img in-place. No-op when alpha == 1.0.
void local_laplacian_enhance(MonoImage& img,
                              const LocalLaplacianParams& params = {});

// Per-zone tonal alpha specification for display-chain Local Laplacian.
// Zone centres and raised-cosine weighting match structure_zone_centres.
struct ZonedAlpha {
    float global   = 0.0f;             // base slider value (0 = identity)
    float zones[4] = {0, 0, 0, 0};    // additive per-zone modifier (slider space)
};

// Apply Local Laplacian with per-zone tonal weighting.
// Only modifies pyramid levels in [level_begin, level_end).
// Other levels pass through unchanged.
// Operates on display-referred [0,1] data (white_level used internally).
// No-op when effective alpha is ~1.0 for all samples.
void apply_local_laplacian_zoned(MonoImage& img,
                                  const ZonedAlpha& alpha,
                                  int level_begin, int level_end,
                                  float sigma_r = 0.2f,
                                  int num_samples = 30);

} // namespace raw_mono
#endif
