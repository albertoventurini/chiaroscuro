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
// The zones are the tonal groups of zones.h, with zone_group_weights().
struct ZonedAlpha {
    float global   = 0.0f;             // base slider value (0 = identity)
    float zones[4] = {0, 0, 0, 0};    // additive per-zone modifier (slider space)
};

// Differences up to this share of the lightness range count as detail and are
// changed; larger ones count as edges and pass.  0.2 is two zones: texture
// stays within that, and the edges of objects mostly do not.  The exact value
// is a judgement call.  Being a step of lightness, it means the same at every
// tone.
inline constexpr float ZONED_SIGMA_R = 0.2f;

// Apply Local Laplacian with per-zone tonal weighting.
// Only modifies pyramid levels in [level_begin, level_end).
// Other levels pass through unchanged.
// img holds lightness: L* of the finished photo, scaled so that white_level is
// L* 100.
// No-op when effective alpha is ~1.0 for all samples.
void apply_local_laplacian_zoned(MonoImage& img,
                                  const ZonedAlpha& alpha,
                                  int level_begin, int level_end,
                                  float sigma_r = ZONED_SIGMA_R,
                                  int num_samples = 30);

} // namespace raw_mono
#endif
