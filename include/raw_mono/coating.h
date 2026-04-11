#ifndef RAW_MONO_COATING_H
#define RAW_MONO_COATING_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

#include <cstdint>
#include <vector>

namespace raw_mono {

// Apply coating unevenness to a display-referred [0,1] mono image (post-gamma).
// Simulates density variation from hand-coated emulsion (e.g. cyanotype,
// platinum/palladium).  Low-frequency multiplicative noise modulates local
// density — thick coating areas darken, thin areas lighten.
//
// image_seed: hash derived from filename for deterministic noise when
//             params.seed == 0.
void apply_coating(MonoImage& img, const CoatingParams& params,
                   uint64_t image_seed);

// Generate the coating noise map (white noise -> heavy blur -> normalise).
// Returns w*h floats with unit variance.  Only depends on seed, scale,
// and dimensions, so it can be cached and uploaded to GPU.
std::vector<float> generate_coating_map(int w, int h, const CoatingParams& params,
                                        uint64_t image_seed);

} // namespace raw_mono

#endif // RAW_MONO_COATING_H
