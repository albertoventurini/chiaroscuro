#ifndef RAW_MONO_GRAIN_H
#define RAW_MONO_GRAIN_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

#include <cstdint>
#include <vector>

namespace raw_mono {

// Apply film grain to a display-referred [0,1] mono image (post-gamma).
// image_seed: hash derived from filename for deterministic grain when
//             params.seed == 0.
void apply_grain(MonoImage& img, const GrainParams& params,
                 uint64_t image_seed);

// Generate the grain noise map (white noise → blur → variance-normalise).
// Returns w×h floats with unit variance. Only depends on seed, size,
// roughness (and dimensions) — not on amount/response, so it can be cached.
std::vector<float> generate_grain_map(int w, int h, const GrainParams& params,
                                      uint64_t image_seed);

} // namespace raw_mono

#endif // RAW_MONO_GRAIN_H
