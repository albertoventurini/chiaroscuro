#ifndef RAW_MONO_AMAZE_HYBRID_H
#define RAW_MONO_AMAZE_HYBRID_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct AmazeHybridParams {
    // Post-fusion colour gain map: {R, G, B, G2} filter weights.
    // When non-null, the colour filter is applied as a smooth gain map
    // derived from AMaZE RGB, instead of in the Bayer domain.
    // Uses elements [0],[1],[2] (R,G,B); ignores G2.
    // nullptr = no gain map (existing behaviour).
    const float* channel_weights = nullptr;
};

// AMaZE hybrid fusion: uses AMaZE as a clean reference to eliminate
// checkerboard artifacts from our direct Bayer readout while preserving
// any genuine detail advantage.
//
// Algorithm:
//   1. direct = bayer_to_mono(buf, strength=0)  (our direct readout)
//   2. amaze  = amaze_desaturate(raw_path, preserve_orientation=true)
//   3. Normalise both to [0,1], compute diff = direct_norm - amaze_norm
//   4. Notch-filter diff (removes CB, preserves genuine detail)
//   5. result = amaze_norm + smoothed_diff, scaled back to white_level
// gain_map_out: when non-null AND channel_weights is set, the gain map
// is stored here instead of being applied in linear domain.  The caller
// can then apply it later (e.g. after tone-curve in display-referred
// domain).  When null, gain map is applied in linear domain as before.
MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params = {},
                       std::vector<float>* gain_map_out = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_H
