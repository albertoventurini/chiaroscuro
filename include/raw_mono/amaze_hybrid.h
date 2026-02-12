#ifndef RAW_MONO_AMAZE_HYBRID_H
#define RAW_MONO_AMAZE_HYBRID_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct AmazeHybridParams {
    // Currently no tuneable parameters — the notch filter is fixed.
    // Struct exists for future extensibility (e.g. detail injection strength).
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
MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_H
