#ifndef RAW_MONO_AMAZE_HYBRID_H
#define RAW_MONO_AMAZE_HYBRID_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct AmazeHybridParams {
};

// AMaZE hybrid fusion: uses AMaZE as a clean reference to eliminate
// checkerboard artifacts from our direct Bayer readout while preserving
// any genuine detail advantage.
//
// Algorithm:
//   1. direct = bayer_to_mono(buf, strength=0)  (our direct readout)
//   2. amaze  = amaze_demosaic(raw_path) via LibRaw (with optional Bayer filter)
//   3. Normalise both to [0,1], compute diff = direct_norm - amaze_norm
//   4. Notch-filter diff (removes CB, preserves genuine detail)
//   5. result = amaze_norm + smoothed_diff, scaled back to white_level
//
// filter_weights: {R, G, B} colour filter weights applied during RGB→mono
// desaturation (post-demosaic). nullptr = Rec.709 luminance weights.
MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params = {},
                       const float* filter_weights = nullptr);

// Variant that accepts pre-computed AMaZE RGB instead of re-reading from disk.
struct AmazeRgbImage;  // forward declaration
MonoImage amaze_hybrid_from_rgb(
    const AmazeRgbImage& rgb,
    const ProcessingBuffer& buf,
    const AmazeHybridParams& params = {},
    const float* filter_weights = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_H
