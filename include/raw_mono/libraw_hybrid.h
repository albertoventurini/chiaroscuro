#ifndef RAW_MONO_LIBRAW_HYBRID_H
#define RAW_MONO_LIBRAW_HYBRID_H

#include <vector>

#include "raw_mono/demosaic_common.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct HybridParams {
};

// LibRaw hybrid fusion: uses LibRaw demosaic as a clean reference to eliminate
// checkerboard artifacts from our direct Bayer readout while preserving
// any genuine detail advantage.
//
// Algorithm:
//   1. direct = bayer_to_mono(buf, strength=0)  (our direct readout)
//   2. ref    = libraw_demosaic(raw_path) via LibRaw (with optional Bayer filter)
//   3. Normalise both to [0,1], compute diff = direct_norm - ref_norm
//   4. Notch-filter diff (removes CB, preserves genuine detail)
//   5. result = ref_norm + smoothed_diff, scaled back to white_level
//
// filter_weights: {R, G, B} colour filter weights applied during RGB→mono
// desaturation (post-demosaic). nullptr = Rec.709 luminance weights.
MonoImage libraw_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const HybridParams& params = {},
                       const float* filter_weights = nullptr);

// Variant that accepts pre-computed demosaiced RGB instead of re-reading from disk.
MonoImage hybrid_from_rgb(
    const DemosaicRgbImage& rgb,
    const ProcessingBuffer& buf,
    const HybridParams& params = {},
    const float* filter_weights = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_LIBRAW_HYBRID_H
