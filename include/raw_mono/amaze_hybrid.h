#ifndef RAW_MONO_AMAZE_HYBRID_H
#define RAW_MONO_AMAZE_HYBRID_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct AmazeHybridParams {
    // Post-fusion colour gain map: {R, G, B} filter weights.
    // When non-null, a per-pixel gain map is computed from AMaZE RGB
    // and exported via gain_map_out for the caller to apply before
    // denoising.  The hybrid diff is computed on neutral (camera-WB)
    // data so the CFA-frequency artefact is avoided.
    // nullptr = no gain map (neutral filter).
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
//
// gain_map_out: when non-null AND channel_weights is set, the per-pixel
// colour gain map is stored here.  The caller should multiply the fused
// mono image by this gain map before denoising.
MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params = {},
                       std::vector<float>* gain_map_out = nullptr);

// Variant that accepts pre-computed AMaZE RGB instead of re-reading from disk.
struct AmazeRgbImage;  // forward declaration
MonoImage amaze_hybrid_from_rgb(
    const AmazeRgbImage& rgb,
    const ProcessingBuffer& buf,
    const AmazeHybridParams& params = {},
    std::vector<float>* gain_map_out = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_H
