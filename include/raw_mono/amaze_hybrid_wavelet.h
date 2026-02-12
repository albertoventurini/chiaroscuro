#ifndef RAW_MONO_AMAZE_HYBRID_WAVELET_H
#define RAW_MONO_AMAZE_HYBRID_WAVELET_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct AmazeHybridWaveletParams {
    int   num_scales      = 3;     // wavelet scales (2-5)
    float strength        = 1.0f;  // overall detail injection (0=pure AMaZE)
    float scale1_strength = 0.0f;  // scale 1 injection (0=drop, 1=full)
                                   // Default 0: scale 1 of (direct-AMaZE) is dominated by CB
                                   // artifacts; AMaZE already captures genuine Nyquist detail.
                                   // Scales 2+ carry the real detail advantage.
    float lo_threshold    = 0.05f; // alpha map thresholds
    float hi_threshold    = 0.20f;
    float epsilon         = 1e-6f;
    const NoiseAwareParams* noise_aware = nullptr;

    // Post-fusion colour gain map: {R, G, B, G2} filter weights.
    // When non-null, the colour filter is applied as a smooth gain map
    // derived from AMaZE RGB, instead of in the Bayer domain.
    // Uses elements [0],[1],[2] (R,G,B); ignores G2.
    // nullptr = no gain map (existing behaviour).
    const float* channel_weights = nullptr;
};

// AMaZE hybrid wavelet fusion: spatially-selective wavelet-domain treatment
// of the (direct − AMaZE) difference.
//
// Unlike amaze_hybrid (global notch filter), this decomposes the difference
// into wavelet scales and only notch-filters scale 1 in coloured areas:
//   - Neutral areas: scale 1 passes through raw (no CB here anyway)
//   - Coloured areas: scale 1 is notch-filtered (removes CB)
//   - Scales 2+: always pass through (genuine detail at lower frequencies)
// gain_map_out: when non-null AND channel_weights is set, the gain map
// is stored here instead of being applied in linear domain.  The caller
// can then apply it later (e.g. after tone-curve in display-referred
// domain).  When null, gain map is applied in linear domain as before.
MonoImage amaze_hybrid_wavelet(const char* raw_path,
                        const ProcessingBuffer& buf,
                        const AmazeHybridWaveletParams& params = {},
                        std::vector<float>* gain_map_out = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_WAVELET_H
