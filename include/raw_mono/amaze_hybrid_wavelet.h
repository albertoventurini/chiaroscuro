#ifndef RAW_MONO_AMAZE_HYBRID_WAVELET_H
#define RAW_MONO_AMAZE_HYBRID_WAVELET_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct HybridWaveletParams {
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

    // Post-fusion colour gain map: {R, G, B} filter weights.
    // When non-null, a per-pixel gain map is computed from AMaZE RGB
    // and exported via gain_map_out for the caller to apply before
    // denoising.  The hybrid diff is computed on neutral (camera-WB)
    // data so the CFA-frequency artefact is avoided.
    // nullptr = no gain map (neutral filter).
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
//
// gain_map_out: when non-null AND channel_weights is set, the per-pixel
// colour gain map is stored here.  The caller should multiply the fused
// mono image by this gain map before denoising.
MonoImage amaze_hybrid_wavelet(const char* raw_path,
                        const ProcessingBuffer& buf,
                        const HybridWaveletParams& params = {},
                        std::vector<float>* gain_map_out = nullptr);

// Variant that accepts pre-computed AMaZE RGB instead of re-reading from disk.
// Used by native AMaZE modes where demosaicing operates on the in-memory buffer.
struct AmazeRgbImage;  // forward declaration
MonoImage amaze_hybrid_wavelet_from_rgb(
    const AmazeRgbImage& rgb,
    const ProcessingBuffer& buf,
    const HybridWaveletParams& params = {},
    std::vector<float>* gain_map_out = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_HYBRID_WAVELET_H
