#ifndef RAW_MONO_LIBRAW_HYBRID_WAVELET_H
#define RAW_MONO_LIBRAW_HYBRID_WAVELET_H

#include <vector>

#include "raw_mono/demosaic_common.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

struct HybridWaveletParams {
    int   num_scales      = 3;     // wavelet scales (2-5)
    float strength        = 1.0f;  // overall detail injection (0=pure demosaic ref)
    float scale1_strength = 0.0f;  // scale 1 injection (0=drop, 1=full)
                                   // Default 0: scale 1 of (direct-ref) is dominated by CB
                                   // artifacts; the demosaic ref already captures genuine
                                   // Nyquist detail.  Scales 2+ carry the real detail advantage.
    float lo_threshold    = 0.05f; // alpha map thresholds
    float hi_threshold    = 0.20f;
    float epsilon         = 1e-6f;
    const NoiseAwareParams* noise_aware = nullptr;

};

// LibRaw hybrid wavelet fusion: spatially-selective wavelet-domain treatment
// of the (direct - demosaic ref) difference.
//
// Unlike libraw_hybrid (global notch filter), this decomposes the difference
// into wavelet scales and only notch-filters scale 1 in coloured areas:
//   - Neutral areas: scale 1 passes through raw (no CB here anyway)
//   - Coloured areas: scale 1 is notch-filtered (removes CB)
//   - Scales 2+: always pass through (genuine detail at lower frequencies)
//
// Returns DemosaicResult with mono (neutral Rec.709 desaturation) and rgb.
// Colour filter gain map is applied by the caller in the shared post-fusion path.
DemosaicResult libraw_hybrid_wavelet(const char* raw_path,
                                     const ProcessingBuffer& buf,
                                     const HybridWaveletParams& params = {});

// Hybrid wavelet mono assembly from RGB + Bayer buffer.
// Exposed for the post-denoise/sharpen pipeline reorder path.
MonoImage hybrid_wavelet_from_rgb(const DemosaicRgbImage& rgb,
                                  const ProcessingBuffer& buf,
                                  const HybridWaveletParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_LIBRAW_HYBRID_WAVELET_H
