#ifndef RAW_MONO_DIRECT_NOTCH_FUSION_H
#define RAW_MONO_DIRECT_NOTCH_FUSION_H

#include "raw_mono/bayer_to_mono.h"  // MonoImage, NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {

// ── Stage 7: Direct-Source Wavelet Notch Fusion ──────────────────────
//
// Single-pass Bayer-to-mono fusion that decomposes the direct readout
// into wavelet scales, notch-filters only scale 1 (where the Bayer
// grid artifact lives as a clean alternating pattern), and reassembles.
//
// The notch filter [1/4, 1/2, 1/4] zeros the exact carrier frequencies
// of the CFA modulation (π,0), (0,π), (π,π).  Because the direct
// readout matches the CFA frequency-domain model exactly, the notch
// removes grid artifacts precisely.  Alpha modulation preserves raw
// detail in neutral areas (no grid to remove).
//
// Advantages over residual fusion:
//   - Single pass (no adaptive fusion needed)
//   - Preserves finest-scale detail (scale 1) instead of dropping it
//   - Simpler algorithm
//
// See doc/TASK_DIRECT_NOTCH_FUSION.md for the full design.

struct DirectNotchParams {
    int   num_scales      = 3;      // Wavelet decomposition depth (2-5)
    float lo_threshold    = 0.05f;  // Alpha map: colour_strength below -> neutral
    float hi_threshold    = 0.20f;  // Alpha map: colour_strength above -> coloured
    float epsilon         = 1e-6f;  // Numerical stability
    const NoiseAwareParams* noise_aware = nullptr;  // Noise-aware alpha map
};

DemosaicResult bayer_to_mono_direct_notch(const ProcessingBuffer& buf,
                                          const DirectNotchParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_DIRECT_NOTCH_FUSION_H
