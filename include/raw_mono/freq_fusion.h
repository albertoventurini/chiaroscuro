#ifndef RAW_MONO_FREQ_FUSION_H
#define RAW_MONO_FREQ_FUSION_H

#include "raw_mono/bayer_to_mono.h"  // MonoImage, NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {

// ── Stage 7 Level 3: Frequency-Domain Fusion ─────────────────────────
//
// Combines à trous wavelet decomposition with spatially-adaptive channel
// weighting.  Low frequencies: all CFA channels contribute equally (noise
// reduction).  High frequencies in coloured areas: green dominates (grid
// suppressed).  High frequencies in neutral areas: all channels contribute
// (max detail).
//
// See doc/TASK_FREQUENCY_FUSION.md for the full design.

struct FreqFusionParams {
    int   num_scales    = 4;       // wavelet decomposition scales (2–6)
    float rb_base       = 0.25f;   // max R/B attenuation at finest scale (0–1)
    float lo_threshold  = 0.05f;   // colour_strength below → neutral
    float hi_threshold  = 0.20f;   // colour_strength above → full attenuation
    float epsilon       = 1e-6f;   // numerical stability
    const NoiseAwareParams* noise_aware = nullptr;  // optional noise weighting
};

DemosaicResult bayer_to_mono_frequency(const ProcessingBuffer& buf,
                                       const FreqFusionParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_FREQ_FUSION_H
