#ifndef RAW_MONO_RESIDUAL_FUSION_H
#define RAW_MONO_RESIDUAL_FUSION_H

#include "raw_mono/bayer_to_mono.h"  // MonoImage, AdaptiveFusionParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {

// ── Stage 7: Wavelet-Scale-Selective Residual Fusion ──────────────────
//
// Two-pass Bayer-to-mono fusion that decouples checkerboard artifact
// suppression from detail preservation.
//
// Pass 1: adaptive fusion produces a clean, artifact-free base image.
// Pass 2: compute residual (direct - adaptive), decompose into wavelet
//          scales, inject scales 2+ losslessly (no grid artifact at
//          those frequencies), notch-filter only scale 1 in coloured
//          areas using a spatially-adaptive alpha map.
//
// See doc/TASK_RESIDUAL_WAVELET_FUSION.md for the full design.

struct ResidualFusionParams {
    AdaptiveFusionParams adaptive;  // Pass 1 adaptive fusion parameters
    int   num_scales      = 3;     // Wavelet scales for residual decomposition (2-5)
    float strength        = 1.0f;  // Overall recovery strength (0 = pure adaptive, 1 = full)
    float scale1_strength = 0.0f;  // Scale 1 injection strength (0 = drop, 1 = full).
                                   // Default 0: scale 1 contains grid artifact mixed with
                                   // finest detail; dropping it gives best cb/hf.  Scales 2+
                                   // provide the bulk of detail recovery grid-free.
    float epsilon         = 1e-6f; // Numerical stability
};

DemosaicResult bayer_to_mono_residual(const ProcessingBuffer& buf,
                                      const ResidualFusionParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_RESIDUAL_FUSION_H
