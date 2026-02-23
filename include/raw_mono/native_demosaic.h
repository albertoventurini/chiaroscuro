#ifndef RAW_MONO_NATIVE_DEMOSAIC_H
#define RAW_MONO_NATIVE_DEMOSAIC_H

#include "raw_mono/bayer_to_mono.h"  // MonoImage, NoiseAwareParams
#include "raw_mono/pipeline.h"       // ProcessingBuffer

namespace raw_mono {

// ── Stage 7: Native Monochrome Demosaicing ─────────────────────────
//
// CFA-aware, edge-directed demosaicing that operates directly on the
// Bayer mosaic to produce an optimal luminance image.  Inspired by
// RCD (ratio-corrected interpolation, oscillation-energy direction
// discrimination) and AMaZE (variance-based direction selection,
// adaptive ratio/HA fallback), redesigned for monochrome-only output.
//
// Five phases:
//   1. Directional analysis (4-direction: H/V/D+/D-)
//   2. Green channel interpolation (RCD ratio + AMaZE HA fallback)
//   3. Colour difference interpolation (2D edge-directed)
//   4. Luminance assembly (noise-optimal weights + alpha blend)
//   5. Nyquist texture refinement (optional)
//
// See doc/TASK_NATIVE_MONO_DEMOSAIC.md for the full algorithm.

struct NativeDemosaicParams {
    // Phase 0: spectral crosstalk correction
    const float (*cam_xyz)[3] = nullptr; // XYZ→Camera matrix (for crosstalk coeffs)
    bool  xtalk_correct     = false;   // enable spectral crosstalk correction (off by default)
    float xtalk_strength    = 1.0f;    // scale all crosstalk coefficients (0=off, 1=typical, 2=aggressive)
    float xtalk_edge_thresh = 0.3f;    // relative gradient threshold for edge rejection

    // Phase 1: directional analysis
    float eps               = 1e-6f;   // numerical stability

    // Phase 2: green interpolation
    float arthresh          = 0.75f;   // ratio threshold for HA fallback
    float homo_eps          = 0.10f;   // homogeneity colour-difference consistency
                                       // threshold (fraction of local signal level)
    int   refine_iters      = 1;       // green refinement iterations (0=skip, 1=default, max 3)

    // Phase 4: luminance assembly
    float lo_threshold      = 0.05f;   // alpha map: neutral below this
    float hi_threshold      = 0.20f;   // alpha map: fully coloured above this
    float lum_weight_r      = 0.2126f; // Rec.709 R weight for luminance
    float lum_weight_b      = 0.0722f; // Rec.709 B weight for luminance
    float notch_strength    = 1.0f;    // notch filter blend: 0=off, 1=full filter
    const NoiseAwareParams* noise_aware = nullptr;  // noise-adaptive alpha + weights

    // Phase 5: Nyquist refinement (optional)
    bool  nyquist_refine    = false;   // enable Nyquist texture handling
    float nyquist_reduction = 0.3f;    // correction reduction at Nyquist pixels
};

MonoImage bayer_to_mono_native(const ProcessingBuffer& buf,
                               const NativeDemosaicParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_NATIVE_DEMOSAIC_H
