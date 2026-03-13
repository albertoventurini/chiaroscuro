#ifndef RAW_MONO_NATIVE_DEMOSAIC_H
#define RAW_MONO_NATIVE_DEMOSAIC_H

#include "raw_mono/bayer_to_mono.h"    // MonoImage, NoiseAwareParams
#include "raw_mono/demosaic_common.h"  // DemosaicResult, DemosaicRgbImage
#include "raw_mono/pipeline.h"         // ProcessingBuffer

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
    bool  xtalk_correct     = true;      // enable spectral crosstalk correction
    float xtalk_strength    = 1.9717f;   // scale all crosstalk coefficients (0=off, 1=typical, 2=aggressive)
    float xtalk_edge_thresh = 0.4640f;   // relative gradient threshold for edge rejection

    // Phase 1: directional analysis
    float eps               = 1e-6f;   // numerical stability

    // Phase 2: green interpolation
    float arthresh          = 0.8185f; // ratio threshold for HA fallback
    float homo_eps          = 0.1344f; // homogeneity colour-difference consistency
                                       // threshold (fraction of local signal level)
    int   refine_iters      = 2;       // green refinement iterations (0=skip, max 3)

    // Phase 2a: low-pass filter
    float lpf_spread        = 1.0f;    // LPF kernel spread (0=centre-only, 1=default, >1=wider)

    // Phase 3: colour difference interpolation
    float cd_sharpness      = 1.0f;    // interpolation sharpness (0=bilinear, 1=cubic)
    float edge_gamma        = 1.0f;    // edge-weight exponent (>1=sharper, <1=smoother)

    // Phase 4: luminance assembly
    float lo_threshold      = 0.0206f; // alpha map: neutral below this
    float hi_threshold      = 0.4358f; // alpha map: fully coloured above this
    float lum_weight_r      = 0.1095f; // luminance R weight (green implicit: 1-R-B)
    float lum_weight_b      = 0.0310f; // luminance B weight
    float notch_strength    = 1.0f;    // notch filter blend: 0=off, 1=full filter
    float zipper_strength   = 1.0f;    // zipper correction: 0=off, 1=full correction
    float zipper_threshold  = 0.01f;   // edge gradient threshold (fraction of white_level)
    int   zipper_iters      = 1;       // zipper correction iterations (1-5, each halves residual)
    const NoiseAwareParams* noise_aware = nullptr;  // noise-adaptive alpha + weights

    // Phase 5: Nyquist refinement (optional)
    bool  nyquist_refine    = false;   // enable Nyquist texture handling
    float nyquist_reduction = 0.3f;    // correction reduction at Nyquist pixels
    float nyquist_thresh    = 0.5f;    // Nyquist detection threshold (vcd-hcd divergence)
};

DemosaicResult bayer_to_mono_native(const ProcessingBuffer& buf,
                                    const NativeDemosaicParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_NATIVE_DEMOSAIC_H
