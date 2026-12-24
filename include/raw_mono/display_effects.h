#ifndef RAW_MONO_DISPLAY_EFFECTS_H
#define RAW_MONO_DISPLAY_EFFECTS_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

#include <vector>

namespace raw_mono {

// ── Fine details / local contrast (Local Laplacian) ─────────────────────
// Halo-free multi-scale detail enhancement via Local Laplacian filters.
// Fine details operates on the finest pyramid levels (micro-texture).
// Local contrast operates on coarser levels (medium-scale tonal depth).
// Both accept per-zone tonal weighting (shadows/darks/lights/highlights).
// Operates on display-referred [0, 1] data. No-op when params.is_zero().
// llf_mode: 0=FLLF (default), 1=naive, 2=Fourier
void apply_fine_details(MonoImage& img, const FineDetailsParams& params,
                        int llf_mode = 0);
void apply_local_contrast(MonoImage& img, const LocalContrastParams& params,
                          int llf_mode = 0);

// Fused fine details + local contrast: shares pyramid construction when both
// are active. ~2x faster than calling both separately. Only fuses in Fourier
// mode (llf_mode == 2); other modes fall back to sequential calls.
void apply_fine_details_and_local_contrast(MonoImage& img,
                                           const FineDetailsParams& fine,
                                           const LocalContrastParams& contrast,
                                           int llf_mode = 0);

// Gaussian sigma (px) of the smoothing that separates pixel-scale noise from
// the detail Structure and Clarity boost.
inline constexpr float DETAIL_BASE_SIGMA = 2.0f;

// ── Structure (mid-frequency micro-contrast with per-zone weighting) ────
// Same USM formula as clarity but at smaller radius (~10px), with per-pixel
// zone-weighted strength in display space.
// Operates on display-referred [0, 1] data (post-tone-curve, pre-gamma).
//
// detail (optional): the detail mask of the linear scene (pixel_sharpen.h).
// Where it is 0 the image holds only noise at pixel scale, and that scale is
// left out of what gets boosted; larger scales are boosted as before.
// Negative amounts ignore it: smoothing should smooth noise too.
void apply_structure(MonoImage& img, const StructureParams& params,
                     const std::vector<float>* detail = nullptr);

// ── Local contrast / clarity ────────────────────────────────────────────
// Large-radius unsharp mask for local contrast enhancement.
//   amount > 0: increases local contrast ("pop")
//   amount < 0: decreases local contrast (soft, dreamy)
//   radius: Gaussian sigma in pixels for the low-pass filter (20-100)
//   detail: as in apply_structure
// Operates on display-referred [0, 1] data. Clamps output to [0, 1].
// No-op when amount == 0.
void apply_clarity(MonoImage& img, float amount, float radius,
                   const std::vector<float>* detail = nullptr);

// ── Wavelet CbDL (Contrast by Detail Levels) ───────────────────────────
// À-trous wavelet multi-scale detail enhancement with independent
// per-level gain. 5 levels from finest (~1-2px) to coarsest (~16-32px).
// Operates on display-referred [0, 1] data. No-op when params.is_zero().
void apply_wavelet_cbdl(MonoImage& img, const WaveletCbDLParams& params);

// ── sRGB gamma encoding ─────────────────────────────────────────────────
// Applies the piecewise sRGB transfer function (LUT-based).
// After this, pixel values are perceptually encoded and ready for
// 8-bit quantisation.
void apply_srgb_gamma(MonoImage& img);

// ── Split tone helpers ──────────────────────────────────────────────────
// Apply split tone colour mapping to a mono value.
// Writes tinted RGB triplet to r, g, b.
// The tinted colours of the active zones are mixed by weight, so opposite hues
// cancel to a neutral instead of jumping from one hue to the other.  Weights
// adding up to more than 1 (global on top of the zones) are scaled back to 1.
void apply_split_tone_rgb(float v, const SplitToneParams& st,
                          float& r, float& g, float& b);

} // namespace raw_mono

#endif // RAW_MONO_DISPLAY_EFFECTS_H
