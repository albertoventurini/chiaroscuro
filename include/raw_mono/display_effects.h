#ifndef RAW_MONO_DISPLAY_EFFECTS_H
#define RAW_MONO_DISPLAY_EFFECTS_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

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

// ── Structure (mid-frequency micro-contrast with per-zone weighting) ────
// Same USM formula as clarity but at smaller radius (~10px), with per-pixel
// zone-weighted strength in display space.
// Operates on display-referred [0, 1] data (post-tone-curve, pre-gamma).
void apply_structure(MonoImage& img, const StructureParams& params);

// ── Local contrast / clarity ────────────────────────────────────────────
// Large-radius unsharp mask for local contrast enhancement.
//   amount > 0: increases local contrast ("pop")
//   amount < 0: decreases local contrast (soft, dreamy)
//   radius: Gaussian sigma in pixels for the low-pass filter (20-100)
// Operates on display-referred [0, 1] data. Clamps output to [0, 1].
// No-op when amount == 0.
void apply_clarity(MonoImage& img, float amount, float radius);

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
void apply_split_tone_rgb(float v, const SplitToneParams& st,
                          float& r, float& g, float& b);

} // namespace raw_mono

#endif // RAW_MONO_DISPLAY_EFFECTS_H
