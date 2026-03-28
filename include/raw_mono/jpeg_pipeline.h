#ifndef RAW_MONO_JPEG_PIPELINE_H
#define RAW_MONO_JPEG_PIPELINE_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/presets.h"

namespace raw_mono {

// ── Stage 11: Tone curve ────────────────────────────────────────────────
// Maps scene-referred linear data to display-referred [0, 1].
// Uses Fritsch-Carlson monotone cubic Hermite interpolation from
// arbitrary control points, built into a 65536-entry LUT.
//
//   curve:       ToneCurve with N control points (input, output)
//   black_point: output black (0.0 = true black, >0 = lifted/faded)
//   white_point: output white (1.0 = full white, <1 = subdued highlights)
// Build a tone LUT from a ToneCurve using Fritsch-Carlson monotone cubic
// Hermite interpolation. Populates lut[0..size-1].
void build_tone_lut(float* lut, int size, const ToneCurve& curve,
                    float black_point = 0.0f,
                    float white_point = 1.0f);

void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      float black_point = 0.0f,
                      float white_point = 1.0f);

// Overload: build LUT from curve, apply region offsets + contrast, then apply per-pixel.
void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      const ParametricAdjust& pa, float contrast,
                      float black_point = 0.0f,
                      float white_point = 1.0f,
                      float soft_contrast = 0.0f,
                      float tonal_shift = 0.0f);

// Apply tonal shift to a pre-built tone LUT.
// Tone-aware brightness: positive lifts shadows, negative darkens highlights.
// Endpoints preserved. amount in [-1.0, +1.0].
void apply_tonal_shift_to_lut(float* lut, int size, float amount);

// Apply global contrast to a pre-built tone LUT.
// Scales output around the Zone V (18% mid-gray) pivot.
// contrast in [-1.0, +1.0]: positive steepens, negative flattens.
void apply_contrast_to_lut(float* lut, int size, float contrast);

// Apply soft contrast S-curve to a pre-built tone LUT.
// Polynomial S-curve with soft shoulders: x + s*x*(1-x)*(2x-1).
// strength in [-1.0, +1.0]: positive boosts midtone contrast gently,
// negative compresses it.
void apply_soft_contrast_to_lut(float* lut, int size, float strength);

// Apply parametric region offsets to a pre-built tone LUT.
// Uses raised-cosine blending in log domain, enforces monotonicity.
void apply_region_offsets_to_lut(float* lut, int size, const ParametricAdjust& pa);

// ── Structure (mid-frequency micro-contrast with per-zone weighting) ──
// Same USM formula as clarity but at smaller radius (~10px), with per-pixel
// zone-weighted strength in display space.
// Operates on display-referred [0, 1] data (post-tone-curve, pre-gamma).
void apply_structure(MonoImage& img, const StructureParams& params);

// ── Fine details / local contrast (Local Laplacian) ─────────────────
// Halo-free multi-scale detail enhancement via Local Laplacian filters.
// Fine details operates on the finest pyramid levels (micro-texture).
// Local contrast operates on coarser levels (medium-scale tonal depth).
// Both accept per-zone tonal weighting (shadows/darks/lights/highlights).
// Operates on display-referred [0, 1] data. No-op when params.is_zero().
void apply_fine_details(MonoImage& img, const FineDetailsParams& params);
void apply_local_contrast(MonoImage& img, const LocalContrastParams& params);

// ── Stage 12: Local contrast / clarity ────────────────────────────────
// Large-radius unsharp mask for local contrast enhancement.
//   amount > 0: increases local contrast ("pop")
//   amount < 0: decreases local contrast (soft, dreamy)
//   radius: Gaussian sigma in pixels for the low-pass filter (20-100)
// Operates on display-referred [0, 1] data. Clamps output to [0, 1].
// No-op when amount == 0.
void apply_clarity(MonoImage& img, float amount, float radius);

// ── Stage 16: sRGB gamma encoding ──────────────────────────────────────
// Applies the piecewise sRGB transfer function (LUT-based).
// After this, pixel values are perceptually encoded and ready for
// 8-bit quantisation.
void apply_srgb_gamma(MonoImage& img);

// ── Split tone helpers ─────────────────────────────────────────────────
// Apply split tone colour mapping to a mono value.
// Writes tinted RGB triplet to r, g, b.
void apply_split_tone_rgb(float v, const SplitToneParams& st,
                          float& r, float& g, float& b);

// ── Stage 18: JPEG output ──────────────────────────────────────────────
// Convert float [0, 1] to uint8 [0, 255] and write grayscale JPEG.
// When split_tone is provided and active, writes RGB JPEG with colour tinting.
void write_jpeg(const char* path, const MonoImage& img, int quality = 92,
                const SplitToneParams* split_tone = nullptr);

// Forward declaration for RgbImage (defined in mask_composite.h)
struct RgbImage;

// Write an interleaved float RGB image as JPEG.
void write_jpeg_rgb(const char* path, const RgbImage& img, int quality = 92);

} // namespace raw_mono

#endif // RAW_MONO_JPEG_PIPELINE_H
