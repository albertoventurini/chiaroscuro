#ifndef RAW_MONO_TONE_CURVE_H
#define RAW_MONO_TONE_CURVE_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"
#include "raw_mono/zone_moves.h"

namespace raw_mono {

// ── Tone curve ──────────────────────────────────────────────────────────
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

// Overload: build LUT from curve, apply the tone controls, then apply per-pixel.
void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      const ParametricAdjust& pa, float contrast,
                      float black_point = 0.0f,
                      float white_point = 1.0f,
                      float soft_contrast = 0.0f,
                      float tonal_shift = 0.0f,
                      float lift_whites = 0.0f,
                      float deepen_blacks = 0.0f,
                      const ZoneMoves& zones = {});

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

// Move Shadows, Darks, Lights and Highlights (zones.h) of the finished tones in
// a tone LUT.  Black and white stay where they are.  Must come after every
// other control but the Zones tool.  Tones keep their order and never merge.
void apply_region_offsets_to_lut(float* lut, int size, const ParametricAdjust& pa);

// Apply "deepen blacks" to a pre-built tone LUT.
// Pushes shadow tones darker with (1-y)^4 weight function.
// amount in [0.0, 2.0].
void apply_deepen_blacks_to_lut(float* lut, int size, float amount);

// Apply "lift whites" to a pre-built tone LUT.
// Pushes highlight tones brighter with y^4 weight function.
// amount in [0.0, 2.0].
void apply_lift_whites_to_lut(float* lut, int size, float amount);

// Zones tool: move the zones of the finished tones in a tone LUT.  Must come
// last.  Tones keep their order and never merge.
void apply_zone_moves_to_lut(float* lut, int size, const ZoneMoves& zones);

// All tone controls, in the one order that preview and export share.
void apply_tone_controls_to_lut(float* lut, int size, const ParametricAdjust& pa,
                                float contrast, float soft_contrast,
                                float tonal_shift, float lift_whites,
                                float deepen_blacks, const ZoneMoves& zones);

} // namespace raw_mono

#endif // RAW_MONO_TONE_CURVE_H
