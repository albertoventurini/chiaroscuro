#ifndef RAW_MONO_PIPELINE_H
#define RAW_MONO_PIPELINE_H

#include <vector>

#include "raw_mono/noise_profile.h"
#include "raw_mono/raw_image.h"

namespace raw_mono {

// How to normalise WB multipliers before applying them.
enum class NormMethod {
    min_gain,   // Scale so minimum multiplier = 1.0 (default; avoids boosting noise)
    green       // Scale so green channel = 1.0 (conventional in colour processing)
};

// Processing buffer: Bayer mosaic in 32-bit float.
// Created by subtract_black() from a RawImage; consumed by subsequent stages.
struct ProcessingBuffer {
    std::vector<float> data;   // [row * width + col]
    int width  = 0;
    int height = 0;

    // CFA info (inherited from RawImage).
    unsigned filters    = 0;
    int top_margin      = 0;
    int left_margin     = 0;

    // Effective white level (after linearisation + black subtraction).
    float white_level = 0.0f;

    // CFA colour index at (row, col) within the active area.
    int cfa_color(int row, int col) const
    {
        int r = row + top_margin;
        int c = col + left_margin;
        return static_cast<int>(
            (filters >> (((r << 1 & 14) | (c & 1)) << 1)) & 3);
    }
};

// ── Stage 4: Linearisation ──────────────────────────────────────────────
// Apply the camera's ADC linearisation table to raw integer values.
// This corrects non-linear ADC response so pixel values are proportional
// to photon count.  No-op if the table is empty (sensor already linear).
//
// Transforms pixel data, black levels, AND white level through the LUT
// so they all remain in the same (linearised) domain.
//
// Must be called BEFORE subtract_black() — the table is indexed by raw
// integer ADC codes.
void linearise(RawImage& raw);

// ── Stage 3: Black level subtraction ────────────────────────────────────
// Convert raw Bayer data to 32-bit float, subtract per-channel black
// levels, and clamp to zero.  Returns a ProcessingBuffer ready for
// further pipeline stages.
//
// Call linearise() first if the RawImage has a linearisation table.
ProcessingBuffer subtract_black(const RawImage& raw);

// ── Stage 5: Channel normalisation ──────────────────────────────────
// Equalise gain across R, G, B, G2 channels so that a neutral grey
// scene produces equal values in all channels.  This is the prerequisite
// for treating all Bayer pixels as comparable luminance estimates.
//
// wb_mul[4] are the white balance multipliers to use (e.g. cam_mul or
// pre_mul from the RawImage).  method controls how they are normalised
// before application.
//
// Also updates buf.white_level to reflect the new maximum possible value.
//
// If all wb_mul values are zero or negative, falls back to {1,1,1,1}
// (no normalisation) and returns false.  Returns true on success.
bool normalise_channels(ProcessingBuffer& buf, const float wb_mul[4],
                        NormMethod method = NormMethod::min_gain);

// ── Stage 5.5: Per-channel noise equalisation ──────────────────────
// Attenuate excess noise on WB-amplified channels so the mono output
// has a spatially uniform noise floor.  Not full denoising — just
// channel equalisation.
//
// Uses WB gains only (not filter weights) because filter weights are
// a creative choice; WB gains are a technical correction that introduces
// unwanted noise disparity.
//
// Call after normalise_channels(), before apply_colour_filter().
struct NoiseEqParams {
    NoiseCoeffs coeffs;              // from match_noise_profile()
    float raw_white_level = 0.0f;   // buf.white_level BEFORE WB gains
    float eff_gain[4] = {1,1,1,1};  // WB gains only (not filter weights)
    float strength = 1.0f;          // 0.0 = off, 1.0 = full equalisation
};

void equalise_channel_noise(ProcessingBuffer& buf, const NoiseEqParams& params);

// ── Stage 6: Virtual colour filter ──────────────────────────────────
// Apply per-channel weights to control how scene colours map to grey
// tones.  This is the digital equivalent of shooting B&W film with a
// coloured glass filter (e.g. red filter darkens blue skies).
//
// weights[4] = {R, G, B, G2} channel multipliers.  The neutral filter
// is {1, 1, 1, 1} (no effect).
//
// Also updates buf.white_level to reflect the new maximum possible value.
void apply_colour_filter(ProcessingBuffer& buf, const float weights[4]);

} // namespace raw_mono

#endif // RAW_MONO_PIPELINE_H
