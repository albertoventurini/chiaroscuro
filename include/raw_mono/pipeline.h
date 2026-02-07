#ifndef RAW_MONO_PIPELINE_H
#define RAW_MONO_PIPELINE_H

#include <vector>

#include "raw_mono/raw_image.h"

namespace raw_mono {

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
    int cfa_color(int row, int col) const;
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

} // namespace raw_mono

#endif // RAW_MONO_PIPELINE_H
