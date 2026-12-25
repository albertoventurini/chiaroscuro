#pragma once

#include "raw_mono/progress.h"
#include "mask.h"
#include "display_processing.h"

namespace raw_mono {

// uses_detail_noise() for an edit with masks, which may add Structure or
// Clarity of their own.
bool uses_detail_noise(const UserParams& u, const MaskList& masks);

// Simple interleaved RGB image for split-tone export.
struct RgbImage {
    std::vector<float> data;  // interleaved R,G,B, size = w*h*3
    int width = 0, height = 0;
};

// Apply display chain with per-mask adjustments blended via alpha maps.
// scene: read-only source.  output: written with final result.
// If no active masks, falls back to plain apply_display_chain.
// When vp is non-null, mask alpha generation uses viewport-aware coordinates.
void apply_display_chain_masked(const MonoImage& scene,
                                MonoImage& output,
                                const DisplayParams& dp,
                                MaskList& masks,
                                const AlphaViewportInfo* vp = nullptr,
                                const Progress& progress = {});

// RGB-aware masked compositing for per-mask split tone on export.
// Returns RGB image with split tone baked in.
RgbImage apply_display_chain_masked_rgb(const MonoImage& scene,
                                        const DisplayParams& dp,
                                        MaskList& masks,
                                        const Progress& progress = {});

} // namespace raw_mono
