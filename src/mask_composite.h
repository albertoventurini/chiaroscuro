#pragma once

#include "mask.h"
#include "display_processing.h"

namespace raw_mono {

// Apply display chain with per-mask adjustments blended via alpha maps.
// scene: read-only source.  output: written with final result.
// If no active masks, falls back to plain apply_display_chain.
void apply_display_chain_masked(const MonoImage& scene,
                                MonoImage& output,
                                const DisplayParams& dp,
                                float ev_offset,
                                MaskList& masks);

} // namespace raw_mono
