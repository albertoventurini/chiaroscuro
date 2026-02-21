#pragma once

#include "raw_mono/bayer_to_mono.h"

struct Options;  // forward-declare

namespace raw_mono {

struct DisplayParams {
    float base_gain      = 1.0f;  // from auto-exposure or manual --exposure
    float contrast       = 0.0f;  // from AutoExposure
    float black_point    = 0.0f;  // from AutoExposure
    float clarity        = 0.0f;
    float clarity_radius = 60.0f;
};

// Compute display params from scene-referred image + Options.
// Runs histogram analysis (compute_auto_exposure) but does NOT mutate the image.
DisplayParams compute_display_params(const MonoImage& scene, const Options& opts);

// Apply full display chain to a working copy.
// ev_offset is an additional slider adjustment on top of base_gain.
// Total gain = base_gain * 2^ev_offset.
void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         float ev_offset);

} // namespace raw_mono
