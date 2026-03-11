#pragma once

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

#include <string>

struct Options;  // forward-declare

namespace raw_mono {

struct UserParams {
    float ev              = 0.0f;
    ToneCurve base_curve  = preset_flat.curve;
    ParametricAdjust parametric;
    float contrast        = 0.0f;
    float clarity         = 0.0f;
    bool  clarity_enabled = false;  // derived from clarity != 0 on load
    float clarity_radius  = 60.0f;
    StructureParams structure;
    std::string filter_name = "neutral";
};

struct DisplayParams {
    float base_gain      = 1.0f;  // from auto-exposure or manual --exposure
    float black_point    = 0.0f;  // preset output black
    float white_point    = 1.0f;  // preset output white
    UserParams user;
};

// Compute display params from scene-referred image + Options.
// Runs histogram analysis (compute_auto_exposure) but does NOT mutate the image.
DisplayParams compute_display_params(const MonoImage& scene, const Options& opts);

// Apply full display chain to a working copy.
// Total gain = base_gain * 2^user.ev.
void apply_display_chain(MonoImage& working, const DisplayParams& dp);

} // namespace raw_mono
