#pragma once

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

struct Options;  // forward-declare

namespace raw_mono {

struct DisplayParams {
    float base_gain      = 1.0f;  // from auto-exposure or manual --exposure
    float black_point    = 0.0f;  // preset output black
    float white_point    = 1.0f;  // preset output white
    ToneCurve base_curve = preset_flat.curve;  // mutable copy of preset curve
    ParametricAdjust parametric;               // offsets relative to base_curve
    float clarity        = 0.0f;
    float clarity_radius = 60.0f;
};

// Apply parametric offsets to a base curve, producing the effective curve.
ToneCurve apply_parametric(const ToneCurve& base, const ParametricAdjust& pa);

// Compute display params from scene-referred image + Options.
// Runs histogram analysis (compute_auto_exposure) but does NOT mutate the image.
DisplayParams compute_display_params(const MonoImage& scene, const Options& opts);

// Apply full display chain to a working copy.
// ev_offset is an additional slider adjustment on top of base_gain.
// Total gain = base_gain * 2^ev_offset.
void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         float ev_offset);

} // namespace raw_mono
