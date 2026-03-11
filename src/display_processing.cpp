#include "display_processing.h"
#include "cli_options.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/jpeg_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace raw_mono {

// ── Display params ──────────────────────────────────────────────────────

DisplayParams compute_display_params(const MonoImage& scene, const Options& opts)
{
    DisplayParams dp;

    // Resolve preset
    const FilmPreset* preset = nullptr;
    if (opts.preset_name) {
        preset = find_preset(opts.preset_name);
        // Already validated by CLI parser, so preset is non-null
    } else if (opts.output_jpeg || !opts.no_gui) {
        preset = &preset_standard;
    } else {
        preset = &preset_flat;
    }

    dp.user.base_curve  = preset->curve;
    dp.user.parametric  = preset->parametric;
    dp.user.contrast    = preset->contrast;
    dp.black_point      = preset->black_point;
    dp.white_point      = preset->white_point;
    dp.user.clarity     = preset->clarity;
    dp.user.clarity_enabled = (preset->clarity != 0.0f);
    dp.user.clarity_radius = preset->clarity_radius;
    dp.user.structure   = preset->structure;

    // Manual contrast overrides preset
    if (opts.has_manual_contrast)
        dp.user.contrast = opts.contrast;

    // Manual clarity overrides preset
    if (opts.has_manual_clarity) {
        dp.user.clarity        = opts.clarity;
        dp.user.clarity_enabled = (opts.clarity != 0.0f);
        dp.user.clarity_radius = opts.clarity_radius;
    }

    // Manual structure overrides preset
    if (opts.has_manual_structure) {
        dp.user.structure.global = opts.structure;
        dp.user.structure.radius = opts.structure_radius;
    }

    if (opts.verbose)
        std::printf("  Preset:     %.*s\n",
                    static_cast<int>(preset->name.size()),
                    preset->name.data());

    // Exposure
    if (opts.has_manual_exposure) {
        dp.base_gain = std::pow(2.0f, opts.exposure_ev);
        if (opts.verbose)
            std::printf("  Exposure:   manual %+.2f EV (gain %.2f)\n",
                        opts.exposure_ev, dp.base_gain);
    } else if (!opts.no_auto_exposure) {
        auto ae = compute_auto_exposure(scene);
        dp.base_gain = ae.gain;
        if (opts.verbose)
            std::printf("  Auto-exposure: %+.2f EV (gain %.2f), "
                        "scene DR %.1f stops\n"
                        "    Zone V at %.0f, Zone III at %.0f, "
                        "Zone VII at %.0f\n",
                        ae.exposure_ev, ae.gain, ae.scene_dr,
                        ae.zone_v, ae.zone_iii, ae.zone_vii);
    }

    return dp;
}

void apply_display_chain(MonoImage& working, const DisplayParams& dp)
{
    float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
    apply_exposure(working, total_gain);

    apply_tone_curve(working, dp.user.base_curve, dp.user.parametric,
                     dp.user.contrast, dp.black_point, dp.white_point);

    if (!dp.user.structure.is_zero())
        apply_structure(working, dp.user.structure);

    if (dp.user.clarity_enabled && dp.user.clarity != 0.0f)
        apply_clarity(working, dp.user.clarity, dp.user.clarity_radius);

    apply_srgb_gamma(working);
}

} // namespace raw_mono
