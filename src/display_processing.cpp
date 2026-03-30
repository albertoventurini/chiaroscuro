#include "display_processing.h"
#include "cli_options.h"

#include "lift_whites_deepen_blacks.h"
#include "raw_mono/auto_exposure.h"
#include "raw_mono/grain.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/display_effects.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>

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
    dp.black_point      = preset->black_point;
    dp.white_point      = preset->white_point;
    dp.user.clarity     = preset->clarity;
    dp.user.clarity_enabled = (preset->clarity != 0.0f);
    dp.user.clarity_radius = preset->clarity_radius;
    dp.user.structure      = preset->structure;
    dp.user.fine_details   = preset->fine_details;
    dp.user.local_contrast = preset->local_contrast;
    dp.user.split_tone     = preset->split_tone;

    // Manual contrast overrides preset
    if (opts.has_manual_contrast)
        dp.user.contrast = opts.contrast;

    // Manual soft contrast overrides preset
    if (opts.has_manual_soft_contrast)
        dp.user.soft_contrast = opts.soft_contrast;

    // Manual tonal shift
    if (opts.has_manual_tonal_shift)
        dp.user.tonal_shift = opts.tonal_shift;

    // Manual lift whites / deepen blacks
    if (opts.has_manual_lift_whites)
        dp.user.lift_whites = opts.lift_whites;
    if (opts.has_manual_deepen_blacks)
        dp.user.deepen_blacks = opts.deepen_blacks;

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

    // Manual fine details overrides preset
    if (opts.has_manual_fine_details)
        dp.user.fine_details.global = opts.fine_details;

    // Manual local contrast overrides preset
    if (opts.has_manual_local_contrast)
        dp.user.local_contrast.global = opts.local_contrast;

    // Manual grain overrides
    if (opts.has_manual_grain) {
        dp.user.grain.enabled   = true;
        dp.user.grain.amount    = opts.grain_amount;
        dp.user.grain.size      = opts.grain_size;
        dp.user.grain.roughness = opts.grain_roughness;
        dp.user.grain.seed      = opts.grain_seed;
    }

    // Manual channel brightness
    if (opts.has_channel_brightness) {
        dp.user.channel_brightness[0] = opts.channel_brightness[0];
        dp.user.channel_brightness[1] = opts.channel_brightness[1];
        dp.user.channel_brightness[2] = opts.channel_brightness[2];
    }

    // Deterministic grain seed from filename
    if (opts.input_path)
        dp.image_seed = std::hash<std::string>{}(std::string(opts.input_path));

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
                     dp.user.contrast, dp.black_point, dp.white_point,
                     dp.user.soft_contrast, dp.user.tonal_shift);

    if (dp.user.lift_whites != 0.0f || dp.user.deepen_blacks != 0.0f)
        apply_lift_whites_deepen_blacks(working, dp.user.lift_whites, dp.user.deepen_blacks);

    if (!dp.user.fine_details.is_zero())
        apply_fine_details(working, dp.user.fine_details, dp.llf_mode);

    if (!dp.user.local_contrast.is_zero())
        apply_local_contrast(working, dp.user.local_contrast, dp.llf_mode);

    if (!dp.user.structure.is_zero())
        apply_structure(working, dp.user.structure);

    if (dp.user.clarity_enabled && dp.user.clarity != 0.0f)
        apply_clarity(working, dp.user.clarity, dp.user.clarity_radius);

    apply_srgb_gamma(working);

    if (dp.user.grain.is_active())
        apply_grain(working, dp.user.grain, dp.image_seed);
}

MonoImage crop_image(const MonoImage& src, const CropRect& crop)
{
    if (crop.is_full())
        return src;

    int x0 = std::clamp(static_cast<int>(crop.left   * src.width),  0, src.width);
    int y0 = std::clamp(static_cast<int>(crop.top    * src.height), 0, src.height);
    int x1 = std::clamp(static_cast<int>(crop.right  * src.width),  0, src.width);
    int y1 = std::clamp(static_cast<int>(crop.bottom * src.height), 0, src.height);

    int cw = std::max(x1 - x0, 1);
    int ch = std::max(y1 - y0, 1);

    MonoImage dst;
    dst.width = cw;
    dst.height = ch;
    dst.white_level = src.white_level;
    dst.data.resize(static_cast<size_t>(cw) * ch);

    for (int y = 0; y < ch; ++y) {
        const float* src_row = src.data.data() + static_cast<size_t>(y + y0) * src.width + x0;
        float* dst_row = dst.data.data() + static_cast<size_t>(y) * cw;
        std::copy(src_row, src_row + cw, dst_row);
    }
    return dst;
}

} // namespace raw_mono
