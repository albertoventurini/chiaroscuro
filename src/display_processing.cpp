#include "display_processing.h"
#include "display_module.h"
#include "cli_options.h"

#include "raw_mono/auto_exposure.h"
#include "raw_mono/coating.h"
#include "raw_mono/filters.h"
#include "raw_mono/grain.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/display_effects.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iterator>
#include <vector>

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
    dp.user.coating        = preset->coating;

    // Apply preset filter (if specified)
    if (!preset->filter_name.empty()) {
        const auto* f = find_filter(preset->filter_name);
        if (f) {
            dp.user.filter_name = std::string(f->name);
            dp.user.filter_weights[0] = f->weights[0];
            dp.user.filter_weights[1] = f->weights[1];
            dp.user.filter_weights[2] = f->weights[2];
            dp.user.channel_brightness[0] = f->brightness[0];
            dp.user.channel_brightness[1] = f->brightness[1];
            dp.user.channel_brightness[2] = f->brightness[2];
        }
    }

    // CLI filter (--filter) and raw weights (--weights) override the
    // preset's filter.  export_image() reads them from UserParams.
    if (opts.filter) {
        dp.user.filter_name = std::string(opts.filter->name);
        for (int c = 0; c < 3; ++c) {
            dp.user.filter_weights[c]     = opts.filter->weights[c];
            dp.user.channel_brightness[c] = opts.filter->brightness[c];
        }
    }
    if (opts.has_custom_weights) {
        dp.user.filter_name = "custom";
        for (int c = 0; c < 3; ++c)
            dp.user.filter_weights[c] = opts.custom_weights[c];
    }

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

    // Pixel sharpen (0 = off)
    if (opts.has_manual_pixel_sharpen) {
        dp.user.pixel_sharpen_enabled = (opts.pixel_sharpen > 0.0f);
        if (opts.pixel_sharpen > 0.0f)
            dp.user.pixel_sharpen_amount = opts.pixel_sharpen;
    }

    // Manual local contrast overrides preset
    if (opts.has_manual_local_contrast)
        dp.user.local_contrast.global = opts.local_contrast;

    // Manual grain overrides
    if (opts.has_manual_grain) {
        dp.user.grain.enabled    = true;
        dp.user.grain.amount     = opts.grain_amount;
        dp.user.grain.size       = opts.grain_size;
        dp.user.grain.clumpiness = opts.grain_clumpiness;
        dp.user.grain.tonal_bias = opts.grain_tonal_bias;
        dp.user.grain.seed       = opts.grain_seed;
    }

    // Manual channel brightness
    if (opts.has_channel_brightness) {
        dp.user.channel_brightness[0] = opts.channel_brightness[0];
        dp.user.channel_brightness[1] = opts.channel_brightness[1];
        dp.user.channel_brightness[2] = opts.channel_brightness[2];
    }

    // Asymmetric gain ceiling (always copied so CLI default and GUI default match)
    dp.user.gain_ceiling = opts.gain_ceiling;

    // Upstream RGB/mono settings from the CLI.  export_image() rebuilds the
    // image from these (not from what load_and_process() already applied).
    dp.user.dehaze_strength    = opts.dehaze_strength;
    dp.user.dehaze_distance    = opts.dehaze_distance;
    dp.user.denoise_enabled    = opts.denoise;
    dp.user.denoise_strength   = opts.denoise_strength;
    dp.user.denoise_edge_aware = opts.denoise_edge_aware;
    dp.user.adaptive_denoise   = opts.adaptive_denoise;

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

// ── Module definitions ──────────────────────────────────────────────────

const Module display_chain_modules[] = {
    // 0: Exposure
    {
        "Exposure", false, false,
        [](const DisplayParams& dp) -> bool {
            return dp.base_gain * std::pow(2.0f, dp.user.ev) != 1.0f;
        },
        [](const DisplayParams& dp) -> uint64_t {
            return hash_combine(hash_float(dp.base_gain), hash_float(dp.user.ev));
        },
        [](MonoImage& w, const DisplayParams& dp) {
            float total = dp.base_gain * std::pow(2.0f, dp.user.ev);
            apply_exposure(w, total);
        },
    },
    // 1: Tone Curve
    {
        "Tone Curve", false, false,
        [](const DisplayParams&) -> bool { return true; },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = 0;
            for (int i = 0; i < dp.user.base_curve.num_points; ++i) {
                h = hash_combine(h, hash_float(dp.user.base_curve.points[i].input));
                h = hash_combine(h, hash_float(dp.user.base_curve.points[i].output));
            }
            for (int r = 0; r < NUM_REGIONS; ++r)
                h = hash_combine(h, hash_float(dp.user.parametric[r]));
            h = hash_combine(h, hash_float(dp.user.contrast));
            h = hash_combine(h, hash_float(dp.black_point));
            h = hash_combine(h, hash_float(dp.white_point));
            h = hash_combine(h, hash_float(dp.user.soft_contrast));
            h = hash_combine(h, hash_float(dp.user.tonal_shift));
            h = hash_combine(h, hash_float(dp.user.lift_whites));
            h = hash_combine(h, hash_float(dp.user.deepen_blacks));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            apply_tone_curve(w, dp.user.base_curve, dp.user.parametric,
                             dp.user.contrast, dp.black_point, dp.white_point,
                             dp.user.soft_contrast, dp.user.tonal_shift,
                             dp.user.lift_whites, dp.user.deepen_blacks);
        },
    },
    // 2: Fine Details
    {
        "Fine Details", true, true,
        [](const DisplayParams& dp) -> bool {
            return !dp.user.fine_details.is_zero();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = hash_float(dp.user.fine_details.global);
            for (int z = 0; z < 4; ++z)
                h = hash_combine(h, hash_float(dp.user.fine_details[z]));
            h = hash_combine(h, static_cast<uint64_t>(dp.llf_mode));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (!dp.user.fine_details.is_zero()) {
                if (!dp.user.local_contrast.is_zero() && dp.llf_mode == 2)
                    apply_fine_details_and_local_contrast(
                        w, dp.user.fine_details, dp.user.local_contrast,
                        dp.llf_mode);
                else
                    apply_fine_details(w, dp.user.fine_details, dp.llf_mode);
            }
        },
    },
    // 3: Local Contrast
    {
        "Local Contrast", true, true,
        [](const DisplayParams& dp) -> bool {
            return !dp.user.local_contrast.is_zero();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = hash_float(dp.user.local_contrast.global);
            for (int z = 0; z < 4; ++z)
                h = hash_combine(h, hash_float(dp.user.local_contrast[z]));
            h = hash_combine(h, static_cast<uint64_t>(dp.llf_mode));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (!dp.user.local_contrast.is_zero()) {
                if (!dp.user.fine_details.is_zero() && dp.llf_mode == 2)
                    return;  // already handled by fused path in Fine Details
                apply_local_contrast(w, dp.user.local_contrast, dp.llf_mode);
            }
        },
    },
    // 4: Wavelet CbDL
    {
        "Wavelet CbDL", false, false,
        [](const DisplayParams& dp) -> bool {
            return !dp.user.wavelet_cbdl.is_zero();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = 0;
            for (int i = 0; i < WAVELET_CBDL_LEVELS; ++i)
                h = hash_combine(h, hash_float(dp.user.wavelet_cbdl[i]));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (!dp.user.wavelet_cbdl.is_zero())
                apply_wavelet_cbdl(w, dp.user.wavelet_cbdl);
        },
    },
    // 5: Structure
    {
        "Structure", false, false,
        [](const DisplayParams& dp) -> bool {
            return !dp.user.structure.is_zero();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = hash_float(dp.user.structure.global);
            for (int z = 0; z < 4; ++z)
                h = hash_combine(h, hash_float(dp.user.structure[z]));
            h = hash_combine(h, hash_float(dp.user.structure.radius));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (!dp.user.structure.is_zero())
                apply_structure(w, dp.user.structure);
        },
    },
    // 6: Clarity
    {
        "Clarity", false, false,
        [](const DisplayParams& dp) -> bool {
            return dp.user.clarity_enabled && dp.user.clarity != 0.0f;
        },
        [](const DisplayParams& dp) -> uint64_t {
            return hash_combine(hash_float(dp.user.clarity),
                                hash_float(dp.user.clarity_radius));
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (dp.user.clarity_enabled && dp.user.clarity != 0.0f)
                apply_clarity(w, dp.user.clarity, dp.user.clarity_radius);
        },
    },
    // 7: sRGB Gamma
    {
        "sRGB Gamma", false, false,
        [](const DisplayParams&) -> bool { return true; },
        [](const DisplayParams&) -> uint64_t { return 0; },
        [](MonoImage& w, const DisplayParams&) {
            apply_srgb_gamma(w);
        },
    },
    // 8: Coating Unevenness (low-frequency density modulation, post-gamma)
    {
        "Coating", false, false,
        [](const DisplayParams& dp) -> bool {
            return dp.user.coating.is_active();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = hash_float(dp.user.coating.amount);
            h = hash_combine(h, hash_float(dp.user.coating.scale));
            h = hash_combine(h, static_cast<uint64_t>(dp.user.coating.seed));
            h = hash_combine(h, dp.image_seed);
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (dp.user.coating.is_active())
                apply_coating(w, dp.user.coating, dp.image_seed);
        },
    },
    // 9: Grain (particle model, per pixel; display_chain.comp has the GPU twin)
    {
        "Grain", false, false,
        [](const DisplayParams& dp) -> bool {
            return dp.user.grain.is_active();
        },
        [](const DisplayParams& dp) -> uint64_t {
            uint64_t h = hash_float(dp.user.grain.amount);
            h = hash_combine(h, hash_float(dp.user.grain.size));
            h = hash_combine(h, hash_float(dp.user.grain.clumpiness));
            h = hash_combine(h, hash_float(dp.user.grain.tonal_bias));
            h = hash_combine(h, static_cast<uint64_t>(dp.user.grain.seed));
            h = hash_combine(h, hash_float(dp.user.crop.width()));
            h = hash_combine(h, dp.image_seed);
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp) {
            if (dp.user.grain.is_active())
                apply_grain(w, dp.user.grain, dp.image_seed,
                            grain_output_width(dp, w.width));
        },
    },
};

const size_t num_display_modules = std::size(display_chain_modules);

// ── Display chain ───────────────────────────────────────────────────────

static void apply_module_timed(const Module& mod, MonoImage& working,
                               const DisplayParams& dp)
{
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    mod.apply(working, dp);
    auto t1 = clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  [timing] %-16.*s %7.1f ms\n",
                static_cast<int>(mod.name.size()), mod.name.data(), ms);
}

void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         PipelineCache* cache)
{
    if (!cache) {
        std::printf("  ── display chain (%dx%d) ──\n", working.width, working.height);
        for (size_t i = 0; i < num_display_modules; ++i)
            apply_module_timed(display_chain_modules[i], working, dp);
        std::printf("  ──────────────────────────\n");
        return;
    }

    // Compute cumulative param hash at each module position
    std::vector<uint64_t> cum_hashes(num_display_modules);
    {
        uint64_t h = 0;
        for (size_t i = 0; i < num_display_modules; ++i) {
            h = hash_combine(h, display_chain_modules[i].param_hash(dp));
            cum_hashes[i] = h;
        }
    }

    // Find latest valid cache hit
    int resume_from = 0;
    if (cache->cached_width != working.width
        || cache->cached_height != working.height) {
        cache->invalidate();
        cache->cached_width = working.width;
        cache->cached_height = working.height;
    }

    for (int i = static_cast<int>(num_display_modules) - 1; i >= 0; --i) {
        if (display_chain_modules[i].cache_after
            && cache->slots[i].valid
            && cache->slots[i].cumulative_hash == cum_hashes[i]) {
            working = cache->slots[i].snapshot;
            resume_from = i + 1;
            break;
        }
    }

    // Execute modules from resume point
    std::printf("  ── display chain (%dx%d, resume@%d) ──\n",
                working.width, working.height, resume_from);
    for (int i = 0; i < resume_from; ++i)
        std::printf("  [cached] %-16.*s\n",
                    static_cast<int>(display_chain_modules[i].name.size()),
                    display_chain_modules[i].name.data());
    for (size_t i = resume_from; i < num_display_modules; ++i) {
        apply_module_timed(display_chain_modules[i], working, dp);

        if (display_chain_modules[i].cache_after) {
            cache->slots[i].snapshot = working;
            cache->slots[i].cumulative_hash = cum_hashes[i];
            cache->slots[i].valid = true;
        }
    }
    std::printf("  ──────────────────────────\n");
}

void apply_display_chain(MonoImage& working, const DisplayParams& dp)
{
    apply_display_chain(working, dp, nullptr);
}

float grain_output_width(const DisplayParams& dp, int image_width)
{
    return dp.user.crop.width() * static_cast<float>(image_width);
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
