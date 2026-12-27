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

// The preset that supplies the base edit (without a sidecar) and the output
// black and white point.
static const FilmPreset& resolve_preset(const Options& opts)
{
    if (opts.preset_name) {
        // Already validated by the CLI parser or the sidecar loader
        if (const FilmPreset* p = find_preset(opts.preset_name))
            return *p;
    }
    return (opts.output_jpeg || !opts.no_gui) ? preset_standard : preset_flat;
}

static void apply_preset(UserParams& u, const FilmPreset& p)
{
    u.base_curve      = p.curve;
    u.parametric      = ParametricAdjust{};
    u.zones           = {};
    u.clarity         = p.clarity;
    u.clarity_enabled = (p.clarity != 0.0f);
    u.clarity_radius  = p.clarity_radius;
    u.structure       = p.structure;
    u.fine_details    = p.fine_details;
    u.local_contrast  = p.local_contrast;
    u.split_tone      = p.split_tone;
    u.coating         = p.coating;
    if (!p.filter_name.empty()) {
        if (const auto* f = find_filter(p.filter_name)) {
            u.filter_name = std::string(f->name);
            for (int c = 0; c < 3; ++c) {
                u.filter_weights[c]     = f->weights[c];
                u.channel_brightness[c] = f->brightness[c];
            }
        }
    }
}

UserParams resolve_user_params(const Options& opts, const UserParams* saved)
{
    UserParams u;
    if (saved) {
        u = *saved;
        if (opts.cli_set.count("preset"))
            apply_preset(u, resolve_preset(opts));
    } else {
        apply_preset(u, resolve_preset(opts));
    }
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& e : opts.edits)
            if (e.pass == pass)
                e.apply(u);
    return u;
}

DisplayParams compute_display_params(const MonoImage& scene, const Options& opts,
                                     const UserParams& user)
{
    DisplayParams dp;
    dp.user = user;

    const FilmPreset& preset = resolve_preset(opts);
    dp.black_point = preset.black_point;
    dp.white_point = preset.white_point;

    // Deterministic grain seed from filename
    if (opts.input_path)
        dp.image_seed = std::hash<std::string>{}(std::string(opts.input_path));

    if (opts.verbose)
        std::printf("  Preset:     %.*s\n",
                    static_cast<int>(preset.name.size()),
                    preset.name.data());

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

bool uses_detail_noise(const UserParams& u)
{
    const StructureParams& s = u.structure;
    const bool structure = s.global > 0.0f || s.shadows > 0.0f || s.darks > 0.0f
                        || s.lights > 0.0f || s.highlights > 0.0f;
    return structure || (u.clarity_enabled && u.clarity > 0.0f);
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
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
            for (int r = 0; r < NUM_ZONE_GROUPS; ++r)
                h = hash_combine(h, hash_float(dp.user.parametric[r]));
            h = hash_combine(h, hash_float(dp.user.contrast));
            h = hash_combine(h, hash_float(dp.black_point));
            h = hash_combine(h, hash_float(dp.white_point));
            h = hash_combine(h, hash_float(dp.user.soft_contrast));
            h = hash_combine(h, hash_float(dp.user.tonal_shift));
            h = hash_combine(h, hash_float(dp.user.lift_whites));
            h = hash_combine(h, hash_float(dp.user.deepen_blacks));
            const ZoneMoves zones = dp.zone_moves();
            for (int n = 0; n < NUM_ZONES; ++n)
                h = hash_combine(h, hash_float(zones[n]));
            return h;
        },
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
            apply_tone_curve(w, dp.user.base_curve, dp.user.parametric,
                             dp.user.contrast, dp.black_point, dp.white_point,
                             dp.user.soft_contrast, dp.user.tonal_shift,
                             dp.user.lift_whites, dp.user.deepen_blacks,
                             dp.zone_moves());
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>* detail) {
            if (!dp.user.structure.is_zero())
                apply_structure(w, dp.user.structure, detail);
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>* detail) {
            if (dp.user.clarity_enabled && dp.user.clarity != 0.0f)
                apply_clarity(w, dp.user.clarity, dp.user.clarity_radius, detail);
        },
    },
    // 7: sRGB Gamma
    {
        "sRGB Gamma", false, false,
        [](const DisplayParams&) -> bool { return true; },
        [](const DisplayParams&) -> uint64_t { return 0; },
        [](MonoImage& w, const DisplayParams&, const std::vector<float>*) {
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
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
        [](MonoImage& w, const DisplayParams& dp, const std::vector<float>*) {
            if (dp.user.grain.is_active())
                apply_grain(w, dp.user.grain, dp.image_seed,
                            grain_output_width(dp, w.width));
        },
    },
};

const size_t num_display_modules = std::size(display_chain_modules);

// ── Display chain ───────────────────────────────────────────────────────

static void apply_module_timed(const Module& mod, MonoImage& working,
                               const DisplayParams& dp,
                               const std::vector<float>* detail)
{
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    mod.apply(working, dp, detail);
    auto t1 = clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  [timing] %-16.*s %7.1f ms\n",
                static_cast<int>(mod.name.size()), mod.name.data(), ms);
}

void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         PipelineCache* cache, const Progress& progress)
{
    // Taken from the scene, before exposure and tone curve: the noise model
    // holds for linear data only.
    std::vector<float> detail;
    if (uses_detail_noise(dp.user))
        detail = detail_mask(working, dp.detail_noise);

    if (!cache) {
        std::printf("  ── display chain (%dx%d) ──\n", working.width, working.height);
        // Relative times, measured; only the progress uses them.
        auto cost = [&](const Module& m) {
            if (!m.is_active(dp)) return 0.0f;
            if (m.name == "Exposure" || m.name == "Tone Curve"
                || m.name == "sRGB Gamma") return 1.0f;
            return m.needs_cpu || m.name == "Grain" ? 25.0f : 12.0f;
        };
        float total = 0.0f, done = 0.0f;
        for (size_t i = 0; i < num_display_modules; ++i)
            total += cost(display_chain_modules[i]);
        for (size_t i = 0; i < num_display_modules; ++i) {
            apply_module_timed(display_chain_modules[i], working, dp, &detail);
            done += cost(display_chain_modules[i]);
            progress.update(done / total);
        }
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
        apply_module_timed(display_chain_modules[i], working, dp, &detail);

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
