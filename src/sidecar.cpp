#include "sidecar.h"

#include "raw_mono/filters.h"
#include "raw_mono/presets.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <variant>

using json = nlohmann::json;

// ── Enum string helpers ─────────────────────────────────────────────────

static const char* wb_mode_str(Options::WbMode m) {
    switch (m) {
    case Options::WbMode::camera:   return "camera";
    case Options::WbMode::daylight: return "daylight";
    case Options::WbMode::none:     return "none";
    }
    return "camera";
}

static Options::WbMode parse_wb_mode(const std::string& s) {
    if (s == "daylight") return Options::WbMode::daylight;
    if (s == "none")     return Options::WbMode::none;
    return Options::WbMode::camera;
}

static const char* norm_method_str(raw_mono::NormMethod m) {
    switch (m) {
    case raw_mono::NormMethod::min_gain: return "min_gain";
    case raw_mono::NormMethod::green:    return "green";
    }
    return "min_gain";
}

static raw_mono::NormMethod parse_norm_method(const std::string& s) {
    if (s == "green") return raw_mono::NormMethod::green;
    return raw_mono::NormMethod::min_gain;
}

static const char* fusion_mode_str(Options::FusionMode m) {
    switch (m) {
    case Options::FusionMode::libraw:                return "libraw";
    case Options::FusionMode::amaze_native:          return "amaze-native";
    case Options::FusionMode::rcd:                   return "rcd";
    case Options::FusionMode::native:                return "native";
    case Options::FusionMode::bilinear:              return "bilinear";
    case Options::FusionMode::jddcnn:                return "jddcnn";
    }
    return "rcd";
}

static Options::FusionMode parse_fusion_mode(const std::string& s) {
    if (s == "libraw")                return Options::FusionMode::libraw;
    if (s == "amaze-native")          return Options::FusionMode::amaze_native;
    if (s == "rcd")                   return Options::FusionMode::rcd;
    if (s == "native")                return Options::FusionMode::native;
    if (s == "bilinear")              return Options::FusionMode::bilinear;
    if (s == "jddcnn")               return Options::FusionMode::jddcnn;
    return Options::FusionMode::rcd;
}

static const char* denoise_mode_str(raw_mono::DenoiseMode m) {
    switch (m) {
    case raw_mono::DenoiseMode::wavelet: return "wavelet";
    case raw_mono::DenoiseMode::nlm:     return "nlm";
    case raw_mono::DenoiseMode::bm3d:    return "bm3d";
    case raw_mono::DenoiseMode::bm3d_gpu: return "bm3d_gpu";
    }
    return "wavelet";
}

static raw_mono::DenoiseMode parse_denoise_mode(const std::string& s) {
    if (s == "nlm")      return raw_mono::DenoiseMode::nlm;
    if (s == "bm3d")     return raw_mono::DenoiseMode::bm3d;
    if (s == "bm3d_gpu") return raw_mono::DenoiseMode::bm3d_gpu;
    return raw_mono::DenoiseMode::wavelet;
}

static const char* clip_mode_str(raw_mono::ClipMode m) {
    switch (m) {
    case raw_mono::ClipMode::clamp: return "clamp";
    case raw_mono::ClipMode::scale: return "scale";
    }
    return "clamp";
}

static raw_mono::ClipMode parse_clip_mode(const std::string& s) {
    if (s == "scale") return raw_mono::ClipMode::scale;
    return raw_mono::ClipMode::clamp;
}

static const char* shape_type_str(const raw_mono::ShapeParams& p) {
    if (std::holds_alternative<raw_mono::RadialGradientParams>(p))    return "radial";
    if (std::holds_alternative<raw_mono::LuminanceSelectionParams>(p)) return "luminance_selection";
    if (std::holds_alternative<raw_mono::PathParams>(p))              return "path";
    if (std::holds_alternative<raw_mono::BrushParams>(p))             return "brush";
    return "linear";
}

static const char* combine_mode_str(raw_mono::CombineMode m) {
    switch (m) {
    case raw_mono::CombineMode::Union:     return "union";
    case raw_mono::CombineMode::Subtract:  return "subtract";
    case raw_mono::CombineMode::Intersect: return "intersect";
    }
    return "union";
}

static raw_mono::CombineMode parse_combine_mode(const std::string& s) {
    if (s == "subtract")  return raw_mono::CombineMode::Subtract;
    if (s == "intersect") return raw_mono::CombineMode::Intersect;
    return raw_mono::CombineMode::Union;
}

// ── JSON serialization helpers ──────────────────────────────────────────

static json tone_curve_to_json(const raw_mono::ToneCurve& tc) {
    json arr = json::array();
    for (int i = 0; i < tc.num_points; ++i)
        arr.push_back({tc.points[i].input, tc.points[i].output});
    return arr;
}

static raw_mono::ToneCurve tone_curve_from_json(const json& j) {
    raw_mono::ToneCurve tc;
    tc.num_points = 0;
    if (!j.is_array()) return tc;
    for (auto& pt : j) {
        if (tc.num_points >= raw_mono::ToneCurve::MAX_POINTS) break;
        if (pt.is_array() && pt.size() >= 2) {
            tc.points[tc.num_points].input  = pt[0].get<float>();
            tc.points[tc.num_points].output = pt[1].get<float>();
            tc.num_points++;
        }
    }
    return tc;
}

static json parametric_to_json(const raw_mono::ParametricAdjust& p) {
    return {p[0], p[1], p[2], p[3]};
}

static raw_mono::ParametricAdjust parametric_from_json(const json& j) {
    raw_mono::ParametricAdjust p;
    if (j.is_array() && j.size() >= 4) {
        p[0] = j[0].get<float>();
        p[1] = j[1].get<float>();
        p[2] = j[2].get<float>();
        p[3] = j[3].get<float>();
    }
    return p;
}

static json zones_to_json(const raw_mono::ZoneParams& p) {
    return {
        {"groups", std::vector<float>(std::begin(p.groups), std::end(p.groups))},
        {"fine",   std::vector<float>(std::begin(p.fine), std::end(p.fine))}
    };
}

static raw_mono::ZoneParams zones_from_json(const json& j) {
    raw_mono::ZoneParams p;
    auto read = [&j](const char* key, float* out, size_t n) {
        if (!j.contains(key) || !j[key].is_array()) return;
        for (size_t i = 0; i < n && i < j[key].size(); ++i)
            out[i] = j[key][i].get<float>();
    };
    read("groups", p.groups, raw_mono::NUM_ZONE_GROUPS);
    read("fine", p.fine, raw_mono::NUM_ZONES);
    return p;
}

static json structure_to_json(const raw_mono::StructureParams& s) {
    return {
        {"global",     s.global},
        {"shadows",    s.shadows},
        {"darks",      s.darks},
        {"lights",     s.lights},
        {"highlights", s.highlights},
        {"radius",     s.radius}
    };
}

static raw_mono::StructureParams structure_from_json(const json& j) {
    raw_mono::StructureParams s;
    if (!j.is_object()) return s;
    if (j.contains("global"))     s.global     = j["global"].get<float>();
    if (j.contains("shadows"))    s.shadows    = j["shadows"].get<float>();
    if (j.contains("darks"))      s.darks      = j["darks"].get<float>();
    if (j.contains("lights"))     s.lights     = j["lights"].get<float>();
    if (j.contains("highlights")) s.highlights = j["highlights"].get<float>();
    if (j.contains("radius"))     s.radius     = j["radius"].get<float>();
    return s;
}

static json fine_details_to_json(const raw_mono::FineDetailsParams& p) {
    return {
        {"global",     p.global},
        {"shadows",    p.shadows},
        {"darks",      p.darks},
        {"lights",     p.lights},
        {"highlights", p.highlights}
    };
}

static raw_mono::FineDetailsParams fine_details_from_json(const json& j) {
    raw_mono::FineDetailsParams p;
    if (!j.is_object()) return p;
    if (j.contains("global"))     p.global     = j["global"].get<float>();
    if (j.contains("shadows"))    p.shadows    = j["shadows"].get<float>();
    if (j.contains("darks"))      p.darks      = j["darks"].get<float>();
    if (j.contains("lights"))     p.lights     = j["lights"].get<float>();
    if (j.contains("highlights")) p.highlights = j["highlights"].get<float>();
    return p;
}

static json local_contrast_to_json(const raw_mono::LocalContrastParams& p) {
    return {
        {"global",     p.global},
        {"shadows",    p.shadows},
        {"darks",      p.darks},
        {"lights",     p.lights},
        {"highlights", p.highlights}
    };
}

static raw_mono::LocalContrastParams local_contrast_from_json(const json& j) {
    raw_mono::LocalContrastParams p;
    if (!j.is_object()) return p;
    if (j.contains("global"))     p.global     = j["global"].get<float>();
    if (j.contains("shadows"))    p.shadows    = j["shadows"].get<float>();
    if (j.contains("darks"))      p.darks      = j["darks"].get<float>();
    if (j.contains("lights"))     p.lights     = j["lights"].get<float>();
    if (j.contains("highlights")) p.highlights = j["highlights"].get<float>();
    return p;
}

static json wavelet_cbdl_to_json(const raw_mono::WaveletCbDLParams& p) {
    return json::array({p[0], p[1], p[2], p[3], p[4]});
}

static raw_mono::WaveletCbDLParams wavelet_cbdl_from_json(const json& j) {
    raw_mono::WaveletCbDLParams p;
    if (j.is_array() && j.size() >= 5) {
        for (int i = 0; i < 5; ++i)
            p[i] = j[i].get<float>();
    }
    return p;
}

static json split_tone_zone_to_json(const raw_mono::SplitToneZone& z) {
    return {{"hue", z.hue}, {"saturation", z.saturation}};
}

static raw_mono::SplitToneZone split_tone_zone_from_json(const json& j) {
    raw_mono::SplitToneZone z;
    if (j.contains("hue"))        z.hue        = j["hue"].get<float>();
    if (j.contains("saturation")) z.saturation = j["saturation"].get<float>();
    return z;
}

static json split_tone_to_json(const raw_mono::SplitToneParams& st) {
    return {
        {"global",     split_tone_zone_to_json(st.global)},
        {"shadows",    split_tone_zone_to_json(st.shadows)},
        {"darks",      split_tone_zone_to_json(st.darks)},
        {"lights",     split_tone_zone_to_json(st.lights)},
        {"highlights", split_tone_zone_to_json(st.highlights)}
    };
}

static raw_mono::SplitToneParams split_tone_from_json(const json& j) {
    raw_mono::SplitToneParams st;
    if (!j.is_object()) return st;
    if (j.contains("global"))     st.global     = split_tone_zone_from_json(j["global"]);
    if (j.contains("shadows"))    st.shadows    = split_tone_zone_from_json(j["shadows"]);
    if (j.contains("darks"))      st.darks      = split_tone_zone_from_json(j["darks"]);
    if (j.contains("lights"))     st.lights     = split_tone_zone_from_json(j["lights"]);
    if (j.contains("highlights")) st.highlights = split_tone_zone_from_json(j["highlights"]);
    return st;
}

static json adaptive_denoise_to_json(const raw_mono::AdaptiveDenoiseParams& ad) {
    return {
        {"enabled",            ad.enabled},
        {"smooth_denoise",     ad.smooth_denoise},
        {"shadow_denoise",     ad.shadow_denoise},
        {"shadow_threshold",   ad.shadow_threshold},
        {"detail_protect",     ad.detail_protect},
        {"structure_radius",   ad.structure_radius},
        {"detail_threshold",   ad.detail_threshold}
    };
}

static raw_mono::AdaptiveDenoiseParams adaptive_denoise_from_json(const json& j) {
    raw_mono::AdaptiveDenoiseParams ad;
    if (!j.is_object()) return ad;
    if (j.contains("enabled"))            ad.enabled            = j["enabled"].get<bool>();
    if (j.contains("smooth_denoise"))     ad.smooth_denoise     = j["smooth_denoise"].get<float>();
    if (j.contains("shadow_denoise"))     ad.shadow_denoise     = j["shadow_denoise"].get<float>();
    if (j.contains("shadow_threshold"))   ad.shadow_threshold   = j["shadow_threshold"].get<float>();
    if (j.contains("detail_protect"))     ad.detail_protect     = j["detail_protect"].get<float>();
    if (j.contains("structure_radius"))   ad.structure_radius   = j["structure_radius"].get<float>();
    // The old "detail_sensitivity" key was in raw-level² units and is ignored.
    if (j.contains("detail_threshold"))   ad.detail_threshold   = j["detail_threshold"].get<float>();
    return ad;
}

// Particle-model grain, saved under "film_grain". The old noise grain's
// "grain" key is ignored on load, so old edits open with grain off.
static json grain_to_json(const raw_mono::GrainParams& g) {
    return {
        {"enabled",    g.enabled},
        {"amount",     g.amount},
        {"size",       g.size},
        {"clumpiness", g.clumpiness},
        {"tonal_bias", g.tonal_bias},
        {"seed",       g.seed}
    };
}

static raw_mono::GrainParams grain_from_json(const json& j) {
    raw_mono::GrainParams g;
    if (!j.is_object()) return g;
    if (j.contains("enabled"))    g.enabled    = j["enabled"].get<bool>();
    if (j.contains("amount"))     g.amount     = j["amount"].get<float>();
    if (j.contains("size"))       g.size       = j["size"].get<float>();
    if (j.contains("clumpiness")) g.clumpiness = j["clumpiness"].get<float>();
    if (j.contains("tonal_bias")) g.tonal_bias = j["tonal_bias"].get<float>();
    if (j.contains("seed"))       g.seed       = j["seed"].get<uint32_t>();
    return g;
}

static json coating_to_json(const raw_mono::CoatingParams& c) {
    return {
        {"enabled", c.enabled},
        {"amount",  c.amount},
        {"scale",   c.scale},
        {"seed",    c.seed}
    };
}

static raw_mono::CoatingParams coating_from_json(const json& j) {
    raw_mono::CoatingParams c;
    if (!j.is_object()) return c;
    if (j.contains("enabled")) c.enabled = j["enabled"].get<bool>();
    if (j.contains("amount"))  c.amount  = j["amount"].get<float>();
    if (j.contains("scale"))   c.scale   = j["scale"].get<float>();
    if (j.contains("seed"))    c.seed    = j["seed"].get<uint32_t>();
    // Backward compat: old sidecars without enabled flag
    if (!j.contains("enabled") && c.amount > 0.0f)
        c.enabled = true;
    return c;
}

static json user_params_to_json(const raw_mono::UserParams& up) {
    json j = {
        {"ev",             up.ev},
        {"curve",          tone_curve_to_json(up.base_curve)},
        {"parametric",     parametric_to_json(up.parametric)},
        {"contrast",       up.contrast},
        {"soft_contrast",  up.soft_contrast},
        {"tonal_shift", up.tonal_shift},
        {"lift_whites",    up.lift_whites},
        {"deepen_blacks",  up.deepen_blacks},
        {"zones",          zones_to_json(up.zones)},
        {"clarity",         up.clarity},
        {"clarity_enabled", up.clarity_enabled},
        {"clarity_radius",  up.clarity_radius},
        {"structure",       structure_to_json(up.structure)},
        {"fine_details",    fine_details_to_json(up.fine_details)},
        {"local_contrast",  local_contrast_to_json(up.local_contrast)},
        {"wavelet_cbdl",    wavelet_cbdl_to_json(up.wavelet_cbdl)},
        {"filter_name",     up.filter_name},
        {"filter_strength", up.filter_strength},
        {"filter_weights",  {up.filter_weights[0], up.filter_weights[1], up.filter_weights[2]}},
        {"channel_brightness", {up.channel_brightness[0], up.channel_brightness[1], up.channel_brightness[2]}},
        {"gain_ceiling",       up.gain_ceiling},
        {"hue_mix",            std::vector<float>(up.hue_mix.ev, up.hue_mix.ev + raw_mono::kHueBands)},
        {"denoise_enabled",    up.denoise_enabled},
        {"denoise_strength",   up.denoise_strength},
        {"denoise_mode",       denoise_mode_str(up.denoise_mode)},
        {"denoise_edge_aware", up.denoise_edge_aware},
        {"denoise_sigma",      up.denoise_sigma},
        {"nlm_patch",          up.nlm_patch},
        {"nlm_search",         up.nlm_search},
        {"sharpen_enabled",    up.sharpen_enabled},
        {"sharpen_sigma",      up.sharpen_sigma},
        {"sharpen_iterations", up.sharpen_iterations},
        {"sharpen_auto",       up.sharpen_auto},
        {"sharpen_damping",    up.sharpen_damping},
        {"sharpen_range_sigma", up.sharpen_range_sigma},
        {"pixel_sharpen_enabled", up.pixel_sharpen_enabled},
        {"pixel_sharpen_amount",  up.pixel_sharpen_amount},
        {"chroma_denoise",     up.chroma_denoise},
        {"shake_enabled",      up.shake_enabled},
        {"shake_strength",     up.shake_strength},
        {"shake_grain",        up.shake_grain},
        {"dehaze_enabled",     up.dehaze_enabled},
        {"dehaze_strength",    up.dehaze_strength},
        {"dehaze_distance",    up.dehaze_distance},
        {"lens_correction",    up.lens_correction}
    };
    if (up.split_tone.is_active())
        j["split_tone"] = split_tone_to_json(up.split_tone);
    // Also while switched off, so that a tool keeps its settings
    j["adaptive_denoise"] = adaptive_denoise_to_json(up.adaptive_denoise);
    j["film_grain"] = grain_to_json(up.grain);
    j["coating"] = coating_to_json(up.coating);
    if (!up.crop.is_full()) {
        j["crop"] = {
            {"left",   up.crop.left},
            {"top",    up.crop.top},
            {"right",  up.crop.right},
            {"bottom", up.crop.bottom}
        };
        if (up.crop_aspect != 0)
            j["crop_aspect"] = up.crop_aspect;
    }
    if (!up.geometry.is_identity()) {
        j["geometry"] = {
            {"rotation",      up.geometry.rotation},
            {"perspective_v", up.geometry.perspective_v},
            {"perspective_h", up.geometry.perspective_h}
        };
    }
    return j;
}

static raw_mono::UserParams user_params_from_json(const json& j) {
    raw_mono::UserParams up;
    if (j.contains("ev"))             up.ev             = j["ev"].get<float>();
    if (j.contains("curve"))          up.base_curve     = tone_curve_from_json(j["curve"]);
    if (j.contains("parametric"))     up.parametric     = parametric_from_json(j["parametric"]);
    if (j.contains("contrast"))       up.contrast       = j["contrast"].get<float>();
    if (j.contains("soft_contrast"))  up.soft_contrast  = j["soft_contrast"].get<float>();
    if (j.contains("tonal_shift")) up.tonal_shift = j["tonal_shift"].get<float>();
    if (j.contains("lift_whites"))    up.lift_whites    = j["lift_whites"].get<float>();
    if (j.contains("deepen_blacks"))  up.deepen_blacks  = j["deepen_blacks"].get<float>();
    if (j.contains("zones"))          up.zones          = zones_from_json(j["zones"]);
    if (j.contains("clarity"))         up.clarity         = j["clarity"].get<float>();
    if (j.contains("clarity_enabled")) up.clarity_enabled = j["clarity_enabled"].get<bool>();
    else                               up.clarity_enabled = (up.clarity != 0.0f);
    if (j.contains("clarity_radius")) up.clarity_radius  = j["clarity_radius"].get<float>();
    if (j.contains("structure"))      up.structure       = structure_from_json(j["structure"]);
    if (j.contains("fine_details"))   up.fine_details    = fine_details_from_json(j["fine_details"]);
    if (j.contains("local_contrast")) up.local_contrast  = local_contrast_from_json(j["local_contrast"]);
    if (j.contains("wavelet_cbdl"))  up.wavelet_cbdl   = wavelet_cbdl_from_json(j["wavelet_cbdl"]);
    if (j.contains("filter_name"))   up.filter_name    = j["filter_name"].get<std::string>();
    if (j.contains("filter_strength")) up.filter_strength = j["filter_strength"].get<float>();
    if (j.contains("filter_weights") && j["filter_weights"].is_array()
        && j["filter_weights"].size() >= 3) {
        up.filter_weights[0] = j["filter_weights"][0].get<float>();
        up.filter_weights[1] = j["filter_weights"][1].get<float>();
        up.filter_weights[2] = j["filter_weights"][2].get<float>();
    } else {
        // Legacy sidecar without weights: derive from preset name
        auto* f = raw_mono::find_filter(up.filter_name);
        if (f) {
            up.filter_weights[0] = f->weights[0];
            up.filter_weights[1] = f->weights[1];
            up.filter_weights[2] = f->weights[2];
        }
    }
    if (j.contains("channel_brightness") && j["channel_brightness"].is_array()
        && j["channel_brightness"].size() >= 3) {
        up.channel_brightness[0] = j["channel_brightness"][0].get<float>();
        up.channel_brightness[1] = j["channel_brightness"][1].get<float>();
        up.channel_brightness[2] = j["channel_brightness"][2].get<float>();
    } else {
        // Legacy sidecar without brightness: derive from preset name
        auto* f = raw_mono::find_filter(up.filter_name);
        if (f) {
            up.channel_brightness[0] = f->brightness[0];
            up.channel_brightness[1] = f->brightness[1];
            up.channel_brightness[2] = f->brightness[2];
        }
    }
    if (j.contains("gain_ceiling")) up.gain_ceiling = j["gain_ceiling"].get<float>();
    // Hue mixer: 8 EVs in band order (red … magenta); absent = all zero.
    if (j.contains("hue_mix") && j["hue_mix"].is_array()) {
        const auto& a = j["hue_mix"];
        for (int b = 0; b < raw_mono::kHueBands && b < static_cast<int>(a.size()); ++b)
            up.hue_mix.ev[b] = a[b].get<float>();
    }
    if (j.contains("denoise_enabled"))    up.denoise_enabled    = j["denoise_enabled"].get<bool>();
    if (j.contains("denoise_strength"))   up.denoise_strength   = j["denoise_strength"].get<float>();
    if (j.contains("denoise_mode"))       up.denoise_mode       = parse_denoise_mode(j["denoise_mode"].get<std::string>());
    if (j.contains("denoise_edge_aware")) up.denoise_edge_aware = j["denoise_edge_aware"].get<bool>();
    if (j.contains("denoise_sigma"))      up.denoise_sigma      = j["denoise_sigma"].get<float>();
    if (j.contains("nlm_patch"))          up.nlm_patch          = j["nlm_patch"].get<int>();
    if (j.contains("nlm_search"))         up.nlm_search         = j["nlm_search"].get<int>();
    // Backward compat: old sidecars with strength > 0 but no enabled flag
    if (!j.contains("denoise_enabled") && up.denoise_strength > 0.0f)
        up.denoise_enabled = true;
    if (j.contains("sharpen_enabled"))    up.sharpen_enabled    = j["sharpen_enabled"].get<bool>();
    if (j.contains("sharpen_sigma"))      up.sharpen_sigma      = j["sharpen_sigma"].get<float>();
    // Backward compat: old sidecars with sigma > 0 but no enabled flag
    if (!j.contains("sharpen_enabled") && up.sharpen_sigma > 0.0f)
        up.sharpen_enabled = true;
    if (j.contains("sharpen_iterations")) up.sharpen_iterations = j["sharpen_iterations"].get<int>();
    // Backward compat: before the key existed the radius was always manual
    up.sharpen_auto = j.contains("sharpen_auto") && j["sharpen_auto"].get<bool>();
    // Backward compat: manual 1.0 px used to be the default. With sharpening
    // off it was never chosen, so use today's default, auto.
    if (!up.sharpen_enabled && !up.sharpen_auto && up.sharpen_sigma == 1.0f)
        up.sharpen_auto = true;
    if (j.contains("sharpen_damping"))    up.sharpen_damping    = j["sharpen_damping"].get<float>();
    if (j.contains("sharpen_range_sigma")) up.sharpen_range_sigma = j["sharpen_range_sigma"].get<float>();
    if (j.contains("pixel_sharpen_enabled")) up.pixel_sharpen_enabled = j["pixel_sharpen_enabled"].get<bool>();
    if (j.contains("pixel_sharpen_amount"))  up.pixel_sharpen_amount  = j["pixel_sharpen_amount"].get<float>();
    if (j.contains("chroma_denoise"))     up.chroma_denoise     = j["chroma_denoise"].get<float>();
    if (j.contains("shake_enabled"))     up.shake_enabled      = j["shake_enabled"].get<bool>();
    if (j.contains("shake_strength"))    up.shake_strength     = j["shake_strength"].get<float>();
    if (j.contains("shake_grain"))       up.shake_grain        = j["shake_grain"].get<float>();
    if (j.contains("dehaze_strength"))   up.dehaze_strength    = j["dehaze_strength"].get<float>();
    if (j.contains("dehaze_enabled"))    up.dehaze_enabled     = j["dehaze_enabled"].get<bool>();
    else                                 up.dehaze_enabled     = (up.dehaze_strength > 0.0f);
    if (j.contains("dehaze_distance"))   up.dehaze_distance    = j["dehaze_distance"].get<float>();
    if (j.contains("lens_correction"))   up.lens_correction    = j["lens_correction"].get<bool>();
    if (j.contains("split_tone"))        up.split_tone         = split_tone_from_json(j["split_tone"]);
    if (j.contains("adaptive_denoise"))  up.adaptive_denoise   = adaptive_denoise_from_json(j["adaptive_denoise"]);
    if (j.contains("film_grain"))        up.grain              = grain_from_json(j["film_grain"]);
    if (j.contains("coating"))           up.coating            = coating_from_json(j["coating"]);
    if (j.contains("crop") && j["crop"].is_object()) {
        auto& c = j["crop"];
        if (c.contains("left"))   up.crop.left   = c["left"].get<float>();
        if (c.contains("top"))    up.crop.top    = c["top"].get<float>();
        if (c.contains("right"))  up.crop.right  = c["right"].get<float>();
        if (c.contains("bottom")) up.crop.bottom = c["bottom"].get<float>();
    }
    if (j.contains("crop_aspect")) up.crop_aspect = j["crop_aspect"].get<int>();
    if (j.contains("geometry") && j["geometry"].is_object()) {
        auto& g = j["geometry"];
        if (g.contains("rotation"))      up.geometry.rotation      = g["rotation"].get<float>();
        if (g.contains("perspective_v")) up.geometry.perspective_v = g["perspective_v"].get<float>();
        if (g.contains("perspective_h")) up.geometry.perspective_h = g["perspective_h"].get<float>();
    }
    return up;
}

// Brush strokes are written once, in the root "strokes" array; shapes refer to
// them by index.  Every history entry holds all masks, so writing them in place
// would make the file grow with the square of the number of strokes.
struct StrokeWriter {
    json strokes = json::array();
    std::unordered_map<const raw_mono::BrushStroke*, size_t> index;

    size_t add(const raw_mono::BrushStrokePtr& s) {
        const auto [it, is_new] = index.try_emplace(s.get(), strokes.size());
        if (is_new) {
            // One string, not an array: the file is indented and would use a
            // line per number.  to_chars writes the shortest text that reads
            // back as the same float, whatever the system's decimal separator.
            std::string points;
            char buf[32];
            auto add_number = [&](float v) {
                points.append(buf, std::to_chars(buf, buf + sizeof(buf), v).ptr);
            };
            for (const auto& p : s->points) {
                if (!points.empty()) points += ' ';
                add_number(p.x);
                points += ',';
                add_number(p.y);
            }
            strokes.push_back({{"size", s->size}, {"softness", s->softness},
                               {"strength", s->strength}, {"erase", s->erase},
                               {"points", points}});
        }
        return it->second;
    }
};

using StrokeTable = std::vector<raw_mono::BrushStrokePtr>;

static StrokeTable strokes_from_json(const json& root) {
    StrokeTable table;
    if (!root.contains("strokes") || !root["strokes"].is_array()) return table;
    for (auto& j : root["strokes"]) {
        auto s = std::make_shared<raw_mono::BrushStroke>();
        if (j.contains("size"))     s->size     = j["size"].get<float>();
        if (j.contains("softness")) s->softness = j["softness"].get<float>();
        if (j.contains("strength")) s->strength = j["strength"].get<float>();
        if (j.contains("erase"))    s->erase    = j["erase"].get<bool>();
        if (j.contains("points")) {
            std::istringstream in(j["points"].get<std::string>());
            raw_mono::BrushPoint p;
            char comma;
            while (in >> p.x >> comma >> p.y)
                s->points.push_back(p);
        }
        table.push_back(std::move(s));
    }
    return table;
}

static json shape_to_json(const raw_mono::Shape& s, StrokeWriter& sw) {
    json j;
    j["type"] = shape_type_str(s.params);
    if (auto* p = std::get_if<raw_mono::LinearGradientParams>(&s.params)) {
        j["x0"]      = p->x0;
        j["y0"]      = p->y0;
        j["x1"]      = p->x1;
        j["y1"]      = p->y1;
        j["feather"] = p->feather;
    } else if (auto* p = std::get_if<raw_mono::RadialGradientParams>(&s.params)) {
        j["cx"]      = p->cx;
        j["cy"]      = p->cy;
        j["radius"]  = p->radius;
        j["feather"] = p->feather;
    } else if (auto* p = std::get_if<raw_mono::LuminanceSelectionParams>(&s.params)) {
        j["sample_x"]   = p->sample_x;
        j["sample_y"]   = p->sample_y;
        j["target"]     = p->target;
        j["range_ev"]   = p->range_ev;
        j["feather_ev"] = p->feather_ev;
    } else if (auto* p = std::get_if<raw_mono::PathParams>(&s.params)) {
        // Skip incomplete paths (transient UI state)
        if (p->closed) {
            json verts = json::array();
            for (auto& v : p->vertices)
                verts.push_back({{"x", v.x}, {"y", v.y}, {"sharp", v.sharp}});
            j["vertices"] = verts;
            j["closed"] = p->closed;
        }
    } else if (auto* p = std::get_if<raw_mono::BrushParams>(&s.params)) {
        json ids = json::array();
        for (auto& stroke : p->strokes)
            ids.push_back(sw.add(stroke));
        j["strokes"] = ids;
    }
    j["combine"]  = combine_mode_str(s.combine);
    j["inverted"] = s.inverted;
    return j;
}

static raw_mono::Shape shape_from_json(const json& j, const StrokeTable& table) {
    raw_mono::Shape s;
    std::string type_str = "linear";
    if (j.contains("type"))
        type_str = j["type"].get<std::string>();

    if (type_str == "radial") {
        raw_mono::RadialGradientParams p;
        if (j.contains("cx"))      p.cx      = j["cx"].get<float>();
        if (j.contains("cy"))      p.cy      = j["cy"].get<float>();
        if (j.contains("radius"))  p.radius  = j["radius"].get<float>();
        if (j.contains("feather")) p.feather = j["feather"].get<float>();
        s.params = p;
    } else if (type_str == "luminance_selection") {
        raw_mono::LuminanceSelectionParams p;
        if (j.contains("sample_x"))   p.sample_x   = j["sample_x"].get<float>();
        if (j.contains("sample_y"))   p.sample_y   = j["sample_y"].get<float>();
        if (j.contains("target"))     p.target     = j["target"].get<float>();
        if (j.contains("range_ev"))   p.range_ev   = j["range_ev"].get<float>();
        if (j.contains("feather_ev")) p.feather_ev = j["feather_ev"].get<float>();
        s.params = p;
    } else if (type_str == "path") {
        raw_mono::PathParams p;
        p.closed = true;  // only closed paths are serialized
        if (j.contains("closed")) p.closed = j["closed"].get<bool>();
        if (j.contains("vertices") && j["vertices"].is_array()) {
            for (auto& vj : j["vertices"]) {
                raw_mono::PathVertex v;
                if (vj.contains("x"))     v.x     = vj["x"].get<float>();
                if (vj.contains("y"))     v.y     = vj["y"].get<float>();
                if (vj.contains("sharp")) v.sharp = vj["sharp"].get<bool>();
                p.vertices.push_back(v);
            }
        }
        s.params = p;
    } else if (type_str == "brush") {
        raw_mono::BrushParams p;
        if (j.contains("strokes") && j["strokes"].is_array()) {
            for (auto& id : j["strokes"]) {
                const size_t i = id.get<size_t>();
                if (i < table.size()) p.strokes.push_back(table[i]);
            }
        }
        s.params = p;
    } else {
        raw_mono::LinearGradientParams p;
        if (j.contains("x0"))      p.x0      = j["x0"].get<float>();
        if (j.contains("y0"))      p.y0      = j["y0"].get<float>();
        if (j.contains("x1"))      p.x1      = j["x1"].get<float>();
        if (j.contains("y1"))      p.y1      = j["y1"].get<float>();
        if (j.contains("feather")) p.feather = j["feather"].get<float>();
        s.params = p;
    }
    if (j.contains("combine"))
        s.combine = parse_combine_mode(j["combine"].get<std::string>());
    if (j.contains("inverted")) s.inverted = j["inverted"].get<bool>();
    return s;
}

static json mask_adjustments_to_json(const raw_mono::MaskAdjustments& ma) {
    json j = {
        {"ev_offset",      ma.ev_offset},
        {"parametric",     parametric_to_json(ma.parametric)},
        {"contrast",       ma.contrast},
        {"soft_contrast",  ma.soft_contrast},
        {"tonal_shift", ma.tonal_shift},
        {"lift_whites",    ma.lift_whites},
        {"deepen_blacks",  ma.deepen_blacks},
        {"zones",          zones_to_json(ma.zones)},
        {"clarity",        ma.clarity},
        {"clarity_radius", ma.clarity_radius},
        {"structure",      structure_to_json(ma.structure)},
        {"fine_details",   fine_details_to_json(ma.fine_details)},
        {"local_contrast", local_contrast_to_json(ma.local_contrast)}
    };
    if (ma.split_tone.is_active())
        j["split_tone"] = split_tone_to_json(ma.split_tone);
    return j;
}

static raw_mono::MaskAdjustments mask_adjustments_from_json(const json& j) {
    raw_mono::MaskAdjustments ma;
    if (j.contains("ev_offset"))      ma.ev_offset      = j["ev_offset"].get<float>();
    if (j.contains("parametric"))     ma.parametric      = parametric_from_json(j["parametric"]);
    if (j.contains("contrast"))       ma.contrast        = j["contrast"].get<float>();
    if (j.contains("soft_contrast"))  ma.soft_contrast   = j["soft_contrast"].get<float>();
    if (j.contains("tonal_shift")) ma.tonal_shift = j["tonal_shift"].get<float>();
    if (j.contains("lift_whites"))    ma.lift_whites     = j["lift_whites"].get<float>();
    if (j.contains("deepen_blacks"))  ma.deepen_blacks   = j["deepen_blacks"].get<float>();
    if (j.contains("zones"))          ma.zones           = zones_from_json(j["zones"]);
    if (j.contains("clarity"))        ma.clarity         = j["clarity"].get<float>();
    if (j.contains("clarity_radius")) ma.clarity_radius  = j["clarity_radius"].get<float>();
    if (j.contains("structure"))       ma.structure       = structure_from_json(j["structure"]);
    if (j.contains("fine_details"))    ma.fine_details    = fine_details_from_json(j["fine_details"]);
    if (j.contains("local_contrast")) ma.local_contrast  = local_contrast_from_json(j["local_contrast"]);
    if (j.contains("split_tone"))     ma.split_tone      = split_tone_from_json(j["split_tone"]);
    return ma;
}

static json mask_snapshot_to_json(const raw_mono::MaskSnapshot& ms, StrokeWriter& sw) {
    json shapes = json::array();
    for (auto& s : ms.shapes)
        shapes.push_back(shape_to_json(s, sw));

    return {
        {"name",        ms.name},
        {"enabled",     ms.enabled},
        {"inverted",    ms.inverted},
        {"shapes",      shapes},
        {"adjustments", mask_adjustments_to_json(ms.adjustments)},
        {"blur",        ms.blur},
        {"feathering",  ms.feathering}
    };
}

static raw_mono::MaskSnapshot mask_snapshot_from_json(const json& j,
                                                      const StrokeTable& table) {
    raw_mono::MaskSnapshot ms;
    if (j.contains("name"))     ms.name     = j["name"].get<std::string>();
    if (j.contains("enabled"))  ms.enabled  = j["enabled"].get<bool>();
    if (j.contains("inverted")) ms.inverted = j["inverted"].get<bool>();
    if (j.contains("shapes") && j["shapes"].is_array()) {
        for (auto& sj : j["shapes"])
            ms.shapes.push_back(shape_from_json(sj, table));
    }
    // Before 2026-12-25 a mask had one mode for all shapes, and Invert flipped
    // each shape before combining, not the result.
    if (j.contains("combine")) {
        const auto mode = parse_combine_mode(j["combine"].get<std::string>());
        for (size_t i = 1; i < ms.shapes.size(); ++i)
            ms.shapes[i].combine = mode;
        if (ms.inverted && ms.shapes.size() > 1) {
            for (auto& s : ms.shapes) s.inverted = true;
            ms.inverted = false;
        }
    }
    if (j.contains("adjustments"))
        ms.adjustments = mask_adjustments_from_json(j["adjustments"]);
    if (j.contains("blur"))
        ms.blur = j["blur"].get<float>();
    if (j.contains("feathering"))
        ms.feathering = j["feathering"].get<float>();
    return ms;
}

static json history_entry_to_json(const raw_mono::HistoryEntry& he, StrokeWriter& sw) {
    json masks = json::array();
    for (auto& m : he.snapshot.masks)
        masks.push_back(mask_snapshot_to_json(m, sw));

    json j = {
        {"control", he.control_name},
        {"params",  user_params_to_json(he.snapshot.params)},
        {"masks",   masks}
    };
    if (!he.snapshot.preset_name.empty())
        j["preset"] = he.snapshot.preset_name;
    return j;
}

static raw_mono::HistoryEntry history_entry_from_json(const json& j,
                                                      const StrokeTable& table) {
    raw_mono::HistoryEntry he;
    if (j.contains("control"))
        he.control_name = j["control"].get<std::string>();
    if (j.contains("params"))
        he.snapshot.params = user_params_from_json(j["params"]);
    if (j.contains("masks") && j["masks"].is_array()) {
        for (auto& mj : j["masks"])
            he.snapshot.masks.push_back(mask_snapshot_from_json(mj, table));
    }
    if (j.contains("preset"))
        he.snapshot.preset_name = j["preset"].get<std::string>();
    return he;
}

// ── Public API ──────────────────────────────────────────────────────────

std::string sidecar_path(const char* input_path) {
    return std::string(input_path) + ".json";
}

SidecarData load_sidecar(const char* input_path, Options& opts) {
    SidecarData sd;
    std::string path = sidecar_path(input_path);

    std::ifstream f(path);
    if (!f.is_open())
        return sd;

    json root;
    try {
        root = json::parse(f);
    } catch (const json::parse_error& e) {
        std::fprintf(stderr, "Warning: sidecar '%s' parse error: %s\n",
                     path.c_str(), e.what());
        return sd;
    }

    if (!root.is_object()) {
        std::fprintf(stderr, "Warning: sidecar '%s' is not a JSON object.\n",
                     path.c_str());
        return sd;
    }

    // ── Pipeline section: load-time and output settings ──
    if (root.contains("pipeline") && root["pipeline"].is_object()) {
        auto& p = root["pipeline"];

        auto apply = [&](const char* key, auto setter) {
            if (p.contains(key) && opts.cli_set.find(key) == opts.cli_set.end())
                setter(p[key]);
        };

        apply("wb_mode", [&](const json& v) {
            opts.wb_mode = parse_wb_mode(v.get<std::string>());
        });
        apply("norm_method", [&](const json& v) {
            opts.norm_method = parse_norm_method(v.get<std::string>());
        });
        apply("fusion", [&](const json& v) {
            opts.fusion = parse_fusion_mode(v.get<std::string>());
        });
        apply("noise_profile", [&](const json& v) {
            opts.noise_profile = v.get<bool>();
        });
        apply("noise_eq", [&](const json& v) {
            opts.noise_eq = v.get<float>();
        });
        apply("lens_correction", [&](const json& v) {
            opts.lens_correction = v.get<bool>();
        });
        apply("ca_correction", [&](const json& v) {
            opts.ca_correction = v.get<bool>();
        });
        apply("clip", [&](const json& v) {
            opts.clip = parse_clip_mode(v.get<std::string>());
        });
        apply("output_bits", [&](const json& v) {
            opts.output_bits = v.get<int>();
        });
        apply("baseline_exposure", [&](const json& v) {
            opts.baseline_exposure = v.get<float>();
        });
        apply("output_jpeg", [&](const json& v) {
            opts.output_jpeg = v.get<bool>();
        });
        apply("jpeg_quality", [&](const json& v) {
            opts.jpeg_quality = v.get<int>();
        });
        apply("preset", [&](const json& v) {
            std::string name = v.get<std::string>();
            if (raw_mono::find_preset(name))
                sd.preset_name_storage = std::move(name);
            // Don't set opts.preset_name here — sd is local and the
            // pointer would dangle after return-by-value.  The caller
            // re-points opts.preset_name to sidecar.preset_name_storage.
        });
    }

    const StrokeTable strokes = strokes_from_json(root);

    // ── History section ──
    if (root.contains("history") && root["history"].is_object()) {
        auto& h = root["history"];
        if (h.contains("entries") && h["entries"].is_array()) {
            for (auto& ej : h["entries"])
                sd.history.entries.push_back(history_entry_from_json(ej, strokes));
        }
        if (h.contains("current"))
            sd.history.current = h["current"].get<int>();

        // Clamp current to valid range
        if (!sd.history.entries.empty()) {
            if (sd.history.current < 0)
                sd.history.current = 0;
            if (sd.history.current >= static_cast<int>(sd.history.entries.size()))
                sd.history.current = static_cast<int>(sd.history.entries.size()) - 1;
        } else {
            sd.history.current = -1;
        }
    }

    // ── Snapshots section ──
    if (root.contains("snapshots") && root["snapshots"].is_array()) {
        for (auto& sj : root["snapshots"]) {
            raw_mono::NamedSnapshot ns;
            if (sj.contains("name"))
                ns.name = sj["name"].get<std::string>();
            if (sj.contains("current"))
                ns.history_current = sj["current"].get<int>();
            if (sj.contains("entries") && sj["entries"].is_array()) {
                for (auto& ej : sj["entries"])
                    ns.history_entries.push_back(history_entry_from_json(ej, strokes));
            }
            // Clamp
            if (!ns.history_entries.empty()) {
                if (ns.history_current < 0)
                    ns.history_current = 0;
                if (ns.history_current >= static_cast<int>(ns.history_entries.size()))
                    ns.history_current = static_cast<int>(ns.history_entries.size()) - 1;
            } else {
                ns.history_current = -1;
            }
            sd.history.snapshots.push_back(std::move(ns));
        }
    }

    sd.loaded = !sd.history.entries.empty();
    return sd;
}

void save_sidecar(const char* input_path,
                  const Options& opts,
                  const raw_mono::EditHistory& history,
                  const char* preset_override) {
    std::string path = sidecar_path(input_path);
    std::string tmp_path = path + ".tmp";

    json root;
    root["version"] = 1;

    // ── Pipeline ──
    {
        json p;
        p["wb_mode"]             = wb_mode_str(opts.wb_mode);
        p["norm_method"]         = norm_method_str(opts.norm_method);
        p["fusion"]              = fusion_mode_str(opts.fusion);
        p["noise_profile"]       = opts.noise_profile;
        p["noise_eq"]            = opts.noise_eq;
        p["lens_correction"]     = opts.lens_correction;
        p["ca_correction"]       = opts.ca_correction;
        p["clip"]                = clip_mode_str(opts.clip);
        p["output_bits"]         = opts.output_bits;
        p["baseline_exposure"]   = opts.baseline_exposure;
        p["output_jpeg"]         = opts.output_jpeg;
        p["jpeg_quality"]        = opts.jpeg_quality;
        if (preset_override)
            p["preset"] = preset_override;
        else if (opts.preset_name)
            p["preset"] = opts.preset_name;
        else
            p["preset"] = "standard";
        root["pipeline"] = p;
    }

    StrokeWriter strokes;

    // ── History ──
    {
        json h;
        h["current"] = history.current;
        json entries = json::array();
        for (auto& e : history.entries)
            entries.push_back(history_entry_to_json(e, strokes));
        h["entries"] = entries;
        root["history"] = h;
    }

    // ── Snapshots ──
    {
        json snaps = json::array();
        for (auto& ns : history.snapshots) {
            json sj;
            sj["name"]    = ns.name;
            sj["current"] = ns.history_current;
            json entries = json::array();
            for (auto& e : ns.history_entries)
                entries.push_back(history_entry_to_json(e, strokes));
            sj["entries"] = entries;
            snaps.push_back(sj);
        }
        root["snapshots"] = snaps;
    }
    if (!strokes.strokes.empty())
        root["strokes"] = strokes.strokes;

    // Atomic write: tmp + rename
    {
        std::ofstream out(tmp_path);
        if (!out.is_open()) {
            std::fprintf(stderr, "Warning: cannot write sidecar '%s'\n",
                         tmp_path.c_str());
            return;
        }
        out << root.dump(2) << '\n';
        out.close();
        if (out.fail()) {
            std::fprintf(stderr, "Warning: failed writing sidecar '%s'\n",
                         tmp_path.c_str());
            return;
        }
    }

    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::fprintf(stderr, "Warning: cannot rename sidecar '%s' -> '%s'\n",
                     tmp_path.c_str(), path.c_str());
    }
}
