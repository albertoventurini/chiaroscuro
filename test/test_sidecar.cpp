// Sidecar round-trip tests.
//
// Every serialised field is set to a non-default value, saved, loaded and
// saved again; the two files must be identical. A field the loader forgets
// comes back as its default and shows up as a difference. A second check
// fails when the saver writes a field this test leaves at its default, so a
// newly added field cannot slip past the round trip unnoticed.

#include "cli_options.h"
#include "display_processing.h"
#include "edit_history.h"
#include "sidecar.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

using nlohmann::json;
using namespace raw_mono;

static std::string tmp_base() {
    static int n = 0;
    return "/tmp/test_sidecar_" + std::to_string(getpid()) + "_" +
           std::to_string(n++) + ".ORF";
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static UserParams all_non_default_params() {
    UserParams up;
    up.ev = 0.7f;
    up.base_curve.num_points = 3;
    up.base_curve.points[0] = {0.0f, 0.05f};
    up.base_curve.points[1] = {0.5f, 0.55f};
    up.base_curve.points[2] = {1.0f, 0.95f};
    up.parametric[0] = 0.1f;  up.parametric[1] = -0.2f;
    up.parametric[2] = 0.3f;  up.parametric[3] = -0.4f;
    up.contrast = 0.25f;
    up.soft_contrast = 0.15f;
    up.tonal_shift = -0.2f;
    up.lift_whites = 0.4f;
    up.deepen_blacks = 0.6f;
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g) up.zones.groups[g] = 0.2f * g - 0.3f;
    for (int n = 0; n < NUM_ZONES; ++n) up.zones.fine[n] = 0.07f * n - 0.4f;
    up.clarity = 0.35f;
    up.clarity_enabled = true;
    up.clarity_radius = 33.0f;
    up.structure = {0.2f, 0.1f, -0.1f, 0.05f, -0.05f, 7.0f};
    up.fine_details = {0.3f, 0.1f, 0.2f, -0.1f, 0.15f};
    up.local_contrast = {0.4f, -0.1f, 0.1f, 0.2f, -0.2f};
    for (int i = 0; i < 5; ++i) up.wavelet_cbdl[i] = 0.1f * (i + 1);
    up.split_tone.global = {200.0f, 0.2f};
    up.split_tone.shadows = {30.0f, 0.1f};
    up.split_tone.darks = {60.0f, 0.15f};
    up.split_tone.lights = {90.0f, 0.05f};
    up.split_tone.highlights = {120.0f, 0.25f};
    up.filter_name = "red";
    up.filter_strength = 1.7f;
    up.filter_weights[0] = 2.0f; up.filter_weights[1] = 0.7f;
    up.filter_weights[2] = 0.25f;
    up.channel_brightness[0] = 0.3f; up.channel_brightness[1] = -0.1f;
    up.channel_brightness[2] = 0.2f;
    up.gain_ceiling = 1.8f;
    for (int b = 0; b < raw_mono::kHueBands; ++b)
        up.hue_mix.ev[b] = 0.25f * b - 1.0f;
    up.denoise_enabled = true;
    up.denoise_strength = 1.4f;
    up.denoise_mode = DenoiseMode::nlm;
    up.denoise_edge_aware = false;
    up.denoise_sigma = 0.03f;
    up.nlm_patch = 5;
    up.nlm_search = 14;
    up.sharpen_enabled = true;
    up.sharpen_sigma = 1.3f;
    up.sharpen_iterations = 9;
    up.sharpen_auto = false;
    up.sharpen_damping = 0.15f;
    up.sharpen_range_sigma = 0.07f;
    up.pixel_sharpen_enabled = false;
    up.pixel_sharpen_amount = 0.12f;
    up.chroma_denoise = 1.1f;
    up.shake_enabled = true;
    up.shake_strength = 0.65f;
    up.shake_grain = 0.35f;
    up.dehaze_enabled = true;
    up.dehaze_strength = 0.45f;
    up.dehaze_distance = 0.6f;
    up.lens_correction = true;
    up.geometry = {3.5f, 12.0f, -8.0f};
    up.adaptive_denoise.enabled = true;
    up.adaptive_denoise.smooth_denoise = 0.6f;
    up.adaptive_denoise.shadow_denoise = 0.5f;
    up.adaptive_denoise.shadow_threshold = 0.3f;
    up.adaptive_denoise.detail_protect = 0.7f;
    up.adaptive_denoise.structure_radius = 4.0f;
    up.adaptive_denoise.detail_threshold = 2.0f;
    up.grain = {};
    up.grain.enabled = true;
    up.grain.amount = 0.5f;
    up.grain.size = 0.001f;
    up.grain.clumpiness = 0.4f;
    up.grain.tonal_bias = -0.3f;
    up.grain.seed = 99;
    up.coating.enabled = true;
    up.coating.amount = 0.3f;
    up.coating.scale = 150.0f;
    up.coating.seed = 5;
    up.crop = {0.1f, 0.15f, 0.85f, 0.9f};
    up.crop_aspect = 3;
    return up;
}

static std::vector<MaskSnapshot> all_shape_masks() {
    MaskSnapshot m;
    m.name = "all shapes";
    m.enabled = true;
    m.inverted = true;
    m.blur = 2.5f;
    m.feathering = 0.3f;
    m.shapes.push_back({LinearGradientParams{0.1f, 0.2f, 0.8f, 0.9f, 0.4f}});
    m.shapes.push_back({RadialGradientParams{0.4f, 0.6f, 0.3f, 0.7f}});
    m.shapes.push_back({LuminanceSelectionParams{0.2f, 0.3f, 0.18f, 1.5f, 0.8f}});
    PathParams path;
    path.closed = true;
    path.vertices = {{0.1f, 0.1f, true}, {0.9f, 0.2f, false},
                     {0.5f, 0.8f, false}};
    m.shapes.push_back({path});
    BrushParams brush;
    BrushStroke stroke;
    stroke.points = {{0.1f, 0.2f}, {1.0f / 3.0f, 0.7f}, {-0.05f, 1.02f}};
    stroke.size = 0.08f;
    stroke.softness = 0.3f;
    stroke.strength = 0.6f;
    brush.strokes.push_back(std::make_shared<BrushStroke>(stroke));
    stroke.points = {{0.123456789f, 1e-7f}};
    stroke.erase = true;
    brush.strokes.push_back(std::make_shared<BrushStroke>(stroke));
    m.shapes.push_back({brush, CombineMode::Intersect, true});
    m.shapes[1].combine = CombineMode::Subtract;
    m.shapes[2].inverted = true;
    MaskAdjustments& a = m.adjustments;
    a.ev_offset = -0.6f;
    a.parametric[0] = 0.1f; a.parametric[3] = -0.1f;
    a.contrast = 0.2f;
    a.soft_contrast = 0.1f;
    a.tonal_shift = 0.05f;
    a.lift_whites = 0.3f;
    a.deepen_blacks = 0.4f;
    a.zones.groups[2] = -0.7f;
    a.zones.fine[10] = -0.25f;
    a.clarity = 0.25f;
    a.clarity_radius = 45.0f;
    a.structure = {0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 12.0f};
    a.fine_details = {0.2f, 0.0f, 0.0f, 0.0f, 0.0f};
    a.local_contrast = {0.15f, 0.0f, 0.0f, 0.0f, 0.0f};
    a.split_tone.global = {40.0f, 0.3f};

    MaskSnapshot other;
    other.name = "second";
    other.enabled = false;
    other.inverted = false;
    other.shapes.push_back({RadialGradientParams{}});
    return {m, other};
}

static EditHistory history_with(const UserParams& up,
                                const std::vector<MaskSnapshot>& masks) {
    EditHistory h;
    HistoryEntry e;
    e.control_name = "first";
    e.snapshot.params = UserParams{};
    h.entries.push_back(e);
    e.control_name = "second";
    e.snapshot.params = up;
    e.snapshot.masks = masks;
    e.snapshot.preset_name = "tri-x";
    h.entries.push_back(e);
    h.current = 1;
    NamedSnapshot ns;
    ns.name = "saved";
    ns.history_entries = h.entries;
    ns.history_current = 0;
    h.snapshots.push_back(ns);
    return h;
}

// save → load → save must give the same file.
static void test_round_trip_is_lossless() {
    std::string a = tmp_base(), b = tmp_base();
    Options opts;
    save_sidecar(a.c_str(), opts, history_with(all_non_default_params(),
                                               all_shape_masks()));

    Options loaded_opts;
    SidecarData sd = load_sidecar(a.c_str(), loaded_opts);
    assert(sd.loaded);
    if (!sd.preset_name_storage.empty())
        loaded_opts.preset_name = sd.preset_name_storage.c_str();
    save_sidecar(b.c_str(), loaded_opts, sd.history);

    // The files being equal does not show that the loader read the shapes
    assert(sd.history.entries[1].snapshot.masks[0].shapes
           == all_shape_masks()[0].shapes);

    std::string ta = read_file(sidecar_path(a.c_str()));
    std::string tb = read_file(sidecar_path(b.c_str()));
    if (ta != tb) {
        std::printf("\n    sidecar changed across save/load/save:\n"
                    "    %s\n    %s\n",
                    sidecar_path(a.c_str()).c_str(),
                    sidecar_path(b.c_str()).c_str());
        assert(false);
    }
    std::remove(sidecar_path(a.c_str()).c_str());
    std::remove(sidecar_path(b.c_str()).c_str());
}

// Every params key the saver writes for default UserParams must differ in
// the non-default set above; otherwise the round trip cannot tell whether
// that key survives. Fails when a field is added to the sidecar but not to
// all_non_default_params().
static void test_every_saved_field_is_exercised() {
    std::string a = tmp_base(), d = tmp_base();
    Options opts;
    save_sidecar(a.c_str(), opts, history_with(all_non_default_params(), {}));
    save_sidecar(d.c_str(), opts, history_with(UserParams{}, {}));

    json ja = json::parse(read_file(sidecar_path(a.c_str())));
    json jd = json::parse(read_file(sidecar_path(d.c_str())));
    const json& pa = ja["history"]["entries"][1]["params"];
    const json& pd = jd["history"]["entries"][1]["params"];

    bool ok = true;
    for (auto it = pd.begin(); it != pd.end(); ++it) {
        if (!pa.contains(it.key()) || pa[it.key()] == it.value()) {
            std::printf("\n    params key '%s' is at its default; set it in "
                        "all_non_default_params()", it.key().c_str());
            ok = false;
        }
    }
    // Keys written only when active must be present too.
    for (const char* k : {"split_tone", "crop", "crop_aspect", "geometry"}) {
        if (!pa.contains(k)) {
            std::printf("\n    optional params key '%s' missing", k);
            ok = false;
        }
    }
    assert(ok);
    std::remove(sidecar_path(a.c_str()).c_str());
    std::remove(sidecar_path(d.c_str()).c_str());
}

// A tool that is switched off keeps its settings, also in the file.
static void test_switched_off_tools_keep_settings() {
    UserParams up = all_non_default_params();
    up.dehaze_enabled = false;
    up.adaptive_denoise.enabled = false;
    up.grain.enabled = false;
    up.coating.enabled = false;
    std::string a = tmp_base();
    Options opts;
    save_sidecar(a.c_str(), opts, history_with(up, {}));
    const UserParams got =
        load_sidecar(a.c_str(), opts).history.entries[1].snapshot.params;
    assert(!got.dehaze_enabled && got.dehaze_strength == up.dehaze_strength);
    assert(!got.adaptive_denoise.enabled
           && got.adaptive_denoise.smooth_denoise == up.adaptive_denoise.smooth_denoise);
    assert(!got.grain.enabled && got.grain.amount == up.grain.amount);
    assert(!got.coating.enabled && got.coating.amount == up.coating.amount);
    std::remove(sidecar_path(a.c_str()).c_str());
}

// Edits from before dehaze had a switch: on if its amount is above 0.
static void test_old_dehaze_loads_as_on() {
    for (float strength : {0.0f, 0.4f}) {
        UserParams up;
        up.dehaze_strength = strength;
        std::string a = tmp_base();
        Options opts;
        save_sidecar(a.c_str(), opts, history_with(up, {}));
        const std::string file = sidecar_path(a.c_str());
        json j = json::parse(read_file(file));
        j["history"]["entries"][1]["params"].erase("dehaze_enabled");
        std::ofstream(file) << j.dump();
        const UserParams got =
            load_sidecar(a.c_str(), opts).history.entries[1].snapshot.params;
        assert(got.dehaze_enabled == (strength > 0.0f));
        assert(got.dehaze_strength == strength);
        std::remove(file.c_str());
    }
}

// Changing any one saved setting must count as an edit.  Otherwise the history
// drops it as "nothing changed", and undo and the sidecar lose it.
static void test_every_saved_field_makes_history() {
    std::string a = tmp_base(), d = tmp_base();
    Options opts;
    save_sidecar(a.c_str(), opts, history_with(all_non_default_params(), {}));
    save_sidecar(d.c_str(), opts, history_with(UserParams{}, {}));
    const std::string file = sidecar_path(a.c_str());
    const json full = json::parse(read_file(file));
    const json defaults = json::parse(read_file(sidecar_path(d.c_str())));
    const json& pd = defaults["history"]["entries"][1]["params"];
    const EditSnapshot before =
        load_sidecar(a.c_str(), opts).history.entries[1].snapshot;

    bool ok = true;
    for (const auto& item : full["history"]["entries"][1]["params"].items()) {
        json j = full;
        json& params = j["history"]["entries"][1]["params"];
        if (pd.contains(item.key())) params[item.key()] = pd[item.key()];
        else params.erase(item.key());
        std::ofstream(file) << j.dump();
        EditHistory h;
        h.push(before, "one");
        h.push(load_sidecar(a.c_str(), opts).history.entries[1].snapshot, "two");
        if (h.entries.size() != 2) {
            std::printf("\n    a change of '%s' alone is lost; compare it in "
                        "edit_history.cpp", item.key().c_str());
            ok = false;
        }
    }
    assert(ok);
    std::remove(file.c_str());
    std::remove(sidecar_path(d.c_str()).c_str());
}

// The pipeline section holds the load-time Options; it must round-trip too.
static void test_pipeline_section_round_trip() {
    std::string a = tmp_base(), b = tmp_base();
    Options opts;
    opts.wb_mode = Options::WbMode::daylight;
    opts.norm_method = NormMethod::green;
    opts.fusion = Options::FusionMode::amaze_native;
    opts.noise_profile = true;
    opts.noise_eq = 0.8f;
    opts.lens_correction = true;
    opts.ca_correction = false;   // non-default, so the round trip shows
    opts.clip = ClipMode::scale;
    opts.output_bits = 8;
    opts.baseline_exposure = 0.5f;
    opts.output_jpeg = true;
    opts.jpeg_quality = 77;
    opts.preset_name = "hp5";
    save_sidecar(a.c_str(), opts, history_with(UserParams{}, {}), nullptr);

    Options loaded;
    SidecarData sd = load_sidecar(a.c_str(), loaded);
    if (!sd.preset_name_storage.empty())
        loaded.preset_name = sd.preset_name_storage.c_str();
    save_sidecar(b.c_str(), loaded, sd.history);

    json ja = json::parse(read_file(sidecar_path(a.c_str())));
    json jb = json::parse(read_file(sidecar_path(b.c_str())));
    bool ok = true;
    for (auto it = ja["pipeline"].begin(); it != ja["pipeline"].end(); ++it) {
        if (jb["pipeline"][it.key()] != it.value()) {
            std::printf("\n    pipeline key '%s' lost: %s -> %s",
                        it.key().c_str(), it.value().dump().c_str(),
                        jb["pipeline"][it.key()].dump().c_str());
            ok = false;
        }
    }
    assert(ok);
    std::remove(sidecar_path(a.c_str()).c_str());
    std::remove(sidecar_path(b.c_str()).c_str());
}

// Every history entry holds all strokes so far; the file must hold each once.
static void test_strokes_are_written_once() {
    std::string a = tmp_base();
    EditHistory h;
    MaskSnapshot m;
    m.name = "brush";
    m.enabled = true;
    m.inverted = false;
    m.shapes.push_back({BrushParams{}});
    EditSnapshot snap;
    snap.masks.push_back(m);
    const int N = 30;
    for (int i = 0; i < N; ++i) {
        auto s = std::make_shared<BrushStroke>();
        s->points = {{0.01f * i, 0.5f}, {0.6f, 0.02f * i}};
        std::get<BrushParams>(snap.masks[0].shapes[0].params).strokes.push_back(s);
        h.push_step(snap, "stroke");  // same name: still one step each
    }
    assert(h.entries.size() == static_cast<size_t>(N));
    h.save_snapshot("saved");
    Options opts;
    save_sidecar(a.c_str(), opts, h);

    const std::string file = sidecar_path(a.c_str());
    assert(json::parse(read_file(file))["strokes"].size() == static_cast<size_t>(N));

    const EditHistory back = load_sidecar(a.c_str(), opts).history;
    for (int i = 0; i < N; ++i) {
        assert(back.entries[i].snapshot == h.entries[i].snapshot);
        assert(back.snapshots[0].history_entries[i].snapshot == h.entries[i].snapshot);
    }
    std::remove(file.c_str());
}

// Before modes were per shape, a mask had one for all shapes, and its Invert
// flipped each shape before combining.
static void test_old_mask_mode_is_converted() {
    std::string a = tmp_base();
    Options opts;
    MaskSnapshot m;
    m.name = "old";
    m.enabled = true;
    m.inverted = true;
    for (int i = 0; i < 3; ++i) m.shapes.push_back({RadialGradientParams{}});
    MaskSnapshot one = m;
    one.shapes.resize(1);
    save_sidecar(a.c_str(), opts, history_with(UserParams{}, {m, one}));

    const std::string file = sidecar_path(a.c_str());
    json j = json::parse(read_file(file));
    for (json& mask : j["history"]["entries"][1]["masks"]) {
        mask["combine"] = "subtract";
        for (json& s : mask["shapes"]) { s.erase("combine"); s.erase("inverted"); }
    }
    std::ofstream(file) << j.dump();

    const auto masks = load_sidecar(a.c_str(), opts).history.entries[1].snapshot.masks;
    assert(!masks[0].inverted);
    for (const Shape& s : masks[0].shapes) assert(s.inverted);
    assert(masks[0].shapes[1].combine == CombineMode::Subtract);
    assert(masks[0].shapes[2].combine == CombineMode::Subtract);
    assert(masks[1].inverted && !masks[1].shapes[0].inverted);
    std::remove(file.c_str());
}

// Manual 1.0 px was the default capture sharpen radius; now it is auto. Files
// that never used capture sharpen get the new default, the others keep theirs.
static void test_old_sharpen_default_becomes_auto() {
    std::string a = tmp_base();
    const std::string file = sidecar_path(a.c_str());
    Options opts;
    auto loaded = [&](bool enabled, float sigma, bool has_auto_key) {
        UserParams up;
        up.sharpen_enabled = enabled;
        up.sharpen_auto = false;
        up.sharpen_sigma = sigma;
        save_sidecar(a.c_str(), opts, history_with(up, {}));
        if (!has_auto_key) {
            json j = json::parse(read_file(file));
            j["history"]["entries"][1]["params"].erase("sharpen_auto");
            std::ofstream(file) << j.dump();
        }
        return load_sidecar(a.c_str(), opts).history.entries[1].snapshot.params;
    };
    assert(UserParams{}.sharpen_auto);
    assert(loaded(false, 1.0f, true).sharpen_auto);
    assert(!loaded(true, 1.0f, true).sharpen_auto);
    assert(!loaded(false, 0.8f, true).sharpen_auto);
    const UserParams old = loaded(true, 1.2f, false);
    assert(!old.sharpen_auto && old.sharpen_sigma == 1.2f);
    std::remove(file.c_str());
}

int main() {
    std::printf("test_sidecar\n");
    RUN_TEST(test_round_trip_is_lossless);
    RUN_TEST(test_every_saved_field_is_exercised);
    RUN_TEST(test_switched_off_tools_keep_settings);
    RUN_TEST(test_old_dehaze_loads_as_on);
    RUN_TEST(test_every_saved_field_makes_history);
    RUN_TEST(test_pipeline_section_round_trip);
    RUN_TEST(test_strokes_are_written_once);
    RUN_TEST(test_old_mask_mode_is_converted);
    RUN_TEST(test_old_sharpen_default_becomes_auto);
    std::printf("All sidecar tests passed.\n");
    return 0;
}
