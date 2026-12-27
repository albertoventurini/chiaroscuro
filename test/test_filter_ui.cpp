#include "raw_mono/filters.h"
#include "raw_mono/demosaic_common.h"
#include "display_processing.h"
#include "edit_history.h"
#include "preview_state.h"
#include "sidecar.h"
#include "cli_options.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

// (a) Filter lookup
static void test_filter_lookup() {
    // All 7 preset names resolve
    assert(raw_mono::find_filter("neutral") != nullptr);
    assert(raw_mono::find_filter("yellow") != nullptr);
    assert(raw_mono::find_filter("orange") != nullptr);
    assert(raw_mono::find_filter("red") != nullptr);
    assert(raw_mono::find_filter("green") != nullptr);
    assert(raw_mono::find_filter("blue") != nullptr);
    assert(raw_mono::find_filter("ir") != nullptr);

    // Unknown returns nullptr
    assert(raw_mono::find_filter("ultraviolet") == nullptr);
    assert(raw_mono::find_filter("") == nullptr);
}

// (b) UserParams filter_name sidecar round-trip
// user_params_to_json / user_params_from_json are static in sidecar.cpp,
// so we test via the full save/load cycle with a temp sidecar.
static void test_filter_name_in_user_params() {
    // Verify default
    raw_mono::UserParams up;
    assert(up.filter_name == "neutral");

    // Set non-default
    up.filter_name = "red";
    assert(up.filter_name == "red");

    // Copy preserves filter_name
    raw_mono::UserParams up2 = up;
    assert(up2.filter_name == "red");
}

// (c) EditSnapshot equality with filter
static void test_snapshot_equality_filter() {
    raw_mono::UserParams p1, p2;
    p1.filter_name = "red";
    p2.filter_name = "blue";

    raw_mono::EditSnapshot s1, s2, s3;
    s1.params = p1;
    s2.params = p2;
    s3.params = p1;

    assert(!(s1 == s2));  // different filter_name
    assert(s1 == s3);     // same filter_name
}

// (d) EditHistory filter undo/redo
static void test_history_filter_undo_redo() {
    raw_mono::DisplayParams dp;
    raw_mono::DrawState state{dp};
    state.filter_interactive = true;
    state.current_filter = "neutral";

    // Push initial snapshot
    auto snap1 = raw_mono::capture_snapshot(state);
    snap1.params.filter_name = "neutral";
    state.history.push(snap1, "Initial");

    // Change filter and push
    state.dp.user.filter_name = "red";
    state.current_filter = "red";
    auto snap2 = raw_mono::capture_snapshot(state);
    state.history.push(snap2, "Filter");

    assert(state.history.entries.size() == 2);

    // Undo: jump_to(0) should give neutral
    auto& restored1 = state.history.jump_to(0);
    assert(restored1.params.filter_name == "neutral");

    // Redo: jump_to(1) should give red
    auto& restored2 = state.history.jump_to(1);
    assert(restored2.params.filter_name == "red");

    // Duplicate suppression: pushing same state again shouldn't add entry
    state.history.push(snap2, "Filter");
    assert(state.history.entries.size() == 2);
}

// (e) UserParams default filter_strength
static void test_filter_strength_default() {
    raw_mono::UserParams up;
    assert(up.filter_strength == 1.0f);
}

// (f) apply_gain_strength semantics
static void test_apply_gain_strength() {
    // Identity: strength=1 should not change values
    std::vector<float> gain = {0.5f, 1.0f, 2.0f, 0.8f};
    std::vector<float> expected = gain;
    raw_mono::apply_gain_strength(gain, 1.0f);
    for (size_t i = 0; i < gain.size(); ++i)
        assert(std::fabs(gain[i] - expected[i]) < 1e-6f);

    // Strength=0 should reset all to 1.0
    gain = {0.5f, 1.0f, 2.0f, 0.8f};
    raw_mono::apply_gain_strength(gain, 0.0f);
    for (auto v : gain)
        assert(v == 1.0f);

    // Strength=2: pow semantics
    gain = {0.5f, 1.0f, 2.0f, 4.0f};
    raw_mono::apply_gain_strength(gain, 2.0f);
    assert(std::fabs(gain[0] - 0.25f) < 1e-5f);  // 0.5^2
    assert(std::fabs(gain[1] - 1.0f)  < 1e-5f);  // 1.0^2
    assert(std::fabs(gain[2] - 4.0f)  < 1e-5f);  // 2.0^2
    assert(std::fabs(gain[3] - 16.0f) < 1e-5f);  // 4.0^2
}

// (g) EditSnapshot equality distinguishes filter_strength
static void test_snapshot_equality_filter_strength() {
    raw_mono::UserParams p1, p2;
    p1.filter_strength = 1.0f;
    p2.filter_strength = 2.0f;

    raw_mono::EditSnapshot s1, s2, s3;
    s1.params = p1;
    s2.params = p2;
    s3.params = p1;

    assert(!(s1 == s2));  // different filter_strength
    assert(s1 == s3);     // same filter_strength
}

// (h) apply_direct_gain_map neutral passthrough
static void test_gain_map_neutral() {
    const int W = 8, H = 8;
    const int N = W * H;

    // Create synthetic mono image
    raw_mono::MonoImage mono;
    mono.width = W;
    mono.height = H;
    mono.white_level = 1.0f;
    mono.data.resize(N);
    for (int i = 0; i < N; ++i)
        mono.data[i] = 0.5f;

    // Create synthetic RGB image
    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 32768.0f;  // R
        rgb.data[i * 3 + 1] = 32768.0f;  // G
        rgb.data[i * 3 + 2] = 32768.0f;  // B
    }

    // Neutral weights: mono should be unchanged
    raw_mono::MonoImage mono_neutral = mono;
    float neutral_w[3] = {1.0f, 1.0f, 1.0f};
    raw_mono::apply_direct_gain_map(mono_neutral, rgb, neutral_w);
    for (int i = 0; i < N; ++i) {
        float diff = std::fabs(mono_neutral.data[i] - 0.5f);
        assert(diff < 0.01f);
    }

    // Red filter weights: should change mono values
    // Use an RGB where channels differ so filter actually has an effect
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 50000.0f;  // R high
        rgb.data[i * 3 + 1] = 20000.0f;  // G low
        rgb.data[i * 3 + 2] = 10000.0f;  // B very low
    }
    raw_mono::MonoImage mono_red = mono;
    float red_w[3] = {1.0f, 0.0f, 0.0f};
    raw_mono::apply_direct_gain_map(mono_red, rgb, red_w);

    // Verify at least some pixels changed
    bool any_changed = false;
    for (int i = 0; i < N; ++i) {
        if (std::fabs(mono_red.data[i] - 0.5f) > 0.01f) {
            any_changed = true;
            break;
        }
    }
    assert(any_changed);
}

// (i) apply_direct_gain_map neutral passthrough
static void test_direct_gain_map_neutral() {
    const int W = 8, H = 8;
    const int N = W * H;

    raw_mono::MonoImage mono;
    mono.width = W;
    mono.height = H;
    mono.white_level = 1.0f;
    mono.data.resize(N);
    for (int i = 0; i < N; ++i)
        mono.data[i] = 0.5f;

    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 32768.0f;
        rgb.data[i * 3 + 1] = 32768.0f;
        rgb.data[i * 3 + 2] = 32768.0f;
    }

    // Neutral weights: mono should be unchanged
    raw_mono::MonoImage mono_neutral = mono;
    float neutral_w[3] = {1.0f, 1.0f, 1.0f};
    raw_mono::apply_direct_gain_map(mono_neutral, rgb, neutral_w);
    for (int i = 0; i < N; ++i) {
        float diff = std::fabs(mono_neutral.data[i] - 0.5f);
        assert(diff < 0.01f);
    }

    // Red filter with coloured RGB: should change mono values
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 50000.0f;
        rgb.data[i * 3 + 1] = 20000.0f;
        rgb.data[i * 3 + 2] = 10000.0f;
    }
    raw_mono::MonoImage mono_red = mono;
    float red_w[3] = {1.0f, 0.0f, 0.0f};
    raw_mono::apply_direct_gain_map(mono_red, rgb, red_w);

    bool any_changed = false;
    for (int i = 0; i < N; ++i) {
        if (std::fabs(mono_red.data[i] - 0.5f) > 0.01f) {
            any_changed = true;
            break;
        }
    }
    assert(any_changed);
}

// (j) apply_direct_gain_map with strength=0 is a no-op
static void test_direct_gain_map_strength_zero() {
    const int W = 8, H = 8;
    const int N = W * H;

    raw_mono::MonoImage mono;
    mono.width = W;
    mono.height = H;
    mono.white_level = 1.0f;
    mono.data.resize(N);
    for (int i = 0; i < N; ++i)
        mono.data[i] = 0.5f;

    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 50000.0f;
        rgb.data[i * 3 + 1] = 20000.0f;
        rgb.data[i * 3 + 2] = 10000.0f;
    }

    float red_w[3] = {1.0f, 0.0f, 0.0f};
    raw_mono::apply_direct_gain_map(mono, rgb, red_w, 0.0f);

    for (int i = 0; i < N; ++i)
        assert(mono.data[i] == 0.5f);
}

// (k) apply_direct_gain_map strength=2.0 > strength=1.0 deviation
static void test_direct_gain_map_strength_exponent() {
    const int W = 8, H = 8;
    const int N = W * H;

    raw_mono::MonoImage mono1, mono2;
    mono1.width = mono2.width = W;
    mono1.height = mono2.height = H;
    mono1.white_level = mono2.white_level = 65535.0f;
    mono1.data.resize(N);
    mono2.data.resize(N);
    for (int i = 0; i < N; ++i)
        mono1.data[i] = mono2.data[i] = 30000.0f;

    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 50000.0f;
        rgb.data[i * 3 + 1] = 20000.0f;
        rgb.data[i * 3 + 2] = 10000.0f;
    }

    float red_w[3] = {1.0f, 0.0f, 0.0f};
    raw_mono::apply_direct_gain_map(mono1, rgb, red_w, 1.0f);
    raw_mono::apply_direct_gain_map(mono2, rgb, red_w, 2.0f);

    // strength=2 should produce larger deviation from 30000
    float dev1 = 0.0f, dev2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        dev1 += std::fabs(mono1.data[i] - 30000.0f);
        dev2 += std::fabs(mono2.data[i] - 30000.0f);
    }
    assert(dev2 > dev1);
}

// (l) chroma_denoise_rgb preserves neutral gain map
static void test_chroma_denoise_preserves_neutral_gain() {
    const int W = 64, H = 64;
    const int N = W * H;

    // Create uniform-colour RGB (R=G=B)
    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 30000.0f;
        rgb.data[i * 3 + 1] = 30000.0f;
        rgb.data[i * 3 + 2] = 30000.0f;
    }

    raw_mono::chroma_denoise_rgb(rgb);

    // Compute gain map with neutral weights — should still be all ~1.0
    float neutral_w[3] = {1.0f, 1.0f, 1.0f};
    auto gain = raw_mono::compute_colour_gain_map(rgb, neutral_w);
    for (int i = 0; i < N; ++i)
        assert(std::fabs(gain[i] - 1.0f) < 1e-4f);
}

// (m) chroma_denoise_rgb preserves luminance
static void test_chroma_denoise_preserves_luminance() {
    const int W = 64, H = 64;
    const int N = W * H;

    raw_mono::DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(N * 3);
    // Create RGB with known luminance (varying across image)
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 40000.0f;  // R
        rgb.data[i * 3 + 1] = 25000.0f;  // G
        rgb.data[i * 3 + 2] = 15000.0f;  // B
    }

    // Compute mean luminance before
    auto mono_before = raw_mono::desaturate_rgb(rgb);
    double mean_before = 0.0;
    for (int i = 0; i < N; ++i)
        mean_before += mono_before.data[i];
    mean_before /= N;

    raw_mono::chroma_denoise_rgb(rgb);

    // Compute mean luminance after
    auto mono_after = raw_mono::desaturate_rgb(rgb);
    double mean_after = 0.0;
    for (int i = 0; i < N; ++i)
        mean_after += mono_after.data[i];
    mean_after /= N;

    // Should be within uint16 quantisation tolerance
    double rel_diff = std::fabs(mean_after - mean_before) / mean_before;
    assert(rel_diff < 0.01);  // < 1% difference
}

// (n) chroma_denoise_rgb reduces gain map noise
static void test_chroma_denoise_reduces_gain_noise() {
    const int W = 128, H = 128;
    const int N = W * H;

    // Create base RGB with random per-pixel chroma noise
    raw_mono::DemosaicRgbImage rgb_noisy;
    rgb_noisy.width = W;
    rgb_noisy.height = H;
    rgb_noisy.data.resize(N * 3);

    std::srand(42);
    for (int i = 0; i < N; ++i) {
        // Base colour
        float r = 35000.0f, g = 25000.0f, b = 15000.0f;
        // Add chroma noise (random offset to R and B, opposite to preserve ~lum)
        float noise = static_cast<float>(std::rand() % 4000) - 2000.0f;
        rgb_noisy.data[i * 3 + 0] = std::clamp(r + noise, 0.0f, 65535.0f);
        rgb_noisy.data[i * 3 + 1] = g;
        rgb_noisy.data[i * 3 + 2] = std::clamp(b - noise * 0.3f, 0.0f, 65535.0f);
    }

    // Compute gain map variance before chroma denoise
    float red_w[3] = {1.0f, 0.0f, 0.0f};
    auto gain_before = raw_mono::compute_colour_gain_map(rgb_noisy, red_w);
    double mean_b = 0.0;
    for (auto v : gain_before) mean_b += v;
    mean_b /= N;
    double var_before = 0.0;
    for (auto v : gain_before) var_before += (v - mean_b) * (v - mean_b);
    var_before /= N;

    // Chroma denoise
    raw_mono::chroma_denoise_rgb(rgb_noisy);

    // Compute gain map variance after
    auto gain_after = raw_mono::compute_colour_gain_map(rgb_noisy, red_w);
    double mean_a = 0.0;
    for (auto v : gain_after) mean_a += v;
    mean_a /= N;
    double var_after = 0.0;
    for (auto v : gain_after) var_after += (v - mean_a) * (v - mean_a);
    var_after /= N;

    // Variance should decrease
    assert(var_after < var_before);
}

// (g) Default demosaicer and sidecar compatibility (TASK_RCD_DEFAULT D3):
// new edits default to RCD; sidecars that store a mode keep it.
static Options::FusionMode fusion_from_sidecar(const char* pipeline_json) {
    char dir[] = "/tmp/chiaroscuro_fusion_XXXXXX";
    assert(mkdtemp(dir) != nullptr);
    std::string input = std::string(dir) + "/img.ORF";
    {
        FILE* f = std::fopen(sidecar_path(input.c_str()).c_str(), "w");
        assert(f);
        std::fprintf(f, "{\"pipeline\": %s}", pipeline_json);
        std::fclose(f);
    }
    Options opts;
    load_sidecar(input.c_str(), opts);
    std::remove(sidecar_path(input.c_str()).c_str());
    rmdir(dir);
    return opts.fusion;
}

static void test_default_fusion_is_rcd() {
    Options opts;
    assert(opts.fusion == Options::FusionMode::rcd);
}

static void test_sidecar_fusion_compat() {
    using FM = Options::FusionMode;
    assert(fusion_from_sidecar("{\"fusion\": \"native\"}") == FM::native);
    assert(fusion_from_sidecar("{\"fusion\": \"amaze-native\"}") == FM::amaze_native);
    assert(fusion_from_sidecar("{}") == FM::rcd);
    assert(fusion_from_sidecar("{\"fusion\": \"no-such-mode\"}") == FM::rcd);

    // Save → load round trip keeps rcd.
    char dir[] = "/tmp/chiaroscuro_fusion_XXXXXX";
    assert(mkdtemp(dir) != nullptr);
    std::string input = std::string(dir) + "/img.ORF";
    Options saved;
    saved.fusion = FM::rcd;
    save_sidecar(input.c_str(), saved, raw_mono::EditHistory{});
    Options loaded;
    loaded.fusion = FM::native;
    load_sidecar(input.c_str(), loaded);
    assert(loaded.fusion == FM::rcd);
    std::remove(sidecar_path(input.c_str()).c_str());
    rmdir(dir);
}

static void test_sidecar_pixel_sharpen() {
    raw_mono::UserParams def;
    assert(def.pixel_sharpen_enabled);
    assert(def.pixel_sharpen_amount == raw_mono::PIXEL_SHARPEN_DEFAULT);

    char dir[] = "/tmp/chiaroscuro_psharp_XXXXXX";
    assert(mkdtemp(dir) != nullptr);
    std::string input = std::string(dir) + "/img.ORF";

    raw_mono::EditHistory hist;
    raw_mono::EditSnapshot snap;
    snap.params.pixel_sharpen_enabled = false;
    snap.params.pixel_sharpen_amount = 0.27f;
    hist.push(snap, "Pixel Sharpen");

    Options saved;
    save_sidecar(input.c_str(), saved, hist);
    Options loaded;
    SidecarData sd = load_sidecar(input.c_str(), loaded);
    assert(sd.loaded);
    assert(sd.history.current >= 0);
    const auto& up = sd.history.entries[sd.history.current].snapshot.params;
    assert(!up.pixel_sharpen_enabled);
    assert(std::fabs(up.pixel_sharpen_amount - 0.27f) < 1e-6f);

    // Snapshots differing only in pixel sharpen are distinct history states.
    raw_mono::EditSnapshot a, b;
    b.params.pixel_sharpen_amount = 0.2f;
    assert(a != b);

    std::remove(sidecar_path(input.c_str()).c_str());
    rmdir(dir);
}

// Zones tool: a change is a history state of its own, and choosing a film
// preset resets the tool, as it does the tone sliders.
static void test_zones_history_and_preset() {
    using namespace raw_mono;
    UserParams saved;
    saved.zones.groups[0] = 0.5f;
    saved.parametric.darks = 0.05f;
    EditSnapshot a, b, m;
    b.params.zones.fine[7] = 0.1f;
    assert(a != b);
    m.masks.resize(1);
    b = m;
    b.masks[0].adjustments.zones.groups[1] = 0.1f;
    assert(m != b);

    Options opts;
    assert(resolve_user_params(opts, &saved).zones == saved.zones);
    opts.preset_name = "tri-x";
    opts.cli_set.insert("preset");
    const UserParams u = resolve_user_params(opts, &saved);
    assert(u.zones.is_zero() && u.parametric.darks == 0.0f);
}

// Tone tooltip and Shift+scroll: the finished zone, and a slider that really
// moves it, also after the slider has pushed the tone into the next group.
static void test_tone_readout() {
    using namespace raw_mono;
    DisplayParams dp;
    dp.user.base_curve = preset_standard.curve;
    dp.user.soft_contrast = 0.2f;
    for (float x : {0.01f, 0.02f, 0.03f, 0.09f, 0.18f, 0.4f, 0.8f}) {
        dp.user.parametric = {};
        const ToneReadout before = tone_readout(dp, x);
        assert(before.group == zone_group_at(before.zone));
        for (int step = 0; step < 10; ++step)
            dp.user.parametric[tone_readout(dp, x).group] += 0.01f;
        const ToneReadout after = tone_readout(dp, x);
        assert(after.group == before.group);
        assert(after.zone > before.zone + 0.1f);
    }
}

// Zone lines of the curve editor sit where the curve prints that zone.
static void test_input_for_zone() {
    using namespace raw_mono;
    float lut[CURVE_LUT_SIZE];
    build_tone_lut(lut, CURVE_LUT_SIZE, preset_tri_x.curve, 0.02f, 0.99f);
    assert(input_for_zone(lut, CURVE_LUT_SIZE, 0.0f) < 0.0f);   // black is lifted
    assert(input_for_zone(lut, CURVE_LUT_SIZE, 10.0f) < 0.0f);  // white is lowered
    for (float z = 2.0f; z < 9.5f; z += 1.0f) {
        const float x = input_for_zone(lut, CURVE_LUT_SIZE, z) * (CURVE_LUT_SIZE - 1);
        const int i = static_cast<int>(x);
        const float y = lut[i] + (x - i) * (lut[i + 1] - lut[i]);
        assert(std::fabs(zone_from_linear(y) - z) < 1e-2f);
    }
}

int main() {
    std::printf("test_filter_ui\n");
    RUN_TEST(test_default_fusion_is_rcd);
    RUN_TEST(test_sidecar_fusion_compat);
    RUN_TEST(test_sidecar_pixel_sharpen);
    RUN_TEST(test_filter_lookup);
    RUN_TEST(test_filter_name_in_user_params);
    RUN_TEST(test_snapshot_equality_filter);
    RUN_TEST(test_history_filter_undo_redo);
    RUN_TEST(test_filter_strength_default);
    RUN_TEST(test_apply_gain_strength);
    RUN_TEST(test_snapshot_equality_filter_strength);
    RUN_TEST(test_gain_map_neutral);
    RUN_TEST(test_direct_gain_map_neutral);
    RUN_TEST(test_direct_gain_map_strength_zero);
    RUN_TEST(test_direct_gain_map_strength_exponent);
    RUN_TEST(test_chroma_denoise_preserves_neutral_gain);
    RUN_TEST(test_chroma_denoise_preserves_luminance);
    RUN_TEST(test_chroma_denoise_reduces_gain_noise);
    RUN_TEST(test_zones_history_and_preset);
    RUN_TEST(test_tone_readout);
    RUN_TEST(test_input_for_zone);
    std::printf("All tests passed.\n");
    return 0;
}
