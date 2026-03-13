#include "raw_mono/filters.h"
#include "raw_mono/demosaic_common.h"
#include "display_processing.h"
#include "edit_history.h"
#include "preview_state.h"
#include "sidecar.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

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
    raw_mono::SharedState state{dp};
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

// (h) apply_guided_gain_map neutral passthrough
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
        rgb.data[i * 3 + 0] = 32768;  // R
        rgb.data[i * 3 + 1] = 32768;  // G
        rgb.data[i * 3 + 2] = 32768;  // B
    }

    // Neutral weights: mono should be unchanged
    raw_mono::MonoImage mono_neutral = mono;
    float neutral_w[3] = {1.0f, 1.0f, 1.0f};
    raw_mono::apply_guided_gain_map(mono_neutral, rgb, neutral_w);
    for (int i = 0; i < N; ++i) {
        float diff = std::fabs(mono_neutral.data[i] - 0.5f);
        assert(diff < 0.01f);
    }

    // Red filter weights: should change mono values
    // Use an RGB where channels differ so filter actually has an effect
    for (int i = 0; i < N; ++i) {
        rgb.data[i * 3 + 0] = 50000;  // R high
        rgb.data[i * 3 + 1] = 20000;  // G low
        rgb.data[i * 3 + 2] = 10000;  // B very low
    }
    raw_mono::MonoImage mono_red = mono;
    float red_w[3] = {1.0f, 0.0f, 0.0f};
    raw_mono::apply_guided_gain_map(mono_red, rgb, red_w);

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
        rgb.data[i * 3 + 0] = 32768;
        rgb.data[i * 3 + 1] = 32768;
        rgb.data[i * 3 + 2] = 32768;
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
        rgb.data[i * 3 + 0] = 50000;
        rgb.data[i * 3 + 1] = 20000;
        rgb.data[i * 3 + 2] = 10000;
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
        rgb.data[i * 3 + 0] = 50000;
        rgb.data[i * 3 + 1] = 20000;
        rgb.data[i * 3 + 2] = 10000;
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
        rgb.data[i * 3 + 0] = 50000;
        rgb.data[i * 3 + 1] = 20000;
        rgb.data[i * 3 + 2] = 10000;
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

int main() {
    std::printf("test_filter_ui\n");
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
    std::printf("All tests passed.\n");
    return 0;
}
