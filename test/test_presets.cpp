#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "raw_mono/presets.h"
#include "raw_mono/jpeg_pipeline.h"

// =========================================================================
// Helpers
// =========================================================================

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-50s ", #fn);                                         \
        try {                                                                 \
            fn();                                                             \
            ++tests_passed;                                                   \
            std::printf("PASS\n");                                            \
        } catch (const std::exception& e) {                                   \
            std::printf("FAIL: %s\n", e.what());                              \
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

static raw_mono::MonoImage make_ramp(int w, int h, float white_level)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = white_level;
    img.data.resize(w * h);
    for (int i = 0; i < w * h; ++i)
        img.data[i] = white_level * static_cast<float>(i) / (w * h - 1);
    return img;
}

// =========================================================================
// Preset lookup tests
// =========================================================================

static void test_find_preset_known()
{
    auto* p = raw_mono::find_preset("standard");
    ASSERT(p != nullptr);
    ASSERT(p->name == "standard");
}

static void test_find_preset_unknown()
{
    auto* p = raw_mono::find_preset("nonexistent");
    ASSERT(p == nullptr);
}

static void test_all_presets_findable()
{
    for (int i = 0; i < raw_mono::num_presets; ++i) {
        auto* p = raw_mono::find_preset(raw_mono::all_presets[i].name);
        ASSERT(p != nullptr);
        ASSERT(p->name == raw_mono::all_presets[i].name);
    }
}

static void test_preset_count()
{
    ASSERT(raw_mono::num_presets == 8);
}

// =========================================================================
// Tone curve control point tests
// =========================================================================

static void test_zone_inputs_monotonic()
{
    for (int i = 1; i < 11; ++i)
        ASSERT(raw_mono::zone_inputs[i] > raw_mono::zone_inputs[i - 1]);
}

static void test_all_preset_curves_have_endpoints()
{
    for (int p = 0; p < raw_mono::num_presets; ++p) {
        const auto& curve = raw_mono::all_presets[p].curve;
        ASSERT(curve.num_points >= 2);
        ASSERT(curve.points[0].input == 0.0f);
        ASSERT(curve.points[curve.num_points - 1].input == 1.0f);
    }
}

static void test_all_preset_curves_monotonic_input()
{
    for (int p = 0; p < raw_mono::num_presets; ++p) {
        const auto& curve = raw_mono::all_presets[p].curve;
        for (int i = 1; i < curve.num_points; ++i)
            ASSERT(curve.points[i].input > curve.points[i - 1].input);
    }
}

static void test_all_preset_curves_monotonic_output()
{
    for (int p = 0; p < raw_mono::num_presets; ++p) {
        const auto& curve = raw_mono::all_presets[p].curve;
        for (int i = 1; i < curve.num_points; ++i)
            ASSERT(curve.points[i].output >= curve.points[i - 1].output);
    }
}

// =========================================================================
// Fritsch-Carlson LUT tests
// =========================================================================

static void test_fritsch_carlson_monotonic_on_all_presets()
{
    // Build LUT from each preset and verify monotonicity
    for (int p = 0; p < raw_mono::num_presets; ++p) {
        auto img = make_ramp(1024, 1, 1.0f);
        raw_mono::apply_tone_curve(img, raw_mono::all_presets[p].curve);
        for (int i = 1; i < 1024; ++i) {
            ASSERT(img.data[i] >= img.data[i - 1] - 1e-6f);
        }
    }
}

static void test_flat_preset_endpoints()
{
    // Zone 0 input (0.0) should map to zone 0 output (0.0)
    // Zone X input (1.0) should map to zone X output (1.0)
    auto img = make_ramp(1024, 1, 1.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_flat.curve);
    ASSERT(img.data[0] < 0.01f);
    ASSERT(img.data[1023] > 0.99f);
}

static void test_standard_higher_midtone_contrast_than_flat()
{
    auto img_flat = make_ramp(256, 1, 1.0f);
    auto img_std  = make_ramp(256, 1, 1.0f);

    raw_mono::apply_tone_curve(img_flat, raw_mono::preset_flat.curve);
    raw_mono::apply_tone_curve(img_std,  raw_mono::preset_standard.curve);

    // Midtone slope: difference around the middle of the ramp
    float slope_flat = img_flat.data[160] - img_flat.data[96];
    float slope_std  = img_std.data[160]  - img_std.data[96];
    ASSERT(slope_std > slope_flat);
}

static void test_high_contrast_crushed_shadows()
{
    // high-contrast preset should have very dark shadows
    auto img = make_ramp(256, 1, 1.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_high_contrast.curve);
    // At 10% input (~index 25), output should be very low
    // 5-point curve is smoother than 11-point, so threshold is slightly relaxed
    ASSERT(img.data[25] < 0.20f);
}

// =========================================================================
// Region adjustment tests
// =========================================================================

static void build_identity_lut(float* lut, int size)
{
    for (int i = 0; i < size; ++i)
        lut[i] = static_cast<float>(i) / (size - 1);
}

static void test_region_adjust_identity()
{
    // Zero offsets should not modify the LUT
    constexpr int N = 1024;
    float lut[N], original[N];
    build_identity_lut(lut, N);
    std::memcpy(original, lut, sizeof(lut));

    raw_mono::ParametricAdjust pa = {};
    raw_mono::apply_region_offsets_to_lut(lut, N, pa);

    for (int i = 0; i < N; ++i)
        ASSERT(std::fabs(lut[i] - original[i]) < 1e-6f);
}

static void test_region_adjust_monotonicity()
{
    // After moderate offsets, LUT should remain monotonically non-decreasing
    constexpr int N = 1024;
    float lut[N];
    build_identity_lut(lut, N);

    raw_mono::ParametricAdjust pa = {};
    pa.shadows = 0.15f;
    pa.darks = -0.1f;
    pa.lights = 0.1f;
    pa.highlights = -0.15f;
    raw_mono::apply_region_offsets_to_lut(lut, N, pa);

    for (int i = 1; i < N; ++i)
        ASSERT(lut[i] >= lut[i - 1] - 1e-6f);
}

static void test_region_adjust_shadow_targeting()
{
    // Shadow slider should lift shadow region, not affect highlights
    constexpr int N = 4096;
    float lut[N];
    build_identity_lut(lut, N);

    raw_mono::ParametricAdjust pa = {};
    pa.shadows = 0.2f;
    raw_mono::apply_region_offsets_to_lut(lut, N, pa);

    // Shadow region centre = 0.023 → index ~94
    int shadow_idx = static_cast<int>(0.023f * (N - 1));
    float shadow_orig = static_cast<float>(shadow_idx) / (N - 1);
    ASSERT(lut[shadow_idx] > shadow_orig + 0.05f);

    // Highlight region centre = 0.850 → index ~3481
    int highlight_idx = static_cast<int>(0.850f * (N - 1));
    float highlight_orig = static_cast<float>(highlight_idx) / (N - 1);
    ASSERT(std::fabs(lut[highlight_idx] - highlight_orig) < 0.02f);
}

static void test_region_adjust_highlight_targeting()
{
    // Highlight slider should affect highlight region, not shadows
    constexpr int N = 4096;
    float lut[N];
    build_identity_lut(lut, N);

    raw_mono::ParametricAdjust pa = {};
    pa.highlights = -0.2f;
    raw_mono::apply_region_offsets_to_lut(lut, N, pa);

    // Highlight region centre = 0.850 → index ~3481
    int highlight_idx = static_cast<int>(0.850f * (N - 1));
    float highlight_orig = static_cast<float>(highlight_idx) / (N - 1);
    ASSERT(lut[highlight_idx] < highlight_orig - 0.05f);

    // Shadow region centre = 0.023 → index ~94
    int shadow_idx = static_cast<int>(0.023f * (N - 1));
    float shadow_orig = static_cast<float>(shadow_idx) / (N - 1);
    ASSERT(std::fabs(lut[shadow_idx] - shadow_orig) < 0.02f);
}

static void test_region_adjust_via_tone_curve()
{
    // Verify the apply_tone_curve overload with ParametricAdjust works
    auto img = make_ramp(256, 1, 1.0f);
    auto img_base = make_ramp(256, 1, 1.0f);

    raw_mono::ParametricAdjust pa = {};
    pa.shadows = 0.1f;

    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve, pa);
    raw_mono::apply_tone_curve(img_base, raw_mono::preset_standard.curve);

    // Shadow region should be lifted relative to base
    // Index 6 ≈ input 0.023 (shadow centre)
    ASSERT(img.data[6] > img_base.data[6]);

    // Output still in [0,1] and monotonic
    for (int i = 0; i < 256; ++i) {
        ASSERT(img.data[i] >= 0.0f);
        ASSERT(img.data[i] <= 1.0f);
    }
    for (int i = 1; i < 256; ++i)
        ASSERT(img.data[i] >= img.data[i - 1] - 1e-6f);
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_presets\n");

    std::printf("\n  Preset lookup:\n");
    RUN_TEST(test_find_preset_known);
    RUN_TEST(test_find_preset_unknown);
    RUN_TEST(test_all_presets_findable);
    RUN_TEST(test_preset_count);

    std::printf("\n  Tone curve properties:\n");
    RUN_TEST(test_zone_inputs_monotonic);
    RUN_TEST(test_all_preset_curves_have_endpoints);
    RUN_TEST(test_all_preset_curves_monotonic_input);
    RUN_TEST(test_all_preset_curves_monotonic_output);

    std::printf("\n  Fritsch-Carlson LUT:\n");
    RUN_TEST(test_fritsch_carlson_monotonic_on_all_presets);
    RUN_TEST(test_flat_preset_endpoints);
    RUN_TEST(test_standard_higher_midtone_contrast_than_flat);
    RUN_TEST(test_high_contrast_crushed_shadows);

    std::printf("\n  Region adjustments:\n");
    RUN_TEST(test_region_adjust_identity);
    RUN_TEST(test_region_adjust_monotonicity);
    RUN_TEST(test_region_adjust_shadow_targeting);
    RUN_TEST(test_region_adjust_highlight_targeting);
    RUN_TEST(test_region_adjust_via_tone_curve);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
