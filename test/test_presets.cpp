#include <cmath>
#include <cstdio>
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
    ASSERT(img.data[25] < 0.15f);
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

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
