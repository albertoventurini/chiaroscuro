#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "raw_mono/presets.h"
#include "raw_mono/tone_curve.h"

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
    ASSERT(raw_mono::num_presets == 13);
}

// =========================================================================
// Tone curve control point tests
// =========================================================================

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
    auto img_flat = make_ramp(1024, 1, 1.0f);
    auto img_std  = make_ramp(1024, 1, 1.0f);

    raw_mono::apply_tone_curve(img_flat, raw_mono::preset_flat.curve);
    raw_mono::apply_tone_curve(img_std,  raw_mono::preset_standard.curve);

    // Midtone slope around zone V (0.18): sample at ~0.10 and ~0.30
    // indices 102 and 307 in a 1024-ramp
    float slope_flat = img_flat.data[307] - img_flat.data[102];
    float slope_std  = img_std.data[307]  - img_std.data[102];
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

// Input index whose identity-LUT output is the given zone.
static int zone_index(float zone, int n)
{
    return static_cast<int>(raw_mono::linear_from_zone(zone) * (n - 1) + 0.5f);
}

// One group moves its own zones by the slider's amount (0.1 = one zone) and
// leaves the zones of the groups beyond its neighbours alone.
static void test_region_adjust_targets_its_zones()
{
    using namespace raw_mono;
    constexpr int N = 65536;
    std::vector<float> lut(N);
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        for (float amount : {-0.05f, 0.05f}) {
            build_identity_lut(lut.data(), N);
            ParametricAdjust pa = {};
            pa[g] = amount;
            apply_region_offsets_to_lut(lut.data(), N, pa);
            for (int z = 0; z < NUM_ZONES; ++z) {
                float w[NUM_ZONE_GROUPS];
                zone_group_move_weights(static_cast<float>(z), w);
                const float moved = zone_from_linear(lut[zone_index(z, N)]) - z;
                ASSERT(std::fabs(moved - 10.0f * amount * w[g]) < 0.01f);
            }
        }
}

static void test_region_adjust_keeps_black_and_white()
{
    constexpr int N = 4096;
    float lut[N];
    for (float amount : {-0.1f, 0.1f}) {
        build_identity_lut(lut, N);
        raw_mono::ParametricAdjust pa = {amount, amount, amount, amount};
        raw_mono::apply_region_offsets_to_lut(lut, N, pa);
        ASSERT(lut[0] == 0.0f && lut[N - 1] == 1.0f);
    }
}

// Full opposite moves of two neighbours leave some distance between tones.
static void test_region_adjust_never_flattens()
{
    using namespace raw_mono;
    constexpr int N = 65536;
    std::vector<float> lut(N);
    for (int g = 0; g + 1 < NUM_ZONE_GROUPS; ++g)
        for (float amount : {-0.1f, 0.1f}) {
            build_identity_lut(lut.data(), N);
            ParametricAdjust pa = {};
            pa[g] = amount;
            pa[g + 1] = -amount;
            apply_region_offsets_to_lut(lut.data(), N, pa);
            for (int z = 1; z < NUM_ZONES; ++z) {
                const float a = zone_from_linear(lut[zone_index(z - 1.0f, N)]);
                const float b = zone_from_linear(lut[zone_index(z, N)]);
                ASSERT(b - a > 0.09f);
            }
            ASSERT(lut[N - 1] == 1.0f);
        }
}

// The groups are zones of the finished photo: with any preset and contrast, a
// tone moves according to where it ends up, not where it came from.
static void test_region_adjust_follows_finished_tones()
{
    using namespace raw_mono;
    constexpr int N = 1024;
    for (int p = 0; p < num_presets; ++p)
        for (float contrast : {-0.3f, 0.0f, 0.3f}) {
            float before[N], after[N];
            const FilmPreset& preset = all_presets[p];
            for (float* lut : {before, after})
                build_tone_lut(lut, N, preset.curve, preset.black_point,
                               preset.white_point);
            ParametricAdjust pa = {};
            pa.darks = 0.05f;
            apply_tone_controls_to_lut(before, N, {}, contrast, 0.2f, 0.1f, 0.3f, 0.2f, {});
            apply_tone_controls_to_lut(after, N, pa, contrast, 0.2f, 0.1f, 0.3f, 0.2f, {});
            for (int i = 0; i < N; ++i) {
                const float z = zone_from_linear(before[i]);
                float w[NUM_ZONE_GROUPS];
                zone_group_move_weights(z, w);
                ASSERT(std::fabs(zone_from_linear(after[i]) - z - 0.5f * w[1]) < 1e-3f);
            }
        }
}

static void test_region_adjust_via_tone_curve()
{
    // Verify the apply_tone_curve overload with ParametricAdjust works
    auto img = make_ramp(256, 1, 1.0f);
    auto img_base = make_ramp(256, 1, 1.0f);

    raw_mono::ParametricAdjust pa = {};
    pa.shadows = 0.1f;

    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve, pa, 0.0f);
    raw_mono::apply_tone_curve(img_base, raw_mono::preset_standard.curve);

    // Shadow region should be lifted relative to base
    // Index 6 ≈ input 0.023 (deep shadows)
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
    RUN_TEST(test_region_adjust_targets_its_zones);
    RUN_TEST(test_region_adjust_keeps_black_and_white);
    RUN_TEST(test_region_adjust_never_flattens);
    RUN_TEST(test_region_adjust_follows_finished_tones);
    RUN_TEST(test_region_adjust_via_tone_curve);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
