#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "raw_mono/auto_exposure.h"

// =========================================================================
// Helpers
// =========================================================================

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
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

static raw_mono::MonoImage make_flat(int w, int h, float value,
                                     float white_level)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = white_level;
    img.data.resize(w * h, value);
    return img;
}

static raw_mono::MonoImage make_ramp(int w, int h, float lo, float hi,
                                     float white_level)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = white_level;
    img.data.resize(w * h);
    for (int i = 0; i < w * h; ++i)
        img.data[i] = lo + (hi - lo) * static_cast<float>(i) / (w * h - 1);
    return img;
}

// =========================================================================
// Test 1: Image at 18% of white_level (flat) -> gain ~1.0
// =========================================================================

static void test_already_exposed()
{
    const float wl = 4095.0f;
    auto img = make_flat(64, 64, 0.18f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // Geometric mean = 0.18 * wl, target = 0.18 * wl -> gain should be ~1.0
    ASSERT(std::fabs(ae.gain - 1.0f) < 0.05f);
    ASSERT(std::fabs(ae.exposure_ev) < 0.1f);
}

// =========================================================================
// Test 2: Under-exposed image -> gain > 1
// =========================================================================

static void test_under_exposed()
{
    const float wl = 4095.0f;
    auto img = make_flat(64, 64, 0.05f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // Expected gain = 0.18 / 0.05 = 3.6, exposure_ev ~1.85
    ASSERT(ae.gain > 1.0f);
    ASSERT(ae.exposure_ev > 1.0f);
    // Check approximate value
    float expected_gain = 0.18f / 0.05f;
    ASSERT(std::fabs(ae.gain - expected_gain) < 0.5f);
}

// =========================================================================
// Test 3: Full-range ramp -> gain = 1.0 (never darken)
// =========================================================================

static void test_full_range_ramp()
{
    const float wl = 4095.0f;
    // Ramp from 1 (epsilon) to white_level
    auto img = make_ramp(256, 256, 1.0f, wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // The geometric mean of a ramp [1, 4095] in log space is well above 18%,
    // so the never-darken floor should kick in.
    ASSERT(ae.gain >= 1.0f);
    // The gain should be modest -- full range image doesn't need much boost
    ASSERT(ae.gain <= 2.0f);
}

// =========================================================================
// Test 4: Over-exposed image -> gain = 1.0 (never darken)
// =========================================================================

static void test_over_exposed()
{
    const float wl = 4095.0f;
    auto img = make_flat(64, 64, 0.80f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // Mean-based gain would darken, but never-darken floor -> gain = 1.0
    ASSERT(std::fabs(ae.gain - 1.0f) < 1e-3f);
    ASSERT(std::fabs(ae.exposure_ev) < 1e-3f);
}

// =========================================================================
// Test 5: Low-DR image (DR < 1 stop) -> contrast guard
// =========================================================================

static void test_low_dr_guard()
{
    const float wl = 4095.0f;
    // Data in [40%, 60%] -> less than 1 stop of DR
    auto img = make_ramp(64, 64, 0.40f * wl, 0.60f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // scene_dr < 1.0 -> contrast should be 0 (guard)
    ASSERT(ae.scene_dr < 1.0f);
    ASSERT(std::fabs(ae.contrast) < 1e-6f);
}

// =========================================================================
// Test 6: Moderate low-DR -> positive contrast (N+ push)
// =========================================================================

static void test_moderate_low_dr()
{
    const float wl = 4095.0f;
    // Data in [10%, 50%] -> ~2.3 stops
    auto img = make_ramp(64, 64, 0.10f * wl, 0.50f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // scene_dr ~2.3, target_dr = 7 -> contrast should be positive
    ASSERT(ae.scene_dr > 1.0f);
    ASSERT(ae.scene_dr < 5.0f);
    ASSERT(ae.contrast > 0.0f);
}

// =========================================================================
// Test 7: High-DR image -> contrast near zero or slightly positive
// =========================================================================

static void test_high_dr()
{
    const float wl = 4095.0f;
    // Data spanning [1%, 99%] -> ~6.6 stops
    auto img = make_ramp(256, 256, 0.01f * wl, 0.99f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // scene_dr ~6.6, target_dr = 7 -> contrast should be near zero
    ASSERT(ae.scene_dr > 5.0f);
    ASSERT(std::fabs(ae.contrast) < 0.2f);
}

// =========================================================================
// Test 8: Night scene -> highlight protection limits gain
// =========================================================================

static void test_highlight_protection()
{
    const float wl = 4095.0f;
    int w = 256, h = 256;
    int n = w * h;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(n);

    // 90% of pixels at ~1% of WL (dark, scene body)
    int dark_end = static_cast<int>(n * 0.90);
    for (int i = 0; i < dark_end; ++i)
        img.data[i] = 0.01f * wl;

    // 10% of pixels at 25% of WL (bright highlights, well within 99.5th pctl)
    for (int i = dark_end; i < n; ++i)
        img.data[i] = 0.25f * wl;

    auto ae = raw_mono::compute_auto_exposure(img);

    // Geometric mean is dominated by the 90% dark pixels, around 0.01 * wl.
    // Zone V gain would be 0.18 / ~0.013 ~= 14x.
    // Highlight protection: 99.5th pctl is at 0.25 * wl, so
    // highlight_gain = wl / (0.25 * wl) = 4.0x (+2.0 EV).
    // Highlight protection should be the active limit.
    ASSERT(ae.gain > 1.0f);
    ASSERT(ae.exposure_ev <= 4.0f);
    // Verify highlight protection is the active limit: gain should be ~4.0
    // (much less than what the geometric mean alone would suggest)
    ASSERT(ae.gain < 6.0f);   // highlight-limited, not zone-V driven
    ASSERT(ae.gain >= 3.5f);  // should be close to 4.0
}

// =========================================================================
// Test 9: Extreme dark scene -> gain capped at +4 EV (16x)
// =========================================================================

static void test_gain_cap()
{
    const float wl = 4095.0f;
    // All pixels below 0.5% of WL
    auto img = make_flat(64, 64, 0.005f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // 0.18 / 0.005 = 36x (~5.2 EV), should be capped at +4 EV (16x)
    ASSERT(ae.exposure_ev <= 4.0f + 1e-3f);
    ASSERT(ae.gain <= 16.0f + 0.1f);
    ASSERT(ae.gain > 1.0f);
}

// =========================================================================
// Test 10: apply_exposure basic functionality
// =========================================================================

static void test_apply_exposure()
{
    const float wl = 4095.0f;
    auto img = make_flat(4, 4, 100.0f, wl);

    // gain = 2.0 should double all pixels
    raw_mono::apply_exposure(img, 2.0f);
    for (float v : img.data)
        ASSERT(std::fabs(v - 200.0f) < 1e-3f);
}

static void test_apply_exposure_clamp()
{
    const float wl = 4095.0f;
    auto img = make_flat(4, 4, 3000.0f, wl);

    // gain = 2.0 would give 6000, but should clamp to white_level
    raw_mono::apply_exposure(img, 2.0f);
    for (float v : img.data)
        ASSERT(std::fabs(v - wl) < 1e-3f);
}

static void test_apply_exposure_noop()
{
    const float wl = 4095.0f;
    auto img = make_flat(4, 4, 500.0f, wl);

    // gain = 1.0 should be a no-op
    raw_mono::apply_exposure(img, 1.0f);
    for (float v : img.data)
        ASSERT(std::fabs(v - 500.0f) < 1e-3f);
}

// =========================================================================
// Test: Zone placements are consistent
// =========================================================================

static void test_zone_placements()
{
    const float wl = 4095.0f;
    auto img = make_flat(64, 64, 0.05f * wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);

    // zone_iii = zone_v / 4, zone_vii = zone_v * 4
    ASSERT(ae.zone_v > 0.0f);
    ASSERT(std::fabs(ae.zone_iii - ae.zone_v / 4.0f) < 1e-3f);
    ASSERT(std::fabs(ae.zone_vii - ae.zone_v * 4.0f) < 1e-3f);
    // zone_ii = zone_v / 8, zone_viii = zone_v * 8
    ASSERT(std::fabs(ae.zone_ii - ae.zone_v / 8.0f) < 1e-3f);
    ASSERT(std::fabs(ae.zone_viii - ae.zone_v * 8.0f) < 1e-3f);
}

// =========================================================================
// Test: Contrast is clamped to [-0.5, +0.5]
// =========================================================================

static void test_contrast_clamp()
{
    const float wl = 4095.0f;

    // Very wide DR (>12 stops): contrast should be clamped to -0.5
    auto img = make_ramp(256, 256, 1.0f, wl, wl);
    auto ae = raw_mono::compute_auto_exposure(img);
    ASSERT(ae.contrast >= -0.5f);
    ASSERT(ae.contrast <= 0.5f);
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_auto_exposure\n");

    std::printf("\n  compute_auto_exposure:\n");
    RUN_TEST(test_already_exposed);
    RUN_TEST(test_under_exposed);
    RUN_TEST(test_full_range_ramp);
    RUN_TEST(test_over_exposed);
    RUN_TEST(test_low_dr_guard);
    RUN_TEST(test_moderate_low_dr);
    RUN_TEST(test_high_dr);
    RUN_TEST(test_highlight_protection);
    RUN_TEST(test_gain_cap);

    std::printf("\n  apply_exposure:\n");
    RUN_TEST(test_apply_exposure);
    RUN_TEST(test_apply_exposure_clamp);
    RUN_TEST(test_apply_exposure_noop);

    std::printf("\n  Diagnostics:\n");
    RUN_TEST(test_zone_placements);
    RUN_TEST(test_contrast_clamp);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
