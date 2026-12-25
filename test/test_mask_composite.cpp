#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "mask.h"
#include "mask_composite.h"
#include "display_processing.h"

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

#define ASSERT_NEAR(a, b, eps)                                                \
    do {                                                                      \
        if (std::fabs((a) - (b)) > (eps))                                     \
            throw std::runtime_error("assertion failed: " #a " ≈ " #b        \
                " (got " + std::to_string(a) + " vs " + std::to_string(b)     \
                + ", eps=" + std::to_string(eps) + ")");                       \
    } while (0)

// =========================================================================
// Helper: create a uniform test scene
// =========================================================================

static raw_mono::MonoImage make_scene(int w, int h, float value, float wl = 1.0f) {
    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.assign(w * h, value);
    return img;
}

// Default display params: identity-ish curve, gain 1.0
static raw_mono::DisplayParams make_dp() {
    raw_mono::DisplayParams dp;
    dp.base_gain = 1.0f;
    dp.user.ev = 0.0f;
    dp.user.contrast = 0.0f;
    dp.user.base_curve = raw_mono::preset_flat.curve;
    dp.user.parametric = {};
    dp.black_point = 0.0f;
    dp.white_point = 1.0f;
    dp.user.clarity_enabled = false;
    return dp;
}

// =========================================================================
// Tests
// =========================================================================

// Single mask with EV offset should darken pixels inside the mask
static void test_single_mask_ev_offset()
{
    const int W = 100, H = 100;
    auto scene = make_scene(W, H, 0.5f);
    auto dp = make_dp();

    // Create one mask: radial gradient at center, radius covers most of image
    raw_mono::MaskList masks;
    raw_mono::Mask m;
    m.name = "Mask 01";
    m.enabled = true;
    raw_mono::RadialGradientParams rg;
    rg.cx = 0.5f; rg.cy = 0.5f;
    rg.radius = 0.3f;
    rg.feather = 0.0f;  // hard edge
    m.shapes.push_back(raw_mono::Shape{rg});
    m.adjustments.ev_offset = -2.0f;
    m.alpha_dirty = true;
    masks.masks.push_back(std::move(m));

    raw_mono::MonoImage output;
    output.width = W; output.height = H;
    output.white_level = scene.white_level;
    output.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, output, dp, masks);

    // Also compute global-only result for comparison
    raw_mono::MonoImage global_only = scene;
    raw_mono::apply_display_chain(global_only, dp);

    // Center pixel (inside mask) should be darker than global
    int cx = W / 2, cy = H / 2;
    float masked_val = output.data[cy * W + cx];
    float global_val = global_only.data[cy * W + cx];
    ASSERT(masked_val < global_val - 0.01f);

    // Corner pixel (outside mask) should match global
    float corner_val = output.data[0];
    float corner_global = global_only.data[0];
    ASSERT_NEAR(corner_val, corner_global, 1e-5f);
}

// Two non-overlapping masks: both should be applied independently
static void test_two_masks_both_applied()
{
    const int W = 200, H = 100;
    auto scene = make_scene(W, H, 0.5f);
    auto dp = make_dp();

    raw_mono::MaskList masks;

    // Mask 01: left side (cx=0.25), small radius, EV=-2.0
    {
        raw_mono::Mask m;
        m.name = "Mask 01";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.25f; rg.cy = 0.5f;
        rg.radius = 0.1f;
        rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.0f;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }

    // Mask 02: right side (cx=0.75), small radius, EV=-2.0
    {
        raw_mono::Mask m;
        m.name = "Mask 02";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.75f; rg.cy = 0.5f;
        rg.radius = 0.1f;
        rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.0f;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }

    raw_mono::MonoImage output;
    output.width = W; output.height = H;
    output.white_level = scene.white_level;
    output.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, output, dp, masks);

    // Compute global-only for comparison
    raw_mono::MonoImage global_only = scene;
    raw_mono::apply_display_chain(global_only, dp);

    // Center of mask 01 area (x=50, y=50) should be darker
    int m1x = W / 4, m1y = H / 2;
    float m1_val = output.data[m1y * W + m1x];
    float m1_global = global_only.data[m1y * W + m1x];
    ASSERT(m1_val < m1_global - 0.01f);

    // Center of mask 02 area (x=150, y=50) should be darker
    int m2x = 3 * W / 4, m2y = H / 2;
    float m2_val = output.data[m2y * W + m2x];
    float m2_global = global_only.data[m2y * W + m2x];
    ASSERT(m2_val < m2_global - 0.01f);

    // Both masked areas should be equally dark (same EV offset, same scene value)
    ASSERT_NEAR(m1_val, m2_val, 1e-4f);

    // Unmasked area (corner) should match global
    ASSERT_NEAR(output.data[0], global_only.data[0], 1e-5f);
}

// Simulates the user's workflow: mask 01 exists and is applied, then mask 02
// transitions from is_zero to non-zero. Both should remain visible.
static void test_second_mask_activation_preserves_first()
{
    const int W = 200, H = 100;
    auto scene = make_scene(W, H, 0.5f);
    auto dp = make_dp();

    // Step 1: Only mask 01 active (mask 02 exists but has zero adjustments)
    raw_mono::MaskList masks_step1;
    {
        raw_mono::Mask m;
        m.name = "Mask 01";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.25f; rg.cy = 0.5f; rg.radius = 0.1f; rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.0f;
        m.alpha_dirty = true;
        masks_step1.masks.push_back(std::move(m));
    }
    {
        raw_mono::Mask m;
        m.name = "Mask 02";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.75f; rg.cy = 0.5f; rg.radius = 0.1f; rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        // ev_offset = 0 → is_zero() → filtered out
        m.alpha_dirty = true;
        masks_step1.masks.push_back(std::move(m));
    }

    raw_mono::MonoImage out_step1;
    out_step1.width = W; out_step1.height = H;
    out_step1.white_level = scene.white_level;
    out_step1.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, out_step1, dp, masks_step1);

    // Step 2: Activate mask 02 (set EV=-2.0)
    raw_mono::MaskList masks_step2;
    {
        raw_mono::Mask m;
        m.name = "Mask 01";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.25f; rg.cy = 0.5f; rg.radius = 0.1f; rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.0f;
        m.alpha_dirty = true;
        masks_step2.masks.push_back(std::move(m));
    }
    {
        raw_mono::Mask m;
        m.name = "Mask 02";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.75f; rg.cy = 0.5f; rg.radius = 0.1f; rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.0f;  // now active
        m.alpha_dirty = true;
        masks_step2.masks.push_back(std::move(m));
    }

    raw_mono::MonoImage out_step2;
    out_step2.width = W; out_step2.height = H;
    out_step2.white_level = scene.white_level;
    out_step2.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, out_step2, dp, masks_step2);

    // Global reference
    raw_mono::MonoImage global_only = scene;
    raw_mono::apply_display_chain(global_only, dp);

    int m1x = W / 4, m1y = H / 2;
    int m2x = 3 * W / 4, m2y = H / 2;

    // Step 1: mask 01 should be dark, mask 02 area should match global
    float step1_m1 = out_step1.data[m1y * W + m1x];
    float step1_m2 = out_step1.data[m2y * W + m2x];
    float global_center = global_only.data[m1y * W + m1x];
    ASSERT(step1_m1 < global_center - 0.01f);
    ASSERT_NEAR(step1_m2, global_center, 1e-4f);

    // Step 2: BOTH masks should be dark
    float step2_m1 = out_step2.data[m1y * W + m1x];
    float step2_m2 = out_step2.data[m2y * W + m2x];
    ASSERT(step2_m1 < global_center - 0.01f);
    ASSERT(step2_m2 < global_center - 0.01f);

    // Mask 01's effect should be preserved (same darkening as step 1)
    ASSERT_NEAR(step2_m1, step1_m1, 1e-4f);
}

// A broad third mask (linear gradient covering whole image) with a tiny EV
// should NOT override the strong darkening/brightening of two radial masks.
// Bug: the sequential mix() blending model computes each mask's result from
// the raw scene independently, so later masks' blending undoes earlier masks.
static void test_broad_mask_does_not_override_earlier_masks()
{
    const int W = 200, H = 100;
    auto scene = make_scene(W, H, 0.5f);
    auto dp = make_dp();

    raw_mono::MaskList masks;

    // Mask 01: radial at left, EV=-2.5 (strong darken)
    {
        raw_mono::Mask m;
        m.name = "Mask 01";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.25f; rg.cy = 0.5f;
        rg.radius = 0.1f;
        rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = -2.5f;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }

    // Mask 02: radial at right, EV=+2.5 (strong brighten)
    {
        raw_mono::Mask m;
        m.name = "Mask 02";
        m.enabled = true;
        raw_mono::RadialGradientParams rg;
        rg.cx = 0.75f; rg.cy = 0.5f;
        rg.radius = 0.1f;
        rg.feather = 0.0f;
        m.shapes.push_back(raw_mono::Shape{rg});
        m.adjustments.ev_offset = 2.5f;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }

    // First: compute result with only the two radial masks
    raw_mono::MonoImage out_two;
    out_two.width = W; out_two.height = H;
    out_two.white_level = scene.white_level;
    out_two.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, out_two, dp, masks);

    // Mask 03: linear gradient covering entire image, tiny EV=+0.04
    {
        raw_mono::Mask m;
        m.name = "Mask 03";
        m.enabled = true;
        raw_mono::LinearGradientParams lg;
        lg.x0 = 0.0f; lg.y0 = 0.0f;
        lg.x1 = 1.0f; lg.y1 = 1.0f;
        lg.feather = 1.0f;  // broad feather = covers whole image
        m.shapes.push_back(raw_mono::Shape{lg});
        m.adjustments.ev_offset = 0.04f;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }

    // Now compute result with all three masks
    raw_mono::MonoImage out_three;
    out_three.width = W; out_three.height = H;
    out_three.white_level = scene.white_level;
    out_three.data.resize(W * H);
    raw_mono::apply_display_chain_masked(scene, out_three, dp, masks);

    // Global reference
    raw_mono::MonoImage global_only = scene;
    raw_mono::apply_display_chain(global_only, dp);

    int m1x = W / 4, m1y = H / 2;  // center of radial mask 01
    int m2x = 3 * W / 4, m2y = H / 2;  // center of radial mask 02

    float two_m1 = out_two.data[m1y * W + m1x];
    float three_m1 = out_three.data[m1y * W + m1x];
    float global_val = global_only.data[m1y * W + m1x];

    float two_m2 = out_two.data[m2y * W + m2x];
    float three_m2 = out_three.data[m2y * W + m2x];

    // Mask 01 should still be significantly darker than global with 3 masks
    ASSERT(three_m1 < global_val - 0.05f);

    // The darkening from mask 01 should be mostly preserved (tiny EV=0.04
    // from mask 03 should NOT significantly undo the -2.5 EV darkening)
    // Allow some tolerance for the tiny 0.04 EV adjustment
    float m1_change = std::fabs(three_m1 - two_m1);
    ASSERT(m1_change < 0.05f);  // should change by at most a tiny amount

    // Mask 02 should still be significantly brighter than global
    ASSERT(three_m2 > global_val + 0.01f);

    // Same check: brightening should be mostly preserved
    float m2_change = std::fabs(three_m2 - two_m2);
    ASSERT(m2_change < 0.05f);
}

// Every tone slider of a mask must reach the export. A mask that covers the
// whole image has to give the same result as the same setting made globally.
static void test_mask_tonal_shift_matches_global()
{
    const int W = 64, H = 16;
    auto scene = make_scene(W, H, 0.0f);
    for (int i = 0; i < W * H; ++i)
        scene.data[i] = static_cast<float>(i % W) / (W - 1);
    auto dp = make_dp();

    raw_mono::MaskList masks;
    raw_mono::Mask m;
    m.name = "Mask 01";
    raw_mono::RadialGradientParams rg;
    rg.radius = 2.0f;  // covers everything
    rg.feather = 0.0f;
    m.shapes.push_back(raw_mono::Shape{rg});
    m.adjustments.tonal_shift = -0.6f;
    masks.masks.push_back(std::move(m));

    raw_mono::MonoImage neutral = scene, expected = scene;
    raw_mono::apply_display_chain(neutral, dp);
    auto dp_global = dp;
    dp_global.user.tonal_shift = -0.6f;
    raw_mono::apply_display_chain(expected, dp_global);

    raw_mono::MonoImage mono;
    raw_mono::apply_display_chain_masked(scene, mono, dp, masks);
    raw_mono::RgbImage rgb =
        raw_mono::apply_display_chain_masked_rgb(scene, dp, masks);

    float effect = 0.0f;
    for (int i = 0; i < W * H; ++i) {
        effect = std::max(effect, std::fabs(expected.data[i] - neutral.data[i]));
        ASSERT_NEAR(mono.data[i], expected.data[i], 1e-5f);
        ASSERT_NEAR(rgb.data[i * 3], expected.data[i], 1e-5f);
    }
    ASSERT(effect > 0.02f);
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_mask_composite:\n");

    RUN_TEST(test_single_mask_ev_offset);
    RUN_TEST(test_two_masks_both_applied);
    RUN_TEST(test_second_mask_activation_preserves_first);
    RUN_TEST(test_broad_mask_does_not_override_earlier_masks);
    RUN_TEST(test_mask_tonal_shift_matches_global);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
