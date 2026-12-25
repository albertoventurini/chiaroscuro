#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "mask.h"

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
// Tests
// =========================================================================

// Flat image at target luminance → flood fill covers entire image, alpha 1.0
static void test_luma_select_flat_image()
{
    const int W = 20, H = 20;
    float target = 0.5f;
    std::vector<float> scene(W * H, target);

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.5f;
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = 1.0f;
    params.feather_ev = 0.5f;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // Every pixel should be 1.0 (all same luminance as target)
    for (int i = 0; i < W * H; ++i)
        ASSERT_NEAR(alpha[i], 1.0f, 1e-6f);
}

// Two same-luminance regions separated by a bright barrier → only connected region selected
static void test_luma_select_disconnected()
{
    const int W = 20, H = 10;
    float target = 0.2f;
    float barrier = 0.95f;  // ~2.25 EV above target — well outside 1.5 EV range+feather
    std::vector<float> scene(W * H, target);

    // Vertical barrier at column 10
    for (int y = 0; y < H; ++y)
        scene[y * W + 10] = barrier;

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.25f;  // click in left half
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = 1.0f;
    params.feather_ev = 0.5f;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // Left side (columns 0-9) should be selected (alpha=1.0)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < 10; ++x)
            ASSERT_NEAR(alpha[y * W + x], 1.0f, 1e-6f);

    // Right side (columns 11-19) should NOT be selected (alpha=0.0)
    for (int y = 0; y < H; ++y)
        for (int x = 11; x < W; ++x)
            ASSERT_NEAR(alpha[y * W + x], 0.0f, 1e-6f);
}

// Feather zone produces alpha values between 0 and 1
static void test_luma_select_smoothstep()
{
    const int W = 30, H = 1;
    float target = 0.5f;
    std::vector<float> scene(W * H);

    // Create a gradient from target (left) to brighter (right)
    for (int x = 0; x < W; ++x) {
        // Range: 0.5 at x=0 to ~2.83 at x=29 (2.5 EV above target)
        float ev_offset = static_cast<float>(x) / (W - 1) * 2.5f;
        scene[x] = target * std::exp2(ev_offset);
    }

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.0f;
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = 0.5f;
    params.feather_ev = 1.0f;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // Near target (left side) should be 1.0
    ASSERT_NEAR(alpha[0], 1.0f, 1e-5f);

    // Find a pixel in the feather zone (between 0 and 1)
    bool found_feather = false;
    for (int x = 0; x < W; ++x) {
        if (alpha[x] > 0.01f && alpha[x] < 0.99f) {
            found_feather = true;
            break;
        }
    }
    ASSERT(found_feather);

    // Far right should be 0.0
    ASSERT_NEAR(alpha[W - 1], 0.0f, 1e-5f);
}

// Near-zero pixels don't produce NaN/inf
static void test_luma_select_zero_pixel()
{
    const int W = 10, H = 10;
    float target = 0.001f;
    std::vector<float> scene(W * H, target);
    // Set some pixels to zero
    scene[0] = 0.0f;
    scene[1] = -1e-10f;

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.5f;
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = 2.0f;
    params.feather_ev = 1.0f;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // No NaN or inf
    for (int i = 0; i < W * H; ++i) {
        ASSERT(!std::isnan(alpha[i]));
        ASSERT(!std::isinf(alpha[i]));
        ASSERT(alpha[i] >= 0.0f && alpha[i] <= 1.0f);
    }
}

// Within range_ev → 1.0, beyond range_ev+feather_ev → 0.0
static void test_luma_select_range_width()
{
    const int W = 50, H = 1;
    float target = 0.5f;
    float range_ev = 1.0f;
    float feather_ev = 0.5f;
    std::vector<float> scene(W * H);

    // Linear EV ramp: 0 to 4 EV above target
    for (int x = 0; x < W; ++x) {
        float ev = static_cast<float>(x) / (W - 1) * 4.0f;
        scene[x] = target * std::exp2(ev);
    }

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.0f;
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = range_ev;
    params.feather_ev = feather_ev;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // Pixels well within range should be 1.0
    // x=0 → 0 EV, definitely in range
    ASSERT_NEAR(alpha[0], 1.0f, 1e-5f);

    // Pixels at ~0.5 EV → in range (1.0)
    int x_half_ev = static_cast<int>(0.5f / 4.0f * (W - 1));
    ASSERT_NEAR(alpha[x_half_ev], 1.0f, 1e-5f);

    // Pixels beyond range+feather → 0.0
    // 2.0 EV → beyond 1.5 EV cutoff
    int x_far = static_cast<int>(2.0f / 4.0f * (W - 1));
    ASSERT_NEAR(alpha[x_far], 0.0f, 1e-5f);
}

// 8-connected fill: diagonal pixels should be included
static void test_luma_select_connectivity()
{
    const int W = 5, H = 5;
    float target = 0.3f;
    float barrier = 0.95f;  // far enough from target to block BFS
    std::vector<float> scene(W * H, barrier);

    // Create a diagonal path of target-luminance pixels
    // (0,0) → (1,1) → (2,2) → (3,3) → (4,4)
    for (int i = 0; i < 5; ++i)
        scene[i * W + i] = target;

    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.0f;
    params.sample_y = 0.0f;
    params.target = target;
    params.range_ev = 0.5f;
    params.feather_ev = 0.1f;

    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), W, H, params, &ref);

    // All diagonal pixels should be selected (8-connected reaches them)
    for (int i = 0; i < 5; ++i)
        ASSERT(alpha[i * W + i] > 0.5f);
}

// Alpha grid at different resolution from scene data
static void test_luma_select_rescale()
{
    const int SCENE_W = 100, SCENE_H = 100;
    const int ALPHA_W = 20, ALPHA_H = 20;
    float target = 0.4f;
    std::vector<float> scene(SCENE_W * SCENE_H, target);

    // Bright barrier in scene coords: rows 40-60, col 50
    for (int y = 40; y < 60; ++y)
        scene[y * SCENE_W + 50] = 0.95f;

    std::vector<float> alpha(ALPHA_W * ALPHA_H, 0.0f);

    raw_mono::LuminanceSelectionParams params;
    params.sample_x = 0.25f;  // left half
    params.sample_y = 0.5f;
    params.target = target;
    params.range_ev = 1.0f;
    params.feather_ev = 0.5f;

    raw_mono::SceneRef ref{scene.data(), SCENE_W, SCENE_H, 1.0f};
    raw_mono::generate_luminance_selection(alpha.data(), ALPHA_W, ALPHA_H, params, &ref);

    // Should have some non-zero alpha (BFS should work across resolutions)
    int nonzero = 0;
    for (int i = 0; i < ALPHA_W * ALPHA_H; ++i)
        if (alpha[i] > 0.0f) ++nonzero;
    ASSERT(nonzero > 0);

    // Left side of alpha grid should mostly be selected
    float left_avg = 0.0f;
    for (int y = 0; y < ALPHA_H; ++y)
        for (int x = 0; x < ALPHA_W / 2; ++x)
            left_avg += alpha[y * ALPHA_W + x];
    left_avg /= (ALPHA_H * ALPHA_W / 2);
    ASSERT(left_avg > 0.5f);
}

// =========================================================================
// Path mask tests
// =========================================================================

// Triangle (3 sharp vertices) → inside=1.0, outside=0.0
static void test_path_triangle_sharp()
{
    const int W = 100, H = 100;
    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::PathParams params;
    params.closed = true;
    params.vertices = {
        {0.5f, 0.1f, true},   // top center
        {0.1f, 0.9f, true},   // bottom left
        {0.9f, 0.9f, true}    // bottom right
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    // Center of triangle (0.5, 0.6) should be inside
    ASSERT_NEAR(alpha[60 * W + 50], 1.0f, 1e-6f);

    // Top-left corner (0.05, 0.05) should be outside
    ASSERT_NEAR(alpha[5 * W + 5], 0.0f, 1e-6f);

    // Bottom-right corner (0.95, 0.95) should be outside
    ASSERT_NEAR(alpha[95 * W + 95], 0.0f, 1e-6f);
}

// Square (4 sharp vertices)
static void test_path_square_sharp()
{
    const int W = 100, H = 100;
    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::PathParams params;
    params.closed = true;
    params.vertices = {
        {0.2f, 0.2f, true},
        {0.8f, 0.2f, true},
        {0.8f, 0.8f, true},
        {0.2f, 0.8f, true}
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    // Center should be inside
    ASSERT_NEAR(alpha[50 * W + 50], 1.0f, 1e-6f);

    // Inside near corners
    ASSERT_NEAR(alpha[25 * W + 25], 1.0f, 1e-6f);
    ASSERT_NEAR(alpha[75 * W + 75], 1.0f, 1e-6f);

    // Outside corners
    ASSERT_NEAR(alpha[5 * W + 5], 0.0f, 1e-6f);
    ASSERT_NEAR(alpha[95 * W + 95], 0.0f, 1e-6f);
}

// 4 smooth vertices at compass points → circle-ish, center inside, far corners outside
static void test_path_smooth_circle()
{
    const int W = 100, H = 100;
    std::vector<float> alpha(W * H, 0.0f);

    raw_mono::PathParams params;
    params.closed = true;
    params.vertices = {
        {0.5f, 0.15f, false},  // top
        {0.85f, 0.5f, false},  // right
        {0.5f, 0.85f, false},  // bottom
        {0.15f, 0.5f, false}   // left
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    // Center should be inside
    ASSERT_NEAR(alpha[50 * W + 50], 1.0f, 1e-6f);

    // Far corners should be outside
    ASSERT_NEAR(alpha[2 * W + 2], 0.0f, 1e-6f);
    ASSERT_NEAR(alpha[97 * W + 97], 0.0f, 1e-6f);
    ASSERT_NEAR(alpha[2 * W + 97], 0.0f, 1e-6f);
    ASSERT_NEAR(alpha[97 * W + 2], 0.0f, 1e-6f);
}

// Mixed sharp/smooth: sharp corners produce straight edges
static void test_path_mixed_sharp_smooth()
{
    const int W = 100, H = 100;
    std::vector<float> alpha(W * H, 0.0f);

    // Rectangle with two sharp corners (top) and two smooth corners (bottom)
    raw_mono::PathParams params;
    params.closed = true;
    params.vertices = {
        {0.2f, 0.2f, true},   // top-left sharp
        {0.8f, 0.2f, true},   // top-right sharp
        {0.8f, 0.8f, false},  // bottom-right smooth
        {0.2f, 0.8f, false}   // bottom-left smooth
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    // Center should be inside
    ASSERT_NEAR(alpha[50 * W + 50], 1.0f, 1e-6f);

    // Top edge mid-point at y=0.21 should be inside (straight edge)
    ASSERT_NEAR(alpha[21 * W + 50], 1.0f, 1e-6f);

    // Outside
    ASSERT_NEAR(alpha[5 * W + 5], 0.0f, 1e-6f);
}

// Incomplete path (closed=false) → all zeros
static void test_path_incomplete()
{
    const int W = 50, H = 50;
    std::vector<float> alpha(W * H, 0.5f);  // pre-fill to detect changes

    raw_mono::PathParams params;
    params.closed = false;
    params.vertices = {
        {0.2f, 0.2f, false},
        {0.8f, 0.2f, false},
        {0.5f, 0.8f, false}
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    for (int i = 0; i < W * H; ++i)
        ASSERT_NEAR(alpha[i], 0.0f, 1e-6f);
}

// Less than 3 vertices → all zeros
static void test_path_too_few_vertices()
{
    const int W = 50, H = 50;
    std::vector<float> alpha(W * H, 0.5f);

    raw_mono::PathParams params;
    params.closed = true;
    params.vertices = {
        {0.3f, 0.3f, false},
        {0.7f, 0.7f, false}
    };

    raw_mono::generate_path(alpha.data(), W, H, params);

    for (int i = 0; i < W * H; ++i)
        ASSERT_NEAR(alpha[i], 0.0f, 1e-6f);
}

// Blur and feathering are given in pixels of the full image, so a mask made
// on a smaller grid (the preview) must look like the full-size one (export).
static void test_soft_edges_do_not_depend_on_grid_size()
{
    const int W = 1200, H = 800, K = 4;
    // Two tones with a soft vertical border, for the guided filter to follow
    std::vector<float> scene(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            scene[y * W + x] = 0.2f + 0.5f / (1.0f + std::exp(-(x - 780) / 12.0f));
    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};

    for (int which = 0; which < 2; ++which) {
        raw_mono::Mask full;
        raw_mono::RadialGradientParams rg;  // centred, radius 361 px
        rg.feather = 0.0f;
        full.shapes.push_back(raw_mono::Shape{rg});
        (which == 0 ? full.blur : full.feathering) = 40.0f;
        raw_mono::Mask small = full, region = full;

        raw_mono::generate_mask_alpha(full, W, H, &ref);
        raw_mono::generate_mask_alpha(small, W / K, H / K, &ref);

        float worst = 0.0f;
        int soft = 0;
        for (int y = 0; y < H / K; ++y)
            for (int x = 0; x < W / K; ++x) {
                float a = full.alpha[y * K * W + x * K];
                soft += a > 0.1f && a < 0.9f;
                worst = std::max(worst, std::fabs(a - small.alpha[y * (W / K) + x]));
            }
        ASSERT(soft > 500);
        ASSERT(worst < 0.1f);

        // A zoomed-in part of the photo, shown at half size
        const int X0 = 600, Y0 = 200, SW = 500, SH = 400;
        std::vector<float> part((SW / 2) * (SH / 2));
        for (int y = 0; y < SH / 2; ++y)
            for (int x = 0; x < SW / 2; ++x)
                part[y * (SW / 2) + x] = scene[(Y0 + 2 * y) * W + X0 + 2 * x];
        raw_mono::SceneRef part_ref{part.data(), SW / 2, SH / 2, 1.0f};
        raw_mono::AlphaViewportInfo vp{W, H, X0, Y0, SW, SH};
        raw_mono::generate_mask_alpha(region, SW / 2, SH / 2, &part_ref, &vp);
        worst = 0.0f;
        for (int y = 60; y < SH / 2 - 60; ++y)  // away from the cut edges
            for (int x = 60; x < SW / 2 - 60; ++x)
                worst = std::max(worst, std::fabs(region.alpha[y * (SW / 2) + x]
                    - full.alpha[(Y0 + 2 * y) * W + X0 + 2 * x]));
        ASSERT(worst < 0.1f);
    }
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_mask:\n");

    RUN_TEST(test_luma_select_flat_image);
    RUN_TEST(test_luma_select_disconnected);
    RUN_TEST(test_luma_select_smoothstep);
    RUN_TEST(test_luma_select_zero_pixel);
    RUN_TEST(test_luma_select_range_width);
    RUN_TEST(test_luma_select_connectivity);
    RUN_TEST(test_luma_select_rescale);
    RUN_TEST(test_path_triangle_sharp);
    RUN_TEST(test_path_square_sharp);
    RUN_TEST(test_path_smooth_circle);
    RUN_TEST(test_path_mixed_sharp_smooth);
    RUN_TEST(test_path_incomplete);
    RUN_TEST(test_path_too_few_vertices);
    RUN_TEST(test_soft_edges_do_not_depend_on_grid_size);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
