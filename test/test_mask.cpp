#include <cmath>
#include <cstdio>
#include <memory>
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

// ── Brush ───────────────────────────────────────────────────────────────

static raw_mono::BrushStrokePtr make_stroke(std::vector<raw_mono::BrushPoint> pts,
                                            float size, float softness,
                                            float strength = 1.0f, bool erase = false)
{
    auto s = std::make_shared<raw_mono::BrushStroke>();
    s->points = std::move(pts);
    s->size = size;
    s->softness = softness;
    s->strength = strength;
    s->erase = erase;
    return s;
}

static raw_mono::Mask brush_mask(std::vector<raw_mono::BrushStrokePtr> strokes)
{
    raw_mono::Mask m;
    m.shapes.push_back(raw_mono::Shape{raw_mono::BrushParams{std::move(strokes)}});
    return m;
}

static void test_brush_profile()
{
    const int W = 400, H = 300;  // diagonal 500
    // Horizontal line through the middle: radius 50 px, solid core 25 px
    auto m = brush_mask({make_stroke({{0.25f, 0.5f}, {0.75f, 0.5f}}, 0.1f, 0.5f, 0.8f)});
    raw_mono::generate_mask_alpha(m, W, H);
    auto at = [&](int x, int y) { return m.alpha[y * W + x]; };
    ASSERT_NEAR(at(200, 150), 0.8f, 1e-5f);
    ASSERT_NEAR(at(200, 173), 0.8f, 1e-5f);
    ASSERT_NEAR(at(200, 187), 0.4f, 0.02f);   // halfway through the falloff
    ASSERT_NEAR(at(200, 201), 0.0f, 1e-5f);
    ASSERT_NEAR(at(200, 187), at(200, 112), 1e-4f);
    ASSERT(at(52, 150) > 0.0f && at(48, 150) == 0.0f);  // round end
}

static void test_brush_build_up_and_erase()
{
    const int W = 200, H = 200, C = 100 * W + 100;
    auto dab = [](float strength, bool erase) {
        return make_stroke({{0.5f, 0.5f}}, 0.2f, 0.5f, strength, erase);
    };
    auto value = [&](std::vector<raw_mono::BrushStrokePtr> s) {
        auto m = brush_mask(std::move(s));
        raw_mono::generate_mask_alpha(m, W, H);
        return m.alpha[C];
    };
    ASSERT_NEAR(value({dab(0.5f, false)}), 0.5f, 1e-5f);
    ASSERT_NEAR(value({dab(0.5f, false), dab(0.5f, false)}), 0.75f, 1e-5f);
    ASSERT_NEAR(value({dab(1.0f, false), dab(0.4f, true)}), 0.6f, 1e-5f);
    ASSERT_NEAR(value({dab(1.0f, true), dab(0.5f, false)}), 0.5f, 1e-5f);
    ASSERT_NEAR(value({}), 0.0f, 0.0f);
    // Back and forth within one stroke does not build up
    ASSERT_NEAR(value({make_stroke({{0.4f, 0.5f}, {0.6f, 0.5f}, {0.4f, 0.5f}},
                                   0.2f, 0.5f, 0.5f)}), 0.5f, 1e-5f);
}

// Export, preview and a zoomed-in part of the photo must agree.
static void test_brush_does_not_depend_on_grid_size()
{
    const int W = 1200, H = 800, K = 4;
    std::vector<float> scene(W * H, 0.3f);
    raw_mono::SceneRef ref{scene.data(), W, H, 1.0f};
    const auto full0 = brush_mask({
        make_stroke({{0.2f, 0.3f}, {0.5f, 0.45f}, {0.8f, 0.3f}}, 0.1f, 0.8f),
        make_stroke({{0.6f, 0.2f}, {0.6f, 0.9f}}, 0.06f, 0.7f, 0.6f),
        make_stroke({{0.4f, 0.4f}, {0.7f, 0.5f}}, 0.05f, 1.0f, 0.9f, true)});
    raw_mono::Mask full = full0, small = full0, region = full0;
    raw_mono::generate_mask_alpha(full, W, H, &ref);
    raw_mono::generate_mask_alpha(small, W / K, H / K, &ref);

    // A cell of the small grid covers K x K pixels; its centre lies between four
    auto centre = [&](int x, int y) {
        return 0.25f * (full.alpha[(y - 1) * W + x - 1] + full.alpha[(y - 1) * W + x]
                      + full.alpha[y * W + x - 1] + full.alpha[y * W + x]);
    };
    float worst = 0.0f;
    int soft = 0;
    for (int y = 0; y < H / K; ++y)
        for (int x = 0; x < W / K; ++x) {
            const float a = centre(x * K + K / 2, y * K + K / 2);
            soft += a > 0.1f && a < 0.9f;
            worst = std::max(worst, std::fabs(a - small.alpha[y * (W / K) + x]));
        }
    ASSERT(soft > 2000);
    ASSERT(worst < 0.01f);

    const int X0 = 500, Y0 = 200, SW = 500, SH = 400;
    std::vector<float> part((SW / 2) * (SH / 2), 0.3f);
    raw_mono::SceneRef part_ref{part.data(), SW / 2, SH / 2, 1.0f};
    raw_mono::AlphaViewportInfo vp{W, H, X0, Y0, SW, SH};
    auto check_region = [&] {
        raw_mono::generate_mask_alpha(region, SW / 2, SH / 2, &part_ref, &vp);
        float w = 0.0f;
        for (int y = 0; y < SH / 2; ++y)
            for (int x = 0; x < SW / 2; ++x)
                w = std::max(w, std::fabs(region.alpha[y * (SW / 2) + x]
                    - centre(vp.viewport_x0 + 2 * x + 1, vp.viewport_y0 + 2 * y + 1)));
        return w;
    };
    ASSERT(check_region() < 0.01f);
    // Panning keeps the grid size, but the cached mask is of another part
    vp.viewport_x0 = 300;
    ASSERT(check_region() < 0.01f);
}

// A hard edge keeps its area on a coarse grid
static void test_brush_hard_edge_area()
{
    std::vector<float> scene(1200 * 800, 0.3f);
    raw_mono::SceneRef ref{scene.data(), 1200, 800, 1.0f};
    float area[2];
    const int scale[2] = {1, 8};
    for (int i = 0; i < 2; ++i) {
        auto m = brush_mask({make_stroke({{0.3f, 0.4f}, {0.7f, 0.6f}}, 0.03f, 0.0f)});
        raw_mono::generate_mask_alpha(m, 1200 / scale[i], 800 / scale[i], &ref);
        area[i] = 0.0f;
        for (float a : m.alpha) area[i] += a * scale[i] * scale[i];
    }
    ASSERT(std::fabs(area[0] / area[1] - 1.0f) < 0.02f);
}

// Painting reuses the earlier strokes; the result must be as from scratch.
static void test_brush_cache_matches_fresh()
{
    const int W = 300, H = 200;
    std::vector<raw_mono::BrushStrokePtr> strokes;
    auto m = brush_mask({});
    auto check = [&] {
        m.shapes[0].params = raw_mono::BrushParams{strokes};
        m.alpha_dirty = true;
        raw_mono::generate_mask_alpha(m, W, H);
        auto fresh = brush_mask(strokes);
        raw_mono::generate_mask_alpha(fresh, W, H);
        ASSERT(m.alpha == fresh.alpha);
    };
    for (int i = 0; i < 6; ++i) {
        const float x = 0.1f + 0.12f * i;
        strokes.push_back(make_stroke({{x, 0.3f}}, 0.1f, 0.6f, 0.7f, i % 3 == 2));
        check();
        strokes.back() = make_stroke({{x, 0.3f}, {0.5f, 0.8f}}, 0.1f, 0.6f, 0.7f, i % 3 == 2);
        check();  // the same stroke, longer
    }
    strokes.pop_back(); strokes.pop_back();   // undo
    check();
    strokes[1] = make_stroke({{0.9f, 0.9f}}, 0.2f, 0.5f);
    check();
    strokes.clear();
    check();
}

static void test_simplify_stroke()
{
    std::vector<raw_mono::BrushPoint> line, arc;
    for (int i = 0; i <= 100; ++i) {
        line.push_back({0.1f + 0.008f * i, 0.5f});
        arc.push_back({0.5f + 0.3f * std::cos(0.03f * i), 0.5f + 0.3f * std::sin(0.03f * i)});
    }
    ASSERT(raw_mono::simplify_stroke(line, 1000, 1000, 0.5f).size() == 2);
    const auto s = raw_mono::simplify_stroke(arc, 1000, 1000, 0.5f);
    ASSERT(s.size() > 5 && s.size() < 40);
    for (const auto& p : arc) {   // no point is further away than the tolerance
        float best = 1e9f;
        for (size_t i = 0; i + 1 < s.size(); ++i) {
            const float dx = s[i + 1].x - s[i].x, dy = s[i + 1].y - s[i].y;
            const float t = std::fmin(1.0f, std::fmax(0.0f,
                ((p.x - s[i].x) * dx + (p.y - s[i].y) * dy) / (dx * dx + dy * dy)));
            best = std::fmin(best, std::hypot(p.x - s[i].x - t * dx, p.y - s[i].y - t * dy));
        }
        ASSERT(best * 1000.0f < 0.51f);
    }
}

// "Strokes, but only inside the sky, except here"
static void test_modes_per_shape()
{
    const int W = 200, H = 200;
    auto m = brush_mask({make_stroke({{0.0f, 0.5f}, {1.0f, 0.5f}}, 0.1f, 0.0f)});
    raw_mono::PathParams left;   // left half
    left.closed = true;
    left.vertices = {{-0.1f, -0.1f, true}, {0.5f, -0.1f, true},
                     {0.5f, 1.1f, true}, {-0.1f, 1.1f, true}};
    m.shapes.push_back({left, raw_mono::CombineMode::Intersect});
    raw_mono::RadialGradientParams hole{0.2f, 0.5f, 0.03f, 0.0f};
    m.shapes.push_back({hole, raw_mono::CombineMode::Subtract});
    auto at = [&](float x, float y) {
        m.alpha_dirty = true;
        raw_mono::generate_mask_alpha(m, W, H);
        return m.alpha[static_cast<int>(y * H) * W + static_cast<int>(x * W)];
    };
    ASSERT_NEAR(at(0.4f, 0.5f), 1.0f, 1e-4f);
    ASSERT_NEAR(at(0.8f, 0.5f), 0.0f, 1e-4f);  // outside the path
    ASSERT_NEAR(at(0.2f, 0.5f), 0.0f, 1e-4f);  // the hole
    ASSERT_NEAR(at(0.4f, 0.1f), 0.0f, 1e-4f);  // no stroke there
    m.shapes[1].inverted = true;               // now the right half
    ASSERT_NEAR(at(0.4f, 0.5f), 0.0f, 1e-4f);
    ASSERT_NEAR(at(0.8f, 0.5f), 1.0f, 1e-4f);
    m.inverted = true;                         // flips the final result
    ASSERT_NEAR(at(0.4f, 0.5f), 1.0f, 1e-4f);
    ASSERT_NEAR(at(0.8f, 0.5f), 0.0f, 1e-4f);
}

// =========================================================================
// Main
// =========================================================================

// A mask made on the photo before geometry, with the geometry given (preview),
// is the mask made on the warped photo (export).
static void test_mask_on_warped_photo()
{
    using namespace raw_mono;
    const int w = 300, h = 200;
    MonoImage img;
    img.width = w; img.height = h; img.white_level = 1.0f;
    img.data.assign(w * h, 0.05f);
    for (int y = 60; y < 150; ++y)          // a bright box, off centre
        for (int x = 170; x < 260; ++x) img.data[y * w + x] = 0.6f;
    GeometryParams g;
    g.rotation = 8.0f; g.perspective_v = 50.0f;
    MonoImage warped = img;
    apply_geometry(warped, g);

    const SceneRef before{img.data.data(), w, h, 1.0f, g};
    const SceneRef after{warped.data.data(), w, h, 1.0f};
    const SceneRef ignored{img.data.data(), w, h, 1.0f};

    Mask lum;
    LuminanceSelectionParams p;
    p.sample_x = 0.72f; p.sample_y = 0.5f; p.target = 0.6f;
    lum.shapes.push_back(Shape{p});
    Mask feathered;
    feathered.shapes.push_back(Shape{RadialGradientParams{0.6f, 0.4f, 0.15f, 0.1f}});
    feathered.feathering = 15.0f;
    ASSERT(uses_photo(lum) && uses_photo(feathered));
    ASSERT(!uses_photo(Mask{}));

    for (Mask m : {lum, feathered})
        for (int gw : {300, 120}) {
            Mask a = m, b = m, c = m;
            generate_mask_alpha(a, gw, gw * 2 / 3, &before);
            generate_mask_alpha(b, gw, gw * 2 / 3, &after);
            generate_mask_alpha(c, gw, gw * 2 / 3, &ignored);
            ASSERT(a.alpha == b.alpha);
            ASSERT(a.alpha != c.alpha);     // the geometry matters here
        }
}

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
    RUN_TEST(test_brush_profile);
    RUN_TEST(test_brush_build_up_and_erase);
    RUN_TEST(test_brush_does_not_depend_on_grid_size);
    RUN_TEST(test_brush_hard_edge_area);
    RUN_TEST(test_brush_cache_matches_fresh);
    RUN_TEST(test_simplify_stroke);
    RUN_TEST(test_modes_per_shape);
    RUN_TEST(test_mask_on_warped_photo);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
