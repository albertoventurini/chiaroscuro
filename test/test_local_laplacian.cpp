#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/local_laplacian.h"
#include "pyramid.h"

// ── Test helpers ─────────────────────────────────────────────────────────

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

#define ASSERT_NEAR(a, b, tol)                                                \
    do {                                                                      \
        float _a = (a), _b = (b), _t = (tol);                                \
        if (std::fabs(_a - _b) > _t) {                                        \
            char _msg[256];                                                   \
            std::snprintf(_msg, sizeof(_msg),                                 \
                "ASSERT_NEAR failed: |%.8f - %.8f| = %.8f > %.8f",           \
                _a, _b, std::fabs(_a - _b), _t);                             \
            throw std::runtime_error(_msg);                                   \
        }                                                                     \
    } while (0)

// ── Test 1: Pyramid round-trip ──────────────────────────────────────────

void test_pyramid_roundtrip()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;
    std::vector<float> img(w * h);

    // Create a gradient image with some texture
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img[y * w + x] = (static_cast<float>(x) / w) * wl * 0.8f
                           + std::sin(x * 0.5f) * wl * 0.02f
                           + std::sin(y * 0.3f) * wl * 0.01f;

    int levels = raw_mono::auto_levels(w, h);
    ASSERT(levels >= 1);

    auto lap = raw_mono::build_laplacian_pyramid(img.data(), w, h, levels);
    ASSERT(static_cast<int>(lap.levels.size()) == levels + 1);
    ASSERT(lap.widths[0] == w);
    ASSERT(lap.heights[0] == h);

    std::vector<float> reconstructed(w * h);
    raw_mono::reconstruct_from_laplacian(lap, reconstructed.data());

    float max_err = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_err = std::max(max_err, std::abs(img[i] - reconstructed[i]));

    // Tolerance: 1e-5 * white_level
    float tol = 1e-5f * wl;
    if (max_err > tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Pyramid round-trip max_error=%.8f > tol=%.8f", max_err, tol);
        throw std::runtime_error(msg);
    }
}

// ── Test 2: Identity (alpha=1.0) ────────────────────────────────────────

void test_identity()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    // Create test image with varying content
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = (static_cast<float>(x + y) / (w + h)) * wl * 0.9f
                                + std::sin(x * 0.8f) * wl * 0.03f;

    // Save copy of original
    std::vector<float> original = img.data;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 1.0f;
    params.sigma_r = 0.2f;
    params.num_samples = 20;

    raw_mono::local_laplacian_enhance(img, params);

    // Should be a no-op (early exit)
    float max_err = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_err = std::max(max_err, std::abs(img.data[i] - original[i]));

    // Exact match since alpha=1.0 triggers early exit
    if (max_err > 0.0f) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Identity max_error=%.8f > 0 (should be exact no-op)", max_err);
        throw std::runtime_error(msg);
    }
}

// ── Test 3: Enhancement increases texture contrast ──────────────────────

void test_enhancement()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    // Step edge at x=32, with low-amplitude sinusoidal texture
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float base = (x < 32) ? 0.2f * wl : 0.8f * wl;
            float texture = std::sin(x * 1.0f) * 0.02f * wl;
            img.data[y * w + x] = base + texture;
        }
    }

    // Measure original texture variance in a 16x16 ROI on left side (away from edge)
    auto local_variance = [&](const std::vector<float>& data, int x0, int y0, int sz) {
        float sum = 0.0f, sum2 = 0.0f;
        int n = 0;
        for (int y = y0; y < y0 + sz && y < h; ++y) {
            for (int x = x0; x < x0 + sz && x < w; ++x) {
                float v = data[y * w + x];
                sum += v;
                sum2 += v * v;
                ++n;
            }
        }
        float mean = sum / n;
        return sum2 / n - mean * mean;
    };

    float var_before = local_variance(img.data, 4, 4, 16);

    raw_mono::LocalLaplacianParams params;
    params.alpha = 0.5f;
    params.sigma_r = 0.2f;
    params.num_samples = 40;

    raw_mono::local_laplacian_enhance(img, params);

    float var_after = local_variance(img.data, 4, 4, 16);

    // Texture contrast should increase
    ASSERT(var_after > var_before);

    // No halos: pixels near edge should not exceed edge values
    // Check within 4px of edge (x=28..35)
    float dark_side = 0.2f * wl;
    float bright_side = 0.8f * wl;
    float halo_tol = 0.01f * wl;
    for (int y = 0; y < h; ++y) {
        for (int x = 28; x < 32; ++x) {
            // Dark side near edge: should not go much above dark_side base
            // (allow for texture amplitude)
            float v = img.data[y * w + x];
            ASSERT(v < dark_side + 0.05f * wl);
        }
        for (int x = 32; x < 36; ++x) {
            float v = img.data[y * w + x];
            ASSERT(v > bright_side - 0.05f * wl);
        }
    }
}

// ── Test 4: No-halo guarantee with strong enhancement ───────────────────

void test_no_halo()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    // Sharp step edge: left = 0, right = white_level
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = (x < 32) ? 0.0f : wl;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 0.25f;  // strong enhancement
    params.sigma_r = 0.2f;
    params.num_samples = 40;

    raw_mono::local_laplacian_enhance(img, params);

    // Dark side (x < 28): should remain near 0
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < 28; ++x) {
            float v = img.data[y * w + x];
            if (v > 0.01f * wl) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                    "Halo on dark side: pixel(%d,%d)=%.1f > %.1f",
                    x, y, v, 0.01f * wl);
                throw std::runtime_error(msg);
            }
        }
    }

    // Bright side (x > 35): should remain near white_level
    for (int y = 0; y < h; ++y) {
        for (int x = 36; x < w; ++x) {
            float v = img.data[y * w + x];
            if (v < 0.99f * wl) {
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                    "Halo on bright side: pixel(%d,%d)=%.1f < %.1f",
                    x, y, v, 0.99f * wl);
                throw std::runtime_error(msg);
            }
        }
    }
}

// ── Test 5: Auto levels computation ─────────────────────────────────────

void test_auto_levels()
{
    // 4640x3472: log2(3472) - 3 ≈ 8.8 → 8
    ASSERT(raw_mono::auto_levels(4640, 3472) == 8);

    // 64x64: log2(64) - 3 = 3
    ASSERT(raw_mono::auto_levels(64, 64) == 3);

    // 16x16: log2(16) - 3 = 1
    ASSERT(raw_mono::auto_levels(16, 16) == 1);

    // Very small: at least 1
    ASSERT(raw_mono::auto_levels(4, 4) >= 1);
}

// ── Test 6: Downsample/upsample dimensions ──────────────────────────────

void test_downsample_upsample_dims()
{
    const int w = 63, h = 47;  // odd dimensions
    std::vector<float> img(w * h, 0.5f);

    int dw = (w + 1) / 2;
    int dh = (h + 1) / 2;
    std::vector<float> down(dw * dh);
    raw_mono::downsample_2x(img.data(), down.data(), w, h, dw, dh);

    ASSERT(dw == 32);
    ASSERT(dh == 24);

    // Upsample back to original dimensions
    std::vector<float> up(w * h);
    raw_mono::upsample_2x(down.data(), up.data(), dw, dh, w, h);

    // Constant image should stay constant (approximately)
    float max_err = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_err = std::max(max_err, std::abs(up[i] - 0.5f));

    ASSERT(max_err < 0.01f);
}

// ── Test 7: Smoothing reduces detail ────────────────────────────────────

void test_smoothing()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    // Create textured image
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = 0.5f * wl + std::sin(x * 0.5f) * 0.1f * wl;

    // Measure variance before
    float sum = 0, sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    float mean = sum / (w * h);
    float var_before = sum2 / (w * h) - mean * mean;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 2.0f;  // smoothing
    params.sigma_r = 0.2f;
    params.num_samples = 30;

    raw_mono::local_laplacian_enhance(img, params);

    sum = 0; sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    mean = sum / (w * h);
    float var_after = sum2 / (w * h) - mean * mean;

    // Smoothing should reduce variance
    ASSERT(var_after < var_before);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_local_laplacian:\n");

    RUN_TEST(test_pyramid_roundtrip);
    RUN_TEST(test_identity);
    RUN_TEST(test_enhancement);
    RUN_TEST(test_no_halo);
    RUN_TEST(test_auto_levels);
    RUN_TEST(test_downsample_upsample_dims);
    RUN_TEST(test_smoothing);

    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
