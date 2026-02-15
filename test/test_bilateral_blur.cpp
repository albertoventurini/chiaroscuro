#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "raw_mono/bilateral_blur.h"
#include "raw_mono/gaussian_blur.h"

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
        if (std::abs(_a - _b) > _t)                                           \
            throw std::runtime_error(                                         \
                "assertion failed: |" #a " - " #b "| = "                      \
                + std::to_string(std::abs(_a - _b))                           \
                + " > " + std::to_string(_t));                                \
    } while (0)

// ── Tests ────────────────────────────────────────────────────────────────

// Uniform image: output should equal input (normalisation check)
static void test_uniform_passthrough()
{
    const int w = 16, h = 16;
    std::vector<float> src(w * h, 0.5f);
    std::vector<float> guide(w * h, 1000.0f);  // uniform guide
    std::vector<float> dst(w * h, 0.0f);

    raw_mono::bilateral_blur(src.data(), dst.data(), guide.data(),
                             w, h, 1.0f, 100.0f);

    for (int i = 0; i < w * h; ++i)
        ASSERT_NEAR(dst[i], 0.5f, 1e-5f);
}

// When sigma_r <= 0, should fall back to Gaussian blur
static void test_gaussian_fallback()
{
    const int w = 32, h = 32;
    std::vector<float> src(w * h);
    std::vector<float> guide(w * h, 500.0f);
    std::vector<float> dst_bi(w * h);
    std::vector<float> dst_gauss(w * h);

    // Create a pattern with some variation
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            src[y * w + x] = 0.5f + 0.3f * std::sin(x * 0.5f) * std::cos(y * 0.5f);

    float sigma = 1.5f;

    // bilateral with sigma_r=0 should equal gaussian
    raw_mono::bilateral_blur(src.data(), dst_bi.data(), guide.data(),
                             w, h, sigma, 0.0f);
    raw_mono::gaussian_blur(src.data(), dst_gauss.data(), w, h, sigma);

    for (int i = 0; i < w * h; ++i)
        ASSERT_NEAR(dst_bi[i], dst_gauss[i], 1e-5f);
}

// Edge preservation: a perturbation on one side of a step edge
// should not leak to the other side.
static void test_edge_preservation()
{
    const int w = 32, h = 32;
    const float lo = 100.0f, hi = 900.0f;
    std::vector<float> guide(w * h);
    std::vector<float> src(w * h, 1.0f);  // ratio image, mostly 1.0
    std::vector<float> dst(w * h);

    // Guide: left half dark, right half bright (step edge at x=16)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            guide[y * w + x] = (x < w / 2) ? lo : hi;

    // Perturb src on the right side only
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            src[y * w + x] = 1.5f;

    float sigma_d = 2.0f;
    float sigma_r = 50.0f;  // tight range sigma vs 800-unit edge

    raw_mono::bilateral_blur(src.data(), dst.data(), guide.data(),
                             w, h, sigma_d, sigma_r);

    // Interior left-side pixels (far from edge) should remain ~1.0
    float max_leak = 0.0f;
    for (int y = 4; y < h - 4; ++y) {
        for (int x = 0; x < w / 2 - 6; ++x) {  // well away from edge
            float leak = std::abs(dst[y * w + x] - 1.0f);
            max_leak = std::max(max_leak, leak);
        }
    }
    // With Gaussian, leak would be significant (~0.2+); bilateral should block it
    ASSERT(max_leak < 0.01f);

    // Right-side interior should still be close to 1.5
    float min_right = 2.0f;
    for (int y = 4; y < h - 4; ++y) {
        for (int x = w / 2 + 6; x < w - 4; ++x) {
            min_right = std::min(min_right, dst[y * w + x]);
        }
    }
    ASSERT(min_right > 1.4f);
}

// Verify that bilateral doesn't over-smooth: on a uniform guide,
// bilateral should behave like Gaussian
static void test_uniform_guide_equals_gaussian()
{
    const int w = 24, h = 24;
    std::vector<float> src(w * h);
    std::vector<float> guide(w * h, 500.0f);  // uniform
    std::vector<float> dst_bi(w * h);
    std::vector<float> dst_gauss(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            src[y * w + x] = 1.0f + 0.2f * ((x + y) % 3);

    float sigma_d = 1.0f;
    float sigma_r = 100.0f;  // very wide range = no edge selectivity

    raw_mono::bilateral_blur(src.data(), dst_bi.data(), guide.data(),
                             w, h, sigma_d, sigma_r);
    raw_mono::gaussian_blur(src.data(), dst_gauss.data(), w, h, sigma_d);

    float max_diff = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_diff = std::max(max_diff, std::abs(dst_bi[i] - dst_gauss[i]));

    // With uniform guide and very large sigma_r, range weights are ~1
    // so result should be very close to Gaussian
    ASSERT(max_diff < 1e-4f);
}

// Halo suppression: simulate RL scenario.
// Create step-edge image, run one RL-style ratio+blur cycle.
// Bilateral adjoint should produce less overshoot than Gaussian.
static void test_halo_suppression()
{
    const int w = 64, h = 64;
    const float lo = 200.0f, hi = 800.0f;

    // "Observed" step edge image
    std::vector<float> observed(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            observed[y * w + x] = (x < w / 2) ? lo : hi;

    // Start estimate = slightly blurred observed (simulates PSF)
    std::vector<float> estimate(observed);
    std::vector<float> blurred(w * h);
    std::vector<float> ratio(w * h);
    std::vector<float> correction(w * h);
    std::vector<float> tmp(w * h);

    float sigma = 1.5f;

    // Blur the estimate to simulate convolution with PSF
    raw_mono::gaussian_blur(estimate.data(), blurred.data(), w, h, sigma);
    // Copy blurred as our starting estimate
    std::copy(blurred.begin(), blurred.end(), estimate.begin());

    // RL iteration with Gaussian adjoint
    std::vector<float> est_gauss(estimate);
    raw_mono::gaussian_blur(est_gauss.data(), blurred.data(), w, h, sigma);
    for (int i = 0; i < w * h; ++i)
        ratio[i] = observed[i] / (blurred[i] + 1e-10f);
    raw_mono::gaussian_blur(ratio.data(), correction.data(), w, h, sigma, tmp.data());
    for (int i = 0; i < w * h; ++i)
        est_gauss[i] = std::clamp(est_gauss[i] * correction[i], 0.0f, 1000.0f);

    // RL iteration with bilateral adjoint
    std::vector<float> est_bilat(estimate);
    raw_mono::gaussian_blur(est_bilat.data(), blurred.data(), w, h, sigma);
    for (int i = 0; i < w * h; ++i)
        ratio[i] = observed[i] / (blurred[i] + 1e-10f);
    raw_mono::bilateral_blur(ratio.data(), correction.data(), est_bilat.data(),
                             w, h, sigma, 50.0f);
    for (int i = 0; i < w * h; ++i)
        est_bilat[i] = std::clamp(est_bilat[i] * correction[i], 0.0f, 1000.0f);

    // Measure overshoot on the bright side near the edge (x = w/2 + 1..4)
    float max_overshoot_gauss = 0.0f;
    float max_overshoot_bilat = 0.0f;
    for (int y = 8; y < h - 8; ++y) {
        for (int x = w / 2; x < w / 2 + 5; ++x) {
            float og = est_gauss[y * w + x] - hi;
            float ob = est_bilat[y * w + x] - hi;
            max_overshoot_gauss = std::max(max_overshoot_gauss, og);
            max_overshoot_bilat = std::max(max_overshoot_bilat, ob);
        }
    }

    // Bilateral should have less overshoot than Gaussian
    ASSERT(max_overshoot_bilat < max_overshoot_gauss);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_bilateral_blur:\n");

    RUN_TEST(test_uniform_passthrough);
    RUN_TEST(test_gaussian_fallback);
    RUN_TEST(test_edge_preservation);
    RUN_TEST(test_uniform_guide_equals_gaussian);
    RUN_TEST(test_halo_suppression);

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
