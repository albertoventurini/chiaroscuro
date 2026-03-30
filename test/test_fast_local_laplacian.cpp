#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/local_laplacian.h"
#include "raw_mono/fast_local_laplacian.h"
#include "raw_mono/fourier_local_laplacian.h"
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

// ── Helpers ──────────────────────────────────────────────────────────────

static float compute_psnr(const float* a, const float* b, size_t n, float peak)
{
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = a[i] - b[i];
        mse += d * d;
    }
    mse /= n;
    if (mse < 1e-20) return 999.0f;
    return static_cast<float>(10.0 * std::log10(static_cast<double>(peak) * peak / mse));
}

static raw_mono::MonoImage make_test_image(int w, int h, float wl)
{
    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(static_cast<size_t>(w) * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float base = (static_cast<float>(x) / w) * 0.6f + 0.2f;
            float tex1 = std::sin(x * 1.2f + y * 0.3f) * 0.04f;
            float tex2 = std::cos(x * 0.7f - y * 1.1f) * 0.02f;
            img.data[y * w + x] = (base + tex1 + tex2) * wl;
        }

    return img;
}

// ── Test 1: Identity (alpha=1.0 is exact no-op) ─────────────────────────

void test_fllf_identity()
{
    auto img = make_test_image(64, 64, 4095.0f);
    std::vector<float> original = img.data;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 1.0f;
    params.num_samples = 20;

    raw_mono::fast_local_laplacian_enhance(img, params);

    float max_err = 0.0f;
    for (size_t i = 0; i < img.data.size(); ++i)
        max_err = std::max(max_err, std::abs(img.data[i] - original[i]));

    if (max_err > 0.0f) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Identity max_error=%.8f > 0 (should be exact no-op)", max_err);
        throw std::runtime_error(msg);
    }
}

// ── Test 2: FLLF vs naive enhance — PSNR comparison ─────────────────────

void test_fllf_vs_naive_enhance()
{
    const int w = 128, h = 128;
    const float wl = 4095.0f;

    auto img_naive = make_test_image(w, h, wl);
    auto img_fast  = img_naive;  // exact copy

    raw_mono::LocalLaplacianParams params;
    params.alpha = 0.5f;
    params.sigma_r = 0.2f;
    params.num_samples = 40;
    params.detail_levels = 3;

    raw_mono::local_laplacian_enhance(img_naive, params);
    raw_mono::fast_local_laplacian_enhance(img_fast, params);

    float psnr = compute_psnr(img_naive.data.data(), img_fast.data.data(),
                               img_naive.data.size(), wl);

    std::printf("[PSNR=%.1f dB] ", psnr);

    // FLLF is an approximation: remap and Gaussian blur don't commute
    // (the remap is applied to pyramid levels rather than full-res).
    // 30 dB threshold validates correctness; typical values are 30-45 dB
    // depending on alpha aggressiveness and image content.
    if (psnr < 30.0f) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "FLLF vs naive PSNR=%.1f dB < 30 dB threshold", psnr);
        throw std::runtime_error(msg);
    }
}

// ── Test 3: FLLF vs naive zoned — PSNR comparison ───────────────────────

void test_fllf_vs_naive_zoned()
{
    const int w = 128, h = 128;
    const float wl = 1.0f;  // display-referred

    raw_mono::MonoImage img_naive;
    img_naive.width = w;
    img_naive.height = h;
    img_naive.white_level = wl;
    img_naive.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float base = (static_cast<float>(x) / w) * 0.7f + 0.15f;
            float tex = std::sin(x * 1.5f + y * 0.5f) * 0.03f;
            img_naive.data[y * w + x] = base + tex;
        }

    auto img_fast = img_naive;  // exact copy

    raw_mono::ZonedAlpha alpha;
    alpha.global = 0.5f;
    alpha.zones[0] = 0.3f;  // shadows boost

    raw_mono::apply_local_laplacian_zoned(img_naive, alpha, 1, 3, 0.2f, 30);
    raw_mono::fast_local_laplacian_zoned(img_fast, alpha, 1, 3, 0.2f, 30);

    float psnr = compute_psnr(img_naive.data.data(), img_fast.data.data(),
                               img_naive.data.size(), wl);

    std::printf("[PSNR=%.1f dB] ", psnr);

    if (psnr < 30.0f) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "FLLF zoned vs naive PSNR=%.1f dB < 30 dB threshold", psnr);
        throw std::runtime_error(msg);
    }
}

// ── Test 4: Enhancement increases detail ─────────────────────────────────

void test_fllf_enhances_detail()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    auto img = make_test_image(w, h, wl);

    auto local_variance = [&](const std::vector<float>& data, int x0, int y0, int sz) {
        float sum = 0.0f, sum2 = 0.0f;
        int n = 0;
        for (int dy = y0; dy < y0 + sz && dy < h; ++dy) {
            for (int dx = x0; dx < x0 + sz && dx < w; ++dx) {
                float v = data[dy * w + dx];
                sum += v; sum2 += v * v; ++n;
            }
        }
        float mean = sum / n;
        return sum2 / n - mean * mean;
    };

    float var_before = local_variance(img.data, 8, 8, 16);

    raw_mono::LocalLaplacianParams params;
    params.alpha = 0.5f;
    params.sigma_r = 0.2f;
    params.num_samples = 40;

    raw_mono::fast_local_laplacian_enhance(img, params);

    float var_after = local_variance(img.data, 8, 8, 16);

    ASSERT(var_after > var_before);
}

// ── Test 5: Smoothing reduces detail ─────────────────────────────────────

void test_fllf_smooths_detail()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = 0.5f * wl + std::sin(x * 0.5f) * 0.1f * wl;

    float sum = 0, sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    float mean = sum / (w * h);
    float var_before = sum2 / (w * h) - mean * mean;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 2.0f;  // smoothing
    params.sigma_r = 0.2f;
    params.num_samples = 30;

    raw_mono::fast_local_laplacian_enhance(img, params);

    sum = 0; sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    mean = sum / (w * h);
    float var_after = sum2 / (w * h) - mean * mean;

    ASSERT(var_after < var_before);
}

// ── Test 6: Zoned identity (all-zero sliders) ───────────────────────────

void test_fllf_zoned_identity()
{
    const int w = 64, h = 64;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = static_cast<float>(x + y) / (w + h) * 0.9f;

    std::vector<float> original = img.data;

    raw_mono::ZonedAlpha alpha;  // all zeros = identity
    int levels = raw_mono::auto_levels(w, h);
    raw_mono::fast_local_laplacian_zoned(img, alpha, 0, levels);

    float max_err = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_err = std::max(max_err, std::abs(img.data[i] - original[i]));

    float tol = 1e-4f;  // pyramid round-trip tolerance
    if (max_err > tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Zoned identity max_error=%.8f > tol=%.8f", max_err, tol);
        throw std::runtime_error(msg);
    }
}

// ── Test 7: Timing comparison ───────────────────────────────────────────

void test_fllf_timing()
{
    // Use a larger image and the zoned variant to match the actual display
    // pipeline (apply_fine_details / apply_local_contrast call the zoned path).
    const int w = 1024, h = 1024;
    const float wl = 1.0f;  // display-referred

    raw_mono::MonoImage img_naive;
    img_naive.width = w;
    img_naive.height = h;
    img_naive.white_level = wl;
    img_naive.data.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float base = (static_cast<float>(x) / w) * 0.6f + 0.2f;
            float tex1 = std::sin(x * 1.2f + y * 0.3f) * 0.04f;
            float tex2 = std::cos(x * 0.7f - y * 1.1f) * 0.02f;
            img_naive.data[y * w + x] = base + tex1 + tex2;
        }

    auto img_fast = img_naive;
    auto img_fourier = img_naive;

    raw_mono::ZonedAlpha alpha;
    alpha.global = 0.5f;

    // Fine Details: levels 1-3
    auto t0 = std::chrono::steady_clock::now();
    raw_mono::apply_local_laplacian_zoned(img_naive, alpha, 1, 3);
    auto t1 = std::chrono::steady_clock::now();
    raw_mono::fast_local_laplacian_zoned(img_fast, alpha, 1, 3);
    auto t2 = std::chrono::steady_clock::now();
    raw_mono::fourier_local_laplacian_zoned(img_fourier, alpha, 1, 3);
    auto t3 = std::chrono::steady_clock::now();

    double ms_naive   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_fast    = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double ms_fourier = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::printf("\n    Fine Details (1024x1024, zoned, levels 1-3):\n"
                "    naive=%.0fms  fast=%.0fms(%.1fx)"
                "  fourier=%.0fms(%.1fx)\n",
                ms_naive,
                ms_fast, ms_naive / ms_fast,
                ms_fourier, ms_naive / ms_fourier);

    // Local Contrast: levels 3+
    img_naive = img_fast;  // reset to same baseline
    img_fast = img_naive;
    img_fourier = img_naive;
    int total = raw_mono::auto_levels(w, h);

    t0 = std::chrono::steady_clock::now();
    raw_mono::apply_local_laplacian_zoned(img_naive, alpha, 3, total);
    t1 = std::chrono::steady_clock::now();
    raw_mono::fast_local_laplacian_zoned(img_fast, alpha, 3, total);
    t2 = std::chrono::steady_clock::now();
    raw_mono::fourier_local_laplacian_zoned(img_fourier, alpha, 3, total);
    t3 = std::chrono::steady_clock::now();

    ms_naive   = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ms_fast    = std::chrono::duration<double, std::milli>(t2 - t1).count();
    ms_fourier = std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::printf("    Local Contrast (1024x1024, zoned, levels 3-%d):\n"
                "    naive=%.0fms  fast=%.0fms(%.1fx)"
                "  fourier=%.0fms(%.1fx) ",
                total,
                ms_naive,
                ms_fast, ms_naive / ms_fast,
                ms_fourier, ms_naive / ms_fourier);

    ASSERT(true);
}

// ── Fourier LLF tests ───────────────────────────────────────────────────

void test_fourier_identity()
{
    auto img = make_test_image(64, 64, 4095.0f);
    std::vector<float> original = img.data;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 1.0f;  // identity
    params.num_samples = 6;

    raw_mono::fourier_local_laplacian_enhance(img, params);

    float max_err = 0.0f;
    for (size_t i = 0; i < img.data.size(); ++i)
        max_err = std::max(max_err, std::abs(img.data[i] - original[i]));

    if (max_err > 0.0f) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Fourier identity max_error=%.8f > 0 (should be exact no-op)", max_err);
        throw std::runtime_error(msg);
    }
}

void test_fourier_enhances_detail()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    auto img = make_test_image(w, h, wl);

    auto local_variance = [&](const std::vector<float>& data, int x0, int y0, int sz) {
        float sum = 0.0f, sum2 = 0.0f;
        int n = 0;
        for (int dy = y0; dy < y0 + sz && dy < h; ++dy) {
            for (int dx = x0; dx < x0 + sz && dx < w; ++dx) {
                float v = data[dy * w + dx];
                sum += v; sum2 += v * v; ++n;
            }
        }
        float mean = sum / n;
        return sum2 / n - mean * mean;
    };

    float var_before = local_variance(img.data, 8, 8, 16);

    raw_mono::LocalLaplacianParams params;
    params.alpha = 0.5f;
    params.sigma_r = 0.2f;
    params.num_samples = 6;

    raw_mono::fourier_local_laplacian_enhance(img, params);

    float var_after = local_variance(img.data, 8, 8, 16);
    ASSERT(var_after > var_before);
}

void test_fourier_smooths_detail()
{
    const int w = 64, h = 64;
    const float wl = 4095.0f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = wl;
    img.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = 0.5f * wl + std::sin(x * 0.5f) * 0.1f * wl;

    float sum = 0, sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    float mean = sum / (w * h);
    float var_before = sum2 / (w * h) - mean * mean;

    raw_mono::LocalLaplacianParams params;
    params.alpha = 2.0f;  // smoothing
    params.sigma_r = 0.2f;
    params.num_samples = 6;

    raw_mono::fourier_local_laplacian_enhance(img, params);

    sum = 0; sum2 = 0;
    for (auto v : img.data) { sum += v; sum2 += v * v; }
    mean = sum / (w * h);
    float var_after = sum2 / (w * h) - mean * mean;

    ASSERT(var_after < var_before);
}

void test_fourier_zoned_identity()
{
    const int w = 64, h = 64;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.data[y * w + x] = static_cast<float>(x + y) / (w + h) * 0.9f;

    std::vector<float> original = img.data;

    raw_mono::ZonedAlpha alpha;  // all zeros = identity
    int levels = raw_mono::auto_levels(w, h);
    raw_mono::fourier_local_laplacian_zoned(img, alpha, 0, levels);

    float max_err = 0.0f;
    for (int i = 0; i < w * h; ++i)
        max_err = std::max(max_err, std::abs(img.data[i] - original[i]));

    float tol = 1e-4f;
    if (max_err > tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
            "Fourier zoned identity max_error=%.8f > tol=%.8f", max_err, tol);
        throw std::runtime_error(msg);
    }
}

void test_fourier_zoned_enhance()
{
    const int w = 128, h = 128;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);

    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float base = (static_cast<float>(x) / w) * 0.6f + 0.2f;
            float tex = std::sin(x * 1.5f + y * 0.5f) * 0.03f;
            img.data[y * w + x] = base + tex;
        }

    std::vector<float> original = img.data;

    raw_mono::ZonedAlpha alpha;
    alpha.global = 0.5f;
    raw_mono::fourier_local_laplacian_zoned(img, alpha, 1, 3);

    // Image should change
    float max_diff = 0.0f;
    for (size_t i = 0; i < img.data.size(); ++i)
        max_diff = std::max(max_diff, std::abs(img.data[i] - original[i]));

    ASSERT(max_diff > 0.001f);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_fast_local_laplacian:\n");

    RUN_TEST(test_fllf_identity);
    RUN_TEST(test_fllf_vs_naive_enhance);
    RUN_TEST(test_fllf_vs_naive_zoned);
    RUN_TEST(test_fllf_enhances_detail);
    RUN_TEST(test_fllf_smooths_detail);
    RUN_TEST(test_fllf_zoned_identity);

    std::printf("\n  Fourier LLF:\n");
    RUN_TEST(test_fourier_identity);
    RUN_TEST(test_fourier_enhances_detail);
    RUN_TEST(test_fourier_smooths_detail);
    RUN_TEST(test_fourier_zoned_identity);
    RUN_TEST(test_fourier_zoned_enhance);

    std::printf("\n  Timing:\n");
    RUN_TEST(test_fllf_timing);

    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
