#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "bm3d/bm3d_stage1.h"
#include "bm3d/bm3d_stage2.h"
#include "bm3d_gpu/bm3d_gpu.h"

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

#define ASSERT_MSG(cond, msg)                                                 \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error(msg);                                    \
    } while (0)

static raw_mono::MonoImage make_noisy(int w, int h, float white_level,
                                       float sigma, unsigned seed = 42)
{
    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = white_level;
    img.data.resize(static_cast<size_t>(w) * h);

    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.0f, sigma);

    // Gradient + noise
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            float base = white_level * (0.2f + 0.6f * static_cast<float>(c) / w);
            float val = base + noise(rng);
            img.data[r * w + c] = std::clamp(val, 0.0f, white_level);
        }
    }
    return img;
}

static double compute_psnr(const float* a, const float* b, size_t n,
                             float max_val)
{
    double mse = 0;
    for (size_t i = 0; i < n; i++) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= n;
    if (mse == 0) return 999.0;
    return 10.0 * std::log10(static_cast<double>(max_val) * max_val / mse);
}

// Run CPU BM3D (both stages) and return the denoised image
static raw_mono::MonoImage run_cpu_bm3d(const raw_mono::MonoImage& input,
                                         float sigma, int pstep)
{
    int w = input.width, h = input.height;
    size_t n = static_cast<size_t>(w) * h;

    std::vector<float> basic(n);
    raw_mono::bm3d_impl::bm3d_stage1(input.data.data(), basic.data(),
                                       w, h, sigma, pstep);

    std::vector<float> denoised(n);
    raw_mono::bm3d_impl::bm3d_stage2(input.data.data(), basic.data(),
                                       denoised.data(), w, h, sigma, pstep);

    raw_mono::MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data = std::move(denoised);
    return out;
}

// =========================================================================
// Tests
// =========================================================================

static void test_gpu_available()
{
    bool avail = raw_mono::bm3d_gpu_available();
    // On systems with a GPU: should be true. On CI without GPU: skip.
    if (!avail) {
        std::printf("(GPU unavailable, skipping remaining tests) ");
        // Still pass -- availability check itself is the test.
    }
    ASSERT(true);
}

static void test_gpu_vs_cpu_64x64()
{
    if (!raw_mono::bm3d_gpu_available()) {
        std::printf("(skipped) ");
        return;
    }

    const int W = 64, H = 64;
    const float wl = 4095.0f;
    const float sigma = 100.0f;

    auto input = make_noisy(W, H, wl, sigma);

    auto gpu_out = raw_mono::denoise_bm3d_gpu(input, sigma);
    ASSERT_MSG(!gpu_out.data.empty(), "GPU returned empty result");
    ASSERT(gpu_out.width == W);
    ASSERT(gpu_out.height == H);

    auto cpu_out = run_cpu_bm3d(input, sigma, 3);

    double psnr = compute_psnr(gpu_out.data.data(), cpu_out.data.data(),
                                gpu_out.data.size(), wl);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "GPU vs CPU PSNR %.1f dB (need > 60)", psnr);
    ASSERT_MSG(psnr > 60.0, msg);
}

static void test_gpu_vs_cpu_128x128()
{
    if (!raw_mono::bm3d_gpu_available()) {
        std::printf("(skipped) ");
        return;
    }

    const int W = 128, H = 128;
    const float wl = 16383.0f;
    const float sigma = 300.0f;

    auto input = make_noisy(W, H, wl, sigma);

    auto gpu_out = raw_mono::denoise_bm3d_gpu(input, sigma);
    ASSERT_MSG(!gpu_out.data.empty(), "GPU returned empty result");

    auto cpu_out = run_cpu_bm3d(input, sigma, 3);

    double psnr = compute_psnr(gpu_out.data.data(), cpu_out.data.data(),
                                gpu_out.data.size(), wl);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "GPU vs CPU PSNR %.1f dB (need > 60)", psnr);
    ASSERT_MSG(psnr > 60.0, msg);
}

static void test_gpu_identity_on_constant()
{
    if (!raw_mono::bm3d_gpu_available()) {
        std::printf("(skipped) ");
        return;
    }

    // A constant image has zero noise; BM3D should return ~the same image.
    const int W = 64, H = 64;
    const float wl = 4095.0f;
    const float value = 2000.0f;
    const float sigma = 50.0f;

    raw_mono::MonoImage input;
    input.width = W;
    input.height = H;
    input.white_level = wl;
    input.data.resize(W * H, value);

    auto gpu_out = raw_mono::denoise_bm3d_gpu(input, sigma);
    ASSERT_MSG(!gpu_out.data.empty(), "GPU returned empty result");

    // Check output is close to the constant value
    double max_diff = 0;
    for (size_t i = 0; i < gpu_out.data.size(); i++) {
        double d = std::abs(gpu_out.data[i] - value);
        if (d > max_diff) max_diff = d;
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "Max diff from constant: %.2f (need < 10)", max_diff);
    ASSERT_MSG(max_diff < 10.0, msg);
}

static void test_gpu_fallback_empty_input()
{
    // Empty input should return empty output (not crash)
    raw_mono::MonoImage empty;
    auto result = raw_mono::denoise_bm3d_gpu(empty, 100.0f);
    ASSERT(result.data.empty());
}

static void test_gpu_fallback_zero_sigma()
{
    raw_mono::MonoImage input;
    input.width = 32;
    input.height = 32;
    input.white_level = 4095.0f;
    input.data.resize(32 * 32, 1000.0f);

    auto result = raw_mono::denoise_bm3d_gpu(input, 0.0f);
    ASSERT(result.data.empty());
}

// =========================================================================

static void test_gpu_progress_and_cancel()
{
    auto img = make_noisy(640, 480, 1000.0f, 30.0f);
    const auto plain = raw_mono::denoise_bm3d_gpu(img, 30.0f);
    if (plain.data.empty()) return;   // no GPU
    raw_mono::ProgressState ps;
    const auto again = raw_mono::denoise_bm3d_gpu(img, 30.0f, 3,
                                                  raw_mono::Progress(&ps));
    ASSERT(ps.fraction == 1.0f);
    // The band heights follow the timing; the result must not.
    ASSERT(again.data == plain.data);
    ps.cancel = true;
    bool threw = false;
    try {
        raw_mono::denoise_bm3d_gpu(img, 30.0f, 3, raw_mono::Progress(&ps));
    } catch (const raw_mono::OperationCancelled&) { threw = true; }
    ASSERT(threw);
    ASSERT(raw_mono::denoise_bm3d_gpu(img, 30.0f).data == plain.data);
}

int main()
{
    std::printf("test_bm3d_gpu\n");

    RUN_TEST(test_gpu_available);
    RUN_TEST(test_gpu_fallback_empty_input);
    RUN_TEST(test_gpu_fallback_zero_sigma);
    RUN_TEST(test_gpu_identity_on_constant);
    RUN_TEST(test_gpu_vs_cpu_64x64);
    RUN_TEST(test_gpu_vs_cpu_128x128);
    RUN_TEST(test_gpu_progress_and_cancel);

    std::printf("\n%d / %d passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
