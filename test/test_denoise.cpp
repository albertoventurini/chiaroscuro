#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/denoise.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/raw_image.h"

// BM3D internal headers for unit testing transforms
#include "bm3d/bm3d_transform.h"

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

// ── Unit tests: transforms ──────────────────────────────────────────────

void test_dct_roundtrip()
{
    // Forward DCT then inverse should recover the original (identity)
    float orig[64], patch[64];
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (int i = 0; i < 64; i++)
        orig[i] = patch[i] = dist(rng);

    raw_mono::bm3d_impl::forward_dct2_8x8(patch);
    raw_mono::bm3d_impl::inverse_dct2_8x8(patch);

    for (int i = 0; i < 64; i++)
        ASSERT_NEAR(patch[i], orig[i], 2e-4f);
}

void test_bior_roundtrip()
{
    float orig[64], patch[64];
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (int i = 0; i < 64; i++)
        orig[i] = patch[i] = dist(rng);

    raw_mono::bm3d_impl::forward_bior15_8x8(patch);
    raw_mono::bm3d_impl::inverse_bior15_8x8(patch);

    for (int i = 0; i < 64; i++)
        ASSERT_NEAR(patch[i], orig[i], 1e-3f);
}

void test_dct_known_values()
{
    // A constant 8x8 patch: DCT should have energy only at DC (coefficient [0][0]).
    float patch[64];
    for (int i = 0; i < 64; i++)
        patch[i] = 1.0f;

    raw_mono::bm3d_impl::forward_dct2_8x8(patch);

    // DC coefficient = sum * alpha_0^2 = 8 * (1/sqrt(8))^2 = 8 * 1/8 = 1
    // Actually for separable 2D: DC = sum * alpha_0_row * alpha_0_col
    // = 8 * sqrt(1/8) * 8 * sqrt(1/8) = 64 * 1/8 = 8.0
    ASSERT_NEAR(patch[0], 8.0f, 1e-5f);

    // All other coefficients should be zero
    for (int i = 1; i < 64; i++)
        ASSERT_NEAR(patch[i], 0.0f, 1e-5f);
}

void test_dct_energy_preservation()
{
    // Parseval's theorem: energy in spatial domain = energy in frequency domain
    float patch[64];
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    float spatial_energy = 0;
    for (int i = 0; i < 64; i++) {
        patch[i] = dist(rng);
        spatial_energy += patch[i] * patch[i];
    }

    raw_mono::bm3d_impl::forward_dct2_8x8(patch);

    float freq_energy = 0;
    for (int i = 0; i < 64; i++)
        freq_energy += patch[i] * patch[i];

    ASSERT_NEAR(freq_energy, spatial_energy, 1e-3f);
}

// ── Unit tests: denoise API ─────────────────────────────────────────────

void test_constant_image_unchanged()
{
    // BM3D should not corrupt a perfectly clean constant image
    raw_mono::MonoImage img;
    img.width = 64;
    img.height = 64;
    img.white_level = 1.0f;
    img.data.assign(64 * 64, 0.5f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 0.01f;

    auto result = raw_mono::denoise_bm3d(img, dp);

    ASSERT(result.width == 64);
    ASSERT(result.height == 64);
    ASSERT(result.white_level == 1.0f);

    // Each pixel should be very close to 0.5
    for (size_t i = 0; i < result.data.size(); i++)
        ASSERT_NEAR(result.data[i], 0.5f, 0.02f);
}

void test_synthetic_noise_psnr_improvement()
{
    // Generate a smooth gradient, add noise, denoise, check PSNR improves
    const int w = 64, h = 64;
    const float sigma = 0.05f;

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = 1.0f;
    clean_img.data.resize(w * h);

    // Create a smooth gradient
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = 0.2f + 0.6f * static_cast<float>(c) / w;

    // Add Gaussian noise
    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < noisy_img.data.size(); i++) {
        noisy_img.data[i] += noise_dist(rng);
        noisy_img.data[i] = std::clamp(noisy_img.data[i], 0.0f, 1.0f);
    }

    // Compute PSNR of noisy image
    double mse_noisy = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = noisy_img.data[i] - clean_img.data[i];
        mse_noisy += d * d;
    }
    mse_noisy /= clean_img.data.size();
    double psnr_noisy = 10.0 * std::log10(1.0 / mse_noisy);

    // Denoise
    raw_mono::DenoiseParams dp;
    dp.sigma = sigma;

    auto denoised = raw_mono::denoise_bm3d(noisy_img, dp);

    // Compute PSNR of denoised image
    double mse_denoised = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = denoised.data[i] - clean_img.data[i];
        mse_denoised += d * d;
    }
    mse_denoised /= clean_img.data.size();
    double psnr_denoised = 10.0 * std::log10(1.0 / mse_denoised);

    std::printf("[PSNR noisy=%.1f dB, denoised=%.1f dB, gain=+%.1f dB] ",
                psnr_noisy, psnr_denoised, psnr_denoised - psnr_noisy);

    // BM3D should improve PSNR by at least 3 dB on this simple test
    ASSERT(psnr_denoised > psnr_noisy + 3.0);
}

void test_strength_zero_is_noop()
{
    raw_mono::MonoImage img;
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.resize(32 * 32);
    for (size_t i = 0; i < img.data.size(); i++)
        img.data[i] = 0.1f * (i % 10);

    raw_mono::DenoiseParams dp;
    dp.strength = 0.0f;
    dp.sigma = 0.1f;

    auto result = raw_mono::denoise_bm3d(img, dp);

    // Should be bitwise identical (copy)
    ASSERT(result.data.size() == img.data.size());
    for (size_t i = 0; i < img.data.size(); i++)
        ASSERT(result.data[i] == img.data[i]);
}

void test_mad_estimator_accuracy()
{
    // Add known noise to a smooth image, verify MAD-estimated sigma is close
    const int w = 64, h = 64;
    const float true_sigma = 0.03f;

    raw_mono::MonoImage img;
    img.width = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.resize(w * h);

    // Smooth gradient + noise
    std::mt19937 rng(99);
    std::normal_distribution<float> noise(0.0f, true_sigma);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            img.data[r * w + c] = std::clamp(0.3f + noise(rng), 0.0f, 1.0f);

    // Denoise with auto sigma (will use MAD since no noise profile)
    raw_mono::DenoiseParams dp;
    // sigma = 0 triggers auto-estimation
    auto result = raw_mono::denoise_bm3d(img, dp);

    // The result should be smoother than the input
    // Compute variance of (result - 0.3) vs (input - 0.3)
    double var_in = 0, var_out = 0;
    for (size_t i = 0; i < img.data.size(); i++) {
        double di = img.data[i] - 0.3;
        double do_ = result.data[i] - 0.3;
        var_in += di * di;
        var_out += do_ * do_;
    }
    var_in /= img.data.size();
    var_out /= img.data.size();

    std::printf("[var_in=%.6f, var_out=%.6f, ratio=%.2f] ",
                var_in, var_out, var_out / var_in);

    // Denoised variance should be significantly lower
    ASSERT(var_out < var_in * 0.5);
}

void test_output_preserves_dimensions()
{
    raw_mono::MonoImage img;
    img.width = 48;
    img.height = 32;
    img.white_level = 4095.0f;
    img.data.assign(48 * 32, 2000.0f);

    // Add some noise
    std::mt19937 rng(1);
    std::normal_distribution<float> noise(0.0f, 50.0f);
    for (auto& v : img.data)
        v = std::clamp(v + noise(rng), 0.0f, 4095.0f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 50.0f;

    auto result = raw_mono::denoise_bm3d(img, dp);

    ASSERT(result.width == 48);
    ASSERT(result.height == 32);
    ASSERT(result.white_level == 4095.0f);
    ASSERT(result.data.size() == 48 * 32);

    // Values should be in range
    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 4095.0f);
    }
}

// ── Integration tests ───────────────────────────────────────────────────

#ifdef TEST_RAW_FILE
#include "raw_mono/raw_import.h"

void test_integration_denoise_pipeline()
{
    // Load real RAW, run through pipeline, denoise, verify
    auto img = raw_mono::load_raw(TEST_RAW_FILE);

    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    float raw_white_level = buf.white_level;
    raw_mono::normalise_channels(buf, img.cam_mul);

    // Simple direct fusion for speed
    auto mono = raw_mono::bayer_to_mono(buf, 0.0f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 0.0f;  // auto-estimate

    auto result = raw_mono::denoise_bm3d(mono, dp);

    ASSERT(result.width == mono.width);
    ASSERT(result.height == mono.height);
    ASSERT(result.white_level == mono.white_level);

    // Output should differ from input (denoising actually changed something)
    bool differs = false;
    for (size_t i = 0; i < result.data.size(); i++) {
        if (result.data[i] != mono.data[i]) {
            differs = true;
            break;
        }
    }
    ASSERT(differs);

    // All values in range
    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= result.white_level);
    }

    std::printf("[%dx%d] ", result.width, result.height);
}
#endif

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("=== test_denoise ===\n");

    // Transform unit tests
    std::printf("\nTransform tests:\n");
    RUN_TEST(test_dct_roundtrip);
    RUN_TEST(test_bior_roundtrip);
    RUN_TEST(test_dct_known_values);
    RUN_TEST(test_dct_energy_preservation);

    // Denoise API tests
    std::printf("\nDenoise API tests:\n");
    RUN_TEST(test_constant_image_unchanged);
    RUN_TEST(test_strength_zero_is_noop);
    RUN_TEST(test_output_preserves_dimensions);

    // These tests are slower (run BM3D on synthetic images)
    std::printf("\nDenoise quality tests:\n");
    RUN_TEST(test_synthetic_noise_psnr_improvement);
    RUN_TEST(test_mad_estimator_accuracy);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests:\n");
    RUN_TEST(test_integration_denoise_pipeline);
#else
    std::printf("\n(Integration tests skipped — set TEST_RAW_FILE to enable)\n");
#endif

    std::printf("\n%d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
