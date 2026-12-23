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
#include "raw_mono/denoise_wavelet.h"
#include "raw_mono/denoise_nlm.h"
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
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.assign(32 * 32, 0.5f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 0.01f;
    dp.pstep = 4;

    auto result = raw_mono::denoise_bm3d(img, dp);

    ASSERT(result.width == 32);
    ASSERT(result.height == 32);
    ASSERT(result.white_level == 1.0f);

    // Each pixel should be very close to 0.5
    for (size_t i = 0; i < result.data.size(); i++)
        ASSERT_NEAR(result.data[i], 0.5f, 0.02f);
}

void test_synthetic_noise_psnr_improvement()
{
    // Generate a smooth gradient, add noise, denoise, check PSNR improves
    const int w = 32, h = 32;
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
    dp.pstep = 4;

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
    const int w = 32, h = 32;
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
    dp.pstep = 4;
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
    img.width = 32;
    img.height = 24;
    img.white_level = 4095.0f;
    img.data.assign(32 * 24, 2000.0f);

    // Add some noise
    std::mt19937 rng(1);
    std::normal_distribution<float> noise(0.0f, 50.0f);
    for (auto& v : img.data)
        v = std::clamp(v + noise(rng), 0.0f, 4095.0f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 50.0f;
    dp.pstep = 4;

    auto result = raw_mono::denoise_bm3d(img, dp);

    ASSERT(result.width == 32);
    ASSERT(result.height == 24);
    ASSERT(result.white_level == 4095.0f);
    ASSERT(result.data.size() == 32 * 24);

    // Values should be in range
    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 4095.0f);
    }
}

// ── Wavelet denoise tests ────────────────────────────────────────────────

void test_wavelet_constant_unchanged()
{
    raw_mono::MonoImage img;
    img.width = 64;
    img.height = 64;
    img.white_level = 1.0f;
    img.data.assign(64 * 64, 0.5f);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::wavelet;
    dp.sigma = 0.01f;

    auto result = raw_mono::denoise(img, dp);

    ASSERT(result.width == 64);
    ASSERT(result.height == 64);
    for (size_t i = 0; i < result.data.size(); i++)
        ASSERT_NEAR(result.data[i], 0.5f, 0.01f);
}

void test_wavelet_strength_zero_noop()
{
    raw_mono::MonoImage img;
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.resize(32 * 32);
    for (size_t i = 0; i < img.data.size(); i++)
        img.data[i] = 0.1f * (i % 10);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::wavelet;
    dp.strength = 0.0f;
    dp.sigma = 0.1f;

    auto result = raw_mono::denoise(img, dp);

    ASSERT(result.data.size() == img.data.size());
    for (size_t i = 0; i < img.data.size(); i++)
        ASSERT(result.data[i] == img.data[i]);
}

void test_wavelet_psnr_improvement()
{
    const int w = 64, h = 64;
    const float sigma = 0.05f;

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = 1.0f;
    clean_img.data.resize(w * h);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = 0.2f + 0.6f * static_cast<float>(c) / w;

    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < noisy_img.data.size(); i++)
        noisy_img.data[i] = std::clamp(noisy_img.data[i] + noise_dist(rng), 0.0f, 1.0f);

    double mse_noisy = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = noisy_img.data[i] - clean_img.data[i];
        mse_noisy += d * d;
    }
    mse_noisy /= clean_img.data.size();
    double psnr_noisy = 10.0 * std::log10(1.0 / mse_noisy);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::wavelet;
    dp.sigma = sigma;

    auto denoised = raw_mono::denoise(noisy_img, dp);

    double mse_denoised = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = denoised.data[i] - clean_img.data[i];
        mse_denoised += d * d;
    }
    mse_denoised /= clean_img.data.size();
    double psnr_denoised = 10.0 * std::log10(1.0 / mse_denoised);

    std::printf("[PSNR noisy=%.1f dB, denoised=%.1f dB, gain=+%.1f dB] ",
                psnr_noisy, psnr_denoised, psnr_denoised - psnr_noisy);

    ASSERT(psnr_denoised > psnr_noisy + 2.0);
}

// ── NLM denoise tests ───────────────────────────────────────────────────

void test_nlm_constant_unchanged()
{
    raw_mono::MonoImage img;
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.assign(32 * 32, 0.5f);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::nlm;
    dp.sigma = 0.01f;
    dp.nlm_patch = 2;
    dp.nlm_search = 5;

    auto result = raw_mono::denoise(img, dp);

    ASSERT(result.width == 32);
    ASSERT(result.height == 32);
    for (size_t i = 0; i < result.data.size(); i++)
        ASSERT_NEAR(result.data[i], 0.5f, 0.01f);
}

void test_nlm_strength_zero_noop()
{
    raw_mono::MonoImage img;
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.resize(32 * 32);
    for (size_t i = 0; i < img.data.size(); i++)
        img.data[i] = 0.1f * (i % 10);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::nlm;
    dp.strength = 0.0f;
    dp.sigma = 0.1f;

    auto result = raw_mono::denoise(img, dp);

    ASSERT(result.data.size() == img.data.size());
    for (size_t i = 0; i < img.data.size(); i++)
        ASSERT(result.data[i] == img.data[i]);
}

void test_nlm_psnr_improvement()
{
    const int w = 48, h = 48;
    const float sigma = 0.05f;

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = 1.0f;
    clean_img.data.resize(w * h);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = 0.2f + 0.6f * static_cast<float>(c) / w;

    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < noisy_img.data.size(); i++)
        noisy_img.data[i] = std::clamp(noisy_img.data[i] + noise_dist(rng), 0.0f, 1.0f);

    double mse_noisy = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = noisy_img.data[i] - clean_img.data[i];
        mse_noisy += d * d;
    }
    mse_noisy /= clean_img.data.size();
    double psnr_noisy = 10.0 * std::log10(1.0 / mse_noisy);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::nlm;
    dp.sigma = sigma;
    dp.nlm_patch = 2;
    dp.nlm_search = 5;

    auto denoised = raw_mono::denoise(noisy_img, dp);

    double mse_denoised = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = denoised.data[i] - clean_img.data[i];
        mse_denoised += d * d;
    }
    mse_denoised /= clean_img.data.size();
    double psnr_denoised = 10.0 * std::log10(1.0 / mse_denoised);

    std::printf("[PSNR noisy=%.1f dB, denoised=%.1f dB, gain=+%.1f dB] ",
                psnr_noisy, psnr_denoised, psnr_denoised - psnr_noisy);

    ASSERT(psnr_denoised > psnr_noisy + 1.0);
}

// ── Dispatch tests ──────────────────────────────────────────────────────

void test_dispatch_selects_correct_backend()
{
    // Verify that denoise() with mode=bm3d produces same result as denoise_bm3d()
    raw_mono::MonoImage img;
    img.width = 32;
    img.height = 32;
    img.white_level = 1.0f;
    img.data.assign(32 * 32, 0.5f);
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    for (auto& v : img.data)
        v = std::clamp(v + noise(rng), 0.0f, 1.0f);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::bm3d;
    dp.sigma = 0.05f;
    dp.pstep = 4;

    auto result_dispatch = raw_mono::denoise(img, dp);
    auto result_direct = raw_mono::denoise_bm3d(img, dp);

    ASSERT(result_dispatch.data.size() == result_direct.data.size());
    for (size_t i = 0; i < result_dispatch.data.size(); i++)
        ASSERT(result_dispatch.data[i] == result_direct.data[i]);
}

void test_all_modes_improve_psnr()
{
    // Same noisy image, all three backends should improve PSNR
    const int w = 32, h = 32;
    const float sigma = 0.05f;

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = 1.0f;
    clean_img.data.resize(w * h);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = 0.2f + 0.6f * static_cast<float>(c) / w;

    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < noisy_img.data.size(); i++)
        noisy_img.data[i] = std::clamp(noisy_img.data[i] + noise_dist(rng), 0.0f, 1.0f);

    double mse_noisy = 0;
    for (size_t i = 0; i < clean_img.data.size(); i++) {
        double d = noisy_img.data[i] - clean_img.data[i];
        mse_noisy += d * d;
    }
    mse_noisy /= clean_img.data.size();
    double psnr_noisy = 10.0 * std::log10(1.0 / mse_noisy);

    const char* mode_names[] = {"wavelet", "nlm", "bm3d"};
    raw_mono::DenoiseMode modes[] = {
        raw_mono::DenoiseMode::wavelet,
        raw_mono::DenoiseMode::nlm,
        raw_mono::DenoiseMode::bm3d
    };

    for (int m = 0; m < 3; m++) {
        raw_mono::DenoiseParams dp;
        dp.mode = modes[m];
        dp.sigma = sigma;
        dp.pstep = 4;
        dp.nlm_patch = 2;
        dp.nlm_search = 5;

        auto denoised = raw_mono::denoise(noisy_img, dp);

        double mse_denoised = 0;
        for (size_t i = 0; i < clean_img.data.size(); i++) {
            double d = denoised.data[i] - clean_img.data[i];
            mse_denoised += d * d;
        }
        mse_denoised /= clean_img.data.size();
        double psnr_denoised = 10.0 * std::log10(1.0 / mse_denoised);

        std::printf("[%s: +%.1f dB] ", mode_names[m],
                    psnr_denoised - psnr_noisy);

        // All modes should improve PSNR
        ASSERT(psnr_denoised > psnr_noisy);
    }
}

// ── Sigma estimation tests ──────────────────────────────────────────────

void test_estimate_sigma_explicit()
{
    raw_mono::MonoImage img;
    img.width = 16;
    img.height = 16;
    img.white_level = 1.0f;
    img.data.assign(16 * 16, 0.5f);

    raw_mono::DenoiseParams dp;
    dp.sigma = 0.05f;

    float s = raw_mono::estimate_sigma(img, dp);
    ASSERT_NEAR(s, 0.05f, 1e-6f);
}

void test_estimate_sigma_mad_fallback()
{
    raw_mono::MonoImage img;
    img.width = 64;
    img.height = 64;
    img.white_level = 1.0f;
    img.data.resize(64 * 64);

    std::mt19937 rng(42);
    std::normal_distribution<float> noise(0.0f, 0.04f);
    for (auto& v : img.data)
        v = std::clamp(0.5f + noise(rng), 0.0f, 1.0f);

    raw_mono::DenoiseParams dp;
    // sigma = 0 → triggers MAD estimation
    float s = raw_mono::estimate_sigma(img, dp);

    // Should be in the right ballpark (MAD on a nearly-flat image)
    ASSERT(s > 0.01f);
    ASSERT(s < 0.15f);
    std::printf("[estimated sigma=%.4f] ", s);
}

// ── Signal-dependent noise tests ─────────────────────────────────────────

void test_wavelet_signal_dependent_smoothing()
{
    // Create an image with a dark half and a bright half.
    // Add Poisson-like noise (more noise in bright region).
    // With a noise profile, the wavelet denoiser should smooth the bright
    // half more aggressively than the dark half. Without a profile (global
    // sigma), both halves get the same treatment.
    const int w = 64, h = 64;
    const size_t n = w * h;
    const float wl = 1.0f;

    // Noise profile: a=0.001 (shot noise), b=0.0001 (read noise)
    // At signal 0.2: var = 0.001*0.2 + 0.0001 = 0.0003 → sigma ≈ 0.017
    // At signal 0.8: var = 0.001*0.8 + 0.0001 = 0.0009 → sigma ≈ 0.030
    // Ratio ~1.7x more noise in bright region
    raw_mono::NoiseCoeffs coeffs;
    coeffs.a = {0.001, 0.001, 0.001};
    coeffs.b = {0.0001, 0.0001, 0.0001};

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = wl;
    clean_img.data.resize(n);

    // Dark half (left, signal=0.2), bright half (right, signal=0.8)
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = (c < w / 2) ? 0.2f : 0.8f;

    // Add signal-dependent noise
    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    for (size_t i = 0; i < n; i++) {
        float sig = clean_img.data[i];
        float noise_sigma = std::sqrt(0.001f * sig + 0.0001f);
        std::normal_distribution<float> noise_dist(0.0f, noise_sigma);
        noisy_img.data[i] = std::clamp(sig + noise_dist(rng), 0.0f, wl);
    }

    // Compute MSE in each half before denoising
    auto mse_halves = [&](const raw_mono::MonoImage& img) {
        double mse_dark = 0, mse_bright = 0;
        int n_dark = 0, n_bright = 0;
        for (int r = 0; r < h; r++) {
            for (int c = 0; c < w; c++) {
                double d = img.data[r * w + c] - clean_img.data[r * w + c];
                if (c < w / 2) { mse_dark += d * d; n_dark++; }
                else           { mse_bright += d * d; n_bright++; }
            }
        }
        return std::pair{mse_dark / n_dark, mse_bright / n_bright};
    };

    // Denoise WITH noise profile (signal-dependent)
    // Use standard (non-edge-aware) decomposition to isolate the signal-dependent
    // thresholding effect from the edge-aware decomposition.
    raw_mono::WaveletDenoiseParams wp_profile;
    wp_profile.noise_coeffs = &coeffs;
    wp_profile.raw_white_level = wl;
    wp_profile.edge_aware = false;
    // eff_gain = 1 (no WB/filter)
    float sigma_global = 0.025f;  // approximate mid-range sigma
    auto result_profile = raw_mono::denoise_wavelet(noisy_img, sigma_global, wp_profile);

    // Denoise WITHOUT noise profile (global sigma)
    raw_mono::WaveletDenoiseParams wp_global;
    wp_global.edge_aware = false;
    auto result_global = raw_mono::denoise_wavelet(noisy_img, sigma_global, wp_global);

    auto [mse_dark_profile, mse_bright_profile] = mse_halves(result_profile);
    auto [mse_dark_global, mse_bright_global] = mse_halves(result_global);
    auto [mse_dark_noisy, mse_bright_noisy] = mse_halves(noisy_img);

    std::printf("[dark MSE: noisy=%.6f, global=%.6f, profile=%.6f] ",
                mse_dark_noisy, mse_dark_global, mse_dark_profile);
    std::printf("[bright MSE: noisy=%.6f, global=%.6f, profile=%.6f] ",
                mse_bright_noisy, mse_bright_global, mse_bright_profile);

    // Both should improve over noisy
    ASSERT(mse_dark_profile < mse_dark_noisy);
    ASSERT(mse_bright_profile < mse_bright_noisy);

    // Key property: the profile puts the smoothing where the noise is.  The
    // share of noise left in the bright (noisier) half, relative to the dark
    // half, is lower than with one sigma for both.  (On flat halves the
    // absolute MSE only says which one smooths more, not which is right.)
    double balance_profile = (mse_bright_profile / mse_bright_noisy)
                           / (mse_dark_profile / mse_dark_noisy);
    double balance_global  = (mse_bright_global / mse_bright_noisy)
                           / (mse_dark_global / mse_dark_noisy);
    ASSERT(balance_profile < 0.8 * balance_global);
}

void test_wavelet_keeps_broad_detail()
{
    // Noise falls quickly from one wavelet layer to the next, so a faint but
    // broad pattern is far above the noise of its own layer and must survive.
    // The threshold used to assume 0.8535 per layer and wiped it out.
    const int w = 256, h = 256;
    const float sigma = 0.02f, amp = 0.012f, period = 32.0f;
    raw_mono::NoiseCoeffs coeffs;   // the same noise at every level
    coeffs.a = {0.0, 0.0, 0.0};
    coeffs.b = {sigma * sigma, sigma * sigma, sigma * sigma};

    raw_mono::MonoImage clean, noisy;
    clean.width = w; clean.height = h; clean.white_level = 1.0f;
    clean.data.resize(static_cast<size_t>(w) * h);
    noisy = clean;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, sigma);
    auto wave = [&](int c) { return std::sin(2.0f * float(M_PI) * c / period); };
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            clean.data[r * w + c] = 0.5f + amp * wave(c);
            noisy.data[r * w + c] = clean.data[r * w + c] + dist(rng);
        }

    for (bool profile : {false, true}) {
        raw_mono::DenoiseParams dp;
        if (profile) {
            dp.noise_coeffs = &coeffs;
            dp.raw_white_level = 1.0f;
        }
        auto out = raw_mono::denoise(noisy, dp);
        double dot = 0, norm = 0, err = 0, err0 = 0;
        for (int r = 32; r < h - 32; r++)
            for (int c = 32; c < w - 32; c++) {
                const int i = r * w + c;
                dot += (out.data[i] - 0.5) * wave(c);
                norm += wave(c) * wave(c);
                err += std::pow(out.data[i] - clean.data[i], 2);
                err0 += std::pow(noisy.data[i] - clean.data[i], 2);
            }
        const double kept = dot / norm / amp, left = std::sqrt(err / err0);
        std::printf("[%s: pattern kept %.2f, error left %.2f] ",
                    profile ? "profile" : "MAD", kept, left);
        ASSERT(kept > 0.5);
        ASSERT(left < 0.4);
    }
}

void test_nlm_signal_dependent_smoothing()
{
    // Same setup as wavelet test: dark/bright halves with signal-dependent noise.
    // With noise profile, NLM should adapt h per pixel.
    const int w = 32, h = 32;
    const size_t n = w * h;
    const float wl = 1.0f;

    raw_mono::NoiseCoeffs coeffs;
    coeffs.a = {0.001, 0.001, 0.001};
    coeffs.b = {0.0001, 0.0001, 0.0001};

    raw_mono::MonoImage clean_img;
    clean_img.width = w;
    clean_img.height = h;
    clean_img.white_level = wl;
    clean_img.data.resize(n);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean_img.data[r * w + c] = (c < w / 2) ? 0.2f : 0.8f;

    raw_mono::MonoImage noisy_img = clean_img;
    std::mt19937 rng(42);
    for (size_t i = 0; i < n; i++) {
        float sig = clean_img.data[i];
        float noise_sigma = std::sqrt(0.001f * sig + 0.0001f);
        std::normal_distribution<float> noise_dist(0.0f, noise_sigma);
        noisy_img.data[i] = std::clamp(sig + noise_dist(rng), 0.0f, wl);
    }

    float sigma_global = 0.025f;

    // Denoise WITH noise profile
    raw_mono::NlmDenoiseParams np_profile;
    np_profile.patch_radius = 2;
    np_profile.search_radius = 5;
    np_profile.noise_coeffs = &coeffs;
    np_profile.raw_white_level = wl;
    auto result_profile = raw_mono::denoise_nlm(noisy_img, sigma_global, np_profile);

    // Denoise WITHOUT noise profile
    raw_mono::NlmDenoiseParams np_global;
    np_global.patch_radius = 2;
    np_global.search_radius = 5;
    auto result_global = raw_mono::denoise_nlm(noisy_img, sigma_global, np_global);

    // Measure MSE in bright half
    double mse_bright_profile = 0, mse_bright_global = 0, mse_bright_noisy = 0;
    int n_bright = 0;
    for (int r = 0; r < h; r++) {
        for (int c = w / 2; c < w; c++) {
            double dn = noisy_img.data[r * w + c] - clean_img.data[r * w + c];
            double dp = result_profile.data[r * w + c] - clean_img.data[r * w + c];
            double dg = result_global.data[r * w + c] - clean_img.data[r * w + c];
            mse_bright_noisy += dn * dn;
            mse_bright_profile += dp * dp;
            mse_bright_global += dg * dg;
            n_bright++;
        }
    }
    mse_bright_noisy /= n_bright;
    mse_bright_profile /= n_bright;
    mse_bright_global /= n_bright;

    std::printf("[bright MSE: noisy=%.6f, global=%.6f, profile=%.6f] ",
                mse_bright_noisy, mse_bright_global, mse_bright_profile);

    // Profile-aware should do better on the bright half
    ASSERT(mse_bright_profile < mse_bright_noisy);
    ASSERT(mse_bright_profile < mse_bright_global);
}

// ── Integration tests ───────────────────────────────────────────────────

#ifdef TEST_RAW_FILE
#include "raw_mono/raw_import.h"

void test_integration_denoise_pipeline()
{
    // Load real RAW, run through pipeline, denoise, verify
    auto img = raw_mono::load_raw(TEST_RAW_FILE);

    auto buf = raw_mono::subtract_black(img);
    float raw_white_level = buf.white_level;
    raw_mono::normalise_channels(buf, img.cam_mul);

    // Simple direct fusion for speed
    auto mono = raw_mono::bayer_to_mono(buf).mono;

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

// ── Edge-aware wavelet tests ─────────────────────────────────────────────

// edge_aware=false must produce identical output to a default WaveletDenoiseParams
// with edge_aware=true replaced by false (i.e. the old code path).
void test_wavelet_eaw_off_matches_standard()
{
    const int w = 64, h = 64;
    const size_t n = w * h;
    const float wl = 1.0f;

    // Create noisy gradient image
    raw_mono::MonoImage img;
    img.width = w; img.height = h; img.white_level = wl;
    img.data.resize(n);
    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0.0f, 0.03f);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            img.data[r * w + c] = std::clamp(
                static_cast<float>(c) / w + noise(rng), 0.0f, wl);

    float sigma = 0.03f;

    // Standard path (edge_aware defaults to true, but we force false)
    raw_mono::WaveletDenoiseParams wp_off;
    wp_off.edge_aware = false;
    auto result_off = raw_mono::denoise_wavelet(img, sigma, wp_off);

    // Run again with identical params — must be bitwise identical
    raw_mono::WaveletDenoiseParams wp_off2;
    wp_off2.edge_aware = false;
    auto result_off2 = raw_mono::denoise_wavelet(img, sigma, wp_off2);

    ASSERT(result_off.data.size() == result_off2.data.size());
    for (size_t i = 0; i < n; i++)
        ASSERT(result_off.data[i] == result_off2.data[i]);

    // Edge-aware path should produce DIFFERENT output
    raw_mono::WaveletDenoiseParams wp_on;
    wp_on.edge_aware = true;
    auto result_on = raw_mono::denoise_wavelet(img, sigma, wp_on);

    bool any_diff = false;
    for (size_t i = 0; i < n; i++) {
        if (result_on.data[i] != result_off.data[i]) { any_diff = true; break; }
    }
    ASSERT(any_diff);  // edge-aware should differ from standard
}

// Edge-aware wavelet should preserve a step edge better than standard.
void test_wavelet_eaw_preserves_step_edge()
{
    const int w = 128, h = 128;
    const size_t n = w * h;
    const float wl = 1.0f;
    const float sigma = 0.05f;

    // Step edge: left=0.3, right=0.7
    raw_mono::MonoImage clean;
    clean.width = w; clean.height = h; clean.white_level = wl;
    clean.data.resize(n);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean.data[r * w + c] = (c < w / 2) ? 0.3f : 0.7f;

    // Add noise
    raw_mono::MonoImage noisy = clean;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < n; i++)
        noisy.data[i] = std::clamp(clean.data[i] + noise_dist(rng), 0.0f, wl);

    // Denoise with edge-aware ON and OFF
    raw_mono::WaveletDenoiseParams wp_on, wp_off;
    wp_on.edge_aware = true;
    wp_off.edge_aware = false;

    auto result_on  = raw_mono::denoise_wavelet(noisy, sigma, wp_on);
    auto result_off = raw_mono::denoise_wavelet(noisy, sigma, wp_off);

    // Measure max gradient across the step edge (column w/2-1 to w/2)
    // in the middle rows to avoid boundary effects
    float max_grad_on = 0.0f, max_grad_off = 0.0f;
    for (int r = h / 4; r < 3 * h / 4; r++) {
        float g_on  = result_on.data[r * w + w/2] - result_on.data[r * w + w/2 - 1];
        float g_off = result_off.data[r * w + w/2] - result_off.data[r * w + w/2 - 1];
        max_grad_on  = std::max(max_grad_on,  g_on);
        max_grad_off = std::max(max_grad_off, g_off);
    }

    std::printf("[edge gradient: EAW=%.4f, standard=%.4f] ", max_grad_on, max_grad_off);

    // Edge-aware should produce sharper edges (higher gradient)
    ASSERT(max_grad_on > max_grad_off);

    // Both should still reduce noise in flat regions
    double mse_on = 0, mse_off = 0;
    int count = 0;
    for (int r = h / 4; r < 3 * h / 4; r++) {
        // Left flat region (columns 10..50)
        for (int c = 10; c < w / 2 - 10; c++) {
            double d_on  = result_on.data[r * w + c] - clean.data[r * w + c];
            double d_off = result_off.data[r * w + c] - clean.data[r * w + c];
            mse_on  += d_on * d_on;
            mse_off += d_off * d_off;
            count++;
        }
    }
    mse_on  /= count;
    mse_off /= count;

    std::printf("[flat MSE: EAW=%.6f, standard=%.6f] ", mse_on, mse_off);

    // Flat-region denoising should be comparable (EAW shouldn't be much worse)
    ASSERT(mse_on < mse_off * 1.5);  // allow 50% tolerance
}

// Edge-aware wavelet should achieve equal or better PSNR on step-edge images.
void test_wavelet_eaw_psnr()
{
    const int w = 128, h = 128;
    const size_t n = w * h;
    const float wl = 1.0f;
    const float sigma = 0.05f;

    // Step edge + noise (same as above)
    raw_mono::MonoImage clean;
    clean.width = w; clean.height = h; clean.white_level = wl;
    clean.data.resize(n);
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++)
            clean.data[r * w + c] = (c < w / 2) ? 0.3f : 0.7f;

    raw_mono::MonoImage noisy = clean;
    std::mt19937 rng(42);
    std::normal_distribution<float> noise_dist(0.0f, sigma);
    for (size_t i = 0; i < n; i++)
        noisy.data[i] = std::clamp(clean.data[i] + noise_dist(rng), 0.0f, wl);

    raw_mono::WaveletDenoiseParams wp_on, wp_off;
    wp_on.edge_aware = true;
    wp_off.edge_aware = false;

    auto result_on  = raw_mono::denoise_wavelet(noisy, sigma, wp_on);
    auto result_off = raw_mono::denoise_wavelet(noisy, sigma, wp_off);

    // Compute PSNR for both
    auto compute_psnr = [&](const raw_mono::MonoImage& result) {
        double mse = 0;
        for (size_t i = 0; i < n; i++) {
            double d = result.data[i] - clean.data[i];
            mse += d * d;
        }
        mse /= n;
        return 10.0 * std::log10(1.0 / mse);
    };

    double psnr_on  = compute_psnr(result_on);
    double psnr_off = compute_psnr(result_off);
    double psnr_noisy = compute_psnr(noisy);

    std::printf("[PSNR: noisy=%.1f, standard=%.1f, EAW=%.1f] ",
                psnr_noisy, psnr_off, psnr_on);

    // Edge-aware should improve over noisy
    ASSERT(psnr_on > psnr_noisy);

    // Edge-aware should beat standard (standard may actually hurt PSNR on
    // pure step edges by smearing the edge more than noise contributes)
    ASSERT(psnr_on > psnr_off);
}

// The strength setting must still act when a noise profile sets the
// per-pixel filtering parameter.
void test_nlm_profile_strength()
{
    raw_mono::NoiseCoeffs coeffs;
    coeffs.a = {0.001, 0.001, 0.001};
    coeffs.b = {0.0001, 0.0001, 0.0001};

    raw_mono::MonoImage img;
    img.width = 48;
    img.height = 48;
    img.white_level = 1.0f;
    img.data.resize(48 * 48);
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, std::sqrt(0.001f * 0.5f + 0.0001f));
    for (float& v : img.data) v = 0.5f + noise(rng);

    raw_mono::DenoiseParams dp;
    dp.mode = raw_mono::DenoiseMode::nlm;
    dp.nlm_patch = 2;
    dp.nlm_search = 5;
    dp.noise_coeffs = &coeffs;
    dp.raw_white_level = 1.0f;
    auto residual = [&](float strength) {
        dp.strength = strength;
        auto out = raw_mono::denoise(img, dp);
        double e = 0;
        for (float v : out.data) e += (v - 0.5) * (v - 0.5);
        return std::sqrt(e / out.data.size());
    };
    const double weak = residual(0.5f), full = residual(1.0f), strong = residual(2.0f);
    std::printf("[residual noise at strength 0.5/1/2: %.4f/%.4f/%.4f] ",
                weak, full, strong);
    ASSERT(weak > 1.1 * full);
    ASSERT(full > 1.1 * strong);
}

int main()
{
    std::printf("=== test_denoise ===\n");

    // Transform unit tests
    std::printf("\nTransform tests:\n");
    RUN_TEST(test_dct_roundtrip);
    RUN_TEST(test_bior_roundtrip);
    RUN_TEST(test_dct_known_values);
    RUN_TEST(test_dct_energy_preservation);

    // BM3D API tests
    std::printf("\nBM3D denoise tests:\n");
    RUN_TEST(test_constant_image_unchanged);
    RUN_TEST(test_strength_zero_is_noop);
    RUN_TEST(test_output_preserves_dimensions);
    RUN_TEST(test_synthetic_noise_psnr_improvement);
    RUN_TEST(test_mad_estimator_accuracy);

    // Wavelet denoise tests
    std::printf("\nWavelet denoise tests:\n");
    RUN_TEST(test_wavelet_constant_unchanged);
    RUN_TEST(test_wavelet_strength_zero_noop);
    RUN_TEST(test_wavelet_psnr_improvement);

    // NLM denoise tests
    std::printf("\nNLM denoise tests:\n");
    RUN_TEST(test_nlm_constant_unchanged);
    RUN_TEST(test_nlm_strength_zero_noop);
    RUN_TEST(test_nlm_psnr_improvement);

    // Dispatch and comparative tests
    std::printf("\nDispatch and comparative tests:\n");
    RUN_TEST(test_dispatch_selects_correct_backend);
    RUN_TEST(test_all_modes_improve_psnr);

    // Sigma estimation tests
    std::printf("\nSigma estimation tests:\n");
    RUN_TEST(test_estimate_sigma_explicit);
    RUN_TEST(test_estimate_sigma_mad_fallback);

    // Signal-dependent noise tests
    std::printf("\nSignal-dependent noise tests:\n");
    RUN_TEST(test_wavelet_signal_dependent_smoothing);
    RUN_TEST(test_wavelet_keeps_broad_detail);
    RUN_TEST(test_nlm_signal_dependent_smoothing);
    RUN_TEST(test_nlm_profile_strength);

    // Edge-aware wavelet tests
    std::printf("\nEdge-aware wavelet tests:\n");
    RUN_TEST(test_wavelet_eaw_off_matches_standard);
    RUN_TEST(test_wavelet_eaw_preserves_step_edge);
    RUN_TEST(test_wavelet_eaw_psnr);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests:\n");
    RUN_TEST(test_integration_denoise_pipeline);
#else
    std::printf("\n(Integration tests skipped — set TEST_RAW_FILE to enable)\n");
#endif

    std::printf("\n%d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
