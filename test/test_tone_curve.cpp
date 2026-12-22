#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "raw_mono/tone_curve.h"
#include "raw_mono/display_effects.h"
#include "raw_mono/pixel_sharpen.h"
#include "raw_mono/jpeg_writer.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/presets.h"

// =========================================================================
// Helpers
// =========================================================================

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

static raw_mono::MonoImage make_ramp(int w, int h, float white_level)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = white_level;
    img.data.resize(w * h);
    for (int i = 0; i < w * h; ++i)
        img.data[i] = white_level * static_cast<float>(i) / (w * h - 1);
    return img;
}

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

// =========================================================================
// Tone curve tests (zone-based)
// =========================================================================

static void test_tone_curve_black_maps_to_black()
{
    auto img = make_flat(4, 4, 0.0f, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    // Black input should map to near-zero output
    for (float v : img.data)
        ASSERT(v < 0.01f);
}

static void test_tone_curve_white_maps_near_white()
{
    auto img = make_flat(4, 4, 1000.0f, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    // White input should map to near 1.0
    for (float v : img.data)
        ASSERT(v > 0.90f);
}

static void test_tone_curve_monotonic()
{
    auto img = make_ramp(256, 1, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    // Output must be monotonically non-decreasing
    for (int i = 1; i < 256; ++i)
        ASSERT(img.data[i] >= img.data[i - 1] - 1e-6f);
}

static void test_tone_curve_midtones_compressed()
{
    // A zone-based curve should lift midtones above linear
    auto img = make_flat(4, 4, 500.0f, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    ASSERT(img.data[0] > 0.4f);
    ASSERT(img.data[0] < 0.99f);
}

static void test_tone_curve_output_range()
{
    auto img = make_ramp(1024, 1, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
    ASSERT(img.white_level == 1.0f);
}

static void test_tone_curve_black_point_lift()
{
    auto img = make_flat(4, 4, 0.0f, 1000.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve, 0.05f, 1.0f);
    // Black should map to black_point = 0.05
    for (float v : img.data)
        ASSERT(std::fabs(v - 0.05f) < 0.02f);
}

static void test_tone_curve_standard_more_contrast_than_flat()
{
    // standard preset should produce higher midtone contrast than flat
    auto img_flat = make_ramp(256, 1, 1000.0f);
    auto img_std  = make_ramp(256, 1, 1000.0f);

    raw_mono::apply_tone_curve(img_flat, raw_mono::preset_flat.curve);
    raw_mono::apply_tone_curve(img_std,  raw_mono::preset_standard.curve);

    // Compare midtone slope: difference between index 128 and 64
    float slope_flat = img_flat.data[128] - img_flat.data[64];
    float slope_std  = img_std.data[128]  - img_std.data[64];
    ASSERT(slope_std > slope_flat);
}

// =========================================================================
// sRGB gamma tests
// =========================================================================

static void test_srgb_black_stays_black()
{
    auto img = make_flat(4, 4, 0.0f, 1.0f);
    raw_mono::apply_srgb_gamma(img);
    for (float v : img.data)
        ASSERT(std::fabs(v) < 1e-5f);
}

static void test_srgb_white_stays_white()
{
    auto img = make_flat(4, 4, 1.0f, 1.0f);
    raw_mono::apply_srgb_gamma(img);
    for (float v : img.data)
        ASSERT(std::fabs(v - 1.0f) < 1e-4f);
}

static void test_srgb_known_value()
{
    // sRGB(0.5) should be approximately 0.735
    auto img = make_flat(4, 4, 0.5f, 1.0f);
    raw_mono::apply_srgb_gamma(img);
    ASSERT(std::fabs(img.data[0] - 0.735f) < 0.005f);
}

static void test_srgb_monotonic()
{
    auto img = make_ramp(256, 1, 1.0f);
    raw_mono::apply_srgb_gamma(img);
    for (int i = 1; i < 256; ++i)
        ASSERT(img.data[i] >= img.data[i - 1] - 1e-6f);
}

static void test_srgb_linear_segment()
{
    // Below the breakpoint (0.0031308), sRGB is linear: y = 12.92 * x
    auto img = make_flat(4, 4, 0.001f, 1.0f);
    raw_mono::apply_srgb_gamma(img);
    float expected = 12.92f * 0.001f;
    ASSERT(std::fabs(img.data[0] - expected) < 0.001f);
}

// =========================================================================
// JPEG writer tests
// =========================================================================

static void test_jpeg_write_creates_file()
{
    auto img = make_ramp(64, 64, 1.0f);
    // Apply sRGB so values are in [0, 1] display-referred
    raw_mono::apply_srgb_gamma(img);

    const char* path = "/tmp/test_raw_mono_jpeg.jpg";
    raw_mono::write_jpeg(path, img, 90);

    // Verify file exists and has non-trivial size
    FILE* f = std::fopen(path, "rb");
    ASSERT(f != nullptr);
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::fclose(f);
    ASSERT(size > 100);  // JPEG header alone is ~600 bytes

    std::remove(path);
}

static void test_jpeg_write_quality_affects_size()
{
    auto img1 = make_ramp(64, 64, 1.0f);
    auto img2 = make_ramp(64, 64, 1.0f);
    raw_mono::apply_srgb_gamma(img1);
    raw_mono::apply_srgb_gamma(img2);

    const char* path_lo = "/tmp/test_raw_mono_jpeg_lo.jpg";
    const char* path_hi = "/tmp/test_raw_mono_jpeg_hi.jpg";
    raw_mono::write_jpeg(path_lo, img1, 10);
    raw_mono::write_jpeg(path_hi, img2, 95);

    FILE* f1 = std::fopen(path_lo, "rb");
    FILE* f2 = std::fopen(path_hi, "rb");
    ASSERT(f1 && f2);
    std::fseek(f1, 0, SEEK_END);
    std::fseek(f2, 0, SEEK_END);
    long size_lo = std::ftell(f1);
    long size_hi = std::ftell(f2);
    std::fclose(f1);
    std::fclose(f2);

    ASSERT(size_hi > size_lo);

    std::remove(path_lo);
    std::remove(path_hi);
}

// =========================================================================
// Gaussian blur tests
// =========================================================================

static void test_blur_tiny_sigma_is_identity()
{
    // Sigma near zero should return input unchanged
    auto img = make_ramp(32, 32, 1.0f);
    std::vector<float> dst(32 * 32);
    raw_mono::gaussian_blur(img.data.data(), dst.data(), 32, 32, 0.01f);
    for (int i = 0; i < 32 * 32; ++i)
        ASSERT(std::fabs(dst[i] - img.data[i]) < 1e-5f);
}

static void test_blur_preserves_flat_image()
{
    // Blurring a constant image should return the same constant
    auto img = make_flat(64, 64, 0.42f, 1.0f);
    std::vector<float> dst(64 * 64);

    // Test both small-sigma (direct) and large-sigma (box) paths
    raw_mono::gaussian_blur(img.data.data(), dst.data(), 64, 64, 1.5f);
    for (int i = 0; i < 64 * 64; ++i)
        ASSERT(std::fabs(dst[i] - 0.42f) < 0.01f);

    raw_mono::gaussian_blur(img.data.data(), dst.data(), 64, 64, 10.0f);
    for (int i = 0; i < 64 * 64; ++i)
        ASSERT(std::fabs(dst[i] - 0.42f) < 0.01f);
}

static void test_blur_impulse_response()
{
    // A single bright pixel in a dark field should produce a smooth blob
    int w = 64, h = 64;
    std::vector<float> src(w * h, 0.0f);
    src[32 * w + 32] = 1.0f;
    std::vector<float> dst(w * h);

    raw_mono::gaussian_blur(src.data(), dst.data(), w, h, 2.0f);

    // Centre should be the brightest
    float centre = dst[32 * w + 32];
    ASSERT(centre > 0.0f);

    // A few pixels away should be dimmer
    float nearby = dst[32 * w + 34];
    ASSERT(nearby > 0.0f);
    ASSERT(nearby < centre);

    // Far away should be near zero
    float far = dst[5 * w + 5];
    ASSERT(far < 0.001f);
}

static void test_blur_energy_preservation()
{
    // Total energy (sum of pixels) should be preserved by the blur
    int w = 64, h = 64;
    auto img = make_ramp(w, h, 1.0f);
    std::vector<float> dst(w * h);

    float sum_before = 0.0f;
    for (float v : img.data) sum_before += v;

    // Test small sigma path
    raw_mono::gaussian_blur(img.data.data(), dst.data(), w, h, 2.0f);
    float sum_after = 0.0f;
    for (int i = 0; i < w * h; ++i) sum_after += dst[i];
    // Allow some tolerance due to boundary effects
    ASSERT(std::fabs(sum_after - sum_before) / sum_before < 0.02f);

    // Test large sigma path
    raw_mono::gaussian_blur(img.data.data(), dst.data(), w, h, 8.0f);
    sum_after = 0.0f;
    for (int i = 0; i < w * h; ++i) sum_after += dst[i];
    ASSERT(std::fabs(sum_after - sum_before) / sum_before < 0.02f);
}

static void test_blur_large_sigma_smooths()
{
    // A large-sigma blur on a ramp should flatten it toward the mean
    int w = 128, h = 1;
    auto img = make_ramp(w, h, 1.0f);
    std::vector<float> dst(w * h);

    raw_mono::gaussian_blur(img.data.data(), dst.data(), w, h, 30.0f);

    // The variance of the output should be much less than the input
    float mean = 0.0f;
    for (int i = 0; i < w; ++i) mean += dst[i];
    mean /= w;

    float var = 0.0f;
    for (int i = 0; i < w; ++i) {
        float d = dst[i] - mean;
        var += d * d;
    }
    var /= w;

    // Input variance of a uniform ramp [0,1] is 1/12 ≈ 0.083
    // After heavy blur on a small image it should be noticeably reduced
    // (boundary effects limit how much a 128px image can flatten with sigma=30)
    ASSERT(var < 0.05f);
}

// =========================================================================
// Clarity tests
// =========================================================================

static void test_clarity_zero_is_identity()
{
    auto img = make_ramp(64, 64, 1.0f);
    // Tone-map to [0,1] first (clarity operates on display-referred data)
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    auto original = img.data;

    raw_mono::apply_clarity(img, 0.0f, 60.0f);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - original[i]) < 1e-6f);
}

static void test_clarity_positive_increases_local_contrast()
{
    // Create an image with a sharp edge in the middle
    int w = 128, h = 64;
    auto img = make_flat(w, h, 0.3f, 1.0f);
    // Right half is brighter
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            img.data[y * w + x] = 0.7f;
    img.white_level = 1.0f;

    auto before = img;

    raw_mono::apply_clarity(img, 0.5f, 20.0f);

    // After positive clarity, the contrast across the edge should increase:
    // dark side should be darker, bright side should be brighter
    // Sample well away from the edge
    float dark_before  = before.data[h / 2 * w + 10];
    float dark_after   = img.data[h / 2 * w + 10];
    float bright_before = before.data[h / 2 * w + w - 10];
    float bright_after  = img.data[h / 2 * w + w - 10];

    float contrast_before = bright_before - dark_before;
    float contrast_after  = bright_after - dark_after;
    ASSERT(contrast_after > contrast_before);
}

static void test_clarity_negative_decreases_local_contrast()
{
    int w = 128, h = 64;
    auto img = make_flat(w, h, 0.3f, 1.0f);
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            img.data[y * w + x] = 0.7f;
    img.white_level = 1.0f;

    auto before = img;

    raw_mono::apply_clarity(img, -0.5f, 20.0f);

    float dark_before  = before.data[h / 2 * w + 10];
    float dark_after   = img.data[h / 2 * w + 10];
    float bright_before = before.data[h / 2 * w + w - 10];
    float bright_after  = img.data[h / 2 * w + w - 10];

    float contrast_before = bright_before - dark_before;
    float contrast_after  = bright_after - dark_after;
    ASSERT(contrast_after < contrast_before);
}

static void test_clarity_output_clamped()
{
    // With extreme clarity, output should still be in [0, 1]
    auto img = make_ramp(64, 64, 1.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);

    raw_mono::apply_clarity(img, 1.0f, 20.0f);

    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
}

// =========================================================================
// Structure tests
// =========================================================================

// Noisy grey on the left, noisy strong texture on the right.
static raw_mono::MonoImage make_noisy_half_texture(int w, int h)
{
    auto img = make_flat(w, h, 0.4f, 1.0f);
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.01f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float v = 0.4f + noise(rng);
            if (x >= w / 2)
                v += 0.12f * std::sin(x * 1.1f) * std::sin(y * 0.9f);
            img.data[y * w + x] = v;
        }
    return img;
}

// σ over columns [x0, x1), away from the top and bottom edges.
static float spread(const raw_mono::MonoImage& img, int x0, int x1)
{
    double s = 0.0, s2 = 0.0;
    int n = 0;
    for (int y = 16; y < img.height - 16; ++y)
        for (int x = x0; x < x1; ++x) {
            double v = img.data[y * img.width + x];
            s += v; s2 += v * v; ++n;
        }
    return static_cast<float>(std::sqrt(s2 / n - (s / n) * (s / n)));
}

// Structure and Clarity boost texture as before but leave noise alone.
static void test_usm_leaves_noise_alone()
{
    const int w = 512, h = 256;
    const auto scene = make_noisy_half_texture(w, h);
    const auto noise = raw_mono::estimate_detail_noise(scene);
    ASSERT(noise.valid());
    const auto mask = raw_mono::detail_mask(scene, noise);
    ASSERT(mask.size() == scene.data.size());

    raw_mono::StructureParams sp;
    sp.global = 0.5f;
    for (int clarity = 0; clarity < 2; ++clarity) {
        auto run = [&](float sign, const std::vector<float>* m) {
            auto img = scene;
            raw_mono::StructureParams p = sp;
            p.global *= sign;
            if (clarity) raw_mono::apply_clarity(img, 0.5f * sign, 30.0f, m);
            else raw_mono::apply_structure(img, p, m);
            return img;
        };
        const auto plain = run(1.0f, nullptr), masked = run(1.0f, &mask);
        const float flat0 = spread(scene, 32, 200), tex0 = spread(scene, 300, 480);
        ASSERT(spread(plain, 32, 200) / flat0 > 1.4f);
        ASSERT(spread(masked, 32, 200) / flat0 < 1.12f);
        const float g_plain = spread(plain, 300, 480) / tex0;
        const float g_masked = spread(masked, 300, 480) / tex0;
        ASSERT(g_plain > 1.2f);
        ASSERT(std::fabs(g_masked - g_plain) < 0.01f * g_plain);

        // Smoothing ignores the mask: it should smooth noise too.
        ASSERT(run(-1.0f, &mask).data == run(-1.0f, nullptr).data);
    }
}

static void test_structure_zero_is_identity()
{
    auto img = make_ramp(64, 64, 1.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);
    auto original = img.data;

    raw_mono::StructureParams sp;
    raw_mono::apply_structure(img, sp);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - original[i]) < 1e-6f);
}

static void test_structure_global_positive_enhances_detail()
{
    // Create image with a texture edge
    int w = 128, h = 64;
    auto img = make_flat(w, h, 0.3f, 1.0f);
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            img.data[y * w + x] = 0.7f;
    img.white_level = 1.0f;

    auto before = img;
    raw_mono::StructureParams sp;
    sp.global = 0.5f;
    sp.radius = 10.0f;
    raw_mono::apply_structure(img, sp);

    // Local contrast across the edge should increase
    float dark_before  = before.data[h / 2 * w + 10];
    float dark_after   = img.data[h / 2 * w + 10];
    float bright_before = before.data[h / 2 * w + w - 10];
    float bright_after  = img.data[h / 2 * w + w - 10];

    float contrast_before = bright_before - dark_before;
    float contrast_after  = bright_after - dark_after;
    ASSERT(contrast_after > contrast_before);
}

static void test_structure_global_negative_softens()
{
    int w = 128, h = 64;
    auto img = make_flat(w, h, 0.3f, 1.0f);
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            img.data[y * w + x] = 0.7f;
    img.white_level = 1.0f;

    auto before = img;
    raw_mono::StructureParams sp;
    sp.global = -0.5f;
    sp.radius = 10.0f;
    raw_mono::apply_structure(img, sp);

    float dark_before  = before.data[h / 2 * w + 10];
    float dark_after   = img.data[h / 2 * w + 10];
    float bright_before = before.data[h / 2 * w + w - 10];
    float bright_after  = img.data[h / 2 * w + w - 10];

    float contrast_before = bright_before - dark_before;
    float contrast_after  = bright_after - dark_after;
    ASSERT(contrast_after < contrast_before);
}

static void test_structure_output_clamped()
{
    auto img = make_ramp(64, 64, 1.0f);
    raw_mono::apply_tone_curve(img, raw_mono::preset_standard.curve);

    raw_mono::StructureParams sp;
    sp.global = 1.0f;
    sp.radius = 10.0f;
    raw_mono::apply_structure(img, sp);

    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
}

static void test_structure_zone_selectivity()
{
    // Shadow-only structure should not affect bright areas
    int w = 64, h = 64;
    // Bright flat image (0.8 = highlights zone)
    auto img = make_flat(w, h, 0.8f, 1.0f);
    // Add some texture
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; x += 2)
            img.data[y * w + x] = 0.85f;
    img.white_level = 1.0f;
    auto before = img;

    raw_mono::StructureParams sp;
    sp.shadows = 1.0f;  // only shadows zone
    sp.radius = 5.0f;
    raw_mono::apply_structure(img, sp);

    // Bright pixels should be nearly unchanged (shadow zone weight is ~0 at 0.8)
    float max_diff = 0.0f;
    for (size_t i = 0; i < img.data.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(img.data[i] - before.data[i]));
    ASSERT(max_diff < 0.01f);
}

static void test_structure_zone_affects_target()
{
    // Midtone structure should affect midtone areas
    int w = 128, h = 64;
    auto img = make_flat(w, h, 0.3f, 1.0f);  // darks zone (~0.30)
    for (int y = 0; y < h; ++y)
        for (int x = w / 2; x < w; ++x)
            img.data[y * w + x] = 0.35f;
    img.white_level = 1.0f;
    auto before = img;

    raw_mono::StructureParams sp;
    sp.darks = 0.8f;  // darks zone centre = 0.30
    sp.radius = 10.0f;
    raw_mono::apply_structure(img, sp);

    // Should have noticeable effect in the darks zone
    float max_diff = 0.0f;
    for (size_t i = 0; i < img.data.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(img.data[i] - before.data[i]));
    ASSERT(max_diff > 0.001f);
}

static void test_structure_is_zero()
{
    raw_mono::StructureParams sp;
    ASSERT(sp.is_zero());
    sp.global = 0.1f;
    ASSERT(!sp.is_zero());
    sp.global = 0.0f;
    sp.shadows = -0.5f;
    ASSERT(!sp.is_zero());
}

static void test_structure_flat_image_unchanged()
{
    // A perfectly flat image has no detail to enhance
    auto img = make_flat(64, 64, 0.5f, 1.0f);
    auto before = img;

    raw_mono::StructureParams sp;
    sp.global = 1.0f;
    sp.radius = 10.0f;
    raw_mono::apply_structure(img, sp);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - before.data[i]) < 0.01f);
}

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_jpeg_pipeline\n");

    std::printf("\n  Tone curve:\n");
    RUN_TEST(test_tone_curve_black_maps_to_black);
    RUN_TEST(test_tone_curve_white_maps_near_white);
    RUN_TEST(test_tone_curve_monotonic);
    RUN_TEST(test_tone_curve_midtones_compressed);
    RUN_TEST(test_tone_curve_output_range);
    RUN_TEST(test_tone_curve_black_point_lift);
    RUN_TEST(test_tone_curve_standard_more_contrast_than_flat);

    std::printf("\n  sRGB gamma:\n");
    RUN_TEST(test_srgb_black_stays_black);
    RUN_TEST(test_srgb_white_stays_white);
    RUN_TEST(test_srgb_known_value);
    RUN_TEST(test_srgb_monotonic);
    RUN_TEST(test_srgb_linear_segment);

    std::printf("\n  Gaussian blur:\n");
    RUN_TEST(test_blur_tiny_sigma_is_identity);
    RUN_TEST(test_blur_preserves_flat_image);
    RUN_TEST(test_blur_impulse_response);
    RUN_TEST(test_blur_energy_preservation);
    RUN_TEST(test_blur_large_sigma_smooths);

    std::printf("\n  Clarity:\n");
    RUN_TEST(test_clarity_zero_is_identity);
    RUN_TEST(test_clarity_positive_increases_local_contrast);
    RUN_TEST(test_clarity_negative_decreases_local_contrast);
    RUN_TEST(test_clarity_output_clamped);

    std::printf("\n  Structure:\n");
    RUN_TEST(test_usm_leaves_noise_alone);
    RUN_TEST(test_structure_zero_is_identity);
    RUN_TEST(test_structure_global_positive_enhances_detail);
    RUN_TEST(test_structure_global_negative_softens);
    RUN_TEST(test_structure_output_clamped);
    RUN_TEST(test_structure_zone_selectivity);
    RUN_TEST(test_structure_zone_affects_target);
    RUN_TEST(test_structure_is_zero);
    RUN_TEST(test_structure_flat_image_unchanged);

    std::printf("\n  JPEG writer:\n");
    RUN_TEST(test_jpeg_write_creates_file);
    RUN_TEST(test_jpeg_write_quality_affects_size);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
