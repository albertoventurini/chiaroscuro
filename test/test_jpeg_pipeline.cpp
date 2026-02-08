#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "raw_mono/jpeg_pipeline.h"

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
// Tone curve tests
// =========================================================================

static void test_tone_curve_black_maps_to_black()
{
    auto img = make_flat(4, 4, 0.0f, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
    // Black input should map to near-zero output (black_point=0)
    for (float v : img.data)
        ASSERT(v < 0.01f);
}

static void test_tone_curve_white_maps_near_white()
{
    auto img = make_flat(4, 4, 1000.0f, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
    // White input should map to near 1.0 (white_point=1)
    for (float v : img.data)
        ASSERT(v > 0.90f);
}

static void test_tone_curve_monotonic()
{
    auto img = make_ramp(256, 1, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
    // Output must be monotonically non-decreasing
    for (int i = 1; i < 256; ++i)
        ASSERT(img.data[i] >= img.data[i - 1] - 1e-6f);
}

static void test_tone_curve_midtones_compressed()
{
    // A filmic curve compresses highlights: mid-value input should map
    // to output > 0.5 (lifted midtones relative to linear)
    auto img = make_flat(4, 4, 500.0f, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
    // Filmic curves lift midtones above the linear diagonal
    ASSERT(img.data[0] > 0.4f);
    ASSERT(img.data[0] < 0.95f);
}

static void test_tone_curve_output_range()
{
    auto img = make_ramp(1024, 1, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
    ASSERT(img.white_level == 1.0f);
}

static void test_tone_curve_black_point_lift()
{
    auto img = make_flat(4, 4, 0.0f, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc, 0.05f, 1.0f, 0.0f);
    // Black should map to black_point = 0.05
    for (float v : img.data)
        ASSERT(std::fabs(v - 0.05f) < 0.02f);
}

static void test_tone_curve_contrast()
{
    // With positive contrast, the curve should be steeper in midtones
    auto img_base = make_ramp(256, 1, 1000.0f);
    auto img_contrast = make_ramp(256, 1, 1000.0f);
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img_base, tc, 0.0f, 1.0f, 0.0f);
    raw_mono::apply_tone_curve(img_contrast, tc, 0.0f, 1.0f, 0.5f);

    // With positive contrast, shadows should be darker and highlights brighter
    // Check a shadow value (index ~64 = 25% of range)
    ASSERT(img_contrast.data[64] < img_base.data[64] + 0.01f);
    // Check a highlight value (index ~192 = 75% of range)
    ASSERT(img_contrast.data[192] > img_base.data[192] - 0.01f);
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
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);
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
    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(img, tc);

    raw_mono::apply_clarity(img, 1.0f, 20.0f);

    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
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
    RUN_TEST(test_tone_curve_contrast);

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

    std::printf("\n  JPEG writer:\n");
    RUN_TEST(test_jpeg_write_creates_file);
    RUN_TEST(test_jpeg_write_quality_affects_size);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
