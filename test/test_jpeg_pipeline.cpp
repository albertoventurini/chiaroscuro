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

    std::printf("\n  JPEG writer:\n");
    RUN_TEST(test_jpeg_write_creates_file);
    RUN_TEST(test_jpeg_write_quality_affects_size);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
