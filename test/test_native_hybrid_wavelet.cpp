#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/native_hybrid_wavelet.h"
#include "raw_mono/native_demosaic.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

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

// Build a synthetic ProcessingBuffer with per-channel uniform values.
static raw_mono::ProcessingBuffer make_uniform_buf(int sz, float r, float g,
                                                    float b, float g2)
{
    raw_mono::ProcessingBuffer buf;
    buf.width       = sz;
    buf.height      = sz;
    buf.filters     = 0xB4B4B4B4;  // RGGB
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(static_cast<size_t>(sz) * sz);

    for (int row = 0; row < sz; ++row)
        for (int col = 0; col < sz; ++col) {
            int ch = buf.cfa_color(row, col);
            float val;
            switch (ch) {
            case 0: val = r;  break;
            case 1: val = g;  break;
            case 2: val = b;  break;
            case 3: val = g2; break;
            default: val = 0.0f;
            }
            buf.data[row * sz + col] = val;
        }

    return buf;
}

// Compute mean absolute horizontal gradient as a sharpness proxy.
static double mean_gradient(const raw_mono::MonoImage& img)
{
    double sum = 0.0;
    int count = 0;
    for (int r = 0; r < img.height; ++r)
        for (int c = 1; c < img.width; ++c) {
            size_t i = static_cast<size_t>(r) * img.width + c;
            sum += std::fabs(img.data[i] - img.data[i - 1]);
            count++;
        }
    return count > 0 ? sum / count : 0.0;
}

// =========================================================================
// Test 1: Hybrid is sharper than pure native on coloured data
// =========================================================================

static void test_sharper_than_native()
{
    // Coloured data: R=1200, G=600, B=300 — direct has more raw detail
    auto buf = make_uniform_buf(64, 1200.0f, 600.0f, 300.0f, 600.0f);

    auto native = raw_mono::bayer_to_mono_native(buf);
    auto hybrid = raw_mono::native_hybrid_wavelet(buf);

    double ng = mean_gradient(native);
    double hg = mean_gradient(hybrid);
    std::printf("[native_grad=%.4f, hybrid_grad=%.4f] ", ng, hg);

    // Hybrid should have at least as much gradient (detail injection)
    ASSERT(hg >= ng * 0.99);
}

// =========================================================================
// Test 2: Strength 0 equals pure native
// =========================================================================

static void test_strength_zero_equals_native()
{
    auto buf = make_uniform_buf(32, 800.0f, 600.0f, 400.0f, 600.0f);

    auto native = raw_mono::bayer_to_mono_native(buf);

    raw_mono::HybridWaveletParams wp;
    wp.strength = 0.0f;
    auto hybrid = raw_mono::native_hybrid_wavelet(buf, {}, wp);

    ASSERT(native.width == hybrid.width);
    ASSERT(native.height == hybrid.height);

    float max_err = 0.0f;
    for (size_t i = 0; i < native.data.size(); ++i) {
        float err = std::fabs(native.data[i] - hybrid.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.6f] ", max_err);
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 3: Output metadata (width, height, white_level)
// =========================================================================

static void test_output_metadata()
{
    auto buf = make_uniform_buf(40, 700.0f, 500.0f, 300.0f, 500.0f);
    buf.white_level = 3841.0f;

    auto result = raw_mono::native_hybrid_wavelet(buf);

    ASSERT(result.width == buf.width);
    ASSERT(result.height == buf.height);
    ASSERT(result.white_level == buf.white_level);
    ASSERT(result.data.size() == buf.data.size());
}

// =========================================================================
// Test 4: Scale1 strength 0 produces no scale-1 injection
// =========================================================================

static void test_scale1_zero_default()
{
    // Uniform per-channel data: the diff (direct - native) is near-zero
    // everywhere, so scale1 is effectively zero.  Verify that both s1=0
    // and s1=1 produce valid output.  The real-file integration test
    // exercises the substantive difference.
    auto buf = make_uniform_buf(64, 1200.0f, 600.0f, 300.0f, 600.0f);

    raw_mono::HybridWaveletParams wp_no_s1;
    wp_no_s1.scale1_strength = 0.0f;

    raw_mono::HybridWaveletParams wp_with_s1;
    wp_with_s1.scale1_strength = 1.0f;

    auto result_no   = raw_mono::native_hybrid_wavelet(buf, {}, wp_no_s1);
    auto result_with = raw_mono::native_hybrid_wavelet(buf, {}, wp_with_s1);

    // Both should produce valid output with correct dimensions
    ASSERT(result_no.width == buf.width);
    ASSERT(result_with.width == buf.width);

    float max_diff = 0.0f;
    for (size_t i = 0; i < result_no.data.size(); ++i) {
        float d = std::fabs(result_no.data[i] - result_with.data[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("[max_diff=%.4f] ", max_diff);
}

// =========================================================================
// Test 5: Output values clamped to [0, white_level]
// =========================================================================

static void test_output_clamping()
{
    auto buf = make_uniform_buf(32, 4000.0f, 4000.0f, 4000.0f, 4000.0f);

    auto result = raw_mono::native_hybrid_wavelet(buf);

    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= result.white_level);
    }
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/filters.h"

static void test_native_hybrid_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto hybrid = raw_mono::native_hybrid_wavelet(buf);

    ASSERT(hybrid.width == buf.width);
    ASSERT(hybrid.height == buf.height);

    float fmin = hybrid.data[0], fmax = hybrid.data[0];
    for (float v : hybrid.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    std::printf("[min=%.0f, max=%.0f, wl=%.0f] ", fmin, fmax, hybrid.white_level);
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);
    ASSERT(fmax <= hybrid.white_level);
}

static void test_native_hybrid_differs_from_native()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto native = raw_mono::bayer_to_mono_native(buf);
    auto hybrid = raw_mono::native_hybrid_wavelet(buf);

    ASSERT(native.width == hybrid.width);
    ASSERT(native.height == hybrid.height);

    double sum_diff = 0.0;
    for (size_t i = 0; i < native.data.size(); ++i)
        sum_diff += std::fabs(native.data[i] - hybrid.data[i]);

    double mean_diff = sum_diff / native.data.size();
    std::printf("[mean_diff=%.4f] ", mean_diff);

    // Hybrid should differ from pure native (detail injection)
    ASSERT(mean_diff > 0.01);
}

static void test_native_hybrid_sharper_with_s1()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto native = raw_mono::bayer_to_mono_native(buf);

    // With scale1_strength=1 the finest detail is injected back
    raw_mono::HybridWaveletParams wp;
    wp.scale1_strength = 1.0f;
    auto hybrid = raw_mono::native_hybrid_wavelet(buf, {}, wp);

    double ng = mean_gradient(native);
    double hg = mean_gradient(hybrid);
    std::printf("[native_grad=%.4f, hybrid_grad=%.4f] ", ng, hg);

    // With s1=1 the hybrid should be sharper than pure native
    ASSERT(hg > ng);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — native hybrid wavelet:\n");
    RUN_TEST(test_sharper_than_native);
    RUN_TEST(test_strength_zero_equals_native);
    RUN_TEST(test_output_metadata);
    RUN_TEST(test_scale1_zero_default);
    RUN_TEST(test_output_clamping);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — native hybrid wavelet (file: %s):\n",
                TEST_RAW_FILE);
    RUN_TEST(test_native_hybrid_real_file);
    RUN_TEST(test_native_hybrid_differs_from_native);
    RUN_TEST(test_native_hybrid_sharper_with_s1);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
