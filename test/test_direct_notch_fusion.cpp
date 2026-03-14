#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/direct_notch_fusion.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"
#include "wavelet_utils.h"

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

// Build a synthetic ProcessingBuffer.
// sz x sz, RGGB pattern, uniform per-channel values.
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

// =========================================================================
// Test 1: Neutral data — output matches direct readout
// =========================================================================

static void test_neutral_matches_direct()
{
    // All channels equal → alpha=0 everywhere → output = direct readout.
    auto buf = make_uniform_buf(32, 500.0f, 500.0f, 500.0f, 500.0f);

    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 1.0f);
}

// =========================================================================
// Test 2: Perfect reconstruction (wavelet sum = original)
// =========================================================================

static void test_wavelet_perfect_reconstruction()
{
    // For a neutral image (alpha=0), the output should equal the direct
    // readout because: raw scale1 + scales 2+ + lowpass = original.
    auto buf = make_uniform_buf(32, 700.0f, 700.0f, 700.0f, 700.0f);

    auto direct = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    ASSERT(result.width == direct.width);
    ASSERT(result.height == direct.height);

    float max_err = 0.0f;
    for (size_t i = 0; i < direct.data.size(); ++i) {
        float err = std::fabs(result.data[i] - direct.data[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 3: Output dimensions and white level
// =========================================================================

static void test_output_metadata()
{
    auto buf = make_uniform_buf(20, 700.0f, 500.0f, 300.0f, 500.0f);
    buf.white_level = 3841.0f;

    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    ASSERT(result.width == buf.width);
    ASSERT(result.height == buf.height);
    ASSERT(result.white_level == buf.white_level);
    ASSERT(result.data.size() == buf.data.size());
}

// =========================================================================
// Test 4: Output clamping
// =========================================================================

static void test_output_clamping()
{
    auto buf = make_uniform_buf(16, 4000.0f, 4000.0f, 4000.0f, 4000.0f);
    buf.white_level = 4095.0f;

    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= result.white_level);
    }
}

// =========================================================================
// Test 5: Num_scales auto-clamping for small images
// =========================================================================

static void test_scale_auto_clamp()
{
    // 16x16 image with num_scales=5 → should auto-reduce, not crash.
    auto buf = make_uniform_buf(16, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::DirectNotchParams params;
    params.num_scales = 5;

    auto result = raw_mono::bayer_to_mono_direct_notch(buf, params).mono;
    ASSERT(result.width == 16);
    ASSERT(result.height == 16);

    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 1.0f);
}

// =========================================================================
// Test 6: Coloured areas — grid suppression
// =========================================================================

static void test_coloured_grid_suppression()
{
    // Strongly coloured uniform pattern: R=1200, G=600, B=300.
    // Direct readout has a strong grid; direct-notch should suppress it.
    auto buf = make_uniform_buf(32, 1200.0f, 600.0f, 300.0f, 600.0f);

    auto direct = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    // Measure 2x2 block variation in the interior
    int r0 = 14, c0 = 14;
    float dir_min = direct.data[r0 * 32 + c0], dir_max = dir_min;
    float res_min = result.data[r0 * 32 + c0], res_max = res_min;

    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float dv = direct.data[r * 32 + c];
            float rv = result.data[r * 32 + c];
            if (dv < dir_min) dir_min = dv;
            if (dv > dir_max) dir_max = dv;
            if (rv < res_min) res_min = rv;
            if (rv > res_max) res_max = rv;
        }

    float direct_range = dir_max - dir_min;
    float result_range = res_max - res_min;

    // Direct-notch should reduce the grid variation vs raw direct
    ASSERT(result_range < direct_range);
}

// =========================================================================
// Test 7: Mid-frequency detail preservation
// =========================================================================

static void test_midfreq_detail_preserved()
{
    // Create a coloured mosaic with a sinusoidal luminance pattern at
    // period ~4px (scale 2 territory).  The direct-notch fusion should
    // preserve mid-frequency detail since scales 2+ pass through.
    const int sz = 64;
    raw_mono::ProcessingBuffer buf;
    buf.width       = sz;
    buf.height      = sz;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(static_cast<size_t>(sz) * sz);

    for (int r = 0; r < sz; ++r)
        for (int c = 0; c < sz; ++c) {
            int ch = buf.cfa_color(r, c);
            float lum_mod = 100.0f * std::sin(2.0f * 3.14159f * c / 4.0f);
            float base;
            switch (ch) {
            case 0: base = 1200.0f; break;
            case 1: base = 800.0f;  break;
            case 2: base = 400.0f;  break;
            case 3: base = 800.0f;  break;
            default: base = 0.0f;
            }
            buf.data[r * sz + c] = base + lum_mod;
        }

    auto result = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    // Measure sinusoidal amplitude in a central row (avoid borders)
    int mid_r = sz / 2;
    float rmin = result.data[mid_r * sz + 16];
    float rmax = rmin;
    for (int c = 16; c < sz - 16; ++c) {
        float v = result.data[mid_r * sz + c];
        if (v < rmin) rmin = v;
        if (v > rmax) rmax = v;
    }

    // Should preserve a significant fraction of the 200 p-p amplitude
    float result_range = rmax - rmin;
    ASSERT(result_range > 50.0f);
}

// =========================================================================
// Test 8: Shared notch filter kills checkerboard
// =========================================================================

static void test_shared_notch_kills_checkerboard()
{
    // Verify the shared notch_filter_3tap works correctly
    const int W = 32, H = 32;
    const size_t npix = W * H;

    std::vector<float> checker(npix);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            checker[r * W + c] = ((r + c) % 2 == 0) ? 1.0f : -1.0f;

    std::vector<float> tmp(npix);
    std::vector<float> notched(npix);

    raw_mono::detail::notch_filter_3tap(checker.data(), notched.data(),
                                         tmp.data(), W, H);

    // Interior pixels should be near zero
    float max_abs = 0.0f;
    for (int r = 2; r < H - 2; ++r)
        for (int c = 2; c < W - 2; ++c) {
            float v = std::fabs(notched[r * W + c]);
            if (v > max_abs) max_abs = v;
        }
    ASSERT(max_abs < 0.01f);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/filters.h"

static void test_direct_notch_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto mono = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    float fmin = mono.data[0], fmax = mono.data[0];
    for (float v : mono.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);
    ASSERT(fmax <= mono.white_level);
}

static void test_direct_notch_real_file_red_filter()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    auto mono = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    for (float v : mono.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= mono.white_level);
    }
}

static void test_direct_notch_vs_adaptive_gradient()
{
    // Compare gradient magnitude between direct-notch and adaptive.
    // The notch filter on scale 1 attenuates Nyquist-frequency content
    // in coloured areas (grid + finest detail), so direct-notch may have
    // lower raw gradient sum.  This is expected — see the "Potential
    // limitation" section in doc/TASK_DIRECT_NOTCH_FUSION.md.
    // We just verify the output is reasonable (> 50% of adaptive).
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    raw_mono::AdaptiveFusionParams ap;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, ap).mono;

    auto notch = raw_mono::bayer_to_mono_direct_notch(buf).mono;

    // Compute sum of absolute horizontal gradients as a sharpness proxy
    double adap_grad = 0.0, notch_grad = 0.0;
    int W = adaptive.width, H = adaptive.height;
    for (int r = 0; r < H; ++r)
        for (int c = 1; c < W; ++c) {
            size_t idx = static_cast<size_t>(r) * W + c;
            adap_grad  += std::fabs(adaptive.data[idx] - adaptive.data[idx - 1]);
            notch_grad += std::fabs(notch.data[idx] - notch.data[idx - 1]);
        }

    // Sanity check: output should have at least 50% of adaptive's gradient
    ASSERT(notch_grad >= adap_grad * 0.50);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — direct notch fusion:\n");
    RUN_TEST(test_neutral_matches_direct);
    RUN_TEST(test_wavelet_perfect_reconstruction);
    RUN_TEST(test_output_metadata);
    RUN_TEST(test_output_clamping);
    RUN_TEST(test_scale_auto_clamp);
    RUN_TEST(test_coloured_grid_suppression);
    RUN_TEST(test_midfreq_detail_preserved);
    RUN_TEST(test_shared_notch_kills_checkerboard);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — direct notch fusion (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_direct_notch_real_file);
    RUN_TEST(test_direct_notch_real_file_red_filter);
    RUN_TEST(test_direct_notch_vs_adaptive_gradient);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
