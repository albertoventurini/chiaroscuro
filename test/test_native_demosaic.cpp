#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/native_demosaic.h"
#include "raw_mono/demosaic_common.h"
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
// Test 1: Neutral data — output close to direct readout
// =========================================================================

static void test_neutral_close_to_direct()
{
    // All channels equal → alpha=0 → output = direct readout (cfa[r,c])
    auto buf = make_uniform_buf(32, 500.0f, 500.0f, 500.0f, 500.0f);

    // Disable xtalk: synthetic uniform data has no spectral crosstalk to correct
    raw_mono::NativeDemosaicParams params;
    params.xtalk_correct = false;
    auto result = raw_mono::bayer_to_mono_native(buf, params).mono;

    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 2.0f);
}

// =========================================================================
// Test 2: Output dimensions and white level
// =========================================================================

static void test_output_metadata()
{
    auto buf = make_uniform_buf(20, 700.0f, 500.0f, 300.0f, 500.0f);
    buf.white_level = 3841.0f;

    auto result = raw_mono::bayer_to_mono_native(buf).mono;

    ASSERT(result.width == buf.width);
    ASSERT(result.height == buf.height);
    ASSERT(result.white_level == buf.white_level);
    ASSERT(result.data.size() == buf.data.size());
}

// =========================================================================
// Test 3: Output clamping — all values in [0, white_level]
// =========================================================================

static void test_output_clamping()
{
    auto buf = make_uniform_buf(32, 4000.0f, 4000.0f, 4000.0f, 4000.0f);
    buf.white_level = 4095.0f;

    auto result = raw_mono::bayer_to_mono_native(buf).mono;

    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= result.white_level);
    }
}

// =========================================================================
// Test 4: Small image — doesn't crash (border fallback handles everything)
// =========================================================================

static void test_small_image()
{
    // 12x12: everything is within BORDER=5 → all border fallback
    auto buf = make_uniform_buf(12, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::NativeDemosaicParams params;
    params.xtalk_correct = false;
    auto result = raw_mono::bayer_to_mono_native(buf, params).mono;

    ASSERT(result.width == 12);
    ASSERT(result.height == 12);
    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 2.0f);
}

// =========================================================================
// Test 5: Coloured areas — grid suppression
// =========================================================================

static void test_coloured_grid_suppression()
{
    // Strongly coloured: R=1200, G=600, B=300 → big grid in direct readout
    auto buf = make_uniform_buf(32, 1200.0f, 600.0f, 300.0f, 600.0f);

    auto direct = raw_mono::bayer_to_mono(buf).mono;
    auto result = raw_mono::bayer_to_mono_native(buf).mono;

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

    // Native demosaic should reduce grid variation vs raw direct readout
    ASSERT(result_range < direct_range);
}

// =========================================================================
// Test 6: Green sites — G_est equals raw value
// =========================================================================

static void test_green_channel_passthrough()
{
    // At green sites, G_est = cfa[r,c] exactly.  For NEUTRAL data
    // (alpha=0), the output at green sites should equal the raw value.
    // All channels equal → truly neutral → alpha=0.
    auto buf = make_uniform_buf(32, 700.0f, 700.0f, 700.0f, 700.0f);

    raw_mono::NativeDemosaicParams params;
    params.xtalk_correct = false;
    auto result = raw_mono::bayer_to_mono_native(buf, params).mono;

    // Check green sites in the interior
    for (int r = 6; r < 26; ++r)
        for (int c = 6; c < 26; ++c) {
            int ch = buf.cfa_color(r, c);
            if (ch == 1 || ch == 3) {
                float expected = buf.data[r * 32 + c];
                ASSERT(std::fabs(result.data[r * 32 + c] - expected) < 2.0f);
            }
        }
}

// =========================================================================
// Test 7: Luminance formula — L = G - w_R*dGR - w_B*dGB
// =========================================================================

static void test_luminance_formula()
{
    // For a coloured uniform pattern with alpha=1 (full demosaic):
    // L = G_est - (1/3)*dGR - (1/3)*dGB
    //   = G_est - (1/3)*(G_est - R) - (1/3)*(G_est - B)
    //   = G_est - G_est/3 + R/3 - G_est/3 + B/3
    //   = G_est/3 + R/3 + B/3 = (R + G + B) / 3
    // For R=1200, G=600, B=300: expected ≈ (1200+600+300)/3 = 700
    auto buf = make_uniform_buf(64, 1200.0f, 600.0f, 300.0f, 600.0f);

    // Force equal luminance weights and high alpha for full correction
    raw_mono::NativeDemosaicParams params;
    params.xtalk_correct = false;
    params.lum_weight_r = 1.0f / 3.0f;  // equal weighting: L = (R+G+B)/3
    params.lum_weight_b = 1.0f / 3.0f;
    auto result = raw_mono::bayer_to_mono_native(buf, params).mono;

    // Check interior pixels (avoid border effects)
    double sum = 0.0;
    int count = 0;
    for (int r = 10; r < 54; ++r)
        for (int c = 10; c < 54; ++c) {
            sum += result.data[r * 64 + c];
            count++;
        }
    float avg = static_cast<float>(sum / count);

    // Average should be close to (1200+600+300)/3 = 700
    ASSERT(std::fabs(avg - 700.0f) < 30.0f);
}

// =========================================================================
// Test 8: Notch filter no longer needed — checkerboard suppressed by demosaic
// =========================================================================

static void test_demosaic_suppresses_checkerboard()
{
    // Mildly coloured uniform input — the demosaic alone should produce
    // low checkerboard variation without any alpha/notch machinery.
    auto buf = make_uniform_buf(64, 550.0f, 500.0f, 450.0f, 500.0f);

    auto result = raw_mono::bayer_to_mono_native(buf).mono;

    // Measure 2x2 block variation in the interior — checkerboard shows
    // as alternating high/low values within every 2x2 block.
    float max_variation = 0.0f;
    for (int r = 12; r < 52; r += 2)
        for (int c = 12; c < 52; c += 2) {
            float v00 = result.data[r * 64 + c];
            float v01 = result.data[r * 64 + c + 1];
            float v10 = result.data[(r+1) * 64 + c];
            float v11 = result.data[(r+1) * 64 + c + 1];
            float lo = std::min(std::min(v00, v01), std::min(v10, v11));
            float hi = std::max(std::max(v00, v01), std::max(v10, v11));
            max_variation = std::max(max_variation, hi - lo);
        }

    // For a uniform mildly-coloured input, checkerboard should be
    // well suppressed — max 2x2 variation under 5 DN.
    ASSERT(max_variation < 5.0f);
}

// =========================================================================
// Test 9: Native RGB output dimensions
// =========================================================================

static void test_native_rgb_dimensions()
{
    auto buf = make_uniform_buf(32, 500.0f, 500.0f, 500.0f, 500.0f);
    auto result = raw_mono::bayer_to_mono_native(buf);

    ASSERT(result.rgb.width == buf.width);
    ASSERT(result.rgb.height == buf.height);
    ASSERT(result.rgb.data.size() ==
           static_cast<size_t>(buf.width) * buf.height * 3);
}

// =========================================================================
// Test 11: Uniform Bayer → RGB channels approximately equal
// =========================================================================

static void test_native_rgb_values_uniform()
{
    auto buf = make_uniform_buf(32, 500.0f, 500.0f, 500.0f, 500.0f);
    raw_mono::NativeDemosaicParams params;
    params.xtalk_correct = false;
    auto result = raw_mono::bayer_to_mono_native(buf, params);

    // Interior pixels should have R ≈ G ≈ B
    for (int r = 8; r < 24; ++r)
        for (int c = 8; c < 24; ++c) {
            size_t i = (static_cast<size_t>(r) * 32 + c) * 3;
            float rv = static_cast<float>(result.rgb.data[i + 0]);
            float gv = static_cast<float>(result.rgb.data[i + 1]);
            float bv = static_cast<float>(result.rgb.data[i + 2]);
            ASSERT(std::fabs(rv - gv) < 200.0f);  // tolerance for interpolation
            ASSERT(std::fabs(gv - bv) < 200.0f);
        }
}

// =========================================================================
// Test 12: Coloured Bayer → RGB preserves channel ordering
// =========================================================================

static void test_native_rgb_colour_separation()
{
    // R > G > B in Bayer → RGB means should follow same ordering
    auto buf = make_uniform_buf(64, 1200.0f, 600.0f, 300.0f, 600.0f);
    auto result = raw_mono::bayer_to_mono_native(buf);

    double sum_r = 0, sum_g = 0, sum_b = 0;
    int count = 0;
    for (int r = 12; r < 52; ++r)
        for (int c = 12; c < 52; ++c) {
            size_t i = (static_cast<size_t>(r) * 64 + c) * 3;
            sum_r += result.rgb.data[i + 0];
            sum_g += result.rgb.data[i + 1];
            sum_b += result.rgb.data[i + 2];
            count++;
        }
    float mean_r = static_cast<float>(sum_r / count);
    float mean_g = static_cast<float>(sum_g / count);
    float mean_b = static_cast<float>(sum_b / count);

    ASSERT(mean_r > mean_g);
    ASSERT(mean_g > mean_b);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/filters.h"
#include "demosaic_truth.h"

static void test_native_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto mono = raw_mono::bayer_to_mono_native(buf).mono;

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

static void test_native_real_file_red_filter()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    auto mono = raw_mono::bayer_to_mono_native(buf).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    for (float v : mono.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= mono.white_level);
    }
}

static void test_native_rgb_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto result = raw_mono::bayer_to_mono_native(buf);

    ASSERT(result.rgb.width == buf.width);
    ASSERT(result.rgb.height == buf.height);
    ASSERT(result.rgb.data.size() ==
           static_cast<size_t>(buf.width) * buf.height * 3);

    // All values in [0, 65535], non-zero means for all channels
    double sum_r = 0, sum_g = 0, sum_b = 0;
    size_t npix = static_cast<size_t>(result.rgb.width) * result.rgb.height;
    for (size_t i = 0; i < npix; ++i) {
        uint16_t rv = result.rgb.data[i * 3 + 0];
        uint16_t gv = result.rgb.data[i * 3 + 1];
        uint16_t bv = result.rgb.data[i * 3 + 2];
        ASSERT(rv <= 65535);
        ASSERT(gv <= 65535);
        ASSERT(bv <= 65535);
        sum_r += rv;
        sum_g += gv;
        sum_b += bv;
    }
    ASSERT(sum_r / npix > 0.0);
    ASSERT(sum_g / npix > 0.0);
    ASSERT(sum_b / npix > 0.0);
}

// The raw mosaic read directly as mono carries the whole colour pattern as
// error; a demosaic that does not get closer to the true picture than that is
// not doing its job.  Judged on a picture whose true RGB is known.
static void test_native_closer_to_truth_than_mosaic()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    auto truth = make_demosaic_truth(img, buf);
    const auto& m = truth.mosaic;

    // The target is the mono native aims for: its own luminance weights.
    raw_mono::NativeDemosaicParams params;
    auto target = truth.mono(params.lum_weight_r,
                             1.0f - params.lum_weight_r - params.lum_weight_b,
                             params.lum_weight_b);

    auto direct = raw_mono::bayer_to_mono(m).mono;
    auto native = raw_mono::bayer_to_mono_native(m, params).mono;

    double direct_db = psnr_vs_truth(direct.data, target, m.width, m.height,
                                     m.white_level);
    double native_db = psnr_vs_truth(native.data, target, m.width, m.height,
                                     m.white_level);
    std::printf("\n    PSNR vs truth: native=%.2f dB, mosaic=%.2f dB\n    ",
                native_db, direct_db);
    ASSERT(native_db > direct_db);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — native demosaic:\n");
    RUN_TEST(test_neutral_close_to_direct);
    RUN_TEST(test_output_metadata);
    RUN_TEST(test_output_clamping);
    RUN_TEST(test_small_image);
    RUN_TEST(test_coloured_grid_suppression);
    RUN_TEST(test_green_channel_passthrough);
    RUN_TEST(test_luminance_formula);
    RUN_TEST(test_demosaic_suppresses_checkerboard);
    RUN_TEST(test_native_rgb_dimensions);
    RUN_TEST(test_native_rgb_values_uniform);
    RUN_TEST(test_native_rgb_colour_separation);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — native demosaic (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_native_real_file);
    RUN_TEST(test_native_real_file_red_filter);
    RUN_TEST(test_native_rgb_real_file);
    RUN_TEST(test_native_closer_to_truth_than_mosaic);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
