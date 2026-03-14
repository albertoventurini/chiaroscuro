#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/demosaic_common.h"
#include "raw_mono/libraw_desat.h"
#include "raw_mono/libraw_hybrid_wavelet.h"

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

// =========================================================================
// Integration tests -- require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/filters.h"

// Test 1: libraw_demosaic() returns mono + RGB consistently
// The mono in the result must match desaturate_rgb(result.rgb).
static void test_factored_api_matches_monolithic()
{
    auto result = raw_mono::libraw_demosaic(TEST_RAW_FILE, true);
    auto mono_factored = raw_mono::desaturate_rgb(result.rgb);

    ASSERT(result.mono.width == mono_factored.width);
    ASSERT(result.mono.height == mono_factored.height);
    ASSERT(result.mono.white_level == mono_factored.white_level);

    float max_err = 0.0f;
    for (size_t i = 0; i < result.mono.data.size(); ++i) {
        float err = std::fabs(result.mono.data[i] - mono_factored.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.4f] ", max_err);
    ASSERT(max_err < 0.01f);
}

// Test 2: desaturate_rgb weight normalisation --
// proportional weights {2,1,0.5} and {4,2,1} produce identical output.
static void test_desaturate_rgb_weight_normalisation()
{
    auto result = raw_mono::libraw_demosaic(TEST_RAW_FILE, true);

    float w1[3] = {2.0f, 1.0f, 0.5f};
    float w2[3] = {4.0f, 2.0f, 1.0f};

    auto a = raw_mono::desaturate_rgb(result.rgb, w1);
    auto b = raw_mono::desaturate_rgb(result.rgb, w2);

    ASSERT(a.width == b.width);
    ASSERT(a.height == b.height);

    float max_err = 0.0f;
    for (size_t i = 0; i < a.data.size(); ++i) {
        float err = std::fabs(a.data[i] - b.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.4f] ", max_err);
    ASSERT(max_err < 0.01f);
}

// Test 3: Gain map for neutral filter is unity -- all values exactly 1.0.
static void test_gain_map_neutral_is_unity()
{
    auto rgb = raw_mono::libraw_demosaic(TEST_RAW_FILE, true).rgb;

    float neutral[3] = {1.0f, 1.0f, 1.0f};
    auto gain = raw_mono::compute_colour_gain_map(rgb, neutral);

    ASSERT(gain.size() == static_cast<size_t>(rgb.width) * rgb.height);

    for (size_t i = 0; i < gain.size(); ++i) {
        ASSERT(gain[i] == 1.0f);
    }
}

// Test 4: Gain map for red filter has expected range --
// mean ~1.0, min < 0.5, max > 1.5.
static void test_gain_map_red_filter_range()
{
    auto rgb = raw_mono::libraw_demosaic(TEST_RAW_FILE, true).rgb;

    float red[3] = {2.0f, 0.7f, 0.25f};
    auto gain = raw_mono::compute_colour_gain_map(rgb, red);

    size_t n = gain.size();
    ASSERT(n > 0);

    double sum = 0.0;
    float gmin = gain[0], gmax = gain[0];
    for (size_t i = 0; i < n; ++i) {
        sum += gain[i];
        if (gain[i] < gmin) gmin = gain[i];
        if (gain[i] > gmax) gmax = gain[i];
    }
    float mean = static_cast<float>(sum / n);

    std::printf("[mean=%.3f, min=%.3f, max=%.3f] ", mean, gmin, gmax);

    // Mean should be approximately 1.0 (natural images are a mix of colours)
    ASSERT(mean > 0.7f && mean < 1.3f);
    // Red filter should darken some regions significantly
    ASSERT(gmin < 0.5f);
    // Red filter should brighten some regions significantly
    ASSERT(gmax > 1.5f);
}

// Test 5: Hybrid wavelet with neutral Bayer filter + no desaturation weights
// produces identical output to unfiltered Bayer + no desaturation weights.
// Neutral Bayer filter is a no-op, so both paths should be identical.
static void test_hybrid_wavelet_neutral_identity()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    // No Bayer filter applied (neutral is identity)

    raw_mono::HybridWaveletParams params;
    auto res_none = raw_mono::libraw_hybrid_wavelet(TEST_RAW_FILE, buf, params);

    // Now with explicit neutral Bayer filter (should be a no-op)
    auto img2 = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img2);
    auto buf2 = raw_mono::subtract_black(img2);
    raw_mono::normalise_channels(buf2, img2.cam_mul);
    raw_mono::apply_colour_filter(buf2, raw_mono::filter_neutral.weights);

    auto res_neutral = raw_mono::libraw_hybrid_wavelet(TEST_RAW_FILE, buf2, params);

    ASSERT(res_none.mono.width == res_neutral.mono.width);
    ASSERT(res_none.mono.height == res_neutral.mono.height);
    ASSERT(res_none.mono.white_level == res_neutral.mono.white_level);

    // Mono output should be identical (neutral Bayer filter is no-op)
    float max_err = 0.0f;
    for (size_t i = 0; i < res_none.mono.data.size(); ++i) {
        float err = std::fabs(res_none.mono.data[i] - res_neutral.mono.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.6f] ", max_err);
    ASSERT(max_err == 0.0f);
}

// Test 6: Hybrid wavelet with red filter via callback produces valid output
// with colour-dependent luminance differences vs neutral.
static void test_hybrid_wavelet_red_filter_valid()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    raw_mono::HybridWaveletParams params;
    auto result = raw_mono::libraw_hybrid_wavelet(TEST_RAW_FILE, buf, params);
    auto mono = result.mono;
    // Apply red filter as gain map (previously done inside the function)
    raw_mono::apply_direct_gain_map(mono, result.rgb, raw_mono::filter_red.weights);

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    std::printf("[wl=%.0f] ", mono.white_level);

    // Mono values should be in [0, white_level]
    for (size_t i = 0; i < mono.data.size(); ++i) {
        ASSERT(mono.data[i] >= 0.0f);
        ASSERT(mono.data[i] <= mono.white_level);
    }

    // Compare with neutral path — red filter should produce different output
    auto img2 = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img2);
    auto buf2 = raw_mono::subtract_black(img2);
    raw_mono::normalise_channels(buf2, img2.cam_mul);
    raw_mono::apply_colour_filter(buf2, raw_mono::filter_neutral.weights);

    raw_mono::HybridWaveletParams params2;
    auto res_neutral = raw_mono::libraw_hybrid_wavelet(TEST_RAW_FILE, buf2, params2);

    double sum_diff = 0.0;
    for (size_t i = 0; i < mono.data.size(); ++i)
        sum_diff += std::fabs(mono.data[i] - res_neutral.mono.data[i]);
    double mean_diff = sum_diff / mono.data.size();
    std::printf("[mean_diff=%.2f] ", mean_diff);

    // Red filter should produce noticeably different output
    ASSERT(mean_diff > 10.0);
}

// Test 7: Neutral-space diff is smaller than filtered-space diff --
// confirms Bayer-domain filter modulation inflates the diff signal.
static void test_neutral_diff_smaller_than_filtered()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);

    // Neutral buf (no filter)
    auto buf_neutral = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf_neutral, img.cam_mul);
    auto direct_neutral = raw_mono::bayer_to_mono(buf_neutral, 0.0f).mono;

    // Filtered buf (red filter in Bayer domain)
    auto buf_filtered = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf_filtered, img.cam_mul);
    raw_mono::apply_colour_filter(buf_filtered, raw_mono::filter_red.weights);
    auto direct_filtered = raw_mono::bayer_to_mono(buf_filtered, 0.0f).mono;

    // LibRaw ref: equal-weight for neutral, red-weight for filtered
    auto rgb = raw_mono::libraw_demosaic(TEST_RAW_FILE, true).rgb;
    float equal[3] = {1.0f, 1.0f, 1.0f};
    auto ref_equal = raw_mono::desaturate_rgb(rgb, equal);
    auto ref_red = raw_mono::desaturate_rgb(rgb, raw_mono::filter_red.weights);

    ASSERT(direct_neutral.width == ref_equal.width);

    float inv_dn = 1.0f / direct_neutral.white_level;
    float inv_ae = 1.0f / ref_equal.white_level;
    float inv_df = 1.0f / direct_filtered.white_level;
    float inv_ar = 1.0f / ref_red.white_level;

    double sum_neutral_diff = 0.0, sum_filtered_diff = 0.0;
    size_t n = direct_neutral.data.size();
    for (size_t i = 0; i < n; ++i) {
        sum_neutral_diff  += std::fabs(direct_neutral.data[i] * inv_dn
                                       - ref_equal.data[i] * inv_ae);
        sum_filtered_diff += std::fabs(direct_filtered.data[i] * inv_df
                                       - ref_red.data[i] * inv_ar);
    }

    double mean_neutral = sum_neutral_diff / n;
    double mean_filtered = sum_filtered_diff / n;
    std::printf("[neutral=%.6f, filtered=%.6f] ", mean_neutral, mean_filtered);

    // Neutral-space diff should be smaller (no Bayer-domain filter modulation)
    ASSERT(mean_neutral <= mean_filtered);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
#ifdef TEST_RAW_FILE
    std::printf("Integration tests -- libraw hybrid (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_factored_api_matches_monolithic);
    RUN_TEST(test_desaturate_rgb_weight_normalisation);
    RUN_TEST(test_gain_map_neutral_is_unity);
    RUN_TEST(test_gain_map_red_filter_range);
    RUN_TEST(test_hybrid_wavelet_neutral_identity);
    RUN_TEST(test_hybrid_wavelet_red_filter_valid);
    RUN_TEST(test_neutral_diff_smaller_than_filtered);
#else
    std::printf("Integration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
