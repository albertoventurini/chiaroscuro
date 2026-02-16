#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/amaze_desat.h"
#include "raw_mono/amaze_hybrid.h"
#include "raw_mono/amaze_hybrid_wavelet.h"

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

// Test 1: amaze_demosaic() + amaze_desaturate_rgb() matches amaze_desaturate()
// Factored API must produce identical output to monolithic function.
static void test_factored_api_matches_monolithic()
{
    auto mono_direct = raw_mono::amaze_desaturate(TEST_RAW_FILE, true);

    auto rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);
    auto mono_factored = raw_mono::amaze_desaturate_rgb(rgb);

    ASSERT(mono_direct.width == mono_factored.width);
    ASSERT(mono_direct.height == mono_factored.height);
    ASSERT(mono_direct.white_level == mono_factored.white_level);

    float max_err = 0.0f;
    for (size_t i = 0; i < mono_direct.data.size(); ++i) {
        float err = std::fabs(mono_direct.data[i] - mono_factored.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.4f] ", max_err);
    ASSERT(max_err < 0.01f);
}

// Test 2: amaze_desaturate_rgb weight normalisation --
// proportional weights {2,1,0.5} and {4,2,1} produce identical output.
static void test_desaturate_rgb_weight_normalisation()
{
    auto rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);

    float w1[3] = {2.0f, 1.0f, 0.5f};
    float w2[3] = {4.0f, 2.0f, 1.0f};

    auto a = raw_mono::amaze_desaturate_rgb(rgb, w1);
    auto b = raw_mono::amaze_desaturate_rgb(rgb, w2);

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
    auto rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);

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
    auto rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);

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

// Test 5: Hybrid wavelet with neutral channel_weights produces output
// identical to hybrid wavelet without channel_weights (nullptr).
// The gain map with neutral weights is all 1.0, so the mono output must
// be byte-identical to the no-gain-map path.
static void test_hybrid_wavelet_neutral_identity()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    // No apply_colour_filter -- hybrid modes receive neutral buf

    // Without channel_weights (existing code path)
    raw_mono::AmazeHybridWaveletParams params_none;
    auto mono_none = raw_mono::amaze_hybrid_wavelet(TEST_RAW_FILE, buf, params_none);

    // With neutral channel_weights — gain map exported, should be all 1.0
    raw_mono::AmazeHybridWaveletParams params_neutral;
    params_neutral.channel_weights = raw_mono::filter_neutral.weights;
    std::vector<float> gain_map;
    auto mono_neutral = raw_mono::amaze_hybrid_wavelet(TEST_RAW_FILE, buf,
                                                        params_neutral,
                                                        &gain_map);

    ASSERT(mono_none.width == mono_neutral.width);
    ASSERT(mono_none.height == mono_neutral.height);
    ASSERT(mono_none.white_level == mono_neutral.white_level);

    // Gain map should be all 1.0 for neutral filter
    ASSERT(gain_map.size() == mono_neutral.data.size());
    for (size_t i = 0; i < gain_map.size(); ++i)
        ASSERT(gain_map[i] == 1.0f);

    // Mono output should be byte-identical
    float max_err = 0.0f;
    for (size_t i = 0; i < mono_none.data.size(); ++i) {
        float err = std::fabs(mono_none.data[i] - mono_neutral.data[i]);
        if (err > max_err) max_err = err;
    }
    std::printf("[max_err=%.6f] ", max_err);
    ASSERT(max_err == 0.0f);
}

// Test 6: Hybrid wavelet with red filter produces valid output and
// gain map with expected range.
static void test_hybrid_wavelet_red_filter_valid()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    // No apply_colour_filter -- hybrid modes receive neutral buf

    raw_mono::AmazeHybridWaveletParams params;
    params.channel_weights = raw_mono::filter_red.weights;
    std::vector<float> gain_map;
    auto mono = raw_mono::amaze_hybrid_wavelet(TEST_RAW_FILE, buf, params,
                                                &gain_map);

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    // white_level is the direct readout's (WB-inflated, not filter-inflated)
    std::printf("[wl=%.0f] ", mono.white_level);

    // Mono values should be in [0, white_level] (pre-gain-map, neutral)
    for (size_t i = 0; i < mono.data.size(); ++i) {
        ASSERT(mono.data[i] >= 0.0f);
        ASSERT(mono.data[i] <= mono.white_level);
    }

    // Gain map should have reasonable range
    ASSERT(gain_map.size() == mono.data.size());
    double gsum = 0.0;
    float gmin = gain_map[0], gmax = gain_map[0];
    for (size_t i = 0; i < gain_map.size(); ++i) {
        gsum += gain_map[i];
        if (gain_map[i] < gmin) gmin = gain_map[i];
        if (gain_map[i] > gmax) gmax = gain_map[i];
    }
    float gmean = static_cast<float>(gsum / gain_map.size());
    std::printf("[gain mean=%.3f, min=%.3f, max=%.3f] ", gmean, gmin, gmax);

    ASSERT(gmean > 0.7f && gmean < 1.3f);
    ASSERT(gmin < 0.5f);
    ASSERT(gmax > 1.5f);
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
    auto direct_neutral = raw_mono::bayer_to_mono(buf_neutral, 0.0f);

    // Filtered buf (red filter in Bayer domain)
    auto buf_filtered = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf_filtered, img.cam_mul);
    raw_mono::apply_colour_filter(buf_filtered, raw_mono::filter_red.weights);
    auto direct_filtered = raw_mono::bayer_to_mono(buf_filtered, 0.0f);

    // AMaZE: equal-weight for neutral, red-weight for filtered
    auto rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);
    float equal[3] = {1.0f, 1.0f, 1.0f};
    auto amaze_equal = raw_mono::amaze_desaturate_rgb(rgb, equal);
    auto amaze_red = raw_mono::amaze_desaturate_rgb(rgb, raw_mono::filter_red.weights);

    ASSERT(direct_neutral.width == amaze_equal.width);

    float inv_dn = 1.0f / direct_neutral.white_level;
    float inv_ae = 1.0f / amaze_equal.white_level;
    float inv_df = 1.0f / direct_filtered.white_level;
    float inv_ar = 1.0f / amaze_red.white_level;

    double sum_neutral_diff = 0.0, sum_filtered_diff = 0.0;
    size_t n = direct_neutral.data.size();
    for (size_t i = 0; i < n; ++i) {
        sum_neutral_diff  += std::fabs(direct_neutral.data[i] * inv_dn
                                       - amaze_equal.data[i] * inv_ae);
        sum_filtered_diff += std::fabs(direct_filtered.data[i] * inv_df
                                       - amaze_red.data[i] * inv_ar);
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
    std::printf("Integration tests -- amaze hybrid (file: %s):\n", TEST_RAW_FILE);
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
