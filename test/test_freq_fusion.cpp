#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "raw_mono/freq_fusion.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/bayer_to_mono.h"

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
// Test 1: Identity reconstruction (rb_base=1.0)
// =========================================================================

static void test_identity_reconstruction()
{
    // With rb_base=1.0, all per-scale weights = 1.0 in coloured areas,
    // and all weights = 1.0 in neutral areas.
    // The output should be nearly identical to the input.
    auto buf = make_uniform_buf(32, 1000.0f, 800.0f, 600.0f, 800.0f);

    raw_mono::FreqFusionParams params;
    params.rb_base = 1.0f;  // all weights = 1.0
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(mono.white_level == buf.white_level);

    // Check that output ≈ input (within FP tolerance from wavelet decomposition)
    float max_err = 0.0f;
    for (size_t i = 0; i < buf.data.size(); ++i) {
        float err = std::fabs(mono.data[i] - buf.data[i]);
        if (err > max_err) max_err = err;
    }
    // Wavelet decomposition/reconstruction should be nearly lossless.
    // Allow a small tolerance for FP accumulation.
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 2: Identity for uniform (neutral) mosaic
// =========================================================================

static void test_uniform_neutral_identity()
{
    // All channels = 500.0 → alpha = 0, all detail planes = 0.
    // Output should be exactly the input value everywhere.
    auto buf = make_uniform_buf(16, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::FreqFusionParams params;
    params.rb_base = 0.0f;  // doesn't matter: alpha=0 → all weights 1.0
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(std::fabs(mono.data[i] - 500.0f) < 0.01f);
}

// =========================================================================
// Test 3: Grid suppression on strongly coloured pattern
// =========================================================================

static void test_grid_suppression_coloured()
{
    // R=1000, G=500, B=250 → strongly coloured → alpha ≈ 1.
    // With rb_base=0.0, R/B detail at finest scale is completely suppressed.
    // The output should have less pixel-to-pixel variation (grid) than input.
    auto buf = make_uniform_buf(32, 1000.0f, 500.0f, 250.0f, 500.0f);

    raw_mono::FreqFusionParams params;
    params.rb_base = 0.0f;  // maximum grid suppression
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    // Compute input variation in an interior 2×2 block
    int r0 = 14, c0 = 14;
    float in_min = buf.data[r0 * 32 + c0], in_max = in_min;
    float out_min = mono.data[r0 * 32 + c0], out_max = out_min;
    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float iv = buf.data[r * 32 + c];
            float ov = mono.data[r * 32 + c];
            if (iv < in_min) in_min = iv;
            if (iv > in_max) in_max = iv;
            if (ov < out_min) out_min = ov;
            if (ov > out_max) out_max = ov;
        }

    float input_range  = in_max - in_min;
    float output_range = out_max - out_min;

    ASSERT(input_range > 0.0f);          // sanity: channels differ
    ASSERT(output_range < input_range);  // grid suppressed
}

// =========================================================================
// Test 3b: rb_base=1.0 preserves grid
// =========================================================================

static void test_rb_base_1_preserves_grid()
{
    // With rb_base=1.0, even coloured areas keep all channels at full weight.
    // The output grid should match the input.
    auto buf = make_uniform_buf(32, 1000.0f, 500.0f, 250.0f, 500.0f);

    raw_mono::FreqFusionParams params;
    params.rb_base = 1.0f;
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    float max_err = 0.0f;
    for (size_t i = 0; i < buf.data.size(); ++i) {
        float err = std::fabs(mono.data[i] - buf.data[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 4: Neutral areas preserve all-channel detail
// =========================================================================

static void test_neutral_preserves_detail()
{
    // Uniform channel values (R=G=B=G2) + high-frequency luminance pattern.
    // Alpha ≈ 0 → all weights 1.0 → detail preserved regardless of rb_base.
    int sz = 32;
    raw_mono::ProcessingBuffer buf;
    buf.width       = sz;
    buf.height      = sz;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(static_cast<size_t>(sz) * sz);

    // Block-level luminance pattern: alternate 2×2 blocks between 500 and 600.
    // Within each 2×2 cell all channels have the same value → alpha=0.
    // Spatial variation exists at block level → detail coefficients are nonzero.
    for (int r = 0; r < sz; ++r)
        for (int c = 0; c < sz; ++c) {
            int block_r = r / 2;
            int block_c = c / 2;
            float val = ((block_r + block_c) % 2 == 0) ? 500.0f : 600.0f;
            buf.data[r * sz + c] = val;
        }

    raw_mono::FreqFusionParams params;
    params.rb_base = 0.0f;  // max suppression — but alpha=0 so shouldn't matter
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    // Output should closely match input (alpha=0, all weights 1.0)
    float max_err = 0.0f;
    for (size_t i = 0; i < buf.data.size(); ++i) {
        float err = std::fabs(mono.data[i] - buf.data[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT(max_err < 0.1f);
}

// =========================================================================
// Test 5: Mixed scene (neutral + coloured regions)
// =========================================================================

static void test_mixed_scene()
{
    // Left half: neutral (R=G=B=500), right half: coloured (R=1000, G=500, B=250).
    // Verify: left preserves detail, right suppresses grid.
    int sz = 32;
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
            if (c < sz / 2) {
                // Neutral region
                buf.data[r * sz + c] = 500.0f;
            } else {
                // Coloured region
                switch (ch) {
                case 0: buf.data[r * sz + c] = 1000.0f; break;
                case 1: buf.data[r * sz + c] = 500.0f;  break;
                case 2: buf.data[r * sz + c] = 250.0f;  break;
                case 3: buf.data[r * sz + c] = 500.0f;  break;
                }
            }
        }

    raw_mono::FreqFusionParams params;
    params.rb_base = 0.0f;
    params.num_scales = 4;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    // Neutral region (left, interior): output ≈ input (500)
    for (int r = 4; r < sz - 4; ++r)
        for (int c = 2; c < sz / 2 - 4; ++c)
            ASSERT(std::fabs(mono.data[r * sz + c] - 500.0f) < 1.0f);

    // Coloured region (right, interior 2×2 block): reduced variation
    int r0 = 14, c0 = sz - 6;
    float in_min = buf.data[r0 * sz + c0], in_max = in_min;
    float out_min = mono.data[r0 * sz + c0], out_max = out_min;
    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float iv = buf.data[r * sz + c];
            float ov = mono.data[r * sz + c];
            if (iv < in_min) in_min = iv;
            if (iv > in_max) in_max = iv;
            if (ov < out_min) out_min = ov;
            if (ov > out_max) out_max = ov;
        }

    float input_range  = in_max - in_min;
    float output_range = out_max - out_min;
    ASSERT(input_range > 0.0f);
    ASSERT(output_range < input_range);
}

// =========================================================================
// Test 6: Different scale counts produce valid output
// =========================================================================

static void test_scale_count_2()
{
    auto buf = make_uniform_buf(16, 800.0f, 600.0f, 400.0f, 600.0f);

    raw_mono::FreqFusionParams params;
    params.num_scales = 2;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;
    ASSERT(mono.width == 16);
    ASSERT(mono.height == 16);
    ASSERT(mono.data.size() == 256);

    // All values should be positive
    for (float v : mono.data)
        ASSERT(v > 0.0f);
}

static void test_scale_count_6()
{
    // Need a larger image for 6 scales (max reach = 2*2^5 = 64)
    auto buf = make_uniform_buf(128, 800.0f, 600.0f, 400.0f, 600.0f);

    raw_mono::FreqFusionParams params;
    params.num_scales = 6;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;
    ASSERT(mono.width == 128);
    ASSERT(mono.height == 128);

    for (float v : mono.data)
        ASSERT(v > 0.0f);
}

// =========================================================================
// Test 7: Auto-clamping of num_scales for small images
// =========================================================================

static void test_scale_auto_clamp()
{
    // 8×8 image with num_scales=6 → should auto-clamp to a smaller value.
    // Just verify no crash and valid output.
    auto buf = make_uniform_buf(8, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::FreqFusionParams params;
    params.num_scales = 6;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;
    ASSERT(mono.width == 8);
    ASSERT(mono.height == 8);

    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(std::fabs(mono.data[i] - 500.0f) < 0.1f);
}

// =========================================================================
// Test 8: Output dimensions and white level
// =========================================================================

static void test_output_metadata()
{
    auto buf = make_uniform_buf(20, 700.0f, 500.0f, 300.0f, 500.0f);
    buf.white_level = 3841.0f;

    raw_mono::FreqFusionParams params;
    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(mono.white_level == buf.white_level);
    ASSERT(mono.data.size() == buf.data.size());
}

// =========================================================================
// Test 9: Non-negative output
// =========================================================================

static void test_non_negative_output()
{
    auto buf = make_uniform_buf(32, 1000.0f, 200.0f, 50.0f, 200.0f);

    raw_mono::FreqFusionParams params;
    params.rb_base = 0.0f;

    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    // The algorithm doesn't clamp explicitly, but with valid input
    // the output should be non-negative.
    bool has_negative = false;
    for (float v : mono.data)
        if (v < -1.0f) has_negative = true;  // allow tiny FP errors

    // This is an observation test — if the algorithm produces significant
    // negatives, we need to investigate.
    ASSERT(!has_negative);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/filters.h"

static void test_freq_fusion_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    raw_mono::FreqFusionParams params;
    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    float fmin = mono.data[0], fmax = mono.data[0];
    for (float v : mono.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= -1.0f);  // allow tiny FP errors
    ASSERT(fmax > 0.0f);
    ASSERT(fmax <= mono.white_level * 1.05f);
}

static void test_freq_fusion_real_file_red_filter()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    raw_mono::FreqFusionParams params;
    auto mono = raw_mono::bayer_to_mono_frequency(buf, params).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    for (float v : mono.data)
        ASSERT(v >= -1.0f);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — frequency fusion:\n");
    RUN_TEST(test_identity_reconstruction);
    RUN_TEST(test_uniform_neutral_identity);
    RUN_TEST(test_grid_suppression_coloured);
    RUN_TEST(test_rb_base_1_preserves_grid);
    RUN_TEST(test_neutral_preserves_detail);
    RUN_TEST(test_mixed_scene);
    RUN_TEST(test_scale_count_2);
    RUN_TEST(test_scale_count_6);
    RUN_TEST(test_scale_auto_clamp);
    RUN_TEST(test_output_metadata);
    RUN_TEST(test_non_negative_output);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — frequency fusion (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_freq_fusion_real_file);
    RUN_TEST(test_freq_fusion_real_file_red_filter);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
