#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "raw_mono/raw_image.h"
#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"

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

// Build a small synthetic RawImage for unit tests.
// 4x4 RGGB, uniform value per channel, black=100, white=4095.
static raw_mono::RawImage make_test_image()
{
    raw_mono::RawImage img;
    img.width       = 4;
    img.height      = 4;
    img.filters     = 0xB4B4B4B4;  // RGGB
    img.top_margin  = 0;
    img.left_margin = 0;

    img.black_level[0] = 100.0f;  // R
    img.black_level[1] = 110.0f;  // G
    img.black_level[2] = 120.0f;  // B
    img.black_level[3] = 110.0f;  // G2
    img.white_level    = 4095.0f;

    // Fill with known values per channel:
    //   R=500, G=600, B=700, G2=600
    // RGGB pattern (4x4):
    //   R   G   R   G
    //   G2  B   G2  B
    //   R   G   R   G
    //   G2  B   G2  B
    img.data.resize(16);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = img.cfa_color(row, col);
            uint16_t val;
            switch (ch) {
            case 0: val = 500; break;   // R
            case 1: val = 600; break;   // G
            case 2: val = 700; break;   // B
            case 3: val = 600; break;   // G2
            default: val = 0;
            }
            img.data[row * 4 + col] = val;
        }
    }

    return img;
}

// =========================================================================
// Unit tests — subtract_black()
// =========================================================================

static void test_subtract_black_dimensions()
{
    auto img = make_test_image();
    auto buf = raw_mono::subtract_black(img);

    ASSERT(buf.width == img.width);
    ASSERT(buf.height == img.height);
    ASSERT(buf.data.size() == img.data.size());
    ASSERT(buf.filters == img.filters);
    ASSERT(buf.top_margin == img.top_margin);
    ASSERT(buf.left_margin == img.left_margin);
}

static void test_subtract_black_values()
{
    auto img = make_test_image();
    auto buf = raw_mono::subtract_black(img);

    // Check each pixel: value should be (raw - black_level[channel]).
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = img.cfa_color(row, col);
            float expected = static_cast<float>(img.data[row * 4 + col])
                           - img.black_level[ch];
            float actual = buf.data[row * 4 + col];
            ASSERT(std::fabs(actual - expected) < 0.01f);
        }
    }
}

static void test_subtract_black_clamps_negative()
{
    auto img = make_test_image();
    // Set one pixel below its black level.
    img.data[0] = 50;  // R channel, black=100 → should clamp to 0

    auto buf = raw_mono::subtract_black(img);
    ASSERT(buf.data[0] == 0.0f);
}

static void test_subtract_black_white_level()
{
    auto img = make_test_image();
    auto buf = raw_mono::subtract_black(img);

    // White level should be original minus minimum black.
    float min_black = 100.0f;  // min of {100, 110, 120, 110}
    float expected_wl = 4095.0f - min_black;
    ASSERT(std::fabs(buf.white_level - expected_wl) < 0.01f);
}

static void test_subtract_black_cfa_preserved()
{
    auto img = make_test_image();
    auto buf = raw_mono::subtract_black(img);

    // ProcessingBuffer::cfa_color should match RawImage::cfa_color.
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            ASSERT(buf.cfa_color(row, col) == img.cfa_color(row, col));
}

// =========================================================================
// Unit tests — linearise()
// =========================================================================

static void test_linearise_noop_when_empty()
{
    auto img = make_test_image();
    // No linearisation table → linearise should be a no-op.
    auto orig_data = img.data;
    raw_mono::linearise(img);
    ASSERT(img.data == orig_data);
}

static void test_linearise_applies_table()
{
    auto img = make_test_image();

    // Build a simple linearisation table: LUT[x] = x * 2 (capped at 65535).
    img.linearisation_table.resize(65536);
    for (int i = 0; i < 65536; ++i)
        img.linearisation_table[i] = static_cast<uint16_t>(
            std::min(i * 2, 65535));

    // Record original values.
    auto orig_data  = img.data;
    float orig_wl   = img.white_level;
    float orig_bl[4];
    for (int ch = 0; ch < 4; ++ch) orig_bl[ch] = img.black_level[ch];

    raw_mono::linearise(img);

    // Each pixel should be doubled.
    for (size_t i = 0; i < img.data.size(); ++i) {
        uint16_t expected = static_cast<uint16_t>(
            std::min(static_cast<int>(orig_data[i]) * 2, 65535));
        ASSERT(img.data[i] == expected);
    }

    // White level should also be doubled.
    uint16_t expected_wl = static_cast<uint16_t>(
        std::min(static_cast<int>(orig_wl) * 2, 65535));
    ASSERT(std::fabs(img.white_level - static_cast<float>(expected_wl)) < 0.01f);

    // Black levels should also be doubled.
    for (int ch = 0; ch < 4; ++ch) {
        float expected_bl = static_cast<float>(static_cast<uint16_t>(
            std::min(static_cast<int>(orig_bl[ch]) * 2, 65535)));
        ASSERT(std::fabs(img.black_level[ch] - expected_bl) < 0.01f);
    }
}

static void test_linearise_then_subtract_black()
{
    auto img = make_test_image();

    // Identity linearisation table (no change).
    img.linearisation_table.resize(65536);
    for (int i = 0; i < 65536; ++i)
        img.linearisation_table[i] = static_cast<uint16_t>(i);

    auto orig_data = img.data;
    raw_mono::linearise(img);

    // Identity table → data unchanged.
    ASSERT(img.data == orig_data);

    // subtract_black should still produce correct results.
    auto buf = raw_mono::subtract_black(img);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = img.cfa_color(row, col);
            float expected = static_cast<float>(img.data[row * 4 + col])
                           - img.black_level[ch];
            ASSERT(std::fabs(buf.data[row * 4 + col] - expected) < 0.01f);
        }
    }
}

// Regression test: with a non-linear LUT, black levels must be linearised
// before subtraction.  Subtracting raw-domain black from linearised pixels
// gives wrong results (the old bug).
static void test_linearise_nonlinear_then_subtract_black()
{
    auto img = make_test_image();
    // Pixel values: R=500, G=600, B=700, G2=600
    // Black levels: R=100, G=110, B=120, G2=110
    // White level:  4095

    // LUT[x] = x * 2.  After linearise():
    //   pixels:      R=1000, G=1200, B=1400, G2=1200
    //   black:       R=200,  G=220,  B=240,  G2=220
    //   white:       8190
    img.linearisation_table.resize(65536);
    for (int i = 0; i < 65536; ++i)
        img.linearisation_table[i] = static_cast<uint16_t>(
            std::min(i * 2, 65535));

    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    // Expected: linearised_pixel - linearised_black.
    // R: 1000 - 200 = 800   (NOT 1000 - 100 = 900, which was the old bug)
    // G: 1200 - 220 = 980
    // B: 1400 - 240 = 1160
    // G2: 1200 - 220 = 980
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = img.cfa_color(row, col);
            float expected;
            switch (ch) {
            case 0: expected = 800.0f;  break;  // R
            case 1: expected = 980.0f;  break;  // G
            case 2: expected = 1160.0f; break;  // B
            case 3: expected = 980.0f;  break;  // G2
            default: expected = 0.0f;
            }
            ASSERT(std::fabs(buf.data[row * 4 + col] - expected) < 0.01f);
        }
    }

    // White level: 8190 - min(200,220,240,220) = 8190 - 200 = 7990
    ASSERT(std::fabs(buf.white_level - 7990.0f) < 0.01f);
}

// =========================================================================
// Unit tests — normalise_channels()
// =========================================================================

// Helper: build a ProcessingBuffer from a RawImage via the existing pipeline.
static raw_mono::ProcessingBuffer make_test_buffer()
{
    auto img = make_test_image();
    return raw_mono::subtract_black(img);
}

static void test_normalise_min_gain_values()
{
    auto buf = make_test_buffer();
    // After subtract_black on make_test_image():
    //   R: 500-100=400, G: 600-110=490, B: 700-120=580, G2: 600-110=490
    // cam_mul = {2.0, 1.0, 1.5, 1.0}
    // min = 1.0 → gains = {2.0, 1.0, 1.5, 1.0}
    float wb[4] = {2.0f, 1.0f, 1.5f, 1.0f};

    bool ok = raw_mono::normalise_channels(buf, wb, raw_mono::NormMethod::min_gain);
    ASSERT(ok);

    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            float base;
            switch (ch) {
            case 0: base = 400.0f; break;
            case 1: base = 490.0f; break;
            case 2: base = 580.0f; break;
            case 3: base = 490.0f; break;
            default: base = 0.0f;
            }
            float gain;
            switch (ch) {
            case 0: gain = 2.0f; break;
            case 1: gain = 1.0f; break;
            case 2: gain = 1.5f; break;
            case 3: gain = 1.0f; break;
            default: gain = 1.0f;
            }
            float expected = base * gain;
            ASSERT(std::fabs(buf.data[row * buf.width + col] - expected) < 0.01f);
        }
    }
}

static void test_normalise_green_method()
{
    auto buf = make_test_buffer();
    // wb = {4.0, 2.0, 3.0, 2.0}
    // green method: divisor = wb[1] = 2.0 → gains = {2.0, 1.0, 1.5, 1.0}
    // Same effective gains as the min_gain test above (since min==green here).
    float wb[4] = {4.0f, 2.0f, 3.0f, 2.0f};

    bool ok = raw_mono::normalise_channels(buf, wb, raw_mono::NormMethod::green);
    ASSERT(ok);

    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            float base;
            switch (ch) {
            case 0: base = 400.0f; break;
            case 1: base = 490.0f; break;
            case 2: base = 580.0f; break;
            case 3: base = 490.0f; break;
            default: base = 0.0f;
            }
            float gain;
            switch (ch) {
            case 0: gain = 2.0f; break;
            case 1: gain = 1.0f; break;
            case 2: gain = 1.5f; break;
            case 3: gain = 1.0f; break;
            default: gain = 1.0f;
            }
            float expected = base * gain;
            ASSERT(std::fabs(buf.data[row * buf.width + col] - expected) < 0.01f);
        }
    }
}

static void test_normalise_min_gain_scaling()
{
    auto buf = make_test_buffer();
    // wb = {6.0, 3.0, 4.5, 3.0} → min=3.0 → gains = {2.0, 1.0, 1.5, 1.0}
    // Verify that the divisor normalisation works (gains identical to above).
    float wb[4] = {6.0f, 3.0f, 4.5f, 3.0f};

    bool ok = raw_mono::normalise_channels(buf, wb, raw_mono::NormMethod::min_gain);
    ASSERT(ok);

    // Spot-check R channel pixel at (0,0): 400 * 2.0 = 800
    ASSERT(std::fabs(buf.data[0] - 800.0f) < 0.01f);
}

static void test_normalise_white_level()
{
    auto buf = make_test_buffer();
    float orig_wl = buf.white_level;
    float wb[4] = {2.0f, 1.0f, 1.5f, 1.0f};

    raw_mono::normalise_channels(buf, wb, raw_mono::NormMethod::min_gain);

    // White level scaled by max gain (2.0).
    ASSERT(std::fabs(buf.white_level - orig_wl * 2.0f) < 0.01f);
}

static void test_normalise_zero_wb_returns_false()
{
    auto buf = make_test_buffer();
    auto orig_data = buf.data;
    float wb[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    bool ok = raw_mono::normalise_channels(buf, wb);
    ASSERT(!ok);
    // Data should be unchanged.
    ASSERT(buf.data == orig_data);
}

static void test_normalise_unity_wb_is_noop()
{
    auto buf = make_test_buffer();
    auto orig_data = buf.data;
    float orig_wl = buf.white_level;
    float wb[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    bool ok = raw_mono::normalise_channels(buf, wb);
    ASSERT(ok);

    // All gains = 1.0 → data unchanged.
    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(std::fabs(buf.data[i] - orig_data[i]) < 0.01f);
    ASSERT(std::fabs(buf.white_level - orig_wl) < 0.01f);
}

// =========================================================================
// Unit tests — apply_colour_filter()
// =========================================================================

static void test_colour_filter_neutral_is_noop()
{
    auto buf = make_test_buffer();
    auto orig_data = buf.data;
    float orig_wl = buf.white_level;

    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(std::fabs(buf.data[i] - orig_data[i]) < 0.01f);
    ASSERT(std::fabs(buf.white_level - orig_wl) < 0.01f);
}

static void test_colour_filter_applies_weights()
{
    auto buf = make_test_buffer();
    // After subtract_black: R=400, G=490, B=580, G2=490
    float weights[4] = {2.0f, 1.0f, 0.5f, 1.0f};

    raw_mono::apply_colour_filter(buf, weights);

    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            float base;
            switch (ch) {
            case 0: base = 400.0f; break;
            case 1: base = 490.0f; break;
            case 2: base = 580.0f; break;
            case 3: base = 490.0f; break;
            default: base = 0.0f;
            }
            float expected = base * weights[ch];
            ASSERT(std::fabs(buf.data[row * buf.width + col] - expected) < 0.01f);
        }
    }
}

static void test_colour_filter_white_level()
{
    auto buf = make_test_buffer();
    float orig_wl = buf.white_level;
    float weights[4] = {2.0f, 1.0f, 0.5f, 1.0f};

    raw_mono::apply_colour_filter(buf, weights);

    // White level scaled by max weight (2.0).
    ASSERT(std::fabs(buf.white_level - orig_wl * 2.0f) < 0.01f);
}

static void test_colour_filter_red_preset()
{
    auto buf = make_test_buffer();
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    // Red pixels boosted (2.0x), green attenuated (0.7x), blue attenuated (0.25x).
    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            float base;
            switch (ch) {
            case 0: base = 400.0f; break;
            case 1: base = 490.0f; break;
            case 2: base = 580.0f; break;
            case 3: base = 490.0f; break;
            default: base = 0.0f;
            }
            float expected = base * raw_mono::filter_red.weights[ch];
            ASSERT(std::fabs(buf.data[row * buf.width + col] - expected) < 0.01f);
        }
    }
}

static void test_colour_filter_after_normalise()
{
    auto buf = make_test_buffer();
    float wb[4] = {2.0f, 1.0f, 1.5f, 1.0f};
    raw_mono::normalise_channels(buf, wb);

    float pre_filter_wl = buf.white_level;
    raw_mono::apply_colour_filter(buf, raw_mono::filter_orange.weights);

    // White level should be scaled by max orange weight (1.5).
    ASSERT(std::fabs(buf.white_level - pre_filter_wl * 1.5f) < 0.01f);

    // Spot-check: R pixel at (0,0).
    // base=400, after normalise (gain 2.0)=800, after orange (weight 1.5)=1200.
    ASSERT(std::fabs(buf.data[0] - 1200.0f) < 0.01f);
}

static void test_find_filter_lookup()
{
    auto* f = raw_mono::find_filter("red");
    ASSERT(f != nullptr);
    ASSERT(f->name == "red");
    ASSERT(std::fabs(f->weights[0] - 2.00f) < 0.01f);

    ASSERT(raw_mono::find_filter("nonexistent") == nullptr);
}

static void test_all_filters_have_positive_weights()
{
    for (int i = 0; i < raw_mono::num_filters; ++i) {
        for (int c = 0; c < 4; ++c)
            ASSERT(raw_mono::all_filters[i].weights[c] > 0.0f);
    }
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

static void test_pipeline_real_file_output_range()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    // All values should be >= 0.
    float fmin = buf.data[0], fmax = buf.data[0];
    for (float v : buf.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);

    // Maximum should be roughly in the ballpark of (white - black).
    ASSERT(fmax <= buf.white_level * 1.1f);  // allow small margin
}

static void test_pipeline_real_file_zero_fraction()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    // Some pixels should be zero (those at or below black level).
    // But not too many — more than 50% zero would indicate a problem.
    size_t zero_count = 0;
    for (float v : buf.data)
        if (v == 0.0f) ++zero_count;

    float zero_frac = static_cast<float>(zero_count) / buf.data.size();
    ASSERT(zero_frac < 0.5f);
}

static void test_pipeline_real_file_white_level()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    // White level should be positive and less than the original.
    ASSERT(buf.white_level > 0.0f);
    ASSERT(buf.white_level < img.white_level);
}

static void test_normalise_real_file_camera_wb()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    float orig_wl = buf.white_level;
    bool ok = raw_mono::normalise_channels(buf, img.cam_mul,
                                           raw_mono::NormMethod::min_gain);
    ASSERT(ok);

    // All values should still be non-negative.
    float fmin = buf.data[0], fmax = buf.data[0];
    for (float v : buf.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);

    // White level should have increased (max gain > 1 for typical cameras).
    ASSERT(buf.white_level >= orig_wl);
}

static void test_normalise_real_file_daylight_wb()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);

    bool ok = raw_mono::normalise_channels(buf, img.pre_mul,
                                           raw_mono::NormMethod::min_gain);
    ASSERT(ok);

    // Sanity: values should be non-negative.
    for (float v : buf.data)
        ASSERT(v >= 0.0f);
}

static void test_colour_filter_real_file_red()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    float pre_wl = buf.white_level;
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    // All values should still be non-negative.
    for (float v : buf.data)
        ASSERT(v >= 0.0f);

    // White level should be scaled by max red weight (2.0).
    ASSERT(std::fabs(buf.white_level - pre_wl * 2.0f) < 0.01f);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — pipeline:\n");
    RUN_TEST(test_subtract_black_dimensions);
    RUN_TEST(test_subtract_black_values);
    RUN_TEST(test_subtract_black_clamps_negative);
    RUN_TEST(test_subtract_black_white_level);
    RUN_TEST(test_subtract_black_cfa_preserved);
    RUN_TEST(test_linearise_noop_when_empty);
    RUN_TEST(test_linearise_applies_table);
    RUN_TEST(test_linearise_then_subtract_black);
    RUN_TEST(test_linearise_nonlinear_then_subtract_black);
    RUN_TEST(test_normalise_min_gain_values);
    RUN_TEST(test_normalise_green_method);
    RUN_TEST(test_normalise_min_gain_scaling);
    RUN_TEST(test_normalise_white_level);
    RUN_TEST(test_normalise_zero_wb_returns_false);
    RUN_TEST(test_normalise_unity_wb_is_noop);
    RUN_TEST(test_colour_filter_neutral_is_noop);
    RUN_TEST(test_colour_filter_applies_weights);
    RUN_TEST(test_colour_filter_white_level);
    RUN_TEST(test_colour_filter_red_preset);
    RUN_TEST(test_colour_filter_after_normalise);
    RUN_TEST(test_find_filter_lookup);
    RUN_TEST(test_all_filters_have_positive_weights);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — pipeline (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_pipeline_real_file_output_range);
    RUN_TEST(test_pipeline_real_file_zero_fraction);
    RUN_TEST(test_pipeline_real_file_white_level);
    RUN_TEST(test_normalise_real_file_camera_wb);
    RUN_TEST(test_normalise_real_file_daylight_wb);
    RUN_TEST(test_colour_filter_real_file_red);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
