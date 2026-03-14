#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "raw_mono/raw_image.h"
#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/noise_profile.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/gaussian_blur.h"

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

// Simulate a camera (like Fujifilm XF10) where the black level is stored
// entirely in the per-position cblack pattern rather than color.black.
// After load_raw folds the pattern into per-channel black_level[], the
// subtract_black step should remove the pedestal completely.
static void test_subtract_black_with_pedestal()
{
    raw_mono::RawImage img;
    img.width       = 4;
    img.height      = 4;
    img.filters     = 0xB4B4B4B4;  // RGGB
    img.top_margin  = 0;
    img.left_margin = 0;

    // Simulate Fujifilm-style black: 1024 pedestal folded into black_level
    // (load_raw now does this from cblack[6+])
    img.black_level[0] = 1024.0f;  // R
    img.black_level[1] = 1024.0f;  // G
    img.black_level[2] = 1024.0f;  // B
    img.black_level[3] = 1024.0f;  // G2
    img.white_level    = 15872.0f;

    // Pixel values: pedestal (1024) + signal.
    // R=1024+500, G=1024+800, B=1024+600, G2=1024+800
    img.data.resize(16);
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = img.cfa_color(row, col);
            uint16_t val;
            switch (ch) {
            case 0: val = 1524; break;  // R: 1024 + 500
            case 1: val = 1824; break;  // G: 1024 + 800
            case 2: val = 1624; break;  // B: 1024 + 600
            case 3: val = 1824; break;  // G2: 1024 + 800
            default: val = 0;
            }
            img.data[row * 4 + col] = val;
        }
    }

    auto buf = raw_mono::subtract_black(img);

    // After subtraction, values should be pure signal (no pedestal).
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            int ch = buf.cfa_color(row, col);
            float expected;
            switch (ch) {
            case 0: expected = 500.0f; break;
            case 1: expected = 800.0f; break;
            case 2: expected = 600.0f; break;
            case 3: expected = 800.0f; break;
            default: expected = 0.0f;
            }
            ASSERT(std::fabs(buf.data[row * 4 + col] - expected) < 0.01f);
        }
    }

    // White level should be reduced by the pedestal.
    ASSERT(std::fabs(buf.white_level - (15872.0f - 1024.0f)) < 0.01f);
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

    // White level should be scaled by max orange weight (0.90).
    ASSERT(std::fabs(buf.white_level - pre_filter_wl * 0.90f) < 0.01f);

    // Spot-check: R pixel at (0,0).
    // base=400, after normalise (gain 2.0)=800, after orange (weight 0.90)=720.
    ASSERT(std::fabs(buf.data[0] - 720.0f) < 0.01f);
}

static void test_find_filter_lookup()
{
    auto* f = raw_mono::find_filter("red");
    ASSERT(f != nullptr);
    ASSERT(f->name == "red");
    ASSERT(std::fabs(f->weights[0] - 0.85f) < 0.01f);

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
// Unit tests — bayer_to_mono()
// =========================================================================

static void test_bayer_to_mono_direct_copies_data()
{
    auto buf = make_test_buffer();
    auto mono = raw_mono::bayer_to_mono(buf, 0.0f).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(mono.white_level == buf.white_level);
    ASSERT(mono.data.size() == buf.data.size());

    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(mono.data[i] == buf.data[i]);
}

static void test_bayer_to_mono_uniform_unchanged()
{
    // A uniform buffer should be unchanged by the anti-grid filter,
    // since all neighbours have the same value.
    auto buf = make_test_buffer();
    for (float& v : buf.data)
        v = 500.0f;

    auto mono = raw_mono::bayer_to_mono(buf, 1.0f).mono;

    for (size_t i = 0; i < mono.data.size(); ++i)
        ASSERT(std::fabs(mono.data[i] - 500.0f) < 0.01f);
}

static void test_bayer_to_mono_filter_reduces_variation()
{
    // make_test_buffer has different per-channel values (R=400, G=490,
    // B=580, G2=490).  The anti-grid filter should reduce the pixel-to-
    // pixel variation within a local neighbourhood.
    auto buf = make_test_buffer();

    auto direct = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto filtered = raw_mono::bayer_to_mono(buf, 1.0f).mono;

    // Compute range (max-min) of the centre 2x2 block (rows 1-2, cols 1-2)
    // which is fully interior and thus gets the full kernel.
    float d_min = direct.data[1 * 4 + 1], d_max = d_min;
    float f_min = filtered.data[1 * 4 + 1], f_max = f_min;
    for (int r = 1; r <= 2; ++r) {
        for (int c = 1; c <= 2; ++c) {
            float dv = direct.data[r * 4 + c];
            float fv = filtered.data[r * 4 + c];
            if (dv < d_min) d_min = dv;
            if (dv > d_max) d_max = dv;
            if (fv < f_min) f_min = fv;
            if (fv > f_max) f_max = fv;
        }
    }

    float direct_range = d_max - d_min;
    float filtered_range = f_max - f_min;
    ASSERT(direct_range > 0.0f);           // sanity: channels differ
    ASSERT(filtered_range < direct_range); // filter reduced variation
}

static void test_bayer_to_mono_strength_blend()
{
    auto buf = make_test_buffer();

    auto direct   = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto filtered = raw_mono::bayer_to_mono(buf, 1.0f).mono;
    auto half     = raw_mono::bayer_to_mono(buf, 0.5f).mono;

    // strength=0.5 should produce the midpoint between direct and filtered.
    for (size_t i = 0; i < buf.data.size(); ++i) {
        float expected = 0.5f * direct.data[i] + 0.5f * filtered.data[i];
        ASSERT(std::fabs(half.data[i] - expected) < 0.01f);
    }
}

static void test_bayer_to_mono_white_level_preserved()
{
    auto buf = make_test_buffer();
    float orig_wl = buf.white_level;

    auto mono = raw_mono::bayer_to_mono(buf, 0.5f).mono;
    ASSERT(mono.white_level == orig_wl);
}

static void test_bayer_to_mono_5x5_kernel()
{
    // Use an 8x8 buffer so interior pixels have a full 5x5 neighbourhood.
    raw_mono::RawImage img;
    img.width       = 8;
    img.height      = 8;
    img.filters     = 0xB4B4B4B4;  // RGGB
    img.top_margin  = 0;
    img.left_margin = 0;
    img.black_level[0] = 0.0f;
    img.black_level[1] = 0.0f;
    img.black_level[2] = 0.0f;
    img.black_level[3] = 0.0f;
    img.white_level    = 4095.0f;

    img.data.resize(64);
    for (int row = 0; row < 8; ++row)
        for (int col = 0; col < 8; ++col) {
            int ch = img.cfa_color(row, col);
            switch (ch) {
            case 0: img.data[row * 8 + col] = 1000; break;
            case 1: img.data[row * 8 + col] = 800;  break;
            case 2: img.data[row * 8 + col] = 600;  break;
            case 3: img.data[row * 8 + col] = 800;  break;
            }
        }

    auto buf = raw_mono::subtract_black(img);

    auto direct   = raw_mono::bayer_to_mono(buf, 0.0f, 5).mono;
    auto filtered = raw_mono::bayer_to_mono(buf, 1.0f, 5).mono;

    ASSERT(direct.width == 8);
    ASSERT(filtered.width == 8);

    // 5×5 kernel should also reduce variation.
    // Check the centre 2×2 block (rows 3-4, cols 3-4), fully interior.
    float d_min = direct.data[3 * 8 + 3], d_max = d_min;
    float f_min = filtered.data[3 * 8 + 3], f_max = f_min;
    for (int r = 3; r <= 4; ++r) {
        for (int c = 3; c <= 4; ++c) {
            float dv = direct.data[r * 8 + c];
            float fv = filtered.data[r * 8 + c];
            if (dv < d_min) d_min = dv;
            if (dv > d_max) d_max = dv;
            if (fv < f_min) f_min = fv;
            if (fv > f_max) f_max = fv;
        }
    }
    ASSERT(d_max - d_min > 0.0f);
    ASSERT(f_max - f_min < d_max - d_min);

    // 5×5 kernel should have same-channel neighbours, producing different
    // filtering than 3×3.  Verify they're not identical.
    auto filtered3 = raw_mono::bayer_to_mono(buf, 1.0f, 3).mono;
    bool any_diff = false;
    for (size_t i = 0; i < filtered.data.size(); ++i) {
        if (std::fabs(filtered.data[i] - filtered3.data[i]) > 0.01f) {
            any_diff = true;
            break;
        }
    }
    ASSERT(any_diff);
}

// =========================================================================
// Unit tests — bayer_to_mono_adaptive()
// =========================================================================

static void test_adaptive_dimensions_and_white_level()
{
    auto buf = make_test_buffer();
    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(mono.white_level == buf.white_level);
    ASSERT(mono.data.size() == buf.data.size());
}

static void test_adaptive_uniform_unchanged()
{
    // A uniform buffer (all channels equal) should produce uniform output.
    auto buf = make_test_buffer();
    for (float& v : buf.data)
        v = 500.0f;

    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;

    for (size_t i = 0; i < mono.data.size(); ++i)
        ASSERT(std::fabs(mono.data[i] - 500.0f) < 1.0f);
}

static void test_adaptive_neutral_averages()
{
    // When all channels have the same value after normalisation (neutral
    // scene), colour_strength = 0, so alpha = 0 and direct readout is used.
    // The output at interior pixels should be exactly the input value.
    //
    // Use a 10×10 buffer so we have interior pixels (border = 2 pixels
    // on each side → interior rows 2-7, cols 2-7).
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);
    for (float& v : buf.data)
        v = 1000.0f;

    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;

    // Interior pixels (rows 3-6, cols 3-6) should be ≈ 1000.
    for (int r = 3; r <= 6; ++r)
        for (int c = 3; c <= 6; ++c)
            ASSERT(std::fabs(mono.data[r * 10 + c] - 1000.0f) < 1.0f);
}

static void test_adaptive_coloured_suppresses_grid()
{
    // In strongly coloured areas (channels differ), the adaptive algorithm
    // should suppress the grid pattern by blending with cross-channel
    // neighbours.  This reduces pixel-to-pixel variation compared to direct
    // readout.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Strongly coloured: R=2000, G=500, B=200, G2=500
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    auto direct   = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf).mono;

    // Compare variation in a 2×2 interior block — adaptive should reduce
    // the range (grid suppression blends cross-channel values).
    int r0 = 4, c0 = 4;
    float d_min = direct.data[r0 * 10 + c0], d_max = d_min;
    float a_min = adaptive.data[r0 * 10 + c0], a_max = a_min;
    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float dv = direct.data[r * 10 + c];
            float av = adaptive.data[r * 10 + c];
            if (dv < d_min) d_min = dv;
            if (dv > d_max) d_max = dv;
            if (av < a_min) a_min = av;
            if (av > a_max) a_max = av;
        }

    float direct_range   = d_max - d_min;
    float adaptive_range = a_max - a_min;
    ASSERT(direct_range > 0.0f);           // sanity: channels differ
    ASSERT(adaptive_range < direct_range); // grid suppression reduced variation
}

static void test_adaptive_border_is_direct()
{
    // Border pixels (within window_radius of edge) should be direct readout.
    auto buf = make_test_buffer();
    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;

    // On a 4×4 buffer with window_radius=3, ALL pixels are border pixels,
    // so ALL should equal the input (direct readout).
    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(mono.data[i] == buf.data[i]);
}

static void test_adaptive_neutral_no_colour_blend()
{
    // With base_blend=0, near-neutral areas (colour_strength < lo) should
    // produce direct readout — the colour-adaptive component is zero.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 14;
    buf.height      = 14;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(196);

    // Near-neutral channels with smooth gradient.
    for (int r = 0; r < 14; ++r)
        for (int c = 0; c < 14; ++c) {
            int ch = buf.cfa_color(r, c);
            float val;
            switch (ch) {
            case 0: val = 510.0f; break;
            case 1: val = 500.0f; break;
            case 2: val = 490.0f; break;
            case 3: val = 500.0f; break;
            }
            float grad = 0.6f + 0.4f * (r + c) / 26.0f;
            buf.data[r * 14 + c] = val * grad;
        }

    raw_mono::AdaptiveFusionParams params;
    params.base_blend = 0.0f;  // disable base grid suppression

    auto direct   = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, params).mono;

    // Interior pixels should be identical to direct readout.
    for (int r = 2; r < 12; ++r)
        for (int c = 2; c < 12; ++c)
            ASSERT(std::fabs(adaptive.data[r * 14 + c]
                           - direct.data[r * 14 + c]) < 0.01f);
}

static void test_adaptive_base_blend_reduces_grid()
{
    // With base_blend > 0, the always-on edge-directed cross-channel blend
    // should reduce Bayer grid variation even in near-neutral areas.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Near-neutral but with visible per-channel differences (the grid).
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 520.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f; break;
            case 2: buf.data[r * 10 + c] = 480.0f; break;
            case 3: buf.data[r * 10 + c] = 500.0f; break;
            }
        }

    auto direct   = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    raw_mono::AdaptiveFusionParams params;
    params.base_blend = 0.15f;  // explicitly test base blend feature
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, params).mono;

    // Compare variation in a 2×2 interior block — adaptive should have
    // less pixel-to-pixel variation (grid suppressed by base blend).
    int r0 = 4, c0 = 4;
    float d_min = direct.data[r0 * 10 + c0], d_max = d_min;
    float a_min = adaptive.data[r0 * 10 + c0], a_max = a_min;
    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float dv = direct.data[r * 10 + c];
            float av = adaptive.data[r * 10 + c];
            if (dv < d_min) d_min = dv;
            if (dv > d_max) d_max = dv;
            if (av < a_min) a_min = av;
            if (av > a_max) a_max = av;
        }

    float direct_range   = d_max - d_min;
    float adaptive_range = a_max - a_min;
    ASSERT(direct_range > 0.0f);           // sanity: channels differ
    ASSERT(adaptive_range < direct_range); // base blend reduced grid
}

static void test_adaptive_all_blending_off_is_direct()
{
    // With both base_blend=0 and grid_suppress=0, the algorithm should
    // produce direct readout everywhere, even in strongly coloured areas.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Strongly coloured: R=2000, G=500, B=200, G2=500
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    raw_mono::AdaptiveFusionParams params;
    params.base_blend    = 0.0f;  // disable base grid suppression
    params.grid_suppress = 0.0f;  // disable colour grid suppression

    auto mono = raw_mono::bayer_to_mono_adaptive(buf, params).mono;

    // Every pixel should equal the input (direct readout).
    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(std::fabs(mono.data[i] - buf.data[i]) < 0.01f);
}

static void test_adaptive_non_negative_output()
{
    // Output should always be non-negative.
    auto buf = make_test_buffer();
    // Include some near-zero values.
    buf.data[0] = 0.0f;
    buf.data[3] = 1.0f;

    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;

    for (size_t i = 0; i < mono.data.size(); ++i)
        ASSERT(mono.data[i] >= 0.0f);
}

// =========================================================================
// Unit tests — bilateral range weighting (range_sigma)
// =========================================================================

static void test_range_sigma_zero_matches_baseline()
{
    // range_sigma=0 must produce identical output to the default code path
    // without range weighting (the bypass branch).
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Strongly coloured so blending actually fires.
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    // Baseline: manually set range_sigma=0 and compute with plain averaging.
    raw_mono::AdaptiveFusionParams params_off;
    params_off.range_sigma = 0.0f;
    auto result_off = raw_mono::bayer_to_mono_adaptive(buf, params_off).mono;

    // Verify it matches a second run (deterministic bypass).
    auto result_off2 = raw_mono::bayer_to_mono_adaptive(buf, params_off).mono;
    for (size_t i = 0; i < result_off.data.size(); ++i)
        ASSERT(result_off.data[i] == result_off2.data[i]);
}

static void test_range_sigma_uniform_no_effect()
{
    // Spatially uniform per-channel data: all same-direction neighbors are
    // identical, so range weights are all 1.0 → no effect vs sigma=0.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Strongly coloured but spatially uniform per channel.
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    raw_mono::AdaptiveFusionParams params_on;
    params_on.range_sigma = 0.03f;
    auto result_on = raw_mono::bayer_to_mono_adaptive(buf, params_on).mono;

    raw_mono::AdaptiveFusionParams params_off;
    params_off.range_sigma = 0.0f;
    auto result_off = raw_mono::bayer_to_mono_adaptive(buf, params_off).mono;

    // Uniform per-channel → all cross-channel neighbors in each direction
    // have the same value → range weights are equal → weighted average
    // equals plain average.
    for (size_t i = 0; i < result_on.data.size(); ++i)
        ASSERT(std::fabs(result_on.data[i] - result_off.data[i]) < 0.01f);
}

static void test_range_sigma_preserves_edge()
{
    // Corner geometry: top-left quadrant bright, rest dark.  At the
    // corner pixel (4,4), both H and V same-channel gradients are
    // similar (gH ≈ gV), so both cross_H and cross_V contribute
    // equally.  In each direction one cross-channel neighbor sits
    // across the edge.  Range weighting down-weights those outliers,
    // pulling the cross-channel estimate toward the correct side and
    // preserving the corner contrast better than plain averaging.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            float base = (r < 5 && c < 5) ? 3000.0f : 500.0f;
            float offset;
            switch (ch) {
            case 0: offset = 200.0f;  break;  // R: above base
            case 1: offset = 0.0f;    break;  // G: at base
            case 2: offset = -100.0f; break;  // B: below base
            case 3: offset = 0.0f;    break;  // G2: at base
            default: offset = 0.0f;
            }
            buf.data[r * 10 + c] = base + offset;
        }

    raw_mono::AdaptiveFusionParams params_on;
    params_on.range_sigma = 0.03f;
    auto result_on = raw_mono::bayer_to_mono_adaptive(buf, params_on).mono;

    raw_mono::AdaptiveFusionParams params_off;
    params_off.range_sigma = 0.0f;
    auto result_off = raw_mono::bayer_to_mono_adaptive(buf, params_off).mono;

    // The corner pixel (4,4) is bright-side; (4,5) is dark-side.
    // Range weighting should produce a larger step (better preserved
    // corner) because the bright pixel's cross-channel estimate stays
    // on the bright side instead of averaging with the dark side.
    float step_on  = std::fabs(result_on.data[4 * 10 + 4] - result_on.data[4 * 10 + 5]);
    float step_off = std::fabs(result_off.data[4 * 10 + 4] - result_off.data[4 * 10 + 5]);

    ASSERT(step_on > step_off);
}

static void test_range_sigma_default_on()
{
    // Default AdaptiveFusionParams should have range_sigma == 0.01f.
    raw_mono::AdaptiveFusionParams params;
    ASSERT(std::fabs(params.range_sigma - 0.01f) < 1e-6f);
}

static void test_range_sigma_large_near_original()
{
    // range_sigma=1.0 makes all Cauchy weights ≈ 1 (denominators ≈ 1
    // for any realistic pixel difference), so output should be very
    // close to range_sigma=0.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    raw_mono::AdaptiveFusionParams params_large;
    params_large.range_sigma = 1.0f;
    auto result_large = raw_mono::bayer_to_mono_adaptive(buf, params_large).mono;

    raw_mono::AdaptiveFusionParams params_off;
    params_off.range_sigma = 0.0f;
    auto result_off = raw_mono::bayer_to_mono_adaptive(buf, params_off).mono;

    // Should be very close (within 1.0 of white_level=4095).
    for (size_t i = 0; i < result_large.data.size(); ++i)
        ASSERT(std::fabs(result_large.data[i] - result_off.data[i]) < 1.0f);
}

// =========================================================================
// Unit tests — noise equalisation
// =========================================================================

static void test_noise_eq_reduces_channel_variance()
{
    // After WB normalisation with different gains, channels with higher gain
    // carry more noise.  Noise equalisation should reduce the variance on
    // amplified channels relative to the quietest channel.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 3841.0f;
    buf.data.resize(100);

    // Set up a "noisy" buffer: constant signal + pseudo-random noise
    // scaled by channel.  R has 2× the noise of G.
    // Use a simple PRNG: a known seed.
    unsigned seed = 12345;
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            float base = 1000.0f;
            // Simple LCG noise
            seed = seed * 1103515245 + 12345;
            float noise = (static_cast<float>((seed >> 16) & 0x7FFF) / 32768.0f - 0.5f);
            float scale;
            switch (ch) {
            case 0: scale = 20.0f; break;  // R: high noise (amplified channel)
            case 1: scale = 10.0f; break;  // G: low noise (reference)
            case 2: scale = 18.0f; break;  // B: high noise (amplified channel)
            case 3: scale = 10.0f; break;  // G2: low noise (reference)
            default: scale = 10.0f;
            }
            buf.data[r * 10 + c] = base + noise * scale;
        }

    // Compute pre-equalisation variance for R channel (interior pixels)
    float sum_r_pre = 0.0f, sum_r2_pre = 0.0f;
    int count_r = 0;
    for (int r = 2; r < 8; ++r)
        for (int c = 2; c < 8; ++c) {
            if (buf.cfa_color(r, c) == 0) {
                float v = buf.data[r * 10 + c];
                sum_r_pre += v;
                sum_r2_pre += v * v;
                count_r++;
            }
        }
    float var_r_pre = (sum_r2_pre / count_r) - (sum_r_pre / count_r) * (sum_r_pre / count_r);

    // Apply noise equalisation
    raw_mono::NoiseEqParams neq;
    neq.coeffs.a = {1e-4, 5e-5, 9e-5};  // R noisier than G
    neq.coeffs.b = {1e-6, 5e-7, 9e-7};
    neq.raw_white_level = 3841.0f;
    neq.eff_gain[0] = 1.9f;  // R amplified
    neq.eff_gain[1] = 1.0f;  // G reference
    neq.eff_gain[2] = 1.8f;  // B amplified
    neq.eff_gain[3] = 1.0f;  // G2 reference
    neq.strength = 1.0f;

    raw_mono::equalise_channel_noise(buf, neq);

    // Compute post-equalisation variance for R channel
    float sum_r_post = 0.0f, sum_r2_post = 0.0f;
    int count_r2 = 0;
    for (int r = 2; r < 8; ++r)
        for (int c = 2; c < 8; ++c) {
            if (buf.cfa_color(r, c) == 0) {
                float v = buf.data[r * 10 + c];
                sum_r_post += v;
                sum_r2_post += v * v;
                count_r2++;
            }
        }
    float var_r_post = (sum_r2_post / count_r2) - (sum_r_post / count_r2) * (sum_r_post / count_r2);

    // R channel variance should be reduced after equalisation
    ASSERT(var_r_post < var_r_pre);
}

static void test_noise_eq_zero_strength_noop()
{
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);
    for (int i = 0; i < 100; ++i)
        buf.data[i] = 500.0f + static_cast<float>(i % 10);

    auto orig = buf.data;

    raw_mono::NoiseEqParams neq;
    neq.coeffs.a = {1e-4, 5e-5, 9e-5};
    neq.coeffs.b = {1e-6, 5e-7, 9e-7};
    neq.raw_white_level = 4095.0f;
    neq.eff_gain[0] = 2.0f; neq.eff_gain[1] = 1.0f;
    neq.eff_gain[2] = 1.8f; neq.eff_gain[3] = 1.0f;
    neq.strength = 0.0f;  // disabled

    raw_mono::equalise_channel_noise(buf, neq);

    // Data should be unchanged
    for (size_t i = 0; i < buf.data.size(); ++i)
        ASSERT(buf.data[i] == orig[i]);
}

static void test_noise_eq_preserves_green()
{
    // Green channel (lowest noise) should be unchanged.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);
    for (int i = 0; i < 100; ++i)
        buf.data[i] = 1000.0f;

    auto orig = buf.data;

    raw_mono::NoiseEqParams neq;
    neq.coeffs.a = {1e-4, 5e-5, 9e-5};
    neq.coeffs.b = {1e-6, 5e-7, 9e-7};
    neq.raw_white_level = 4095.0f;
    neq.eff_gain[0] = 2.0f; neq.eff_gain[1] = 1.0f;
    neq.eff_gain[2] = 1.8f; neq.eff_gain[3] = 1.0f;
    neq.strength = 1.0f;

    raw_mono::equalise_channel_noise(buf, neq);

    // Green (ch 1 and 3) interior pixels should be unchanged (atten=1.0)
    for (int r = 2; r < 8; ++r)
        for (int c = 2; c < 8; ++c) {
            int ch = buf.cfa_color(r, c);
            if (ch == 1 || ch == 3)
                ASSERT(std::fabs(buf.data[r * 10 + c] - orig[r * 10 + c]) < 0.01f);
        }
}

static void test_noise_eq_uniform_unchanged()
{
    // A perfectly uniform buffer should be unchanged: local_mean == pixel,
    // so output = local_mean + atten * (pixel - local_mean) = pixel.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);
    for (float& v : buf.data)
        v = 500.0f;

    raw_mono::NoiseEqParams neq;
    neq.coeffs.a = {1e-4, 5e-5, 9e-5};
    neq.coeffs.b = {1e-6, 5e-7, 9e-7};
    neq.raw_white_level = 4095.0f;
    neq.eff_gain[0] = 2.0f; neq.eff_gain[1] = 1.0f;
    neq.eff_gain[2] = 1.8f; neq.eff_gain[3] = 1.0f;
    neq.strength = 1.0f;

    raw_mono::equalise_channel_noise(buf, neq);

    // All same-channel neighbours have value 500, so local_mean = 500
    // output = 500 + atten * 0 = 500
    for (int r = 2; r < 8; ++r)
        for (int c = 2; c < 8; ++c)
            ASSERT(std::fabs(buf.data[r * 10 + c] - 500.0f) < 0.01f);
}

// =========================================================================
// Unit tests — noise-aware adaptive fusion
// =========================================================================

static void test_noise_aware_uses_dynamic_thresholds()
{
    // With noise-aware thresholds, near-noise-level colour differences should
    // be treated as neutral (no grid suppression), while the fixed threshold
    // would trigger suppression.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    // Set up channels with a small difference that is ABOVE the default
    // fixed lo_threshold (0.05) but within noise.
    // Colour strength = |max_dev| / grand = |20| / 500 = 0.04
    // ... wait, that's below 0.05. Let's make it 0.08 to be above fixed lo.
    // R=540, G=500, B=460, G2=500 → grand=500, max_dev=40, cs=0.08
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 540.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f; break;
            case 2: buf.data[r * 10 + c] = 460.0f; break;
            case 3: buf.data[r * 10 + c] = 500.0f; break;
            }
        }

    // Fixed threshold: lo=0.05, cs=0.08 > lo → some blending
    raw_mono::AdaptiveFusionParams fixed_params;
    fixed_params.base_blend = 0.0f;
    fixed_params.grid_suppress = 0.5f;

    auto fixed_result = raw_mono::bayer_to_mono_adaptive(buf, fixed_params).mono;

    // Noise-aware: set high noise so threshold > 0.08 → no blending
    raw_mono::NoiseAwareParams na;
    na.coeffs.a = {1e-3, 1e-3, 1e-3};  // high noise
    na.coeffs.b = {1e-4, 1e-4, 1e-4};
    na.raw_white_level = 4095.0f;
    na.eff_gain[0] = 1.0f; na.eff_gain[1] = 1.0f;
    na.eff_gain[2] = 1.0f; na.eff_gain[3] = 1.0f;
    na.sigma_factor = 5.0f;  // high sigma → wide threshold

    raw_mono::AdaptiveFusionParams noise_params;
    noise_params.base_blend = 0.0f;
    noise_params.grid_suppress = 0.5f;
    noise_params.noise_aware = &na;

    auto noise_result = raw_mono::bayer_to_mono_adaptive(buf, noise_params).mono;

    // Compare: noise-aware should preserve more of the original values
    // (less blending) at interior pixels because the threshold is higher.
    // Check an interior 2×2 block.
    float fixed_range = 0.0f, noise_range = 0.0f;
    int r0 = 4, c0 = 4;
    float f_min = fixed_result.data[r0 * 10 + c0], f_max = f_min;
    float n_min = noise_result.data[r0 * 10 + c0], n_max = n_min;
    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float fv = fixed_result.data[r * 10 + c];
            float nv = noise_result.data[r * 10 + c];
            if (fv < f_min) f_min = fv;
            if (fv > f_max) f_max = fv;
            if (nv < n_min) n_min = nv;
            if (nv > n_max) n_max = nv;
        }
    fixed_range = f_max - f_min;
    noise_range = n_max - n_min;

    // Noise-aware should have MORE variation (less suppression) because
    // the high noise threshold sees the difference as noise, not colour.
    ASSERT(noise_range >= fixed_range);
}

static void test_noise_aware_null_is_fixed()
{
    // When noise_aware is null, behaviour should be identical to fixed thresholds.
    raw_mono::ProcessingBuffer buf;
    buf.width       = 10;
    buf.height      = 10;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(100);

    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c) {
            int ch = buf.cfa_color(r, c);
            switch (ch) {
            case 0: buf.data[r * 10 + c] = 2000.0f; break;
            case 1: buf.data[r * 10 + c] = 500.0f;  break;
            case 2: buf.data[r * 10 + c] = 200.0f;  break;
            case 3: buf.data[r * 10 + c] = 500.0f;  break;
            }
        }

    raw_mono::AdaptiveFusionParams params;
    params.noise_aware = nullptr;

    auto result1 = raw_mono::bayer_to_mono_adaptive(buf, params).mono;
    auto result2 = raw_mono::bayer_to_mono_adaptive(buf).mono;  // default

    for (size_t i = 0; i < result1.data.size(); ++i)
        ASSERT(std::fabs(result1.data[i] - result2.data[i]) < 0.01f);
}

// =========================================================================
// Unit tests — capture sharpening
// =========================================================================

static void test_capture_sharpen_noop_when_disabled()
{
    // sigma=0 should be a no-op.
    raw_mono::MonoImage img;
    img.width = 8;
    img.height = 8;
    img.white_level = 1.0f;
    img.data.assign(64, 0.5f);
    auto orig = img.data;

    raw_mono::CaptureSharpParams params;
    params.sigma = 0.0f;
    raw_mono::capture_sharpen(img, params);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(img.data[i] == orig[i]);
}

static void test_capture_sharpen_noop_zero_iterations()
{
    raw_mono::MonoImage img;
    img.width = 8;
    img.height = 8;
    img.white_level = 1.0f;
    img.data.assign(64, 0.5f);
    auto orig = img.data;

    raw_mono::CaptureSharpParams params;
    params.sigma = 0.7f;
    params.iterations = 0;
    raw_mono::capture_sharpen(img, params);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(img.data[i] == orig[i]);
}

static void test_capture_sharpen_increases_edge_contrast()
{
    // Create a 64×64 image with a sharp vertical edge at col 32,
    // blur it, then sharpen and verify edge contrast increases.
    const int W = 64, H = 64;
    raw_mono::MonoImage img;
    img.width = W;
    img.height = H;
    img.white_level = 1.0f;
    img.data.resize(W * H);

    // Sharp vertical edge: left half = 0.2, right half = 0.8
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            img.data[y * W + x] = (x < W / 2) ? 0.2f : 0.8f;

    // Blur the edge (simulate optical blur)
    std::vector<float> blurred(W * H);
    raw_mono::gaussian_blur(img.data.data(), blurred.data(), W, H, 0.7f);
    img.data.assign(blurred.begin(), blurred.end());

    // Measure edge contrast before sharpening (row 32, cols 30-33)
    float pre_left  = img.data[32 * W + 30];
    float pre_right = img.data[32 * W + 33];
    float pre_contrast = pre_right - pre_left;

    // Sharpen
    raw_mono::CaptureSharpParams params;
    params.sigma = 0.7f;
    params.iterations = 15;
    raw_mono::capture_sharpen(img, params);

    // Measure edge contrast after sharpening
    float post_left  = img.data[32 * W + 30];
    float post_right = img.data[32 * W + 33];
    float post_contrast = post_right - post_left;

    ASSERT(post_contrast > pre_contrast);
}

static void test_capture_sharpen_output_clamped()
{
    // Output values should be clamped to [0, white_level].
    const int W = 32, H = 32;
    raw_mono::MonoImage img;
    img.width = W;
    img.height = H;
    img.white_level = 1.0f;
    img.data.resize(W * H);

    // Extreme edge: 0.0 vs 1.0
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            img.data[y * W + x] = (x < W / 2) ? 0.0f : 1.0f;

    raw_mono::CaptureSharpParams params;
    params.sigma = 1.0f;
    params.iterations = 30;
    raw_mono::capture_sharpen(img, params);

    for (size_t i = 0; i < img.data.size(); ++i) {
        ASSERT(img.data[i] >= 0.0f);
        ASSERT(img.data[i] <= img.white_level);
    }
}

static void test_capture_sharpen_damping()
{
    // With damping=1.0, output should equal input (no change).
    const int W = 32, H = 32;
    raw_mono::MonoImage img;
    img.width = W;
    img.height = H;
    img.white_level = 1.0f;
    img.data.resize(W * H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            img.data[y * W + x] = (x < W / 2) ? 0.3f : 0.7f;

    auto orig = img.data;

    raw_mono::CaptureSharpParams params;
    params.sigma = 0.7f;
    params.iterations = 15;
    params.damping = 1.0f;
    raw_mono::capture_sharpen(img, params);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - orig[i]) < 0.01f);
}

static void test_capture_sharpen_uniform_unchanged()
{
    // A uniform image should be unchanged by sharpening (no edges).
    const int W = 32, H = 32;
    raw_mono::MonoImage img;
    img.width = W;
    img.height = H;
    img.white_level = 1.0f;
    img.data.assign(W * H, 0.5f);

    raw_mono::CaptureSharpParams params;
    params.sigma = 0.7f;
    params.iterations = 15;
    raw_mono::capture_sharpen(img, params);

    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - 0.5f) < 0.001f);
}

// =========================================================================
// New tests for capture sharpening optimisation & improvements
// =========================================================================

// Item 3: Buffer reuse — verify the two-overload API produces identical results
static void test_gaussian_blur_buffer_reuse_matches()
{
    const int W = 64, H = 64, N = W * H;
    std::vector<float> src(N), dst1(N), dst2(N), tmp(N);

    // Create a test pattern
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            src[y * W + x] = (x < W / 2) ? 0.3f : 0.7f;

    raw_mono::gaussian_blur(src.data(), dst1.data(), W, H, 0.5f);
    raw_mono::gaussian_blur(src.data(), dst2.data(), W, H, 0.5f, tmp.data());

    for (int i = 0; i < N; ++i)
        ASSERT(dst1[i] == dst2[i]);
}

// Also test with large sigma (box blur path)
static void test_gaussian_blur_buffer_reuse_box_path()
{
    const int W = 64, H = 64, N = W * H;
    std::vector<float> src(N), dst1(N), dst2(N), tmp(N);

    for (int i = 0; i < N; ++i)
        src[i] = static_cast<float>(i) / N;

    raw_mono::gaussian_blur(src.data(), dst1.data(), W, H, 5.0f);
    raw_mono::gaussian_blur(src.data(), dst2.data(), W, H, 5.0f, tmp.data());

    for (int i = 0; i < N; ++i)
        ASSERT(dst1[i] == dst2[i]);
}

// Item 4: Convergence — uniform image should converge quickly
static void test_capture_sharpen_convergence_uniform()
{
    const int W = 32, H = 32;
    raw_mono::MonoImage img;
    img.width = W; img.height = H; img.white_level = 1.0f;
    img.data.assign(W * H, 0.5f);

    raw_mono::CaptureSharpParams params;
    params.sigma = 0.7f;
    params.iterations = 100;
    params.convergence = 1e-3f;
    params.noise_mask = false;
    raw_mono::capture_sharpen(img, params);

    // Uniform image: all pixels should still be ~0.5
    for (size_t i = 0; i < img.data.size(); ++i)
        ASSERT(std::fabs(img.data[i] - 0.5f) < 0.001f);
}

// Item 4: Convergence disabled (convergence=0) produces same result as before
static void test_capture_sharpen_convergence_disabled()
{
    const int W = 64, H = 64;

    // Create edge image
    auto make_img = [&]() {
        raw_mono::MonoImage img;
        img.width = W; img.height = H; img.white_level = 1.0f;
        img.data.resize(W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                img.data[y * W + x] = (x < W / 2) ? 0.2f : 0.8f;
        // Blur it
        std::vector<float> blurred(W * H);
        raw_mono::gaussian_blur(img.data.data(), blurred.data(), W, H, 0.7f);
        img.data.assign(blurred.begin(), blurred.end());
        return img;
    };

    auto img1 = make_img();
    auto img2 = make_img();

    raw_mono::CaptureSharpParams p1;
    p1.sigma = 0.7f; p1.iterations = 15; p1.convergence = 0.0f;
    p1.noise_mask = false;
    raw_mono::capture_sharpen(img1, p1);

    raw_mono::CaptureSharpParams p2;
    p2.sigma = 0.7f; p2.iterations = 15; p2.convergence = 1e-6f;
    p2.noise_mask = false;
    raw_mono::capture_sharpen(img2, p2);

    // Both should be very close (convergence threshold is tiny)
    for (int i = 0; i < W * H; ++i)
        ASSERT(std::fabs(img1.data[i] - img2.data[i]) < 1e-4f);
}

// Item 5: Blend mask — flat region is protected from noise amplification
static void test_blend_mask_protects_flat_region()
{
    const int W = 64, H = 64;

    // Image: left half = sharp edge, right half = noisy flat region.
    // The noise gives RL something to amplify in the no-mask case.
    auto make_img = [&]() {
        raw_mono::MonoImage img;
        img.width = W; img.height = H; img.white_level = 1.0f;
        img.data.resize(W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                if (x < W / 2) {
                    img.data[y * W + x] = (x < W / 4) ? 0.2f : 0.6f;
                } else {
                    // Small deterministic "noise" pattern
                    float noise = ((x * 7 + y * 13) % 17) * 0.001f - 0.008f;
                    img.data[y * W + x] = 0.4f + noise;
                }
            }
        return img;
    };

    auto img_mask = make_img();
    auto img_nomask = make_img();

    raw_mono::CaptureSharpParams p_mask;
    p_mask.sigma = 0.7f; p_mask.iterations = 15;
    p_mask.noise_mask = true; p_mask.iso = 100.0f; p_mask.bits_per_sample = 12;
    p_mask.convergence = 0.0f;
    raw_mono::capture_sharpen(img_mask, p_mask);

    raw_mono::CaptureSharpParams p_nomask;
    p_nomask.sigma = 0.7f; p_nomask.iterations = 15;
    p_nomask.noise_mask = false;
    p_nomask.convergence = 0.0f;
    raw_mono::capture_sharpen(img_nomask, p_nomask);

    // Compute variance in the flat region (right half, central rows)
    auto flat_variance = [&](const raw_mono::MonoImage& img) {
        float sum = 0, sum_sq = 0;
        int count = 0;
        for (int y = H / 4; y < 3 * H / 4; ++y)
            for (int x = W / 2 + 4; x < W - 4; ++x) {
                float v = img.data[y * W + x];
                sum += v; sum_sq += v * v;
                count++;
            }
        float mean = sum / count;
        return sum_sq / count - mean * mean;
    };

    float var_mask = flat_variance(img_mask);
    float var_nomask = flat_variance(img_nomask);

    // With mask, flat region variance should be <= without mask
    ASSERT(var_mask <= var_nomask + 1e-8f);
}

// Item 5: Blend mask threshold depends on ISO
static void test_blend_mask_threshold_iso_scaling()
{
    // We can't call sharpen_threshold directly (it's static), but we can
    // verify the effect indirectly: at higher ISO, less sharpening should
    // be applied (blend mask is more conservative).
    const int W = 64, H = 64;

    auto make_img = [&]() {
        raw_mono::MonoImage img;
        img.width = W; img.height = H; img.white_level = 1.0f;
        img.data.resize(W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                img.data[y * W + x] = (x < W / 2) ? 0.2f : 0.8f;
        std::vector<float> blurred(W * H);
        raw_mono::gaussian_blur(img.data.data(), blurred.data(), W, H, 0.7f);
        img.data.assign(blurred.begin(), blurred.end());
        return img;
    };

    auto img_lo = make_img();
    auto img_hi = make_img();

    raw_mono::CaptureSharpParams p_lo;
    p_lo.sigma = 0.7f; p_lo.iterations = 15;
    p_lo.noise_mask = true; p_lo.iso = 100.0f; p_lo.bits_per_sample = 12;
    p_lo.convergence = 0.0f;
    raw_mono::capture_sharpen(img_lo, p_lo);

    raw_mono::CaptureSharpParams p_hi;
    p_hi.sigma = 0.7f; p_hi.iterations = 15;
    p_hi.noise_mask = true; p_hi.iso = 1000.0f; p_hi.bits_per_sample = 12;
    p_hi.convergence = 0.0f;
    raw_mono::capture_sharpen(img_hi, p_hi);

    // At low ISO, edge contrast should be >= high ISO (more sharpening allowed)
    float lo_contrast = img_lo.data[32 * W + 33] - img_lo.data[32 * W + 30];
    float hi_contrast = img_hi.data[32 * W + 33] - img_hi.data[32 * W + 30];
    ASSERT(lo_contrast >= hi_contrast - 0.01f);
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

    // White level should be scaled by max red weight (0.85).
    ASSERT(std::fabs(buf.white_level - pre_wl * 0.85f) < 0.01f);
}

static void test_bayer_to_mono_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    // Direct readout.
    auto direct = raw_mono::bayer_to_mono(buf, 0.0f).mono;
    ASSERT(direct.width == buf.width);
    ASSERT(direct.height == buf.height);
    ASSERT(direct.data.size() == buf.data.size());

    float fmin = direct.data[0], fmax = direct.data[0];
    for (float v : direct.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);

    // With anti-grid filter (strength=0.3, the recommended default).
    auto filtered = raw_mono::bayer_to_mono(buf, 0.3f).mono;
    ASSERT(filtered.width == buf.width);
    ASSERT(filtered.height == buf.height);

    // Filtered values should be non-negative and bounded by white level.
    for (float v : filtered.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= filtered.white_level * 1.01f);
    }
}

static void test_adaptive_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;
    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(mono.data.size() == buf.data.size());

    // All values should be non-negative and bounded.
    float fmin = mono.data[0], fmax = mono.data[0];
    for (float v : mono.data) {
        if (v < fmin) fmin = v;
        if (v > fmax) fmax = v;
    }
    ASSERT(fmin >= 0.0f);
    ASSERT(fmax > 0.0f);
    ASSERT(fmax <= mono.white_level * 1.01f);
}

static void test_adaptive_real_file_red_filter()
{
    // Adaptive fusion with red filter: the strong colour weighting should
    // produce higher alpha values, exercising the coloured path more.
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    auto mono = raw_mono::bayer_to_mono_adaptive(buf).mono;
    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    for (float v : mono.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= mono.white_level * 1.01f);
    }
}

static void test_auto_radius_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    float sigma = raw_mono::estimate_psf_sigma(buf);

    // Plausible range for the E-M10 kit lens
    ASSERT(sigma >= 0.3f);
    ASSERT(sigma <= 0.8f);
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
    RUN_TEST(test_subtract_black_with_pedestal);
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
    RUN_TEST(test_bayer_to_mono_direct_copies_data);
    RUN_TEST(test_bayer_to_mono_uniform_unchanged);
    RUN_TEST(test_bayer_to_mono_filter_reduces_variation);
    RUN_TEST(test_bayer_to_mono_strength_blend);
    RUN_TEST(test_bayer_to_mono_white_level_preserved);
    RUN_TEST(test_bayer_to_mono_5x5_kernel);

    std::printf("\nUnit tests — adaptive fusion:\n");
    RUN_TEST(test_adaptive_dimensions_and_white_level);
    RUN_TEST(test_adaptive_uniform_unchanged);
    RUN_TEST(test_adaptive_neutral_averages);
    RUN_TEST(test_adaptive_coloured_suppresses_grid);
    RUN_TEST(test_adaptive_border_is_direct);
    RUN_TEST(test_adaptive_neutral_no_colour_blend);
    RUN_TEST(test_adaptive_base_blend_reduces_grid);
    RUN_TEST(test_adaptive_all_blending_off_is_direct);
    RUN_TEST(test_adaptive_non_negative_output);

    std::printf("\nUnit tests — bilateral range weighting:\n");
    RUN_TEST(test_range_sigma_zero_matches_baseline);
    RUN_TEST(test_range_sigma_uniform_no_effect);
    RUN_TEST(test_range_sigma_preserves_edge);
    RUN_TEST(test_range_sigma_default_on);
    RUN_TEST(test_range_sigma_large_near_original);

    std::printf("\nUnit tests — noise equalisation:\n");
    RUN_TEST(test_noise_eq_reduces_channel_variance);
    RUN_TEST(test_noise_eq_zero_strength_noop);
    RUN_TEST(test_noise_eq_preserves_green);
    RUN_TEST(test_noise_eq_uniform_unchanged);

    std::printf("\nUnit tests — noise-aware fusion:\n");
    RUN_TEST(test_noise_aware_uses_dynamic_thresholds);
    RUN_TEST(test_noise_aware_null_is_fixed);

    std::printf("\nUnit tests — capture sharpening:\n");
    RUN_TEST(test_capture_sharpen_noop_when_disabled);
    RUN_TEST(test_capture_sharpen_noop_zero_iterations);
    RUN_TEST(test_capture_sharpen_increases_edge_contrast);
    RUN_TEST(test_capture_sharpen_output_clamped);
    RUN_TEST(test_capture_sharpen_damping);
    RUN_TEST(test_capture_sharpen_uniform_unchanged);

    std::printf("\nUnit tests — sharpen optimisation:\n");
    RUN_TEST(test_gaussian_blur_buffer_reuse_matches);
    RUN_TEST(test_gaussian_blur_buffer_reuse_box_path);
    RUN_TEST(test_capture_sharpen_convergence_uniform);
    RUN_TEST(test_capture_sharpen_convergence_disabled);
    RUN_TEST(test_blend_mask_protects_flat_region);
    RUN_TEST(test_blend_mask_threshold_iso_scaling);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — pipeline (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_pipeline_real_file_output_range);
    RUN_TEST(test_pipeline_real_file_zero_fraction);
    RUN_TEST(test_pipeline_real_file_white_level);
    RUN_TEST(test_normalise_real_file_camera_wb);
    RUN_TEST(test_normalise_real_file_daylight_wb);
    RUN_TEST(test_colour_filter_real_file_red);
    RUN_TEST(test_bayer_to_mono_real_file);
    RUN_TEST(test_adaptive_real_file);
    RUN_TEST(test_adaptive_real_file_red_filter);
    RUN_TEST(test_auto_radius_real_file);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
