#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/raw_image.h"
#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "synthetic_raw.h"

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

// =========================================================================
// Unit tests — cfa_color()
// =========================================================================

// RGGB pattern:  R   G    Bitmask: 0xB4B4B4B4
//                G2  B    (this is the standard encoding LibRaw uses)
static void test_cfa_rggb_no_margin()
{
    raw_mono::RawImage img;
    img.filters     = 0xB4B4B4B4;
    img.top_margin  = 0;
    img.left_margin = 0;

    // 2x2 pattern: 0=R, 1=G, 2=B, 3=G2
    ASSERT(img.cfa_color(0, 0) == 0);  // R
    ASSERT(img.cfa_color(0, 1) == 1);  // G
    ASSERT(img.cfa_color(1, 0) == 3);  // G2
    ASSERT(img.cfa_color(1, 1) == 2);  // B

    // Verify it repeats
    ASSERT(img.cfa_color(2, 2) == 0);  // R again
    ASSERT(img.cfa_color(2, 3) == 1);  // G again
    ASSERT(img.cfa_color(3, 2) == 3);  // G2 again
    ASSERT(img.cfa_color(3, 3) == 2);  // B again

    // Check non-aligned positions
    ASSERT(img.cfa_color(0, 4) == 0);  // R
    ASSERT(img.cfa_color(4, 0) == 0);  // R
}

static void test_cfa_rggb_with_margin()
{
    raw_mono::RawImage img;
    img.filters     = 0xB4B4B4B4;
    img.top_margin  = 1;
    img.left_margin = 1;

    // Active area (0,0) maps to sensor (1,1) which is B in RGGB.
    ASSERT(img.cfa_color(0, 0) == 2);  // B
    ASSERT(img.cfa_color(0, 1) == 3);  // G2
    ASSERT(img.cfa_color(1, 0) == 1);  // G
    ASSERT(img.cfa_color(1, 1) == 0);  // R
}

// BGGR pattern:  B   G    Bitmask: 0x36363636
//                G2  R
static void test_cfa_bggr()
{
    raw_mono::RawImage img;
    img.filters     = 0x36363636;
    img.top_margin  = 0;
    img.left_margin = 0;

    ASSERT(img.cfa_color(0, 0) == 2);  // B
    ASSERT(img.cfa_color(0, 1) == 1);  // G
    ASSERT(img.cfa_color(1, 0) == 3);  // G2 (was incorrectly 1 before)
    ASSERT(img.cfa_color(1, 1) == 0);  // R
}

// GRBG pattern:  G   R    Bitmask: 0xE1E1E1E1
//                B   G2
static void test_cfa_grbg()
{
    raw_mono::RawImage img;
    img.filters     = 0xE1E1E1E1;
    img.top_margin  = 0;
    img.left_margin = 0;

    ASSERT(img.cfa_color(0, 0) == 1);  // G
    ASSERT(img.cfa_color(0, 1) == 0);  // R
    ASSERT(img.cfa_color(1, 0) == 2);  // B
    ASSERT(img.cfa_color(1, 1) == 3);  // G2
}

// =========================================================================
// Tone curves: LibRaw applies them inside unpack(), load_raw() must not
// apply them again.  Each test loads a minimal file from synthetic_raw.h.
// =========================================================================

static void test_sony_arw2_curve_applied_once()
{
    synthetic_raw::TempFile f(synthetic_raw::make_arw2());
    auto img = raw_mono::load_raw(f.path.c_str());
    const int w = synthetic_raw::arw2_w, h = synthetic_raw::arw2_h;
    ASSERT(img.width == w && img.height == h);
    for (int row = 0; row < h; ++row)
        for (int col = 0; col < w; ++col)
            ASSERT(img.data[row * w + col] == synthetic_raw::arw2_level(row));
}

// DNG LinearizationTable.  BlackLevel and WhiteLevel are defined on the
// linearised values, so they must come through untouched.
static void test_dng_linearization_table_applied_once()
{
    const int w = 64, h = 64;
    auto code = [](int i) { return i % 1024; };
    std::vector<uint32_t> table(1024);
    for (uint32_t i = 0; i < 1024; ++i) table[i] = 64 + i * i / 70;

    std::vector<uint8_t> strip;
    for (int i = 0; i < w * h; ++i) synthetic_raw::put(strip, static_cast<uint32_t>(code(i)), 2);

    synthetic_raw::TempFile f(synthetic_raw::make_tiff({
        {254, 4, {0}}, {256, 4, {w}}, {257, 4, {h}},
        {258, 3, {16}}, {259, 3, {1}}, {262, 3, {32803}},
        synthetic_raw::ascii_tag(271, "Test"), synthetic_raw::ascii_tag(272, "Synthetic"),
        {277, 3, {1}}, {278, 4, {h}},
        {33421, 3, {2, 2}}, {33422, 1, {0, 1, 1, 2}},
        {50706, 1, {1, 4, 0, 0}},
        {50712, 3, table},
        {50714, 3, {64}},      // BlackLevel
        {50717, 4, {15000}},   // WhiteLevel
    }, strip));

    auto img = raw_mono::load_raw(f.path.c_str());
    ASSERT(img.width == w && img.height == h);
    for (int i = 0; i < w * h; ++i)
        ASSERT(img.data[i] == table[code(i)]);
    for (int ch = 0; ch < 4; ++ch)
        ASSERT(img.black_level[ch] == 64.0f);
    ASSERT(img.white_level == 15000.0f);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

static void test_load_raw_dimensions()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    ASSERT(img.width > 0);
    ASSERT(img.height > 0);
    ASSERT(img.data.size() == static_cast<size_t>(img.width) * img.height);
    // Plausible range for a digital camera
    ASSERT(img.width >= 1000 && img.width <= 20000);
    ASSERT(img.height >= 1000 && img.height <= 20000);
}

static void test_load_raw_black_levels()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    for (int ch = 0; ch < 4; ++ch) {
        ASSERT(img.black_level[ch] >= 0.0f);
        ASSERT(img.black_level[ch] < img.white_level);
    }
    ASSERT(img.white_level > 0.0f);
}

static void test_load_raw_wb_multipliers()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    for (int ch = 0; ch < 4; ++ch) {
        ASSERT(img.cam_mul[ch] > 0.0f);
        ASSERT(img.pre_mul[ch] > 0.0f);
    }
}

static void test_load_raw_pixel_range()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);

    bool has_nonzero = false;
    for (uint16_t v : img.data) {
        if (v > 0) has_nonzero = true;
    }
    ASSERT(has_nonzero);
}

static void test_load_raw_metadata()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    ASSERT(!img.make.empty());
    ASSERT(!img.model.empty());
    ASSERT(img.iso > 0.0f);
    ASSERT(img.shutter > 0.0f);
    ASSERT(img.aperture > 0.0f);
}

static void test_load_raw_nonexistent_file()
{
    bool threw = false;
    try {
        raw_mono::load_raw("/nonexistent/path/fake.orf");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    ASSERT(threw);
}

// After black subtraction, the per-channel minimum should be near zero.
// This catches cameras (e.g. Fujifilm) where the black level is stored in
// the cblack[6+] pattern — if load_raw doesn't read it, the minimum stays
// at the pedestal value (e.g. 1024) instead of dropping to ~0.
static void test_black_sub_min_near_zero()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);

    // Find per-channel minimums.
    float ch_min[4] = {buf.white_level, buf.white_level,
                       buf.white_level, buf.white_level};
    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int ch = buf.cfa_color(row, col);
            float v = buf.data[row * buf.width + col];
            if (v < ch_min[ch]) ch_min[ch] = v;
        }
    }

    // Every channel's minimum should be near zero (within 1% of white level).
    // A broken black level (e.g. pedestal of 1024 on a 15872 white) would
    // leave minimums at 6-7% of white level.
    float tolerance = 0.01f * buf.white_level;
    for (int ch = 0; ch < 4; ++ch) {
        ASSERT(ch_min[ch] < tolerance);
    }
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests:\n");
    RUN_TEST(test_cfa_rggb_no_margin);
    RUN_TEST(test_cfa_rggb_with_margin);
    RUN_TEST(test_cfa_bggr);
    RUN_TEST(test_cfa_grbg);
    RUN_TEST(test_sony_arw2_curve_applied_once);
    RUN_TEST(test_dng_linearization_table_applied_once);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_load_raw_dimensions);
    RUN_TEST(test_load_raw_black_levels);
    RUN_TEST(test_load_raw_wb_multipliers);
    RUN_TEST(test_load_raw_pixel_range);
    RUN_TEST(test_load_raw_metadata);
    RUN_TEST(test_load_raw_nonexistent_file);
    RUN_TEST(test_black_sub_min_near_zero);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
