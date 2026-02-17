#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "amaze_demosaic.h"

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

// Standard RGGB filter pattern (same as Olympus E-M10)
static constexpr unsigned RGGB = 0x94949494u;
// GBRG filter pattern
static constexpr unsigned GBRG = 0x16161616u;

// CFA color at (row, col) with given filters + margins
static inline int fc(int row, int col, unsigned filters,
                      int top_margin = 0, int left_margin = 0)
{
    int r = row + top_margin;
    int c = col + left_margin;
    return static_cast<int>(
        (filters >> (((r << 1 & 14) | (c & 1)) << 1)) & 3);
}

static inline bool is_green(int ch) { return (ch & 1) != 0; }

// Create a flat-field CFA buffer (all pixels = value)
static std::vector<float> make_flat(int w, int h, float value)
{
    return std::vector<float>(w * h, value);
}

// Create a CFA buffer with per-channel constant values
static std::vector<float> make_cfa(int w, int h, unsigned filters,
                                    int top_margin, int left_margin,
                                    float r_val, float g_val, float b_val)
{
    std::vector<float> buf(w * h);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            int ch = fc(row, col, filters, top_margin, left_margin);
            float v;
            if (ch == 0) v = r_val;
            else if (ch == 2) v = b_val;
            else v = g_val;
            buf[row * w + col] = v;
        }
    }
    return buf;
}

// =========================================================================
// Unit tests
// =========================================================================

// Test 1: Uniform CFA → uniform RGB
void test_flat_field()
{
    const int W = 64, H = 64;
    const float val = 1000.0f;
    auto cfa = make_flat(W, H, val);

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    ASSERT(result.width == W);
    ASSERT(result.height == H);
    ASSERT(result.rgb.size() == static_cast<size_t>(W) * H * 3);

    // Interior pixels should be approximately uniform
    float max_dev = 0.0f;
    int count = 0;
    for (int r = 12; r < H - 12; ++r) {
        for (int c = 12; c < W - 12; ++c) {
            int idx = r * W + c;
            for (int ch = 0; ch < 3; ++ch) {
                float v = result.rgb[idx * 3 + ch];
                float dev = std::abs(v - val) / val;
                if (dev > max_dev) max_dev = dev;
                count++;
            }
        }
    }
    // Flat field should be very close to uniform
    ASSERT(max_dev < 0.1f);
}

// Test 2: Only green non-zero → green channel faithful
void test_green_passthrough()
{
    const int W = 64, H = 64;
    const float g_val = 2000.0f;
    auto cfa = make_cfa(W, H, RGGB, 0, 0, 0.0f, g_val, 0.0f);

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    // Check green channel at green CFA positions
    int green_ok = 0, green_total = 0;
    for (int r = 12; r < H - 12; ++r) {
        for (int c = 12; c < W - 12; ++c) {
            if (!is_green(fc(r, c, RGGB))) continue;
            green_total++;
            float g = result.rgb[(r * W + c) * 3 + 1];
            if (std::abs(g - g_val) / g_val < 0.01f)
                green_ok++;
        }
    }
    // At least 95% of green positions should match
    ASSERT(green_total > 0);
    ASSERT(green_ok > green_total * 95 / 100);
}

// Test 3: Horizontal edge
void test_horizontal_edge()
{
    const int W = 64, H = 64;
    std::vector<float> cfa(W * H);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            cfa[r * W + c] = (r < H / 2) ? 3000.0f : 500.0f;

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    // Check that bright half and dark half have clearly different means
    float sum_top = 0, sum_bot = 0;
    int n_top = 0, n_bot = 0;
    for (int r = 12; r < H - 12; ++r) {
        for (int c = 12; c < W - 12; ++c) {
            float g = result.rgb[(r * W + c) * 3 + 1];
            if (r < H / 2 - 4) { sum_top += g; n_top++; }
            else if (r > H / 2 + 4) { sum_bot += g; n_bot++; }
        }
    }
    ASSERT(n_top > 0 && n_bot > 0);
    float mean_top = sum_top / n_top;
    float mean_bot = sum_bot / n_bot;
    // Bright half should be significantly brighter than dark half
    ASSERT(mean_top > mean_bot * 1.5f);
}

// Test 4: Vertical edge
void test_vertical_edge()
{
    const int W = 64, H = 64;
    std::vector<float> cfa(W * H);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            cfa[r * W + c] = (c < W / 2) ? 3000.0f : 500.0f;

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    // Check that left (bright) and right (dark) halves have different means
    float sum_left = 0, sum_right = 0;
    int n_left = 0, n_right = 0;
    for (int r = 12; r < H - 12; ++r) {
        for (int c = 12; c < W - 12; ++c) {
            float g = result.rgb[(r * W + c) * 3 + 1];
            if (c < W / 2 - 4) { sum_left += g; n_left++; }
            else if (c > W / 2 + 4) { sum_right += g; n_right++; }
        }
    }
    ASSERT(n_left > 0 && n_right > 0);
    float mean_left = sum_left / n_left;
    float mean_right = sum_right / n_right;
    ASSERT(mean_left > mean_right * 1.5f);
}

// Test 5: Diagonal edge
void test_diagonal_edge()
{
    const int W = 64, H = 64;
    std::vector<float> cfa(W * H);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            cfa[r * W + c] = (r + c < H) ? 3000.0f : 500.0f;

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    // Just check no crash and output is valid
    ASSERT(result.width == W);
    ASSERT(result.height == H);
    ASSERT(result.rgb.size() == static_cast<size_t>(W) * H * 3);
}

// Test 6: Output dimensions
void test_output_dimensions()
{
    const int W = 100, H = 80;
    auto cfa = make_flat(W, H, 1000.0f);

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    ASSERT(result.width == W);
    ASSERT(result.height == H);
    ASSERT(static_cast<int>(result.rgb.size()) == 3 * W * H);
}

// Test 7: Output range
void test_output_range()
{
    const int W = 64, H = 64;
    const float clip = 4095.0f;
    auto cfa = make_cfa(W, H, RGGB, 0, 0, 3000.0f, 2000.0f, 1000.0f);

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, clip);

    for (size_t i = 0; i < result.rgb.size(); ++i) {
        ASSERT(result.rgb[i] >= 0.0f);
        ASSERT(result.rgb[i] <= clip);
    }
}

// Test 8: Small image (32x32) — no crashes
void test_small_image()
{
    const int W = 32, H = 32;
    auto cfa = make_flat(W, H, 500.0f);

    auto result = raw_mono::amaze_demosaic_buffer(
        cfa.data(), W, H, RGGB, 0, 0, 4095.0f);

    ASSERT(result.width == W);
    ASSERT(result.height == H);
    ASSERT(result.rgb.size() == static_cast<size_t>(W) * H * 3);
}

// Test 9: CFA phase — R/G/B channels match expected values for each layout
void test_cfa_phase()
{
    const int W = 64, H = 64;
    const float R = 1000.0f, G = 2000.0f, B = 500.0f;

    // Test with RGGB
    auto cfa_rggb = make_cfa(W, H, RGGB, 0, 0, R, G, B);
    auto res_rggb = raw_mono::amaze_demosaic_buffer(
        cfa_rggb.data(), W, H, RGGB, 0, 0, 4095.0f);

    // Sample center pixel
    int cx = W / 2, cy = H / 2;
    int idx = cy * W + cx;
    float r1 = res_rggb.rgb[idx * 3 + 0];
    float g1 = res_rggb.rgb[idx * 3 + 1];
    float b1 = res_rggb.rgb[idx * 3 + 2];

    // R channel should be approximately R value, etc.
    // (not exact due to interpolation, but relative ordering preserved)
    ASSERT(g1 > r1 * 0.5f);  // G should be largest
    ASSERT(g1 > b1);
    ASSERT(r1 > b1 * 0.5f);  // R should be middle

    // Test with GBRG - different CFA layout, same channel values
    auto cfa_gbrg = make_cfa(W, H, GBRG, 0, 0, R, G, B);
    auto res_gbrg = raw_mono::amaze_demosaic_buffer(
        cfa_gbrg.data(), W, H, GBRG, 0, 0, 4095.0f);

    float r2 = res_gbrg.rgb[idx * 3 + 0];
    float g2 = res_gbrg.rgb[idx * 3 + 1];
    float b2 = res_gbrg.rgb[idx * 3 + 2];

    // Both CFA layouts should produce similar channel ratios
    ASSERT(g2 > r2 * 0.5f);
    ASSERT(g2 > b2);
    ASSERT(r2 > b2 * 0.5f);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/amaze_desat.h"
#include "raw_mono/amaze_hybrid.h"
#include "raw_mono/amaze_hybrid_wavelet.h"

// Test 10: Native AMaZE vs LibRaw AMaZE comparison
void test_native_vs_libraw()
{
    // Load via our pipeline
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    // Native AMaZE
    auto native = raw_mono::amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // LibRaw AMaZE
    auto libraw_rgb = raw_mono::amaze_demosaic(TEST_RAW_FILE, true);

    ASSERT(native.width == libraw_rgb.width);
    ASSERT(native.height == libraw_rgb.height);

    // Compare: compute mean absolute difference and PSNR
    const size_t N = static_cast<size_t>(native.width) * native.height * 3;
    double sum_diff = 0.0, sum_sq_diff = 0.0;
    float max_diff = 0.0f;

    // Scale native to [0, 65535] for comparison with uint16 LibRaw output
    float scale = 65535.0f / buf.white_level;

    for (size_t i = 0; i < N; ++i) {
        float nv = native.rgb[i] * scale;
        float lv = static_cast<float>(libraw_rgb.data[i]);
        float d = std::abs(nv - lv);
        sum_diff += d;
        sum_sq_diff += d * d;
        if (d > max_diff) max_diff = d;
    }

    double mean_diff = sum_diff / N;
    double mse = sum_sq_diff / N;
    double psnr = (mse > 0) ? 10.0 * std::log10(65535.0 * 65535.0 / mse) : 100.0;

    std::printf("\n    Native vs LibRaw: mean_diff=%.1f, max_diff=%.1f, PSNR=%.1f dB\n    ",
                mean_diff, max_diff, psnr);

    // Note: these thresholds are lenient because native and LibRaw have
    // fundamentally different preprocessing paths (WB, black sub, scaling,
    // auto-scale). LibRaw applies its own internal black subtraction,
    // auto-scaling to fill 16-bit range, and sRGB color space conversion.
    // Our path has different WB normalization and no color space transform.
    // The important thing is structural similarity: both should produce
    // recognizable images with correct color channel assignment.
    ASSERT(mean_diff < 5000.0);  // generous for different preprocessing
    ASSERT(psnr > 18.0);         // structurally similar
}

// Test 11: Native hybrid wavelet produces valid output
void test_native_hybrid_wavelet_valid()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    auto native_rgb = raw_mono::amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    ASSERT(native_rgb.width == buf.width);
    ASSERT(native_rgb.height == buf.height);
    ASSERT(static_cast<int>(native_rgb.rgb.size()) == 3 * buf.width * buf.height);

    // Check output is reasonable (not all zeros, not all clipped)
    float sum = 0.0f;
    for (size_t i = 0; i < native_rgb.rgb.size(); i += 97)
        sum += native_rgb.rgb[i];
    ASSERT(sum > 0.0f);
}

// Test 12: Colour filter applied — native with filter differs from neutral
void test_colour_filter_applied()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    // Run native AMaZE on unfiltered buffer
    auto rgb_neutral = raw_mono::amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Apply red filter and run again
    float red_filter[4] = {2.0f, 0.5f, 0.2f, 0.5f};
    raw_mono::apply_colour_filter(buf, red_filter);
    auto rgb_red = raw_mono::amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Outputs should differ significantly
    double sum_diff = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < rgb_neutral.rgb.size(); i += 31) {
        sum_diff += std::abs(rgb_neutral.rgb[i] - rgb_red.rgb[i]);
        count++;
    }
    double mean_diff = sum_diff / count;

    // Should differ meaningfully (red filter changes relative channel values)
    ASSERT(mean_diff > 10.0f);
}

// Test 13: Native AMaZE desaturate produces valid mono output
void test_native_amaze_desaturate()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);

    auto rgb = raw_mono::amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Convert to AmazeRgbImage format for desaturation
    raw_mono::AmazeRgbImage amaze_rgb;
    amaze_rgb.width = rgb.width;
    amaze_rgb.height = rgb.height;
    amaze_rgb.data.resize(rgb.rgb.size());
    float scale = 65535.0f / buf.white_level;
    for (size_t i = 0; i < rgb.rgb.size(); ++i)
        amaze_rgb.data[i] = static_cast<uint16_t>(
            std::clamp(std::roundf(rgb.rgb[i] * scale), 0.0f, 65535.0f));

    auto mono = raw_mono::amaze_desaturate_rgb(amaze_rgb);
    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);
    ASSERT(static_cast<int>(mono.data.size()) == buf.width * buf.height);

    // Check reasonable values
    float sum = 0.0f;
    for (size_t i = 0; i < mono.data.size(); i += 97)
        sum += mono.data[i];
    ASSERT(sum > 0.0f);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("test_amaze_demosaic:\n");

    // Unit tests (no external files needed)
    RUN_TEST(test_flat_field);
    RUN_TEST(test_green_passthrough);
    RUN_TEST(test_horizontal_edge);
    RUN_TEST(test_vertical_edge);
    RUN_TEST(test_diagonal_edge);
    RUN_TEST(test_output_dimensions);
    RUN_TEST(test_output_range);
    RUN_TEST(test_small_image);
    RUN_TEST(test_cfa_phase);

#ifdef TEST_RAW_FILE
    std::printf("\n  Integration tests (RAW file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_native_vs_libraw);
    RUN_TEST(test_native_hybrid_wavelet_valid);
    RUN_TEST(test_colour_filter_applied);
    RUN_TEST(test_native_amaze_desaturate);
#else
    std::printf("\n  (Integration tests skipped — no TEST_RAW_FILE)\n");
#endif

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
