#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/residual_fusion.h"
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
// Test 1: Strength=0 reproduces adaptive
// =========================================================================

static void test_strength_zero_matches_adaptive()
{
    // With strength=0, residual fusion should produce output identical
    // to adaptive fusion (within float tolerance).
    auto buf = make_uniform_buf(32, 1000.0f, 800.0f, 600.0f, 800.0f);

    raw_mono::AdaptiveFusionParams ap;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, ap).mono;

    raw_mono::ResidualFusionParams rp;
    rp.adaptive = ap;
    rp.strength = 0.0f;
    auto residual = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    ASSERT(residual.width == adaptive.width);
    ASSERT(residual.height == adaptive.height);

    float max_err = 0.0f;
    for (size_t i = 0; i < adaptive.data.size(); ++i) {
        float err = std::fabs(residual.data[i] - adaptive.data[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 2: Wavelet perfect reconstruction
// =========================================================================

static void test_wavelet_perfect_reconstruction()
{
    // Decompose a signal into N wavelet scales and verify that summing
    // all detail scales + lowpass reproduces the original.
    const int W = 32, H = 32;
    const size_t npix = W * H;

    // Create a test signal with various frequencies
    std::vector<float> signal(npix);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            signal[r * W + c] = 500.0f + 100.0f * std::sin(0.5f * r)
                               + 50.0f * std::cos(1.2f * c);

    std::vector<float> smooth(signal);
    std::vector<float> blurred(npix);
    std::vector<float> tmp(npix);
    std::vector<float> sum_details(npix, 0.0f);

    int num_scales = 3;
    for (int j = 1; j <= num_scales; ++j) {
        int spacing = 1 << (j - 1);
        raw_mono::detail::atrous_blur(smooth.data(), blurred.data(),
                                       tmp.data(), W, H, spacing);
        for (size_t i = 0; i < npix; ++i)
            sum_details[i] += smooth[i] - blurred[i];
        std::swap(smooth, blurred);
    }

    // Add lowpass
    for (size_t i = 0; i < npix; ++i)
        sum_details[i] += smooth[i];

    // Verify reconstruction matches original
    float max_err = 0.0f;
    for (size_t i = 0; i < npix; ++i) {
        float err = std::fabs(sum_details[i] - signal[i]);
        if (err > max_err) max_err = err;
    }
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 3: Notch filter kills checkerboard
// =========================================================================

static void test_notch_kills_checkerboard()
{
    // Pure checkerboard signal (-1)^(r+c) should be killed by the
    // 3-tap notch filter [1/4, 1/2, 1/4] applied separably.
    const int W = 32, H = 32;
    const size_t npix = W * H;

    std::vector<float> checker(npix);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            checker[r * W + c] = ((r + c) % 2 == 0) ? 1.0f : -1.0f;

    // We need to directly call the notch filter — it's static in
    // residual_fusion.cpp, so we replicate the 3-tap notch here.
    std::vector<float> tmp(npix);
    std::vector<float> notched(npix);

    // Horizontal pass
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int xl = (x > 0) ? x - 1 : 1;
            int xr = (x < W - 1) ? x + 1 : W - 2;
            tmp[y * W + x] = 0.25f * checker[y * W + xl]
                           + 0.50f * checker[y * W + x]
                           + 0.25f * checker[y * W + xr];
        }
    }
    // Vertical pass
    for (int y = 0; y < H; ++y) {
        int ya = (y > 0) ? y - 1 : 1;
        int yb = (y < H - 1) ? y + 1 : H - 2;
        for (int x = 0; x < W; ++x) {
            notched[y * W + x] = 0.25f * tmp[ya * W + x]
                               + 0.50f * tmp[y * W + x]
                               + 0.25f * tmp[yb * W + x];
        }
    }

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
// Test 4: Notch filter preserves low-frequency content
// =========================================================================

static void test_notch_preserves_lowfreq()
{
    // A smooth gradient should pass through the notch filter nearly unchanged.
    const int W = 32, H = 32;
    const size_t npix = W * H;

    std::vector<float> gradient(npix);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            gradient[r * W + c] = static_cast<float>(r + c);

    std::vector<float> tmp(npix);
    std::vector<float> notched(npix);

    // Horizontal pass
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int xl = (x > 0) ? x - 1 : 1;
            int xr = (x < W - 1) ? x + 1 : W - 2;
            tmp[y * W + x] = 0.25f * gradient[y * W + xl]
                           + 0.50f * gradient[y * W + x]
                           + 0.25f * gradient[y * W + xr];
        }
    }
    // Vertical pass
    for (int y = 0; y < H; ++y) {
        int ya = (y > 0) ? y - 1 : 1;
        int yb = (y < H - 1) ? y + 1 : H - 2;
        for (int x = 0; x < W; ++x) {
            notched[y * W + x] = 0.25f * tmp[ya * W + x]
                               + 0.50f * tmp[y * W + x]
                               + 0.25f * tmp[yb * W + x];
        }
    }

    // Interior pixels should match closely (linear signal is DC + 1st harmonic)
    float max_err = 0.0f;
    for (int r = 2; r < H - 2; ++r)
        for (int c = 2; c < W - 2; ++c) {
            float err = std::fabs(notched[r * W + c] - gradient[r * W + c]);
            if (err > max_err) max_err = err;
        }
    ASSERT(max_err < 0.01f);
}

// =========================================================================
// Test 5: Neutral data — residual is near zero
// =========================================================================

static void test_neutral_residual_near_zero()
{
    // All channels equal → direct ≈ adaptive → residual ≈ 0.
    // Output ≈ adaptive ≈ direct.
    auto buf = make_uniform_buf(32, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::ResidualFusionParams rp;
    auto result = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 1.0f);
}

// =========================================================================
// Test 6: Output clamping
// =========================================================================

static void test_output_clamping()
{
    auto buf = make_uniform_buf(16, 4000.0f, 4000.0f, 4000.0f, 4000.0f);
    buf.white_level = 4095.0f;

    raw_mono::ResidualFusionParams rp;
    auto result = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    for (float v : result.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= result.white_level);
    }
}

// =========================================================================
// Test 7: Num_scales auto-clamping for small images
// =========================================================================

static void test_scale_auto_clamp()
{
    // 16×16 image with num_scales=5 → should auto-reduce, not crash.
    auto buf = make_uniform_buf(16, 500.0f, 500.0f, 500.0f, 500.0f);

    raw_mono::ResidualFusionParams rp;
    rp.num_scales = 5;

    auto result = raw_mono::bayer_to_mono_residual(buf, rp).mono;
    ASSERT(result.width == 16);
    ASSERT(result.height == 16);

    for (size_t i = 0; i < result.data.size(); ++i)
        ASSERT(std::fabs(result.data[i] - 500.0f) < 1.0f);
}

// =========================================================================
// Test 8: Output dimensions and white level
// =========================================================================

static void test_output_metadata()
{
    auto buf = make_uniform_buf(20, 700.0f, 500.0f, 300.0f, 500.0f);
    buf.white_level = 3841.0f;

    raw_mono::ResidualFusionParams rp;
    auto result = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    ASSERT(result.width == buf.width);
    ASSERT(result.height == buf.height);
    ASSERT(result.white_level == buf.white_level);
    ASSERT(result.data.size() == buf.data.size());
}

// =========================================================================
// Test 9: Mid-frequency detail recovery
// =========================================================================

static void test_midfreq_detail_recovery()
{
    // Create a coloured Bayer mosaic with a sinusoidal luminance pattern
    // at period ~4px (scale 2 territory).  Adaptive fusion will attenuate
    // this in coloured areas.  Residual fusion should recover it.
    const int sz = 64;
    raw_mono::ProcessingBuffer buf;
    buf.width       = sz;
    buf.height      = sz;
    buf.filters     = 0xB4B4B4B4;
    buf.top_margin  = 0;
    buf.left_margin = 0;
    buf.white_level = 4095.0f;
    buf.data.resize(static_cast<size_t>(sz) * sz);

    // Strongly coloured: R=1200, G=800, B=400 + sinusoidal luminance modulation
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

    // Adaptive fusion
    raw_mono::AdaptiveFusionParams ap;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, ap).mono;

    // Residual fusion with full strength
    raw_mono::ResidualFusionParams rp;
    rp.adaptive = ap;
    rp.strength = 1.0f;
    auto residual = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    // Measure sinusoidal amplitude in the interior (avoid borders).
    // Use a horizontal scan in a central row.
    int mid_r = sz / 2;
    float adap_min = adaptive.data[mid_r * sz + 16];
    float adap_max = adap_min;
    float resid_min = residual.data[mid_r * sz + 16];
    float resid_max = resid_min;

    for (int c = 16; c < sz - 16; ++c) {
        float av = adaptive.data[mid_r * sz + c];
        float rv = residual.data[mid_r * sz + c];
        if (av < adap_min) adap_min = av;
        if (av > adap_max) adap_max = av;
        if (rv < resid_min) resid_min = rv;
        if (rv > resid_max) resid_max = rv;
    }

    float adap_range  = adap_max - adap_min;
    float resid_range = resid_max - resid_min;

    // Residual fusion should recover more mid-frequency amplitude
    ASSERT(resid_range >= adap_range);
}

// =========================================================================
// Test 10: Coloured areas — grid suppression maintained
// =========================================================================

static void test_coloured_grid_suppression()
{
    // Strongly coloured uniform pattern (no spatial variation except grid).
    // Residual fusion should still suppress the grid artifact.
    auto buf = make_uniform_buf(32, 1200.0f, 600.0f, 300.0f, 600.0f);

    // Adaptive fusion
    raw_mono::AdaptiveFusionParams ap;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, ap).mono;

    // Residual fusion
    raw_mono::ResidualFusionParams rp;
    rp.adaptive = ap;
    auto residual = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    // Measure 2×2 block variation in the interior
    int r0 = 14, c0 = 14;
    float adap_min = adaptive.data[r0 * 32 + c0], adap_max = adap_min;
    float resid_min = residual.data[r0 * 32 + c0], resid_max = resid_min;

    for (int r = r0; r <= r0 + 1; ++r)
        for (int c = c0; c <= c0 + 1; ++c) {
            float av = adaptive.data[r * 32 + c];
            float rv = residual.data[r * 32 + c];
            if (av < adap_min) adap_min = av;
            if (av > adap_max) adap_max = av;
            if (rv < resid_min) resid_min = rv;
            if (rv > resid_max) resid_max = rv;
        }

    float input_range = 1200.0f - 300.0f;  // original grid magnitude
    float adap_range  = adap_max - adap_min;
    float resid_range = resid_max - resid_min;

    // Both should suppress the grid compared to direct readout
    ASSERT(adap_range < input_range);
    ASSERT(resid_range < input_range);
}

// =========================================================================
// Integration tests — require a real RAW file
// =========================================================================
#ifdef TEST_RAW_FILE

#include "raw_mono/raw_import.h"
#include "raw_mono/filters.h"

static void test_residual_fusion_real_file()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    raw_mono::ResidualFusionParams rp;
    auto mono = raw_mono::bayer_to_mono_residual(buf, rp).mono;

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

static void test_residual_fusion_real_file_red_filter()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_red.weights);

    raw_mono::ResidualFusionParams rp;
    auto mono = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    ASSERT(mono.width == buf.width);
    ASSERT(mono.height == buf.height);

    for (float v : mono.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= mono.white_level);
    }
}

static void test_residual_vs_adaptive_sharpness()
{
    // Residual fusion should produce at least as much sharpness as adaptive.
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::linearise(img);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    raw_mono::apply_colour_filter(buf, raw_mono::filter_neutral.weights);

    raw_mono::AdaptiveFusionParams ap;
    auto adaptive = raw_mono::bayer_to_mono_adaptive(buf, ap).mono;

    raw_mono::ResidualFusionParams rp;
    rp.adaptive = ap;
    auto residual = raw_mono::bayer_to_mono_residual(buf, rp).mono;

    // Compute sum of absolute horizontal gradients as a sharpness proxy
    double adap_grad = 0.0, resid_grad = 0.0;
    int W = adaptive.width, H = adaptive.height;
    for (int r = 0; r < H; ++r)
        for (int c = 1; c < W; ++c) {
            size_t idx = static_cast<size_t>(r) * W + c;
            adap_grad  += std::fabs(adaptive.data[idx] - adaptive.data[idx - 1]);
            resid_grad += std::fabs(residual.data[idx] - residual.data[idx - 1]);
        }

    // Residual fusion should be at least as sharp
    ASSERT(resid_grad >= adap_grad * 0.95);
}

#endif // TEST_RAW_FILE

// =========================================================================
// Main
// =========================================================================

int main()
{
    std::printf("Unit tests — residual fusion:\n");
    RUN_TEST(test_strength_zero_matches_adaptive);
    RUN_TEST(test_wavelet_perfect_reconstruction);
    RUN_TEST(test_notch_kills_checkerboard);
    RUN_TEST(test_notch_preserves_lowfreq);
    RUN_TEST(test_neutral_residual_near_zero);
    RUN_TEST(test_output_clamping);
    RUN_TEST(test_scale_auto_clamp);
    RUN_TEST(test_output_metadata);
    RUN_TEST(test_midfreq_detail_recovery);
    RUN_TEST(test_coloured_grid_suppression);

#ifdef TEST_RAW_FILE
    std::printf("\nIntegration tests — residual fusion (file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_residual_fusion_real_file);
    RUN_TEST(test_residual_fusion_real_file_red_filter);
    RUN_TEST(test_residual_vs_adaptive_sharpness);
#else
    std::printf("\nIntegration tests: SKIPPED (no TEST_RAW_FILE defined)\n");
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
