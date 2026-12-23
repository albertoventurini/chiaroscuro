// Unit tests for adaptive_denoise_rgb (structure-adaptive, noise-relative).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "raw_mono/adaptive_denoise_rgb.h"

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

#define CHECK(cond)                                                           \
    do {                                                                      \
        if (!(cond)) throw std::runtime_error("check failed: " #cond);        \
    } while (0)

using namespace raw_mono;
















static constexpr int   W  = 512;
static constexpr int   H  = 384;
static constexpr float WL = 4095.0f;
static constexpr int   SPLIT = W / 2;   // left: flat ramp ("sky"); right: texture

// Clean grey scene: smooth ramp on the left, high-contrast fine texture on
// the right.
static std::vector<float> make_truth()
{
    std::vector<float> t(static_cast<size_t>(W) * H);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float v;
            if (x < SPLIT) {
                v = 1500.0f + 1000.0f * static_cast<float>(y) / H;
            } else {
                // twig-like fine texture: random ±600 on a 2-px grid
                v = 2000.0f + 600.0f * u(rng);
            }
            t[static_cast<size_t>(y) * W + x] = v;
        }
    return t;
}

// Grey RGB with signal-dependent noise var = a*Y + b, identical in R,G,B
// plus independent per-channel chroma noise.
static DemosaicRgbImage make_noisy(const std::vector<float>& truth, float a, float b)
{
    DemosaicRgbImage img;
    img.width = W;
    img.height = H;
    img.white_level = WL;
    img.data.resize(truth.size() * 3);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < truth.size(); ++i) {
        float s = std::sqrt(a * truth[i] + b);
        float lum = s * nd(rng);
        for (int c = 0; c < 3; ++c)
            img.data[i * 3 + c] = std::clamp(truth[i] + lum + 0.3f * s * nd(rng), 0.0f, WL);
    }
    return img;
}

static float luma(const DemosaicRgbImage& img, size_t i)
{
    return 0.2126f * img.data[i * 3] + 0.7152f * img.data[i * 3 + 1]
         + 0.0722f * img.data[i * 3 + 2];
}

static AdaptiveDenoiseParams enabled_params()
{
    AdaptiveDenoiseParams p;
    p.enabled = true;
    p.smooth_denoise = 1.0f;
    p.shadow_denoise = 0.0f;
    return p;
}

// RMS error vs. truth over the inner part of the flat region.
static double flat_rms(const DemosaicRgbImage& img, const std::vector<float>& truth)
{
    double se = 0.0;
    size_t cnt = 0;
    for (int y = 32; y < H - 32; ++y)
        for (int x = 32; x < SPLIT - 48; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            double e = luma(img, i) - truth[i];
            se += e * e;
            ++cnt;
        }
    return std::sqrt(se / cnt);
}

static void test_flat_area_noise_removed()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    double before = flat_rms(img, truth);
    std::vector<float> weight;
    adaptive_denoise_rgb(img, enabled_params(), &weight);
    double after = flat_rms(img, truth);
    std::printf("[rms %.1f -> %.1f] ", before, after);
    CHECK(after < 0.35 * before);

    // Flat region is (almost) fully weighted
    double wsum = 0.0;
    size_t cnt = 0;
    for (int y = 32; y < H - 32; ++y)
        for (int x = 32; x < SPLIT - 48; ++x, ++cnt)
            wsum += weight[static_cast<size_t>(y) * W + x];
    CHECK(wsum / cnt > 0.85);
}

static void test_texture_untouched()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    auto orig = img.data;
    adaptive_denoise_rgb(img, enabled_params());
    // Inside the textured region (away from the border with the flat
    // area) every RGB value must be bit-identical.
    for (int y = 0; y < H; ++y)
        for (int x = SPLIT + 24; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            for (int c = 0; c < 3; ++c)
                CHECK(img.data[i * 3 + c] == orig[i * 3 + c]);
        }
}

// No "noise halo": the protected zone must hug the texture.  Flat pixels
// a few pixels from the texture boundary are denoised (almost) fully,
// and noise there drops like in the open flat area.
static void test_mask_hugs_texture()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    auto noisy = img;
    std::vector<float> weight;
    adaptive_denoise_rgb(img, enabled_params(), &weight);
    double wsum = 0.0, se_b = 0.0, se_a = 0.0;
    size_t cnt = 0;
    for (int y = 16; y < H - 16; ++y)
        for (int x = SPLIT - 6; x < SPLIT - 2; ++x, ++cnt) {
            size_t i = static_cast<size_t>(y) * W + x;
            wsum += weight[i];
            double eb = luma(noisy, i) - truth[i], ea = luma(img, i) - truth[i];
            se_b += eb * eb; se_a += ea * ea;
        }
    CHECK(wsum / cnt > 0.8);
    CHECK(std::sqrt(se_a / cnt) < 0.5 * std::sqrt(se_b / cnt));
}

// Noise whose variance changes from pixel to pixel must still read as
// flat.  Demosaiced Bayer noise is like that (R and B sites carry the
// white-balance gain): heavy-tailed overall (kurtosis ≈ 4.3 measured in a
// real underexposed sky).  A Gaussian-quantile σ estimate then under-states
// the mean energy, and open sky was only partly denoised.
static void test_heavy_tailed_noise_flat()
{
    auto truth = make_truth();
    DemosaicRgbImage img;
    img.width = W; img.height = H; img.white_level = WL;
    img.data.resize(truth.size() * 3);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float site[2][2] = {{2.0f, 0.6f}, {0.6f, 2.0f}};   // R G / G B
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            float s = std::sqrt(truth[i] + 25.0f) * site[y & 1][x & 1];
            float lum = s * nd(rng);
            for (int c = 0; c < 3; ++c)
                img.data[i * 3 + c] = std::clamp(truth[i] + lum + 0.3f * s * nd(rng), 0.0f, WL);
        }
    std::vector<float> weight;
    adaptive_denoise_rgb(img, enabled_params(), &weight);
    double wsum = 0.0;
    size_t cnt = 0;
    for (int y = 32; y < H - 32; ++y)
        for (int x = 32; x < SPLIT - 48; ++x, ++cnt)
            wsum += weight[static_cast<size_t>(y) * W + x];
    CHECK(wsum / cnt > 0.9);
}

// Colour must not bleed across an edge.  Blue sky next to a warm trunk of
// the same luminance: the sky must keep its blue right up to the edge, or
// a colour filter or the hue mixer turns the bleed into a bright band.
// Chroma noise must still drop.
static void test_colour_stays_inside_edges()
{
    const float sky[3] = {900.0f, 1500.0f, 2600.0f};
    const float ys = 0.2126f * sky[0] + 0.7152f * sky[1] + 0.0722f * sky[2];
    float bark[3] = {1.25f, 0.95f, 0.76f};
    const float yb = 0.2126f * bark[0] + 0.7152f * bark[1] + 0.0722f * bark[2];
    for (float& v : bark) v *= ys / yb;

    DemosaicRgbImage img;
    img.width = W; img.height = H; img.white_level = WL;
    img.data.resize(static_cast<size_t>(W) * H * 3);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 30.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                img.data[(static_cast<size_t>(y) * W + x) * 3 + c] =
                    (x < SPLIT ? sky[c] : bark[c]) + nd(rng);
    const auto noisy = img;
    adaptive_denoise_rgb(img, enabled_params());

    // Blue minus luminance: mean and noise over columns [x0, x1).
    auto chroma = [&](const DemosaicRgbImage& im, int x0, int x1, double& mean, double& sd) {
        double s = 0.0, s2 = 0.0; size_t cnt = 0;
        for (int y = 32; y < H - 32; ++y)
            for (int x = x0; x < x1; ++x, ++cnt) {
                size_t i = static_cast<size_t>(y) * W + x;
                double v = im.data[i * 3 + 2] - luma(im, i);
                s += v; s2 += v * v;
            }
        mean = s / cnt;
        sd = std::sqrt(std::max(0.0, s2 / cnt - mean * mean));
    };
    const double step = (sky[2] - ys) - (bark[2] - ys);
    double worst = 0.0, mean, sd;
    for (int d = 2; d <= 60; d += 2) {
        chroma(img, SPLIT - d, SPLIT - d + 2, mean, sd);
        worst = std::max(worst, std::fabs(mean - (sky[2] - ys)) / step);
        chroma(img, SPLIT + d - 2, SPLIT + d, mean, sd);
        worst = std::max(worst, std::fabs(mean - (bark[2] - ys)) / step);
    }
    double sd_before, sd_after;
    chroma(noisy, 64, SPLIT - 64, mean, sd_before);
    chroma(img, 64, SPLIT - 64, mean, sd_after);
    std::printf("[bleed %.1f%%, noise %.1f -> %.1f] ", 100.0 * worst, sd_before, sd_after);
    CHECK(worst < 0.02);
    CHECK(sd_after < 0.35 * sd_before);
}

static void test_brightness_dependent_noise()
{
    // Strongly signal-dependent noise: a single global sigma would
    // under-denoise the bright end.  Both ends of the ramp must improve.
    auto truth = make_truth();
    auto img = make_noisy(truth, 3.0f, 4.0f);
    auto noisy = img;
    adaptive_denoise_rgb(img, enabled_params());
    auto band_rms = [&](const DemosaicRgbImage& im, int y0, int y1) {
        double se = 0.0; size_t cnt = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = 32; x < SPLIT - 48; ++x, ++cnt) {
                size_t i = static_cast<size_t>(y) * W + x;
                double e = luma(im, i) - truth[i];
                se += e * e;
            }
        return std::sqrt(se / cnt);
    };
    double dark_b = band_rms(noisy, 32, 120), dark_a = band_rms(img, 32, 120);
    double lite_b = band_rms(noisy, H - 120, H - 32), lite_a = band_rms(img, H - 120, H - 32);
    std::printf("[dark %.1f->%.1f bright %.1f->%.1f] ", dark_b, dark_a, lite_b, lite_a);
    CHECK(dark_a < 0.4 * dark_b);
    CHECK(lite_a < 0.4 * lite_b);
}

// A photo that is textured nearly everywhere, with a small calm strip (1/8).
// The noise must be read from the strip.  Read from the calmest fifth, as it
// once was, texture counted as noise and was smoothed away.
static void test_small_calm_part_is_enough()
{
    const int calm = H / 8;
    std::vector<float> truth(static_cast<size_t>(W) * H);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> fine(truth.size());
    for (float& v : fine) v = nd(rng);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            // Texture at several scales: white noise plus its 4x4 mean, ±7 %
            float broad = 0.0f;
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i)
                    broad += fine[static_cast<size_t>((y + j) % H) * W + (x + i) % W] / 4.0f;
            const size_t i = static_cast<size_t>(y) * W + x;
            truth[i] = 1000.0f + 1500.0f * x / W;
            if (y >= calm) truth[i] *= 1.0f + 0.05f * (fine[i] + broad);
        }
    auto img = make_noisy(truth, 1.0f, 25.0f);
    const auto noisy = img;
    adaptive_denoise_rgb(img, enabled_params());
    auto rms = [&](const DemosaicRgbImage& im, int y0, int y1) {
        double se = 0.0; size_t cnt = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = 16; x < W - 16; ++x, ++cnt) {
                const size_t i = static_cast<size_t>(y) * W + x;
                const double e = luma(im, i) - truth[i];
                se += e * e;
            }
        return std::sqrt(se / cnt);
    };
    const double calm_b = rms(noisy, 8, calm - 8), calm_a = rms(img, 8, calm - 8);
    const double tex_b = rms(noisy, calm + 8, H - 8), tex_a = rms(img, calm + 8, H - 8);
    std::printf("[calm %.1f->%.1f texture %.1f->%.1f] ", calm_b, calm_a, tex_b, tex_a);
    CHECK(calm_a < 0.5 * calm_b);
    CHECK(tex_a < 1.05 * tex_b);
}

static void test_protect_zero_still_runs()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    auto p = enabled_params();
    p.detail_protect = 0.0f;
    std::vector<float> weight;
    adaptive_denoise_rgb(img, p, &weight);
    // With no protection the weight is the strength everywhere
    for (float v : weight) CHECK(std::fabs(v - 1.0f) < 1e-6f);
}

static void test_disabled_is_noop()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    auto orig = img.data;
    AdaptiveDenoiseParams p;   // enabled = false
    adaptive_denoise_rgb(img, p);
    CHECK(img.data == orig);
}

static void test_strength_zero_is_noop()
{
    auto truth = make_truth();
    auto img = make_noisy(truth, 1.0f, 25.0f);
    auto orig = img.data;
    auto p = enabled_params();
    p.smooth_denoise = 0.0f;
    p.shadow_denoise = 0.3f;     // active, but boost of zero is zero
    adaptive_denoise_rgb(img, p);
    CHECK(img.data == orig);
}

int main()
{
    std::printf("Adaptive denoise tests:\n");
    RUN_TEST(test_flat_area_noise_removed);
    RUN_TEST(test_texture_untouched);
    RUN_TEST(test_mask_hugs_texture);
    RUN_TEST(test_heavy_tailed_noise_flat);
    RUN_TEST(test_colour_stays_inside_edges);
    RUN_TEST(test_brightness_dependent_noise);
    RUN_TEST(test_small_calm_part_is_enough);
    RUN_TEST(test_protect_zero_still_runs);
    RUN_TEST(test_disabled_is_noop);
    RUN_TEST(test_strength_zero_is_noop);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
