#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

#include "raw_mono/colour_filter.h"
#include "raw_mono/hue_mixer.h"
#include "colour_matrix.h"

// ── Test helpers ─────────────────────────────────────────────────────────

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

#define ASSERT_NEAR(a, b, tol)                                                \
    do {                                                                      \
        float _a = (a), _b = (b), _t = (tol);                                \
        if (std::abs(_a - _b) > _t) {                                         \
            char _m[256];                                                     \
            std::snprintf(_m, sizeof _m, "%s = %g, expected %g ± %g",        \
                          #a, _a, _b, _t);                                    \
            throw std::runtime_error(_m);                                     \
        }                                                                     \
    } while (0)

using namespace raw_mono;

static float srgb_to_linear(float c)
{
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// A w×h image filled with one display-sRGB colour, scaled by `scale`.
static DemosaicRgbImage solid(float r, float g, float b, int w = 16,
                              int h = 16, float scale = 1.0f)
{
    DemosaicRgbImage img;
    img.width = w;
    img.height = h;
    img.white_level = 65535.0f;
    const float c[3] = {srgb_to_linear(r), srgb_to_linear(g),
                        srgb_to_linear(b)};
    img.data.resize(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < img.data.size(); ++i)
        img.data[i] = c[i % 3] * scale * 65535.0f;
    return img;
}

// ── Band windows ─────────────────────────────────────────────────────────

static void test_windows_cover_all_hues()
{
    float w[kHueBands];
    for (float h = -360.0f; h <= 720.0f; h += 0.37f) {
        hue_band_weights(h, w);
        float top = 0.0f;
        for (float x : w) {
            ASSERT(x >= 0.0f && x <= 1.0f);
            top = std::max(top, x);
        }
        ASSERT(top > 0.6f);   // no hue is out of reach
    }
}

static void test_band_centres_are_full()
{
    // At its own centre a band is nearly full and the strongest.  Blue does
    // not reach red, yellow or green.
    float w[kHueBands];
    for (int b = 0; b < kHueBands; ++b) {
        hue_band_weights(hue_bands[b].centre_deg, w);
        ASSERT(w[b] > 0.9f);
        for (int o = 0; o < kHueBands; ++o) ASSERT(w[o] <= w[b]);
    }
    hue_band_weights(240.0f, w);
    ASSERT(w[0] < 0.02f && w[2] < 0.02f && w[3] < 0.02f);
}

static void test_centres_increasing()
{
    for (int b = 1; b < kHueBands; ++b)
        ASSERT(hue_bands[b].centre_deg > hue_bands[b - 1].centre_deg);
    ASSERT(hue_bands[0].centre_deg >= 0.0f);
    ASSERT(hue_bands[kHueBands - 1].centre_deg < 360.0f);
}

static void test_continuous_across_wrap()
{
    float a[kHueBands], b[kHueBands];
    hue_band_weights(359.999f, a);
    hue_band_weights(0.0f, b);
    for (int i = 0; i < kHueBands; ++i)
        ASSERT_NEAR(a[i], b[i], 1e-4f);
    // And smooth: small steps give small changes everywhere.
    for (float h = 0.0f; h < 360.0f; h += 0.1f) {
        hue_band_weights(h, a);
        hue_band_weights(h + 0.1f, b);
        for (int i = 0; i < kHueBands; ++i)
            ASSERT(std::abs(a[i] - b[i]) < 0.01f);
    }
}

static void test_find_band()
{
    ASSERT(find_hue_band("red") == 0);
    ASSERT(find_hue_band("magenta") == kHueBands - 1);
    ASSERT(find_hue_band("cyan") == -1);
}

// ── Hue field ────────────────────────────────────────────────────────────

static void test_reference_colours_hit_their_band()
{
    for (int b = 0; b < kHueBands; ++b) {
        const float* c = hue_bands[b].swatch;
        auto img = solid(c[0], c[1], c[2]);
        auto f = compute_hue_field(img, nullptr);
        float hue, s;
        hue_field_at(f, 8, 8, hue, s);
        ASSERT_NEAR(hue, hue_bands[b].centre_deg, 0.5f);
        ASSERT(s >= 0.99f && s <= 2.001f);   // secondaries 1, primaries 2
    }
}

static void test_neutral_is_untouched()
{
    HueMixParams mix;
    for (int b = 0; b < kHueBands; ++b) mix.ev[b] = (b % 2) ? 2.0f : -2.0f;
    for (float v : {0.0f, 0.02f, 0.18f, 0.5f, 1.0f}) {
        auto img = solid(v, v, v);
        auto f = compute_hue_field(img, nullptr);
        auto g = compute_hue_mix_gain(f, mix);
        ASSERT(g.size() == img.data.size() / 3);
        for (float x : g) ASSERT(x == 1.0f);
    }
}

static void test_zero_mix_is_empty()
{
    auto f = compute_hue_field(solid(1, 0, 0), nullptr);
    ASSERT(compute_hue_mix_gain(f, HueMixParams{}).empty());
}

static void test_centre_gain_is_strength_scaled()
{
    // A pixel at a band centre gets 2^(s·ev), with s its colour strength.
    for (int b = 0; b < kHueBands; ++b) {
        const float* c = hue_bands[b].swatch;
        auto f = compute_hue_field(solid(c[0], c[1], c[2]), nullptr);
        float hue, s;
        hue_field_at(f, 0, 0, hue, s);
        HueMixParams mix;
        mix.ev[b] = 1.5f;
        auto g = compute_hue_mix_gain(f, mix);
        float w[kHueBands];
        hue_band_weights(hue, w);
        ASSERT_NEAR(std::log2(g[0]), 1.5f * s * w[b], 0.01f);
    }
}

static void test_exposure_invariant()
{
    // Scaling a pixel changes neither its hue nor its chroma weight.
    float h1, s1, h2, s2;
    auto f1 = compute_hue_field(solid(0.4f, 0.6f, 0.9f, 4, 4, 1.0f), nullptr);
    auto f2 = compute_hue_field(solid(0.4f, 0.6f, 0.9f, 4, 4, 0.05f), nullptr);
    hue_field_at(f1, 0, 0, h1, s1);
    hue_field_at(f2, 0, 0, h2, s2);
    ASSERT_NEAR(h1, h2, 0.05f);
    ASSERT_NEAR(s1, s2, 1e-3f);
}

static void test_strength_rises_steadily_from_grey()
{
    // Fading a colour towards grey in linear light lowers s steadily to 0,
    // with no threshold or jump: a jump is what draws outlines on edges.
    const float sky[3] = {0.18f, 0.41f, 1.0f};
    float prev = -1.0f;
    for (int i = 0; i <= 100; ++i) {
        const float k = i / 100.0f;
        DemosaicRgbImage img;
        img.width = img.height = 4;
        img.white_level = 1.0f;
        img.data.resize(48);
        for (int j = 0; j < 48; ++j) img.data[j] = 0.4f * (1 - k) + sky[j % 3] * k;
        float h, s;
        hue_field_at(compute_hue_field(img, nullptr), 0, 0, h, s);
        if (i == 0) ASSERT_NEAR(s, 0.0f, 1e-4f);
        else ASSERT(s > prev && s - prev < 0.05f);
        prev = s;
    }
}

static void test_grey_noise_is_not_amplified()
{
    // Noisy grey (5 % per channel) with neighbouring bands pulled in
    // opposite directions: the mixer adds little noise of its own.
    const int w = 128, h = 128;
    auto img = solid(0.5f, 0.5f, 0.5f, w, h);
    std::mt19937 rng(1);
    std::normal_distribution<float> n(0.0f, 0.05f);
    for (auto& v : img.data) v *= 1.0f + n(rng);
    HueMixParams mix;
    for (int b = 0; b < kHueBands; ++b) mix.ev[b] = (b % 2) ? 1.5f : -1.5f;
    auto g = compute_hue_mix_gain(compute_hue_field(img, nullptr), mix);
    double m = 0, v = 0;
    for (float x : g) m += x;
    m /= g.size();
    for (float x : g) v += (x - m) * (x - m);
    const double sd = std::sqrt(v / g.size());
    std::printf("gain mean %.3f sd %.3f ", m, sd);
    ASSERT_NEAR(static_cast<float>(m), 1.0f, 0.02f);
    ASSERT(sd < 0.05);
}

static void test_band_weight_map()
{
    auto f = compute_hue_field(solid(1, 0, 0), nullptr);
    auto m = hue_band_weight_map(f, 0);
    ASSERT(m.size() == 256);
    ASSERT(m[0] > 1.8f && m[0] <= 2.001f);
    auto o = hue_band_weight_map(f, 5);
    ASSERT(o[0] < 0.02f);
}

// ── Camera matrix ────────────────────────────────────────────────────────

static void test_camera_matrix()
{
    float none[4][3] = {};
    float m[3][3] = {{9, 9, 9}, {9, 9, 9}, {9, 9, 9}};
    ASSERT(!camera_to_srgb_matrix(none, m));
    ASSERT(m[0][0] == 9.0f);

    // A plausible ColorMatrix: rows of the result sum to 1, so a
    // white-balanced neutral stays neutral.
    float cam_xyz[4][3] = {{0.8380f, -0.2630f, -0.0639f},
                           {-0.2887f, 1.0725f, 0.2496f},
                           {-0.0627f, 0.1427f, 0.5438f},
                           {0, 0, 0}};
    ASSERT(camera_to_srgb_matrix(cam_xyz, m));
    for (int i = 0; i < 3; ++i)
        ASSERT_NEAR(m[i][0] + m[i][1] + m[i][2], 1.0f, 1e-5f);
}

// ── Combined gain and ceiling ───────────────────────────────────────────

static void test_ceiling_on_combined_gain()
{
    // Filter ×1.5 and mixer ×2 → ×3 without a ceiling, capped to < 2 with
    // ceiling 2; darkening passes through.
    ASSERT_NEAR(shaped_gain(1.5f, 1.0f, 0.0f, 2.0f), 3.0f, 1e-5f);
    float c = shaped_gain(1.5f, 1.0f, 2.0f, 2.0f);
    ASSERT(c > 1.0f && c < 2.0f);
    ASSERT_NEAR(shaped_gain(1.0f, 1.0f, 2.0f, 0.5f), 0.5f, 1e-6f);
    // Strength applies to the filter only.
    ASSERT_NEAR(shaped_gain(2.0f, 2.0f, 0.0f, 2.0f), 8.0f, 1e-4f);

    MonoImage in;
    in.width = 2; in.height = 1; in.white_level = 1.0f;
    in.data = {0.25f, 0.25f};
    MonoImage out;
    apply_gain_map(out, in, {}, 1.0f, 0.0f, {2.0f, 0.5f});
    ASSERT_NEAR(out.data[0], 0.5f, 1e-6f);
    ASSERT_NEAR(out.data[1], 0.125f, 1e-6f);
}

// ── Edges ────────────────────────────────────────────────────────────────

// Blurred edges between blue sky, darkened, and other colours.  The right
// answer is an optical filter's: each blended pixel is the same blend of the
// two filtered sides.  Checks that no blend is brighter than both sides (a
// ring) or far above the right answer (a rim), and that the sky keeps its
// own gain right up to the edge (no halo).
static void test_no_rim_or_halo_at_edges()
{
    HueMixParams m;
    m.ev[find_hue_band("blue")] = -2.0f;
    const float sky[3] = {0.18f, 0.41f, 1.0f};
    struct { const char* name; float c[3]; float max_rim; } others[] = {
        {"twig",  {0.13f, 0.12f, 0.10f}, 0.10f},
        {"berry", {0.96f, 0.22f, 0.23f}, 0.70f},   // blends through purple
        {"white", {0.60f, 0.60f, 0.60f}, 0.30f},   // 1 px edge: colour blur
        {"leaf",  {0.80f, 0.60f, 0.08f}, 0.50f},
    };
    auto lum = [](const float* p) { return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]; };
    const int w = 128, h = 32;
    for (const auto& o : others) {
        float worst = 0.0f, ring = 0.0f;
        for (float width : {1.0f, 2.0f, 4.0f, 20.0f}) {
            DemosaicRgbImage im;
            im.width = w; im.height = h; im.white_level = 1.0f;
            im.data.resize(size_t(w) * h * 3);
            std::vector<float> share(w);
            for (int x = 0; x < w; ++x)
                share[x] = std::clamp((x - 54 + 0.5f) / width, 0.0f, 1.0f);
            for (size_t i = 0; i < im.data.size(); ++i) {
                const float a = share[(i / 3) % w];
                im.data[i] = a * sky[i % 3] + (1 - a) * o.c[i % 3];
            }
            const auto g = compute_hue_mix_gain(compute_hue_field(im, nullptr), m);
            const float fs = lum(sky) * g[16 * w + 120], fo = lum(o.c) * g[16 * w + 4];
            ASSERT(fs < 0.45f * lum(sky));
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(16) * w + x;
                const float out = lum(&im.data[i * 3]) * g[i];
                const float right = share[x] * fs + (1 - share[x]) * fo;
                worst = std::max(worst, out / right - 1.0f);
                ring = std::max(ring, out / std::max(fs, fo) - 1.0f);
                if (x >= 54 + width + 4) ASSERT_NEAR(out / fs, 1.0f, 0.005f);
            }
        }
        std::printf("%s:+%.0f%%/ring %.0f%% ", o.name, 100 * worst, 100 * ring);
        ASSERT(worst < o.max_rim);
        ASSERT(ring < 0.07f);
    }
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_hue_mixer:\n");

    RUN_TEST(test_windows_cover_all_hues);
    RUN_TEST(test_band_centres_are_full);
    RUN_TEST(test_centres_increasing);
    RUN_TEST(test_continuous_across_wrap);
    RUN_TEST(test_find_band);
    RUN_TEST(test_reference_colours_hit_their_band);
    RUN_TEST(test_neutral_is_untouched);
    RUN_TEST(test_zero_mix_is_empty);
    RUN_TEST(test_centre_gain_is_strength_scaled);
    RUN_TEST(test_exposure_invariant);
    RUN_TEST(test_strength_rises_steadily_from_grey);
    RUN_TEST(test_grey_noise_is_not_amplified);
    RUN_TEST(test_band_weight_map);
    RUN_TEST(test_camera_matrix);
    RUN_TEST(test_ceiling_on_combined_gain);
    RUN_TEST(test_no_rim_or_halo_at_edges);

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
