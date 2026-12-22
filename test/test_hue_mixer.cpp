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

static void test_weights_sum_to_one()
{
    float w[kHueBands];
    for (float h = -360.0f; h <= 720.0f; h += 0.37f) {
        hue_band_weights(h, w);
        float sum = 0.0f;
        int nonzero = 0;
        for (float x : w) {
            ASSERT(x >= 0.0f && x <= 1.0f);
            sum += x;
            nonzero += (x > 0.0f);
        }
        ASSERT_NEAR(sum, 1.0f, 1e-5f);
        ASSERT(nonzero <= 2);
    }
}

static void test_band_centres_are_full()
{
    float w[kHueBands];
    for (int b = 0; b < kHueBands; ++b) {
        hue_band_weights(hue_bands[b].centre_deg, w);
        ASSERT_NEAR(w[b], 1.0f, 1e-5f);
    }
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
        ASSERT_NEAR(hue, hue_bands[b].centre_deg, 0.2f);
        ASSERT_NEAR(s, 1.0f, 1e-4f);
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

static void test_centre_gain_is_exact()
{
    // A saturated reference colour at a band centre gets 2^ev.
    for (int b = 0; b < kHueBands; ++b) {
        const float* c = hue_bands[b].swatch;
        auto f = compute_hue_field(solid(c[0], c[1], c[2]), nullptr);
        HueMixParams mix;
        mix.ev[b] = 1.5f;
        auto g = compute_hue_mix_gain(f, mix);
        ASSERT_NEAR(g[0], std::exp2(1.5f), 0.01f);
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

static void test_chroma_ramp_monotonic()
{
    // Desaturating a colour towards grey lowers s monotonically to 0.
    float prev = 2.0f;
    for (float k = 1.0f; k >= 0.0f; k -= 0.05f) {
        float r = 0.5f + 0.4f * k, g = 0.5f, b = 0.5f - 0.3f * k;
        auto f = compute_hue_field(solid(r, g, b, 4, 4), nullptr);
        float h, s;
        hue_field_at(f, 0, 0, h, s);
        ASSERT(s <= prev + 1e-6f);
        prev = s;
    }
    ASSERT(prev == 0.0f);
}

static void test_grey_noise_is_ignored()
{
    // Mid grey with noise: the smoothed field stays (nearly) neutral.
    const int w = 128, h = 128;
    auto img = solid(0.5f, 0.5f, 0.5f, w, h);
    std::mt19937 rng(1);
    std::normal_distribution<float> n(0.0f, 0.01f * 65535.0f);
    for (auto& v : img.data) v += n(rng);
    auto f = compute_hue_field(img, nullptr);
    double sum = 0;
    for (auto s : f.weight) sum += s / 65535.0;
    ASSERT(sum / f.weight.size() < 0.01);
}

static void test_band_weight_map()
{
    auto f = compute_hue_field(solid(1, 0, 0), nullptr);
    auto m = hue_band_weight_map(f, 0);
    ASSERT(m.size() == 256);
    ASSERT_NEAR(m[0], 1.0f, 0.01f);
    auto o = hue_band_weight_map(f, 5);
    ASSERT(o[0] == 0.0f);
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

// ── Blend fit ────────────────────────────────────────────────────────────

// An area of one gain keeps exactly that gain, texture included (a plain
// guided filter would flatten texture below ε towards the mean).
static void test_blend_fit_keeps_texture()
{
    const int w = 96, h = 80;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.2f, 0.8f);
    std::vector<float> L(w * h);
    for (auto& v : L) v = u(rng);
    std::vector<float> g(w * h, 0.37f);
    BlendFitGuide G = blend_fit_guide(L.data(), w, h);
    blend_fit_gain(G, g);
    for (float v : g) ASSERT_NEAR(v, 0.37f, 1e-3f);
}

// A blurred edge (8 px) between blue sky and a green leaf, graded by the
// real mixer (sky darkened, green brightened).  The blended pixels get the
// gain of their blended colour and end up off the optical result, the blend
// of the two filtered colours; the fit brings them back.
static void test_blend_fit_removes_rims()
{
    HueMixParams m;
    m.ev[find_hue_band("aqua")] = -1.0f;
    m.ev[find_hue_band("blue")] = -2.0f;
    m.ev[find_hue_band("orange")] = 0.5f;
    m.ev[find_hue_band("green")] = 1.0f;
    const float sky[3] = {0.42f, 0.58f, 0.85f}, leaf[3] = {0.05f, 0.09f, 0.025f};
    auto lum = [](const float* p) { return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]; };
    const int w = 128, h = 32;
    DemosaicRgbImage im;
    im.width = w; im.height = h; im.white_level = 1.0f;
    im.data.resize(size_t(w) * h * 3);
    std::vector<float> share(size_t(w) * h), L(size_t(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            share[i] = std::clamp((x - 54 + 0.5f) / 8.0f, 0.0f, 1.0f);
            for (int k = 0; k < 3; ++k)
                im.data[i * 3 + k] = share[i] * sky[k] + (1 - share[i]) * leaf[k];
            L[i] = lum(&im.data[i * 3]);
        }
    HueFieldParams hp;
    hp.radius = 0;
    std::vector<float> g = compute_hue_mix_gain(compute_hue_field(im, nullptr, hp), m);
    const float gs = g[16 * w + 120], gl = g[16 * w + 4];
    auto worst = [&](const std::vector<float>& gg) {
        float e = 0;
        for (int x = 0; x < w; ++x) {
            const size_t i = size_t(16) * w + x;
            const float t = share[i] * lum(sky) * gs + (1 - share[i]) * lum(leaf) * gl;
            e = std::max(e, std::fabs(L[i] * gg[i] - t) / t);
        }
        return e;
    };
    const float before = worst(g);
    blend_fit_gain(blend_fit_guide(L.data(), w, h), g);
    const float after = worst(g);
    std::printf("    worst error %.0f%% -> %.0f%% ", 100 * before, 100 * after);
    ASSERT(before > 0.4f);
    ASSERT(after < 0.15f);
    // Away from the edge the gains are untouched.
    ASSERT_NEAR(g[16 * w + 10], gl, 1e-3f * gl);
    ASSERT_NEAR(g[16 * w + 110], gs, 1e-3f * gs);
}

// Scaling the luminance (exposure) does not change the fitted gain.
static void test_blend_fit_exposure_invariant()
{
    const int w = 64, h = 64;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.01f, 0.5f), gu(0.3f, 3.0f);
    std::vector<float> L(w * h), L4(w * h), g(w * h);
    for (size_t i = 0; i < L.size(); ++i) { L[i] = u(rng); L4[i] = 4 * L[i]; g[i] = gu(rng); }
    std::vector<float> g4 = g;
    blend_fit_gain(blend_fit_guide(L.data(), w, h), g);
    blend_fit_gain(blend_fit_guide(L4.data(), w, h), g4);
    for (size_t i = 0; i < g.size(); ++i) ASSERT_NEAR(g[i], g4[i], 1e-4f * g[i]);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_hue_mixer:\n");

    RUN_TEST(test_weights_sum_to_one);
    RUN_TEST(test_band_centres_are_full);
    RUN_TEST(test_centres_increasing);
    RUN_TEST(test_continuous_across_wrap);
    RUN_TEST(test_find_band);
    RUN_TEST(test_reference_colours_hit_their_band);
    RUN_TEST(test_neutral_is_untouched);
    RUN_TEST(test_zero_mix_is_empty);
    RUN_TEST(test_centre_gain_is_exact);
    RUN_TEST(test_exposure_invariant);
    RUN_TEST(test_chroma_ramp_monotonic);
    RUN_TEST(test_grey_noise_is_ignored);
    RUN_TEST(test_band_weight_map);
    RUN_TEST(test_camera_matrix);
    RUN_TEST(test_ceiling_on_combined_gain);
    RUN_TEST(test_blend_fit_keeps_texture);
    RUN_TEST(test_blend_fit_removes_rims);
    RUN_TEST(test_blend_fit_exposure_invariant);

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
