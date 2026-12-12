// Tests for the particle-model film grain (src/grain.cpp).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "raw_mono/grain.h"
#include "raw_mono/presets.h"

using namespace raw_mono;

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

#define ASSERT_MSG(cond, msg)                                                 \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error(std::string("assertion failed: " #cond   \
                                                 " — ") + (msg));             \
    } while (0)

#define ASSERT(cond) ASSERT_MSG(cond, "")

static MonoImage make_flat(int w, int h, float value)
{
    MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.assign(static_cast<size_t>(w) * h, value);
    return img;
}

static GrainParams default_params()
{
    GrainParams p;
    p.enabled = true;
    p.seed = 1234;
    return p;
}

struct Stats { double mean, var, skew; };

static Stats stats_of(const std::vector<double>& x)
{
    double n = static_cast<double>(x.size());
    double m = 0;
    for (double v : x) m += v;
    m /= n;
    double m2 = 0, m3 = 0;
    for (double v : x) {
        double d = v - m;
        m2 += d * d;
        m3 += d * d * d;
    }
    m2 /= n;
    m3 /= n;
    return {m, m2, m2 > 0 ? m3 / std::pow(m2, 1.5) : 0.0};
}

static double density_of(float v)
{
    double L = v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    return -std::log10(std::max(L, 1e-6));
}

// Grain a flat field of display value v; return per-pixel density change.
static std::vector<double> density_deviation(float v, const GrainParams& p,
                                             int w = 256, int h = 256,
                                             float out_w = 256.0f)
{
    MonoImage img = make_flat(w, h, v);
    apply_grain(img, p, 0, out_w);
    double d0 = density_of(v);
    std::vector<double> dev(img.data.size());
    for (size_t i = 0; i < dev.size(); ++i)
        dev[i] = density_of(img.data[i]) - d0;
    return dev;
}

// Lag-k horizontal autocorrelation of an image.
static double autocorr(const MonoImage& img, int lag)
{
    double mean = 0;
    for (float v : img.data) mean += v;
    mean /= img.data.size();
    double num = 0, den = 0;
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x + lag < img.width; ++x) {
            double a = img.data[y * img.width + x] - mean;
            double b = img.data[y * img.width + x + lag] - mean;
            num += a * b;
        }
    for (float v : img.data) den += (v - mean) * (v - mean);
    double pairs = static_cast<double>(img.height) * (img.width - lag);
    return (num / pairs) / (den / img.data.size());
}

// ── Building blocks ──────────────────────────────────────────────────────

static void test_field_unit_gaussian()
{
    for (float spacing : {0.7f, 1.0f, 3.0f, 8.0f}) {
        std::vector<double> z;
        for (int y = 0; y < 300; ++y)
            for (int x = 0; x < 300; ++x)
                z.push_back(grain_field(x, y, spacing, 99u, 0u));
        Stats s = stats_of(z);
        double tol_m = spacing > 4 ? 0.12 : 0.05;
        ASSERT_MSG(std::fabs(s.mean) < tol_m, "mean=" + std::to_string(s.mean));
        ASSERT_MSG(std::fabs(s.var - 1.0) < 0.15, "var=" + std::to_string(s.var));
        ASSERT_MSG(std::fabs(s.skew) < 0.15, "skew=" + std::to_string(s.skew));
    }
}

static void test_field_correlation_follows_spacing()
{
    // Neighbouring pixels are strongly correlated for big cells, nearly
    // independent for sub-pixel cells.
    double c_big = 0, c_small = 0;
    int n = 0;
    for (int y = 0; y < 200; ++y)
        for (int x = 0; x < 200; ++x, ++n) {
            c_big += grain_field(x, y, 6.0f, 5u, 0u) * grain_field(x + 1, y, 6.0f, 5u, 0u);
            c_small += grain_field(x, y, 0.6f, 5u, 0u) * grain_field(x + 1, y, 0.6f, 5u, 0u);
        }
    c_big /= n;
    c_small /= n;
    ASSERT_MSG(c_big > 0.8, "c_big=" + std::to_string(c_big));
    ASSERT_MSG(std::fabs(c_small) < 0.1, "c_small=" + std::to_string(c_small));
}

static void test_poisson_quantile_mean_and_skew()
{
    // Integrate over z ~ N(0,1) with a fine midpoint rule.
    for (float mu : {0.3f, 2.0f, 8.0f, 29.0f, 30.0f, 200.0f}) {
        double m = 0, m2 = 0, m3 = 0, wsum = 0;
        const int N = 20000;
        std::vector<double> xs(N), ws(N);
        for (int i = 0; i < N; ++i) {
            double z = -8.0 + 16.0 * (i + 0.5) / N;
            double w = std::exp(-0.5 * z * z);
            xs[i] = grain_poisson_quantile(mu, static_cast<float>(z));
            ws[i] = w;
            m += w * xs[i];
            wsum += w;
        }
        m /= wsum;
        for (int i = 0; i < N; ++i) {
            double d = xs[i] - m;
            m2 += ws[i] * d * d;
            m3 += ws[i] * d * d * d;
        }
        m2 /= wsum;
        m3 /= wsum;
        double skew = m3 / std::pow(m2, 1.5);
        ASSERT_MSG(std::fabs(m - mu) < 0.02 * mu + 0.01,
                   "mu=" + std::to_string(mu) + " mean=" + std::to_string(m));
        // Poisson variance is mu, skew 1/sqrt(mu).
        ASSERT_MSG(std::fabs(m2 - mu) < 0.15 * mu + 0.1,
                   "mu=" + std::to_string(mu) + " var=" + std::to_string(m2));
        ASSERT_MSG(skew > 0.5 / std::sqrt(mu) && skew < 2.0 / std::sqrt(mu),
                   "mu=" + std::to_string(mu) + " skew=" + std::to_string(skew));
    }
}

static void test_poisson_quantile_monotone_continuous()
{
    for (float mu : {0.5f, 5.0f, 25.0f}) {
        // |z| <= 4.5 (beyond it, float CDF saturation is capped by kmax;
        // probability 7e-6).
        float prev = grain_poisson_quantile(mu, -4.5f);
        for (int i = 1; i <= 4000; ++i) {
            float z = -4.5f + 9.0f * i / 4000.0f;
            float x = grain_poisson_quantile(mu, z);
            ASSERT_MSG(x >= prev - 1e-4f, "not monotone at z=" + std::to_string(z));
            ASSERT_MSG(x - prev < 0.5f, "jump at z=" + std::to_string(z));
            prev = x;
        }
    }
}

// ── Whole-image behaviour ────────────────────────────────────────────────

static void test_disabled_is_identity()
{
    MonoImage img = make_flat(64, 64, 0.5f);
    GrainParams p = default_params();
    p.enabled = false;
    apply_grain(img, p, 7, 64.0f);
    for (float v : img.data) ASSERT(v == 0.5f);

    p.enabled = true;
    p.amount = 0.0f;
    apply_grain(img, p, 7, 64.0f);
    for (float v : img.data) ASSERT(v == 0.5f);
}

static void test_deterministic()
{
    GrainParams p = default_params();
    MonoImage a = make_flat(128, 96, 0.45f);
    MonoImage b = a;
    apply_grain(a, p, 0, 128.0f);
    apply_grain(b, p, 0, 128.0f);
    ASSERT(a.data == b.data);

    // Seed 0 uses the image hash; different hashes give different grain.
    p.seed = 0;
    MonoImage c = make_flat(128, 96, 0.45f), d = c;
    apply_grain(c, p, 111, 128.0f);
    apply_grain(d, p, 222, 128.0f);
    ASSERT(c.data != d.data);

    // A fixed seed ignores the image hash.
    p.seed = 9;
    MonoImage e = make_flat(128, 96, 0.45f), f = e;
    apply_grain(e, p, 111, 128.0f);
    apply_grain(f, p, 222, 128.0f);
    ASSERT(e.data == f.data);
}

static void test_mean_roughly_preserved()
{
    GrainParams p = default_params();
    p.amount = 0.6f;
    for (float v : {0.15f, 0.35f, 0.5f, 0.7f, 0.85f}) {
        MonoImage img = make_flat(256, 256, v);
        apply_grain(img, p, 0, 256.0f);
        double m = 0;
        for (float x : img.data) m += x;
        m /= img.data.size();
        ASSERT_MSG(std::fabs(m - v) < 0.03,
                   "v=" + std::to_string(v) + " mean=" + std::to_string(m));
    }
}

static void test_extremes_stay_clean()
{
    GrainParams p = default_params();
    p.amount = 1.0f;
    p.clumpiness = 1.0f;
    MonoImage white = make_flat(64, 64, 1.0f);
    apply_grain(white, p, 0, 64.0f);
    for (float v : white.data) ASSERT_MSG(v > 0.9999f, std::to_string(v));

    MonoImage black = make_flat(64, 64, 0.0f);
    apply_grain(black, p, 0, 64.0f);
    for (float v : black.data) ASSERT_MSG(v < 0.01f, std::to_string(v));
}

static void test_density_variance_peaks_mid()
{
    // Density variance follows p(1 - u p) / n: low in highlights (p → 0),
    // low in deep shadows (p → 1), highest in between.
    GrainParams p = default_params();
    p.amount = 0.5f;
    double v_hi  = stats_of(density_deviation(0.95f, p)).var;   // p ≈ 0.04
    double v_mid = stats_of(density_deviation(0.25f, p)).var;   // p ≈ 0.6
    double v_lo  = stats_of(density_deviation(0.08f, p)).var;   // p ≈ 0.97
    ASSERT_MSG(v_mid > 2.0 * v_hi, "mid=" + std::to_string(v_mid) +
               " hi=" + std::to_string(v_hi));
    ASSERT_MSG(v_mid > 2.0 * v_lo, "mid=" + std::to_string(v_mid) +
               " lo=" + std::to_string(v_lo));
}

static void test_skewed_in_highlights()
{
    // Few developed particles → Poisson right skew in density.
    GrainParams p = default_params();
    p.amount = 1.0f;
    Stats s = stats_of(density_deviation(0.85f, p, 384, 384, 384.0f));
    ASSERT_MSG(s.skew > 0.1, "skew=" + std::to_string(s.skew));
}

static void test_amount_scales_variance()
{
    GrainParams p = default_params();
    p.amount = 0.25f;
    double v1 = stats_of(density_deviation(0.4f, p)).var;
    p.amount = 0.5f;
    double v2 = stats_of(density_deviation(0.4f, p)).var;
    // n ∝ 1/amount², variance ∝ 1/n ∝ amount².
    ASSERT_MSG(v2 > 3.0 * v1 && v2 < 5.0 * v1,
               "ratio=" + std::to_string(v2 / v1));
}

static void test_size_scales_with_output_width()
{
    // Same relative size: doubling the output width doubles the grain in
    // pixels, so correlation at lag 2k matches lag k at half the width.
    GrainParams p = default_params();
    p.size = 0.01f;
    p.amount = 0.5f;
    MonoImage a = make_flat(400, 400, 0.4f);
    MonoImage b = make_flat(800, 800, 0.4f);
    apply_grain(a, p, 0, 400.0f);
    apply_grain(b, p, 0, 800.0f);
    for (int k : {2, 4}) {
        double ca = autocorr(a, k);
        double cb = autocorr(b, 2 * k);
        ASSERT_MSG(std::fabs(ca - cb) < 0.08,
                   "k=" + std::to_string(k) + " ca=" + std::to_string(ca) +
                   " cb=" + std::to_string(cb));
    }
    // And a bigger size means more correlation at a fixed lag.
    GrainParams q = p;
    q.size = 0.003f;
    MonoImage c = make_flat(400, 400, 0.4f);
    apply_grain(c, q, 0, 400.0f);
    ASSERT(autocorr(a, 2) > autocorr(c, 2) + 0.1);
}

static void test_tonal_bias_moves_grain()
{
    GrainParams p = default_params();
    p.amount = 0.5f;
    auto display_var = [&](float v, float bias) {
        GrainParams q = p;
        q.tonal_bias = bias;
        MonoImage img = make_flat(256, 256, v);
        apply_grain(img, q, 0, 256.0f);
        std::vector<double> x(img.data.begin(), img.data.end());
        return stats_of(x).var;
    };
    ASSERT(display_var(0.9f, 1.0f) > 1.5 * display_var(0.9f, -1.0f));
    ASSERT(display_var(0.15f, -1.0f) > 1.5 * display_var(0.15f, 1.0f));
}

static void test_clumpiness_adds_variation()
{
    GrainParams p = default_params();
    p.amount = 0.3f;
    double v0 = stats_of(density_deviation(0.3f, p)).var;
    p.clumpiness = 1.0f;
    double v1 = stats_of(density_deviation(0.3f, p)).var;
    ASSERT_MSG(v1 > 1.2 * v0, "v0=" + std::to_string(v0) + " v1=" + std::to_string(v1));
}

static void test_model_params()
{
    GrainParams p = default_params();
    p.size = 0.001f;
    GrainModel m = make_grain_model(p, 4000.0f, 0);
    ASSERT(m.active);
    ASSERT(std::fabs(m.cell_px - 4.0f) < 1e-4f);
    ASSERT(std::fabs(m.gamma - 1.0f) < 1e-6f);

    // Cropping to half the width halves the cell size in pixels.
    GrainModel mc = make_grain_model(p, 2000.0f, 0);
    ASSERT(std::fabs(mc.cell_px - 2.0f) < 1e-4f);

    p.enabled = false;
    ASSERT(!make_grain_model(p, 4000.0f, 0).active);
}

int main()
{
    std::printf("Grain tests\n");
    RUN_TEST(test_field_unit_gaussian);
    RUN_TEST(test_field_correlation_follows_spacing);
    RUN_TEST(test_poisson_quantile_mean_and_skew);
    RUN_TEST(test_poisson_quantile_monotone_continuous);
    RUN_TEST(test_disabled_is_identity);
    RUN_TEST(test_deterministic);
    RUN_TEST(test_mean_roughly_preserved);
    RUN_TEST(test_extremes_stay_clean);
    RUN_TEST(test_density_variance_peaks_mid);
    RUN_TEST(test_skewed_in_highlights);
    RUN_TEST(test_amount_scales_variance);
    RUN_TEST(test_size_scales_with_output_width);
    RUN_TEST(test_tonal_bias_moves_grain);
    RUN_TEST(test_clumpiness_adds_variation);
    RUN_TEST(test_model_params);
    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
