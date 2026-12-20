#include "raw_mono/pixel_sharpen.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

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
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

#define ASSERT_NEAR(a, b, tol) ASSERT(std::fabs((a) - (b)) <= (tol))

using raw_mono::MonoImage;

static MonoImage make(int w, int h, float v)
{
    MonoImage m;
    m.width = w;
    m.height = h;
    m.white_level = 1.0f;
    m.data.assign(static_cast<size_t>(w) * h, v);
    return m;
}

static void test_flat_unchanged()
{
    MonoImage m = make(17, 9, 0.3f);
    raw_mono::pixel_sharpen(m, 0.14f);
    for (float v : m.data) ASSERT_NEAR(v, 0.3f, 1e-6f);
}

static void test_zero_amount_noop()
{
    MonoImage m = make(8, 8, 0.0f);
    for (size_t i = 0; i < m.data.size(); ++i) m.data[i] = 0.01f * i;
    std::vector<float> before = m.data;
    raw_mono::pixel_sharpen(m, 0.0f);
    ASSERT(m.data == before);
}

// Gain on low-contrast horizontal stripes (Nyquist vertically).  Of the 8
// neighbours, 6 are in the opposite phase and 2 in the same, so mean8
// deviates by -d/2 and the unlimited output deviation is d * (1 + k/2)/(1 - k).
// The image is too small for a noise estimate, so the whole frame is
// sharpened; peaks land past the 3x3 extremes and are softly limited to
// at most 25% beyond them.
static float soft_limit_hi(float v, float hi)
{
    const float L = std::log1p(0.25f);
    return hi * std::exp(L * std::tanh(std::log(v / hi) / L));
}
static float soft_limit_lo(float v, float lo)
{
    const float L = std::log1p(0.25f);
    return lo * std::exp(-L * std::tanh(std::log(lo / v) / L));
}

static void test_stripe_gain()
{
    const float k = 0.2f;
    MonoImage m = make(16, 16, 0.0f);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            m.data[r * 16 + c] = (r & 1) ? 0.55f : 0.45f;
    std::vector<float> mask;
    raw_mono::pixel_sharpen(m, k, &mask);
    ASSERT(mask.size() == m.data.size());
    for (float v : mask) ASSERT(v == 1.0f);
    const float gain = (1.0f + k / 2.0f) / (1.0f - k);
    for (int r = 0; r < 16; ++r) {
        const bool bright = r & 1;
        const float raw = 0.5f + (bright ? 0.05f : -0.05f) * gain;
        const float expect = bright ? soft_limit_hi(raw, 0.55f) : soft_limit_lo(raw, 0.45f);
        for (int c = 0; c < 16; ++c)
            ASSERT_NEAR(m.data[r * 16 + c], expect, 1e-5f);
        // the boost survives the limit
        ASSERT(std::fabs(m.data[r * 16] - 0.5f) > 0.05f * 1.25f);
    }
}

// A dark pixel surrounded by bright ones would go far below zero; the
// limit keeps it within a factor 1.25 of its own (the 3x3 minimum) value.
static void test_dark_detail_not_crushed()
{
    MonoImage m = make(5, 5, 1.0f);
    m.data[12] = 0.02f;
    raw_mono::pixel_sharpen(m, raw_mono::PIXEL_SHARPEN_MAX);
    ASSERT(m.data[12] < 0.02f);
    ASSERT(m.data[12] >= 0.02f / 1.25f - 1e-6f);
}

static void test_never_negative()
{
    MonoImage m = make(5, 5, 1.0f);
    m.data[12] = 0.0f;
    raw_mono::pixel_sharpen(m, 0.3f);
    ASSERT(m.data[12] == 0.0f);
    for (float v : m.data) ASSERT(v >= 0.0f);
}

static void test_amount_capped()
{
    MonoImage a = make(9, 9, 0.5f), b = make(9, 9, 0.5f);
    a.data[40] = b.data[40] = 0.8f;
    raw_mono::pixel_sharpen(a, raw_mono::PIXEL_SHARPEN_MAX);
    raw_mono::pixel_sharpen(b, 5.0f);
    ASSERT(a.data == b.data);
}

// Noise-adaptive: left half is pure noise, right half the same noise plus
// a fine texture well above it.  The noise must come through almost
// untouched while the texture is boosted.
static void test_noise_left_alone()
{
    const int W = 512, H = 256;
    MonoImage m = make(W, H, 0.0f);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.01f);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) {
            float v = 0.4f + nd(rng);
            if (c >= W / 2) v += ((r + c) & 1) ? 0.05f : -0.05f;
            m.data[static_cast<size_t>(r) * W + c] = v;
        }
    const MonoImage before = m;
    std::vector<float> mask;
    raw_mono::pixel_sharpen(m, 0.3f, &mask);
    ASSERT(mask.size() == m.data.size());

    // Mean |change| relative to the mean |high-pass| of the input, by half.
    auto ratio = [&](int c0, int c1, double& mask_mean) {
        double dsum = 0.0, hsum = 0.0, msum = 0.0; size_t cnt = 0;
        for (int r = 8; r < H - 8; ++r)
            for (int c = c0 + 8; c < c1 - 8; ++c) {
                size_t i = static_cast<size_t>(r) * W + c;
                float s8 = 0.0f;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        if (dy || dx) s8 += before.data[i + dy * W + dx];
                hsum += std::fabs(before.data[i] - s8 / 8.0f);
                dsum += std::fabs(m.data[i] - before.data[i]);
                msum += mask[i]; ++cnt;
            }
        mask_mean = msum / cnt;
        return dsum / hsum;
    };
    double m_noise, m_tex;
    const double r_noise = ratio(0, W / 2, m_noise);
    const double r_tex = ratio(W / 2, W, m_tex);
    std::printf("[noise mask %.3f change %.3f | texture mask %.3f change %.3f] ",
                m_noise, r_noise, m_tex, r_tex);
    ASSERT(m_noise < 0.1);
    ASSERT(m_tex > 0.95);
    ASSERT(r_noise < 0.05);
    ASSERT(r_tex > 0.3);
}

int main()
{
    std::printf("test_pixel_sharpen\n");
    RUN_TEST(test_flat_unchanged);
    RUN_TEST(test_zero_amount_noop);
    RUN_TEST(test_stripe_gain);
    RUN_TEST(test_dark_detail_not_crushed);
    RUN_TEST(test_never_negative);
    RUN_TEST(test_amount_capped);
    RUN_TEST(test_noise_left_alone);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
