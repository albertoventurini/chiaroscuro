#include "raw_mono/pixel_sharpen.h"

#include <cmath>
#include <cstdio>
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

// Horizontal stripes (Nyquist vertically): of the 8 neighbours, 6 are in
// the opposite phase and 2 in the same, so mean8 deviates by -d/2 and the
// output deviation is d * (1 + k/2) / (1 - k).
static void test_stripe_gain()
{
    const float k = 0.2f;
    MonoImage m = make(16, 16, 0.0f);
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            m.data[r * 16 + c] = (r & 1) ? 0.6f : 0.4f;
    raw_mono::pixel_sharpen(m, k);
    const float gain = (1.0f + k / 2.0f) / (1.0f - k);
    for (int r = 1; r < 15; ++r) {   // interior rows (mirror is exact anyway)
        float expect = 0.5f + ((r & 1) ? 0.1f : -0.1f) * gain;
        for (int c = 0; c < 16; ++c)
            ASSERT_NEAR(m.data[r * 16 + c], expect, 1e-5f);
    }
}

static void test_clamped_at_zero()
{
    MonoImage m = make(5, 5, 1.0f);
    m.data[12] = 0.0f;   // dark pixel surrounded by bright ones
    raw_mono::pixel_sharpen(m, 0.3f);
    ASSERT(m.data[12] == 0.0f);
}

static void test_amount_capped()
{
    MonoImage a = make(9, 9, 0.5f), b = make(9, 9, 0.5f);
    a.data[40] = b.data[40] = 0.8f;
    raw_mono::pixel_sharpen(a, raw_mono::PIXEL_SHARPEN_MAX);
    raw_mono::pixel_sharpen(b, 5.0f);
    ASSERT(a.data == b.data);
}

int main()
{
    std::printf("test_pixel_sharpen\n");
    RUN_TEST(test_flat_unchanged);
    RUN_TEST(test_zero_amount_noop);
    RUN_TEST(test_stripe_gain);
    RUN_TEST(test_clamped_at_zero);
    RUN_TEST(test_amount_capped);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
