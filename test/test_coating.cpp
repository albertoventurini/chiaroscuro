#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "raw_mono/coating.h"
#include "raw_mono/presets.h"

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

// ── Helpers ──────────────────────────────────────────────────────────────

static raw_mono::MonoImage make_flat(int w, int h, float value)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = 1.0f;
    img.data.assign(static_cast<size_t>(w) * h, value);
    return img;
}

// ── Tests ────────────────────────────────────────────────────────────────

void test_is_active()
{
    raw_mono::CoatingParams c;
    ASSERT(!c.is_active());  // disabled by default

    c.enabled = true;
    ASSERT(!c.is_active());  // enabled but amount=0

    c.amount = 0.5f;
    ASSERT(c.is_active());   // enabled and amount>0

    c.enabled = false;
    ASSERT(!c.is_active());  // disabled again
}

void test_zero_amount_is_noop()
{
    auto img = make_flat(64, 64, 0.5f);
    auto original = img.data;

    raw_mono::CoatingParams params;
    params.amount = 0.0f;

    raw_mono::apply_coating(img, params, 42);

    ASSERT(img.data == original);
}

void test_coating_modifies_image()
{
    auto img = make_flat(64, 64, 0.5f);
    auto original = img.data;

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 0.5f;
    params.scale   = 50.0f;

    raw_mono::apply_coating(img, params, 42);

    bool any_diff = false;
    for (size_t i = 0; i < img.data.size(); ++i) {
        if (img.data[i] != original[i]) {
            any_diff = true;
            break;
        }
    }
    ASSERT(any_diff);
}

void test_coating_preserves_mean()
{
    // Multiplicative modulation around 1.0 should roughly preserve mean
    auto img = make_flat(128, 128, 0.5f);

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 0.5f;
    params.scale   = 100.0f;

    raw_mono::apply_coating(img, params, 42);

    double sum = 0;
    for (float v : img.data) sum += v;
    double mean = sum / img.data.size();

    // Mean should be close to 0.5 (within 5%)
    ASSERT(std::fabs(mean - 0.5) < 0.025);
}

void test_coating_deterministic()
{
    auto img1 = make_flat(64, 64, 0.5f);
    auto img2 = img1;

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 0.5f;
    params.scale   = 100.0f;

    raw_mono::apply_coating(img1, params, 42);
    raw_mono::apply_coating(img2, params, 42);

    ASSERT(img1.data == img2.data);
}

void test_coating_different_seed()
{
    auto img1 = make_flat(64, 64, 0.5f);
    auto img2 = img1;

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 0.5f;
    params.scale   = 100.0f;

    raw_mono::apply_coating(img1, params, 100);
    raw_mono::apply_coating(img2, params, 200);

    ASSERT(img1.data != img2.data);
}

void test_coating_clamped_to_unit()
{
    // Values near 0 and 1 should not overflow
    auto img = make_flat(64, 64, 0.98f);

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 1.0f;
    params.scale   = 50.0f;

    raw_mono::apply_coating(img, params, 42);

    for (float v : img.data) {
        ASSERT(v >= 0.0f);
        ASSERT(v <= 1.0f);
    }
}

void test_coating_low_frequency()
{
    // Coating should be smooth: adjacent pixels should be very similar.
    // Measure horizontal difference energy — should be much lower than
    // if the noise were applied without blur.
    auto img = make_flat(128, 128, 0.5f);

    raw_mono::CoatingParams params;
    params.enabled = true;
    params.amount  = 1.0f;   // max amount for clear measurement
    params.scale   = 200.0f; // large blur sigma

    raw_mono::apply_coating(img, params, 42);

    double h_energy = 0;
    for (int y = 0; y < img.height; ++y)
        for (int x = 1; x < img.width; ++x) {
            float d = img.data[y * img.width + x] -
                      img.data[y * img.width + x - 1];
            h_energy += d * d;
        }

    // Very low-frequency variation: average squared difference between
    // adjacent pixels should be tiny (much less than signal variance)
    double avg_sq_diff = h_energy / (128.0 * 127.0);
    ASSERT(avg_sq_diff < 1e-6);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_coating\n");

    RUN_TEST(test_is_active);
    RUN_TEST(test_zero_amount_is_noop);
    RUN_TEST(test_coating_modifies_image);
    RUN_TEST(test_coating_preserves_mean);
    RUN_TEST(test_coating_deterministic);
    RUN_TEST(test_coating_different_seed);
    RUN_TEST(test_coating_clamped_to_unit);
    RUN_TEST(test_coating_low_frequency);

    std::printf("\n%d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
