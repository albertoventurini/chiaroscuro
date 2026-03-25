#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "raw_mono/grain.h"
#include "raw_mono/presets.h"
#include "xoshiro256.h"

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

static raw_mono::MonoImage make_ramp(int w, int h)
{
    raw_mono::MonoImage img;
    img.width  = w;
    img.height = h;
    img.white_level = 1.0f;
    size_t n = static_cast<size_t>(w) * h;
    img.data.resize(n);
    for (size_t i = 0; i < n; ++i)
        img.data[i] = static_cast<float>(i) / static_cast<float>(n - 1);
    return img;
}

static float compute_variance(const std::vector<float>& a,
                               const std::vector<float>& b)
{
    // Compute variance of (a - b)
    double sum = 0, sum_sq = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        sum += d;
        sum_sq += d * d;
    }
    double n = static_cast<double>(a.size());
    double mean = sum / n;
    return static_cast<float>(sum_sq / n - mean * mean);
}

// ── Tests ────────────────────────────────────────────────────────────────

void test_xoshiro_basic()
{
    // Verify PRNG produces distinct non-zero values
    raw_mono::Xoshiro256 rng(12345);
    uint64_t v0 = rng.next();
    uint64_t v1 = rng.next();
    ASSERT(v0 != 0);
    ASSERT(v1 != 0);
    ASSERT(v0 != v1);

    // Floats in [0, 1)
    for (int i = 0; i < 1000; ++i) {
        float f = rng.next_float();
        ASSERT(f >= 0.0f && f < 1.0f);
    }
}

void test_xoshiro_gaussian_distribution()
{
    // Verify Gaussian output has roughly mean=0, stddev=1
    raw_mono::Xoshiro256 rng(42);
    const int N = 100000;
    double sum = 0, sum_sq = 0;
    for (int i = 0; i < N; ++i) {
        double g = rng.next_gaussian();
        sum += g;
        sum_sq += g * g;
    }
    double mean = sum / N;
    double var  = sum_sq / N - mean * mean;
    ASSERT(std::fabs(mean) < 0.02);
    ASSERT(std::fabs(var - 1.0) < 0.05);
}

void test_grain_zero_amount_is_noop()
{
    auto img = make_ramp(100, 100);
    auto original = img.data;

    raw_mono::GrainParams params;
    params.amount = 0.0f;

    raw_mono::apply_grain(img, params, 42);

    ASSERT(img.data == original);
}

void test_grain_modifies_image()
{
    auto img = make_flat(100, 100, 0.5f);
    auto original = img.data;

    raw_mono::GrainParams params;
    params.amount = 0.5f;
    params.size   = 1.0f;

    raw_mono::apply_grain(img, params, 42);

    // At least some pixels should differ
    bool any_diff = false;
    for (size_t i = 0; i < img.data.size(); ++i) {
        if (img.data[i] != original[i]) {
            any_diff = true;
            break;
        }
    }
    ASSERT(any_diff);
}

void test_grain_deterministic()
{
    auto img1 = make_ramp(200, 200);
    auto img2 = img1;

    raw_mono::GrainParams params;
    params.amount = 0.5f;
    params.size   = 1.5f;

    raw_mono::apply_grain(img1, params, 42);
    raw_mono::apply_grain(img2, params, 42);

    ASSERT(img1.data == img2.data);
}

void test_grain_different_seed_different_output()
{
    auto img1 = make_flat(100, 100, 0.5f);
    auto img2 = img1;

    raw_mono::GrainParams params;
    params.amount = 0.5f;

    raw_mono::apply_grain(img1, params, 100);
    raw_mono::apply_grain(img2, params, 200);

    ASSERT(img1.data != img2.data);
}

void test_grain_clamped_to_unit()
{
    // Image with values near 0 and 1 — grain should not push outside [0, 1]
    auto img = make_ramp(200, 200);

    raw_mono::GrainParams params;
    params.amount = 1.0f;  // maximum grain

    raw_mono::apply_grain(img, params, 42);

    for (size_t i = 0; i < img.data.size(); ++i) {
        ASSERT(img.data[i] >= 0.0f);
        ASSERT(img.data[i] <= 1.0f);
    }
}

void test_grain_response_peaks_at_center()
{
    // Grain at response_center should have more variance than far from center
    const float center = 0.4f;

    // Image at center
    auto img_center = make_flat(200, 200, center);
    auto orig_center = img_center.data;

    // Image far from center (near white)
    auto img_edge = make_flat(200, 200, 0.95f);
    auto orig_edge = img_edge.data;

    raw_mono::GrainParams params;
    params.amount = 0.5f;
    params.response_center = center;
    params.response_width  = 0.20f;  // narrow for clear difference

    raw_mono::apply_grain(img_center, params, 42);
    raw_mono::apply_grain(img_edge, params, 42);

    float var_center = compute_variance(img_center.data, orig_center);
    float var_edge   = compute_variance(img_edge.data, orig_edge);

    // Variance at center should be significantly greater
    ASSERT(var_center > var_edge * 2.0f);
}

void test_grain_roughness_affects_correlation()
{
    // Low roughness → more blur → more spatial correlation → less high-freq energy
    // High roughness → less blur → less correlation → more high-freq energy
    // Measure by computing sum of absolute pixel-to-pixel differences

    auto img_smooth = make_flat(200, 200, 0.5f);
    auto img_rough  = make_flat(200, 200, 0.5f);

    raw_mono::GrainParams params;
    params.amount = 0.5f;
    params.size   = 2.0f;
    params.seed   = 42;

    params.roughness = 0.0f;
    raw_mono::apply_grain(img_smooth, params, 42);

    params.roughness = 1.0f;
    raw_mono::apply_grain(img_rough, params, 42);

    // Compute horizontal difference energy
    auto h_energy = [](const raw_mono::MonoImage& img) {
        double sum = 0;
        for (int y = 0; y < img.height; ++y)
            for (int x = 1; x < img.width; ++x) {
                float d = img.data[y * img.width + x] -
                          img.data[y * img.width + x - 1];
                sum += d * d;
            }
        return sum;
    };

    double energy_smooth = h_energy(img_smooth);
    double energy_rough  = h_energy(img_rough);

    // Rough grain should have more high-frequency energy
    ASSERT(energy_rough > energy_smooth * 1.5);
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_grain\n");

    RUN_TEST(test_xoshiro_basic);
    RUN_TEST(test_xoshiro_gaussian_distribution);
    RUN_TEST(test_grain_zero_amount_is_noop);
    RUN_TEST(test_grain_modifies_image);
    RUN_TEST(test_grain_deterministic);
    RUN_TEST(test_grain_different_seed_different_output);
    RUN_TEST(test_grain_clamped_to_unit);
    RUN_TEST(test_grain_response_peaks_at_center);
    RUN_TEST(test_grain_roughness_affects_correlation);

    std::printf("\n%d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
