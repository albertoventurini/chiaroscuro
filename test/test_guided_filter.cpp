#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "raw_mono/guided_filter.h"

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
        if (std::abs(_a - _b) > _t)                                           \
            throw std::runtime_error(                                         \
                "assertion failed: |" #a " - " #b "| = "                      \
                + std::to_string(std::abs(_a - _b))                           \
                + " > " + std::to_string(_t));                                \
    } while (0)

// ── Tests ────────────────────────────────────────────────────────────────

// Constant input: output should equal input regardless of guide
static void test_constant_input_passthrough()
{
    const int w = 32, h = 32;
    std::vector<float> guide(w * h);
    std::vector<float> input(w * h, 1.0f);
    std::vector<float> output(w * h, 0.0f);

    // Varying guide
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            guide[y * w + x] = static_cast<float>(x + y) / (w + h);

    raw_mono::guided_filter(guide.data(), input.data(), output.data(),
                            w, h, 4, 0.01f);

    for (int i = 0; i < w * h; ++i)
        ASSERT_NEAR(output[i], 1.0f, 1e-5f);
}

// Guide equals input: output should approximate input
static void test_guide_equals_input()
{
    const int w = 32, h = 32;
    std::vector<float> data(w * h);
    std::vector<float> output(w * h, 0.0f);

    // Linear gradient
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            data[y * w + x] = static_cast<float>(x) / w;

    raw_mono::guided_filter(data.data(), data.data(), output.data(),
                            w, h, 4, 0.001f);

    // Interior pixels (away from border) should match closely
    float max_diff = 0.0f;
    for (int y = 6; y < h - 6; ++y)
        for (int x = 6; x < w - 6; ++x)
            max_diff = std::max(max_diff,
                                std::abs(output[y * w + x] - data[y * w + x]));

    ASSERT(max_diff < 0.02f);
}

// Noise removal in flat region: uniform guide, noisy input → variance reduced
static void test_noise_removal_flat()
{
    const int w = 64, h = 64;
    std::vector<float> guide(w * h, 0.5f);  // flat guide
    std::vector<float> input(w * h);
    std::vector<float> output(w * h);

    // Noisy input around 1.0
    std::srand(42);
    float input_var = 0.0f;
    for (int i = 0; i < w * h; ++i) {
        float noise = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 0.1f;
        input[i] = 1.0f + noise;
        input_var += noise * noise;
    }
    input_var /= (w * h);

    raw_mono::guided_filter(guide.data(), input.data(), output.data(),
                            w, h, 8, 0.01f);

    // Output variance should be much less than input variance
    float mean = 0.0f;
    for (int i = 0; i < w * h; ++i)
        mean += output[i];
    mean /= (w * h);

    float output_var = 0.0f;
    for (int i = 0; i < w * h; ++i) {
        float d = output[i] - mean;
        output_var += d * d;
    }
    output_var /= (w * h);

    // Variance should be reduced by at least 10x
    ASSERT(output_var < input_var * 0.1f);
}

// Edge preservation: step edge in both guide and input → step preserved
static void test_edge_preservation()
{
    const int w = 64, h = 64;
    std::vector<float> guide(w * h);
    std::vector<float> input(w * h);
    std::vector<float> output(w * h);

    // Step edge at x = w/2 in both guide and input
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float val = (x < w / 2) ? 0.2f : 0.8f;
            guide[y * w + x] = val;
            input[y * w + x] = val;
        }
    }

    raw_mono::guided_filter(guide.data(), input.data(), output.data(),
                            w, h, 4, 0.001f);

    // Interior left side should be close to 0.2
    for (int y = 8; y < h - 8; ++y)
        for (int x = 0; x < w / 2 - 8; ++x)
            ASSERT_NEAR(output[y * w + x], 0.2f, 0.02f);

    // Interior right side should be close to 0.8
    for (int y = 8; y < h - 8; ++y)
        for (int x = w / 2 + 8; x < w - 8; ++x)
            ASSERT_NEAR(output[y * w + x], 0.8f, 0.02f);
}

// No halos: step edge in guide, flat+noisy input → no step in output
static void test_no_halos()
{
    const int w = 64, h = 64;
    std::vector<float> guide(w * h);
    std::vector<float> input(w * h);
    std::vector<float> output(w * h);

    // Guide has step edge
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            guide[y * w + x] = (x < w / 2) ? 0.2f : 0.8f;

    // Input is flat with slight noise — no edge
    std::srand(123);
    for (int i = 0; i < w * h; ++i)
        input[i] = 1.0f + (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 0.02f;

    raw_mono::guided_filter(guide.data(), input.data(), output.data(),
                            w, h, 4, 0.01f);

    // Output should be nearly constant — no step from guide should leak in
    float min_val = output[0], max_val = output[0];
    for (int y = 8; y < h - 8; ++y) {
        for (int x = 4; x < w - 4; ++x) {
            float v = output[y * w + x];
            min_val = std::min(min_val, v);
            max_val = std::max(max_val, v);
        }
    }
    // Range should be small (no halo/step)
    ASSERT(max_val - min_val < 0.05f);
}

// Small images: 1x1, 2x2, 3x3 → no crash
static void test_small_images()
{
    // 1x1
    {
        float g = 0.5f, inp = 1.0f, out = 0.0f;
        raw_mono::guided_filter(&g, &inp, &out, 1, 1, 2, 0.01f);
        ASSERT_NEAR(out, 1.0f, 1e-5f);
    }

    // 2x2
    {
        float g[4] = {0.1f, 0.9f, 0.1f, 0.9f};
        float inp[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[4] = {};
        raw_mono::guided_filter(g, inp, out, 2, 2, 3, 0.01f);
        for (int i = 0; i < 4; ++i)
            ASSERT_NEAR(out[i], 1.0f, 1e-4f);
    }

    // 3x3
    {
        float g[9] = {0.0f, 0.5f, 1.0f, 0.0f, 0.5f, 1.0f, 0.0f, 0.5f, 1.0f};
        float inp[9] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
        float out[9] = {};
        raw_mono::guided_filter(g, inp, out, 3, 3, 1, 0.01f);
        for (int i = 0; i < 9; ++i)
            ASSERT_NEAR(out[i], 2.0f, 1e-4f);
    }
}

// ── Main ─────────────────────────────────────────────────────────────────

int main()
{
    std::printf("test_guided_filter:\n");

    RUN_TEST(test_constant_input_passthrough);
    RUN_TEST(test_guide_equals_input);
    RUN_TEST(test_noise_removal_flat);
    RUN_TEST(test_edge_preservation);
    RUN_TEST(test_no_halos);
    RUN_TEST(test_small_images);

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
