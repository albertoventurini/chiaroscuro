// Fine Details and Local Contrast: equal strength at every tone, and dark tones
// that stay dark tones (Bug 24).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "raw_mono/display_effects.h"
#include "raw_mono/zones.h"

using namespace raw_mono;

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

#define ASSERT_MSG(cond, msg)                                                 \
    do {                                                                      \
        if (!(cond)) throw std::runtime_error(msg);                           \
    } while (0)

static const char* const mode_names[] = {"fast", "naive", "fourier"};
static constexpr int N = 256;

// Linear image from a function that gives the zone at (x, y).
template <typename F>
static MonoImage from_zones(F&& zone)
{
    MonoImage m;
    m.width = m.height = N;
    m.white_level = 1.0f;
    m.data.resize(N * N);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            m.data[y * N + x] = linear_from_zone(zone(x, y));
    return m;
}

// Standard deviation of the zones in the middle of the image.
static float contrast(const MonoImage& m)
{
    double sum = 0.0, sum2 = 0.0;
    int n = 0;
    for (int y = 64; y < 192; ++y)
        for (int x = 64; x < 192; ++x, ++n) {
            const double z = zone_from_linear(m.data[y * N + x]);
            sum += z;
            sum2 += z * z;
        }
    return static_cast<float>(std::sqrt(sum2 / n - (sum / n) * (sum / n)));
}

// How much an effect at +1 multiplies a texture of the given wavelength (px),
// half a zone to each side of a tone.
template <typename Apply>
static float gain_at(float zone, float wavelength, Apply&& apply)
{
    const float f = 6.2831853f / wavelength;
    MonoImage m = from_zones([&](int x, int y) {
        return zone + 0.5f * std::sin(f * x) * std::sin(f * y);
    });
    const float before = contrast(m);
    apply(m);
    return contrast(m) / before;
}

// The same visible texture must get the same boost in darks, mids and lights.
template <typename Params, typename Apply>
static void check_even_strength(float wavelength, Apply&& apply)
{
    Params p;
    p.global = 1.0f;
    for (int mode = 0; mode < 3; ++mode) {
        float lo = 1e9f, hi = 0.0f;
        for (float zone : {2.0f, 3.5f, 5.0f, 6.5f, 8.0f}) {
            // The fast and naive filters sample 30 tones, and the boost varies
            // with where a tone falls between two samples.  The mean over one
            // step leaves only how it depends on the tone.
            const int phases = mode == 0 ? 4 : mode == 1 ? 2 : 1;
            float g = 0.0f;
            for (int i = 0; i < phases; ++i)
                g += gain_at(zone + i * 10.0f / 29.0f / phases, wavelength,
                             [&](MonoImage& m) { apply(m, p, mode); }) / phases;
            lo = std::min(lo, g);
            hi = std::max(hi, g);
        }
        std::printf("[%s %.2f-%.2f] ", mode_names[mode], lo, hi);
        ASSERT_MSG(lo > 1.1f, std::string(mode_names[mode]) + ": no boost");
        ASSERT_MSG(hi < 1.15f * lo,
                   std::string(mode_names[mode]) + ": uneven strength");
    }
}

static void test_fine_details_even_strength()
{
    check_even_strength<FineDetailsParams>(10.0f, apply_fine_details);
}

static void test_local_contrast_even_strength()
{
    check_even_strength<LocalContrastParams>(48.0f, apply_local_contrast);
}

// Zone III beside zone VI, with Darks at full: no black outline.  An edge that
// large is above the detail threshold, so the dark side may get darker by part
// of the threshold (two zones), but must stay well clear of black.
static void test_fine_details_no_black_outline()
{
    FineDetailsParams p;
    p.darks = 1.0f;
    for (int mode = 0; mode < 3; ++mode) {
        MonoImage m = from_zones([](int x, int) { return x < N / 2 ? 3.0f : 6.0f; });
        apply_fine_details(m, p, mode);
        const float darkest =
            zone_from_linear(*std::min_element(m.data.begin(), m.data.end()));
        std::printf("[%s %.2f] ", mode_names[mode], darkest);
        ASSERT_MSG(darkest > 1.0f, std::string(mode_names[mode]) + ": black outline");
    }
}

// The fused Fourier filter equals the two effects' own settings in one pass.
static void test_fused_uses_lightness()
{
    FineDetailsParams fine;
    fine.darks = 0.7f;
    LocalContrastParams none;
    MonoImage a = from_zones([](int x, int y) {
        return 3.0f + 0.5f * std::sin(0.6f * x) * std::sin(0.6f * y);
    });
    MonoImage b = a;
    apply_fine_details(a, fine, 2);
    apply_fine_details_and_local_contrast(b, fine, none, 2);
    for (size_t i = 0; i < a.data.size(); ++i)
        ASSERT_MSG(std::fabs(a.data[i] - b.data[i]) < 1e-5f, "fused differs");
}

int main()
{
    std::printf("test_local_effects:\n");
    RUN_TEST(test_fine_details_even_strength);
    RUN_TEST(test_local_contrast_even_strength);
    RUN_TEST(test_fine_details_no_black_outline);
    RUN_TEST(test_fused_uses_lightness);
    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
