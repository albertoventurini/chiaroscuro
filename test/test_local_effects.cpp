// Fine Details and Local Contrast: equal strength at every tone, dark tones that
// stay dark tones (Bug 24), and smooth areas that stay smooth (Bug 25).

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

// How much an effect multiplies a texture of the given wavelength (px) that goes
// `size` zones to each side of a tone.
template <typename Apply>
static float gain_at(float zone, float wavelength, float size, Apply&& apply)
{
    const float f = 6.2831853f / wavelength;
    MonoImage m = from_zones([&](int x, int y) {
        return zone + size * std::sin(f * x) * std::sin(f * y);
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
            const float g = gain_at(zone, wavelength, 0.5f,
                                    [&](MonoImage& m) { apply(m, p, mode); });
            lo = std::min(lo, g);
            hi = std::max(hi, g);
        }
        std::printf("[%s %.2f-%.2f] ", mode_names[mode], lo, hi);
        ASSERT_MSG(lo > 1.1f, std::string(mode_names[mode]) + ": no boost");
        ASSERT_MSG(hi < 1.02f * lo,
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

// A faint texture, such as noise, must not be boosted more than any other small
// detail: at +1 at most doubled, whatever its size (Bug 25).
template <typename Params, typename Apply>
static void check_boost_limit(float wavelength, Apply&& apply)
{
    Params p;
    p.global = 1.0f;
    for (int mode = 0; mode < 3; ++mode)
        for (float size : {0.02f, 0.1f, 0.5f}) {
            // Zones from one of the filter's tones to half way to the next.
            for (float zone : {5.0f * 28.0f / 29.0f, 5.0f}) {
                const float g = gain_at(zone, wavelength, size,
                                        [&](MonoImage& m) { apply(m, p, mode); });
                ASSERT_MSG(g > 1.2f && g < 2.0f,
                           std::string(mode_names[mode]) + ": texture of "
                           + std::to_string(size) + " zones multiplied by "
                           + std::to_string(g));
            }
        }
}

static void test_fine_details_boost_limit()
{
    check_boost_limit<FineDetailsParams>(10.0f, apply_fine_details);
}

static void test_local_contrast_boost_limit()
{
    check_boost_limit<LocalContrastParams>(48.0f, apply_local_contrast);
}

// A smooth gradient has no detail, so it must come out as it was, without steps
// (Bug 25).  Tolerance: a tenth of the smallest visible step, about 0.1 zone.
static void test_gradient_has_no_contours()
{
    FineDetailsParams fine;
    LocalContrastParams contrast;
    fine.global = contrast.global = 1.0f;
    auto ramp = [](int x, int) { return 3.0f + 4.0f * x / (N - 1); };
    for (int mode = 0; mode < 3; ++mode)
        for (int effect = 0; effect < 2; ++effect) {
            MonoImage m = from_zones(ramp);
            if (effect == 0) apply_fine_details(m, fine, mode);
            else             apply_local_contrast(m, contrast, mode);
            // Steps show in the difference between neighbours.  The middle only:
            // at the image border even a gradient is an edge.
            float worst = 0.0f;
            for (int x = 96; x < 160; ++x) {
                const float* row = &m.data[N / 2 * N];
                worst = std::max(worst, std::fabs(
                    zone_from_linear(row[x + 1]) - zone_from_linear(row[x])
                    - 4.0f / (N - 1)));
            }
            std::printf("[%s %.4f] ", mode_names[mode], worst);
            ASSERT_MSG(worst < 0.01f, std::string(mode_names[mode]) + ": contours");
        }
}

// The three variants are ways to compute the same filter.  Without hard edges,
// beside which the fast one is only an approximation, they differ by less than
// half a visible step (about 0.1 zone) on average.
static void test_variants_agree()
{
    FineDetailsParams fine;
    LocalContrastParams contrast;
    fine.global = 0.6f; fine.darks = 0.4f; fine.highlights = -1.0f;
    contrast.global = 0.5f; contrast.shadows = -0.8f;
    MonoImage out[3];
    for (int mode = 0; mode < 3; ++mode) {
        out[mode] = from_zones([](int x, int y) {
            return 10.0f * x / (N - 1) + 0.4f * std::sin(0.6f * x)
                 * std::sin(0.5f * y) + 0.5f * std::sin(0.1f * (x + y));
        });
        apply_fine_details(out[mode], fine, mode);
        apply_local_contrast(out[mode], contrast, mode);
    }
    for (int mode : {0, 2}) {
        double sum = 0.0;
        for (int i = 0; i < N * N; ++i)
            sum += std::fabs(zone_from_linear(out[mode].data[i])
                             - zone_from_linear(out[1].data[i]));
        const double mean = sum / (N * N);
        std::printf("[%s %.4f] ", mode_names[mode], mean);
        ASSERT_MSG(mean < 0.05, std::string(mode_names[mode]) + " differs from naive");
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
    RUN_TEST(test_fine_details_boost_limit);
    RUN_TEST(test_local_contrast_boost_limit);
    RUN_TEST(test_gradient_has_no_contours);
    RUN_TEST(test_variants_agree);
    RUN_TEST(test_fused_uses_lightness);
    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
