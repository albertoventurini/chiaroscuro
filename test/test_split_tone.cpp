// Color Tint: how the zone tints combine along the tone scale.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "raw_mono/display_effects.h"
#include "raw_mono/presets.h"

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
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

struct RGB { float c[3]; };

static RGB tint(float v, const SplitToneParams& st)
{
    RGB o;
    apply_split_tone_rgb(v, st, o.c[0], o.c[1], o.c[2]);
    return o;
}

static bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

static void test_no_tint_is_neutral()
{
    SplitToneParams st;
    for (int i = 0; i <= 100; ++i) {
        RGB o = tint(i / 100.0f, st);
        for (float c : o.c) ASSERT(near(c, i / 100.0f));
    }
}

// Opposite hues in neighbouring zones used to flip from one to the other
// within a few tone levels.  The crossfades alone move a channel by less than
// 10 times the change in tone (v * pi/2 / distance between centres, plus 1).
static void test_opposite_hues_have_no_jump()
{
    constexpr int N = 4096;
    for (int hue = 0; hue < 360; hue += 10) {
        for (int off = 170; off <= 190; off += 2) {
            float a = static_cast<float>(hue);
            float b = static_cast<float>((hue + off) % 360);
            SplitToneParams st = { {}, {a, 1.0f}, {b, 1.0f}, {a, 1.0f}, {b, 1.0f} };
            RGB prev = tint(0.0f, st);
            for (int i = 1; i <= N; ++i) {
                RGB cur = tint(static_cast<float>(i) / N, st);
                for (int k = 0; k < 3; ++k)
                    ASSERT(std::fabs(cur.c[k] - prev.c[k]) < 10.0f / N);
                prev = cur;
            }
        }
    }
}

// The same tint in all four zones is the same as that tint in Global.
static void test_equal_zones_match_global()
{
    SplitToneZone z = { 35.0f, 0.5f };
    SplitToneParams zones = { {}, z, z, z, z };
    SplitToneParams global = { z, {}, {}, {}, {} };
    for (int i = 0; i <= 1000; ++i) {
        RGB a = tint(i / 1000.0f, zones), b = tint(i / 1000.0f, global);
        for (int k = 0; k < 3; ++k) ASSERT(near(a.c[k], b.c[k]));
    }
}

static void test_each_zone_acts_alone_at_its_centre()
{
    for (int z = 1; z <= 4; ++z) {
        SplitToneParams st;
        st.zone(z) = { 0.0f, 0.5f };  // red: halves green and blue
        for (int c = 1; c <= 4; ++c) {
            float v = srgb_from_zone(zone_group_centres[c - 1]);
            RGB o = tint(v, st);
            float other = c == z ? v * 0.5f : v;
            ASSERT(near(o.c[0], v) && near(o.c[1], other) && near(o.c[2], other));
        }
    }
    SplitToneParams st;
    st.highlights = { 0.0f, 0.5f };
    ASSERT(near(tint(1.0f, st).c[1], 0.5f));  // holds up to white
}

static void test_global_plus_zones_stays_in_range()
{
    SplitToneParams st = { {60.0f, 1.0f}, {350.0f, 1.0f}, {200.0f, 1.0f},
                           {100.0f, 1.0f}, {240.0f, 1.0f} };
    for (int i = 0; i <= 1000; ++i) {
        float v = i / 1000.0f;
        for (float c : tint(v, st).c) ASSERT(c >= -1e-6f && c <= v + 1e-6f);
    }
}

int main()
{
    std::printf("Split tone tests\n");
    RUN_TEST(test_no_tint_is_neutral);
    RUN_TEST(test_opposite_hues_have_no_jump);
    RUN_TEST(test_equal_zones_match_global);
    RUN_TEST(test_each_zone_acts_alone_at_its_centre);
    RUN_TEST(test_global_plus_zones_stays_in_range);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
