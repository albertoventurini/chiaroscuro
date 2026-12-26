// The zone scale, the four tonal groups and their weights.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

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
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

static bool near(float a, float b, float eps) { return std::fabs(a - b) < eps; }

// Published values: 18.42% luminance is L* 50, and sRGB 119 of 255 is the
// middle grey of L* 50 (118.9).
static void test_known_values()
{
    ASSERT(near(linear_from_zone(5.0f), 0.18419f, 1e-4f));
    ASSERT(near(srgb_from_zone(5.0f) * 255.0f, 118.9f, 0.1f));
    ASSERT(near(lstar_from_linear(0.18f), 49.50f, 0.01f));
    ASSERT(near(zone_from_linear(0.0f), 0.0f, 1e-6f));
    ASSERT(near(zone_from_linear(1.0f), 10.0f, 1e-5f));
    ASSERT(near(zone_from_srgb(1.0f), 10.0f, 1e-5f));
}

static void test_conversions_round_trip()
{
    for (int i = 0; i <= 1000; ++i) {
        const float z = i * 0.01f;
        ASSERT(near(zone_from_linear(linear_from_zone(z)), z, 1e-4f));
        ASSERT(near(zone_from_srgb(srgb_from_zone(z)), z, 1e-4f));
        const float v = i * 0.001f;
        ASSERT(near(srgb_from_linear(linear_from_srgb(v)), v, 1e-5f));
    }
}

static void test_conversions_rise_and_clamp()
{
    for (int i = 1; i <= 10000; ++i)
        ASSERT(zone_from_linear(i * 1e-4f) > zone_from_linear((i - 1) * 1e-4f));
    ASSERT(zone_from_linear(-1.0f) == 0.0f);
    ASSERT(zone_from_linear(2.0f) == zone_from_linear(1.0f));
    ASSERT(linear_from_zone(-1.0f) == 0.0f);
    ASSERT(linear_from_zone(11.0f) == linear_from_zone(10.0f));
}

static void test_names_cover_the_scale()
{
    ASSERT(std::string(zone_names[0]) == "0");
    ASSERT(std::string(zone_names[5]) == "V");
    ASSERT(std::string(zone_names[NUM_ZONES - 1]) == "X");
}

// Every zone belongs to the group whose range holds it, and V to neither side.
static void test_ranges_agree_with_weights()
{
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        for (int z = zone_group_ranges[g].first; z <= zone_group_ranges[g].last; ++z) {
            float w[NUM_ZONE_GROUPS];
            zone_group_weights(static_cast<float>(z), w);
            ASSERT(zone_group_at(static_cast<float>(z)) == g);
            ASSERT(w[g] >= 0.75f - 1e-5f);
        }
    float w[NUM_ZONE_GROUPS];
    zone_group_weights(5.0f, w);
    ASSERT(near(w[1], 0.5f, 1e-5f) && near(w[2], 0.5f, 1e-5f));
}

static void test_weights_add_up_to_one()
{
    for (int i = 0; i <= 1000; ++i) {
        float w[NUM_ZONE_GROUPS];
        zone_group_weights(i * 0.01f, w);
        float sum = 0.0f;
        for (float x : w) {
            ASSERT(x >= -1e-6f && x <= 1.0f + 1e-6f);
            sum += x;
        }
        ASSERT(near(sum, 1.0f, 1e-5f));
        ASSERT(near(w[zone_group_at(i * 0.01f)],
                    *std::max_element(w, w + NUM_ZONE_GROUPS), 1e-5f));
    }
}

static void test_weights_reach_black_and_white()
{
    float w[NUM_ZONE_GROUPS];
    zone_group_weights(0.0f, w);
    ASSERT(near(w[0], 1.0f, 1e-6f));
    zone_group_weights(10.0f, w);
    ASSERT(near(w[3], 1.0f, 1e-6f));
}

// The shares agreed for the Zones tool (PLAN.md).
static void test_move_weights_match_agreed_shares()
{
    static const float share[NUM_ZONES][NUM_ZONE_GROUPS] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.6f, 0.0f, 0.0f, 0.0f}, {0.75f, 0.25f, 0.0f, 0.0f},
        {0.25f, 0.75f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.5f, 0.5f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.75f, 0.25f},
        {0.0f, 0.0f, 0.25f, 0.75f}, {0.0f, 0.0f, 0.0f, 0.6f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    for (int z = 0; z < NUM_ZONES; ++z) {
        float w[NUM_ZONE_GROUPS];
        zone_group_move_weights(static_cast<float>(z), w);
        for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
            ASSERT(near(w[g], share[z][g], 1e-5f));
    }
}

// One group moved by a whole zone, either way, keeps every tone in order.
static void test_one_group_never_reverses_tones()
{
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        for (float move : {-1.0f, 1.0f}) {
            float prev = -1.0f;
            for (int i = 0; i <= 1000; ++i) {
                const float z = i * 0.01f;
                float w[NUM_ZONE_GROUPS];
                zone_group_move_weights(z, w);
                const float moved = z + move * w[g];
                ASSERT(moved > prev);
                prev = moved;
            }
        }
}

int main()
{
    std::printf("Zone tests\n");
    RUN_TEST(test_known_values);
    RUN_TEST(test_conversions_round_trip);
    RUN_TEST(test_conversions_rise_and_clamp);
    RUN_TEST(test_names_cover_the_scale);
    RUN_TEST(test_ranges_agree_with_weights);
    RUN_TEST(test_weights_add_up_to_one);
    RUN_TEST(test_weights_reach_black_and_white);
    RUN_TEST(test_move_weights_match_agreed_shares);
    RUN_TEST(test_one_group_never_reverses_tones);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
