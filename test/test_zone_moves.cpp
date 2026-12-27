// The Zones tool: shares of the groups, order of the tones, fine-tuning, and
// what it does to a tone LUT.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "raw_mono/tone_curve.h"
#include "raw_mono/zone_moves.h"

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

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

static bool near(float a, float b, float eps) { return std::fabs(a - b) < eps; }

static ZoneParams random_params(std::mt19937& rng, float limit)
{
    std::uniform_real_distribution<float> d(-limit, limit);
    ZoneParams p;
    for (float& v : p.groups) v = d(rng);
    for (float& v : p.fine) v = d(rng);
    return p;
}

static std::vector<float> preset_lut(const FilmPreset& preset, int n)
{
    std::vector<float> lut(n);
    build_tone_lut(lut.data(), n, preset.curve, preset.black_point, preset.white_point);
    return lut;
}

// The shares agreed with the user (PLAN.md).
static void test_group_shares()
{
    const float expected[NUM_ZONE_GROUPS][NUM_ZONES] = {
        {0, .6f, .75f, .25f, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, .25f, .75f, 1, .5f, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, .5f, 1, .75f, .25f, 0, 0},
        {0, 0, 0, 0, 0, 0, 0, .25f, .75f, .6f, 0},
    };
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g) {
        ZoneParams p;
        p.groups[g] = 1.0f;
        for (int n = 0; n < NUM_ZONES; ++n)
            ASSERT(near(zone_group_share(p, n), expected[g][n], 1e-5f));
    }
}

static void test_neutral_is_bit_identical()
{
    std::vector<float> lut = preset_lut(preset_standard, 65536);
    const std::vector<float> before = lut;
    apply_zone_moves_to_lut(lut.data(), 65536, zone_moves(ZoneParams{}));
    ASSERT(lut == before);
}

// Moves that leave room are met exactly, at the zones themselves.
static void test_zones_reach_their_target()
{
    ZoneParams p;
    p.groups[0] = -0.2f;
    p.groups[2] = 0.4f;
    p.fine[7] = -0.5f;
    const ZoneMoves m = zone_moves(p);
    const ZoneMap map(m);
    for (int n = 0; n < NUM_ZONES; ++n) {
        ASSERT(near(map.at_zone(n), n + m[n], 1e-5f));
        ASSERT(near(map(static_cast<float>(n)), n + m[n], 1e-5f));
    }
}

// Whatever is asked, tones stay on the scale, in order, and at least a tenth
// of their distance apart, at the zones and everywhere between them.
static void test_order_for_random_settings()
{
    std::mt19937 rng(1);
    for (int trial = 0; trial < 3000; ++trial) {
        // Beyond the sliders' range too: a hand-written sidecar can ask for it.
        const ZoneMoves photo = zone_moves(random_params(rng, trial % 3 ? 1.0f : 5.0f));
        const ZoneMoves both = zone_moves(random_params(rng, 1.0f), photo);
        for (const ZoneMoves& m : {photo, both}) {
            const ZoneMap map(m);
            float prev = map(0.0f);
            ASSERT(prev >= 0.0f);
            for (int i = 1; i <= 1000; ++i) {
                const float v = map(i * 0.01f);
                ASSERT(v - prev >= 0.01f * MIN_TONE_SPACING - 5e-6f);
                prev = v;
            }
            ASSERT(prev <= 10.0f + 1e-5f);
        }
    }
}

static void test_lut_order_for_random_settings()
{
    std::mt19937 rng(2);
    for (int trial = 0; trial < 60; ++trial) {
        std::vector<float> lut = preset_lut(all_presets[trial % num_presets], 65536);
        const std::vector<float> before = lut;
        apply_zone_moves_to_lut(lut.data(), 65536, zone_moves(random_params(rng, 1.0f)));
        for (int i = 1; i < 65536; ++i) {
            ASSERT(lut[i] >= lut[i - 1]);
            ASSERT(lut[i] >= 0.0f && lut[i] <= 1.0f);
        }
        // Tones that differ do not merge.
        for (int i = 256; i < 65536; i += 256)
            if (zone_from_linear(before[i]) - zone_from_linear(before[i - 256]) > 1e-3f)
                ASSERT(lut[i] > lut[i - 256]);
    }
}

// Placement is the closest one: no small change that keeps the rules gets
// nearer to what was asked.
static void test_held_zones_are_as_close_as_possible()
{
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> d(-0.02f, 0.02f);
    for (int trial = 0; trial < 300; ++trial) {
        const ZoneMoves m = zone_moves(random_params(rng, 1.0f));
        const ZoneMap map(m);
        float best = 0.0f;
        for (int n = 0; n < NUM_ZONES; ++n)
            best += std::pow(map.at_zone(n) - n - m[n], 2.0f);
        for (int k = 0; k < 200; ++k) {
            float pos[NUM_ZONES], err = 0.0f;
            bool allowed = true;
            for (int n = 0; n < NUM_ZONES; ++n) {
                pos[n] = map.at_zone(n) + d(rng);
                allowed &= pos[n] >= 0.0f && pos[n] <= 10.0f
                        && (n == 0 || pos[n] - pos[n - 1] >= MIN_TONE_SPACING);
                err += std::pow(pos[n] - n - m[n], 2.0f);
            }
            ASSERT(!allowed || err >= best - 1e-4f);
        }
    }
}

// Groups never ask for tones to be reversed, in any combination, and one group
// alone always gets what it asks for.
static void test_groups_never_reverse_tones()
{
    for (int c = 0; c < 625; ++c) {
        ZoneParams p;
        for (int g = 0, k = c; g < NUM_ZONE_GROUPS; ++g, k /= 5)
            p.groups[g] = (k % 5 - 2) * 0.5f;
        for (int n = 1; n < NUM_ZONES; ++n)
            ASSERT(1.0f + zone_move(p, n) - zone_move(p, n - 1) >= -1e-5f);
    }
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        for (float amount : {-1.0f, 1.0f}) {
            ZoneParams p;
            p.groups[g] = amount;
            const ZoneMoves m = zone_moves(p);
            const ZoneMap map(m);
            for (int n = 0; n < NUM_ZONES; ++n)
                ASSERT(near(map.at_zone(n), n + m[n], 1e-5f));
            ASSERT(near(map(0.0f), 0.0f, 1e-6f));
            ASSERT(near(map(10.0f), 10.0f, 1e-5f));
        }
}

static void test_fine_tuning_survives_the_group()
{
    ZoneParams p;
    p.fine[7] = -0.5f;
    p.groups[2] = 0.4f;
    ASSERT(near(zone_move(p, 7), 0.4f * 0.75f - 0.5f, 1e-5f));
    // Far enough for the total to hit its limit, and back
    p.groups[2] = -1.0f;
    ASSERT(near(zone_move(p, 7), -1.0f, 1e-6f));
    p.groups[2] = 0.0f;
    ASSERT(p.fine[7] == -0.5f);
    ASSERT(near(zone_move(p, 7), -0.5f, 1e-6f));
}

static void test_ends_of_the_scale()
{
    ZoneParams p;
    p.fine[0] = -0.5f;
    p.fine[10] = 0.5f;
    ASSERT(zone_move(p, 0) == 0.0f && zone_move(p, 10) == 0.0f);
    p.fine[0] = 0.5f;
    p.fine[10] = -0.5f;
    const ZoneMap map(zone_moves(p));
    ASSERT(near(map(0.0f), 0.5f, 1e-6f) && near(map(10.0f), 9.5f, 1e-5f));

    // A mask takes back the lifted black, but goes no darker than black.
    ZoneParams mask;
    mask.fine[0] = -1.0f;
    ASSERT(near(zone_moves(mask, zone_moves(p))[0], 0.0f, 1e-6f));
}

// A mask has the full range on top of the photo's own setting.
static void test_mask_goes_on_where_the_photo_ends()
{
    ZoneParams photo, mask;
    photo.groups[1] = 1.0f;
    mask.groups[1] = 1.0f;
    ASSERT(near(zone_moves(mask, zone_moves(photo))[4], 2.0f, 1e-5f));
}

// One zone acts between its neighbours only, and all tones there go the same
// way.  Moved further than 0.6 it presses against a neighbour, and staying
// smooth costs a little beyond that one.
static void test_single_zone_is_local()
{
    for (int z = 0; z < NUM_ZONES; ++z)
        for (float amount : {-1.0f, -0.8f, -0.6f, 0.6f, 0.8f, 1.0f}) {
            const float beyond = std::fabs(amount) > 0.6f ? 0.12f : 1e-5f;
            if ((z == 0 && amount < 0.0f) || (z == 10 && amount > 0.0f)) continue;
            ZoneParams p;
            p.fine[z] = amount;
            const ZoneMap map(zone_moves(p));
            for (int i = 0; i <= 1000; ++i) {
                const float zone = i * 0.01f, move = map(zone) - zone;
                if (std::fabs(zone - z) >= 1.0f) ASSERT(near(move, 0.0f, beyond));
                else ASSERT(move * amount > -1e-5f - (beyond > 0.1f ? 0.12f : 0.0f));
            }
        }
}

// No kink: the slope just below a zone is the slope just above it.
static void test_smooth_across_zones()
{
    std::mt19937 rng(4);
    constexpr float h = 0.01f;
    for (int trial = 0; trial < 500; ++trial) {
        const ZoneMap map(zone_moves(random_params(rng, 1.0f)));
        for (int n = 1; n < NUM_ZONES - 1; ++n) {
            const float below = (map(n) - map(n - h)) / h;
            const float above = (map(n + h) - map(n)) / h;
            ASSERT(near(below, above, 0.15f));  // curvature over 0.01 zone
        }
    }
}

// The tool picks its tones after every other control, the tone sliders
// included: the zone moved is the one seen in the photo.
static void test_acts_on_finished_tones()
{
    constexpr int N = 4096;
    ZoneParams p;
    p.fine[5] = 0.6f;
    const ZoneMoves moves = zone_moves(p);
    const ZoneMap map(moves);
    ParametricAdjust pa;
    pa.darks = 0.08f;
    for (int k = 0; k < num_presets; ++k) {
        std::vector<float> before = preset_lut(all_presets[k], N), after = before;
        apply_tone_controls_to_lut(before.data(), N, pa, 0.2f, 0.1f, 0.1f, 0.2f, 0.1f, {});
        apply_tone_controls_to_lut(after.data(), N, pa, 0.2f, 0.1f, 0.1f, 0.2f, 0.1f, moves);
        for (int i = 0; i < N; ++i)
            ASSERT(near(zone_from_linear(after[i]), map(zone_from_linear(before[i])), 1e-3f));
    }
}

int main()
{
    std::printf("Zones tool tests:\n");
    RUN_TEST(test_group_shares);
    RUN_TEST(test_neutral_is_bit_identical);
    RUN_TEST(test_zones_reach_their_target);
    RUN_TEST(test_order_for_random_settings);
    RUN_TEST(test_lut_order_for_random_settings);
    RUN_TEST(test_held_zones_are_as_close_as_possible);
    RUN_TEST(test_groups_never_reverse_tones);
    RUN_TEST(test_fine_tuning_survives_the_group);
    RUN_TEST(test_ends_of_the_scale);
    RUN_TEST(test_mask_goes_on_where_the_photo_ends);
    RUN_TEST(test_single_zone_is_local);
    RUN_TEST(test_smooth_across_zones);
    RUN_TEST(test_acts_on_finished_tones);
    std::printf("%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
