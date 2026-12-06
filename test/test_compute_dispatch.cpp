#include "../src/compute_dispatch.h"

#include <cassert>
#include <cstdio>

using namespace raw_mono;

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
        fn();                                                                 \
        ++tests_passed;                                                       \
        std::printf("PASS\n");                                                \
    } while (0)

// Helper: baseline steady-state with structure active, no changes
static ComputeState steady_state()
{
    ComputeState cs = {};
    cs.need_structure = true;
    cs.prev_need_structure = true;
    cs.gain = 1.0f;
    cs.prev_gain = 1.0f;
    cs.structure_radius = 10.0f;
    cs.prev_structure_radius = 10.0f;
    return cs;
}

// ── No structure/clarity, nothing changed → None ────────────────────────

void test_no_effects_returns_none()
{
    ComputeState cs = {};
    cs.gain = 1.0f;
    cs.prev_gain = 1.0f;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::None);
    assert(!deferred);
}

// ── No structure/clarity, LUT or gain changed → ToneOnly ────────────────
// display_chain.comp always reads toned_texture, so the tone pass must
// re-run even when no blur-based effect is active.

void test_no_effects_tone_change_returns_tone_only()
{
    ComputeState cs = {};
    cs.lut_dirty = true;
    cs.gain = 2.0f;
    cs.prev_gain = 1.0f;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::ToneOnly);
    assert(!deferred);

    ComputeState gain_only = {};
    gain_only.gain = 2.0f;
    gain_only.prev_gain = 1.0f;
    assert(decide_compute_dispatch(gain_only, deferred) == ComputeAction::ToneOnly);

    ComputeState first = {};
    first.first_gpu_frame = true;
    assert(decide_compute_dispatch(first, deferred) == ComputeAction::ToneOnly);
}

// ── Nothing changed → None ──────────────────────────────────────────────

void test_no_changes_returns_none()
{
    ComputeState cs = steady_state();
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::None);
    assert(!deferred);
}

// ── LUT change while interacting → ToneOnly, deferred set ──────────────

void test_lut_dirty_interacting_returns_tone_only()
{
    ComputeState cs = steady_state();
    cs.interacting = true;
    cs.lut_dirty = true;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::ToneOnly);
    assert(deferred);
}

// ── Gain change while interacting → ToneOnly, deferred set ─────────────

void test_gain_change_interacting_returns_tone_only()
{
    ComputeState cs = steady_state();
    cs.interacting = true;
    cs.gain = 2.0f;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::ToneOnly);
    assert(deferred);
}

// ── LUT change not interacting → Full ──────────────────────────────────

void test_lut_dirty_not_interacting_returns_full()
{
    ComputeState cs = steady_state();
    cs.lut_dirty = true;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── Release after deferred → Full, deferred cleared ────────────────────

void test_deferred_release_returns_full()
{
    ComputeState cs = steady_state();
    cs.deferred_compute = true;
    cs.interacting = false;
    bool deferred = true;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── First GPU frame → Full even if interacting ─────────────────────────

void test_first_frame_always_full()
{
    ComputeState cs = steady_state();
    cs.first_gpu_frame = true;
    cs.interacting = true;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── Structure radius change while interacting → Full (hard change) ─────

void test_radius_change_interacting_returns_full()
{
    ComputeState cs = steady_state();
    cs.interacting = true;
    cs.structure_radius = 15.0f;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── Structure turning on → Full (hard change) ──────────────────────────

void test_structure_on_transition_returns_full()
{
    ComputeState cs = steady_state();
    cs.prev_need_structure = false;  // was off
    cs.interacting = true;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── Clarity radius change while interacting → Full ─────────────────────

void test_clarity_radius_change_interacting_returns_full()
{
    ComputeState cs = {};
    cs.need_clarity = true;
    cs.prev_need_clarity = true;
    cs.clarity_radius = 80.0f;
    cs.prev_clarity_radius = 60.0f;
    cs.gain = 1.0f;
    cs.prev_gain = 1.0f;
    cs.interacting = true;
    bool deferred = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);
}

// ── Deferred stays true through None when no effects ────────────────────

void test_deferred_preserved_when_no_effects()
{
    ComputeState cs = {};
    cs.deferred_compute = true;
    bool deferred = true;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::None);
    assert(deferred);  // preserved, not cleared
}

// ── Simulate full drag sequence: start → drag → release ────────────────

void test_drag_sequence()
{
    // Frame 1: start dragging parametric, LUT changes
    ComputeState cs = steady_state();
    cs.interacting = true;
    cs.lut_dirty = true;
    bool deferred = false;

    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::ToneOnly);
    assert(deferred);

    // Frame 2: still dragging, LUT changes again
    cs.deferred_compute = deferred;
    cs.lut_dirty = true;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::ToneOnly);
    assert(deferred);

    // Frame 3: released (dirty=true set by interaction tracking)
    cs.deferred_compute = deferred;
    cs.interacting = false;
    cs.lut_dirty = true;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::Full);
    assert(!deferred);

    // Frame 4: no more changes
    cs.deferred_compute = deferred;
    cs.lut_dirty = false;
    assert(decide_compute_dispatch(cs, deferred) == ComputeAction::None);
    assert(!deferred);
}

int main()
{
    std::printf("test_compute_dispatch\n");

    RUN_TEST(test_no_effects_returns_none);
    RUN_TEST(test_no_effects_tone_change_returns_tone_only);
    RUN_TEST(test_no_changes_returns_none);
    RUN_TEST(test_lut_dirty_interacting_returns_tone_only);
    RUN_TEST(test_gain_change_interacting_returns_tone_only);
    RUN_TEST(test_lut_dirty_not_interacting_returns_full);
    RUN_TEST(test_deferred_release_returns_full);
    RUN_TEST(test_first_frame_always_full);
    RUN_TEST(test_radius_change_interacting_returns_full);
    RUN_TEST(test_structure_on_transition_returns_full);
    RUN_TEST(test_clarity_radius_change_interacting_returns_full);
    RUN_TEST(test_deferred_preserved_when_no_effects);
    RUN_TEST(test_drag_sequence);

    std::printf("\n%d/%d tests passed\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
