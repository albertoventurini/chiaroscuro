#include "display_processing.h"
#include "edit_history.h"
#include "preview_state.h"
#include "sidecar.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

// --- CropRect basics ---

static void test_crop_rect_defaults() {
    raw_mono::CropRect c;
    assert(c.left == 0.0f);
    assert(c.top == 0.0f);
    assert(c.right == 1.0f);
    assert(c.bottom == 1.0f);
    assert(c.is_full());
    assert(std::fabs(c.width() - 1.0f) < 1e-6f);
    assert(std::fabs(c.height() - 1.0f) < 1e-6f);
}

static void test_crop_rect_partial() {
    raw_mono::CropRect c{0.1f, 0.2f, 0.8f, 0.9f};
    assert(!c.is_full());
    assert(std::fabs(c.width() - 0.7f) < 1e-6f);
    assert(std::fabs(c.height() - 0.7f) < 1e-6f);
}

// --- crop_image ---

static void test_crop_image_full() {
    raw_mono::MonoImage src;
    src.width = 10;
    src.height = 10;
    src.white_level = 1.0f;
    src.data.resize(100);
    for (int i = 0; i < 100; ++i)
        src.data[i] = static_cast<float>(i);

    raw_mono::CropRect full;
    auto dst = raw_mono::crop_image(src, full);

    // Full crop returns identical image
    assert(dst.width == 10);
    assert(dst.height == 10);
    assert(dst.data.size() == 100);
    for (int i = 0; i < 100; ++i)
        assert(dst.data[i] == src.data[i]);
}

static void test_crop_image_subset() {
    // 10x10 image, each pixel = row*10 + col
    raw_mono::MonoImage src;
    src.width = 10;
    src.height = 10;
    src.white_level = 65535.0f;
    src.data.resize(100);
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 10; ++c)
            src.data[r * 10 + c] = static_cast<float>(r * 10 + c);

    // Crop to columns 2-7, rows 3-8 (normalised: 0.2-0.8, 0.3-0.8)
    raw_mono::CropRect crop{0.2f, 0.3f, 0.8f, 0.8f};
    auto dst = raw_mono::crop_image(src, crop);

    // Expected: x=[2,8), y=[3,8) → 6 wide, 5 tall
    assert(dst.width == 6);
    assert(dst.height == 5);
    assert(dst.white_level == 65535.0f);

    // Check pixel values
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 6; ++c) {
            float expected = static_cast<float>((r + 3) * 10 + (c + 2));
            assert(dst.data[r * 6 + c] == expected);
        }
    }
}

static void test_crop_image_single_pixel() {
    raw_mono::MonoImage src;
    src.width = 100;
    src.height = 100;
    src.white_level = 1.0f;
    src.data.resize(10000, 0.5f);
    src.data[50 * 100 + 50] = 0.99f;

    // Crop to a tiny region around pixel (50,50)
    raw_mono::CropRect crop{0.50f, 0.50f, 0.52f, 0.52f};
    auto dst = raw_mono::crop_image(src, crop);

    assert(dst.width >= 1);
    assert(dst.height >= 1);
    // The target pixel (50,50) should be at (0,0) in the cropped image
    assert(dst.data[0] == 0.99f);
}

static void test_crop_image_clamping() {
    raw_mono::MonoImage src;
    src.width = 10;
    src.height = 10;
    src.white_level = 1.0f;
    src.data.resize(100, 1.0f);

    // Crop with values slightly outside [0,1] — should clamp
    raw_mono::CropRect crop{-0.1f, -0.1f, 1.1f, 1.1f};
    auto dst = raw_mono::crop_image(src, crop);

    // Should clamp to full image
    assert(dst.width == 10);
    assert(dst.height == 10);
}

// --- Snapshot equality with crop ---

static void test_snapshot_equality_crop() {
    raw_mono::UserParams p1, p2;
    p1.crop = {0.1f, 0.2f, 0.8f, 0.9f};
    p2.crop = {0.0f, 0.0f, 1.0f, 1.0f};

    raw_mono::EditSnapshot s1, s2, s3;
    s1.params = p1;
    s2.params = p2;
    s3.params = p1;

    assert(!(s1 == s2)); // different crop
    assert(s1 == s3);    // same crop
}

// --- Sidecar round-trip ---

static void test_sidecar_crop_roundtrip() {
    // Create a temp sidecar with crop
    const char* tmp_input = "/tmp/test_crop_sidecar_roundtrip.orf";

    // Write a dummy input file so sidecar_path works
    { std::ofstream f(tmp_input); f << "dummy"; }

    // Build history with crop
    raw_mono::EditHistory history;
    raw_mono::EditSnapshot snap;
    snap.params.ev = 0.5f;
    snap.params.crop = {0.1f, 0.2f, 0.9f, 0.8f};
    snap.params.crop_aspect = 5;  // 16:9
    history.push(snap, "Test Crop");

    // Save sidecar
    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, history, "standard");

    // Reload
    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);

    assert(sd.loaded);
    assert(sd.history.current >= 0);
    auto& restored = sd.history.entries[sd.history.current].snapshot;
    assert(std::fabs(restored.params.ev - 0.5f) < 1e-6f);
    assert(std::fabs(restored.params.crop.left - 0.1f) < 1e-4f);
    assert(std::fabs(restored.params.crop.top - 0.2f) < 1e-4f);
    assert(std::fabs(restored.params.crop.right - 0.9f) < 1e-4f);
    assert(std::fabs(restored.params.crop.bottom - 0.8f) < 1e-4f);
    assert(!restored.params.crop.is_full());
    assert(restored.params.crop_aspect == 5);

    // Clean up
    std::remove(tmp_input);
    std::remove(sidecar_path(tmp_input).c_str());
}

static void test_sidecar_no_crop_when_full() {
    // Full crop should not appear in JSON
    const char* tmp_input = "/tmp/test_crop_sidecar_full.orf";
    { std::ofstream f(tmp_input); f << "dummy"; }

    raw_mono::EditHistory history;
    raw_mono::EditSnapshot snap;
    snap.params.crop = raw_mono::CropRect{}; // full
    history.push(snap, "Initial");

    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, history, "standard");

    // Read the JSON file and check "crop" key is absent
    std::string path = sidecar_path(tmp_input);
    std::ifstream f(path);
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    assert(content.find("\"crop\"") == std::string::npos);

    // Reload and verify crop is still full
    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);
    assert(sd.loaded);
    auto& restored = sd.history.entries[sd.history.current].snapshot;
    assert(restored.params.crop.is_full());

    std::remove(tmp_input);
    std::remove(path.c_str());
}

// Test: crop survives sidecar save → load → restore_snapshot cycle.
// This simulates the "reopen preview" path: save sidecar with crop,
// reload, create DisplayParams (default crop), restore from history.
static void test_sidecar_crop_restore_cycle() {
    const char* tmp_input = "/tmp/test_crop_restore_cycle.orf";
    { std::ofstream f(tmp_input); f << "dummy"; }

    // Build history: Initial (no crop) + Crop edit
    raw_mono::EditHistory history;
    raw_mono::EditSnapshot snap_initial;
    snap_initial.params.ev = 0.0f;
    history.push(snap_initial, "Initial");

    raw_mono::EditSnapshot snap_crop;
    snap_crop.params.ev = 0.0f;
    snap_crop.params.crop = {0.1f, 0.2f, 0.8f, 0.7f};
    history.push(snap_crop, "Crop");

    // Save
    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, history, "standard");

    // Reload (simulates what pipeline_runner does)
    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);
    assert(sd.loaded);

    // Simulate preview startup: create fresh DisplayParams (crop is default/full)
    raw_mono::DisplayParams dp;
    assert(dp.user.crop.is_full()); // fresh dp has no crop

    // Create DrawState and restore from loaded history
    // (mirrors preview.cpp lines 274-277)
    raw_mono::DrawState state{dp};
    state.history = std::move(sd.history);
    if (state.history.current >= 0)
        restore_snapshot(state, state.history.entries[state.history.current].snapshot);

    // After restore, dp.user.crop should have the saved crop
    assert(!dp.user.crop.is_full());
    assert(std::fabs(dp.user.crop.left - 0.1f) < 1e-4f);
    assert(std::fabs(dp.user.crop.top - 0.2f) < 1e-4f);
    assert(std::fabs(dp.user.crop.right - 0.8f) < 1e-4f);
    assert(std::fabs(dp.user.crop.bottom - 0.7f) < 1e-4f);

    std::remove(tmp_input);
    std::remove(sidecar_path(tmp_input).c_str());
}

// Undoing a brush stroke must leave the brush selected, or the next drag would
// pan instead of paint. Strokes and shape changes are undone one at a time.
static void test_undo_keeps_shape_selected() {
    using namespace raw_mono;
    DisplayParams dp;
    DrawState s{dp};
    s.history.push(capture_snapshot(s), "Initial");
    Mask m;
    m.name = "Mask 01";
    m.shapes.push_back(Shape{BrushParams{}});
    m.selected_shape = 0;
    m.show_overlay = true;
    s.masks.masks.push_back(m);
    s.masks.selected = 0;
    s.history.push_step(capture_snapshot(s), "Mask 01");
    for (int i = 0; i < 2; ++i) {
        std::get<BrushParams>(s.masks.masks[0].shapes[0].params)
            .strokes.push_back(std::make_shared<BrushStroke>());
        s.history.push_step(capture_snapshot(s), "Mask 01");
    }
    auto count = [&] {
        return std::get<BrushParams>(s.masks.masks[0].shapes[0].params).strokes.size();
    };
    assert(undo(s) && count() == 1);
    assert(s.masks.selected == 0 && s.masks.masks[0].selected_shape == 0);
    assert(s.masks.masks[0].show_overlay && s.masks.masks[0].alpha_dirty);
    assert(redo(s) && count() == 2);
    assert(!redo(s));
    assert(undo(s) && undo(s) && count() == 0);
    assert(undo(s) && s.masks.masks.empty());
    assert(!undo(s));
}

// Test: crop_aspect survives the full UI path: set aspect on live state →
// capture_snapshot → save sidecar → load → restore_snapshot → verify.
// This mirrors what actually happens: the dropdown handler modifies
// dp.user.crop_aspect, pushes a snapshot, and the sidecar is saved.
static void test_sidecar_crop_aspect_roundtrip() {
    const char* tmp_input = "/tmp/test_crop_aspect_rt.orf";
    { std::ofstream f(tmp_input); f << "dummy"; }

    // Simulate the live UI path
    raw_mono::DisplayParams dp;
    raw_mono::DrawState state{dp};

    // Initial snapshot (no crop)
    state.history.push(capture_snapshot(state), "Initial");

    // User sets crop + 16:9 aspect (simulates dropdown handler)
    dp.user.crop = {0.1f, 0.2f, 0.9f, 0.55f};
    dp.user.crop_aspect = 5;  // 16:9
    // Dropdown handler pushes snapshot (the fix we're testing)
    state.history.push(capture_snapshot(state), "Crop Aspect");

    // Save sidecar (as the on-exit save does)
    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, state.history, "standard");

    // --- Simulate reopening ---
    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);
    assert(sd.loaded);

    // Fresh DisplayParams (default state)
    raw_mono::DisplayParams dp2;
    assert(dp2.user.crop_aspect == 0);  // defaults to Free

    raw_mono::DrawState state2{dp2};
    state2.history = std::move(sd.history);
    if (state2.history.current >= 0)
        restore_snapshot(state2, state2.history.entries[state2.history.current].snapshot);

    // crop_aspect must be restored from the sidecar
    assert(dp2.user.crop_aspect == 5);
    assert(!dp2.user.crop.is_full());
    assert(std::fabs(dp2.user.crop.left - 0.1f) < 1e-4f);

    // Also verify Free aspect (0) is NOT written to sidecar JSON
    raw_mono::DisplayParams dp3;
    raw_mono::DrawState state3{dp3};
    dp3.user.crop = {0.1f, 0.2f, 0.9f, 0.8f};
    dp3.user.crop_aspect = 0;
    state3.history.push(capture_snapshot(state3), "Crop Free");
    save_sidecar(tmp_input, opts, state3.history, "standard");

    std::string path = sidecar_path(tmp_input);
    std::ifstream f(path);
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    assert(content.find("\"crop_aspect\"") == std::string::npos);

    std::remove(tmp_input);
    std::remove(path.c_str());
}

// Test: crop_aspect participates in snapshot equality.
static void test_snapshot_equality_crop_aspect() {
    raw_mono::EditSnapshot a, b;
    a.params.crop = {0.1f, 0.2f, 0.9f, 0.8f};
    b.params.crop = {0.1f, 0.2f, 0.9f, 0.8f};
    a.params.crop_aspect = 3;  // 4:3
    b.params.crop_aspect = 3;
    assert(a == b);

    b.params.crop_aspect = 5;  // 16:9
    assert(!(a == b));
}

// --- Film grain: sidecar key and crop-relative size ---

static void test_sidecar_film_grain_roundtrip() {
    const char* tmp_input = "/tmp/test_film_grain_sidecar.orf";
    { std::ofstream f(tmp_input); f << "dummy"; }

    raw_mono::EditHistory history;
    raw_mono::EditSnapshot snap;
    snap.params.grain.enabled = true;
    snap.params.grain.amount = 0.6f;
    snap.params.grain.size = 0.0012f;
    snap.params.grain.clumpiness = 0.4f;
    snap.params.grain.tonal_bias = -0.5f;
    snap.params.grain.seed = 17;
    history.push(snap, "Grain");

    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, history, "standard");

    std::string path = sidecar_path(tmp_input);
    std::ifstream f(path);
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    assert(content.find("\"film_grain\"") != std::string::npos);

    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);
    assert(sd.loaded);
    const auto& g = sd.history.entries[sd.history.current].snapshot.params.grain;
    assert(g.enabled);
    assert(std::fabs(g.amount - 0.6f) < 1e-6f);
    assert(std::fabs(g.size - 0.0012f) < 1e-7f);
    assert(std::fabs(g.clumpiness - 0.4f) < 1e-6f);
    assert(std::fabs(g.tonal_bias + 0.5f) < 1e-6f);
    assert(g.seed == 17);

    std::remove(tmp_input);
    std::remove(path.c_str());
}

static void test_sidecar_old_grain_ignored() {
    // Sidecars from the old noise grain (key "grain") load with grain off.
    const char* tmp_input = "/tmp/test_old_grain_sidecar.orf";
    { std::ofstream f(tmp_input); f << "dummy"; }

    raw_mono::EditHistory history;
    raw_mono::EditSnapshot snap;
    snap.params.ev = 0.25f;
    history.push(snap, "Initial");
    Options opts;
    opts.preset_name = "standard";
    save_sidecar(tmp_input, opts, history, "standard");

    // Inject an old-style grain block into every params object.
    std::string path = sidecar_path(tmp_input);
    std::string content;
    {
        std::ifstream f(path);
        content.assign((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
    }
    const std::string old_grain =
        "\"grain\": {\"enabled\": true, \"amount\": 0.5, \"size\": 1.0, "
        "\"roughness\": 0.5, \"response_center\": 0.4, "
        "\"response_width\": 0.35, \"seed\": 0}, ";
    size_t pos = 0;
    int injected = 0;
    while ((pos = content.find("\"ev\":", pos)) != std::string::npos) {
        content.insert(pos, old_grain);
        pos += old_grain.size() + 5;
        ++injected;
    }
    assert(injected > 0);
    { std::ofstream f(path); f << content; }

    Options opts2;
    auto sd = load_sidecar(tmp_input, opts2);
    assert(sd.loaded);
    const auto& p = sd.history.entries[sd.history.current].snapshot.params;
    assert(std::fabs(p.ev - 0.25f) < 1e-6f);
    assert(!p.grain.enabled);

    std::remove(tmp_input);
    std::remove(path.c_str());
}

static void test_grain_output_width_follows_crop() {
    raw_mono::DisplayParams dp;
    assert(std::fabs(raw_mono::grain_output_width(dp, 4000) - 4000.0f) < 1e-3f);
    dp.user.crop = {0.25f, 0.0f, 0.75f, 1.0f};
    assert(std::fabs(raw_mono::grain_output_width(dp, 4000) - 2000.0f) < 1e-2f);
}

int main() {
    std::printf("test_crop\n");
    RUN_TEST(test_crop_rect_defaults);
    RUN_TEST(test_crop_rect_partial);
    RUN_TEST(test_crop_image_full);
    RUN_TEST(test_crop_image_subset);
    RUN_TEST(test_crop_image_single_pixel);
    RUN_TEST(test_crop_image_clamping);
    RUN_TEST(test_snapshot_equality_crop);
    RUN_TEST(test_sidecar_crop_roundtrip);
    RUN_TEST(test_sidecar_no_crop_when_full);
    RUN_TEST(test_sidecar_crop_restore_cycle);
    RUN_TEST(test_sidecar_crop_aspect_roundtrip);
    RUN_TEST(test_undo_keeps_shape_selected);
    RUN_TEST(test_sidecar_film_grain_roundtrip);
    RUN_TEST(test_sidecar_old_grain_ignored);
    RUN_TEST(test_grain_output_width_follows_crop);
    RUN_TEST(test_snapshot_equality_crop_aspect);
    std::printf("All tests passed.\n");
    return 0;
}
