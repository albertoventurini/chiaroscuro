#include "preview_state.h"
#include "preview_gpu.h"
#include "display_processing.h"

#include <cassert>
#include <cmath>
#include <cstdio>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

using namespace raw_mono;

// Helper: compute UV bounds at the four viewport corners.
// Screen coords go from (0,0) to (1,1) in the shader's clip-to-UV mapping.
static void uv_bounds(const UVParams& uv,
                      float& u_min, float& v_min, float& u_max, float& v_max)
{
    // UV at screen (0,0)
    u_min = uv.uv_offset[0];
    v_min = uv.uv_offset[1];
    // UV at screen (1,1): offset + col0 + col1
    u_max = uv.uv_offset[0] + uv.col0[0] + uv.col1[0];
    v_max = uv.uv_offset[1] + uv.col0[1] + uv.col1[1];
}

// Helper: set up ViewState to fit a crop region (what the crop-mode-exit
// transition should do). Orientation-aware.
static void fit_view_to_crop(ViewState& v, const CropRect& crop)
{
    // Crop center in texture space
    float tex_cx = (crop.left + crop.right) * 0.5f * v.img_w;
    float tex_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;

    // Convert to display space (reverse of screen_to_image_pixel)
    float disp_cx, disp_cy;
    float crop_disp_w, crop_disp_h;

    switch (v.orientation) {
    default:
    case 1:
        disp_cx = tex_cx;
        disp_cy = tex_cy;
        crop_disp_w = crop.width() * v.img_w;
        crop_disp_h = crop.height() * v.img_h;
        break;
    case 3:
        disp_cx = v.img_w - tex_cx;
        disp_cy = v.img_h - tex_cy;
        crop_disp_w = crop.width() * v.img_w;
        crop_disp_h = crop.height() * v.img_h;
        break;
    case 6:
        disp_cx = v.img_h - tex_cy;
        disp_cy = tex_cx;
        crop_disp_w = crop.height() * v.img_h;
        crop_disp_h = crop.width() * v.img_w;
        break;
    case 8:
        disp_cx = tex_cy;
        disp_cy = v.img_w - tex_cx;
        crop_disp_w = crop.height() * v.img_h;
        crop_disp_h = crop.width() * v.img_w;
        break;
    }

    v.fit_zoom = std::min(static_cast<float>(v.win_w) / crop_disp_w,
                          static_cast<float>(v.win_h) / crop_disp_h);
    v.zoom = v.fit_zoom;
    v.pan_x = disp_cx;
    v.pan_y = disp_cy;
    // Don't clamp_pan — crop center is always valid, clamping against
    // full-image bounds shifts the crop off-center.
}

// Test: orientation 1, square crop with matching viewport aspect.
// UV bounds should match crop bounds exactly.
static void test_crop_viewport_orientation1_exact() {
    ViewState v;
    v.img_w = 1000; v.img_h = 800;
    v.orientation = 1;
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();

    CropRect crop{0.1f, 0.2f, 0.6f, 0.7f};
    // Crop is 500x400 in pixels — same aspect as viewport (5:4)
    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);

    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    assert(std::fabs(u0 - crop.left)   < 0.001f);
    assert(std::fabs(v0 - crop.top)    < 0.001f);
    assert(std::fabs(u1 - crop.right)  < 0.001f);
    assert(std::fabs(v1 - crop.bottom) < 0.001f);
}

// Test: orientation 1, crop with different aspect ratio than viewport.
// The fitting dimension should match; the other has margins.
static void test_crop_viewport_orientation1_aspect() {
    ViewState v;
    v.img_w = 1000; v.img_h = 1000;
    v.orientation = 1;
    v.win_w = 600; v.win_h = 400;
    v.compute_fit();

    // 3:2 crop in a square image: 600x400 pixels
    CropRect crop{0.2f, 0.3f, 0.8f, 0.7f};
    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);

    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    // Crop is 600x400 pixels, viewport is 600x400 — same 3:2 aspect
    // Should fit exactly
    float u_range = u1 - u0;
    float v_range = v1 - v0;

    assert(std::fabs(u_range - crop.width())  < 0.001f);
    assert(std::fabs(v_range - crop.height()) < 0.001f);

    // Center should be at crop center
    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.001f);
    assert(std::fabs(v_center - crop_cy) < 0.001f);
}

// Test: orientation 6 (90 CW rotation). Crop center and dimensions
// should be correctly transformed to display space.
static void test_crop_viewport_orientation6() {
    ViewState v;
    v.img_w = 800; v.img_h = 1200;  // portrait sensor
    v.orientation = 6;               // displayed as landscape (1200x800)
    v.win_w = 600; v.win_h = 400;
    v.compute_fit();

    // Crop that becomes 3:2 in display space (matching viewport aspect).
    // Orientation 6: crop_disp_w = crop.height * img_h, crop_disp_h = crop.width * img_w
    // Want 3:2 display → crop.height*1200 / (crop.width*800) = 3/2
    // → crop.height/crop.width = 3/2 * 800/1200 = 1.0
    // So equal crop.width and crop.height.
    // Use crop {0.25, 0.25, 0.75, 0.75} → 0.5 x 0.5 in texture space
    // Display: 600x400 → 3:2. Correct!
    CropRect crop{0.25f, 0.25f, 0.75f, 0.75f};

    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);

    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    float u_range = std::fabs(u1 - u0);
    float v_range = std::fabs(v1 - v0);

    // UV range should match crop dimensions
    assert(std::fabs(u_range - crop.width())  < 0.01f);
    assert(std::fabs(v_range - crop.height()) < 0.01f);

    // UV center should be at crop center
    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.01f);
    assert(std::fabs(v_center - crop_cy) < 0.01f);
}

// Test: full crop (no-op). UV bounds should be [0,1] x [0,1] at fit zoom.
static void test_crop_viewport_full_image() {
    ViewState v;
    v.img_w = 1000; v.img_h = 1000;
    v.orientation = 1;
    v.win_w = 500; v.win_h = 500;
    v.compute_fit();
    v.reset();

    UVParams uv = compute_uv(v);

    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    assert(std::fabs(u0) < 0.001f);
    assert(std::fabs(v0) < 0.001f);
    assert(std::fabs(u1 - 1.0f) < 0.001f);
    assert(std::fabs(v1 - 1.0f) < 0.001f);
}

// Test: crop aspect ratio differs from viewport aspect ratio.
// The fitting dimension should match the crop; the non-fitting dimension
// extends beyond (this is where letterbox black bars are drawn).
static void test_crop_viewport_letterbox() {
    ViewState v;
    v.img_w = 1000; v.img_h = 1000;
    v.orientation = 1;
    v.win_w = 600; v.win_h = 600;  // square viewport
    v.compute_fit();

    // Wide crop (16:9 aspect): 800x450 pixels in a 1000x1000 image
    CropRect crop{0.1f, 0.275f, 0.9f, 0.725f};
    // crop.width() = 0.8, crop.height() = 0.45 → 16:9 in texture pixels

    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);

    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    float u_range = u1 - u0;
    float v_range = v1 - v0;

    // Width is the fitting dimension: crop fills viewport width
    assert(std::fabs(u_range - crop.width()) < 0.001f);

    // Height extends beyond crop (viewport is square, crop is wide)
    // Visible V range should be larger than crop height
    assert(v_range > crop.height() + 0.001f);

    // But should be centered on the crop
    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.001f);
    assert(std::fabs(v_center - crop_cy) < 0.001f);

    // The letterbox bars would cover the V range outside [crop.top, crop.bottom].
    // Verify that the crop edges are within the visible UV range.
    assert(u0 <= crop.left + 0.001f);
    assert(u1 >= crop.right - 0.001f);
    assert(v0 <= crop.top + 0.001f);
    assert(v1 >= crop.bottom - 0.001f);
}

// Test: startup with a saved crop — fit_zoom must be based on crop
// dimensions, not full image. This verifies the bug where reopening
// a preview with a saved crop would show the full image.
static void test_crop_viewport_startup_fit() {
    ViewState v;
    v.img_w = 1000; v.img_h = 800;
    v.orientation = 1;
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();
    v.reset();  // full-image fit (simulates preview startup)

    // Full-image fit_zoom
    float full_fit = v.fit_zoom;

    // Now simulate loading a crop from sidecar
    CropRect crop{0.2f, 0.2f, 0.7f, 0.7f}; // 500x400 crop in 1000x800 image

    // Apply crop fit (this is what the startup code should do)
    fit_view_to_crop(v, crop);

    // fit_zoom should be larger than full-image fit (zoomed in on crop)
    assert(v.fit_zoom > full_fit);

    // Zoom should equal fit_zoom
    assert(std::fabs(v.zoom - v.fit_zoom) < 0.001f);

    // Pan should be at crop center
    float crop_cx = (crop.left + crop.right) * 0.5f * v.img_w;
    float crop_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;
    assert(std::fabs(v.pan_x - crop_cx) < 1.0f);
    assert(std::fabs(v.pan_y - crop_cy) < 1.0f);

    // UV bounds should contain the crop
    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);
    assert(u0 <= crop.left + 0.001f);
    assert(v0 <= crop.top + 0.001f);
    assert(u1 >= crop.right - 0.001f);
    assert(v1 >= crop.bottom - 0.001f);
}

// Test: crop near the top of the image — view must be centered on the
// crop, not shifted by clamp_pan toward the image center.
// This reproduces the bug where a 16:9 crop at the top of a tall image
// appeared pushed upward (not vertically centered) after exiting crop mode.
static void test_crop_viewport_centering_near_edge() {
    ViewState v;
    v.img_w = 1000; v.img_h = 800;
    v.orientation = 1;
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();

    // Wide crop near the top: {0.0, 0.0, 1.0, 0.5625} (16:9 in 1000x800)
    CropRect crop{0.0f, 0.0f, 1.0f, 0.5625f};
    // crop center in pixels: (500, 225)

    fit_view_to_crop(v, crop);

    // Pan must be at the crop center, not shifted toward image center
    float crop_cx = (crop.left + crop.right) * 0.5f * v.img_w;   // 500
    float crop_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;   // 225
    assert(std::fabs(v.pan_x - crop_cx) < 0.5f);
    assert(std::fabs(v.pan_y - crop_cy) < 0.5f);

    // UV center must match crop center
    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);
    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_ncx = (crop.left + crop.right) * 0.5f;
    float crop_ncy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_ncx) < 0.001f);
    assert(std::fabs(v_center - crop_ncy) < 0.001f);
}

// Test: crop must re-fit when viewport shrinks (e.g. reopening in a
// smaller window). Simulates: crop fit at 800x600, then viewport
// shrinks to 500x400 — zoom must decrease to fit the new viewport.
static void test_crop_viewport_refit_on_resize() {
    ViewState v;
    v.img_w = 1000; v.img_h = 800;
    v.orientation = 1;
    v.win_w = 800; v.win_h = 600;
    v.compute_fit();

    CropRect crop{0.1f, 0.1f, 0.9f, 0.9f}; // 800x640 crop
    fit_view_to_crop(v, crop);
    float old_zoom = v.zoom;

    // Simulate viewport shrinking (window resize or panels appearing)
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();

    // Re-fit crop for new viewport (matches the production resize code)
    float crop_dw = crop.width() * v.img_w;
    float crop_dh = crop.height() * v.img_h;
    v.fit_zoom = std::min(static_cast<float>(v.win_w) / crop_dw,
                          static_cast<float>(v.win_h) / crop_dh);
    v.zoom = v.fit_zoom;  // always re-fit, not std::max

    // Zoom must be smaller than the old zoom (viewport shrank)
    assert(v.zoom < old_zoom);

    // Crop must still fit: visible range >= crop dimensions
    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);
    assert((u1 - u0) >= crop.width() - 0.001f);
    assert((v1 - v0) >= crop.height() - 0.001f);
}

// Test: when user is at fit_zoom and viewport changes (maximize then
// un-maximize), zoom should track fit_zoom, not stay at the old value.
// Reproduces: maximize → zoom grows to fill → un-maximize → image overflows.
static void test_viewport_resize_maintains_fit() {
    ViewState v;
    v.img_w = 1000; v.img_h = 800;
    v.orientation = 1;
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();
    v.reset();  // zoom = fit_zoom

    float orig_fit = v.fit_zoom;
    assert(std::fabs(v.zoom - orig_fit) < 0.001f);

    // Simulate maximize: viewport grows
    bool was_at_fit = (std::fabs(v.zoom - v.fit_zoom) < 0.001f);
    v.win_w = 1000; v.win_h = 800;
    v.compute_fit();
    if (was_at_fit) v.zoom = v.fit_zoom;
    else v.zoom = std::max(v.zoom, v.fit_zoom);

    float maximized_fit = v.fit_zoom;
    assert(maximized_fit > orig_fit);
    assert(std::fabs(v.zoom - maximized_fit) < 0.001f);

    // Simulate un-maximize: viewport shrinks back
    was_at_fit = (std::fabs(v.zoom - v.fit_zoom) < 0.001f);
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();
    if (was_at_fit) v.zoom = v.fit_zoom;
    else v.zoom = std::max(v.zoom, v.fit_zoom);

    // Zoom must track back to the original fit_zoom
    assert(std::fabs(v.zoom - orig_fit) < 0.001f);
}

int main() {
    std::printf("test_crop_viewport\n");
    RUN_TEST(test_crop_viewport_full_image);
    RUN_TEST(test_crop_viewport_orientation1_exact);
    RUN_TEST(test_crop_viewport_orientation1_aspect);
    RUN_TEST(test_crop_viewport_orientation6);
    RUN_TEST(test_crop_viewport_letterbox);
    RUN_TEST(test_crop_viewport_startup_fit);
    RUN_TEST(test_crop_viewport_centering_near_edge);
    RUN_TEST(test_crop_viewport_refit_on_resize);
    RUN_TEST(test_viewport_resize_maintains_fit);
    std::printf("All tests passed.\n");
    return 0;
}
