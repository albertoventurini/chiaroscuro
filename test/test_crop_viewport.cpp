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

// Helper: initialise a ViewState with image and viewport dimensions.
static ViewState make_view(int img_w, int img_h, int win_w, int win_h, int orient = 1) {
    ViewState v{};
    v.img_w = img_w; v.img_h = img_h;
    v.orientation = orient;
    v.win_w = win_w; v.win_h = win_h;
    v.clear_view_region();
    return v;
}

// Helper: compute UV bounds at the four viewport corners.
static void uv_bounds(const UVParams& uv,
                      float& u_min, float& v_min, float& u_max, float& v_max)
{
    u_min = uv.uv_offset[0];
    v_min = uv.uv_offset[1];
    u_max = uv.uv_offset[0] + uv.col0[0] + uv.col1[0];
    v_max = uv.uv_offset[1] + uv.col0[1] + uv.col1[1];
}

// Helper: set up ViewState to fit a crop region. Orientation-aware.
static void fit_view_to_crop(ViewState& v, const CropRect& crop)
{
    float tex_cx = (crop.left + crop.right) * 0.5f * v.img_w;
    float tex_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;

    float disp_cx, disp_cy, crop_disp_w, crop_disp_h;

    switch (v.orientation) {
    default:
    case 1:
        disp_cx = tex_cx; disp_cy = tex_cy;
        crop_disp_w = crop.width() * v.img_w; crop_disp_h = crop.height() * v.img_h;
        break;
    case 3:
        disp_cx = v.img_w - tex_cx; disp_cy = v.img_h - tex_cy;
        crop_disp_w = crop.width() * v.img_w; crop_disp_h = crop.height() * v.img_h;
        break;
    case 6:
        disp_cx = v.img_h - tex_cy; disp_cy = tex_cx;
        crop_disp_w = crop.height() * v.img_h; crop_disp_h = crop.width() * v.img_w;
        break;
    case 8:
        disp_cx = tex_cy; disp_cy = v.img_w - tex_cx;
        crop_disp_w = crop.height() * v.img_h; crop_disp_h = crop.width() * v.img_w;
        break;
    }

    v.set_view_region(disp_cx, disp_cy, crop_disp_w, crop_disp_h);
    v.reset();
}

// Test: orientation 1, square crop with matching viewport aspect.
static void test_crop_viewport_orientation1_exact() {
    ViewState v = make_view(1000, 800, 500, 400);

    CropRect crop{0.1f, 0.2f, 0.6f, 0.7f};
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
static void test_crop_viewport_orientation1_aspect() {
    ViewState v = make_view(1000, 1000, 600, 400);

    CropRect crop{0.2f, 0.3f, 0.8f, 0.7f};
    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    float u_range = u1 - u0;
    float v_range = v1 - v0;
    assert(std::fabs(u_range - crop.width())  < 0.001f);
    assert(std::fabs(v_range - crop.height()) < 0.001f);

    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.001f);
    assert(std::fabs(v_center - crop_cy) < 0.001f);
}

// Test: orientation 6 (90 CW rotation).
static void test_crop_viewport_orientation6() {
    ViewState v = make_view(800, 1200, 600, 400, 6);

    CropRect crop{0.25f, 0.25f, 0.75f, 0.75f};
    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    float u_range = std::fabs(u1 - u0);
    float v_range = std::fabs(v1 - v0);
    assert(std::fabs(u_range - crop.width())  < 0.01f);
    assert(std::fabs(v_range - crop.height()) < 0.01f);

    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.01f);
    assert(std::fabs(v_center - crop_cy) < 0.01f);
}

// Test: full crop (no-op). UV bounds should be [0,1] x [0,1] at fit zoom.
static void test_crop_viewport_full_image() {
    ViewState v = make_view(1000, 1000, 500, 500);
    v.reset();

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    assert(std::fabs(u0) < 0.001f);
    assert(std::fabs(v0) < 0.001f);
    assert(std::fabs(u1 - 1.0f) < 0.001f);
    assert(std::fabs(v1 - 1.0f) < 0.001f);
}

// Test: crop aspect ratio differs from viewport — letterbox margins.
static void test_crop_viewport_letterbox() {
    ViewState v = make_view(1000, 1000, 600, 600);

    CropRect crop{0.1f, 0.275f, 0.9f, 0.725f};
    fit_view_to_crop(v, crop);

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);

    float u_range = u1 - u0;
    float v_range = v1 - v0;

    assert(std::fabs(u_range - crop.width()) < 0.001f);
    assert(v_range > crop.height() + 0.001f);

    float u_center = (u0 + u1) * 0.5f;
    float v_center = (v0 + v1) * 0.5f;
    float crop_cx = (crop.left + crop.right) * 0.5f;
    float crop_cy = (crop.top + crop.bottom) * 0.5f;
    assert(std::fabs(u_center - crop_cx) < 0.001f);
    assert(std::fabs(v_center - crop_cy) < 0.001f);

    assert(u0 <= crop.left + 0.001f);
    assert(u1 >= crop.right - 0.001f);
    assert(v0 <= crop.top + 0.001f);
    assert(v1 >= crop.bottom - 0.001f);
}

// Test: startup with a saved crop — fit_zoom must be based on crop.
static void test_crop_viewport_startup_fit() {
    ViewState v = make_view(1000, 800, 500, 400);
    v.reset();  // full-image fit

    float full_fit = v.fit_zoom;

    CropRect crop{0.2f, 0.2f, 0.7f, 0.7f};
    fit_view_to_crop(v, crop);

    assert(v.fit_zoom > full_fit);
    assert(std::fabs(v.zoom - v.fit_zoom) < 0.001f);

    float crop_cx = (crop.left + crop.right) * 0.5f * v.img_w;
    float crop_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;
    assert(std::fabs(v.pan_x - crop_cx) < 1.0f);
    assert(std::fabs(v.pan_y - crop_cy) < 1.0f);

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);
    assert(u0 <= crop.left + 0.001f);
    assert(v0 <= crop.top + 0.001f);
    assert(u1 >= crop.right - 0.001f);
    assert(v1 >= crop.bottom - 0.001f);
}

// Test: crop near the top of the image — must stay centered on crop.
static void test_crop_viewport_centering_near_edge() {
    ViewState v = make_view(1000, 800, 500, 400);

    CropRect crop{0.0f, 0.0f, 1.0f, 0.5625f};
    fit_view_to_crop(v, crop);

    float crop_cx = (crop.left + crop.right) * 0.5f * v.img_w;
    float crop_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;
    assert(std::fabs(v.pan_x - crop_cx) < 0.5f);
    assert(std::fabs(v.pan_y - crop_cy) < 0.5f);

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

// Test: crop must re-fit when viewport shrinks.
static void test_crop_viewport_refit_on_resize() {
    ViewState v = make_view(1000, 800, 800, 600);

    CropRect crop{0.1f, 0.1f, 0.9f, 0.9f};
    fit_view_to_crop(v, crop);
    float old_zoom = v.zoom;

    // Simulate viewport shrinking then re-fitting crop
    v.win_w = 500; v.win_h = 400;
    fit_view_to_crop(v, crop);

    assert(v.zoom < old_zoom);

    UVParams uv = compute_uv(v);
    float u0, v0, u1, v1;
    uv_bounds(uv, u0, v0, u1, v1);
    assert((u1 - u0) >= crop.width() - 0.001f);
    assert((v1 - v0) >= crop.height() - 0.001f);
}

// Test: maximize then un-maximize tracks fit_zoom.
static void test_viewport_resize_maintains_fit() {
    ViewState v = make_view(1000, 800, 500, 400);
    v.reset();

    float orig_fit = v.fit_zoom;
    assert(std::fabs(v.zoom - orig_fit) < 0.001f);

    // Maximize
    bool was_at_fit = (std::fabs(v.zoom - v.fit_zoom) < 0.001f);
    v.win_w = 1000; v.win_h = 800;
    v.compute_fit();
    if (was_at_fit) v.reset();
    else { v.zoom = std::max(v.zoom, v.fit_zoom); v.clamp_pan(); }

    float maximized_fit = v.fit_zoom;
    assert(maximized_fit > orig_fit);
    assert(std::fabs(v.zoom - maximized_fit) < 0.001f);

    // Un-maximize
    was_at_fit = (std::fabs(v.zoom - v.fit_zoom) < 0.001f);
    v.win_w = 500; v.win_h = 400;
    v.compute_fit();
    if (was_at_fit) v.reset();
    else { v.zoom = std::max(v.zoom, v.fit_zoom); v.clamp_pan(); }

    assert(std::fabs(v.zoom - orig_fit) < 0.001f);
}

// Test: zoom_at must not shift the crop off-center.
static void test_crop_zoom_preserves_center() {
    ViewState v = make_view(5240, 3912, 600, 700);

    CropRect crop{0.05f, 0.1f, 0.95f, 0.45f};
    fit_view_to_crop(v, crop);

    float crop_cy = (crop.top + crop.bottom) * 0.5f * v.img_h;
    assert(std::fabs(v.pan_y - crop_cy) < 1.0f);

    float old_pan_y = v.pan_y;
    v.zoom_at(v.win_w * 0.5f, v.win_h * 0.5f, 1.5f);

    // Pan should stay at crop center (zooming at center shouldn't shift)
    assert(std::fabs(v.pan_y - old_pan_y) < 2.0f);
}

// Test: zoom out from zoomed-in crop view must return to centered crop.
static void test_crop_zoom_out_restores_center() {
    ViewState v = make_view(5240, 3912, 900, 800);

    CropRect crop{0.05f, 0.1f, 0.95f, 0.45f};
    fit_view_to_crop(v, crop);

    float orig_pan_x = v.pan_x;
    float orig_pan_y = v.pan_y;
    float orig_zoom = v.zoom;

    // Zoom in
    for (int i = 0; i < 5; ++i)
        v.zoom_at(v.win_w * 0.5f, v.win_h * 0.5f, 1.3f);

    // Zoom back out to fit
    for (int i = 0; i < 20; ++i)
        v.zoom_at(v.win_w * 0.5f, v.win_h * 0.5f, 1.0f / 1.3f);

    assert(std::fabs(v.zoom - orig_zoom) < 0.01f);
    assert(std::fabs(v.pan_x - orig_pan_x) < 2.0f);
    assert(std::fabs(v.pan_y - orig_pan_y) < 2.0f);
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
    RUN_TEST(test_crop_zoom_preserves_center);
    RUN_TEST(test_crop_zoom_out_restores_center);
    std::printf("All tests passed.\n");
    return 0;
}
