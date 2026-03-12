#pragma once

#if HAS_PREVIEW

namespace raw_mono {

struct SharedState;
struct ViewState;

// Draw the crop controls panel (aspect ratio, dimensions, reset).
void draw_crop_panel(SharedState& s, float slider_w, int img_w, int img_h);

// Draw the crop overlay (dim outside, border, grid, handles).
void draw_crop_overlay(SharedState& s, const ViewState& view);

// Hit-test the 8 crop handles. Returns handle index or -1.
// Edges: L=0, T=1, R=2, B=3. Corners: TL=4, TR=5, BR=6, BL=7.
int hit_test_crop_handle(const SharedState& s, const ViewState& view,
                         float mouse_x, float mouse_y);

// Check if a screen point is inside the crop rectangle.
bool point_inside_crop(const SharedState& s, const ViewState& view,
                       float mouse_x, float mouse_y);

// Apply ongoing drag to crop rect (called during mouse motion).
void apply_crop_drag(SharedState& s, const ViewState& view,
                     float mouse_x, float mouse_y);

} // namespace raw_mono

#endif // HAS_PREVIEW
