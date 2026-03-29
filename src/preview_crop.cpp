#include "preview_crop.h"

#if HAS_PREVIEW

#include "preview_state.h"
#include "preview_custom_widgets.h"
#include "raw_mono/geometry.h"
#include "imgui.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

static constexpr float MIN_CROP_SIZE = 0.02f; // minimum normalised crop dimension

// Map screen-space handle IDs to texture-space handle IDs based on EXIF orientation.
// Handle IDs: edges L=0, T=1, R=2, B=3; corners TL=4, TR=5, BR=6, BL=7.
// For orientation 1, screen and texture IDs are identical.
// For rotated orientations, the screen edges/corners map to different texture edges/corners.
static int screen_edge_to_tex_edge(int screen_edge, int orientation) {
    // Orientation 3 (180°): L↔R, T↔B, TL↔BR, TR↔BL
    static const int remap_3[8] = {2, 3, 0, 1, 6, 7, 4, 5};
    // Orientation 6 (90° CW): L→B, T→L, R→T, B→R, TL→BL, TR→TL, BR→TR, BL→BR
    static const int remap_6[8] = {3, 0, 1, 2, 7, 4, 5, 6};
    // Orientation 8 (90° CCW): L→T, T→R, R→B, B→L, TL→TR, TR→BR, BR→BL, BL→TL
    static const int remap_8[8] = {1, 2, 3, 0, 5, 6, 7, 4};

    switch (orientation) {
    case 3:  return remap_3[screen_edge];
    case 6:  return remap_6[screen_edge];
    case 8:  return remap_8[screen_edge];
    default: return screen_edge;
    }
}

static const char* aspect_labels[] = {
    "Free", "Original", "1:1", "4:3", "3:2", "16:9"
};
static constexpr int NUM_ASPECTS = 6;

// Aspect ratio values (width/height). 0 = free.
static float aspect_ratio(int selection, int img_w, int img_h) {
    switch (selection) {
    case 1: return static_cast<float>(img_w) / std::max(img_h, 1);
    case 2: return 1.0f;
    case 3: return 4.0f / 3.0f;
    case 4: return 3.0f / 2.0f;
    case 5: return 16.0f / 9.0f;
    default: return 0.0f; // free
    }
}

void draw_crop_panel(DrawState& s, float slider_w, int img_w, int img_h)
{
    ImGui::Text("Crop");
    ImGui::Separator();

    // Aspect ratio selector
    ImGui::Text("Aspect Ratio");
    if (ImGui::BeginCombo("##crop_aspect", aspect_labels[s.dp.user.crop_aspect])) {
        s.render_dirty = true;
        for (int i = 0; i < NUM_ASPECTS; ++i) {
            bool selected = (s.dp.user.crop_aspect == i);
            if (ImGui::Selectable(aspect_labels[i], selected)) {
                if (s.dp.user.crop_aspect != i) {
                    s.dp.user.crop_aspect = i;
                    // Enforce aspect on current crop
                    float ar = aspect_ratio(i, img_w, img_h);
                    if (ar > 0.0f) {
                        auto& c = s.dp.user.crop;
                        float cw = c.width();
                        float ch = c.height();
                        // Use image pixel dimensions for correct aspect
                        float current_ar = (cw * img_w) / std::max(ch * img_h, 1e-6f);
                        float cx = (c.left + c.right) * 0.5f;
                        float cy = (c.top + c.bottom) * 0.5f;
                        if (current_ar > ar) {
                            // Too wide, shrink width
                            float new_cw = ch * img_h * ar / img_w;
                            c.left  = std::max(cx - new_cw * 0.5f, 0.0f);
                            c.right = std::min(cx + new_cw * 0.5f, 1.0f);
                        } else {
                            // Too tall, shrink height
                            float new_ch = cw * img_w / (ar * img_h);
                            c.top    = std::max(cy - new_ch * 0.5f, 0.0f);
                            c.bottom = std::min(cy + new_ch * 0.5f, 1.0f);
                        }
                    }
                    s.render_dirty = true;
                    s.history.push(capture_snapshot(s), "Crop Aspect");
                    s.sidecar_save_pending = true;
                }
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }

    // Crop dimensions readout
    auto& c = s.dp.user.crop;
    int cx0 = static_cast<int>(c.left * img_w);
    int cy0 = static_cast<int>(c.top * img_h);
    int cx1 = static_cast<int>(c.right * img_w);
    int cy1 = static_cast<int>(c.bottom * img_h);
    ImGui::Text("Size: %d x %d px", cx1 - cx0, cy1 - cy0);
    ImGui::Text("Origin: %d, %d", cx0, cy0);

    ImGui::Spacing();
    if (ImGui::Button("Reset Crop")) {
        s.dp.user.crop = CropRect{};
        s.dp.user.crop_aspect = 0;
        s.render_dirty = true;
        s.history.push(capture_snapshot(s), "Crop Reset");
        s.sidecar_save_pending = true;
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Text("Straighten");
    ImGui::Spacing();

    if (StyledSlider("Rotation##crop", &s.dp.user.geometry.rotation,
                     -45.0f, 45.0f, 0.0f, "%.2f\xc2\xb0",
                     "Rotate the image to align the horizon.")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Rotation";

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Text("Perspective");
    ImGui::Spacing();

    if (StyledSlider("Vertical##persp", &s.dp.user.geometry.perspective_v,
                     -100.0f, 100.0f, 0.0f, "%.0f",
                     "Correct converging vertical lines (e.g. looking up at buildings).")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Perspective V";

    if (StyledSlider("Horizontal##persp", &s.dp.user.geometry.perspective_h,
                     -100.0f, 100.0f, 0.0f, "%.0f",
                     "Correct converging horizontal lines (e.g. shooting a wall at an angle).")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Perspective H";
}

void draw_crop_overlay(DrawState& s, const ViewState& view)
{
    auto& c = s.dp.user.crop;
    ImDrawList* dl = ImGui::GetForegroundDrawList();

    // Clip all drawing to viewport bounds (prevent overflow into panels)
    dl->PushClipRect(ImVec2(s.viewport.x, s.viewport.y),
                     ImVec2(s.viewport.x + s.viewport.w,
                            s.viewport.y + s.viewport.h),
                     true);

    // Convert crop corners to screen coordinates
    float sx0, sy0, sx1, sy1;
    image_norm_to_screen(view, c.left, c.top, sx0, sy0);
    image_norm_to_screen(view, c.right, c.bottom, sx1, sy1);

    // Offset by viewport position
    sx0 += s.viewport.x;
    sy0 += s.viewport.y;
    sx1 += s.viewport.x;
    sy1 += s.viewport.y;

    // Image corners in screen space (for dimming)
    float ix0, iy0, ix1, iy1;
    image_norm_to_screen(view, 0.0f, 0.0f, ix0, iy0);
    image_norm_to_screen(view, 1.0f, 1.0f, ix1, iy1);
    ix0 += s.viewport.x; iy0 += s.viewport.y;
    ix1 += s.viewport.x; iy1 += s.viewport.y;

    ImU32 dim_col = IM_COL32(0, 0, 0, 140);

    // 4 dimming rectangles outside crop
    // Top
    dl->AddRectFilled(ImVec2(ix0, iy0), ImVec2(ix1, sy0), dim_col);
    // Bottom
    dl->AddRectFilled(ImVec2(ix0, sy1), ImVec2(ix1, iy1), dim_col);
    // Left
    dl->AddRectFilled(ImVec2(ix0, sy0), ImVec2(sx0, sy1), dim_col);
    // Right
    dl->AddRectFilled(ImVec2(sx1, sy0), ImVec2(ix1, sy1), dim_col);

    // Crop rectangle border
    ImU32 border_col = IM_COL32(255, 255, 255, 220);
    dl->AddRect(ImVec2(sx0, sy0), ImVec2(sx1, sy1), border_col, 0.0f, 0, 1.5f);

    // Rule-of-thirds grid
    ImU32 grid_col = IM_COL32(255, 255, 255, 80);
    float third_x1 = sx0 + (sx1 - sx0) / 3.0f;
    float third_x2 = sx0 + (sx1 - sx0) * 2.0f / 3.0f;
    float third_y1 = sy0 + (sy1 - sy0) / 3.0f;
    float third_y2 = sy0 + (sy1 - sy0) * 2.0f / 3.0f;
    dl->AddLine(ImVec2(third_x1, sy0), ImVec2(third_x1, sy1), grid_col);
    dl->AddLine(ImVec2(third_x2, sy0), ImVec2(third_x2, sy1), grid_col);
    dl->AddLine(ImVec2(sx0, third_y1), ImVec2(sx1, third_y1), grid_col);
    dl->AddLine(ImVec2(sx0, third_y2), ImVec2(sx1, third_y2), grid_col);

    // Handle squares at corners + edge midpoints
    float hs = 5.0f; // half-size of handle
    ImU32 handle_col = IM_COL32(255, 255, 255, 255);
    float mx = (sx0 + sx1) * 0.5f;
    float my = (sy0 + sy1) * 0.5f;

    auto draw_handle = [&](float x, float y) {
        dl->AddRectFilled(ImVec2(x - hs, y - hs), ImVec2(x + hs, y + hs), handle_col);
    };

    // Corners: TL, TR, BR, BL
    draw_handle(sx0, sy0);
    draw_handle(sx1, sy0);
    draw_handle(sx1, sy1);
    draw_handle(sx0, sy1);
    // Edge midpoints: T, R, B, L
    draw_handle(mx, sy0);
    draw_handle(sx1, my);
    draw_handle(mx, sy1);
    draw_handle(sx0, my);

    dl->PopClipRect();
}

int hit_test_crop_handle(const DrawState& s, const ViewState& view,
                         float mouse_x, float mouse_y)
{
    auto& c = s.dp.user.crop;
    float sx0, sy0, sx1, sy1;
    image_norm_to_screen(view, c.left, c.top, sx0, sy0);
    image_norm_to_screen(view, c.right, c.bottom, sx1, sy1);
    sx0 += s.viewport.x; sy0 += s.viewport.y;
    sx1 += s.viewport.x; sy1 += s.viewport.y;

    // Normalize to screen order so IDs match visual positions.
    // For rotated images, (sx0,sy0) and (sx1,sy1) may be flipped.
    float sl = std::min(sx0, sx1), sr = std::max(sx0, sx1);
    float st = std::min(sy0, sy1), sb = std::max(sy0, sy1);
    float mx = (sl + sr) * 0.5f;
    float my = (st + sb) * 0.5f;

    // 8 handles with SCREEN-SPACE IDs:
    // Edges: L=0, T=1, R=2, B=3. Corners: TL=4, TR=5, BR=6, BL=7.
    struct Handle { float x, y; int id; };
    Handle handles[] = {
        {sl, st, 4}, {sr, st, 5}, {sr, sb, 6}, {sl, sb, 7}, // corners
        {sl, my, 0}, {mx, st, 1}, {sr, my, 2}, {mx, sb, 3},     // edges
    };

    float radius = 10.0f; // hit-test radius in screen pixels
    for (auto& h : handles) {
        float dx = mouse_x - h.x;
        float dy = mouse_y - h.y;
        if (dx * dx + dy * dy <= radius * radius)
            return h.id;
    }
    return -1;
}

bool point_inside_crop(const DrawState& s, const ViewState& view,
                       float mouse_x, float mouse_y)
{
    auto& c = s.dp.user.crop;
    float sx0, sy0, sx1, sy1;
    image_norm_to_screen(view, c.left, c.top, sx0, sy0);
    image_norm_to_screen(view, c.right, c.bottom, sx1, sy1);
    sx0 += s.viewport.x; sy0 += s.viewport.y;
    sx1 += s.viewport.x; sy1 += s.viewport.y;
    // Normalize for rotated images where coordinates may be flipped
    float sl = std::min(sx0, sx1), sr = std::max(sx0, sx1);
    float st = std::min(sy0, sy1), sb = std::max(sy0, sy1);
    return mouse_x >= sl && mouse_x <= sr && mouse_y >= st && mouse_y <= sb;
}

void apply_crop_drag(DrawState& s, const ViewState& view,
                     float mouse_x, float mouse_y)
{
    // Convert mouse position to normalised image coordinates
    float nx, ny;
    // Use raw viewport-relative position
    float rel_x = mouse_x - s.viewport.x;
    float rel_y = mouse_y - s.viewport.y;

    // For edge/corner drags, compute normalised position
    int col, row;
    screen_to_image_pixel(view, rel_x, rel_y, col, row);
    nx = static_cast<float>(col) / view.img_w;
    ny = static_cast<float>(row) / view.img_h;

    auto& c = s.dp.user.crop;
    int img_w = view.img_w;
    int img_h = view.img_h;

    if (s.crop_drag_interior) {
        // Translate whole crop
        float delta_nx = nx - (s.crop_drag_start_mx);
        float delta_ny = ny - (s.crop_drag_start_my);

        float w = s.crop_drag_start.width();
        float h = s.crop_drag_start.height();

        float new_left = s.crop_drag_start.left + delta_nx;
        float new_top  = s.crop_drag_start.top  + delta_ny;

        // Clamp to image bounds
        new_left = std::clamp(new_left, 0.0f, 1.0f - w);
        new_top  = std::clamp(new_top,  0.0f, 1.0f - h);

        c.left   = new_left;
        c.top    = new_top;
        c.right  = new_left + w;
        c.bottom = new_top + h;
    } else if (s.crop_drag_edge >= 0) {
        // crop_drag_edge is a screen-space ID; remap to texture-space
        int edge = screen_edge_to_tex_edge(s.crop_drag_edge, view.orientation);
        float ar = aspect_ratio(s.dp.user.crop_aspect, img_w, img_h);

        // Start from the drag-start state
        c = s.crop_drag_start;

        switch (edge) {
        case 0: // Left edge
            c.left = std::clamp(nx, 0.0f, c.right - MIN_CROP_SIZE);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                float cy = (c.top + c.bottom) * 0.5f;
                c.top    = std::max(cy - new_h * 0.5f, 0.0f);
                c.bottom = std::min(cy + new_h * 0.5f, 1.0f);
            }
            break;
        case 1: // Top edge
            c.top = std::clamp(ny, 0.0f, c.bottom - MIN_CROP_SIZE);
            if (ar > 0.0f) {
                float new_w = (c.height() * img_h * ar) / img_w;
                float cx = (c.left + c.right) * 0.5f;
                c.left  = std::max(cx - new_w * 0.5f, 0.0f);
                c.right = std::min(cx + new_w * 0.5f, 1.0f);
            }
            break;
        case 2: // Right edge
            c.right = std::clamp(nx, c.left + MIN_CROP_SIZE, 1.0f);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                float cy = (c.top + c.bottom) * 0.5f;
                c.top    = std::max(cy - new_h * 0.5f, 0.0f);
                c.bottom = std::min(cy + new_h * 0.5f, 1.0f);
            }
            break;
        case 3: // Bottom edge
            c.bottom = std::clamp(ny, c.top + MIN_CROP_SIZE, 1.0f);
            if (ar > 0.0f) {
                float new_w = (c.height() * img_h * ar) / img_w;
                float cx = (c.left + c.right) * 0.5f;
                c.left  = std::max(cx - new_w * 0.5f, 0.0f);
                c.right = std::min(cx + new_w * 0.5f, 1.0f);
            }
            break;
        case 4: // TL corner
            c.left = std::clamp(nx, 0.0f, c.right - MIN_CROP_SIZE);
            c.top  = std::clamp(ny, 0.0f, c.bottom - MIN_CROP_SIZE);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                c.top = std::max(c.bottom - new_h, 0.0f);
            }
            break;
        case 5: // TR corner
            c.right = std::clamp(nx, c.left + MIN_CROP_SIZE, 1.0f);
            c.top   = std::clamp(ny, 0.0f, c.bottom - MIN_CROP_SIZE);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                c.top = std::max(c.bottom - new_h, 0.0f);
            }
            break;
        case 6: // BR corner
            c.right  = std::clamp(nx, c.left + MIN_CROP_SIZE, 1.0f);
            c.bottom = std::clamp(ny, c.top + MIN_CROP_SIZE, 1.0f);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                c.bottom = std::min(c.top + new_h, 1.0f);
            }
            break;
        case 7: // BL corner
            c.left   = std::clamp(nx, 0.0f, c.right - MIN_CROP_SIZE);
            c.bottom = std::clamp(ny, c.top + MIN_CROP_SIZE, 1.0f);
            if (ar > 0.0f) {
                float new_h = (c.width() * img_w) / (ar * img_h);
                c.bottom = std::min(c.top + new_h, 1.0f);
            }
            break;
        }
    }

    s.render_dirty = true;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
