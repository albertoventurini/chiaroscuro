#include "preview_state.h"

#if HAS_PREVIEW

#include "imgui.h"

#include <cmath>
#include <cstdio>

namespace raw_mono {

void draw_mask_panel(SharedState& s)
{
    ImGui::Separator();
    ImGui::Text("Masks");

    // Create Mask button
    if (ImGui::Button("Create Mask")) {
        Mask m;
        int idx = static_cast<int>(s.masks.masks.size()) + 1;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "Mask %02d", idx);
        m.name = buf;
        s.masks.masks.push_back(std::move(m));
        s.masks.selected = static_cast<int>(s.masks.masks.size()) - 1;
        s.history.push(capture_snapshot(s),
                       s.masks.masks.back().name);
        s.sidecar_save_pending = true;
    }

    // Mask list
    for (int i = 0; i < static_cast<int>(s.masks.masks.size()); ++i) {
        auto& mask = s.masks.masks[i];
        ImGui::PushID(i);

        // Enable checkbox
        if (ImGui::Checkbox("##en", &mask.enabled)) {
            s.dirty = true;
            s.history.push(capture_snapshot(s),
                           mask.name);
            s.sidecar_save_pending = true;
        }
        ImGui::SameLine();

        // Selectable name — click to select, click again to deselect
        bool selected = (s.masks.selected == i);
        if (ImGui::Selectable(mask.name.c_str(), selected,
                              ImGuiSelectableFlags_None,
                              ImVec2(ImGui::GetContentRegionAvail().x - 25, 0))) {
            s.masks.selected = selected ? -1 : i;
        }

        // Delete button
        ImGui::SameLine();
        if (ImGui::SmallButton("X")) {
            if (s.masks.selected == i) s.masks.selected = -1;
            else if (s.masks.selected > i) s.masks.selected--;
            std::string deleted_name = s.masks.masks[i].name;
            s.masks.masks.erase(s.masks.masks.begin() + i);
            s.dirty = true;
            s.history.push(capture_snapshot(s), deleted_name);
            s.sidecar_save_pending = true;
            ImGui::PopID();
            break;  // list changed, stop iterating
        }

        ImGui::PopID();
    }

    // Selected mask controls
    if (s.masks.selected >= 0 && s.masks.selected < static_cast<int>(s.masks.masks.size())) {
        auto& mask = s.masks.masks[s.masks.selected];

        ImGui::Separator();

        // Add Shape button (always available)
        if (ImGui::Button("Add Shape")) {
            ImGui::OpenPopup("ShapeType");
            s.render_dirty = true;
        }
        if (ImGui::BeginPopup("ShapeType")) {
            if (ImGui::MenuItem("Linear Gradient")) {
                Shape shape;
                shape.type = ShapeType::LinearGradient;
                mask.shapes.push_back(shape);
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
            if (ImGui::MenuItem("Radial Gradient")) {
                Shape shape;
                shape.type = ShapeType::RadialGradient;
                mask.shapes.push_back(shape);
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
            ImGui::EndPopup();
        }

        // Combine mode (when 2+ shapes)
        if (mask.shapes.size() >= 2) {
            const char* combine_labels[] = { "Union", "Subtract", "Intersect" };
            int combine_idx = static_cast<int>(mask.combine);
            ImGui::SetNextItemWidth(100);
            if (ImGui::Combo("Combine", &combine_idx, combine_labels, 3)) {
                mask.combine = static_cast<CombineMode>(combine_idx);
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
        }

        // Per-shape list
        for (int si = 0; si < static_cast<int>(mask.shapes.size()); ++si) {
            ImGui::PushID(si + 1000);  // offset to avoid ID collision with mask list
            bool shape_selected = (mask.selected_shape == si);

            char label[32];
            if (mask.shapes[si].type == ShapeType::RadialGradient)
                std::snprintf(label, sizeof(label), "Radial %d", si + 1);
            else
                std::snprintf(label, sizeof(label), "Gradient %d", si + 1);

            if (ImGui::Selectable(label, shape_selected,
                                  ImGuiSelectableFlags_None,
                                  ImVec2(ImGui::GetContentRegionAvail().x - 25, 0))) {
                mask.selected_shape = shape_selected ? -1 : si;
                s.render_dirty = true;
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("X")) {
                mask.shapes.erase(mask.shapes.begin() + si);
                if (mask.selected_shape == si)
                    mask.selected_shape = -1;
                else if (mask.selected_shape > si)
                    mask.selected_shape--;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }

        // Invert / Show Overlay
        if (ImGui::Checkbox("Invert", &mask.inverted)) {
            mask.alpha_dirty = true;
            s.dirty = true;
            s.history.push(capture_snapshot(s), mask.name);
            s.sidecar_save_pending = true;
        }
        ImGui::SameLine();
        if (ImGui::Checkbox("Show Overlay", &mask.show_overlay))
            s.render_dirty = true;

        // Gradient geometry controls for selected shape
        if (mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())
            && mask.shapes[mask.selected_shape].type == ShapeType::LinearGradient) {
            auto& geo = mask.shapes[mask.selected_shape].linear_geo;

            ImGui::Text("Gradient (Alt+drag on image to set)");

            float slider_w = ImGui::GetContentRegionAvail().x
                           - ImGui::CalcTextSize("Feather").x
                           - ImGui::GetStyle().ItemInnerSpacing.x;

            std::string geo_ctrl = mask.name;

            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Start X", &geo.x0, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Start Y", &geo.y0, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("End X", &geo.x1, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("End Y", &geo.y1, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Feather", &geo.feather, 0.0f, 3.0f, "%.2f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
        }

        // Radial gradient geometry controls for selected shape
        if (mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())
            && mask.shapes[mask.selected_shape].type == ShapeType::RadialGradient) {
            auto& geo = mask.shapes[mask.selected_shape].radial_geo;

            ImGui::Text("Radial (Alt+drag on image to set)");

            float slider_w = ImGui::GetContentRegionAvail().x
                           - ImGui::CalcTextSize("Feather").x
                           - ImGui::GetStyle().ItemInnerSpacing.x;

            std::string geo_ctrl = mask.name;

            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Center X", &geo.cx, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Center Y", &geo.cy, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Radius", &geo.radius, 0.0f, 1.0f, "%.3f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Feather", &geo.feather, 0.0f, 3.0f, "%.2f")) {
                mask.alpha_dirty = true; s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = geo_ctrl;
            s.interacting |= ImGui::IsItemActive();
        }

        ImGui::Separator();
        ImGui::TextDisabled("Mask adjustments (deltas)");
    }
}

void draw_mask_overlays(SharedState& s, const ViewState& view)
{
    ImDrawList* draw_list = ImGui::GetForegroundDrawList();

    for (int i = 0; i < static_cast<int>(s.masks.masks.size()); ++i) {
        auto& mask = s.masks.masks[i];
        bool is_selected = (s.masks.selected == i);

        // Draw gradient guide lines for selected shape of selected mask
        if (is_selected && mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())
            && mask.shapes[mask.selected_shape].type == ShapeType::LinearGradient) {
            auto& geo = mask.shapes[mask.selected_shape].linear_geo;

            float sx0, sy0, sx1, sy1;
            image_norm_to_screen(view, geo.x0, geo.y0, sx0, sy0);
            image_norm_to_screen(view, geo.x1, geo.y1, sx1, sy1);

            // Gradient direction line
            draw_list->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                               IM_COL32(255, 200, 50, 200), 2.0f);

            // Start/end markers
            draw_list->AddCircleFilled(ImVec2(sx0, sy0), 5.0f,
                                       IM_COL32(255, 200, 50, 220));
            draw_list->AddCircleFilled(ImVec2(sx1, sy1), 5.0f,
                                       IM_COL32(255, 100, 50, 220));

            // Perpendicular lines at start/end (feather boundary indicators)
            float dx = sx1 - sx0, dy = sy1 - sy0;
            float len = std::sqrt(dx * dx + dy * dy);
            if (len > 1.0f) {
                float nx = -dy / len * 40.0f;
                float ny =  dx / len * 40.0f;

                // Start line
                draw_list->AddLine(ImVec2(sx0 - nx, sy0 - ny),
                                   ImVec2(sx0 + nx, sy0 + ny),
                                   IM_COL32(255, 200, 50, 120), 1.0f);
                // End line
                draw_list->AddLine(ImVec2(sx1 - nx, sy1 - ny),
                                   ImVec2(sx1 + nx, sy1 + ny),
                                   IM_COL32(255, 100, 50, 120), 1.0f);
            }
        }

        // Draw radial gradient guide for selected shape of selected mask
        if (is_selected && mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())
            && mask.shapes[mask.selected_shape].type == ShapeType::RadialGradient) {
            auto& geo = mask.shapes[mask.selected_shape].radial_geo;

            float scx, scy;
            image_norm_to_screen(view, geo.cx, geo.cy, scx, scy);

            // Compute pixel radius on screen
            float diag = std::sqrt(static_cast<float>(view.img_w) * view.img_w
                                 + static_cast<float>(view.img_h) * view.img_h);
            float pixel_radius = geo.radius * diag * view.zoom;

            // Center marker
            draw_list->AddCircleFilled(ImVec2(scx, scy), 5.0f,
                                       IM_COL32(255, 200, 50, 220));

            // Radius circle
            draw_list->AddCircle(ImVec2(scx, scy), pixel_radius,
                                 IM_COL32(255, 200, 50, 200), 0, 2.0f);

            // Feather boundary circle (outer edge of transition)
            float feather_radius = pixel_radius * (1.0f + geo.feather * 0.5f);
            draw_list->AddCircle(ImVec2(scx, scy), feather_radius,
                                 IM_COL32(255, 200, 50, 80), 0, 1.0f);
        }

        // Alpha overlay tint — render at a small fixed grid to keep
        // ImGui draw list lightweight (max ~10K rects regardless of image size).
        if (mask.show_overlay && !mask.shapes.empty()) {
            constexpr int OVERLAY_MAX = 100;  // max grid cells per axis
            int grid_w = std::min(OVERLAY_MAX, view.img_w);
            int grid_h = std::min(OVERLAY_MAX, view.img_h);

            // Generate combined alpha at the overlay grid resolution
            // Use a temporary Mask copy to avoid clobbering the cached alpha
            Mask overlay_mask = mask;
            overlay_mask.alpha.clear();
            overlay_mask.alpha_dirty = true;
            generate_mask_alpha(overlay_mask, grid_w, grid_h);
            const float* overlay_alpha = overlay_mask.alpha.data();

            float cell_nx = 1.0f / grid_w;
            float cell_ny = 1.0f / grid_h;

            for (int gy = 0; gy < grid_h; ++gy) {
                for (int gx = 0; gx < grid_w; ++gx) {
                    float a = overlay_alpha[gy * grid_w + gx];
                    if (a < 0.01f) continue;

                    float nx0 = gx * cell_nx;
                    float ny0 = gy * cell_ny;
                    float nx1 = (gx + 1) * cell_nx;
                    float ny1 = (gy + 1) * cell_ny;

                    float sx0, sy0, sx1, sy1;
                    image_norm_to_screen(view, nx0, ny0, sx0, sy0);
                    image_norm_to_screen(view, nx1, ny1, sx1, sy1);

                    uint8_t alpha_byte = static_cast<uint8_t>(a * 80);
                    draw_list->AddRectFilled(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                                             IM_COL32(255, 50, 50, alpha_byte));
                }
            }
        }
    }
}

} // namespace raw_mono

#endif // HAS_PREVIEW
