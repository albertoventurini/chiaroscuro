#include "preview_state.h"

#if HAS_PREVIEW

#include "imgui.h"

#include <cmath>
#include <cstdio>
#include <variant>

namespace raw_mono {

void draw_mask_panel(DrawState& s)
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
        s.mask_mode = true;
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
            if (s.masks.selected >= 0) s.mask_mode = true;
            s.render_dirty = true;
        }

        // Delete button
        ImGui::SameLine();
        if (ImGui::SmallButton("X")) {
            if (s.masks.selected == i) s.masks.selected = -1;
            else if (s.masks.selected > i) s.masks.selected--;
            std::string deleted_name = s.masks.masks[i].name;
            s.masks.masks.erase(s.masks.masks.begin() + i);
            if (s.masks.masks.empty()) s.mask_mode = false;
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
                mask.shapes.push_back(Shape{LinearGradientParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
            if (ImGui::MenuItem("Radial Gradient")) {
                mask.shapes.push_back(Shape{RadialGradientParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
            if (ImGui::MenuItem("Luminance Selection")) {
                mask.shapes.push_back(Shape{LuminanceSelectionParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.dirty = true;
                s.history.push(capture_snapshot(s), mask.name);
                s.sidecar_save_pending = true;
            }
            if (ImGui::MenuItem("Path")) {
                PathParams pp;
                pp.closed = false;
                mask.shapes.push_back(Shape{pp});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask.alpha_dirty = true;
                s.polygon_drawing = true;
                s.polygon_draw_shape = mask.selected_shape;
                // Don't push history yet — path is incomplete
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
            if (std::holds_alternative<RadialGradientParams>(mask.shapes[si].params))
                std::snprintf(label, sizeof(label), "Radial %d", si + 1);
            else if (std::holds_alternative<LuminanceSelectionParams>(mask.shapes[si].params))
                std::snprintf(label, sizeof(label), "Luminance %d", si + 1);
            else if (std::holds_alternative<PathParams>(mask.shapes[si].params))
                std::snprintf(label, sizeof(label), "Path %d", si + 1);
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

        // Feathering (guided filter — snaps mask edges to scene edges)
        {
            float slider_w = ImGui::GetContentRegionAvail().x
                           - ImGui::CalcTextSize("Feathering").x
                           - ImGui::GetStyle().ItemInnerSpacing.x;
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Feathering", &mask.feathering, 0.0f, 100.0f, "%.1f px")) {
                mask.alpha_dirty = true;
                s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = mask.name;
            s.interacting |= ImGui::IsItemActive();
        }

        // Spatial blur (Gaussian — gentle smoothing)
        {
            float slider_w = ImGui::GetContentRegionAvail().x
                           - ImGui::CalcTextSize("Blur").x
                           - ImGui::GetStyle().ItemInnerSpacing.x;
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderFloat("Blur", &mask.blur, 0.0f, 30.0f, "%.1f px")) {
                mask.alpha_dirty = true;
                s.dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = mask.name;
            s.interacting |= ImGui::IsItemActive();
        }

        // Shape-specific controls for selected shape
        if (mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())) {
            auto& shape = mask.shapes[mask.selected_shape];
            std::string shape_ctrl = mask.name;

            if (auto* geo = std::get_if<LinearGradientParams>(&shape.params)) {
                ImGui::Text("Gradient (Alt+drag on image to set)");

                float slider_w = ImGui::GetContentRegionAvail().x
                               - ImGui::CalcTextSize("Falloff").x
                               - ImGui::GetStyle().ItemInnerSpacing.x;

                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Start X", &geo->x0, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Start Y", &geo->y0, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("End X", &geo->x1, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("End Y", &geo->y1, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Falloff", &geo->feather, 0.0f, 3.0f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
            }

            if (auto* geo = std::get_if<RadialGradientParams>(&shape.params)) {
                ImGui::Text("Radial (Alt+drag on image to set)");

                float slider_w = ImGui::GetContentRegionAvail().x
                               - ImGui::CalcTextSize("Falloff").x
                               - ImGui::GetStyle().ItemInnerSpacing.x;

                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Center X", &geo->cx, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Center Y", &geo->cy, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Radius", &geo->radius, 0.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Falloff", &geo->feather, 0.0f, 3.0f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
            }

            if (auto* lum = std::get_if<LuminanceSelectionParams>(&shape.params)) {
                ImGui::Text("Luminance (Alt+click to sample)");
                ImGui::TextDisabled("Target: %.4f", lum->target);

                float slider_w = ImGui::GetContentRegionAvail().x
                               - ImGui::CalcTextSize("Falloff EV").x
                               - ImGui::GetStyle().ItemInnerSpacing.x;

                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Range EV", &lum->range_ev, 0.0f, 5.0f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                ImGui::SetNextItemWidth(slider_w);
                if (ImGui::SliderFloat("Falloff EV", &lum->feather_ev, 0.0f, 3.0f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
            }

            if (auto* path = std::get_if<PathParams>(&shape.params)) {
                if (s.polygon_drawing) {
                    ImGui::Text("Alt+click to place vertices");
                    ImGui::TextDisabled("%d vertices placed", static_cast<int>(path->vertices.size()));
                    ImGui::TextDisabled("Click near first vertex or double-click to close");
                } else {
                    ImGui::Text("Path (%d vertices)", static_cast<int>(path->vertices.size()));
                    ImGui::TextDisabled("Alt+click: drag vertex / insert point");
                    ImGui::TextDisabled("Ctrl+Alt+click: toggle sharp/smooth");
                }
            }
        }

        ImGui::Separator();
        ImGui::TextDisabled("Mask adjustments (deltas)");
    }
}

void draw_mask_overlays(DrawState& s, const ViewState& view,
                        const MonoImage* scene, bool gpu_chain_active)
{
    ImDrawList* draw_list = ImGui::GetForegroundDrawList();
    float vp_ox = s.viewport.x, vp_oy = s.viewport.y;

    for (int i = 0; i < static_cast<int>(s.masks.masks.size()); ++i) {
        auto& mask = s.masks.masks[i];
        bool is_selected = (s.masks.selected == i);

        // Draw guide lines/markers for selected shape of selected mask
        if (is_selected && mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())) {
            auto& shape = mask.shapes[mask.selected_shape];

            if (auto* geo = std::get_if<LinearGradientParams>(&shape.params)) {
                float sx0, sy0, sx1, sy1;
                image_norm_to_screen(view, geo->x0, geo->y0, sx0, sy0);
                image_norm_to_screen(view, geo->x1, geo->y1, sx1, sy1);
                sx0 += vp_ox; sy0 += vp_oy; sx1 += vp_ox; sy1 += vp_oy;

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

                    draw_list->AddLine(ImVec2(sx0 - nx, sy0 - ny),
                                       ImVec2(sx0 + nx, sy0 + ny),
                                       IM_COL32(255, 200, 50, 120), 1.0f);
                    draw_list->AddLine(ImVec2(sx1 - nx, sy1 - ny),
                                       ImVec2(sx1 + nx, sy1 + ny),
                                       IM_COL32(255, 100, 50, 120), 1.0f);
                }
            }

            if (auto* geo = std::get_if<RadialGradientParams>(&shape.params)) {
                float scx, scy;
                image_norm_to_screen(view, geo->cx, geo->cy, scx, scy);
                scx += vp_ox; scy += vp_oy;

                float diag = std::sqrt(static_cast<float>(view.img_w) * view.img_w
                                     + static_cast<float>(view.img_h) * view.img_h);
                float pixel_radius = geo->radius * diag * view.zoom;

                draw_list->AddCircleFilled(ImVec2(scx, scy), 5.0f,
                                           IM_COL32(255, 200, 50, 220));
                draw_list->AddCircle(ImVec2(scx, scy), pixel_radius,
                                     IM_COL32(255, 200, 50, 200), 0, 2.0f);

                float feather_radius = pixel_radius * (1.0f + geo->feather * 0.5f);
                draw_list->AddCircle(ImVec2(scx, scy), feather_radius,
                                     IM_COL32(255, 200, 50, 80), 0, 1.0f);
            }

            if (auto* lum = std::get_if<LuminanceSelectionParams>(&shape.params)) {
                float scx, scy;
                image_norm_to_screen(view, lum->sample_x, lum->sample_y, scx, scy);
                scx += vp_ox; scy += vp_oy;

                float arm = 8.0f;
                draw_list->AddLine(ImVec2(scx - arm, scy), ImVec2(scx + arm, scy),
                                   IM_COL32(255, 200, 50, 220), 2.0f);
                draw_list->AddLine(ImVec2(scx, scy - arm), ImVec2(scx, scy + arm),
                                   IM_COL32(255, 200, 50, 220), 2.0f);
            }

            if (auto* path = std::get_if<PathParams>(&shape.params)) {
                auto& verts = path->vertices;
                int nv = static_cast<int>(verts.size());

                if (nv >= 2) {
                    // Tessellate and draw the curve
                    if (path->closed && nv >= 3) {
                        auto poly = tessellate_path(*path, view.img_w, view.img_h);
                        int np = static_cast<int>(poly.size());
                        for (int pi = 0; pi < np; ++pi) {
                            int pj = (pi + 1) % np;
                            float sx0, sy0, sx1, sy1;
                            float nx0 = poly[pi].first / view.img_w;
                            float ny0 = poly[pi].second / view.img_h;
                            float nx1 = poly[pj].first / view.img_w;
                            float ny1 = poly[pj].second / view.img_h;
                            image_norm_to_screen(view, nx0, ny0, sx0, sy0);
                            image_norm_to_screen(view, nx1, ny1, sx1, sy1);
                            sx0 += vp_ox; sy0 += vp_oy;
                            sx1 += vp_ox; sy1 += vp_oy;
                            draw_list->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                                               IM_COL32(255, 200, 50, 200), 2.0f);
                        }
                    } else {
                        // Drawing phase: draw segments between placed vertices
                        for (int vi = 0; vi < nv - 1; ++vi) {
                            float sx0, sy0, sx1, sy1;
                            image_norm_to_screen(view, verts[vi].x, verts[vi].y, sx0, sy0);
                            image_norm_to_screen(view, verts[vi+1].x, verts[vi+1].y, sx1, sy1);
                            sx0 += vp_ox; sy0 += vp_oy;
                            sx1 += vp_ox; sy1 += vp_oy;
                            draw_list->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                                               IM_COL32(255, 200, 50, 200), 2.0f);
                        }
                        // Rubber-band line from last vertex to mouse
                        if (s.polygon_drawing) {
                            ImVec2 mpos = ImGui::GetMousePos();
                            float slx, sly;
                            image_norm_to_screen(view, verts[nv-1].x, verts[nv-1].y, slx, sly);
                            slx += vp_ox; sly += vp_oy;
                            draw_list->AddLine(ImVec2(slx, sly), mpos,
                                               IM_COL32(255, 200, 50, 120), 1.5f);
                        }
                    }
                }

                // Draw vertices
                for (int vi = 0; vi < nv; ++vi) {
                    float svx, svy;
                    image_norm_to_screen(view, verts[vi].x, verts[vi].y, svx, svy);
                    svx += vp_ox; svy += vp_oy;

                    ImU32 col = IM_COL32(255, 200, 50, 220);
                    // Highlight first vertex green during drawing
                    if (s.polygon_drawing && vi == 0 && nv >= 3)
                        col = IM_COL32(50, 255, 50, 220);

                    if (verts[vi].sharp) {
                        // Draw square for sharp vertices
                        float half = 4.0f;
                        draw_list->AddRectFilled(
                            ImVec2(svx - half, svy - half),
                            ImVec2(svx + half, svy + half), col);
                    } else {
                        draw_list->AddCircleFilled(ImVec2(svx, svy), 5.0f, col);
                    }
                }
            }
        }

        // Alpha overlay tint — GPU handles it pixel-perfect when active;
        // ImGui grid fallback for CPU path only.
        if (mask.show_overlay && !mask.shapes.empty() && !gpu_chain_active) {
            constexpr int OVERLAY_MAX = 100;  // max grid cells per axis
            int grid_w = std::min(OVERLAY_MAX, view.img_w);
            int grid_h = std::min(OVERLAY_MAX, view.img_h);

            // Generate combined alpha at the overlay grid resolution
            // Use a temporary Mask copy to avoid clobbering the cached alpha
            Mask overlay_mask = mask;
            overlay_mask.alpha.clear();
            overlay_mask.alpha_dirty = true;
            if (scene) {
                SceneRef ref{scene->data.data(), scene->width, scene->height,
                             scene->white_level};
                generate_mask_alpha(overlay_mask, grid_w, grid_h, &ref);
            } else {
                generate_mask_alpha(overlay_mask, grid_w, grid_h);
            }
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
                    sx0 += vp_ox; sy0 += vp_oy; sx1 += vp_ox; sy1 += vp_oy;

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
