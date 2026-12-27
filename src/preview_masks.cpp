#include "preview_state.h"
#include "preview_custom_widgets.h"

#if HAS_PREVIEW

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <variant>

namespace raw_mono {

// --- Brush tool ---

static Mask* selected_mask(DrawState& s)
{
    const int i = s.masks.selected;
    return i >= 0 && i < static_cast<int>(s.masks.masks.size())
        ? &s.masks.masks[i] : nullptr;
}

BrushParams* active_brush(DrawState& s)
{
    Mask* mask = selected_mask(s);
    if (!mask || !s.mask_mode || s.crop_mode) return nullptr;
    const int si = mask->selected_shape;
    if (si < 0 || si >= static_cast<int>(mask->shapes.size())) return nullptr;
    return std::get_if<BrushParams>(&mask->shapes[si].params);
}

static BrushPoint brush_point(const ViewState& view, float mx, float my)
{
    float x, y;
    screen_to_image_point(view, mx, my, x, y);
    return {x / view.img_w, y / view.img_h};
}

static void brush_changed(DrawState& s)
{
    selected_mask(s)->alpha_dirty = true;
    s.dirty = true;
}

void brush_begin(DrawState& s, const ViewState& view, float mx, float my, bool erase)
{
    BrushParams* brush = active_brush(s);
    if (!brush) return;
    auto stroke = std::make_shared<BrushStroke>();
    stroke->points.push_back(brush_point(view, mx, my));
    stroke->size = s.brush_size;
    stroke->softness = s.brush_softness;
    stroke->strength = s.brush_strength;
    stroke->erase = erase;
    brush->strokes.push_back(std::move(stroke));
    s.brush_painting = true;
    brush_changed(s);
}

void brush_extend(DrawState& s, const ViewState& view, float mx, float my)
{
    BrushParams* brush = active_brush(s);
    if (!s.brush_painting || !brush || brush->strokes.empty()) return;
    const BrushPoint p = brush_point(view, mx, my);
    const BrushPoint& last = brush->strokes.back()->points.back();
    const float dx = (p.x - last.x) * view.img_w * view.zoom;
    const float dy = (p.y - last.y) * view.img_h * view.zoom;
    if (dx * dx + dy * dy < 1.0f) return;  // less than a screen pixel
    // Strokes may be shared, so replace this one instead of changing it
    auto longer = std::make_shared<BrushStroke>(*brush->strokes.back());
    longer->points.push_back(p);
    brush->strokes.back() = std::move(longer);
    brush_changed(s);
}

void brush_finish(DrawState& s, const ViewState& view)
{
    BrushParams* brush = active_brush(s);
    if (!s.brush_painting) return;
    s.brush_painting = false;
    if (!brush || brush->strokes.empty()) return;
    // Half a screen pixel: a difference that was not visible while painting
    auto done = std::make_shared<BrushStroke>(*brush->strokes.back());
    done->points = simplify_stroke(done->points, view.img_w, view.img_h,
                                   0.5f / view.zoom);
    const bool erase = done->erase;
    brush->strokes.back() = std::move(done);
    brush_changed(s);
    s.history.push_step(capture_snapshot(s), selected_mask(s)->name
                        + (erase ? ": erase " : ": stroke ")
                        + std::to_string(brush->strokes.size()));
    s.sidecar_save_pending = true;
}

void brush_cancel(DrawState& s)
{
    BrushParams* brush = active_brush(s);
    if (s.brush_painting && brush && !brush->strokes.empty()) {
        brush->strokes.pop_back();
        brush_changed(s);
    }
    s.brush_painting = false;
}

// A change of a mask's structure: always an undo step of its own.
static void mask_step(DrawState& s, Mask& mask)
{
    mask.alpha_dirty = true;
    s.dirty = true;
    s.history.push_step(capture_snapshot(s), mask.name);
    s.sidecar_save_pending = true;
}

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
        s.history.push_step(capture_snapshot(s),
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
            s.history.push_step(capture_snapshot(s), deleted_name);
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
                mask_step(s, mask);
            }
            if (ImGui::MenuItem("Radial Gradient")) {
                mask.shapes.push_back(Shape{RadialGradientParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask_step(s, mask);
            }
            if (ImGui::MenuItem("Luminance Selection")) {
                mask.shapes.push_back(Shape{LuminanceSelectionParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                mask_step(s, mask);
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
            if (ImGui::MenuItem("Brush")) {
                mask.shapes.push_back(Shape{BrushParams{}});
                mask.selected_shape = static_cast<int>(mask.shapes.size()) - 1;
                // Without adjustments, strokes would leave no trace on screen
                if (mask.adjustments.is_zero()) mask.show_overlay = true;
                mask_step(s, mask);
            }
            ImGui::EndPopup();
        }

        // Shape list, applied from top to bottom.  Every shape but the first
        // has a mode: how it acts on the result of the shapes above it.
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
            else if (std::holds_alternative<BrushParams>(mask.shapes[si].params))
                std::snprintf(label, sizeof(label), "Brush %d", si + 1);
            else
                std::snprintf(label, sizeof(label), "Gradient %d", si + 1);

            const float mode_w = si > 0 ? 95.0f : 0.0f;
            if (ImGui::Selectable(label, shape_selected,
                                  ImGuiSelectableFlags_None,
                                  ImVec2(ImGui::GetContentRegionAvail().x - 25 - mode_w, 0))) {
                mask.selected_shape = shape_selected ? -1 : si;
                s.render_dirty = true;
            }
            if (si > 0) {
                const char* modes[] = { "Add", "Subtract", "Intersect" };
                int mode = static_cast<int>(mask.shapes[si].combine);
                ImGui::SameLine();
                ImGui::SetNextItemWidth(mode_w - 8.0f);
                if (ImGui::Combo("##mode", &mode, modes, 3)) {
                    mask.shapes[si].combine = static_cast<CombineMode>(mode);
                    mask_step(s, mask);
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("How this shape acts on the shapes above it.\n"
                                      "Intersect keeps only what lies inside this shape.");
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("X")) {
                mask.shapes.erase(mask.shapes.begin() + si);
                if (mask.selected_shape == si)
                    mask.selected_shape = -1;
                else if (mask.selected_shape > si)
                    mask.selected_shape--;
                mask_step(s, mask);
                ImGui::PopID();
                break;
            }
            ImGui::PopID();
        }

        // Invert / Show Overlay
        if (ImGui::Checkbox("Invert Mask", &mask.inverted))
            mask_step(s, mask);
        ImGui::SameLine();
        if (ImGui::Checkbox("Show Overlay", &mask.show_overlay))
            s.render_dirty = true;

        // Both are in pixels of the full image, whatever the zoom. The upper
        // limits are a judgement call: about 6 % and 2 % of a 5000 px width.
        // Feathering (guided filter — snaps mask edges to scene edges)
        if (StyledSlider("Feathering", &mask.feathering, 0.0f, 300.0f, 0.0f, "%.1f px")) {
            mask.alpha_dirty = true;
            s.dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = mask.name;
        s.interacting |= ImGui::IsItemActive();

        // Spatial blur (Gaussian — gentle smoothing)
        if (StyledSlider("Blur", &mask.blur, 0.0f, 100.0f, 0.0f, "%.1f px")) {
            mask.alpha_dirty = true;
            s.dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = mask.name;
        s.interacting |= ImGui::IsItemActive();

        // Shape-specific controls for selected shape
        if (mask.selected_shape >= 0
            && mask.selected_shape < static_cast<int>(mask.shapes.size())) {
            auto& shape = mask.shapes[mask.selected_shape];
            std::string shape_ctrl = mask.name;

            if (mask.shapes.size() >= 2
                && ImGui::Checkbox("Invert Shape", &shape.inverted))
                mask_step(s, mask);

            if (auto* brush = std::get_if<BrushParams>(&shape.params)) {
                ImGui::Text("Brush, strokes: %d", static_cast<int>(brush->strokes.size()));
                int erase = s.brush_erase ? 1 : 0;
                ImGui::RadioButton("Paint", &erase, 0);
                ImGui::SameLine();
                ImGui::RadioButton("Erase", &erase, 1);
                s.brush_erase = erase == 1;

                // Settings of the next stroke, not an edit: no history
                float size_pct = s.brush_size * 100.0f;
                if (StyledSlider("Size", &size_pct, BRUSH_SIZE_MIN * 100.0f,
                                 BRUSH_SIZE_MAX * 100.0f, 5.0f, "%.1f %%",
                                 "Radius, as a part of the photo's diagonal.\n"
                                 "Keys: [ and ]"))
                    s.brush_size = size_pct / 100.0f;
                StyledSlider("Softness", &s.brush_softness, 0.0f, 1.0f, 0.5f, "%.2f",
                             "0 = hard edge, 1 = fades from the centre.\n"
                             "Keys: Shift+[ and Shift+]");
                StyledSlider("Strength", &s.brush_strength, 0.01f, 1.0f, 1.0f, "%.2f",
                             "How much one stroke covers. Strokes build up.");

                ImGui::BeginDisabled(brush->strokes.empty());
                if (ImGui::Button("Clear Strokes")) {
                    brush->strokes.clear();
                    mask_step(s, mask);
                }
                ImGui::EndDisabled();
                ImGui::TextDisabled("Drag: paint    Ctrl+drag: erase");
                ImGui::TextDisabled("Space+drag or middle-drag: pan");
            }

            if (auto* geo = std::get_if<LinearGradientParams>(&shape.params)) {
                ImGui::Text("Gradient (Alt+drag on image to set)");

                if (StyledSlider("Start X", &geo->x0, 0.0f, 1.0f, 0.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Start Y", &geo->y0, 0.0f, 1.0f, 0.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("End X", &geo->x1, 0.0f, 1.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("End Y", &geo->y1, 0.0f, 1.0f, 1.0f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Falloff", &geo->feather, 0.0f, 3.0f, 0.5f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
            }

            if (auto* geo = std::get_if<RadialGradientParams>(&shape.params)) {
                ImGui::Text("Radial (Alt+drag on image to set)");

                if (StyledSlider("Center X", &geo->cx, 0.0f, 1.0f, 0.5f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Center Y", &geo->cy, 0.0f, 1.0f, 0.5f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Radius", &geo->radius, 0.0f, 1.0f, 0.25f, "%.3f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Falloff##radial", &geo->feather, 0.0f, 3.0f, 0.5f, "%.2f")) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
            }

            if (auto* lum = std::get_if<LuminanceSelectionParams>(&shape.params)) {
                ImGui::Text("Luminance (Alt+click to sample)");
                ImGui::TextDisabled("Target: %.4f", lum->target);

                if (StyledSlider("Range EV", &lum->range_ev, 0.0f, 5.0f, 1.0f)) {
                    mask.alpha_dirty = true; s.dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = shape_ctrl;
                s.interacting |= ImGui::IsItemActive();
                if (StyledSlider("Falloff EV", &lum->feather_ev, 0.0f, 3.0f, 0.5f)) {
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
        if (mask.show_overlay && !mask.shapes.empty() && !gpu_chain_active
            && s.zone_tint.first < 0) {  // the Zones tool shows its own tint
            constexpr int OVERLAY_MAX = 100;  // max grid cells per axis
            int grid_w = std::min(OVERLAY_MAX, view.img_w);
            int grid_h = std::min(OVERLAY_MAX, view.img_h);

            // Generate combined alpha at the overlay grid resolution
            // Use a temporary Mask to avoid clobbering the cached alpha
            Mask overlay_mask;
            overlay_mask.shapes = mask.shapes;
            overlay_mask.inverted = mask.inverted;
            overlay_mask.blur = mask.blur;
            overlay_mask.feathering = mask.feathering;
            if (scene) {
                SceneRef ref{scene->data.data(), scene->width, scene->height,
                             scene->white_level, s.dp.user.geometry};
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

    // Brush cursor: full size and solid core
    ImGuiIO& io = ImGui::GetIO();
    if (active_brush(s) && (s.brush_painting || !io.WantCaptureMouse)) {
        const ImVec2 m = io.MousePos;
        const bool inside = m.x >= vp_ox && m.x < vp_ox + s.viewport.w
                         && m.y >= vp_oy && m.y < vp_oy + s.viewport.h;
        if (inside) {
            const float diag = std::sqrt(static_cast<float>(view.img_w) * view.img_w
                                       + static_cast<float>(view.img_h) * view.img_h);
            const float r = std::max(s.brush_size * diag * view.zoom, 1.0f);
            const float core = r * (1.0f - s.brush_softness);
            const bool erase = s.brush_erase || io.KeyCtrl;
            const ImU32 col = erase ? IM_COL32(255, 100, 50, 230)
                                    : IM_COL32(255, 200, 50, 230);
            // Dark line under the light one: visible on any tone
            draw_list->AddCircle(m, r, IM_COL32(0, 0, 0, 150), 0, 3.0f);
            draw_list->AddCircle(m, r, col, 0, 1.5f);
            if (core > 2.0f && core < r - 2.0f)
                draw_list->AddCircle(m, core, col, 0, 1.0f);
        }
    }
}

} // namespace raw_mono

#endif // HAS_PREVIEW
