#include "preview_state.h"
#include "preview_custom_widgets.h"
#include "upstream.h"

#if HAS_PREVIEW

#include "raw_mono/auto_radius.h"
#include "raw_mono/presets.h"
#include "raw_mono/filters.h"
#include "raw_mono/hue_mixer.h"
#include "raw_mono/tone_curve.h"

#include "imgui.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>

namespace raw_mono {

// Show a tooltip on the last item (for non-slider widgets like Combo, Checkbox).
static void WidgetTooltip(const char* text)
{
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", text);
}

// ── Tools with a header ──

struct ToolOptions {
    std::optional<WorkStep> step;     // its slow step, for the progress
    const char* unavailable = nullptr;  // short reason why it cannot work here
    const char* tooltip = nullptr;
    bool section = false;
};

// Header of a tool.  `setting` is its status while on.
static ToolHeaderResult tool_header(DrawState& s, const char* label, bool* on,
                                    const std::string& setting, const ToolOptions& o = {})
{
    ToolHeaderInfo info;
    std::string status = !*on ? "off" : setting;
    if (o.unavailable) {
        status = o.unavailable;
    } else if (*on && o.step && s.edit_step == o.step) {
        status = std::to_string(static_cast<int>(s.job_fraction * 100.0f)) + "%";
        info.busy = true;
    }
    info.status = status.c_str();
    info.available = !o.unavailable;
    info.tooltip = o.tooltip;
    info.section = o.section;
    return ToolHeader(label, on, info);
}

// A tool was switched on or off, or an option in it was changed.
static void tool_changed(DrawState& s, const char* what)
{
    s.dirty = true;
    s.hist_dirty = true;
    s.history.push(capture_snapshot(s), what);
    s.sidecar_save_pending = true;
}

// The controls of an open tool: indented, and greyed out while it is off.
struct ToolBody {
    explicit ToolBody(bool enabled)
    {
        ImGui::Indent(INDENT);
        ImGui::BeginDisabled(!enabled);
    }
    ~ToolBody()
    {
        ImGui::EndDisabled();
        ImGui::Unindent(INDENT);
    }
    ToolBody(const ToolBody&) = delete;
    static constexpr float INDENT = 12.0f;
};

static void tool_note(const char* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(165, 165, 165, 255));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
    ImGui::Spacing();
}

static std::string format_setting(const char* format, float value)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), format, value);
    return buf;
}

static constexpr const char* NEEDS_COLOUR = "needs colour";
static constexpr const char* NEEDS_COLOUR_NOTE =
    "Works only on files with colour. This one is black and white.";

// Draw the curve canvas (histogram, zone lines, curves, control points)
// and handle mouse interaction (add/drag/delete points).
static CurveCanvasResult draw_curve_canvas(
    ToneCurve& curve,
    const float* curve_lut, int curve_lut_size,
    const float* base_lut,
    const float* hist, int hist_bins,
    bool zone_highlight_enabled,
    CurveDragState& drag,
    float canvas_w, float canvas_h)
{
    CurveCanvasResult result = {};

    ImVec2 canvas_pos = ImGui::GetCursorScreenPos();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    ImGuiIO& io = ImGui::GetIO();

    // Background
    draw_list->AddRectFilled(
        canvas_pos,
        ImVec2(canvas_pos.x + canvas_w, canvas_pos.y + canvas_h),
        IM_COL32(30, 30, 30, 220));

    // Histogram bars (behind everything)
    {
        float hist_height = canvas_h * 0.65f;
        float bin_w = canvas_w / hist_bins;
        for (int b = 0; b < hist_bins; ++b) {
            if (hist[b] < 0.001f) continue;
            float x0 = canvas_pos.x + b * bin_w;
            float x1 = x0 + bin_w;
            float bar_h = hist[b] * hist_height;
            float y0 = canvas_pos.y + canvas_h - bar_h;
            float y1 = canvas_pos.y + canvas_h;
            draw_list->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1),
                                     IM_COL32(80, 100, 120, 100));
        }
    }

    // Zones of the finished photo: each line marks the input that the effective
    // curve prints as that zone, so the lines move with the curve.  A zone the
    // curve never reaches has no line; a label with no room is left out.
    float label_end = canvas_pos.x;
    for (int z = 0; z < NUM_ZONES; ++z) {
        const float x = input_for_zone(curve_lut, curve_lut_size, static_cast<float>(z));
        if (x < 0.0f) continue;
        const float zx = canvas_pos.x + log_to_screen(x, canvas_w);

        ImU32 line_col = (z == 5)
            ? IM_COL32(180, 160, 100, 160)   // Zone V: brighter
            : IM_COL32(100, 100, 100, 100);
        float thickness = (z == 5) ? 1.5f : 1.0f;

        draw_list->AddLine(ImVec2(zx, canvas_pos.y),
                           ImVec2(zx, canvas_pos.y + canvas_h),
                           line_col, thickness);

        // Label at bottom
        const ImVec2 text_size = ImGui::CalcTextSize(zone_names[z]);
        const float tx = std::clamp(zx - text_size.x * 0.5f, canvas_pos.x,
                                    canvas_pos.x + canvas_w - text_size.x);
        if (z > 0 && tx < label_end + 2.0f) continue;
        label_end = tx + text_size.x;
        draw_list->AddText(ImVec2(tx, canvas_pos.y + canvas_h - text_size.y - 2),
                           IM_COL32(140, 140, 140, 180), zone_names[z]);
    }

    // 4x4 reference grid
    for (int g = 1; g < 4; ++g) {
        float gx = canvas_pos.x + canvas_w * g / 4.0f;
        float gy = canvas_pos.y + canvas_h * g / 4.0f;
        draw_list->AddLine({gx, canvas_pos.y}, {gx, canvas_pos.y + canvas_h},
                           IM_COL32(60, 60, 60, 100));
        draw_list->AddLine({canvas_pos.x, gy}, {canvas_pos.x + canvas_w, gy},
                           IM_COL32(60, 60, 60, 100));
    }

    // Log-scaled identity reference curve
    for (int i = 1; i <= 64; ++i) {
        float lin0 = static_cast<float>(i - 1) / 64.0f;
        float lin1 = static_cast<float>(i) / 64.0f;
        float sx0 = canvas_pos.x + log_to_screen(lin0, canvas_w);
        float sy0 = canvas_pos.y + canvas_h - lin0 * canvas_h;
        float sx1 = canvas_pos.x + log_to_screen(lin1, canvas_w);
        float sy1 = canvas_pos.y + canvas_h - lin1 * canvas_h;
        draw_list->AddLine(ImVec2(sx0, sy0), ImVec2(sx1, sy1),
                           IM_COL32(80, 80, 80, 128));
    }

    // Effective curve (faint overlay)
    for (int i = 1; i < curve_lut_size; ++i) {
        float lin0 = static_cast<float>(i - 1) / (curve_lut_size - 1);
        float lin1 = static_cast<float>(i) / (curve_lut_size - 1);
        float x0 = canvas_pos.x + log_to_screen(lin0, canvas_w);
        float y0 = canvas_pos.y + canvas_h - curve_lut[i - 1] * canvas_h;
        float x1 = canvas_pos.x + log_to_screen(lin1, canvas_w);
        float y1 = canvas_pos.y + canvas_h - curve_lut[i] * canvas_h;
        draw_list->AddLine(ImVec2(x0, y0), ImVec2(x1, y1),
                           IM_COL32(150, 150, 150, 80));
    }

    // Base curve (bright -- what the user is editing)
    for (int i = 1; i < curve_lut_size; ++i) {
        float lin0 = static_cast<float>(i - 1) / (curve_lut_size - 1);
        float lin1 = static_cast<float>(i) / (curve_lut_size - 1);
        float x0 = canvas_pos.x + log_to_screen(lin0, canvas_w);
        float y0 = canvas_pos.y + canvas_h - base_lut[i - 1] * canvas_h;
        float x1 = canvas_pos.x + log_to_screen(lin1, canvas_w);
        float y1 = canvas_pos.y + canvas_h - base_lut[i] * canvas_h;
        draw_list->AddLine(ImVec2(x0, y0), ImVec2(x1, y1),
                           IM_COL32(220, 220, 220, 255), 1.5f);
    }

    // Control points (from base curve)
    for (int i = 0; i < curve.num_points; ++i) {
        float px = canvas_pos.x + log_to_screen(curve.points[i].input, canvas_w);
        float py = canvas_pos.y + canvas_h - curve.points[i].output * canvas_h;
        float radius = (i == drag.dragging_point) ? 5.0f : 3.0f;
        ImU32 pt_color = (i == drag.dragging_point)
            ? IM_COL32(255, 230, 120, 255) : IM_COL32(255, 200, 80, 220);
        draw_list->AddCircleFilled(ImVec2(px, py), radius, pt_color);

        // Zone highlight on hover
        if (zone_highlight_enabled) {
            float hmx = io.MousePos.x, hmy = io.MousePos.y;
            float dx = hmx - px, dy = hmy - py;
            if (dx * dx + dy * dy < 64.0f) {
                result.hovered_zone = i;
            }
        }
    }

    // Reserve space and capture mouse input
    ImGui::InvisibleButton("##curve", ImVec2(canvas_w, canvas_h));
    bool curve_hovered = ImGui::IsItemHovered();

    // Interactive curve point editing
    {
        float cmx = io.MousePos.x - canvas_pos.x;
        float cmy = io.MousePos.y - canvas_pos.y;

        // Double-click: add new point (not near existing)
        if (curve_hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            bool near_existing = false;
            for (int i = 0; i < curve.num_points; ++i) {
                float cpx = log_to_screen(curve.points[i].input, canvas_w);
                float cpy = canvas_h - curve.points[i].output * canvas_h;
                float dx = cmx - cpx, dy = cmy - cpy;
                if (dx * dx + dy * dy < 64.0f) { near_existing = true; break; }
            }
            if (!near_existing && curve.num_points < ToneCurve::MAX_POINTS) {
                float new_input = screen_to_linear(cmx, canvas_w);
                float new_output = 1.0f - std::clamp(cmy / canvas_h, 0.0f, 1.0f);
                int pos = 0;
                while (pos < curve.num_points &&
                       curve.points[pos].input < new_input)
                    ++pos;
                for (int j = curve.num_points; j > pos; --j)
                    curve.points[j] = curve.points[j - 1];
                curve.points[pos] = {new_input, new_output};
                curve.num_points++;
                result.dirty = true;
                result.curve_lut_dirty = true;
                result.point_added = true;
            }
        }
        // Single click: start drag if near a control point
        else if (curve_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            float best_dist = 64.0f;
            int best_idx = -1;
            for (int i = 0; i < curve.num_points; ++i) {
                float cpx = log_to_screen(curve.points[i].input, canvas_w);
                float cpy = canvas_h - curve.points[i].output * canvas_h;
                float dx = cmx - cpx, dy = cmy - cpy;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_dist) { best_dist = d2; best_idx = i; }
            }
            if (best_idx >= 0) {
                drag.dragging_point = best_idx;
                drag.start_y = cmy;
                drag.start_out = curve.points[best_idx].output;
                drag.start_x = cmx;
                drag.start_in = curve.points[best_idx].input;
            }
        }

        // Drag: dampened delta-based update
        constexpr float DAMPEN = 0.4f;
        if (drag.dragging_point >= 0 && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            float delta_y = -(cmy - drag.start_y) / canvas_h * DAMPEN;
            float new_output = std::clamp(drag.start_out + delta_y, 0.0f, 1.0f);
            curve.points[drag.dragging_point].output = new_output;

            // Horizontal drag for non-endpoints
            if (drag.dragging_point > 0 &&
                drag.dragging_point < curve.num_points - 1) {
                float delta_x = (cmx - drag.start_x);
                float new_input = screen_to_linear(
                    log_to_screen(drag.start_in, canvas_w) + delta_x * DAMPEN,
                    canvas_w);
                float min_in = curve.points[drag.dragging_point - 1].input + 0.001f;
                float max_in = curve.points[drag.dragging_point + 1].input - 0.001f;
                curve.points[drag.dragging_point].input =
                    std::clamp(new_input, min_in, max_in);
            }

            // Enforce monotonicity with neighbours
            if (drag.dragging_point > 0)
                curve.points[drag.dragging_point].output = std::max(
                    curve.points[drag.dragging_point].output,
                    curve.points[drag.dragging_point - 1].output);
            if (drag.dragging_point < curve.num_points - 1)
                curve.points[drag.dragging_point].output = std::min(
                    curve.points[drag.dragging_point].output,
                    curve.points[drag.dragging_point + 1].output);

            result.dirty = true;
            result.curve_lut_dirty = true;
        }

        // Mouse up: end drag
        if (drag.dragging_point >= 0 && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            drag.dragging_point = -1;

        // Right-click: remove non-endpoint point
        if (curve_hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            float best_dist = 64.0f;
            int best_idx = -1;
            for (int i = 1; i < curve.num_points - 1; ++i) {
                float cpx = log_to_screen(curve.points[i].input, canvas_w);
                float cpy = canvas_h - curve.points[i].output * canvas_h;
                float dx = cmx - cpx, dy = cmy - cpy;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_dist) { best_dist = d2; best_idx = i; }
            }
            if (best_idx > 0 && best_idx < curve.num_points - 1) {
                for (int j = best_idx; j < curve.num_points - 1; ++j)
                    curve.points[j] = curve.points[j + 1];
                curve.num_points--;
                result.dirty = true;
                result.curve_lut_dirty = true;
                result.point_removed = true;
            }
        }
    }

    return result;
}

// --- Section drawing functions ---

void draw_history_panel(DrawState& s)
{
    // Scrollable numbered list
    float line_h = ImGui::GetTextLineHeightWithSpacing();
    float max_h = std::min(line_h * 12.0f, 200.0f);
    float list_h = std::min(line_h * static_cast<float>(s.history.entries.size()),
                            max_h);
    ImGui::BeginChild("##hist_list", ImVec2(0, list_h), ImGuiChildFlags_None,
                      ImGuiWindowFlags_None);

    for (int i = 0; i < static_cast<int>(s.history.entries.size()); ++i) {
        char label[64];
        std::snprintf(label, sizeof(label), "%d  %s",
                      i + 1, s.history.entries[i].control_name.c_str());

        bool is_current = (i == s.history.current);
        bool is_future = (i > s.history.current);

        if (is_future) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.5f, 0.5f, 0.5f, 1.0f));

        if (ImGui::Selectable(label, is_current)) {
            auto& snap = s.history.jump_to(i);
            restore_snapshot(s, snap);
        }

        if (is_future) ImGui::PopStyleColor();
    }

    // Auto-scroll to current only when it changes (undo/redo/click)
    {
        static int prev_current = -1;
        if (s.history.current != prev_current) {
            prev_current = s.history.current;
            if (s.history.current >= 0) {
                float scroll_target = s.history.current * line_h;
                float scroll_y = ImGui::GetScrollY();
                float visible_h = ImGui::GetWindowHeight();
                if (scroll_target < scroll_y || scroll_target > scroll_y + visible_h - line_h)
                    ImGui::SetScrollY(std::max(0.0f, scroll_target - visible_h * 0.5f));
            }
        }
    }

    ImGui::EndChild();

    // Snapshots section
    ImGui::Separator();
    ImGui::Text("Snapshots");

    static char snap_name[64] = "";
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 50);
    ImGui::InputText("##snap_name", snap_name, sizeof(snap_name));
    ImGui::SameLine();
    if (ImGui::SmallButton("Save") && snap_name[0] != '\0') {
        s.history.save_snapshot(snap_name);
        snap_name[0] = '\0';
        s.sidecar_save_pending = true;
    }

    for (int i = 0; i < static_cast<int>(s.history.snapshots.size()); ++i) {
        ImGui::PushID(i + 2000);
        if (ImGui::Selectable(s.history.snapshots[i].name.c_str(), false,
                              ImGuiSelectableFlags_None,
                              ImVec2(ImGui::GetContentRegionAvail().x - 25, 0))) {
            auto& ns = s.history.snapshots[i];
            s.history.entries = ns.history_entries;
            s.history.current = ns.history_current;
            if (s.history.current >= 0)
                restore_snapshot(s, s.history.entries[s.history.current].snapshot);
            s.sidecar_save_pending = true;
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("X")) {
            s.history.delete_snapshot(i);
            s.sidecar_save_pending = true;
            ImGui::PopID();
            break;
        }
        ImGui::PopID();
    }
}

void draw_histogram_curve_section(DrawState& s)
{
    // Rebuild curve LUTs if needed
    if (s.curve_lut_dirty) {
        build_tone_lut(s.base_lut, CURVE_LUT_SIZE, s.dp.user.base_curve,
                       s.dp.black_point, s.dp.white_point);
        std::memcpy(s.curve_lut, s.base_lut, sizeof(s.curve_lut));
        const UserParams& u = s.dp.user;
        apply_tone_controls_to_lut(s.curve_lut, CURVE_LUT_SIZE, u.parametric,
                                   u.contrast, u.soft_contrast, u.tonal_shift,
                                   u.lift_whites, u.deepen_blacks,
                                   s.dp.zone_moves());
        s.curve_lut_dirty = false;
    }

    // Curve canvas with fixed height
    float curve_w = ImGui::GetContentRegionAvail().x;
    float curve_h = 180.0f;

    CurveCanvasResult ccr = draw_curve_canvas(
        s.dp.user.base_curve, s.curve_lut, CURVE_LUT_SIZE, s.base_lut,
        s.hist, HIST_BINS, s.zone_highlight_enabled,
        s.curve_drag, curve_w, curve_h);
    if (ccr.dirty) s.dirty = true;
    if (ccr.curve_lut_dirty) s.curve_lut_dirty = true;
    s.hovered_zone = ccr.hovered_zone;

    // Push history for instantaneous curve point changes
    if (ccr.point_added || ccr.point_removed) {
        s.history.push(capture_snapshot(s), "Tone Curve");
        s.sidecar_save_pending = true;
    }

    // Track curve drag as active control
    if (s.curve_drag.dragging_point >= 0)
        s.last_active_control = "Tone Curve";
}

void draw_filter_section(DrawState& s, bool& any_active)
{
    if (s.filter_interactive) {
        // Combo label: show preset name or "Custom"
        const char* combo_label = (s.dp.user.filter_name == "custom")
            ? "Custom" : s.dp.user.filter_name.c_str();

        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        if (ImGui::BeginCombo("##Filter", combo_label)) {
            s.render_dirty = true;
            for (int i = 0; i < raw_mono::num_filters; ++i) {
                bool selected = (raw_mono::all_filters[i].name == s.dp.user.filter_name);
                if (ImGui::Selectable(raw_mono::all_filters[i].name.data(), selected)) {
                    s.current_filter = std::string(raw_mono::all_filters[i].name);
                    s.dp.user.filter_name = s.current_filter;
                    s.dp.user.filter_weights[0] = raw_mono::all_filters[i].weights[0];
                    s.dp.user.filter_weights[1] = raw_mono::all_filters[i].weights[1];
                    s.dp.user.filter_weights[2] = raw_mono::all_filters[i].weights[2];
                    s.dp.user.channel_brightness[0] = raw_mono::all_filters[i].brightness[0];
                    s.dp.user.channel_brightness[1] = raw_mono::all_filters[i].brightness[1];
                    s.dp.user.channel_brightness[2] = raw_mono::all_filters[i].brightness[2];
                    s.dirty = true;
                    s.hist_dirty = true;
                    s.history.push(capture_snapshot(s), "Filter");
                    s.sidecar_save_pending = true;
                }
                if (selected) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        // Strength slider: greyed out when both weights and brightness are neutral
        bool weights_neutral = (s.dp.user.filter_weights[0] == s.dp.user.filter_weights[1]
                             && s.dp.user.filter_weights[1] == s.dp.user.filter_weights[2]);
        bool brightness_neutral = (s.dp.user.channel_brightness[0] == 0.0f
                                && s.dp.user.channel_brightness[1] == 0.0f
                                && s.dp.user.channel_brightness[2] == 0.0f);
        bool is_neutral = weights_neutral && brightness_neutral;
        if (is_neutral) ImGui::BeginDisabled();
        if (StyledSlider("Strength", &s.dp.user.filter_strength, 1.0f, 3.0f, 1.0f, "%.2f",
                         "How strongly the filter affects the conversion. 1 = normal, higher = exaggerated.")) {
            s.dirty = true;
            s.hist_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Filter Strength";
        any_active |= ImGui::IsItemActive();

        if (is_neutral) ImGui::EndDisabled();

        // Collapsible channel weights panel
        if (ImGui::TreeNode("Channel Weights")) {
            bool weights_changed = false;
            weights_changed |= StyledSlider("R", &s.dp.user.filter_weights[0], 0.0f, 1.0f, 0.33f, "%.2f",
                                              "Relative contribution of each colour channel to the mono conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Filter Weights";
            weights_changed |= StyledSlider("G", &s.dp.user.filter_weights[1], 0.0f, 1.0f, 0.33f, "%.2f",
                                              "Relative contribution of each colour channel to the mono conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Filter Weights";
            weights_changed |= StyledSlider("B", &s.dp.user.filter_weights[2], 0.0f, 1.0f, 0.33f, "%.2f",
                                              "Relative contribution of each colour channel to the mono conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Filter Weights";

            if (weights_changed) {
                s.dp.user.filter_name = "custom";
                s.dirty = true;
                s.hist_dirty = true;
            }
            ImGui::TreePop();
        }

        // Collapsible channel brightness panel
        if (ImGui::TreeNode("Channel Brightness")) {
            bool brightness_changed = false;
            brightness_changed |= StyledSlider("R##brightness", &s.dp.user.channel_brightness[0], -4.0f, 4.0f, 0.0f, "%+.2f EV",
                                                 "Per-channel exposure offset applied before conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Channel Brightness";
            brightness_changed |= StyledSlider("G##brightness", &s.dp.user.channel_brightness[1], -4.0f, 4.0f, 0.0f, "%+.2f EV",
                                                 "Per-channel exposure offset applied before conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Channel Brightness";
            brightness_changed |= StyledSlider("B##brightness", &s.dp.user.channel_brightness[2], -4.0f, 4.0f, 0.0f, "%+.2f EV",
                                                 "Per-channel exposure offset applied before conversion.");
            any_active |= ImGui::IsItemActive();
            if (ImGui::IsItemActive()) s.last_active_control = "Channel Brightness";

            if (brightness_changed) {
                s.dirty = true;
                s.hist_dirty = true;
            }
            ImGui::TreePop();
        }

        // Collapsible filter denoise (gain-map smoothing)
        if (ImGui::TreeNode("Filter Denoise")) {
            if (StyledSlider("##filter_denoise", &s.dp.user.chroma_denoise, 0.0f, 3.0f, 0.0f, "%.2f",
                             "Smooths colour channel noise that can show through strong filters.")) {
                s.dirty = true;
                s.hist_dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = "Filter Denoise";
            any_active |= ImGui::IsItemActive();
            ImGui::TreePop();
        }
    } else {
        ImGui::BeginDisabled();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
        ImGui::BeginCombo("##Filter", s.current_filter.c_str());
        StyledSlider("Strength", &s.dp.user.filter_strength, 1.0f, 3.0f, 1.0f, "%.2f");
        ImGui::EndDisabled();
    }
}

// Hue mixer: eight band sliders (EV), the targeted adjust tool, and the
// Highlight Ceiling, which caps filter and mixer together.
void draw_hue_mixer_section(DrawState& s, bool& any_active)
{
    if (!s.filter_interactive) {
        ImGui::TextDisabled("Needs a colour source.");
        return;
    }
    UserParams& u = s.dp.user;

    // Targeted adjust tool toggle + reset
    const bool tool_on = s.hue_pick_mode;
    if (tool_on) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.25f, 0.45f, 0.7f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.3f, 0.5f, 0.75f, 1.0f));
    }
    if (ImGui::Button("Adjust in Image")) {
        s.hue_pick_mode = !s.hue_pick_mode;
        s.hue_pick_valid = false;
        s.dirty = true;          // computes the hue field if it is missing
    }
    if (tool_on) ImGui::PopStyleColor(2);
    WidgetTooltip("Drag up or down on the photo to brighten or darken the "
                  "colour under the pointer. Moves the bands that colour "
                  "belongs to.");
    ImGui::SameLine();
    const bool zero = u.hue_mix.is_zero();
    if (zero) ImGui::BeginDisabled();
    if (ImGui::Button("Reset##hue_mix")) {
        u.hue_mix = {};
        s.dirty = true;
        s.hist_dirty = true;
        s.history.push(capture_snapshot(s), "Hue Mixer Reset");
        s.sidecar_save_pending = true;
    }
    if (zero) ImGui::EndDisabled();
    ImGui::Spacing();

    // Band sliders, each with a swatch of its colour.  Bands the sampled
    // point belongs to get a white outline.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float line_h = ImGui::GetTextLineHeight();
    for (int b = 0; b < kHueBands; ++b) {
        const HueBand& band = hue_bands[b];
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float sz = line_h * 0.75f;
        const ImVec2 a(p.x, p.y + (line_h - sz) * 0.5f + 1.0f);
        const ImVec2 c(a.x + sz, a.y + sz);
        dl->AddRectFilled(a, c, ImGui::ColorConvertFloat4ToU32(
            ImVec4(band.swatch[0], band.swatch[1], band.swatch[2], 1.0f)), 2.0f);
        const float w = s.hue_pick_valid ? s.hue_pick_w[b] : 0.0f;
        if (w > 0.0f)
            dl->AddRect(ImVec2(a.x - 2, a.y - 2), ImVec2(c.x + 2, c.y + 2),
                        IM_COL32(255, 255, 255, static_cast<int>(80 + 175 * w)),
                        3.0f, 0, 1.5f);
        char label[48];
        std::snprintf(label, sizeof(label), "      %.*s##hue_%.*s",
                      static_cast<int>(band.label.size()), band.label.data(),
                      static_cast<int>(band.name.size()), band.name.data());
        if (StyledSlider(label, &u.hue_mix.ev[b], -kHueMixMaxEv, kHueMixMaxEv, 0.0f,
                         "%+.2f EV",
                         "Brighten (+) or darken (-) this colour, in stops. "
                         "Strong colours change most, pale ones less, greys "
                         "not at all.")) {
            u.hue_mix.ev[b] = std::clamp(u.hue_mix.ev[b], -kHueMixMaxEv, kHueMixMaxEv);
            s.dirty = true;
            s.hist_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Hue Mixer";
        any_active |= ImGui::IsItemActive();
        // Hover anywhere on the slider's two rows shows the band's area, but
        // not while the button is held: a drag must show the actual result.
        const ImVec2 q = ImGui::GetCursorScreenPos();
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)
            && ImGui::IsWindowHovered()
            && ImGui::IsMouseHoveringRect(p, ImVec2(p.x + ImGui::GetContentRegionAvail().x, q.y)))
            s.hue_overlay_band = b;
    }

    // Highlight ceiling: asymmetric soft compressor on the combined
    // filter x mixer gain.  Darkening is unaffected.
    ImGui::Spacing();
    bool weights_neutral = (u.filter_weights[0] == u.filter_weights[1]
                         && u.filter_weights[1] == u.filter_weights[2]);
    bool brightness_neutral = (u.channel_brightness[0] == 0.0f
                            && u.channel_brightness[1] == 0.0f
                            && u.channel_brightness[2] == 0.0f);
    const bool no_gain = weights_neutral && brightness_neutral && zero;
    if (no_gain) ImGui::BeginDisabled();
    if (StyledSlider("Highlight Ceiling", &u.gain_ceiling, 0.0f, 8.0f, 0.0f, "%.2fx",
                     "Soft cap on how much the colour filter and the hue mixer "
                     "together may brighten. Tames glowing highlights without "
                     "affecting darkened areas. 1.0 = no brightening; "
                     "higher = looser cap; 0 = off.")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Highlight Ceiling";
    any_active |= ImGui::IsItemActive();
    if (no_gain) ImGui::EndDisabled();
}

void draw_preset_section(DrawState& s)
{
    int preset_idx = 0;
    for (int i = 0; i < raw_mono::num_presets; ++i) {
        if (raw_mono::all_presets[i].name == s.current_preset) {
            preset_idx = i;
            break;
        }
    }

    const char* current_label = raw_mono::all_presets[preset_idx].name.data();
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
    if (ImGui::BeginCombo("##Preset", current_label)) {
        s.render_dirty = true;

        // Categorised preset list: group by category with separator headers
        std::string_view prev_category;
        for (int i = 0; i < raw_mono::num_presets; ++i) {
            const auto& p = raw_mono::all_presets[i];
            if (p.category != prev_category) {
                if (!prev_category.empty())
                    ImGui::Separator();
                ImGui::TextDisabled("%.*s", static_cast<int>(p.category.size()),
                                    p.category.data());
                prev_category = p.category;
            }

            bool selected = (i == preset_idx);
            if (ImGui::Selectable(p.name.data(), selected)) {
                s.current_preset = std::string(p.name);
                s.dp.user.base_curve = p.curve;
                s.dp.user.parametric = {};
                s.dp.user.zones = {};
                s.dp.user.contrast = 0.0f;
                s.dp.user.clarity = p.clarity;
                s.dp.user.clarity_enabled = (p.clarity != 0.0f);
                s.dp.user.clarity_radius = p.clarity_radius;
                s.dp.user.structure = p.structure;
                s.dp.user.fine_details = p.fine_details;
                s.dp.user.local_contrast = p.local_contrast;
                s.dp.user.split_tone = p.split_tone;
                s.dp.user.coating = p.coating;
                s.dp.black_point = p.black_point;
                s.dp.white_point = p.white_point;

                // Apply preset filter if specified
                if (!p.filter_name.empty()) {
                    const auto* f = find_filter(p.filter_name);
                    if (f) {
                        s.dp.user.filter_name = std::string(f->name);
                        s.dp.user.filter_weights[0] = f->weights[0];
                        s.dp.user.filter_weights[1] = f->weights[1];
                        s.dp.user.filter_weights[2] = f->weights[2];
                        s.dp.user.channel_brightness[0] = f->brightness[0];
                        s.dp.user.channel_brightness[1] = f->brightness[1];
                        s.dp.user.channel_brightness[2] = f->brightness[2];
                        s.current_filter = std::string(f->name);
                        s.filter_interactive = true;
                    }
                }

                s.dirty = true;
                s.curve_lut_dirty = true;
                s.hist_dirty = true;
                s.history.push(capture_snapshot(s), "Preset");
                s.sidecar_save_pending = true;
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
}

void draw_basic_section(DrawState& s, bool mask_mode,
                        MaskAdjustments* ma, const std::string& mask_name,
                        bool& any_active)
{
    // EV slider
    static const char* ev_tip = "Exposure compensation in stops. Shifts all tones equally.";
    if (mask_mode && ma) {
        if (StyledSlider("EV", &ma->ev_offset, -2.5f, 2.5f, 0.0f, "%+.2f", ev_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": EV";
    } else {
        if (StyledSlider("EV", &s.dp.user.ev, -2.5f, 2.5f, 0.0f, "%+.2f", ev_tip)) {
            s.dirty = true;
            s.hist_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "EV";
    }
    any_active |= ImGui::IsItemActive();

    // Contrast slider
    static const char* contrast_tip = "Expands or compresses tones around mid-gray.";
    if (mask_mode && ma) {
        if (StyledSlider("Contrast", &ma->contrast, -1.0f, 1.0f, 0.0f, "%+.2f", contrast_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Contrast";
    } else {
        if (StyledSlider("Contrast", &s.dp.user.contrast, -1.0f, 1.0f, 0.0f, "%+.2f", contrast_tip)) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Contrast";
    }
    any_active |= ImGui::IsItemActive();

    // Soft Contrast slider
    static const char* soft_contrast_tip = "Gentle S-curve that boosts or softens midtone separation.";
    if (mask_mode && ma) {
        if (StyledSlider("Soft Contrast", &ma->soft_contrast, -1.0f, 1.0f, 0.0f, "%+.2f", soft_contrast_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Soft Contrast";
    } else {
        if (StyledSlider("Soft Contrast", &s.dp.user.soft_contrast, -1.0f, 1.0f, 0.0f, "%+.2f", soft_contrast_tip)) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Soft Contrast";
    }
    any_active |= ImGui::IsItemActive();

    // Tonal Shift slider
    static const char* tonal_shift_tip = "Lifts shadows (+) or darkens highlights (-) while preserving the opposite end.";
    if (mask_mode && ma) {
        if (StyledSlider("Tonal Shift", &ma->tonal_shift, -1.0f, 1.0f, 0.0f, "%+.2f", tonal_shift_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Tonal Shift";
    } else {
        if (StyledSlider("Tonal Shift", &s.dp.user.tonal_shift, -1.0f, 1.0f, 0.0f, "%+.2f", tonal_shift_tip)) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Tonal Shift";
    }
    any_active |= ImGui::IsItemActive();

    // Lift Whites slider
    static const char* lift_whites_tip = "Pushes highlights and upper midtones brighter.";
    if (mask_mode && ma) {
        if (StyledSlider("Lift Whites", &ma->lift_whites, 0.0f, 2.0f, 0.0f, "%.2f", lift_whites_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Lift Whites";
    } else {
        if (StyledSlider("Lift Whites", &s.dp.user.lift_whites, 0.0f, 2.0f, 0.0f, "%.2f", lift_whites_tip)) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Lift Whites";
    }
    any_active |= ImGui::IsItemActive();

    // Deepen Blacks slider
    static const char* deepen_blacks_tip = "Pushes shadows and lower midtones darker.";
    if (mask_mode && ma) {
        if (StyledSlider("Deepen Blacks", &ma->deepen_blacks, 0.0f, 2.0f, 0.0f, "%.2f", deepen_blacks_tip))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Deepen Blacks";
    } else {
        if (StyledSlider("Deepen Blacks", &s.dp.user.deepen_blacks, 0.0f, 2.0f, 0.0f, "%.2f", deepen_blacks_tip)) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Deepen Blacks";
    }
    any_active |= ImGui::IsItemActive();
}

void draw_tone_section(DrawState& s, bool mask_mode,
                       MaskAdjustments* ma, const std::string& mask_name,
                       bool& any_active)
{
    ImGui::Checkbox("Tone tooltip", &s.show_tone_tooltip);

    static const char* region_tooltips[] = {
        "Zones 0-II of the finished photo. Black stays black. 0.1 is one zone.",
        "Zones III-IV of the finished photo. 0.1 is one zone.",
        "Zones VI-VII of the finished photo. 0.1 is one zone.",
        "Zones VIII-X of the finished photo. White stays white. 0.1 is one zone."
    };

    for (int r = 0; r < NUM_ZONE_GROUPS; ++r) {
        if (mask_mode && ma) {
            if (StyledSlider(zone_group_names[r],
                    &ma->parametric[r], -0.1f, 0.1f, 0.0f, "%+.4f", region_tooltips[r]))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = mask_name + ": Parametric";
        } else {
            if (StyledSlider(zone_group_names[r],
                    &s.dp.user.parametric[r], -0.1f, 0.1f, 0.0f, "%+.4f", region_tooltips[r])) {
                s.dirty = true;
                s.curve_lut_dirty = true;
            }
            if (ImGui::IsItemActive()) s.last_active_control = "Parametric";
        }
        any_active |= ImGui::IsItemActive();
    }
}

// Zones tool: the four groups, and the zones of each when it is open.  With
// `ma` it edits the setting of a mask, which comes on top of the photo's own.
void draw_zones_section(DrawState& s, MaskAdjustments* ma,
                        const std::string& mask_name, bool& any_active)
{
    ZoneParams& p = ma ? ma->zones : s.dp.user.zones;
    const std::string prefix = ma ? mask_name + ": Zones" : "Zones";
    bool* open = s.zone_group_open;
    // A slider shows two decimals; a smaller difference is none.
    auto differs = [](float a, float b) { return std::fabs(a - b) >= 0.005f; };
    auto tuned = [&](int n) { return differs(p.fine[n], 0.0f); };

    const ZoneMoves below = ma ? zone_moves(s.dp.user.zones) : ZoneMoves{};
    const ZoneMap below_map(below);
    ZoneMap map(zone_moves(p, below));

    // A change that is not a drag is a step of its own in the history; a drag
    // is recorded on release.
    auto touched = [&](const std::string& what, bool active) {
        // What is drawn next compares the setting with its result: both must
        // be new, or every drag looks as if zones were held back.
        map = ZoneMap(zone_moves(p, below));
        s.dirty = true;
        s.hist_dirty = true;
        if (!ma) s.curve_lut_dirty = true;
        if (!active) {
            s.history.push_step(capture_snapshot(s), what);
            s.sidecar_save_pending = true;
        }
    };
    // Not while the button is held: a drag must show the actual result.
    auto point_at = [&](ZoneRange r) {
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) s.zone_tint = r;
    };

    // Strip
    float before[NUM_ZONES], after[NUM_ZONES];
    for (int n = 0; n < NUM_ZONES; ++n) {
        before[n] = srgb_from_zone(static_cast<float>(n));
        after[n] = srgb_from_zone(map.at_zone(n));
    }
    int pointed = -1;
    const int clicked = ZoneStrip(NUM_ZONES, zone_names, before, after, &pointed);
    if (pointed >= 0) point_at({pointed, pointed});
    if (clicked == 5) {  // V lies between Darks and Lights
        const bool show = !(open[1] && open[2]);
        open[1] = open[2] = show;
    }
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        if (clicked >= zone_group_ranges[g].first && clicked <= zone_group_ranges[g].last)
            open[g] = !open[g];

    std::string held;
    auto zone_row = [&](int n) {
        const ZoneMoveRange range = zone_move_range(n, below[n]);
        const float share = zone_group_share(p, n);
        const float wanted = zone_move(p, n, below[n]);
        const float achieved = map.at_zone(n) - below_map.at_zone(n);
        float value = wanted;
        const ZoneRowResult r = ZoneRow(
            zone_names[n], before[n], &value, std::clamp(share, range.lo, range.hi),
            differs(achieved, wanted) ? achieved : wanted, differs(achieved, wanted),
            "Lighter (+) or darker (-), in zones. The tick is the part that comes "
            "from the groups; right-click on the slider returns to it.");
        const std::string name = prefix + " " + zone_names[n];
        if (r.changed) {
            p.fine[n] = r.reset ? 0.0f : std::clamp(value, range.lo, range.hi) - share;
            touched(name, r.active);
        }
        if (r.active) s.last_active_control = name;
        any_active |= r.active;
        if (r.pointed) point_at({n, n});
    };

    static const char* group_zones[NUM_ZONE_GROUPS] = {"0-II", "III-IV", "VI-VII", "VIII-X"};
    static const char* group_tips[NUM_ZONE_GROUPS] = {
        "Lighter (+) or darker (-), in zones. Black stays black.",
        "Lighter (+) or darker (-), in zones.",
        "Lighter (+) or darker (-), in zones.",
        "Lighter (+) or darker (-), in zones. White stays white."
    };
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g) {
        const ZoneRange zones = zone_group_ranges[g];
        int count = 0;
        for (int n = zones.first; n <= zones.last; ++n) count += tuned(n);
        char note[32] = "";
        if (count > 0 && !open[g])
            std::snprintf(note, sizeof(note), "%d fine-tuned", count);

        const ZoneRowResult r = ZoneGroupRow(zone_group_names[g], group_zones[g], note,
                                             &open[g], &p.groups[g], group_tips[g]);
        const std::string name = prefix + " " + zone_group_names[g];
        if (r.changed) touched(name, r.active);
        if (r.active) s.last_active_control = name;
        any_active |= r.active;
        if (r.pointed) point_at(zones);

        if (open[g]) {
            if (g == 2) zone_row(5);
            for (int n = zones.first; n <= zones.last; ++n) zone_row(n);
            if (count > 0) {
                char label[64];
                std::snprintf(label, sizeof(label), "Clear Fine-Tuning##zones_%d", g);
                ImGui::Indent(14.0f);
                if (ImGui::SmallButton(label)) {
                    std::fill(p.fine + zones.first, p.fine + zones.last + 1, 0.0f);
                    touched(name + " Cleared", false);
                }
                ImGui::Unindent(14.0f);
            }
        }
        // V belongs to no group: first inside Lights when that is open, else
        // after Darks, when Darks is open or V is fine-tuned.
        if (g == 1 && !open[2] && (open[1] || tuned(5))) zone_row(5);
        ImGui::Spacing();
    }

    for (int n = 0; n < NUM_ZONES; ++n)
        if (differs(map.at_zone(n) - below_map.at_zone(n), zone_move(p, n, below[n])))
            held += (held.empty() ? "" : ", ") + std::string(zone_names[n]);
    if (!held.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.7f, 0.2f, 1.0f));
        ImGui::TextWrapped("Held back to keep the tones in order: %s", held.c_str());
        ImGui::PopStyleColor();
    }
}

void draw_effects_section(DrawState& s, bool mask_mode,
                          MaskAdjustments* ma, const std::string& mask_name,
                          bool& any_active)
{
    // Dehaze and Clarity: whole photo only
    if (!mask_mode) {
        UserParams& u = s.dp.user;
        ToolOptions o;
        o.step = WorkStep::dehaze;
        o.unavailable = s.has_colour ? nullptr : NEEDS_COLOUR;
        o.tooltip = "Remove atmospheric haze using Dark Channel Prior.\n"
                    "Operates on the RGB intermediate before B&W conversion.";
        const ToolHeaderResult dehaze = tool_header(
            s, "Dehaze", &u.dehaze_enabled, format_setting("%.2f", u.dehaze_strength), o);
        if (dehaze.toggled) {
            if (u.dehaze_enabled && u.dehaze_strength <= 0.0f)
                u.dehaze_strength = 0.5f;   // as --dehaze without a number
            tool_changed(s, "Dehaze");
        }
        if (dehaze.open) {
            ToolBody body(u.dehaze_enabled);
            if (!s.has_colour) {
                tool_note(NEEDS_COLOUR_NOTE);
            } else {
                if (StyledSlider("Amount##dehaze", &u.dehaze_strength, 0.0f, 1.0f, 0.0f, "%.2f",
                                 "How much haze to remove.")) {
                    s.dirty = true;
                    s.hist_dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = "Dehaze";
                any_active |= ImGui::IsItemActive();

                if (StyledSlider("Distance##dehaze", &u.dehaze_distance, 0.0f, 1.0f, 0.2f, "%.2f",
                                 "Limits depth of haze removal.\n"
                                 "Lower values affect only nearby haze; higher values dehaze distant regions.")) {
                    s.dirty = true;
                    s.hist_dirty = true;
                }
                if (ImGui::IsItemActive()) s.last_active_control = "Dehaze Distance";
                any_active |= ImGui::IsItemActive();
            }
        }

        const ToolHeaderResult clarity = tool_header(
            s, "Clarity", &u.clarity_enabled, format_setting("%+.2f", u.clarity));
        if (clarity.toggled) tool_changed(s, "Clarity");
        if (clarity.open) {
            ToolBody body(u.clarity_enabled);
            if (StyledSlider("Amount##clarity", &u.clarity, -1.0f, 1.0f, 0.0f, "%+.2f",
                             "Large-scale local contrast. Positive adds punch, negative softens."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = "Clarity";
            any_active |= ImGui::IsItemActive();
        }
    }

    // Structure
    ImGui::Spacing();
    ImGui::Text("Structure");

    {
        StructureParams* sp = (mask_mode && ma) ? &ma->structure : &s.dp.user.structure;
        if (StyledSlider("Amount##struct", &sp->global, -1.0f, 1.0f, 0.0f, "%+.2f",
                         "Fine-detail texture emphasis. Positive sharpens texture, negative smooths it."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Structure" : "Structure";
        any_active |= ImGui::IsItemActive();

        ImGui::PushID("struct");
        for (int z = 0; z < 4; ++z) {
            if (StyledSlider(zone_group_names[z], &(*sp)[z], -1.0f, 1.0f, 0.0f, "%+.2f",
                             "Bias structure strength toward this tonal range."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Structure" : "Structure";
            any_active |= ImGui::IsItemActive();
        }
        ImGui::PopID();

        if (!mask_mode) {
            if (StyledSlider("Radius##struct", &sp->radius, 5.0f, 20.0f, 10.0f, "%.1f px",
                             "Detail scale in pixels. Smaller = finer texture, larger = coarser."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = "Structure";
            any_active |= ImGui::IsItemActive();
        }
    }

    // Fine Details (Local Laplacian, fine pyramid levels)
    ImGui::Spacing();
    ImGui::Text("Fine Details");

    {
        FineDetailsParams* fdp = (mask_mode && ma) ? &ma->fine_details : &s.dp.user.fine_details;
        if (StyledSlider("Amount##fine_det", &fdp->global, -1.0f, 1.0f, 0.0f, "%+.2f",
                         "Halo-free micro-texture enhancement. Positive sharpens, negative smooths."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Fine Details" : "Fine Details";
        any_active |= ImGui::IsItemActive();

        ImGui::PushID("fine_det");
        for (int z = 0; z < 4; ++z) {
            if (StyledSlider(zone_group_names[z], &(*fdp)[z], -1.0f, 1.0f, 0.0f, "%+.2f",
                             "Bias fine detail strength toward this tonal range."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Fine Details" : "Fine Details";
            any_active |= ImGui::IsItemActive();
        }
        ImGui::PopID();
    }

    // Local Contrast (Local Laplacian, coarse pyramid levels)
    ImGui::Spacing();
    ImGui::Text("Local Contrast");

    {
        LocalContrastParams* lcp = (mask_mode && ma) ? &ma->local_contrast : &s.dp.user.local_contrast;
        if (StyledSlider("Amount##loc_con", &lcp->global, -1.0f, 1.0f, 0.0f, "%+.2f",
                         "Halo-free medium-scale contrast. Positive adds depth, negative flattens."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Local Contrast" : "Local Contrast";
        any_active |= ImGui::IsItemActive();

        ImGui::PushID("loc_con");
        for (int z = 0; z < 4; ++z) {
            if (StyledSlider(zone_group_names[z], &(*lcp)[z], -1.0f, 1.0f, 0.0f, "%+.2f",
                             "Bias local contrast strength toward this tonal range."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = mask_mode ? mask_name + ": Local Contrast" : "Local Contrast";
            any_active |= ImGui::IsItemActive();
        }
        ImGui::PopID();
    }

    // Wavelet CbDL (Contrast by Detail Levels)
    if (!mask_mode) {
        ImGui::Spacing();
        ImGui::Text("Wavelet Detail Levels");

        auto& wcb = s.dp.user.wavelet_cbdl;
        static const char* level_labels[] = {
            "Finest##wv", "Fine##wv", "Medium##wv", "Coarse##wv", "Coarsest##wv"
        };
        static const char* level_tips[] = {
            "~1-2px: finest noise/grain scale.",
            "~2-4px: fine texture detail.",
            "~4-8px: micro-contrast (similar to Structure).",
            "~8-16px: medium-scale detail.",
            "~16-32px: local contrast (similar to Clarity)."
        };
        for (int i = 0; i < WAVELET_CBDL_LEVELS; ++i) {
            if (StyledSlider(level_labels[i], &wcb[i], -1.0f, 1.0f, 0.0f, "%+.2f", level_tips[i]))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = "Wavelet Detail Levels";
            any_active |= ImGui::IsItemActive();
        }
    }

    // DEBUG toggle: LLF implementation selector
    if (!mask_mode) {
        ImGui::Spacing();
        ImGui::Text("LLF Mode");
        if (ImGui::RadioButton("Fast##llf", &s.dp.llf_mode, 0)) s.dirty = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Naive##llf", &s.dp.llf_mode, 1)) s.dirty = true;
        ImGui::SameLine();
        if (ImGui::RadioButton("Fourier##llf", &s.dp.llf_mode, 2)) s.dirty = true;
        if (s.dp.llf_mode == 2) {
            ImGui::SameLine();
            if (ImGui::Checkbox("GPU##llf", &s.gpu_llf)) s.dirty = true;
        }
    }
}

void draw_grain_section(DrawState& s, bool& any_active)
{
    auto& g = s.dp.user.grain;

    ToolOptions o;
    o.section = true;
    const ToolHeaderResult tool = tool_header(s, "Film Grain", &g.enabled,
                                              format_setting("%.2f", g.amount), o);
    if (tool.toggled) tool_changed(s, "Film Grain");

    if (tool.open) {
        ToolBody body(g.enabled);
        if (StyledSlider("Amount##grain", &g.amount, 0.0f, 1.0f, 0.35f, "%.2f",
                         "How far the grain departs from the clean image. "
                         "Fewer, larger-effect particles at high values: "
                         "grain gets coarser and more speckled in highlights."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Film Grain";
        any_active |= ImGui::IsItemActive();

        // Stored as a fraction of the output width; shown in thousandths.
        float size_permille = g.size * 1000.0f;
        if (StyledSlider("Size##grain", &size_permille, 0.2f, 3.0f, 0.6f, "%.2f",
                         "Grain cell size in thousandths of the output (cropped) "
                         "frame width, so it looks the same on every image.")) {
            g.size = size_permille * 0.001f;
            s.dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Film Grain";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Clumpiness##grain", &g.clumpiness, 0.0f, 1.0f, 0.0f, "%.2f",
                         "Strength of the clumping micro-structure: grain "
                         "gathers into irregular dense and sparse patches."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Film Grain";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Tonal Bias##grain", &g.tonal_bias, -1.0f, 1.0f, 0.0f, "%+.2f",
                         "Lean the grain into the shadows (-1) or the "
                         "highlights (+1). 0 = the particle model's own "
                         "response, strongest in the mid-tones."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Film Grain";
        any_active |= ImGui::IsItemActive();
    }
}

void draw_coating_section(DrawState& s, bool& any_active)
{
    auto& c = s.dp.user.coating;

    constexpr float DEFAULT_AMOUNT = 0.35f;
    ToolOptions o;
    o.section = true;
    const ToolHeaderResult tool = tool_header(s, "Coating Unevenness", &c.enabled,
                                              format_setting("%.2f", c.amount), o);
    if (tool.toggled) {
        // Switched on with no amount: nothing would happen
        if (c.enabled && c.amount <= 0.0f) c.amount = DEFAULT_AMOUNT;
        tool_changed(s, "Coating Unevenness");
    }

    if (tool.open) {
        ToolBody body(c.enabled);
        if (StyledSlider("Amount##coating", &c.amount, 0.0f, 1.0f, DEFAULT_AMOUNT, "%.2f",
                         "Density variation strength. Higher = more uneven coating."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Coating Unevenness";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Scale##coating", &c.scale, 50.0f, 500.0f, 200.0f, "%.0f",
                         "Spatial scale of coating variation in pixels. "
                         "Larger = broader, gentler variation."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Coating Unevenness";
        any_active |= ImGui::IsItemActive();
    }
}

void draw_lens_shake_section(DrawState& s, bool& any_active)
{
    UserParams& u = s.dp.user;
#ifdef HAS_LENSFUN
    {
        ToolOptions o;
        o.step = WorkStep::lens_correction;
        o.unavailable = !s.has_colour ? NEEDS_COLOUR
                      : !s.lens_correction_available ? "no profile" : nullptr;
        const ToolHeaderResult tool = tool_header(s, "Lens Correction", &u.lens_correction,
                                                  "on", o);
        if (tool.toggled) tool_changed(s, "Lens Correction");
        if (tool.open) {
            ToolBody body(u.lens_correction);
            if (!s.has_colour)
                tool_note(NEEDS_COLOUR_NOTE);
            else if (!s.lens_correction_available)
                tool_note("There is no correction data for this lens.");
            else
                tool_note(("Profile: " + s.lens_profile_info).c_str());
        }
    }
#endif

    // Shake removal
    ToolOptions o;
    o.step = WorkStep::shake;
    o.tooltip = "Measure how the camera moved during the exposure and undo the blur.\n"
                "For camera shake, not for moving subjects or missed focus.\n"
                "Takes up to a minute; a photo without shake is left as it is.";
    const ToolHeaderResult tool = tool_header(
        s, "Shake Removal", &u.shake_enabled,
        s.no_shake_found ? "no shake" : format_setting("%.2f", u.shake_strength), o);
    if (tool.toggled) {
        if (u.shake_enabled && u.shake_strength <= 0.0f)
            u.shake_strength = 1.0f;
        tool_changed(s, "Shake Removal");
    }
    if (!tool.open) return;
    ToolBody body(u.shake_enabled);
    if (s.no_shake_found) {
        tool_note("No camera shake was found. The photo is left as it is.");
        return;
    }
    if (StyledSlider("Strength##shake", &s.dp.user.shake_strength, 0.0f, 1.0f, 1.0f, "%.2f",
                     "How much of the correction to apply. 0 = as shot.")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Shake Removal Strength";
    any_active |= ImGui::IsItemActive();

    if (StyledSlider("Grain##shake", &s.dp.user.shake_grain, 0.0f, 1.0f, 0.5f, "%.2f",
                     "Share of the photo's own noise to put back.\n"
                     "Undoing the blur removes noise too; without any, the photo can look too smooth.")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    if (ImGui::IsItemActive()) s.last_active_control = "Shake Removal Grain";
    any_active |= ImGui::IsItemActive();
}

void draw_noise_section(DrawState& s, bool& any_active)
{
    UserParams& u = s.dp.user;
    auto& ad = u.adaptive_denoise;

    ToolOptions o;
    o.step = WorkStep::adaptive_denoise;
    o.unavailable = s.has_colour ? nullptr : NEEDS_COLOUR;
    const ToolHeaderResult adaptive = tool_header(
        s, "Adaptive Denoise", &ad.enabled, format_setting("%.2f", ad.smooth_denoise), o);
    if (adaptive.toggled) tool_changed(s, "Adaptive Denoise");
    if (adaptive.open && !s.has_colour) {
        ToolBody body(ad.enabled);
        tool_note(NEEDS_COLOUR_NOTE);
    } else if (adaptive.open) {
        ToolBody body(ad.enabled);
        if (StyledSlider("Smooth Areas##ad", &ad.smooth_denoise, 0.0f, 1.0f, 0.80f, "%.2f",
                         "How much noise is removed in flat regions such as sky."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Shadows##ad", &ad.shadow_denoise, 0.0f, 1.0f, 0.30f, "%.2f",
                         "Extra noise reduction in dark areas."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Shadow Range##ad", &ad.shadow_threshold, 0.0f, 1.0f, 0.25f, "%.2f",
                         "Luminance below which shadow denoise kicks in."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Detail Protect##ad", &ad.detail_protect, 0.0f, 1.0f, 1.00f, "%.2f",
                         "Protection for textured regions. 1 = texture left untouched."))
            s.dirty = true;
        if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
        any_active |= ImGui::IsItemActive();

        if (ImGui::TreeNode("Detection##ad")) {
            if (StyledSlider("Structure Scale##ad", &ad.structure_radius, 1.0f, 8.0f, 3.0f, "%.1f",
                             "Analysis window for detecting detail; also the margin\n"
                             "of untouched noise kept around edges."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
            any_active |= ImGui::IsItemActive();

            if (StyledSlider("Detail Threshold##ad", &ad.detail_threshold, 0.2f, 4.0f, 1.0f, "%.2f",
                             "Detail-to-noise ratio treated as texture\n"
                             "(lower = more areas protected)."))
                s.dirty = true;
            if (ImGui::IsItemActive()) s.last_active_control = "Adaptive Denoise";
            any_active |= ImGui::IsItemActive();

            ImGui::TreePop();
        }
    }

    static const char* mode_labels[] = { "Wavelet", "BM3D", "BM3D (CPU)" };
    static const char* mode_status[] = { "Wavelet", "BM3D", "BM3D CPU" };
    int mode_idx = 0;
    if (u.denoise_mode == raw_mono::DenoiseMode::bm3d_gpu) mode_idx = 1;
    else if (u.denoise_mode == raw_mono::DenoiseMode::bm3d) mode_idx = 2;
    o = {};
    o.step = WorkStep::denoise;
    const ToolHeaderResult denoise = tool_header(
        s, "Denoise", &u.denoise_enabled,
        mode_status[mode_idx] + format_setting(" %.2f", u.denoise_strength), o);
    if (denoise.toggled) {
        if (u.denoise_enabled && u.denoise_strength <= 0.0f)
            u.denoise_strength = 1.0f;
        tool_changed(s, "Denoise");
    }
    if (denoise.open) {
        ToolBody body(u.denoise_enabled);
        if (StyledSlider("Strength##denoise", &s.dp.user.denoise_strength, 0.01f, 2.0f, 1.0f, "%.2f",
                         "Noise reduction intensity. Higher = smoother but may lose fine detail.")) {
            s.dirty = true;
            s.hist_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Denoise";
        any_active |= ImGui::IsItemActive();

        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("Algorithm").x
                                - ImGui::GetStyle().ItemInnerSpacing.x);
        if (ImGui::Combo("Algorithm##denoise", &mode_idx, mode_labels, 3)) {
            static constexpr raw_mono::DenoiseMode mode_map[] = {
                raw_mono::DenoiseMode::wavelet,
                raw_mono::DenoiseMode::bm3d_gpu,
                raw_mono::DenoiseMode::bm3d,
            };
            s.dp.user.denoise_mode = mode_map[mode_idx];
            tool_changed(s, "denoise_mode");
        }
        WidgetTooltip("Wavelet is fast. BM3D uses GPU compute. BM3D (CPU) is a CPU fallback.");

        if (s.dp.user.denoise_mode == raw_mono::DenoiseMode::wavelet) {
            if (ImGui::Checkbox("Edge-aware##denoise", &s.dp.user.denoise_edge_aware)) {
                tool_changed(s, "denoise_edge_aware");
            }
            WidgetTooltip("Preserves sharp edges during noise reduction. Disable for faster processing.");
        }
    }
}

void draw_sharpening_section(DrawState& s, bool& any_active)
{
    UserParams& u = s.dp.user;

    // Capture sharpen: Richardson-Lucy deconvolution of the capture blur
    const bool have_auto = s.auto_sharpen_sigma > 0.0f;
    const float auto_radius = have_auto ? s.auto_sharpen_sigma
                                        : raw_mono::AUTO_RADIUS_FALLBACK;
    float radius = u.sharpen_auto ? auto_radius : u.sharpen_sigma;
    auto sharpen_slider_active = [&]() {
        if (ImGui::IsItemActive()) s.last_active_control = "Capture Sharpen";
        any_active |= ImGui::IsItemActive();
    };
    ToolOptions o;
    o.step = WorkStep::capture_sharpen;
    o.tooltip = "Undoes the blur added at capture (lens, anti-aliasing filter, "
                "pixel size, demosaicing) by Richardson-Lucy deconvolution. "
                "Unlike Structure or Clarity it restores detail rather than "
                "adding contrast. Noise-adaptive like Pixel Sharpen: areas "
                "with no detail beyond noise are left alone.";
    const ToolHeaderResult capture = tool_header(
        s, "Capture Sharpen", &u.sharpen_enabled,
        format_setting(u.sharpen_auto ? "%.2f px auto" : "%.2f px", radius), o);
    if (capture.toggled) {
        // Turned on with no radius: nothing would happen
        if (u.sharpen_enabled && u.sharpen_sigma <= 0.0f)
            u.sharpen_auto = true;
        tool_changed(s, "Capture Sharpen");
    }
    if (capture.open) {
        ToolBody body(u.sharpen_enabled);
        // One slider for both modes: under auto it shows the measured radius,
        // which is also its default. Moving it sets a manual radius;
        // resetting it (right-click) goes back to auto.
        const bool radius_changed = StyledSlider(
            "Radius##sharpen", &radius, 0.2f, 1.5f, auto_radius,
            u.sharpen_auto ? "%.2f px (auto)" : "%.2f px",
            have_auto
            ? "Width (Gaussian sigma) of the blur to undo. Too large a radius "
              "gives halos and boosts noise.\nAuto is the blur measured from "
              "the raw data, at the tick mark. Right-click the slider to go "
              "back to it."
            : "Width (Gaussian sigma) of the blur to undo. Too large a radius "
              "gives halos and boosts noise.\nThe blur cannot be measured for "
              "this image, so auto is 0.50 px, at the tick mark. Right-click "
              "the slider to go back to it.");
        if (radius_changed) {
            u.sharpen_auto = (radius == auto_radius);
            if (!u.sharpen_auto) u.sharpen_sigma = radius;
            s.dirty = true;
            s.hist_dirty = true;
            // A drag is recorded on release; a reset has no release.
            if (!ImGui::IsItemActive()) tool_changed(s, "Capture Sharpen");
        }
        sharpen_slider_active();

        if (StyledSliderInt("Iterations##sharpen", &u.sharpen_iterations, 1, 20, 5,
                            "More iterations recover more detail, with more "
                            "ringing and noise."))
            s.dirty = true, s.hist_dirty = true;
        sharpen_slider_active();

        if (StyledSlider("Damping##sharpen", &u.sharpen_damping, 0.0f, 1.0f, 0.0f, "%.2f",
                         "Blends the result back toward the unsharpened image. "
                         "0 = full deconvolution, 1 = none."))
            s.dirty = true, s.hist_dirty = true;
        sharpen_slider_active();

        if (StyledSlider("Edge range##sharpen", &u.sharpen_range_sigma, 0.0f, 0.1f, 0.02f, "%.3f",
                         "Halo control: corrections do not spread across edges "
                         "with more contrast than this (fraction of white). "
                         "Smaller = fewer halos; 0 = off."))
            s.dirty = true, s.hist_dirty = true;
        sharpen_slider_active();
    }

    o = {};
    o.step = WorkStep::pixel_sharpen;
    o.tooltip = "Crisps the finest, pixel-level detail after demosaicing. "
                "Noise-adaptive: areas with no detail beyond noise (sky, smooth "
                "tones) are left alone.";
    const ToolHeaderResult pixel = tool_header(
        s, "Pixel Sharpen", &u.pixel_sharpen_enabled,
        format_setting("%.2f", u.pixel_sharpen_amount), o);
    if (pixel.toggled) tool_changed(s, "Pixel Sharpen");
    if (pixel.open) {
        ToolBody body(u.pixel_sharpen_enabled);
        if (StyledSlider("Amount##pixel_sharpen", &s.dp.user.pixel_sharpen_amount,
                         0.0f, raw_mono::PIXEL_SHARPEN_MAX, raw_mono::PIXEL_SHARPEN_DEFAULT, "%.2f",
                         "Strength of the 3x3 sharpen on detail. High values make "
                         "fine texture such as grass look gritty.")) {
            s.dirty = true;
            s.hist_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = "Pixel Sharpen";
        any_active |= ImGui::IsItemActive();
    }
}

void draw_split_tone_section(DrawState& s, bool mask_mode,
                             MaskAdjustments* ma, const std::string& mask_name,
                             bool& any_active)
{
    SplitToneParams* st = (mask_mode && ma) ? &ma->split_tone : &s.dp.user.split_tone;
    std::string ctrl_name = (mask_mode && ma)
        ? mask_name + " Color Tint" : std::string("Color Tint");

    for (int z = 0; z < 5; ++z) {
        ImGui::PushID(z + 3000);
        auto& zone = st->zone(z);

        ImGui::TextUnformatted(z == 0 ? "Global" : zone_group_names[z - 1]);

        bool hue_changed = HueBar("##hue", &zone.hue, ImGui::GetContentRegionAvail().x, zone.saturation);
        if (hue_changed) {
            s.dirty = true;
            s.render_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = ctrl_name;
        any_active |= ImGui::IsItemActive();

        if (StyledSlider("Sat", &zone.saturation, 0.0f, 1.0f, 0.0f)) {
            s.dirty = true;
            s.render_dirty = true;
        }
        if (ImGui::IsItemActive()) s.last_active_control = ctrl_name;
        any_active |= ImGui::IsItemActive();

        ImGui::Spacing();
        ImGui::PopID();
    }
}

} // namespace raw_mono

#endif // HAS_PREVIEW
