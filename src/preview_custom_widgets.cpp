#include "preview_custom_widgets.h"

#if HAS_PREVIEW

#include "imgui.h"
#include "imgui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace raw_mono {

// Track which widget is in edit mode (click-to-edit value text)
static ImGuiID s_editing_id = 0;
static char s_edit_buf[32];
static bool s_edit_just_opened = false;

// Shared implementation for float and int sliders.
// Returns true if value changed.
static bool styled_slider_impl(const char* label, float* value, float min, float max,
                                float default_value, const char* format)
{
    bool changed = false;
    ImGuiID id = ImGui::GetID(label);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImGuiStyle& style = ImGui::GetStyle();

    // Strip ## suffix for display label
    const char* display_label = label;
    const char* hash = std::strstr(label, "##");
    char label_buf[64];
    if (hash) {
        int len = static_cast<int>(hash - label);
        if (len > 63) len = 63;
        std::memcpy(label_buf, label, len);
        label_buf[len] = '\0';
        display_label = label_buf;
    }

    float avail_w = ImGui::GetContentRegionAvail().x;

    // --- Row 1: label (left) + value (right) ---
    {
        char val_text[32];
        std::snprintf(val_text, sizeof(val_text), format, *value);
        float val_text_w = ImGui::CalcTextSize(val_text).x;

        // Label on the left
        ImGui::TextUnformatted(display_label);
        ImGui::SameLine(avail_w - val_text_w);

        // Value on the right — click to edit
        if (s_editing_id == id) {
            if (s_edit_just_opened) {
                std::snprintf(s_edit_buf, sizeof(s_edit_buf), format, *value);
                s_edit_just_opened = false;
                ImGui::SetKeyboardFocusHere();
            }
            ImGui::SetNextItemWidth(val_text_w + 16.0f);
            char input_id[96];
            std::snprintf(input_id, sizeof(input_id), "##input_%s", label);
            if (ImGui::InputText(input_id, s_edit_buf, sizeof(s_edit_buf),
                                 ImGuiInputTextFlags_EnterReturnsTrue
                                 | ImGuiInputTextFlags_AutoSelectAll)) {
                float parsed = std::strtof(s_edit_buf, nullptr);
                *value = parsed;
                changed = true;
                s_editing_id = 0;
            }
            if (ImGui::IsItemDeactivated())
                s_editing_id = 0;
        } else {
            // Tint value text when outside the slider's visual range
            bool out_of_range = (*value < min || *value > max);
            if (out_of_range)
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.7f, 0.2f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.3f, 0.3f, 0.3f, 0.5f));
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.3f, 0.3f, 0.3f, 0.7f));
            char btn_id[96];
            std::snprintf(btn_id, sizeof(btn_id), "%s##val_%s", val_text, label);
            if (ImGui::SmallButton(btn_id)) {
                s_editing_id = id;
                s_edit_just_opened = true;
            }
            ImGui::PopStyleColor(out_of_range ? 4 : 3);
        }
    }

    // --- Row 2: custom-drawn thin track + circle thumb ---
    {
        constexpr float TRACK_H    = 3.0f;   // track thickness
        constexpr float THUMB_R    = 6.0f;   // thumb radius
        constexpr float ROW_H      = THUMB_R * 2.0f + 2.0f; // total row height
        constexpr float TRACK_PAD  = THUMB_R;  // horizontal padding so thumb doesn't clip

        ImVec2 pos = ImGui::GetCursorScreenPos();
        float track_x0 = pos.x + TRACK_PAD;
        float track_x1 = pos.x + avail_w - TRACK_PAD;
        float track_w  = track_x1 - track_x0;
        float center_y = pos.y + ROW_H * 0.5f;

        // Track line
        ImU32 track_col   = IM_COL32(80, 80, 80, 200);
        ImU32 track_hi    = IM_COL32(90, 140, 200, 230);
        float t = (max > min) ? std::clamp((*value - min) / (max - min), 0.0f, 1.0f) : 0.0f;
        float thumb_x = track_x0 + t * track_w;

        // Filled portion (left of thumb)
        dl->AddRectFilled(ImVec2(track_x0, center_y - TRACK_H * 0.5f),
                          ImVec2(thumb_x,  center_y + TRACK_H * 0.5f),
                          track_hi, 1.0f);
        // Unfilled portion (right of thumb)
        dl->AddRectFilled(ImVec2(thumb_x,  center_y - TRACK_H * 0.5f),
                          ImVec2(track_x1, center_y + TRACK_H * 0.5f),
                          track_col, 1.0f);

        // Default-value tick mark
        if (default_value >= min && default_value <= max) {
            float dt = (max > min) ? (default_value - min) / (max - min) : 0.0f;
            float def_x = track_x0 + dt * track_w;
            dl->AddRectFilled(ImVec2(def_x - 0.5f, center_y - TRACK_H - 1.0f),
                              ImVec2(def_x + 0.5f, center_y + TRACK_H + 1.0f),
                              IM_COL32(160, 160, 160, 140));
        }

        // Invisible button for interaction
        char ib_id[96];
        std::snprintf(ib_id, sizeof(ib_id), "##track_%s", label);
        ImGui::InvisibleButton(ib_id, ImVec2(avail_w, ROW_H));
        bool hovered = ImGui::IsItemHovered();
        bool active  = ImGui::IsItemActive();

        // Custom double-click detection with generous timeout (500ms)
        static ImGuiID s_reset_id = 0;
        static ImGuiID s_last_click_id = 0;
        static float   s_last_click_time = -1.0f;
        constexpr float DOUBLE_CLICK_TIME = 0.5f;

        bool double_clicked = false;
        if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            float now = (float)ImGui::GetTime();
            if (s_last_click_id == id && (now - s_last_click_time) < DOUBLE_CLICK_TIME) {
                double_clicked = true;
                s_last_click_id = 0;
                s_last_click_time = -1.0f;
            } else {
                s_last_click_id = id;
                s_last_click_time = now;
            }
        }

        if (double_clicked) {
            *value = std::clamp(default_value, min, max);
            changed = true;
            s_reset_id = id;
        } else if (s_reset_id == id) {
            // Wait for mouse release before allowing drag again
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
                s_reset_id = 0;
        }
        // Drag / click (suppressed while reset is active)
        else if (active) {
            float mx = ImGui::GetIO().MousePos.x;
            float new_t = std::clamp((mx - track_x0) / track_w, 0.0f, 1.0f);
            float new_val = min + new_t * (max - min);
            if (new_val != *value) {
                *value = new_val;
                changed = true;
            }
        }

        // Recompute thumb position after potential change
        t = (max > min) ? std::clamp((*value - min) / (max - min), 0.0f, 1.0f) : 0.0f;
        thumb_x = track_x0 + t * track_w;

        // Thumb circle
        ImU32 thumb_col = active  ? IM_COL32(255, 255, 255, 255)
                        : hovered ? IM_COL32(220, 220, 220, 255)
                                  : IM_COL32(190, 190, 190, 255);
        dl->AddCircleFilled(ImVec2(thumb_x, center_y), THUMB_R, thumb_col);
    }

    // Small spacing after the widget
    ImGui::Spacing();

    return changed;
}

bool StyledSlider(const char* label, float* value, float min, float max,
                  float default_value, const char* format)
{
    return styled_slider_impl(label, value, min, max, default_value, format);
}

bool StyledSliderInt(const char* label, int* value, int min, int max,
                     int default_value)
{
    float fval = static_cast<float>(*value);
    float fmin = static_cast<float>(min);
    float fmax = static_cast<float>(max);
    float fdef = static_cast<float>(default_value);
    bool changed = styled_slider_impl(label, &fval, fmin, fmax, fdef, "%.0f");
    if (changed) {
        *value = static_cast<int>(std::round(fval));
        *value = std::clamp(*value, min, max);
    }
    return changed;
}

bool StyledSection(const char* label, bool default_open)
{
    // Subtle separator line between sections
    ImVec2 pos = ImGui::GetCursorScreenPos();
    float width = ImGui::GetContentRegionAvail().x;
    ImGui::GetWindowDrawList()->AddLine(
        ImVec2(pos.x, pos.y),
        ImVec2(pos.x + width, pos.y),
        IM_COL32(255, 255, 255, 20), 1.0f);
    ImGui::Spacing();

    ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.18f, 0.18f, 0.18f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.24f, 0.24f, 0.24f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.22f, 0.22f, 0.22f, 1.0f));

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_CollapsingHeader;
    if (default_open) flags |= ImGuiTreeNodeFlags_DefaultOpen;

    bool open = ImGui::CollapsingHeader(label, flags);

    ImGui::PopStyleColor(3);
    return open;
}

static ImU32 hue_to_rgb_col(float h, float s) {
    float hh = h / 60.0f;
    if (hh >= 6.0f) hh = 0.0f;
    int i = static_cast<int>(hh);
    float f = hh - i;
    float v = 1.0f;
    float p = v * (1.0f - s);
    float q = v * (1.0f - s * f);
    float t = v * (1.0f - s * (1.0f - f));
    float r, g, b;
    switch (i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default:r = v; g = p; b = q; break;
    }
    return IM_COL32(static_cast<int>(r * 255), static_cast<int>(g * 255),
                    static_cast<int>(b * 255), 255);
}

bool HueBar(const char* label, float* hue, float width, float saturation)
{
    bool changed = false;

    ImVec2 pos = ImGui::GetCursorScreenPos();
    float bar_h = 16.0f;
    ImDrawList* dl = ImGui::GetWindowDrawList();

    // Draw rainbow gradient using 6 segments
    int segments = 6;
    float seg_w = width / segments;
    for (int i = 0; i < segments; ++i) {
        float h0 = 360.0f * i / segments;
        float h1 = 360.0f * (i + 1) / segments;
        ImVec2 p0(pos.x + i * seg_w, pos.y);
        ImVec2 p1(pos.x + (i + 1) * seg_w, pos.y + bar_h);
        ImU32 c0 = hue_to_rgb_col(h0, 1.0f);
        ImU32 c1 = hue_to_rgb_col(h1, 1.0f);
        dl->AddRectFilledMultiColor(p0, p1, c0, c1, c1, c0);
    }

    // Border
    dl->AddRect(pos, ImVec2(pos.x + width, pos.y + bar_h),
                IM_COL32(100, 100, 100, 180));

    // Cursor marker at current hue
    float cursor_x = pos.x + (*hue / 360.0f) * width;
    dl->AddLine(ImVec2(cursor_x, pos.y - 1),
                ImVec2(cursor_x, pos.y + bar_h + 1),
                IM_COL32(255, 255, 255, 255), 2.0f);

    // Invisible button for interaction
    ImGui::InvisibleButton(label, ImVec2(width, bar_h));
    bool hovered = ImGui::IsItemHovered();
    bool active = ImGui::IsItemActive();

    if (active) {
        float mx = ImGui::GetIO().MousePos.x - pos.x;
        float new_hue = std::clamp(mx / width, 0.0f, 1.0f) * 360.0f;
        if (new_hue != *hue) {
            *hue = new_hue;
            changed = true;
        }
    }

    // Small colour swatch showing current hue at current saturation
    {
        ImVec2 swatch_pos = ImGui::GetCursorScreenPos();
        float swatch_h = 8.0f;
        ImU32 swatch_col = (saturation > 0.0f)
            ? hue_to_rgb_col(*hue, saturation)
            : IM_COL32(128, 128, 128, 255);
        dl->AddRectFilled(swatch_pos,
                          ImVec2(swatch_pos.x + width, swatch_pos.y + swatch_h),
                          swatch_col);
        ImGui::Dummy(ImVec2(width, swatch_h));
    }

    return changed;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
