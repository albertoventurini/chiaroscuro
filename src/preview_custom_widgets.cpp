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

bool StyledSlider(const char* label, float* value, float min, float max,
                  const char* format)
{
    bool changed = false;
    ImGuiID id = ImGui::GetID(label);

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
    float label_w = 80.0f;
    float value_w = 52.0f;
    float slider_w = avail_w - label_w - value_w - ImGui::GetStyle().ItemSpacing.x * 2;
    if (slider_w < 60.0f) slider_w = 60.0f;

    // Label (left)
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(display_label);
    ImGui::SameLine(label_w);

    // Slider (middle)
    ImGui::SetNextItemWidth(slider_w);
    char slider_id[96];
    std::snprintf(slider_id, sizeof(slider_id), "##slider_%s", label);
    if (ImGui::SliderFloat(slider_id, value, min, max, "")) {
        changed = true;
    }

    ImGui::SameLine();

    // Value text (right, click-to-edit)
    if (s_editing_id == id) {
        // Populate buffer on first frame of editing
        if (s_edit_just_opened) {
            std::snprintf(s_edit_buf, sizeof(s_edit_buf), format, *value);
            s_edit_just_opened = false;
            ImGui::SetKeyboardFocusHere();
        }

        ImGui::SetNextItemWidth(value_w);
        char input_id[96];
        std::snprintf(input_id, sizeof(input_id), "##input_%s", label);
        if (ImGui::InputText(input_id, s_edit_buf, sizeof(s_edit_buf),
                             ImGuiInputTextFlags_EnterReturnsTrue
                             | ImGuiInputTextFlags_AutoSelectAll)) {
            float parsed = std::strtof(s_edit_buf, nullptr);
            if (parsed >= min && parsed <= max) {
                *value = parsed;
                changed = true;
            }
            s_editing_id = 0;
        }
        // Close on deactivation (click elsewhere, tab out, etc.)
        if (ImGui::IsItemDeactivated()) {
            s_editing_id = 0;
        }
    } else {
        // Clickable value text
        char val_text[32];
        std::snprintf(val_text, sizeof(val_text), format, *value);

        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.3f, 0.3f, 0.3f, 0.5f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.3f, 0.3f, 0.3f, 0.7f));

        char btn_id[96];
        std::snprintf(btn_id, sizeof(btn_id), "%s##val_%s", val_text, label);
        if (ImGui::SmallButton(btn_id)) {
            s_editing_id = id;
            s_edit_just_opened = true;
        }

        ImGui::PopStyleColor(3);
    }

    return changed;
}

bool StyledSection(const char* label, bool default_open)
{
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
