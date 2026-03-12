#include "preview_custom_widgets.h"

#if HAS_PREVIEW

#include "imgui.h"
#include "imgui_internal.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace raw_mono {

// Track which widget is in edit mode (click-to-edit value text)
static ImGuiID s_editing_id = 0;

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
        // Inline InputFloat
        static char edit_buf[32];
        static bool edit_just_opened = false;

        if (edit_just_opened) {
            std::snprintf(edit_buf, sizeof(edit_buf), format, *value);
            edit_just_opened = false;
        }

        ImGui::SetNextItemWidth(value_w);
        char input_id[96];
        std::snprintf(input_id, sizeof(input_id), "##input_%s", label);
        if (ImGui::InputText(input_id, edit_buf, sizeof(edit_buf),
                             ImGuiInputTextFlags_EnterReturnsTrue
                             | ImGuiInputTextFlags_AutoSelectAll)) {
            float parsed = std::strtof(edit_buf, nullptr);
            if (parsed >= min && parsed <= max) {
                *value = parsed;
                changed = true;
            }
            s_editing_id = 0;
        }
        // Close on click elsewhere
        if (!ImGui::IsItemActive() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            s_editing_id = 0;
        }
        // Auto-focus on first frame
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
            // Set up the edit buffer
            static char edit_buf[32];
            std::snprintf(edit_buf, sizeof(edit_buf), format, *value);
            // s_editing_id set; next frame will show InputText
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

} // namespace raw_mono

#endif // HAS_PREVIEW
