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

// Value text, click to edit.  Draws at the cursor; true once a new value was
// typed.  `amber` marks a value that needs attention.  `shown`: the value to
// print, when that is not the one being edited.
static bool value_text(const char* label, ImGuiID id, float* value, float shown,
                       const char* format, bool amber)
{
    bool changed = false;
    char val_text[32];
    std::snprintf(val_text, sizeof(val_text), format, shown);
    const float val_text_w = ImGui::CalcTextSize(val_text).x;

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
        if (amber)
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
        ImGui::PopStyleColor(amber ? 4 : 3);
    }
    return changed;
}

// Look of a slider track.
struct TrackStyle {
    float thumb_r = 10.0f;
    float row_h   = 22.0f;
    float width   = 0.0f;   // 0 = all there is
    // Filled from the left end, or, for moves around zero, from zero to `mark`
    // in a dim blue and from there to the thumb in a bright one.
    bool  from_zero = false;
    float mark = 0.0f;
    bool  show_mark = false;
};

// Thin track with a circle thumb.  Right-click sets default_value.  Leaves the
// track as ImGui's last item.
static bool slider_track(const char* label, float* value, float min, float max,
                         float default_value, const TrackStyle& st)
{
    bool changed = false;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // Paler while the slider is disabled
    auto col32 = [](int r, int g, int b, int a) { return ImGui::GetColorU32(IM_COL32(r, g, b, a)); };
    const float avail_w = st.width > 0.0f ? st.width : ImGui::GetContentRegionAvail().x;
    constexpr float TRACK_H = 4.0f;         // track thickness
    const float track_pad   = st.thumb_r;   // so the thumb doesn't clip

    ImVec2 pos = ImGui::GetCursorScreenPos();
    float track_x0 = pos.x + track_pad;
    float track_x1 = pos.x + avail_w - track_pad;
    float track_w  = track_x1 - track_x0;
    float center_y = pos.y + st.row_h * 0.5f;

    auto x_of = [&](float v) {
        const float t = (max > min) ? std::clamp((v - min) / (max - min), 0.0f, 1.0f) : 0.0f;
        return track_x0 + t * track_w;
    };
    auto bar = [&](float a, float b, ImU32 col) {
        dl->AddRectFilled(ImVec2(std::min(a, b), center_y - TRACK_H * 0.5f),
                          ImVec2(std::max(a, b), center_y + TRACK_H * 0.5f), col, 1.0f);
    };
    auto tick = [&](float v, float half_w, ImU32 col) {
        dl->AddRectFilled(ImVec2(x_of(v) - half_w, center_y - TRACK_H - 1.0f),
                          ImVec2(x_of(v) + half_w, center_y + TRACK_H + 1.0f), col);
    };

    const ImU32 track_col = col32(80, 80, 80, 200);
    const ImU32 track_hi  = col32(90, 140, 200, 230);
    float thumb_x = x_of(*value);

    if (st.from_zero) {
        const float mark = st.show_mark ? st.mark : 0.0f;
        bar(track_x0, track_x1, track_col);
        bar(x_of(0.0f), x_of(mark), col32(72, 101, 138, 255));
        bar(x_of(mark), thumb_x, st.show_mark ? col32(130, 184, 242, 255) : track_hi);
        tick(0.0f, 0.5f, col32(160, 160, 160, 140));
        if (st.show_mark)
            tick(mark, 1.0f, col32(130, 184, 242, 255));
    } else {
        // Filled portion (left of thumb), unfilled portion (right of thumb)
        bar(track_x0, thumb_x, track_hi);
        bar(thumb_x, track_x1, track_col);
        // Default-value tick mark
        if (default_value >= min && default_value <= max)
            tick(default_value, 0.5f, col32(160, 160, 160, 140));
    }

    // Invisible button for interaction
    char ib_id[96];
    std::snprintf(ib_id, sizeof(ib_id), "##track_%s", label);
    ImGui::InvisibleButton(ib_id, ImVec2(avail_w, st.row_h));
    bool hovered = ImGui::IsItemHovered();
    bool active  = ImGui::IsItemActive();

    // Right-click to reset to default
    if (hovered && ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
        *value = std::clamp(default_value, min, max);
        changed = true;
    }
    // Left-click / drag
    else if (active) {
        float mx = ImGui::GetIO().MousePos.x;
        float new_t = std::clamp((mx - track_x0) / track_w, 0.0f, 1.0f);
        float new_val = min + new_t * (max - min);
        if (new_val != *value) {
            *value = new_val;
            changed = true;
        }
    }

    // Thumb circle, where the value is now
    ImU32 thumb_col = active  ? col32(255, 255, 255, 255)
                    : hovered ? col32(220, 220, 220, 255)
                              : col32(190, 190, 190, 255);
    dl->AddCircleFilled(ImVec2(x_of(*value), center_y), st.thumb_r, thumb_col);
    return changed;
}

// Shared implementation for float and int sliders.
// Returns true if value changed.
static bool styled_slider_impl(const char* label, float* value, float min, float max,
                                float default_value, const char* format,
                                const char* tooltip)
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
    const float indent_x = ImGui::GetCursorPosX() - ImGui::GetStyle().WindowPadding.x;

    // --- Row 1: label (left) + value (right) ---
    {
        char val_text[32];
        std::snprintf(val_text, sizeof(val_text), format, *value);
        float val_text_w = ImGui::CalcTextSize(val_text).x;

        // Label on the left (tooltip shown here, not on the track)
        ImGui::TextUnformatted(display_label);
        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", tooltip);
        ImGui::SameLine(indent_x + avail_w - val_text_w);

        // Value on the right.  Amber when outside the slider's visual range.
        changed |= value_text(label, id, value, *value, format,
                              *value < min || *value > max);
    }

    // --- Row 2: custom-drawn thin track + circle thumb ---
    changed |= slider_track(label, value, min, max, default_value, TrackStyle{});

    // Small spacing after the widget
    ImGui::Spacing();

    return changed;
}

bool StyledSlider(const char* label, float* value, float min, float max,
                  float default_value, const char* format, const char* tooltip)
{
    return styled_slider_impl(label, value, min, max, default_value, format, tooltip);
}

bool StyledSliderInt(const char* label, int* value, int min, int max,
                     int default_value, const char* tooltip)
{
    float fval = static_cast<float>(*value);
    float fmin = static_cast<float>(min);
    float fmax = static_cast<float>(max);
    float fdef = static_cast<float>(default_value);
    bool changed = styled_slider_impl(label, &fval, fmin, fmax, fdef, "%.0f", tooltip);
    if (changed) {
        *value = static_cast<int>(std::round(fval));
        *value = std::clamp(*value, min, max);
    }
    return changed;
}

ZoneRowResult ZoneGroupRow(const char* name, const char* zones, const char* note,
                           bool* open, float* value, const char* tooltip)
{
    ZoneRowResult r;
    ImGui::PushID(name);
    const ImGuiID id = ImGui::GetID("value");
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float line_h = ImGui::GetTextLineHeight();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();

    char val_text[32];
    std::snprintf(val_text, sizeof(val_text), "%+.2f", *value);
    const float val_w = ImGui::CalcTextSize(val_text).x;

    // Arrow, name, zones and note are one button.
    const float zones_x = line_h + ImGui::CalcTextSize(name).x + 8.0f;
    const float note_x = zones_x + ImGui::CalcTextSize(zones).x + 8.0f;
    const float head_w = note_x + ImGui::CalcTextSize(note).x;
    if (ImGui::InvisibleButton("head", ImVec2(std::min(head_w, avail_w - val_w - 8.0f), line_h)))
        *open = !*open;
    r.pointed = ImGui::IsItemHovered();
    const ImU32 text = ImGui::GetColorU32(ImGuiCol_Text);
    ImGui::RenderArrow(dl, ImVec2(p.x, p.y + 1.0f), text, *open ? ImGuiDir_Down : ImGuiDir_Right, 0.8f);
    dl->AddText(ImVec2(p.x + line_h, p.y), text, name);
    dl->AddText(ImVec2(p.x + zones_x, p.y), IM_COL32(150, 150, 150, 255), zones);
    dl->AddText(ImVec2(p.x + note_x, p.y), IM_COL32(130, 184, 242, 255), note);

    ImGui::SameLine(avail_w - val_w);
    r.changed |= value_text("value", id, value, *value, "%+.2f", false);
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", tooltip);

    TrackStyle st;
    st.from_zero = true;
    r.changed |= slider_track("group", value, -1.0f, 1.0f, 0.0f, st);
    r.active = ImGui::IsItemActive();
    *value = std::clamp(*value, -1.0f, 1.0f);
    ImGui::PopID();
    return r;
}

ZoneRowResult ZoneRow(const char* name, float tone, float* value, float groups,
                      float achieved, bool held, const char* tooltip)
{
    ZoneRowResult r;
    ImGui::PushID(name);
    const ImGuiID id = ImGui::GetID("value");
    constexpr float INDENT = 14.0f, PATCH_W = 32.0f, PATCH_H = 20.0f, ROW_H = 24.0f;
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float line_h = ImGui::GetTextLineHeight();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetCursorScreenPos();

    // Patch in the zone's own tone
    const ImVec2 a(p.x + INDENT, p.y + (ROW_H - PATCH_H) * 0.5f);
    const ImVec2 b(a.x + PATCH_W, a.y + PATCH_H);
    ImGui::SetCursorScreenPos(a);
    ImGui::InvisibleButton("patch", ImVec2(PATCH_W, PATCH_H));
    r.pointed = ImGui::IsItemHovered();
    const int grey = static_cast<int>(tone * 255.0f + 0.5f);
    dl->AddRectFilled(a, b, IM_COL32(grey, grey, grey, 255), 2.0f);
    dl->AddRect(a, b, IM_COL32(80, 80, 80, 255), 2.0f);
    const ImVec2 ts = ImGui::CalcTextSize(name);
    dl->AddText(ImVec2(a.x + (PATCH_W - ts.x) * 0.5f, a.y + (PATCH_H - ts.y) * 0.5f),
                tone < 0.45f ? IM_COL32(255, 255, 255, 255) : IM_COL32(0, 0, 0, 255), name);

    const float value_w = ImGui::CalcTextSize("+0.00").x;
    TrackStyle st;
    st.thumb_r = 6.0f;
    st.row_h = ROW_H;
    st.width = avail_w - INDENT - PATCH_W - value_w - 18.0f;
    st.from_zero = true;
    st.mark = groups;
    st.show_mark = true;
    ImGui::SetCursorScreenPos(ImVec2(b.x + 4.0f, p.y));
    r.changed |= slider_track("zone", value, -1.0f, 1.0f, groups, st);
    r.reset = r.changed && ImGui::IsMouseClicked(ImGuiMouseButton_Right);
    r.active = ImGui::IsItemActive();

    ImGui::SetCursorScreenPos(ImVec2(p.x + avail_w - value_w - 10.0f, p.y + (ROW_H - line_h) * 0.5f));
    r.changed |= value_text("value", id, value, achieved, "%+.2f", held);
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", tooltip);

    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + ROW_H));
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    ImGui::PopID();
    return r;
}

int ZoneStrip(int count, const char* const* names, const float* before,
              const float* after, int* pointed)
{
    int clicked = -1;
    *pointed = -1;
    constexpr float BEFORE_H = 12.0f, AFTER_H = 26.0f, LABEL_SIZE = 12.0f;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float w = ImGui::GetContentRegionAvail().x / count;
    const float h = BEFORE_H + AFTER_H + 2.0f + LABEL_SIZE;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImFont* font = ImGui::GetFont();

    ImGui::PushID("zone_strip");
    for (int i = 0; i < count; ++i) {
        // Whole pixels, so that no gap shows between two patches
        const float x0 = std::floor(p.x + i * w), x1 = std::floor(p.x + (i + 1) * w);
        ImGui::PushID(i);
        ImGui::SetCursorScreenPos(ImVec2(x0, p.y));
        if (ImGui::InvisibleButton("patch", ImVec2(x1 - x0, h))) clicked = i;
        const bool hovered = ImGui::IsItemHovered();
        if (hovered) *pointed = i;
        ImGui::PopID();

        const int g0 = static_cast<int>(before[i] * 255.0f + 0.5f);
        const int g1 = static_cast<int>(after[i] * 255.0f + 0.5f);
        dl->AddRectFilled(ImVec2(x0, p.y), ImVec2(x1, p.y + BEFORE_H),
                          IM_COL32(g0, g0, g0, 255));
        dl->AddRectFilled(ImVec2(x0, p.y + BEFORE_H), ImVec2(x1, p.y + BEFORE_H + AFTER_H),
                          IM_COL32(g1, g1, g1, 255));
        const float tw = font->CalcTextSizeA(LABEL_SIZE, 1e6f, 0.0f, names[i]).x;
        dl->AddText(font, LABEL_SIZE,
                    ImVec2((x0 + x1 - tw) * 0.5f, p.y + BEFORE_H + AFTER_H + 2.0f),
                    hovered ? IM_COL32(130, 184, 242, 255) : IM_COL32(180, 180, 180, 255),
                    names[i]);
    }
    ImGui::PopID();
    ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + h));
    ImGui::Dummy(ImVec2(0.0f, 6.0f));
    return clicked;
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

float ToggleSwitchWidth() { return std::floor(ImGui::GetTextLineHeight() * 1.75f); }

bool ToggleSwitch(const char* id, bool* on)
{
    const float h = ImGui::GetTextLineHeight(), w = ToggleSwitchWidth();
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(w, h));
    if (clicked) *on = !*on;
    const bool hovered = ImGui::IsItemHovered();
    const ImU32 track = *on ? (hovered ? IM_COL32(80, 146, 216, 255) : IM_COL32(63, 127, 196, 255))
                            : (hovered ? IM_COL32(110, 110, 110, 255) : IM_COL32(90, 90, 90, 255));
    const ImU32 knob = *on ? IM_COL32(255, 255, 255, 255) : IM_COL32(196, 196, 196, 255);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float r = h * 0.5f;
    dl->AddRectFilled(p, ImVec2(p.x + w, p.y + h), ImGui::GetColorU32(track), r);
    dl->AddCircleFilled(ImVec2(*on ? p.x + w - r : p.x + r, p.y + r), r - 2.0f,
                        ImGui::GetColorU32(knob));
    return clicked;
}

ToolHeaderResult ToolHeader(const char* label, bool* on, const ToolHeaderInfo& info)
{
    ImGui::PushID(label);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float width = ImGui::GetContentRegionAvail().x;
    if (info.section) {   // as StyledSection
        const ImVec2 l = ImGui::GetCursorScreenPos();
        dl->AddLine(l, ImVec2(l.x + width, l.y), IM_COL32(255, 255, 255, 20), 1.0f);
        ImGui::Spacing();
    }

    ImGuiStorage* storage = ImGui::GetStateStorage();
    const ImGuiID open_id = ImGui::GetID("open");
    ToolHeaderResult r{storage->GetBool(open_id, false)};

    const float line_h = ImGui::GetTextLineHeight();
    const float row_h = ImGui::GetFrameHeight() + (info.section ? 0.0f : 4.0f);
    const float pad = info.section ? ImGui::GetStyle().FramePadding.x : 5.0f;
    const float text_y = (row_h - line_h) * 0.5f;
    const float switch_x = pad + line_h + 3.0f;
    const float name_x = switch_x + ToggleSwitchWidth() + 7.0f;
    const ImVec2 p = ImGui::GetCursorScreenPos();

    // Background below the parts, once it is known whether they are hovered
    dl->ChannelsSplit(2);
    dl->ChannelsSetCurrent(1);
    bool clicked = ImGui::InvisibleButton("arrow", ImVec2(switch_x - 2.0f, row_h));
    bool hovered = ImGui::IsItemHovered();
    bool held = ImGui::IsItemActive();
    ImGui::SetCursorScreenPos(ImVec2(p.x + name_x - 4.0f, p.y));
    clicked |= ImGui::InvisibleButton("name", ImVec2(std::max(1.0f, width - name_x + 4.0f), row_h));
    hovered |= ImGui::IsItemHovered();
    held |= ImGui::IsItemActive();
    if (info.tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
        ImGui::SetTooltip("%s", info.tooltip);
    if (clicked) r.open = !r.open;

    // What is on can always be switched off.
    ImGui::SetCursorScreenPos(ImVec2(p.x + switch_x, p.y + text_y));
    ImGui::BeginDisabled(!info.available && !*on);
    if (ToggleSwitch("switch", on)) {
        r.toggled = true;
        r.open = *on;
    }
    ImGui::EndDisabled();
    storage->SetBool(open_id, r.open);

    const ImU32 text = ImGui::GetColorU32(ImGuiCol_Text);
    const float arrow = info.section ? 1.0f : 0.8f;   // as a section's own
    ImGui::RenderArrow(dl, ImVec2(p.x + pad, p.y + text_y + (info.section ? 0.0f : 1.0f)), text,
                       r.open ? ImGuiDir_Down : ImGuiDir_Right, arrow);
    // Drawn as items, so that they are part of the window's text.
    ImGui::SetCursorScreenPos(ImVec2(p.x + name_x, p.y + text_y));
    ImGui::TextUnformatted(label);
    const float name_end = name_x + ImGui::CalcTextSize(label).x + 6.0f;
    const float status_x = std::max(name_end, width - 6.0f - ImGui::CalcTextSize(info.status).x);
    ImGui::SetCursorScreenPos(ImVec2(p.x + status_x, p.y + text_y));
    ImGui::PushStyleColor(ImGuiCol_Text, info.busy ? IM_COL32(130, 184, 242, 255)
                                                   : IM_COL32(165, 165, 165, 255));
    ImGui::TextUnformatted(info.status);
    ImGui::PopStyleColor();

    dl->ChannelsSetCurrent(0);
    const int g = (info.section ? 46 : 56) + (held ? 6 : hovered ? 12 : 0);
    dl->AddRectFilled(p, ImVec2(p.x + width, p.y + row_h), IM_COL32(g, g, g, 255),
                      ImGui::GetStyle().FrameRounding);
    dl->ChannelsMerge();

    ImGui::SetCursorScreenPos(p);
    ImGui::Dummy(ImVec2(width, row_h));
    ImGui::PopID();
    return r;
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
