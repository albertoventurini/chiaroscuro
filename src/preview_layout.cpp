#include "preview_layout.h"

#if HAS_PREVIEW

#include "preview_state.h"
#include "preview_crop.h"
#include "preview_custom_widgets.h"
#include "raw_mono/presets.h"
#include "raw_mono/filters.h"

#include "logo_data.h"

#include "imgui.h"
#include "../third_party/fonts/IconsFontAwesome6.h"

#include <cstdio>
#include <cstring>

namespace raw_mono {

static constexpr float HISTORY_COLLAPSED_W = 32.0f;

// Forward declarations for section drawing functions (in preview_widgets.cpp)
void draw_histogram_curve_section(DrawState& s);
void draw_filter_section(DrawState& s, bool& any_active);
void draw_hue_mixer_section(DrawState& s, bool& any_active);
void draw_preset_section(DrawState& s);
void draw_basic_section(DrawState& s, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_tone_section(DrawState& s, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_zones_section(DrawState& s, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_effects_section(DrawState& s, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_grain_section(DrawState& s, bool& any_active);
void draw_coating_section(DrawState& s, bool& any_active);
void draw_lens_shake_section(DrawState& s, bool& any_active);
void draw_noise_section(DrawState& s, bool& any_active);
void draw_sharpening_section(DrawState& s, bool& any_active);
void draw_split_tone_section(DrawState& s, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_history_panel(DrawState& s);

// Empirical bits-per-pixel estimate for grayscale JPEG at a given quality.
static float estimate_bpp(int quality, bool rgb)
{
    // Piecewise linear interpolation from measured grayscale JPEG data.
    struct Point { float q, bpp; };
    static constexpr Point pts[] = {
        {  5, 0.04f}, { 10, 0.06f}, { 20, 0.10f}, { 30, 0.14f},
        { 40, 0.18f}, { 50, 0.24f}, { 60, 0.32f}, { 70, 0.45f},
        { 80, 0.65f}, { 85, 0.80f}, { 90, 1.00f}, { 92, 1.15f},
        { 95, 1.60f}, { 98, 2.50f}, {100, 3.50f},
    };
    static constexpr int N = sizeof(pts) / sizeof(pts[0]);
    float q = static_cast<float>(quality);
    if (q <= pts[0].q) return pts[0].bpp * (rgb ? 2.5f : 1.0f);
    for (int i = 1; i < N; ++i) {
        if (q <= pts[i].q) {
            float t = (q - pts[i-1].q) / (pts[i].q - pts[i-1].q);
            float bpp = pts[i-1].bpp + t * (pts[i].bpp - pts[i-1].bpp);
            return bpp * (rgb ? 2.5f : 1.0f);
        }
    }
    return pts[N-1].bpp * (rgb ? 2.5f : 1.0f);
}

static void draw_export_dialog(DrawState& s)
{
    auto& ex = s.export_settings;
    if (!ex.show_dialog) return;

    ImGui::OpenPopup("Export JPEG");

    // Fixed width, auto height — no rescale flicker.
    constexpr float DIALOG_W = 460.0f;
    ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(DIALOG_W, 0), ImVec2(DIALOG_W, FLT_MAX));

    if (ImGui::BeginPopupModal("Export JPEG", nullptr,
                                ImGuiWindowFlags_AlwaysAutoResize
                                | ImGuiWindowFlags_NoMove)) {

        // Escape cancels
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ex.show_dialog = false;
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            return;
        }

        // --- Output path ---
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Output");
        ImGui::SameLine(70);
        // Show filename only, full path in tooltip
        const char* display_path = ex.output_path.c_str();
        const char* slash = std::strrchr(display_path, '/');
        if (!slash) slash = std::strrchr(display_path, '\\');
        const char* filename = slash ? slash + 1 : display_path;

        float avail = ImGui::GetContentRegionAvail().x - 80.0f;
        ImGui::SetNextItemWidth(avail);
        char buf[512];
        std::snprintf(buf, sizeof(buf), "%s", filename);
        ImGui::InputText("##path", buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
        if (ImGui::IsItemHovered() && !ex.output_path.empty())
            ImGui::SetTooltip("%s", ex.output_path.c_str());
        ImGui::SameLine();
        if (ImGui::Button("Browse")) {
            ex.browse_requested = true;
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        // --- Quality slider (project StyledSliderInt) ---
        StyledSliderInt("Quality", &ex.quality, 1, 100, 92);

        // --- Scale slider (project StyledSliderInt) ---
        int scale_pct = static_cast<int>(ex.scale * 100.0f + 0.5f);
        if (StyledSliderInt("Scale %", &scale_pct, 10, 100, 100)) {
            ex.scale = static_cast<float>(scale_pct) / 100.0f;
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        // --- Output dimensions ---
        int out_w = static_cast<int>(ex.full_w * ex.scale + 0.5f);
        int out_h = static_cast<int>(ex.full_h * ex.scale + 0.5f);
        if (out_w < 1) out_w = 1;
        if (out_h < 1) out_h = 1;

        ImGui::TextUnformatted("Output size");
        ImGui::SameLine(110);
        ImGui::Text("%d \xc3\x97 %d", out_w, out_h);  // UTF-8 ×

        // --- Estimated file size ---
        bool has_split_tone = s.dp.user.split_tone.is_active();
        float bpp = estimate_bpp(ex.quality, has_split_tone);
        float bytes = static_cast<float>(out_w) * out_h * bpp / 8.0f;
        ImGui::TextUnformatted("Est. file size");
        ImGui::SameLine(110);
        if (bytes >= 1024.0f * 1024.0f)
            ImGui::Text("~%.1f MB", bytes / (1024.0f * 1024.0f));
        else
            ImGui::Text("~%.0f KB", bytes / 1024.0f);

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        // --- Buttons ---
        float button_w = 90.0f;
        float total_w = button_w * 2 + ImGui::GetStyle().ItemSpacing.x;
        ImGui::SetCursorPosX((ImGui::GetWindowSize().x - total_w) * 0.5f);

        if (ImGui::Button("Cancel", ImVec2(button_w, 0))) {
            ex.show_dialog = false;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        bool can_export = !ex.output_path.empty();
        if (!can_export) ImGui::BeginDisabled();
        if (ImGui::Button("Export", ImVec2(button_w, 0))) {
            ex.do_export = true;
            ex.show_dialog = false;
            ImGui::CloseCurrentPopup();
        }
        if (!can_export) ImGui::EndDisabled();

        ImGui::EndPopup();
    }
}

ViewportRect draw_layout(DrawState& s, int scene_w, int scene_h)
{
    ImGuiIO& io = ImGui::GetIO();
    float win_w = io.DisplaySize.x;
    float win_h = io.DisplaySize.y;

    // Layout constants
    float toolbar_h = 36.0f;
    float right_panel_w = s.right_panel_width;
    float left_panel_w = s.history_panel_open ? s.left_panel_width : HISTORY_COLLAPSED_W;

    // --- Top Toolbar ---
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(win_w, toolbar_h));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 6));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_TitleBg));
    ImGui::Begin("##toolbar", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
                 | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar
                 | ImGuiWindowFlags_NoScrollWithMouse
                 | ImGuiWindowFlags_NoBringToFrontOnFocus);

    // Open button — always active
    if (ImGui::Button(ICON_FA_FOLDER_OPEN "##open_file")) {
        s.open_file_requested = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open file");
    ImGui::SameLine();

    if (s.has_image) {
        // Export button
        if (ImGui::Button(ICON_FA_FILE_EXPORT "##export")) {
            s.export_requested = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Export JPEG");
        ImGui::SameLine();
        ImGui::TextDisabled("|");
        ImGui::SameLine();

        // Zoom controls
        if (ImGui::Button("Fit")) {
            s.toolbar_fit_zoom = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Fit to window (F)");
        ImGui::SameLine();
        if (ImGui::Button("100%")) {
            s.toolbar_100_zoom = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("100%% zoom (1)");
        ImGui::SameLine();
        if (ImGui::Button("+")) {
            s.toolbar_zoom_in = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("-")) {
            s.toolbar_zoom_out = true;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%.0f%%", s.current_zoom_pct);

        // Background work: step name and progress bar
        if (!s.job_label.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::TextUnformatted(s.job_label.c_str());
            ImGui::SameLine();
            const ImVec2 size(180.0f, 0.0f);
            ImGui::ProgressBar(s.job_fraction, size, "");
            ImGui::SameLine();
            ImGui::Text("%d%%", static_cast<int>(s.job_fraction * 100.0f));
        } else if (!s.status_text.empty()) {
            ImGui::SameLine();
            ImGui::TextDisabled("|");
            ImGui::SameLine();
            ImGui::TextDisabled("%s", s.status_text.c_str());
        }

        // Right-aligned: crop + mask mode toggles
        float right_x = win_w - 80.0f;
        ImGui::SameLine(right_x);

        // Crop mode toggle
        {
            bool was_active = s.crop_mode;
            if (was_active) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.29f, 0.56f, 0.85f, 0.7f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.35f, 0.65f, 0.95f, 0.8f));
            }
            if (ImGui::Button(ICON_FA_CROP "##crop_toggle")) {
                s.crop_mode = !s.crop_mode;
                if (s.crop_mode) s.mask_mode = false; // mutually exclusive
                s.render_dirty = true;
            }
            if (was_active) ImGui::PopStyleColor(2);
            // Active crop badge: small dot when crop is active but mode is off
            if (!s.crop_mode && !s.dp.user.crop.is_full()) {
                ImVec2 btn_max = ImGui::GetItemRectMax();
                ImGui::GetForegroundDrawList()->AddCircleFilled(
                    ImVec2(btn_max.x - 2.0f, btn_max.y - ImGui::GetItemRectSize().y + 2.0f),
                    4.0f, IM_COL32(100, 180, 255, 255));
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Crop (C)");
        }

        ImGui::SameLine();

        // Mask mode toggle
        {
            bool was_active = s.mask_mode;
            if (was_active) {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.29f, 0.56f, 0.85f, 0.7f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.35f, 0.65f, 0.95f, 0.8f));
            }
            if (ImGui::Button(ICON_FA_LAYER_GROUP "##mask_toggle")) {
                s.mask_mode = !s.mask_mode;
                if (s.mask_mode) s.crop_mode = false; // mutually exclusive
                s.render_dirty = true;
            }
            if (was_active) ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Mask mode (M)");
        }
    }

    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();

    // --- Left Panel (History) — only when image loaded ---
    float left_start = 0.0f;
    float content_y = toolbar_h;
    float content_h = win_h - toolbar_h;

    if (s.has_image) {
        if (s.history_panel_open) {
            ImGui::SetNextWindowPos(ImVec2(0, content_y));
            ImGui::SetNextWindowSize(ImVec2(left_panel_w, content_h));
            ImGui::Begin("##history_panel", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
                         | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse
                         | ImGuiWindowFlags_NoBringToFrontOnFocus);

            ImGui::Text(ICON_FA_CLOCK_ROTATE_LEFT " History");
            ImGui::SameLine(left_panel_w - 30.0f);
            if (ImGui::SmallButton(ICON_FA_XMARK "##close_history")) {
                s.history_panel_open = false;
                s.render_dirty = true;
            }
            ImGui::Separator();
            draw_history_panel(s);

            ImGui::End();
            left_start = left_panel_w;
        } else {
            // Collapsed: thin strip with icon
            ImGui::SetNextWindowPos(ImVec2(0, content_y));
            ImGui::SetNextWindowSize(ImVec2(HISTORY_COLLAPSED_W, content_h));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImGui::GetStyleColorVec4(ImGuiCol_TitleBg));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 8));
            ImGui::Begin("##history_collapsed", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
                         | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar
                         | ImGuiWindowFlags_NoBringToFrontOnFocus);

            // Centre the button horizontally
            float btn_w = ImGui::CalcTextSize(ICON_FA_CLOCK_ROTATE_LEFT).x
                        + ImGui::GetStyle().FramePadding.x * 2.0f;
            ImGui::SetCursorPosX((HISTORY_COLLAPSED_W - btn_w) * 0.5f);
            if (ImGui::Button(ICON_FA_CLOCK_ROTATE_LEFT "##expand_history")) {
                s.history_panel_open = true;
                s.render_dirty = true;
            }

            ImGui::End();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();
            left_start = HISTORY_COLLAPSED_W;
        }
    }

    // --- Right Panel (Controls) — only when image loaded ---
    float right_start = win_w;
    if (s.has_image) {
        right_start = win_w - right_panel_w;
        ImGui::SetNextWindowPos(ImVec2(right_start, content_y));
        ImGui::SetNextWindowSize(ImVec2(right_panel_w, content_h));
        ImGui::Begin("##controls_panel", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
                     | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse
                     | ImGuiWindowFlags_NoBringToFrontOnFocus);

        // Interaction tracking
        bool was_interacting = s.interacting;
        s.interacting = false;
        bool any_active = false;
        s.zone_tint = {-1, -1};    // set again below while a zone or group is pointed at
        s.hue_overlay_band = -1;   // set again below while a band slider is hovered

        // Determine mask editing mode
        bool mask_mode = s.mask_mode && s.masks.selected >= 0
                      && s.masks.selected < static_cast<int>(s.masks.masks.size());
        MaskAdjustments* ma = mask_mode
            ? &s.masks.masks[s.masks.selected].adjustments : nullptr;
        std::string mask_name;
        if (mask_mode)
            mask_name = s.masks.masks[s.masks.selected].name;

        // Compute slider width
        float label_w = 80.0f;
        float slider_w = ImGui::GetContentRegionAvail().x - label_w;

        // Always show histogram/curve at top
        draw_histogram_curve_section(s);

        if (s.crop_mode) {
            ImGui::Separator();
            draw_crop_panel(s, slider_w, scene_w, scene_h);
            any_active |= ImGui::IsAnyItemActive();
        } else if (s.mask_mode) {
            // Mask mode: mask list + selected mask adjustments
            ImGui::Separator();
            draw_mask_panel(s);

            if (mask_mode) {
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f),
                                   "Editing: %s", mask_name.c_str());

                if (StyledSection("Basic", false)) {
                    draw_basic_section(s, mask_mode, ma, mask_name, any_active);
                }
                if (StyledSection("Tone", false)) {
                    draw_tone_section(s, mask_mode, ma, mask_name, any_active);
                }
                if (StyledSection("Zones", false)) {
                    draw_zones_section(s, ma, mask_name, any_active);
                }
                if (StyledSection("Effects", false)) {
                    draw_effects_section(s, mask_mode, ma, mask_name, any_active);
                }
                if (StyledSection("Color Tint", false)) {
                    draw_split_tone_section(s, mask_mode, ma, mask_name, any_active);
                }
            }
        } else {
            // Global mode: full controls
            if (StyledSection("Basic", false)) {
                draw_basic_section(s, false, nullptr, "", any_active);
            }
            if (StyledSection("Presets", false)) {
                draw_preset_section(s);
            }
            if (StyledSection("Color Filters", false)) {
                draw_filter_section(s, any_active);
            }
            if (StyledSection("Hue Mixer", false)) {
                draw_hue_mixer_section(s, any_active);
            }
            if (StyledSection("Tone", false)) {
                draw_tone_section(s, false, nullptr, "", any_active);
            }
            if (StyledSection("Zones", false)) {
                draw_zones_section(s, nullptr, "", any_active);
            }
            if (StyledSection("Effects", false)) {
                draw_effects_section(s, false, nullptr, "", any_active);
            }
            draw_grain_section(s, any_active);
            draw_coating_section(s, any_active);
            if (StyledSection("Color Tint", false)) {
                draw_split_tone_section(s, false, nullptr, "", any_active);
            }
            if (StyledSection("Lens & Shake", false)) {
                draw_lens_shake_section(s, any_active);
            }
            if (StyledSection("Noise", false)) {
                draw_noise_section(s, any_active);
            }
            if (StyledSection("Sharpening", false)) {
                draw_sharpening_section(s, any_active);
            }
        }


        // Interaction tracking: push history on release
        s.interacting |= any_active || s.curve_drag.dragging_point >= 0
                      || s.gradient_dragging || s.hue_pick_dragging
                      || s.brush_painting;

        if (was_interacting && !s.interacting) {
            s.dirty = true;
            s.hist_dirty = true;
            if (!s.last_active_control.empty())
                s.history.push(capture_snapshot(s), s.last_active_control);
            s.sidecar_save_pending = true;
        }

        ImGui::End();
    }

    // --- Compute viewport rect ---
    ViewportRect vp;
    vp.x = left_start;
    vp.y = content_y;
    vp.w = right_start - left_start;
    vp.h = content_h;

    // --- Empty state panel (no image loaded, not during async load) ---
    if (!s.has_image && !s.is_loading) {
        // Logo display dimensions (original is LOGO_WIDTH x LOGO_HEIGHT)
        constexpr float logo_aspect = static_cast<float>(LOGO_WIDTH) / LOGO_HEIGHT;
        float logo_display_w = std::min(vp.w * 0.6f, 500.0f);
        float logo_display_h = logo_display_w / logo_aspect;

        float scale = 1.5f;
        float btn_h_est = 24.0f * scale;  // approximate button height
        float spacing = 12.0f;
        float hint_h_est = 16.0f * scale;
        float total_h = logo_display_h + spacing * 2 + btn_h_est + spacing + hint_h_est;

        float panel_w = logo_display_w + 40.0f;  // padding
        float panel_h = total_h + 40.0f;
        float px = vp.x + (vp.w - panel_w) * 0.5f;
        float py = vp.y + (vp.h - panel_h) * 0.5f;
        ImGui::SetNextWindowPos(ImVec2(px, py));
        ImGui::SetNextWindowSize(ImVec2(panel_w, panel_h));
        ImGui::SetNextWindowBgAlpha(0.9f);
        ImGui::Begin("##empty_state", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
                     | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar
                     | ImGuiWindowFlags_NoCollapse
                     | ImGuiWindowFlags_NoBringToFrontOnFocus);

        float avail_w = ImGui::GetContentRegionAvail().x;
        float avail_h = ImGui::GetContentRegionAvail().y;

        // Vertically center all content
        float content_start = ImGui::GetCursorPosY() + (avail_h - total_h) * 0.5f;
        ImGui::SetCursorPosY(content_start);

        // Logo (centered)
        if (s.logo_texture) {
            ImGui::SetCursorPosX((avail_w - logo_display_w) * 0.5f);
            ImGui::Image(reinterpret_cast<ImTextureID>(s.logo_texture),
                         ImVec2(logo_display_w, logo_display_h));
            ImGui::Dummy(ImVec2(0, spacing));
        }

        ImGui::SetWindowFontScale(scale);

        // Open File button (centered)
        {
            const char* btn_label = "Open File...";
            float bw = ImGui::CalcTextSize(btn_label).x + ImGui::GetStyle().FramePadding.x * 2.0f;
            ImGui::SetCursorPosX((avail_w - bw) * 0.5f);
            if (ImGui::Button(btn_label)) {
                s.open_file_requested = true;
            }
        }

        // Drag-and-drop hint
        {
            const char* hint = "or drag and drop a file";
            float hw = ImGui::CalcTextSize(hint).x;
            ImGui::SetCursorPosX((avail_w - hw) * 0.5f);
            ImGui::TextDisabled("%s", hint);
        }

        ImGui::SetWindowFontScale(1.0f);
        ImGui::End();
    }

    // --- Export dialog (modal popup, drawn last) ---
    draw_export_dialog(s);

    return vp;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
