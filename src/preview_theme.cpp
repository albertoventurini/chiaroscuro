#include "preview_theme.h"

#if HAS_PREVIEW

#include "imgui.h"
#include "../third_party/fonts/IconsFontAwesome6.h"

#include <SDL3/SDL.h>
#include <cstdio>
#include <string>
#include <sys/stat.h>

namespace raw_mono {

static bool file_exists(const std::string& path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

// Resolve font paths: try installed/packaged locations first, then source tree.
static void resolve_font_paths(std::string& roboto_out, std::string& fa_out)
{
    const char* bp = SDL_GetBasePath();
    std::string base = bp ? bp : "";

    struct FontPaths { std::string roboto, fa; };
    FontPaths candidates[] = {
        // Linux installed (FHS / AppImage): <exe>/../share/chiaroscuro/fonts/
        { base + "../share/chiaroscuro/fonts/Roboto-Medium.ttf",
          base + "../share/chiaroscuro/fonts/fa-solid-900.ttf" },
        // macOS app bundle: <exe>/../Resources/fonts/
        { base + "../Resources/fonts/Roboto-Medium.ttf",
          base + "../Resources/fonts/fa-solid-900.ttf" },
        // Dev build: CWD-relative source tree paths
        { "third_party/imgui/misc/fonts/Roboto-Medium.ttf",
          "third_party/fonts/fa-solid-900.ttf" },
    };

    for (const auto& c : candidates) {
        if (file_exists(c.roboto)) {
            roboto_out = c.roboto;
            fa_out = c.fa;
            return;
        }
    }
    // Fallback (will likely fail, handled by caller)
    roboto_out = candidates[2].roboto;
    fa_out = candidates[2].fa;
}

void apply_custom_theme()
{
    ImGuiIO& io = ImGui::GetIO();

    std::string roboto_path, fa_path;
    resolve_font_paths(roboto_path, fa_path);

    // Load Roboto font at 15px
    ImFont* font = io.Fonts->AddFontFromFileTTF(roboto_path.c_str(), 15.0f);
    if (!font) {
        std::fprintf(stderr, "Warning: Could not load %s, using default font\n",
                     roboto_path.c_str());
        // Ensure default font atlas is built even if custom font fails
        io.Fonts->AddFontDefault();
    }

    // Merge Font Awesome icons
    ImFontConfig fa_config;
    fa_config.MergeMode = true;
    fa_config.PixelSnapH = true;
    fa_config.GlyphMinAdvanceX = 15.0f;
    static const ImWchar icon_ranges[] = { 0xf000, 0xf8ff, 0 };
    if (!io.Fonts->AddFontFromFileTTF(fa_path.c_str(), 14.0f, &fa_config, icon_ranges)) {
        std::fprintf(stderr, "Warning: Could not load %s, icons unavailable\n",
                     fa_path.c_str());
    }

    // Dark flat color scheme
    ImGuiStyle& style = ImGui::GetStyle();
    ImVec4* c = style.Colors;

    // Base backgrounds — middle-gray surround for neutral tonal perception
    c[ImGuiCol_WindowBg]        = ImVec4(0.18f, 0.18f, 0.18f, 1.00f);
    c[ImGuiCol_ChildBg]         = ImVec4(0.20f, 0.20f, 0.20f, 1.00f);
    c[ImGuiCol_PopupBg]         = ImVec4(0.19f, 0.19f, 0.19f, 0.96f);

    // Borders
    c[ImGuiCol_Border]          = ImVec4(0.30f, 0.30f, 0.30f, 0.50f);
    c[ImGuiCol_BorderShadow]    = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);

    // Frame (slider/input backgrounds)
    c[ImGuiCol_FrameBg]         = ImVec4(0.25f, 0.25f, 0.25f, 1.00f);
    c[ImGuiCol_FrameBgHovered]  = ImVec4(0.30f, 0.30f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBgActive]   = ImVec4(0.33f, 0.33f, 0.33f, 1.00f);

    // Title bar
    c[ImGuiCol_TitleBg]         = ImVec4(0.15f, 0.15f, 0.15f, 1.00f);
    c[ImGuiCol_TitleBgActive]   = ImVec4(0.17f, 0.17f, 0.17f, 1.00f);
    c[ImGuiCol_TitleBgCollapsed]= ImVec4(0.15f, 0.15f, 0.15f, 0.50f);

    // Menu bar
    c[ImGuiCol_MenuBarBg]       = ImVec4(0.19f, 0.19f, 0.19f, 1.00f);

    // Scrollbar
    c[ImGuiCol_ScrollbarBg]     = ImVec4(0.18f, 0.18f, 0.18f, 1.00f);
    c[ImGuiCol_ScrollbarGrab]   = ImVec4(0.35f, 0.35f, 0.35f, 1.00f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.40f, 0.40f, 0.40f, 1.00f);
    c[ImGuiCol_ScrollbarGrabActive]  = ImVec4(0.45f, 0.45f, 0.45f, 1.00f);

    // Blue accent (#4A90D9)
    ImVec4 accent(0.29f, 0.56f, 0.85f, 1.00f);
    ImVec4 accent_dim(0.22f, 0.42f, 0.65f, 1.00f);
    ImVec4 accent_bright(0.35f, 0.65f, 0.95f, 1.00f);

    c[ImGuiCol_CheckMark]       = accent;
    c[ImGuiCol_SliderGrab]      = accent;
    c[ImGuiCol_SliderGrabActive]= accent_bright;

    // Buttons
    c[ImGuiCol_Button]          = ImVec4(0.26f, 0.26f, 0.26f, 1.00f);
    c[ImGuiCol_ButtonHovered]   = ImVec4(0.32f, 0.32f, 0.32f, 1.00f);
    c[ImGuiCol_ButtonActive]    = accent_dim;

    // Headers (collapsing headers, selectable)
    c[ImGuiCol_Header]          = ImVec4(0.24f, 0.24f, 0.24f, 1.00f);
    c[ImGuiCol_HeaderHovered]   = ImVec4(0.30f, 0.30f, 0.30f, 1.00f);
    c[ImGuiCol_HeaderActive]    = accent_dim;

    // Separator
    c[ImGuiCol_Separator]       = ImVec4(0.30f, 0.30f, 0.30f, 0.50f);
    c[ImGuiCol_SeparatorHovered]= accent_dim;
    c[ImGuiCol_SeparatorActive] = accent;

    // Tab
    c[ImGuiCol_Tab]                  = ImVec4(0.21f, 0.21f, 0.21f, 1.00f);
    c[ImGuiCol_TabHovered]           = accent_dim;
    c[ImGuiCol_TabSelected]          = ImVec4(0.25f, 0.25f, 0.25f, 1.00f);

    // Text
    c[ImGuiCol_Text]            = ImVec4(0.86f, 0.86f, 0.86f, 1.00f);
    c[ImGuiCol_TextDisabled]    = ImVec4(0.50f, 0.50f, 0.50f, 1.00f);

    // Rounding and spacing
    style.FrameRounding    = 4.0f;
    style.GrabRounding     = 12.0f;
    style.WindowRounding   = 0.0f;
    style.ScrollbarRounding= 4.0f;
    style.TabRounding      = 4.0f;
    style.ChildRounding    = 0.0f;
    style.PopupRounding    = 4.0f;

    // Spacing
    style.ItemSpacing      = ImVec2(8.0f, 6.0f);
    style.ItemInnerSpacing = ImVec2(6.0f, 4.0f);
    style.FramePadding     = ImVec2(6.0f, 4.0f);
    style.WindowPadding    = ImVec2(10.0f, 10.0f);
    style.ScrollbarSize    = 12.0f;
    style.GrabMinSize      = 10.0f;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
