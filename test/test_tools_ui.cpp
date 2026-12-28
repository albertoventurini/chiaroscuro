// Drives the tools that have a header (switch, name, status) with a simulated
// mouse, without a window or a GPU, and reads the text that they draw.

#include "preview_state.h"
#include "preview_custom_widgets.h"
#include "upstream.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <cassert>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace raw_mono;

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

static constexpr float PANEL_W = 300.0f, PANEL_H = 1200.0f;

using Section = std::function<void(DrawState&, bool&)>;

static void effects(DrawState& s, bool& a) { draw_effects_section(s, false, nullptr, "", a); }
static void mask_effects(DrawState& s, bool& a)
{
    static MaskAdjustments ma;
    draw_effects_section(s, true, &ma, "Mask", a);
}

// One frame of the section.  Returns its text.
static std::string frame(DrawState& s, const Section& section)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(PANEL_W, PANEL_H));
    ImGui::Begin("panel", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer();
    bool any_active = false;
    section(s, any_active);
    const std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

static bool has(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

static std::string click(DrawState& s, const Section& section, float x, float y)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(x, y);
    frame(s, section);
    frame(s, section);
    io.AddMouseButtonEvent(0, true);
    frame(s, section);
    frame(s, section);
    io.AddMouseButtonEvent(0, false);
    frame(s, section);
    frame(s, section);
    io.AddMousePosEvent(-100, -100);
    frame(s, section);
    return frame(s, section);
}

// Every test starts with all tools closed.
static void close_all()
{
    ImGui::NewFrame();
    ImGui::Begin("panel", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::GetStateStorage()->Clear();
    ImGui::End();
    ImGui::Render();
}

// Tools in the order of the section; all must be closed.
static float row_y(int tool, bool section)
{
    const ImGuiStyle& st = ImGui::GetStyle();
    const float h = ImGui::GetFrameHeight() + (section ? 0.0f : 4.0f);
    return st.WindowPadding.y + (section ? st.ItemSpacing.y : 0.0f)
         + tool * (h + st.ItemSpacing.y) + h * 0.5f;
}
static constexpr float ARROW_X = 18.0f, SWITCH_X = 40.0f, NAME_X = 80.0f, STATUS_X = PANEL_W - 20.0f;

struct Tool {
    const char* name;
    Section section;
    int index;
    std::function<bool&(UserParams&)> on;
    std::vector<const char*> controls;
    const char* setting;       // status once switched on from the defaults
    bool own_section = false;
};

static std::vector<Tool> all_tools()
{
    return {
        {"Dehaze", effects, 0, [](UserParams& u) -> bool& { return u.dehaze_enabled; },
         {"Amount", "Distance"}, "0.50"},
        {"Clarity", effects, 1, [](UserParams& u) -> bool& { return u.clarity_enabled; },
         {"Amount"}, "+0.00"},
        {"Film Grain", draw_grain_section, 0, [](UserParams& u) -> bool& { return u.grain.enabled; },
         {"Amount", "Size", "Clumpiness", "Tonal Bias"}, "0.35", true},
        {"Coating Unevenness", draw_coating_section, 0,
         [](UserParams& u) -> bool& { return u.coating.enabled; }, {"Amount", "Scale"}, "0.35", true},
#ifdef HAS_LENSFUN
        {"Lens Correction", draw_lens_shake_section, 0,
         [](UserParams& u) -> bool& { return u.lens_correction; }, {"Profile: Test lens"}, "on"},
        {"Shake Removal", draw_lens_shake_section, 1,
#else
        {"Shake Removal", draw_lens_shake_section, 0,
#endif
         [](UserParams& u) -> bool& { return u.shake_enabled; }, {"Strength", "Grain"}, "1.00"},
        {"Adaptive Denoise", draw_noise_section, 0,
         [](UserParams& u) -> bool& { return u.adaptive_denoise.enabled; },
         {"Smooth Areas", "Shadows", "Shadow Range", "Detail Protect", "Detection"}, "0.80"},
        {"Denoise", draw_noise_section, 1, [](UserParams& u) -> bool& { return u.denoise_enabled; },
         {"Strength", "Algorithm", "Edge-aware"}, "Wavelet 1.00"},
        {"Capture Sharpen", draw_sharpening_section, 0,
         [](UserParams& u) -> bool& { return u.sharpen_enabled; },
         {"Radius", "Iterations", "Damping", "Edge range"}, "0.62 px auto"},
        {"Pixel Sharpen", draw_sharpening_section, 1,
         [](UserParams& u) -> bool& { return u.pixel_sharpen_enabled; }, {"Amount"}, "0.30"},
    };
}

static void prepare(DrawState& s)
{
    s.lens_correction_available = true;
    s.lens_profile_info = "Test lens";
    s.auto_sharpen_sigma = 0.62f;
}

// Text of one tool: from its name to the next tool's.
static std::string part_of(const std::string& text, const Tool& t)
{
    const size_t from = text.find(t.name);
    assert(from != std::string::npos);
    size_t to = std::string::npos;
    for (const char* end : {"Clarity", "Structure\n", "Shake Removal", " Denoise", "Pixel Sharpen"}) {
        const size_t e = text.find(end, from + std::string(t.name).size());
        to = std::min(to, e);
    }
    return text.substr(from, to == std::string::npos ? to : to - from);
}

static void test_arrow_name_and_status_open()
{
    for (const Tool& t : all_tools()) {
        for (float x : {ARROW_X, NAME_X, STATUS_X}) {
            close_all();
            DisplayParams dp;
            DrawState s{dp};
            prepare(s);
            s.dirty = false;
            const bool before = t.on(dp.user);
            const float y = row_y(t.index, t.own_section);
            assert(!has(part_of(frame(s, t.section), t), t.controls[0]));
            const std::string open = part_of(click(s, t.section, x, y), t);
            for (const char* c : t.controls)
                if (!has(open, c)) {
                    std::printf("\n    %s lacks '%s'\n%s\n", t.name, c, open.c_str());
                    assert(false);
                }
            assert(!has(part_of(click(s, t.section, x, y), t), t.controls[0]));
            assert(t.on(dp.user) == before && !s.dirty && s.history.entries.empty());
        }
    }
}

static void test_switch_turns_on_and_opens()
{
    for (const Tool& t : all_tools()) {
        close_all();
        DisplayParams dp;
        DrawState s{dp};
        prepare(s);
        t.on(dp.user) = false;
        s.dirty = false;
        const float y = row_y(t.index, t.own_section);
        assert(has(part_of(frame(s, t.section), t), "off"));

        std::string text = part_of(click(s, t.section, SWITCH_X, y), t);
        assert(t.on(dp.user) && s.dirty && s.sidecar_save_pending);
        assert(s.history.entries.size() == 1 && s.history.entries[0].control_name == t.name);
        assert(has(text, t.setting) && has(text, t.controls[0]));

        text = part_of(click(s, t.section, SWITCH_X, y), t);
        assert(!t.on(dp.user) && has(text, "off") && !has(text, t.controls[0]));
    }
}

// The amount survives switching off and on.
static void test_switch_keeps_settings()
{
    close_all();
    DisplayParams dp;
    DrawState s{dp};
    dp.user.dehaze_enabled = true;
    dp.user.dehaze_strength = 0.23f;
    const float y = row_y(0, false);
    click(s, effects, SWITCH_X, y);
    assert(!dp.user.dehaze_enabled && dp.user.dehaze_strength == 0.23f);
    assert(has(click(s, effects, SWITCH_X, y), "0.23"));
    assert(dp.user.dehaze_enabled && dp.user.dehaze_strength == 0.23f);
}

// The controls of a tool that is off show, but do not react; those of a tool
// that is on do.
static void test_controls_react_only_when_on()
{
    for (bool on : {false, true}) {
        close_all();
        DisplayParams dp;
        DrawState s{dp};
        dp.user.pixel_sharpen_enabled = on;
        const Section sec = draw_sharpening_section;
        assert(has(click(s, sec, NAME_X, row_y(1, false)), "Amount"));
        const float amount = dp.user.pixel_sharpen_amount;
        for (float y = row_y(2, false); y < row_y(2, false) + 60.0f; y += 6.0f)
            click(s, sec, PANEL_W * 0.4f, y);
        assert((dp.user.pixel_sharpen_amount != amount) == on);
    }
}

static void test_statuses()
{
    close_all();
    DisplayParams dp;
    DrawState s{dp};
    prepare(s);
    UserParams& u = dp.user;
    const auto tools = all_tools();
    auto status = [&](const char* name) {
        for (const Tool& t : tools)
            if (std::string(t.name) == name) return part_of(frame(s, t.section), t);
        assert(false);
        return std::string();
    };
    auto shows = [&](const char* name, const char* text) {
        const std::string got = status(name);
        if (has(got, text)) return true;
        std::printf("\n    %s: wanted '%s', got '%s'\n", name, text, got.c_str());
        return false;
    };

    u.denoise_enabled = true;
    u.denoise_mode = DenoiseMode::bm3d_gpu;
    assert(shows("Denoise", "BM3D 1.00"));
    u.denoise_mode = DenoiseMode::bm3d;
    assert(shows("Denoise", "BM3D CPU 1.00"));
    u.sharpen_enabled = true;
    u.sharpen_auto = false;
    u.sharpen_sigma = 0.8f;
    assert(shows("Capture Sharpen", "0.80 px") && !has(status("Capture Sharpen"), "auto"));

    // Progress, for the running tool only
    u.shake_enabled = true;
    s.job_fraction = 0.426f;
    s.edit_step = WorkStep::shake;
    assert(shows("Shake Removal", "42%") && !has(status("Denoise"), "%"));
    u.shake_enabled = false;
    assert(shows("Shake Removal", "off"));
    s.edit_step.reset();

    u.shake_enabled = true;
    s.no_shake_found = true;
    assert(shows("Shake Removal", "no shake"));
    s.no_shake_found = false;

#ifdef HAS_LENSFUN
    s.lens_correction_available = false;
    assert(shows("Lens Correction", "no profile"));
    s.has_colour = false;
    assert(shows("Lens Correction", "needs colour"));
#endif
    s.has_colour = false;
    assert(shows("Adaptive Denoise", "needs colour"));
    assert(shows("Dehaze", "needs colour"));
}

// A tool that cannot work here cannot be switched on, but can be switched off.
static void test_unavailable_tool()
{
    close_all();
    DisplayParams dp;
    DrawState s{dp};
    s.has_colour = false;
    const float y = row_y(0, false);
    click(s, draw_noise_section, SWITCH_X, y);
    assert(!dp.user.adaptive_denoise.enabled && s.history.entries.empty());
    const std::string open = click(s, draw_noise_section, NAME_X, y);
    assert(has(open, "Works only on files") && !has(open, "Smooth Areas"));
    dp.user.adaptive_denoise.enabled = true;
    click(s, draw_noise_section, SWITCH_X, y);
    assert(!dp.user.adaptive_denoise.enabled);
}

static void test_masks_have_no_dehaze()
{
    close_all();
    DisplayParams dp;
    DrawState s{dp};
    const std::string text = frame(s, mask_effects);
    assert(has(text, "Structure") && !has(text, "Dehaze") && !has(text, "Clarity"));
}

int main()
{
    std::printf("test_tools_ui\n");
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(PANEL_W, PANEL_H);
    io.DeltaTime = 1.0f / 60.0f;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    RUN_TEST(test_arrow_name_and_status_open);
    RUN_TEST(test_switch_turns_on_and_opens);
    RUN_TEST(test_switch_keeps_settings);
    RUN_TEST(test_controls_react_only_when_on);
    RUN_TEST(test_statuses);
    RUN_TEST(test_unavailable_tool);
    RUN_TEST(test_masks_have_no_dehaze);
    ImGui::DestroyContext();
    std::printf("All tests passed.\n");
    return 0;
}
