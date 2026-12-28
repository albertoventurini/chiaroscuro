// Drives the Zones panel with a simulated mouse, without a window or a GPU,
// and reads the text that it draws.

#include "preview_state.h"

#include "imgui.h"
#include "imgui_internal.h"

#include <cassert>
#include <cstdio>
#include <string>

using namespace raw_mono;

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

static constexpr float PANEL_W = 340.0f;

// One frame of the panel.  Returns its text.
static std::string frame(DrawState& s, MaskAdjustments* ma = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(PANEL_W, 1000));
    ImGui::Begin("panel", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer();
    bool any_active = false;
    draw_zones_section(s, ma, "Mask", any_active);
    const std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

static bool says_held(const std::string& text)
{
    return text.find("Held back") != std::string::npos;
}

// Height of a group's slider: the only place where a click at the right end of
// the track sets that group to about +1.
static float group_slider_y(int group)
{
    for (float y = 0.0f; y < 400.0f; y += 4.0f) {
        DisplayParams dp;
        DrawState s{dp};
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(PANEL_W * 0.85f, y);
        frame(s);
        frame(s);
        io.AddMouseButtonEvent(0, true);
        frame(s);
        frame(s);
        const bool found = dp.user.zones.groups[group] > 0.5f;
        io.AddMouseButtonEvent(0, false);
        frame(s);
        frame(s);
        if (found) return y + 4.0f;
    }
    assert(!"slider not found");
    return 0.0f;
}

// Drags a group from one end to the other, in steps as large as those of a
// quick hand.  Counts the frames that say a zone is held back.
static int held_frames(DrawState& s, int group, float y, MaskAdjustments* ma = nullptr)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(PANEL_W * 0.5f, y);
    frame(s, ma);
    frame(s, ma);
    io.AddMouseButtonEvent(0, true);
    int held = 0;
    float lo = 0.0f, hi = 0.0f;
    for (float x = 0.0f; x <= PANEL_W; x += 12.0f) {
        io.AddMousePosEvent(x, y);
        held += says_held(frame(s, ma));
        const float v = (ma ? ma->zones : s.dp.user.zones).groups[group];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    io.AddMouseButtonEvent(0, false);
    frame(s, ma);
    frame(s, ma);
    assert(lo == -1.0f && hi == 1.0f);  // the drag did reach the slider
    return held;
}

// One group alone never makes zones collide, so the note about held-back zones
// must not show, not even in the frame where the slider moves.
static void test_group_drag_is_never_held()
{
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g) {
        const float y = group_slider_y(g);
        DisplayParams dp;
        DrawState s{dp};
        assert(held_frames(s, g, y) == 0);

        DisplayParams dp2;
        DrawState s2{dp2};
        MaskAdjustments ma;
        assert(held_frames(s2, g, y, &ma) == 0);
    }
}

// Zones that do collide are still reported.
static void test_collision_is_reported()
{
    DisplayParams dp;
    DrawState s{dp};
    assert(!says_held(frame(s)));
    dp.user.zones.fine[3] = 0.5f;
    dp.user.zones.fine[4] = -0.5f;
    const std::string text = frame(s);
    assert(says_held(text));
    assert(text.find("III, IV") != std::string::npos);
}

int main()
{
    std::printf("test_zones_ui\n");
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(PANEL_W, 1000);
    io.DeltaTime = 1.0f / 60.0f;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    RUN_TEST(test_group_drag_is_never_held);
    RUN_TEST(test_collision_is_reported);
    ImGui::DestroyContext();
    std::printf("All tests passed.\n");
    return 0;
}
