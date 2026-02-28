#include "raw_mono/preview.h"
#include "raw_mono/jpeg_pipeline.h"
#include "display_processing.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#if HAS_PREVIEW

#include <SDL3/SDL.h>
#include "preview_shaders.h"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace raw_mono {

// Zoom/pan view state
struct ViewState {
    float zoom;       // image pixels per screen pixel
    float pan_x;      // display-space x coord of viewport centre
    float pan_y;      // display-space y coord of viewport centre
    float fit_zoom;   // zoom that fits entire image in window
    int   win_w;
    int   win_h;
    int   img_w;      // raw texture width (unrotated)
    int   img_h;      // raw texture height (unrotated)
    int   orientation = 1;

    // Display dimensions (after EXIF rotation)
    int display_w() const { return (orientation == 6 || orientation == 8) ? img_h : img_w; }
    int display_h() const { return (orientation == 6 || orientation == 8) ? img_w : img_h; }

    void compute_fit() {
        fit_zoom = std::min(static_cast<float>(win_w) / display_w(),
                            static_cast<float>(win_h) / display_h());
    }

    void reset() {
        compute_fit();
        zoom = fit_zoom;
        pan_x = display_w() * 0.5f;
        pan_y = display_h() * 0.5f;
    }

    void zoom_at(float mx, float my, float factor) {
        float disp_x = pan_x + (mx - win_w * 0.5f) / zoom;
        float disp_y = pan_y + (my - win_h * 0.5f) / zoom;
        zoom *= factor;
        zoom = std::clamp(zoom, fit_zoom, fit_zoom * 8.0f);
        pan_x = disp_x - (mx - win_w * 0.5f) / zoom;
        pan_y = disp_y - (my - win_h * 0.5f) / zoom;
        clamp_pan();
    }

    void pan(float dx, float dy) {
        pan_x -= dx / zoom;
        pan_y -= dy / zoom;
        clamp_pan();
    }

    void clamp_pan() {
        float half_vw = win_w * 0.5f / zoom;
        float half_vh = win_h * 0.5f / zoom;
        float lo_x = half_vw, hi_x = display_w() - half_vw;
        float lo_y = half_vh, hi_y = display_h() - half_vh;
        pan_x = (lo_x <= hi_x) ? std::clamp(pan_x, lo_x, hi_x) : display_w() * 0.5f;
        pan_y = (lo_y <= hi_y) ? std::clamp(pan_y, lo_y, hi_y) : display_h() * 0.5f;
    }
};

// UV uniform data matching the shader std140 layout.
// mat2 columns are each padded to vec4 (16 bytes) in std140.
struct UVParams {
    float uv_offset[2];  // offset 0
    float _pad0[2];       // offset 8  (align mat2 to 16)
    float col0[4];        // offset 16 (mat2 column 0: xy used, zw padding)
    float col1[4];        // offset 32 (mat2 column 1: xy used, zw padding)
};
static_assert(sizeof(UVParams) == 48, "UVParams must match std140 layout");

// Zone highlight uniform data matching the fragment shader's ZoneHighlight block.
struct ZoneHighlightParams {
    float zone_lo;
    float zone_hi;
    float enabled;
    float _pad;
};
static_assert(sizeof(ZoneHighlightParams) == 16, "ZoneHighlightParams must be 16 bytes");

static UVParams compute_uv(const ViewState& v) {
    UVParams p = {};

    // Viewport extent in display-space normalised coords [0,1].
    // At fit zoom these are both 1.0 (entire image visible).
    float vw = static_cast<float>(v.win_w) / (v.zoom * v.display_w());
    float vh = static_cast<float>(v.win_h) / (v.zoom * v.display_h());

    // Pan centre in display-space normalised coords
    float cx = v.pan_x / v.display_w();
    float cy = v.pan_y / v.display_h();

    // Map display-normalised coords to texture UV based on EXIF orientation.
    // display_uv = (cx, cy) + (base_uv - 0.5) * (vw, vh)
    // Then rotate display_uv → texture_uv per orientation.
    // mat2 is col-major: col0 = (m00, m10), col1 = (m01, m11)
    switch (v.orientation) {
    default:
    case 1: // Normal: tex = display
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3: // 180°: tex = 1 - display
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6: // 90° CW: tex_u = display_y, tex_v = 1 - display_x
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8: // 90° CCW: tex_u = 1 - display_y, tex_v = display_x
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

static SDL_GPUShader* create_shader(SDL_GPUDevice* device,
                                    SDL_GPUShaderStage stage,
                                    const uint8_t* code, size_t code_size,
                                    int num_samplers, int num_uniform_buffers)
{
    SDL_GPUShaderCreateInfo info = {};
    info.code = code;
    info.code_size = code_size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_uniform_buffers;
    return SDL_CreateGPUShader(device, &info);
}

// Log-scaled input axis for curve display.
// Maps linear [0,1] to screen X using log2(x / 0.18).
// Range: [-5, +2.5] stops → Zone V (0.18) at ~67% from left.
static constexpr float LOG_RANGE_LO = -5.0f;
static constexpr float LOG_RANGE_HI =  2.5f;
static constexpr float LOG_RANGE = LOG_RANGE_HI - LOG_RANGE_LO;

static float log_to_screen(float x, float curve_w) {
    if (x <= 0.0f) return 0.0f;
    float stops = std::log2(x / 0.18f);
    float t = (stops - LOG_RANGE_LO) / LOG_RANGE;
    return std::clamp(t, 0.0f, 1.0f) * curve_w;
}

static float screen_to_linear(float sx, float curve_w) {
    if (sx <= 0.0f) return 0.0f;
    float t = sx / curve_w;
    float stops = LOG_RANGE_LO + t * LOG_RANGE;
    return std::clamp(0.18f * std::exp2(stops), 0.0f, 1.0f);
}

// Persistent drag state for curve canvas interaction.
struct CurveDragState {
    int dragging_point = -1;
    float start_y = 0.0f, start_out = 0.0f;
    float start_x = 0.0f, start_in = 0.0f;
};

// Result flags from draw_curve_canvas().
struct CurveCanvasResult {
    bool dirty;
    bool curve_lut_dirty;
    int hovered_zone;
};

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
    CurveCanvasResult result = {false, false, -1};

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

    // Zone boundary lines + labels (skip VIII, IX — too cramped)
    for (int z = 0; z <= 10; ++z) {
        if (z == 8 || z == 9) continue;
        float zx = canvas_pos.x + log_to_screen(zone_inputs[z], canvas_w);
        if (zx < canvas_pos.x || zx > canvas_pos.x + canvas_w) continue;

        ImU32 line_col = (z == 5)
            ? IM_COL32(180, 160, 100, 160)   // Zone V: brighter
            : IM_COL32(100, 100, 100, 100);
        float thickness = (z == 5) ? 1.5f : 1.0f;

        draw_list->AddLine(ImVec2(zx, canvas_pos.y),
                           ImVec2(zx, canvas_pos.y + canvas_h),
                           line_col, thickness);

        // Label at bottom
        ImVec2 text_size = ImGui::CalcTextSize(zone_labels[z]);
        draw_list->AddText(ImVec2(zx - text_size.x * 0.5f,
                                  canvas_pos.y + canvas_h - text_size.y - 2),
                           IM_COL32(140, 140, 140, 180),
                           zone_labels[z]);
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

    // Base curve (bright — what the user is editing)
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
            }
        }
    }

    return result;
}

// Convert screen mouse position to image pixel coordinates.
// Returns false if outside the image bounds.
static bool screen_to_image_pixel(const ViewState& v, float mx, float my,
                                  int& col, int& row)
{
    // Screen → display-space
    float disp_x = v.pan_x + (mx - v.win_w * 0.5f) / v.zoom;
    float disp_y = v.pan_y + (my - v.win_h * 0.5f) / v.zoom;

    // Display-space → texture-space (reverse of orientation transform)
    // Display coords are in pixels: (0,0) top-left of displayed image.
    // Texture coords: col [0, img_w), row [0, img_h).
    float tex_x, tex_y;

    switch (v.orientation) {
    default:
    case 1: // Normal
        tex_x = disp_x; tex_y = disp_y; break;
    case 3: // 180°
        tex_x = v.img_w - disp_x; tex_y = v.img_h - disp_y; break;
    case 6: // 90° CW: display (x,y) → tex (y, img_h - x)
        tex_x = disp_y; tex_y = v.img_h - disp_x; break;
    case 8: // 90° CCW: display (x,y) → tex (img_w - y, x)
        tex_x = v.img_w - disp_y; tex_y = disp_x; break;
    }

    col = static_cast<int>(tex_x);
    row = static_cast<int>(tex_y);
    return col >= 0 && col < v.img_w && row >= 0 && row < v.img_h;
}

// Map a linear [0,1] tone value to the nearest parametric region index (0–3).
static int value_to_region(float x)
{
    float log_x = std::log2(std::max(x, 1e-6f) / 0.18f);
    int best = 0;
    float best_dist = 1e9f;
    for (int r = 0; r < raw_mono::NUM_REGIONS; ++r) {
        float log_c = std::log2(std::max(raw_mono::region_centres[r], 1e-6f) / 0.18f);
        float d = std::fabs(log_x - log_c);
        if (d < best_dist) { best_dist = d; best = r; }
    }
    return best;
}

// --- Shared state for dockable controls ---

static constexpr int CURVE_LUT_SIZE = 256;
static constexpr int HIST_BINS = 200;

struct SharedState {
    DisplayParams& dp;
    float ev_slider = 0.0f;
    bool dirty = true;
    bool curve_lut_dirty = true;
    bool hist_dirty = true;
    bool zone_highlight_enabled = false;
    int hovered_zone = -1;
    bool interacting = false;
    CurveDragState curve_drag;

    float curve_lut[CURVE_LUT_SIZE];
    float base_lut[CURVE_LUT_SIZE];
    float hist[HIST_BINS];

    ToneCurve original_curve;
    ParametricAdjust original_parametric;
    float original_contrast;

    // Undocking
    bool undocked = false;
    bool request_undock = false;
    bool request_dock = false;
};

// Draw the Develop panel contents (sliders, curve canvas, histogram).
// Works in whichever ImGui context is current.
static void draw_controls(SharedState& s, const MonoImage& scene)
{
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(280, 380), ImVec2(800, 2000));
    ImGui::SetNextWindowBgAlpha(0.85f);

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoScrollbar;
    if (s.undocked) {
        // Fill the entire OS window when undocked
        ImVec2 vp = ImGui::GetMainViewport()->Size;
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(vp);
        flags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize
              |  ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse;
    } else {
        ImGui::SetNextWindowSize(ImVec2(340, 520), ImGuiCond_FirstUseEver);
    }

    ImGui::Begin("Develop", nullptr, flags);
    bool any_active = false;

    // Dock/Undock button — top-right
    {
        const char* btn = s.undocked ? "Dock" : "Undock";
        float btn_w = ImGui::CalcTextSize(btn).x
                    + ImGui::GetStyle().FramePadding.x * 2.0f;
        ImGui::SameLine(ImGui::GetContentRegionAvail().x - btn_w);
        if (ImGui::SmallButton(btn)) {
            if (s.undocked) s.request_dock = true;
            else            s.request_undock = true;
        }
    }

    // Compute slider width: leave room for the longest label
    float label_w = ImGui::CalcTextSize("Highlights").x
                  + ImGui::GetStyle().ItemInnerSpacing.x;
    float slider_w = ImGui::GetContentRegionAvail().x - label_w;

    // EV slider
    ImGui::SetNextItemWidth(slider_w);
    if (ImGui::SliderFloat("EV", &s.ev_slider, -2.5f, 2.5f, "%+.2f")) {
        s.dirty = true;
        s.hist_dirty = true;
    }
    any_active |= ImGui::IsItemActive();

    // Contrast slider
    ImGui::SetNextItemWidth(slider_w);
    if (ImGui::SliderFloat("Contrast", &s.dp.contrast, -1.0f, 1.0f, "%+.2f")) {
        s.dirty = true;
        s.curve_lut_dirty = true;
    }
    any_active |= ImGui::IsItemActive();

    ImGui::Separator();

    // Parametric region sliders
    ImGui::Text("Parametric");
    for (int r = 0; r < raw_mono::NUM_REGIONS; ++r) {
        ImGui::SetNextItemWidth(slider_w);
        if (ImGui::SliderFloat(raw_mono::region_labels[r],
                &s.dp.parametric[r], -0.15f, 0.15f, "%+.3f")) {
            s.dirty = true;
            s.curve_lut_dirty = true;
        }
        any_active |= ImGui::IsItemActive();
    }

    if (ImGui::Button("Reset")) {
        s.dp.base_curve = s.original_curve;
        s.dp.parametric = s.original_parametric;
        s.dp.contrast = s.original_contrast;
        s.ev_slider = 0.0f;
        s.dirty = true;
        s.curve_lut_dirty = true;
        s.hist_dirty = true;
    }

    ImGui::Separator();
    ImGui::Checkbox("Highlight zones", &s.zone_highlight_enabled);

    // Rebuild curve LUTs if needed
    if (s.curve_lut_dirty) {
        build_tone_lut(s.base_lut, CURVE_LUT_SIZE, s.dp.base_curve,
                       s.dp.black_point, s.dp.white_point);
        std::memcpy(s.curve_lut, s.base_lut, sizeof(s.curve_lut));
        apply_region_offsets_to_lut(s.curve_lut, CURVE_LUT_SIZE, s.dp.parametric);
        apply_contrast_to_lut(s.curve_lut, CURVE_LUT_SIZE, s.dp.contrast);
        s.curve_lut_dirty = false;
    }

    // Dynamic curve canvas — fills remaining space
    ImVec2 avail = ImGui::GetContentRegionAvail();
    float curve_w = std::max(avail.x, 150.0f);
    float curve_h = std::max(avail.y - 4.0f, 150.0f);

    CurveCanvasResult ccr = draw_curve_canvas(
        s.dp.base_curve, s.curve_lut, CURVE_LUT_SIZE, s.base_lut,
        s.hist, HIST_BINS, s.zone_highlight_enabled,
        s.curve_drag, curve_w, curve_h);
    if (ccr.dirty) s.dirty = true;
    if (ccr.curve_lut_dirty) s.curve_lut_dirty = true;
    s.hovered_zone = ccr.hovered_zone;

    // Track interaction state for preview downscaling
    bool was_interacting = s.interacting;
    s.interacting = any_active || s.curve_drag.dragging_point >= 0;
    if (was_interacting && !s.interacting) { s.dirty = true; s.hist_dirty = true; }

    ImGui::End();
}

// --- Controls window lifecycle ---

struct ControlsWindow {
    SDL_Window* window = nullptr;
    ImGuiContext* ctx = nullptr;
};

static bool create_controls_window(ControlsWindow& cw, SDL_GPUDevice* device,
                                   SDL_Window* main_window)
{
    cw.window = SDL_CreateWindow("Develop", 380, 700, SDL_WINDOW_RESIZABLE);
    if (!cw.window) {
        std::fprintf(stderr, "Controls: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, cw.window)) {
        std::fprintf(stderr, "Controls: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(cw.window);
        cw.window = nullptr;
        return false;
    }

    SDL_SetGPUSwapchainParameters(device, cw.window,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);

    // Save main context, create controls context
    ImGuiContext* main_ctx = ImGui::GetCurrentContext();

    cw.ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(cw.ctx);
    ImGuiIO& cio = ImGui::GetIO();
    cio.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    // Copy style from main context
    ImGui::SetCurrentContext(main_ctx);
    ImGuiStyle main_style = ImGui::GetStyle();
    ImGui::SetCurrentContext(cw.ctx);
    ImGui::GetStyle() = main_style;

    ImGui_ImplSDL3_InitForSDLGPU(cw.window);
    ImGui_ImplSDLGPU3_InitInfo gpu_init = {};
    gpu_init.Device = device;
    gpu_init.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(device, cw.window);
    ImGui_ImplSDLGPU3_Init(&gpu_init);

    // Restore main context
    ImGui::SetCurrentContext(main_ctx);
    return true;
}

static void destroy_controls_window(ControlsWindow& cw, SDL_GPUDevice* device)
{
    if (!cw.ctx) return;

    ImGuiContext* saved = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(cw.ctx);
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(cw.ctx);
    cw.ctx = nullptr;

    ImGui::SetCurrentContext(saved);

    SDL_ReleaseWindowFromGPUDevice(device, cw.window);
    SDL_DestroyWindow(cw.window);
    cw.window = nullptr;
}

float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 0.0f;
    }

    SDL_GPUDevice* device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return 0.0f;
    }

    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? scene.height : scene.width;
    int disp_h = rotated ? scene.width  : scene.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    SDL_SetGPUSwapchainParameters(device, window,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);

    // --- ImGui init ---
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForSDLGPU(window);
    ImGui_ImplSDLGPU3_InitInfo gpu_init = {};
    gpu_init.Device = device;
    gpu_init.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(device, window);
    ImGui_ImplSDLGPU3_Init(&gpu_init);

    // --- Create shaders and pipeline (same as show_preview) ---
    SDL_GPUShader* vert_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);
    SDL_GPUShader* frag_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        1, 1);  // 1 sampler, 1 uniform buffer (ZoneHighlight)
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(device, frag_shader);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    SDL_GPUVertexBufferDescription vbuf_desc = {};
    vbuf_desc.slot = 0;
    vbuf_desc.pitch = sizeof(float) * 2;
    vbuf_desc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vattr = {};
    vattr.location = 0;
    vattr.buffer_slot = 0;
    vattr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    vattr.offset = 0;

    SDL_GPUColorTargetDescription ct_desc = {};
    ct_desc.format = SDL_GetGPUSwapchainTextureFormat(device, window);
    // Enable blending so ImGui overlay composites correctly
    ct_desc.blend_state.enable_blend = true;
    ct_desc.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    ct_desc.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    ct_desc.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    ct_desc.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUGraphicsPipelineCreateInfo pipe_info = {};
    pipe_info.vertex_shader = vert_shader;
    pipe_info.fragment_shader = frag_shader;
    pipe_info.vertex_input_state.vertex_buffer_descriptions = &vbuf_desc;
    pipe_info.vertex_input_state.num_vertex_buffers = 1;
    pipe_info.vertex_input_state.vertex_attributes = &vattr;
    pipe_info.vertex_input_state.num_vertex_attributes = 1;
    pipe_info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLESTRIP;
    pipe_info.target_info.color_target_descriptions = &ct_desc;
    pipe_info.target_info.num_color_targets = 1;

    SDL_GPUGraphicsPipeline* pipeline =
        SDL_CreateGPUGraphicsPipeline(device, &pipe_info);
    SDL_ReleaseGPUShader(device, vert_shader);
    SDL_ReleaseGPUShader(device, frag_shader);

    if (!pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Create texture ---
    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = scene.width;
    tex_info.height = scene.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &tex_info);
    if (!texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Persistent transfer buffer for re-upload on slider change ---
    size_t tex_bytes = static_cast<size_t>(scene.width) * scene.height * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(tex_bytes);
    SDL_GPUTransferBuffer* reup_tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);

    // --- Pre-compute ¼-res scene for interactive preview ---
    int half_w = (scene.width + 1) / 2;
    int half_h = (scene.height + 1) / 2;
    int quarter_w = (half_w + 1) / 2;
    int quarter_h = (half_h + 1) / 2;

    MonoImage preview_scene;
    preview_scene.width = quarter_w;
    preview_scene.height = quarter_h;
    preview_scene.white_level = scene.white_level;
    preview_scene.data.resize(quarter_w * quarter_h);
    {
        std::vector<float> half_buf(half_w * half_h);
        downsample_2x(scene.data.data(), half_buf.data(),
                      scene.width, scene.height, half_w, half_h);
        downsample_2x(half_buf.data(), preview_scene.data.data(),
                      half_w, half_h, quarter_w, quarter_h);
    }

    SDL_GPUTextureCreateInfo small_tex_info = {};
    small_tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    small_tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    small_tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    small_tex_info.width = quarter_w;
    small_tex_info.height = quarter_h;
    small_tex_info.layer_count_or_depth = 1;
    small_tex_info.num_levels = 1;
    SDL_GPUTexture* small_texture = SDL_CreateGPUTexture(device, &small_tex_info);

    size_t small_tex_bytes = static_cast<size_t>(quarter_w) * quarter_h * sizeof(float);
    SDL_GPUTransferBufferCreateInfo small_tbuf_info = {};
    small_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    small_tbuf_info.size = static_cast<Uint32>(small_tex_bytes);
    SDL_GPUTransferBuffer* small_tbuf = SDL_CreateGPUTransferBuffer(device, &small_tbuf_info);

    // --- Upload vertex buffer ---
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    SDL_GPUBuffer* vertex_buffer = SDL_CreateGPUBuffer(device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(device, vtbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);
    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(device, vtbuf);

    // --- Sampler ---
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &samp_info);

    // --- View state ---
    ViewState view;
    view.img_w = scene.width;
    view.img_h = scene.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.reset();

    // --- Interactive state ---
    SharedState state{dp};
    state.original_curve = dp.base_curve;
    state.original_parametric = dp.parametric;
    state.original_contrast = dp.contrast;
    std::memset(state.hist, 0, sizeof(state.hist));

    MonoImage working;
    SDL_GPUTexture* active_texture = texture;
    uint64_t last_process_time = 0;
    constexpr uint64_t PROCESS_INTERVAL_MS = 50;

    ImGuiContext* main_ctx = ImGui::GetCurrentContext();
    ControlsWindow cw;

    bool running = true;
    bool panning = false;
    bool needs_render = true;   // first frame always renders

    while (running) {
        uint64_t frame_start = SDL_GetTicks();

        // 1. Reprocess if dirty (debounced: max ~20 fps)
        {
            uint64_t now = SDL_GetTicks();
            if (state.dirty && (now - last_process_time >= PROCESS_INTERVAL_MS)) {
                if (state.interacting) {
                    // ¼-res preview while dragging
                    MonoImage small_working = preview_scene;
                    apply_display_chain(small_working, dp, state.ev_slider);

                    void* mapped = SDL_MapGPUTransferBuffer(device, small_tbuf, false);
                    std::memcpy(mapped, small_working.data.data(), small_tex_bytes);
                    SDL_UnmapGPUTransferBuffer(device, small_tbuf);

                    SDL_GPUCommandBuffer* copy_cmd = SDL_AcquireGPUCommandBuffer(device);
                    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(copy_cmd);

                    SDL_GPUTextureTransferInfo tsrc = {};
                    tsrc.transfer_buffer = small_tbuf;
                    tsrc.pixels_per_row = quarter_w;
                    tsrc.rows_per_layer = quarter_h;

                    SDL_GPUTextureRegion tdst = {};
                    tdst.texture = small_texture;
                    tdst.w = quarter_w;
                    tdst.h = quarter_h;
                    tdst.d = 1;

                    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
                    SDL_EndGPUCopyPass(cp);
                    SDL_SubmitGPUCommandBuffer(copy_cmd);
                    active_texture = small_texture;
                } else {
                    // Full-res processing
                    working = scene;
                    apply_display_chain(working, dp, state.ev_slider);

                    void* mapped = SDL_MapGPUTransferBuffer(device, reup_tbuf, false);
                    std::memcpy(mapped, working.data.data(), tex_bytes);
                    SDL_UnmapGPUTransferBuffer(device, reup_tbuf);

                    SDL_GPUCommandBuffer* copy_cmd = SDL_AcquireGPUCommandBuffer(device);
                    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(copy_cmd);

                    SDL_GPUTextureTransferInfo tsrc = {};
                    tsrc.transfer_buffer = reup_tbuf;
                    tsrc.pixels_per_row = scene.width;
                    tsrc.rows_per_layer = scene.height;

                    SDL_GPUTextureRegion tdst = {};
                    tdst.texture = texture;
                    tdst.w = scene.width;
                    tdst.h = scene.height;
                    tdst.d = 1;

                    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
                    SDL_EndGPUCopyPass(cp);
                    SDL_SubmitGPUCommandBuffer(copy_cmd);
                    active_texture = texture;
                }
                last_process_time = now;
                state.dirty = false;
                needs_render = true;
            }
        }

        // 1b. Recompute histogram if needed (use ¼-res while interacting)
        if (state.hist_dirty) {
            std::memset(state.hist, 0, sizeof(state.hist));

            float total_gain = dp.base_gain * std::pow(2.0f, state.ev_slider);
            const MonoImage& hist_src = state.interacting ? preview_scene : scene;
            float inv_wl = total_gain / hist_src.white_level;
            int hist_npx = hist_src.width * hist_src.height;

            for (int i = 0; i < hist_npx; ++i) {
                float val = std::clamp(hist_src.data[i] * inv_wl, 0.0f, 1.0f);
                float sx = log_to_screen(val, 1.0f);  // normalised [0,1]
                int bin = std::clamp(static_cast<int>(sx * HIST_BINS), 0, HIST_BINS - 1);
                state.hist[bin] += 1.0f;
            }

            // Log-scale and normalise to [0, 1]
            float max_val = 0.0f;
            for (int i = 0; i < HIST_BINS; ++i) {
                state.hist[i] = std::log1p(state.hist[i]);
                max_val = std::max(max_val, state.hist[i]);
            }
            if (max_val > 0.0f)
                for (int i = 0; i < HIST_BINS; ++i)
                    state.hist[i] /= max_val;

            state.hist_dirty = false;
            needs_render = true;
        }

        // 2. Handle dock/undock requests (outside ImGui frame)
        if (state.request_undock) {
            state.request_undock = false;
            if (!state.undocked && create_controls_window(cw, device, window)) {
                state.undocked = true;
                needs_render = true;
            }
        }
        if (state.request_dock) {
            state.request_dock = false;
            if (state.undocked) {
                destroy_controls_window(cw, device);
                state.undocked = false;
                needs_render = true;
            }
        }

        // 2b. Poll events
        SDL_Event ev;
        SDL_WindowID main_wid = SDL_GetWindowID(window);
        SDL_WindowID ctrl_wid = cw.window ? SDL_GetWindowID(cw.window) : 0;

        while (SDL_PollEvent(&ev)) {
            // Route event to the correct ImGui context
            SDL_WindowID ev_wid = 0;
            switch (ev.type) {
            case SDL_EVENT_WINDOW_RESIZED:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                ev_wid = ev.window.windowID; break;
            case SDL_EVENT_KEY_DOWN:
            case SDL_EVENT_KEY_UP:
                ev_wid = ev.key.windowID; break;
            case SDL_EVENT_MOUSE_BUTTON_DOWN:
            case SDL_EVENT_MOUSE_BUTTON_UP:
                ev_wid = ev.button.windowID; break;
            case SDL_EVENT_MOUSE_MOTION:
                ev_wid = ev.motion.windowID; break;
            case SDL_EVENT_MOUSE_WHEEL:
                ev_wid = ev.wheel.windowID; break;
            default: break;
            }

            bool is_ctrl_event = (ev_wid == ctrl_wid && ctrl_wid != 0);

            // Process event in the appropriate ImGui context
            if (is_ctrl_event && cw.ctx) {
                ImGui::SetCurrentContext(cw.ctx);
                ImGui_ImplSDL3_ProcessEvent(&ev);
                ImGui::SetCurrentContext(main_ctx);
            } else {
                ImGui_ImplSDL3_ProcessEvent(&ev);
            }

            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                if (ev_wid == ctrl_wid && state.undocked) {
                    state.request_dock = true;
                } else if (ev_wid == main_wid) {
                    running = false;
                }
                break;

            case SDL_EVENT_KEY_DOWN:
                needs_render = true;
                if (!io.WantCaptureKeyboard && ev_wid == main_wid) {
                    if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                        running = false;
                    else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                        view.reset();
                    else if (ev.key.key == SDLK_D) {
                        if (state.undocked) state.request_dock = true;
                        else                state.request_undock = true;
                    }
                }
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                needs_render = true;
                if (ev_wid == main_wid) {
                    view.win_w = ev.window.data1;
                    view.win_h = ev.window.data2;
                    view.compute_fit();
                    view.zoom = std::max(view.zoom, view.fit_zoom);
                    view.clamp_pan();
                }
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                needs_render = true;
                if (!io.WantCaptureMouse && ev_wid == main_wid) {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                    if (shift) {
                        int col, row;
                        if (screen_to_image_pixel(view, mx, my, col, row)) {
                            float scene_val = scene.data[row * scene.width + col];
                            float total_gain = dp.base_gain * std::pow(2.0f, state.ev_slider);
                            float exposed = scene_val * total_gain / scene.white_level;
                            int region = value_to_region(exposed);
                            dp.parametric[region] += 0.005f * ev.wheel.y;
                            dp.parametric[region] = std::clamp(dp.parametric[region], -0.15f, 0.15f);
                            state.dirty = true;
                            state.curve_lut_dirty = true;
                            state.hist_dirty = true;
                        }
                    } else {
                        float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                        view.zoom_at(mx, my, factor);
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                needs_render = true;
                if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
                    && ev_wid == main_wid)
                    panning = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                needs_render = true;
                if (ev.button.button == SDL_BUTTON_LEFT)
                    panning = false;
                break;

            case SDL_EVENT_MOUSE_MOTION: {
                // Render when the cursor actually moves (integer pixel).
                // Filters out sub-pixel jitter / phantom Wayland events.
                int mx = (int)ev.motion.x, my = (int)ev.motion.y;
                static int prev_mx = -1, prev_my = -1;
                if (mx != prev_mx || my != prev_my) {
                    needs_render = true;
                    prev_mx = mx;
                    prev_my = my;
                }
                if (panning && !io.WantCaptureMouse && ev_wid == main_wid)
                    view.pan(ev.motion.xrel, ev.motion.yrel);
                break;
            }
            }
        }

        // Skip everything + sleep if nothing needs drawing
        if (!needs_render) {
            SDL_Delay(16);  // ~60 Hz idle poll
            continue;
        }
        // 3. Build main window ImGui frame
        ImGui::SetCurrentContext(main_ctx);
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        if (!state.undocked) {
            draw_controls(state, scene);
        }

        // Cursor readout tooltip (always in main window)
        if (!io.WantCaptureMouse) {
            float mx = io.MousePos.x, my = io.MousePos.y;
            int col, row;
            if (screen_to_image_pixel(view, mx, my, col, row)) {
                float scene_val = scene.data[row * scene.width + col];
                float total_gain = dp.base_gain * std::pow(2.0f, state.ev_slider);
                float exposed = std::clamp(scene_val * total_gain / scene.white_level,
                                           0.0f, 1.0f);
                int region = value_to_region(exposed);
                ImGui::SetNextWindowBgAlpha(0.7f);
                ImGui::BeginTooltip();
                ImGui::Text("%.1f%%  %s", exposed * 100.0f,
                            raw_mono::region_labels[region]);
                ImGui::TextDisabled("Shift+scroll to adjust");
                ImGui::EndTooltip();
            }
        }

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // 3b. Build controls window ImGui frame (if undocked)
        ImDrawData* ctrl_draw_data = nullptr;
        if (state.undocked && cw.ctx) {
            ImGui::SetCurrentContext(cw.ctx);
            ImGui_ImplSDLGPU3_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();
            draw_controls(state, scene);
            ImGui::Render();
            ctrl_draw_data = ImGui::GetDrawData();
            ImGui::SetCurrentContext(main_ctx);
        }

        // 4. Acquire swapchain for main window
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // 5. PrepareDrawData BEFORE render pass
        ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

        // 6. Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // 7. Render pass (main window)
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

        // Draw image quad
        SDL_BindGPUGraphicsPipeline(pass, pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_bind = {};
        ts_bind.texture = active_texture;
        ts_bind.sampler = sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, &ts_bind, 1);

        ZoneHighlightParams zh = {};
        if (state.zone_highlight_enabled && state.hovered_zone >= 0) {
            if (state.hovered_zone < dp.base_curve.num_points) {
                float in_lo = dp.base_curve.points[state.hovered_zone].input;
                int idx_lo = std::clamp(static_cast<int>(in_lo * (CURVE_LUT_SIZE - 1)),
                                        0, CURVE_LUT_SIZE - 1);
                zh.zone_lo = state.curve_lut[idx_lo];
                if (state.hovered_zone < dp.base_curve.num_points - 1) {
                    float in_hi = dp.base_curve.points[state.hovered_zone + 1].input;
                    int idx_hi = std::clamp(static_cast<int>(in_hi * (CURVE_LUT_SIZE - 1)),
                                            0, CURVE_LUT_SIZE - 1);
                    zh.zone_hi = state.curve_lut[idx_hi];
                } else {
                    zh.zone_hi = 1.001f;
                }
                zh.enabled = 1.0f;
            }
        }
        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);

        // Draw ImGui overlay (main window)
        ImGui_ImplSDLGPU3_RenderDrawData(draw_data, cmd, pass, nullptr);

        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);

        // 8. Render controls window (if undocked)
        if (state.undocked && cw.ctx && ctrl_draw_data) {
            ImGui::SetCurrentContext(cw.ctx);

            SDL_GPUCommandBuffer* cmd2 = SDL_AcquireGPUCommandBuffer(device);
            if (cmd2) {
                SDL_GPUTexture* sc2 = nullptr;
                Uint32 sc2_w, sc2_h;
                if (SDL_WaitAndAcquireGPUSwapchainTexture(cmd2, cw.window,
                                                          &sc2, &sc2_w, &sc2_h)
                    && sc2) {
                    ImGui_ImplSDLGPU3_PrepareDrawData(ctrl_draw_data, cmd2);

                    SDL_GPUColorTargetInfo ct2 = {};
                    ct2.texture = sc2;
                    ct2.load_op = SDL_GPU_LOADOP_CLEAR;
                    ct2.store_op = SDL_GPU_STOREOP_STORE;
                    ct2.clear_color = {0.12f, 0.12f, 0.12f, 1.0f};

                    SDL_GPURenderPass* pass2 = SDL_BeginGPURenderPass(cmd2, &ct2, 1, nullptr);
                    ImGui_ImplSDLGPU3_RenderDrawData(ctrl_draw_data, cmd2, pass2, nullptr);
                    SDL_EndGPURenderPass(pass2);
                }
                SDL_SubmitGPUCommandBuffer(cmd2);
            }

            ImGui::SetCurrentContext(main_ctx);
        }

        // Clear render flag; dirty state from draw_controls will
        // trigger reprocessing (step 1) which sets it again.
        needs_render = false;

        // Frame rate cap (~60 fps)
        uint64_t elapsed = SDL_GetTicks() - frame_start;
        if (elapsed < 16)
            SDL_Delay((Uint32)(16 - elapsed));
    }

    // --- Cleanup ---
    if (state.undocked)
        destroy_controls_window(cw, device);

    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    SDL_ReleaseGPUTransferBuffer(device, small_tbuf);
    SDL_ReleaseGPUTexture(device, small_texture);
    SDL_ReleaseGPUTransferBuffer(device, reup_tbuf);
    SDL_ReleaseGPUSampler(device, sampler);
    SDL_ReleaseGPUBuffer(device, vertex_buffer);
    SDL_ReleaseGPUTexture(device, texture);
    SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return state.ev_slider;
}

} // namespace raw_mono

#else // !HAS_PREVIEW

#include "display_processing.h"

namespace raw_mono {

float show_preview_interactive(const MonoImage&, DisplayParams&, const char*, int)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 0.0f;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
