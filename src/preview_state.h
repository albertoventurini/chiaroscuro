#pragma once

#include "raw_mono/jpeg_writer.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/zones.h"
#include "display_processing.h"
#include "edit_history.h"
#include "mask.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

struct Options;  // forward
enum class WorkStep;    // upstream.h

// Forward declarations for types used as pointers only
struct SDL_Window;
struct SDL_GPUDevice;
struct SDL_GPUTexture;
struct ImGuiContext;

namespace raw_mono {

// --- Constants ---

static constexpr int CURVE_LUT_SIZE = 256;
static constexpr int HIST_BINS = 200;

static constexpr float LOG_RANGE_LO = -5.0f;
static constexpr float LOG_RANGE_HI =  2.5f;
static constexpr float LOG_RANGE = LOG_RANGE_HI - LOG_RANGE_LO;

static constexpr uint64_t PROCESS_INTERVAL_MS = 16;

// --- Structs ---

// Zoom/pan view state
struct ViewState {
    float zoom;       // image pixels per screen pixel
    float pan_x;      // display-space x coord of viewport centre
    float pan_y;      // display-space y coord of viewport centre
    float fit_zoom;   // zoom that fits the view region in the window
    int   win_w;
    int   win_h;
    int   img_w;      // raw texture width (unrotated)
    int   img_h;      // raw texture height (unrotated)
    int   orientation = 1;

    // Effective viewing region in display-space coordinates.
    // All zoom/pan/fit operations use these bounds instead of the full image.
    // Set by set_view_region(); defaults to full image via clear_view_region().
    float region_cx, region_cy;  // centre of region
    float region_w, region_h;    // dimensions of region

    // Display dimensions (after EXIF rotation)
    int display_w() const { return (orientation == 6 || orientation == 8) ? img_h : img_w; }
    int display_h() const { return (orientation == 6 || orientation == 8) ? img_w : img_h; }

    // Set the view region to the full image.
    void clear_view_region() {
        region_w  = static_cast<float>(display_w());
        region_h  = static_cast<float>(display_h());
        region_cx = region_w * 0.5f;
        region_cy = region_h * 0.5f;
    }

    // Set the view region to an arbitrary rectangle in display space.
    void set_view_region(float cx, float cy, float w, float h) {
        region_cx = cx;
        region_cy = cy;
        region_w  = w;
        region_h  = h;
    }

    void compute_fit() {
        fit_zoom = std::min(static_cast<float>(win_w) / region_w,
                            static_cast<float>(win_h) / region_h);
    }

    void reset() {
        compute_fit();
        zoom = fit_zoom;
        pan_x = region_cx;
        pan_y = region_cy;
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

    void pan_by(float dx, float dy) {
        pan_x -= dx / zoom;
        pan_y -= dy / zoom;
        clamp_pan();
    }

    void clamp_pan() {
        float half_vw = win_w * 0.5f / zoom;
        float half_vh = win_h * 0.5f / zoom;
        // Clamp against the view region, not the full image.
        float r_x0 = region_cx - region_w * 0.5f;
        float r_y0 = region_cy - region_h * 0.5f;
        float r_x1 = region_cx + region_w * 0.5f;
        float r_y1 = region_cy + region_h * 0.5f;
        float lo_x = r_x0 + half_vw, hi_x = r_x1 - half_vw;
        float lo_y = r_y0 + half_vh, hi_y = r_y1 - half_vh;
        pan_x = (lo_x <= hi_x) ? std::clamp(pan_x, lo_x, hi_x) : region_cx;
        pan_y = (lo_y <= hi_y) ? std::clamp(pan_y, lo_y, hi_y) : region_cy;
    }
};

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
    bool point_added = false;
    bool point_removed = false;
};

// Viewport rect for layout-aware rendering.
struct ViewportRect {
    float x = 0, y = 0, w = 0, h = 0;
};

// Shared state for controls.
// Export dialog state.
struct ExportSettings {
    bool show_dialog = false;
    int quality = 92;
    float scale = 1.0f;       // 1.0 = full size
    std::string output_path;  // chosen by user via OS dialog
    bool browse_requested = false;  // triggers OS save dialog
    bool do_export = false;         // user clicked Export
    int full_w = 0, full_h = 0;    // full image dimensions (after crop + orientation)
};

// Brush radius as a fraction of the image diagonal. The limits are a judgement
// call: about 7 px and half the height of a 24-megapixel photo.
constexpr float BRUSH_SIZE_MIN = 0.001f;
constexpr float BRUSH_SIZE_MAX = 0.3f;

struct DrawState {
    DisplayParams& dp;
    bool has_image = false;   // true when an image is loaded
    SDL_GPUTexture* logo_texture = nullptr;  // branding logo for empty state
    bool is_loading = false;   // true while async file load is in progress
    std::string job_label;      // background work in progress; empty = none
    float job_fraction = 0.0f; // of the step, 0..1
    std::optional<WorkStep> edit_step;  // slow edit step that is running, not an export's
    std::string status_text;    // result of the last export, shown for a while
    bool dirty = true;
    bool curve_lut_dirty = true;
    bool hist_dirty = true;
    bool render_dirty = false;  // request re-render without reprocessing
    bool zone_highlight_enabled = false;
    bool show_tone_tooltip = false;
    int hovered_zone = -1;
    bool interacting = false;
    CurveDragState curve_drag;

    float curve_lut[CURVE_LUT_SIZE];
    float base_lut[CURVE_LUT_SIZE];
    float hist[HIST_BINS];


    // Masks
    MaskList masks;
    bool gradient_dragging = false;  // true while click-dragging to define gradient
    int gradient_drag_shape = -1;    // shape index being defined

    // Path drawing/editing state
    bool polygon_drawing = false;     // true while placing path vertices
    int polygon_draw_shape = -1;      // shape index being drawn
    int polygon_drag_vertex = -1;     // vertex being dragged (-1 = none)
    bool polygon_drag_whole = false;  // true while dragging entire path
    float polygon_drag_anchor_x = 0;  // normalised image coords at drag start
    float polygon_drag_anchor_y = 0;

    // Brush tool: settings for the next stroke. Not part of the edit; each
    // stroke keeps the values it was painted with.
    float brush_size = 0.05f;        // radius, fraction of the image diagonal
    float brush_softness = 0.5f;
    float brush_strength = 1.0f;
    bool brush_erase = false;        // Ctrl erases too
    bool brush_painting = false;     // the selected brush's last stroke is being drawn

    // Hue mixer targeted adjust tool: while on, a left-drag on the image
    // moves the clicked colour's bands (vertical drag, up = brighter).
    bool hue_pick_mode = false;
    bool hue_pick_dragging = false;
    bool hue_pick_valid = false;            // a point has been sampled
    float hue_pick_nx = 0, hue_pick_ny = 0; // sampled point, displayed image (0..1)
    float hue_pick_w[raw_mono::kHueBands] = {};        // band weights at the point
    float hue_pick_s = 0;                   // colour weight at the point
    float hue_pick_start_ev[raw_mono::kHueBands] = {};
    float hue_pick_start_y = 0;             // mouse y at drag start (screen px)
    bool zone_group_open[NUM_ZONE_GROUPS] = {};  // Zones tool: groups showing their zones
    ZoneRange zone_tint{-1, -1};            // zones pointed at in the Zones tool: tint them
    int hue_overlay_band = -1;              // band slider hovered, button up: tint its area

    // Edit history
    EditHistory history;
    std::string last_active_control;
    uint64_t scroll_edit_time = 0;

    // Preset tracking (mutable copy for UI — opts is const)
    std::string current_preset;

    // Filter tracking (interactive filter switching for gain-map modes)
    bool filter_interactive = false;  // true for RGB sources (filters apply)
    bool gpu_llf = true;             // use GPU Fourier LLF when available
    std::string current_filter;

    bool has_colour = true;          // the source has RGB

    // Lens correction status (from pipeline)
    bool lens_correction_available = false;
    bool no_shake_found = false;     // looked for camera shake; there is none
    float auto_sharpen_sigma = 0.0f;  // capture-sharpen PSF sigma measured at load (0 = none)
    std::string lens_profile_info;

    // Path of the file being edited (owned copy)
    std::string file_path;

    // Sidecar auto-save
    std::string sidecar_input_path;        // input file path for sidecar
    const Options* sidecar_opts = nullptr;  // pipeline options for saving
    bool sidecar_save_pending = false;

    // Crop mode
    bool crop_mode = false;
    int crop_drag_edge = -1;        // -1=none, 0-3=edges (L/T/R/B), 4-7=corners (TL/TR/BR/BL)
    bool crop_drag_interior = false;
    float crop_drag_start_mx = 0, crop_drag_start_my = 0;
    CropRect crop_drag_start;

    // Layout state
    bool mask_mode = false;
    bool history_panel_open = false;
    float right_panel_width = 300.0f;
    float left_panel_width = 220.0f;

    // Viewport rect for overlay offset
    ViewportRect viewport;

    // Zoom level display (set by main loop before draw_layout)
    float current_zoom_pct = 100.0f;

    // Toolbar zoom actions (consumed by main loop)
    bool toolbar_fit_zoom = false;
    bool toolbar_100_zoom = false;
    bool toolbar_zoom_in = false;
    bool toolbar_zoom_out = false;

    // Toolbar file actions (consumed by main loop)
    bool open_file_requested = false;
    bool export_requested = false;

    // Export dialog
    ExportSettings export_settings;
};

// --- Inline helper functions ---

// Log-scaled input axis for curve display.
// Maps linear [0,1] to screen X using log2(x / 0.18).
// Range: [-5, +2.5] stops -> Zone V (0.18) at ~67% from left.
inline float log_to_screen(float x, float curve_w) {
    if (x <= 0.0f) return 0.0f;
    float stops = std::log2(x / 0.18f);
    float t = (stops - LOG_RANGE_LO) / LOG_RANGE;
    return std::clamp(t, 0.0f, 1.0f) * curve_w;
}

inline float screen_to_linear(float sx, float curve_w) {
    if (sx <= 0.0f) return 0.0f;
    float t = sx / curve_w;
    float stops = LOG_RANGE_LO + t * LOG_RANGE;
    return std::clamp(0.18f * std::exp2(stops), 0.0f, 1.0f);
}

// The darkest input that a tone LUT prints as the given zone or lighter, or -1
// if it never gets there.  Zone 0 has a place only if the LUT reaches black.
inline float input_for_zone(const float* lut, int size, float zone)
{
    const float y = linear_from_zone(zone);
    if (zone <= 0.0f) return lut[0] <= 0.0f ? 0.0f : -1.0f;
    if (lut[0] >= y) return lut[0] == y ? 0.0f : -1.0f;
    for (int i = 1; i < size; ++i)
        if (lut[i] >= y)
            return (i - 1 + (y - lut[i - 1]) / (lut[i] - lut[i - 1])) / (size - 1);
    return -1.0f;
}

// Convert screen mouse position to a point in the image, in pixels.
// The point may lie outside the image.
inline void screen_to_image_point(const ViewState& v, float mx, float my,
                                  float& tex_x, float& tex_y)
{
    // Screen -> display-space
    float disp_x = v.pan_x + (mx - v.win_w * 0.5f) / v.zoom;
    float disp_y = v.pan_y + (my - v.win_h * 0.5f) / v.zoom;

    // Display-space -> texture-space (reverse of orientation transform)
    switch (v.orientation) {
    default:
    case 1: // Normal
        tex_x = disp_x; tex_y = disp_y; break;
    case 3: // 180
        tex_x = v.img_w - disp_x; tex_y = v.img_h - disp_y; break;
    case 6: // 90 CW: display (x,y) -> tex (y, img_h - x)
        tex_x = disp_y; tex_y = v.img_h - disp_x; break;
    case 8: // 90 CCW: display (x,y) -> tex (img_w - y, x)
        tex_x = v.img_w - disp_y; tex_y = disp_x; break;
    }
}

// Convert screen mouse position to image pixel coordinates.
// Returns false if outside the image bounds.
inline bool screen_to_image_pixel(const ViewState& v, float mx, float my,
                                  int& col, int& row)
{
    float tex_x, tex_y;
    screen_to_image_point(v, mx, my, tex_x, tex_y);
    col = static_cast<int>(tex_x);
    row = static_cast<int>(tex_y);
    return col >= 0 && col < v.img_w && row >= 0 && row < v.img_h;
}

// Convert screen mouse position to normalised image coordinates (0..1).
inline bool screen_to_image_norm(const ViewState& v, float mx, float my,
                                 float& nx, float& ny)
{
    int col, row;
    if (!screen_to_image_pixel(v, mx, my, col, row))
        return false;
    nx = static_cast<float>(col) / v.img_w;
    ny = static_cast<float>(row) / v.img_h;
    return true;
}

// Convert normalised image coordinates to screen position.
inline void image_norm_to_screen(const ViewState& v, float nx, float ny,
                                 float& sx, float& sy)
{
    float tex_x = nx * v.img_w;
    float tex_y = ny * v.img_h;

    float disp_x, disp_y;
    switch (v.orientation) {
    default:
    case 1: disp_x = tex_x; disp_y = tex_y; break;
    case 3: disp_x = v.img_w - tex_x; disp_y = v.img_h - tex_y; break;
    case 6: disp_x = v.img_h - tex_y; disp_y = tex_x; break;
    case 8: disp_x = tex_y; disp_y = v.img_w - tex_x; break;
    }

    sx = v.win_w * 0.5f + (disp_x - v.pan_x) * v.zoom;
    sy = v.win_h * 0.5f + (disp_y - v.pan_y) * v.zoom;
}

// Finished tone of an exposed scene value (linear, 1 = white level): its zone
// after the whole tone curve, and the group whose Tone slider moves it.
// Effects, coating, grain and masks are not included.
struct ToneReadout { float zone; int group; };

inline ToneReadout tone_readout(const DisplayParams& dp, float exposed)
{
    constexpr int N = 1024;  // as the preview's own LUT
    const UserParams& u = dp.user;
    float lut[N];
    build_tone_lut(lut, N, u.base_curve, dp.black_point, dp.white_point);
    apply_tone_controls_to_lut(lut, N, {}, u.contrast, u.soft_contrast,
                               u.tonal_shift, u.lift_whites, u.deepen_blacks, {});
    const float x = std::clamp(exposed, 0.0f, 1.0f) * (N - 1);
    const int i = std::min(static_cast<int>(x), N - 2);
    auto zone = [&] {
        return zone_from_linear(lut[i] + (x - i) * (lut[i + 1] - lut[i]));
    };
    // The sliders pick their tones before they move them, so the group must be
    // read there too.  Read after the move, a tone pushed into the next group
    // would name a slider that has no hold on it.
    const int group = zone_group_at(zone());
    apply_region_offsets_to_lut(lut, N, u.parametric);
    apply_zone_moves_to_lut(lut, N, dp.zone_moves());
    return { zone(), group };
}

// --- Function declarations (implemented in separate .cpp files) ---

// Draw the mask panel (mask list, shape controls, create/delete).
void draw_mask_panel(DrawState& s);

// Brush tool. Positions are relative to the viewport.
// The selected brush shape, or null when the brush is not the current tool.
BrushParams* active_brush(DrawState& s);
void brush_begin(DrawState& s, const ViewState& view, float mx, float my, bool erase);
void brush_extend(DrawState& s, const ViewState& view, float mx, float my);
void brush_finish(DrawState& s, const ViewState& view);
void brush_cancel(DrawState& s);


// Draw mask overlay and gradient guide lines on the image viewport.
// When gpu_chain_active=true, alpha overlay is rendered by the GPU shader.
void draw_mask_overlays(DrawState& s, const ViewState& view,
                        const MonoImage* scene = nullptr,
                        bool gpu_chain_active = false);

// Section drawing functions (extracted from draw_controls, called by layout).
void draw_histogram_curve_section(DrawState& s);
void draw_filter_section(DrawState& s, float slider_w, bool& any_active);
void draw_preset_section(DrawState& s, float slider_w);
void draw_basic_section(DrawState& s, float slider_w, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_tone_section(DrawState& s, float slider_w, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_zones_section(DrawState& s, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_effects_section(DrawState& s, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_grain_section(DrawState& s, bool& any_active);
void draw_coating_section(DrawState& s, bool& any_active);
void draw_lens_shake_section(DrawState& s, bool& any_active);
void draw_noise_section(DrawState& s, bool& any_active);
void draw_sharpening_section(DrawState& s, bool& any_active);
void draw_split_tone_section(DrawState& s, float slider_w, bool mask_mode, MaskAdjustments* ma, const std::string& mask_name, bool& any_active);
void draw_history_panel(DrawState& s);

} // namespace raw_mono
