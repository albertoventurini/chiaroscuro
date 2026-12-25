#pragma once

#include "raw_mono/presets.h"

#include <string>
#include <variant>
#include <vector>

namespace raw_mono {

enum class CombineMode { Union, Subtract, Intersect };

struct LinearGradientParams {
    float x0 = 0.5f, y0 = 0.3f;  // normalised 0..1 of image dims
    float x1 = 0.5f, y1 = 0.7f;
    float feather = 0.5f;         // transition width as fraction of gradient length
    friend bool operator==(const LinearGradientParams& a, const LinearGradientParams& b) {
        return a.x0 == b.x0 && a.y0 == b.y0
            && a.x1 == b.x1 && a.y1 == b.y1
            && a.feather == b.feather;
    }
    friend bool operator!=(const LinearGradientParams& a, const LinearGradientParams& b) {
        return !(a == b);
    }
};

struct RadialGradientParams {
    float cx = 0.5f, cy = 0.5f;  // center (normalised 0..1)
    float radius = 0.25f;         // normalised to image diagonal
    float feather = 0.5f;         // transition width as fraction of radius
    friend bool operator==(const RadialGradientParams& a, const RadialGradientParams& b) {
        return a.cx == b.cx && a.cy == b.cy
            && a.radius == b.radius && a.feather == b.feather;
    }
    friend bool operator!=(const RadialGradientParams& a, const RadialGradientParams& b) {
        return !(a == b);
    }
};

struct LuminanceSelectionParams {
    float sample_x = 0.5f, sample_y = 0.5f;  // click position (normalised 0..1)
    float target = 0.0f;                       // sampled scene-linear luminance
    float range_ev = 1.0f;                     // half-width of full-selection zone (EV stops)
    float feather_ev = 0.5f;                   // soft falloff width beyond range (EV stops)
    friend bool operator==(const LuminanceSelectionParams& a, const LuminanceSelectionParams& b) {
        return a.sample_x == b.sample_x && a.sample_y == b.sample_y
            && a.target == b.target
            && a.range_ev == b.range_ev && a.feather_ev == b.feather_ev;
    }
    friend bool operator!=(const LuminanceSelectionParams& a, const LuminanceSelectionParams& b) {
        return !(a == b);
    }
};

struct PathVertex {
    float x = 0.0f, y = 0.0f;  // normalised 0..1
    bool sharp = false;          // true = straight corner, false = smooth curve
    friend bool operator==(const PathVertex& a, const PathVertex& b) {
        return a.x == b.x && a.y == b.y && a.sharp == b.sharp;
    }
    friend bool operator!=(const PathVertex& a, const PathVertex& b) {
        return !(a == b);
    }
};

struct PathParams {
    std::vector<PathVertex> vertices;
    bool closed = false;  // false while drawing, true once complete
    friend bool operator==(const PathParams& a, const PathParams& b) {
        return a.vertices == b.vertices && a.closed == b.closed;
    }
    friend bool operator!=(const PathParams& a, const PathParams& b) {
        return !(a == b);
    }
};

using ShapeParams = std::variant<LinearGradientParams,
                                 RadialGradientParams,
                                 LuminanceSelectionParams,
                                 PathParams>;

struct Shape {
    ShapeParams params;
    friend bool operator==(const Shape& a, const Shape& b) { return a.params == b.params; }
    friend bool operator!=(const Shape& a, const Shape& b) { return !(a == b); }
};

// Optional reference to scene data (needed by luminance-dependent shapes).
struct SceneRef {
    const float* data;
    int width, height;
    float white_level;
};

struct MaskAdjustments {
    float ev_offset = 0.0f;
    ParametricAdjust parametric;
    float contrast = 0.0f;
    float soft_contrast = 0.0f;
    float tonal_shift = 0.0f;
    float lift_whites = 0.0f;
    float deepen_blacks = 0.0f;
    float clarity = 0.0f;
    float clarity_radius = 60.0f;
    StructureParams structure;
    FineDetailsParams fine_details;
    LocalContrastParams local_contrast;
    SplitToneParams split_tone;

    bool is_zero() const {
        return ev_offset == 0.0f
            && parametric[0] == 0.0f && parametric[1] == 0.0f
            && parametric[2] == 0.0f && parametric[3] == 0.0f
            && contrast == 0.0f && soft_contrast == 0.0f
            && tonal_shift == 0.0f
            && lift_whites == 0.0f && deepen_blacks == 0.0f
            && clarity == 0.0f
            && structure.is_zero()
            && fine_details.is_zero()
            && local_contrast.is_zero()
            && !split_tone.is_active();
    }
};

struct Mask {
    std::string name;
    bool enabled = true;
    bool inverted = false;
    bool show_overlay = false;
    CombineMode combine = CombineMode::Union;
    std::vector<Shape> shapes;
    int selected_shape = -1;  // -1 = no shape selected
    MaskAdjustments adjustments;
    float blur = 0.0f;       // Gaussian blur sigma, full-image pixels (0 = off)
    float feathering = 0.0f; // Guided filter radius, full-image pixels (0 = off)

    // Cached combined alpha map
    std::vector<float> alpha;
    int alpha_w = 0, alpha_h = 0;
    bool alpha_dirty = true;
};

struct MaskList {
    std::vector<Mask> masks;
    int selected = -1;  // -1 = no mask selected (global adjustments mode)

    bool has_active_masks() const {
        for (auto& m : masks)
            if (m.enabled && !m.shapes.empty() && !m.adjustments.is_zero())
                return true;
        return false;
    }
};

// Optional viewport info for generating mask alpha on a viewport region.
// When provided, normalized [0,1] shape coordinates are mapped to full-image
// pixel positions, then offset to viewport-local coordinates.
struct AlphaViewportInfo {
    int full_w, full_h;              // full image dimensions (sensor pixels)
    int viewport_x0, viewport_y0;   // viewport origin in full-image sensor pixels
    int viewport_src_w, viewport_src_h; // source viewport size before downsampling
};

// Alpha generation
void generate_linear_gradient(float* alpha, int w, int h,
                              const LinearGradientParams& params,
                              const AlphaViewportInfo* vp = nullptr);
void generate_radial_gradient(float* alpha, int w, int h,
                              const RadialGradientParams& params,
                              const AlphaViewportInfo* vp = nullptr);
void generate_luminance_selection(float* alpha, int w, int h,
                                  const LuminanceSelectionParams& params,
                                  const SceneRef* scene,
                                  const AlphaViewportInfo* vp = nullptr);
void generate_path(float* alpha, int w, int h, const PathParams& params,
                   const AlphaViewportInfo* vp = nullptr);

// Tessellate a closed path (Catmull-Rom splines for smooth vertices) into a dense polyline.
// When vp is provided, vertex coordinates are mapped to viewport-local pixel positions.
std::vector<std::pair<float,float>> tessellate_path(const PathParams& params, int w, int h,
                                                     const AlphaViewportInfo* vp = nullptr);

void generate_mask_alpha(Mask& mask, int w, int h,
                         const SceneRef* scene = nullptr,
                         const AlphaViewportInfo* vp = nullptr);

} // namespace raw_mono
