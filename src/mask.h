#pragma once

#include "raw_mono/geometry.h"
#include "raw_mono/presets.h"
#include "raw_mono/zone_moves.h"

#include <memory>
#include <optional>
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

struct BrushPoint {
    float x = 0.0f, y = 0.0f;  // normalised image coords; may lie outside 0..1
    friend bool operator==(const BrushPoint& a, const BrushPoint& b) {
        return a.x == b.x && a.y == b.y;
    }
};

// One brush stroke: everything within `size` of the line through the points.
struct BrushStroke {
    std::vector<BrushPoint> points;
    float size = 0.05f;      // radius, normalised to image diagonal
    float softness = 0.5f;   // part of the radius that fades out (0 = hard edge)
    float strength = 1.0f;   // coverage in the solid core
    bool erase = false;
    friend bool operator==(const BrushStroke& a, const BrushStroke& b) {
        return a.points == b.points && a.size == b.size
            && a.softness == b.softness && a.strength == b.strength
            && a.erase == b.erase;
    }
};

// Strokes never change once made, so the undo history, named snapshots and
// export jobs share them instead of copying every point.
using BrushStrokePtr = std::shared_ptr<const BrushStroke>;

struct BrushParams {
    std::vector<BrushStrokePtr> strokes;  // in painting order, never null
    friend bool operator==(const BrushParams& a, const BrushParams& b) {
        if (a.strokes.size() != b.strokes.size()) return false;
        for (size_t i = 0; i < a.strokes.size(); ++i)
            if (a.strokes[i] != b.strokes[i] && !(*a.strokes[i] == *b.strokes[i]))
                return false;
        return true;
    }
};

using ShapeParams = std::variant<LinearGradientParams,
                                 RadialGradientParams,
                                 LuminanceSelectionParams,
                                 PathParams,
                                 BrushParams>;

struct Shape {
    ShapeParams params;
    // How the shape acts on the result of the shapes before it.  The first
    // shape has nothing before it: its mode is ignored.
    CombineMode combine = CombineMode::Union;
    bool inverted = false;  // before combining
    friend bool operator==(const Shape& a, const Shape& b) {
        return a.params == b.params && a.combine == b.combine
            && a.inverted == b.inverted;
    }
    friend bool operator!=(const Shape& a, const Shape& b) { return !(a == b); }
};

// Optional reference to scene data (needed by luminance-dependent shapes).
struct SceneRef {
    const float* data;
    int width, height;
    float white_level;
    // The mask is made on the photo after this geometry.  Leave it at identity
    // when `data` is already warped.
    GeometryParams geometry = {};
    WarpQuality quality = WarpQuality::lanczos;

    WarpSampler sampler() const { return {data, width, height, geometry, quality}; }
};

struct MaskAdjustments {
    float ev_offset = 0.0f;
    ParametricAdjust parametric;
    float contrast = 0.0f;
    float soft_contrast = 0.0f;
    float tonal_shift = 0.0f;
    float lift_whites = 0.0f;
    float deepen_blacks = 0.0f;
    ZoneParams zones;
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
            && zones.is_zero()
            && clarity == 0.0f
            && structure.is_zero()
            && fine_details.is_zero()
            && local_contrast.is_zero()
            && !split_tone.is_active();
    }
};

// Optional viewport info for generating mask alpha on a viewport region.
// When provided, normalized [0,1] shape coordinates are mapped to full-image
// pixel positions, then offset to viewport-local coordinates.
struct AlphaViewportInfo {
    int full_w, full_h;              // full image dimensions (sensor pixels)
    int viewport_x0, viewport_y0;   // viewport origin in full-image sensor pixels
    int viewport_src_w, viewport_src_h; // source viewport size before downsampling
    friend bool operator==(const AlphaViewportInfo& a, const AlphaViewportInfo& b) {
        return a.full_w == b.full_w && a.full_h == b.full_h
            && a.viewport_x0 == b.viewport_x0 && a.viewport_y0 == b.viewport_y0
            && a.viewport_src_w == b.viewport_src_w
            && a.viewport_src_h == b.viewport_src_h;
    }
};

// Alpha of all strokes of a brush shape but the last.  While painting only
// the last stroke changes, so a frame costs one stroke however many there are.
struct BrushCache {
    int w = 0, h = 0, full_w = 0, full_h = 0;
    std::optional<AlphaViewportInfo> vp;
    std::vector<BrushStrokePtr> strokes;
    std::vector<float> alpha;
};

struct Mask {
    std::string name;
    bool enabled = true;
    bool inverted = false;  // flips the combined result of all shapes
    bool show_overlay = false;
    std::vector<Shape> shapes;
    int selected_shape = -1;  // -1 = no shape selected
    MaskAdjustments adjustments;
    float blur = 0.0f;       // Gaussian blur sigma, full-image pixels (0 = off)
    float feathering = 0.0f; // Guided filter radius, full-image pixels (0 = off)

    // Cached combined alpha map
    std::vector<float> alpha;
    int alpha_w = 0, alpha_h = 0;
    std::optional<AlphaViewportInfo> alpha_vp;
    bool alpha_dirty = true;
    std::vector<BrushCache> brush_caches;  // by shape index
};

// Whether the mask depends on the photo's pixels, not only on its shapes.
bool uses_photo(const Mask& mask);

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

// full_w, full_h: image size in pixels, for the aspect ratio (vp overrides it).
void generate_brush(float* alpha, int w, int h, const BrushParams& params,
                    int full_w, int full_h,
                    const AlphaViewportInfo* vp = nullptr,
                    BrushCache* cache = nullptr);

// Drop points that lie within tolerance_px of the line through the others
// (Ramer-Douglas-Peucker).
std::vector<BrushPoint> simplify_stroke(const std::vector<BrushPoint>& points,
                                        int img_w, int img_h, float tolerance_px);

void generate_mask_alpha(Mask& mask, int w, int h,
                         const SceneRef* scene = nullptr,
                         const AlphaViewportInfo* vp = nullptr);

} // namespace raw_mono
