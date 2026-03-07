#pragma once

#include "raw_mono/presets.h"

#include <string>
#include <vector>

namespace raw_mono {

enum class ShapeType { LinearGradient, RadialGradient };

enum class CombineMode { Union, Subtract, Intersect };

struct LinearGradientGeo {
    float x0 = 0.5f, y0 = 0.3f;  // normalised 0..1 of image dims
    float x1 = 0.5f, y1 = 0.7f;
    float feather = 0.5f;         // transition width as fraction of gradient length
};

struct RadialGradientGeo {
    float cx = 0.5f, cy = 0.5f;  // center (normalised 0..1)
    float radius = 0.25f;         // normalised to image diagonal
    float feather = 0.5f;         // transition width as fraction of radius
};

struct Shape {
    ShapeType type = ShapeType::LinearGradient;
    LinearGradientGeo linear_geo;
    RadialGradientGeo radial_geo;
};

struct MaskAdjustments {
    float ev_offset = 0.0f;
    ParametricAdjust parametric;
    float contrast = 0.0f;
    float clarity = 0.0f;
    float clarity_radius = 60.0f;

    bool is_zero() const {
        return ev_offset == 0.0f
            && parametric[0] == 0.0f && parametric[1] == 0.0f
            && parametric[2] == 0.0f && parametric[3] == 0.0f
            && contrast == 0.0f && clarity == 0.0f;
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

// Alpha generation
void generate_linear_gradient(float* alpha, int w, int h,
                              const LinearGradientGeo& geo);
void generate_radial_gradient(float* alpha, int w, int h,
                              const RadialGradientGeo& geo);
void generate_mask_alpha(Mask& mask, int w, int h);

} // namespace raw_mono
