#include "mask.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

void generate_linear_gradient(float* alpha, int w, int h,
                              const LinearGradientGeo& geo)
{
    // Convert normalised coords to pixel coords
    float px0 = geo.x0 * w, py0 = geo.y0 * h;
    float px1 = geo.x1 * w, py1 = geo.y1 * h;

    float dx = px1 - px0, dy = py1 - py0;
    float len2 = dx * dx + dy * dy;
    if (len2 < 1e-6f) {
        // Degenerate: fill with 0
        std::fill(alpha, alpha + w * h, 0.0f);
        return;
    }

    float inv_len2 = 1.0f / len2;
    float len = std::sqrt(len2);

    // Feather zone in projection units (0..1 along gradient vector)
    float feather_half = geo.feather * 0.5f;
    float t_start = 0.5f - feather_half;  // alpha goes from 0 here
    float t_end   = 0.5f + feather_half;  // to 1 here
    float t_range = t_end - t_start;
    if (t_range < 1e-6f) t_range = 1e-6f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float vx = x - px0, vy = y - py0;
            float t = (vx * dx + vy * dy) * inv_len2;

            // Smoothstep in feather zone
            float s = std::clamp((t - t_start) / t_range, 0.0f, 1.0f);
            alpha[y * w + x] = s * s * (3.0f - 2.0f * s);
        }
    }
}

static void generate_shape(float* alpha, int w, int h, const Shape& shape)
{
    if (shape.type == ShapeType::LinearGradient)
        generate_linear_gradient(alpha, w, h, shape.linear_geo);
    else if (shape.type == ShapeType::RadialGradient)
        generate_radial_gradient(alpha, w, h, shape.radial_geo);
}

void generate_radial_gradient(float* alpha, int w, int h,
                              const RadialGradientGeo& geo)
{
    float pcx = geo.cx * w;
    float pcy = geo.cy * h;
    float diag = std::sqrt(static_cast<float>(w) * w + static_cast<float>(h) * h);
    float pixel_radius = geo.radius * diag;

    if (pixel_radius < 1e-6f) {
        std::fill(alpha, alpha + w * h, 0.0f);
        return;
    }

    float inv_radius = 1.0f / pixel_radius;
    float feather_half = geo.feather * 0.5f;
    float t_inner = 1.0f - feather_half;
    float t_outer = 1.0f + feather_half;
    float t_range = t_outer - t_inner;
    if (t_range < 1e-6f) t_range = 1e-6f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float dx = x - pcx, dy = y - pcy;
            float dist = std::sqrt(dx * dx + dy * dy);
            float t = dist * inv_radius;

            // Inside = 1, outside = 0, smoothstep in feather zone
            float s = std::clamp((t - t_inner) / t_range, 0.0f, 1.0f);
            alpha[y * w + x] = 1.0f - s * s * (3.0f - 2.0f * s);
        }
    }
}

void generate_mask_alpha(Mask& mask, int w, int h)
{
    if (!mask.alpha_dirty && mask.alpha_w == w && mask.alpha_h == h)
        return;

    mask.alpha.resize(w * h);
    mask.alpha_w = w;
    mask.alpha_h = h;

    if (mask.shapes.empty()) {
        std::fill(mask.alpha.begin(), mask.alpha.end(), 0.0f);
        mask.alpha_dirty = false;
        return;
    }

    // Generate first shape (invert per-shape before combining)
    generate_shape(mask.alpha.data(), w, h, mask.shapes[0]);
    if (mask.inverted) {
        for (int j = 0; j < w * h; ++j)
            mask.alpha[j] = 1.0f - mask.alpha[j];
    }

    // Combine additional shapes
    for (size_t i = 1; i < mask.shapes.size(); ++i) {
        std::vector<float> tmp(w * h);
        generate_shape(tmp.data(), w, h, mask.shapes[i]);
        if (mask.inverted) {
            for (int j = 0; j < w * h; ++j)
                tmp[j] = 1.0f - tmp[j];
        }

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < w * h; ++j) {
            switch (mask.combine) {
            case CombineMode::Union:
                mask.alpha[j] = std::max(mask.alpha[j], tmp[j]);
                break;
            case CombineMode::Subtract:
                mask.alpha[j] = std::clamp(mask.alpha[j] - tmp[j], 0.0f, 1.0f);
                break;
            case CombineMode::Intersect:
                mask.alpha[j] = std::min(mask.alpha[j], tmp[j]);
                break;
            }
        }
    }

    mask.alpha_dirty = false;
}

} // namespace raw_mono
