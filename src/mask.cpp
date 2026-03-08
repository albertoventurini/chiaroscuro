#include "mask.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

namespace raw_mono {

void generate_linear_gradient(float* alpha, int w, int h,
                              const LinearGradientParams& params)
{
    // Convert normalised coords to pixel coords
    float px0 = params.x0 * w, py0 = params.y0 * h;
    float px1 = params.x1 * w, py1 = params.y1 * h;

    float dx = px1 - px0, dy = py1 - py0;
    float len2 = dx * dx + dy * dy;
    if (len2 < 1e-6f) {
        // Degenerate: fill with 0
        std::fill(alpha, alpha + w * h, 0.0f);
        return;
    }

    float inv_len2 = 1.0f / len2;

    // Feather zone in projection units (0..1 along gradient vector)
    float feather_half = params.feather * 0.5f;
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

void generate_radial_gradient(float* alpha, int w, int h,
                              const RadialGradientParams& params)
{
    float pcx = params.cx * w;
    float pcy = params.cy * h;
    float diag = std::sqrt(static_cast<float>(w) * w + static_cast<float>(h) * h);
    float pixel_radius = params.radius * diag;

    if (pixel_radius < 1e-6f) {
        std::fill(alpha, alpha + w * h, 0.0f);
        return;
    }

    float inv_radius = 1.0f / pixel_radius;
    float feather_half = params.feather * 0.5f;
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

void generate_luminance_selection(float* alpha, int w, int h,
                                  const LuminanceSelectionParams& params,
                                  const SceneRef* scene)
{
    std::fill(alpha, alpha + w * h, 0.0f);

    if (!scene || !scene->data || scene->width <= 0 || scene->height <= 0
        || scene->white_level <= 0.0f)
        return;

    static constexpr float MIN_VAL = 1e-6f;
    float inv_wl = 1.0f / scene->white_level;
    float target_ev = std::log2(std::max(params.target * inv_wl, MIN_VAL));
    float max_dist = params.range_ev + params.feather_ev;

    // Map normalised sample position to alpha grid coords
    int sx = std::clamp(static_cast<int>(params.sample_x * w), 0, w - 1);
    int sy = std::clamp(static_cast<int>(params.sample_y * h), 0, h - 1);

    // Visited bitmap
    std::vector<bool> visited(w * h, false);
    std::queue<int> queue;

    // Seed
    int seed = sy * w + sx;
    visited[seed] = true;

    // Compute alpha for a pixel given its EV distance from target
    auto compute_alpha = [&](float dist) -> float {
        if (dist <= params.range_ev) return 1.0f;
        float t = (dist - params.range_ev) / std::max(params.feather_ev, 1e-6f);
        t = std::clamp(t, 0.0f, 1.0f);
        return 1.0f - t * t * (3.0f - 2.0f * t);
    };

    // Sample scene value at alpha grid position (nearest-neighbour mapping)
    auto sample_ev = [&](int ax, int ay) -> float {
        int sc = std::clamp(ax * scene->width / w, 0, scene->width - 1);
        int sr = std::clamp(ay * scene->height / h, 0, scene->height - 1);
        float pix = scene->data[sr * scene->width + sc];
        return std::log2(std::max(pix * inv_wl, MIN_VAL));
    };

    // Check seed pixel
    {
        float dist = std::fabs(sample_ev(sx, sy) - target_ev);
        if (dist >= max_dist) return;
        alpha[seed] = compute_alpha(dist);
        queue.push(seed);
    }

    // 8-connected BFS offsets
    static constexpr int dx8[] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int dy8[] = {-1, -1, -1, 0, 0, 1, 1, 1};

    while (!queue.empty()) {
        int idx = queue.front();
        queue.pop();
        int cx = idx % w;
        int cy = idx / w;

        for (int d = 0; d < 8; ++d) {
            int nx = cx + dx8[d];
            int ny = cy + dy8[d];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            int nidx = ny * w + nx;
            if (visited[nidx]) continue;
            visited[nidx] = true;

            float dist = std::fabs(sample_ev(nx, ny) - target_ev);
            if (dist >= max_dist) continue;

            alpha[nidx] = compute_alpha(dist);
            queue.push(nidx);
        }
    }
}

static void generate_shape(float* alpha, int w, int h, const Shape& shape,
                            const SceneRef* scene)
{
    if (auto* p = std::get_if<LinearGradientParams>(&shape.params))
        generate_linear_gradient(alpha, w, h, *p);
    else if (auto* p = std::get_if<RadialGradientParams>(&shape.params))
        generate_radial_gradient(alpha, w, h, *p);
    else if (auto* p = std::get_if<LuminanceSelectionParams>(&shape.params))
        generate_luminance_selection(alpha, w, h, *p, scene);
}

void generate_mask_alpha(Mask& mask, int w, int h, const SceneRef* scene)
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
    generate_shape(mask.alpha.data(), w, h, mask.shapes[0], scene);
    if (mask.inverted) {
        for (int j = 0; j < w * h; ++j)
            mask.alpha[j] = 1.0f - mask.alpha[j];
    }

    // Combine additional shapes
    for (size_t i = 1; i < mask.shapes.size(); ++i) {
        std::vector<float> tmp(w * h);
        generate_shape(tmp.data(), w, h, mask.shapes[i], scene);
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

    // Feathering: guided filter snaps mask edges to scene edges.
    // Applied before blur (matches darktable's default order).
    if (mask.feathering > 0.0f && scene && scene->data && scene->width > 0 && scene->height > 0) {
        int radius = std::max(1, static_cast<int>(mask.feathering));

        // Resample scene luminance to alpha grid resolution
        std::vector<float> guide(w * h);
        float inv_wl = (scene->white_level > 0.0f) ? 1.0f / scene->white_level : 1.0f;
        for (int y = 0; y < h; ++y) {
            int sy = std::clamp(y * scene->height / h, 0, scene->height - 1);
            for (int x = 0; x < w; ++x) {
                int sx = std::clamp(x * scene->width / w, 0, scene->width - 1);
                guide[y * w + x] = scene->data[sy * scene->width + sx] * inv_wl;
            }
        }

        std::vector<float> tmp(w * h);
        guided_filter(guide.data(), mask.alpha.data(), tmp.data(),
                      w, h, radius, 0.001f);
        mask.alpha.swap(tmp);
    }

    // Blur: gentle Gaussian smoothing of mask edges.
    if (mask.blur > 0.0f) {
        std::vector<float> tmp(w * h);
        gaussian_blur(mask.alpha.data(), tmp.data(), w, h, mask.blur);
        mask.alpha.swap(tmp);
    }

    mask.alpha_dirty = false;
}

} // namespace raw_mono
