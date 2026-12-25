#include "mask.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>

namespace raw_mono {

void generate_linear_gradient(float* alpha, int w, int h,
                              const LinearGradientParams& params,
                              const AlphaViewportInfo* vp)
{
    // Convert normalised coords to pixel coords
    float px0, py0, px1, py1;
    if (vp) {
        float sx = static_cast<float>(w) / vp->viewport_src_w;
        float sy = static_cast<float>(h) / vp->viewport_src_h;
        px0 = (params.x0 * vp->full_w - vp->viewport_x0) * sx;
        py0 = (params.y0 * vp->full_h - vp->viewport_y0) * sy;
        px1 = (params.x1 * vp->full_w - vp->viewport_x0) * sx;
        py1 = (params.y1 * vp->full_h - vp->viewport_y0) * sy;
    } else {
        px0 = params.x0 * w; py0 = params.y0 * h;
        px1 = params.x1 * w; py1 = params.y1 * h;
    }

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
                              const RadialGradientParams& params,
                              const AlphaViewportInfo* vp)
{
    float pcx, pcy, diag;
    if (vp) {
        float sx = static_cast<float>(w) / vp->viewport_src_w;
        float sy = static_cast<float>(h) / vp->viewport_src_h;
        pcx = (params.cx * vp->full_w - vp->viewport_x0) * sx;
        pcy = (params.cy * vp->full_h - vp->viewport_y0) * sy;
        // Use full-image diagonal for consistent radius
        diag = std::sqrt(static_cast<float>(vp->full_w) * vp->full_w
                       + static_cast<float>(vp->full_h) * vp->full_h) * sx;
    } else {
        pcx = params.cx * w;
        pcy = params.cy * h;
        diag = std::sqrt(static_cast<float>(w) * w + static_cast<float>(h) * h);
    }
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
                                  const SceneRef* scene,
                                  const AlphaViewportInfo* vp)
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
    int sx, sy;
    if (vp) {
        float scale_x = static_cast<float>(w) / vp->viewport_src_w;
        float scale_y = static_cast<float>(h) / vp->viewport_src_h;
        sx = std::clamp(static_cast<int>((params.sample_x * vp->full_w - vp->viewport_x0) * scale_x), 0, w - 1);
        sy = std::clamp(static_cast<int>((params.sample_y * vp->full_h - vp->viewport_y0) * scale_y), 0, h - 1);
    } else {
        sx = std::clamp(static_cast<int>(params.sample_x * w), 0, w - 1);
        sy = std::clamp(static_cast<int>(params.sample_y * h), 0, h - 1);
    }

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

// Map a normalised coordinate to pixel coordinate, accounting for optional viewport.
static inline float vp_map_x(float norm_x, int w, const AlphaViewportInfo* vp)
{
    if (vp) {
        float sx = static_cast<float>(w) / vp->viewport_src_w;
        return (norm_x * vp->full_w - vp->viewport_x0) * sx;
    }
    return norm_x * w;
}

static inline float vp_map_y(float norm_y, int h, const AlphaViewportInfo* vp)
{
    if (vp) {
        float sy = static_cast<float>(h) / vp->viewport_src_h;
        return (norm_y * vp->full_h - vp->viewport_y0) * sy;
    }
    return norm_y * h;
}

std::vector<std::pair<float,float>> tessellate_path(const PathParams& params, int w, int h,
                                                     const AlphaViewportInfo* vp)
{
    std::vector<std::pair<float,float>> poly;
    const auto& verts = params.vertices;
    int n = static_cast<int>(verts.size());
    if (n < 2) return poly;

    for (int i = 0; i < n; ++i) {
        int i1 = (i + 1) % n;
        bool either_sharp = verts[i].sharp || verts[i1].sharp;

        if (either_sharp) {
            // Straight segment — emit endpoint
            poly.push_back({vp_map_x(verts[i1].x, w, vp), vp_map_y(verts[i1].y, h, vp)});
        } else {
            // Catmull-Rom cubic between P1=verts[i] and P2=verts[i1]
            int i0 = (i - 1 + n) % n;
            int i2 = (i + 2) % n;
            float p0x = vp_map_x(verts[i0].x, w, vp), p0y = vp_map_y(verts[i0].y, h, vp);
            float p1x = vp_map_x(verts[i].x, w, vp),  p1y = vp_map_y(verts[i].y, h, vp);
            float p2x = vp_map_x(verts[i1].x, w, vp), p2y = vp_map_y(verts[i1].y, h, vp);
            float p3x = vp_map_x(verts[i2].x, w, vp), p3y = vp_map_y(verts[i2].y, h, vp);

            constexpr int STEPS = 20;
            for (int s = 1; s <= STEPS; ++s) {
                float t = static_cast<float>(s) / STEPS;
                float t2 = t * t, t3 = t2 * t;
                float x = 0.5f * ((2*p1x) + (-p0x+p2x)*t
                         + (2*p0x - 5*p1x + 4*p2x - p3x)*t2
                         + (-p0x + 3*p1x - 3*p2x + p3x)*t3);
                float y = 0.5f * ((2*p1y) + (-p0y+p2y)*t
                         + (2*p0y - 5*p1y + 4*p2y - p3y)*t2
                         + (-p0y + 3*p1y - 3*p2y + p3y)*t3);
                poly.push_back({x, y});
            }
        }
    }
    return poly;
}

void generate_path(float* alpha, int w, int h, const PathParams& params,
                   const AlphaViewportInfo* vp)
{
    std::fill(alpha, alpha + w * h, 0.0f);

    if (!params.closed || params.vertices.size() < 3)
        return;

    auto poly = tessellate_path(params, w, h, vp);
    int n = static_cast<int>(poly.size());
    if (n < 3) return;

    // Bounding box
    float min_y = poly[0].second, max_y = poly[0].second;
    for (auto& pt : poly) {
        if (pt.second < min_y) min_y = pt.second;
        if (pt.second > max_y) max_y = pt.second;
    }
    int y0 = std::max(0, static_cast<int>(std::floor(min_y)));
    int y1 = std::min(h - 1, static_cast<int>(std::ceil(max_y)));

    // Even-odd ray-casting fill
    #pragma omp parallel for schedule(static)
    for (int y = y0; y <= y1; ++y) {
        float fy = static_cast<float>(y) + 0.5f;
        for (int x = 0; x < w; ++x) {
            float fx = static_cast<float>(x) + 0.5f;
            int crossings = 0;
            for (int i = 0; i < n; ++i) {
                int j = (i + 1) % n;
                float yi = poly[i].second, yj = poly[j].second;
                if ((yi <= fy && yj > fy) || (yj <= fy && yi > fy)) {
                    float xi = poly[i].first, xj = poly[j].first;
                    float t = (fy - yi) / (yj - yi);
                    float cross_x = xi + t * (xj - xi);
                    if (fx < cross_x)
                        ++crossings;
                }
            }
            if (crossings & 1)
                alpha[y * w + x] = 1.0f;
        }
    }
}

static void generate_shape(float* alpha, int w, int h, const Shape& shape,
                            const SceneRef* scene,
                            const AlphaViewportInfo* vp = nullptr)
{
    if (auto* p = std::get_if<LinearGradientParams>(&shape.params))
        generate_linear_gradient(alpha, w, h, *p, vp);
    else if (auto* p = std::get_if<RadialGradientParams>(&shape.params))
        generate_radial_gradient(alpha, w, h, *p, vp);
    else if (auto* p = std::get_if<LuminanceSelectionParams>(&shape.params))
        generate_luminance_selection(alpha, w, h, *p, scene, vp);
    else if (auto* p = std::get_if<PathParams>(&shape.params))
        generate_path(alpha, w, h, *p, vp);
}

void generate_mask_alpha(Mask& mask, int w, int h, const SceneRef* scene,
                         const AlphaViewportInfo* vp)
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
    generate_shape(mask.alpha.data(), w, h, mask.shapes[0], scene, vp);
    if (mask.inverted) {
        for (int j = 0; j < w * h; ++j)
            mask.alpha[j] = 1.0f - mask.alpha[j];
    }

    // Combine additional shapes
    for (size_t i = 1; i < mask.shapes.size(); ++i) {
        std::vector<float> tmp(w * h);
        generate_shape(tmp.data(), w, h, mask.shapes[i], scene, vp);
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

    // Blur and feathering are in pixels of the full image; convert them to
    // this grid, so preview and export give the same edge. The mean of both
    // axes matters only for the coarse overlay grid, whose cells aren't square.
    float grid_scale = 1.0f;
    if (vp)
        grid_scale = std::sqrt(static_cast<float>(w) / vp->viewport_src_w
                             * static_cast<float>(h) / vp->viewport_src_h);
    else if (scene && scene->width > 0 && scene->height > 0)
        grid_scale = std::sqrt(static_cast<float>(w) / scene->width
                             * static_cast<float>(h) / scene->height);
    const int feather_radius =
        static_cast<int>(std::lround(mask.feathering * grid_scale));
    const float blur_sigma = mask.blur * grid_scale;

    // Feathering: guided filter snaps mask edges to scene edges.
    // Applied before blur (matches darktable's default order).
    if (feather_radius > 0 && scene && scene->data && scene->width > 0 && scene->height > 0) {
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
                      w, h, feather_radius, 0.001f);
        mask.alpha.swap(tmp);
    }

    // Blur: gentle Gaussian smoothing of mask edges.
    if (blur_sigma > 0.0f) {
        std::vector<float> tmp(w * h);
        gaussian_blur(mask.alpha.data(), tmp.data(), w, h, blur_sigma);
        mask.alpha.swap(tmp);
    }

    mask.alpha_dirty = false;
}

} // namespace raw_mono
