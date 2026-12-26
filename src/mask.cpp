#include "mask.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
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

    const WarpSampler photo = scene->sampler();

    // Sample scene value at alpha grid position (nearest-neighbour mapping)
    auto sample_ev = [&](int ax, int ay) -> float {
        int sc = std::clamp(ax * scene->width / w, 0, scene->width - 1);
        int sr = std::clamp(ay * scene->height / h, 0, scene->height - 1);
        float pix = photo.at(sc, sr);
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

namespace {

// Where the grid cells lie in the full image, in image pixels.
struct GridMap {
    float x0, y0;          // left/top edge of the grid
    float step_x, step_y;  // cell size
};

GridMap make_grid_map(int w, int h, int full_w, int full_h,
                      const AlphaViewportInfo* vp)
{
    if (vp)
        return {static_cast<float>(vp->viewport_x0), static_cast<float>(vp->viewport_y0),
                static_cast<float>(vp->viewport_src_w) / w,
                static_cast<float>(vp->viewport_src_h) / h};
    return {0.0f, 0.0f, static_cast<float>(full_w) / w, static_cast<float>(full_h) / h};
}

// Paint or erase one stroke.  Coverage depends only on the distance to the
// line, so going over the same spot twice within a stroke, or moving slowly,
// changes nothing.  Strokes build on each other: painting covers a fraction
// of what is still uncovered, erasing removes a fraction of what is covered.
void composite_stroke(float* alpha, int w, int h, const BrushStroke& stroke,
                      int full_w, int full_h, const GridMap& g)
{
    const size_t n = stroke.points.size();
    if (n == 0 || stroke.size <= 0.0f) return;

    const float fw = static_cast<float>(full_w), fh = static_cast<float>(full_h);
    const float radius = stroke.size * std::sqrt(fw * fw + fh * fh);
    float inner = radius * (1.0f - std::clamp(stroke.softness, 0.0f, 1.0f));
    float outer = radius;
    // A step narrower than a cell would alias: widen it to one cell, about
    // the same centre so the stroke keeps its width.
    const float cell = std::sqrt(g.step_x * g.step_y);
    if (outer - inner < cell) {
        const float mid = 0.5f * (inner + outer);
        inner = mid - 0.5f * cell;
        outer = mid + 0.5f * cell;
    }
    const float inv_range = 1.0f / (outer - inner);

    struct Segment { float ax, ay, dx, dy, inv_len2, x_lo, x_hi, y_lo, y_hi; };
    std::vector<Segment> segs;
    segs.reserve(n);
    float y_lo = std::numeric_limits<float>::max(), y_hi = -y_lo;
    for (size_t i = 0; i < std::max<size_t>(n - 1, 1); ++i) {
        const BrushPoint& a = stroke.points[i];
        const BrushPoint& b = stroke.points[std::min(i + 1, n - 1)];
        Segment s;
        s.ax = a.x * fw; s.ay = a.y * fh;
        const float bx = b.x * fw, by = b.y * fh;
        s.dx = bx - s.ax; s.dy = by - s.ay;
        const float len2 = s.dx * s.dx + s.dy * s.dy;
        s.inv_len2 = len2 > 1e-12f ? 1.0f / len2 : 0.0f;
        s.x_lo = std::min(s.ax, bx) - outer; s.x_hi = std::max(s.ax, bx) + outer;
        s.y_lo = std::min(s.ay, by) - outer; s.y_hi = std::max(s.ay, by) + outer;
        y_lo = std::min(y_lo, s.y_lo); y_hi = std::max(y_hi, s.y_hi);
        segs.push_back(s);
    }

    // First and one-past-last cell whose centre may lie in [lo, hi]
    auto cells = [](float lo, float hi, float origin, float step, int count) {
        const float a = std::floor((lo - origin) / step - 0.5f);
        const float b = std::ceil((hi - origin) / step - 0.5f) + 1.0f;
        const float c = static_cast<float>(count);
        return std::pair<int, int>(static_cast<int>(std::clamp(a, 0.0f, c)),
                                   static_cast<int>(std::clamp(b, 0.0f, c)));
    };
    const auto rows = cells(y_lo, y_hi, g.y0, g.step_y, h);

    #pragma omp parallel
    {
        std::vector<float> dist2(w);
        #pragma omp for schedule(dynamic, 16)
        for (int y = rows.first; y < rows.second; ++y) {
            const float py = g.y0 + (y + 0.5f) * g.step_y;
            constexpr float FAR = std::numeric_limits<float>::max();
            std::fill(dist2.begin(), dist2.end(), FAR);
            int x_first = w, x_last = 0;
            for (const Segment& s : segs) {
                if (py < s.y_lo || py > s.y_hi) continue;
                const auto cols = cells(s.x_lo, s.x_hi, g.x0, g.step_x, w);
                x_first = std::min(x_first, cols.first);
                x_last = std::max(x_last, cols.second);
                const float ry = py - s.ay;
                float* d = dist2.data();
                #pragma omp simd
                for (int x = cols.first; x < cols.second; ++x) {
                    const float rx = g.x0 + (x + 0.5f) * g.step_x - s.ax;
                    float t = (rx * s.dx + ry * s.dy) * s.inv_len2;
                    t = std::min(std::max(t, 0.0f), 1.0f);
                    const float ex = rx - t * s.dx, ey = ry - t * s.dy;
                    d[x] = std::min(d[x], ex * ex + ey * ey);
                }
            }
            float* row = alpha + static_cast<size_t>(y) * w;
            for (int x = x_first; x < x_last; ++x) {
                if (dist2[x] >= outer * outer) continue;
                const float t = std::clamp((std::sqrt(dist2[x]) - inner) * inv_range,
                                           0.0f, 1.0f);
                const float c = stroke.strength * (1.0f - t * t * (3.0f - 2.0f * t));
                row[x] = stroke.erase ? row[x] * (1.0f - c)
                                      : row[x] + c * (1.0f - row[x]);
            }
        }
    }
}

} // namespace

void generate_brush(float* alpha, int w, int h, const BrushParams& params,
                    int full_w, int full_h, const AlphaViewportInfo* vp,
                    BrushCache* cache)
{
    const size_t npx = static_cast<size_t>(w) * h;
    if (vp) { full_w = vp->full_w; full_h = vp->full_h; }
    const GridMap g = make_grid_map(w, h, full_w, full_h, vp);
    const auto& strokes = params.strokes;

    // Only screen-sized grids are worth keeping: full-size ones are made once
    // per edit, and a copy per brush would cost a lot of memory.
    constexpr size_t MAX_CACHED_PIXELS = 10'000'000;
    if (!cache || strokes.empty() || npx > MAX_CACHED_PIXELS) {
        if (cache) *cache = {};
        std::fill(alpha, alpha + npx, 0.0f);
        for (const auto& s : strokes)
            composite_stroke(alpha, w, h, *s, full_w, full_h, g);
        return;
    }

    const size_t keep = strokes.size() - 1;
    std::optional<AlphaViewportInfo> vp_key;
    if (vp) vp_key = *vp;
    const bool usable = cache->w == w && cache->h == h
        && cache->full_w == full_w && cache->full_h == full_h
        && cache->vp == vp_key
        && cache->strokes.size() <= keep
        && std::equal(cache->strokes.begin(), cache->strokes.end(), strokes.begin());
    if (!usable) {
        cache->w = w; cache->h = h;
        cache->full_w = full_w; cache->full_h = full_h;
        cache->vp = vp_key;
        cache->strokes.clear();
        cache->alpha.assign(npx, 0.0f);
    }
    while (cache->strokes.size() < keep) {
        const auto& s = strokes[cache->strokes.size()];
        composite_stroke(cache->alpha.data(), w, h, *s, full_w, full_h, g);
        cache->strokes.push_back(s);
    }
    std::copy(cache->alpha.begin(), cache->alpha.end(), alpha);
    composite_stroke(alpha, w, h, *strokes.back(), full_w, full_h, g);
}

std::vector<BrushPoint> simplify_stroke(const std::vector<BrushPoint>& points,
                                        int img_w, int img_h, float tolerance_px)
{
    if (points.size() < 3) return points;
    std::vector<char> keep(points.size(), 0);
    keep.front() = keep.back() = 1;
    std::vector<std::pair<size_t, size_t>> todo{{0, points.size() - 1}};
    while (!todo.empty()) {
        const auto [lo, hi] = todo.back();
        todo.pop_back();
        const float ax = points[lo].x * img_w, ay = points[lo].y * img_h;
        const float dx = points[hi].x * img_w - ax, dy = points[hi].y * img_h - ay;
        const float len2 = dx * dx + dy * dy;
        float worst = tolerance_px * tolerance_px;
        size_t split = 0;
        for (size_t i = lo + 1; i < hi; ++i) {
            const float rx = points[i].x * img_w - ax, ry = points[i].y * img_h - ay;
            const float t = len2 > 1e-12f
                ? std::clamp((rx * dx + ry * dy) / len2, 0.0f, 1.0f) : 0.0f;
            const float ex = rx - t * dx, ey = ry - t * dy;
            const float d2 = ex * ex + ey * ey;
            if (d2 > worst) { worst = d2; split = i; }
        }
        if (split) {
            keep[split] = 1;
            todo.push_back({lo, split});
            todo.push_back({split, hi});
        }
    }
    std::vector<BrushPoint> out;
    for (size_t i = 0; i < points.size(); ++i)
        if (keep[i]) out.push_back(points[i]);
    return out;
}

static void generate_shape(float* alpha, int w, int h, const Shape& shape,
                            const SceneRef* scene,
                            const AlphaViewportInfo* vp, BrushCache* cache)
{
    if (auto* p = std::get_if<LinearGradientParams>(&shape.params))
        generate_linear_gradient(alpha, w, h, *p, vp);
    else if (auto* p = std::get_if<RadialGradientParams>(&shape.params))
        generate_radial_gradient(alpha, w, h, *p, vp);
    else if (auto* p = std::get_if<LuminanceSelectionParams>(&shape.params))
        generate_luminance_selection(alpha, w, h, *p, scene, vp);
    else if (auto* p = std::get_if<PathParams>(&shape.params))
        generate_path(alpha, w, h, *p, vp);
    else if (auto* p = std::get_if<BrushParams>(&shape.params)) {
        const bool has_scene = scene && scene->width > 0 && scene->height > 0;
        generate_brush(alpha, w, h, *p, has_scene ? scene->width : w,
                       has_scene ? scene->height : h, vp, cache);
    }

    if (shape.inverted)
        for (int j = 0; j < w * h; ++j)
            alpha[j] = 1.0f - alpha[j];
}

bool uses_photo(const Mask& mask)
{
    if (mask.feathering > 0.0f) return true;
    for (const Shape& s : mask.shapes)
        if (std::holds_alternative<LuminanceSelectionParams>(s.params)) return true;
    return false;
}

void generate_mask_alpha(Mask& mask, int w, int h, const SceneRef* scene,
                         const AlphaViewportInfo* vp)
{
    std::optional<AlphaViewportInfo> vp_key;
    if (vp) vp_key = *vp;
    if (!mask.alpha_dirty && mask.alpha_w == w && mask.alpha_h == h
        && mask.alpha_vp == vp_key)
        return;

    mask.alpha.resize(w * h);
    mask.alpha_w = w;
    mask.alpha_h = h;
    mask.alpha_vp = vp_key;

    if (mask.shapes.empty()) {
        std::fill(mask.alpha.begin(), mask.alpha.end(), 0.0f);
        mask.alpha_dirty = false;
        return;
    }

    // Start from the first shape, then apply the others in order
    mask.brush_caches.resize(mask.shapes.size());
    generate_shape(mask.alpha.data(), w, h, mask.shapes[0], scene, vp,
                   &mask.brush_caches[0]);
    for (size_t i = 1; i < mask.shapes.size(); ++i) {
        std::vector<float> tmp(w * h);
        generate_shape(tmp.data(), w, h, mask.shapes[i], scene, vp,
                       &mask.brush_caches[i]);
        const CombineMode combine = mask.shapes[i].combine;

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < w * h; ++j) {
            switch (combine) {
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

    if (mask.inverted)
        for (int j = 0; j < w * h; ++j)
            mask.alpha[j] = 1.0f - mask.alpha[j];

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
        const WarpSampler photo = scene->sampler();
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            int sy = std::clamp(y * scene->height / h, 0, scene->height - 1);
            for (int x = 0; x < w; ++x) {
                int sx = std::clamp(x * scene->width / w, 0, scene->width - 1);
                guide[y * w + x] = photo.at(sx, sy) * inv_wl;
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
