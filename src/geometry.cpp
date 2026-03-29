#include "raw_mono/geometry.h"
#include "display_processing.h"
#include "math_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline float sinc(float x) {
    if (std::abs(x) < 1e-7f) return 1.0f;
    float px = static_cast<float>(M_PI) * x;
    return std::sin(px) / px;
}

inline float lanczos3(float x) {
    if (std::abs(x) >= 3.0f) return 0.0f;
    return sinc(x) * sinc(x / 3.0f);
}

// Multiply two 3x3 matrices: out = a * b
void mul3x3(const float a[3][3], const float b[3][3], float out[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out[i][j] = a[i][0] * b[0][j]
                      + a[i][1] * b[1][j]
                      + a[i][2] * b[2][j];
}

} // anonymous namespace

namespace raw_mono {

void build_inverse_homography(const GeometryParams& params,
                              int width, int height,
                              float out_mat[3][3])
{
    // Build the forward homography in normalised UV space [0,1],
    // centred on (0.5, 0.5).  Rotation and perspective must operate in
    // aspect-corrected coordinates so that rotations are circular, not
    // elliptical, on non-square images.

    float rad = params.rotation * static_cast<float>(M_PI) / 180.0f;
    float c = std::cos(rad);
    float s = std::sin(rad);

    // The homography operates on centred UV coordinates: the callers
    // subtract 0.5 before applying and add 0.5 after.  So this matrix
    // maps centred coords (origin = image centre) to centred coords.
    // No T1/T2 translation — the callers handle centering.
    //
    // Aspect ratio correction: rotation must be circular in pixel space.
    // In centred UV space, X spans [-0.5, 0.5] over `width` pixels and
    // Y spans [-0.5, 0.5] over `height` pixels.  Scale to equal-pixel-
    // distance coords before rotation, then scale back.
    float aspect = static_cast<float>(width) / std::max(height, 1);
    float ax, ay;
    if (width >= height) {
        ax = aspect;
        ay = 1.0f;
    } else {
        ax = 1.0f;
        ay = 1.0f / aspect;
    }

    // S1: scale to aspect-corrected space
    float S1[3][3] = {
        {ax, 0, 0},
        {0, ay, 0},
        {0,  0, 1}
    };

    // Rotation (in aspect-corrected space — circular)
    float R[3][3] = {
        { c, -s, 0},
        { s,  c, 0},
        { 0,  0, 1}
    };

    // Perspective (keystone): third row introduces projective terms.
    // H[2][0] shifts the horizontal vanishing point → vertical lines converge
    // H[2][1] shifts the vertical vanishing point → horizontal lines converge
    float pv = params.perspective_v * 0.001f;
    float ph = params.perspective_h * 0.001f;
    float P[3][3] = {
        {1,  0,  0},
        {0,  1,  0},
        {pv, ph, 1}
    };

    // S2: scale back from aspect-corrected space
    float S2[3][3] = {
        {1.0f / ax, 0, 0},
        {0, 1.0f / ay, 0},
        {0, 0,         1}
    };

    // Forward: H = S2 * P * R * S1  (no translations — callers handle centering)
    float t1[3][3], t2[3][3], H[3][3];
    mul3x3(R, S1, t1);        // R * S1
    mul3x3(P, t1, t2);        // P * R * S1
    mul3x3(S2, t2, H);        // S2 * P * R * S1

    // Invert to get the mapping: output UV → source UV
    if (!invert3x3(H, out_mat)) {
        // Singular (shouldn't happen for reasonable params) — identity fallback
        std::memset(out_mat, 0, sizeof(float) * 9);
        out_mat[0][0] = 1.0f;
        out_mat[1][1] = 1.0f;
        out_mat[2][2] = 1.0f;
    }
}

void apply_geometry(MonoImage& mono, const GeometryParams& params)
{
    if (params.is_identity()) return;

    int w = mono.width;
    int h = mono.height;
    if (w <= 0 || h <= 0) return;

    float inv[3][3];
    build_inverse_homography(params, w, h, inv);

    std::vector<float> dst(static_cast<size_t>(w) * h);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int oy = 0; oy < h; ++oy) {
        for (int ox = 0; ox < w; ++ox) {
            // Output pixel in normalised UV
            float ou = (static_cast<float>(ox) + 0.5f) / w;
            float ov = (static_cast<float>(oy) + 0.5f) / h;

            // Map through inverse homography (centred)
            float cu = ou - 0.5f;
            float cv = ov - 0.5f;
            float sw = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
            float su = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / sw + 0.5f;
            float sv = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / sw + 0.5f;

            // Source pixel (continuous)
            float sx = su * w - 0.5f;
            float sy = sv * h - 0.5f;

            // Bounds check
            if (sx < -2.0f || sx >= w + 2.0f || sy < -2.0f || sy >= h + 2.0f) {
                dst[oy * w + ox] = 0.0f;
                continue;
            }

            // 6x6 Lanczos-3 interpolation
            int ix = static_cast<int>(std::floor(sx));
            int iy = static_cast<int>(std::floor(sy));
            float fx = sx - ix;
            float fy = sy - iy;

            float sum = 0.0f, wsum = 0.0f;
            for (int dy = -2; dy <= 3; ++dy) {
                float wy = lanczos3(static_cast<float>(dy) - fy);
                int py = std::clamp(iy + dy, 0, h - 1);
                for (int dx = -2; dx <= 3; ++dx) {
                    float wx = lanczos3(static_cast<float>(dx) - fx);
                    float weight = wx * wy;
                    int px = std::clamp(ix + dx, 0, w - 1);
                    sum += weight * mono.data[py * w + px];
                    wsum += weight;
                }
            }

            dst[oy * w + ox] = (wsum > 1e-6f) ? sum / wsum : 0.0f;
        }
    }

    mono.data = std::move(dst);
}

void apply_geometry(DemosaicRgbImage& rgb, const GeometryParams& params)
{
    if (params.is_identity()) return;

    int w = rgb.width;
    int h = rgb.height;
    if (w <= 0 || h <= 0) return;

    float inv[3][3];
    build_inverse_homography(params, w, h, inv);

    std::vector<float> dst(static_cast<size_t>(w) * h * 3);

    #pragma omp parallel for schedule(dynamic, 16)
    for (int oy = 0; oy < h; ++oy) {
        for (int ox = 0; ox < w; ++ox) {
            float ou = (static_cast<float>(ox) + 0.5f) / w;
            float ov = (static_cast<float>(oy) + 0.5f) / h;

            float cu = ou - 0.5f;
            float cv = ov - 0.5f;
            float sw = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
            float su = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / sw + 0.5f;
            float sv = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / sw + 0.5f;

            float sx = su * w - 0.5f;
            float sy = sv * h - 0.5f;

            size_t dst_idx = (static_cast<size_t>(oy) * w + ox) * 3;

            if (sx < -2.0f || sx >= w + 2.0f || sy < -2.0f || sy >= h + 2.0f) {
                dst[dst_idx + 0] = 0.0f;
                dst[dst_idx + 1] = 0.0f;
                dst[dst_idx + 2] = 0.0f;
                continue;
            }

            int ix = static_cast<int>(std::floor(sx));
            int iy = static_cast<int>(std::floor(sy));
            float fx = sx - ix;
            float fy = sy - iy;

            float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, wsum = 0.0f;
            for (int dy = -2; dy <= 3; ++dy) {
                float wy = lanczos3(static_cast<float>(dy) - fy);
                int py = std::clamp(iy + dy, 0, h - 1);
                for (int dx = -2; dx <= 3; ++dx) {
                    float wx = lanczos3(static_cast<float>(dx) - fx);
                    float weight = wx * wy;
                    int px = std::clamp(ix + dx, 0, w - 1);
                    size_t src_idx = (static_cast<size_t>(py) * w + px) * 3;
                    sumR += weight * rgb.data[src_idx + 0];
                    sumG += weight * rgb.data[src_idx + 1];
                    sumB += weight * rgb.data[src_idx + 2];
                    wsum += weight;
                }
            }

            if (wsum > 1e-6f) {
                float inv_w = 1.0f / wsum;
                dst[dst_idx + 0] = sumR * inv_w;
                dst[dst_idx + 1] = sumG * inv_w;
                dst[dst_idx + 2] = sumB * inv_w;
            } else {
                dst[dst_idx + 0] = 0.0f;
                dst[dst_idx + 1] = 0.0f;
                dst[dst_idx + 2] = 0.0f;
            }
        }
    }

    rgb.data = std::move(dst);
}

CropRect auto_inscribed_crop(int width, int height,
                             const GeometryParams& params)
{
    if (params.is_identity())
        return CropRect{};

    // Build the FORWARD homography (source UV → output UV) so we can map
    // the 4 source edges into output space and find the inner bounding box.
    float inv[3][3];
    build_inverse_homography(params, width, height, inv);
    // inv maps output→source.  We need forward (source→output) = inv's inverse.
    float fwd[3][3];
    if (!invert3x3(inv, fwd))
        return CropRect{};

    // Map a point through the forward homography (centred coords).
    auto map_fwd = [&](float u, float v, float& ou, float& ov) {
        float cu = u - 0.5f, cv = v - 0.5f;
        float w = fwd[2][0] * cu + fwd[2][1] * cv + fwd[2][2];
        ou = (fwd[0][0] * cu + fwd[0][1] * cv + fwd[0][2]) / w + 0.5f;
        ov = (fwd[1][0] * cu + fwd[1][1] * cv + fwd[1][2]) / w + 0.5f;
    };

    // Sample each source edge densely and find the tightest inner bounds.
    // Left edge (u=0): constrains crop.left (max output-x along this edge)
    // Right edge (u=1): constrains crop.right (min output-x along this edge)
    // Top edge (v=0): constrains crop.top (max output-y along this edge)
    // Bottom edge (v=1): constrains crop.bottom (min output-y along this edge)
    constexpr int N = 100;
    float max_left = 0.0f, min_right = 1.0f;
    float max_top = 0.0f, min_bottom = 1.0f;

    for (int i = 0; i <= N; ++i) {
        float t = static_cast<float>(i) / N;
        float ox, oy;

        // Left source edge (u=0, v=t)
        map_fwd(0.0f, t, ox, oy);
        max_left = std::max(max_left, ox);

        // Right source edge (u=1, v=t)
        map_fwd(1.0f, t, ox, oy);
        min_right = std::min(min_right, ox);

        // Top source edge (u=t, v=0)
        map_fwd(t, 0.0f, ox, oy);
        max_top = std::max(max_top, oy);

        // Bottom source edge (u=t, v=1)
        map_fwd(t, 1.0f, ox, oy);
        min_bottom = std::min(min_bottom, oy);
    }

    // Clamp to valid range
    max_left   = std::clamp(max_left,   0.0f, 0.49f);
    min_right  = std::clamp(min_right,  0.51f, 1.0f);
    max_top    = std::clamp(max_top,    0.0f, 0.49f);
    min_bottom = std::clamp(min_bottom, 0.51f, 1.0f);

    CropRect crop;
    crop.left   = max_left;
    crop.top    = max_top;
    crop.right  = min_right;
    crop.bottom = min_bottom;
    return crop;
}

} // namespace raw_mono
