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
    // P[2][0] is the x-dependent projective term → horizontal keystone (left/right)
    // P[2][1] is the y-dependent projective term → vertical keystone (top/bottom)
    float pv = params.perspective_v * 0.003f;
    float ph = params.perspective_h * 0.003f;
    float P[3][3] = {
        {1,  0,  0},
        {0,  1,  0},
        {ph, pv, 1}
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

// Anti-ringing: Lanczos-3 overshoots next to strong edges, and beside a
// bright highlight its negative lobes can pull a pixel below zero (a black
// dot in the output).  The result is limited to the range of the four
// nearest source pixels, as in a bilinear footprint, which keeps the
// kernel's sharpness elsewhere.
static inline float clamp_to_footprint(float v, const float* img, int stride,
                                       int channels, int w, int h,
                                       int ix, int iy)
{
    int x0 = std::clamp(ix, 0, w - 1), x1 = std::clamp(ix + 1, 0, w - 1);
    int y0 = std::clamp(iy, 0, h - 1), y1 = std::clamp(iy + 1, 0, h - 1);
    float a = img[(static_cast<size_t>(y0) * stride + x0) * channels];
    float b = img[(static_cast<size_t>(y0) * stride + x1) * channels];
    float c = img[(static_cast<size_t>(y1) * stride + x0) * channels];
    float d = img[(static_cast<size_t>(y1) * stride + x1) * channels];
    float lo = std::min(std::min(a, b), std::min(c, d));
    float hi = std::max(std::max(a, b), std::max(c, d));
    return std::clamp(v, lo, hi);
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

            dst[oy * w + ox] = (wsum > 1e-6f)
                ? clamp_to_footprint(sum / wsum, mono.data.data(), w, 1, w, h, ix, iy)
                : 0.0f;
        }
    }

    mono.data = std::move(dst);
}

void apply_geometry_bilinear(MonoImage& mono, const GeometryParams& params)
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
            float ou = (static_cast<float>(ox) + 0.5f) / w;
            float ov = (static_cast<float>(oy) + 0.5f) / h;

            float cu = ou - 0.5f;
            float cv = ov - 0.5f;
            float sw = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
            float su = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / sw + 0.5f;
            float sv = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / sw + 0.5f;

            float sx = su * w - 0.5f;
            float sy = sv * h - 0.5f;

            if (sx < -0.5f || sx >= w - 0.5f || sy < -0.5f || sy >= h - 0.5f) {
                dst[oy * w + ox] = 0.0f;
                continue;
            }

            // Bilinear interpolation
            int ix = static_cast<int>(std::floor(sx));
            int iy = static_cast<int>(std::floor(sy));
            float fx = sx - ix;
            float fy = sy - iy;

            int x0 = std::clamp(ix, 0, w - 1);
            int x1 = std::clamp(ix + 1, 0, w - 1);
            int y0 = std::clamp(iy, 0, h - 1);
            int y1 = std::clamp(iy + 1, 0, h - 1);

            float v00 = mono.data[y0 * w + x0];
            float v10 = mono.data[y0 * w + x1];
            float v01 = mono.data[y1 * w + x0];
            float v11 = mono.data[y1 * w + x1];

            dst[oy * w + ox] = (1-fx)*(1-fy)*v00 + fx*(1-fy)*v10
                              + (1-fx)*fy*v01 + fx*fy*v11;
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
                const float* src = rgb.data.data();
                dst[dst_idx + 0] = clamp_to_footprint(sumR * inv_w, src + 0, w, 3, w, h, ix, iy);
                dst[dst_idx + 1] = clamp_to_footprint(sumG * inv_w, src + 1, w, 3, w, h, ix, iy);
                dst[dst_idx + 2] = clamp_to_footprint(sumB * inv_w, src + 2, w, 3, w, h, ix, iy);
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

    // Largest inscribed rectangle that preserves the original aspect ratio.
    //
    // In aspect-corrected space the image is (ax, ay).  After rotation by θ,
    // a scaled copy (s·ax, s·ay) must fit inside the rotated original.
    // The constraint from matching the rotated rectangle's half-extents:
    //   s·(ax·cosθ + ay·sinθ) ≤ ax    (x-axis)
    //   s·(ax·sinθ + ay·cosθ) ≤ ay    (y-axis)
    // So s = min(ax / (ax·cosθ + ay·sinθ), ay / (ax·sinθ + ay·cosθ)).
    // The result in UV space is a uniform scale: crop margin = (1−s)/2.

    float theta = std::abs(params.rotation) * static_cast<float>(M_PI) / 180.0f;
    float ct = std::cos(theta);
    float st = std::sin(theta);

    float aspect = static_cast<float>(width) / std::max(height, 1);
    float ax, ay;
    if (width >= height) {
        ax = aspect;
        ay = 1.0f;
    } else {
        ax = 1.0f;
        ay = 1.0f / aspect;
    }

    float s1 = ax / (ax * ct + ay * st);
    float s2 = ay / (ax * st + ay * ct);
    float s = std::clamp(std::min(s1, s2), 0.0f, 1.0f);

    float margin = (1.0f - s) * 0.5f;

    CropRect crop;
    crop.left   = margin;
    crop.top    = margin;
    crop.right  = 1.0f - margin;
    crop.bottom = 1.0f - margin;

    // If perspective is also active, verify the crop corners map to valid
    // source pixels and shrink uniformly if needed.
    if (params.perspective_v != 0.0f || params.perspective_h != 0.0f) {
        float inv[3][3];
        build_inverse_homography(params, width, height, inv);

        // Check if a crop corner maps to a valid source UV.
        auto corner_valid = [&](float u, float v) -> bool {
            float cu = u - 0.5f, cv = v - 0.5f;
            float sw = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
            float su = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / sw + 0.5f;
            float sv = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / sw + 0.5f;
            return su >= 0.0f && su <= 1.0f && sv >= 0.0f && sv <= 1.0f;
        };

        // Shrink crop uniformly until all 4 corners are valid
        for (int iter = 0; iter < 50; ++iter) {
            bool ok = corner_valid(crop.left, crop.top)
                   && corner_valid(crop.right, crop.top)
                   && corner_valid(crop.left, crop.bottom)
                   && corner_valid(crop.right, crop.bottom);
            if (ok) break;
            // Shrink by 1% of remaining size toward centre
            float shrink = 0.01f;
            float cw = crop.width(), ch = crop.height();
            crop.left   += cw * shrink;
            crop.right  -= cw * shrink;
            crop.top    += ch * shrink;
            crop.bottom -= ch * shrink;
        }
    }

    return crop;
}

} // namespace raw_mono
