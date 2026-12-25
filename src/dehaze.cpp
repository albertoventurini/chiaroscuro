#include "raw_mono/dehaze.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <vector>

namespace raw_mono {
namespace {

// ── Helpers ──────────────────────────────────────────────────────────

static inline int mirror(int pos, int size)
{
    if (size <= 1) return 0;
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * (size - 1) - pos;
    return std::clamp(pos, 0, size - 1);
}

// ── Separable 2D min filter ─────────────────────────────────────────
//
// Sliding-window minimum with mirror boundary, O(N*r) per pass.
// r is small (6–9) so this is fast and simple.

static void box_min_h(const float* src, float* dst, int w, int h, int r)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float val = row[x];
            for (int k = 1; k <= r; ++k) {
                val = std::min(val, row[mirror(x - k, w)]);
                val = std::min(val, row[mirror(x + k, w)]);
            }
            out[x] = val;
        }
    }
}

static void box_min_v(const float* src, float* dst, int w, int h, int r)
{
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) {
            float val = src[y * w + x];
            for (int k = 1; k <= r; ++k) {
                val = std::min(val, src[mirror(y - k, h) * w + x]);
                val = std::min(val, src[mirror(y + k, h) * w + x]);
            }
            dst[y * w + x] = val;
        }
    }
}

static void box_min_2d(const float* src, float* dst, float* tmp,
                       int w, int h, int r)
{
    box_min_h(src, tmp, w, h, r);
    box_min_v(tmp, dst, w, h, r);
}

// ── Atmospheric light estimation ────────────────────────────────────
//
// 1. Find the 95th percentile of the dark channel.
// 2. Among pixels with dark_channel >= that threshold, find the 95th
//    percentile of brightness (R+G+B).
// 3. Average the RGB of all pixels satisfying both criteria.
// Returns atmospheric light A[3] and the maximum haze distance.

struct AtmosphericLight {
    float A[3];
    float distance_max;
};

static float percentile(std::vector<float>& vals, float p)
{
    if (vals.empty()) return 0.0f;
    size_t k = static_cast<size_t>(p * (vals.size() - 1));
    k = std::min(k, vals.size() - 1);
    std::nth_element(vals.begin(), vals.begin() + k, vals.end());
    return vals[k];
}

static AtmosphericLight estimate_atmospheric_light(
    const float* rgb, const float* dark_channel, int w, int h)
{
    const size_t N = static_cast<size_t>(w) * h;

    // Step 1: 95th percentile of dark channel
    std::vector<float> dc_vals(dark_channel, dark_channel + N);
    float dc_thresh = percentile(dc_vals, 0.95f);

    // Step 2: among pixels with dark_channel >= threshold, find 95th
    // percentile of brightness
    std::vector<float> bright_vals;
    bright_vals.reserve(N / 20);
    for (size_t i = 0; i < N; ++i) {
        if (dark_channel[i] >= dc_thresh) {
            float lum = rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2];
            bright_vals.push_back(lum);
        }
    }

    float bright_thresh = 0.0f;
    if (!bright_vals.empty())
        bright_thresh = percentile(bright_vals, 0.95f);

    // Step 3: average RGB of qualifying pixels
    double sum_r = 0, sum_g = 0, sum_b = 0;
    int count = 0;
    for (size_t i = 0; i < N; ++i) {
        if (dark_channel[i] >= dc_thresh) {
            float lum = rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2];
            if (lum >= bright_thresh) {
                sum_r += rgb[i * 3];
                sum_g += rgb[i * 3 + 1];
                sum_b += rgb[i * 3 + 2];
                ++count;
            }
        }
    }

    AtmosphericLight al = {};
    if (count > 0) {
        al.A[0] = static_cast<float>(sum_r / count);
        al.A[1] = static_cast<float>(sum_g / count);
        al.A[2] = static_cast<float>(sum_b / count);
    } else {
        // Fallback: use image maximum
        for (size_t i = 0; i < N; ++i) {
            al.A[0] = std::max(al.A[0], rgb[i * 3]);
            al.A[1] = std::max(al.A[1], rgb[i * 3 + 1]);
            al.A[2] = std::max(al.A[2], rgb[i * 3 + 2]);
        }
    }

    // Distance max from dark channel threshold (darktable formula)
    // The 1.125 factor compensates for using 95th percentile
    if (dc_thresh > 0.0f)
        al.distance_max = -1.125f * std::log(dc_thresh /
            std::max({al.A[0], al.A[1], al.A[2], 1e-6f}));
    else
        al.distance_max = std::log(FLT_MAX) / 2.0f;

    al.distance_max = std::max(al.distance_max, 0.1f);

    return al;
}

} // anonymous namespace

// ── Public API ──────────────────────────────────────────────────────

void dehaze_rgb(DemosaicRgbImage& img, float strength, float distance,
                const Progress& progress)
{
    if (strength <= 0.0f) return;
    strength = std::clamp(strength, 0.0f, 1.0f);
    distance = std::clamp(distance, 0.0f, 1.0f);

    const int w = img.width;
    const int h = img.height;
    const size_t N = static_cast<size_t>(w) * h;
    if (N == 0) return;

    const float* rgb = img.data.data();

    // Window radii (from darktable, at full scale)
    const int w1 = 6;  // dark channel / transmission: 13x13
    const int w2 = 9;  // guided filter: 19x19

    // ── 1. Dark channel: per-pixel min(R,G,B), then spatial min ─────
    std::vector<float> dark(N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i)
        dark[i] = std::min({rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]});

    std::vector<float> tmp(N);
    box_min_2d(dark.data(), dark.data(), tmp.data(), w, h, w1);
    // The shares of the time are measured; only the progress uses them.
    progress.update(0.15f);

    // ── 2. Estimate atmospheric light ───────────────────────────────
    AtmosphericLight al = estimate_atmospheric_light(rgb, dark.data(), w, h);

    progress.update(0.4f);

    // Safety: avoid division by near-zero atmospheric light
    for (int c = 0; c < 3; ++c)
        al.A[c] = std::max(al.A[c], 1e-4f);

    // ── 3. Transmission map ─────────────────────────────────────────
    // t(x) = 1 - strength * min_c(I_c(x) / A_c)
    std::vector<float> trans(N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        float m = std::min({rgb[i * 3]     / al.A[0],
                            rgb[i * 3 + 1] / al.A[1],
                            rgb[i * 3 + 2] / al.A[2]});
        trans[i] = 1.0f - strength * m;
    }

    // Spatial min filter to refine transmission edges
    box_min_2d(trans.data(), trans.data(), tmp.data(), w, h, w1);
    progress.update(0.55f);

    // ── 4. Guided filter refinement ─────────────────────────────────
    // Use luminance of the original image as the guide, relative to that of
    // the atmospheric light, so that the regularisation means the same at
    // every exposure and raw scale.  The regularisation is the variance above
    // which guide variation counts as an edge: (1 %)^2, as brightness
    // differences below about 1 % are not visible.  Without it, invisible
    // variations blow up into blocks.
    constexpr float guide_eps = 0.01f * 0.01f;
    const float al_y = 0.2126f * al.A[0] + 0.7152f * al.A[1] + 0.0722f * al.A[2];
    std::vector<float> guide(N);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i)
        guide[i] = (0.2126f * rgb[i * 3]
                  + 0.7152f * rgb[i * 3 + 1]
                  + 0.0722f * rgb[i * 3 + 2]) / al_y;

    std::vector<float> trans_refined(N);
    guided_filter(guide.data(), trans.data(), trans_refined.data(),
                  w, h, w2, guide_eps, progress.part(0.55f, 0.95f));

    // ── 5. Recover scene radiance ───────────────────────────────────
    // J_c = (I_c - A_c) / max(t, t_min) + A_c
    const float t_min = std::clamp(
        std::exp(-distance * al.distance_max),
        1.0f / 1024.0f, 1.0f);

    float* out = img.data.data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        float t = std::max(trans_refined[i], t_min);
        for (int c = 0; c < 3; ++c) {
            float val = (out[i * 3 + c] - al.A[c]) / t + al.A[c];
            out[i * 3 + c] = val;
        }
    }
}

} // namespace raw_mono
