#include "raw_mono/local_laplacian.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// Detail enhancement remapping function
static inline float remap(float x, float ref, float sigma_r_abs, float alpha)
{
    float delta = x - ref;
    float abs_delta = std::abs(delta);

    if (abs_delta <= sigma_r_abs) {
        // Detail range: enhance
        float frac = abs_delta / sigma_r_abs;
        float enhanced = sigma_r_abs * std::pow(frac, alpha);
        return ref + std::copysign(enhanced, delta);
    } else {
        // Edge range: linear extrapolation beyond sigma_r
        return ref + std::copysign(sigma_r_abs + (abs_delta - sigma_r_abs), delta);
    }
}

void local_laplacian_enhance(MonoImage& img, const LocalLaplacianParams& params)
{
    // No-op when alpha == 1.0 (identity)
    if (std::abs(params.alpha - 1.0f) < 1e-6f)
        return;

    const int w = img.width;
    const int h = img.height;
    const float wl = img.white_level;
    const int levels = (params.num_levels > 0)
                       ? params.num_levels
                       : auto_levels(w, h);
    const int S = params.num_samples;
    const float sigma_r_abs = params.sigma_r * wl;
    const float alpha = params.alpha;

    // Only enhance the finest detail levels.  Coarser levels carry
    // tonal structure that should not be modified for capture sharpening
    // on linear scene-referred data.  Default: 3 levels (detail at
    // 1–8 pixel scales).  The remaining coarse levels and the residual
    // are taken from the original Laplacian pyramid.
    const int enhance_levels = std::min(levels, params.detail_levels);

    if (params.verbose) {
        std::printf("  Local Lap:  alpha=%.2f, sigma_r=%.2f (abs=%.1f),"
                    " S=%d, levels=%d, enhance=%d\n",
                    alpha, params.sigma_r, sigma_r_abs, S, levels,
                    enhance_levels);
    }

    // Build Gaussian pyramid of input (for interpolation weights)
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build Laplacian pyramid of original (for coarse levels we keep)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Output Laplacian pyramid (accumulated) and weight accumulator
    // Only need to accumulate for the enhanced levels
    auto L_out = zero_laplacian_pyramid(G);
    auto W_out = zero_laplacian_pyramid(G);

    // Reusable buffer for remapped image
    std::vector<float> remapped(static_cast<size_t>(w) * h);

    const float step = wl / (S - 1);

    // For each quantised intensity level
    for (int s = 0; s < S; ++s) {
        float g_s = s * step;

        // Remap input image around this intensity level
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < w * h; ++i)
            remapped[i] = remap(img.data[i], g_s, sigma_r_abs, alpha);

        // Build Laplacian pyramid of remapped image
        auto L_s = build_laplacian_pyramid(remapped.data(), w, h, levels);

        // Accumulate weighted contribution at enhanced detail levels only
        for (int lev = 0; lev < enhance_levels; ++lev) {
            int lw = L_s.widths[lev];
            int lh = L_s.heights[lev];
            int sz = lw * lh;

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float g_pixel = G.levels[lev][i];
                float dist = std::abs(g_pixel - g_s);
                float weight = std::max(0.0f, 1.0f - dist / step);
                L_out.levels[lev][i] += weight * L_s.levels[lev][i];
                W_out.levels[lev][i] += weight;
            }
        }
    }

    // Normalise accumulated coefficients (enhanced levels only)
    for (int lev = 0; lev < enhance_levels; ++lev) {
        int sz = L_out.widths[lev] * L_out.heights[lev];
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            if (W_out.levels[lev][i] > 0.0f)
                L_out.levels[lev][i] /= W_out.levels[lev][i];
        }
    }

    // Coarse detail levels + residual: use original Laplacian
    for (int lev = enhance_levels; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp to valid range
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

} // namespace raw_mono
