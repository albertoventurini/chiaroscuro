#include "raw_mono/local_laplacian.h"
#include "ll_common.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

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
            remapped[i] = ll_detail::remap(img.data[i], g_s, sigma_r_abs, alpha);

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

void apply_local_laplacian_zoned(MonoImage& img,
                                  const ZonedAlpha& alpha,
                                  int level_begin, int level_end,
                                  float sigma_r,
                                  int num_samples)
{
    const int w = img.width;
    const int h = img.height;
    const float wl = img.white_level;
    const int levels = auto_levels(w, h);
    const int S = num_samples;
    const float sigma_r_abs = sigma_r * wl;

    // Clamp level range
    const int lev_begin = std::clamp(level_begin, 0, levels);
    const int lev_end   = std::clamp(level_end, 0, levels);
    if (lev_begin >= lev_end) return;

    // Build Gaussian pyramid of input (for interpolation weights)
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build Laplacian pyramid of original (for levels we don't modify)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Output and weight accumulators
    auto L_out = zero_laplacian_pyramid(G);
    auto W_out = zero_laplacian_pyramid(G);

    // Reusable buffer for remapped image
    std::vector<float> remapped(static_cast<size_t>(w) * h);

    const float step = wl / (S - 1);

    for (int s = 0; s < S; ++s) {
        float g_s = s * step;

        // Compute per-zone slider and alpha for this intensity level.
        // For display-referred data, g_s is in [0, wl] where wl is
        // typically 1.0; zone centres are in [0,1].
        float g_norm = (wl > 0.0f) ? g_s / wl : g_s;
        float eff_slider = ll_detail::compute_zoned_slider(alpha, g_norm);
        float eff_alpha = ll_detail::slider_to_alpha(eff_slider);

        // Skip if effectively identity
        if (std::abs(eff_alpha - 1.0f) < 1e-4f)
            continue;

        // Remap input image around this intensity level
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < w * h; ++i)
            remapped[i] = ll_detail::remap(img.data[i], g_s, sigma_r_abs, eff_alpha);

        // Build Laplacian pyramid of remapped image
        auto L_s = build_laplacian_pyramid(remapped.data(), w, h, levels);

        // Accumulate weighted contribution at target levels only
        for (int lev = lev_begin; lev < lev_end; ++lev) {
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

    // Normalise accumulated coefficients; fall back to original when
    // no samples contributed (e.g. all skipped due to identity alpha)
    for (int lev = lev_begin; lev < lev_end; ++lev) {
        int sz = L_out.widths[lev] * L_out.heights[lev];
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            if (W_out.levels[lev][i] > 0.0f)
                L_out.levels[lev][i] /= W_out.levels[lev][i];
            else
                L_out.levels[lev][i] = L_orig.levels[lev][i];
        }
    }

    // Unmodified levels: use original Laplacian
    for (int lev = 0; lev < lev_begin; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];
    for (int lev = lev_end; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp to valid range
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

} // namespace raw_mono
