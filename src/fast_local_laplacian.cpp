#include "raw_mono/fast_local_laplacian.h"
#include "ll_common.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

void fast_local_laplacian_enhance(MonoImage& img, const LocalLaplacianParams& params)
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
    const int enhance_levels = std::min(levels, params.detail_levels);

    if (params.verbose) {
        std::printf("  Fast LLF:   alpha=%.2f, sigma_r=%.2f (abs=%.1f),"
                    " S=%d, levels=%d, enhance=%d\n",
                    alpha, params.sigma_r, sigma_r_abs, S, levels,
                    enhance_levels);
    }

    const float step = wl / (S - 1);

    // Step 1: Build Gaussian pyramid of input ONCE
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Step 2: Build original Laplacian pyramid (for unmodified levels)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Step 3: Allocate output Laplacian pyramid
    auto L_out = zero_laplacian_pyramid(G);

    // Copy unmodified levels from original
    for (int lev = enhance_levels; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Step 4: Pre-allocate working buffers at level-0 size (reused across levels)
    const size_t max_fine = static_cast<size_t>(w) * h;
    const size_t max_coarse = static_cast<size_t>((w + 1) / 2) * ((h + 1) / 2);
    std::vector<float> remapped_fine(max_fine);
    std::vector<float> remapped_coarse(max_coarse);
    std::vector<float> upsampled(max_fine);
    std::vector<float> accum(max_fine);
    std::vector<float> weight_sum(max_fine);

    // Step 5: For each active pyramid level, compute FLLF output
    for (int lev = 0; lev < enhance_levels; ++lev) {
        const int lw = G.widths[lev];
        const int lh = G.heights[lev];
        const int sz = lw * lh;
        const int cw = G.widths[lev + 1];
        const int ch = G.heights[lev + 1];
        const int csz = cw * ch;

        // Zero accumulators for this level
        std::memset(accum.data(), 0, static_cast<size_t>(sz) * sizeof(float));
        std::memset(weight_sum.data(), 0, static_cast<size_t>(sz) * sizeof(float));

        for (int s = 0; s < S; ++s) {
            const float g_s = s * step;

            // Remap G[lev] around g_s
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i)
                remapped_fine[i] = ll_detail::remap(G.levels[lev][i], g_s, sigma_r_abs, alpha);

            // Remap G[lev+1] around g_s
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < csz; ++i)
                remapped_coarse[i] = ll_detail::remap(G.levels[lev + 1][i], g_s, sigma_r_abs, alpha);

            // Upsample remapped coarse to fine resolution
            upsample_2x(remapped_coarse.data(), upsampled.data(), cw, ch, lw, lh);

            // Compute Laplacian coefficient and accumulate with interpolation weight
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float lap_coeff = remapped_fine[i] - upsampled[i];
                float dist = std::abs(G.levels[lev][i] - g_s);
                float wt = std::max(0.0f, 1.0f - dist / step);
                accum[i] += wt * lap_coeff;
                weight_sum[i] += wt;
            }
        }

        // Normalise
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            if (weight_sum[i] > 0.0f)
                L_out.levels[lev][i] = accum[i] / weight_sum[i];
        }
    }

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp to valid range
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

void fast_local_laplacian_zoned(MonoImage& img,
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

    const float step = wl / (S - 1);

    // Pre-compute per-sample effective alpha and skip flags
    std::vector<float> eff_alpha(S);
    std::vector<bool>  skip(S);
    bool all_identity = true;
    for (int s = 0; s < S; ++s) {
        float g_s = s * step;
        float g_norm = (wl > 0.0f) ? g_s / wl : g_s;
        float eff_slider = ll_detail::compute_zoned_slider(alpha, g_norm);
        eff_alpha[s] = ll_detail::slider_to_alpha(eff_slider);
        skip[s] = (std::abs(eff_alpha[s] - 1.0f) < 1e-4f);
        if (!skip[s]) all_identity = false;
    }

    // All samples are identity — nothing to do
    if (all_identity) return;

    // Build Gaussian pyramid of input ONCE
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build original Laplacian pyramid (for unmodified levels + fallback)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Allocate output Laplacian pyramid
    auto L_out = zero_laplacian_pyramid(G);

    // Copy unmodified levels from original
    for (int lev = 0; lev < lev_begin; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];
    for (int lev = lev_end; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Pre-allocate working buffers at level-0 size
    const size_t max_fine = static_cast<size_t>(w) * h;
    const size_t max_coarse = static_cast<size_t>((w + 1) / 2) * ((h + 1) / 2);
    std::vector<float> remapped_fine(max_fine);
    std::vector<float> remapped_coarse(max_coarse);
    std::vector<float> upsampled(max_fine);
    std::vector<float> accum(max_fine);
    std::vector<float> weight_sum(max_fine);

    // For each active pyramid level, compute FLLF output
    for (int lev = lev_begin; lev < lev_end; ++lev) {
        const int lw = G.widths[lev];
        const int lh = G.heights[lev];
        const int sz = lw * lh;
        const int cw = G.widths[lev + 1];
        const int ch = G.heights[lev + 1];
        const int csz = cw * ch;

        // Zero accumulators
        std::memset(accum.data(), 0, static_cast<size_t>(sz) * sizeof(float));
        std::memset(weight_sum.data(), 0, static_cast<size_t>(sz) * sizeof(float));

        for (int s = 0; s < S; ++s) {
            if (skip[s]) continue;

            const float g_s = s * step;
            const float a = eff_alpha[s];

            // Remap G[lev] around g_s with per-sample alpha
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i)
                remapped_fine[i] = ll_detail::remap(G.levels[lev][i], g_s, sigma_r_abs, a);

            // Remap G[lev+1] around g_s
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < csz; ++i)
                remapped_coarse[i] = ll_detail::remap(G.levels[lev + 1][i], g_s, sigma_r_abs, a);

            // Upsample remapped coarse to fine resolution
            upsample_2x(remapped_coarse.data(), upsampled.data(), cw, ch, lw, lh);

            // Compute Laplacian coefficient and accumulate
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float lap_coeff = remapped_fine[i] - upsampled[i];
                float dist = std::abs(G.levels[lev][i] - g_s);
                float wt = std::max(0.0f, 1.0f - dist / step);
                accum[i] += wt * lap_coeff;
                weight_sum[i] += wt;
            }
        }

        // Normalise; fall back to original when no samples contributed
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            if (weight_sum[i] > 0.0f)
                L_out.levels[lev][i] = accum[i] / weight_sum[i];
            else
                L_out.levels[lev][i] = L_orig.levels[lev][i];
        }
    }

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp to valid range
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

} // namespace raw_mono
