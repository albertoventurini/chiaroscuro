#include "raw_mono/fourier_local_laplacian.h"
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

// Map our slider value [-1,+1] to GFP boost parameter.
// Matches the gain of the power-curve remap at delta = sigma_r * 0.5.
static inline float slider_to_boost(float slider)
{
    float alpha = std::pow(2.0f, -1.5f * slider);
    float target_gain = std::pow(2.0f, 1.0f - alpha);
    // GFP gain at delta = sigma/2: 1 + boost * exp(-0.125)
    return (target_gain - 1.0f) / std::exp(-0.125f);
}

// Compute Fourier sine coefficients for the Gaussian-derivative remap.
// f(delta) = boost * delta * exp(-delta^2 / (2*sigma^2))
// Returns normalised coefficients c_k (without boost factor).
static void compute_fourier_coefficients(float sigma, int K,
                                          std::vector<float>& c_k,
                                          std::vector<float>& omega_k,
                                          float& T)
{
    constexpr float two_pi = 6.28318530717959f;
    constexpr float sqrt_two_pi = 2.50662827463f;

    T = two_pi * sigma * std::sqrt(2.0f * K + 1.0f);

    c_k.resize(K);
    omega_k.resize(K);

    for (int k = 0; k < K; ++k) {
        float kk = static_cast<float>(k + 1);  // 1-based
        omega_k[k] = two_pi * kk / T;
        float om = omega_k[k];
        // c_k = (2/T) * omega * sigma^3 * sqrt(2*pi) * exp(-omega^2 * sigma^2 / 2)
        c_k[k] = (2.0f / T) * om * sigma * sigma * sigma * sqrt_two_pi
                 * std::exp(-0.5f * om * om * sigma * sigma);
    }
}

void fourier_local_laplacian_enhance(MonoImage& img,
                                      const LocalLaplacianParams& params)
{
    // Map alpha to boost; no-op when alpha == 1.0
    if (std::abs(params.alpha - 1.0f) < 1e-6f)
        return;

    const int w = img.width;
    const int h = img.height;
    const float wl = img.white_level;
    const int levels = (params.num_levels > 0)
                       ? params.num_levels
                       : auto_levels(w, h);
    const int K = std::clamp(params.num_samples, 2, 12);
    const float sigma_abs = params.sigma_r * wl;
    const int enhance_levels = std::min(levels, params.detail_levels);

    // Compute boost from alpha
    float alpha_inv_slider = -std::log2(params.alpha) / 1.5f;
    float boost = slider_to_boost(alpha_inv_slider);

    if (params.verbose) {
        std::printf("  Fourier LLF: alpha=%.2f -> boost=%.3f, sigma_r=%.2f,"
                    " K=%d, levels=%d, enhance=%d\n",
                    params.alpha, boost, params.sigma_r, K, levels,
                    enhance_levels);
    }

    // Compute Fourier coefficients (fold boost into coefficients)
    std::vector<float> c_k, omega_k;
    float T;
    compute_fourier_coefficients(sigma_abs, K, c_k, omega_k, T);
    for (int k = 0; k < K; ++k)
        c_k[k] *= boost;

    // Build Gaussian pyramid of input
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build Laplacian pyramid of input (identity term + unmodified levels)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Output Laplacian: start with original (identity term)
    auto L_out = zero_laplacian_pyramid(G);
    for (int lev = 0; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    const int N = static_cast<int>(static_cast<size_t>(w) * h);
    std::vector<float> cos_img(N);
    std::vector<float> sin_img(N);

    // For each Fourier order, build cos/sin Laplacian pyramids and accumulate
    for (int k = 0; k < K; ++k) {
        const float om = omega_k[k];
        const float coeff = c_k[k];

        // Compute cos/sin images using sincosf
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float v = om * img.data[i];
            sin_img[i] = std::sin(v);
            cos_img[i] = std::cos(v);
        }

        // Build truncated Laplacian pyramids (only need levels 0..enhance_levels-1)
        auto L_cos = build_laplacian_pyramid_truncated(cos_img.data(), w, h,
                                                        levels, enhance_levels);
        auto L_sin = build_laplacian_pyramid_truncated(sin_img.data(), w, h,
                                                        levels, enhance_levels);

        // Accumulate into output at active levels only
        for (int lev = 0; lev < enhance_levels; ++lev) {
            int sz = G.widths[lev] * G.heights[lev];

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float sin_g, cos_g;
                sin_g = std::sin(om * G.levels[lev][i]);
                cos_g = std::cos(om * G.levels[lev][i]);
                L_out.levels[lev][i] += coeff * (cos_g * L_sin.levels[lev][i]
                                                - sin_g * L_cos.levels[lev][i]);
            }
        }
    }

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

void fourier_local_laplacian_zoned(MonoImage& img,
                                    const ZonedAlpha& alpha,
                                    int level_begin, int level_end,
                                    float sigma_r,
                                    int fourier_order)
{
    const int w = img.width;
    const int h = img.height;
    const float wl = img.white_level;
    const int levels = auto_levels(w, h);
    const int K = std::clamp(fourier_order, 2, 12);
    const float sigma_abs = sigma_r * wl;

    const int lev_begin = std::clamp(level_begin, 0, levels);
    const int lev_end   = std::clamp(level_end, 0, levels);
    if (lev_begin >= lev_end) return;

    // Compute Fourier coefficients (without boost — boost varies per pixel)
    std::vector<float> c_k, omega_k;
    float T;
    compute_fourier_coefficients(sigma_abs, K, c_k, omega_k, T);

    // Build Gaussian pyramid of input
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build Laplacian pyramid of input (identity term + unmodified levels)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Output Laplacian: start with original
    auto L_out = zero_laplacian_pyramid(G);
    for (int lev = 0; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Pre-compute per-pixel boost map for each active level.
    // boost depends only on G[lev][i], which is the same across all K orders,
    // so computing it once avoids K-1 redundant pow() calls per pixel.
    std::vector<std::vector<float>> boost_maps(lev_end - lev_begin);
    for (int lev = lev_begin; lev < lev_end; ++lev) {
        int sz = G.widths[lev] * G.heights[lev];
        auto& bmap = boost_maps[lev - lev_begin];
        bmap.resize(sz);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            float g_norm = (wl > 0.0f) ? G.levels[lev][i] / wl : G.levels[lev][i];
            float slider = ll_detail::compute_zoned_slider(alpha, g_norm);
            bmap[i] = slider_to_boost(slider);
        }
    }

    const int N = static_cast<int>(static_cast<size_t>(w) * h);
    std::vector<float> cos_img(N);
    std::vector<float> sin_img(N);

    // For each Fourier order, build cos/sin pyramids and accumulate
    for (int k = 0; k < K; ++k) {
        const float om = omega_k[k];
        const float ck = c_k[k];

        // Compute cos/sin images using sincosf
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float v = om * img.data[i];
            sin_img[i] = std::sin(v);
            cos_img[i] = std::cos(v);
        }

        // Build truncated Laplacian pyramids (only need levels 0..lev_end-1)
        auto L_cos = build_laplacian_pyramid_truncated(cos_img.data(), w, h,
                                                        levels, lev_end);
        auto L_sin = build_laplacian_pyramid_truncated(sin_img.data(), w, h,
                                                        levels, lev_end);

        // Accumulate at active levels with pre-computed boost
        for (int lev = lev_begin; lev < lev_end; ++lev) {
            int sz = G.widths[lev] * G.heights[lev];
            const float* bmap = boost_maps[lev - lev_begin].data();

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float sin_g, cos_g;
                sin_g = std::sin(om * G.levels[lev][i]);
                cos_g = std::cos(om * G.levels[lev][i]);
                L_out.levels[lev][i] += bmap[i] * ck
                    * (cos_g * L_sin.levels[lev][i]
                     - sin_g * L_cos.levels[lev][i]);
            }
        }
    }

    // Reconstruct
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

void fourier_local_laplacian_zoned_fused(
    MonoImage& img,
    const ZonedAlpha& alpha_a, int a_begin, int a_end,
    const ZonedAlpha& alpha_b, int b_begin, int b_end,
    float sigma_r, int fourier_order)
{
    const int w = img.width;
    const int h = img.height;
    const float wl = img.white_level;
    const int levels = auto_levels(w, h);
    const int K = std::clamp(fourier_order, 2, 12);
    const float sigma_abs = sigma_r * wl;

    const int lev_a_begin = std::clamp(a_begin, 0, levels);
    const int lev_a_end   = std::clamp(a_end, 0, levels);
    const int lev_b_begin = std::clamp(b_begin, 0, levels);
    const int lev_b_end   = std::clamp(b_end, 0, levels);

    const int lev_begin = std::min(lev_a_begin, lev_b_begin);
    const int lev_end   = std::max(lev_a_end, lev_b_end);
    if (lev_begin >= lev_end) return;

    // Compute Fourier coefficients (without boost — boost varies per pixel)
    std::vector<float> c_k, omega_k;
    float T;
    compute_fourier_coefficients(sigma_abs, K, c_k, omega_k, T);

    // Build Gaussian pyramid of input (once)
    auto G = build_gaussian_pyramid(img.data.data(), w, h, levels);

    // Build Laplacian pyramid of input (once)
    auto L_orig = build_laplacian_pyramid(img.data.data(), w, h, levels);

    // Output Laplacian: start with original
    auto L_out = zero_laplacian_pyramid(G);
    for (int lev = 0; lev <= levels; ++lev)
        L_out.levels[lev] = L_orig.levels[lev];

    // Pre-compute boost maps for both ranges
    // Store all levels in [lev_begin, lev_end), tagged by which range they belong to
    std::vector<std::vector<float>> boost_maps(lev_end - lev_begin);
    for (int lev = lev_begin; lev < lev_end; ++lev) {
        int sz = G.widths[lev] * G.heights[lev];
        auto& bmap = boost_maps[lev - lev_begin];
        bmap.resize(sz);

        // Determine which alpha to use for this level
        const ZonedAlpha& alpha = (lev >= lev_a_begin && lev < lev_a_end)
                                    ? alpha_a : alpha_b;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) {
            float g_norm = (wl > 0.0f) ? G.levels[lev][i] / wl : G.levels[lev][i];
            float slider = ll_detail::compute_zoned_slider(alpha, g_norm);
            bmap[i] = slider_to_boost(slider);
        }
    }

    const int N = static_cast<int>(static_cast<size_t>(w) * h);
    std::vector<float> cos_img(N);
    std::vector<float> sin_img(N);

    // For each Fourier order, build cos/sin pyramids once and accumulate both ranges
    for (int k = 0; k < K; ++k) {
        const float om = omega_k[k];
        const float ck = c_k[k];

        // Compute cos/sin images once
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float v = om * img.data[i];
            sin_img[i] = std::sin(v);
            cos_img[i] = std::cos(v);
        }

        // Build truncated Laplacian pyramids once (to max level needed)
        auto L_cos = build_laplacian_pyramid_truncated(cos_img.data(), w, h,
                                                        levels, lev_end);
        auto L_sin = build_laplacian_pyramid_truncated(sin_img.data(), w, h,
                                                        levels, lev_end);

        // Accumulate at all active levels with appropriate boost
        for (int lev = lev_begin; lev < lev_end; ++lev) {
            int sz = G.widths[lev] * G.heights[lev];
            const float* bmap = boost_maps[lev - lev_begin].data();

            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; ++i) {
                float sin_g = std::sin(om * G.levels[lev][i]);
                float cos_g = std::cos(om * G.levels[lev][i]);
                L_out.levels[lev][i] += bmap[i] * ck
                    * (cos_g * L_sin.levels[lev][i]
                     - sin_g * L_cos.levels[lev][i]);
            }
        }
    }

    // Reconstruct once
    reconstruct_from_laplacian(L_out, img.data.data());

    // Clamp
    for (auto& v : img.data)
        v = std::clamp(v, 0.0f, wl);
}

} // namespace raw_mono
