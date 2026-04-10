#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/denoise.h"
#include "raw_mono/denoise_wavelet.h"
#include "raw_mono/gaussian_blur.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Structure map computation ──────────────────────────────────────────

// Compute a per-pixel structure map from a single-channel image.
// Returns values in [0,1]: 0 = smooth/flat, 1 = textured/detailed.
// Uses local variance normalized by (variance + sensitivity).
static std::vector<float> compute_structure_map(
    const float* data, int w, int h,
    float structure_radius, float detail_sensitivity)
{
    const size_t n = static_cast<size_t>(w) * h;

    // local_mean = blur(data)
    std::vector<float> local_mean(n);
    gaussian_blur(data, local_mean.data(), w, h, structure_radius);

    // local_sq_mean = blur(data^2)
    std::vector<float> sq(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        sq[i] = data[i] * data[i];

    std::vector<float> local_sq_mean(n);
    gaussian_blur(sq.data(), local_sq_mean.data(), w, h, structure_radius);

    // structure = var / (var + sensitivity)
    std::vector<float> structure(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float var = std::max(local_sq_mean[i] - local_mean[i] * local_mean[i], 0.0f);
        structure[i] = var / (var + detail_sensitivity);
    }

    return structure;
}

// Compute a per-pixel shadow map: 1 in deep shadows, 0 above threshold.
// Uses smoothstep for gradual transition.
static std::vector<float> compute_shadow_map(
    const float* luminance, int w, int h,
    float shadow_threshold)
{
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> shadow(n);

    if (shadow_threshold <= 0.0f) return shadow;  // all zeros

    const float inv_thresh = 1.0f / shadow_threshold;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        // smoothstep: 1 at luminance=0, 0 at luminance=threshold
        float t = std::clamp(luminance[i] * inv_thresh, 0.0f, 1.0f);
        shadow[i] = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);  // Hermite smoothstep(1-t)
    }

    return shadow;
}

// ── Adaptive wavelet denoise (single channel) ──────────────────────────

// Variance reduction factor per a-trous scale (same as denoise_wavelet.cpp).
static constexpr float VARF = 0.8535f;

// Wavelet denoise with per-pixel threshold modulated by structure and shadow maps.
static MonoImage denoise_wavelet_adaptive(
    const MonoImage& input, float sigma,
    float strength,
    bool edge_aware,
    const float* structure_map,
    float detail_protect,
    const float* shadow_map,
    float shadow_boost)
{
    const int w = input.width;
    const int h = input.height;
    const size_t n = static_cast<size_t>(w) * h;

    if (n == 0 || sigma <= 0.0f) {
        MonoImage out;
        out.width = w;
        out.height = h;
        out.white_level = input.white_level;
        out.data = input.data;
        return out;
    }

    // Determine number of scales
    int num_scales = 0;
    {
        int min_dim = std::min(w, h);
        while ((1 << (num_scales + 1)) < min_dim / 4 && num_scales < 7)
            num_scales++;
        num_scales = std::max(num_scales, 3);
    }

    // Allocate working buffers
    std::vector<float> current(input.data.begin(), input.data.end());
    std::vector<float> smoothed(n);
    std::vector<float> tmp(n);
    std::vector<std::vector<float>> details(num_scales);

    // Decompose: compute detail bands
    float decomp_cascade = 1.0f;
    for (int s = 0; s < num_scales; s++) {
        int spacing = 1 << s;
        if (edge_aware) {
            float range_sigma = sigma * decomp_cascade;
            float inv_rs2 = 1.0f / (range_sigma * range_sigma);
            detail::atrous_blur_eaw(current.data(), smoothed.data(),
                                    w, h, spacing, inv_rs2);
        } else {
            detail::atrous_blur(current.data(), smoothed.data(), tmp.data(),
                                w, h, spacing);
        }

        details[s].resize(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++)
            details[s][i] = current[i] - smoothed[i];

        std::swap(current, smoothed);
        decomp_cascade *= VARF;
    }

    // BayesShrink with structure/shadow modulation
    float cascade = 1.0f;
    for (int s = 0; s < num_scales; s++) {
        // Observed variance of detail coefficients
        double sum_sq = 0;
        for (size_t i = 0; i < n; i++)
            sum_sq += static_cast<double>(details[s][i]) * details[s][i];
        float sigma_y_sq = static_cast<float>(sum_sq / n);

        float sigma_n_base = sigma * cascade * strength;

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            float sigma_n = sigma_n_base;

            // Structure adaptation: reduce threshold in textured areas
            if (structure_map)
                sigma_n *= (1.0f - detail_protect * structure_map[i]);

            // Shadow adaptation: increase threshold in dark areas
            if (shadow_map)
                sigma_n *= (1.0f + shadow_boost * shadow_map[i]);

            float sigma_n_sq = sigma_n * sigma_n;
            float sigma_x_sq = std::max(sigma_y_sq - sigma_n_sq, 0.0f);

            if (sigma_x_sq <= 0.0f) {
                details[s][i] = 0.0f;
            } else {
                float threshold = sigma_n_sq / std::sqrt(sigma_x_sq);
                float x = details[s][i];
                float ax = std::fabs(x);
                if (ax <= threshold)
                    details[s][i] = 0.0f;
                else
                    details[s][i] = std::copysign(ax - threshold, x);
            }
        }

        cascade *= VARF;
    }

    // Reconstruct
    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data = std::move(current);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        float v = out.data[i];
        for (int s = 0; s < num_scales; s++)
            v += details[s][i];
        out.data[i] = std::clamp(v, 0.0f, out.white_level);
    }

    return out;
}

// ── Public API ─────────────────────────────────────────────────────────

void adaptive_denoise_rgb(DemosaicRgbImage& rgb,
                          const AdaptiveDenoiseParams& params)
{
    if (!params.is_active()) return;
    using clock = std::chrono::steady_clock;
    auto t_total = clock::now();

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return;

    // Rec.709 luminance weights
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;

    const float wl = rgb.white_level;
    const float offset = wl / 2.0f;

    // Convert RGB → Y/Cb/Cr
    MonoImage y_img, cb, cr;
    y_img.width = cb.width = cr.width = w;
    y_img.height = cb.height = cr.height = h;
    y_img.white_level = cb.white_level = cr.white_level = wl;
    y_img.data.resize(n);
    cb.data.resize(n);
    cr.data.resize(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = rgb.data[i * 3 + 0];
        float g = rgb.data[i * 3 + 1];
        float b = rgb.data[i * 3 + 2];
        float y = kr * r + kg * g + kb * b;
        y_img.data[i] = y;
        cb.data[i] = std::clamp((b - y) + offset, 0.0f, wl);
        cr.data[i] = std::clamp((r - y) + offset, 0.0f, wl);
    }

    // Compute structure map from Y
    auto t0 = clock::now();
    auto structure_map = compute_structure_map(
        y_img.data.data(), w, h,
        params.structure_radius, params.detail_sensitivity);

    // Compute shadow map from smoothed Y
    std::vector<float> luminance(n);
    gaussian_blur(y_img.data.data(), luminance.data(), w, h, 15.0f);
    float luma_max = wl > 0.0f ? wl : 1.0f;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        luminance[i] = std::clamp(luminance[i] / luma_max, 0.0f, 1.0f);

    auto shadow_map = compute_shadow_map(
        luminance.data(), w, h, params.shadow_threshold);
    auto t1 = clock::now();

    // Estimate sigma for Y channel using MAD estimator
    float sigma = estimate_sigma_mad(y_img);
    if (sigma <= 0.0f) sigma = 0.001f * wl;  // fallback
    auto t2 = clock::now();

    // Structure-adaptive wavelet denoise on Y
    y_img = denoise_wavelet_adaptive(
        y_img, sigma,
        params.smooth_denoise,  // strength
        true,                    // edge_aware
        structure_map.data(),
        params.detail_protect,
        shadow_map.data(),
        params.shadow_denoise);
    auto t3 = clock::now();

    // Uniform wavelet denoise on Cb/Cr — aggressive, non-edge-aware.
    // Reuse Y's sigma estimate to avoid extra MAD estimations.
    if (sigma > 0.0f) {
        WaveletDenoiseParams wp;
        wp.strength = 1.5f;
        wp.edge_aware = false;
        cb = denoise_wavelet(cb, sigma, wp);
        cr = denoise_wavelet(cr, sigma, wp);
    }
    auto t4 = clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::printf("  Adaptive denoise: sigma=%.4f  maps %.0fms  MAD %.0fms  "
                "Y-wavelet %.0fms  CbCr %.0fms  total %.0fms\n",
                sigma, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4),
                ms(t_total, t4));

    // Reconstruct RGB from denoised Y + Cb/Cr
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float y  = y_img.data[i];
        float cb_val = cb.data[i] - offset;
        float cr_val = cr.data[i] - offset;
        float r = cr_val + y;
        float b = cb_val + y;
        float g = (y - kr * r - kb * b) / kg;
        rgb.data[i * 3 + 0] = std::clamp(r, 0.0f, wl);
        rgb.data[i * 3 + 1] = std::clamp(g, 0.0f, wl);
        rgb.data[i * 3 + 2] = std::clamp(b, 0.0f, wl);
    }
}

} // namespace raw_mono
