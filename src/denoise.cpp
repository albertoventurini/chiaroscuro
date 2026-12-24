#include "raw_mono/denoise.h"
#include "raw_mono/denoise_wavelet.h"
#include "raw_mono/denoise_nlm.h"
#include "bm3d/bm3d_stage1.h"
#include "bm3d/bm3d_stage2.h"
#include "bm3d_gpu/bm3d_gpu.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Sigma estimation ─────────────────────────────────────────────────────

// Estimate sigma from noise profile coefficients.
// Evaluates noise model at the image's median signal level,
// averages with Bayer weights (1/4 R, 1/2 G, 1/4 B).
static float estimate_sigma_from_profile(const MonoImage& img,
                                          const NoiseCoeffs& coeffs,
                                          float raw_white_level,
                                          const float eff_gain[4])
{
    // Find median signal level in the fused mono image
    const size_t n = img.data.size();
    if (n == 0) return 0.0f;

    // Approximate median using a subset for speed
    const size_t sample_count = std::min<size_t>(n, 100000);
    const size_t step = n / sample_count;
    std::vector<float> samples(sample_count);
    for (size_t i = 0; i < sample_count; i++)
        samples[i] = img.data[i * step];
    std::nth_element(samples.begin(), samples.begin() + sample_count / 2, samples.end());
    float median_signal = samples[sample_count / 2];

    // Normalise to [0,1] relative to raw white level for noise model
    float wl = (raw_white_level > 0) ? raw_white_level : img.white_level;
    float signal_norm = median_signal / wl;
    if (signal_norm < 0.0f) signal_norm = 0.0f;
    if (signal_norm > 1.0f) signal_norm = 1.0f;

    // Per-channel noise variance at this signal level, after WB/filter gains:
    // var[ch] = (a[ch] * signal_norm + b[ch]) * eff_gain[ch]^2
    // CFA channel mapping: 0=R, 1=G, 2=B, 3=G2 (G2 uses G coefficients)
    int ch_map[4] = {0, 1, 2, 1};
    float var_sum = 0;
    float weight_sum = 0;
    float bayer_weights[4] = {0.25f, 0.25f, 0.25f, 0.25f};  // RGGB equal

    for (int c = 0; c < 4; c++) {
        int rgb = ch_map[c];
        double var = coeffs.a[rgb] * signal_norm + coeffs.b[rgb];
        if (var < 0.0) var = 0.0;
        // Scale by effective gain squared (WB + filter)
        float g = eff_gain[c];
        var_sum += bayer_weights[c] * static_cast<float>(var) * g * g;
        weight_sum += bayer_weights[c];
    }

    float avg_var = var_sum / weight_sum;
    return std::sqrt(avg_var) * wl;  // scale back to image units
}

// Estimate sigma using Donoho MAD estimator on finest wavelet detail.
// sigma = median(|detail|) / 0.6745
float estimate_sigma_mad(const MonoImage& img)
{
    if (img.data.empty()) return 0.0f;

    const int w = img.width;
    const int h = img.height;
    const size_t n = static_cast<size_t>(w) * h;

    // Compute finest-scale wavelet detail using atrous_blur (spacing=1)
    std::vector<float> blurred(n);
    std::vector<float> tmp(n);
    detail::atrous_blur(img.data.data(), blurred.data(), tmp.data(), w, h, 1);

    // Detail = original - blurred
    std::vector<float> detail_buf(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++)
        detail_buf[i] = std::fabs(img.data[i] - blurred[i]);

    // MAD: median of |detail|
    std::nth_element(detail_buf.begin(), detail_buf.begin() + n / 2, detail_buf.end());
    float mad = detail_buf[n / 2];

    return mad / 0.6745f;
}

// ── Shared sigma estimation ──────────────────────────────────────────────

float estimate_sigma(const MonoImage& img, const DenoiseParams& params)
{
    float sigma = params.sigma;

    if (sigma <= 0.0f && params.noise_coeffs) {
        sigma = estimate_sigma_from_profile(
            img, *params.noise_coeffs,
            params.raw_white_level, params.eff_gain);
    }

    if (sigma <= 0.0f) {
        sigma = estimate_sigma_mad(img);
    }

    return sigma;
}

// ── Helper: make a no-op copy ────────────────────────────────────────────

static MonoImage copy_image(const MonoImage& input)
{
    MonoImage out;
    out.width = input.width;
    out.height = input.height;
    out.white_level = input.white_level;
    out.data = input.data;
    return out;
}

WaveletDenoiseParams wavelet_params(const DenoiseParams& params)
{
    // Wavelet receives raw sigma; strength is applied only to the
    // BayesShrink threshold, not to the noise estimate or EAW range.
    WaveletDenoiseParams wp;
    wp.strength = params.strength;
    wp.edge_aware = params.edge_aware;
    wp.layer_noise = params.layer_noise;
    if (params.noise_coeffs) {
        wp.noise_coeffs = params.noise_coeffs;
        wp.raw_white_level = params.raw_white_level;
        for (int c = 0; c < 4; c++)
            wp.eff_gain[c] = params.eff_gain[c];
    }
    return wp;
}

// ── Top-level dispatch ───────────────────────────────────────────────────

MonoImage denoise(const MonoImage& input, const DenoiseParams& params,
                  const Progress& progress)
{
    if (params.strength <= 0.0f)
        return copy_image(input);

    // Estimate sigma (raw, not scaled by strength)
    float sigma = estimate_sigma(input, params);

    if (sigma <= 0.0f)
        return copy_image(input);

    switch (params.mode) {
    case DenoiseMode::wavelet:
        return denoise_wavelet(input, sigma, wavelet_params(params), progress);
    case DenoiseMode::nlm: {
        float sigma_scaled = sigma * params.strength;
        NlmDenoiseParams np;
        np.patch_radius = params.nlm_patch;
        np.search_radius = params.nlm_search;
        np.strength = params.strength;
        if (params.noise_coeffs) {
            np.noise_coeffs = params.noise_coeffs;
            np.raw_white_level = params.raw_white_level;
            for (int c = 0; c < 4; c++)
                np.eff_gain[c] = params.eff_gain[c];
        }
        return denoise_nlm(input, sigma_scaled, np, progress);
    }
    case DenoiseMode::bm3d:
        return denoise_bm3d(input, params, progress);
    case DenoiseMode::bm3d_gpu: {
        float sigma_scaled = sigma * params.strength;
        MonoImage result = denoise_bm3d_gpu(input, sigma_scaled, params.pstep,
                                            progress);
        if (result.data.empty()) {
            std::fprintf(stderr, "Warning: GPU BM3D unavailable, falling back to CPU BM3D\n");
            return denoise_bm3d(input, params, progress);
        }
        return result;
    }
    }

    return copy_image(input);  // unreachable, but keeps compiler happy
}

// ── BM3D backend ─────────────────────────────────────────────────────────

MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params,
                       const Progress& progress)
{
    // No-op if strength is zero
    if (params.strength <= 0.0f)
        return copy_image(input);

    // ── Determine sigma ──
    float sigma = estimate_sigma(input, params);

    // Apply strength scaling
    sigma *= params.strength;

    if (sigma <= 0.0f)
        return copy_image(input);

    const int w = input.width;
    const int h = input.height;
    const size_t n = static_cast<size_t>(w) * h;

    // ── Stage 1: Hard thresholding ──
    std::vector<float> basic(n);
    bm3d_impl::bm3d_stage1(input.data.data(), basic.data(), w, h, sigma, params.pstep,
                           progress.part(0.0f, 0.5f));

    // ── Stage 2: Wiener filtering ──
    std::vector<float> denoised(n);
    bm3d_impl::bm3d_stage2(input.data.data(), basic.data(), denoised.data(),
                             w, h, sigma, params.pstep,
                             progress.part(0.5f, 1.0f));

    // ── Build output ──
    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data = std::move(denoised);

    // Clamp to valid range
    for (size_t i = 0; i < n; i++)
        out.data[i] = std::clamp(out.data[i], 0.0f, out.white_level);

    return out;
}

// ── RGB denoise in YCbCr space ────────────────────────────────────────────

void denoise_rgb(DemosaicRgbImage& rgb, const DenoiseParams& params)
{
    if (params.strength <= 0.0f)
        return;

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const float wl = rgb.white_level;

    // Rec.709 luminance weights
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;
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

    // Denoise all channels with uniform strength
    y_img = denoise(y_img, params);
    cb = denoise(cb, params);
    cr = denoise(cr, params);

    // Reconstruct RGB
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
