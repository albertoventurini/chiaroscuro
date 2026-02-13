#include "raw_mono/denoise.h"
#include "bm3d/bm3d_stage1.h"
#include "bm3d/bm3d_stage2.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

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
static float estimate_sigma_mad(const MonoImage& img)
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
    std::vector<float> detail(n);
    for (size_t i = 0; i < n; i++)
        detail[i] = std::fabs(img.data[i] - blurred[i]);

    // MAD: median of |detail|
    std::nth_element(detail.begin(), detail.begin() + n / 2, detail.end());
    float mad = detail[n / 2];

    return mad / 0.6745f;
}

// ── Public API ───────────────────────────────────────────────────────────

MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params)
{
    // No-op if strength is zero
    if (params.strength <= 0.0f) {
        MonoImage out;
        out.width = input.width;
        out.height = input.height;
        out.white_level = input.white_level;
        out.data = input.data;
        return out;
    }

    // ── Determine sigma ──
    float sigma = params.sigma;

    if (sigma <= 0.0f && params.noise_coeffs) {
        sigma = estimate_sigma_from_profile(
            input, *params.noise_coeffs,
            params.raw_white_level, params.eff_gain);
    }

    if (sigma <= 0.0f) {
        sigma = estimate_sigma_mad(input);
    }

    // Apply strength scaling
    sigma *= params.strength;

    if (sigma <= 0.0f) {
        // Nothing to denoise
        MonoImage out;
        out.width = input.width;
        out.height = input.height;
        out.white_level = input.white_level;
        out.data = input.data;
        return out;
    }

    const int w = input.width;
    const int h = input.height;
    const size_t n = static_cast<size_t>(w) * h;

    // ── Stage 1: Hard thresholding ──
    std::vector<float> basic(n);
    bm3d_impl::bm3d_stage1(input.data.data(), basic.data(), w, h, sigma, params.pstep);

    // ── Stage 2: Wiener filtering ──
    std::vector<float> denoised(n);
    bm3d_impl::bm3d_stage2(input.data.data(), basic.data(), denoised.data(),
                             w, h, sigma, params.pstep);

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

} // namespace raw_mono
