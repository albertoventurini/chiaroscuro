#include "raw_mono/denoise_wavelet.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// Variance reduction factor per a-trous scale.
// For B3-spline kernel [1/16, 4/16, 6/16, 4/16, 1/16], the 2D separable
// filter has sum-of-squares = (1 + 16 + 36 + 16 + 1)^2 / 256^2 ...
// but for the *detail* coefficients (original - smoothed), the noise
// variance factor at each scale is well-approximated by varf^(2*scale).
//
// We use the empirical cascade factor: each scale's detail noise is
// attenuated by roughly 0.8535 per scale relative to the previous.
static constexpr float VARF = 0.8535f;

// Compute noise sigma at a given signal level from noise profile.
// Returns sigma in image units. Uses Bayer-weighted average of per-channel
// noise variances evaluated at the local signal level.
static float sigma_at_signal(float signal, float white_level,
                             const NoiseCoeffs& coeffs,
                             const float eff_gain[4])
{
    float signal_norm = signal / white_level;
    signal_norm = std::clamp(signal_norm, 0.0f, 1.0f);

    // CFA channel mapping: 0=R, 1=G, 2=B, 3=G2 (G2 uses G coefficients)
    static constexpr int ch_map[4] = {0, 1, 2, 1};
    float var_sum = 0.0f;
    for (int c = 0; c < 4; c++) {
        int rgb = ch_map[c];
        float var = static_cast<float>(coeffs.a[rgb] * signal_norm + coeffs.b[rgb]);
        if (var < 0.0f) var = 0.0f;
        float g = eff_gain[c];
        var_sum += 0.25f * var * g * g;
    }
    return std::sqrt(var_sum) * white_level;
}

MonoImage denoise_wavelet(const MonoImage& input, float sigma,
                          const WaveletDenoiseParams& params)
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

    const bool has_profile = params.noise_coeffs != nullptr
                          && params.raw_white_level > 0.0f;

    // Determine number of scales
    int num_scales = params.num_scales;
    if (num_scales <= 0) {
        int min_dim = std::min(w, h);
        num_scales = 0;
        while ((1 << (num_scales + 1)) < min_dim / 4 && num_scales < 7)
            num_scales++;
        num_scales = std::max(num_scales, 3);
    }

    // Allocate working buffers
    std::vector<float> current(input.data.begin(), input.data.end());
    std::vector<float> smoothed(n);
    std::vector<float> tmp(n);
    std::vector<std::vector<float>> details(num_scales);

    // Store lowpass at each scale for signal-dependent noise estimation.
    // lowpass[s] is the signal estimate at scale s (used for per-pixel sigma).
    std::vector<std::vector<float>> lowpass;
    if (has_profile)
        lowpass.resize(num_scales);

    // Decompose: compute detail bands
    float decomp_cascade = 1.0f;
    for (int s = 0; s < num_scales; s++) {
        int spacing = 1 << s;
        if (params.edge_aware) {
            float range_sigma = sigma * decomp_cascade;
            float inv_rs2 = 1.0f / (range_sigma * range_sigma);
            detail::atrous_blur_eaw(current.data(), smoothed.data(),
                                    w, h, spacing, inv_rs2);
        } else {
            detail::atrous_blur(current.data(), smoothed.data(), tmp.data(),
                                w, h, spacing);
        }

        // Detail = current - smoothed
        details[s].resize(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++)
            details[s][i] = current[i] - smoothed[i];

        // Save lowpass for signal-dependent thresholding
        if (has_profile)
            lowpass[s] = smoothed;

        // Current becomes the smoothed version for the next scale
        std::swap(current, smoothed);
        decomp_cascade *= VARF;
    }
    // After the loop, 'current' holds the lowpass residual

    // BayesShrink per scale
    float cascade = 1.0f;  // cascade attenuation factor: VARF^s
    for (int s = 0; s < num_scales; s++) {
        // Observed variance of detail coefficients (global)
        double sum_sq = 0;
        for (size_t i = 0; i < n; i++)
            sum_sq += static_cast<double>(details[s][i]) * details[s][i];
        float sigma_y_sq = static_cast<float>(sum_sq / n);

        if (has_profile) {
            // Signal-dependent BayesShrink: per-pixel threshold
            const auto& lp = lowpass[s];
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) {
                // Local noise sigma at this pixel's signal level
                float sigma_local = sigma_at_signal(
                    lp[i], params.raw_white_level,
                    *params.noise_coeffs, params.eff_gain);

                // Scale by cascade attenuation and strength
                float sigma_n = sigma_local * cascade * params.strength;
                float sigma_n_sq = sigma_n * sigma_n;

                // Estimated signal variance
                float sigma_x_sq = std::max(sigma_y_sq - sigma_n_sq, 0.0f);

                if (sigma_x_sq <= 0.0f) {
                    // Noise dominates at this pixel — zero out
                    details[s][i] = 0.0f;
                } else {
                    // BayesShrink threshold
                    float threshold = sigma_n_sq / std::sqrt(sigma_x_sq);

                    // Soft thresholding
                    float x = details[s][i];
                    float ax = std::fabs(x);
                    if (ax <= threshold)
                        details[s][i] = 0.0f;
                    else
                        details[s][i] = std::copysign(ax - threshold, x);
                }
            }
        } else {
            // Global BayesShrink (no noise profile)
            float sigma_n = sigma * cascade;
            float sigma_n_sq = sigma_n * sigma_n;
            float sigma_x_sq = std::max(sigma_y_sq - sigma_n_sq, 0.0f);

            if (sigma_x_sq <= 0.0f) {
                std::fill(details[s].begin(), details[s].end(), 0.0f);
            } else {
                float threshold = sigma_n_sq / std::sqrt(sigma_x_sq);
                threshold *= params.strength;

                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < n; i++) {
                    float x = details[s][i];
                    float ax = std::fabs(x);
                    if (ax <= threshold)
                        details[s][i] = 0.0f;
                    else
                        details[s][i] = std::copysign(ax - threshold, x);
                }
            }
        }

        cascade *= VARF;
    }

    // Reconstruct: sum thresholded details + lowpass residual
    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data = std::move(current);  // start from lowpass residual

    // Fused reconstruction + clamping: each pixel accumulates all scales
    // independently, preserving addition order (scale 0, 1, 2, ...).
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        float v = out.data[i];
        for (int s = 0; s < num_scales; s++)
            v += details[s][i];
        out.data[i] = std::clamp(v, 0.0f, out.white_level);
    }

    return out;
}

} // namespace raw_mono
