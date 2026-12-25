#include "raw_mono/capture_sharpen.h"
#include "raw_mono/bilateral_blur.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/pixel_sharpen.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace raw_mono {

void capture_sharpen(MonoImage& img, const CaptureSharpParams& params,
                     const Progress& progress)
{
    if (params.sigma <= 0.0f || params.iterations <= 0)
        return;

    const int n = img.width * img.height;
    const float wl = img.white_level;
    constexpr float eps = 1e-10f;

    // Scratch buffers — single allocation for entire RL loop
    std::vector<float> blurred(n);
    std::vector<float> ratio(n);
    std::vector<float> blur_tmp(n);  // reused by gaussian_blur

    // observed is a const copy of the original
    std::vector<float> observed(img.data.begin(), img.data.end());

    // Share of the time the mask takes, measured; only the progress uses it.
    constexpr float kMaskPart = 0.35f;
    const Progress rounds = progress.part(params.noise_mask ? kMaskPart : 0.0f, 1.0f);

    // Noise-adaptive mask, computed once on the input
    std::vector<float> blend;
    if (params.noise_mask) {
        blend = detail_mask(img, estimate_detail_noise(img, progress.part(0.0f, kMaskPart)));
        progress.update(kMaskPart);
        if (params.verbose && !blend.empty()) {
            double bsum = 0.0;
            for (float b : blend) bsum += b;
            std::printf("  Sharpen mask: mean=%.3f\n", bsum / n);
        }
    }

    bool use_mask = !blend.empty();
    bool use_convergence = params.convergence > 0.0f;
    bool use_bilateral = params.range_sigma > 0.0f;
    float abs_range_sigma = params.range_sigma * wl;

    for (int iter = 0; iter < params.iterations; ++iter) {
        rounds.update(static_cast<float>(iter) / params.iterations);
        // blurred = convolve(estimate, PSF)
        gaussian_blur(img.data.data(), blurred.data(),
                      img.width, img.height, params.sigma, blur_tmp.data());

        // ratio = observed / (blurred + eps)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            ratio[i] = observed[i] / (blurred[i] + eps);

        // correction = convolve(ratio, PSF)  [PSF is symmetric]
        // Reuse blurred[] for correction.
        // Joint bilateral: use current estimate as guide to prevent
        // correction ratios from leaking across strong edges (halo suppression).
        if (use_bilateral)
            bilateral_blur(ratio.data(), blurred.data(), img.data.data(),
                           img.width, img.height, params.sigma, abs_range_sigma);
        else
            gaussian_blur(ratio.data(), blurred.data(),
                          img.width, img.height, params.sigma, blur_tmp.data());

        // Apply update with optional blend mask and convergence check
        if (use_convergence) {
            float max_change = 0.0f;
            if (use_mask) {
                #pragma omp parallel for reduction(max:max_change) schedule(static)
                for (int i = 0; i < n; ++i) {
                    float correction = blurred[i];
                    float effective = 1.0f + blend[i] * (correction - 1.0f);
                    max_change = std::max(max_change,
                                          std::abs(effective - 1.0f));
                    img.data[i] = std::clamp(img.data[i] * effective, 0.0f, wl);
                }
            } else {
                #pragma omp parallel for reduction(max:max_change) schedule(static)
                for (int i = 0; i < n; ++i) {
                    float correction = blurred[i];
                    max_change = std::max(max_change,
                                          std::abs(correction - 1.0f));
                    img.data[i] = std::clamp(img.data[i] * correction, 0.0f, wl);
                }
            }

            if (max_change < params.convergence) {
                if (params.verbose)
                    std::printf("  RL converged at iteration %d/%d"
                                " (max_change=%.2e)\n",
                                iter + 1, params.iterations, max_change);
                break;
            }
        } else {
            if (use_mask) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) {
                    float effective = 1.0f + blend[i] * (blurred[i] - 1.0f);
                    img.data[i] = std::clamp(img.data[i] * effective, 0.0f, wl);
                }
            } else {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i)
                    img.data[i] = std::clamp(img.data[i] * blurred[i],
                                             0.0f, wl);
            }
        }
    }

    // Damping: output = (1 - damping) * estimate + damping * observed
    if (params.damping > 0.0f) {
        const float d = std::clamp(params.damping, 0.0f, 1.0f);
        const float w_est = 1.0f - d;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            img.data[i] = std::clamp(w_est * img.data[i] + d * observed[i],
                                     0.0f, wl);
    }
}

} // namespace raw_mono
