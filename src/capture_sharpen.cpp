#include "raw_mono/capture_sharpen.h"
#include "raw_mono/bilateral_blur.h"
#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace raw_mono {

// Compute the noise-aware blend threshold from ISO and sensor bit depth.
// Lower threshold = more sharpening allowed. Higher = more conservative.
static float sharpen_threshold(float iso, int bits_per_sample)
{
    float threshold = 0.4f;
    if (bits_per_sample > 12) threshold -= 0.07f;  // 14-bit sensor

    // Clamp ISO to [100, 1000]; default to 400 (conservative middle)
    // if ISO is unknown (0 or negative).
    float eff_iso = (iso > 0.0f) ? std::clamp(iso, 100.0f, 1000.0f) : 400.0f;
    float iso_factor = (600.0f - eff_iso) / 100.0f;
    threshold -= 0.012f * iso_factor;
    return threshold;
}

// Compute per-pixel blend mask [0,1] from local statistics.
// 0 = smooth (no sharpening), 1 = textured (full sharpening).
// Adapted from darktable's _modify_blend (src/iop/demosaicing/capture.c).
// Data is normalised to [0,1] using white_level before computing statistics,
// since the sigmoid parameters are calibrated for that range.
static void compute_blend_mask(const float* data, float* blend,
                               int w, int h, float white_level,
                               float threshold)
{
    constexpr float tscale = 200.0f;
    float offset = -2.5f + tscale * threshold / 2.0f;
    float inv_wl = (white_level > 0.0f) ? 1.0f / white_level : 1.0f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            // 21-pixel cross-shaped neighbourhood (normalised to [0,1])
            float sum = 0.0f, sum_sq = 0.0f;

            // Centre band: 3 rows x 5 cols = 15 pixels
            for (int dy = -1; dy <= 1; ++dy) {
                int cy = std::clamp(y + dy, 0, h - 1);
                for (int dx = -2; dx <= 2; ++dx) {
                    int cx = std::clamp(x + dx, 0, w - 1);
                    float v = data[cy * w + cx] * inv_wl;
                    sum += v;
                    sum_sq += v * v;
                }
            }

            // Arms: 3 cols in rows +-2 = 6 pixels
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = std::clamp(x + dx, 0, w - 1);
                float v1 = data[std::clamp(y - 2, 0, h - 1) * w + cx] * inv_wl;
                float v2 = data[std::clamp(y + 2, 0, h - 1) * w + cx] * inv_wl;
                sum += v1 + v2;
                sum_sq += v1 * v1 + v2 * v2;
            }

            // Modified coefficient of variation (darktable formula)
            constexpr float count = 21.0f;
            float variance = std::max(0.0f, sum_sq - sum * sum / count);
            float std_dev = std::sqrt(variance / count);
            float mean = std::max(1e-6f, sum / count);
            float modified_cv = std_dev / std::sqrt(mean);
            float t = std::log(1.0f + modified_cv);

            float weight = 1.0f / (1.0f + std::exp(offset - tscale * t));
            blend[y * w + x] = std::clamp(weight, 0.0f, 1.0f);
        }
    }
}

void capture_sharpen(MonoImage& img, const CaptureSharpParams& params)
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

    // Compute blend mask if noise-aware sharpening is enabled
    std::vector<float> blend;
    if (params.noise_mask) {
        blend.resize(n);
        float threshold = sharpen_threshold(params.iso, params.bits_per_sample);
        compute_blend_mask(observed.data(), blend.data(),
                           img.width, img.height, wl, threshold);
        if (params.verbose) {
            // Report mask statistics
            float bmin = blend[0], bmax = blend[0], bsum = 0.0f;
            for (int i = 0; i < n; ++i) {
                bmin = std::min(bmin, blend[i]);
                bmax = std::max(bmax, blend[i]);
                bsum += blend[i];
            }
            std::printf("  Sharpen mask: min=%.3f mean=%.3f max=%.3f"
                        " (threshold=%.3f)\n",
                        bmin, bsum / n, bmax,
                        sharpen_threshold(params.iso, params.bits_per_sample));
        }
    }

    bool use_mask = !blend.empty();
    bool use_convergence = params.convergence > 0.0f;
    bool use_bilateral = params.range_sigma > 0.0f;
    float abs_range_sigma = params.range_sigma * wl;

    for (int iter = 0; iter < params.iterations; ++iter) {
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

void capture_sharpen_rgb(DemosaicRgbImage& rgb, const CaptureSharpParams& params)
{
    if (params.sigma <= 0.0f || params.iterations <= 0)
        return;

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const float wl = rgb.white_level;

    // 1. Compute luminance from RGB for the shared blend mask
    std::vector<float> lum(n);
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        lum[i] = kr * rgb.data[i * 3 + 0]
               + kg * rgb.data[i * 3 + 1]
               + kb * rgb.data[i * 3 + 2];

    // 2. Compute shared blend mask from luminance
    std::vector<float> blend;
    if (params.noise_mask) {
        blend.resize(n);
        float threshold = sharpen_threshold(params.iso, params.bits_per_sample);
        compute_blend_mask(lum.data(), blend.data(), w, h, wl, threshold);
        if (params.verbose) {
            float bmin = blend[0], bmax = blend[0], bsum = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                bmin = std::min(bmin, blend[i]);
                bmax = std::max(bmax, blend[i]);
                bsum += blend[i];
            }
            std::printf("  Sharpen RGB mask: min=%.3f mean=%.3f max=%.3f\n",
                        bmin, bsum / n, bmax);
        }
    }

    // 3. Sharpen each channel independently, then blend with shared mask
    for (int ch = 0; ch < 3; ++ch) {
        // Extract channel to MonoImage
        MonoImage chan;
        chan.width = w;
        chan.height = h;
        chan.white_level = wl;
        chan.data.resize(n);
        for (size_t i = 0; i < n; ++i)
            chan.data[i] = rgb.data[i * 3 + ch];

        // Save original for blend
        std::vector<float> original(chan.data.begin(), chan.data.end());

        // Run RL without per-channel mask (we use shared lum mask)
        CaptureSharpParams ch_params = params;
        ch_params.noise_mask = false;
        ch_params.verbose = (ch == 0) && params.verbose;  // only log once
        capture_sharpen(chan, ch_params);

        // 4. Blend with shared luminance mask
        if (!blend.empty()) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i)
                rgb.data[i * 3 + ch] = original[i]
                    + blend[i] * (chan.data[i] - original[i]);
        } else {
            for (size_t i = 0; i < n; ++i)
                rgb.data[i * 3 + ch] = chan.data[i];
        }
    }
}

} // namespace raw_mono
