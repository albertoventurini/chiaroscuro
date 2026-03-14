#include "raw_mono/freq_fusion.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

using detail::mirror;
using detail::smoothstep;
using detail::atrous_blur;
using detail::compute_alpha_map;

// ── Public API ───────────────────────────────────────────────────────

DemosaicResult bayer_to_mono_frequency(const ProcessingBuffer& buf,
                                       const FreqFusionParams& params)
{
    const int width  = buf.width;
    const int height = buf.height;
    const size_t npix = static_cast<size_t>(width) * height;

    // Clamp num_scales so the dilated kernel stays reasonable
    int num_scales = std::clamp(params.num_scales, 2, 6);
    {
        int max_reach = 2 * (1 << (num_scales - 1));  // 2 * 2^(N-1)
        int min_dim = std::min(width, height);
        while (num_scales > 2 && max_reach >= min_dim / 2) {
            --num_scales;
            max_reach = 2 * (1 << (num_scales - 1));
        }
    }

    const float rb_base = std::clamp(params.rb_base, 0.0f, 1.0f);
    const float eps = params.epsilon;

    // Step 1: Compute colour-strength alpha map
    std::vector<float> alpha_map(npix);
    compute_alpha_map(buf, alpha_map.data(),
                      params.lo_threshold, params.hi_threshold, eps,
                      params.noise_aware);

    // Pre-compute per-scale R/B weight schedule for coloured areas
    // rb_schedule[j] = rb_base + (1 - rb_base) * (j-1) / (N-1)
    // j is 1-indexed: scale 1 (finest) → rb_base, scale N → 1.0
    std::vector<float> rb_schedule(num_scales + 1);  // [1..num_scales]
    for (int j = 1; j <= num_scales; ++j) {
        if (num_scales > 1)
            rb_schedule[j] = rb_base + (1.0f - rb_base) * static_cast<float>(j - 1)
                             / static_cast<float>(num_scales - 1);
        else
            rb_schedule[j] = rb_base;
    }

    // Pre-compute noise-aware per-channel base weights if available
    // w_noise[ch] = inverse-variance weight, normalised so max = 1.0
    bool use_noise_weights = false;
    float w_noise[4] = {1.0f, 1.0f, 1.0f, 1.0f};

    if (params.noise_aware) {
        const auto& na = *params.noise_aware;
        const auto& coeff = na.coeffs;
        float wl = na.raw_white_level;
        auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };

        // Compute noise variance at a representative mid-tone level (0.18)
        float var[4];
        for (int c = 0; c < 4; ++c) {
            int rgb = cfa_to_rgb(c);
            float g = na.eff_gain[c];
            float var_raw = static_cast<float>(coeff.a[rgb] * 0.18 + coeff.b[rgb]);
            if (var_raw < 0.0f) var_raw = 0.0f;
            var[c] = var_raw * (wl * g) * (wl * g);
        }

        // Inverse-variance weights
        float max_w = 0.0f;
        for (int c = 0; c < 4; ++c) {
            w_noise[c] = 1.0f / (var[c] + eps);
            if (w_noise[c] > max_w) max_w = w_noise[c];
        }
        if (max_w > 0.0f) {
            for (int c = 0; c < 4; ++c)
                w_noise[c] /= max_w;
            use_noise_weights = true;
        }
    }

    // Allocate working buffers
    std::vector<float> smooth(buf.data.begin(), buf.data.end());  // copy of input
    std::vector<float> blurred(npix);
    std::vector<float> tmp(npix);  // intermediate for separable convolution
    std::vector<float> output(npix, 0.0f);

    // Step 2 + 3: Decompose and reconstruct in one pass
    for (int j = 1; j <= num_scales; ++j) {
        int spacing = 1 << (j - 1);  // 2^(j-1)

        atrous_blur(smooth.data(), blurred.data(), tmp.data(),
                    width, height, spacing);

        // Compute per-scale channel weights and accumulate weighted detail
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                size_t idx = static_cast<size_t>(r) * width + c;
                float detail = smooth[idx] - blurred[idx];

                int ch = buf.cfa_color(r, c);
                float alpha = alpha_map[idx];

                // Per-scale detail weight.  In coloured areas, ALL channels
                // (including green) are attenuated at fine scales to suppress
                // the Bayer grid symmetrically.  The grid is a cross-channel
                // phenomenon: attenuating only R/B while preserving green
                // leaves the green side of the grid intact, limiting
                // suppression to 50% at best.
                float base_w;
                if (use_noise_weights) {
                    float scale_alpha = static_cast<float>(j - 1)
                                      / static_cast<float>(num_scales - 1);
                    base_w = (1.0f - scale_alpha) * w_noise[ch]
                           + scale_alpha * 1.0f;
                    base_w = std::min(base_w, 1.0f);
                } else {
                    base_w = rb_schedule[j];
                }
                // Spatially-adaptive: modulate by alpha
                // alpha≈0 (neutral): w=1.0 (all channels, full detail)
                // alpha≈1 (coloured): w=base_w (attenuated, grid suppressed)
                float w = 1.0f - alpha * (1.0f - base_w);

                output[idx] += w * detail;
            }
        }

        // smooth = blurred for next iteration
        std::swap(smooth, blurred);
    }

    // Add residual (smooth after all scales = residual)
    // Residual always gets full weight (all channels equal)
    for (size_t i = 0; i < npix; ++i)
        output[i] += smooth[i];

    // Build output MonoImage
    MonoImage out;
    out.width       = width;
    out.height      = height;
    out.white_level = buf.white_level;
    out.data        = std::move(output);

    return {std::move(out), {}};
}

} // namespace raw_mono
