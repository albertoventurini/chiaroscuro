#include "raw_mono/freq_fusion.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// ── Internal helpers ─────────────────────────────────────────────────

// Mirror-reflect into [0, size-1].
static inline int mirror(int pos, int size)
{
    if (pos < 0)    return -pos;
    if (pos >= size) return 2 * (size - 1) - pos;
    return pos;
}

// Smoothstep interpolation (same as bayer_to_mono.cpp).
static float smoothstep(float lo, float hi, float x)
{
    float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// B3-spline kernel coefficients: [1/16, 1/4, 3/8, 1/4, 1/16]
static constexpr float K0 = 1.0f / 16.0f;
static constexpr float K1 = 4.0f / 16.0f;
static constexpr float K2 = 6.0f / 16.0f;
// K3 = K1, K4 = K0

// Separable à trous convolution with B3-spline kernel at given spacing.
// src → horizontal pass → tmp → vertical pass → dst.
static void atrous_blur(const float* src, float* dst, float* tmp,
                         int width, int height, int spacing)
{
    // Horizontal pass: src → tmp
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int x0 = mirror(x - 2 * spacing, width);
            int x1 = mirror(x - spacing, width);
            int x2 = x;
            int x3 = mirror(x + spacing, width);
            int x4 = mirror(x + 2 * spacing, width);

            tmp[y * width + x] =
                K0 * src[y * width + x0] +
                K1 * src[y * width + x1] +
                K2 * src[y * width + x2] +
                K1 * src[y * width + x3] +
                K0 * src[y * width + x4];
        }
    }

    // Vertical pass: tmp → dst
    for (int y = 0; y < height; ++y) {
        int y0 = mirror(y - 2 * spacing, height);
        int y1 = mirror(y - spacing, height);
        int y2 = y;
        int y3 = mirror(y + spacing, height);
        int y4 = mirror(y + 2 * spacing, height);

        for (int x = 0; x < width; ++x) {
            dst[y * width + x] =
                K0 * tmp[y0 * width + x] +
                K1 * tmp[y1 * width + x] +
                K2 * tmp[y2 * width + x] +
                K1 * tmp[y3 * width + x] +
                K0 * tmp[y4 * width + x];
        }
    }
}

// Compute per-pixel colour-strength alpha map from the Bayer mosaic.
// Same 2×2 cell metric as Level 2 adaptive fusion.
// Each 2×2 cell gets a single alpha value shared by all 4 pixels.
static void compute_alpha_map(const ProcessingBuffer& buf,
                               float* alpha_map,
                               float lo, float hi, float eps,
                               const NoiseAwareParams* noise_aware)
{
    const int width  = buf.width;
    const int height = buf.height;

    // Process in 2×2 cells
    for (int r0 = 0; r0 < height - 1; r0 += 2) {
        for (int c0 = 0; c0 < width - 1; c0 += 2) {
            // Read the 4 pixels in this 2×2 cell
            float ch_val[4] = {};
            ch_val[buf.cfa_color(r0,     c0)]     = buf.data[r0       * width + c0];
            ch_val[buf.cfa_color(r0,     c0 + 1)] = buf.data[r0       * width + (c0 + 1)];
            ch_val[buf.cfa_color(r0 + 1, c0)]     = buf.data[(r0 + 1) * width + c0];
            ch_val[buf.cfa_color(r0 + 1, c0 + 1)] = buf.data[(r0 + 1) * width + (c0 + 1)];

            // Merge G1 and G2
            float green_val = 0.5f * (ch_val[1] + ch_val[3]);
            float cm[3] = { ch_val[0], green_val, ch_val[2] };

            // Colour strength: max fractional deviation from mean
            float grand = (cm[0] + cm[1] + cm[2]) / 3.0f;
            float max_dev = 0.0f;
            for (int i = 0; i < 3; ++i) {
                float d = std::fabs(cm[i] - grand);
                if (d > max_dev) max_dev = d;
            }
            float colour_strength = max_dev / (grand + eps);

            // Effective thresholds (noise-aware when available)
            float eff_lo = lo;
            float eff_hi = hi;

            if (noise_aware) {
                const auto& na = *noise_aware;
                const auto& coeff = na.coeffs;
                float wl = na.raw_white_level;

                auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };

                int cfa[4] = {
                    buf.cfa_color(r0, c0),     buf.cfa_color(r0, c0 + 1),
                    buf.cfa_color(r0 + 1, c0), buf.cfa_color(r0 + 1, c0 + 1)
                };

                float var_buf[3] = {};
                for (int i = 0; i < 3; ++i) {
                    int cfa_idx = -1;
                    for (int k = 0; k < 4; ++k) {
                        if (cfa_to_rgb(cfa[k]) == i) { cfa_idx = cfa[k]; break; }
                    }
                    if (cfa_idx < 0) continue;

                    float g = na.eff_gain[cfa_idx];
                    float x_norm = cm[i] / (wl * g + eps);
                    x_norm = std::clamp(x_norm, 0.0f, 1.0f);
                    float var_raw = static_cast<float>(
                        coeff.a[i] * x_norm + coeff.b[i]);
                    if (var_raw < 0.0f) var_raw = 0.0f;
                    var_buf[i] = var_raw * (wl * g) * (wl * g);
                }

                float sum_var = var_buf[0] + var_buf[1] + var_buf[2];
                float max_var_diff = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    float vd = (4.0f / 9.0f) * var_buf[i]
                             + (1.0f / 9.0f) * (sum_var - var_buf[i]);
                    if (vd > max_var_diff) max_var_diff = vd;
                }

                float noise_lo = na.sigma_factor
                               * std::sqrt(max_var_diff) / (grand + eps);
                noise_lo = std::clamp(noise_lo, 0.005f, 0.30f);
                float noise_hi = noise_lo * (hi / (lo + eps));
                noise_hi = std::clamp(noise_hi, noise_lo + 0.01f, 0.50f);

                eff_lo = noise_lo;
                eff_hi = noise_hi;
            }

            float alpha = smoothstep(eff_lo, eff_hi, colour_strength);

            // All 4 pixels in the cell share the same alpha
            alpha_map[r0       * width + c0]       = alpha;
            alpha_map[r0       * width + (c0 + 1)] = alpha;
            alpha_map[(r0 + 1) * width + c0]       = alpha;
            alpha_map[(r0 + 1) * width + (c0 + 1)] = alpha;
        }
    }

    // Handle odd-sized images: last row/col gets alpha from adjacent cell
    if (height % 2 != 0) {
        int r = height - 1;
        for (int c = 0; c < width; ++c)
            alpha_map[r * width + c] = (r > 0) ? alpha_map[(r - 1) * width + c] : 0.0f;
    }
    if (width % 2 != 0) {
        int c = width - 1;
        for (int r = 0; r < height; ++r)
            alpha_map[r * width + c] = (c > 0) ? alpha_map[r * width + (c - 1)] : 0.0f;
    }
}

// ── Public API ───────────────────────────────────────────────────────

MonoImage bayer_to_mono_frequency(const ProcessingBuffer& buf,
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

    return out;
}

} // namespace raw_mono
