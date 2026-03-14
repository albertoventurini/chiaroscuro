#include "raw_mono/bayer_to_mono.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

DemosaicResult bayer_to_mono(const ProcessingBuffer& buf,
                             float strength,
                             int   kernel_size,
                             float centre_w,
                             float same_w,
                             float cross_w)
{
    MonoImage out;
    out.width       = buf.width;
    out.height      = buf.height;
    out.white_level = buf.white_level;
    out.data.resize(static_cast<size_t>(buf.width) * buf.height);

    // Direct readout: no filtering.  After channel normalisation and
    // colour filter weighting, every Bayer pixel is already a luminance
    // estimate — just copy.
    if (strength <= 0.0f) {
        for (size_t i = 0; i < buf.data.size(); ++i)
            out.data[i] = buf.data[i];
        return {std::move(out), {}};
    }

    // Anti-grid filter: CFA-aware weighted average blended with direct
    // readout.  The kernel assigns different weights depending on whether
    // a neighbour shares the same CFA channel as the centre pixel.
    //
    // In a 3×3 kernel no same-channel neighbours exist (Bayer spacing is
    // 2 in each direction), so all 8 neighbours get cross_w.  In a 5×5
    // kernel, same-channel pixels appear at distance 2 and get same_w.
    //
    // Border handling: neighbours outside the image are simply excluded
    // from the weighted sum (equivalent to renormalising the kernel at
    // each border pixel).

    strength = std::min(strength, 1.0f);
    int radius = (kernel_size >= 5) ? 2 : 1;

    for (int row = 0; row < buf.height; ++row) {
        for (int col = 0; col < buf.width; ++col) {
            int centre_ch = buf.cfa_color(row, col);

            float wsum = 0.0f;
            float vsum = 0.0f;

            for (int dr = -radius; dr <= radius; ++dr) {
                int r = row + dr;
                if (r < 0 || r >= buf.height) continue;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int c = col + dc;
                    if (c < 0 || c >= buf.width) continue;

                    float w;
                    if (dr == 0 && dc == 0) {
                        w = centre_w;
                    } else {
                        int nb_ch = buf.cfa_color(r, c);
                        w = (nb_ch == centre_ch) ? same_w : cross_w;
                    }

                    wsum += w;
                    vsum += w * buf.data[r * buf.width + c];
                }
            }

            float filtered = vsum / wsum;
            float direct   = buf.data[row * buf.width + col];

            out.data[row * buf.width + col] =
                (1.0f - strength) * direct + strength * filtered;
        }
    }

    return {std::move(out), {}};
}

// ── Level 2: Adaptive grid suppression ────────────────────────────────

static float smoothstep(float lo, float hi, float x)
{
    float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

DemosaicResult bayer_to_mono_adaptive(const ProcessingBuffer& buf,
                                      const AdaptiveFusionParams& params)
{
    MonoImage out;
    out.width       = buf.width;
    out.height      = buf.height;
    out.white_level = buf.white_level;
    out.data.resize(static_cast<size_t>(buf.width) * buf.height);

    const float lo   = params.lo_threshold;
    const float hi   = params.hi_threshold;
    const float gs   = std::clamp(params.grid_suppress, 0.0f, 1.0f);
    const float base = std::clamp(params.base_blend, 0.0f, 1.0f);
    const float eps  = params.epsilon;
    const int width  = buf.width;
    const int height = buf.height;

    const float sigma_r = params.range_sigma * buf.white_level;
    const float inv_sigma_r2 = (sigma_r > 0.0f) ? 1.0f / (sigma_r * sigma_r) : 0.0f;

    // Border radius: Step 3 accesses pixels at distance 2.
    constexpr int R = 2;

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const float val_c = buf.data[r * width + c];

            // Border: direct readout.
            if (r < R || r >= height - R || c < R || c >= width - R) {
                out.data[r * width + c] = val_c;
                continue;
            }

            // ── Step 1: Local 2×2 Bayer cell colour estimate ──
            // The 2×2 RGGB cell containing this pixel.  All 4 pixels
            // are within 1 pixel of each other, so a sharp spatial edge
            // does NOT create a false colour signal — the cell sees the
            // same luminance for all channels.
            int r0 = r & ~1;
            int c0 = c & ~1;

            float ch_val[4] = {};
            ch_val[buf.cfa_color(r0,     c0)]     = buf.data[r0       * width + c0];
            ch_val[buf.cfa_color(r0,     c0 + 1)] = buf.data[r0       * width + (c0 + 1)];
            ch_val[buf.cfa_color(r0 + 1, c0)]     = buf.data[(r0 + 1) * width + c0];
            ch_val[buf.cfa_color(r0 + 1, c0 + 1)] = buf.data[(r0 + 1) * width + (c0 + 1)];

            // Merge the two green channels into a single estimate.
            float green_val = 0.5f * (ch_val[1] + ch_val[3]);
            float cm[3] = { ch_val[0], green_val, ch_val[2] };

            // ── Step 2: Colour strength ──
            // Max fractional deviation of any RGB channel from the grand mean.
            float grand = (cm[0] + cm[1] + cm[2]) / 3.0f;

            float max_dev = 0.0f;
            for (int i = 0; i < 3; ++i) {
                float d = std::fabs(cm[i] - grand);
                if (d > max_dev) max_dev = d;
            }
            float colour_strength = max_dev / (grand + eps);

            // ── Noise-aware thresholds ──
            // When a noise profile is available, replace the fixed lo/hi
            // with per-pixel thresholds derived from noise variance.
            float eff_lo = lo;
            float eff_hi = hi;

            if (params.noise_aware) {
                const auto& na = *params.noise_aware;
                const auto& coeff = na.coeffs;
                float wl = na.raw_white_level;

                // Map CFA channels 0-3 to RGB channels 0-2 (G2=3 → G=1)
                auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };

                // Get CFA channels for the 4 pixels in this 2×2 cell
                int cfa[4] = {
                    buf.cfa_color(r0, c0),     buf.cfa_color(r0, c0 + 1),
                    buf.cfa_color(r0 + 1, c0), buf.cfa_color(r0 + 1, c0 + 1)
                };

                // Per-channel variance in buffer domain
                // x_norm = cm[ch] / (wl * eff_gain[cfa])
                // var_buf = (a*x_norm + b) * (wl * g)^2
                float var_buf[3] = {};
                for (int i = 0; i < 3; ++i) {
                    // Find CFA index for this RGB channel
                    int cfa_idx = -1;
                    for (int k = 0; k < 4; ++k) {
                        if (cfa_to_rgb(cfa[k]) == i) { cfa_idx = cfa[k]; break; }
                    }
                    if (cfa_idx < 0) continue;  // shouldn't happen

                    float g = na.eff_gain[cfa_idx];
                    float x_norm = cm[i] / (wl * g + eps);
                    x_norm = std::clamp(x_norm, 0.0f, 1.0f);
                    float var_raw = static_cast<float>(
                        coeff.a[i] * x_norm + coeff.b[i]);
                    if (var_raw < 0.0f) var_raw = 0.0f;
                    var_buf[i] = var_raw * (wl * g) * (wl * g);
                }

                // Variance of (cm[i] - grand) for each channel
                // grand = (cm0 + cm1 + cm2)/3, so cm[i] - grand has variance:
                //   (4/9)*var_buf[i] + (1/9)*sum(var_buf[j!=i])
                float sum_var = var_buf[0] + var_buf[1] + var_buf[2];
                float max_var_diff = 0.0f;
                for (int i = 0; i < 3; ++i) {
                    float vd = (4.0f / 9.0f) * var_buf[i]
                             + (1.0f / 9.0f) * (sum_var - var_buf[i]);
                    if (vd > max_var_diff) max_var_diff = vd;
                }

                // Threshold = sigma_factor * sigma / (grand + eps)
                float noise_lo = na.sigma_factor
                               * std::sqrt(max_var_diff) / (grand + eps);

                // Clamp
                noise_lo = std::clamp(noise_lo, 0.005f, 0.30f);
                float noise_hi = noise_lo * (hi / (lo + eps));
                noise_hi = std::clamp(noise_hi, noise_lo + 0.01f, 0.50f);

                eff_lo = noise_lo;
                eff_hi = noise_hi;
            }

            float alpha = smoothstep(eff_lo, eff_hi, colour_strength);
            float blend = base + (1.0f - base) * alpha * gs;

            if (blend < 0.001f) {
                out.data[r * width + c] = val_c;
                continue;
            }

            // ── Step 3: Edge-directed cross-channel blend ──
            // Edge direction from same-channel gradients (distance 2,
            // clean spatial signal with no colour contamination).
            float sc_left  = buf.data[r * width + (c - 2)];
            float sc_right = buf.data[r * width + (c + 2)];
            float sc_above = buf.data[(r - 2) * width + c];
            float sc_below = buf.data[(r + 2) * width + c];

            float gH = std::fabs(sc_left - sc_right);
            float gV = std::fabs(sc_above - sc_below);

            // Inverse-gradient weights: prefer blending along edges.
            float wH = 1.0f / (gH + eps);
            float wV = 1.0f / (gV + eps);

            // Cross-channel neighbours (distance 1) for grid suppression.
            float cx_left  = buf.data[r * width + (c - 1)];
            float cx_right = buf.data[r * width + (c + 1)];
            float cx_above = buf.data[(r - 1) * width + c];
            float cx_below = buf.data[(r + 1) * width + c];

            float cross_H, cross_V;
            if (inv_sigma_r2 > 0.0f) {
                // Cauchy range weights: w = 1 / (1 + d²/σ²)
                float d;
                d = cx_left - val_c;
                float rw_l = 1.0f / (1.0f + d * d * inv_sigma_r2);
                d = cx_right - val_c;
                float rw_r = 1.0f / (1.0f + d * d * inv_sigma_r2);
                d = cx_above - val_c;
                float rw_a = 1.0f / (1.0f + d * d * inv_sigma_r2);
                d = cx_below - val_c;
                float rw_b = 1.0f / (1.0f + d * d * inv_sigma_r2);

                cross_H = (rw_l * cx_left + rw_r * cx_right) / (rw_l + rw_r);
                cross_V = (rw_a * cx_above + rw_b * cx_below) / (rw_a + rw_b);
            } else {
                cross_H = 0.5f * (cx_left + cx_right);
                cross_V = 0.5f * (cx_above + cx_below);
            }

            float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);

            // ── Step 4: Output ──
            // Blend pixel with cross-channel average proportional to
            // colour strength.  Neutral areas: unchanged.  Coloured: grid
            // suppressed.
            out.data[r * width + c] =
                (1.0f - blend) * val_c + blend * cross_avg;
        }
    }

    return {std::move(out), {}};
}

} // namespace raw_mono
