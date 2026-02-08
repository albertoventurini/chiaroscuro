#include "raw_mono/bayer_to_mono.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

MonoImage bayer_to_mono(const ProcessingBuffer& buf,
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
        return out;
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

    return out;
}

// ── Level 2: Adaptive local fusion ────────────────────────────────────

static float smoothstep(float lo, float hi, float x)
{
    float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

MonoImage bayer_to_mono_adaptive(const ProcessingBuffer& buf,
                                 const AdaptiveFusionParams& params)
{
    MonoImage out;
    out.width       = buf.width;
    out.height      = buf.height;
    out.white_level = buf.white_level;
    out.data.resize(static_cast<size_t>(buf.width) * buf.height);

    const int R = std::max(params.window_radius, 2);
    const int W = 2 * R + 1;
    const float sigma2 = 2.0f * params.sigma_stats * params.sigma_stats;
    const float lo  = params.lo_threshold;
    const float hi  = params.hi_threshold;
    const float eps = params.epsilon;
    const int width  = buf.width;
    const int height = buf.height;

    // Precompute Gaussian weights for the window.
    std::vector<float> gauss(W * W);
    for (int dr = -R; dr <= R; ++dr)
        for (int dc = -R; dc <= R; ++dc)
            gauss[(dr + R) * W + (dc + R)] =
                std::exp(static_cast<float>(-(dr * dr + dc * dc)) / sigma2);

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {

            // Border: fall back to direct readout.
            if (r < R || r >= height - R || c < R || c >= width - R) {
                out.data[r * width + c] = buf.data[r * width + c];
                continue;
            }

            // ── Step 1: Single-pass Gaussian-weighted per-channel statistics ──
            float ch_sum[4]  = {};
            float ch_sum2[4] = {};
            float ch_wt[4]   = {};
            float all_sum    = 0.0f;
            float all_wt     = 0.0f;

            for (int dr = -R; dr <= R; ++dr) {
                const int r2 = r + dr;
                for (int dc = -R; dc <= R; ++dc) {
                    const int c2 = c + dc;
                    const float g   = gauss[(dr + R) * W + (dc + R)];
                    const int   ch  = buf.cfa_color(r2, c2);
                    const float val = buf.data[r2 * width + c2];

                    ch_sum[ch]  += g * val;
                    ch_sum2[ch] += g * val * val;
                    ch_wt[ch]   += g;
                    all_sum     += g * val;
                    all_wt      += g;
                }
            }

            // Per-channel means.
            float mean[4];
            for (int ch = 0; ch < 4; ++ch)
                mean[ch] = (ch_wt[ch] > 0.0f) ? ch_sum[ch] / ch_wt[ch] : 0.0f;

            // ── Step 2: Variance metrics ──

            // var_within: weighted mean of per-channel spatial variances.
            // Using E[x²] - E[x]² (single-pass).
            float var_within  = 0.0f;
            float total_ch_wt = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                if (ch_wt[ch] > 0.0f) {
                    float v = ch_sum2[ch] / ch_wt[ch] - mean[ch] * mean[ch];
                    if (v < 0.0f) v = 0.0f;  // numerical guard
                    var_within  += ch_wt[ch] * v;
                    total_ch_wt += ch_wt[ch];
                }
            }
            if (total_ch_wt > 0.0f)
                var_within /= total_ch_wt;

            // var_between: variance of {mean_R, green_mean, mean_B}.
            // Merge G (ch=1) and G2 (ch=3) into a single green mean.
            float green_wt = ch_wt[1] + ch_wt[3];
            float green_mean = (green_wt > 0.0f)
                ? (ch_sum[1] + ch_sum[3]) / green_wt : 0.0f;

            float cm[3] = { mean[0], green_mean, mean[2] };
            float grand  = (cm[0] + cm[1] + cm[2]) / 3.0f;
            float var_between = 0.0f;
            for (int i = 0; i < 3; ++i) {
                float d = cm[i] - grand;
                var_between += d * d;
            }
            var_between /= 3.0f;

            // ── Step 3: colour_ratio → alpha via smoothstep ──
            float colour_ratio = var_between / (var_within + eps);
            float alpha = smoothstep(lo, hi, colour_ratio);

            // ── Step 4a: Neutral path — Gaussian-weighted average of all ──
            float neutral_value = all_sum / all_wt;

            // ── Step 4b: Coloured path — edge-directed same-channel ──
            // Same-channel neighbours are at distance 2 on the Bayer grid.
            // Border check already guarantees r >= R >= 2, c >= R >= 2.
            float val_c = buf.data[r * width + c];
            float left  = buf.data[r * width + (c - 2)];
            float right = buf.data[r * width + (c + 2)];
            float above = buf.data[(r - 2) * width + c];
            float below = buf.data[(r + 2) * width + c];

            // Gradient magnitudes for direction detection.
            float dH = std::fabs(left - right);
            float dV = std::fabs(above - below);

            // Inverse-gradient weights: smooth direction gets more weight.
            float wH = 1.0f / (dH + eps);
            float wV = 1.0f / (dV + eps);

            // 1-2-1 directional interpolants (same-channel only).
            float val_H = 0.25f * left + 0.5f * val_c + 0.25f * right;
            float val_V = 0.25f * above + 0.5f * val_c + 0.25f * below;

            float edge_value = (wH * val_H + wV * val_V) / (wH + wV);

            // ── Step 5: Blend ──
            out.data[r * width + c] =
                (1.0f - alpha) * neutral_value + alpha * edge_value;
        }
    }

    return out;
}

} // namespace raw_mono
