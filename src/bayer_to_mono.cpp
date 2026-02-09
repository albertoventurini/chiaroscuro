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

// ── Level 2: Adaptive grid suppression ────────────────────────────────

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

    const float lo   = params.lo_threshold;
    const float hi   = params.hi_threshold;
    const float gs   = std::clamp(params.grid_suppress, 0.0f, 1.0f);
    const float base = std::clamp(params.base_blend, 0.0f, 1.0f);
    const float eps  = params.epsilon;
    const int width  = buf.width;
    const int height = buf.height;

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

            float alpha = smoothstep(lo, hi, colour_strength);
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

            float cross_H = 0.5f * (cx_left + cx_right);
            float cross_V = 0.5f * (cx_above + cx_below);

            float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);

            // ── Step 4: Output ──
            // Blend pixel with cross-channel average proportional to
            // colour strength.  Neutral areas: unchanged.  Coloured: grid
            // suppressed.
            out.data[r * width + c] =
                (1.0f - blend) * val_c + blend * cross_avg;
        }
    }

    return out;
}

} // namespace raw_mono
