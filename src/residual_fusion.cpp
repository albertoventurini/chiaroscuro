#include "raw_mono/residual_fusion.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// ── Notch filter ─────────────────────────────────────────────────────

// Separable 3-tap notch filter: [1/4, 1/2, 1/4].
// Unity gain at DC, zero at Nyquist (π).
// src → horizontal pass → tmp → vertical pass → dst.
static void notch_filter_3tap(const float* src, float* dst, float* tmp,
                               int width, int height)
{
    // Horizontal pass: src → tmp
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int xl = (x > 0) ? x - 1 : 1;                // mirror at border
            int xr = (x < width - 1) ? x + 1 : width - 2;
            tmp[y * width + x] = 0.25f * src[y * width + xl]
                               + 0.50f * src[y * width + x]
                               + 0.25f * src[y * width + xr];
        }
    }
    // Vertical pass: tmp → dst
    for (int y = 0; y < height; ++y) {
        int ya = (y > 0) ? y - 1 : 1;
        int yb = (y < height - 1) ? y + 1 : height - 2;
        for (int x = 0; x < width; ++x) {
            dst[y * width + x] = 0.25f * tmp[ya * width + x]
                               + 0.50f * tmp[y * width + x]
                               + 0.25f * tmp[yb * width + x];
        }
    }
}

// ── Public API ───────────────────────────────────────────────────────

MonoImage bayer_to_mono_residual(const ProcessingBuffer& buf,
                                  const ResidualFusionParams& params)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t npix = static_cast<size_t>(W) * H;

    // ── Pass 1: Compute direct and adaptive ──

    MonoImage direct = bayer_to_mono(buf, /*strength=*/0.0f);
    MonoImage adaptive = bayer_to_mono_adaptive(buf, params.adaptive);

    // ── Colour-strength alpha map ──

    std::vector<float> alpha(npix);
    detail::compute_alpha_map(buf, alpha.data(),
                              params.adaptive.lo_threshold,
                              params.adaptive.hi_threshold,
                              params.adaptive.epsilon,
                              params.adaptive.noise_aware);

    // ── Pass 2: Residual decomposition and injection ──

    // Compute residual.  Reuse direct.data as the 'smooth' buffer.
    std::vector<float>& smooth = direct.data;
    for (size_t i = 0; i < npix; ++i)
        smooth[i] -= adaptive.data[i];
    // smooth now holds the residual

    std::vector<float> blurred(npix);
    std::vector<float> tmp(npix);
    std::vector<float> scale1;  // saved for separate treatment

    // Accumulator for scales 2+ (starts at 0)
    std::vector<float> recovered(npix, 0.0f);

    // Clamp num_scales and auto-reduce for small images
    int num_scales = std::clamp(params.num_scales, 2, 5);
    {
        int max_reach = 2 * (1 << (num_scales - 1));
        int min_dim = std::min(W, H);
        while (num_scales > 2 && max_reach >= min_dim / 2) {
            --num_scales;
            max_reach = 2 * (1 << (num_scales - 1));
        }
    }

    for (int j = 1; j <= num_scales; ++j) {
        int spacing = 1 << (j - 1);

        detail::atrous_blur(smooth.data(), blurred.data(), tmp.data(),
                            W, H, spacing);

        if (j == 1) {
            // Save scale 1 for separate treatment
            scale1.resize(npix);
            for (size_t i = 0; i < npix; ++i)
                scale1[i] = smooth[i] - blurred[i];
        } else {
            // Scales 2+: accumulate directly into recovered (lossless)
            for (size_t i = 0; i < npix; ++i)
                recovered[i] += smooth[i] - blurred[i];
        }

        std::swap(smooth, blurred);
    }

    // Add lowpass residual (always lossless)
    for (size_t i = 0; i < npix; ++i)
        recovered[i] += smooth[i];

    // ── Treat scale 1: notch filter + alpha modulation ──

    float s1_str = std::clamp(params.scale1_strength, 0.0f, 1.0f);

    if (s1_str > 0.0f) {
        // Notch filter scale 1: removes Nyquist-frequency grid artifact
        std::vector<float> notched(npix);
        notch_filter_3tap(scale1.data(), notched.data(), tmp.data(), W, H);

        // Spatially-adaptive blend: neutral → raw scale1, coloured → notched
        for (size_t i = 0; i < npix; ++i) {
            float s1 = (1.0f - alpha[i]) * scale1[i] + alpha[i] * notched[i];
            recovered[i] += s1_str * s1;
        }
    }

    // ── Reconstruct ──

    MonoImage out;
    out.width = W;
    out.height = H;
    out.white_level = adaptive.white_level;
    out.data = std::move(adaptive.data);

    float strength = params.strength;
    for (size_t i = 0; i < npix; ++i) {
        out.data[i] += strength * recovered[i];
        out.data[i] = std::clamp(out.data[i], 0.0f, out.white_level);
    }

    return out;
}

} // namespace raw_mono
