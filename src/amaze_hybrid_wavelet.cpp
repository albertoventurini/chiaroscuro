#include "raw_mono/amaze_hybrid_wavelet.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "raw_mono/amaze_desat.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"
#include "wavelet_utils.h"

namespace raw_mono {

MonoImage amaze_hybrid_wavelet_from_rgb(const AmazeRgbImage& rgb,
                                         const ProcessingBuffer& buf,
                                         const HybridWaveletParams& params,
                                         const float* filter_weights)
{
    // 1. Direct readout (no anti-grid — we want the raw sensor signal)
    auto direct = bayer_to_mono(buf, /*strength=*/0.0f);

    // 2. Desaturate AMaZE RGB — always Rec.709 (neutral, clean)
    auto amaze = amaze_desaturate_rgb(rgb);

    // 3. Verify dimensions match
    assert(direct.width == amaze.width);
    assert(direct.height == amaze.height);

    const int W = direct.width;
    const int H = direct.height;
    const size_t N = static_cast<size_t>(W) * H;

    const float inv_direct_wl = 1.0f / direct.white_level;
    const float inv_amaze_wl  = 1.0f / amaze.white_level;

    // 4. Normalise and compute diff = direct_norm - amaze_norm
    //    Both are neutral/unfiltered, so the diff is small and captures only
    //    genuine detail that AMaZE lost during interpolation.
    //    Reuse direct.data as the diff/smooth buffer.
    std::vector<float>& smooth = direct.data;
    for (size_t i = 0; i < N; ++i)
        smooth[i] = smooth[i] * inv_direct_wl - amaze.data[i] * inv_amaze_wl;

    // 5. Compute alpha map from buf (colour-strength)
    std::vector<float> alpha(N);
    detail::compute_alpha_map(buf, alpha.data(),
                              params.lo_threshold,
                              params.hi_threshold,
                              params.epsilon,
                              params.noise_aware);

    // 6. Wavelet decomposition of diff
    std::vector<float> blurred(N);
    std::vector<float> tmp(N);
    std::vector<float> scale1;
    std::vector<float> recovered(N, 0.0f);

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
            scale1.resize(N);
            for (size_t i = 0; i < N; ++i)
                scale1[i] = smooth[i] - blurred[i];
        } else {
            // Scales 2+: accumulate directly into recovered
            for (size_t i = 0; i < N; ++i)
                recovered[i] += smooth[i] - blurred[i];
        }

        std::swap(smooth, blurred);
    }

    // Add lowpass residual
    for (size_t i = 0; i < N; ++i)
        recovered[i] += smooth[i];

    // 7. Treat scale 1: notch filter + alpha-modulated blend
    float s1_str = std::clamp(params.scale1_strength, 0.0f, 1.0f);

    if (s1_str > 0.0f) {
        std::vector<float> notched(N);
        detail::notch_filter_3tap(scale1.data(), notched.data(), tmp.data(), W, H);

        // Spatially-adaptive blend: neutral → raw scale1, coloured → notched
        for (size_t i = 0; i < N; ++i) {
            float s1 = (1.0f - alpha[i]) * scale1[i] + alpha[i] * notched[i];
            recovered[i] += s1_str * s1;
        }
    }

    // 8. Reconstruct: result = (amaze_norm + strength * recovered) * wl
    const float wl = direct.white_level;
    const float strength = params.strength;

    MonoImage result;
    result.width  = W;
    result.height = H;
    result.white_level = wl;
    result.data.resize(N);

    for (size_t i = 0; i < N; ++i) {
        float val = (amaze.data[i] * inv_amaze_wl + strength * recovered[i]) * wl;
        result.data[i] = std::clamp(val, 0.0f, wl);
    }

    // 9. Apply colour filter as a smooth gain map from AMaZE RGB.
    //    The gain map captures per-pixel colour-dependent brightness without
    //    introducing channel noise — it's a smooth spatial adjustment.
    if (filter_weights) {
        auto gain = compute_colour_gain_map(rgb, filter_weights);
        for (size_t i = 0; i < N; ++i)
            result.data[i] = std::clamp(result.data[i] * gain[i], 0.0f, wl);
    }

    return result;
}

MonoImage amaze_hybrid_wavelet(const char* raw_path,
                               const ProcessingBuffer& buf,
                               const HybridWaveletParams& params,
                               const float* filter_weights)
{
    auto rgb = amaze_demosaic(raw_path, /*preserve_orientation=*/true);
    return amaze_hybrid_wavelet_from_rgb(rgb, buf, params, filter_weights);
}

} // namespace raw_mono
