#include "raw_mono/native_hybrid_wavelet.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/native_demosaic.h"
#include "raw_mono/pipeline.h"
#include "wavelet_utils.h"

namespace raw_mono {

MonoImage native_hybrid_wavelet(const ProcessingBuffer& buf,
                                const NativeDemosaicParams& native_params,
                                const HybridWaveletParams& wavelet_params)
{
    // 1. Direct readout (no anti-grid — raw sensor signal)
    auto direct = bayer_to_mono(buf, /*strength=*/0.0f);

    // 2. Native demosaic (clean reference)
    auto native = bayer_to_mono_native(buf, native_params);

    // 3. Verify dimensions match
    assert(direct.width == native.width);
    assert(direct.height == native.height);

    const int W = direct.width;
    const int H = direct.height;
    const size_t N = static_cast<size_t>(W) * H;
    const float wl = direct.white_level;
    const float inv_wl = 1.0f / wl;

    // 4. Compute diff = (direct - native) / white_level
    //    Both share the same white_level — no cross-normalisation needed.
    //    Reuse direct.data as the diff/smooth buffer.
    std::vector<float>& smooth = direct.data;
    for (size_t i = 0; i < N; ++i)
        smooth[i] = (smooth[i] - native.data[i]) * inv_wl;

    // 5. Compute alpha map from buf (colour-strength)
    std::vector<float> alpha(N);
    detail::compute_alpha_map(buf, alpha.data(),
                              wavelet_params.lo_threshold,
                              wavelet_params.hi_threshold,
                              wavelet_params.epsilon,
                              wavelet_params.noise_aware);

    // 6. Wavelet decomposition of diff
    std::vector<float> blurred(N);
    std::vector<float> tmp(N);
    std::vector<float> scale1;
    std::vector<float> recovered(N, 0.0f);

    // Clamp num_scales and auto-reduce for small images
    int num_scales = std::clamp(wavelet_params.num_scales, 2, 5);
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
    float s1_str = std::clamp(wavelet_params.scale1_strength, 0.0f, 1.0f);

    if (s1_str > 0.0f) {
        std::vector<float> notched(N);
        detail::notch_filter_3tap(scale1.data(), notched.data(), tmp.data(), W, H);

        // Spatially-adaptive blend: neutral → raw scale1, coloured → notched
        for (size_t i = 0; i < N; ++i) {
            float s1 = (1.0f - alpha[i]) * scale1[i] + alpha[i] * notched[i];
            recovered[i] += s1_str * s1;
        }
    }

    // 8. Reconstruct: result = native + strength * recovered * wl
    const float strength = wavelet_params.strength;

    MonoImage result;
    result.width  = W;
    result.height = H;
    result.white_level = wl;
    result.data.resize(N);

    for (size_t i = 0; i < N; ++i) {
        float val = native.data[i] + strength * recovered[i] * wl;
        result.data[i] = std::clamp(val, 0.0f, wl);
    }

    return result;
}

} // namespace raw_mono
