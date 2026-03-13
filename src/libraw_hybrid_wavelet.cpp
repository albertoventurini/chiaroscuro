#include "raw_mono/libraw_hybrid_wavelet.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "raw_mono/demosaic_common.h"
#include "raw_mono/libraw_desat.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"
#include "wavelet_utils.h"

namespace raw_mono {
namespace {

MonoImage hybrid_wavelet_from_rgb(const DemosaicRgbImage& rgb,
                                         const ProcessingBuffer& buf,
                                         const HybridWaveletParams& params,
                                         const float* filter_weights,
                                         MonoImage* neutral_out = nullptr)
{
    // 1. Direct readout (no anti-grid — we want the raw sensor signal)
    auto direct = bayer_to_mono(buf, /*strength=*/0.0f);

    // 2. Desaturate demosaiced RGB — always Rec.709 (neutral, clean)
    auto ref = desaturate_rgb(rgb);

    // 3. Verify dimensions match
    assert(direct.width == ref.width);
    assert(direct.height == ref.height);

    const int W = direct.width;
    const int H = direct.height;
    const size_t N = static_cast<size_t>(W) * H;

    const float inv_direct_wl = 1.0f / direct.white_level;
    const float inv_ref_wl  = 1.0f / ref.white_level;

    // 4. Normalise and compute diff = direct_norm - ref_norm
    //    Both are neutral/unfiltered, so the diff is small and captures only
    //    genuine detail that the demosaic ref lost during interpolation.
    //    Reuse direct.data as the diff/smooth buffer.
    std::vector<float>& smooth = direct.data;
    for (size_t i = 0; i < N; ++i)
        smooth[i] = smooth[i] * inv_direct_wl - ref.data[i] * inv_ref_wl;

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

    // 8. Reconstruct: result = (ref_norm + strength * recovered) * wl
    const float wl = direct.white_level;
    const float strength = params.strength;

    MonoImage result;
    result.width  = W;
    result.height = H;
    result.white_level = wl;
    result.data.resize(N);

    for (size_t i = 0; i < N; ++i) {
        float val = (ref.data[i] * inv_ref_wl + strength * recovered[i]) * wl;
        result.data[i] = std::clamp(val, 0.0f, wl);
    }

    // 9. Save neutral (pre-filter) result if requested.
    if (neutral_out)
        *neutral_out = result;

    // 10. Apply colour filter as a guided-filter-smoothed gain map.
    if (filter_weights) {
        apply_direct_gain_map(result, rgb, filter_weights);
    }

    return result;
}

} // anonymous namespace

MonoImage libraw_hybrid_wavelet(const char* raw_path,
                               const ProcessingBuffer& buf,
                               const HybridWaveletParams& params,
                               const float* filter_weights,
                               DemosaicRgbImage* rgb_out,
                               MonoImage* neutral_out)
{
    auto result = libraw_demosaic(raw_path, /*preserve_orientation=*/true);
    if (rgb_out)
        *rgb_out = result.rgb;
    return hybrid_wavelet_from_rgb(result.rgb, buf, params, filter_weights, neutral_out);
}

} // namespace raw_mono
