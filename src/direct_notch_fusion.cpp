#include "raw_mono/direct_notch_fusion.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

DemosaicResult bayer_to_mono_direct_notch(const ProcessingBuffer& buf,
                                          const DirectNotchParams& params)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t npix = static_cast<size_t>(W) * H;

    // Step 1: Direct readout (strength=0 → no anti-grid, pure sensor values)
    MonoImage direct = bayer_to_mono(buf, /*strength=*/0.0f).mono;

    // Step 2: Alpha map (colour-strength [0,1])
    std::vector<float> alpha(npix);
    detail::compute_alpha_map(buf, alpha.data(),
                              params.lo_threshold, params.hi_threshold,
                              params.epsilon, params.noise_aware);

    // Step 3: Wavelet decomposition of direct readout
    std::vector<float> smooth(direct.data.begin(), direct.data.end());
    std::vector<float> blurred(npix);
    std::vector<float> tmp(npix);
    std::vector<float> output(npix, 0.0f);

    // Auto-reduce num_scales for small images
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
            // Scale 1: notch filter + alpha modulation
            std::vector<float> detail_1(npix);
            for (size_t i = 0; i < npix; ++i)
                detail_1[i] = smooth[i] - blurred[i];

            std::vector<float> notched(npix);
            detail::notch_filter_3tap(detail_1.data(), notched.data(),
                                      tmp.data(), W, H);

            for (size_t i = 0; i < npix; ++i) {
                float d1 = (1.0f - alpha[i]) * detail_1[i]
                         +         alpha[i]  * notched[i];
                output[i] += d1;
            }
        } else {
            // Scales 2+: inject directly (no grid artifact at these frequencies)
            for (size_t i = 0; i < npix; ++i)
                output[i] += smooth[i] - blurred[i];
        }

        std::swap(smooth, blurred);
    }

    // Add lowpass
    for (size_t i = 0; i < npix; ++i)
        output[i] += smooth[i];

    // Clamp and package result
    MonoImage out;
    out.width = W;
    out.height = H;
    out.white_level = buf.white_level;
    for (size_t i = 0; i < npix; ++i)
        output[i] = std::clamp(output[i], 0.0f, out.white_level);
    out.data = std::move(output);
    return {std::move(out), {}};
}

} // namespace raw_mono
