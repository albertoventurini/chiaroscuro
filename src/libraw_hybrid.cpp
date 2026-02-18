#include "raw_mono/libraw_hybrid.h"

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

MonoImage hybrid_from_rgb(const DemosaicRgbImage& rgb,
                                 const ProcessingBuffer& buf,
                                 const HybridParams& params,
                                 const float* filter_weights)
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
    std::vector<float> diff(N);
    for (size_t i = 0; i < N; ++i)
        diff[i] = direct.data[i] * inv_direct_wl - ref.data[i] * inv_ref_wl;

    // 5. Notch-filter the diff: [1/4, 1/2, 1/4] separable lowpass.
    //    H(0) = 1 (passes DC / genuine detail), H(pi) = 0 (zeros CB component).
    std::vector<float> smoothed(N);
    std::vector<float> tmp(N);
    detail::notch_filter_3tap(diff.data(), smoothed.data(), tmp.data(), W, H);

    // 6. Reconstruct: result = (ref_norm + smoothed_diff) * wl
    const float wl = direct.white_level;

    MonoImage result;
    result.width  = W;
    result.height = H;
    result.white_level = wl;
    result.data.resize(N);

    for (size_t i = 0; i < N; ++i) {
        float val = (ref.data[i] * inv_ref_wl + smoothed[i]) * wl;
        result.data[i] = std::clamp(val, 0.0f, wl);
    }

    // 7. Apply colour filter as a smooth gain map from demosaiced RGB.
    if (filter_weights) {
        auto gain = compute_colour_gain_map(rgb, filter_weights);
        for (size_t i = 0; i < N; ++i)
            result.data[i] = std::clamp(result.data[i] * gain[i], 0.0f, wl);
    }

    return result;
}

MonoImage libraw_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const HybridParams& params,
                       const float* filter_weights)
{
    auto rgb = libraw_demosaic(raw_path, /*preserve_orientation=*/true);
    return hybrid_from_rgb(rgb, buf, params, filter_weights);
}

} // namespace raw_mono
