#include "raw_mono/amaze_hybrid.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "raw_mono/amaze_desat.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"
#include "wavelet_utils.h"

namespace raw_mono {

MonoImage amaze_hybrid(const char* raw_path,
                       const ProcessingBuffer& buf,
                       const AmazeHybridParams& params,
                       std::vector<float>* gain_map_out)
{
    // 1. Direct readout (no anti-grid — we want the raw sensor signal)
    auto direct = bayer_to_mono(buf, /*strength=*/0.0f);

    // 2. AMaZE path — with optional gain map
    std::vector<float> gain_map;
    MonoImage amaze;

    if (params.channel_weights) {
        // Gain map mode: demosaic to RGB, compute gain map, then desaturate.
        auto rgb = amaze_demosaic(raw_path, /*preserve_orientation=*/true);
        gain_map = compute_colour_gain_map(rgb, params.channel_weights);
        amaze = amaze_desaturate_rgb(rgb);  // Rec.709; rgb freed after this
    } else {
        amaze = amaze_desaturate(raw_path, /*preserve_orientation=*/true);
    }

    // 3. Verify dimensions match
    assert(direct.width == amaze.width);
    assert(direct.height == amaze.height);

    const int W = direct.width;
    const int H = direct.height;
    const size_t N = static_cast<size_t>(W) * H;

    const float inv_direct_wl = 1.0f / direct.white_level;
    const float inv_amaze_wl  = 1.0f / amaze.white_level;

    // 4. Normalise and compute diff = direct_norm - amaze_norm
    std::vector<float> diff(N);
    for (size_t i = 0; i < N; ++i)
        diff[i] = direct.data[i] * inv_direct_wl - amaze.data[i] * inv_amaze_wl;

    // 5. Notch-filter the diff: [1/4, 1/2, 1/4] separable lowpass.
    //    H(0) = 1 (passes DC / genuine detail), H(pi) = 0 (zeros CB component).
    std::vector<float> smoothed(N);
    std::vector<float> tmp(N);
    detail::notch_filter_3tap(diff.data(), smoothed.data(), tmp.data(), W, H);

    // 6. Reconstruct: result = (amaze_norm + smoothed_diff) * direct.white_level
    //    Clamp to [0, direct.white_level].
    MonoImage result;
    result.width  = W;
    result.height = H;
    result.white_level = direct.white_level;
    result.data.resize(N);

    const float wl = direct.white_level;
    for (size_t i = 0; i < N; ++i) {
        float val = (amaze.data[i] * inv_amaze_wl + smoothed[i]) * wl;
        result.data[i] = std::clamp(val, 0.0f, wl);
    }

    // 7. Apply or export gain map
    if (!gain_map.empty()) {
        if (gain_map_out) {
            *gain_map_out = std::move(gain_map);
        } else {
            for (size_t i = 0; i < N; ++i) {
                result.data[i] *= gain_map[i];
                result.data[i] = std::clamp(result.data[i], 0.0f, wl);
            }
        }
    }

    return result;
}

} // namespace raw_mono
