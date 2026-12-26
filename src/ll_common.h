#pragma once

#include "raw_mono/local_laplacian.h"
#include "raw_mono/zones.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {
namespace ll_detail {

// Detail enhancement remapping function.
// Remaps pixel value x around intensity reference ref:
//   Detail range (|x-ref| <= sigma_r_abs): power-curve compression/expansion
//   Edge range   (|x-ref| >  sigma_r_abs): linear passthrough
inline float remap(float x, float ref, float sigma_r_abs, float alpha)
{
    float delta = x - ref;
    float abs_delta = std::abs(delta);

    if (abs_delta <= sigma_r_abs) {
        // Detail range: enhance
        float frac = abs_delta / sigma_r_abs;
        float enhanced = sigma_r_abs * std::pow(frac, alpha);
        return ref + std::copysign(enhanced, delta);
    } else {
        // Edge range: linear extrapolation beyond sigma_r
        return ref + std::copysign(sigma_r_abs + (abs_delta - sigma_r_abs), delta);
    }
}

// The zoned filters work on lightness, L* scaled to 0..1, not on linear light.
// The filter compares differences with one threshold (sigma_r) and changes them
// by an amount that depends only on their size, so equal differences must be
// equal steps to the eye.  In linear light they are not: the same step is up to
// 23 times more visible near black than near white, so darks were pushed until
// they hit black, while lights hardly changed.
inline float lightness_from_linear(float y) { return 0.1f * zone_from_linear(y); }
inline float linear_from_lightness(float l) { return linear_from_zone(10.0f * l); }

// Effective slider value at a lightness (0..1), with the group weights of
// zones.h.
inline float compute_zoned_slider(const ZonedAlpha& alpha, float lightness)
{
    float w[NUM_ZONE_GROUPS];
    zone_group_weights(10.0f * lightness, w);
    float slider = alpha.global;
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        slider += alpha.zones[g] * w[g];
    return std::clamp(slider, -1.0f, 1.0f);
}

// Map slider value [-1,+1] to Local Laplacian alpha.
// slider 0 -> alpha 1.0 (identity)
// slider +1 -> alpha ~0.354 (strong enhancement)
// slider -1 -> alpha ~2.83 (smoothing)
inline float slider_to_alpha(float slider)
{
    return std::pow(2.0f, -1.5f * slider);
}

} // namespace ll_detail
} // namespace raw_mono
