#pragma once

#include "raw_mono/local_laplacian.h"
#include "raw_mono/presets.h"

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

// Compute effective slider value at a given intensity from ZonedAlpha.
// Uses the same raised-cosine zone weighting as structure.
inline float compute_zoned_slider(const ZonedAlpha& alpha, float intensity)
{
    float slider = alpha.global;
    constexpr float pi = 3.14159265358979f;
    for (int z = 0; z < 4; ++z) {
        if (alpha.zones[z] == 0.0f) continue;
        float dist = std::abs(intensity - structure_zone_centres[z])
                   / structure_zone_half_width;
        if (dist < 1.0f)
            slider += alpha.zones[z] * 0.5f * (1.0f + std::cos(pi * dist));
    }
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
