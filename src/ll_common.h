#pragma once

#include "raw_mono/local_laplacian.h"
#include "raw_mono/zones.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {
namespace ll_detail {

// The curve that changes detail.  A difference d from the reference tone is
// multiplied by 1 + boost * exp(-d^2 / (2 sigma^2)): small differences by
// 1 + boost, larger ones less and less, edges well above sigma not at all.
//
// The limit matters.  A power curve, as in the first local Laplacian papers,
// multiplies a difference more the smaller it is, without end.  It turned noise
// and faint gradients into specks and contour lines (Bug 25).  This curve is
// also smooth, so 30 reference tones follow it to 0.1 L*.
//
// For boost from -1 to 2.24 (exp(1.5) / 2) the curve never falls, so tones
// never swap their order.
inline float remap(float x, float ref, float sigma, float boost)
{
    const float d = x - ref;
    return x + boost * d * std::exp(-0.5f * d * d / (sigma * sigma));
}

// The zoned filters work on lightness, L* scaled to 0..1, not on linear light.
// The filter compares differences with one threshold (sigma_r) and changes them
// by an amount that depends only on their size, so equal differences must be
// equal steps to the eye.  In linear light they are not: the same step is up to
// 23 times more visible near black than near white, so darks were pushed until
// they hit black, while lights hardly changed.
inline float lightness_from_linear(float y) { return 0.1f * zone_from_linear(y); }
inline float linear_from_lightness(float l) { return linear_from_zone(10.0f * l); }

// Boost at a lightness (0..1): the sliders, with the group weights of zones.h.
// The slider is the boost itself: +1 doubles the contrast of small detail, -1
// removes it.
inline float zoned_boost(const ZonedAlpha& alpha, float lightness)
{
    float w[NUM_ZONE_GROUPS];
    zone_group_weights(10.0f * lightness, w);
    float slider = alpha.global;
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        slider += alpha.zones[g] * w[g];
    return std::clamp(slider, -1.0f, 1.0f);
}

} // namespace ll_detail
} // namespace raw_mono
