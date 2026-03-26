#pragma once
#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Apply Lift Whites and/or Deepen Blacks.
// Uses a guided filter to compute a local brightness reference, then
// boosts local highlights (Lift Whites) and/or deepens local shadows
// (Deepen Blacks) relative to that reference.
// Both share a single guided filter pass.
// whites, blacks in [0.0, 1.0]. No-op when both are 0.
void apply_lift_whites_deepen_blacks(MonoImage& img, float whites, float blacks);

} // namespace raw_mono
