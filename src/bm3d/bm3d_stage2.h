#ifndef RAW_MONO_BM3D_STAGE2_H
#define RAW_MONO_BM3D_STAGE2_H

#include "raw_mono/progress.h"

namespace raw_mono {
namespace bm3d_impl {

// BM3D Stage 2: Wiener filtering.
// Block matching on the basic estimate, patches extracted from noisy image.
// Uses Bior-1.5 for 2D transform (per IPOL reference).
//
// Parameters:
//   noisy    — original noisy image
//   basic    — basic estimate from Stage 1
//   output   — final denoised output (caller-allocated)
//   width    — image width
//   height   — image height
//   sigma    — noise standard deviation
//   pstep    — reference patch step (3 = standard)
void bm3d_stage2(const float* noisy, const float* basic, float* output,
                  int width, int height, float sigma, int pstep = 3,
                  const Progress& progress = {});

} // namespace bm3d_impl
} // namespace raw_mono

#endif // RAW_MONO_BM3D_STAGE2_H
