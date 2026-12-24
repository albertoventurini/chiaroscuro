#ifndef RAW_MONO_BM3D_STAGE1_H
#define RAW_MONO_BM3D_STAGE1_H

#include "raw_mono/progress.h"

namespace raw_mono {
namespace bm3d_impl {

// BM3D Stage 1: Hard thresholding.
// Block matching on the noisy image, DCT-II for 2D transform.
// Produces a "basic estimate" used to guide Stage 2.
//
// Parameters:
//   noisy    — input image (width x height, row-major)
//   basic    — output basic estimate (same size, caller-allocated)
//   width    — image width
//   height   — image height
//   sigma    — noise standard deviation (same units as pixel values)
//   pstep    — reference patch step (3 = standard, 4 = faster)
void bm3d_stage1(const float* noisy, float* basic,
                  int width, int height, float sigma, int pstep = 3,
                  const Progress& progress = {});

} // namespace bm3d_impl
} // namespace raw_mono

#endif // RAW_MONO_BM3D_STAGE1_H
