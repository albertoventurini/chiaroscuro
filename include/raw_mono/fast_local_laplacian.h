#ifndef RAW_MONO_FAST_LOCAL_LAPLACIAN_H
#define RAW_MONO_FAST_LOCAL_LAPLACIAN_H

#include "raw_mono/local_laplacian.h"  // LocalLaplacianParams, ZonedAlpha, MonoImage

namespace raw_mono {

// Fast Local Laplacian enhancement (Aubry et al. 2014 algorithm).
// Same semantics as local_laplacian_enhance() but remaps at each pyramid
// level's resolution instead of full resolution, giving ~O(N) instead of
// O(S * N * log N).
void fast_local_laplacian_enhance(MonoImage& img,
                                   const LocalLaplacianParams& params = {});

// Fast zoned variant.
// Same semantics as apply_local_laplacian_zoned().
void fast_local_laplacian_zoned(MonoImage& img,
                                 const ZonedAlpha& alpha,
                                 int level_begin, int level_end,
                                 float sigma_r = ZONED_SIGMA_R,
                                 int num_samples = 30);

} // namespace raw_mono
#endif
