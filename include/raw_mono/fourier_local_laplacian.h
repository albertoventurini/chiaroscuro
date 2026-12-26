#ifndef RAW_MONO_FOURIER_LOCAL_LAPLACIAN_H
#define RAW_MONO_FOURIER_LOCAL_LAPLACIAN_H

#include "raw_mono/local_laplacian.h"
#include <vector>

namespace raw_mono {

// Gaussian Fourier Pyramid Local Laplacian filter (Sumiya et al. 2022).
// Uses Fourier series approximation of a Gaussian-derivative remap function.
// Different visual character from the power-curve remap used by the naive
// and FLLF implementations, but avoids the FLLF commutation error because
// cos/sin pyramids are independent of the remap parameters.
//
// The num_samples parameter in LocalLaplacianParams controls the Fourier
// order K (clamped to [2, 12]). Default 6 gives good quality.
void fourier_local_laplacian_enhance(MonoImage& img,
                                      const LocalLaplacianParams& params = {});

void fourier_local_laplacian_zoned(MonoImage& img,
                                    const ZonedAlpha& alpha,
                                    int level_begin, int level_end,
                                    float sigma_r = ZONED_SIGMA_R,
                                    int fourier_order = 6);

// Fused variant: applies two zoned passes (fine details + local contrast)
// in a single pyramid build, sharing Gaussian/Laplacian/cos/sin pyramids.
// ~2x faster than calling fourier_local_laplacian_zoned twice.
void fourier_local_laplacian_zoned_fused(
    MonoImage& img,
    const ZonedAlpha& alpha_a, int a_begin, int a_end,
    const ZonedAlpha& alpha_b, int b_begin, int b_end,
    float sigma_r = ZONED_SIGMA_R, int fourier_order = 6);

// Compute Fourier sine coefficients for the Gaussian-derivative remap.
// Used internally and by the GPU LLF dispatch.
void compute_fourier_coefficients(float sigma, int K,
                                   std::vector<float>& c_k,
                                   std::vector<float>& omega_k);

} // namespace raw_mono
#endif
