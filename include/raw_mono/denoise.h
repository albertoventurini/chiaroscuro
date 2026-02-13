#ifndef RAW_MONO_DENOISE_H
#define RAW_MONO_DENOISE_H

#include "raw_mono/bayer_to_mono.h"   // MonoImage, NoiseAwareParams
#include "raw_mono/noise_profile.h"   // NoiseCoeffs

namespace raw_mono {

struct DenoiseParams {
    float sigma = 0.0f;           // 0 = auto-estimate
    float strength = 1.0f;        // scales sigma (0 = no-op, 1 = full)
    const NoiseCoeffs* noise_coeffs = nullptr;  // from noise profile
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
    int pstep = 3;                // patch step (3 = quality, 4 = faster)
};

// Denoise a monochrome image using BM3D (Block-Matching and 3D Filtering).
//
// Two-stage algorithm:
//   Stage 1: hard thresholding with DCT-II (produces basic estimate)
//   Stage 2: Wiener filtering with Bior-1.5 guided by basic estimate
//
// Sigma estimation (in priority order):
//   1. Explicit: params.sigma > 0
//   2. From noise profile: if params.noise_coeffs provided, derive sigma
//      from per-channel (a,b) coefficients at the image's median signal level
//   3. Donoho MAD: finest-scale wavelet detail coefficient median absolute
//      deviation, sigma = MAD / 0.6745
//
// If strength == 0, returns a copy of the input (no-op).
// If strength < 1, sigma is scaled by strength before processing.
MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_DENOISE_H
