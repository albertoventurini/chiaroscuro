#ifndef RAW_MONO_DENOISE_WAVELET_H
#define RAW_MONO_DENOISE_WAVELET_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/noise_profile.h"

namespace raw_mono {

struct WaveletDenoiseParams {
    int num_scales = 0;       // 0 = auto (from image dimensions)
    float strength = 1.0f;    // scales sigma
    bool edge_aware = true;   // edge-aware (bilateral) à trous decomposition

    // Signal-dependent noise (optional).
    // When noise_coeffs != nullptr, BayesShrink uses per-pixel thresholds
    // derived from the noise model evaluated at the local signal level.
    const NoiseCoeffs* noise_coeffs = nullptr;
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
};

// Denoise a monochrome image using a-trous wavelet decomposition with
// BayesShrink soft thresholding.
//
// Algorithm:
//   1. Decompose into wavelet scales using B3-spline a-trous convolution
//   2. Estimate noise variance at each scale (from input sigma and
//      known variance propagation of the B3-spline kernel)
//   3. BayesShrink: compute Bayes-optimal soft threshold per scale
//      (per-pixel when noise profile available, per-scale otherwise)
//   4. Reconstruct from thresholded details + lowpass residual
//
// sigma: estimated noise standard deviation in image units.
//        Must be > 0 (caller is responsible for estimation).
MonoImage denoise_wavelet(const MonoImage& input, float sigma,
                          const WaveletDenoiseParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_DENOISE_WAVELET_H
