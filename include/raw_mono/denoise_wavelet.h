#ifndef RAW_MONO_DENOISE_WAVELET_H
#define RAW_MONO_DENOISE_WAVELET_H

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/noise_profile.h"

namespace raw_mono {

// How noise is assumed to fall from one wavelet layer to the next, for the
// thresholds and the edge-aware blur.
enum class LayerNoise {
    demosaiced_mono,  // measured on demosaiced luminance
    slow_decay        // 0.8535 per layer: removes much more at coarse scales
};

struct WaveletDenoiseParams {
    int num_scales = 0;       // 0 = auto (from image dimensions)
    float strength = 1.0f;    // scales sigma
    bool edge_aware = true;   // edge-aware (bilateral) à trous decomposition
    LayerNoise layer_noise = LayerNoise::demosaiced_mono;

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
//      the noise measured per layer, wavelet_layer_noise())
//   3. BayesShrink: compute Bayes-optimal soft threshold per scale
//      (per-pixel when noise profile available, per-scale otherwise)
//   4. Reconstruct from thresholded details + lowpass residual
//
// sigma: noise standard deviation of the finest layer in image units, as
//        estimate_sigma_mad() measures it.  With a noise profile: that of the image, and it only sets
//        the edge-aware range.
//        Must be > 0 (caller is responsible for estimation).
MonoImage denoise_wavelet(const MonoImage& input, float sigma,
                          const WaveletDenoiseParams& params = {},
                          const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_DENOISE_WAVELET_H
