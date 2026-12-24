#ifndef RAW_MONO_DENOISE_NLM_H
#define RAW_MONO_DENOISE_NLM_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/noise_profile.h"
#include "raw_mono/progress.h"

namespace raw_mono {

struct NlmDenoiseParams {
    int patch_radius  = 3;    // patch half-size (full patch = 2*r+1)
    int search_radius = 10;   // search window half-size
    float strength    = 1.0f; // scales the profile's per-pixel sigma

    // Signal-dependent noise (optional).
    // When noise_coeffs != nullptr, the filtering parameter h varies
    // per pixel based on the local signal level.
    const NoiseCoeffs* noise_coeffs = nullptr;
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
};

// Denoise a monochrome image using Non-Local Means with integral image
// acceleration.
//
// Algorithm:
//   For each offset in the search window, compute patch distances using
//   integral images (O(1) per pixel per offset). Weight pixels by
//   Gaussian similarity of patch distances. Central pixel always gets
//   maximum weight (1.0).
//
// When noise profile is available, h(x) = sigma(x) varies per pixel
// based on local signal level — stronger smoothing in bright areas
// (more shot noise), weaker in shadows (less noise, preserve detail).
//
// Complexity: O(N * S^2) where S = search diameter, independent of
// patch size thanks to integral images.
//
// sigma: estimated noise standard deviation in image units.
//        Must be > 0 (caller is responsible for estimation).
//        Used as is (strength included) when no noise profile is available.
MonoImage denoise_nlm(const MonoImage& input, float sigma,
                      const NlmDenoiseParams& params = {},
                      const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_DENOISE_NLM_H
