#ifndef RAW_MONO_DENOISE_H
#define RAW_MONO_DENOISE_H

#include "raw_mono/bayer_to_mono.h"   // MonoImage, NoiseAwareParams
#include "raw_mono/denoise_wavelet.h" // WaveletDenoiseParams
#include "raw_mono/noise_profile.h"   // NoiseCoeffs
#include "raw_mono/progress.h"

namespace raw_mono {

enum class DenoiseMode {
    wavelet,   // A-trous wavelet + BayesShrink (fast, default)
    nlm,       // Non-Local Means with integral images
    bm3d,      // Block-Matching and 3D Filtering (slow, highest quality)
    bm3d_gpu   // GPU-accelerated BM3D via SDL3 compute (falls back to bm3d)
};

struct DenoiseParams {
    DenoiseMode mode = DenoiseMode::wavelet;

    float sigma = 0.0f;           // 0 = auto-estimate
    float strength = 1.0f;        // scales sigma (0 = no-op, 1 = full)
    bool edge_aware = true;       // edge-aware wavelet decomposition
    LayerNoise layer_noise = LayerNoise::demosaiced_mono;  // wavelet only
    const NoiseCoeffs* noise_coeffs = nullptr;  // from noise profile
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
    int pstep = 3;                // BM3D patch step (3 = quality, 4 = faster)

    // NLM-specific parameters
    int nlm_patch = 3;            // NLM patch radius
    int nlm_search = 10;          // NLM search radius
};

// Estimate noise sigma using Donoho MAD estimator on finest wavelet detail.
// sigma = median(|detail|) / 0.6745.  Used by GPU chroma denoise for
// per-channel sigma estimation before uploading to GPU.
float estimate_sigma_mad(const MonoImage& img);

// Estimate noise sigma from the image, using noise profile or MAD fallback.
// Returns sigma in image units (not normalised).
// Priority: 1. params.sigma if > 0, 2. noise profile, 3. MAD estimator.
// MAD reads texture as noise: update_upstream() passes noise measured in flat
// blocks as noise_coeffs, so it reaches 3 only when no block is usable.
// Does NOT apply strength scaling — caller handles that.
float estimate_sigma(const MonoImage& img, const DenoiseParams& params);

// The wavelet backend's settings, as denoise() passes them; also used for its
// GPU twin.
WaveletDenoiseParams wavelet_params(const DenoiseParams& params);

// Top-level denoise dispatch. Calls the appropriate backend based on
// params.mode:
//   - wavelet: a-trous wavelet + BayesShrink
//   - nlm: Non-Local Means with integral images
//   - bm3d: Block-Matching and 3D Filtering
//
// Sigma estimation is shared across all backends.
// If strength == 0, returns a copy of the input (no-op).
MonoImage denoise(const MonoImage& input, const DenoiseParams& params = {},
                  const Progress& progress = {});

// Denoise using BM3D directly (legacy API, still available).
MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params = {},
                       const Progress& progress = {});

// Denoise a DemosaicRgbImage in-place in YCbCr space with uniform strength.
// Converts RGB→YCbCr, denoises all three channels with the same strength
// (uniform thresholding avoids color halos at edges), reconstructs RGB.
// No-op if strength <= 0.
void denoise_rgb(DemosaicRgbImage& rgb, const DenoiseParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_DENOISE_H
