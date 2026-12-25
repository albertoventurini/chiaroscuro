#ifndef RAW_MONO_NOISE_ESTIMATE_H
#define RAW_MONO_NOISE_ESTIMATE_H

// Noise estimation from the image itself, shared by adaptive denoise and
// the sharpeners:
//   * a signal-dependent noise model var(Y) = a*Y + b, fitted to the
//     lower envelope of finest-scale detail binned by brightness;
//   * the generalised Anscombe transform (VST) that makes that noise
//     ~unit-variance everywhere;
//   * the σ of any detail band, measured only in blocks that are flat at
//     the finest scale (median over blocks of each block's RMS).
// And for denoise without a noise profile and adaptive denoise:
//   * the same model, measured in blocks chosen for their lack of coarser
//     detail (measure_flat_noise).

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"  // MonoImage
#include "raw_mono/demosaic_common.h" // DemosaicRgbImage

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace raw_mono {
namespace noise {

// Low quantiles of |x| estimate Gaussian σ while ignoring texture, which
// only adds large values.  P(|x| <= 0.3186σ) = 0.25; P(|x| <= 0.1257σ) = 0.10.
constexpr float kQ25ToSigma = 1.0f / 0.31864f;
constexpr float kQ10ToSigma = 1.0f / 0.12566f;

// q-quantile of v (reorders v).  Returns 0 for an empty vector.
float quantile_abs(std::vector<float>& v, float q);
inline float q25_abs(std::vector<float>& v) { return quantile_abs(v, 0.25f); }

// Noise σ of detail bands, measured only where the image is flat.
//
// In a real photo every band beyond the finest is mostly image content
// (gradients, shading, texture), so no statistic over the whole frame —
// global or per block — measures noise there.  Instead, blocks that are
// flat at the finest scale are found once, and every band's σ is taken
// from those blocks only.  After the VST the noise is ~unit everywhere,
// so blocks far below that (clipped or empty regions) are excluded.
struct FlatBlocks {
    static constexpr int kBlock = 64;
    std::vector<std::pair<int, int>> origins;   // top-left of each flat block
};

// `d0` is the finest detail band (spacing 1) of the VST image.
FlatBlocks find_flat_blocks(const float* d0, int w, int h);

// Noise σ of a detail band: median over the flat blocks of each block's
// RMS; robust lower-quartile estimate over the whole frame if there are
// no flat blocks.
float band_sigma(const float* d, int w, int h, const FlatBlocks& fb);

struct NoiseModel {
    float a = 0.0f;   // pixel noise variance = a*Y + b
    float b = 0.0f;
    bool valid() const { return a > 0.0f || b > 0.0f; }
};

// Fit var = a*Y + b from finest-scale wavelet detail binned by local mean.
// `wl` is the white level of y_img.
NoiseModel fit_noise_model(const float* y_img, int w, int h, float wl);

// What measure_flat_noise() finds: the noise model, and how coarse the noise is.
struct FlatNoise : NoiseModel {
    // Noise in the finest wavelet layer over the noise of the difference between
    // horizontal neighbours.  Noise that is correlated over a few pixels (by the
    // demosaic, by resampling) gives a higher number.  0 if not measured.
    float layer_to_diff = 0.0f;
};

// Noise of a demosaiced luminance image: pixel variance = a*Y + b.
//
// Texture shows at several scales; noise is mostly fine.  So at each
// brightness the blocks with the least detail in wavelet layers 2 and 3 are
// taken as flat, and the noise is read from their finest layer.  Selecting on
// other layers than the one measured keeps texture out without preferring
// blocks whose noise happens to be low.  The selection follows M. Colom and
// A. Buades, "Analysis and Extension of the Ponomarenko et al. Method", IPOL 3
// (2013).  A photo without any flat area still reads too high.
//
// Areas clipped at white or black have lost their noise and are skipped.  `rgb`,
// the image `img` was made from, also shows areas where only red or green is
// clipped.
//
// Not valid() when no block is usable (tiny, clipped or synthetic images).
// Reports progress and stops on a cancel request.
FlatNoise measure_flat_noise(const MonoImage& img,
                             const DemosaicRgbImage* rgb = nullptr,
                             const Progress& progress = {});

// Generalised Anscombe transform: var(f(Y)) ≈ 1.
inline float vst_fwd(float y, const NoiseModel& nm)
{
    y = std::max(y, 0.0f);
    if (nm.a <= 0.0f) return y / std::sqrt(nm.b);
    return (2.0f / nm.a) * std::sqrt(nm.a * y + nm.b);
}

// Algebraic inverse.  The asymptotic bias correction is added separately,
// scaled by the denoise weight, so untouched pixels stay exact.
inline float vst_inv(float f, const NoiseModel& nm)
{
    if (nm.a <= 0.0f) return f * std::sqrt(nm.b);
    f = std::max(f, 0.0f);
    float u = 0.5f * nm.a * f;
    return (u * u - nm.b) / nm.a;
}

} // namespace noise
} // namespace raw_mono

#endif // RAW_MONO_NOISE_ESTIMATE_H
