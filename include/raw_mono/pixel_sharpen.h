#ifndef RAW_MONO_PIXEL_SHARPEN_H
#define RAW_MONO_PIXEL_SHARPEN_H

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"

#include <vector>

namespace raw_mono {

// Default amount (see DEVLOG 2026-12-20).  With the detail mask, flat-area
// noise is essentially unchanged at any amount; 0.3 boosts the finest detail
// by ~1.45-1.6x, crisp without making grass and foliage gritty.
inline constexpr float PIXEL_SHARPEN_DEFAULT = 0.3f;
// Above ~0.5 the overshoot limit dominates and fine texture turns to
// near-binary specks (DEVLOG 2026-12-21).
inline constexpr float PIXEL_SHARPEN_MAX     = 0.5f;

// The noise of a linear mono image, as the detail mask needs it: variance
// a*Y + b, and the RMS of the pixel-scale high-pass in flat blocks of the
// variance-stabilised image.
struct DetailNoise {
    float a = 0.0f, b = 0.0f, sigma = 0.0f;
    bool valid() const { return sigma > 0.0f; }
};

// Measure it.  Not valid() when no estimate is possible (image under 64 px,
// no usable flat blocks).
// Reports progress but does not stop on a cancel request.
DetailNoise estimate_detail_noise(const MonoImage& img,
                                  const Progress& progress = {});

// Detail mask in [0,1] for linear mono data: 0 where the pixel-scale
// high-pass energy (5x5 mean, in the variance-stabilised image) is no more
// than the image's own noise, measured in flat blocks; 1 at 3x the noise
// energy or more.  Shared by pixel sharpen, capture sharpen, Structure and
// Clarity.  Empty when the noise is not valid(); callers then treat every
// pixel as detail.  usm_base.comp is the GPU twin of the two-argument form.
std::vector<float> detail_mask(const MonoImage& img, const DetailNoise& noise);
std::vector<float> detail_mask(const MonoImage& img);

// Pixel-scale sharpening of linear mono data with a 3x3 kernel:
//   out = (x - k * mean8(x)) / (1 - k)
// where mean8 is the mean of the 8 neighbours. The kernel sums to 1, so flat
// areas keep their brightness; the boost rises from 1 at DC to
// (1 + k) / (1 - k) at the Nyquist checkerboard. Borders mirror.
//
// Noise-adaptive: the boost is scaled per pixel by a detail mask that is 0
// where the local high-pass energy is no more than the image's own noise
// (estimated from the image) and 1 on clear detail.  Results beyond the 3x3
// min/max are softly limited to at most 25% past it, so dark detail against
// bright areas is not crushed and edges do not ring.  Output is >= 0.
//
// No-op when amount <= 0; amount is clamped to PIXEL_SHARPEN_MAX.  If
// mask_out is non-null it receives the detail mask (all 1 when the noise
// could not be estimated), for the preview's debug view.
void pixel_sharpen(MonoImage& img, float amount,
                   std::vector<float>* mask_out = nullptr,
                   const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_PIXEL_SHARPEN_H
