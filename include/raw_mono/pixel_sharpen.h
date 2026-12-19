#ifndef RAW_MONO_PIXEL_SHARPEN_H
#define RAW_MONO_PIXEL_SHARPEN_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Default amount: matches the frequency response of the legacy native
// demosaicer's crosstalk step when applied after RCD (see DEVLOG 2026-12-19).
inline constexpr float PIXEL_SHARPEN_DEFAULT = 0.14f;
inline constexpr float PIXEL_SHARPEN_MAX     = 0.4f;

// Pixel-scale sharpening of linear mono data with a 3x3 kernel:
//   out = (x - k * mean8(x)) / (1 - k)
// where mean8 is the mean of the 8 neighbours. The kernel sums to 1, so flat
// areas keep their brightness; the boost rises from 1 at DC to
// (1 + k) / (1 - k) at the Nyquist checkerboard. Borders mirror.
// Results are clamped at 0. No-op when amount <= 0; amount is clamped to
// PIXEL_SHARPEN_MAX.
void pixel_sharpen(MonoImage& img, float amount);

} // namespace raw_mono

#endif // RAW_MONO_PIXEL_SHARPEN_H
