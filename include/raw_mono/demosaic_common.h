#ifndef RAW_MONO_DEMOSAIC_COMMON_H
#define RAW_MONO_DEMOSAIC_COMMON_H

#include <atomic>
#include <cstdint>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/colour_filter.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// Desaturate interleaved float RGB to mono.
// rgb_data: interleaved [R,G,B,...] floats in range [0, white_level].
// channel_weights: {R, G, B} (3 elements), normalised internally so sum=1.
// nullptr = Rec.709 luminance weights.
MonoImage desaturate_float(const float* rgb_data, int width, int height,
                           float white_level,
                           const float* channel_weights = nullptr);

// Desaturate float RGB to mono.
// channel_weights: {R, G, B} (3 elements), normalised internally so sum=1.
// nullptr = Rec.709 luminance weights.
MonoImage desaturate_rgb(const DemosaicRgbImage& rgb,
                         const float* channel_weights = nullptr);

// Denoise demosaiced RGB in-place using wavelet BayesShrink in YCbCr space.
// Converts to YCbCr, denoises all three channels, reconstructs RGB.
// Used to produce clean gain maps for the colour filter — the denoised RGB
// is NOT used for the base mono image (which comes from bayer_to_mono).
void chroma_denoise_rgb(DemosaicRgbImage& rgb, float strength = 1.5f);

// AMaZE demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses clean-room AMaZE operating on the in-memory buffer, so virtual
// colour filters applied in the Bayer domain are visible to the demosaicer.
// Returns DemosaicResult with mono (Rec.709 desaturation) and rgb.
DemosaicResult amaze_demosaic_native(const ProcessingBuffer& buf);

// AHD demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses native AHD operating on the in-memory buffer with CIELab homogeneity.
// cam_xyz is needed for CIELab conversion (may be nullptr for luma-only).
// Returns DemosaicResult with mono (Rec.709 desaturation) and rgb.
DemosaicResult ahd_demosaic_native(const ProcessingBuffer& buf,
                                   const float cam_xyz[4][3]);

// RCD (Ratio Corrected Demosaicing) from ProcessingBuffer.  Port of
// RawTherapee 5.11's RCD, bit-identical to upstream (src/rcd_demosaic.cpp).
// cancel (optional): when set mid-run, returns an empty result.
// Returns DemosaicResult with mono (Rec.709 desaturation) and rgb.
DemosaicResult rcd_demosaic_native(const ProcessingBuffer& buf,
                                   const std::atomic<bool>* cancel = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_DEMOSAIC_COMMON_H
