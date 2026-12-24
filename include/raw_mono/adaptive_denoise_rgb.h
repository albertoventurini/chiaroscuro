#ifndef RAW_MONO_ADAPTIVE_DENOISE_RGB_H
#define RAW_MONO_ADAPTIVE_DENOISE_RGB_H

#include "raw_mono/demosaic_common.h"
#include "raw_mono/presets.h"
#include "raw_mono/progress.h"

#include <vector>

namespace raw_mono {

// Structure-adaptive wavelet denoise on an RGB image.
//
// Measures a signal-dependent noise model in the flat parts of the image (a
// small calm area is enough), variance-stabilises Y, and denoises only where
// local detail energy is indistinguishable from noise (flat areas such as
// sky).  Textured areas, and a margin around them, are left exactly as they
// were when detail_protect = 1.  Chroma is denoised by the same per-pixel weight.
//
// If weight_out is non-null it receives the per-pixel denoise weight
// (0 = untouched, 1 = fully denoised), for the preview's debug view.
void adaptive_denoise_rgb(DemosaicRgbImage& rgb,
                          const AdaptiveDenoiseParams& params,
                          std::vector<float>* weight_out = nullptr,
                          const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_ADAPTIVE_DENOISE_RGB_H
