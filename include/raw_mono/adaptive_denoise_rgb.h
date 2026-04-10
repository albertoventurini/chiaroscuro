#ifndef RAW_MONO_ADAPTIVE_DENOISE_RGB_H
#define RAW_MONO_ADAPTIVE_DENOISE_RGB_H

#include "raw_mono/demosaic_common.h"
#include "raw_mono/presets.h"

namespace raw_mono {

// Structure-adaptive wavelet denoise on an RGB image.
//
// Operates in YCbCr space: Y gets structure-adaptive wavelet thresholding
// (less denoising in textured areas, more in shadows), Cb/Cr get uniform
// aggressive denoising. Benefits both the mono output and the colour
// filter gain map.
void adaptive_denoise_rgb(DemosaicRgbImage& rgb,
                          const AdaptiveDenoiseParams& params);

} // namespace raw_mono

#endif // RAW_MONO_ADAPTIVE_DENOISE_RGB_H
