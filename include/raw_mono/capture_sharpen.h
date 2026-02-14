#ifndef RAW_MONO_CAPTURE_SHARPEN_H
#define RAW_MONO_CAPTURE_SHARPEN_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct CaptureSharpParams {
    float sigma      = 0.7f;   // Gaussian PSF sigma (pixels)
    int   iterations = 15;     // RL iterations
    float damping    = 0.0f;   // 0 = full deconv, 1 = no change
};

// Richardson-Lucy deconvolution. No-op when sigma <= 0 or iterations <= 0.
void capture_sharpen(MonoImage& img, const CaptureSharpParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_CAPTURE_SHARPEN_H
