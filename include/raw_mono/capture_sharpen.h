#ifndef RAW_MONO_CAPTURE_SHARPEN_H
#define RAW_MONO_CAPTURE_SHARPEN_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct CaptureSharpParams {
    float sigma      = 0.5f;   // Gaussian PSF sigma (pixels)
    int   iterations = 5;      // RL iterations
    float damping    = 0.0f;   // 0 = full deconv, 1 = no change

    // Convergence monitoring (item 4)
    float convergence = 1e-3f; // relative change threshold for early exit
                               // 0 = disable (always run all iterations)
    bool  verbose     = false; // print convergence info

    // Bilateral edge-aware adjoint (halo suppression)
    float range_sigma     = 0.02f;  // bilateral range sigma as fraction of white_level
                                    // 0 = off (use standard Gaussian adjoint)

    // Noise-aware blend mask (item 5)
    bool  noise_mask      = true;   // enable noise-aware blend mask
    float iso             = 0.0f;   // from EXIF (0 = unknown)
    int   bits_per_sample = 12;     // sensor bit depth (for threshold calc)
};

// Richardson-Lucy deconvolution. No-op when sigma <= 0 or iterations <= 0.
void capture_sharpen(MonoImage& img, const CaptureSharpParams& params = {});

// Per-channel RL capture sharpening on RGB with shared luminance blend mask.
// Computes blend mask from luminance, then sharpens each R/G/B channel
// independently using capture_sharpen() with the shared mask for blending.
// No-op when sigma <= 0 or iterations <= 0.
void capture_sharpen_rgb(DemosaicRgbImage& rgb, const CaptureSharpParams& params = {});

} // namespace raw_mono

#endif // RAW_MONO_CAPTURE_SHARPEN_H
