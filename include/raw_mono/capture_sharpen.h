#ifndef RAW_MONO_CAPTURE_SHARPEN_H
#define RAW_MONO_CAPTURE_SHARPEN_H

#include "raw_mono/progress.h"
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

    // Noise-adaptive mask: each iteration's correction is scaled by
    // detail_mask() of the input (pixel_sharpen.h), so areas with no detail
    // beyond noise are left alone.  Off only in tests on noise-free images.
    bool  noise_mask      = true;
};

// Richardson-Lucy deconvolution. No-op when sigma <= 0 or iterations <= 0.
void capture_sharpen(MonoImage& img, const CaptureSharpParams& params = {},
                     const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_CAPTURE_SHARPEN_H
