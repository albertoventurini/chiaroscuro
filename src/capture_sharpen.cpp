#include "raw_mono/capture_sharpen.h"
#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <vector>

namespace raw_mono {

void capture_sharpen(MonoImage& img, const CaptureSharpParams& params)
{
    if (params.sigma <= 0.0f || params.iterations <= 0)
        return;

    const int n = img.width * img.height;
    const float wl = img.white_level;
    constexpr float eps = 1e-10f;

    // Scratch buffers
    std::vector<float> blurred(n);
    std::vector<float> ratio(n);

    // estimate = observed (initial guess = input)
    // We work in-place: img.data IS the estimate.
    // observed is a const copy of the original.
    std::vector<float> observed(img.data.begin(), img.data.end());

    for (int iter = 0; iter < params.iterations; ++iter) {
        // blurred = convolve(estimate, PSF)
        gaussian_blur(img.data.data(), blurred.data(),
                      img.width, img.height, params.sigma);

        // ratio = observed / (blurred + eps)
        for (int i = 0; i < n; ++i)
            ratio[i] = observed[i] / (blurred[i] + eps);

        // correction = convolve(ratio, PSF)  [PSF is symmetric]
        // Reuse blurred[] for correction
        gaussian_blur(ratio.data(), blurred.data(),
                      img.width, img.height, params.sigma);

        // estimate = estimate * correction, clamped to [0, white_level]
        for (int i = 0; i < n; ++i)
            img.data[i] = std::clamp(img.data[i] * blurred[i], 0.0f, wl);
    }

    // Damping: output = (1 - damping) * estimate + damping * observed
    if (params.damping > 0.0f) {
        const float d = std::clamp(params.damping, 0.0f, 1.0f);
        const float w_est = 1.0f - d;
        for (int i = 0; i < n; ++i)
            img.data[i] = std::clamp(w_est * img.data[i] + d * observed[i],
                                     0.0f, wl);
    }
}

} // namespace raw_mono
