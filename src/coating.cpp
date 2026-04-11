#include "raw_mono/coating.h"
#include "raw_mono/gaussian_blur.h"
#include "xoshiro256.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

std::vector<float> generate_coating_map(int w, int h, const CoatingParams& params,
                                        uint64_t image_seed)
{
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return {};

    // Deterministic seed: use params.seed if set, else image_seed.
    // Offset from grain seed space so coating and grain don't correlate.
    uint64_t seed = params.seed > 0
        ? static_cast<uint64_t>(params.seed) : image_seed;
    if (seed == 0) seed = 42;
    seed ^= 0xA3C5E7091B2D4F6BULL;  // decorrelate from grain

    // 1. Generate white Gaussian noise
    Xoshiro256 rng(seed);
    std::vector<float> noise(n);
    for (size_t i = 0; i < n; ++i)
        noise[i] = rng.next_gaussian();

    // 2. Heavy blur for low-frequency spatial variation.
    //    gaussian_blur uses O(1) iterated box blur for sigma >= 3.0,
    //    so sigma=200-500 is efficient.
    float sigma = std::max(params.scale, 3.0f);
    {
        std::vector<float> blurred(n);
        gaussian_blur(noise.data(), blurred.data(), w, h, sigma);
        noise = std::move(blurred);
    }

    // 3. Normalize variance to 1.0 after blur
    {
        double sum_sq = 0.0;
        for (size_t i = 0; i < n; ++i)
            sum_sq += static_cast<double>(noise[i]) * noise[i];
        float stddev = static_cast<float>(std::sqrt(sum_sq / n));
        if (stddev > 1e-8f) {
            float inv_stddev = 1.0f / stddev;
            for (size_t i = 0; i < n; ++i)
                noise[i] *= inv_stddev;
        }
    }

    return noise;
}

void apply_coating(MonoImage& img, const CoatingParams& params,
                   uint64_t image_seed)
{
    if (params.amount <= 0.0f)
        return;

    const int w = img.width;
    const int h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return;

    auto noise = generate_coating_map(w, h, params, image_seed);

    // Apply as multiplicative density modulation.
    // Multiplicative is physically correct: coating thickness affects
    // optical density proportionally, so darker areas get more absolute
    // change than lighter areas.
    // Scale so amount=1.0 produces stddev ~0.08 in density variation
    // (~20/255 in 8-bit), clearly visible but not destructive.
    constexpr float COATING_SCALE = 0.08f;
    const float strength = params.amount * COATING_SCALE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n); ++i) {
        float v = img.data[i];
        v *= 1.0f + strength * noise[i];
        img.data[i] = std::clamp(v, 0.0f, 1.0f);
    }
}

} // namespace raw_mono
