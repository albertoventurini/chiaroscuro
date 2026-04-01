#include "raw_mono/grain.h"
#include "raw_mono/gaussian_blur.h"
#include "xoshiro256.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

void apply_grain(MonoImage& img, const GrainParams& params,
                 uint64_t image_seed)
{
    if (params.amount <= 0.0f)
        return;

    const int w = img.width;
    const int h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return;

    // Deterministic seed: use params.seed if set, else image_seed
    uint64_t seed = params.seed > 0
        ? static_cast<uint64_t>(params.seed) : image_seed;
    if (seed == 0) seed = 42;  // fallback for empty filename

    // 1. Generate white Gaussian noise
    Xoshiro256 rng(seed);
    std::vector<float> noise(n);
    for (size_t i = 0; i < n; ++i)
        noise[i] = rng.next_gaussian();

    // 2. Blur for spatial correlation
    float effective_sigma = params.size * (1.0f - 0.7f * params.roughness);
    if (effective_sigma >= 0.3f) {
        std::vector<float> blurred(n);
        gaussian_blur(noise.data(), blurred.data(), w, h, effective_sigma);
        noise = std::move(blurred);

        // 3. Normalize variance to 1.0 after blur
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

    // 4. Build 256-entry luminance response LUT
    float response_lut[256];
    const float center = params.response_center;
    const float width  = std::max(params.response_width, 0.01f);
    const float inv_width = 1.0f / width;
    for (int i = 0; i < 256; ++i) {
        float v = i / 255.0f;
        float delta = (v - center) * inv_width;
        response_lut[i] = std::exp(-0.5f * delta * delta);
    }

    // 5. Apply grain with luminance modulation
    // Scale so amount=1.0 produces stddev ~0.10 (~25/255 in 8-bit),
    // giving clearly visible but not overwhelming grain at maximum.
    constexpr float GRAIN_SCALE = 0.10f;
    const float amount = params.amount * GRAIN_SCALE;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(n); ++i) {
        float v = img.data[i];
        int lut_idx = std::clamp(static_cast<int>(v * 255.0f), 0, 255);
        float response = response_lut[lut_idx];
        img.data[i] = std::clamp(v + amount * response * noise[i], 0.0f, 1.0f);
    }
}

std::vector<float> generate_grain_map(int w, int h, const GrainParams& params,
                                      uint64_t image_seed)
{
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return {};

    uint64_t seed = params.seed > 0
        ? static_cast<uint64_t>(params.seed) : image_seed;
    if (seed == 0) seed = 42;

    // 1. White Gaussian noise
    Xoshiro256 rng(seed);
    std::vector<float> noise(n);
    for (size_t i = 0; i < n; ++i)
        noise[i] = rng.next_gaussian();

    // 2. Blur for spatial correlation
    float effective_sigma = params.size * (1.0f - 0.7f * params.roughness);
    if (effective_sigma >= 0.3f) {
        std::vector<float> blurred(n);
        gaussian_blur(noise.data(), blurred.data(), w, h, effective_sigma);
        noise = std::move(blurred);

        // 3. Normalize variance to 1.0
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

} // namespace raw_mono
