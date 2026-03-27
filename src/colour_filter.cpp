#include "raw_mono/colour_filter.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

std::vector<float> compute_colour_gain_map(
    const DemosaicRgbImage& rgb,
    const float filter_weights[3],
    const float* channel_brightness,
    float epsilon)
{
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;

    // Check if both weights and brightness are neutral
    bool weights_neutral = (filter_weights[0] == filter_weights[1]
                         && filter_weights[1] == filter_weights[2]);
    bool brightness_neutral = !channel_brightness
        || (channel_brightness[0] == 0.0f && channel_brightness[1] == 0.0f
            && channel_brightness[2] == 0.0f);
    if (weights_neutral && brightness_neutral)
        return std::vector<float>(n, 1.0f);

    // Normalise weights so sum = 1
    float sum = filter_weights[0] + filter_weights[1] + filter_weights[2];
    float wr = filter_weights[0] / sum;
    float wg = filter_weights[1] / sum;
    float wb = filter_weights[2] / sum;

    // Rec.709 weights for neutral reference (matches hybrid fusion base)
    constexpr float nr = 0.2126f, ng = 0.7152f, nb = 0.0722f;

    // Per-channel brightness EV offsets
    float br = 0.0f, bg = 0.0f, bb = 0.0f;
    if (channel_brightness) {
        br = channel_brightness[0];
        bg = channel_brightness[1];
        bb = channel_brightness[2];
    }

    std::vector<float> gain(n);
    const auto* pixels = rgb.data.data();

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = pixels[i * 3 + 0];
        float g = pixels[i * 3 + 1];
        float b = pixels[i * 3 + 2];

        // Weight-based gain (filter effect)
        float l_filtered = wr * r + wg * g + wb * b;
        float l_neutral  = nr * r + ng * g + nb * b;
        float g_weight = l_filtered / (l_neutral + epsilon);

        // Chrominance-based brightness: darken/brighten proportionally
        // to how much of each channel the pixel contains.
        // frac_c = c / (r+g+b), then factor = 2^(brightness_c * frac_c)
        float g_bright = 1.0f;
        if (br != 0.0f || bg != 0.0f || bb != 0.0f) {
            float total = r + g + b + epsilon;
            float ev = br * (r / total) + bg * (g / total) + bb * (b / total);
            g_bright = std::exp2(ev);
        }

        gain[i] = g_weight * g_bright;
    }

    return gain;
}

void apply_gain_strength(std::vector<float>& gain, float strength)
{
    if (strength == 1.0f) return;
    const size_t n = gain.size();
    if (strength == 0.0f) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            gain[i] = 1.0f;
        return;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        gain[i] = std::pow(gain[i], strength);
}

void apply_direct_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength,
                           const float* channel_brightness)
{
    // Skip if both weights and brightness are neutral
    bool weights_neutral = (filter_weights[0] == filter_weights[1]
                         && filter_weights[1] == filter_weights[2]);
    bool brightness_neutral = !channel_brightness
        || (channel_brightness[0] == 0.0f && channel_brightness[1] == 0.0f
            && channel_brightness[2] == 0.0f);
    if (weights_neutral && brightness_neutral) return;

    // Strength 0 = no filter effect
    if (strength == 0.0f) return;

    auto gain = compute_colour_gain_map(rgb, filter_weights, channel_brightness);
    apply_gain_strength(gain, strength);

    const size_t N = mono.data.size();
    const float wl = mono.white_level;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i)
        mono.data[i] = std::clamp(mono.data[i] * gain[i], 0.0f, wl);
}

} // namespace raw_mono
