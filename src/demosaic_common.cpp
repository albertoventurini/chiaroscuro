#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "amaze_demosaic.h"
#include "ahd_demosaic.h"

namespace raw_mono {

// --- Shared demosaic utilities ---

DemosaicResult amaze_demosaic_native(const ProcessingBuffer& buf)
{
    auto result = amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Desaturate directly from float RGB (no quantisation round-trip)
    auto mono = desaturate_float(result.rgb.data(), result.width, result.height,
                                 buf.white_level);

    // Keep float RGB at sensor range (no scaling — matches native demosaic)
    DemosaicRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.white_level = buf.white_level;
    rgb.data = std::move(result.rgb);

    return {std::move(mono), std::move(rgb)};
}

void chroma_denoise_rgb(DemosaicRgbImage& rgb, float strength)
{
    if (strength <= 0.0f) return;

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;

    // Rec.709 luminance weights
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;

    // Convert RGB → Y/Cb/Cr  (Cb = B-Y, Cr = R-Y)
    // Offset Cb/Cr by wl/2 to make non-negative for the wavelet denoiser
    const float wl = rgb.white_level;
    const float offset = wl / 2.0f;

    MonoImage y_img, cb, cr;
    y_img.width = cb.width = cr.width = w;
    y_img.height = cb.height = cr.height = h;
    y_img.white_level = cb.white_level = cr.white_level = wl;
    y_img.data.resize(n);
    cb.data.resize(n);
    cr.data.resize(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = rgb.data[i * 3 + 0];
        float g = rgb.data[i * 3 + 1];
        float b = rgb.data[i * 3 + 2];
        float y = kr * r + kg * g + kb * b;
        y_img.data[i] = y;
        cb.data[i] = std::clamp((b - y) + offset, 0.0f, wl);
        cr.data[i] = std::clamp((r - y) + offset, 0.0f, wl);
    }

    // Denoise all channels uniformly. Split Y/chroma strengths create worse
    // halos: smooth Cr + sharp Y → R = Y_sharp + Cr_halo, exaggerating edge
    // artifacts in the gain ratio. Uniform smoothing partially cancels in the
    // ratio since both numerator and denominator are smoothed at the same scale.
    DenoiseParams dp;
    dp.mode = DenoiseMode::wavelet;
    dp.sigma = 0.0f;
    dp.strength = strength;

    y_img = denoise(y_img, dp);
    cb = denoise(cb, dp);
    cr = denoise(cr, dp);

    // Reconstruct RGB from denoised Y + denoised Cb/Cr
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float y  = y_img.data[i];
        float cb_val = cb.data[i] - offset;  // B - Y (denoised)
        float cr_val = cr.data[i] - offset;  // R - Y (denoised)
        float r = cr_val + y;
        float b = cb_val + y;
        // G from Y = kr*R + kg*G + kb*B → G = (Y - kr*R - kb*B) / kg
        float g = (y - kr * r - kb * b) / kg;
        rgb.data[i * 3 + 0] = std::clamp(r, 0.0f, wl);
        rgb.data[i * 3 + 1] = std::clamp(g, 0.0f, wl);
        rgb.data[i * 3 + 2] = std::clamp(b, 0.0f, wl);
    }
}

MonoImage desaturate_float(const float* rgb_data, int width, int height,
                           float white_level,
                           const float* channel_weights)
{
    // Default: Rec.709 luminance weights
    float wr = 0.2126f, wg = 0.7152f, wb = 0.0722f;

    if (channel_weights) {
        float sum = channel_weights[0] + channel_weights[1] + channel_weights[2];
        if (sum > 0.0f) {
            wr = channel_weights[0] / sum;
            wg = channel_weights[1] / sum;
            wb = channel_weights[2] / sum;
        }
    }

    const size_t n = static_cast<size_t>(width) * height;

    MonoImage mono;
    mono.width  = width;
    mono.height = height;
    mono.white_level = white_level;
    mono.data.resize(n);

    for (size_t i = 0; i < n; ++i)
        mono.data[i] = wr * rgb_data[i * 3]
                      + wg * rgb_data[i * 3 + 1]
                      + wb * rgb_data[i * 3 + 2];

    return mono;
}

MonoImage desaturate_rgb(const DemosaicRgbImage& rgb,
                         const float* channel_weights)
{
    return desaturate_float(rgb.data.data(), rgb.width, rgb.height,
                            rgb.white_level, channel_weights);
}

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
    const int W = rgb.width;
    const int H = rgb.height;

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

DemosaicResult ahd_demosaic_native(const ProcessingBuffer& buf,
                                   const float cam_xyz[4][3])
{
    auto result = ahd_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level, cam_xyz);

    // AHD operates in uint16 internally — convert to float at boundary
    DemosaicRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.data.resize(result.rgb.size());
    for (size_t i = 0; i < result.rgb.size(); ++i)
        rgb.data[i] = static_cast<float>(result.rgb[i]);

    auto mono = desaturate_rgb(rgb);
    return {std::move(mono), std::move(rgb)};
}

} // namespace raw_mono
