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
    // Colour noise falls more slowly with scale than luminance noise, and
    // this smooths for the gain map rather than to remove only noise.
    dp.layer_noise = LayerNoise::slow_decay;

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
