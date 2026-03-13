#include "raw_mono/demosaic_common.h"
#include "raw_mono/guided_filter.h"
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

DemosaicRgbImage amaze_demosaic_native(const ProcessingBuffer& buf)
{
    auto result = amaze_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level);

    // Convert float RGB → uint16 RGB (DemosaicRgbImage format)
    DemosaicRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.data.resize(result.rgb.size());
    const float scale = 65535.0f / buf.white_level;
    for (size_t i = 0; i < result.rgb.size(); ++i)
        rgb.data[i] = static_cast<uint16_t>(
            std::clamp(std::roundf(result.rgb[i] * scale), 0.0f, 65535.0f));
    return rgb;
}

void chroma_denoise_rgb(DemosaicRgbImage& rgb)
{
    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;

    // Rec.709 luminance weights
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;

    // Convert RGB → Y/Cb/Cr  (Cb = B-Y, Cr = R-Y)
    // Offset Cb/Cr by 32768 to make non-negative for the wavelet denoiser
    constexpr float offset = 32768.0f;
    constexpr float wl = 65535.0f;

    MonoImage cb, cr;
    cb.width = cr.width = w;
    cb.height = cr.height = h;
    cb.white_level = cr.white_level = wl;
    cb.data.resize(n);
    cr.data.resize(n);

    std::vector<float> y_chan(n);

    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(rgb.data[i * 3 + 0]);
        float g = static_cast<float>(rgb.data[i * 3 + 1]);
        float b = static_cast<float>(rgb.data[i * 3 + 2]);
        float y = kr * r + kg * g + kb * b;
        y_chan[i] = y;
        cb.data[i] = std::clamp((b - y) + offset, 0.0f, wl);
        cr.data[i] = std::clamp((r - y) + offset, 0.0f, wl);
    }

    // Denoise Y, Cb, Cr with wavelet BayesShrink (auto MAD sigma estimation).
    // Y denoise is needed because luminance noise in the gain ratio
    // (filtered_lum / neutral_lum) doesn't cancel — it creates per-pixel
    // gain fluctuations even with clean chroma. Since this RGB is only used
    // for gain map computation (not the base mono), denoising Y is safe.
    // Aggressive strength: this RGB is only used for gain map computation,
    // not the final image. We need smooth colour character, not pixel detail.
    // strength=3 triples the BayesShrink sigma, yielding ~9x stronger
    // thresholding (threshold ∝ sigma²).
    DenoiseParams dp;
    dp.mode = DenoiseMode::wavelet;
    dp.sigma = 0.0f;      // auto MAD estimation
    dp.strength = 3.0f;

    MonoImage y_img;
    y_img.width = w;
    y_img.height = h;
    y_img.white_level = wl;
    y_img.data = std::move(y_chan);
    y_img = denoise(y_img, dp);
    cb = denoise(cb, dp);
    cr = denoise(cr, dp);

    // Reconstruct RGB from denoised Y + denoised Cb/Cr
    for (size_t i = 0; i < n; ++i) {
        float y  = y_img.data[i];
        float cb_val = cb.data[i] - offset;  // B - Y (denoised)
        float cr_val = cr.data[i] - offset;  // R - Y (denoised)
        float r = cr_val + y;
        float b = cb_val + y;
        // G from Y = kr*R + kg*G + kb*B → G = (Y - kr*R - kb*B) / kg
        float g = (y - kr * r - kb * b) / kg;
        rgb.data[i * 3 + 0] = static_cast<uint16_t>(std::clamp(std::roundf(r), 0.0f, wl));
        rgb.data[i * 3 + 1] = static_cast<uint16_t>(std::clamp(std::roundf(g), 0.0f, wl));
        rgb.data[i * 3 + 2] = static_cast<uint16_t>(std::clamp(std::roundf(b), 0.0f, wl));
    }
}

MonoImage desaturate_rgb(const DemosaicRgbImage& rgb,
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

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const auto* pixels = rgb.data.data();

    MonoImage mono;
    mono.width  = w;
    mono.height = h;
    mono.white_level = 65535.0f;
    mono.data.resize(n);

    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(pixels[i * 3 + 0]);
        float g = static_cast<float>(pixels[i * 3 + 1]);
        float b = static_cast<float>(pixels[i * 3 + 2]);
        mono.data[i] = wr * r + wg * g + wb * b;
    }

    return mono;
}

std::vector<float> compute_colour_gain_map(
    const DemosaicRgbImage& rgb,
    const float filter_weights[3],
    float epsilon)
{
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;

    // If all three weights are equal, the filter is neutral: gain = 1.0 everywhere.
    // Return early to guarantee exact byte-identity with the no-gain-map path.
    if (filter_weights[0] == filter_weights[1] &&
        filter_weights[1] == filter_weights[2]) {
        return std::vector<float>(n, 1.0f);
    }

    // Normalise weights so sum = 1
    float sum = filter_weights[0] + filter_weights[1] + filter_weights[2];
    float wr = filter_weights[0] / sum;
    float wg = filter_weights[1] / sum;
    float wb = filter_weights[2] / sum;

    // Rec.709 weights for neutral reference (matches hybrid fusion base)
    constexpr float nr = 0.2126f, ng = 0.7152f, nb = 0.0722f;

    std::vector<float> gain(n);
    const auto* pixels = rgb.data.data();

    for (size_t i = 0; i < n; ++i) {
        float r = static_cast<float>(pixels[i * 3 + 0]);
        float g = static_cast<float>(pixels[i * 3 + 1]);
        float b = static_cast<float>(pixels[i * 3 + 2]);

        float l_filtered = wr * r + wg * g + wb * b;
        float l_neutral  = nr * r + ng * g + nb * b;
        gain[i] = l_filtered / (l_neutral + epsilon);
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

void apply_guided_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength)
{
    // Skip if neutral filter
    if (filter_weights[0] == filter_weights[1] &&
        filter_weights[1] == filter_weights[2])
        return;

    // Strength 0 = no filter effect
    if (strength == 0.0f) return;

    auto gain = compute_colour_gain_map(rgb, filter_weights);
    apply_gain_strength(gain, strength);

    // Normalize guide to [0,1] so epsilon is scale-independent
    const size_t N = mono.data.size();
    const float inv_wl = 1.0f / mono.white_level;
    std::vector<float> guide(N);
    for (size_t i = 0; i < N; ++i)
        guide[i] = mono.data[i] * inv_wl;

    std::vector<float> smooth(N);
    guided_filter(guide.data(), gain.data(), smooth.data(),
                  mono.width, mono.height, /*radius=*/8, /*epsilon=*/0.01f);

    const float wl = mono.white_level;
    for (size_t i = 0; i < N; ++i)
        mono.data[i] = std::clamp(mono.data[i] * smooth[i], 0.0f, wl);
}

void apply_direct_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength)
{
    // Skip if neutral filter
    if (filter_weights[0] == filter_weights[1] &&
        filter_weights[1] == filter_weights[2])
        return;

    // Strength 0 = no filter effect
    if (strength == 0.0f) return;

    auto gain = compute_colour_gain_map(rgb, filter_weights);
    apply_gain_strength(gain, strength);

    const size_t N = mono.data.size();
    const float wl = mono.white_level;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i)
        mono.data[i] = std::clamp(mono.data[i] * gain[i], 0.0f, wl);
}

DemosaicRgbImage ahd_demosaic_native(const ProcessingBuffer& buf,
                                     const float cam_xyz[4][3])
{
    auto result = ahd_demosaic_buffer(
        buf.data.data(), buf.width, buf.height,
        buf.filters, buf.top_margin, buf.left_margin,
        buf.white_level, cam_xyz);

    // AHD now operates in uint16 internally and outputs [0, 65535] directly
    DemosaicRgbImage rgb;
    rgb.width = result.width;
    rgb.height = result.height;
    rgb.data = std::move(result.rgb);
    return rgb;
}

} // namespace raw_mono
