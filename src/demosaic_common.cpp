#include "raw_mono/demosaic_common.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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

DemosaicRgbImage bilinear_demosaic(const ProcessingBuffer& buf)
{
    const int W = buf.width;
    const int H = buf.height;
    const float* data = buf.data.data();
    const float scale = 65535.0f / buf.white_level;

    DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.data.resize(static_cast<size_t>(W) * H * 3);

    for (int row = 0; row < H; ++row) {
        for (int col = 0; col < W; ++col) {
            int ch = buf.cfa_color(row, col);
            float centre = data[row * W + col];

            // Accumulate R, G, B from 3×3 neighbourhood (excluding centre)
            float r_sum = 0, g_sum = 0, b_sum = 0;
            int r_cnt = 0, g_cnt = 0, b_cnt = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = std::clamp(row + dr, 0, H - 1);
                    int nc = std::clamp(col + dc, 0, W - 1);
                    int nch = buf.cfa_color(nr, nc);
                    float val = data[nr * W + nc];
                    if (nch == 0)                    { r_sum += val; r_cnt++; }
                    else if (nch == 2)               { b_sum += val; b_cnt++; }
                    else /* 1 or 3 = green */        { g_sum += val; g_cnt++; }
                }
            }

            float r, g, b;
            if (ch == 0) {          // R pixel
                r = centre;
                g = g_cnt > 0 ? g_sum / g_cnt : centre;
                b = b_cnt > 0 ? b_sum / b_cnt : centre;
            } else if (ch == 2) {   // B pixel
                r = r_cnt > 0 ? r_sum / r_cnt : centre;
                g = g_cnt > 0 ? g_sum / g_cnt : centre;
                b = centre;
            } else {                // G or G2 pixel
                r = r_cnt > 0 ? r_sum / r_cnt : centre;
                g = centre;
                b = b_cnt > 0 ? b_sum / b_cnt : centre;
            }

            size_t idx = (static_cast<size_t>(row) * W + col) * 3;
            rgb.data[idx + 0] = static_cast<uint16_t>(
                std::clamp(r * scale, 0.0f, 65535.0f));
            rgb.data[idx + 1] = static_cast<uint16_t>(
                std::clamp(g * scale, 0.0f, 65535.0f));
            rgb.data[idx + 2] = static_cast<uint16_t>(
                std::clamp(b * scale, 0.0f, 65535.0f));
        }
    }

    return rgb;
}

} // namespace raw_mono
