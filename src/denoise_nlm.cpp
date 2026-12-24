#include "raw_mono/denoise_nlm.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// Compute integral image (summed area table) in-place.
// Input: diff[y * w + x] contains per-pixel values.
// Output: sat[y * w + x] = sum of all diff values in rectangle [0..y, 0..x].
static void compute_integral_image(std::vector<double>& sat, int w, int h)
{
    // Row prefix sums
    for (int y = 0; y < h; y++)
        for (int x = 1; x < w; x++)
            sat[y * w + x] += sat[y * w + (x - 1)];

    // Column prefix sums
    for (int y = 1; y < h; y++)
        for (int x = 0; x < w; x++)
            sat[y * w + x] += sat[(y - 1) * w + x];
}

// Query box sum from integral image: sum over [y0..y1, x0..x1] inclusive.
static inline double box_sum(const std::vector<double>& sat, int w,
                              int x0, int y0, int x1, int y1)
{
    double s = sat[y1 * w + x1];
    if (x0 > 0)           s -= sat[y1 * w + (x0 - 1)];
    if (y0 > 0)           s -= sat[(y0 - 1) * w + x1];
    if (x0 > 0 && y0 > 0) s += sat[(y0 - 1) * w + (x0 - 1)];
    return s;
}

// Compute noise sigma at a given signal level from noise profile.
static float sigma_at_signal(float signal, float white_level,
                             const NoiseCoeffs& coeffs,
                             const float eff_gain[4])
{
    float signal_norm = signal / white_level;
    signal_norm = std::clamp(signal_norm, 0.0f, 1.0f);

    static constexpr int ch_map[4] = {0, 1, 2, 1};
    float var_sum = 0.0f;
    for (int c = 0; c < 4; c++) {
        int rgb = ch_map[c];
        float var = static_cast<float>(coeffs.a[rgb] * signal_norm + coeffs.b[rgb]);
        if (var < 0.0f) var = 0.0f;
        float g = eff_gain[c];
        var_sum += 0.25f * var * g * g;
    }
    return std::sqrt(var_sum) * white_level;
}

MonoImage denoise_nlm(const MonoImage& input, float sigma,
                      const NlmDenoiseParams& params,
                      const Progress& progress)
{
    const int w = input.width;
    const int h = input.height;
    const size_t n = static_cast<size_t>(w) * h;

    if (n == 0 || sigma <= 0.0f) {
        MonoImage out;
        out.width = w;
        out.height = h;
        out.white_level = input.white_level;
        out.data = input.data;
        return out;
    }

    const int pr = params.patch_radius;
    const int sr = params.search_radius;
    const int patch_area = (2 * pr + 1) * (2 * pr + 1);

    const bool has_profile = params.noise_coeffs != nullptr
                          && params.raw_white_level > 0.0f;

    const float* src = input.data.data();

    // Precompute per-pixel inv_h_sq map.
    // h(x) = sigma(x) * strength, from noise profile at local signal level.
    // Fallback: h = sigma (global, already scaled by strength).
    std::vector<float> inv_h_sq_map(n);
    if (has_profile) {
        for (size_t i = 0; i < n; i++) {
            float h_local = sigma_at_signal(
                src[i], params.raw_white_level,
                *params.noise_coeffs, params.eff_gain) * params.strength;
            // Floor at a fraction of global sigma to avoid division by zero
            // or excessive sharpening in near-black areas
            h_local = std::max(h_local, sigma * 0.1f);
            float h_sq = h_local * h_local;
            inv_h_sq_map[i] = 1.0f / h_sq;
        }
    } else {
        float h_sq = sigma * sigma;
        float inv_h_sq = 1.0f / h_sq;
        std::fill(inv_h_sq_map.begin(), inv_h_sq_map.end(), inv_h_sq);
    }

    // Output accumulators
    std::vector<float> sum_weights(n, 0.0f);
    std::vector<float> sum_values(n, 0.0f);

    // Temporary buffer for squared differences and integral image
    std::vector<double> sat(n);

    // Process each offset in the search window
    const int side = 2 * sr + 1;
    for (int dy = -sr; dy <= sr; dy++) {
        for (int dx = -sr; dx <= sr; dx++) {
            progress.update(static_cast<float>((dy + sr) * side + dx + sr)
                            / (side * side));
            if (dx == 0 && dy == 0)
                continue;  // central pixel handled separately

            // Compute squared differences for this offset
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    int ny = std::clamp(y + dy, 0, h - 1);
                    int nx = std::clamp(x + dx, 0, w - 1);
                    double d = static_cast<double>(src[y * w + x])
                             - static_cast<double>(src[ny * w + nx]);
                    sat[y * w + x] = d * d;
                }
            }

            // Build integral image
            compute_integral_image(sat, w, h);

            // For each pixel, compute patch distance and accumulate weight
            for (int y = 0; y < h; y++) {
                int py0 = std::max(y - pr, 0);
                int py1 = std::min(y + pr, h - 1);

                for (int x = 0; x < w; x++) {
                    int px0 = std::max(x - pr, 0);
                    int px1 = std::min(x + pr, w - 1);

                    // Mean squared patch distance
                    double dist = box_sum(sat, w, px0, py0, px1, py1)
                                / patch_area;

                    // Per-pixel filtering parameter
                    float weight = std::exp(
                        static_cast<float>(-dist) * inv_h_sq_map[y * w + x]);

                    // Accumulate
                    int ny = std::clamp(y + dy, 0, h - 1);
                    int nx = std::clamp(x + dx, 0, w - 1);
                    sum_weights[y * w + x] += weight;
                    sum_values[y * w + x] += weight * src[ny * w + nx];
                }
            }
        }
    }

    // Build output: central pixel gets weight 1.0 (maximum)
    MonoImage out;
    out.width = w;
    out.height = h;
    out.white_level = input.white_level;
    out.data.resize(n);

    for (size_t i = 0; i < n; i++) {
        float total_w = sum_weights[i] + 1.0f;  // +1 for central pixel
        float total_v = sum_values[i] + src[i];  // central pixel * 1.0
        out.data[i] = std::clamp(total_v / total_w, 0.0f, out.white_level);
    }

    return out;
}

} // namespace raw_mono
