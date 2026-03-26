#include "adaptive_tone.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

void clahe(const float* input, float* output, int width, int height,
           const ClaheParams& params)
{
    const int gw = params.grid_w;
    const int gh = params.grid_h;
    const int nb = params.num_bins;

    // Tile dimensions (edge tiles absorb remainder)
    const int tile_w = width / gw;
    const int tile_h = height / gh;

    // Pre-compute per-tile LUTs
    // luts[ty * gw + tx][bin] = output value in [0, 1]
    std::vector<std::vector<float>> luts(gh * gw, std::vector<float>(nb));

    #pragma omp parallel for collapse(2) schedule(static)
    for (int ty = 0; ty < gh; ++ty) {
        for (int tx = 0; tx < gw; ++tx) {
            // Tile pixel bounds
            int x0 = tx * tile_w;
            int y0 = ty * tile_h;
            int x1 = (tx == gw - 1) ? width  : x0 + tile_w;
            int y1 = (ty == gh - 1) ? height : y0 + tile_h;
            int tile_pixels = (x1 - x0) * (y1 - y0);

            // Build histogram
            std::vector<int> hist(nb, 0);
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    float v = input[y * width + x];
                    int bin = std::clamp(static_cast<int>(v * (nb - 1)), 0, nb - 1);
                    hist[bin]++;
                }
            }

            // Clip histogram and redistribute excess
            int clip = std::max(1, static_cast<int>(params.clip_limit * tile_pixels / nb));
            int excess = 0;
            for (int i = 0; i < nb; ++i) {
                if (hist[i] > clip) {
                    excess += hist[i] - clip;
                    hist[i] = clip;
                }
            }
            int redist = excess / nb;
            int residual = excess - redist * nb;
            for (int i = 0; i < nb; ++i)
                hist[i] += redist;
            // Spread residual evenly (one extra count per bin, starting from 0)
            for (int i = 0; i < residual; ++i)
                hist[i]++;

            // Build CDF → LUT
            auto& lut = luts[ty * gw + tx];
            float scale = 1.0f / tile_pixels;
            int cdf = 0;
            for (int i = 0; i < nb; ++i) {
                cdf += hist[i];
                lut[i] = cdf * scale;
            }

            // Mean-preserving shift: compute mean input and mean output
            // for this tile, then shift the LUT so brightness is preserved
            // and only the contrast-enhancing component remains.
            float bin_scale = 1.0f / (nb - 1);
            double mean_in = 0.0, mean_out = 0.0;
            for (int i = 0; i < nb; ++i) {
                double count = hist[i];  // clipped histogram count
                mean_in  += count * (i * bin_scale);
                mean_out += count * lut[i];
            }
            float shift = static_cast<float>((mean_in - mean_out) / tile_pixels);
            for (int i = 0; i < nb; ++i)
                lut[i] = std::clamp(lut[i] + shift, 0.0f, 1.0f);
        }
    }

    // Interpolate: for each pixel, bilinear blend between 4 surrounding tile LUTs
    // Tile centers are at (tx + 0.5) * tile_w, (ty + 0.5) * tile_h
    const float half_tw = tile_w * 0.5f;
    const float half_th = tile_h * 0.5f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float v = input[y * width + x];
            // Continuous bin index for LUT interpolation
            float bin_f = v * (nb - 1);
            int bin_lo = std::clamp(static_cast<int>(bin_f), 0, nb - 2);
            int bin_hi = bin_lo + 1;
            float bin_frac = bin_f - bin_lo;

            // Fractional tile position relative to tile centers
            float ftx = (static_cast<float>(x) - half_tw) / tile_w;
            float fty = (static_cast<float>(y) - half_th) / tile_h;

            // Clamp to valid tile index range
            ftx = std::clamp(ftx, 0.0f, static_cast<float>(gw - 1));
            fty = std::clamp(fty, 0.0f, static_cast<float>(gh - 1));

            int tx0 = std::min(static_cast<int>(ftx), gw - 2);
            int ty0 = std::min(static_cast<int>(fty), gh - 2);
            int tx1 = tx0 + 1;
            int ty1 = ty0 + 1;

            float wx = ftx - tx0;
            float wy = fty - ty0;

            // Look up in 4 tile LUTs with bin interpolation
            auto lookup = [&](int tidx) {
                const auto& lut = luts[tidx];
                return lut[bin_lo] + bin_frac * (lut[bin_hi] - lut[bin_lo]);
            };

            float tl = lookup(ty0 * gw + tx0);
            float tr = lookup(ty0 * gw + tx1);
            float bl = lookup(ty1 * gw + tx0);
            float br = lookup(ty1 * gw + tx1);

            // Bilinear interpolation
            float top = tl + wx * (tr - tl);
            float bot = bl + wx * (br - bl);
            output[y * width + x] = top + wy * (bot - top);
        }
    }
}

void apply_adaptive_contrast(MonoImage& img, float strength)
{
    if (strength == 0.0f) return;

    int n = img.width * img.height;
    std::vector<float> clahe_out(n);

    ClaheParams params;
    params.grid_w = 4;       // larger tiles → smoother transitions, fewer halos
    params.grid_h = 4;
    params.clip_limit = 1.5f; // mild equalization → less aggressive, fewer halos

    clahe(img.data.data(), clahe_out.data(), img.width, img.height, params);

    // The CLAHE LUTs are mean-preserving: each tile's average brightness is
    // unchanged, only the local spread is increased. So the delta is purely
    // contrast enhancement — positive strength boosts local contrast, negative
    // compresses it.
    for (int i = 0; i < n; ++i) {
        float delta = clahe_out[i] - img.data[i];
        img.data[i] = std::clamp(img.data[i] + strength * delta, 0.0f, 1.0f);
    }
}

} // namespace raw_mono
