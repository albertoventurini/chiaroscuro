#include "noise_estimate.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {
namespace noise {

float quantile_abs(std::vector<float>& v, float q)
{
    if (v.empty()) return 0.0f;
    size_t k = static_cast<size_t>(v.size() * q);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

static float block_median_sigma(const float* d, int w, int bx, int by, int block, int stride)
{
    std::vector<float> v;
    v.reserve(static_cast<size_t>(block / stride + 1) * (block / stride + 1));
    for (int y = by; y < by + block; y += stride)
        for (int x = bx; x < bx + block; x += stride)
            v.push_back(std::fabs(d[static_cast<size_t>(y) * w + x]));
    return quantile_abs(v, 0.5f) / 0.6745f;
}

// `d0` is the finest detail band (spacing 1) of the VST image.
FlatBlocks find_flat_blocks(const float* d0, int w, int h)
{
    const int B = FlatBlocks::kBlock;
    std::vector<std::pair<float, std::pair<int, int>>> blocks;
    for (int by = 0; by + B <= h; by += B)
        for (int bx = 0; bx + B <= w; bx += B)
            blocks.push_back({0.0f, {bx, by}});
    #pragma omp parallel for schedule(dynamic, 16)
    for (size_t k = 0; k < blocks.size(); ++k)
        blocks[k].first = block_median_sigma(d0, w, blocks[k].second.first,
                                             blocks[k].second.second, B, 2);
    FlatBlocks fb;
    if (blocks.empty()) return fb;

    // Unit noise after the VST puts the finest band near 0.9; anything
    // under 0.3 has had its noise removed (clipping, flat fill).
    std::vector<float> sig;
    for (auto& b : blocks) if (b.first > 0.3f) sig.push_back(b.first);
    if (sig.empty()) return fb;
    float ref = quantile_abs(sig, 0.20f);
    for (auto& b : blocks)
        if (b.first >= 0.7f * ref && b.first <= 1.2f * ref)
            fb.origins.push_back(b.second);
    return fb;
}

// Noise σ of a band.  In flat blocks: the median over blocks of each
// block's RMS.  RMS, not a robust quantile, because the mask compares mean
// energies against it: real noise is often heavier-tailed than Gaussian
// (deep shadows, read noise), and a quantile-based σ then reads open sky as
// texture.  The median across blocks still rejects blocks with some
// content.  Without flat blocks: robust quantile over the whole frame.
float band_sigma(const float* d, int w, int h, const FlatBlocks& fb)
{
    const int B = FlatBlocks::kBlock;
    std::vector<float> v;
    if (fb.origins.empty()) {
        for (int y = 0; y < h; y += 3)
            for (int x = 0; x < w; x += 3)
                v.push_back(std::fabs(d[static_cast<size_t>(y) * w + x]));
        return q25_abs(v) * kQ25ToSigma;
    }
    v.reserve(fb.origins.size());
    for (auto [bx, by] : fb.origins) {
        double s = 0.0;
        for (int y = by; y < by + B; ++y)
            for (int x = bx; x < bx + B; ++x) {
                double q = d[static_cast<size_t>(y) * w + x];
                s += q * q;
            }
        v.push_back(static_cast<float>(std::sqrt(s / (B * B))));
    }
    return quantile_abs(v, 0.5f);
}

struct BinStat { double level, var, cnt; };

// A bin with more than this times the variance of the line is textured: dropped.
constexpr double kAbove = 1.3;

// `through_zero_if_negative`: noise variance cannot be negative at Y = 0, so
// when the best line has b < 0, the best line with b = 0 is used instead.
// (Only setting b to 0 would keep the steep slope that went with the negative
// b, and lift the line above the points.)
static NoiseModel fit_lower_envelope(const std::vector<BinStat>& stats, float min_var,
                                     bool through_zero_if_negative = false)
{
    NoiseModel nm;
    // Weighted least squares on (level, variance); estimates have roughly
    // constant relative error, so weight ∝ count / var².  Texture can only
    // inflate a bin, so bins well above the fit are dropped and the fit is
    // repeated: the result follows the lower envelope (the flat areas).
    std::vector<bool> keep(stats.size(), true);
    for (int iter = 0; iter < 8; ++iter) {
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        int used = 0;
        for (size_t k = 0; k < stats.size(); ++k) {
            if (!keep[k]) continue;
            const auto& st = stats[k];
            double wgt = st.cnt / (st.var * st.var);
            sw += wgt; sx += wgt * st.level; sy += wgt * st.var;
            sxx += wgt * st.level * st.level; sxy += wgt * st.level * st.var;
            ++used;
        }
        if (used == 0 || sw <= 0.0) break;
        double det = sw * sxx - sx * sx;
        nm.a = 0.0f;
        if (used >= 3 && det > 0.0)
            nm.a = static_cast<float>((sw * sxy - sx * sy) / det);
        if (nm.a > 0.0f) {
            nm.b = static_cast<float>((sy - nm.a * sx) / sw);
            if (through_zero_if_negative && nm.b < 0.0f) {
                nm.a = static_cast<float>(sxy / sxx);
                nm.b = 0.0f;
            }
        } else {
            nm.a = 0.0f;
            nm.b = static_cast<float>(sy / sw);
        }

        bool changed = false;
        for (size_t k = 0; k < stats.size(); ++k) {
            double pred = std::max(static_cast<double>(nm.a) * stats[k].level + nm.b,
                                   0.1 * min_var);
            bool k_keep = stats[k].var <= kAbove * pred;
            if (k_keep != keep[k]) { keep[k] = k_keep; changed = true; }
        }
        if (!changed) break;
    }
    return nm;
}

// Fit var = a*Y + b from finest-scale wavelet detail binned by local mean.
NoiseModel fit_noise_model(const float* y_img, int w, int h, float wl)
{
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> mean(n), tmp(n);
    detail::atrous_blur(y_img, mean.data(), tmp.data(), w, h, 1);

    // Noise variance of the spacing-1 B3 detail band relative to pixel
    // variance for white noise: 1 - 2*h0 + Σh² with h0 = (6/16)², Σh² = (70/256)².
    constexpr float kDetailVar = 1.0f - 2.0f * 0.140625f + 0.0747681f;

    constexpr int kBins = 48;
    std::vector<std::vector<float>> bins(kBins);
    std::vector<double> bin_level(kBins, 0.0);
    const int stride = (n > 4'000'000) ? 2 : 1;
    const float clip = 0.9f * wl;

    // Rows are split into fixed chunks binned in parallel, then merged in
    // chunk order: the result does not depend on the thread count (the
    // quantiles below do not depend on element order at all).
    const int rows = (h - 4 + stride - 1) / stride;
    const int kChunks = 64;
    std::vector<std::vector<std::vector<float>>> cbins(kChunks,
        std::vector<std::vector<float>>(kBins));
    std::vector<std::vector<double>> clevel(kChunks, std::vector<double>(kBins, 0.0));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r0 = static_cast<int>(static_cast<long long>(rows) * ch / kChunks);
        const int r1 = static_cast<int>(static_cast<long long>(rows) * (ch + 1) / kChunks);
        auto& cb = cbins[ch];
        auto& cl = clevel[ch];
        for (int ry = r0; ry < r1; ++ry) {
            const int y = 2 + ry * stride;
            for (int x = 2; x < w - 2; x += stride) {
                size_t i = static_cast<size_t>(y) * w + x;
                float m = mean[i];
                if (m <= 0.0f || m >= clip) continue;
                // sqrt spacing: finer bins in the shadows
                int b = static_cast<int>(std::sqrt(m / wl) * kBins);
                b = std::clamp(b, 0, kBins - 1);
                cb[b].push_back(std::fabs(y_img[i] - m));
                cl[b] += m;
            }
        }
    }
    // Merge each bin and take its 10th percentile: bins can be dominated
    // by textured pixels at the same level, and only the low tail is noise.
    std::vector<size_t> bin_cnt(kBins, 0);
    std::vector<float> bin_sig(kBins, 0.0f);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < kBins; ++b) {
        size_t total = 0;
        for (int ch = 0; ch < kChunks; ++ch) total += cbins[ch][b].size();
        bins[b].reserve(total);
        for (int ch = 0; ch < kChunks; ++ch) {
            bins[b].insert(bins[b].end(), cbins[ch][b].begin(), cbins[ch][b].end());
            bin_level[b] += clevel[ch][b];
            std::vector<float>().swap(cbins[ch][b]);
        }
        bin_cnt[b] = total;
        if (total >= 400) bin_sig[b] = quantile_abs(bins[b], 0.10f) * kQ10ToSigma;
        std::vector<float>().swap(bins[b]);
    }

    std::vector<BinStat> stats;
    for (int b = 0; b < kBins; ++b) {
        size_t cnt = bin_cnt[b];
        if (cnt < 400) continue;
        double level = bin_level[b] / static_cast<double>(cnt);
        float sig = bin_sig[b];
        double var = static_cast<double>(sig) * sig / kDetailVar;
        if (var > 0.0) stats.push_back({level, var, static_cast<double>(cnt)});
    }

    NoiseModel nm;
    if (stats.empty()) return nm;
    float min_var = 1e30f;
    for (const auto& st : stats) min_var = std::min(min_var, static_cast<float>(st.var));

    nm = fit_lower_envelope(stats, min_var);
    // Negative intercepts occur from black-level offsets; keep the
    // transform well-defined at Y = 0.
    nm.b = std::max(nm.b, 0.1f * min_var);
    return nm;
}

// Marks blocks that hold clipped pixels of one channel, which have lost part or
// all of their noise.  At black that is any value of zero.  At white, clipping
// leaves neighbours equal, or on a smooth ramp once a lens profile has
// brightened the corners; noise does not.  So a pixel also counts as clipped if
// it lies on a straight line with its neighbours both ways, up to float
// rounding.  `get(i)` is the channel's value at pixel i.
template <class Get>
static void mark_clipped(Get get, int w, int block, int bw, int bh,
                         std::vector<char>& bad)
{
    constexpr float kRounding = 1e-5f;     // relative; float is good to 1e-7
    // An edge of a blown area has strong detail and is never picked as flat, so
    // this need not catch every pixel.  A tenth leaves room for coarsely
    // quantised (8-bit) input, where noisy neighbours are sometimes equal.
    const int max_clipped = block * block / 10;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; ++by)
        for (int bx = 0; bx < bw; ++bx) {
            int count = 0;
            for (int y = by * block + 1; y < (by + 1) * block - 1; ++y)
                for (int x = bx * block + 1; x < (bx + 1) * block - 1; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const float twice = 2.0f * get(i);
                    const float tol = kRounding * std::fabs(twice);
                    count += twice <= 0.0f
                          || (std::fabs(get(i - 1) + get(i + 1) - twice) <= tol
                              && std::fabs(get(i - w) + get(i + w) - twice) <= tol);
                }
            if (count > max_clipped) bad[static_cast<size_t>(by) * bw + bx] = 1;
        }
}

FlatNoise measure_flat_noise(const MonoImage& img, const DemosaicRgbImage* rgb,
                             const Progress& progress)
{
    // Judgement calls, with little effect on the result (DEVLOG 2026-12-23).
    // Block: 256 samples, small enough to fit between textures.  Share: the
    // 0.5 % of the cited paper, but at least 8 blocks, so that one odd block
    // does not decide.  12 brightness bins are plenty for a straight line.
    constexpr int kBlock = 16;
    constexpr double kShare = 0.005;
    constexpr size_t kMinFlat = 8;
    constexpr size_t kMaxBins = 12;
    constexpr size_t kMinPerBin = 50;

    const int w = img.width, h = img.height;
    const size_t n = img.data.size();
    const int bw = w / kBlock, bh = h / kBlock;
    FlatNoise nm;
    if (bw == 0 || bh == 0) return nm;

    // Wavelet layers 1-3
    std::vector<float> layer[3];
    std::vector<float> cur(img.data), next(n), tmp(n);
    for (int s = 0; s < 3; ++s) {
        detail::atrous_blur(cur.data(), next.data(), tmp.data(), w, h, 1 << s);
        layer[s].resize(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) layer[s][i] = cur[i] - next[i];
        cur.swap(next);
        progress.update(0.25f * (s + 1));   // three blurs, then the blocks
    }

    std::vector<char> lost(static_cast<size_t>(bw) * bh, 0);
    mark_clipped([&](size_t i) { return img.data[i]; }, w, kBlock, bw, bh, lost);
    // Not blue: at 7 % of the luminance it carries about 0.5 % of its noise, and
    // it is often zero in dark areas whose luminance noise is a good sample.
    if (rgb && rgb->data.size() == n * 3)
        for (int c = 0; c < 2; ++c)
            mark_clipped([&](size_t i) { return rgb->data[i * 3 + c]; },
                         w, kBlock, bw, bh, lost);

    // Sums of squares per pixel: layers 2 and 3, layer 1, neighbour difference
    struct Block { float level, coarse, fine, diff; bool usable; };
    std::vector<Block> blocks(static_cast<size_t>(bw) * bh);
    const float clip = 0.9f * img.white_level;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            double level = 0, coarse = 0, fine = 0, diff = 0;
            const size_t k = static_cast<size_t>(by) * bw + bx;
            bool clipped = lost[k];
            for (int y = by * kBlock; y < (by + 1) * kBlock; ++y) {
                for (int x = bx * kBlock; x < (bx + 1) * kBlock; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    const float v = img.data[i];
                    if (v <= 0.0f || v >= clip) clipped = true;
                    level += v;
                    fine += layer[0][i] * layer[0][i];
                    if (x > bx * kBlock) {
                        const float d = v - img.data[i - 1];
                        diff += d * d;
                    }
                    coarse += layer[1][i] * layer[1][i] + layer[2][i] * layer[2][i];
                }
            }
            constexpr double kN = kBlock * kBlock;
            constexpr double kPairs = kBlock * (kBlock - 1);
            blocks[k] = {
                static_cast<float>(level / kN), static_cast<float>(coarse / kN),
                static_cast<float>(fine / kN), static_cast<float>(diff / kPairs),
                !clipped && fine > 0.0};
        }
    }
    blocks.erase(std::remove_if(blocks.begin(), blocks.end(),
                                [](const Block& b) { return !b.usable; }),
                 blocks.end());
    if (blocks.empty()) return nm;

    std::sort(blocks.begin(), blocks.end(),
              [](const Block& a, const Block& b) { return a.level < b.level; });
    const size_t bins = std::clamp<size_t>(blocks.size() / kMinPerBin, 1, kMaxBins);
    const float finest = detail::wavelet_layer_noise(LayerNoise::demosaiced_mono, 0, true);

    std::vector<BinStat> stats;
    std::vector<float> ratios;             // layer 1 over neighbour difference
    float min_var = 1e30f;
    for (size_t b = 0; b < bins; ++b) {
        const auto first = blocks.begin() + blocks.size() * b / bins;
        const auto last = blocks.begin() + blocks.size() * (b + 1) / bins;
        std::sort(first, last,
                  [](const Block& a, const Block& c) { return a.coarse < c.coarse; });
        const size_t count = last - first;
        const size_t flat = std::min(
            count, std::max(kMinFlat, static_cast<size_t>(kShare * count)));
        std::vector<float> levels, fines, diffs;
        for (auto it = first; it != first + flat; ++it) {
            levels.push_back(it->level);
            fines.push_back(it->fine);
            diffs.push_back(it->diff);
        }
        const float fine = quantile_abs(fines, 0.5f);
        const float var = fine / (finest * finest);
        ratios.push_back(std::sqrt(fine / std::max(quantile_abs(diffs, 0.5f), 1e-30f)));
        stats.push_back({quantile_abs(levels, 0.5f), var, 1.0});
        min_var = std::min(min_var, var);
    }

    static_cast<NoiseModel&>(nm) = fit_lower_envelope(stats, min_var, true);
    nm.b = std::max(nm.b, 0.0f);

    // Coarseness from the bins that follow the line; the others are textured.
    std::vector<float> clean;
    for (size_t b = 0; b < stats.size(); ++b)
        if (stats[b].var <= kAbove * (nm.a * stats[b].level + nm.b))
            clean.push_back(ratios[b]);
    if (clean.empty()) clean = ratios;
    nm.layer_to_diff = quantile_abs(clean, 0.5f);
    return nm;
}

} // namespace noise
} // namespace raw_mono
