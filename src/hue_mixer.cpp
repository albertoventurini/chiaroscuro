#include "raw_mono/hue_mixer.h"

#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace raw_mono {

const HueBand hue_bands[kHueBands] = {
    {"red",     "Red",       0.0f, {1.00f, 0.00f, 0.00f}},
    {"orange",  "Orange",   20.0f, {1.00f, 0.61f, 0.00f}},
    {"yellow",  "Yellow",   60.0f, {1.00f, 1.00f, 0.00f}},
    {"green",   "Green",   120.0f, {0.00f, 1.00f, 0.00f}},
    {"aqua",    "Aqua",    180.0f, {0.00f, 1.00f, 1.00f}},
    {"blue",    "Blue",    240.0f, {0.00f, 0.00f, 1.00f}},
    {"purple",  "Purple",  260.0f, {0.61f, 0.00f, 1.00f}},
    {"magenta", "Magenta", 300.0f, {1.00f, 0.00f, 1.00f}},
};

int find_hue_band(std::string_view name)
{
    for (int b = 0; b < kHueBands; ++b)
        if (hue_bands[b].name == name) return b;
    return -1;
}

namespace {

// Window tables, one entry per degree: a triangle reaching to the
// neighbouring centres, widened by a circular Gaussian (σ 20°) and scaled
// to peak at 1.
using WindowTable = std::array<std::array<float, 360>, kHueBands>;

WindowTable make_windows()
{
    constexpr double sigma = 20.0;
    WindowTable t{};
    for (int b = 0; b < kHueBands; ++b) {
        const double c = hue_bands[b].centre_deg;
        const double lo = std::fmod(c - hue_bands[(b + kHueBands - 1) % kHueBands].centre_deg + 360.0, 360.0);
        const double hi = std::fmod(hue_bands[(b + 1) % kHueBands].centre_deg - c + 360.0, 360.0);
        std::array<double, 360> tri{}, wide{};
        for (int h = 0; h < 360; ++h) {
            double d = std::fmod(h - c + 540.0, 360.0) - 180.0;
            tri[h] = std::max(0.0, d < 0 ? 1.0 + d / lo : 1.0 - d / hi);
        }
        double peak = 0.0;
        for (int h = 0; h < 360; ++h) {
            for (int k = -100; k <= 100; ++k)
                wide[h] += tri[(h + k + 360) % 360] * std::exp(-0.5 * k * k / (sigma * sigma));
            peak = std::max(peak, wide[h]);
        }
        for (int h = 0; h < 360; ++h) t[b][h] = static_cast<float>(wide[h] / peak);
    }
    return t;
}

} // namespace

void hue_band_weights(float hue_deg, float w[kHueBands])
{
    static const WindowTable table = make_windows();
    float h = std::fmod(hue_deg, 360.0f);
    if (h < 0.0f) h += 360.0f;
    const int i = std::min(static_cast<int>(h), 359);
    const float t = h - i;
    for (int b = 0; b < kHueBands; ++b)
        w[b] = table[b][i] + t * (table[b][(i + 1) % 360] - table[b][i]);
}

HueField compute_hue_field(const DemosaicRgbImage& rgb,
                           const float rgb_to_srgb[3][3],
                           const HueFieldParams& p, const Progress& progress)
{
    HueField f;
    f.width = rgb.width;
    f.height = rgb.height;
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;
    if (n == 0 || rgb.data.size() < n * 3) return f;

    static const float identity[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const auto* m = rgb_to_srgb ? rgb_to_srgb : identity;

    std::vector<float> c[3];
    for (auto& plane : c) plane.resize(n);
    const float* px = rgb.data.data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const float r = px[i * 3 + 0], g = px[i * 3 + 1], b = px[i * 3 + 2];
        for (int k = 0; k < 3; ++k)
            c[k][i] = m[k][0] * r + m[k][1] * g + m[k][2] * b;
    }
    if (p.blur_sigma > 0.0f) {
        std::vector<float> out(n), tmp(n);
        float done = 0.1f;   // about equal in cost: the blurs and the rest
        for (auto& plane : c) {
            progress.update(done);
            gaussian_blur(plane.data(), out.data(), f.width, f.height,
                          p.blur_sigma, tmp.data());
            plane.swap(out);
            done += 0.25f;
        }
        progress.update(done);
    }

    f.hue.resize(n);
    f.weight.resize(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        // Colours outside sRGB have negative channels: clip to the gamut.
        const float r = std::max(c[0][i], 0.0f);
        const float g = std::max(c[1][i], 0.0f);
        const float b = std::max(c[2][i], 0.0f);
        const float hi = std::max(r, std::max(g, b));
        const float d = hi - std::min(r, std::min(g, b));
        float turn = 0.0f, s = 0.0f;
        if (d > 1e-6f * hi) {
            turn = hi == r ? (g - b) / d
                 : hi == g ? (b - r) / d + 2.0f
                           : (r - g) / d + 4.0f;   // sixths of a turn
            s = d / (r + g + b);
        }
        const long q = std::lround(turn * (65536.0f / 6.0f));
        f.hue[i] = static_cast<uint16_t>(q & 0xFFFF);
        f.weight[i] = static_cast<uint16_t>(std::lround(s * 65535.0f));
    }
    return f;
}

void hue_field_at(const HueField& f, int x, int y, float& hue_deg, float& s)
{
    hue_deg = 0.0f;
    s = 0.0f;
    if (f.empty()) return;
    x = std::clamp(x, 0, f.width - 1);
    y = std::clamp(y, 0, f.height - 1);
    size_t i = static_cast<size_t>(y) * f.width + x;
    hue_deg = f.hue[i] * (360.0f / 65536.0f);
    s = f.weight[i] * (1.0f / 65535.0f / kHueStrengthRef);
}

std::vector<float> hue_mix_lut(const HueMixParams& mix)
{
    std::vector<float> lut(65536);
    float w[kHueBands];
    for (int q = 0; q < 65536; ++q) {
        hue_band_weights(q * (360.0f / 65536.0f), w);
        float ev = 0.0f;
        for (int b = 0; b < kHueBands; ++b) ev += w[b] * mix.ev[b];
        lut[q] = ev;
    }
    return lut;
}

std::vector<float> compute_hue_mix_gain(const HueField& f,
                                        const HueMixParams& mix)
{
    if (mix.is_zero() || f.empty()) return {};
    const auto lut = hue_mix_lut(mix);
    const size_t n = f.hue.size();
    std::vector<float> gain(n);
    constexpr float kS = 1.0f / 65535.0f / kHueStrengthRef;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        uint16_t s = f.weight[i];
        gain[i] = s ? std::exp2(s * kS * lut[f.hue[i]]) : 1.0f;
    }
    return gain;
}

std::vector<float> hue_band_weight_map(const HueField& f, int band)
{
    if (f.empty() || band < 0 || band >= kHueBands) return {};
    HueMixParams one;
    one.ev[band] = 1.0f;
    const auto lut = hue_mix_lut(one);
    const size_t n = f.hue.size();
    std::vector<float> out(n);
    constexpr float kS = 1.0f / 65535.0f / kHueStrengthRef;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        out[i] = f.weight[i] * kS * lut[f.hue[i]];
    return out;
}

} // namespace raw_mono
