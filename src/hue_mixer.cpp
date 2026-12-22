#include "raw_mono/hue_mixer.h"

#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>

namespace raw_mono {

const HueBand hue_bands[kHueBands] = {
    {"red",     "Red",     29.2f, {1.00f, 0.00f, 0.00f}},
    {"orange",  "Orange",  52.8f, {1.00f, 0.50f, 0.00f}},
    {"yellow",  "Yellow", 109.8f, {1.00f, 1.00f, 0.00f}},
    {"green",   "Green",  142.5f, {0.00f, 1.00f, 0.00f}},
    {"aqua",    "Aqua",   194.8f, {0.00f, 1.00f, 1.00f}},
    {"blue",    "Blue",   264.1f, {0.00f, 0.00f, 1.00f}},
    {"purple",  "Purple", 293.8f, {0.50f, 0.00f, 1.00f}},
    {"magenta", "Magenta", 328.4f, {1.00f, 0.00f, 1.00f}},
};

int find_hue_band(std::string_view name)
{
    for (int b = 0; b < kHueBands; ++b)
        if (hue_bands[b].name == name) return b;
    return -1;
}

void hue_band_weights(float hue_deg, float w[kHueBands])
{
    for (int b = 0; b < kHueBands; ++b) w[b] = 0.0f;
    float h = std::fmod(hue_deg, 360.0f);
    if (h < 0.0f) h += 360.0f;

    // Find the band centres c0 <= h < c1 (wrapping past magenta to red).
    int b0 = kHueBands - 1;
    for (int b = 0; b < kHueBands; ++b) {
        if (hue_bands[b].centre_deg <= h) b0 = b;
    }
    int b1 = (b0 + 1) % kHueBands;
    float c0 = hue_bands[b0].centre_deg;
    float c1 = hue_bands[b1].centre_deg;
    if (c1 <= c0) c1 += 360.0f;
    if (h < c0) h += 360.0f;   // h before the first centre: wrapped segment

    float t = (h - c0) / (c1 - c0);
    float w0 = 0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * t));
    w[b0] = w0;
    w[b1] += 1.0f - w0;
}

namespace {

inline float smoothstep(float lo, float hi, float x)
{
    if (hi <= lo) return x >= hi ? 1.0f : 0.0f;
    float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

HueField compute_hue_field(const DemosaicRgbImage& rgb,
                           const float rgb_to_srgb[3][3],
                           const HueFieldParams& p)
{
    HueField f;
    f.width = rgb.width;
    f.height = rgb.height;
    const size_t n = static_cast<size_t>(rgb.width) * rgb.height;
    if (n == 0 || rgb.data.size() < n * 3) return f;

    // Linear sRGB → LMS (Oklab M1), folded with the camera matrix and the
    // 1/white_level normalisation.
    static const float m1[3][3] = {
        {0.4122214708f, 0.5363325363f, 0.0514459929f},
        {0.2119034982f, 0.6806995451f, 0.1073969566f},
        {0.0883024619f, 0.2817188376f, 0.6299787005f},
    };
    float to_srgb[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    if (rgb_to_srgb)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                to_srgb[i][j] = rgb_to_srgb[i][j];
    const float inv_wl = rgb.white_level > 0.0f ? 1.0f / rgb.white_level : 1.0f;
    float m[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) s += m1[i][k] * to_srgb[k][j];
            m[i][j] = s * inv_wl;
        }

    std::vector<float> L(n), A(n), B(n);
    const float* px = rgb.data.data();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = px[i * 3 + 0], g = px[i * 3 + 1], b = px[i * 3 + 2];
        float l  = std::cbrt(m[0][0] * r + m[0][1] * g + m[0][2] * b);
        float mm = std::cbrt(m[1][0] * r + m[1][1] * g + m[1][2] * b);
        float s  = std::cbrt(m[2][0] * r + m[2][1] * g + m[2][2] * b);
        L[i] = 0.2104542553f * l + 0.7936177850f * mm - 0.0040720468f * s;
        A[i] = 1.9779984951f * l - 2.4285922050f * mm + 0.4505937099f * s;
        B[i] = 0.0259040371f * l + 0.7827717662f * mm - 0.8086757660f * s;
    }

    if (p.radius > 0) {
        guided_filter(L.data(), A.data(), A.data(), f.width, f.height,
                      p.radius, p.epsilon);
        guided_filter(L.data(), B.data(), B.data(), f.width, f.height,
                      p.radius, p.epsilon);
    }

    f.hue.resize(n);
    f.weight.resize(n);
    constexpr float kTurn = 65536.0f / (2.0f * static_cast<float>(M_PI));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float a = A[i], b = B[i];
        float c = std::sqrt(a * a + b * b);
        float lum = L[i];
        float s = lum > 1e-4f ? smoothstep(p.chroma_lo, p.chroma_hi, c / lum)
                              : 0.0f;
        float ang = std::atan2(b, a);           // [-π, π]
        long q = std::lround(ang * kTurn);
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
    s = f.weight[i] * (1.0f / 65535.0f);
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
    constexpr float kS = 1.0f / 65535.0f;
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
    constexpr float kS = 1.0f / 65535.0f;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        out[i] = f.weight[i] * kS * lut[f.hue[i]];
    return out;
}

} // namespace raw_mono
