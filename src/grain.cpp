#include "raw_mono/grain.h"

#include <algorithm>
#include <cmath>

// Particle-model grain. Ported from Spektrafilm (GPL-3.0),
// src/spektrafilm/model/grain.py, adapted to one channel; see grain.h.
//
// Every function below has a GLSL twin in src/shaders/display_chain.comp.
// Keep the two in step: same constants, same operation order.

namespace raw_mono {

namespace {

// Particle area scales of the three sizes (Spektrafilm's sub-layers). A
// layer with area scale s has n/s particles per sample and blobs sqrt(s)
// times the cell size.
constexpr int   kNumLayers = 3;
constexpr float kLayerScale[kNumLayers] = {2.0f, 1.0f, 0.5f};

// Particles per sample at amount 1 for the scale-1 layer; n = kN0 / amount².
constexpr float kN0 = 24.0f;

// Clumpiness 1 → lognormal sigma of the clumping field.
constexpr float kClumpSigmaMax = 0.12f;

// Tonal bias b → p' = p^gamma, gamma = exp(-kBiasK * b).
constexpr float kBiasK = 1.0f;

constexpr uint32_t kClumpLayer = 7u;

inline uint32_t hash32(uint32_t x)
{
    // lowbias32 (Chris Wellons)
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Approximately standard-normal lattice value: Irwin–Hall sum of the four
// bytes of hash32(ix + row_hash), standardised; row_hash =
// hash32(iy + hash32(layer + seed)). Integer-exact on CPU and GPU.
inline float lattice_gauss(int ix, uint32_t row_hash)
{
    uint32_t h = hash32(static_cast<uint32_t>(ix) + row_hash);
    uint32_t s = (h & 0xffu) + ((h >> 8) & 0xffu)
               + ((h >> 16) & 0xffu) + (h >> 24);
    // mean 4 × 127.5 = 510; sd = sqrt(4 × (256² - 1) / 12) = 147.80
    return (static_cast<float>(s) - 510.0f) * (1.0f / 147.80054f);
}

// Standard normal CDF. Abramowitz & Stegun 7.1.26 erf (|error| < 1.5e-7).
inline float normal_cdf(float z)
{
    float x = std::fabs(z) * 0.70710678f;
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    float erfc_x = poly * std::exp(-x * x);
    return z >= 0.0f ? 1.0f - 0.5f * erfc_x : 0.5f * erfc_x;
}

inline float srgb_decode(float v)
{
    return v <= 0.04045f ? v * (1.0f / 12.92f)
                         : std::pow((v + 0.055f) * (1.0f / 1.055f), 2.4f);
}

inline float srgb_encode(float x)
{
    return x <= 0.0031308f ? 12.92f * x
                           : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

// Peak over display values of the display-space grain standard deviation
// per unit 1/sqrt(n), for tonal exponent gamma. Used to keep the peak grain
// strength independent of tonal bias.
double peak_display_sd(double gamma)
{
    double peak = 0.0;
    for (int i = 0; i < 1024; ++i) {
        double v = (i + 0.5) / 1024.0;
        double L = v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
        double dLdv = v <= 0.04045 ? 1.0 / 12.92
                    : 2.4 / 1.055 * std::pow((v + 0.055) / 1.055, 1.4);
        double D = -std::log10(std::max(L, 1e-6));
        double p = std::clamp(D / kGrainDensityMax, 0.0, 1.0);
        double pp = std::pow(p, gamma);
        double dvdD = std::log(10.0) * L / dLdv;
        double sd = dvdD * kGrainDensityMax
                  * std::sqrt(pp * (1.0 - kGrainUniformity * pp));
        peak = std::max(peak, sd);
    }
    return peak;
}

} // namespace

float grain_field(int x, int y, float spacing_px, uint32_t seed,
                  uint32_t layer)
{
    // Pixel centre in lattice units; Gaussian kernel of sigma 0.5 lattice
    // units over the 4×4 nearest lattice points, normalised to unit variance.
    float inv = 1.0f / spacing_px;
    float px = (static_cast<float>(x) + 0.5f) * inv;
    float py = (static_cast<float>(y) + 0.5f) * inv;
    float flx = std::floor(px);
    float fly = std::floor(py);
    int ix = static_cast<int>(flx);
    int iy = static_cast<int>(fly);
    float fx = px - flx;
    float fy = py - fly;

    float wx[4], wy[4];
    for (int k = 0; k < 4; ++k) {
        float dx = fx - static_cast<float>(k - 1);
        float dy = fy - static_cast<float>(k - 1);
        wx[k] = std::exp(-2.0f * dx * dx);
        wy[k] = std::exp(-2.0f * dy * dy);
    }

    float sum = 0.0f;
    float sx2 = 0.0f, sy2 = 0.0f;
    for (int k = 0; k < 4; ++k) {
        sx2 += wx[k] * wx[k];
        sy2 += wy[k] * wy[k];
    }
    uint32_t layer_hash = hash32(layer + seed);
    for (int j = 0; j < 4; ++j) {
        uint32_t row_hash = hash32(static_cast<uint32_t>(iy + j - 1) + layer_hash);
        float row = 0.0f;
        for (int i = 0; i < 4; ++i)
            row += wx[i] * lattice_gauss(ix + i - 1, row_hash);
        sum += wy[j] * row;
    }
    return sum / std::sqrt(sx2 * sy2);
}

float grain_poisson_quantile(float mu, float z)
{
    if (mu >= kGrainApproxMu) {
        float s = std::sqrt(mu);
        return std::max(mu + s * (z + (z * z - 1.0f) / (6.0f * s)), -0.5f);
    }
    // Inverse CDF made continuous: within step k >= 1 the value rises
    // linearly from k - 1 to k; the k = 0 step is flat at 0; adding q / 2
    // (q = 1 - P0) restores the mean to mu and joins the steps. The spread
    // vanishes as mu → 0, so pure white stays clean. Its variance is
    // q (mu + 1/3 - q/4) in closed form; rescaling about mu restores
    // Poisson's variance mu exactly.
    float u = normal_cdf(z);
    float p0 = std::exp(-mu);
    float pk = p0;
    float cdf = pk;
    int k = 0;
    // kmax guards against float saturation of the CDF in the far tail.
    int kmax = std::min(64, static_cast<int>(mu + 7.0f * std::sqrt(mu) + 8.0f));
    while (u > cdf && k < kmax) {
        ++k;
        pk *= mu / static_cast<float>(k);
        cdf += pk;
    }
    float q = 1.0f - p0;
    float x = 0.5f * q;
    if (k > 0) {
        float t = std::clamp((u - (cdf - pk)) / std::max(pk, 1e-30f), 0.0f, 1.0f);
        x += static_cast<float>(k - 1) + t;
    }
    float var_c = q * (mu + 1.0f / 3.0f - 0.25f * q);
    return mu + (x - mu) * std::sqrt(mu / std::max(var_c, 1e-12f));
}

GrainModel make_grain_model(const GrainParams& params, float output_width_px,
                            uint64_t image_seed)
{
    GrainModel m;
    if (!params.is_active() || output_width_px <= 0.0f)
        return m;

    float amount = std::clamp(params.amount, 1e-3f, 1.0f);
    float bias = std::clamp(params.tonal_bias, -1.0f, 1.0f);
    m.gamma = std::exp(-kBiasK * bias);

    // Particle count from amount; tonal bias moves the response without
    // changing its peak strength.
    double norm = peak_display_sd(m.gamma) / peak_display_sd(1.0);
    m.n_particles = static_cast<float>(kN0 / (amount * amount) * norm * norm);

    m.cell_px = std::max(params.size * output_width_px, 0.5f);
    m.clump_sigma = std::clamp(params.clumpiness, 0.0f, 1.0f) * kClumpSigmaMax;

    uint64_t seed = params.seed > 0 ? static_cast<uint64_t>(params.seed)
                                    : image_seed;
    if (seed == 0) seed = 42;
    m.seed = hash32(static_cast<uint32_t>(seed ^ (seed >> 32)));
    m.active = true;
    return m;
}

float grain_pixel(float v, int x, int y, const GrainModel& m)
{
    float L = srgb_decode(std::clamp(v, 0.0f, 1.0f));
    float D = -std::log2(std::max(L, 1e-6f)) * 0.30103f;   // -log10
    float p = std::clamp(D * (1.0f / kGrainDensityMax), 0.0f, 1.0f);
    float pp = p > 0.0f ? std::pow(p, m.gamma) : 0.0f;

    float dev = 0.0f;
    if (pp > 0.0f) {
        float sat = 1.0f - kGrainUniformity * pp;
        for (int i = 0; i < kNumLayers; ++i) {
            float s = kLayerScale[i];
            float n = m.n_particles / s;
            float z = grain_field(x, y, m.cell_px * std::sqrt(s), m.seed,
                                  static_cast<uint32_t>(i));
            float X = grain_poisson_quantile(n * pp / sat, z);
            dev += X * kGrainDensityMax * sat / n - pp * kGrainDensityMax;
        }
        dev *= 1.0f / static_cast<float>(kNumLayers);
    }

    float Dg = D + dev;
    if (m.clump_sigma > 0.0f) {
        float zc = grain_field(x, y, m.cell_px, m.seed, kClumpLayer);
        Dg *= std::exp(m.clump_sigma * zc - 0.5f * m.clump_sigma * m.clump_sigma);
    }

    float Lg = std::min(std::exp2(-Dg * 3.3219281f), 1.0f);  // 10^-Dg
    return std::clamp(srgb_encode(Lg), 0.0f, 1.0f);
}

void apply_grain(MonoImage& img, const GrainParams& params,
                 uint64_t image_seed, float output_width_px)
{
    GrainModel m = make_grain_model(params, output_width_px, image_seed);
    if (!m.active)
        return;

    const int w = img.width;
    const int h = img.height;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float* row = img.data.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x)
            row[x] = grain_pixel(row[x], x, y, m);
    }
}

} // namespace raw_mono
