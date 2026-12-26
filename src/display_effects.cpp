#include "raw_mono/display_effects.h"
#include "raw_mono/gaussian_blur.h"
#include "raw_mono/fast_local_laplacian.h"
#include "raw_mono/local_laplacian.h"
#include "raw_mono/fourier_local_laplacian.h"
#include "ll_common.h"
#include "pyramid.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Fine details / local contrast (Local Laplacian) ─────────────────────

static constexpr int FINE_DETAIL_LEVELS = 3;  // levels 0-2

// Runs a zoned filter on the lightness of a linear [0, 1] image; ll_common.h
// says why.  GPU twin: dispatch_fourier_llf().
template <typename Filter>
static void filter_lightness(MonoImage& img, Filter&& filter)
{
    const size_t n = img.data.size();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        img.data[i] = ll_detail::lightness_from_linear(img.data[i]);
    filter();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        img.data[i] = ll_detail::linear_from_lightness(img.data[i]);
}

static void filter_levels(MonoImage& img, const ZonedAlpha& za,
                          int level_begin, int level_end, int llf_mode)
{
    filter_lightness(img, [&] {
        if (llf_mode == 1)
            apply_local_laplacian_zoned(img, za, level_begin, level_end);
        else if (llf_mode == 2)
            fourier_local_laplacian_zoned(img, za, level_begin, level_end);
        else
            fast_local_laplacian_zoned(img, za, level_begin, level_end);
    });
}

void apply_fine_details(MonoImage& img, const FineDetailsParams& params,
                        int llf_mode)
{
    if (params.is_zero()) return;
    ZonedAlpha za;
    za.global = params.global;
    for (int z = 0; z < 4; ++z)
        za.zones[z] = params[z];
    filter_levels(img, za, 1, FINE_DETAIL_LEVELS, llf_mode);
}

void apply_local_contrast(MonoImage& img, const LocalContrastParams& params,
                          int llf_mode)
{
    if (params.is_zero()) return;
    ZonedAlpha za;
    za.global = params.global;
    for (int z = 0; z < 4; ++z)
        za.zones[z] = params[z];
    int total = auto_levels(img.width, img.height);
    filter_levels(img, za, FINE_DETAIL_LEVELS, total, llf_mode);
}

void apply_fine_details_and_local_contrast(MonoImage& img,
                                           const FineDetailsParams& fine,
                                           const LocalContrastParams& contrast,
                                           int llf_mode)
{
    if (llf_mode == 2) {
        ZonedAlpha za_fine;
        za_fine.global = fine.global;
        for (int z = 0; z < 4; ++z)
            za_fine.zones[z] = fine[z];

        ZonedAlpha za_contrast;
        za_contrast.global = contrast.global;
        for (int z = 0; z < 4; ++z)
            za_contrast.zones[z] = contrast[z];

        int total = auto_levels(img.width, img.height);
        filter_lightness(img, [&] {
            fourier_local_laplacian_zoned_fused(img,
                za_fine, 1, FINE_DETAIL_LEVELS,
                za_contrast, FINE_DETAIL_LEVELS, total);
        });
    } else {
        apply_fine_details(img, fine, llf_mode);
        apply_local_contrast(img, contrast, llf_mode);
    }
}

// ── USM halo suppression ────────────────────────────────────────────────
// Reinhard-style soft-clip: linear near zero, asymptotes to ±knee.
// Preserves fine texture while compressing large edge overshoots.
static constexpr float USM_KNEE = 0.2f;

static inline float soft_clip_detail(float d)
{
    return d / (1.0f + std::abs(d) / USM_KNEE);
}

// ── Noise-free base for the USM ─────────────────────────────────────────
// The image with its pixel scale (below about DETAIL_BASE_SIGMA) removed
// where the detail mask finds only noise.  Structure and Clarity take their
// boost from this instead of from the image, so noise is not amplified.
// Empty when there is no mask.  Twin: usm_base.comp.
static std::vector<float> usm_base(const MonoImage& img,
                                   const std::vector<float>* detail)
{
    if (!detail || detail->size() != img.data.size()) return {};
    std::vector<float> base(img.data.size());
    gaussian_blur(img.data.data(), base.data(), img.width, img.height,
                  DETAIL_BASE_SIGMA);
    const size_t n = base.size();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        base[i] += (*detail)[i] * (img.data[i] - base[i]);
    return base;
}

// ── Structure (mid-frequency micro-contrast) ────────────────────────────

void apply_structure(MonoImage& img, const StructureParams& params,
                     const std::vector<float>* detail_mask)
{
    if (params.is_zero()) return;

    int n = img.width * img.height;
    std::vector<float> blurred(n);
    gaussian_blur(img.data.data(), blurred.data(), img.width, img.height, params.radius);
    const std::vector<float> base = usm_base(img, detail_mask);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float v = img.data[i];
        // v is linear, but its zone is that of the finished photo: gamma
        // only encodes it for the display.
        float w[NUM_ZONE_GROUPS];
        zone_group_weights(zone_from_linear(v), w);
        float strength = params.global;
        for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
            strength += params[g] * w[g];
        // Clamp combined strength to [-1, +1] to prevent halo artifacts
        // from excessive USM when global + zone contributions stack up.
        strength = std::clamp(strength, -1.0f, 1.0f);
        const float src = (strength > 0.0f && !base.empty()) ? base[i] : v;
        img.data[i] = std::clamp(v + strength * soft_clip_detail(src - blurred[i]),
                                 0.0f, 1.0f);
    }
}

// ── Local contrast / clarity ────────────────────────────────────────────

void apply_clarity(MonoImage& img, float amount, float radius,
                   const std::vector<float>* detail_mask)
{
    if (amount == 0.0f)
        return;

    int n = img.width * img.height;
    std::vector<float> blurred(n);
    gaussian_blur(img.data.data(), blurred.data(), img.width, img.height, radius);
    std::vector<float> base;
    if (amount > 0.0f) base = usm_base(img, detail_mask);
    const std::vector<float>& src = base.empty() ? img.data : base;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        float detail = soft_clip_detail(src[i] - blurred[i]);
        img.data[i] = std::clamp(img.data[i] + amount * detail, 0.0f, 1.0f);
    }
}

// ── Wavelet CbDL (Contrast by Detail Levels) ───────────────────────────

// B3-spline kernel: [1/16, 4/16, 6/16, 4/16, 1/16], separable.
static void atrous_blur_cbdl(const float* src, float* dst, float* tmp,
                              int w, int h, int spacing)
{
    constexpr float K0 = 1.0f / 16.0f, K1 = 4.0f / 16.0f, K2 = 6.0f / 16.0f;
    auto mir = [](int p, int sz) { return p < 0 ? -p : (p >= sz ? 2*(sz-1)-p : p); };

    // Horizontal: src → tmp
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            tmp[y*w + x] = K0*src[y*w + mir(x-2*spacing, w)]
                         + K1*src[y*w + mir(x-spacing, w)]
                         + K2*src[y*w + x]
                         + K1*src[y*w + mir(x+spacing, w)]
                         + K0*src[y*w + mir(x+2*spacing, w)];
    // Vertical: tmp → dst
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        int y0 = mir(y-2*spacing, h), y1 = mir(y-spacing, h);
        int y3 = mir(y+spacing, h),   y4 = mir(y+2*spacing, h);
        for (int x = 0; x < w; ++x)
            dst[y*w + x] = K0*tmp[y0*w+x] + K1*tmp[y1*w+x]
                         + K2*tmp[y*w+x]
                         + K1*tmp[y3*w+x] + K0*tmp[y4*w+x];
    }
}

void apply_wavelet_cbdl(MonoImage& img, const WaveletCbDLParams& params)
{
    if (params.is_zero()) return;

    int n = img.width * img.height;
    std::vector<float> smooth_prev(img.data.begin(), img.data.end());
    std::vector<float> smooth_curr(n);
    std::vector<float> tmp(n);

    for (int k = 0; k < WAVELET_CBDL_LEVELS; ++k) {
        int spacing = 1 << k;
        atrous_blur_cbdl(smooth_prev.data(), smooth_curr.data(), tmp.data(),
                         img.width, img.height, spacing);

        float gain_m1 = 2.0f * params[k];  // gain - 1 = (1 + 2*slider) - 1
        if (gain_m1 != 0.0f) {
            float knee = 0.1f / std::sqrt(1.0f + static_cast<float>(k));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                float d = smooth_prev[i] - smooth_curr[i];
                float det = d / (1.0f + std::abs(d) / knee);
                img.data[i] = std::clamp(img.data[i] + gain_m1 * det, 0.0f, 1.0f);
            }
        }

        std::swap(smooth_prev, smooth_curr);
    }
}

// ── sRGB gamma encoding ─────────────────────────────────────────────────

static float srgb_transfer(float x)
{
    if (x <= 0.0031308f)
        return 12.92f * x;
    else
        return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
}

void apply_srgb_gamma(MonoImage& img)
{
    // Build LUT for [0, 1] → [0, 1]
    constexpr int LUT_SIZE = 4096;
    float lut[LUT_SIZE];
    for (int i = 0; i < LUT_SIZE; ++i) {
        float x = static_cast<float>(i) / (LUT_SIZE - 1);
        lut[i] = srgb_transfer(x);
    }

    float scale = LUT_SIZE - 1;

    for (float& px : img.data) {
        float idx_f = std::clamp(px, 0.0f, 1.0f) * scale;
        int idx = static_cast<int>(idx_f);
        if (idx >= LUT_SIZE - 1) {
            px = lut[LUT_SIZE - 1];
        } else {
            float frac = idx_f - idx;
            px = lut[idx] + frac * (lut[idx + 1] - lut[idx]);
        }
    }
}

// ── Split tone helpers ──────────────────────────────────────────────────

static void hsv_to_rgb_cpu(float h, float s, float v,
                           float& r, float& g, float& b)
{
    if (s <= 0.0f) { r = g = b = v; return; }
    float hh = h / 60.0f;
    if (hh >= 6.0f) hh = 0.0f;
    int i = static_cast<int>(hh);
    float f = hh - i;
    float p = v * (1.0f - s);
    float q = v * (1.0f - s * f);
    float t = v * (1.0f - s * (1.0f - f));
    switch (i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default:r = v; g = p; b = q; break;
    }
}

void apply_split_tone_rgb(float v, const SplitToneParams& st,
                          float& r, float& g, float& b)
{
    // Global, then the four groups.  The zone is that of the grey tone, before
    // the tint darkens it: as on a toned print, the tint follows the image.
    float weight[1 + NUM_ZONE_GROUPS] = { 1.0f };
    zone_group_weights(zone_from_srgb(v), weight + 1);

    // Light each tint takes away from a white pixel, per channel.
    float dr = 0.0f, dg = 0.0f, db = 0.0f, sum = 0.0f;
    for (int z = 0; z < 5; ++z) {
        float w = weight[z] * st.zone(z).saturation;
        if (w <= 0.0f) continue;
        float tr, tg, tb;
        hsv_to_rgb_cpu(st.zone(z).hue, 1.0f, 1.0f, tr, tg, tb);
        dr += w * (1.0f - tr);
        dg += w * (1.0f - tg);
        db += w * (1.0f - tb);
        sum += w;
    }

    float scale = v / std::max(sum, 1.0f);
    r = v - scale * dr;
    g = v - scale * dg;
    b = v - scale * db;
}

} // namespace raw_mono
