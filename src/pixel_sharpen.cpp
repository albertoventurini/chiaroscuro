#include "raw_mono/pixel_sharpen.h"
#include "noise_estimate.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// ── Overview ───────────────────────────────────────────────────────────
//
// The sharpening kernel boosts the pixel-scale high-pass
//     d = x - mean8(x)
// by g = k / (1 - k), i.e. out = (x - k*mean8) / (1 - k).  On its own that
// amplifies noise wherever there is no detail to sharpen (sky, skin, out of
// focus areas) and overshoots on high-contrast edges.  Two refinements:
//
//   1. Detail mask.  The same high-pass is measured in the variance-
//      stabilised image, where noise is ~unit everywhere, and compared with
//      its noise σ (measured in flat blocks, see noise_estimate.h).  Local
//      energy that is no more than noise gets no sharpening; clear detail
//      gets the full amount.
//   2. Overshoot limit.  Results above the 3×3 maximum or below the 3×3
//      minimum are compressed in log space towards at most a factor
//      (1 + kOvershoot) beyond it.  Fine detail keeps its boost (twig peaks
//      rise a little past their neighbours), but a dark branch against
//      bright sky is no longer crushed to black and bright edges do not
//      ring.

namespace {

// Mirror without repeating the edge sample: -1 -> 1, n -> n-2.
inline int mirror1(int i, int n)
{
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

// Per-pixel energy cap (noise-energy units) before averaging: the pixels
// touching a strong edge would otherwise spread "detail" into the flat
// area beside it.
constexpr float kEnergyCap = 16.0f;

// Mask ramp on the 5×5 mean of the energy ratio.  Pure noise averages 1
// (fluctuating by roughly ±0.3 over 25 correlated samples); the ramp starts
// above that and reaches full strength at 3× the noise energy.
constexpr float kMaskLo = 1.4f;
constexpr float kMaskHi = 3.0f;

// Largest factor by which a result may exceed its 3×3 max (or fall short of
// its 3×3 min), approached softly.
constexpr float kOvershoot = 0.25f;

// 5×5 box mean, separable, mirrored borders.  tmp: w*h scratch.
void box5(const float* src, float* dst, float* tmp, int w, int h)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* r = src + static_cast<size_t>(y) * w;
        float* o = tmp + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float s = 0.0f;
            for (int k = -2; k <= 2; ++k) s += r[detail::mirror(x + k, w)];
            o[x] = s * 0.2f;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* r[5];
        for (int k = -2; k <= 2; ++k)
            r[k + 2] = tmp + static_cast<size_t>(detail::mirror(y + k, h)) * w;
        float* o = dst + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x)
            o[x] = (r[0][x] + r[1][x] + r[2][x] + r[3][x] + r[4][x]) * 0.2f;
    }
}

// x - mean of the 8 neighbours.
void highpass8(const float* src, float* dst, int w, int h)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* up = src + static_cast<size_t>(mirror1(y - 1, h)) * w;
        const float* mid = src + static_cast<size_t>(y) * w;
        const float* dn = src + static_cast<size_t>(mirror1(y + 1, h)) * w;
        float* o = dst + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int l = mirror1(x - 1, w), r = mirror1(x + 1, w);
            const float sum8 = up[l] + up[x] + up[r] + mid[l] + mid[r]
                             + dn[l] + dn[x] + dn[r];
            o[x] = mid[x] - 0.125f * sum8;
        }
    }
}

// Soft limit of v beyond [lo, hi] (both >= 0): the excess ratio e is
// mapped through L * tanh(e / L) in log space, L = ln(1 + kOvershoot).
inline float limit_overshoot(float v, float lo, float hi)
{
    static const float L = std::log1p(kOvershoot);
    if (v > hi && hi > 0.0f) {
        const float e = std::log(v / hi);
        return hi * std::exp(L * std::tanh(e / L));
    }
    if (v < lo) {
        if (lo <= 0.0f) return std::max(v, 0.0f);
        const float e = v > 0.0f ? std::log(lo / v) : 1e6f;
        return lo * std::exp(-L * std::tanh(e / L));
    }
    return std::max(v, 0.0f);
}

} // namespace

DetailNoise estimate_detail_noise(const MonoImage& img, const Progress& progress)
{
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (w < 64 || h < 64) return {};

    float wl = img.white_level;
    if (wl <= 0.0f) {
        for (float v : img.data) wl = std::max(wl, v);
        if (wl <= 0.0f) return {};
    }
    const noise::NoiseModel nm = noise::fit_noise_model(img.data.data(), w, h, wl);
    if (!nm.valid()) return {};
    progress.set(0.5f);

    std::vector<float> f(n), a(n), b(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = noise::vst_fwd(img.data[i], nm);

    // Flat blocks from the finest à-trous band, as in adaptive denoise.
    detail::atrous_blur(f.data(), a.data(), b.data(), w, h, 1);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) a[i] = f[i] - a[i];
    progress.set(0.7f);
    const noise::FlatBlocks flat = noise::find_flat_blocks(a.data(), w, h);
    progress.set(0.8f);

    highpass8(f.data(), a.data(), w, h);
    const float sig = noise::band_sigma(a.data(), w, h, flat);
    if (!(sig > 0.0f)) return {};
    return {nm.a, nm.b, sig};
}

std::vector<float> detail_mask(const MonoImage& img, const DetailNoise& dn)
{
    const int w = img.width, h = img.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (!dn.valid() || w < 8 || h < 8) return {};
    const noise::NoiseModel nm{dn.a, dn.b};
    const float inv = 1.0f / (dn.sigma * dn.sigma);

    std::vector<float> f(n), a(n), b(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = noise::vst_fwd(img.data[i], nm);
    highpass8(f.data(), a.data(), w, h);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = std::min(a[i] * a[i] * inv, kEnergyCap);
    box5(f.data(), a.data(), b.data(), w, h);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = detail::smoothstep(kMaskLo, kMaskHi, a[i]);
    return f;
}

std::vector<float> detail_mask(const MonoImage& img)
{
    return detail_mask(img, estimate_detail_noise(img));
}

void pixel_sharpen(MonoImage& img, float amount, std::vector<float>* mask_out,
                   const Progress& progress)
{
    if (mask_out) mask_out->clear();
    if (amount <= 0.0f || img.width < 2 || img.height < 2) return;
    const float k = std::min(amount, PIXEL_SHARPEN_MAX);
    const float g = k / (1.0f - k);

    const int W = img.width;
    const int H = img.height;
    // The shares of the time are measured; only the progress uses them.
    const DetailNoise noise = estimate_detail_noise(img, progress.part(0.0f, 0.7f));
    progress.update(0.7f);
    std::vector<float> mask = detail_mask(img, noise);
    progress.update(0.85f);
    const bool have_mask = mask.size() == img.data.size();
    const std::vector<float> src = img.data;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        const float* up = &src[static_cast<size_t>(mirror1(r - 1, H)) * W];
        const float* mid = &src[static_cast<size_t>(r) * W];
        const float* dn = &src[static_cast<size_t>(mirror1(r + 1, H)) * W];
        float* out = &img.data[static_cast<size_t>(r) * W];
        for (int c = 0; c < W; ++c) {
            const float m = have_mask ? mask[static_cast<size_t>(r) * W + c] : 1.0f;
            if (m <= 0.0f) continue;
            const int cl = mirror1(c - 1, W);
            const int cr = mirror1(c + 1, W);
            const float nb[8] = {up[cl], up[c], up[cr], mid[cl], mid[cr],
                                 dn[cl], dn[c], dn[cr]};
            const float x = mid[c];
            float sum8 = 0.0f, lo = x, hi = x;
            for (float v : nb) { sum8 += v; lo = std::min(lo, v); hi = std::max(hi, v); }
            const float v = x + m * g * (x - 0.125f * sum8);
            out[c] = limit_overshoot(v, std::max(lo, 0.0f), std::max(hi, 0.0f));
        }
    }
    if (mask_out) {
        if (have_mask) *mask_out = std::move(mask);
        else mask_out->assign(img.data.size(), 1.0f);
    }
}

} // namespace raw_mono
