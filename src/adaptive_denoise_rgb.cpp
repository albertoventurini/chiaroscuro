#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/denoise.h"
#include "raw_mono/denoise_wavelet.h"
#include "raw_mono/gaussian_blur.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Overview ───────────────────────────────────────────────────────────
//
// Luminance noise is signal-dependent (shot noise: variance grows with
// brightness), so a single noise level for the whole frame is wrong in
// both directions.  We therefore:
//
//   1. Fit a noise model var(Y) = a*Y + b from the image itself.
//   2. Apply a generalised Anscombe transform (VST) so the noise becomes
//      approximately unit-variance everywhere.
//   3. Decompose with an à-trous wavelet and measure each band's noise
//      level directly (demosaiced noise is spatially correlated, so the
//      white-noise cascade factor under-estimates coarse-scale noise).
//   4. Build a structure map from local detail energy *relative to the
//      noise*: pure noise gives ratio ≈ 1, real texture gives ≫ 1.
//   5. Shrink each band with a locally adaptive BayesShrink threshold and
//      blend the result in by a per-pixel weight that falls to zero on
//      texture (Detail Protect = 1 → textured areas are left bit-exact).
//
// The image is updated by adding deltas, so wherever the weight is 0 the
// output equals the input exactly.

// ── Robust noise estimation ────────────────────────────────────────────

// Low quantiles of |x| estimate Gaussian σ while ignoring texture, which
// only adds large values.  P(|x| <= 0.3186σ) = 0.25; P(|x| <= 0.1257σ) = 0.10.
static constexpr float kQ25ToSigma = 1.0f / 0.31864f;
static constexpr float kQ10ToSigma = 1.0f / 0.12566f;

static float quantile_abs(std::vector<float>& v, float q)
{
    if (v.empty()) return 0.0f;
    size_t k = static_cast<size_t>(v.size() * q);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}
static float q25_abs(std::vector<float>& v) { return quantile_abs(v, 0.25f); }

// Lower-quartile noise estimate of a detail band, on a subsampled grid.
static float band_sigma(const float* d, int w, int h, int stride)
{
    std::vector<float> s;
    s.reserve(static_cast<size_t>(w / stride + 1) * (h / stride + 1));
    for (int y = 0; y < h; y += stride)
        for (int x = 0; x < w; x += stride)
            s.push_back(std::fabs(d[static_cast<size_t>(y) * w + x]));
    return q25_abs(s) * kQ25ToSigma;
}

struct NoiseModel {
    float a = 0.0f;   // pixel noise variance = a*Y + b
    float b = 0.0f;
    bool valid() const { return a > 0.0f || b > 0.0f; }
};

// Fit var = a*Y + b from finest-scale wavelet detail binned by local mean.
static NoiseModel fit_noise_model(const float* y_img, int w, int h, float wl)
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

    for (int y = 2; y < h - 2; y += stride) {
        for (int x = 2; x < w - 2; x += stride) {
            size_t i = static_cast<size_t>(y) * w + x;
            float m = mean[i];
            if (m <= 0.0f || m >= clip) continue;
            // sqrt spacing: finer bins in the shadows
            int b = static_cast<int>(std::sqrt(m / wl) * kBins);
            b = std::clamp(b, 0, kBins - 1);
            bins[b].push_back(std::fabs(y_img[i] - m));
            bin_level[b] += m;
        }
    }

    struct BinStat { double level, var, cnt; };
    std::vector<BinStat> stats;
    for (int b = 0; b < kBins; ++b) {
        size_t cnt = bins[b].size();
        if (cnt < 400) continue;
        double level = bin_level[b] / static_cast<double>(cnt);
        // Bins can be dominated by textured pixels at the same level, so
        // use the 10th percentile here.
        float sig = quantile_abs(bins[b], 0.10f) * kQ10ToSigma;
        double var = static_cast<double>(sig) * sig / kDetailVar;
        if (var > 0.0) stats.push_back({level, var, static_cast<double>(cnt)});
    }

    NoiseModel nm;
    if (stats.empty()) return nm;
    float min_var = 1e30f;
    for (const auto& st : stats) min_var = std::min(min_var, static_cast<float>(st.var));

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
        } else {
            nm.a = 0.0f;
            nm.b = static_cast<float>(sy / sw);
        }

        bool changed = false;
        for (size_t k = 0; k < stats.size(); ++k) {
            double pred = std::max(static_cast<double>(nm.a) * stats[k].level + nm.b,
                                   0.1 * min_var);
            bool k_keep = stats[k].var <= 1.3 * pred;
            if (k_keep != keep[k]) { keep[k] = k_keep; changed = true; }
        }
        if (!changed) break;
    }
    // Negative intercepts occur from black-level offsets; keep the
    // transform well-defined at Y = 0.
    nm.b = std::max(nm.b, 0.1f * min_var);
    return nm;
}

// Generalised Anscombe transform: var(f(Y)) ≈ 1.
static inline float vst_fwd(float y, const NoiseModel& nm)
{
    y = std::max(y, 0.0f);
    if (nm.a <= 0.0f) return y / std::sqrt(nm.b);
    return (2.0f / nm.a) * std::sqrt(nm.a * y + nm.b);
}

// Algebraic inverse.  The asymptotic bias correction is added separately,
// scaled by the denoise weight, so untouched pixels stay exact.
static inline float vst_inv(float f, const NoiseModel& nm)
{
    if (nm.a <= 0.0f) return f * std::sqrt(nm.b);
    f = std::max(f, 0.0f);
    float u = 0.5f * nm.a * f;
    return (u * u - nm.b) / nm.a;
}

// ── Adaptive luminance denoise ─────────────────────────────────────────

// Local energy window for band s: coarse bands are spatially correlated
// over ~spacing pixels, so they need a wider window for a stable estimate.
static float energy_radius(float structure_radius, int spacing)
{
    return structure_radius * std::max(1.0f, 0.5f * static_cast<float>(spacing));
}

static int choose_num_scales(int w, int h)
{
    int s = 0;
    int min_dim = std::min(w, h);
    while ((1 << (s + 1)) < min_dim / 4 && s < 6) ++s;
    return std::max(s, 1);
}

static constexpr int kStructureScales = 3;

// Returns per-pixel denoise weight in [0,1]; updates y in place.
static std::vector<float> denoise_luma_adaptive(
    std::vector<float>& y, int w, int h, float wl,
    const AdaptiveDenoiseParams& p, const float* shadow_map,
    NoiseModel& nm_out)
{
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> weight(n, 0.0f);

    NoiseModel nm = fit_noise_model(y.data(), w, h, wl);
    nm_out = nm;
    if (!nm.valid()) return weight;

    std::vector<float> f(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = vst_fwd(y[i], nm);

    const int num_scales = choose_num_scales(w, h);
    const int n_struct = std::min(kStructureScales, num_scales);
    const int stride = (n > 4'000'000) ? 3 : 1;

    std::vector<float> current(n), smoothed(n), tmp(n), d(n), energy(n), sq(n), local(n);
    std::vector<float> band_sig(num_scales, 0.0f);

    // Pass A: structure ratio r = mean_s (local energy_s / σ_s²) over the
    // finest scales.  Accumulated into `weight` (reused as scratch).
    std::copy(f.begin(), f.end(), current.begin());
    for (int s = 0; s < n_struct; ++s) {
        int spacing = 1 << s;
        detail::atrous_blur(current.data(), smoothed.data(), tmp.data(), w, h, spacing);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            d[i] = current[i] - smoothed[i];
            sq[i] = d[i] * d[i];
        }
        band_sig[s] = band_sigma(d.data(), w, h, stride);
        gaussian_blur(sq.data(), energy.data(), w, h,
                      energy_radius(p.structure_radius, spacing), tmp.data());
        float inv = band_sig[s] > 0.0f
                  ? 1.0f / (band_sig[s] * band_sig[s] * n_struct) : 0.0f;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) weight[i] += energy[i] * inv;
        std::swap(current, smoothed);
    }

    // Structure → weight.  excess = r - 1 is ≈ 0 for pure noise; it maps
    // through a smoothstep that is 0.5 at detail_threshold and reaches 1
    // (full protection, weight exactly 0) at twice that.
    const float thr = std::max(p.detail_threshold, 1e-3f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float excess = std::max(weight[i] - 1.0f, 0.0f);
        float structure = detail::smoothstep(0.0f, 2.0f * thr, excess);
        float strength = p.smooth_denoise;
        if (shadow_map) strength *= 1.0f + p.shadow_denoise * shadow_map[i];
        strength = std::clamp(strength, 0.0f, 1.0f);
        weight[i] = strength * std::clamp(1.0f - p.detail_protect * structure, 0.0f, 1.0f);
    }

    // Pass B: per band, locally adaptive BayesShrink, blended by weight.
    // Only the change Δf is accumulated.
    std::vector<float>& delta = sq;   // reuse
    std::fill(delta.begin(), delta.end(), 0.0f);
    std::copy(f.begin(), f.end(), current.begin());
    for (int s = 0; s < num_scales; ++s) {
        int spacing = 1 << s;
        detail::atrous_blur(current.data(), smoothed.data(), tmp.data(), w, h, spacing);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) d[i] = current[i] - smoothed[i];
        if (s >= n_struct) band_sig[s] = band_sigma(d.data(), w, h, stride);

        const float sn2 = band_sig[s] * band_sig[s];
        if (sn2 > 0.0f) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) energy[i] = d[i] * d[i];
            gaussian_blur(energy.data(), local.data(), w, h,
                          energy_radius(p.structure_radius, spacing), tmp.data());
            // Each band is also protected by its own detail-to-noise ratio:
            // a coarse coefficient in open sky near a branch still carries
            // that branch's edge, and shrinking it would leave a halo.
            const float inv_sn2 = 1.0f / sn2;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                float wt = weight[i];
                if (wt <= 0.0f) continue;
                float band_excess = std::max(local[i] * inv_sn2 - 1.0f, 0.0f);
                wt *= std::clamp(1.0f - p.detail_protect *
                                 detail::smoothstep(0.0f, 2.0f * thr, band_excess),
                                 0.0f, 1.0f);
                if (wt <= 0.0f) continue;
                float sx2 = std::max(local[i] - sn2, 0.0f);
                float x = d[i];
                float ax = std::fabs(x);
                float shrunk;
                if (sx2 <= 0.0f) {
                    shrunk = 0.0f;
                } else {
                    float t = sn2 / std::sqrt(sx2);
                    shrunk = ax <= t ? 0.0f : std::copysign(ax - t, x);
                }
                delta[i] += wt * (shrunk - x);
            }
        }
        std::swap(current, smoothed);
    }

    // Back to linear, as a delta on the original Y.  The +a/4 term is the
    // asymptotic bias correction of the algebraic inverse, applied only in
    // proportion to how much the pixel was denoised.
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        if (delta[i] == 0.0f) continue;
        float dy = vst_inv(f[i] + delta[i], nm) - vst_inv(f[i], nm)
                 + weight[i] * 0.25f * nm.a;
        y[i] += dy;
    }
    return weight;
}

// Per-pixel shadow map: 1 in deep shadows, 0 above threshold.
static std::vector<float> compute_shadow_map(
    const float* luminance, int w, int h, float shadow_threshold)
{
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> shadow(n, 0.0f);
    if (shadow_threshold <= 0.0f) return shadow;
    const float inv_thresh = 1.0f / shadow_threshold;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float t = std::clamp(luminance[i] * inv_thresh, 0.0f, 1.0f);
        shadow[i] = (1.0f - t) * (1.0f - t) * (1.0f + 2.0f * t);
    }
    return shadow;
}

// ── Public API ─────────────────────────────────────────────────────────

void adaptive_denoise_rgb(DemosaicRgbImage& rgb,
                          const AdaptiveDenoiseParams& params,
                          std::vector<float>* weight_out)
{
    if (weight_out) weight_out->clear();
    if (!params.is_active()) return;
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    const int w = rgb.width;
    const int h = rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    if (n == 0) return;

    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;
    const float wl = rgb.white_level > 0.0f ? rgb.white_level : 1.0f;
    const float offset = wl / 2.0f;

    std::vector<float> y_in(n), y(n);
    MonoImage cb, cr;
    cb.width = cr.width = w;
    cb.height = cr.height = h;
    cb.white_level = cr.white_level = wl;
    cb.data.resize(n);
    cr.data.resize(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = rgb.data[i * 3 + 0];
        float g = rgb.data[i * 3 + 1];
        float b = rgb.data[i * 3 + 2];
        float yy = kr * r + kg * g + kb * b;
        y_in[i] = y[i] = yy;
        cb.data[i] = std::clamp((b - yy) + offset, 0.0f, wl);
        cr.data[i] = std::clamp((r - yy) + offset, 0.0f, wl);
    }

    // Shadow map from heavily smoothed Y
    std::vector<float> shadow_map;
    if (params.shadow_denoise > 0.0f && params.shadow_threshold > 0.0f) {
        std::vector<float> lum(n);
        gaussian_blur(y.data(), lum.data(), w, h, 15.0f);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            lum[i] = std::clamp(lum[i] / wl, 0.0f, 1.0f);
        shadow_map = compute_shadow_map(lum.data(), w, h, params.shadow_threshold);
    }

    NoiseModel nm;
    std::vector<float> weight = denoise_luma_adaptive(
        y, w, h, wl, params,
        shadow_map.empty() ? nullptr : shadow_map.data(), nm);
    auto t1 = clock::now();

    // Chroma: uniform wavelet denoise, blended in by the same weight so
    // textured areas keep their exact RGB (the channel mixer and colour
    // filters read chroma, so chroma smoothing would alter mono detail).
    MonoImage y_mono;
    y_mono.width = w; y_mono.height = h; y_mono.white_level = wl;
    y_mono.data = y_in;
    float sigma = estimate_sigma_mad(y_mono);
    y_mono.data.clear();
    MonoImage cb_d, cr_d;
    if (sigma > 0.0f) {
        WaveletDenoiseParams wp;
        wp.strength = 1.5f;
        wp.edge_aware = false;
        cb_d = denoise_wavelet(cb, sigma, wp);
        cr_d = denoise_wavelet(cr, sigma, wp);
    }
    auto t2 = clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double mean_w = 0.0;
    for (float v : weight) mean_w += v;
    mean_w /= static_cast<double>(n);
    std::printf("  Adaptive denoise: noise var = %.4g*Y + %.4g  mean weight %.2f  "
                "luma %.0fms  chroma %.0fms\n",
                nm.a, nm.b, mean_w, ms(t0, t1), ms(t1, t2));

    const bool have_chroma = !cb_d.data.empty();
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float wt = weight[i];
        float dy = y[i] - y_in[i];
        float dcb = have_chroma ? wt * (cb_d.data[i] - cb.data[i]) : 0.0f;
        float dcr = have_chroma ? wt * (cr_d.data[i] - cr.data[i]) : 0.0f;
        if (dy == 0.0f && dcb == 0.0f && dcr == 0.0f) continue;
        float dr = dcr + dy;
        float db = dcb + dy;
        float dg = (dy - kr * dr - kb * db) / kg;
        rgb.data[i * 3 + 0] = std::clamp(rgb.data[i * 3 + 0] + dr, 0.0f, wl);
        rgb.data[i * 3 + 1] = std::clamp(rgb.data[i * 3 + 1] + dg, 0.0f, wl);
        rgb.data[i * 3 + 2] = std::clamp(rgb.data[i * 3 + 2] + db, 0.0f, wl);
    }

    if (weight_out) *weight_out = std::move(weight);
}

} // namespace raw_mono
