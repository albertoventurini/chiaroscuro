#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/gaussian_blur.h"
#include "noise_estimate.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

using namespace noise;

// ── Overview ───────────────────────────────────────────────────────────
//
// Luminance noise is signal-dependent (shot noise: variance grows with
// brightness), so a single noise level for the whole frame is wrong in
// both directions.  We therefore:
//
//   1. Measure a noise model var(Y) = a*Y + b in the flat blocks of the image.
//   2. Apply a generalised Anscombe transform (VST) so the noise becomes
//      approximately unit-variance everywhere.
//   3. Decompose with an à-trous wavelet.  Each band's noise follows from the
//      model and from how coarse the noise is, measured in the same blocks
//      (demosaicing and resampling make it coarser than white noise).
//   4. Build a structure map from local detail energy *relative to the
//      noise*: pure noise gives ratio ≈ 1, real texture gives ≫ 1.
//   5. Shrink each band with a locally adaptive BayesShrink threshold and
//      blend the result in by a per-pixel weight that falls to zero on
//      texture (Detail Protect = 1 → textured areas are left bit-exact).
//
// The image is updated by adding deltas, so wherever the weight is 0 the
// output equals the input exactly.

// Noise estimation (noise model, VST) lives in noise_estimate.h.


// ── Noise at every scale ───────────────────────────────────────────────
//
// Coarse bands of a real photo are mostly image content, even in regions
// that are flat at the finest scale (gradients, shading), so their noise
// cannot be measured from the image.  It is predicted instead:
//
//   1. After the VST the noise model says how strong the finest band's noise
//      is.  It is not measured again here: blocks picked for having little
//      fine detail are texture in a photo with few calm parts, and their
//      texture was then removed as noise (DEVLOG 2026-12-23).
//   2. measure_flat_noise() also gives the finest band's σ relative to that of
//      neighbour differences.  This depends only on how correlated the noise
//      is (demosaicing correlates it over a pixel or two).  Model the noise as
//      white noise through a separable [c, 1-2c, c] kernel and pick c to match.
//   3. Run the same decomposition on a synthetic patch of that noise and
//      scale its band σ's to the finest-band σ.

struct NoiseScales {
    std::vector<float> band;   // σ per plain à-trous band
    float hp = 0.0f;           // σ of the 3×3 high-pass (f - notch3(f))
    float corr = 0.0f;         // fitted correlation kernel coefficient c
};

static std::vector<float> synthetic_noise(int P, float c)
{
    std::vector<float> a(static_cast<size_t>(P) * P), t(a.size());
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : a) v = nd(rng);
    const float k0 = c, k1 = 1.0f - 2.0f * c;
    for (int y = 0; y < P; ++y)
        for (int x = 0; x < P; ++x) {
            int xl = detail::mirror(x - 1, P), xr = detail::mirror(x + 1, P);
            size_t r = static_cast<size_t>(y) * P;
            t[r + x] = k0 * a[r + xl] + k1 * a[r + x] + k0 * a[r + xr];
        }
    for (int y = 0; y < P; ++y) {
        int yu = detail::mirror(y - 1, P), yd = detail::mirror(y + 1, P);
        for (int x = 0; x < P; ++x)
            a[static_cast<size_t>(y) * P + x] =
                k0 * t[static_cast<size_t>(yu) * P + x] + k1 * t[static_cast<size_t>(y) * P + x]
                + k0 * t[static_cast<size_t>(yd) * P + x];
    }
    return a;
}

static float rms_interior(const std::vector<float>& v, int P, int margin)
{
    double s = 0.0; size_t c = 0;
    for (int y = margin; y < P - margin; ++y)
        for (int x = margin; x < P - margin; ++x) {
            double q = v[static_cast<size_t>(y) * P + x];
            s += q * q; ++c;
        }
    return c ? static_cast<float>(std::sqrt(s / c)) : 0.0f;
}

// Finest-band σ and neighbour-difference σ of a noise field (synthetic).
static void fine_stats(const std::vector<float>& a, int P, float& s_d0, float& s_diff)
{
    std::vector<float> b(a.size()), t(a.size()), d(a.size());
    detail::atrous_blur(a.data(), b.data(), t.data(), P, P, 1);
    for (size_t i = 0; i < a.size(); ++i) d[i] = a[i] - b[i];
    s_d0 = rms_interior(d, P, 8);
    double s = 0.0; size_t c = 0;
    for (int y = 8; y < P - 8; ++y)
        for (int x = 8; x < P - 8; ++x) {
            size_t i = static_cast<size_t>(y) * P + x;
            double dx = a[i + 1] - a[i];
            s += dx * dx; ++c;
        }
    s_diff = static_cast<float>(std::sqrt(s / c));
}

// `layer_to_diff`: FlatNoise::layer_to_diff.
static NoiseScales predict_noise_scales(float layer_to_diff, int num_scales)
{
    NoiseScales ns;
    ns.band.assign(num_scales, 0.0f);
    if (layer_to_diff <= 0.0f) return ns;
    const float target = layer_to_diff;

    // Fit the correlation coefficient c.
    constexpr int P = 512;
    constexpr int kCands = 37;                 // c = -0.15 … 0.30
    std::vector<float> errs(kCands);
    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < kCands; ++k) {
        auto a = synthetic_noise(P, -0.15f + 0.0125f * k);
        float sd0, sdiff;
        fine_stats(a, P, sd0, sdiff);
        errs[k] = std::fabs(sd0 / sdiff - target);
    }
    int best = static_cast<int>(std::min_element(errs.begin(), errs.end()) - errs.begin());
    float best_c = -0.15f + 0.0125f * best;
    ns.corr = best_c;

    // Band σ's of the fitted noise, scaled to the finest band.  Pixel noise is
    // 1 after the VST; the model converts with the same factor.
    auto a = synthetic_noise(P, best_c);
    std::vector<float> cur(a), sm(a.size()), t(a.size()), d(a.size());
    std::vector<float> syn(num_scales, 0.0f);
    for (int s = 0; s < num_scales; ++s) {
        int sp = 1 << s;
        detail::atrous_blur(cur.data(), sm.data(), t.data(), P, P, sp);
        for (size_t i = 0; i < a.size(); ++i) d[i] = cur[i] - sm[i];
        syn[s] = rms_interior(d, P, std::min(P / 4, 4 * sp));
        std::swap(cur, sm);
    }
    detail::notch_filter_3tap(a.data(), sm.data(), t.data(), P, P);
    for (size_t i = 0; i < a.size(); ++i) d[i] = a[i] - sm[i];
    const float syn_hp = rms_interior(d, P, 8);

    const float finest = detail::wavelet_layer_noise(LayerNoise::demosaiced_mono, 0, true);
    const float scale = syn[0] > 0.0f ? finest / syn[0] : 0.0f;
    for (int s = 0; s < num_scales; ++s) ns.band[s] = syn[s] * scale;
    ns.hp = syn_hp * scale;
    return ns;
}


// ── Adaptive luminance denoise ─────────────────────────────────────────
//
// The mask must hug texture outlines: any band of untouched noise around
// a branch or trunk shows as a halo against the cleaned sky.  Three things
// keep it tight:
//
//   * Texture is detected with a 3×3 high-pass (reach ±1 px), so an edge
//     reads as "detail" only on the pixels that actually touch it.
//   * That detail energy is averaged with a cross-bilateral filter: a
//     neighbour counts only if it looks alike in an edge-preserving,
//     low-noise guide.  The window can be large (a stable estimate in
//     flat sky) without reaching across an outline.
//   * The image is denoised in an edge-avoiding à-trous decomposition
//     (edge test from the measured noise of each level), so a coarse
//     coefficient in open sky next to a trunk holds sky noise only and
//     can be shrunk without leaving a tonal halo.

static int choose_num_scales(int w, int h)
{
    int s = 0;
    int min_dim = std::min(w, h);
    while ((1 << (s + 1)) < min_dim / 4 && s < 6) ++s;
    return std::max(s, 1);
}

// Per-pixel cap on detail energy (in noise-energy units) before it is
// averaged for the structure map.
static constexpr float kEnergyCap = 16.0f;

// BayesShrink noise level, in multiples of the measured band σ.
static constexpr float kShrinkSigma = 2.0f;

// Decomposition level used as the guide (smoothed twice, edges kept).
static constexpr int kGuideLevel = 2;

// Edge-avoiding à-trous step: B3 taps at `spacing`, each weighted down
// when it differs from the centre by more than 3 range-σ.  Separable
// (horizontal then vertical, 5 taps each) with a rational fall-off — the
// full 5×5 exp() version dominated the run time.  `tmp` is w*h scratch.
static void eaw_blur_fast(const float* src, float* dst, float* tmp, int w, int h,
                          int spacing, float range_sigma)
{
    constexpr float k1[5] = {1.0f / 16, 4.0f / 16, 6.0f / 16, 4.0f / 16, 1.0f / 16};
    const float inv = 1.0f / (range_sigma * range_sigma);
    auto wr = [inv](float dd) {
        float q = std::max(0.0f, dd * dd * inv - 9.0f);
        return 1.0f / (1.0f + q + 0.5f * q * q);
    };
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* r = src + static_cast<size_t>(y) * w;
        float* o = tmp + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const float g0 = r[x];
            float vs = 0.0f, ws = 0.0f;
            for (int b = 0; b < 5; ++b) {
                float gn = r[detail::mirror(x + (b - 2) * spacing, w)];
                float wt = k1[b] * wr(gn - g0);
                vs += wt * gn; ws += wt;
            }
            o[x] = vs / ws;
        }
    }
    #pragma omp parallel
    {
        std::vector<float> vs(w), ws(w);
        #pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const float* c = tmp + static_cast<size_t>(y) * w;
            std::fill(vs.begin(), vs.end(), 0.0f);
            std::fill(ws.begin(), ws.end(), 0.0f);
            for (int a = 0; a < 5; ++a) {
                const float* r = tmp + static_cast<size_t>(detail::mirror(y + (a - 2) * spacing, h)) * w;
                for (int x = 0; x < w; ++x) {
                    float wt = k1[a] * wr(r[x] - c[x]);
                    vs[x] += wt * r[x]; ws[x] += wt;
                }
            }
            float* o = dst + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) o[x] = vs[x] / ws[x];
        }
    }
}

// Separable cross-bilateral box average of `src` steered by `guide`.
// Range weight 1/(1 + (Δ/(3σ))⁴): flat for guide differences within the
// guide's noise, falling off fast beyond.
// Taps are taken every `step` px (coarse bands are smooth at that scale).
static void cross_bilateral_mean(const float* src, const float* guide, float* dst,
                                 float* tmp, int w, int h, int radius, int step,
                                 float guide_sigma)
{
    step = std::max(1, step);
    const float inv = 1.0f / std::max(9.0f * guide_sigma * guide_sigma, 1e-12f);
    auto wr = [inv](float d) { float q = d * d * inv; return 1.0f / (1.0f + q * q); };

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* g = guide + static_cast<size_t>(y) * w;
        const float* v = src + static_cast<size_t>(y) * w;
        float* o = tmp + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            float g0 = g[x], sw = 0.0f, sv = 0.0f;
            for (int dk = -radius; dk <= radius; dk += step) {
                int k = x + dk;
                if (k < 0 || k >= w) continue;
                float wt = wr(g[k] - g0);
                sw += wt; sv += wt * v[k];
            }
            o[x] = sv / sw;
        }
    }
    // Vertical pass row by row (contiguous memory), accumulating per x.
    #pragma omp parallel
    {
        std::vector<float> sw(w), sv(w);
        #pragma omp for schedule(static)
        for (int y = 0; y < h; ++y) {
            const float* g0r = guide + static_cast<size_t>(y) * w;
            std::fill(sw.begin(), sw.end(), 0.0f);
            std::fill(sv.begin(), sv.end(), 0.0f);
            for (int dk = -radius; dk <= radius; dk += step) {
                int k = y + dk;
                if (k < 0 || k >= h) continue;
                const float* gk = guide + static_cast<size_t>(k) * w;
                const float* tk = tmp + static_cast<size_t>(k) * w;
                for (int x = 0; x < w; ++x) {
                    float wt = wr(gk[x] - g0r[x]);
                    sw[x] += wt; sv[x] += wt * tk[x];
                }
            }
            float* o = dst + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) o[x] = sv[x] / sw[x];
        }
    }
}

// Returns per-pixel denoise weight in [0,1]; updates y in place.
static std::vector<float> denoise_luma_adaptive(
    std::vector<float>& y, int w, int h, const FlatNoise& nm,
    const AdaptiveDenoiseParams& p, const float* shadow_map,
    const Progress& progress)
{
    using clock = std::chrono::steady_clock;
    const bool timing = std::getenv("CHIAROSCURO_AD_TIMING") != nullptr;
    auto tp = clock::now();
    auto lap = [&](const char* what) {
        if (!timing) return;
        auto t = clock::now();
        std::printf("    [ad] %-12s %6.0f ms\n", what,
                    std::chrono::duration<double, std::milli>(t - tp).count());
        tp = t;
    };

    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> weight(n, 0.0f);

    if (!nm.valid()) return weight;

    std::vector<float> f(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) f[i] = vst_fwd(y[i], nm);
    lap("vst");

    const int num_scales = choose_num_scales(w, h);
    const int guide_level = std::min(kGuideLevel, num_scales);

    std::vector<float> current(n), smoothed(n), tmp(n), energy(n), local(n);

    // Noise σ of every band (and of the 3×3 high-pass); see
    // predict_noise_scales().  σ_level(s) is the noise left in the image
    // after s smoothings: the sum over the bands still in it.
    NoiseScales ns = predict_noise_scales(nm.layer_to_diff, num_scales);
    const std::vector<float>& band_sig = ns.band;
    std::vector<float> level_sig(num_scales + 1, 0.0f);
    for (int s = num_scales - 1; s >= 0; --s)
        level_sig[s] = std::sqrt(level_sig[s + 1] * level_sig[s + 1]
                                 + band_sig[s] * band_sig[s]);
    lap("band noise");

    // One blur and one shrink per band, about equal in cost.
    int steps_done = 0;
    auto step_done = [&] {
        progress.update(static_cast<float>(++steps_done) / (2 * num_scales));
    };

    // Edge-avoiding decomposition up to the guide level; those bands are
    // kept (the mask needs the guide before they can be shrunk).
    std::vector<std::vector<float>> fine(guide_level, std::vector<float>(n));
    auto eaw_step = [&](int s, std::vector<float>& band) {
        // Edge test at 2× the level's noise (flat to 6σ): noise peaks are
        // smoothed, only real edges stop the averaging.
        float rs = std::max(2.0f * level_sig[s], 1e-6f);
        eaw_blur_fast(current.data(), smoothed.data(), tmp.data(), w, h, 1 << s, rs);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) band[i] = current[i] - smoothed[i];
        std::swap(current, smoothed);
        step_done();
    };
    std::copy(f.begin(), f.end(), current.begin());
    for (int s = 0; s < guide_level; ++s) eaw_step(s, fine[s]);
    const std::vector<float> guide = current;
    const float g_sig = std::max(level_sig[guide_level], 1e-6f);
    lap("eaw fine");

    auto local_energy = [&](const std::vector<float>& band, int radius, int step) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) energy[i] = band[i] * band[i];
        cross_bilateral_mean(energy.data(), guide.data(), local.data(), tmp.data(),
                             w, h, radius, step, g_sig);
    };
    const int r_fine = std::max(1, static_cast<int>(std::lround(p.structure_radius)));
    // Coarse bands are correlated over their spacing: a window of ±3
    // spacings gives ~40 independent samples, enough that pure noise does
    // not read as detail.  The cross-bilateral weights keep it inside
    // outlines.
    auto band_radius = [&](int s) { return std::max(r_fine, 3 * (1 << s)); };

    // Structure: 3×3 high-pass energy relative to its noise.
    std::vector<float> d_box(n, 0.0f);
    {
        std::vector<float> hp(n);
        detail::notch_filter_3tap(f.data(), hp.data(), tmp.data(), w, h);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) hp[i] = f[i] - hp[i];
        float hp_sig = ns.hp;
        if (hp_sig > 0.0f) {
            float inv = 1.0f / (hp_sig * hp_sig);
            // Energy in noise units, capped before averaging: the pixels
            // touching a strong edge carry enormous energy and would
            // otherwise dominate the average of the sky beside it.  Real
            // texture has many high pixels and still averages high.
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i)
                energy[i] = std::min(hp[i] * hp[i] * inv, kEnergyCap);
            cross_bilateral_mean(energy.data(), guide.data(), local.data(), tmp.data(),
                                 w, h, 2 * r_fine, 1, g_sig);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) energy[i] = hp[i] * hp[i];
            // Plain 3×3 mean of the same energy (in `smoothed`, free now):
            // inside busy texture a pixel can find few look-alike
            // neighbours and read as flat; any strongly textured pixel
            // within ±1 px protects it.
            detail::notch_filter_3tap(energy.data(), smoothed.data(), tmp.data(), w, h);
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                weight[i] = local[i];
                d_box[i] = smoothed[i] * inv;
            }
        }
    }
    lap("structure");

    // Structure → weight.  excess = r - 1 is ≈ 0 for pure noise; it maps
    // through a smoothstep from a quarter of detail_threshold (pure-noise
    // fluctuations stay below it) to twice that (full protection, weight
    // exactly 0).  The 3×3 term needs stronger evidence (3–6× threshold):
    // it averages few pixels, so it must not fire on noise in open sky.
    const float thr = std::max(p.detail_threshold, 1e-3f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float excess = std::max(weight[i] - 1.0f, 0.0f);
        float excess_box = std::max(d_box[i] - 1.0f, 0.0f);
        float structure = std::max(
            detail::smoothstep(0.25f * thr, 2.0f * thr, excess),
            detail::smoothstep(3.0f * thr, 6.0f * thr, excess_box));
        float strength = p.smooth_denoise;
        if (shadow_map) strength *= 1.0f + p.shadow_denoise * shadow_map[i];
        strength = std::clamp(strength, 0.0f, 1.0f);
        weight[i] = strength * std::clamp(1.0f - p.detail_protect * structure, 0.0f, 1.0f);
    }

    // 3×3 median: drops isolated mask pixels (a lone protected pixel would
    // keep its noise in cleaned sky, a lone denoised one would pock
    // texture) while keeping outlines and lines ≥ 2 px wide — the texture
    // term is always ≥ 3 px wide, as the high-pass reaches ±1 px.
    {
        std::vector<float>& med = local;
        #pragma omp parallel for schedule(static)
        for (int yy = 0; yy < h; ++yy) {
            float v[9];
            for (int xx = 0; xx < w; ++xx) {
                int k = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ry = detail::mirror(yy + dy, h);
                    for (int dx = -1; dx <= 1; ++dx)
                        v[k++] = weight[static_cast<size_t>(ry) * w + detail::mirror(xx + dx, w)];
                }
                std::nth_element(v, v + 4, v + 9);
                med[static_cast<size_t>(yy) * w + xx] = v[4];
            }
        }
        weight.swap(med);
    }

    // Shrink one band: locally adaptive BayesShrink, blended by the pixel
    // weight and by the band's own detail-to-noise ratio (coarse detail
    // such as soft gradients is kept even where fine scales are flat).
    std::vector<float> delta(n, 0.0f);
    auto shrink_band = [&](const std::vector<float>& d, int s) {
        const float sn2 = band_sig[s] * band_sig[s];
        if (sn2 <= 0.0f) return;
        local_energy(d, band_radius(s), std::max(1, (1 << s) / 2));
        const float inv_sn2 = 1.0f / sn2;
        // The mask has already judged these pixels free of texture, so
        // the shrink is firm: noise level taken at kShrinkSigma × σ.
        const float shrink_n2 = kShrinkSigma * kShrinkSigma * sn2;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float wt = weight[i];
            if (wt <= 0.0f) continue;
            float band_excess = std::max(local[i] * inv_sn2 - 1.0f, 0.0f);
            wt *= std::clamp(1.0f - p.detail_protect *
                             detail::smoothstep(0.0f, 2.0f * thr, band_excess),
                             0.0f, 1.0f);
            if (wt <= 0.0f) continue;
            float sx2 = std::max(local[i] - shrink_n2, 0.0f);
            float x = d[i];
            float ax = std::fabs(x);
            float shrunk;
            if (sx2 <= 0.0f) {
                shrunk = 0.0f;
            } else {
                float t = shrink_n2 / std::sqrt(sx2);
                shrunk = ax <= t ? 0.0f : std::copysign(ax - t, x);
            }
            delta[i] += wt * (shrunk - x);
        }
    };
    lap("median");
    for (int s = 0; s < guide_level; ++s) { shrink_band(fine[s], s); step_done(); lap("shrink band"); }
    fine.clear();
    fine.shrink_to_fit();
    d_box.clear();
    d_box.shrink_to_fit();

    // Coarse bands: continue the decomposition from the guide level.
    std::vector<float> d(n);
    for (int s = guide_level; s < num_scales; ++s) {
        eaw_step(s, d);
        lap("eaw coarse");
        shrink_band(d, s);
        step_done();
        lap("shrink band");
    }
    lap("shrink");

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

// Smooth one chroma plane with a cascade of edge-avoiding blurs.  `sigma` is
// the luminance noise; chroma noise is about half of it, so the blur averages
// chroma differences up to 6× their own noise and stops at real colour edges.
// It must not cross them: the denoise weight is high right up to an outline,
// and a plain blur carried the object's colour tens of pixels into the sky,
// which a filter or the hue mixer turned into a bright band.
static std::vector<float> smooth_chroma(const std::vector<float>& in, int w, int h,
                                        float sigma, const Progress& progress)
{
    std::vector<float> cur(in), out(in.size()), tmp(in.size());
    const int num_scales = choose_num_scales(w, h);
    float rs = sigma;
    for (int s = 0; s < num_scales; ++s) {
        eaw_blur_fast(cur.data(), out.data(), tmp.data(), w, h, 1 << s, rs);
        cur.swap(out);
        rs *= 0.8535f;   // less noise is left after each level
        progress.update(static_cast<float>(s + 1) / num_scales);
    }
    return cur;
}

// ── Public API ─────────────────────────────────────────────────────────

void adaptive_denoise_rgb(DemosaicRgbImage& rgb,
                          const AdaptiveDenoiseParams& params,
                          std::vector<float>* weight_out,
                          const Progress& progress)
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

    std::vector<float> y_in(n), y(n);
    std::vector<float> cb(n), cr(n);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float r = rgb.data[i * 3 + 0];
        float g = rgb.data[i * 3 + 1];
        float b = rgb.data[i * 3 + 2];
        float yy = kr * r + kg * g + kb * b;
        y_in[i] = y[i] = yy;
        cb[i] = b - yy;
        cr[i] = r - yy;
    }

    // The shares of the time are measured; only the progress uses them.
    constexpr float kShadowPart = 0.15f, kNoisePart = 0.35f;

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

    progress.update(kShadowPart);

    MonoImage y_mono;
    y_mono.width = w; y_mono.height = h; y_mono.white_level = wl;
    y_mono.data = std::move(y_in);
    const FlatNoise nm = measure_flat_noise(y_mono, &rgb,
                                            progress.part(kShadowPart, kNoisePart));
    y_in = std::move(y_mono.data);

    std::vector<float> weight = denoise_luma_adaptive(
        y, w, h, nm, params,
        shadow_map.empty() ? nullptr : shadow_map.data(),
        progress.part(kNoisePart, 0.65f));
    auto t1 = clock::now();

    // Chroma: smoothed, blended in by the same weight so textured areas
    // keep their exact RGB (the channel mixer and colour filters read
    // chroma, so chroma smoothing would alter mono detail).
    // One range for the whole image: the finest band's noise at the median
    // brightness.
    float sigma = 0.0f;
    if (nm.valid()) {
        std::vector<float> level(y_in);
        std::nth_element(level.begin(), level.begin() + n / 2, level.end());
        sigma = std::sqrt(nm.a * std::max(level[n / 2], 0.0f) + nm.b)
              * detail::wavelet_layer_noise(LayerNoise::demosaiced_mono, 0, true);
    }
    const bool have_chroma = sigma > 0.0f;
    std::vector<float> cb_d, cr_d;
    if (have_chroma) {
        cb_d = smooth_chroma(cb, w, h, sigma, progress.part(0.65f, 0.82f));
        cr_d = smooth_chroma(cr, w, h, sigma, progress.part(0.82f, 1.0f));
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

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        float wt = weight[i];
        float dy = y[i] - y_in[i];
        float dcb = have_chroma ? wt * (cb_d[i] - cb[i]) : 0.0f;
        float dcr = have_chroma ? wt * (cr_d[i] - cr[i]) : 0.0f;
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
