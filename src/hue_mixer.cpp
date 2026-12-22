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

// ── Blend fit ────────────────────────────────────────────────────────────

namespace {

// Mean of each step×step block (partial blocks at the edges).
void block_mean(const float* src, const float* mul, int w, int h, int step,
                int lw, int lh, float* dst)
{
#pragma omp parallel for schedule(static)
    for (int by = 0; by < lh; ++by) {
        const int y0 = by * step, y1 = std::min(h, y0 + step);
        for (int bx = 0; bx < lw; ++bx) {
            const int x0 = bx * step, x1 = std::min(w, x0 + step);
            double s = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const size_t i = size_t(y) * w + x;
                    s += mul ? double(src[i]) * mul[i] : src[i];
                }
            dst[size_t(by) * lw + bx] = float(s / ((y1 - y0) * (x1 - x0)));
        }
    }
}

} // namespace

BlendFitGuide blend_fit_guide(const float* lum, int width, int height,
                              const BlendFitParams& p)
{
    BlendFitGuide g;
    g.width = width; g.height = height;
    g.step = std::max(1, p.subsample);
    g.lw = (width + g.step - 1) / g.step;
    g.lh = (height + g.step - 1) / g.step;
    g.lradius = std::max(1, (p.radius + g.step / 2) / g.step);
    const size_t n = size_t(width) * height, ln = size_t(g.lw) * g.lh;
    float peak = 0.0f;
    for (size_t i = 0; i < n; ++i) peak = std::max(peak, lum[i]);
    g.scale = peak > 0.0f ? 1.0f / peak : 1.0f;
    g.lum.resize(n);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) g.lum[i] = std::max(lum[i], 0.0f) * g.scale;
    g.mean.resize(ln); g.var.resize(ln);
    std::vector<float> tmp(ln);
    block_mean(g.lum.data(), nullptr, width, height, g.step, g.lw, g.lh, g.mean.data());
    block_mean(g.lum.data(), g.lum.data(), width, height, g.step, g.lw, g.lh, g.var.data());
    box_mean(g.mean.data(), g.mean.data(), tmp.data(), g.lw, g.lh, g.lradius);
    box_mean(g.var.data(), g.var.data(), tmp.data(), g.lw, g.lh, g.lradius);
    for (size_t i = 0; i < ln; ++i)
        g.var[i] = std::max(g.var[i] - g.mean[i] * g.mean[i], 0.0f);
    return g;
}

namespace {

// One line fit per coarse window, then a and b averaged over windows.
// wt (full resolution, optional) weights each pixel's contribution.
void fit_lines(const BlendFitGuide& G, const std::vector<float>& gain,
               const std::vector<float>* wt, float epsilon,
               std::vector<float>& A, std::vector<float>& B,
               std::vector<float>* gmin, std::vector<float>* gmax)
{
    const int w = G.width, h = G.height, lw = G.lw, lh = G.lh, s = G.step;
    const size_t ln = size_t(lw) * lh;
    std::vector<float> sF(ln), sLF(ln), sW, sL, sLL, tmp(ln);
    if (wt) { sW.resize(ln); sL.resize(ln); sLL.resize(ln); }
    if (gmin) { gmin->resize(ln); gmax->resize(ln); }
#pragma omp parallel for schedule(static)
    for (int by = 0; by < lh; ++by) {
        const int y0 = by * s, y1 = std::min(h, y0 + s);
        for (int bx = 0; bx < lw; ++bx) {
            const int x0 = bx * s, x1 = std::min(w, x0 + s);
            double f = 0, lf = 0, ww = 0, l = 0, ll = 0;
            float lo = gain[size_t(y0) * w + x0], hi = lo;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const size_t i = size_t(y) * w + x;
                    const double L = G.lum[i], c = wt ? (*wt)[i] : 1.0;
                    const double F = L * gain[i];
                    f += c * F;
                    lf += c * F * L;
                    if (wt) { ww += c; l += c * L; ll += c * L * L; }
                    lo = std::min(lo, gain[i]);
                    hi = std::max(hi, gain[i]);
                }
            const double k = 1.0 / ((y1 - y0) * (x1 - x0));
            const size_t c = size_t(by) * lw + bx;
            sF[c] = float(f * k);
            sLF[c] = float(lf * k);
            if (wt) { sW[c] = float(ww * k); sL[c] = float(l * k); sLL[c] = float(ll * k); }
            if (gmin) { (*gmin)[c] = lo; (*gmax)[c] = hi; }
        }
    }
    const int r = G.lradius;
    box_mean(sF.data(), sF.data(), tmp.data(), lw, lh, r);
    box_mean(sLF.data(), sLF.data(), tmp.data(), lw, lh, r);
    if (wt) {
        box_mean(sW.data(), sW.data(), tmp.data(), lw, lh, r);
        box_mean(sL.data(), sL.data(), tmp.data(), lw, lh, r);
        box_mean(sLL.data(), sLL.data(), tmp.data(), lw, lh, r);
    }
    A.resize(ln); B.resize(ln);
    for (size_t i = 0; i < ln; ++i) {
        float mL, var, mF, mLF;
        if (wt) {
            const float W = sW[i];
            mL = sL[i] / W;
            var = std::max(sLL[i] / W - mL * mL, 0.0f);
            mF = sF[i] / W;
            mLF = sLF[i] / W;
        } else {
            mL = G.mean[i]; var = G.var[i]; mF = sF[i]; mLF = sLF[i];
        }
        float a, b;
        if (mL > 0.0f) {
            // Slope pulled towards the window's mean gain where contrast is low.
            const float e = epsilon * mL * mL;
            a = (mLF - mL * mF + e * (mF / mL)) / (var + e);
            b = mF - a * mL;
        } else {
            a = 1.0f;   // black window: F is 0 whatever the gain
            b = 0.0f;
        }
        A[i] = a;
        B[i] = b;
    }
    box_mean(A.data(), A.data(), tmp.data(), lw, lh, r);
    box_mean(B.data(), B.data(), tmp.data(), lw, lh, r);
}

// Bilinear position of full-resolution coordinate p on the coarse grid
// (coarse sample i sits at (i+0.5)·step − 0.5).
struct Tap { int i0, i1; float t; };
Tap coarse_tap(int p, int step, int n)
{
    const float f = std::clamp((p + 0.5f) / step - 0.5f, 0.0f, float(n - 1));
    const int i0 = std::min(int(f), n - 1);
    return {i0, std::min(i0 + 1, n - 1), f - i0};
}

} // namespace

void blend_fit_gain(const BlendFitGuide& G, std::vector<float>& gain, const BlendFitParams& p)
{
    const int w = G.width, h = G.height, lw = G.lw, lh = G.lh;
    const size_t n = size_t(w) * h, ln = size_t(lw) * lh;
    if (gain.size() != n) return;
    std::vector<float> A, B, gmin, gmax;
    fit_lines(G, gain, nullptr, p.epsilon, A, B, &gmin, &gmax);

    std::vector<Tap> xt(w);
    for (int x = 0; x < w; ++x) xt[x] = coarse_tap(x, G.step, lw);
    auto lerp2 = [&](const std::vector<float>& v, const Tap& ty, const Tap& tx) {
        const float top = v[size_t(ty.i0) * lw + tx.i0] * (1 - tx.t) + v[size_t(ty.i0) * lw + tx.i1] * tx.t;
        const float bot = v[size_t(ty.i1) * lw + tx.i0] * (1 - tx.t) + v[size_t(ty.i1) * lw + tx.i1] * tx.t;
        return top * (1 - ty.t) + bot * ty.t;
    };

    for (int it = 0; p.robust && it < p.robust_iterations; ++it) {
        // Weight each pixel by its agreement with the previous fit.
        std::vector<float> wt(n);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < h; ++y) {
            const Tap ty = coarse_tap(y, G.step, lh);
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                const float L = G.lum[i];
                const float fit = lerp2(A, ty, xt[x]) * L + lerp2(B, ty, xt[x]);
                const float tau = p.robust_scale * (std::max(fit, 0.0f) + 0.01f);
                const float r = (L * gain[i] - fit) / tau;
                wt[i] = 1.0f / (1.0f + r * r);
            }
        }
        fit_lines(G, gain, &wt, p.epsilon, A, B, nullptr, nullptr);
    }

    // Gain range over each window: a blend's gain is a weighted mean of its
    // components' gains, so the result stays inside the range present.
    {
        const int r = G.lradius;
        std::vector<float> lo(ln), hi(ln);
#pragma omp parallel for schedule(static)
        for (int y = 0; y < lh; ++y)
            for (int x = 0; x < lw; ++x) {
                float a = gmin[size_t(y) * lw + x], b = gmax[size_t(y) * lw + x];
                for (int j = std::max(0, y - r); j <= std::min(lh - 1, y + r); ++j)
                    for (int i = std::max(0, x - r); i <= std::min(lw - 1, x + r); ++i) {
                        a = std::min(a, gmin[size_t(j) * lw + i]);
                        b = std::max(b, gmax[size_t(j) * lw + i]);
                    }
                lo[size_t(y) * lw + x] = a;
                hi[size_t(y) * lw + x] = b;
            }
        gmin.swap(lo);
        gmax.swap(hi);
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const Tap ty = coarse_tap(y, G.step, lh);
        for (int x = 0; x < w; ++x) {
            const Tap& tx = xt[x];
            const size_t c00 = size_t(ty.i0) * lw + tx.i0, c01 = size_t(ty.i0) * lw + tx.i1,
                         c10 = size_t(ty.i1) * lw + tx.i0, c11 = size_t(ty.i1) * lw + tx.i1;
            const float lo = std::min(std::min(gmin[c00], gmin[c01]), std::min(gmin[c10], gmin[c11]));
            const float hi = std::max(std::max(gmax[c00], gmax[c01]), std::max(gmax[c10], gmax[c11]));
            const size_t i = size_t(y) * w + x;
            const float L = G.lum[i], a = lerp2(A, ty, tx);
            const float g = L > 0.0f ? (a * L + lerp2(B, ty, tx)) / L : a;
            gain[i] = std::clamp(g, lo, hi);
        }
    }
}

} // namespace raw_mono
