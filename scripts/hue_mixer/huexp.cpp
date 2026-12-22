// huexp: hue mixer experiments (doc/TASK_HUE_MIXER.md).
//
//   huexp synth <raw> [factor]   E1: smoothing and chroma ramp vs noise
//   huexp time  <raw>            E2: hue field and per-drag cost, full size
//   huexp real  <raw> <outdir>   visual check: mono with a mix, PGM crops
//
// E1.  The sample, demosaiced and downsampled (4x by default, so that its
// own noise is small next to the added noise), is the clean scene.  It
// is mosaicked with Poisson-Gaussian noise and demosaiced again (RCD).  The
// reference is the mixer gain of the clean scene with no smoothing (same
// chroma ramp); each candidate field is measured on the noisy RCD output.
// Error = log2(gain) difference in EV: RMSE over all pixels, flat pixels,
// edge pixels (top 10 % clean luminance gradient) and dark pixels (clean
// luminance < 3 % of white), and the 99th percentile over flat pixels
// (blotches).
//
// Build:
//   cmake -S scripts/hue_mixer -B build-huexp && cmake --build build-huexp -j4

#include "pipeline_runner.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/guided_filter.h"
#include "raw_mono/hue_mixer.h"
#include "raw_mono/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace raw_mono;

static ProcessedImage load(const char* path)
{
    Options o;
    o.quiet = true;
    o.no_sidecar = true;
    o.lens_correction = std::getenv("HUEXP_LENS") != nullptr;
    return load_and_process(path, o);
}

static DemosaicRgbImage downsample(const DemosaicRgbImage& in, int f)
{
    DemosaicRgbImage o;
    o.width = in.width / f; o.height = in.height / f; o.white_level = in.white_level;
    o.data.assign(size_t(o.width) * o.height * 3, 0.f);
    #pragma omp parallel for
    for (int y = 0; y < o.height; ++y)
        for (int x = 0; x < o.width; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0;
                for (int j = 0; j < f; ++j)
                    for (int i = 0; i < f; ++i)
                        s += in.data[(size_t(y * f + j) * in.width + x * f + i) * 3 + c];
                o.data[(size_t(y) * o.width + x) * 3 + c] = s / (f * f);
            }
    return o;
}

// RGGB mosaic with Poisson-Gaussian noise var = a*x + b.
static ProcessingBuffer mosaic(const DemosaicRgbImage& c, float a, float b, uint64_t seed)
{
    ProcessingBuffer buf;
    buf.width = c.width; buf.height = c.height;
    buf.filters = 0x94949494;   // RGGB
    buf.white_level = c.white_level;
    buf.data.resize(size_t(c.width) * c.height);
    #pragma omp parallel for
    for (int y = 0; y < c.height; ++y) {
        std::mt19937_64 rng(seed * 1000003 + y);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int x = 0; x < c.width; ++x) {
            int ch = (y & 1) == 0 ? ((x & 1) == 0 ? 0 : 1) : ((x & 1) == 0 ? 1 : 2);
            float v = c.data[(size_t(y) * c.width + x) * 3 + ch];
            float s = std::sqrt(std::max(a * std::max(v, 0.f) + b, 0.f));
            buf.data[size_t(y) * c.width + x] = v + s * nd(rng);
        }
    }
    return buf;
}

static std::vector<float> log2_gain(const HueField& f, const HueMixParams& mix)
{
    auto g = compute_hue_mix_gain(f, mix);
    for (auto& v : g) v = std::log2(v);
    return g;
}

struct Masks { std::vector<uint8_t> flat, edge, dark; };

static Masks make_masks(const DemosaicRgbImage& clean)
{
    MonoImage y = desaturate_rgb(clean);
    const int W = y.width, H = y.height;
    const size_t n = size_t(W) * H;
    std::vector<float> grad(n, 0.f);
    for (int r = 1; r < H - 1; ++r)
        for (int c = 1; c < W - 1; ++c) {
            size_t i = size_t(r) * W + c;
            float gx = y.data[i + 1] - y.data[i - 1];
            float gy = y.data[i + W] - y.data[i - W];
            // Relative gradient: edges in shadows count as much as in highlights.
            grad[i] = std::sqrt(gx * gx + gy * gy) / (y.data[i] + 0.01f * y.white_level);
        }
    std::vector<float> s = grad;
    std::nth_element(s.begin(), s.begin() + n * 9 / 10, s.end());
    float hi = s[n * 9 / 10];
    std::nth_element(s.begin(), s.begin() + n / 2, s.end());
    float med = s[n / 2];
    Masks m;
    m.flat.resize(n); m.edge.resize(n); m.dark.resize(n);
    for (size_t i = 0; i < n; ++i) {
        m.edge[i] = grad[i] >= hi;
        m.flat[i] = grad[i] <= med;
        m.dark[i] = y.data[i] < 0.03f * y.white_level;
    }
    return m;
}

struct Err { double all, flat, edge, dark, p99; };

static Err compare(const std::vector<float>& a, const std::vector<float>& ref, const Masks& m)
{
    double s[4] = {}; size_t k[4] = {};
    std::vector<float> flat_abs;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - ref[i], d2 = d * d;
        s[0] += d2; ++k[0];
        if (m.flat[i]) { s[1] += d2; ++k[1]; flat_abs.push_back(std::fabs(float(d))); }
        if (m.edge[i]) { s[2] += d2; ++k[2]; }
        if (m.dark[i]) { s[3] += d2; ++k[3]; }
    }
    auto r = [&](int j) { return k[j] ? std::sqrt(s[j] / k[j]) : 0.0; };
    size_t q = flat_abs.size() * 99 / 100;
    std::nth_element(flat_abs.begin(), flat_abs.begin() + q, flat_abs.end());
    return {r(0), r(1), r(2), r(3), flat_abs.empty() ? 0.0 : flat_abs[q]};
}

static HueMixParams mix_alternating()
{
    HueMixParams m;
    for (int b = 0; b < kHueBands; ++b) m.ev[b] = (b % 2) ? -2.0f : 2.0f;
    return m;
}

static HueMixParams mix_sky()
{
    HueMixParams m;
    m.ev[find_hue_band("aqua")] = -1.0f;
    m.ev[find_hue_band("blue")] = -2.0f;
    m.ev[find_hue_band("orange")] = 0.5f;
    m.ev[find_hue_band("green")] = 1.0f;
    return m;
}

static int synth(const char* raw, int factor)
{
    ProcessedImage pi = load(raw);
    DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, factor);
    Masks masks = make_masks(clean);
    std::printf("E1: %dx%d, white %.0f\n", clean.width, clean.height, clean.white_level);

    struct Ramp { float lo, hi; };
    const Ramp ramps[] = {{0.01f, 0.05f}, {0.02f, 0.08f}, {0.04f, 0.12f}};
    const int radii[] = {0, 2, 4, 8, 16};
    const float epss[] = {1e-4f, 1e-3f, 1e-2f};
    struct Lvl { const char* name; float a, b; };
    const Lvl lvls[] = {{"no noise", 0, 0}, {"ISO 200-like", 0.17f, 6.f},
                        {"ISO 1600-like", 1.36f, 25.f}, {"ISO 6400-like", 5.4f, 100.f}};
    struct Mix { const char* name; HueMixParams p; };
    const Mix mixes[] = {{"alternating ±2", mix_alternating()}, {"sky", mix_sky()}};

    for (const auto& ramp : ramps) {
        HueFieldParams rp;
        rp.radius = 0;
        rp.chroma_lo = ramp.lo; rp.chroma_hi = ramp.hi;
        HueField ref_field = compute_hue_field(clean, pi.rgb_to_srgb, rp);
        std::vector<float> ref[2];
        for (int k = 0; k < 2; ++k) {
            ref[k] = log2_gain(ref_field, mixes[k].p);
            double ss = 0;
            for (float v : ref[k]) ss += double(v) * v;
            std::printf("ramp %.2f–%.2f, %s: reference RMS %.4f EV\n", ramp.lo,
                        ramp.hi, mixes[k].name, std::sqrt(ss / ref[k].size()));
        }

        for (const auto& lvl : lvls) {
            ProcessingBuffer buf = mosaic(clean, lvl.a, lvl.b, 11);
            DemosaicRgbImage d = rcd_demosaic_native(buf).rgb;
            std::printf("\n== ramp %.2f–%.2f, %s\n", ramp.lo, ramp.hi, lvl.name);
            std::printf("  %3s %7s   %-16s  RMSE EV all   flat   edge   dark   flat p99\n",
                        "r", "eps", "mix");
            for (int r : radii) {
                for (float eps : epss) {
                    if (r == 0 && eps != epss[0]) continue;
                    HueFieldParams p = rp;
                    p.radius = r; p.epsilon = eps;
                    HueField f = compute_hue_field(d, pi.rgb_to_srgb, p);
                    for (int k = 0; k < 2; ++k) {
                        Err e = compare(log2_gain(f, mixes[k].p), ref[k], masks);
                        std::printf("  %3d %7.0e   %-16s  %.4f %.4f %.4f %.4f   %.4f\n",
                                    r, r ? eps : 0.0f, mixes[k].name,
                                    e.all, e.flat, e.edge, e.dark, e.p99);
                    }
                    std::fflush(stdout);
                }
            }
        }
    }
    return 0;
}

static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

static int timing(const char* raw)
{
    ProcessedImage pi = load(raw);
    const auto& rgb = pi.base_rgb;
    std::printf("E2: %dx%d\n", rgb.width, rgb.height);
    HueFieldParams p;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        HueField f = compute_hue_field(rgb, pi.rgb_to_srgb, p);
        double t_field = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        auto g = compute_hue_mix_gain(f, mix_sky());
        double t_gain = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        auto lut = hue_mix_lut(mix_sky());
        double t_lut = ms_since(t0);
        std::printf("  field %.0f ms, gain %.1f ms (lut %.1f ms)\n", t_field, t_gain, t_lut);
    }
    return 0;
}

static void write_pgm(const std::string& path, const MonoImage& m,
                      int x0, int y0, int w, int h)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P5\n%d %d\n255\n", w, h);
    std::vector<uint8_t> row(w);
    for (int y = y0; y < y0 + h; ++y) {
        for (int x = 0; x < w; ++x) {
            float v = m.data[size_t(y) * m.width + x0 + x] / m.white_level;
            v = std::clamp(v * 2.0f, 0.0f, 1.0f);   // +1 EV for viewing
            v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
            row[x] = uint8_t(std::lround(v * 255));
        }
        std::fwrite(row.data(), 1, w, f);
    }
    std::fclose(f);
}

static int real(const char* raw, const char* outdir, int cx, int cy)
{
    ProcessedImage pi = load(raw);
    const auto& rgb = pi.base_rgb;
    MonoImage neutral = desaturate_rgb(rgb);
    const int W = rgb.width, H = rgb.height;
    struct Cfg { const char* name; int median; int radius; float eps; };
    const Cfg cfgs[] = {{"r0", 0, 0, 0}, {"r4", 0, 4, 1e-3f}, {"r8", 0, 8, 1e-3f},
                        {"m2r4", 2, 4, 1e-3f}, {"m3r4", 3, 4, 1e-3f}, {"m3r8", 3, 8, 1e-3f}};
    for (const auto& c : cfgs) {
        HueFieldParams p;
        p.radius = c.radius; p.epsilon = c.eps;   // c.median: option removed
        HueField f = compute_hue_field(rgb, pi.rgb_to_srgb, p);
        auto g = compute_hue_mix_gain(f, std::getenv("HUEXP_SKY") ? mix_sky() : mix_alternating());
        MonoImage out = neutral;
        for (size_t i = 0; i < out.data.size(); ++i)
            out.data[i] = std::min(out.data[i] * g[i], out.white_level);
        std::string base = std::string(outdir) + "/" + c.name;
        write_pgm(base + "_crop.pgm", out, std::clamp(cx, 0, W - 600), std::clamp(cy, 0, H - 450), 600, 450);
    }
    write_pgm(std::string(outdir) + "/neutral_crop.pgm", neutral,
              std::clamp(cx, 0, W - 600), std::clamp(cy, 0, H - 450), 600, 450);
    return 0;
}

// ── Local colour unmixing (prototype) ───────────────────────────────────
//
// In chromaticity (r, g) = (R, G) / (R+G+B) a blend of two colours lies on
// the segment between them, at a position set by their intensity shares,
// and a blend with black keeps its chromaticity.  Pure colours come from
// pixels whose chromaticity is locally uniform (k-means per 16 px tile over
// a 48 px region); each non-pure pixel is explained as a mix of the two
// nearby pure colours whose segment passes closest to it, and gets the
// blend of their gains weighted by their luminance shares.  Depends only on
// the image: per drag it is two gain lookups per pixel.
struct UnmixParams {
    int   tile = 16, margin = 16, k = 4;
    float pure_k = 2.0f;   // pure: local chroma std < pure_k × median std
    float fit_k  = 3.0f;   // accept a mix within fit_k × that tolerance
};

static std::vector<float> unmix_gain(const DemosaicRgbImage& rgb, const float (*m)[3],
                                     const HueMixParams& mix, int hue_r,
                                     std::vector<uint8_t>* label = nullptr,
                                     const UnmixParams& up = {})
{
    const int W = rgb.width, H = rgb.height;
    const size_t n = size_t(W) * H;
    HueFieldParams hp; hp.radius = hue_r;
    std::vector<float> g0 = compute_hue_mix_gain(compute_hue_field(rgb, m, hp), mix);
    if (g0.empty()) g0.assign(n, 1.0f);
    const float floorS = 1e-3f * rgb.white_level;
    std::vector<float> cr(n), cg(n), S(n);
    for (size_t i = 0; i < n; ++i) {
        const float R = std::max(rgb.data[i * 3], 0.0f), G = std::max(rgb.data[i * 3 + 1], 0.0f),
                    B = std::max(rgb.data[i * 3 + 2], 0.0f), t = R + G + B;
        S[i] = t;
        cr[i] = t > floorS ? R / t : 1.0f / 3; cg[i] = t > floorS ? G / t : 1.0f / 3;
    }
    // Local chromaticity spread over 5x5.
    std::vector<float> mr(n), mg(n), vr(n), vg(n), tmp(n), sd(n);
    for (size_t i = 0; i < n; ++i) { vr[i] = cr[i] * cr[i]; vg[i] = cg[i] * cg[i]; }
    box_mean(cr.data(), mr.data(), tmp.data(), W, H, 2);
    box_mean(cg.data(), mg.data(), tmp.data(), W, H, 2);
    box_mean(vr.data(), vr.data(), tmp.data(), W, H, 2);
    box_mean(vg.data(), vg.data(), tmp.data(), W, H, 2);
    std::vector<float> sample;
    for (size_t i = 0; i < n; ++i) {
        sd[i] = std::sqrt(std::max(vr[i] - mr[i] * mr[i] + vg[i] - mg[i] * mg[i], 0.0f));
        if (i % 7 == 0 && S[i] > 10 * floorS) sample.push_back(sd[i]);
    }
    float med = 0.003f;
    if (!sample.empty()) {
        std::nth_element(sample.begin(), sample.begin() + sample.size() / 2, sample.end());
        med = sample[sample.size() / 2];
    }
    const float tau = std::max(0.003f, up.pure_k * med), tau_fit = up.fit_k * tau;
    std::vector<uint8_t> pure(n);
    for (size_t i = 0; i < n; ++i) pure[i] = sd[i] < tau && S[i] > 10 * floorS;

    const int T = up.tile, M = up.margin, K = up.k;
    const int tw = (W + T - 1) / T, th = (H + T - 1) / T;
    std::vector<float> cen(size_t(tw) * th * K * 2);
    std::vector<int> nk(size_t(tw) * th, 0);
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < tw * th; ++t) {
        const int tx = t % tw, ty = t / tw;
        const int x0 = std::max(0, tx * T - M), x1 = std::min(W, tx * T + T + M);
        const int y0 = std::max(0, ty * T - M), y1 = std::min(H, ty * T + T + M);
        std::vector<float> pr, pg, pw;
        for (int y = y0; y < y1; y += 2)
            for (int x = x0; x < x1; x += 2) {
                const size_t i = size_t(y) * W + x;
                if (pure[i]) { pr.push_back(cr[i]); pg.push_back(cg[i]); pw.push_back(S[i]); }
            }
        if (pr.empty()) continue;
        const size_t np = pr.size();
        double wt = 0, ar = 0, ag = 0;
        for (size_t j = 0; j < np; ++j) { wt += pw[j]; ar += pw[j] * pr[j]; ag += pw[j] * pg[j]; }
        float c[8][2]; int kk = 1;
        c[0][0] = float(ar / wt); c[0][1] = float(ag / wt);
        // Farthest-point seeds, then weighted k-means.
        while (kk < K) {
            float best = 0; size_t bj = 0;
            for (size_t j = 0; j < np; ++j) {
                float d = 1e9f;
                for (int q = 0; q < kk; ++q)
                    d = std::min(d, std::hypot(pr[j] - c[q][0], pg[j] - c[q][1]));
                if (d > best) { best = d; bj = j; }
            }
            if (best < tau_fit) break;
            c[kk][0] = pr[bj]; c[kk][1] = pg[bj]; ++kk;
        }
        std::vector<int> a(np);
        double cw[8];
        for (int it = 0; it < 6; ++it) {
            double sr[8] = {}, sg[8] = {};
            for (int q = 0; q < kk; ++q) cw[q] = 0;
            for (size_t j = 0; j < np; ++j) {
                int bq = 0; float bd = 1e9f;
                for (int q = 0; q < kk; ++q) {
                    const float d = std::hypot(pr[j] - c[q][0], pg[j] - c[q][1]);
                    if (d < bd) { bd = d; bq = q; }
                }
                a[j] = bq; cw[bq] += pw[j]; sr[bq] += pw[j] * pr[j]; sg[bq] += pw[j] * pg[j];
            }
            for (int q = 0; q < kk; ++q)
                if (cw[q] > 0) { c[q][0] = float(sr[q] / cw[q]); c[q][1] = float(sg[q] / cw[q]); }
        }
        int out = 0;
        for (int q = 0; q < kk; ++q)
            if (cw[q] > 0.03 * wt) {
                cen[(size_t(t) * K + out) * 2] = c[q][0];
                cen[(size_t(t) * K + out) * 2 + 1] = c[q][1];
                ++out;
            }
        nk[t] = out;
    }
    // Gain of each pure colour, through the mixer itself.
    DemosaicRgbImage ci;
    ci.width = tw * th * K; ci.height = 1; ci.white_level = rgb.white_level;
    ci.data.resize(size_t(ci.width) * 3);
    for (int j = 0; j < ci.width; ++j) {
        const float r = cen[size_t(j) * 2], g = cen[size_t(j) * 2 + 1];
        const float sc = 0.25f * rgb.white_level;
        ci.data[size_t(j) * 3] = r * sc; ci.data[size_t(j) * 3 + 1] = g * sc;
        ci.data[size_t(j) * 3 + 2] = std::max(1.0f - r - g, 0.0f) * sc;
    }
    HueFieldParams h0; h0.radius = 0;
    std::vector<float> cgain = compute_hue_mix_gain(compute_hue_field(ci, m, h0), mix);
    if (cgain.empty()) cgain.assign(ci.width, 1.0f);

    auto lam = [](float r, float g) { return 0.2126f * r + 0.7152f * g + 0.0722f * (1 - r - g); };
    std::vector<float> out(n);
    if (label) label->assign(n, 0);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = size_t(y) * W + x;
            const int t = (y / T) * tw + x / T, k = nk[t];
            out[i] = g0[i];
            if (S[i] < floorS || pure[i] || k == 0) { if (label && pure[i]) (*label)[i] = 1; continue; }
            const float* c = &cen[size_t(t) * K * 2];
            const float pr = cr[i], pg = cg[i];
            float bd = 1e9f, bt = 0; int bi = 0, bj = -1;
            for (int q = 0; q < k; ++q) {
                const float d = std::hypot(pr - c[q * 2], pg - c[q * 2 + 1]);
                if (d < bd) { bd = d; bi = q; bj = -1; }
            }
            for (int p = 0; p < k; ++p)
                for (int q = p + 1; q < k; ++q) {
                    const float ux = c[q * 2] - c[p * 2], uy = c[q * 2 + 1] - c[p * 2 + 1];
                    const float l2 = ux * ux + uy * uy;
                    if (l2 <= 0) continue;
                    const float tt = std::clamp(((pr - c[p * 2]) * ux + (pg - c[p * 2 + 1]) * uy) / l2, 0.0f, 1.0f);
                    const float d = std::hypot(pr - c[p * 2] - tt * ux, pg - c[p * 2 + 1] - tt * uy);
                    if (d < bd - 1e-6f) { bd = d; bi = p; bj = q; bt = tt; }
                }
            if (bd > tau_fit) { if (label) (*label)[i] = 4; continue; }
            const size_t gi = size_t(t) * K;
            if (bj < 0) { out[i] = cgain[gi + bi]; if (label) (*label)[i] = 2; continue; }
            const float Li = (1 - bt) * lam(c[bi * 2], c[bi * 2 + 1]);
            const float Lj = bt * lam(c[bj * 2], c[bj * 2 + 1]);
            const float sh = Li / std::max(Li + Lj, 1e-9f);
            out[i] = sh * cgain[gi + bi] + (1 - sh) * cgain[gi + bj];
            if (label) (*label)[i] = 3;
        }
    return out;
}

// ── Local colour unmixing, version 2 ────────────────────────────────────
//
// Pure colours are density peaks of the chromaticity histogram of each
// tile's region (blends spread thinly between peaks); a peak lying between
// two denser peaks is itself a blend and is dropped.  Each pixel is
// explained softly: a peak (pure) or a segment between two peaks (blend),
// weighted by exp(−d²/2σ²) with σ the measured chromaticity noise at its
// brightness, plus a weak "own colour" fallback.  Explanation is chosen on
// the 3×3-averaged colour (linear averaging keeps blends on their segment);
// the blend share comes from the pixel's own colour.  Results of the four
// nearest tiles are blended bilinearly.
struct Unmix2Params {
    int   tile = 16, margin = 24, max_peaks = 6;
    float bin = 0.004f;        // histogram bin (chromaticity units)
    float min_share = 0.03f;   // peak must hold this share of the samples
    float fallback_k = 3.0f;   // own colour wins beyond fallback_k·σ
};

// Fallback for pixels no peak or blend explains: the robust blend fit of
// the mixer gain (HUEXP_V2OWN=1: the pixel's own mixer gain instead).
static std::vector<float> unmix2_gain(const DemosaicRgbImage& rgb, const float (*m)[3],
                                      const HueMixParams& mix,
                                      std::vector<uint8_t>* label = nullptr,
                                      const Unmix2Params& up = {})
{
    const int W = rgb.width, H = rgb.height;
    const size_t n = size_t(W) * H;
    HueFieldParams hp; hp.radius = 0;
    std::vector<float> g0 = compute_hue_mix_gain(compute_hue_field(rgb, m, hp), mix);
    if (g0.empty()) g0.assign(n, 1.0f);
    if (!std::getenv("HUEXP_V2OWN")) {
        MonoImage y = desaturate_rgb(rgb);
        blend_fit_gain(blend_fit_guide(y.data.data(), W, H), g0);
    }
    const float wl = rgb.white_level, floorS = 1e-3f * wl;
    // Own and 3x3-averaged chromaticity.
    std::vector<float> ch[3], av[3], tmp(n);
    for (int k = 0; k < 3; ++k) {
        ch[k].resize(n); av[k].resize(n);
        for (size_t i = 0; i < n; ++i) ch[k][i] = std::max(rgb.data[i * 3 + k], 0.0f);
        box_mean(ch[k].data(), av[k].data(), tmp.data(), W, H, 1);
    }
    std::vector<float> S(n), Sa(n), cr(n), cg(n), ar(n), ag(n);
    for (size_t i = 0; i < n; ++i) {
        S[i] = ch[0][i] + ch[1][i] + ch[2][i];
        Sa[i] = av[0][i] + av[1][i] + av[2][i];
        cr[i] = S[i] > floorS ? ch[0][i] / S[i] : 1.0f / 3;
        cg[i] = S[i] > floorS ? ch[1][i] / S[i] : 1.0f / 3;
        ar[i] = Sa[i] > floorS ? av[0][i] / Sa[i] : 1.0f / 3;
        ag[i] = Sa[i] > floorS ? av[1][i] / Sa[i] : 1.0f / 3;
    }
    for (int k = 0; k < 3; ++k) { std::vector<float>().swap(ch[k]); std::vector<float>().swap(av[k]); }
    // Noise of the averaged chromaticity vs brightness: 20th percentile of
    // the 5x5 spread per brightness bin (flat areas have the low spreads).
    std::vector<float> sd(n);
    {
        std::vector<float> mr(n), mg(n), vr(n), vg(n);
        for (size_t i = 0; i < n; ++i) { vr[i] = ar[i] * ar[i]; vg[i] = ag[i] * ag[i]; }
        box_mean(ar.data(), mr.data(), tmp.data(), W, H, 2);
        box_mean(ag.data(), mg.data(), tmp.data(), W, H, 2);
        box_mean(vr.data(), vr.data(), tmp.data(), W, H, 2);
        box_mean(vg.data(), vg.data(), tmp.data(), W, H, 2);
        for (size_t i = 0; i < n; ++i)
            sd[i] = std::sqrt(std::max(vr[i] - mr[i] * mr[i] + vg[i] - mg[i] * mg[i], 0.0f));
    }
    const int NB = 24;
    auto sbin = [&](float v) {
        const float f = std::log2(std::max(v, floorS) / floorS) / std::log2(3 * wl / floorS) * NB;
        return std::clamp(int(f), 0, NB - 1);
    };
    std::vector<std::vector<float>> per(NB);
    for (size_t i = 0; i < n; i += 5) per[sbin(Sa[i])].push_back(sd[i]);
    float sig[NB];
    float last = 0.02f;
    for (int b = 0; b < NB; ++b) {
        if (per[b].size() > 50) {
            auto& v = per[b];
            std::nth_element(v.begin(), v.begin() + v.size() / 5, v.end());
            last = v[v.size() / 5];
        }
        sig[b] = std::max(last, 0.0015f);
    }
    // Noise cannot rise with brightness; bins dominated by edges overestimate it.
    for (int b = 1; b < NB; ++b) sig[b] = std::min(sig[b], sig[b - 1]);
    // Add the natural colour variation the peaks cannot follow.
    const float sm = std::getenv("HUEXP_SIGMODEL") ? std::atof(std::getenv("HUEXP_SIGMODEL")) : 0.0f;
    for (int b = 0; b < NB; ++b) sig[b] = std::sqrt(sig[b] * sig[b] + sm * sm);
    std::vector<float>().swap(sd);

    // Peaks per tile.
    const int T = up.tile, M = up.margin, K = up.max_peaks;
    const int tw = (W + T - 1) / T, th = (H + T - 1) / T;
    std::vector<float> pk(size_t(tw) * th * K * 2);
    std::vector<int> np(size_t(tw) * th, 0);
#pragma omp parallel for schedule(dynamic)
    for (int t = 0; t < tw * th; ++t) {
        const int tx = t % tw, ty = t / tw;
        const int x0 = std::max(0, tx * T - M), x1 = std::min(W, tx * T + T + M);
        const int y0 = std::max(0, ty * T - M), y1 = std::min(H, ty * T + T + M);
        std::vector<float> sr, sg;
        for (int y = y0; y < y1; y += 2)
            for (int x = x0; x < x1; x += 2) {
                const size_t i = size_t(y) * W + x;
                if (Sa[i] > 0.02f * wl) { sr.push_back(ar[i]); sg.push_back(ag[i]); }
            }
        if (sr.size() < 16) continue;
        float rlo = 1, rhi = 0, glo = 1, ghi = 0;
        for (size_t j = 0; j < sr.size(); ++j) {
            rlo = std::min(rlo, sr[j]); rhi = std::max(rhi, sr[j]);
            glo = std::min(glo, sg[j]); ghi = std::max(ghi, sg[j]);
        }
        const float bin = std::max(up.bin, std::max(rhi - rlo, ghi - glo) / 60.0f);
        const int nr = int((rhi - rlo) / bin) + 3, ng = int((ghi - glo) / bin) + 3;
        std::vector<float> hst(size_t(nr) * ng, 0.0f), hb(hst.size(), 0.0f);
        for (size_t j = 0; j < sr.size(); ++j)
            hst[size_t(int((sr[j] - rlo) / bin) + 1) * ng + int((sg[j] - glo) / bin) + 1] += 1;
        for (int a = 1; a < nr - 1; ++a)
            for (int b = 1; b < ng - 1; ++b) {
                float v = 0;
                for (int da = -1; da <= 1; ++da)
                    for (int db = -1; db <= 1; ++db)
                        v += hst[size_t(a + da) * ng + b + db] * (da ? 1 : 2) * (db ? 1 : 2);
                hb[size_t(a) * ng + b] = v / 16;
            }
        struct Pk { float r, g, d; };
        std::vector<Pk> ps;
        const float thr = up.min_share * sr.size() / 4;   // density in a smoothed bin
        for (int a = 1; a < nr - 1; ++a)
            for (int b = 1; b < ng - 1; ++b) {
                const float v = hb[size_t(a) * ng + b];
                if (v < thr) continue;
                bool mx = true;
                for (int da = -1; da <= 1 && mx; ++da)
                    for (int db = -1; db <= 1; ++db)
                        if ((da || db) && hb[size_t(a + da) * ng + b + db] > v) { mx = false; break; }
                if (!mx) continue;
                // Refine: mean of the samples within 1.5 bins.
                const float cr0 = rlo + (a - 0.5f) * bin, cg0 = glo + (b - 0.5f) * bin;
                double wr = 0, wg = 0, c = 0;
                for (size_t j = 0; j < sr.size(); ++j)
                    if (std::fabs(sr[j] - cr0) < 1.5f * bin && std::fabs(sg[j] - cg0) < 1.5f * bin) {
                        wr += sr[j]; wg += sg[j]; ++c;
                    }
                if (c > 0) ps.push_back({float(wr / c), float(wg / c), v});
            }
        std::sort(ps.begin(), ps.end(), [](const Pk& a, const Pk& b) { return a.d > b.d; });
        // Merge near-duplicates, then drop peaks that are blends of two denser ones.
        std::vector<Pk> keep;
        for (const auto& p : ps) {
            bool dup = false;
            for (const auto& q : keep) if (std::hypot(p.r - q.r, p.g - q.g) < 2 * bin) { dup = true; break; }
            if (!dup) keep.push_back(p);
        }
        std::vector<Pk> pure;
        for (size_t mI = 0; mI < keep.size(); ++mI) {
            bool blend = false;
            for (size_t i = 0; i < keep.size() && !blend; ++i)
                for (size_t j = i + 1; j < keep.size(); ++j) {
                    if (i == mI || j == mI) continue;
                    const float ux = keep[j].r - keep[i].r, uy = keep[j].g - keep[i].g, l2 = ux * ux + uy * uy;
                    if (l2 <= 0) continue;
                    const float tt = ((keep[mI].r - keep[i].r) * ux + (keep[mI].g - keep[i].g) * uy) / l2;
                    if (tt < 0.1f || tt > 0.9f) continue;
                    if (std::hypot(keep[mI].r - keep[i].r - tt * ux, keep[mI].g - keep[i].g - tt * uy) < 2 * bin) { blend = true; break; }
                }
            if (!blend) pure.push_back(keep[mI]);
            if (int(pure.size()) == K) break;
        }
        for (size_t q = 0; q < pure.size(); ++q) {
            pk[(size_t(t) * K + q) * 2] = pure[q].r;
            pk[(size_t(t) * K + q) * 2 + 1] = pure[q].g;
        }
        np[t] = int(pure.size());
    }
    if (std::getenv("HUEXP_PEAKS"))
        for (int t = 0; t < tw * th; ++t)
            if (t / tw == 2) {
                std::printf("tile %d,%d:", t % tw, t / tw);
                for (int q = 0; q < np[t]; ++q) std::printf(" (%.4f %.4f)", pk[(size_t(t) * K + q) * 2], pk[(size_t(t) * K + q) * 2 + 1]);
                std::printf("\n");
            }
    // Gains of the peaks through the mixer.
    DemosaicRgbImage ci;
    ci.width = tw * th * K; ci.height = 1; ci.white_level = wl;
    ci.data.resize(size_t(ci.width) * 3);
    for (int j = 0; j < ci.width; ++j) {
        const float r = pk[size_t(j) * 2], g = pk[size_t(j) * 2 + 1], sc = 0.25f * wl;
        ci.data[size_t(j) * 3] = r * sc; ci.data[size_t(j) * 3 + 1] = g * sc;
        ci.data[size_t(j) * 3 + 2] = std::max(1.0f - r - g, 0.0f) * sc;
    }
    std::vector<float> pg = compute_hue_mix_gain(compute_hue_field(ci, m, hp), mix);
    if (pg.empty()) pg.assign(ci.width, 1.0f);

    auto lam = [](float r, float g) { return 0.2126f * r + 0.7152f * g + 0.0722f * (1 - r - g); };
    const float wfall = std::exp(-0.5f * up.fallback_k * up.fallback_k);
    const bool share_avg = std::getenv("HUEXP_SHAREAVG") != nullptr;
    const size_t dbg_i = std::getenv("HUEXP_DBGX") ? size_t(32) * W + std::atoi(std::getenv("HUEXP_DBGX")) : size_t(-1);
    // Explanation of pixel i by tile t: returns gain; kind = 0 own, 1 single, 2 pair.
    auto explain = [&](size_t i, int t, int& kind) -> float {
        const int k = np[t];
        if (k == 0 || S[i] < floorS) { kind = 0; return g0[i]; }
        const float* c = &pk[size_t(t) * K * 2];
        const float* gg = &pg[size_t(t) * K];
        const float sg = sig[sbin(Sa[i])];
        const float inv = 1.0f / (2 * sg * sg);
        double ws = wfall, gs = wfall * g0[i];
        float wbest = wfall; kind = 0;
        for (int q = 0; q < k; ++q) {
            const float d2 = (ar[i] - c[q * 2]) * (ar[i] - c[q * 2]) + (ag[i] - c[q * 2 + 1]) * (ag[i] - c[q * 2 + 1]);
            const float w = std::exp(-d2 * inv);
            ws += w; gs += w * gg[q];
            if (dbg_i == i) std::printf("    tile %d single %d d %.4f w %.3g gain %.3f (sigma %.4f)\n", t, q, std::sqrt(d2), w, gg[q], sg);
            if (w > wbest) { wbest = w; kind = 1; }
        }
        for (int p = 0; p < k; ++p)
            for (int q = p + 1; q < k; ++q) {
                const float ux = c[q * 2] - c[p * 2], uy = c[q * 2 + 1] - c[p * 2 + 1], l2 = ux * ux + uy * uy;
                if (l2 <= 0) continue;
                const float ta = ((ar[i] - c[p * 2]) * ux + (ag[i] - c[p * 2 + 1]) * uy) / l2;
                if (ta <= 0.0f || ta >= 1.0f) continue;   // endpoints are the singles
                const float ex = ar[i] - c[p * 2] - ta * ux, ey = ag[i] - c[p * 2 + 1] - ta * uy;
                const float w = std::exp(-(ex * ex + ey * ey) * inv);
                if (w < 1e-6f) continue;
                const float to = share_avg ? ta
                                           : std::clamp(((cr[i] - c[p * 2]) * ux + (cg[i] - c[p * 2 + 1]) * uy) / l2, 0.0f, 1.0f);
                const float Li = (1 - to) * lam(c[p * 2], c[p * 2 + 1]), Lj = to * lam(c[q * 2], c[q * 2 + 1]);
                const float sh = Li / std::max(Li + Lj, 1e-9f);
                ws += w; gs += w * (sh * gg[p] + (1 - sh) * gg[q]);
                if (w > wbest) { wbest = w; kind = 2; }
                if (dbg_i == i) std::printf("    tile %d pair %d-%d ta %.3f to %.3f w %.3g sh %.3f gains %.3f %.3f\n", t, p, q, ta, to, w, sh, gg[p], gg[q]);
            }
        return float(gs / ws);
    };
    std::vector<float> out(n);
    if (label) label->assign(n, 0);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const float fy = std::clamp((y + 0.5f) / T - 0.5f, 0.0f, float(th - 1));
        const int ty0 = int(fy), ty1 = std::min(ty0 + 1, th - 1);
        const float wy = fy - ty0;
        for (int x = 0; x < W; ++x) {
            const float fx = std::clamp((x + 0.5f) / T - 0.5f, 0.0f, float(tw - 1));
            const int tx0 = int(fx), tx1 = std::min(tx0 + 1, tw - 1);
            const float wx = fx - tx0;
            const size_t i = size_t(y) * W + x;
            int k00, k01, k10, k11;
            const float a = explain(i, ty0 * tw + tx0, k00), b = explain(i, ty0 * tw + tx1, k01);
            const float c = explain(i, ty1 * tw + tx0, k10), d = explain(i, ty1 * tw + tx1, k11);
            out[i] = (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy;
            if (label) {
                const int kn = wy < 0.5f ? (wx < 0.5f ? k00 : k01) : (wx < 0.5f ? k10 : k11);
                (*label)[i] = uint8_t(kn == 0 ? 4 : kn == 1 ? 1 : 3);
            }
        }
    }
    return out;
}

// Blend fit vs colour smoothing.  Error measure: the output change caused
// by the gain, L_noisy·(g − g_ref), relative to the local brightness of the
// clean reference output; g_ref is the clean image's fitted gain.
static std::vector<float> fitted_gain(const DemosaicRgbImage& rgb, const float (*m)[3],
                                      const HueMixParams& mix, int hue_r, float fit_eps)
{
    HueFieldParams p;
    p.radius = hue_r;
    auto g = compute_hue_mix_gain(compute_hue_field(rgb, m, p), mix);
    if (fit_eps > 0) {
        MonoImage y = desaturate_rgb(rgb);
        BlendFitParams bp;
        if (const char* st = std::getenv("HUEXP_STEP")) bp.subsample = std::atoi(st);
        bp.epsilon = fit_eps;
        if (std::getenv("HUEXP_NOROBUST")) bp.robust = false;
        blend_fit_gain(blend_fit_guide(y.data.data(), y.width, y.height, bp), g, bp);
    }
    return g;
}

static int fitnoise(const char* raw, int factor)
{
    ProcessedImage pi = load(raw);
    DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, factor);
    Masks masks = make_masks(clean);
    struct Lvl { const char* name; float a, b; };
    const Lvl lvls[] = {{"no noise", 0, 0}, {"ISO 200-like", 0.17f, 6.f},
                        {"ISO 1600-like", 1.36f, 25.f}, {"ISO 6400-like", 5.4f, 100.f}};
    const HueMixParams mix = std::getenv("HUEXP_SKY") ? mix_sky() : mix_alternating();
    const auto gref = fitted_gain(clean, pi.rgb_to_srgb, mix, 0, 1e-3f);
    MonoImage yc = desaturate_rgb(clean);
    const int W = yc.width, H = yc.height;
    std::vector<float> M(yc.data.size()), tmp(M.size());
    for (size_t i = 0; i < M.size(); ++i) M[i] = std::max(yc.data[i] * gref[i], 0.0f);
    box_mean(M.data(), M.data(), tmp.data(), W, H, 2);
    const float floor = 1e-3f * yc.white_level;
    std::printf("reference: clean image, no colour smoothing, fit eps 1e-3; %dx%d\n", W, H);
    for (const auto& lvl : lvls) {
        DemosaicRgbImage d = rcd_demosaic_native(mosaic(clean, lvl.a, lvl.b, 11)).rgb;
        MonoImage yn = desaturate_rgb(d);
        std::printf("\n== %s\n  hue r  fit eps   RMS error %% all   flat   edge   dark   flat p99\n", lvl.name);
        for (int hr : {0, 2}) {
            auto g = unmix_gain(d, pi.rgb_to_srgb, mix, hr);
            std::vector<float> e(g.size()), zero(g.size(), 0.0f);
            for (size_t i = 0; i < g.size(); ++i)
                e[i] = 100.0f * yn.data[i] * (g[i] - gref[i]) / std::max(M[i], floor);
            Err r = compare(e, zero, masks);
            std::printf("  unmix r%d          %6.2f %6.2f %6.2f %6.2f   %6.2f\n", hr,
                        r.all, r.flat, r.edge, r.dark, r.p99);
        }
        for (int hr : {0, 2})
            for (float fe : {0.0f, 1e-3f}) {
                auto g = fitted_gain(d, pi.rgb_to_srgb, mix, hr, fe);
                std::vector<float> e(g.size()), zero(g.size(), 0.0f);
                for (size_t i = 0; i < g.size(); ++i)
                    e[i] = 100.0f * yn.data[i] * (g[i] - gref[i]) / std::max(M[i], floor);
                Err r = compare(e, zero, masks);
                std::printf("  %5d  %7.0e   %6.2f %6.2f %6.2f %6.2f   %6.2f\n", hr, fe,
                            r.all, r.flat, r.edge, r.dark, r.p99);
                std::fflush(stdout);
            }
    }
    return 0;
}

static int fittime(const char* raw)
{
    ProcessedImage pi = load(raw);
    MonoImage y = desaturate_rgb(pi.base_rgb);
    HueFieldParams p; p.radius = 0;
    HueField f = compute_hue_field(pi.base_rgb, pi.rgb_to_srgb, p);
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        BlendFitParams bp;
        if (const char* st = std::getenv("HUEXP_STEP")) bp.subsample = std::atoi(st);
        BlendFitGuide G = blend_fit_guide(y.data.data(), y.width, y.height, bp);
        double tg = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        auto g = compute_hue_mix_gain(f, mix_sky());
        double tm = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        if (std::getenv("HUEXP_NOROBUST")) bp.robust = false;
        blend_fit_gain(G, g, bp);
        double tf = ms_since(t0);
        std::printf("%dx%d: guide %.0f ms (once per source), per drag: gain %.0f ms + fit %.0f ms\n",
                    y.width, y.height, tg, tm, tf);
    }
    return 0;
}

// Visual check on any photo: the crop is placed where the fit changes the
// output most.  Writes neutral, mixer alone, planned colour smoothing
// (median 2 + guided 4), and the blend fit with colour smoothing 0 and 2.
static int fitreal(const char* raw, const char* outdir)
{
    ProcessedImage pi = load(raw);
    const auto& rgb = pi.base_rgb;
    MonoImage neutral = desaturate_rgb(rgb);
    const int W = rgb.width, H = rgb.height;
    const HueMixParams mix = mix_sky();
    // fit: 0 none, 1 single pass, 2 robust
    auto gain = [&](int med, int r, int fit) {
        HueFieldParams p; p.radius = r; (void)med;   // median option removed
        auto g = compute_hue_mix_gain(compute_hue_field(rgb, pi.rgb_to_srgb, p), mix);
        if (fit) {
            BlendFitParams bp;
            if (const char* fr = std::getenv("HUEXP_FITR")) bp.radius = std::atoi(fr);
            bp.robust = fit == 2;
            if (const char* e = std::getenv("HUEXP_ITER")) bp.robust_iterations = std::atoi(e);
            if (const char* e = std::getenv("HUEXP_TAU")) bp.robust_scale = std::atof(e);
            blend_fit_gain(blend_fit_guide(neutral.data.data(), W, H, bp), g, bp);
        }
        return g;
    };
    auto g0 = gain(0, 0, 0), gf = gain(0, 0, 1), gr = gain(0, 0, 2);
    std::vector<uint8_t> lab, lab1;
    auto gu = unmix_gain(rgb, pi.rgb_to_srgb, mix, 0, &lab1);
    auto t0u = std::chrono::steady_clock::now();
    auto gu2 = unmix2_gain(rgb, pi.rgb_to_srgb, mix, &lab);
    std::printf("unmix2 %.0f ms\n", ms_since(t0u));
    {
        size_t c[5] = {};
        for (auto v : lab) ++c[v];
        std::printf("unmix2 labels: pure %.0f%%  blend %.0f%%  own colour %.0f%%\n",
                    100.0 * c[1] / lab.size(), 100.0 * c[3] / lab.size(), 100.0 * c[4] / lab.size());
    }
    // Window of 600x450 with the largest summed |change|, on a 25 px grid.
    const int cw = 600, ch = 450, st = 25;
    const int gw = W / st, gh = H / st;
    std::vector<double> cell(size_t(gw) * gh, 0.0);
    for (int y = 0; y < gh * st; ++y)
        for (int x = 0; x < gw * st; ++x) {
            const size_t i = size_t(y) * W + x;
            cell[size_t(y / st) * gw + x / st] += std::fabs(neutral.data[i] * (g0[i] - gf[i]));
        }
    double best = -1; int bx = 0, by = 0;
    for (int y = 0; y + ch / st <= gh; ++y)
        for (int x = 0; x + cw / st <= gw; ++x) {
            double sum = 0;
            for (int j = 0; j < ch / st; ++j)
                for (int k = 0; k < cw / st; ++k) sum += cell[size_t(y + j) * gw + x + k];
            if (sum > best) { best = sum; bx = x * st; by = y * st; }
        }
    std::printf("crop at %d,%d\n", bx, by);
    if (const char* dd = std::getenv("HUEXP_DUMP")) {
        // f32 crops: L, mixer gain, fitted gain, hue (deg), s.
        HueFieldParams p0; p0.radius = 0;
        HueField f0 = compute_hue_field(rgb, pi.rgb_to_srgb, p0);
        std::vector<float> c(size_t(cw) * ch * 7);
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                const size_t i = size_t(by + y) * W + bx + x, o = (size_t(y) * cw + x) * 7;
                float hd, sw; hue_field_at(f0, bx + x, by + y, hd, sw);
                c[o] = neutral.data[i] / neutral.white_level; c[o + 1] = g0[i]; c[o + 2] = gf[i];
                c[o + 3] = hd; c[o + 4] = sw; c[o + 5] = gr[i]; c[o + 6] = gu2[i];
            }
        FILE* fp = std::fopen((std::string(dd) + "/maps.f32").c_str(), "wb");
        std::fwrite(c.data(), 4, c.size(), fp); std::fclose(fp);
    }
    struct Out { const char* name; std::vector<float> g; };
    std::vector<Out> outs;
    outs.push_back({"mixer", g0});
    outs.push_back({"planned", gain(2, 4, 0)});
    outs.push_back({"fit", gf});
    outs.push_back({"robust", gr});
    outs.push_back({"unmix", gu});
    outs.push_back({"unmix2", gu2});
    write_pgm(std::string(outdir) + "/neutral_crop.pgm", neutral, bx, by, cw, ch);
    {
        MonoImage lm = neutral;
        const float lv[5] = {0.0f, 0.12f, 0.03f, 0.25f, 0.5f};   // after +1 EV & gamma in write_pgm
        for (size_t i = 0; i < lm.data.size(); ++i) lm.data[i] = lv[lab[i]] * lm.white_level;
        write_pgm(std::string(outdir) + "/labels_crop.pgm", lm, bx, by, cw, ch);
    }
    for (const auto& o : outs) {
        MonoImage m = neutral;
        for (size_t i = 0; i < m.data.size(); ++i)
            m.data[i] = std::min(m.data[i] * o.g[i], m.white_level);
        write_pgm(std::string(outdir) + "/" + o.name + "_crop.pgm", m, bx, by, cw, ch);
    }
    return 0;
}

// Blurred blue-sky / green-leaf edge graded by the real mixer: worst
// brightness error against the optical result for mixer, robust fit, unmix.
static int unmixedge()
{
    const HueMixParams m = mix_sky();
    const float sky[3] = {0.42f, 0.58f, 0.85f}, leaf[3] = {0.05f, 0.09f, 0.025f};
    auto lum = [](const float* p) { return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]; };
    for (int ramp : {4, 8, 20}) {
        const int w = 160, h = 64;
        DemosaicRgbImage im; im.width = w; im.height = h; im.white_level = 1.0f;
        im.data.resize(size_t(w) * h * 3);
        std::vector<float> share(size_t(w) * h), L(size_t(w) * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                share[i] = std::clamp((x - 70 + 0.5f) / ramp, 0.0f, 1.0f);
                for (int k = 0; k < 3; ++k) im.data[i * 3 + k] = share[i] * sky[k] + (1 - share[i]) * leaf[k];
                L[i] = lum(&im.data[i * 3]);
            }
        HueFieldParams hp; hp.radius = 0;
        auto g = compute_hue_mix_gain(compute_hue_field(im, nullptr, hp), m);
        const float gs = g[32 * w + 150], gl = g[32 * w + 5];
        auto worst = [&](const std::vector<float>& gg) {
            float e = 0;
            for (int x = 0; x < w; ++x) {
                const size_t i = size_t(32) * w + x;
                const float t = share[i] * lum(sky) * gs + (1 - share[i]) * lum(leaf) * gl;
                e = std::max(e, std::fabs(L[i] * gg[i] - t) / t);
            }
            return e;
        };
        auto gr = g;
        blend_fit_gain(blend_fit_guide(L.data(), w, h), gr);
        auto gu = unmix_gain(im, nullptr, m, 0);
        std::vector<uint8_t> lb;
        auto gu2 = unmix2_gain(im, nullptr, m, &lb);
        if (std::getenv("HUEXP_PROFILE") && ramp == 8)
            for (int x = 56; x < 92; x += 2) {
                const size_t i = size_t(32) * w + x;
                const float t = share[i] * lum(sky) * gs + (1 - share[i]) * lum(leaf) * gl;
                std::printf("   x %d share %.2f  truth %.3f  mixer %.3f  v2 %.3f  label %d\n", x, share[i], t, L[i] * g[i], L[i] * gu2[i], lb[i]);
            }
        std::printf("blur %2d px: worst error  mixer %3.0f%%  robust fit %3.0f%%  unmix v1 %3.0f%%  v2 %3.0f%%\n",
                    ramp, 100 * worst(g), 100 * worst(gr), 100 * worst(gu), 100 * worst(gu2));
    }
    return 0;
}

// Noise sensitivity of each method against itself: output change caused
// by noise, L_noisy·(g_noisy − g_clean), % of local brightness.
static int selfnoise(const char* raw, int factor)
{
    ProcessedImage pi = load(raw);
    DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, factor);
    Masks masks = make_masks(clean);
    const HueMixParams mix = mix_sky();
    struct Method { const char* name; std::function<std::vector<float>(const DemosaicRgbImage&)> f; };
    auto fit = [&](const DemosaicRgbImage& d, int hr) {
        HueFieldParams p; p.radius = hr;
        auto g = compute_hue_mix_gain(compute_hue_field(d, pi.rgb_to_srgb, p), mix);
        MonoImage y = desaturate_rgb(d);
        blend_fit_gain(blend_fit_guide(y.data.data(), y.width, y.height), g);
        return g;
    };
    auto mixer = [&](const DemosaicRgbImage& d, int hr) {
        HueFieldParams p; p.radius = hr;
        return compute_hue_mix_gain(compute_hue_field(d, pi.rgb_to_srgb, p), mix);
    };
    std::vector<Method> ms = {
        {"mixer alone r0", [&](const DemosaicRgbImage& d) { return mixer(d, 0); }},
        {"mixer alone r2", [&](const DemosaicRgbImage& d) { return mixer(d, 2); }},
        {"robust fit", [&](const DemosaicRgbImage& d) { return fit(d, 0); }},
        {"unmix r0", [&](const DemosaicRgbImage& d) { return unmix_gain(d, pi.rgb_to_srgb, mix, 0); }},
        {"unmix v2", [&](const DemosaicRgbImage& d) { return unmix2_gain(d, pi.rgb_to_srgb, mix); }},
    };
    struct Lvl { const char* name; float a, b; };
    const Lvl lvls[] = {{"ISO 200", 0.17f, 6.f}, {"ISO 1600", 1.36f, 25.f}, {"ISO 6400", 5.4f, 100.f}};
    const DemosaicRgbImage c0 = rcd_demosaic_native(mosaic(clean, 0, 0, 11)).rgb;
    std::vector<DemosaicRgbImage> noisy;
    for (const auto& l : lvls) noisy.push_back(rcd_demosaic_native(mosaic(clean, l.a, l.b, 11)).rgb);
    MonoImage yc = desaturate_rgb(c0);
    std::vector<float> tmp(yc.data.size());
    std::printf("RMS %% of local brightness: flat / edge        ISO 200        ISO 1600       ISO 6400\n");
    for (auto& m : ms) {
        auto gc = m.f(c0);
        std::vector<float> M(gc.size());
        for (size_t i = 0; i < M.size(); ++i) M[i] = std::max(yc.data[i] * gc[i], 0.0f);
        box_mean(M.data(), M.data(), tmp.data(), yc.width, yc.height, 2);
        const float floor = 1e-3f * yc.white_level;
        std::printf("  %-16s", m.name);
        for (auto& d : noisy) {
            auto gn = m.f(d);
            MonoImage yn = desaturate_rgb(d);
            std::vector<float> e(gn.size()), zero(gn.size(), 0.0f);
            for (size_t i = 0; i < gn.size(); ++i)
                e[i] = 100.0f * yn.data[i] * (gn[i] - gc[i]) / std::max(M[i], floor);
            Err r = compare(e, zero, masks);
            std::printf("   %5.1f / %5.1f", r.flat, r.edge);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    return 0;
}

static int v2diag(const char* raw, int factor)
{
    ProcessedImage pi = load(raw);
    DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, factor);
    Masks masks = make_masks(clean);
    const HueMixParams mix = mix_sky();
    const DemosaicRgbImage c0 = rcd_demosaic_native(mosaic(clean, 0, 0, 11)).rgb;
    std::vector<uint8_t> lc, ln;
    auto gc = unmix2_gain(c0, pi.rgb_to_srgb, mix, &lc);
    MonoImage yc = desaturate_rgb(c0);
    std::vector<float> M(gc.size()), tmp(gc.size());
    for (size_t i = 0; i < M.size(); ++i) M[i] = std::max(yc.data[i] * gc[i], 0.0f);
    box_mean(M.data(), M.data(), tmp.data(), yc.width, yc.height, 2);
    const float floor = 1e-3f * yc.white_level;
    const char* nm[5] = {"", "peak", "", "blend", "own colour"};
    struct Lvl { const char* name; float a, b; };
    for (const Lvl& l : {Lvl{"ISO 200", 0.17f, 6.f}, Lvl{"ISO 6400", 5.4f, 100.f}}) {
        DemosaicRgbImage d = rcd_demosaic_native(mosaic(clean, l.a, l.b, 11)).rgb;
        auto gn = unmix2_gain(d, pi.rgb_to_srgb, mix, &ln);
        MonoImage yn = desaturate_rgb(d);
        std::printf("%s (flat pixels only)\n  clean label -> noisy label: share of flat px, RMS error %%\n", l.name);
        for (int a : {1, 3, 4})
            for (int b : {1, 3, 4}) {
                double se = 0; size_t k = 0, tot = 0;
                for (size_t i = 0; i < gn.size(); ++i) {
                    if (!masks.flat[i]) continue;
                    ++tot;
                    if (lc[i] != a || ln[i] != b) continue;
                    const double e = 100.0 * yn.data[i] * (gn[i] - gc[i]) / std::max(M[i], floor);
                    se += e * e; ++k;
                }
                if (k > tot / 200)
                    std::printf("  %-10s -> %-10s %5.1f%%   %5.1f\n", nm[a], nm[b], 100.0 * k / tot, std::sqrt(se / k));
            }
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: huexp synth|time|real <raw> [outdir]\n");
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "synth") return synth(argv[2], argc >= 4 ? std::atoi(argv[3]) : 4);
    if (cmd == "time") return timing(argv[2]);
    if (cmd == "fitnoise") return fitnoise(argv[2], argc >= 4 ? std::atoi(argv[3]) : 4);
    if (cmd == "fittime") return fittime(argv[2]);
    if (cmd == "unmixedge") return unmixedge();
    if (cmd == "v2diag") return v2diag(argv[2], 4);
    if (cmd == "selfnoise") return selfnoise(argv[2], argc >= 4 ? std::atoi(argv[3]) : 4);
    if (cmd == "fitreal" && argc >= 4) return fitreal(argv[2], argv[3]);
    if (cmd == "field" && argc >= 6) {
        // Dump L, C/L and hue (no smoothing, no ramp) over a 600x450 crop
        // as raw float32 for analysis.
        ProcessedImage pi = load(argv[2]);
        const auto& rgb = pi.base_rgb;
        int cx = std::atoi(argv[4]), cy = std::atoi(argv[5]);
        DemosaicRgbImage c; c.width = 600; c.height = 450; c.white_level = rgb.white_level;
        c.data.resize(600 * 450 * 3);
        for (int y = 0; y < 450; ++y)
            for (int x = 0; x < 600; ++x)
                for (int k = 0; k < 3; ++k)
                    c.data[(y * 600 + x) * 3 + k] = rgb.data[(size_t(cy + y) * rgb.width + cx + x) * 3 + k];
        std::string out = argv[3];
        FILE* f = std::fopen((out + "/crop_rgb.f32").c_str(), "wb");
        std::fwrite(c.data.data(), 4, c.data.size(), f); std::fclose(f);
        f = std::fopen((out + "/matrix.f32").c_str(), "wb");
        std::fwrite(pi.rgb_to_srgb, 4, 9, f); std::fclose(f);
        std::printf("white %.0f\n", rgb.white_level);
        return 0;
    }
    if (cmd == "diag") {
        ProcessedImage pi = load(argv[2]);
        DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, 2);
        DemosaicRgbImage d = rcd_demosaic_native(mosaic(clean, 0, 0, 1)).rgb;
        std::printf("clean %dx%d wl %.0f, rcd %dx%d wl %.0f\n", clean.width, clean.height,
                    clean.white_level, d.width, d.height, d.white_level);
        double mc[3] = {}, md[3] = {};
        for (size_t i = 0; i < clean.data.size(); ++i) { mc[i % 3] += clean.data[i]; md[i % 3] += d.data[i]; }
        size_t n = clean.data.size() / 3;
        std::printf("means clean %.1f %.1f %.1f  rcd %.1f %.1f %.1f\n", mc[0]/n, mc[1]/n, mc[2]/n, md[0]/n, md[1]/n, md[2]/n);
        std::printf("matrix %.3f %.3f %.3f / %.3f %.3f %.3f / %.3f %.3f %.3f\n",
                    pi.rgb_to_srgb[0][0], pi.rgb_to_srgb[0][1], pi.rgb_to_srgb[0][2],
                    pi.rgb_to_srgb[1][0], pi.rgb_to_srgb[1][1], pi.rgb_to_srgb[1][2],
                    pi.rgb_to_srgb[2][0], pi.rgb_to_srgb[2][1], pi.rgb_to_srgb[2][2]);
        HueFieldParams p; p.radius = 0;
        HueField a = compute_hue_field(clean, pi.rgb_to_srgb, p), b = compute_hue_field(d, pi.rgb_to_srgb, p);
        for (int k = 0; k < 8; ++k) {
            int x = 300 + k * 211, y = 200 + k * 157;
            float h1, s1, h2, s2; hue_field_at(a, x, y, h1, s1); hue_field_at(b, x, y, h2, s2);
            size_t i = (size_t(y) * clean.width + x) * 3;
            std::printf("(%d,%d) clean %.0f %.0f %.0f h %.1f s %.2f | rcd %.0f %.0f %.0f h %.1f s %.2f\n", x, y,
                        clean.data[i], clean.data[i+1], clean.data[i+2], h1, s1, d.data[i], d.data[i+1], d.data[i+2], h2, s2);
        }
        double ss = 0; size_t sat = 0;
        for (size_t i = 0; i < a.weight.size(); ++i) { ss += a.weight[i] / 65535.0; sat += a.weight[i] == 65535; }
        std::printf("mean s %.3f, s==1 fraction %.3f\n", ss / a.weight.size(), double(sat) / a.weight.size());
        return 0;
    }
    if (cmd == "real" && argc >= 4)
        return real(argv[2], argv[3], argc >= 6 ? std::atoi(argv[4]) : 2020,
                    argc >= 6 ? std::atoi(argv[5]) : 1510);
    return 2;
}
