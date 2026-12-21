// lensexp: where should lens distortion correction run?
//
// Compares the current order (distortion + TCA warped early, on the
// demosaiced RGB) with distortion warped late (TCA early on R/B only,
// distortion folded into the final warp after the sensor-space steps).
//
//   lensexp probe  <raw>   lensfun mapping checks
//   lensexp sigma  <raw>   exp 1: noise σ map of the early warp
//   lensexp synth  <raw>   exp 2: synthetic, PSNR/SSIM against clean warped
//   lensexp real   <raw> <outdir>   exp 3: real image, both orders
//
// Build (links the project sources directly, like the tests):
//   cmake -S scripts/lens_order -B build-lensexp && cmake --build build-lensexp -j4
// Results: DEVLOG 2026-12-21 and doc/NEXT_STEPS.md.  The "full" map is a
// single-pass lensfun map without the 1.002 auto scale (as measured, before
// the Bug 5/6 fix); production now applies the scale.

#include "pipeline_runner.h"
#include "upstream.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/denoise.h"
#include "raw_mono/lens_correction.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/pixel_sharpen.h"

#include <lensfun/lensfun.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace raw_mono;

// ── lensfun ────────────────────────────────────────────────────────────────

struct Lens {
    lfDatabase db;
    const lfCamera** cams = nullptr;
    const lfLens** lenses = nullptr;
    const lfCamera* cam = nullptr;
    const lfLens* lens = nullptr;
    float focal = 0, ap = 0;
    ~Lens() { if (lenses) lf_free(lenses); if (cams) lf_free(cams); }
    bool find(const RawImageMetadata& m)
    {
        if (db.Load() != LF_NO_ERROR) return false;
        cams = db.FindCamerasExt(m.make.c_str(), m.model.c_str());
        if (!cams || !cams[0]) return false;
        cam = cams[0];
        lenses = db.FindLenses(cam, m.lens_make.empty() ? nullptr : m.lens_make.c_str(),
                               m.lens_model.empty() ? nullptr : m.lens_model.c_str());
        if (!lenses || !lenses[0]) return false;
        lens = lenses[0];
        focal = m.focal_length;
        ap = m.aperture;
        return true;
    }
    // Same as lens_correction.cpp: flags DIST|TCA, scale from GetAutoScale.
    float auto_scale(int W, int H)
    {
        lfModifier mod(lens, cam->CropFactor, W, H);
        mod.Initialize(lens, LF_PF_F32, focal, ap, 1000.f, 0.f, LF_RECTILINEAR,
                       LF_MODIFY_DISTORTION | LF_MODIFY_TCA, false);
        return mod.GetAutoScale(false);
    }
};

enum class Map { full, tca, dist };
bool g_row_calls = false;

// Per-pixel source coordinates.  full/tca: 6 floats (R,G,B x,y); dist: 2.
// `extra_flags` lets the probe test whether LF_MODIFY_SCALE matters.
std::vector<float> lens_map(Lens& L, int W, int H, Map kind, float scale,
                            int extra_flags = 0)
{
    int flags = kind == Map::full ? (LF_MODIFY_DISTORTION | LF_MODIFY_TCA)
              : kind == Map::tca  ? LF_MODIFY_TCA
                                  : LF_MODIFY_DISTORTION;
    flags |= extra_flags;
    int per = kind == Map::dist ? 2 : 6;
    std::vector<float> c(static_cast<size_t>(W) * H * per);
    lfModifier mod(L.lens, L.cam->CropFactor, W, H);
    mod.Initialize(L.lens, LF_PF_F32, L.focal, L.ap, 1000.f, scale,
                   LF_RECTILINEAR, flags, false);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y) {
        float* row = c.data() + static_cast<size_t>(y) * W * per;
        // lensfun 0.3 accumulates x in float along a row call (up to 0.3 px
        // drift over 4640 px), so production's row calls are approximate.
        // g_row_calls reproduces them; otherwise one call per pixel.
        bool ok = true;
        if (g_row_calls) {
            ok = kind == Map::full ? mod.ApplySubpixelGeometryDistortion(0, y, W, 1, row)
               : kind == Map::tca  ? mod.ApplySubpixelDistortion(0, y, W, 1, row)
                                   : mod.ApplyGeometryDistortion(0, y, W, 1, row);
        } else {
            for (int x = 0; x < W && ok; ++x) {
                float* p = row + size_t(x) * per;
                ok = kind == Map::full ? mod.ApplySubpixelGeometryDistortion(x, y, 1, 1, p)
                   : kind == Map::tca  ? mod.ApplySubpixelDistortion(x, y, 1, 1, p)
                                       : mod.ApplyGeometryDistortion(x, y, 1, 1, p);
            }
        }
        if (!ok)
            for (int x = 0; x < W; ++x)
                for (int k = 0; k < per; k += 2) {
                    row[x * per + k] = x;
                    row[x * per + k + 1] = y;
                }
    }
    return c;
}

// ── Lanczos-3 sampling, as lens_correction.cpp, optional anti-ringing ─────

inline float lanczos3(float x)
{
    x = std::abs(x);
    if (x < 1e-7f) return 1.f;
    if (x >= 3.f) return 0.f;
    float px = float(M_PI) * x;
    return std::sin(px) / px * std::sin(px / 3.f) / (px / 3.f);
}

inline float sample(const float* img, int nch, int ch, int W, int H,
                    float sx, float sy, bool clamp)
{
    int ix0 = int(std::floor(sx)) - 2, iy0 = int(std::floor(sy)) - 2;
    float wx[6], wy[6], sxw = 0, syw = 0;
    for (int i = 0; i < 6; ++i) {
        wx[i] = lanczos3(sx - (ix0 + i));
        wy[i] = lanczos3(sy - (iy0 + i));
        sxw += wx[i];
        syw += wy[i];
    }
    float v = 0;
    for (int j = 0; j < 6; ++j) {
        int cy = std::clamp(iy0 + j, 0, H - 1);
        float r = 0;
        for (int i = 0; i < 6; ++i) {
            int cx = std::clamp(ix0 + i, 0, W - 1);
            r += wx[i] * img[(size_t(cy) * W + cx) * nch + ch];
        }
        v += wy[j] * r;
    }
    v /= sxw * syw;
    if (clamp) {
        int x0 = std::clamp(ix0 + 2, 0, W - 1), x1 = std::clamp(ix0 + 3, 0, W - 1);
        int y0 = std::clamp(iy0 + 2, 0, H - 1), y1 = std::clamp(iy0 + 3, 0, H - 1);
        float a = img[(size_t(y0) * W + x0) * nch + ch], b = img[(size_t(y0) * W + x1) * nch + ch];
        float c = img[(size_t(y1) * W + x0) * nch + ch], d = img[(size_t(y1) * W + x1) * nch + ch];
        v = std::clamp(v, std::min(std::min(a, b), std::min(c, d)),
                       std::max(std::max(a, b), std::max(c, d)));
    }
    return v;
}

// RGB warp with a full or TCA map (6 floats per pixel).  With the TCA map
// G is the identity and is copied, not resampled.
DemosaicRgbImage warp_rgb(const DemosaicRgbImage& in, const std::vector<float>& m,
                          bool clamp, bool skip_identity)
{
    DemosaicRgbImage out = in;
    const int W = in.width, H = in.height;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float* c = &m[(size_t(y) * W + x) * 6];
            for (int ch = 0; ch < 3; ++ch) {
                float sx = c[ch * 2], sy = c[ch * 2 + 1];
                if (skip_identity && sx == float(x) && sy == float(y)) continue;
                out.data[(size_t(y) * W + x) * 3 + ch] =
                    sample(in.data.data(), 3, ch, W, H, sx, sy, clamp);
            }
        }
    return out;
}

MonoImage warp_mono(const MonoImage& in, const std::vector<float>& m, bool clamp)
{
    MonoImage out = in;
    const int W = in.width, H = in.height;
    #pragma omp parallel for schedule(dynamic, 16)
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float* c = &m[(size_t(y) * W + x) * 2];
            out.data[size_t(y) * W + x] = sample(in.data.data(), 1, 0, W, H, c[0], c[1], clamp);
        }
    return out;
}

// ── Pipeline ───────────────────────────────────────────────────────────────

MonoImage run_upstream(const DemosaicRgbImage& rgb, const UserParams& u,
                       float psf_sigma, float iso)
{
    ProcessedImage pi;
    pi.has_rgb = true;
    pi.pre_dehaze_rgb = rgb;
    pi.base_rgb = rgb;
    pi.rgb = rgb;
    pi.filter_neutral = desaturate_rgb(rgb);
    pi.metadata.white_level = rgb.white_level;
    pi.metadata.iso = iso;
    pi.auto_sharpen_sigma = psf_sigma;
    UpstreamState st;
    update_upstream(st, pi, u, false, {});
    return std::move(st.scene);
}

struct Orders {
    std::vector<float> full, tca, dist;
};

Orders make_maps(Lens& L, int W, int H)
{
    float s = L.auto_scale(W, H);
    return {lens_map(L, W, H, Map::full, s), lens_map(L, W, H, Map::tca, 1.f),
            lens_map(L, W, H, Map::dist, s)};
}

// order: A = current (full warp early, no clamp); Ac = A with anti-ringing;
// B = TCA early, distortion after pixel sharpen; B2 = TCA early,
// distortion, then pixel sharpen.
const char* kOrders[] = {"A", "Ac", "B", "B2"};

MonoImage run_order(const char* order, const DemosaicRgbImage& d,
                    const Orders& m, UserParams u, float psf, float iso)
{
    std::string o = order;
    if (o == "A" || o == "Ac")
        return run_upstream(warp_rgb(d, m.full, o == "Ac", false), u, psf, iso);
    DemosaicRgbImage t = warp_rgb(d, m.tca, true, true);
    float ps = u.pixel_sharpen_enabled ? u.pixel_sharpen_amount : 0.f;
    if (o == "B2") u.pixel_sharpen_enabled = false;
    MonoImage mono = warp_mono(run_upstream(t, u, psf, iso), m.dist, true);
    if (o == "B2" && ps > 0) pixel_sharpen(mono, ps);
    return mono;
}

// ── Metrics ────────────────────────────────────────────────────────────────

struct Rect { int x0, y0, x1, y1; };

std::vector<std::pair<const char*, std::vector<Rect>>> regions(int W, int H)
{
    int m = W / 40, cw = W / 6, ch = H / 6;
    return {
        {"all", {{m, m, W - m, H - m}}},
        {"centre", {{W / 3, H / 3, 2 * W / 3, 2 * H / 3}}},
        {"corners", {{m, m, m + cw, m + ch}, {W - m - cw, m, W - m, m + ch},
                     {m, H - m - ch, m + cw, H - m}, {W - m - cw, H - m - ch, W - m, H - m}}},
    };
}

inline float enc(float v, float wl)   // display encoding for SSIM / edges
{
    v = std::clamp(v / wl, 0.f, 1.f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
}

double psnr(const MonoImage& a, const MonoImage& b, const std::vector<Rect>& rs, float wl)
{
    double se = 0; size_t n = 0;
    for (auto r : rs)
        for (int y = r.y0; y < r.y1; ++y)
            for (int x = r.x0; x < r.x1; ++x) {
                double d = (a.data[size_t(y) * a.width + x] - b.data[size_t(y) * a.width + x]) / wl;
                se += d * d; ++n;
            }
    return 10 * std::log10(1.0 / (se / n));
}

// SSIM on display-encoded values, 8x8 windows with stride 4.
double ssim(const MonoImage& a, const MonoImage& b, const std::vector<Rect>& rs, float wl)
{
    const double C1 = 0.01 * 0.01, C2 = 0.03 * 0.03;
    double s = 0; size_t n = 0;
    for (auto r : rs)
        for (int y = r.y0; y + 8 <= r.y1; y += 4)
            for (int x = r.x0; x + 8 <= r.x1; x += 4) {
                double ma = 0, mb = 0, va = 0, vb = 0, cab = 0;
                for (int j = 0; j < 8; ++j)
                    for (int i = 0; i < 8; ++i) {
                        size_t k = size_t(y + j) * a.width + x + i;
                        double p = enc(a.data[k], wl), q = enc(b.data[k], wl);
                        ma += p; mb += q; va += p * p; vb += q * q; cab += p * q;
                    }
                ma /= 64; mb /= 64;
                va = va / 64 - ma * ma; vb = vb / 64 - mb * mb; cab = cab / 64 - ma * mb;
                s += ((2 * ma * mb + C1) * (2 * cab + C2)) /
                     ((ma * ma + mb * mb + C1) * (va + vb + C2));
                ++n;
            }
    return s / n;
}

// Finest-scale detail: pixel minus its 3x3 mean.
std::vector<float> detail(const MonoImage& m)
{
    const int W = m.width, H = m.height;
    std::vector<float> d(size_t(W) * H, 0.f);
    #pragma omp parallel for
    for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
            float s = 0;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i) s += m.data[size_t(y + j) * W + x + i];
            d[size_t(y) * W + x] = m.data[size_t(y) * W + x] - s / 9;
        }
    return d;
}

// Edge contrast: mean of the top 1% of display-encoded gradient magnitudes.
double edge_contrast(const MonoImage& m, const std::vector<Rect>& rs, float wl)
{
    std::vector<float> g;
    for (auto r : rs)
        for (int y = std::max(r.y0, 1); y < std::min(r.y1, m.height - 1); ++y)
            for (int x = std::max(r.x0, 1); x < std::min(r.x1, m.width - 1); ++x) {
                auto e = [&](int xx, int yy) { return enc(m.data[size_t(yy) * m.width + xx], wl); };
                float gx = e(x + 1, y) - e(x - 1, y), gy = e(x, y + 1) - e(x, y - 1);
                g.push_back(std::sqrt(gx * gx + gy * gy));
            }
    size_t k = g.size() / 100;
    std::nth_element(g.begin(), g.begin() + k, g.end(), std::greater<float>());
    double s = 0;
    for (size_t i = 0; i < k; ++i) s += g[i];
    return s / k;
}

// Per-block (B px) RMS of `d` over the blocks of `mask_img` that are flat:
// returns block RMS for blocks whose structure (RMS of 3x3-mean gradient of
// `flat_ref`, coarse) is in the lowest `q` fraction.
struct BlockMap { int bw, bh, B; std::vector<float> v; };

BlockMap block_rms(const std::vector<float>& d, int W, int H, int B)
{
    BlockMap bm{W / B, H / B, B, {}};
    bm.v.assign(size_t(bm.bw) * bm.bh, 0.f);
    #pragma omp parallel for
    for (int by = 0; by < bm.bh; ++by)
        for (int bx = 0; bx < bm.bw; ++bx) {
            double s = 0;
            for (int y = by * B; y < (by + 1) * B; ++y)
                for (int x = bx * B; x < (bx + 1) * B; ++x) {
                    double t = d[size_t(y) * W + x];
                    s += t * t;
                }
            bm.v[size_t(by) * bm.bw + bx] = float(std::sqrt(s / (B * B)));
        }
    return bm;
}

void save_npy(const std::string& path, const std::vector<float>& v, int w, int h)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    char hdr[128];
    int n = std::snprintf(hdr, sizeof hdr,
        "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }", h, w);
    int total = 10 + n + 1;
    int pad = (64 - total % 64) % 64;
    std::string h2(hdr, n);
    h2.append(pad, ' ');
    h2 += '\n';
    unsigned short hl = (unsigned short)h2.size();
    std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    std::fwrite(&hl, 2, 1, f);
    std::fwrite(h2.data(), 1, h2.size(), f);
    std::fwrite(v.data(), 4, v.size(), f);
    std::fclose(f);
}

// ── Loading ────────────────────────────────────────────────────────────────

ProcessedImage load(const char* path)
{
    Options o;
    o.quiet = true;
    o.no_sidecar = true;
    o.lens_correction = false;
    return load_and_process(path, o);
}

DemosaicRgbImage downsample(const DemosaicRgbImage& in, int f)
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
ProcessingBuffer mosaic(const DemosaicRgbImage& c, float a, float b, uint64_t seed)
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

// ── Experiments ────────────────────────────────────────────────────────────

int probe(const char* raw)
{
    ProcessedImage pi = load(raw);
    const auto& m = pi.metadata;
    std::printf("%s %s / %s %s  f=%.1f mm f/%.1f  ISO %.0f  %dx%d  WL %.0f\n",
                m.make.c_str(), m.model.c_str(), m.lens_make.c_str(), m.lens_model.c_str(),
                m.focal_length, m.aperture, m.iso, pi.pre_dehaze_rgb.width,
                pi.pre_dehaze_rgb.height, pi.pre_dehaze_rgb.white_level);
    Lens L;
    if (!L.find(m)) { std::printf("no lens profile\n"); return 1; }
    std::printf("lensfun: %s %s / %s\n", L.cam->Maker, L.cam->Model, L.lens->Model);
    int W = pi.pre_dehaze_rgb.width, H = pi.pre_dehaze_rgb.height;
    float s = L.auto_scale(W, H);
    std::printf("auto scale %.5f\n", s);
    auto f = lens_map(L, W, H, Map::full, s);
    auto fs = lens_map(L, W, H, Map::full, s, LF_MODIFY_SCALE);
    auto f1 = lens_map(L, W, H, Map::full, 1.f);
    auto t = lens_map(L, W, H, Map::tca, 1.f);
    auto d = lens_map(L, W, H, Map::dist, s);
    int pts[][2] = {{0, 0}, {W / 2, H / 2}, {W - 1, H - 1}, {W / 2, 0}, {0, H / 2}};
    for (auto& p : pts) {
        size_t k = size_t(p[1]) * W + p[0];
        std::printf("(%4d,%4d) full G %.2f,%.2f  +SCALE G %.2f,%.2f  scale1 G %.2f,%.2f"
                    "  dist %.2f,%.2f  R-G %.3f,%.3f  B-G %.3f,%.3f  tcaR-x %.3f,%.3f\n",
                    p[0], p[1], f[k * 6 + 2], f[k * 6 + 3], fs[k * 6 + 2], fs[k * 6 + 3],
                    f1[k * 6 + 2], f1[k * 6 + 3], d[k * 2], d[k * 2 + 1],
                    f[k * 6] - f[k * 6 + 2], f[k * 6 + 1] - f[k * 6 + 3],
                    f[k * 6 + 4] - f[k * 6 + 2], f[k * 6 + 5] - f[k * 6 + 3],
                    t[k * 6] - p[0], t[k * 6 + 1] - p[1]);
    }
    // Composition check: full R = tca_R evaluated at dist(p)?  (bilinear in t)
    double maxe = 0, maxdisp = 0, maxtca = 0;
    for (int y = 10; y < H - 10; y += 37)
        for (int x = 10; x < W - 10; x += 41) {
            size_t k = size_t(y) * W + x;
            float qx = d[k * 2], qy = d[k * 2 + 1];
            if (qx < 1 || qy < 1 || qx > W - 2 || qy > H - 2) continue;
            int ix = int(qx), iy = int(qy);
            float fx = qx - ix, fy = qy - iy;
            for (int ch = 0; ch < 3; ch += 2) {
                auto T = [&](int xx, int yy, int o) {
                    return t[(size_t(yy) * W + xx) * 6 + ch * 2 + o] - (o ? yy : xx);
                };
                for (int o = 0; o < 2; ++o) {
                    float off = (1 - fy) * ((1 - fx) * T(ix, iy, o) + fx * T(ix + 1, iy, o)) +
                                fy * ((1 - fx) * T(ix, iy + 1, o) + fx * T(ix + 1, iy + 1, o));
                    float comp = (o ? qy : qx) + off;
                    maxe = std::max(maxe, double(std::abs(comp - f[k * 6 + ch * 2 + o])));
                    maxtca = std::max(maxtca, double(std::abs(off)));
                }
            }
            maxdisp = std::max(maxdisp, double(std::hypot(qx - x, qy - y)));
        }
    std::printf("max |dist(p) - p| = %.2f px, max TCA shift = %.3f px, "
                "max |tca(dist(p)) - full(p)| = %.4f px\n", maxdisp, maxtca, maxe);
    // Does our warp reproduce apply_lens_correction?
    DemosaicRgbImage ref = pi.pre_dehaze_rgb;
    apply_lens_correction(ref, m.make, m.model, m.lens_make, m.lens_model, m.focal_length, m.aperture);
    g_row_calls = true;
    auto frow = lens_map(L, W, H, Map::full, s);
    g_row_calls = false;
    double rd = 0;
    for (size_t i = 0; i < f.size(); ++i) rd = std::max(rd, double(std::abs(frow[i] - f[i])));
    std::printf("full map, row calls vs per-pixel calls: max %.3f px\n", rd);
    DemosaicRgbImage mine = warp_rgb(pi.pre_dehaze_rgb, frow, false, false);
    double md = 0;
    for (size_t i = 0; i < ref.data.size(); ++i) md = std::max(md, double(std::abs(ref.data[i] - mine.data[i])));
    std::printf("harness full warp vs apply_lens_correction: max diff %.4g\n", md);
    // Reproduce production exactly: one modifier initialised twice, row calls.
    {
        std::vector<float> c2(size_t(W) * H * 6);
        lfModifier mod(L.lens, L.cam->CropFactor, W, H);
        int fl = LF_MODIFY_DISTORTION | LF_MODIFY_TCA;
        mod.Initialize(L.lens, LF_PF_F32, L.focal, L.ap, 1000.f, 0.f, LF_RECTILINEAR, fl, false);
        mod.Initialize(L.lens, LF_PF_F32, L.focal, L.ap, 1000.f, s, LF_RECTILINEAR, fl, false);
        for (int y = 0; y < H; ++y)
            mod.ApplySubpixelGeometryDistortion(0, y, W, 1, c2.data() + size_t(y) * W * 6);
        DemosaicRgbImage dbl = warp_rgb(pi.pre_dehaze_rgb, c2, false, false);
        double m2 = 0;
        for (size_t i = 0; i < ref.data.size(); ++i) m2 = std::max(m2, double(std::abs(ref.data[i] - dbl.data[i])));
        std::printf("double-initialised map warp vs apply_lens_correction: max diff %.4g\n", m2);
        double ex = 0;
        for (size_t k = 0; k < size_t(W) * H; ++k)
            ex = std::max(ex, double(std::hypot(c2[k * 6 + 2] - f[k * 6 + 2], c2[k * 6 + 3] - f[k * 6 + 3])));
        std::printf("production vs single-pass map, G: max position error %.1f px\n", ex);
    }
    return 0;
}

// Exp 1: σ map.  (a) i.i.d. N(0,1) RGB through the current warp: σ per
// 32 px block of G.  (b) flat grey through mosaic + noise + RCD, warped and
// unwarped: finest-detail σ ratio per block, and the global σ estimates.
int sigma_map(const char* raw, const char* outdir)
{
    ProcessedImage pi = load(raw);
    const int W = pi.pre_dehaze_rgb.width, H = pi.pre_dehaze_rgb.height;
    Lens L;
    if (!L.find(pi.metadata)) return 1;
    Orders m = make_maps(L, W, H);

    // (a) white noise
    DemosaicRgbImage n; n.width = W; n.height = H; n.white_level = 1;
    n.data.resize(size_t(W) * H * 3);
    {
        std::mt19937_64 rng(42);
        std::normal_distribution<float> nd(0, 1);
        for (auto& v : n.data) v = nd(rng);
    }
    auto report = [&](const char* name, const BlockMap& bm, const char* file) {
        std::vector<float> v = bm.v;
        std::sort(v.begin(), v.end());
        auto q = [&](double p) { return v[size_t(p * (v.size() - 1))]; };
        // centre vs corner blocks
        double c = 0, k = 0; int nc = 0, nk = 0;
        for (int by = 0; by < bm.bh; ++by)
            for (int bx = 0; bx < bm.bw; ++bx) {
                float val = bm.v[size_t(by) * bm.bw + bx];
                float u = (bx + .5f) / bm.bw - .5f, w = (by + .5f) / bm.bh - .5f;
                if (std::abs(u) < 1.f / 6 && std::abs(w) < 1.f / 6) { c += val; ++nc; }
                if (std::abs(u) > 1.f / 3 && std::abs(w) > 1.f / 3) { k += val; ++nk; }
            }
        std::printf("  %-34s min %.3f p5 %.3f median %.3f p95 %.3f max %.3f"
                    "  centre %.3f corners %.3f\n", name, v.front(), q(.05), q(.5), q(.95),
                    v.back(), c / nc, k / nk);
        save_npy(std::string(outdir) + "/" + file, bm.v, bm.bw, bm.bh);
    };
    std::printf("Exp 1a: i.i.d. N(0,1) through the current early warp, σ per 32 px block\n");
    DemosaicRgbImage nw = warp_rgb(n, m.full, false, false);
    for (int ch = 0; ch < 3; ++ch) {
        std::vector<float> g(size_t(W) * H);
        for (size_t i = 0; i < g.size(); ++i) g[i] = nw.data[i * 3 + ch];
        const char* nm[] = {"R (distortion + TCA)", "G (distortion)", "B (distortion + TCA)"};
        const char* fn[] = {"sig_iid_R.npy", "sig_iid_G.npy", "sig_iid_B.npy"};
        report(nm[ch], block_rms(g, W, H, 32), fn[ch]);
    }
    DemosaicRgbImage nt = warp_rgb(n, m.tca, true, true);
    {
        std::vector<float> g(size_t(W) * H);
        for (size_t i = 0; i < g.size(); ++i) g[i] = nt.data[i * 3 + 0];
        report("R, TCA-only warp", block_rms(g, W, H, 32), "sig_iid_R_tca.npy");
    }
    // finest-detail σ of white noise (detail() of the warped G), the band
    // the estimators use
    {
        MonoImage g; g.width = W; g.height = H; g.white_level = 1; g.data.resize(size_t(W) * H);
        for (size_t i = 0; i < g.data.size(); ++i) g.data[i] = nw.data[i * 3 + 1];
        report("G finest detail (3x3 residual)", block_rms(detail(g), W, H, 32), "sig_iid_G_fine.npy");
    }
    n = {}; nw = {}; nt = {};

    // (b) flat grey, ISO-1600-like noise, through RCD
    std::printf("Exp 1b: flat 18%% grey, mosaic + noise (a=1.36, b=25) + RCD, luminance\n");
    DemosaicRgbImage grey; grey.width = W; grey.height = H; grey.white_level = pi.pre_dehaze_rgb.white_level;
    grey.data.assign(size_t(W) * H * 3, 0.18f * grey.white_level);
    ProcessingBuffer buf = mosaic(grey, 1.36f, 25.f, 7);
    DemosaicRgbImage d = rcd_demosaic_native(buf).rgb;
    grey = {}; buf = {};
    MonoImage y0 = desaturate_rgb(d);
    MonoImage y1 = desaturate_rgb(warp_rgb(d, m.full, false, false));
    MonoImage y2 = desaturate_rgb(warp_rgb(d, m.tca, true, true));
    auto d0 = detail(y0), d1 = detail(y1), d2 = detail(y2);
    BlockMap b0 = block_rms(d0, W, H, 32), b1 = block_rms(d1, W, H, 32), b2 = block_rms(d2, W, H, 32);
    report("unwarped, finest detail", b0, "sig_rcd_none.npy");
    report("early full warp, finest detail", b1, "sig_rcd_full.npy");
    report("TCA-only warp, finest detail", b2, "sig_rcd_tca.npy");
    BlockMap r1 = b1, r2 = b2;
    for (size_t i = 0; i < r1.v.size(); ++i) { r1.v[i] /= b0.v[i]; r2.v[i] /= b0.v[i]; }
    report("ratio full / unwarped", r1, "sig_rcd_ratio_full.npy");
    report("ratio TCA-only / unwarped", r2, "sig_rcd_ratio_tca.npy");
    std::printf("  global σ (estimate_sigma_mad): unwarped %.3f  full %.3f  TCA-only %.3f\n",
                estimate_sigma_mad(y0), estimate_sigma_mad(y1), estimate_sigma_mad(y2));
    return 0;
}

UserParams config(int c)
{
    UserParams u;
    u.pixel_sharpen_enabled = true;
    if (c == 0) {          // current defaults: no denoise, pixel sharpen 0.3
        u.pixel_sharpen_amount = 0.3f;
    } else {               // candidate: wavelet denoise, capture auto, pixel 0.15
        u.denoise_enabled = true;
        u.sharpen_enabled = true;
        u.sharpen_auto = true;
        u.pixel_sharpen_amount = 0.15f;
        if (c == 2) u.adaptive_denoise.enabled = true;
    }
    return u;
}
const char* kConfigs[] = {"default (pixel 0.3)", "denoise+capture+pixel 0.15",
                          "  + adaptive denoise"};

// Residual-noise uniformity against a clean reference: RMS of (out - ref)
// detail per 32 px block, over blocks where the reference is flat.
void residual_uniformity(const MonoImage& out, const MonoImage& ref,
                         const std::vector<float>& ref_det, double& centre, double& corners)
{
    const int W = out.width, H = out.height, B = 32;
    MonoImage diff = out;
    for (size_t i = 0; i < diff.data.size(); ++i) diff.data[i] -= ref.data[i];
    BlockMap e = block_rms(detail(diff), W, H, B), s = block_rms(ref_det, W, H, B);
    std::vector<float> sv = s.v;
    std::sort(sv.begin(), sv.end());
    float thr = sv[sv.size() / 3];   // flattest third of the reference
    double c = 0, k = 0; int nc = 0, nk = 0;
    for (int by = 0; by < e.bh; ++by)
        for (int bx = 0; bx < e.bw; ++bx) {
            size_t i = size_t(by) * e.bw + bx;
            if (s.v[i] > thr) continue;
            float u = (bx + .5f) / e.bw - .5f, w = (by + .5f) / e.bh - .5f;
            if (std::abs(u) < 1.f / 4 && std::abs(w) < 1.f / 4) { c += e.v[i]; ++nc; }
            if (std::abs(u) > 1.f / 4 && std::abs(w) > 1.f / 4) { k += e.v[i]; ++nk; }
        }
    centre = nc ? c / nc : NAN;
    corners = nk ? k / nk : NAN;
}

// Exp 2: synthetic.  The sample, demosaiced and downsampled 2x, is the clean
// scene (in distorted sensor space).  Reference: clean scene, one Lanczos-3
// warp with the full lens map, desaturated.
int synth(const char* raw)
{
    ProcessedImage pi = load(raw);
    DemosaicRgbImage clean = downsample(pi.pre_dehaze_rgb, 2);
    const int W = clean.width, H = clean.height;
    const float wl = clean.white_level;
    Lens L;
    if (!L.find(pi.metadata)) return 1;
    Orders m = make_maps(L, W, H);
    MonoImage ref = desaturate_rgb(warp_rgb(clean, m.full, false, false));
    auto ref_det = detail(ref);
    auto rg = regions(W, H);
    std::printf("Exp 2: synthetic %dx%d, white %.0f\n", W, H, wl);
    struct Lvl { const char* name; float a, b; };
    Lvl lv[] = {{"no noise", 0, 0}, {"ISO 200-like (a=0.17,b=6)", 0.17f, 6.f},
                {"ISO 1600-like (a=1.36,b=25)", 1.36f, 25.f}};
    for (auto& l : lv) {
        ProcessingBuffer buf = mosaic(clean, l.a, l.b, 11);
        float psf = estimate_psf_sigma(buf);
        DemosaicRgbImage d = rcd_demosaic_native(buf).rgb;
        std::printf("\n== %s  (auto PSF σ %.3f)\n", l.name, psf);
        std::printf("  %-28s %-3s  PSNR all/centre/corners      SSIM all/centre/corners"
                    "    edge all/corners   resid centre/corners\n", "config", "ord");
        for (int c = 0; c < 3; ++c) {
            for (const char* o : kOrders) {
                MonoImage out = run_order(o, d, m, config(c), psf, 200);
                double pc, pk;
                residual_uniformity(out, ref, ref_det, pc, pk);
                std::printf("  %-28s %-3s  %6.2f %6.2f %6.2f        %.4f %.4f %.4f"
                            "      %.4f %.4f      %6.2f %6.2f\n",
                            kConfigs[c], o,
                            psnr(out, ref, rg[0].second, wl), psnr(out, ref, rg[1].second, wl),
                            psnr(out, ref, rg[2].second, wl),
                            ssim(out, ref, rg[0].second, wl), ssim(out, ref, rg[1].second, wl),
                            ssim(out, ref, rg[2].second, wl),
                            edge_contrast(out, rg[0].second, wl), edge_contrast(out, rg[2].second, wl),
                            pc, pk);
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n  reference edge contrast all/corners: %.4f %.4f\n",
                edge_contrast(ref, rg[0].second, wl), edge_contrast(ref, rg[2].second, wl));
    return 0;
}

// Exp 3: the real sample, both orders; metrics and crops for a visual check.
int real(const char* raw, const char* outdir)
{
    ProcessedImage pi = load(raw);
    const DemosaicRgbImage& d = pi.pre_dehaze_rgb;
    const int W = d.width, H = d.height;
    const float wl = d.white_level;
    Lens L;
    if (!L.find(pi.metadata)) return 1;
    Orders m = make_maps(L, W, H);
    auto rg = regions(W, H);
    std::printf("Exp 3: real sample %dx%d, auto PSF σ %.3f, ISO %.0f\n", W, H,
                pi.auto_sharpen_sigma, pi.metadata.iso);
    for (int c = 0; c < 2; ++c) {
        std::printf("\n== %s\n", kConfigs[c]);
        MonoImage A;
        for (const char* o : kOrders) {
            MonoImage out = run_order(o, d, m, config(c), pi.auto_sharpen_sigma, pi.metadata.iso);
            if (std::string(o) == "A") A = out;
            // finest-detail σ in the flattest third of blocks, centre vs corners
            BlockMap e = block_rms(detail(out), W, H, 32);
            std::vector<float> sv = e.v;
            std::sort(sv.begin(), sv.end());
            float thr = sv[sv.size() / 3];
            double cc = 0, kk = 0; int nc = 0, nk = 0;
            for (int by = 0; by < e.bh; ++by)
                for (int bx = 0; bx < e.bw; ++bx) {
                    size_t i = size_t(by) * e.bw + bx;
                    if (e.v[i] > thr) continue;
                    float u = (bx + .5f) / e.bw - .5f, w = (by + .5f) / e.bh - .5f;
                    if (std::abs(u) < 1.f / 4 && std::abs(w) < 1.f / 4) { cc += e.v[i]; ++nc; }
                    if (std::abs(u) > 1.f / 4 && std::abs(w) > 1.f / 4) { kk += e.v[i]; ++nk; }
                }
            std::printf("  %-3s  vs A PSNR all/centre/corners %6.2f %6.2f %6.2f   edge all/centre/corners"
                        " %.4f %.4f %.4f   flat σ centre/corners %.2f (%d) %.2f (%d)\n", o,
                        psnr(out, A, rg[0].second, wl), psnr(out, A, rg[1].second, wl),
                        psnr(out, A, rg[2].second, wl), edge_contrast(out, rg[0].second, wl),
                        edge_contrast(out, rg[1].second, wl), edge_contrast(out, rg[2].second, wl),
                        nc ? cc / nc : NAN, nc, nk ? kk / nk : NAN, nk);
            std::fflush(stdout);
            char fn[256];
            std::snprintf(fn, sizeof fn, "%s/real_c%d_%s.npy", outdir, c, o);
            save_npy(fn, out.data, W, H);
        }
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) { std::fprintf(stderr, "usage: lensexp probe|sigma|synth|real <raw> [outdir]\n"); return 2; }
    std::string cmd = argv[1];
    if (cmd == "probe") return probe(argv[2]);
    if (cmd == "sigma") return sigma_map(argv[2], argc > 3 ? argv[3] : ".");
    if (cmd == "synth") return synth(argv[2]);
    if (cmd == "real") return real(argv[2], argc > 3 ? argv[3] : ".");
    return 2;
}
