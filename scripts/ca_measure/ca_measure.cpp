// CA measurement harness (doc/TASK_AUTO_CA.md, "Variant" and "Measurement").
//
//   ca_measure synth <raw> <out.tsv>        synthetic scenes x configurations
//   ca_measure real  <raw> <outdir>         real sample: displacement + crops
//
// Build: cmake -S scripts/ca_measure -B build-camea && cmake --build build-camea -j4
//
// Synthetic truth: full-resolution G of the sample (no lateral CA in G)
// times smooth colour ratios R/G and B/G (4x-downsampled, then blurred),
// so the sample's own CA does not reach the truth.  So truth R, G, B share one geometry at
// real size, with the scene's colours.  Lateral CA is added when the
// mosaic is sampled, as lensfun's poly3 model describes it: the R sample
// at p shows the scene at c + (p - c) / vr.

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/ca_correct.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/hue_mixer.h"
#include "raw_mono/lens_correction.h"
#include "raw_mono/noise_profile.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/raw_import.h"
#include "colour_matrix.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace raw_mono;

// ── Planes ──────────────────────────────────────────────────────────────

struct Plane {
    int w = 0, h = 0;
    std::vector<float> d;
    Plane() = default;
    Plane(int w_, int h_, float v = 0) : w(w_), h(h_), d(size_t(w_) * h_, v) {}
    float& at(int x, int y) { return d[size_t(y) * w + x]; }
    float at(int x, int y) const { return d[size_t(y) * w + x]; }
    float clamped(int x, int y) const
    {
        return at(std::clamp(x, 0, w - 1), std::clamp(y, 0, h - 1));
    }
    // Catmull-Rom bicubic.
    float cubic(double x, double y) const
    {
        const int ix = int(std::floor(x)), iy = int(std::floor(y));
        const double fx = x - ix, fy = y - iy;
        auto wts = [](double t, double* w) {
            const double t2 = t * t, t3 = t2 * t;
            w[0] = -0.5 * t3 + t2 - 0.5 * t;
            w[1] = 1.5 * t3 - 2.5 * t2 + 1;
            w[2] = -1.5 * t3 + 2 * t2 + 0.5 * t;
            w[3] = 0.5 * t3 - 0.5 * t2;
        };
        double wx[4], wy[4];
        wts(fx, wx);
        wts(fy, wy);
        double s = 0;
        for (int j = 0; j < 4; ++j) {
            double r = 0;
            for (int i = 0; i < 4; ++i) r += wx[i] * clamped(ix - 1 + i, iy - 1 + j);
            s += wy[j] * r;
        }
        return float(s);
    }
};

using RGB = std::array<Plane, 3>;

static void gauss_blur(Plane& p, double sigma)
{
    if (sigma <= 0) return;
    const int r = int(std::ceil(3 * sigma));
    std::vector<float> k(2 * r + 1);
    double s = 0;
    for (int i = -r; i <= r; ++i) s += k[i + r] = float(std::exp(-0.5 * i * i / (sigma * sigma)));
    for (auto& v : k) v = float(v / s);
    Plane t(p.w, p.h);
    #pragma omp parallel for
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < p.w; ++x) {
            double a = 0;
            for (int i = -r; i <= r; ++i) a += k[i + r] * p.clamped(x + i, y);
            t.at(x, y) = float(a);
        }
    #pragma omp parallel for
    for (int y = 0; y < p.h; ++y)
        for (int x = 0; x < p.w; ++x) {
            double a = 0;
            for (int i = -r; i <= r; ++i) a += k[i + r] * t.clamped(x, y + i);
            p.at(x, y) = float(a);
        }
}

static RGB from_demosaic(const DemosaicRgbImage& im)
{
    RGB o;
    for (auto& p : o) p = Plane(im.width, im.height);
    const float inv = 1.0f / im.white_level;
    #pragma omp parallel for
    for (int i = 0; i < im.width * im.height; ++i)
        for (int c = 0; c < 3; ++c) o[c].d[i] = im.data[size_t(i) * 3 + c] * inv;
    return o;
}

static DemosaicRgbImage to_demosaic(const RGB& p)
{
    DemosaicRgbImage im;
    im.width = p[0].w;
    im.height = p[0].h;
    im.white_level = 1.0f;
    im.data.resize(size_t(im.width) * im.height * 3);
    #pragma omp parallel for
    for (int i = 0; i < im.width * im.height; ++i)
        for (int c = 0; c < 3; ++c) im.data[size_t(i) * 3 + c] = p[c].d[i];
    return im;
}

// ── Camera context ───────────────────────────────────────────────────────

struct Camera {
    std::string make, model, lens_make, lens_model;
    float focal = 0, aperture = 0, iso = 0;
    float wb_gain[3] = {1, 1, 1};     // applied by normalise_channels (min = 1)
    float raw_white = 1;              // buf.white_level before WB
    float to_srgb[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    unsigned filters = 0;
    int top = 0, left = 0;
};

static ProcessingBuffer load_bayer(const char* path, Camera& cam)
{
    RawImage raw = load_raw(path);
    cam.make = raw.make;
    cam.model = raw.model;
    cam.lens_make = raw.lens_make;
    cam.lens_model = raw.lens_model;
    cam.focal = raw.focal_length;
    cam.aperture = raw.aperture;
    cam.iso = raw.iso;
    camera_to_srgb_matrix(raw.cam_xyz, cam.to_srgb);
    ProcessingBuffer buf = subtract_black(raw);
    cam.raw_white = buf.white_level;
    float mn = 1e30f;
    for (int c = 0; c < 3; ++c)
        if (raw.cam_mul[c] > 0) mn = std::min(mn, raw.cam_mul[c]);
    for (int c = 0; c < 3; ++c) cam.wb_gain[c] = raw.cam_mul[c] / mn;
    normalise_channels(buf, raw.cam_mul);
    cam.filters = buf.filters;
    cam.top = buf.top_margin;
    cam.left = buf.left_margin;
    return buf;
}

static RGB demosaic(const ProcessingBuffer& buf)
{
    return from_demosaic(rcd_demosaic_native(buf).rgb);
}

// ── Configurations ───────────────────────────────────────────────────────

// The variants measured on 2026-12-22 (radial fit, exact resampling) were
// removed after the measurement (doc/TASK_AUTO_CA.md); U is the port.
struct Config {
    const char* name;
    bool autoca;
    bool profile;
};

static const Config kConfigs[] = {
    {"none", false, false},
    {"P", false, true},
    {"U", true, false},
    {"U+P", true, true},
};

static RGB run_config(ProcessingBuffer buf, const Config& cf, const Camera& cam, CaFit* fit = nullptr)
{
    if (cf.autoca) {
        CaCorrectParams p;
        if (const char* it = std::getenv("CA_ITER")) p.iterations = std::atoi(it);
        correct_lateral_ca(buf, p, fit);
    }
    DemosaicRgbImage im = rcd_demosaic_native(buf).rgb;
    if (cf.profile) {
        auto r = apply_lens_correction(im, cam.make, cam.model, cam.lens_make,
                                       cam.lens_model, cam.focal, cam.aperture, true);
        if (!r.profile_found) std::fprintf(stderr, "warning: no TCA profile\n");
    }
    return from_demosaic(im);
}

// ── Synthetic scene ──────────────────────────────────────────────────────

// Truth: full-res G (lightly smoothed, so bicubic sampling is faithful)
// times smooth colour ratios from a 4x-downsampled copy.
static RGB make_truth(const RGB& demo)
{
    const int W = demo[0].w, H = demo[0].h, f = 4;
    const int w4 = W / f, h4 = H / f;
    RGB low;
    for (auto& p : low) p = Plane(w4, h4);
    #pragma omp parallel for
    for (int y = 0; y < h4; ++y)
        for (int x = 0; x < w4; ++x)
            for (int c = 0; c < 3; ++c) {
                double s = 0;
                for (int j = 0; j < f; ++j)
                    for (int i = 0; i < f; ++i) s += demo[c].at(x * f + i, y * f + j);
                low[c].at(x, y) = float(s / (f * f));
            }
    // The sample's own CA survives downsampling in full-res units (0.4 px
    // of colour edge offset), so the colour ratios are made smooth
    // (sigma 16 full-res px): then R and B follow G's edges exactly and
    // the ratios' residual offset contributes nothing measurable.
    for (auto& p : low) gauss_blur(p, 4.0);
    Plane G = demo[1];
    gauss_blur(G, 0.7);
    RGB t;
    for (auto& p : t) p = Plane(W, H);
    const float eps = 0.002f;
    #pragma omp parallel for
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const double lx = (x + 0.5) / f - 0.5, ly = (y + 0.5) / f - 0.5;
            const float g4 = std::max(low[1].cubic(lx, ly), 0.f);
            const float g = std::max(G.at(x, y), 0.f);
            for (int c = 0; c < 3; ++c) {
                const float ratio = c == 1 ? 1.f
                    : std::clamp((std::max(low[c].cubic(lx, ly), 0.f) + eps) / (g4 + eps), 0.05f, 20.f);
                t[c].at(x, y) = g * ratio;
            }
        }
    // Exposure: 99.9th percentile of the brightest channel at 0.85.
    std::vector<float> mx(size_t(W) * H);
    for (size_t i = 0; i < mx.size(); ++i) mx[i] = std::max({t[0].d[i], t[1].d[i], t[2].d[i]});
    std::nth_element(mx.begin(), mx.begin() + size_t(mx.size() * 0.999), mx.end());
    const float k = 0.85f / mx[size_t(mx.size() * 0.999)];
    for (auto& p : t)
        for (auto& v : p.d) v *= k;
    return t;
}

struct CaModel {
    double mag[3] = {1, 1, 1};   // lensfun v per channel (G = 1)
    double cx = 0, cy = 0;       // centre, pixels
    double axial_sigma = 0;      // blur of R and B (axial colour), pixels
};

// Bayer mosaic, white-balanced units with white = 1, noise from the
// camera's profile at `iso` (0 = none), values clipped to [0, 1].
static ProcessingBuffer make_mosaic(const RGB& truth, const CaModel& m, const Camera& cam,
                                    float iso, float exposure, uint64_t seed)
{
    const int W = truth[0].w, H = truth[0].h;
    RGB src = truth;
    if (m.axial_sigma > 0) {
        gauss_blur(src[0], m.axial_sigma);
        gauss_blur(src[2], m.axial_sigma);
    }
    ProcessingBuffer buf;
    buf.width = W;
    buf.height = H;
    buf.filters = cam.filters;
    buf.top_margin = cam.top;
    buf.left_margin = cam.left;
    buf.white_level = 1.0f;
    buf.data.resize(size_t(W) * H);
    NoiseCoeffs nc;
    if (iso > 0) {
        auto np = match_noise_profile(cam.make, cam.model, iso);
        if (!np.found) {
            std::fprintf(stderr, "no noise profile for ISO %g\n", iso);
            std::exit(1);
        }
        nc = np.coeffs;
    }
    #pragma omp parallel
    {
        std::mt19937_64 rng;
        std::normal_distribution<double> n01(0, 1);
        #pragma omp for
        for (int y = 0; y < H; ++y) {
            rng.seed(seed * 1000003u + y);
            for (int x = 0; x < W; ++x) {
                int ch = buf.cfa_color(y, x);
                if (ch == 3) ch = 1;
                const double v = m.mag[ch];
                const double sx = m.cx + (x - m.cx) / v, sy = m.cy + (y - m.cy) / v;
                double val = exposure * src[ch].cubic(sx, sy);
                if (iso > 0) {
                    // Noise in raw units: x_raw = val / gain.
                    const double g = cam.wb_gain[ch];
                    const double xr = std::max(val / g, 0.0);
                    const double var = nc.a[ch] * xr + nc.b[ch];
                    val += g * std::sqrt(std::max(var, 0.0)) * n01(rng);
                }
                buf.data[size_t(y) * W + x] = float(std::clamp(val, 0.0, 1.0));
            }
        }
    }
    return buf;
}

// ── Metrics ──────────────────────────────────────────────────────────────

// Shift (dx, dy) of the truth that best matches `img` in a tile (least
// squares, 0.05 px grid, alternating axes); pixels where the truth is
// clipped are skipped.  Returns false for tiles with too little texture.
static bool tile_shift(const Plane& img, const Plane& truth, int tx, int ty, int ts,
                       double& dx, double& dy)
{
    double tex = 0;
    for (int y = ty + 1; y < ty + ts; ++y)
        for (int x = tx + 1; x < tx + ts; ++x)
            tex += std::fabs(truth.at(x, y) - truth.at(x - 1, y)) + std::fabs(truth.at(x, y) - truth.at(x, y - 1));
    if (tex / (ts * ts) < 0.004) return false;
    auto cost = [&](double ox, double oy) {
        double e = 0;
        for (int y = ty; y < ty + ts; ++y)
            for (int x = tx; x < tx + ts; ++x) {
                if (truth.at(x, y) > 0.98f) continue;
                const double d = img.at(x, y) - truth.cubic(x + ox, y + oy);
                e += d * d;
            }
        return e;
    };
    auto search = [&](bool horiz, double other) {
        double best = 0, be = 1e300;
        for (int i = -40; i <= 40; ++i) {
            const double o = i * 0.05;
            const double e = horiz ? cost(o, other) : cost(other, o);
            if (e < be) { be = e; best = o; }
        }
        return best;
    };
    dx = search(true, 0);
    dy = search(false, dx);
    dx = search(true, dy);
    return true;
}

struct Disp { double mean = 0, worst = 0; int n = 0; };

// Residual displacement of R and B over a grid of 128 px tiles, 32 px in
// from the edges (corners included).
static Disp displacement(const RGB& out, const RGB& truth, int nx = 9, int ny = 7)
{
    const int W = truth[0].w, H = truth[0].h, ts = 128;
    struct T { int x, y, c; };
    std::vector<T> tiles;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            for (int c : {0, 2})
                tiles.push_back({32 + i * (W - 64 - ts) / (nx - 1), 32 + j * (H - 64 - ts) / (ny - 1), c});
    std::vector<double> mag(tiles.size(), -1);
    #pragma omp parallel for schedule(dynamic)
    for (size_t k = 0; k < tiles.size(); ++k) {
        double dx, dy;
        if (tile_shift(out[tiles[k].c], truth[tiles[k].c], tiles[k].x, tiles[k].y, ts, dx, dy))
            mag[k] = std::max(std::fabs(dx), std::fabs(dy));
    }
    Disp d;
    for (double m : mag)
        if (m >= 0) {
            d.mean += m;
            d.worst = std::max(d.worst, m);
            ++d.n;
        }
    if (d.n) d.mean /= d.n;
    return d;
}

static void to_srgb_lin(const float M[3][3], const float* in, float* o)
{
    for (int r = 0; r < 3; ++r) o[r] = M[r][0] * in[0] + M[r][1] * in[1] + M[r][2] * in[2];
}

static void oklab(const float* rgb, float& L, float& a, float& b)
{
    const double l = std::cbrt(std::max(0.0, 0.4122214708 * rgb[0] + 0.5363325363 * rgb[1] + 0.0514459929 * rgb[2]));
    const double m = std::cbrt(std::max(0.0, 0.2119034982 * rgb[0] + 0.6806995451 * rgb[1] + 0.1073969566 * rgb[2]));
    const double s = std::cbrt(std::max(0.0, 0.0883024619 * rgb[0] + 0.2817188376 * rgb[1] + 0.6299787005 * rgb[2]));
    L = float(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s);
    a = float(1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s);
    b = float(0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}

static float srgb_gamma(float v)
{
    v = std::clamp(v, 0.f, 1.f);
    return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
}

// Mono images in sRGB gamma: neutral (Rec.709 Y) and a strong red filter
// (0.9 R + 0.1 G, as a deep red filter on panchromatic film).
static void monos(const RGB& im, const float M[3][3], Plane& neutral, Plane& red)
{
    const int W = im[0].w, H = im[0].h;
    neutral = Plane(W, H);
    red = Plane(W, H);
    #pragma omp parallel for
    for (int i = 0; i < W * H; ++i) {
        const float in[3] = {im[0].d[i], im[1].d[i], im[2].d[i]};
        float s[3];
        to_srgb_lin(M, in, s);
        neutral.d[i] = srgb_gamma(0.2126f * s[0] + 0.7152f * s[1] + 0.0722f * s[2]);
        red.d[i] = srgb_gamma(0.9f * s[0] + 0.1f * s[1]);
    }
}

static double psnr(const Plane& a, const Plane& b, int border = 16, int inner = 0)
{
    double e = 0;
    size_t n = 0;
    for (int y = border; y < a.h - border; ++y)
        for (int x = border; x < a.w - border; ++x) {
            if (inner > 0 && y >= inner && y < a.h - inner && x >= inner && x < a.w - inner) continue;
            const double d = a.at(x, y) - b.at(x, y);
            e += d * d;
            ++n;
        }
    return 10 * std::log10(1.0 / (e / n));
}

static double ssim(const Plane& a, const Plane& b)
{
    Plane ma = a, mb = b, aa(a.w, a.h), bb(a.w, a.h), ab(a.w, a.h);
    for (size_t i = 0; i < a.d.size(); ++i) {
        aa.d[i] = a.d[i] * a.d[i];
        bb.d[i] = b.d[i] * b.d[i];
        ab.d[i] = a.d[i] * b.d[i];
    }
    for (Plane* p : {&ma, &mb, &aa, &bb, &ab}) gauss_blur(*p, 1.5);
    const double C1 = 1e-4, C2 = 9e-4;
    double s = 0;
    size_t n = 0;
    for (int y = 16; y < a.h - 16; ++y)
        for (int x = 16; x < a.w - 16; ++x) {
            const size_t i = size_t(y) * a.w + x;
            const double mua = ma.d[i], mub = mb.d[i];
            const double va = aa.d[i] - mua * mua, vb = bb.d[i] - mub * mub, cv = ab.d[i] - mua * mub;
            s += (2 * mua * mub + C1) * (2 * cv + C2) / ((mua * mua + mub * mub + C1) * (va + vb + C2));
            ++n;
        }
    return s / n;
}

struct Masks {
    std::vector<uint8_t> edge, flat, clipband, clipped;
};

static Masks make_masks(const RGB& truth)
{
    const int W = truth[0].w, H = truth[0].h;
    Plane g(W, H);
    #pragma omp parallel for
    for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
            double s = 0;
            for (int c = 0; c < 3; ++c)
                s += std::fabs(truth[c].at(x + 1, y) - truth[c].at(x - 1, y))
                   + std::fabs(truth[c].at(x, y + 1) - truth[c].at(x, y - 1));
            g.at(x, y) = float(s);
        }
    std::vector<float> sorted;
    for (int y = 16; y < H - 16; y += 3)
        for (int x = 16; x < W - 16; x += 3) sorted.push_back(g.at(x, y));
    std::sort(sorted.begin(), sorted.end());
    const float hi = sorted[size_t(sorted.size() * 0.9)];
    const float lo = sorted[size_t(sorted.size() * 0.2)];
    Masks m;
    m.edge.assign(size_t(W) * H, 0);
    m.flat.assign(size_t(W) * H, 0);
    m.clipband.assign(size_t(W) * H, 0);
    // Flat: low gradient in a 5x5 neighbourhood.
    Plane gmax = g;
    for (int y = 16; y < H - 16; ++y)
        for (int x = 16; x < W - 16; ++x) {
            const size_t i = size_t(y) * W + x;
            m.edge[i] = g.d[i] >= hi;
            float mx = 0;
            for (int j = -2; j <= 2; ++j)
                for (int k = -2; k <= 2; ++k) mx = std::max(mx, g.at(x + k, y + j));
            m.flat[i] = mx <= lo;
        }
    // Band within 8 px of clipped truth (any channel >= 0.999), clipped excluded.
    std::vector<uint8_t> clip(size_t(W) * H, 0);
    for (size_t i = 0; i < clip.size(); ++i)
        clip[i] = truth[0].d[i] >= 0.999f || truth[1].d[i] >= 0.999f || truth[2].d[i] >= 0.999f;
    m.clipped = clip;
    // Flat excludes clipped pixels (their error is reported separately).
    for (size_t i = 0; i < clip.size(); ++i)
        if (clip[i]) m.flat[i] = 0;
    #pragma omp parallel for
    for (int y = 16; y < H - 16; ++y)
        for (int x = 16; x < W - 16; ++x) {
            const size_t i = size_t(y) * W + x;
            if (clip[i]) continue;
            bool near = false;
            for (int j = -8; j <= 8 && !near; ++j)
                for (int k = -8; k <= 8; ++k)
                    if (clip[size_t(y + j) * W + x + k]) { near = true; break; }
            m.clipband[i] = near;
        }
    return m;
}

// RMS Oklab a/b error (x1000) over a mask.
static double ab_error(const RGB& out, const RGB& truth, const float M[3][3], const std::vector<uint8_t>& mask)
{
    double e = 0;
    size_t n = 0;
    #pragma omp parallel for reduction(+ : e, n)
    for (size_t i = 0; i < mask.size(); ++i) {
        if (!mask[i]) continue;
        float o[3] = {out[0].d[i], out[1].d[i], out[2].d[i]}, t[3] = {truth[0].d[i], truth[1].d[i], truth[2].d[i]};
        float so[3], st[3], L1, a1, b1, L2, a2, b2;
        to_srgb_lin(M, o, so);
        to_srgb_lin(M, t, st);
        oklab(so, L1, a1, b1);
        oklab(st, L2, a2, b2);
        e += (a1 - a2) * (a1 - a2) + (b1 - b2) * (b1 - b2);
        ++n;
    }
    return n ? 1000 * std::sqrt(e / n) : 0;
}

// RMS log2 hue-mixer gain error at edges (mix red +1, blue -1 EV).
static double mixer_error(const RGB& out, const RGB& truth, const float M[3][3], const std::vector<uint8_t>& edge)
{
    HueMixParams mix;
    mix.ev[0] = 1.0f;   // red
    mix.ev[5] = -1.0f;  // blue
    auto go = compute_hue_mix_gain(compute_hue_field(to_demosaic(out), M), mix);
    auto gt = compute_hue_mix_gain(compute_hue_field(to_demosaic(truth), M), mix);
    double e = 0;
    size_t n = 0;
    for (size_t i = 0; i < edge.size(); ++i)
        if (edge[i]) {
            const double d = std::log2(go[i] / gt[i]);
            e += d * d;
            ++n;
        }
    return std::sqrt(e / n);
}

// Standard deviation of (out - truth) in R and B over flat areas.
static double flat_noise(const RGB& out, const RGB& truth, const std::vector<uint8_t>& flat)
{
    double s = 0, s2 = 0;
    size_t n = 0;
    for (size_t i = 0; i < flat.size(); ++i)
        if (flat[i])
            for (int c : {0, 2}) {
                const double d = out[c].d[i] - truth[c].d[i];
                s += d;
                s2 += d * d;
                ++n;
            }
    const double m = s / n;
    return std::sqrt(s2 / n - m * m);
}

static double rb_change(const RGB& a, const RGB& b)
{
    double e = 0;
    size_t n = 0;
    for (int c : {0, 2})
        for (size_t i = 0; i < a[c].d.size(); ++i) {
            const double d = a[c].d[i] - b[c].d[i];
            e += d * d;
            ++n;
        }
    return 65535 * std::sqrt(e / n);
}

// ── synth ────────────────────────────────────────────────────────────────

static double secs(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static int synth(const char* rawpath, const char* tsvpath)
{
    Camera cam;
    ProcessingBuffer sample = load_bayer(rawpath, cam);
    const RGB truth0 = make_truth(demosaic(sample));
    const int W = truth0[0].w, H = truth0[0].h;

    // The lensfun profile's TCA at this focal length, read back from
    // lensfun by correcting a probe image: a pure scale for this lens.
    double vr = 1, vb = 1;
    {
        // Probe: an image whose value is its x coordinate; lensfun TCA
        // resamples R at x * vr about the centre.
        RGB probe;
        for (auto& p : probe) p = Plane(W, H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) probe[c].at(x, y) = float(x) / W;
        DemosaicRgbImage im = to_demosaic(probe);
        auto r = apply_lens_correction(im, cam.make, cam.model, cam.lens_make, cam.lens_model,
                                       cam.focal, cam.aperture, true);
        if (!r.profile_found) { std::fprintf(stderr, "no lens profile\n"); return 1; }
        RGB back = from_demosaic(im);
        const int x = W - 200, y = H / 2;
        const double cx = 0.5 * (W - 1);
        vr = (back[0].at(x, y) * W - cx) / (x - cx);
        vb = (back[2].at(x, y) * W - cx) / (x - cx);
    }
    std::printf("Lens %s %s at %.0f mm f/%.1f; profile TCA vr %.7f vb %.7f "
                "(corner shift R %.2f px, B %.2f px); sample ISO %.0f\n",
                cam.lens_make.c_str(), cam.lens_model.c_str(), cam.focal, cam.aperture, vr, vb,
                (vr - 1) * std::hypot(W / 2.0, H / 2.0), (vb - 1) * std::hypot(W / 2.0, H / 2.0), cam.iso);

    const double cx = 0.5 * (W - 1), cy = 0.5 * (H - 1);
    CaModel none;
    none.cx = cx;
    none.cy = cy;
    CaModel a = none;
    a.mag[0] = vr;
    a.mag[2] = vb;
    CaModel b = none;
    b.mag[0] = 1 + 1.2 * (vr - 1);
    b.mag[2] = 1 + 1.2 * (vb - 1);
    b.cx = cx + 0.015 * W;
    b.cy = cy - 0.010 * H;
    CaModel axial = none;
    axial.axial_sigma = 1.2;

    struct Scene { std::string name; CaModel m; float iso; float exposure; };
    std::vector<Scene> scenes;
    for (float iso : {200.f, 1600.f, 6400.f}) {
        char n[32];
        std::snprintf(n, sizeof n, "%.0f", iso);
        scenes.push_back({std::string("a_iso") + n, a, iso, 1.0f});
        scenes.push_back({std::string("b_iso") + n, b, iso, 1.0f});
        scenes.push_back({std::string("noCA_iso") + n, none, iso, 1.0f});
    }
    scenes.push_back({"clip_a_iso200", a, 200.f, 4.0f});
    scenes.push_back({"axial_iso200", axial, 200.f, 1.0f});

    FILE* tsv = std::fopen(tsvpath, "w");
    std::fprintf(tsv, "scene\tconfig\tdisp_mean\tdisp_worst\ttiles\tab_edge\tpsnr_neutral\tssim_neutral"
                      "\tpsnr_red\tssim_red\tmixer\tflat_noise\trb_change_vs_none\tab_clipband\tpsnr_red_inner\tpsnr_red_border\tab_clipped\tsecs\n");
    const char* only = std::getenv("CA_SCENES");
    for (const auto& sc : scenes) {
        if (only && std::string(only).find(sc.name) == std::string::npos) continue;
        RGB truth = truth0;
        if (sc.exposure != 1.0f)
            for (auto& p : truth)
                for (auto& v : p.d) v = std::min(v * sc.exposure, 1.0f);
        const Masks masks = make_masks(truth);
        Plane tn, tr;
        monos(truth, cam.to_srgb, tn, tr);
        ProcessingBuffer mos = make_mosaic(truth0, sc.m, cam, sc.iso, sc.exposure,
                                           std::hash<std::string>{}(sc.name));
        RGB none_out;
        for (const auto& cf : kConfigs) {
            auto t0 = std::chrono::steady_clock::now();
            CaFit fit;
            RGB out = run_config(mos, cf, cam, &fit);
            const double tcfg = secs(t0);
            if (std::getenv("CA_FITPRINT") && cf.autoca) {
                const int W2 = mos.width, H2 = mos.height;
                double mx = 0, sum = 0; int n = 0;
                for (int y = 0; y < H2; y += 64)
                    for (int x = 0; x < W2; x += 64)
                        for (int c = 0; c < 2; ++c) {
                            double sh[2];
                            ca_fit_shift(fit, c, (y - 56.0) / 112 + 1, (x - 56.0) / 112 + 1, sh);
                            double m = std::max(std::fabs(sh[0]), std::fabs(sh[1]));
                            mx = std::max(mx, m); sum += m; ++n;
                        }
                std::printf("  %s last-pass fitted shift: mean %.3f max %.3f px\n", cf.name, sum / n, mx);
            }
            if (std::string(cf.name) == "none") none_out = out;
            Disp d = displacement(out, truth);
            Plane on, orr;
            monos(out, cam.to_srgb, on, orr);
            if (const char* dump = std::getenv("CA_DUMP")) {
                auto wr = [&](const std::string& n, const Plane& p) {
                    FILE* f = std::fopen((std::string(dump) + "/" + n).c_str(), "wb");
                    std::fwrite(p.d.data(), sizeof(float), p.d.size(), f);
                    std::fclose(f);
                };
                std::string tag = sc.name + "_" + cf.name;
                for (auto& ch : tag) if (ch == '+') ch = 'p';
                wr(tag + "_red.f32", orr);
                wr(tag + "_R.f32", out[0]);
                if (std::string(cf.name) == "none") { wr(sc.name + "_truth_red.f32", tr); wr(sc.name + "_truth_R.f32", truth[0]); }
            }
            std::fprintf(tsv, "%s\t%s\t%.3f\t%.3f\t%d\t%.2f\t%.3f\t%.5f\t%.3f\t%.5f\t%.4f\t%.6f\t%.1f\t%.2f\t%.3f\t%.3f\t%.2f\t%.2f\n",
                         sc.name.c_str(), cf.name, d.mean, d.worst, d.n,
                         ab_error(out, truth, cam.to_srgb, masks.edge), psnr(on, tn), ssim(on, tn),
                         psnr(orr, tr), ssim(orr, tr), mixer_error(out, truth, cam.to_srgb, masks.edge),
                         flat_noise(out, truth, masks.flat), rb_change(out, none_out),
                         ab_error(out, truth, cam.to_srgb, masks.clipband),
                         psnr(orr, tr, 64), psnr(orr, tr, 16, 64),
                         ab_error(out, truth, cam.to_srgb, masks.clipped), tcfg);
            std::fflush(tsv);
            std::printf("%-14s %-5s disp %.3f/%.3f (%d tiles)\n", sc.name.c_str(), cf.name, d.mean, d.worst, d.n);
            std::fflush(stdout);
        }
    }
    std::fclose(tsv);
    return 0;
}

// ── real ─────────────────────────────────────────────────────────────────

// Independent estimator: per tile, the shift of R (or B) against G on the
// demosaiced output that maximises the normalised cross-correlation of
// their gradient magnitudes (so channel brightness does not matter),
// 0.05 px grid with bicubic sampling of G.
static bool rg_shift(const RGB& im, int c, int tx, int ty, int ts, double& dx, double& dy)
{
    auto grad = [&](const Plane& p, double x, double y) {
        const double gx = p.cubic(x + 0.5, y) - p.cubic(x - 0.5, y);
        const double gy = p.cubic(x, y + 0.5) - p.cubic(x, y - 0.5);
        return std::hypot(gx, gy);
    };
    std::vector<double> gc;
    gc.reserve(size_t(ts) * ts);
    double tex = 0;
    for (int y = ty; y < ty + ts; ++y)
        for (int x = tx; x < tx + ts; ++x) {
            gc.push_back(grad(im[c], x, y));
            tex += gc.back();
        }
    if (tex / (ts * ts) < 0.004) return false;
    auto ncc = [&](double ox, double oy) {
        double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
        size_t k = 0;
        for (int y = ty; y < ty + ts; ++y)
            for (int x = tx; x < tx + ts; ++x, ++k) {
                const double a = gc[k], b = grad(im[1], x + ox, y + oy);
                sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
            }
        const double n = double(k);
        return (sab - sa * sb / n) / std::sqrt((saa - sa * sa / n) * (sbb - sb * sb / n) + 1e-30);
    };
    auto search = [&](bool horiz, double other) {
        double best = 0, bv = -2;
        for (int i = -30; i <= 30; ++i) {
            const double o = i * 0.05;
            const double v = horiz ? ncc(o, other) : ncc(other, o);
            if (v > bv) { bv = v; best = o; }
        }
        return best;
    };
    dx = search(true, 0);
    dy = search(false, dx);
    dx = search(true, dy);
    return true;
}

struct WorstTile { int x = 0, y = 0; double mag = -1; };

static Disp rg_displacement(const RGB& im, int nx = 9, int ny = 7, WorstTile* worst = nullptr)
{
    const int W = im[0].w, H = im[0].h, ts = 128;
    struct T { int x, y, c; };
    std::vector<T> tiles;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            for (int c : {0, 2})
                tiles.push_back({32 + i * (W - 64 - ts) / (nx - 1), 32 + j * (H - 64 - ts) / (ny - 1), c});
    std::vector<double> mag(tiles.size(), -1);
    #pragma omp parallel for schedule(dynamic)
    for (size_t k = 0; k < tiles.size(); ++k) {
        double dx, dy;
        if (rg_shift(im, tiles[k].c, tiles[k].x, tiles[k].y, ts, dx, dy))
            mag[k] = std::max(std::fabs(dx), std::fabs(dy));
    }
    Disp d;
    for (size_t k = 0; k < mag.size(); ++k) {
        const double m = mag[k];
        if (m < 0) continue;
        d.mean += m; d.worst = std::max(d.worst, m); ++d.n;
        if (worst && m > worst->mag) { worst->mag = m; worst->x = tiles[k].x + ts / 2; worst->y = tiles[k].y + ts / 2; }
    }
    if (d.n) d.mean /= d.n;
    return d;
}

static void write_ppm(const std::string& path, const RGB& im, const float M[3][3],
                      int x0, int y0, int w, int h, bool red_mono, float gain)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = y0; y < y0 + h; ++y)
        for (int x = x0; x < x0 + w; ++x) {
            const float in[3] = {gain * im[0].at(x, y), gain * im[1].at(x, y), gain * im[2].at(x, y)};
            float s[3];
            to_srgb_lin(M, in, s);
            unsigned char px[3];
            if (red_mono) {
                const unsigned char v = (unsigned char)std::lround(255 * srgb_gamma(0.9f * s[0] + 0.1f * s[1]));
                px[0] = px[1] = px[2] = v;
            } else {
                for (int c = 0; c < 3; ++c) px[c] = (unsigned char)std::lround(255 * srgb_gamma(s[c]));
            }
            std::fwrite(px, 1, 3, f);
        }
    std::fclose(f);
}

// Crops are 600x450 around the tile where the uncorrected image has its
// largest R/B shift (cx < 0), or at (cx, cy).  Configurations needing a
// profile are skipped when lensfun has none for the lens.
static int real(const char* rawpath, const char* outdir, int cx, int cy, float gain)
{
    Camera cam;
    ProcessingBuffer sample = load_bayer(rawpath, cam);
    for (auto& v : sample.data) v /= sample.white_level;
    sample.white_level = 1.0f;
    const bool has_profile = find_lens_profile(cam.make, cam.model, cam.lens_make, cam.lens_model,
                                               cam.focal, cam.aperture).profile_found;
    std::printf("# %s | %s %s | %s %s | %.1f mm f/%.1f ISO %.0f | %dx%d | profile %s\n", rawpath,
                cam.make.c_str(), cam.model.c_str(), cam.lens_make.c_str(), cam.lens_model.c_str(),
                cam.focal, cam.aperture, cam.iso, sample.width, sample.height, has_profile ? "yes" : "no");
    std::printf("config\tdisp_mean\tdisp_worst\ttiles\n");
    static const char* kReal[] = {"none", "P", "U"};
    for (const char* name : kReal) {
        const Config* cf = nullptr;
        for (const auto& c : kConfigs) if (std::string(c.name) == name) cf = &c;
        if (cf->profile && !has_profile) { std::printf("%s\t-\t-\t-\n", name); continue; }
        RGB out = run_config(sample, *cf, cam);
        WorstTile wt;
        Disp d = rg_displacement(out, 9, 7, &wt);
        std::printf("%s\t%.3f\t%.3f\t%d\n", name, d.mean, d.worst, d.n);
        std::fflush(stdout);
        if (gain <= 0) {
            std::vector<float> g;
            for (size_t i = 0; i < out[1].d.size(); i += 7) g.push_back(out[1].d[i]);
            std::nth_element(g.begin(), g.begin() + size_t(g.size() * 0.995), g.end());
            gain = 0.9f / std::max(g[size_t(g.size() * 0.995)], 1e-3f);
        }
        if (cx < 0) {
            cx = std::clamp(wt.x - 300, 0, out[0].w - 600);
            cy = std::clamp(wt.y - 225, 0, out[0].h - 450);
            std::printf("# crop at %d,%d (largest uncorrected shift %.2f px)\n", cx, cy, wt.mag);
        }
        const std::string base = std::string(outdir) + "/" + name;
        write_ppm(base + "_colour.ppm", out, cam.to_srgb, cx, cy, 600, 450, false, gain);
        write_ppm(base + "_red.ppm", out, cam.to_srgb, cx, cy, 600, 450, true, gain);
    }
    return 0;
}

// Validates the real-sample estimator on a synthetic scene, where the
// truth is known: estimator reading vs truth residual, per configuration.
static int validate(const char* rawpath)
{
    Camera cam;
    ProcessingBuffer sample = load_bayer(rawpath, cam);
    const RGB truth = make_truth(demosaic(sample));
    const int W = truth[0].w, H = truth[0].h;
    CaModel m;
    m.cx = 0.5 * (W - 1);
    m.cy = 0.5 * (H - 1);
    m.mag[0] = 1.0002;
    m.mag[2] = 0.9997;
    ProcessingBuffer mos = make_mosaic(truth, m, cam, 200.f, 1.0f, 7);
    std::printf("config\ttruth_mean\ttruth_worst\test_mean\test_worst\n");
    // The truth itself: the estimator should read ~0 on it.
    Disp e0 = rg_displacement(truth);
    std::printf("truth\t0\t0\t%.3f\t%.3f\n", e0.mean, e0.worst);
    for (const auto& cf : kConfigs) {
        RGB out = run_config(mos, cf, cam);
        Disp t = displacement(out, truth), e = rg_displacement(out);
        std::printf("%s\t%.3f\t%.3f\t%.3f\t%.3f\n", cf.name, t.mean, t.worst, e.mean, e.worst);
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv)
{
    if (argc >= 4 && std::string(argv[1]) == "synth") return synth(argv[2], argv[3]);
    if (argc >= 4 && std::string(argv[1]) == "real")
        return real(argv[2], argv[3], argc > 5 ? std::atoi(argv[4]) : -1,
                    argc > 5 ? std::atoi(argv[5]) : -1, argc > 6 ? std::atof(argv[6]) : 0.0f);
    if (argc >= 3 && std::string(argv[1]) == "validate") return validate(argv[2]);
    std::fprintf(stderr, "usage: ca_measure synth <raw> <out.tsv> | real <raw> <outdir> [x y gain] | validate <raw>\n");
    return 2;
}
