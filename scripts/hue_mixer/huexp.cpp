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
#include "raw_mono/hue_mixer.h"
#include "raw_mono/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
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
    struct Cfg { const char* name; int radius; float eps; };
    const Cfg cfgs[] = {{"r0", 0, 0}, {"r4", 4, 1e-3f}, {"r8", 8, 1e-3f},
                        {"r16", 16, 1e-3f}, {"r8e2", 8, 1e-2f}, {"r16e1", 16, 1e-1f}};
    for (const auto& c : cfgs) {
        HueFieldParams p;
        p.radius = c.radius; p.epsilon = c.eps;
        HueField f = compute_hue_field(rgb, pi.rgb_to_srgb, p);
        auto g = compute_hue_mix_gain(f, mix_alternating());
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

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: huexp synth|time|real <raw> [outdir]\n");
        return 2;
    }
    std::string cmd = argv[1];
    if (cmd == "synth") return synth(argv[2], argc >= 4 ? std::atoi(argv[3]) : 4);
    if (cmd == "time") return timing(argv[2]);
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
