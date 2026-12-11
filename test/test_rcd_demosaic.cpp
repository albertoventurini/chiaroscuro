// SPDX-License-Identifier: GPL-3.0-or-later
//
// Tests for the RCD port (src/rcd_demosaic.cpp).
//
// The key test is the differential one: RawTherapee 5.11's unmodified
// rcd_demosaic.cc (third_party/rawtherapee, compiled behind a minimal shim)
// and our port run on the same float CFA buffer and must produce
// bit-identical output everywhere except the tile seam lines, where
// upstream reads uninitialised memory (see src/rcd_demosaic.cpp).  On those
// lines the port must be no less accurate than upstream.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "rcd_demosaic.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/raw_import.h"

// Upstream (third_party/rawtherapee/rtengine) — test-only.
#include "rawimagesource.h"

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
        std::fflush(stdout);                                                  \
        try {                                                                 \
            fn();                                                             \
            ++tests_passed;                                                   \
            std::printf("PASS\n");                                            \
        } catch (const std::exception& e) {                                   \
            std::printf("FAIL: %s\n", e.what());                              \
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);             \
    } while (0)

// =========================================================================
// Scenes and helpers
// =========================================================================

struct Planes {
    int W = 0, H = 0;
    std::vector<float> r, g, b;
    Planes(int w, int h) : W(w), H(h), r((size_t)w * h), g((size_t)w * h), b((size_t)w * h) {}
    float* ch(int c) { return c == 0 ? r.data() : c == 1 ? g.data() : b.data(); }
    const float* ch(int c) const { return c == 0 ? r.data() : c == 1 ? g.data() : b.data(); }
};

// The four Bayer phases as cfarray[row & 1][col & 1].
static const unsigned PHASES[4][2][2] = {
    {{0, 1}, {1, 2}},   // RGGB
    {{1, 0}, {2, 1}},   // GRBG
    {{1, 2}, {0, 1}},   // GBRG
    {{2, 1}, {1, 0}},   // BGGR
};

// Ground-truth RGB scenes in [0, 1].
static Planes scene_dead_leaves(int W, int H, unsigned seed)
{
    Planes p(W, H);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int k = 0; k < 400; ++k) {
        float cx = u(rng) * W, cy = u(rng) * H;
        float rad = 2.f + 40.f * std::pow(u(rng), 3.f);
        float cr = 0.05f + 0.9f * u(rng), cg = 0.05f + 0.9f * u(rng), cb = 0.05f + 0.9f * u(rng);
        int y0 = std::max(0, (int)(cy - rad)), y1 = std::min(H - 1, (int)(cy + rad));
        int x0 = std::max(0, (int)(cx - rad)), x1 = std::min(W - 1, (int)(cx + rad));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad) {
                    size_t i = (size_t)y * W + x;
                    p.r[i] = cr; p.g[i] = cg; p.b[i] = cb;
                }
    }
    return p;
}

static Planes scene_zone_plate(int W, int H)
{
    Planes p(W, H);
    const float k = 3.14159265f / (2.f * std::max(W, H));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float dx = x - W / 2.f, dy = y - H / 2.f;
            float v = 0.5f + 0.4f * std::cos(k * (dx * dx + dy * dy));
            size_t i = (size_t)y * W + x;
            p.r[i] = 0.9f * v + 0.05f;
            p.g[i] = v;
            p.b[i] = 0.7f * v + 0.1f;
        }
    return p;
}

static Planes scene_ramp(int W, int H)
{
    Planes p(W, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = (size_t)y * W + x;
            p.r[i] = 0.1f + 0.8f * x / W;
            p.g[i] = 0.2f + 0.6f * y / H;
            p.b[i] = 0.3f + 0.4f * (x + y) / (W + H);
        }
    return p;
}

// Mosaic a scene into RawTherapee's range ([0, 1] -> [0, scale]).
static std::vector<float> mosaic(const Planes& s, const unsigned cfa[2][2], float scale = 60000.f)
{
    std::vector<float> raw((size_t)s.W * s.H);
    for (int y = 0; y < s.H; ++y)
        for (int x = 0; x < s.W; ++x) {
            size_t i = (size_t)y * s.W + x;
            raw[i] = s.ch(cfa[y & 1][x & 1])[i] * scale;
        }
    return raw;
}

static Planes run_port(const std::vector<float>& raw, int W, int H, const unsigned cfa[2][2])
{
    Planes out(W, H);
    bool ok = raw_mono::rcd_demosaic_core(raw.data(), W, H, cfa,
                                          out.r.data(), out.g.data(), out.b.data());
    if (!ok) throw std::runtime_error("port returned false");
    return out;
}

static Planes run_upstream(const std::vector<float>& raw, int W, int H, const unsigned cfa[2][2])
{
    rtengine::RawImageSource src(W, H, cfa);
    std::memcpy(src.rawData.data(), raw.data(), raw.size() * sizeof(float));
    src.rcd_demosaic(1, false);
    Planes out(W, H);
    std::memcpy(out.r.data(), src.red.data(), out.r.size() * sizeof(float));
    std::memcpy(out.g.data(), src.green.data(), out.g.size() * sizeof(float));
    std::memcpy(out.b.data(), src.blue.data(), out.b.size() * sizeof(float));
    return out;
}

// Tile seam lines: the first and last output row and column of every RCD
// tile.  Upstream RawTherapee reads stale VH_Dir values there (see
// src/rcd_demosaic.cpp); the port replicates the nearest computed value
// instead, so these pixels are exempt from bit-identity.
static std::vector<uint8_t> seam_mask(int W, int H)
{
    constexpr int tileSize = 194, border = 9, step = tileSize - 2 * border;
    std::vector<uint8_t> m((size_t)W * H, 0);
    auto lines = [&](int n) {
        std::vector<int> v;
        for (int start = 0; start < n; start += step) {
            int end = std::min(start + tileSize, n);
            if (start + border == end - border) continue;
            v.push_back(start + border);
            v.push_back(end - border - 1);
        }
        return v;
    };
    for (int y : lines(H))
        if (y >= 0 && y < H)
            for (int x = 0; x < W; ++x) m[(size_t)y * W + x] = 1;
    for (int x : lines(W))
        if (x >= 0 && x < W)
            for (int y = 0; y < H; ++y) m[(size_t)y * W + x] = 1;
    return m;
}

// Bitwise comparison; reports the first mismatch.  Pixels where `exempt`
// is set are skipped.
static void assert_bit_identical(const Planes& a, const Planes& b, const char* what,
                                 const std::vector<uint8_t>* exempt = nullptr)
{
    for (int c = 0; c < 3; ++c) {
        const float* pa = a.ch(c);
        const float* pb = b.ch(c);
        if (std::memcmp(pa, pb, (size_t)a.W * a.H * sizeof(float)) == 0)
            continue;
        for (size_t i = 0; i < (size_t)a.W * a.H; ++i) {
            if (exempt && (*exempt)[i]) continue;
            uint32_t ua, ub;
            std::memcpy(&ua, pa + i, 4);
            std::memcpy(&ub, pb + i, 4);
            if (ua != ub) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "%s: channel %d differs at (%zu, %zu): %.9g vs %.9g",
                              what, c, i % a.W, i / a.W, pa[i], pb[i]);
                throw std::runtime_error(msg);
            }
        }
    }
}

static void differential(const std::vector<float>& raw, int W, int H,
                         const unsigned cfa[2][2], const char* what)
{
    Planes up = run_upstream(raw, W, H, cfa);
    Planes port = run_port(raw, W, H, cfa);
    auto exempt = seam_mask(W, H);
    assert_bit_identical(up, port, what, &exempt);
}

// PSNR of an output (RT range) against a [0, 1] truth, interior only.
static double psnr(const Planes& out, const Planes& truth, float scale, int border)
{
    double se = 0;
    size_t n = 0;
    for (int c = 0; c < 3; ++c)
        for (int y = border; y < out.H - border; ++y)
            for (int x = border; x < out.W - border; ++x) {
                size_t i = (size_t)y * out.W + x;
                double d = out.ch(c)[i] / scale - truth.ch(c)[i];
                se += d * d;
                ++n;
            }
    return 10.0 * std::log10(1.0 / (se / n));
}

// Plain bilinear demosaic (reference floor for quality tests).
static Planes bilinear(const std::vector<float>& raw, int W, int H, const unsigned cfa[2][2])
{
    Planes out(W, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float sum[3] = {0, 0, 0};
            int cnt[3] = {0, 0, 0};
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int yy = y + dy, xx = x + dx;
                    if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
                    unsigned c = cfa[yy & 1][xx & 1];
                    bool cardinal_only = (c == 1);
                    if (cardinal_only && dx != 0 && dy != 0) continue;
                    sum[c] += raw[(size_t)yy * W + xx];
                    ++cnt[c];
                }
            size_t i = (size_t)y * W + x;
            unsigned own = cfa[y & 1][x & 1];
            for (int c = 0; c < 3; ++c)
                out.ch(c)[i] = (c == (int)own) ? raw[i] : (cnt[c] ? sum[c] / cnt[c] : 0.f);
        }
    return out;
}

// =========================================================================
// Differential tests: port vs unmodified upstream (bit-identical)
// =========================================================================

static void test_diff_random_all_phases()
{
    // Sizes: tiny, exactly one tile, one tile + 1 (forces a 9-px edge tile),
    // and a multi-tile size that is not a multiple of the tile step.
    const int sizes[][2] = {{40, 30}, {194, 194}, {177, 177}, {613, 401}};
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> u(0.f, 65535.f);
    for (auto& s : sizes) {
        int W = s[0], H = s[1];
        std::vector<float> raw((size_t)W * H);
        for (auto& v : raw) v = u(rng);
        for (auto& cfa : PHASES)
            differential(raw, W, H, cfa, "random");
    }
}

static void test_diff_dead_leaves_all_phases()
{
    Planes s = scene_dead_leaves(640, 480, 7);
    for (auto& cfa : PHASES)
        differential(mosaic(s, cfa), 640, 480, cfa, "dead leaves");
}

static void test_diff_zone_plate_all_phases()
{
    Planes s = scene_zone_plate(512, 384);
    for (auto& cfa : PHASES)
        differential(mosaic(s, cfa), 512, 384, cfa, "zone plate");
}

static void test_diff_clipped_and_out_of_range()
{
    // Values above 65536 (clamped by LIM01), exact zeros, negatives and
    // saturated blocks — exercises the clamp and the eps guards.
    Planes s = scene_dead_leaves(400, 300, 99);
    for (auto& cfa : PHASES) {
        std::vector<float> raw = mosaic(s, cfa, 90000.f);
        for (int y = 100; y < 160; ++y)
            for (int x = 50; x < 150; ++x) raw[(size_t)y * 400 + x] = 0.f;
        for (int y = 200; y < 260; ++y)
            for (int x = 250; x < 350; ++x) raw[(size_t)y * 400 + x] = 65535.f;
        for (int i = 0; i < 400; ++i) raw[(size_t)150 * 400 + i] = -50.f;
        differential(raw, 400, 300, cfa, "clipped");
    }
}

// On the exempt seam lines, the port must be no less accurate than upstream
// (scored against the ground truth), so the fix loses no signal.
static void seam_psnr(const Planes& s, const unsigned cfa[2][2], double& p_up, double& p_port)
{
    auto raw = mosaic(s, cfa);
    Planes up = run_upstream(raw, s.W, s.H, cfa);
    Planes port = run_port(raw, s.W, s.H, cfa);
    auto seams = seam_mask(s.W, s.H);
    double se_up = 0, se_port = 0;
    size_t n = 0;
    for (int c = 0; c < 3; ++c)
        for (int y = 12; y < s.H - 12; ++y)
            for (int x = 12; x < s.W - 12; ++x) {
                size_t i = (size_t)y * s.W + x;
                if (!seams[i]) continue;
                double du = up.ch(c)[i] / 60000.0 - s.ch(c)[i];
                double dp = port.ch(c)[i] / 60000.0 - s.ch(c)[i];
                se_up += du * du;
                se_port += dp * dp;
                ++n;
            }
    p_up = 10.0 * std::log10(n / se_up);
    p_port = 10.0 * std::log10(n / se_port);
}

static void test_seams_no_worse_than_upstream()
{
    double worst = 1e9;
    for (unsigned seed : {1u, 2u, 3u, 4u}) {
        Planes s = scene_dead_leaves(1000, 800, seed);
        for (auto& cfa : PHASES) {
            double pu, pp;
            seam_psnr(s, cfa, pu, pp);
            worst = std::min(worst, pp - pu);
        }
    }
    Planes z = scene_zone_plate(1000, 800);
    for (auto& cfa : PHASES) {
        double pu, pp;
        seam_psnr(z, cfa, pu, pp);
        std::printf("[zone plate seams: upstream %.2f, port %.2f dB] ", pu, pp);
        worst = std::min(worst, pp - pu);
    }
    std::printf("[worst port - upstream on seams: %+.3f dB] ", worst);
    ASSERT(worst > -0.05);
}

// =========================================================================
// Port-only tests
// =========================================================================

static void test_deterministic_across_threads()
{
#ifdef _OPENMP
    Planes s = scene_dead_leaves(700, 500, 3);
    auto raw = mosaic(s, PHASES[0]);
    int saved = omp_get_max_threads();
    omp_set_num_threads(1);
    Planes a = run_port(raw, 700, 500, PHASES[0]);
    omp_set_num_threads(std::max(saved, 4));
    Planes b = run_port(raw, 700, 500, PHASES[0]);
    omp_set_num_threads(saved);
    assert_bit_identical(a, b, "1 thread vs N threads");
#endif
}

static void test_measured_samples_pass_through()
{
    // scale is a power of two, so raw/65536*65536 is exact for each sample
    // at its own CFA site.
    Planes s = scene_dead_leaves(300, 200, 11);
    for (auto& cfa : PHASES) {
        auto raw = mosaic(s, cfa);
        Planes out = run_port(raw, 300, 200, cfa);
        for (int y = 0; y < 200; ++y)
            for (int x = 0; x < 300; ++x) {
                size_t i = (size_t)y * 300 + x;
                ASSERT(out.ch(cfa[y & 1][x & 1])[i] == raw[i]);
            }
    }
}

static void test_flat_field()
{
    // Constant per channel.  RCD's eps terms (1e-5 on a [0, 1] scale) make
    // the reconstruction very slightly inexact, so allow 1e-4 relative.
    const int W = 120, H = 90;
    const float val[3] = {20000.f, 40000.f, 10000.f};
    for (auto& cfa : PHASES) {
        std::vector<float> raw((size_t)W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) raw[(size_t)y * W + x] = val[cfa[y & 1][x & 1]];
        Planes out = run_port(raw, W, H, cfa);
        for (int c = 0; c < 3; ++c)
            for (size_t i = 0; i < out.r.size(); ++i)
                ASSERT(std::fabs(out.ch(c)[i] - val[c]) <= 1e-4f * val[c]);
    }
}

static void test_phase_shift_consistency()
{
    // The same scene mosaicked at a one-pixel offset (so a different Bayer
    // phase).  Green must match exactly away from tile seams.  R/B are not
    // shift-equivariant in upstream RCD: its Step 4.0 evaluates the diagonal
    // high-pass filter only at odd tile columns and reuses it at half
    // resolution, so for some phases the diagonal direction is estimated one
    // column off.  For R/B require only comparable accuracy across phases.
    const int W = 400, H = 300;
    Planes s = scene_dead_leaves(W + 1, H + 1, 21);
    auto crop = [&](int ox, int oy) {
        Planes c(W, H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int ch = 0; ch < 3; ++ch)
                    c.ch(ch)[(size_t)y * W + x] = s.ch(ch)[(size_t)(y + oy) * (W + 1) + x + ox];
        return c;
    };
    Planes a = crop(0, 0), b = crop(1, 1);  // RGGB at (1,1) is BGGR at (0,0)
    Planes oa = run_port(mosaic(a, PHASES[0]), W, H, PHASES[0]);
    Planes ob = run_port(mosaic(b, PHASES[3]), W, H, PHASES[3]);
    auto seams = seam_mask(W, H);
    for (int y = 12; y < H - 12; ++y)
        for (int x = 12; x < W - 12; ++x) {
            if (seams[(size_t)y * W + x] || seams[(size_t)(y + 1) * W + x + 1]) continue;
            ASSERT(ob.g[(size_t)y * W + x] == oa.g[(size_t)(y + 1) * W + x + 1]);
        }

    Planes big = scene_dead_leaves(640, 480, 33);
    double lo = 1e9, hi = -1e9;
    for (auto& cfa : PHASES) {
        double p = psnr(run_port(mosaic(big, cfa), 640, 480, cfa), big, 60000.f, 12);
        lo = std::min(lo, p);
        hi = std::max(hi, p);
    }
    std::printf("[PSNR across phases %.2f..%.2f dB] ", lo, hi);
    ASSERT(hi - lo < 0.5);
}

static void test_smooth_ramp_accurate()
{
    // Bilinear is exact on a linear ramp and RCD's ratio step is not, so
    // this only checks that RCD stays very accurate on smooth content.
    Planes s = scene_ramp(256, 192);
    auto raw = mosaic(s, PHASES[0]);
    double p_rcd = psnr(run_port(raw, 256, 192, PHASES[0]), s, 60000.f, 12);
    std::printf("[rcd %.1f dB] ", p_rcd);
    ASSERT(p_rcd > 80.0);
}

static void test_zone_plate_beats_bilinear()
{
    Planes s = scene_zone_plate(512, 384);
    auto raw = mosaic(s, PHASES[0]);
    double p_rcd = psnr(run_port(raw, 512, 384, PHASES[0]), s, 60000.f, 12);
    double p_bil = psnr(bilinear(raw, 512, 384, PHASES[0]), s, 60000.f, 12);
    std::printf("[rcd %.1f dB, bilinear %.1f dB] ", p_rcd, p_bil);
    ASSERT(p_rcd > p_bil + 3.0);
}

static void test_dead_leaves_beats_bilinear()
{
    Planes s = scene_dead_leaves(512, 384, 5);
    auto raw = mosaic(s, PHASES[0]);
    double p_rcd = psnr(run_port(raw, 512, 384, PHASES[0]), s, 60000.f, 12);
    double p_bil = psnr(bilinear(raw, 512, 384, PHASES[0]), s, 60000.f, 12);
    std::printf("[rcd %.1f dB, bilinear %.1f dB] ", p_rcd, p_bil);
    ASSERT(p_rcd > p_bil + 1.0);
}

static void test_cancel()
{
    Planes s = scene_dead_leaves(600, 400, 2);
    auto raw = mosaic(s, PHASES[0]);
    Planes out(600, 400);
    std::atomic<bool> cancel{true};
    ASSERT(!raw_mono::rcd_demosaic_core(raw.data(), 600, 400, PHASES[0],
                                        out.r.data(), out.g.data(), out.b.data(), &cancel));

    raw_mono::ProcessingBuffer buf;
    buf.width = 600; buf.height = 400; buf.white_level = 60000.f;
    buf.filters = 0x94949494u;  // RGGB
    buf.data = raw;
    auto res = raw_mono::rcd_demosaic_native(buf, &cancel);
    ASSERT(!res.has_rgb());
}

static void test_native_wrapper()
{
    // ProcessingBuffer in [0, white_level] -> DemosaicResult in the same range.
    const int W = 300, H = 200;
    Planes s = scene_dead_leaves(W, H, 8);
    const float wl = 4095.f * 2.1f;  // 12-bit after a 2.1x WB gain
    raw_mono::ProcessingBuffer buf;
    buf.width = W; buf.height = H; buf.white_level = wl;
    buf.filters = 0x94949494u;  // RGGB
    buf.data = mosaic(s, PHASES[0], wl);
    ASSERT(buf.cfa_color(0, 0) == 0);  // RGGB: red at the origin

    auto res = raw_mono::rcd_demosaic_native(buf);
    ASSERT(res.has_rgb());
    ASSERT(res.rgb.width == W && res.rgb.height == H);
    ASSERT(res.rgb.white_level == wl);
    ASSERT(res.mono.width == W && res.mono.height == H);
    double se = 0;
    size_t n = 0;
    for (int y = 12; y < H - 12; ++y)
        for (int x = 12; x < W - 12; ++x) {
            size_t i = (size_t)y * W + x;
            for (int c = 0; c < 3; ++c) {
                float v = res.rgb.data[i * 3 + c];
                ASSERT(std::isfinite(v) && v >= 0.f);
                double d = v / wl - s.ch(c)[i];
                se += d * d;
                ++n;
            }
        }
    ASSERT(10.0 * std::log10(1.0 / (se / n)) > 25.0);
}

#ifdef TEST_RAW_FILE
static void test_raw_file_end_to_end()
{
    auto img = raw_mono::load_raw(TEST_RAW_FILE);
    auto buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul);
    auto res = raw_mono::rcd_demosaic_native(buf);
    ASSERT(res.has_rgb());
    ASSERT(res.rgb.width == buf.width && res.rgb.height == buf.height);
    for (float v : res.rgb.data) ASSERT(std::isfinite(v) && v >= 0.f);
    for (float v : res.mono.data) ASSERT(std::isfinite(v));
}
#endif

int main()
{
    std::printf("RCD demosaic tests\n\n  Differential (port vs RawTherapee 5.11, bit-identical):\n");
    RUN_TEST(test_diff_random_all_phases);
    RUN_TEST(test_diff_dead_leaves_all_phases);
    RUN_TEST(test_diff_zone_plate_all_phases);
    RUN_TEST(test_diff_clipped_and_out_of_range);
    RUN_TEST(test_seams_no_worse_than_upstream);

    std::printf("\n  Port:\n");
    RUN_TEST(test_deterministic_across_threads);
    RUN_TEST(test_measured_samples_pass_through);
    RUN_TEST(test_flat_field);
    RUN_TEST(test_phase_shift_consistency);
    RUN_TEST(test_smooth_ramp_accurate);
    RUN_TEST(test_zone_plate_beats_bilinear);
    RUN_TEST(test_dead_leaves_beats_bilinear);
    RUN_TEST(test_cancel);
    RUN_TEST(test_native_wrapper);

#ifdef TEST_RAW_FILE
    std::printf("\n  Integration tests (RAW file: %s):\n", TEST_RAW_FILE);
    RUN_TEST(test_raw_file_end_to_end);
#else
    std::printf("\n  (Integration tests skipped — no TEST_RAW_FILE)\n");
#endif

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
