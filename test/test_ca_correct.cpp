// Tests for the automatic lateral CA correction (src/ca_correct.cpp), a
// port of RawTherapee 5.11 CA_correct_RT.
//
//  - bit-identical to upstream's scalar path run with one thread, on a
//    synthetic mosaic and (with TEST_RAW_FILE) on a crop of the sample;
//  - independent of the thread count;
//  - G samples untouched;
//  - a known radial CA is measured and corrected;
//  - no CA in, (almost) nothing changed.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "raw_mono/ca_correct.h"
#include "raw_mono/pipeline.h"
#include "rawimagesource.h"

#ifdef TEST_RAW_FILE
#include "raw_mono/raw_import.h"
#endif

// ── Test helpers ─────────────────────────────────────────────────────────

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-50s ", #fn);                                         \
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

static const unsigned kRGGB[2][2] = {{0, 1}, {1, 2}};

// ── Synthetic scene ─────────────────────────────────────────────────────

// A colourful scene of anti-aliased discs and bars on a gradient, defined
// at any real position so channels can be sampled with sub-pixel shifts.
struct Scene {
    struct Disc { float x, y, r, c[3]; };
    struct Bar  { float x0, y0, x1, y1, w, c[3]; };
    std::vector<Disc> discs;
    std::vector<Bar> bars;
    int w, h;
    static constexpr int kCell = 32;
    int gw = 0, gh = 0;
    std::vector<std::vector<int>> cells;   // >= 0 disc, < 0 bar (-1 - index)

    Scene(int w_, int h_, unsigned seed) : w(w_), h(h_)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        const int ndiscs = static_cast<int>(260.0 * w * h / (768.0 * 768.0));
        const int nbars = static_cast<int>(120.0 * w * h / (768.0 * 768.0));
        for (int i = 0; i < ndiscs; ++i)
            discs.push_back({u(rng) * w, u(rng) * h, 4 + u(rng) * 28, {}});
        for (int i = 0; i < nbars; ++i) {
            float x = u(rng) * w, y = u(rng) * h, a = u(rng) * 6.2832f, l = 20 + u(rng) * 120;
            bars.push_back({x, y, x + l * std::cos(a), y + l * std::sin(a), 1.5f + u(rng) * 4, {}});
        }
        // Mostly near-neutral tones with a mild tint, as in real scenes
        // (lateral CA shows on luminance edges).
        auto tone = [&](float* c) {
            float l = 0.05f + 0.9f * u(rng);
            for (int ch = 0; ch < 3; ++ch)
                c[ch] = std::clamp(l * (0.85f + 0.3f * u(rng)), 0.02f, 0.98f);
        };
        for (auto& d : discs) tone(d.c);
        for (auto& b : bars) tone(b.c);

        // Cell index: shapes listed in every cell their 1 px-padded bounds
        // touch, kept in drawing order.
        gw = (w + kCell - 1) / kCell + 2;
        gh = (h + kCell - 1) / kCell + 2;
        cells.assign(static_cast<size_t>(gw) * gh, {});
        auto add = [&](float x0, float y0, float x1, float y1, int id) {
            int cx0 = std::max(0, int(std::floor(x0 / kCell)) + 1), cx1 = std::min(gw - 1, int(std::floor(x1 / kCell)) + 1);
            int cy0 = std::max(0, int(std::floor(y0 / kCell)) + 1), cy1 = std::min(gh - 1, int(std::floor(y1 / kCell)) + 1);
            for (int cy = cy0; cy <= cy1; ++cy)
                for (int cx = cx0; cx <= cx1; ++cx) cells[static_cast<size_t>(cy) * gw + cx].push_back(id);
        };
        for (size_t i = 0; i < discs.size(); ++i) {
            const auto& d = discs[i];
            add(d.x - d.r - 2, d.y - d.r - 2, d.x + d.r + 2, d.y + d.r + 2, int(i));
        }
        for (size_t i = 0; i < bars.size(); ++i) {
            const auto& b = bars[i];
            float m = b.w + 2;
            add(std::min(b.x0, b.x1) - m, std::min(b.y0, b.y1) - m,
                std::max(b.x0, b.x1) + m, std::max(b.y0, b.y1) + m, -1 - int(i));
        }
    }

    static float cover(float d)   // d = signed distance (negative inside)
    {
        float t = std::clamp(0.5f - d / 2.0f, 0.f, 1.f);
        return t * t * (3 - 2 * t);
    }

    float at(float x, float y, int ch) const
    {
        float v = 0.25f + 0.2f * (x / w) + 0.1f * ch * (y / h);
        int cx = std::clamp(int(std::floor(x / kCell)) + 1, 0, gw - 1);
        int cy = std::clamp(int(std::floor(y / kCell)) + 1, 0, gh - 1);
        // Discs first, then bars, each in creation order (as drawn).
        const auto& list = cells[static_cast<size_t>(cy) * gw + cx];
        for (int id : list) {
            if (id < 0) continue;
            const auto& d = discs[id];
            float dd = std::hypot(x - d.x, y - d.y) - d.r;
            if (dd < 1.5f) v += (d.c[ch] - v) * cover(dd);
        }
        for (int id : list) {
            if (id >= 0) continue;
            const auto& b = bars[-1 - id];
            float vx = b.x1 - b.x0, vy = b.y1 - b.y0;
            float t = std::clamp(((x - b.x0) * vx + (y - b.y0) * vy) / (vx * vx + vy * vy), 0.f, 1.f);
            float dd = std::hypot(x - (b.x0 + t * vx), y - (b.y0 + t * vy)) - b.w * 0.5f;
            if (dd < 1.5f) v += (b.c[ch] - v) * cover(dd);
        }
        return v;
    }
};

// RGGB mosaic in 0..65535.  R and B are sampled at positions scaled
// radially about the centre by (1 + kR) and (1 + kB): lateral CA.
static std::vector<float> mosaic(const Scene& s, float kR, float kB)
{
    std::vector<float> m(static_cast<size_t>(s.w) * s.h);
    const float cx = 0.5f * (s.w - 1), cy = 0.5f * (s.h - 1);
    #pragma omp parallel for
    for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x) {
            int ch = kRGGB[y & 1][x & 1];
            float k = ch == 0 ? kR : ch == 2 ? kB : 0.f;
            float sx = cx + (x - cx) * (1 + k), sy = cy + (y - cy) * (1 + k);
            m[static_cast<size_t>(y) * s.w + x] = 65535.f * s.at(sx, sy, ch);
        }
    return m;
}

// Run the port on a copy.
static std::vector<float> run_port(std::vector<float> d, int w, int h,
                                   int iterations = 2, raw_mono::CaFit* fit = nullptr)
{
    std::vector<float*> rows(h);
    for (int i = 0; i < h; ++i) rows[i] = d.data() + static_cast<size_t>(i) * w;
    raw_mono::ca_correct_rt(rows.data(), w, h, kRGGB, iterations, true, 0, fit);
    return d;
}

// Run upstream (scalar path, one thread) on a copy.
static std::vector<float> run_upstream(const std::vector<float>& d, int w, int h,
                                       int iterations = 2)
{
    rtengine::RawImageSource src(w, h, kRGGB);
    std::copy(d.begin(), d.end(), src.rawData.data());
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    src.CA_correct_RT(true, iterations, 0.0, 0.0, true, 0, src.rawData,
                      nullptr, false, false, nullptr, true);
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    return std::vector<float>(src.rawData.data(), src.rawData.data() + d.size());
}

static size_t count_diff(const std::vector<float>& a, const std::vector<float>& b)
{
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    return n;
}

// RMS over R and B sites of (image - truth), in a central window that
// excludes the outer 64 px.
static double rb_error(const std::vector<float>& img, const std::vector<float>& truth,
                       int w, int h)
{
    double s = 0;
    size_t n = 0;
    for (int y = 64; y < h - 64; ++y)
        for (int x = 64; x < w - 64; ++x) {
            if (kRGGB[y & 1][x & 1] == 1) continue;
            double d = img[static_cast<size_t>(y) * w + x] - truth[static_cast<size_t>(y) * w + x];
            s += d * d;
            ++n;
        }
    return std::sqrt(s / n);
}

// Residual displacement of colour ch (0 = R, 2 = B) in the 96x96 tile at
// (tx, ty): the shift (dx, dy) of the true scene that best matches the
// samples, by least squares over a 0.05 px grid, one axis at a time.
static void residual_shift(const Scene& s, const std::vector<float>& img, int ch,
                           int tx, int ty, double& dx, double& dy)
{
    auto cost = [&](double ox, double oy) {
        double e = 0;
        for (int y = ty; y < ty + 96; ++y)
            for (int x = tx; x < tx + 96; ++x) {
                if (int(kRGGB[y & 1][x & 1]) != ch) continue;
                double d = img[static_cast<size_t>(y) * s.w + x] - 65535.0 * s.at(x + ox, y + oy, ch);
                e += d * d;
            }
        return e;
    };
    auto search = [&](bool horiz, double other) {
        double best = 0, be = 1e300;
        for (int i = -40; i <= 40; ++i) {
            double o = i * 0.05;
            double e = horiz ? cost(o, other) : cost(other, o);
            if (e < be) { be = e; best = o; }
        }
        return best;
    };
    dx = search(true, 0);
    dy = search(false, dx);
    dx = search(true, dy);
}

// ── Tests ────────────────────────────────────────────────────────────────

static const int W = 768, H = 768;

static void test_bit_identical_synthetic()
{
    Scene s(W, H, 1);
    auto m = mosaic(s, 0.0025f, -0.0015f);
    auto port = run_port(m, W, H);
    auto ref = run_upstream(m, W, H);
    size_t d = count_diff(port, ref);
    if (d) {
        char msg[96];
        std::snprintf(msg, sizeof msg, "%zu of %zu samples differ", d, m.size());
        throw std::runtime_error(msg);
    }
    ASSERT(count_diff(port, m) > 0);   // it did correct something
}

static void test_bit_identical_one_iteration()
{
    Scene s(W, H, 2);
    auto m = mosaic(s, -0.002f, 0.002f);
    ASSERT(count_diff(run_port(m, W, H, 1), run_upstream(m, W, H, 1)) == 0);
}

static void test_thread_count_independent()
{
#ifdef _OPENMP
    Scene s(W, H, 3);
    auto m = mosaic(s, 0.0025f, -0.0015f);
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    auto one = run_port(m, W, H);
    omp_set_num_threads(std::max(threads, 4));
    auto many = run_port(m, W, H);
    omp_set_num_threads(threads);
    ASSERT(count_diff(one, many) == 0);
#endif
}

static void test_green_untouched()
{
    Scene s(W, H, 4);
    auto m = mosaic(s, 0.0025f, -0.0015f);
    raw_mono::ProcessingBuffer buf;
    buf.width = W;
    buf.height = H;
    buf.filters = 0x94949494;
    buf.white_level = 4095.0f;
    buf.data = m;
    for (auto& v : buf.data) v *= 4095.0f / 65535.0f;
    auto before = buf.data;
    ASSERT(raw_mono::correct_lateral_ca(buf));
    size_t changed_rb = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t i = static_cast<size_t>(y) * W + x;
            if (kRGGB[y & 1][x & 1] == 1)
                ASSERT(std::memcmp(&buf.data[i], &before[i], sizeof(float)) == 0);
            else
                changed_rb += buf.data[i] != before[i];
        }
    ASSERT(changed_rb > 0);
}

static void test_known_ca_is_corrected()
{
    // Radial lateral CA on a 2048x1536 frame (enough 128 px blocks for the
    // fit, like a real photo): R magnified by 0.1 %, B shrunk by 0.06 %, so
    // at the corners R is off by 1.0 / 0.8 px and B by 0.6 / 0.5 px.
    const int w = 2048, h = 1536;
    Scene s(w, h, 5);
    const float kR = 0.001f, kB = -0.0006f;
    auto m = mosaic(s, kR, kB);
    raw_mono::CaFit fit;
    auto out = run_port(m, w, h, 2, &fit);
    ASSERT(fit.valid);
    if (std::getenv("CA_FIT")) {
        raw_mono::CaFit f1;
        run_port(m, w, h, 1, &f1);
        std::printf("\n    polyord %d; R horizontal shift fit/true, first iteration:", f1.polyord);
        for (int v = 1; v < f1.vblsz - 1; v += 6) {
            std::printf("\n    v%2d:", v);
            for (int hb = 1; hb < f1.hblsz - 1; hb += 3) {
                double r[2];
                raw_mono::ca_fit_shift(f1, 0, v, hb, r);
                double x = (hb - 1) * 112 + 56 - 0.5 * (w - 1);
                std::printf(" %+.2f/%+.2f", r[1], kR * x);
            }
        }
    }
    // Corner, edge and mid-frame tiles, 64 px in from the frame edge.
    const int tiles[][2] = {{64, 64}, {w - 160, 64}, {64, h - 160}, {w - 160, h - 160},
                            {w / 2 - 48, 64}, {64, h / 2 - 48}, {w / 4, h / 4}};
    double worst_before = 0, worst_after = 0, sum_before = 0, sum_after = 0;
    for (const auto& t : tiles)
        for (int ch : {0, 2}) {
            double bx, by, ax, ay;
            residual_shift(s, m, ch, t[0], t[1], bx, by);
            residual_shift(s, out, ch, t[0], t[1], ax, ay);
            worst_before = std::max({worst_before, std::fabs(bx), std::fabs(by)});
            worst_after = std::max({worst_after, std::fabs(ax), std::fabs(ay)});
            sum_before += std::fabs(bx) + std::fabs(by);
            sum_after += std::fabs(ax) + std::fabs(ay);
            if (std::getenv("CA_DEBUG"))
                std::printf("\n    tile %4d,%4d %c: before %+.2f %+.2f  after %+.2f %+.2f",
                            t[0], t[1], ch ? 'B' : 'R', bx, by, ax, ay);
        }
    std::printf("%s[residual shift: mean %.2f -> %.2f, worst %.2f -> %.2f px] ",
                std::getenv("CA_DEBUG") ? "\n    " : "", sum_before / 28, sum_after / 28,
                worst_before, worst_after);
    // Upstream's correction is deliberately conservative (it keeps a new
    // R/B value only where it reduces |G - R/B|), and its fit is weakest
    // in the outermost blocks: measured 0.95 -> 0.25 px worst.
    ASSERT(worst_before > 0.8);
    ASSERT(sum_after < 0.25 * sum_before);
    ASSERT(worst_after <= 0.3);
}

static void test_no_ca_changes_little()
{
    Scene s(W, H, 6);
    auto m = mosaic(s, 0.f, 0.f);
    auto out = run_port(m, W, H);
    double e = rb_error(out, m, W, H);
    auto ca = mosaic(s, 0.0025f, -0.0015f);
    double ca_err = rb_error(ca, m, W, H);
    std::printf("[change %.0f vs CA error %.0f] ", e, ca_err);
    ASSERT(e < 0.1 * ca_err);
}

#ifdef TEST_RAW_FILE
static void test_bit_identical_sample_crop()
{
    // 1024x1024 crop of the sample's white-balanced Bayer data, scaled to
    // 0..65535, from the upper right where the lens's CA is strongest.
    auto raw = raw_mono::load_raw(TEST_RAW_FILE);
    raw_mono::ProcessingBuffer buf = raw_mono::subtract_black(raw);
    raw_mono::normalise_channels(buf, raw.cam_mul);
    const int cw = 1024, ch = 1024;
    const int x0 = (buf.width - cw) & ~1, y0 = 0;
    unsigned cfa[2][2];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            int v = buf.cfa_color(y0 + r, x0 + c);
            cfa[r][c] = v == 3 ? 1u : unsigned(v);
        }
    ASSERT(cfa[0][0] == 0 && cfa[1][1] == 2);   // the crop starts on RGGB
    std::vector<float> m(static_cast<size_t>(cw) * ch);
    const float scale = 65535.f / buf.white_level;
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x)
            m[static_cast<size_t>(y) * cw + x] =
                buf.data[static_cast<size_t>(y0 + y) * buf.width + x0 + x] * scale;
    auto port = run_port(m, cw, ch);
    auto ref = run_upstream(m, cw, ch);
    ASSERT(count_diff(port, ref) == 0);
    ASSERT(count_diff(port, m) > 0);
}
#endif

int main()
{
    std::printf("test_ca_correct:\n");

    RUN_TEST(test_bit_identical_synthetic);
    RUN_TEST(test_bit_identical_one_iteration);
    RUN_TEST(test_thread_count_independent);
    RUN_TEST(test_green_untouched);
    RUN_TEST(test_known_ca_is_corrected);
    RUN_TEST(test_no_ca_changes_little);
#ifdef TEST_RAW_FILE
    RUN_TEST(test_bit_identical_sample_crop);
#endif

    std::printf("\n%d / %d tests passed.\n", tests_passed, tests_run);
    return (tests_passed == tests_run) ? 0 : 1;
}
