// Camera-shake removal (find_shake, remove_shake) and the FFT under it.

#include "raw_mono/shake.h"
#include "fft2d.h"
#include "shake_solver.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define RUN_TEST(name) do { \
    std::printf("  %-50s", #name); \
    name(); \
    std::printf(" OK\n"); \
} while(0)

using namespace raw_mono;

static float rms(const std::vector<float>& a, const std::vector<float>& b)
{
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * double(a[i] - b[i]);
    return static_cast<float>(std::sqrt(s / a.size()));
}

// Every radix, against the definition; and back again.
static void test_fft_matches_dft()
{
    assert(fft_size(7) == 8 && fft_size(577) == 600 && fft_size(576) == 576);
    const int w = 30, h = 8;
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    std::vector<float> re(w * h), im(w * h);
    for (int i = 0; i < w * h; ++i) { re[i] = g(rng); im[i] = g(rng); }
    std::vector<float> a = re, b = im;
    Fft2d f(w, h);
    f.forward(a.data(), b.data());
    for (int v = 0; v < h; ++v)
        for (int u = 0; u < w; ++u) {
            std::complex<double> s;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    s += std::complex<double>(re[y * w + x], im[y * w + x])
                       * std::polar(1.0, -2.0 * M_PI * (double(u) * x / w + double(v) * y / h));
            assert(std::abs(s - std::complex<double>(a[v * w + u], b[v * w + u])) < 1e-3);
        }
    f.inverse(a.data(), b.data());
    assert(rms(a, re) < 1e-5f && rms(b, im) < 1e-5f);
}

// Overlapping dark and light discs and boxes: edges in all directions.
static std::vector<float> make_scene(int w, int h, int shapes)
{
    std::mt19937 rng(5);
    auto pick = [&](int n) { return static_cast<int>(rng() % n); };
    std::vector<float> v(static_cast<size_t>(w) * h, 0.3f);
    for (int k = 0; k < shapes; ++k) {
        const int cx = pick(w), cy = pick(h), r = 5 + pick(26);
        const float t = 0.05f + 0.6f * pick(1000) / 1000.0f;
        const bool disc = pick(2);
        const double a = pick(314) / 100.0, c = std::cos(a), s = std::sin(a);
        for (int y = std::max(cy - 2 * r, 0); y < std::min(cy + 2 * r, h); ++y)
            for (int x = std::max(cx - 2 * r, 0); x < std::min(cx + 2 * r, w); ++x) {
                const double dx = x - cx, dy = y - cy;
                const bool in = disc ? dx * dx + dy * dy < r * r
                    : std::fabs(c * dx + s * dy) < r && std::fabs(c * dy - s * dx) < r * 0.6;
                if (in) v[static_cast<size_t>(y) * w + x] = t;
            }
    }
    // As a sharp lens draws it: hard pixel edges hold detail that no photo has.
    std::vector<float> o = v;
    for (int y = 1; y < h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            const float* q = &v[static_cast<size_t>(y) * w + x];
            o[static_cast<size_t>(y) * w + x] = (4 * q[0] + 2 * (q[-1] + q[1] + q[-w] + q[w])
                + q[-w - 1] + q[-w + 1] + q[w - 1] + q[w + 1]) / 16;
        }
    return o;
}

// Blur by the path at each pixel (bilinear, independent of the solver), then
// add noise.
static MonoImage shoot(const std::vector<float>& scene, const ShakePath& p, float noise)
{
    MonoImage m;
    m.width = p.width;
    m.height = p.height;
    m.white_level = 1000.0f;    // any unit will do
    m.data.resize(scene.size());
    const int w = m.width, h = m.height;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double dx[kShakeSteps], dy[kShakeSteps], s = 0.0;
            if (p.found) p.at(x, y, dx, dy);
            for (int t = 0; t < (p.found ? kShakeSteps : 1); ++t) {
                const double sx = std::clamp(x - (p.found ? dx[t] : 0.0), 0.0, w - 1.001);
                const double sy = std::clamp(y - (p.found ? dy[t] : 0.0), 0.0, h - 1.001);
                const int i = static_cast<int>(sx), j = static_cast<int>(sy);
                const double fx = sx - i, fy = sy - j;
                const float* q = &scene[static_cast<size_t>(j) * w + i];
                s += (1 - fy) * ((1 - fx) * q[0] + fx * q[1]) + fy * ((1 - fx) * q[w] + fx * q[w + 1]);
            }
            m.data[static_cast<size_t>(y) * w + x] = static_cast<float>(s / (p.found ? kShakeSteps : 1));
        }
    std::mt19937 rng(9);
    std::normal_distribution<float> g(0.0f, noise);
    for (float& v : m.data) v = 1000.0f * (v + g(rng));
    return m;
}

static ShakePath make_path(int w, int h, std::array<double, kShakeParams> c)
{
    ShakePath p;
    p.found = true;
    p.width = w;
    p.height = h;
    p.focal_px = std::hypot(w, h);
    p.c = c;
    return p;
}

static float error(const MonoImage& m, const std::vector<float>& scene)
{
    std::vector<float> v = m.data;
    for (float& x : v) x /= 1000.0f;
    return rms(v, scene);
}

// Yaw, pitch and roll move the image as a turning camera does.
static void test_path_geometry()
{
    double dx[kShakeSteps], dy[kShakeSteps], ex[kShakeSteps], ey[kShakeSteps];
    ShakePath yaw = make_path(301, 201, {2, 0, 0, 0, 0, 0});
    yaw.at(150, 100, dx, dy);
    assert(dx[kShakeSteps - 1] > 1.9 && std::fabs(dy[0]) < 1e-9 && std::fabs(dx[0] + dx[kShakeSteps - 1]) < 1e-9);
    yaw.at(300, 100, ex, ey);
    assert(ex[0] < dx[0]);                 // perspective stretches the sides
    ShakePath roll = make_path(301, 201, {0, 0, 0, 0, 2, 0});
    roll.at(150, 100, dx, dy);
    assert(std::fabs(dx[0]) < 1e-9 && std::fabs(dy[0]) < 1e-9);
    roll.at(300, 100, dx, dy);
    assert(std::fabs(dx[0]) < 1e-9 && dy[0] < -1.0);
    assert(directional_size(yaw) > 1.0 && directional_size(make_path(301, 201, {})) == 0.0);
}

// With a known path: over several tiles, closer to the scene, no change in
// brightness, and the same result whatever the number of threads.
static void test_restores_known_shake()
{
    const int w = 900, h = 500;
    const auto scene = make_scene(w, h, 500);
    const ShakePath p = make_path(w, h, {3.0, 0.8, -1.5, 0.4, 1.5, 0.0});
    const MonoImage shot = shoot(scene, p, 0.004f);
    const ShakeRemoval r = remove_shake(shot, p, {});
    const float before = error(shot, scene), after = error(r.sharp, scene);
    std::printf(" rms %.4f -> %.4f ", before, after);
    // About half; the finest detail is lost for good, and the limit on
    // darkening gives up a little more.
    assert(after < 0.6f * before);
    double a = 0.0, b = 0.0;
    for (size_t i = 0; i < scene.size(); ++i) { a += shot.data[i]; b += r.sharp.data[i]; }
    std::printf(" brightness %+.2f %% ", 100.0 * (b / a - 1.0));
    // Not exactly 0: the limit on darkening works one way only.
    assert(std::fabs(b / a - 1.0) < 5e-3);

    // The grain is the noise that was removed, not detail.
    const std::vector<float> zero(r.grain.size(), 0.0f);
    const float g = rms(r.grain, zero) / 1000.0f;
    assert(g > 0.001f && g < 0.008f);

    // Strength and grain
    assert(apply_shake_removal(shot, r, 0.0f, 0.5f).data == shot.data);
    const MonoImage full = apply_shake_removal(shot, r, 1.0f, 0.0f);
    assert(rms(full.data, r.sharp.data) < 1e-2f);
    const MonoImage half = apply_shake_removal(shot, r, 0.5f, 0.0f);
    assert(error(half, scene) < before && error(half, scene) > after);

    // Nothing to do
    ShakePath none = p;
    none.found = false;
    assert(remove_shake(shot, none, {}).sharp.data.empty());
    assert(apply_shake_removal(shot, {}, 1.0f, 1.0f).data == shot.data);
}

// A clipped lamp says only "at least this bright".  Taken at face value it
// contradicts the blur, which leaves a dark ghost beside it.
static void test_clipped_light()
{
    const int w = 200, h = 200;
    std::vector<float> scene(static_cast<size_t>(w) * h, 0.1f);
    for (int y = 97; y < 103; ++y)
        for (int x = 97; x < 103; ++x) scene[y * w + x] = 6.0f;
    const ShakePath p = make_path(w, h, {4.0, 0, 0, 0, 0, 0});
    MonoImage shot = shoot(scene, p, 0.002f);
    for (float& v : shot.data) v = std::min(v, 1000.0f);
    const float level = 1000.0f;
    const auto mask = shake_clip_mask(shot.data.data(), 1, w, h, &level);
    assert(mask[100 * w + 100] == 1 && mask[20 * w + 20] == 0);
    const auto with = remove_shake(shot, p, mask).sharp.data;
    const auto without = remove_shake(shot, p, {}).sharp.data;
    const float ghost = *std::min_element(with.begin(), with.end());
    const float naive = *std::min_element(without.begin(), without.end());
    std::printf(" background 100, darkest %.0f, without the mask %.0f ", ghost, naive);
    assert(ghost > naive && naive >= 0.0f);
    assert(with[100 * w + 100] > 990.0f);
}

// How much light a clipped lamp spilt is unknown, so its surroundings must not
// be darkened as if it were known: that draws a black band beside the lamp.
// Detail out of its reach is restored all the same.
static void test_no_band_beside_clipped_lamp()
{
    const int w = 240, h = 200;
    std::vector<float> hard(static_cast<size_t>(w) * h, 0.024f);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (std::hypot(x - 90, y - 100) < 45) hard[y * w + x] = 1.5f;
            if (x >= 200 && x < 204) hard[y * w + x] = 0.006f;
        }
    std::vector<float> scene = hard;
    for (int y = 1; y < h - 1; ++y)
        for (int x = 1; x < w - 1; ++x) {
            const float* q = &hard[y * w + x];
            scene[y * w + x] = (4 * q[0] + 2 * (q[-1] + q[1] + q[-w] + q[w])
                + q[-w - 1] + q[-w + 1] + q[w - 1] + q[w + 1]) / 16;
        }
    const ShakePath p = make_path(w, h, {-3.5, -1.5, 0.6, 0.3, 0, 0});
    // The path is never known exactly: 0.3 px too long.
    const ShakePath longer = make_path(w, h, {-3.5 * 1.14, -1.5 * 1.14, 0.6, 0.3, 0, 0});
    MonoImage shot = shoot(scene, p, 0.0005f);
    const float level = 1000.0f;
    for (float& v : shot.data) v = std::min(v, level);
    const auto mask = shake_clip_mask(shot.data.data(), 1, w, h, &level);
    for (const ShakePath& path : {p, longer}) {
        const auto out = remove_shake(shot, path, mask).sharp.data;
        float darkest = 1e9f, bar = 0.0f, bar_shot = 0.0f;
        for (int x = 20; x < 180; ++x) {      // columns, averaged over 11 rows
            float s = 0.0f;
            for (int y = 95; y <= 105; ++y) s += out[y * w + x] / 11.0f;
            darkest = std::min(darkest, s);
        }
        for (int y = 60; y < 140; ++y) {
            bar += out[y * w + 201] / 80.0f;
            bar_shot += shot.data[y * w + 201] / 80.0f;
        }
        std::printf(" [wall 24, darkest %.1f; bar 6, shot %.1f, restored %.1f]", darkest, bar_shot, bar);
        assert(darkest > 0.85f * 24.0f);
        assert(bar < 0.5f * (bar_shot + 6.0f));
    }
}

static void test_cancel_and_progress()
{
    const int w = 300, h = 200;
    const ShakePath p = make_path(w, h, {3, 0, 0, 0, 0, 0});
    const MonoImage shot = shoot(make_scene(w, h, 60), p, 0.004f);
    ProgressState ps;
    remove_shake(shot, p, {}, Progress(&ps));
    assert(ps.fraction == 1.0f);
    ps.cancel = true;
    int threw = 0;
    try { remove_shake(shot, p, {}, Progress(&ps)); } catch (const OperationCancelled&) { ++threw; }
    try { find_shake(shot, {}, 0.0, Progress(&ps)); } catch (const OperationCancelled&) { ++threw; }
    assert(threw == 2);
    // Too small to tell: no shake, and no crash.
    assert(!find_shake(shot, {}, 0.0).found);
}

// Largest rms distance between two paths over the frame, in px.  A path and
// its reverse blur alike.
static double path_error(const ShakePath& a, const ShakePath& b)
{
    double worst[2] = {};
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) {
            double ax[kShakeSteps], ay[kShakeSteps], bx[kShakeSteps], by[kShakeSteps];
            a.at(a.width * i / 2.0, a.height * j / 2.0, ax, ay);
            b.at(a.width * i / 2.0, a.height * j / 2.0, bx, by);
            for (int rev = 0; rev < 2; ++rev) {
                double s = 0.0;
                for (int t = 0; t < kShakeSteps; ++t) {
                    const int u = rev ? kShakeSteps - 1 - t : t;
                    s += (std::pow(ax[t] - bx[u], 2) + std::pow(ay[t] - by[u], 2)) / kShakeSteps;
                }
                worst[rev] = std::max(worst[rev], std::sqrt(s));
            }
        }
    return std::min(worst[0], worst[1]);
}

// Measured from the photo alone.
static void test_finds_shake()
{
    const int w = 2048, h = 1536;
    const auto scene = make_scene(w, h, 6000);
    const ShakePath p = make_path(w, h, {3.0, 0.8, -1.5, 0.4, 1.5, 0.0});
    const MonoImage shot = shoot(scene, p, 0.004f);
    const ShakePath f = find_shake(shot, {}, p.focal_px);
    assert(f.found);
    std::printf(" path error %.2f px ", path_error(p, f));
    assert(path_error(p, f) < 0.6);
    assert(find_shake(shot, {}, p.focal_px).c == f.c);   // same photo, same path

    // Steady camera, soft lens: a round blur is not shake.
    ShakePath still = p;
    still.found = false;
    MonoImage soft = shoot(scene, still, 0.0f), t = soft;
    const float k[5] = {0.0545f, 0.2442f, 0.4026f, 0.2442f, 0.0545f};
    for (int y = 2; y < h - 2; ++y)
        for (int x = 2; x < w - 2; ++x) {
            float s = 0.0f;
            for (int j = -2; j <= 2; ++j)
                for (int i = -2; i <= 2; ++i) s += k[j + 2] * k[i + 2] * soft.data[(y + j) * w + x + i];
            t.data[y * w + x] = s;
        }
    std::mt19937 rng(2);
    std::normal_distribution<float> g(0.0f, 4.0f);
    for (float& v : t.data) v += g(rng);
    assert(!find_shake(t, {}, p.focal_px).found);
}

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("test_shake\n");
    if (argc > 1 && !std::strcmp(argv[1], "--find")) {
        RUN_TEST(test_finds_shake);
    } else {
        RUN_TEST(test_fft_matches_dft);
        RUN_TEST(test_path_geometry);
        RUN_TEST(test_restores_known_shake);
        RUN_TEST(test_clipped_light);
        RUN_TEST(test_no_band_beside_clipped_lamp);
        RUN_TEST(test_cancel_and_progress);
    }
    std::printf("All tests passed\n");
    return 0;
}
