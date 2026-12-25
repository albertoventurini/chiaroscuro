#include "raw_mono/shake.h"
#include "shake_solver.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <utility>

namespace raw_mono {

using shake::Mask;
using shake::Plane;

namespace {

// Reports the tiles of an OpenMP loop as they finish.  After a cancel request
// skip the rest, and call check() after the loop: it throws.
class TileProgress {
public:
    TileProgress(const Progress& p, int tiles) : p_(p), tiles_(tiles) {}
    bool cancelled() const { return p_.cancelled(); }
    void tile_done() { p_.set(static_cast<float>(++done_) / tiles_); }

private:
    Progress p_;
    int tiles_;
    std::atomic<int> done_{0};
};

constexpr int P = kShakeParams;
constexpr int T = kShakeSteps;

// ── Filters (half-sample symmetric borders) ─────────────────────────────

int reflect(int i, int n)
{
    const int p = 2 * n;
    i = ((i % p) + p) % p;
    return i < n ? i : p - 1 - i;
}

// f(line, n) filters one line in place.
template <class F>
void each_row(Plane& a, bool parallel, F f)
{
    #pragma omp parallel for schedule(static) if (parallel)
    for (int y = 0; y < a.h; ++y) f(a.row(y), a.w);
}

template <class F>
void each_col(Plane& a, bool parallel, F f)
{
    constexpr int B = 16;
    #pragma omp parallel for schedule(static) if (parallel)
    for (int x0 = 0; x0 < a.w; x0 += B) {
        const int k = std::min(B, a.w - x0);
        std::vector<float> c(static_cast<size_t>(a.h) * k);
        for (int y = 0; y < a.h; ++y)
            for (int j = 0; j < k; ++j) c[static_cast<size_t>(j) * a.h + y] = a.at(x0 + j, y);
        for (int j = 0; j < k; ++j) f(c.data() + static_cast<size_t>(j) * a.h, a.h);
        for (int y = 0; y < a.h; ++y)
            for (int j = 0; j < k; ++j) a.at(x0 + j, y) = c[static_cast<size_t>(j) * a.h + y];
    }
}

template <class F>
Plane separable(Plane a, bool parallel, F f)
{
    each_row(a, parallel, f);
    each_col(a, parallel, f);
    return a;
}

Plane gaussian(const Plane& a, double sigma, bool parallel = false)
{
    const int r = static_cast<int>(4.0 * sigma + 0.5);
    std::vector<float> k(r + 1);
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
    for (int i = 0; i <= r; ++i)
        k[i] = static_cast<float>(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
    return separable(a, parallel, [&](float* v, int n) {
        std::vector<float> e(n + 2 * r);
        for (int i = 0; i < n + 2 * r; ++i) e[i] = v[reflect(i - r, n)];
        for (int i = 0; i < n; ++i) v[i] = k[0] * e[i + r];
        for (int j = 1; j <= r; ++j)
            for (int i = 0; i < n; ++i) v[i] += k[j] * (e[i + r - j] + e[i + r + j]);
    });
}

Plane box_mean(const Plane& a, int size)
{
    const int r = size / 2;
    return separable(a, false, [&](float* v, int n) {
        std::vector<double> c(n + size + 1, 0.0);
        for (int i = 0; i < n + 2 * r; ++i) c[i + 1] = c[i] + v[reflect(i - r, n)];
        for (int i = 0; i < n; ++i) v[i] = static_cast<float>((c[i + size] - c[i]) / size);
    });
}

Plane box_max(const Plane& a, int size, bool parallel = false)
{
    const int r = size / 2;
    return separable(a, parallel, [&](float* v, int n) {
        std::vector<float> e(n + 2 * r);
        for (int i = 0; i < n + 2 * r; ++i) e[i] = v[reflect(i - r, n)];
        for (int i = 0; i < n; ++i) v[i] = e[i];
        for (int j = 1; j < size; ++j)
            for (int i = 0; i < n; ++i) v[i] = std::max(v[i], e[i + j]);
    });
}

// Bilinear resize, aligned on the outer edges.
Plane resize(const Plane& a, double scale)
{
    const int w = static_cast<int>(std::lround(a.w * scale));
    const int h = static_cast<int>(std::lround(a.h * scale));
    auto axis = [](int n, int m, std::vector<int>& i, std::vector<float>& f) {
        for (int k = 0; k < m; ++k) {
            const double c = std::clamp((k + 0.5) * n / m - 0.5, 0.0, n - 1.0);
            const int lo = std::min(static_cast<int>(c), std::max(n - 2, 0));
            i.push_back(lo);
            f.push_back(static_cast<float>(c - lo));
        }
    };
    std::vector<int> ix, iy;
    std::vector<float> fx, fy;
    axis(a.w, w, ix, fx);
    axis(a.h, h, iy, fy);
    Plane o(w, h);
    for (int y = 0; y < h; ++y) {
        const float *p = a.row(iy[y]), *q = a.row(std::min(iy[y] + 1, a.h - 1));
        for (int x = 0; x < w; ++x) {
            const int i = ix[x], j = std::min(i + 1, a.w - 1);
            const float t = p[i] + fx[x] * (p[j] - p[i]), b = q[i] + fx[x] * (q[j] - q[i]);
            o.at(x, y) = t + fy[y] * (b - t);
        }
    }
    return o;
}

Plane crop(const Plane& a, int x0, int y0, int w, int h)
{
    Plane o(w, h);
    for (int y = 0; y < h; ++y) std::copy_n(a.row(y0 + y) + x0, w, o.row(y));
    return o;
}

// ── Noise: variance = a*Y + b ───────────────────────────────────────────

struct Noise { double a = 0.0, b = 0.0; };

// From the calmest blocks at each brightness.  Uses the plain variance of
// plane-detrended blocks, so it also holds for the slightly correlated noise
// that demosaicing leaves.  ok: 1 = usable pixel; may be empty.
Noise measure_noise(const std::vector<const Plane*>& img, const std::vector<const Plane*>& ok)
{
    constexpr int N = 8;
    constexpr double kDof = N * N - 3;
    // The 10 % quantile of a chi-square, as a multiple of its mean, inverted.
    // 36.6 degrees of freedom: correlation leaves about 60 % of kDof.
    constexpr double kLowToMean = 1.3994932;
    double n2 = 0.0;
    for (int i = 0; i < N; ++i) n2 += N * (i - 3.5) * (i - 3.5);

    std::vector<std::pair<float, float>> mv;   // mean, variance
    for (size_t k = 0; k < img.size(); ++k) {
        const Plane& a = *img[k];
        const int bw = a.w / N, bh = a.h / N;
        std::vector<std::pair<float, float>> part(static_cast<size_t>(bw) * bh, {0.0f, -1.0f});
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < bh; ++j)
            for (int i = 0; i < bw; ++i) {
                double s = 0.0, ss = 0.0, sx = 0.0, sy = 0.0;
                bool good = true;
                for (int y = 0; y < N; ++y)
                    for (int x = 0; x < N; ++x) {
                        const double v = a.at(i * N + x, j * N + y);
                        if (!ok.empty() && ok[k]->at(i * N + x, j * N + y) <= 0.99f) good = false;
                        s += v; ss += v * v; sx += v * (x - 3.5); sy += v * (y - 3.5);
                    }
                if (!good) continue;
                const double var = ss - s * s / (N * N) - sx * sx / n2 - sy * sy / n2;
                part[static_cast<size_t>(j) * bw + i] = {static_cast<float>(s / (N * N)),
                                                         static_cast<float>(std::max(var, 0.0) / kDof)};
            }
        for (auto& p : part) if (p.second >= 0.0f) mv.push_back(p);
    }
    if (mv.size() < 30) return {};
    std::sort(mv.begin(), mv.end());

    const int bins = std::clamp<int>(static_cast<int>(mv.size() / 60), 1, 24);
    std::vector<double> m, v;
    std::vector<float> t;
    for (int k = 0; k < bins; ++k) {
        const size_t lo = mv.size() * k / bins, hi = mv.size() * (k + 1) / bins;
        t.clear();
        double mean = 0.0;
        for (size_t i = lo; i < hi; ++i) { mean += mv[i].first; t.push_back(mv[i].second); }
        const size_t q = t.size() / 10;
        std::nth_element(t.begin(), t.begin() + q, t.end());
        m.push_back(mean / t.size());
        v.push_back(std::max(t[q] * kLowToMean, 1e-14));
    }
    // Relative least squares with both terms >= 0.
    double mm = 0, m1 = 0, oo = 0, mr = 0, o1 = 0, low = v[0];
    for (size_t i = 0; i < m.size(); ++i) {
        const double x = m[i] / v[i], y = 1.0 / v[i];
        mm += x * x; m1 += x * y; oo += y * y; mr += x; o1 += y;
        low = std::min(low, v[i]);
    }
    const double det = mm * oo - m1 * m1;
    double a = det > 0.0 ? (mr * oo - o1 * m1) / det : -1.0;
    double b = det > 0.0 ? (o1 * mm - mr * m1) / det : -1.0;
    if (a < 0.0 || b < 0.0) {
        const double a1 = std::max(mr / mm, 0.0), b1 = o1 / oo;
        // Residual of each one-term fit; keep the better.
        const double ea = a1 * a1 * mm - 2 * a1 * mr, eb = b1 * b1 * oo - 2 * b1 * o1;
        if (ea < eb) { a = a1; b = 0.0; } else { a = 0.0; b = b1; }
    }
    return {a, std::max(b, 1e-3 * low)};
}

Plane sigma_map(const Plane& y, const Noise& n, bool parallel = false)
{
    Plane s = gaussian(y, 2.0, parallel);
    for (float& v : s.v)
        v = static_cast<float>(std::sqrt(n.a * std::max(v, 0.0f) + n.b));
    return s;
}

// ── Camera path ─────────────────────────────────────────────────────────

// The path is linear in the coefficients: displacement = J c.
struct Jacobian { double x[T][P], y[T][P]; };

Jacobian jacobian(double px, double py, int w, int h, double f)
{
    double b[kShakeOrder][T];
    for (int t = 0; t < T; ++t) {
        const double z = (t + 0.5) / T * 2.0 - 1.0;
        b[0][t] = z;
        b[1][t] = 1.5 * z * z - 0.5;
    }
    for (auto& k : b) {   // the mean position is not blur
        double m = 0.0;
        for (double v : k) m += v / T;
        for (double& v : k) v -= m;
    }
    const double X = px - (w - 1) / 2.0, Y = py - (h - 1) / 2.0;
    const double R = std::hypot(w, h) / 2.0, ff = f * f;
    Jacobian J;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < kShakeOrder; ++k) {
            J.x[t][k] = b[k][t] * (1.0 + X * X / ff);
            J.y[t][k] = b[k][t] * X * Y / ff;
            J.x[t][kShakeOrder + k] = b[k][t] * X * Y / ff;
            J.y[t][kShakeOrder + k] = b[k][t] * (1.0 + Y * Y / ff);
            J.x[t][2 * kShakeOrder + k] = -b[k][t] * Y / R;
            J.y[t][2 * kShakeOrder + k] = b[k][t] * X / R;
        }
    return J;
}

// ── Path from edges ─────────────────────────────────────────────────────

// Sharpen edges to steps; the blur first stops it from sharpening noise.
Plane shock(const Plane& in, int iters)
{
    Plane x = gaussian(in, 0.8);
    const int w = x.w, h = x.h;
    auto grad_x = [&](const Plane& a) {
        Plane g(w, h);
        for (int j = 0; j < h; ++j) {
            const float* s = a.row(j);
            float* d = g.row(j);
            d[0] = s[1] - s[0];
            d[w - 1] = s[w - 1] - s[w - 2];
            for (int i = 1; i < w - 1; ++i) d[i] = 0.5f * (s[i + 1] - s[i - 1]);
        }
        return g;
    };
    auto grad_y = [&](const Plane& a) {
        Plane g(w, h);
        for (int j = 0; j < h; ++j) {
            const int u = std::max(j - 1, 0), v = std::min(j + 1, h - 1);
            const float k = 1.0f / (v - u);
            for (int i = 0; i < w; ++i) g.at(i, j) = k * (a.at(i, v) - a.at(i, u));
        }
        return g;
    };
    auto minmod = [](float a, float b) {
        return a * b > 0.0f ? std::copysign(std::min(std::fabs(a), std::fabs(b)), a) : 0.0f;
    };
    for (int it = 0; it < iters; ++it) {
        const Plane g = gaussian(x, 1.0);
        const Plane gx = grad_x(g), gy = grad_y(g);
        const Plane gxx = grad_x(gx), gyy = grad_y(gy), gxy = grad_y(gx);
        Plane o(w, h);
        for (int j = 0; j < h; ++j) {
            const float *c = x.row(j), *up = x.row(j ? j - 1 : h - 1), *dn = x.row(j + 1 < h ? j + 1 : 0);
            for (int i = 0; i < w; ++i) {
                const float a = gx.at(i, j), b = gy.at(i, j);
                const float L = a * a * gxx.at(i, j) + 2.0f * a * b * gxy.at(i, j)
                              + b * b * gyy.at(i, j);
                const float mx = minmod(c[i + 1 < w ? i + 1 : 0] - c[i], c[i] - c[i ? i - 1 : w - 1]);
                const float my = minmod(dn[i] - c[i], c[i] - up[i]);
                const float s = L > 0.0f ? 1.0f : L < 0.0f ? -1.0f : 0.0f;
                o.at(i, j) = c[i] - 0.4f * s * std::sqrt(mx * mx + my * my);
            }
        }
        x = std::move(o);
    }
    return x;
}

// Misfit between k * grad(sharp) and grad(photo) as a quadratic form in the
// kernel k: k'Ak - 2b'k + c.
struct Form {
    bool ok = false;
    int r = 0;                   // kernel is (2r+1)^2
    std::vector<float> A;
    std::vector<double> b;
    double c = 0.0;
    Jacobian J;                  // path at the tile's centre, in working pixels
};

Form normal_equations(const Plane& sharp, const Plane& y, const Plane& s, const Plane& ok, int r)
{
    constexpr int kSamples = 8000;   // ample for a handful of unknowns
    const int w = y.w, h = y.h, D = 2 * r + 1, K = D * D;
    auto diff = [&](const Plane& a, int sx, int sy) {
        Plane g(w, h);
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i)
                g.at(i, j) = a.at(std::min(i + sx, w - 1), std::min(j + sy, h - 1)) - a.at(i, j);
        return g;
    };
    const Plane gs[2] = {diff(sharp, 1, 0), diff(sharp, 0, 1)};
    const Plane gp[2] = {diff(y, 1, 0), diff(y, 0, 1)};
    Plane amp = gaussian(gp[0], 1.0), peak(w, h);
    const Plane ay = gaussian(gp[1], 1.0);
    for (size_t i = 0; i < amp.v.size(); ++i) {
        amp.v[i] = std::hypot(amp.v[i], ay.v[i]);
        peak.v[i] = std::hypot(gs[0].v[i], gs[1].v[i]);
    }
    amp = box_mean(amp, D);
    peak = box_max(peak, D);

    // Edges that stand out from the noise.
    std::vector<int> at;
    for (int j = r + 1; j < h - r - 1; ++j)
        for (int i = r + 1; i < w - r - 1; ++i)
            if (ok.at(i, j) > 0.99f && peak.at(i, j) > 4.0f * s.at(i, j)) at.push_back(j * w + i);
    Form f;
    if (at.size() < 500) return f;
    if (static_cast<int>(at.size()) > kSamples) {
        std::mt19937 rng(1);     // the same photo gives the same path
        for (int i = 0; i < kSamples; ++i)
            std::swap(at[i], at[i + rng() % (at.size() - i)]);
        at.resize(kSamples);
        std::sort(at.begin(), at.end());
    }
    const int n = static_cast<int>(at.size());

    // Residual = noise + a prediction error proportional to contrast.
    std::vector<float> wt(n);
    for (int i = 0; i < n; ++i) {
        const double e = 0.5 * amp.v[at[i]], q = s.v[at[i]];
        wt[i] = static_cast<float>(1.0 / std::sqrt(2.0 * q * q + e * e));
    }
    f.ok = true;
    f.r = r;
    f.b.assign(K, 0.0);
    std::vector<double> A(static_cast<size_t>(K) * K, 0.0);
    std::vector<float> M(static_cast<size_t>(K) * n), t(n);
    for (int dir = 0; dir < 2; ++dir) {
        for (int k = 0; k < K; ++k) {
            const int o = (k / D - r) * w + (k % D - r);
            float* m = M.data() + static_cast<size_t>(k) * n;
            for (int i = 0; i < n; ++i) m[i] = gs[dir].v[at[i] - o] * wt[i];
        }
        for (int i = 0; i < n; ++i) {
            t[i] = gp[dir].v[at[i]] * wt[i];
            f.c += static_cast<double>(t[i]) * t[i];
        }
        constexpr int B = 1024;
        for (int s0 = 0; s0 < n; s0 += B) {
            const int l = std::min(B, n - s0);
            for (int i = 0; i < K; ++i) {
                const float* a = M.data() + static_cast<size_t>(i) * n + s0;
                float d = 0.0f;
                #pragma omp simd reduction(+ : d)
                for (int q = 0; q < l; ++q) d += a[q] * t[s0 + q];
                f.b[i] += d;
                for (int j = 0; j <= i; ++j) {
                    const float* b = M.data() + static_cast<size_t>(j) * n + s0;
                    float e = 0.0f;
                    #pragma omp simd reduction(+ : e)
                    for (int q = 0; q < l; ++q) e += a[q] * b[q];
                    A[static_cast<size_t>(i) * K + j] += e;
                }
            }
        }
    }
    f.A.resize(A.size());
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j)
            f.A[static_cast<size_t>(i) * K + j] =
                static_cast<float>(A[static_cast<size_t>(std::max(i, j)) * K + std::min(i, j)]);
    return f;
}

constexpr int V = P + 1;      // path coefficients and softness
constexpr double kMinSoft = 0.3;
using Vec = std::vector<double>;

// Relative misfit of the kernel "path c, blurred by a Gaussian of sigma so",
// and its gradient in the coefficients and so.
double misfit(const Form& f, const double* c, double so, double g[V])
{
    const int D = 2 * f.r + 1, K = D * D;
    // Per time step: values on the pixel grid and derivatives in position.
    std::vector<double> ex(T * D), ey(T * D), ux(T * D), uy(T * D);
    for (int t = 0; t < T; ++t) {
        double px = 0.0, py = 0.0;
        for (int k = 0; k < P; ++k) { px += f.J.x[t][k] * c[k]; py += f.J.y[t][k] * c[k]; }
        for (int i = 0; i < D; ++i) {
            const double a = (i - f.r - px) / so, b = (i - f.r - py) / so;
            ex[t * D + i] = std::exp(-0.5 * a * a);  ux[t * D + i] = a;
            ey[t * D + i] = std::exp(-0.5 * b * b);  uy[t * D + i] = b;
        }
    }
    std::vector<double> k(K, 0.0);
    double S = 0.0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < D; ++j)
            for (int i = 0; i < D; ++i) k[j * D + i] += ey[t * D + j] * ex[t * D + i];
    for (double v : k) S += v;
    std::vector<float> kf(K);
    for (int i = 0; i < K; ++i) { k[i] /= S; kf[i] = static_cast<float>(k[i]); }

    // e = (k'Ak - 2b'k)/c + 1;  h = de/dk
    std::vector<double> h(K);
    double e = 0.0, hk = 0.0;
    for (int i = 0; i < K; ++i) {
        const float* a = f.A.data() + static_cast<size_t>(i) * K;
        float d = 0.0f;
        #pragma omp simd reduction(+ : d)
        for (int j = 0; j < K; ++j) d += a[j] * kf[j];
        e += k[i] * (d - 2.0 * f.b[i]) / f.c;
        h[i] = 2.0 * (d - f.b[i]) / f.c;
        hk += h[i] * k[i];
    }
    for (double& v : h) v -= hk;   // the kernel keeps its sum
    for (int q = 0; q < V; ++q) g[q] = 0.0;
    for (int t = 0; t < T; ++t) {
        double gx = 0.0, gy = 0.0, gs = 0.0;
        for (int j = 0; j < D; ++j) {
            const double y = ey[t * D + j], v = uy[t * D + j];
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int i = 0; i < D; ++i) {
                const double q = h[j * D + i] * ex[t * D + i], a = ux[t * D + i];
                s0 += q; s1 += q * a; s2 += q * a * a;
            }
            gx += y * s1;
            gy += y * v * s0;
            gs += y * (s2 + v * v * s0);
        }
        for (int q = 0; q < P; ++q) g[q] += (gx * f.J.x[t][q] + gy * f.J.y[t][q]) / (so * S);
        g[P] += gs / (so * S);
    }
    return e + 1.0;
}

using Cost = std::function<double(const Vec&, Vec&)>;   // value; fills the gradient

struct Fit { Vec x; double value = 0.0; };

// BFGS with a line search for the Wolfe conditions.
Fit minimise(const Cost& cost, Vec x, int max_iter = 60)
{
    const int n = static_cast<int>(x.size());
    Vec g(n), H(n * n, 0.0);
    auto reset = [&] { std::fill(H.begin(), H.end(), 0.0); for (int i = 0; i < n; ++i) H[i * n + i] = 1.0; };
    reset();
    double f = cost(x, g);
    for (int it = 0; it < max_iter; ++it) {
        double gmax = 0.0;
        for (double v : g) gmax = std::max(gmax, std::fabs(v));
        if (gmax < 1e-5) break;
        Vec d(n, 0.0);
        double slope = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) d[i] -= H[i * n + j] * g[j];
            slope += d[i] * g[i];
        }
        if (slope >= 0.0) {
            reset();
            slope = 0.0;
            for (int i = 0; i < n; ++i) { d[i] = -g[i]; slope -= g[i] * g[i]; }
        }
        // First step: at most half a pixel, the scale of the problem.
        double lo = 0.0, hi = 0.0, step = 1.0, fn = f;
        if (it == 0) {
            double len = 0.0;
            for (double v : d) len += v * v;
            step = std::min(1.0, 0.5 / std::sqrt(len));
        }
        Vec xn(n), gn(n);
        bool moved = false;
        for (int k = 0; k < 25; ++k) {
            for (int i = 0; i < n; ++i) xn[i] = x[i] + step * d[i];
            fn = cost(xn, gn);
            double sn = 0.0;
            for (int i = 0; i < n; ++i) sn += gn[i] * d[i];
            if (!(fn <= f + 1e-4 * step * slope)) hi = step;
            else if (sn < 0.9 * slope) { lo = step; moved = true; }
            else { moved = true; break; }
            step = hi > 0.0 ? 0.5 * (lo + hi) : 2.0 * step;
        }
        if (!moved || !(fn < f)) break;
        Vec s(n), yv(n), Hy(n, 0.0);
        double sy = 0.0, yHy = 0.0;
        for (int i = 0; i < n; ++i) { s[i] = xn[i] - x[i]; yv[i] = gn[i] - g[i]; sy += s[i] * yv[i]; }
        if (sy > 1e-14) {
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) Hy[i] += H[i * n + j] * yv[j];
            for (int i = 0; i < n; ++i) yHy += yv[i] * Hy[i];
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    H[i * n + j] += (1.0 + yHy / sy) * s[i] * s[j] / sy
                                  - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
        }
        x = xn;
        g = gn;
        f = fn;
    }
    return {x, f};
}

double softness(double v) { return std::fabs(v) + kMinSoft; }

// ── Tiles ───────────────────────────────────────────────────────────────

constexpr int kTile = 512;
// Whether there is shake is a matter of numbers: many tiles that agree.  The
// path itself needs well-measured edges, so it uses fewer tiles, each the
// richest of a larger part of the frame.  A small photo has room for fewer.
constexpr int kEvidenceTiles = 30;
constexpr int kPathTiles = 15;

struct Origin { int x, y; };

// The tiles with the most edges, one per cell of a grid over the frame.
std::vector<Origin> pick_tiles(const Plane& y, const Plane& s, const Plane& ok, int max_tiles)
{
    const int w = y.w, h = y.h;
    if (w < kTile || h < kTile) return {};
    const Plane g = gaussian(y, 2.0, true);
    std::vector<double> sum(static_cast<size_t>(w + 1) * (h + 1), 0.0);
    auto S = [&](int x, int yy) -> double& { return sum[static_cast<size_t>(yy) * (w + 1) + x]; };
    for (int j = 0; j < h; ++j) {
        double line = 0.0;
        for (int i = 0; i < w; ++i) {
            const int l = std::max(i - 1, 0), r = std::min(i + 1, w - 1);
            const int u = std::max(j - 1, 0), d = std::min(j + 1, h - 1);
            const float gx = (g.at(r, j) - g.at(l, j)) / (r - l), gy = (g.at(i, d) - g.at(i, u)) / (d - u);
            if (ok.at(i, j) > 0.99f)
                line += std::min(std::hypot(gx, gy) / s.at(i, j), 5.0f);
            S(i + 1, j + 1) = S(i + 1, j) + line;
        }
    }
    std::vector<Origin> out;
    const double count = std::clamp(double(w) * h / (kTile * kTile), 1.0, double(max_tiles));
    const int ny = std::max(1, static_cast<int>(std::lround(std::sqrt(count * h / w))));
    const int nx = std::max(1, static_cast<int>(std::lround(std::sqrt(count * w / h))));
    // Overlapping tiles would count the same edges twice as evidence; a small
    // overlap is accepted, to fit enough tiles in a small photo.
    auto taken = [&](int x0, int y0) {
        for (const Origin& q : out)
            if (std::max(0, kTile - std::abs(q.x - x0)) * std::max(0, kTile - std::abs(q.y - y0))
                > kTile * kTile / 4) return true;
        return false;
    };
    for (int a = 0; a < ny; ++a)
        for (int b = 0; b < nx; ++b) {
            double best = -1.0;
            Origin o{0, 0};
            for (int cy = a * h / ny; cy < (a + 1) * h / ny; cy += 8)
                for (int cx = b * w / nx; cx < (b + 1) * w / nx; cx += 8) {
                    const int x0 = std::clamp(cx - kTile / 2, 0, w - kTile);
                    const int y0 = std::clamp(cy - kTile / 2, 0, h - kTile);
                    const double e = S(x0 + kTile, y0 + kTile) - S(x0, y0 + kTile)
                                   - S(x0 + kTile, y0) + S(x0, y0);
                    if (e > best && !taken(x0, y0)) { best = e; o = {x0, y0}; }
                }
            if (best > 0.0) out.push_back(o);
        }
    return out;
}

struct Tile { Plane y, ok; Jacobian J; };

struct Source {
    const Plane &y, &ok;
    double focal;
    std::vector<Origin> tiles;

    std::vector<Tile> at_scale(double sc) const
    {
        std::vector<Tile> t(tiles.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < tiles.size(); ++i) {
            const Origin o = tiles[i];
            t[i].y = crop(y, o.x, o.y, kTile, kTile);
            t[i].ok = crop(ok, o.x, o.y, kTile, kTile);
            if (sc < 1.0) {
                t[i].y = resize(gaussian(t[i].y, 0.4 / sc), sc);
                t[i].ok = resize(t[i].ok, sc);
            }
            t[i].J = jacobian(o.x + kTile / 2.0, o.y + kTile / 2.0, y.w, y.h, focal);
            for (auto* m : {&t[i].J.x, &t[i].J.y})
                for (auto& r : *m) for (double& v : r) v *= sc;
        }
        return t;
    }
};

// ── Is there shake? ─────────────────────────────────────────────────────

struct Evidence {
    std::array<double, P> c{};
    std::vector<double> gain;    // per tile, share of the misfit removed
};

// Straight shake against round softness, with no shake assumed beforehand:
// edges are predicted by sharpening the photo as it is.  Each tile is judged
// by the path and softness fitted to all the others, so freedom to fit noise
// earns nothing.
Evidence shake_evidence(const Source& src, double sc, const Progress& progress)
{
    std::vector<Tile> tiles = src.at_scale(sc);
    std::vector<Form> all(tiles.size()), q;
    TileProgress done(progress.part(0.0f, 0.6f), static_cast<int>(tiles.size()));
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (done.cancelled()) continue;
        const Tile& t = tiles[i];
        const Plane s = sigma_map(t.y, measure_noise({&t.y}, {&t.ok}));
        all[i] = normal_equations(shock(t.y, 20), t.y, s, t.ok, 9);
        all[i].J = t.J;
        done.tile_done();
    }
    progress.check();
    for (Form& f : all) if (f.ok) q.push_back(std::move(f));
    Evidence e;
    if (q.empty()) return e;
    const int n = static_cast<int>(q.size());

    // v: yaw, pitch, roll (linear in time), softness.  One value: softness only.
    auto tile_cost = [&](int i, const Vec& v, double g[V]) {
        double c[P] = {};
        if (v.size() == 4) for (int k = 0; k < 3; ++k) c[k * kShakeOrder] = v[k];
        return misfit(q[i], c, softness(v.back()), g);
    };
    auto cost_without = [&](int skip) -> Cost {
        return [&, skip](const Vec& v, Vec& g) {
            double sum = 0.0;
            std::fill(g.begin(), g.end(), 0.0);
            const int m = n - (skip >= 0 ? 1 : 0);
            for (int i = 0; i < n; ++i) {
                if (i == skip) continue;
                double gi[V];
                sum += tile_cost(i, v, gi) / m;
                if (v.size() == 4) for (int k = 0; k < 3; ++k) g[k] += gi[k * kShakeOrder] / m;
                g.back() += gi[P] / m * (v.back() < 0.0 ? -1.0 : 1.0);
            }
            return sum;
        };
    };
    std::vector<Vec> starts = {{0.3}, {0.8}, {1.5}};
    for (int a = 0; a < 6; ++a)
        for (double l : {1.0, 3.0})
            starts.push_back({l * std::cos(a * M_PI / 6), l * std::sin(a * M_PI / 6), 0.0, 0.5});
    std::vector<Fit> fits(starts.size());
    const Cost whole = cost_without(-1);
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < starts.size(); ++i)
        if (!progress.cancelled()) fits[i] = minimise(whole, starts[i]);
    progress.update(0.8f);
    auto better = [](const Fit& a, const Fit& b) { return a.value < b.value; };
    const Fit soft = *std::min_element(fits.begin(), fits.begin() + 3, better);
    const Fit path = *std::min_element(fits.begin() + 3, fits.end(), better);

    e.gain.assign(n, 0.0);
    if (n > 1) {
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; ++i) {
            if (progress.cancelled()) continue;
            double g[V];
            const Fit a = minimise(cost_without(i), soft.x), b = minimise(cost_without(i), path.x);
            e.gain[i] = 1.0 - tile_cost(i, b.x, g) / tile_cost(i, a.x, g);
        }
    }
    progress.update(1.0f);
    // sc is in the Jacobian, so the coefficients are in full-size pixels.
    for (int k = 0; k < 3; ++k) e.c[k * kShakeOrder] = path.x[k];
    return e;
}

// Chance of so many, so large positive values if they were as likely to be
// negative: Wilcoxon's signed-rank test, exact.
double signed_rank_p(std::vector<double> d)
{
    std::sort(d.begin(), d.end(), [](double a, double b) { return std::fabs(a) < std::fabs(b); });
    const int n = static_cast<int>(d.size()), top = n * (n + 1) / 2;
    int w = 0;
    for (int i = 0; i < n; ++i) if (d[i] > 0.0) w += i + 1;
    std::vector<double> ways(top + 1, 0.0);
    ways[0] = 1.0;
    for (int i = 1; i <= n; ++i)
        for (int s = top; s >= i; --s) ways[s] += ways[s - i];
    double p = 0.0;
    for (int s = w; s <= top; ++s) p += ways[s];
    return p * std::pow(0.5, n);
}

// ── Full path, coarse to fine ───────────────────────────────────────────

// Largest displacement at the centre of the frame.
double extent(const std::array<double, P>& c, const Source& src)
{
    const Jacobian J = jacobian(src.y.w / 2.0, src.y.h / 2.0, src.y.w, src.y.h, src.focal);
    double m = 0.0;
    for (int t = 0; t < T; ++t) {
        double x = 0.0, y = 0.0;
        for (int k = 0; k < P; ++k) { x += J.x[t][k] * c[k]; y += J.y[t][k] * c[k]; }
        m = std::max({m, std::fabs(x), std::fabs(y)});
    }
    return m;
}

// Alternate: deconvolve the tiles with the current path, sharpen their edges
// to predict the sharp photo, and find the path that best turns the predicted
// gradients into the observed ones (after Cho & Lee 2009, Xu & Jia 2010).
std::array<double, P> refine(const Source& src, std::array<double, P> c,
                             const std::vector<double>& scales, const Progress& progress,
                             bool verbose)
{
    double so = 0.8;
    bool first = true;
    double total = 0.0, spent = 0.0;
    auto rounds = [](double sc) { return sc < 0.7 ? 3 : sc < 1.0 ? 2 : 1; };
    for (double sc : scales) total += rounds(sc) * sc * sc;
    for (double sc : scales) {
        // A long blur is measured well enough at reduced size, and the cost
        // grows with the fourth power of its length in pixels.
        if (!first && extent(c, src) * sc > 7.0) break;
        first = false;
        const std::vector<Tile> tiles = src.at_scale(sc);
        std::vector<const Plane*> ys, oks;
        for (const Tile& t : tiles) { ys.push_back(&t.y); oks.push_back(&t.ok); }
        const Noise noise = measure_noise(ys, oks);
        double value = 0.0;
        for (int round = 0; round < rounds(sc); ++round) {
            const float p0 = static_cast<float>(spent / total);
            spent += sc * sc;
            TileProgress done(progress.part(p0, static_cast<float>(spent / total)),
                             static_cast<int>(tiles.size()));
            std::vector<Form> all(tiles.size()), q;
            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < tiles.size(); ++i) {
                if (done.cancelled()) continue;
                const Tile& t = tiles[i];
                const Plane s = sigma_map(t.y, noise);
                double dx[T], dy[T];
                for (int k = 0; k < T; ++k) {
                    dx[k] = dy[k] = 0.0;
                    for (int j = 0; j < P; ++j) { dx[k] += t.J.x[k][j] * c[j]; dy[k] += t.J.y[k][j] * c[j]; }
                }
                // Room for the path to grow by a quarter, and for the softness.
                double ext = 0.0;
                for (int k = 0; k < T; ++k) ext = std::max({ext, std::fabs(dx[k]), std::fabs(dy[k])});
                const int r = static_cast<int>(std::ceil(std::max(4.0, 1.25 * ext + 3.0)));
                Mask bad(t.ok.v.size());
                for (size_t k = 0; k < bad.size(); ++k) bad[k] = t.ok.v[k] <= 0.99f;
                shake::SolveParams sp;
                sp.tau = 1.0f; sp.iters = 25; sp.rho = 1.0f; sp.huber = 0.0f; sp.eps = 0.0f;
                all[i] = normal_equations(shock(shake::solve(t.y, dx, dy, s, bad, sp), 12),
                                          t.y, s, t.ok, r);
                all[i].J = t.J;
                done.tile_done();
            }
            progress.check();
            for (Form& f : all) if (f.ok) q.push_back(std::move(f));
            if (q.empty()) return c;

            const Cost cost = [&](const Vec& v, Vec& g) {
                const int n = static_cast<int>(q.size());
                std::vector<std::array<double, V>> gi(n);
                std::vector<double> e(n);
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) e[i] = misfit(q[i], v.data(), softness(v[P]), gi[i].data());
                double sum = 0.0;
                std::fill(g.begin(), g.end(), 0.0);
                for (int i = 0; i < n; ++i) {
                    sum += e[i] / n;
                    for (int k = 0; k < V; ++k) g[k] += gi[i][k] / n;
                }
                if (v[P] < 0.0) g[P] = -g[P];
                // Smooth, tremor-like motion unless the photo says otherwise.
                for (int k = 0; k < P; ++k) {
                    const double pr = 1e-4 * sc * sc * ((k % kShakeOrder > 0) + (k >= 2 * kShakeOrder));
                    sum += pr * v[k] * v[k];
                    g[k] += 2.0 * pr * v[k];
                }
                return sum;
            };
            Vec v(c.begin(), c.end());
            v.push_back(std::max(so - kMinSoft, 0.1));
            const Fit fit = minimise(cost, v);
            std::copy_n(fit.x.begin(), P, c.begin());
            so = softness(fit.x[P]);
            value = fit.value;
        }
        if (verbose)
            std::printf("  Shake:      scale %.2f, path [%.2f %.2f %.2f %.2f %.2f %.2f],"
                        " softness %.2f px, misfit %.3f\n",
                        sc, c[0], c[1], c[2], c[3], c[4], c[5], so / sc, value);
        if (sc < 1.0) so = std::min(so * std::sqrt(2.0), 2.0);
    }
    return c;
}

double normal_focal(int w, int h, double f) { return f > 0.0 ? f : std::hypot(w, h); }

} // namespace

void ShakePath::at(double x, double y, double dx[kShakeSteps], double dy[kShakeSteps]) const
{
    const Jacobian J = jacobian(x, y, width, height, focal_px);
    for (int t = 0; t < T; ++t) {
        dx[t] = dy[t] = 0.0;
        for (int k = 0; k < P; ++k) { dx[t] += J.x[t][k] * c[k]; dy[t] += J.y[t][k] * c[k]; }
    }
}

double directional_size(const ShakePath& p)
{
    double sum = 0.0;
    for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 5; ++i) {
            double dx[T], dy[T], xx = 0.0, yy = 0.0, xy = 0.0;
            p.at(p.width * i / 4.0, p.height * j / 4.0, dx, dy);
            for (int t = 0; t < T; ++t) {
                xx += dx[t] * dx[t] / T; yy += dy[t] * dy[t] / T; xy += dx[t] * dy[t] / T;
            }
            sum += std::hypot(xx - yy, 2.0 * xy) / 25.0;   // difference of the eigenvalues
        }
    return std::sqrt(sum);
}

std::vector<uint8_t> shake_clip_mask(const float* data, int channels, int width,
                                     int height, const float* clip_level)
{
    Plane m(width, height);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const float* p = data + (static_cast<size_t>(y) * width + x) * channels;
            bool hit = false;
            for (int c = 0; c < channels; ++c)
                hit |= clip_level[c] > 0.0f && p[c] >= 0.99f * clip_level[c];
            m.at(x, y) = hit;
        }
    m = box_max(m, 9, true);
    std::vector<uint8_t> out(m.v.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = m.v[i] > 0.0f;
    return out;
}

ShakePath find_shake(const MonoImage& img, const std::vector<uint8_t>& clipped,
                     double focal_px, const Progress& progress, bool verbose)
{
    ShakePath p;
    p.width = img.width;
    p.height = img.height;
    p.focal_px = normal_focal(img.width, img.height, focal_px);

    Plane y(img.width, img.height), ok(img.width, img.height, 1.0f);
    const float k = img.white_level > 0.0f ? 1.0f / img.white_level : 1.0f;
    for (size_t i = 0; i < y.v.size(); ++i) {
        y.v[i] = img.data[i] * k;
        if (!clipped.empty() && clipped[i]) ok.v[i] = 0.0f;
    }
    Source src{y, ok, p.focal_px, {}};
    const Plane s = sigma_map(y, measure_noise({&y}, {&ok}), true);
    src.tiles = pick_tiles(y, s, ok, kEvidenceTiles);
    progress.update(0.03f);

    // Shake must be longer than twice the uncertainty of the path, and must
    // predict tiles it was not fitted to (p < 0.001).  Both are needed: a tiny
    // effect can be consistent, a large one can be chance.
    double found = 0.0;
    const float part[4] = {0.03f, 0.2f, 0.25f, 0.28f};
    const double scale[3] = {1.0, 0.5, 0.25};
    for (int i = 0; i < 3; ++i) {
        // Edge prediction needs a blur of about 2 px at the working scale, so
        // a long shake is started from a smaller photo.
        if (found > 0.0 && directional_size(p) * found <= 2.0) break;
        const double sc = scale[i];
        const Evidence e = shake_evidence(src, sc, progress.part(part[i], part[i + 1]));
        // p < 0.001 cannot be reached with fewer than 10 tiles.
        if (e.gain.size() < 10) continue;
        ShakePath t = p;
        t.c = e.c;
        const double size = directional_size(t), chance = signed_rank_p(e.gain);
        const bool yes = chance < 1e-3 && size > 2.0 * kShakePathSigma / sc;
        if (verbose) {
            std::vector<double> g = e.gain;
            std::nth_element(g.begin(), g.begin() + g.size() / 2, g.end());
            std::printf("  Shake:      scale %.2f, %.2f px, held-out gain %.2f %%, p %.4f,"
                        " %zu tiles%s\n", sc, size, 100.0 * g[g.size() / 2], chance,
                        e.gain.size(), yes ? " -> shake" : "");
        }
        if (yes) { p.c = e.c; found = sc; }
    }
    if (found > 0.0) {
        std::vector<double> scales = {0.5, std::sqrt(0.5), 1.0};
        if (found < 0.5) scales.insert(scales.begin(), {0.25, std::sqrt(0.125)});
        src.tiles = pick_tiles(y, s, ok, kPathTiles);
        p.c = refine(src, p.c, scales, progress.part(part[3], 1.0f), verbose);
        p.found = true;
    }
    progress.update(1.0f);
    return p;
}

ShakeRemoval remove_shake(const MonoImage& img, const ShakePath& path,
                          const std::vector<uint8_t>& clipped, const Progress& progress)
{
    ShakeRemoval out;
    if (!path.found || img.width != path.width || img.height != path.height) return out;
    constexpr int kSize = 768, kOverlap = 96;
    const int w = img.width, h = img.height;
    const float k = img.white_level > 0.0f ? 1.0f / img.white_level : 1.0f;
    Plane y(w, h), ok;
    for (size_t i = 0; i < y.v.size(); ++i) y.v[i] = img.data[i] * k;
    if (!clipped.empty()) {
        ok = Plane(w, h, 1.0f);
        for (size_t i = 0; i < ok.v.size(); ++i) if (clipped[i]) ok.v[i] = 0.0f;
    }
    const Noise noise = ok.v.empty() ? measure_noise({&y}, {}) : measure_noise({&y}, {&ok});
    // Input without noise: assume one 16-bit step.
    const Plane s = sigma_map(y, {noise.a, std::max(noise.b, 1.0 / (65535.0 * 65535.0))}, true);
    progress.update(0.02f);

    struct Job { int x0, y0, x1, y1; };
    std::vector<Job> jobs;
    for (int j = 0; j < std::max(1, h - kOverlap); j += kSize - kOverlap)
        for (int i = 0; i < std::max(1, w - kOverlap); i += kSize - kOverlap)
            jobs.push_back({i, j, std::min(i + kSize, w), std::min(j + kSize, h)});
    std::vector<Plane> tile(jobs.size()), rest(jobs.size());
    TileProgress done(progress.part(0.02f, 0.98f), static_cast<int>(jobs.size()));
    #pragma omp parallel for schedule(dynamic)
    for (size_t n = 0; n < jobs.size(); ++n) {
        if (done.cancelled()) continue;
        const Job& b = jobs[n];
        const int tw = b.x1 - b.x0, th = b.y1 - b.y0;
        double dx[T], dy[T];
        path.at((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0, dx, dy);
        Mask m;
        if (!clipped.empty()) {
            m.resize(static_cast<size_t>(tw) * th);
            for (int j = 0; j < th; ++j)
                std::copy_n(clipped.data() + static_cast<size_t>(b.y0 + j) * w + b.x0, tw,
                            m.data() + static_cast<size_t>(j) * tw);
        }
        tile[n] = shake::solve(crop(y, b.x0, b.y0, tw, th), dx, dy,
                               crop(s, b.x0, b.y0, tw, th), m, {}, &rest[n]);
        done.tile_done();
    }
    progress.check();

    // Blend the overlaps, in a fixed order: the result must not depend on the
    // number of threads.
    std::vector<float> sum(y.v.size(), 0.0f), noise_sum(y.v.size(), 0.0f), weight(y.v.size(), 0.0f);
    for (size_t n = 0; n < jobs.size(); ++n) {
        const Job& b = jobs[n];
        #pragma omp parallel for schedule(static)
        for (int j = b.y0; j < b.y1; ++j)
            for (int i = b.x0; i < b.x1; ++i) {
                const int ry = std::min({j - b.y0 + 1, b.y1 - j, kOverlap});
                const int rx = std::min({i - b.x0 + 1, b.x1 - i, kOverlap});
                const float q = static_cast<float>(rx) * ry;
                const size_t o = static_cast<size_t>(j) * w + i;
                sum[o] += q * tile[n].at(i - b.x0, j - b.y0);
                noise_sum[o] += q * rest[n].at(i - b.x0, j - b.y0);
                weight[o] += q;
            }
    }
    for (size_t i = 0; i < sum.size(); ++i) {
        const float q = 1.0f / (weight[i] * k);
        sum[i] *= q;
        noise_sum[i] *= q;
    }
    out.sharp.width = w;
    out.sharp.height = h;
    out.sharp.white_level = img.white_level;
    out.sharp.data = std::move(sum);
    out.grain = std::move(noise_sum);
    progress.update(1.0f);
    return out;
}

MonoImage apply_shake_removal(const MonoImage& img, const ShakeRemoval& removal,
                              float strength, float grain)
{
    MonoImage out = img;
    if (removal.sharp.data.size() != img.data.size()) return out;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < out.data.size(); ++i) {
        const float x = std::max(removal.sharp.data[i] + grain * removal.grain[i], 0.0f);
        out.data[i] += strength * (x - out.data[i]);
    }
    return out;
}

} // namespace raw_mono
