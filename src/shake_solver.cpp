#include "shake_solver.h"
#include "fft2d.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace raw_mono {
namespace shake {

namespace {

using cf = std::complex<float>;
using cd = std::complex<double>;

constexpr int kPad = 32;   // room for the blur to leave the tile

// exp(-2 pi i f d) at every frequency and time step, and its derivative in d.
// At the Nyquist frequency +f and -f are the same sample: take their mean, so
// that a real image stays real.
void phase(int n, const double d[kShakeSteps], std::vector<cf>& e, std::vector<cf>* de)
{
    e.resize(static_cast<size_t>(n) * kShakeSteps);
    if (de) de->resize(e.size());
    for (int k = 0; k < n; ++k) {
        const double f = (k <= n / 2 ? k : k - n) / static_cast<double>(n);
        const bool nyquist = 2 * k == n;
        for (int t = 0; t < kShakeSteps; ++t) {
            const double a = -2.0 * M_PI * f * d[t];
            cd v = nyquist ? cd(std::cos(a), 0.0) : std::polar(1.0, a);
            cd g = nyquist ? cd(2.0 * M_PI * f * std::sin(a), 0.0)
                           : cd(0.0, -2.0 * M_PI * f) * v;
            const size_t i = static_cast<size_t>(k) * kShakeSteps + t;
            e[i] = cf(v);
            if (de) (*de)[i] = cf(g);
        }
    }
}

// mean over t of  b[t] * ey[fy][t] * ex[fx][t]
void transfer(int w, int h, const std::vector<cf>& ex, const std::vector<cf>& ey,
              const double* b, std::vector<float>& re, std::vector<float>& im)
{
    re.assign(static_cast<size_t>(w) * h, 0.0f);
    im.assign(re.size(), 0.0f);
    std::vector<float> xr(static_cast<size_t>(w) * kShakeSteps), xi(xr.size());
    for (int t = 0; t < kShakeSteps; ++t)
        for (int x = 0; x < w; ++x) {
            const cf c = ex[static_cast<size_t>(x) * kShakeSteps + t];
            xr[static_cast<size_t>(t) * w + x] = c.real();
            xi[static_cast<size_t>(t) * w + x] = c.imag();
        }
    for (int y = 0; y < h; ++y) {
        float* r = re.data() + static_cast<size_t>(y) * w;
        float* i = im.data() + static_cast<size_t>(y) * w;
        for (int t = 0; t < kShakeSteps; ++t) {
            const cf c = ey[static_cast<size_t>(y) * kShakeSteps + t]
                       * static_cast<float>((b ? b[t] : 1.0) / kShakeSteps);
            const float cr = c.real(), ci = c.imag();
            const float* pr = xr.data() + static_cast<size_t>(t) * w;
            const float* pi = xi.data() + static_cast<size_t>(t) * w;
            #pragma omp simd
            for (int x = 0; x < w; ++x) {
                r[x] += cr * pr[x] - ci * pi[x];
                i[x] += cr * pi[x] + ci * pr[x];
            }
        }
    }
}

int mirror(int i, int n)
{
    if (n == 1) return 0;
    const int p = 2 * (n - 1);
    i = ((i % p) + p) % p;
    return i < n ? i : p - i;
}

Plane padded(const Plane& a, int w, int h, float scale)
{
    Plane o(w, h);
    for (int y = 0; y < h; ++y) {
        const float* s = a.row(mirror(y - kPad, a.h));
        float* d = o.row(y);
        for (int x = 0; x < w; ++x) d[x] = s[mirror(x - kPad, a.w)] * scale;
    }
    return o;
}

// out = in smeared along the path (sign 1), or averaged over the pixels that
// each pixel is smeared across (sign -1).  Unlike the product with K in the
// Fourier domain it has no ripples, which beside a light many times brighter
// than the rest would reach far into the photo.
void smear(const std::vector<float>& in, std::vector<float>& out, int w, int h,
           const double dx[kShakeSteps], const double dy[kShakeSteps], double sign)
{
    std::fill(out.begin(), out.end(), 0.0f);
    for (int t = 0; t < kShakeSteps; ++t) {
        const double sx = -sign * dx[t], sy = -sign * dy[t];
        const int ix = static_cast<int>(std::floor(sx)), iy = static_cast<int>(std::floor(sy));
        const float fx = static_cast<float>(sx - ix), fy = static_cast<float>(sy - iy);
        const float w00 = (1 - fx) * (1 - fy) / kShakeSteps, w10 = fx * (1 - fy) / kShakeSteps;
        const float w01 = (1 - fx) * fy / kShakeSteps, w11 = fx * fy / kShakeSteps;
        for (int j = std::max(0, -iy); j < std::min(h, h - 1 - iy); ++j) {
            const float* r = in.data() + static_cast<size_t>(j + iy) * w + ix;
            float* o = out.data() + static_cast<size_t>(j) * w;
            for (int i = std::max(0, -ix); i < std::min(w, w - 1 - ix); ++i)
                o[i] += w00 * r[i] + w10 * r[i + 1] + w01 * r[i + w] + w11 * r[i + w + 1];
        }
    }
}

} // namespace

Plane solve(const Plane& y0, const double dx[kShakeSteps], const double dy[kShakeSteps],
            const Plane& s0, const Mask& clipped, const SolveParams& p,
            Plane* grain)
{
    const int w = fft_size(y0.w + 2 * kPad), h = fft_size(y0.h + 2 * kPad);
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> med = s0.v;
    std::nth_element(med.begin(), med.begin() + med.size() / 2, med.end());
    const float unit = med[med.size() / 2];
    const Plane y = padded(y0, w, h, 1.0f / unit), s = padded(s0, w, h, 1.0f / unit);

    // 0 outside the tile (no weight, so its borders do not ring), 1 inside,
    // 2 clipped.
    std::vector<uint8_t> kind(n, 0);
    for (int j = 0; j < y0.h; ++j)
        for (int i = 0; i < y0.w; ++i)
            kind[static_cast<size_t>(j + kPad) * w + i + kPad] =
                !clipped.empty() && clipped[static_cast<size_t>(j) * y0.w + i] ? 2 : 1;

    Fft2d fft(w, h);
    std::vector<cf> ex, ey, dex, dey;
    phase(w, dx, ex, p.eps > 0.0f ? &dex : nullptr);
    phase(h, dy, ey, p.eps > 0.0f ? &dey : nullptr);
    std::vector<float> kr, ki;
    transfer(w, h, ex, ey, nullptr, kr, ki);

    const float r0 = p.rho, r1 = 0.3f * std::max(p.tau, 0.05f), r2 = 0.05f;
    std::vector<float> den(n);
    for (int j = 0; j < h; ++j) {
        const double sy = std::sin(M_PI * j / h);
        for (int i = 0; i < w; ++i) {
            const size_t q = static_cast<size_t>(j) * w + i;
            const double sx = std::sin(M_PI * i / w);
            den[q] = 1.0f / (r0 * (kr[q] * kr[q] + ki[q] * ki[q]) + r2
                             + r1 * static_cast<float>(4.0 * (sx * sx + sy * sy)));
        }
    }

    std::vector<float> x = y.v, kx(n), u = y.v, q = y.v, sd = s.v;
    std::vector<float> px(n), py(n), d0(n, 0.0f), d1x(n, 0.0f), d1y(n, 0.0f), d2(n, 0.0f);
    std::vector<float> a(n), b(n);
    for (int j = 0; j < h; ++j) {
        const float* r = y.row(j);
        const float* d = y.row(j + 1 < h ? j + 1 : 0);
        for (int i = 0; i < w; ++i) {
            const size_t k = static_cast<size_t>(j) * w + i;
            px[k] = r[i + 1 < w ? i + 1 : 0] - r[i];
            py[k] = d[i] - r[i];
        }
    }

    // Variance of the brightness error that the path's uncertainty causes in
    // the blurred x.  First-order effect of each way the path can be wrong: x
    // and y, linear and quadratic in time, sharing the uncertainty equally.
    std::vector<float> var;
    auto path_variance = [&] {
        std::vector<float> xr(n), xi(n, 0.0f), gr, gi, g2, h2;
        var.assign(n, 0.0f);
        for (size_t k = 0; k < n; ++k) xr[k] = std::max(x[k], 0.0f);
        fft.forward(xr.data(), xi.data());
        for (int mode = 0; mode < 2; ++mode) {
            double t[kShakeSteps], mean = 0.0, sq = 0.0;
            for (int i = 0; i < kShakeSteps; ++i) {
                const double z = (i + 0.5) / kShakeSteps * 2.0 - 1.0;
                t[i] = mode == 0 ? z : 1.5 * z * z - 0.5;
                mean += t[i] / kShakeSteps;
            }
            for (double& v : t) { v -= mean; sq += v * v / kShakeSteps; }
            for (double& v : t) v *= p.eps / 2.0 / std::sqrt(sq);
            // The x and y errors are real images: one complex transform
            // carries both.
            transfer(w, h, dex, ey, t, gr, gi);
            transfer(w, h, ex, dey, t, g2, h2);
            for (size_t k = 0; k < n; ++k) {
                const float ar = gr[k] - h2[k], ai = gi[k] + g2[k];
                a[k] = ar * xr[k] - ai * xi[k];
                b[k] = ar * xi[k] + ai * xr[k];
            }
            fft.inverse(a.data(), b.data());
            for (size_t k = 0; k < n; ++k) var[k] += a[k] * a[k] + b[k] * b[k];
        }
    };

    // Two halves: the first gives the photo that the path error is computed
    // from, the second uses it.
    const int stages = p.eps > 0.0f ? 2 : 1;
    for (int st = 0; st < stages; ++st) {
        if (st == 1) {
            path_variance();
            for (size_t k = 0; k < n; ++k)
                sd[k] = std::sqrt(s.v[k] * s.v[k] + var[k]);
        }

        for (int it = 0; it < p.iters / stages; ++it) {
            // x: linear, solved exactly in the Fourier domain.  The two real
            // right-hand sides travel as one complex image.
            for (int j = 0; j < h; ++j) {
                const size_t o = static_cast<size_t>(j) * w;
                const size_t up = static_cast<size_t>(j ? j - 1 : h - 1) * w;
                float left = px[o + w - 1] - d1x[o + w - 1];
                for (int i = 0; i < w; ++i) {
                    const size_t k = o + i;
                    const float ax = px[k] - d1x[k], ay = py[k] - d1y[k];
                    const float above = py[up + i] - d1y[up + i];
                    a[k] = r1 * (left - ax + above - ay) + r2 * (q[k] - d2[k]);
                    b[k] = r0 * (u[k] - d0[k]);
                    left = ax;
                }
            }
            fft.forward(a.data(), b.data());
            // Split the transforms P (of a) and Q (of b), form
            // X = (P + conj(K) Q) / den, and send back x + i Kx.
            for (int j = 0; j < h; ++j) {
                const int jm = j ? h - j : 0;
                if (jm < j) break;
                const size_t o = static_cast<size_t>(j) * w, m = static_cast<size_t>(jm) * w;
                for (int i = 0; i < w; ++i) {
                    const size_t k = o + i, c = m + (i ? w - i : 0);
                    if (c < k) continue;
                    const float pr = 0.5f * (a[k] + a[c]), pi = 0.5f * (b[k] - b[c]);
                    const float qr = 0.5f * (b[k] + b[c]), qi = 0.5f * (a[c] - a[k]);
                    const float zr = (pr + kr[k] * qr + ki[k] * qi) * den[k];
                    const float zi = (pi + kr[k] * qi - ki[k] * qr) * den[k];
                    const float vr = kr[k] * zr - ki[k] * zi, vi = kr[k] * zi + ki[k] * zr;
                    a[k] = zr - vi;  b[k] = zi + vr;
                    a[c] = zr + vi;  b[c] = vr - zi;   // the mirrored frequency
                }
            }
            fft.inverse(a.data(), b.data());
            x.swap(a);
            kx.swap(b);

            const float lam = p.tau / r1;
            for (int j = 0; j < h; ++j) {
                const size_t o = static_cast<size_t>(j) * w;
                const size_t dn = static_cast<size_t>(j + 1 < h ? j + 1 : 0) * w;
                for (int i = 0; i < w; ++i) {
                    const size_t k = o + i;
                    // Data
                    const float v = kx[k] + d0[k], yy = y.v[k], sg = sd[k];
                    float uu = v;
                    if (kind[k]) {
                        const float wt = 1.0f / (sg * sg);
                        uu = (wt * yy + r0 * v) / (wt + r0);
                        if (p.huber > 0.0f && std::fabs(uu - yy) > p.huber * sg)
                            uu = v - std::copysign(p.huber / (sg * r0), v - yy);
                        if (kind[k] == 2 && v > yy) uu = v;
                    }
                    u[k] = uu;
                    d0[k] = v - uu;
                    // Gradient
                    const float gx = x[o + (i + 1 < w ? i + 1 : 0)] - x[k] + d1x[k];
                    const float gy = x[dn + i] - x[k] + d1y[k];
                    const float g = std::sqrt(gx * gx + gy * gy) + 1e-12f;
                    const float m = std::max(1.0f - lam / (sg * g), 0.0f);
                    px[k] = gx * m;  d1x[k] = gx - px[k];
                    py[k] = gy * m;  d1y[k] = gy - py[k];
                    // No negative light
                    const float z = x[k] + d2[k];
                    q[k] = std::max(z, 0.0f);
                    d2[k] = z - q[k];
                }
            }
        }
    }

    if (p.eps > 0.0f) {
        // Beside a bright light, a path that is slightly off predicts more
        // spilt light than there is, and only black can make up for it.
        // Darken a pixel only by what the path's uncertainty does not explain:
        // the error's variance, averaged over the photo pixels that the
        // scene pixel was smeared across.
        path_variance();
        std::fill(b.begin(), b.end(), 0.0f);
        fft.forward(var.data(), b.data());
        for (size_t k = 0; k < n; ++k) {
            const float vr = var[k], vi = b[k];
            var[k] = kr[k] * vr + ki[k] * vi;    // times conj(K)
            b[k] = kr[k] * vi - ki[k] * vr;
        }
        fft.inverse(var.data(), b.data());

        // A clipped light is only known to be "at least this bright", so what
        // it spills is uncertain by about its own amount.
        if (std::find(kind.begin(), kind.end(), 2) != kind.end()) {
            for (size_t k = 0; k < n; ++k) a[k] = kind[k] == 2 ? std::max(x[k], 0.0f) : 0.0f;
            smear(a, b, w, h, dx, dy, 1.0);
            for (float& v : b) v *= v;
            smear(b, a, w, h, dx, dy, -1.0);
            for (size_t k = 0; k < n; ++k) var[k] = std::max(var[k], 0.0f) + a[k];
        }
        for (size_t k = 0; k < n; ++k)
            if (x[k] < y.v[k])
                x[k] = std::min(x[k] + std::sqrt(std::max(var[k], 0.0f)), y.v[k]);
    }

    Plane out(y0.w, y0.h);
    if (grain) *grain = Plane(y0.w, y0.h);
    for (int j = 0; j < y0.h; ++j)
        for (int i = 0; i < y0.w; ++i) {
            const size_t k = static_cast<size_t>(j + kPad) * w + i + kPad;
            out.at(i, j) = x[k] * unit;
            if (grain && kind[k] == 1) {
                // Where the path error dominates, the residual is not noise.
                const float f = s.v[k] / sd[k], l = 3.0f * s.v[k];
                grain->at(i, j) = unit * std::clamp((y.v[k] - kx[k]) * f * f, -l, l);
            }
        }
    return out;
}

} // namespace shake
} // namespace raw_mono
