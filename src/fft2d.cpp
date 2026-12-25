#include "fft2d.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace raw_mono {

namespace {

constexpr int B = 16;   // rows or columns transformed together

// One Stockham pass: butterflies of size R on n = R*m points, each repeated
// over s*B neighbours.  xr..yi do not overlap.
template <int R>
void pass(int m, int sb, const float* __restrict__ xr, const float* __restrict__ xi,
          float* __restrict__ yr, float* __restrict__ yi, const float* wr, const float* wi)
{
    for (int p = 0; p < m; ++p) {
        const float *ar[R], *ai[R];
        float *cr[R], *ci[R];
        for (int k = 0; k < R; ++k) {
            ar[k] = xr + static_cast<size_t>(sb) * (p + k * m);
            ai[k] = xi + static_cast<size_t>(sb) * (p + k * m);
            cr[k] = yr + static_cast<size_t>(sb) * (R * p + k);
            ci[k] = yi + static_cast<size_t>(sb) * (R * p + k);
        }
        const float* tr = wr + p * R;
        const float* ti = wi + p * R;
        #pragma omp simd
        for (int q = 0; q < sb; ++q) {
            float r[R], i[R];
            if constexpr (R == 2) {
                r[0] = ar[0][q] + ar[1][q];  i[0] = ai[0][q] + ai[1][q];
                r[1] = ar[0][q] - ar[1][q];  i[1] = ai[0][q] - ai[1][q];
            } else if constexpr (R == 3) {
                constexpr float s60 = 0.866025403784438647f;
                const float tr1 = ar[1][q] + ar[2][q], ti1 = ai[1][q] + ai[2][q];
                const float dr = s60 * (ar[1][q] - ar[2][q]), di = s60 * (ai[1][q] - ai[2][q]);
                const float er = ar[0][q] - 0.5f * tr1, ei = ai[0][q] - 0.5f * ti1;
                r[0] = ar[0][q] + tr1;  i[0] = ai[0][q] + ti1;
                r[1] = er + di;         i[1] = ei - dr;
                r[2] = er - di;         i[2] = ei + dr;
            } else if constexpr (R == 4) {
                const float t0r = ar[0][q] + ar[2][q], t0i = ai[0][q] + ai[2][q];
                const float t1r = ar[0][q] - ar[2][q], t1i = ai[0][q] - ai[2][q];
                const float t2r = ar[1][q] + ar[3][q], t2i = ai[1][q] + ai[3][q];
                const float t3r = ar[1][q] - ar[3][q], t3i = ai[1][q] - ai[3][q];
                r[0] = t0r + t2r;  i[0] = t0i + t2i;
                r[1] = t1r + t3i;  i[1] = t1i - t3r;
                r[2] = t0r - t2r;  i[2] = t0i - t2i;
                r[3] = t1r - t3i;  i[3] = t1i + t3r;
            } else {
                constexpr float c1 = 0.309016994374947424f, c2 = -0.809016994374947424f;
                constexpr float s1 = 0.951056516295153572f, s2 = 0.587785252292473129f;
                const float p1r = ar[1][q] + ar[4][q], p1i = ai[1][q] + ai[4][q];
                const float m1r = ar[1][q] - ar[4][q], m1i = ai[1][q] - ai[4][q];
                const float p2r = ar[2][q] + ar[3][q], p2i = ai[2][q] + ai[3][q];
                const float m2r = ar[2][q] - ar[3][q], m2i = ai[2][q] - ai[3][q];
                const float e1r = ar[0][q] + c1 * p1r + c2 * p2r, e1i = ai[0][q] + c1 * p1i + c2 * p2i;
                const float e2r = ar[0][q] + c2 * p1r + c1 * p2r, e2i = ai[0][q] + c2 * p1i + c1 * p2i;
                const float o1r = s1 * m1r + s2 * m2r, o1i = s1 * m1i + s2 * m2i;
                const float o2r = s2 * m1r - s1 * m2r, o2i = s2 * m1i - s1 * m2i;
                r[0] = ar[0][q] + p1r + p2r;  i[0] = ai[0][q] + p1i + p2i;
                r[1] = e1r + o1i;  i[1] = e1i - o1r;
                r[4] = e1r - o1i;  i[4] = e1i + o1r;
                r[2] = e2r + o2i;  i[2] = e2i - o2r;
                r[3] = e2r - o2i;  i[3] = e2i + o2r;
            }
            cr[0][q] = r[0];
            ci[0][q] = i[0];
            for (int k = 1; k < R; ++k) {
                cr[k][q] = r[k] * tr[k] - i[k] * ti[k];
                ci[k][q] = r[k] * ti[k] + i[k] * tr[k];
            }
        }
    }
}

} // namespace

int fft_size(int n)
{
    for (n = std::max(n, 1);; ++n) {
        int m = n;
        for (int p : {2, 3, 5})
            while (m % p == 0) m /= p;
        if (m == 1) return n;
    }
}

Fft2d::Plan Fft2d::make_plan(int n)
{
    if (n < 1 || fft_size(n) != n)
        throw std::invalid_argument("FFT size must be a product of 2, 3 and 5");
    Plan plan;
    plan.n = n;
    int s = 1;
    while (n > 1) {
        const int r = n % 4 == 0 ? 4 : n % 2 == 0 ? 2 : n % 3 == 0 ? 3 : 5;
        Pass p{r, n / r, s, {}, {}};
        for (int i = 0; i < p.m; ++i)
            for (int k = 0; k < r; ++k) {
                const double a = -2.0 * M_PI * i * k / n;
                p.wr.push_back(static_cast<float>(std::cos(a)));
                p.wi.push_back(static_cast<float>(std::sin(a)));
            }
        plan.passes.push_back(std::move(p));
        n /= r;
        s *= r;
    }
    return plan;
}

Fft2d::Fft2d(int w, int h)
    : w_(w), h_(h), row_(make_plan(w)), col_(make_plan(h))
{
    const size_t n = static_cast<size_t>(std::max(w, h)) * B;
    for (auto* v : {&ar_, &ai_, &br_, &bi_}) v->resize(n);
}

// Transforms the batch in ar_, ai_; the result is there too.
void Fft2d::run(const Plan& plan)
{
    for (const Pass& p : plan.passes) {
        const auto f = p.radix == 4 ? pass<4> : p.radix == 2 ? pass<2>
                     : p.radix == 3 ? pass<3> : pass<5>;
        f(p.m, p.s * B, ar_.data(), ai_.data(), br_.data(), bi_.data(),
          p.wr.data(), p.wi.data());
        std::swap(ar_, br_);
        std::swap(ai_, bi_);
    }
}

void Fft2d::transform(float* re, float* im)
{
    for (int y = 0; y < h_; y += B) {
        const int k = std::min(B, h_ - y);
        for (int j = 0; j < k; ++j) {
            const float* r = re + static_cast<size_t>(y + j) * w_;
            const float* i = im + static_cast<size_t>(y + j) * w_;
            for (int x = 0; x < w_; ++x) { ar_[x * B + j] = r[x]; ai_[x * B + j] = i[x]; }
        }
        run(row_);
        for (int j = 0; j < k; ++j) {
            float* r = re + static_cast<size_t>(y + j) * w_;
            float* i = im + static_cast<size_t>(y + j) * w_;
            for (int x = 0; x < w_; ++x) { r[x] = ar_[x * B + j]; i[x] = ai_[x * B + j]; }
        }
    }
    for (int x = 0; x < w_; x += B) {
        const int k = std::min(B, w_ - x);
        for (int y = 0; y < h_; ++y) {
            const size_t o = static_cast<size_t>(y) * w_ + x;
            for (int j = 0; j < k; ++j) { ar_[y * B + j] = re[o + j]; ai_[y * B + j] = im[o + j]; }
        }
        run(col_);
        for (int y = 0; y < h_; ++y) {
            const size_t o = static_cast<size_t>(y) * w_ + x;
            for (int j = 0; j < k; ++j) { re[o + j] = ar_[y * B + j]; im[o + j] = ai_[y * B + j]; }
        }
    }
}

void Fft2d::forward(float* re, float* im) { transform(re, im); }

void Fft2d::inverse(float* re, float* im)
{
    transform(im, re);   // swapping the parts conjugates both ends
    const float k = 1.0f / (static_cast<float>(w_) * h_);
    const size_t n = static_cast<size_t>(w_) * h_;
    for (size_t i = 0; i < n; ++i) { re[i] *= k; im[i] *= k; }
}

} // namespace raw_mono
