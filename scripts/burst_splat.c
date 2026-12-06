/*
 * Compiled splat kernel for scripts/burst_merge.py (loaded with ctypes).
 *
 * Scatters irregular samples onto per-channel output grids with a Gaussian
 * weight. burst_merge.py compiles this file on first use; see _load_splat().
 *
 * Layout
 *   px, py   [n]           sample positions in output-grid coordinates
 *                          (pixel (i, j) is centred at x = j, y = i)
 *   vals     [n * nv]      nv values per sample (row-major)
 *   chan     [n]           channel index 0..2
 *   acc      [nv][3][H][W] weighted value sums   (accumulated into)
 *   wacc     [3][H][W]     weight sums           (accumulated into)
 *
 * Kernel
 *   q == NULL: isotropic, w = exp(-(dx² + dy²) · iso_inv).
 *   q != NULL: per output pixel and channel, q[(c·H·W + p)·3 + {0,1,2}] =
 *              (qa, qb, qc) and w = exp(-(qa dx² + 2 qb dx dy + qc dy²)),
 *              i.e. the quadratic form is evaluated with the kernel of the
 *              output pixel being written (gather-equivalent).
 *   The window is dx, dy ∈ [-r+1, r] around floor(p), as in the numpy
 *   reference. r = radius, or rad[c·H·W + nearest pixel] when rad != NULL
 *   (capped at radius). Weights ≤ wmin are skipped.
 *   Every weight is multiplied by fw (per-frame weight).
 */
#include <math.h>
#include <stdint.h>

void splat(int64_t n, const double *px, const double *py, const double *vals,
           int nv, const int32_t *chan, int H, int W, int radius,
           double iso_inv, const double *q, const int8_t *rad, double wmin,
           double fw, double *acc, double *wacc)
{
    const int64_t hw = (int64_t)H * W;
    const double emax = -log(wmin);
    for (int64_t i = 0; i < n; ++i) {
        const double x = px[i], y = py[i];
        const int fx = (int)floor(x), fy = (int)floor(y);
        const int c = chan[i];
        const double *v = vals + i * nv;
        int r = radius;
        if (rad) {
            int nx = (int)floor(x + 0.5), ny = (int)floor(y + 0.5);
            if (nx < 0) nx = 0;
            if (nx >= W) nx = W - 1;
            if (ny < 0) ny = 0;
            if (ny >= H) ny = H - 1;
            int rr = rad[c * hw + (int64_t)ny * W + nx];
            if (rr < r) r = rr;
        }
        /* Isotropic kernel is separable: one exp per row and per column. */
        double ex[64], ey[64], wx[64], wy[64];
        if (!q) {
            if (r > 32) r = 32;
            for (int d = -r + 1; d <= r; ++d) {
                const double ddx = fx + d - x, ddy = fy + d - y;
                ex[d + r] = ddx * ddx * iso_inv;
                ey[d + r] = ddy * ddy * iso_inv;
                wx[d + r] = exp(-ex[d + r]);
                wy[d + r] = exp(-ey[d + r]);
            }
        }
        for (int dy = -r + 1; dy <= r; ++dy) {
            const int iy = fy + dy;
            if (iy < 0 || iy >= H) continue;
            const double ddy = iy - y;
            for (int dx = -r + 1; dx <= r; ++dx) {
                const int ix = fx + dx;
                if (ix < 0 || ix >= W) continue;
                const double ddx = ix - x;
                const int64_t p = (int64_t)iy * W + ix;
                double e, w;
                if (q) {
                    const double *qq = q + (c * hw + p) * 3;
                    e = qq[0] * ddx * ddx + 2.0 * qq[1] * ddx * ddy
                        + qq[2] * ddy * ddy;
                    if (e >= emax) continue;
                    w = exp(-e);
                } else {
                    e = ex[dx + r] + ey[dy + r];
                    if (e >= emax) continue;
                    w = wx[dx + r] * wy[dy + r];
                }
                if (w <= wmin) continue;
                const double fwv = fw * w;
                const int64_t o = c * hw + p;
                wacc[o] += fwv;
                for (int k = 0; k < nv; ++k)
                    acc[k * 3 * hw + o] += fwv * v[k];
            }
        }
    }
}
