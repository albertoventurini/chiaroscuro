#include "pyramid.h"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

int auto_levels(int w, int h)
{
    int min_dim = std::min(w, h);
    // Ensure coarsest level is at least ~16 pixels wide
    return std::max(1, static_cast<int>(std::floor(std::log2(min_dim))) - 3);
}

// Mirror-clamp boundary: clamp index to [0, dim-1]
static inline int mirror(int i, int dim)
{
    return std::clamp(i, 0, dim - 1);
}

// 5-tap binomial kernel: [1, 4, 6, 4, 1] / 16
static constexpr float K0 = 1.0f / 16.0f;
static constexpr float K1 = 4.0f / 16.0f;
static constexpr float K2 = 6.0f / 16.0f;

void downsample_2x(const float* src, float* dst,
                   int src_w, int src_h, int dst_w, int dst_h)
{
    // Separable: horizontal smooth into temp, then vertical smooth+subsample.
    // Temp buffer: full src_h rows at dst_w columns (horizontally subsampled).
    std::vector<float> tmp(static_cast<size_t>(dst_w) * src_h);

    // Horizontal pass: for each row, apply 5-tap and subsample x by 2
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < src_h; ++y) {
        const float* row = src + y * src_w;
        float* out = tmp.data() + y * dst_w;
        for (int dx = 0; dx < dst_w; ++dx) {
            int sx = dx * 2;
            float v = K0 * row[mirror(sx - 2, src_w)]
                    + K1 * row[mirror(sx - 1, src_w)]
                    + K2 * row[sx]
                    + K1 * row[mirror(sx + 1, src_w)]
                    + K0 * row[mirror(sx + 2, src_w)];
            out[dx] = v;
        }
    }

    // Vertical pass: for each column of tmp, apply 5-tap and subsample y by 2
    #pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dst_h; ++dy) {
        int sy = dy * 2;
        for (int dx = 0; dx < dst_w; ++dx) {
            float v = K0 * tmp[mirror(sy - 2, src_h) * dst_w + dx]
                    + K1 * tmp[mirror(sy - 1, src_h) * dst_w + dx]
                    + K2 * tmp[sy * dst_w + dx]
                    + K1 * tmp[mirror(sy + 1, src_h) * dst_w + dx]
                    + K0 * tmp[mirror(sy + 2, src_h) * dst_w + dx];
            dst[dy * dst_w + dx] = v;
        }
    }
}

void upsample_2x(const float* src, float* dst,
                 int src_w, int src_h, int dst_w, int dst_h)
{
    // Insert zeros between samples, then apply [1,4,6,4,1]/16 * 4.
    // Separable: vertical upsample into temp, then horizontal upsample.

    // Temp buffer: dst_h rows at src_w columns (vertically upsampled)
    std::vector<float> tmp(static_cast<size_t>(src_w) * dst_h, 0.0f);

    // Vertical pass: upsample rows by 2 and filter
    // After zero-insertion: val at even rows = src, odd rows = 0
    // Filter [1,4,6,4,1]/16 * 4 on zero-inserted signal:
    //   at even row 2*sy:   coeffs see src at sy-1, sy, sy+1 (even taps)
    //   at odd row 2*sy+1:  coeffs see src at sy, sy+1 (odd taps)
    #pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dst_h; ++dy) {
        for (int sx = 0; sx < src_w; ++sx) {
            float v;
            if (dy % 2 == 0) {
                // Even row: zero-inserted has value at even positions
                // Taps at offsets -2,-1,0,+1,+2 in output space
                // Zero-inserted: dy-2=even(src[dy/2-1]), dy-1=0,
                //                dy=even(src[dy/2]), dy+1=0,
                //                dy+2=even(src[dy/2+1])
                int sy = dy / 2;
                v = K0 * src[mirror(sy - 1, src_h) * src_w + sx]
                  + K2 * src[sy * src_w + sx]
                  + K0 * src[mirror(sy + 1, src_h) * src_w + sx];
            } else {
                // Odd row: zero-inserted has value at even positions
                // dy-2=odd(0), dy-1=even(src[(dy-1)/2]),
                // dy=odd(0), dy+1=even(src[(dy+1)/2]),
                // dy+2=odd(0)
                int sy0 = (dy - 1) / 2;
                int sy1 = (dy + 1) / 2;
                v = K1 * src[mirror(sy0, src_h) * src_w + sx]
                  + K1 * src[mirror(sy1, src_h) * src_w + sx];
            }
            tmp[dy * src_w + sx] = v * 2.0f;
        }
    }

    // Horizontal pass: upsample columns by 2 and filter
    #pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dst_h; ++dy) {
        const float* row = tmp.data() + dy * src_w;
        float* out = dst + dy * dst_w;
        for (int dx = 0; dx < dst_w; ++dx) {
            float v;
            if (dx % 2 == 0) {
                int sx = dx / 2;
                v = K0 * row[mirror(sx - 1, src_w)]
                  + K2 * row[sx]
                  + K0 * row[mirror(sx + 1, src_w)];
            } else {
                int sx0 = (dx - 1) / 2;
                int sx1 = (dx + 1) / 2;
                v = K1 * row[mirror(sx0, src_w)]
                  + K1 * row[mirror(sx1, src_w)];
            }
            out[dx] = v * 2.0f;
        }
    }
}

GaussianPyramid build_gaussian_pyramid(const float* image, int w, int h,
                                        int num_levels)
{
    GaussianPyramid g;
    g.num_levels = num_levels;
    g.levels.resize(num_levels + 1);
    g.widths.resize(num_levels + 1);
    g.heights.resize(num_levels + 1);

    // Level 0: copy of original
    g.widths[0] = w;
    g.heights[0] = h;
    g.levels[0].assign(image, image + static_cast<size_t>(w) * h);

    // Build successive levels by downsampling
    for (int lev = 1; lev <= num_levels; ++lev) {
        int pw = g.widths[lev - 1];
        int ph = g.heights[lev - 1];
        int nw = (pw + 1) / 2;
        int nh = (ph + 1) / 2;
        g.widths[lev] = nw;
        g.heights[lev] = nh;
        g.levels[lev].resize(static_cast<size_t>(nw) * nh);
        downsample_2x(g.levels[lev - 1].data(), g.levels[lev].data(),
                       pw, ph, nw, nh);
    }

    return g;
}

LaplacianPyramid build_laplacian_pyramid(const float* image, int w, int h,
                                          int num_levels)
{
    // Build Gaussian pyramid first
    auto g = build_gaussian_pyramid(image, w, h, num_levels);

    LaplacianPyramid lap;
    lap.num_levels = num_levels;
    lap.levels.resize(num_levels + 1);
    lap.widths = g.widths;
    lap.heights = g.heights;

    // Detail bands: L[k] = G[k] - upsample(G[k+1])
    for (int lev = 0; lev < num_levels; ++lev) {
        int lw = g.widths[lev];
        int lh = g.heights[lev];
        int cw = g.widths[lev + 1];
        int ch = g.heights[lev + 1];

        std::vector<float> upsampled(static_cast<size_t>(lw) * lh);
        upsample_2x(g.levels[lev + 1].data(), upsampled.data(),
                     cw, ch, lw, lh);

        lap.levels[lev].resize(static_cast<size_t>(lw) * lh);
        size_t n = static_cast<size_t>(lw) * lh;
        for (size_t i = 0; i < n; ++i)
            lap.levels[lev][i] = g.levels[lev][i] - upsampled[i];
    }

    // Coarsest level: residual = G[num_levels]
    lap.levels[num_levels] = std::move(g.levels[num_levels]);

    return lap;
}

LaplacianPyramid build_laplacian_pyramid_truncated(const float* image,
                                                     int w, int h,
                                                     int num_levels,
                                                     int max_level)
{
    // Clamp: build at most num_levels detail bands
    int ml = std::min(max_level, num_levels);

    // Build Gaussian pyramid only to depth ml + 1 (need G[ml+1] for L[ml])
    auto g = build_gaussian_pyramid(image, w, h, ml);

    LaplacianPyramid lap;
    lap.num_levels = num_levels;  // report full depth for compatibility
    lap.levels.resize(num_levels + 1);
    lap.widths.resize(num_levels + 1, 0);
    lap.heights.resize(num_levels + 1, 0);

    // Copy dimensions for the levels we computed
    for (int lev = 0; lev <= ml; ++lev) {
        lap.widths[lev] = g.widths[lev];
        lap.heights[lev] = g.heights[lev];
    }

    // Detail bands 0..ml-1
    for (int lev = 0; lev < ml; ++lev) {
        int lw = g.widths[lev];
        int lh = g.heights[lev];
        int cw = g.widths[lev + 1];
        int ch = g.heights[lev + 1];

        std::vector<float> upsampled(static_cast<size_t>(lw) * lh);
        upsample_2x(g.levels[lev + 1].data(), upsampled.data(),
                     cw, ch, lw, lh);

        lap.levels[lev].resize(static_cast<size_t>(lw) * lh);
        size_t n = static_cast<size_t>(lw) * lh;
        for (size_t i = 0; i < n; ++i)
            lap.levels[lev][i] = g.levels[lev][i] - upsampled[i];
    }

    // Residual at ml (coarsest computed Gaussian level)
    lap.widths[ml] = g.widths[ml];
    lap.heights[ml] = g.heights[ml];
    lap.levels[ml] = std::move(g.levels[ml]);

    // Levels beyond ml are left empty (zero-size vectors)
    return lap;
}

void reconstruct_from_laplacian(const LaplacianPyramid& pyr, float* output)
{
    int n = pyr.num_levels;

    // Start from coarsest level
    std::vector<float> current = pyr.levels[n];

    // Reconstruct: repeatedly upsample and add
    for (int lev = n - 1; lev >= 0; --lev) {
        int lw = pyr.widths[lev];
        int lh = pyr.heights[lev];
        int cw = pyr.widths[lev + 1];
        int ch = pyr.heights[lev + 1];

        std::vector<float> upsampled(static_cast<size_t>(lw) * lh);
        upsample_2x(current.data(), upsampled.data(), cw, ch, lw, lh);

        size_t sz = static_cast<size_t>(lw) * lh;
        current.resize(sz);
        for (size_t i = 0; i < sz; ++i)
            current[i] = pyr.levels[lev][i] + upsampled[i];
    }

    // Copy to output
    size_t sz = static_cast<size_t>(pyr.widths[0]) * pyr.heights[0];
    std::copy(current.begin(), current.begin() + sz, output);
}

LaplacianPyramid zero_laplacian_pyramid(const GaussianPyramid& g)
{
    LaplacianPyramid lap;
    lap.num_levels = g.num_levels;
    lap.widths = g.widths;
    lap.heights = g.heights;
    lap.levels.resize(g.num_levels + 1);
    for (int lev = 0; lev <= g.num_levels; ++lev) {
        size_t sz = static_cast<size_t>(g.widths[lev]) * g.heights[lev];
        lap.levels[lev].assign(sz, 0.0f);
    }
    return lap;
}

} // namespace raw_mono
