#include "bm3d_stage2.h"
#include "bm3d_group.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {
namespace bm3d_impl {

// Stage 2 parameters (same search window / patch size as Stage 1)
static constexpr int PSIZE = 8;
static constexpr int MAX_SIMILAR = 16;
static constexpr int SWIN_RADIUS = 16;

// 8x8 Kaiser window (same as Stage 1)
static const float Kaiser[64] = {
    0.1924f, 0.2989f, 0.3846f, 0.4325f, 0.4325f, 0.3845f, 0.2989f, 0.1924f,
    0.2989f, 0.4642f, 0.5974f, 0.6717f, 0.6717f, 0.5974f, 0.4642f, 0.2989f,
    0.3846f, 0.5974f, 0.7688f, 0.8644f, 0.8644f, 0.7689f, 0.5974f, 0.3846f,
    0.4325f, 0.6717f, 0.8644f, 0.9718f, 0.9718f, 0.8644f, 0.6717f, 0.4325f,
    0.4325f, 0.6717f, 0.8644f, 0.9718f, 0.9718f, 0.8644f, 0.6717f, 0.4325f,
    0.3846f, 0.5974f, 0.7688f, 0.8644f, 0.8644f, 0.7689f, 0.5974f, 0.3846f,
    0.2989f, 0.4642f, 0.5974f, 0.6717f, 0.6717f, 0.5974f, 0.4642f, 0.2989f,
    0.1924f, 0.2989f, 0.3846f, 0.4325f, 0.4325f, 0.3845f, 0.2989f, 0.1924f,
};

static float patch_distance(const float* img, int x1, int y1,
                             int x2, int y2, int stride, float max_dist)
{
    float dist = 0;
    for (int r = 0; r < PSIZE; r++) {
        const float* row1 = img + (y1 + r) * stride + x1;
        const float* row2 = img + (y2 + r) * stride + x2;
        for (int c = 0; c < PSIZE; c++) {
            float d = row1[c] - row2[c];
            dist += d * d;
        }
        if (dist > max_dist) return dist;
    }
    return dist;
}

void bm3d_stage2(const float* noisy, const float* basic, float* output,
                  int width, int height, float sigma, int pstep,
                  const Progress& progress)
{
    const int pad = SWIN_RADIUS;
    const int pw = width + 2 * pad;
    const int ph = height + 2 * pad;
    const size_t buf_size = static_cast<size_t>(pw) * ph;

    // Pad both noisy and basic images
    std::vector<float> pad_noisy(buf_size);
    std::vector<float> pad_basic(buf_size);
    for (int r = 0; r < ph; r++) {
        int sr = std::clamp(r - pad, 0, height - 1);
        for (int c = 0; c < pw; c++) {
            int sc = std::clamp(c - pad, 0, width - 1);
            pad_noisy[r * pw + c] = noisy[sr * width + sc];
            pad_basic[r * pw + c] = basic[sr * width + sc];
        }
    }

    // Distance threshold for block matching (on basic estimate)
    // Tighter than Stage 1 because basic estimate has less noise
    const float max_dist = 2.0f * sigma * sigma * PSIZE * PSIZE;

    const float sigma_sq = sigma * sigma;

    // Shared numerator and denominator for aggregation
    std::vector<float> numer(buf_size, 0.0f);
    std::vector<float> denom(buf_size, 0.0f);

    // Row range for the outer loop
    const int ry_begin = pad;
    const int ry_end = pad + height - PSIZE;

    std::atomic<int> rows_done{0};
    const int num_rows = std::max(1, (ry_end - ry_begin) / pstep + 1);

    #pragma omp parallel
    {
        // Per-thread groups and accumulation buffers
        Group3D group_noisy;
        Group3D group_basic;
        std::vector<float> local_numer(buf_size, 0.0f);
        std::vector<float> local_denom(buf_size, 0.0f);

        #pragma omp for schedule(dynamic, 16)
        for (int ry = ry_begin; ry <= ry_end; ry += pstep) {
            if (progress.cancelled()) continue;
            for (int rx = pad; rx <= pad + width - PSIZE; rx += pstep) {
                // ── Block matching on basic estimate ──
                group_basic.reset();
                for (int sy = ry - SWIN_RADIUS; sy <= ry + SWIN_RADIUS; sy++) {
                    if (sy < 0 || sy + PSIZE > ph) continue;
                    for (int sx = rx - SWIN_RADIUS; sx <= rx + SWIN_RADIUS; sx++) {
                        if (sx < 0 || sx + PSIZE > pw) continue;
                        int dx = sx - rx;
                        int dy = sy - ry;
                        if (dx == 0 && dy == 0) continue;
                        float d = patch_distance(pad_basic.data(), rx, ry, sx, sy, pw, max_dist);
                        group_basic.insert(dx, dy, d, max_dist);
                    }
                }

                // Copy matching positions to noisy group
                group_noisy.num = group_basic.num;
                for (int p = 0; p < group_basic.num; p++) {
                    group_noisy.patches[p].x = group_basic.patches[p].x;
                    group_noisy.patches[p].y = group_basic.patches[p].y;
                    group_noisy.patches[p].dist = group_basic.patches[p].dist;
                }

                // Load patch values
                group_basic.fill_values(pad_basic.data() + ry * pw + rx, pw);
                // fill_values truncates to power-of-2; sync noisy group
                group_noisy.num = group_basic.num;
                group_noisy.log_num = group_basic.log_num;
                group_noisy.fill_values(pad_noisy.data() + ry * pw + rx, pw);

                // ── 3D transform: 2D Bior-1.5 + Hadamard ──
                for (int p = 0; p < group_basic.num; p++) {
                    group_basic.patches[p].transform_2d_bior();
                    group_noisy.patches[p].transform_2d_bior();
                }
                if (group_basic.num > 1) {
                    group_basic.hadamard_1d();
                    group_noisy.hadamard_1d();
                }

                // ── Wiener filtering ──
                float sigma_sq_num = sigma_sq * group_basic.num;
                float wie_wgt_sum = group_noisy.wiener_filter(group_basic, sigma_sq_num);

                // ── Inverse 3D transform ──
                if (group_noisy.num > 1) {
                    group_noisy.hadamard_1d();
                    float inv_num = 1.0f / group_noisy.num;
                    for (int p = 0; p < group_noisy.num; p++)
                        for (int i = 0; i < 64; i++)
                            group_noisy.patches[p].values[i] *= inv_num;
                }
                for (int p = 0; p < group_noisy.num; p++)
                    group_noisy.patches[p].inv_transform_2d_bior();

                // ── Aggregation ──
                float weight = (wie_wgt_sum > 0.0f)
                    ? 1.0f / wie_wgt_sum
                    : 1.0f;

                for (int p = 0; p < group_noisy.num; p++) {
                    int px = rx + group_noisy.patches[p].x;
                    int py = ry + group_noisy.patches[p].y;
                    for (int r = 0; r < PSIZE; r++) {
                        for (int c = 0; c < PSIZE; c++) {
                            int idx = (py + r) * pw + px + c;
                            float k = Kaiser[r * 8 + c];
                            local_numer[idx] += k * weight * group_noisy.patches[p].values[r * 8 + c];
                            local_denom[idx] += k * weight;
                        }
                    }
                }
            }
            progress.set(static_cast<float>(++rows_done) / num_rows);
        }

        // Reduce per-thread buffers into shared buffers
        #pragma omp critical
        {
            for (size_t i = 0; i < buf_size; i++) {
                numer[i] += local_numer[i];
                denom[i] += local_denom[i];
            }
        }
    } // omp parallel
    progress.check();

    // ── Extract result ──
    for (int r = 0; r < height; r++) {
        for (int c = 0; c < width; c++) {
            int idx = (r + pad) * pw + c + pad;
            float d = denom[idx];
            output[r * width + c] = (d > 0.0f)
                ? numer[idx] / d
                : noisy[r * width + c];
        }
    }
}

} // namespace bm3d_impl
} // namespace raw_mono
