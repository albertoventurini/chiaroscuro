#include "bm3d_stage1.h"
#include "bm3d_group.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {
namespace bm3d_impl {

// BM3D Stage 1 parameters (IPOL reference, sigma < 40 profile)
static constexpr int PSIZE = 8;          // patch size
static constexpr int MAX_SIMILAR = 16;   // max similar patches
static constexpr int SWIN_RADIUS = 16;   // search window radius
static constexpr float HARD_THRES_MUL = 2.7f;

// 8x8 Kaiser window (beta=2.0, from IPOL reference)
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

// Compute L2 distance between two 8x8 patches with early exit.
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
        if (dist > max_dist) return dist;  // early exit
    }
    return dist;
}

void bm3d_stage1(const float* noisy, float* basic,
                  int width, int height, float sigma, int pstep,
                  const Progress& progress)
{
    // Pad image by SWIN_RADIUS on all sides (edge replication)
    const int pad = SWIN_RADIUS;
    const int pw = width + 2 * pad;
    const int ph = height + 2 * pad;
    const size_t buf_size = static_cast<size_t>(pw) * ph;

    std::vector<float> padded(buf_size);
    for (int r = 0; r < ph; r++) {
        int sr = std::clamp(r - pad, 0, height - 1);
        for (int c = 0; c < pw; c++) {
            int sc = std::clamp(c - pad, 0, width - 1);
            padded[r * pw + c] = noisy[sr * width + sc];
        }
    }

    // Distance threshold: 4 * sigma^2 * N_patch (= 2x expected for same-object)
    const float max_dist = 4.0f * sigma * sigma * PSIZE * PSIZE;

    // Hard threshold: 2.7 * sigma (before Hadamard scaling)
    const float base_threshold = HARD_THRES_MUL * sigma;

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
        // Per-thread accumulation buffers and group
        Group3D group;
        std::vector<float> local_numer(buf_size, 0.0f);
        std::vector<float> local_denom(buf_size, 0.0f);

        #pragma omp for schedule(dynamic, 16)
        for (int ry = ry_begin; ry <= ry_end; ry += pstep) {
            if (progress.cancelled()) continue;
            for (int rx = pad; rx <= pad + width - PSIZE; rx += pstep) {
                // ── Block matching ──
                group.reset();
                for (int sy = ry - SWIN_RADIUS; sy <= ry + SWIN_RADIUS; sy++) {
                    if (sy < 0 || sy + PSIZE > ph) continue;
                    for (int sx = rx - SWIN_RADIUS; sx <= rx + SWIN_RADIUS; sx++) {
                        if (sx < 0 || sx + PSIZE > pw) continue;
                        int dx = sx - rx;
                        int dy = sy - ry;
                        if (dx == 0 && dy == 0) continue;
                        float d = patch_distance(padded.data(), rx, ry, sx, sy, pw, max_dist);
                        group.insert(dx, dy, d, max_dist);
                    }
                }

                // Load patch values (relative offsets from reference)
                group.fill_values(padded.data() + ry * pw + rx, pw);

                // ── 3D transform: 2D DCT + Hadamard ──
                for (int p = 0; p < group.num; p++)
                    group.patches[p].transform_2d_dct();
                if (group.num > 1)
                    group.hadamard_1d();

                // ── Hard thresholding ──
                float threshold = base_threshold * std::sqrt(static_cast<float>(group.num));
                group.hard_threshold(threshold);

                // ── Inverse 3D transform ──
                if (group.num > 1) {
                    group.hadamard_1d();
                    float inv_num = 1.0f / group.num;
                    for (int p = 0; p < group.num; p++)
                        for (int i = 0; i < 64; i++)
                            group.patches[p].values[i] *= inv_num;
                }
                for (int p = 0; p < group.num; p++)
                    group.patches[p].inv_transform_2d_dct();

                // ── Aggregation with Kaiser window ──
                float weight = (group.nonzeros > 0)
                    ? 1.0f / group.nonzeros
                    : 1.0f;

                for (int p = 0; p < group.num; p++) {
                    int px = rx + group.patches[p].x;
                    int py = ry + group.patches[p].y;
                    for (int r = 0; r < PSIZE; r++) {
                        for (int c = 0; c < PSIZE; c++) {
                            int idx = (py + r) * pw + px + c;
                            float k = Kaiser[r * 8 + c];
                            local_numer[idx] += k * weight * group.patches[p].values[r * 8 + c];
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
            basic[r * width + c] = (d > 0.0f)
                ? numer[idx] / d
                : noisy[r * width + c];
        }
    }
}

} // namespace bm3d_impl
} // namespace raw_mono
