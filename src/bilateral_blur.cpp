#include "raw_mono/bilateral_blur.h"
#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// Mirror-reflect a coordinate into [0, size-1].
static inline int mirror(int pos, int size)
{
    if (size <= 1) return 0;
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * (size - 1) - pos;
    return std::clamp(pos, 0, size - 1);
}

void bilateral_blur(const float* src, float* dst, const float* guide,
                    int w, int h, float sigma_d, float sigma_r)
{
    // Fallback to regular Gaussian when range sigma is disabled
    if (sigma_r <= 0.0f) {
        gaussian_blur(src, dst, w, h, sigma_d);
        return;
    }

    if (sigma_d < 0.1f) {
        std::copy(src, src + w * h, dst);
        return;
    }

    int radius = static_cast<int>(std::ceil(3.0f * sigma_d));
    if (radius < 1) radius = 1;
    int ksize = 2 * radius + 1;

    // Precompute 2D spatial kernel
    std::vector<float> spatial(ksize * ksize);
    float inv_2sd2 = -0.5f / (sigma_d * sigma_d);
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            float d2 = static_cast<float>(dx * dx + dy * dy);
            spatial[(dy + radius) * ksize + (dx + radius)] = std::exp(d2 * inv_2sd2);
        }
    }

    float inv_2sr2 = -0.5f / (sigma_r * sigma_r);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        // Determine if this row needs border handling
        bool y_border = (y < radius) || (y >= h - radius);

        for (int x = 0; x < w; ++x) {
            bool x_border = (x < radius) || (x >= w - radius);
            float g0 = guide[y * w + x];
            float wsum = 0.0f;
            float vsum = 0.0f;

            if (!y_border && !x_border) {
                // Interior: no bounds check
                for (int dy = -radius; dy <= radius; ++dy) {
                    int ry = y + dy;
                    const float* grow = guide + ry * w;
                    const float* srow = src + ry * w;
                    const float* krow = spatial.data() + (dy + radius) * ksize;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int rx = x + dx;
                        float gd = grow[rx] - g0;
                        float ws = krow[dx + radius];
                        float wr = std::exp(gd * gd * inv_2sr2);
                        float wt = ws * wr;
                        wsum += wt;
                        vsum += wt * srow[rx];
                    }
                }
            } else {
                // Border: use mirror indexing
                for (int dy = -radius; dy <= radius; ++dy) {
                    int ry = mirror(y + dy, h);
                    const float* grow = guide + ry * w;
                    const float* srow = src + ry * w;
                    const float* krow = spatial.data() + (dy + radius) * ksize;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int rx = mirror(x + dx, w);
                        float gd = grow[rx] - g0;
                        float ws = krow[dx + radius];
                        float wr = std::exp(gd * gd * inv_2sr2);
                        float wt = ws * wr;
                        wsum += wt;
                        vsum += wt * srow[rx];
                    }
                }
            }

            dst[y * w + x] = (wsum > 0.0f) ? vsum / wsum : src[y * w + x];
        }
    }
}

} // namespace raw_mono
