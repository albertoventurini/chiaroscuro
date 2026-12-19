#include "raw_mono/pixel_sharpen.h"

#include <algorithm>
#include <vector>

namespace raw_mono {

void pixel_sharpen(MonoImage& img, float amount)
{
    if (amount <= 0.0f || img.width < 2 || img.height < 2) return;
    const float k = std::min(amount, PIXEL_SHARPEN_MAX);
    const float norm = 1.0f / (1.0f - k);
    const float kn = k / 8.0f;

    const int W = img.width;
    const int H = img.height;
    const std::vector<float> src = img.data;

    // Mirror without repeating the edge sample: -1 -> 1, W -> W-2.
    auto mirror = [](int i, int n) {
        if (i < 0) return -i;
        if (i >= n) return 2 * n - 2 - i;
        return i;
    };

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        const float* up = &src[static_cast<size_t>(mirror(r - 1, H)) * W];
        const float* mid = &src[static_cast<size_t>(r) * W];
        const float* dn = &src[static_cast<size_t>(mirror(r + 1, H)) * W];
        float* out = &img.data[static_cast<size_t>(r) * W];
        for (int c = 0; c < W; ++c) {
            const int cl = mirror(c - 1, W);
            const int cr = mirror(c + 1, W);
            const float sum8 = up[cl] + up[c] + up[cr]
                             + mid[cl] + mid[cr]
                             + dn[cl] + dn[c] + dn[cr];
            out[c] = std::max(0.0f, (mid[c] - kn * sum8) * norm);
        }
    }
}

} // namespace raw_mono
