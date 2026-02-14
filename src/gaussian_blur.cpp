#include "raw_mono/gaussian_blur.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// Mirror-reflect a coordinate into [0, size-1].
// Only used for border pixels; interior pixels use direct indexing.
static inline int mirror(int pos, int size)
{
    if (size <= 1) return 0;
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * (size - 1) - pos;
    return std::clamp(pos, 0, size - 1);
}

// Direct separable Gaussian convolution — horizontal pass
// Split into border/interior to avoid mirror() on ~99.9% of pixels.
static void gaussian_blur_h(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;

        // Left border: x = 0 .. radius-1
        for (int x = 0; x < radius && x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[mirror(x + k, w)] * kernel[k + radius];
            out[x] = sum;
        }

        // Interior: no bounds check needed
        for (int x = radius; x < w - radius; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[x + k] * kernel[k + radius];
            out[x] = sum;
        }

        // Right border: x = w-radius .. w-1
        for (int x = std::max(radius, w - radius); x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += row[mirror(x + k, w)] * kernel[k + radius];
            out[x] = sum;
        }
    }
}

// Direct separable Gaussian convolution — vertical pass
// Split into border/interior to avoid mirror() on ~99.9% of pixels.
static void gaussian_blur_v(const float* src, float* dst, int w, int h,
                            const float* kernel, int radius)
{
    // Top border rows
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < std::min(radius, h); ++y) {
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += src[mirror(y + k, h) * w + x] * kernel[k + radius];
            out[x] = sum;
        }
    }

    // Interior rows: no bounds check needed
    #pragma omp parallel for schedule(static)
    for (int y = radius; y < h - radius; ++y) {
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += src[(y + k) * w + x] * kernel[k + radius];
            out[x] = sum;
        }
    }

    // Bottom border rows
    #pragma omp parallel for schedule(static)
    for (int y = std::max(radius, h - radius); y < h; ++y) {
        float* out = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k)
                sum += src[mirror(y + k, h) * w + x] * kernel[k + radius];
            out[x] = sum;
        }
    }
}

// Box blur — horizontal pass (running sum with mirror boundary)
static void box_blur_h(const float* src, float* dst, int w, int h, int box_r)
{
    float inv = 1.0f / (2 * box_r + 1);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* row = src + y * w;
        float* out = dst + y * w;

        auto rd = [&](int x) -> float { return row[mirror(x, w)]; };

        // Initial sum for x=0
        float sum = 0.0f;
        for (int k = -box_r; k <= box_r; ++k)
            sum += rd(k);
        out[0] = sum * inv;

        for (int x = 1; x < w; ++x) {
            sum += rd(x + box_r) - rd(x - box_r - 1);
            out[x] = sum * inv;
        }
    }
}

// Box blur — vertical pass (running sum with mirror boundary)
static void box_blur_v(const float* src, float* dst, int w, int h, int box_r)
{
    float inv = 1.0f / (2 * box_r + 1);
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < w; ++x) {
        auto rd = [&](int y) -> float { return src[mirror(y, h) * w + x]; };

        // Initial sum for y=0
        float sum = 0.0f;
        for (int k = -box_r; k <= box_r; ++k)
            sum += rd(k);
        dst[0 * w + x] = sum * inv;

        for (int y = 1; y < h; ++y) {
            sum += rd(y + box_r) - rd(y - box_r - 1);
            dst[y * w + x] = sum * inv;
        }
    }
}

void gaussian_blur(const float* src, float* dst, int w, int h, float sigma,
                   float* tmp)
{
    if (sigma < 0.1f) {
        // Essentially no blur — copy src to dst
        std::copy(src, src + w * h, dst);
        return;
    }

    if (sigma < 3.0f) {
        // Direct separable Gaussian convolution
        int radius = static_cast<int>(std::ceil(3.0f * sigma));
        if (radius < 1) radius = 1;

        int ksize = 2 * radius + 1;
        std::vector<float> kernel(ksize);
        float ksum = 0.0f;
        for (int i = 0; i < ksize; ++i) {
            float d = static_cast<float>(i - radius);
            kernel[i] = std::exp(-0.5f * (d * d) / (sigma * sigma));
            ksum += kernel[i];
        }
        for (int i = 0; i < ksize; ++i)
            kernel[i] /= ksum;

        gaussian_blur_h(src, tmp, w, h, kernel.data(), radius);
        gaussian_blur_v(tmp, dst, w, h, kernel.data(), radius);
    } else {
        // 3-pass iterated box blur (approximates Gaussian)
        float sigma2 = sigma * sigma;
        float w_ideal = std::sqrt(12.0f * sigma2 / 3.0f + 1.0f);
        int wl = static_cast<int>(std::floor(w_ideal));
        if (wl % 2 == 0) wl--;
        if (wl < 1) wl = 1;
        int wu = wl + 2;

        float m_ideal = (12.0f * sigma2
                         - 3.0f * static_cast<float>(wl * wl)
                         - 12.0f * static_cast<float>(wl) - 9.0f)
                        / (-4.0f * static_cast<float>(wl) - 4.0f);
        int m = static_cast<int>(std::round(m_ideal));
        if (m < 0) m = 0;
        if (m > 3) m = 3;

        int box_sizes[3];
        for (int i = 0; i < 3; ++i)
            box_sizes[i] = (i < m) ? wl : wu;

        // Pass 1: src → dst (via tmp)
        box_blur_h(src, tmp, w, h, box_sizes[0] / 2);
        box_blur_v(tmp, dst, w, h, box_sizes[0] / 2);

        // Pass 2: dst → tmp → dst
        box_blur_h(dst, tmp, w, h, box_sizes[1] / 2);
        box_blur_v(tmp, dst, w, h, box_sizes[1] / 2);

        // Pass 3: dst → tmp → dst
        box_blur_h(dst, tmp, w, h, box_sizes[2] / 2);
        box_blur_v(tmp, dst, w, h, box_sizes[2] / 2);
    }
}

void gaussian_blur(const float* src, float* dst, int w, int h, float sigma)
{
    if (sigma < 0.1f) {
        std::copy(src, src + w * h, dst);
        return;
    }
    std::vector<float> tmp(w * h);
    gaussian_blur(src, dst, w, h, sigma, tmp.data());
}

} // namespace raw_mono
