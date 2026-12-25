#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {
namespace {

// Mirror-reflect a coordinate into [0, size-1].
static inline int mirror(int pos, int size)
{
    if (size <= 1) return 0;
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * (size - 1) - pos;
    return std::clamp(pos, 0, size - 1);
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

// 2D box filter: H-pass → tmp, V-pass → dst
static void box_filter(const float* src, float* dst, float* tmp,
                        int w, int h, int radius)
{
    box_blur_h(src, tmp, w, h, radius);
    box_blur_v(tmp, dst, w, h, radius);
}

} // anonymous namespace

void guided_filter(const float* guide, const float* input, float* output,
                   int w, int h, int radius, float epsilon,
                   const Progress& progress)
{
    const size_t N = static_cast<size_t>(w) * h;

    // Scratch buffers: tmp (for box_filter intermediate), plus 4 working buffers
    std::vector<float> tmp(N);
    std::vector<float> buf_a(N);
    std::vector<float> buf_b(N);
    std::vector<float> buf_c(N);
    std::vector<float> buf_d(N);

    // mean_I = box(guide)
    box_filter(guide, buf_a.data(), tmp.data(), w, h, radius);
    progress.update(1 / 6.0f);
    // buf_a = mean_I

    // mean_p = box(input)
    box_filter(input, buf_b.data(), tmp.data(), w, h, radius);
    progress.update(2 / 6.0f);
    // buf_b = mean_p

    // corr_Ip = box(guide * input) — compute product into buf_c, then box filter
    for (size_t i = 0; i < N; ++i)
        buf_c[i] = guide[i] * input[i];
    box_filter(buf_c.data(), buf_d.data(), tmp.data(), w, h, radius);
    progress.update(3 / 6.0f);
    // buf_d = corr_Ip

    // corr_II = box(guide * guide) — compute product into buf_c, then box filter
    for (size_t i = 0; i < N; ++i)
        buf_c[i] = guide[i] * guide[i];
    box_filter(buf_c.data(), buf_c.data(), tmp.data(), w, h, radius);
    progress.update(4 / 6.0f);
    // buf_c = corr_II (in-place safe: box_filter reads src fully before writing dst via tmp)

    // a = (corr_Ip - mean_I * mean_p) / (corr_II - mean_I^2 + epsilon)
    // b = mean_p - a * mean_I
    // Reuse buf_c for 'a', buf_d for 'b'
    for (size_t i = 0; i < N; ++i) {
        float mean_I = buf_a[i];
        float mean_p = buf_b[i];
        float var_I = buf_c[i] - mean_I * mean_I;
        float cov_Ip = buf_d[i] - mean_I * mean_p;
        float a = cov_Ip / (var_I + epsilon);
        float b = mean_p - a * mean_I;
        buf_c[i] = a;
        buf_d[i] = b;
    }

    // mean_a = box(a), mean_b = box(b)
    box_filter(buf_c.data(), buf_a.data(), tmp.data(), w, h, radius);
    progress.update(5 / 6.0f);
    // buf_a = mean_a
    box_filter(buf_d.data(), buf_b.data(), tmp.data(), w, h, radius);
    progress.update(6 / 6.0f);
    // buf_b = mean_b

    // output = mean_a * guide + mean_b
    for (size_t i = 0; i < N; ++i)
        output[i] = buf_a[i] * guide[i] + buf_b[i];
}

} // namespace raw_mono
