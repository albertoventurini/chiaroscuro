#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {
namespace detail {

namespace {

// White noise through RCD (AMaZE is within about 10 %), desaturated,
// then B3 blurs without edge weights; relative to the pixel sigma.
constexpr int kTableSize = 7;
constexpr float kDetailNoise[kTableSize] =     // of each detail layer
    {0.79f, 0.28f, 0.12f, 0.06f, 0.03f, 0.015f, 0.007f};
constexpr float kRemainingNoise[kTableSize] =  // of the image before each blur
    {1.0f, 0.39f, 0.18f, 0.086f, 0.042f, 0.021f, 0.010f};

float noise_at(const float* table, LayerNoise kind, int scale, bool from_pixel_sigma)
{
    if (kind == LayerNoise::slow_decay) {
        float v = 1.0f;
        for (int s = 0; s < scale; ++s) v *= 0.8535f;
        return v;
    }
    // Below the last entry it halves per layer.
    const float v = scale < kTableSize
        ? table[scale] : std::ldexp(table[kTableSize - 1], kTableSize - 1 - scale);
    return from_pixel_sigma ? v : v / kDetailNoise[0];
}

} // namespace

float wavelet_layer_noise(LayerNoise kind, int scale, bool from_pixel_sigma)
{
    return noise_at(kDetailNoise, kind, scale, from_pixel_sigma);
}

float wavelet_range_noise(LayerNoise kind, int scale, bool from_pixel_sigma)
{
    return noise_at(kRemainingNoise, kind, scale, from_pixel_sigma);
}

int mirror(int pos, int size)
{
    if (pos < 0)    return -pos;
    if (pos >= size) return 2 * (size - 1) - pos;
    return pos;
}

float smoothstep(float lo, float hi, float x)
{
    float t = std::clamp((x - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

void notch_filter_3tap(const float* src, float* dst, float* tmp,
                       int width, int height)
{
    // Horizontal pass: src → tmp
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int xl = (x > 0) ? x - 1 : 1;                // mirror at border
            int xr = (x < width - 1) ? x + 1 : width - 2;
            tmp[y * width + x] = 0.25f * src[y * width + xl]
                               + 0.50f * src[y * width + x]
                               + 0.25f * src[y * width + xr];
        }
    }
    // Vertical pass: tmp → dst
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        int ya = (y > 0) ? y - 1 : 1;
        int yb = (y < height - 1) ? y + 1 : height - 2;
        for (int x = 0; x < width; ++x) {
            dst[y * width + x] = 0.25f * tmp[ya * width + x]
                               + 0.50f * tmp[y * width + x]
                               + 0.25f * tmp[yb * width + x];
        }
    }
}

// B3-spline kernel coefficients: [1/16, 1/4, 3/8, 1/4, 1/16]
static constexpr float K0 = 1.0f / 16.0f;
static constexpr float K1 = 4.0f / 16.0f;
static constexpr float K2 = 6.0f / 16.0f;

void atrous_blur(const float* src, float* dst, float* tmp,
                 int width, int height, int spacing)
{
    // Horizontal pass: src → tmp
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int x0 = mirror(x - 2 * spacing, width);
            int x1 = mirror(x - spacing, width);
            int x2 = x;
            int x3 = mirror(x + spacing, width);
            int x4 = mirror(x + 2 * spacing, width);

            tmp[y * width + x] =
                K0 * src[y * width + x0] +
                K1 * src[y * width + x1] +
                K2 * src[y * width + x2] +
                K1 * src[y * width + x3] +
                K0 * src[y * width + x4];
        }
    }

    // Vertical pass: tmp → dst
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        int y0 = mirror(y - 2 * spacing, height);
        int y1 = mirror(y - spacing, height);
        int y2 = y;
        int y3 = mirror(y + spacing, height);
        int y4 = mirror(y + 2 * spacing, height);

        for (int x = 0; x < width; ++x) {
            dst[y * width + x] =
                K0 * tmp[y0 * width + x] +
                K1 * tmp[y1 * width + x] +
                K2 * tmp[y2 * width + x] +
                K1 * tmp[y3 * width + x] +
                K0 * tmp[y4 * width + x];
        }
    }
}

// 2D B3-spline product kernel: K2D[dy+2][dx+2] = K1D[|dy|] * K1D[|dx|].
// K1D = [1/16, 4/16, 6/16, 4/16, 1/16].
static constexpr float K2D[5][5] = {
    { K0*K0, K0*K1, K0*K2, K0*K1, K0*K0 },
    { K1*K0, K1*K1, K1*K2, K1*K1, K1*K0 },
    { K2*K0, K2*K1, K2*K2, K2*K1, K2*K0 },
    { K1*K0, K1*K1, K1*K2, K1*K1, K1*K0 },
    { K0*K0, K0*K1, K0*K2, K0*K1, K0*K0 },
};

// 3-sigma cutoff squared: pixels within 3× range_sigma get full weight.
static constexpr float EAW_CUTOFF_SQ = 9.0f;

void atrous_blur_eaw(const float* src, float* dst,
                     int width, int height, int spacing,
                     float inv_range_sigma_sq)
{
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float g0 = src[y * width + x];
            float vsum = 0.0f;
            float wsum = 0.0f;

            for (int dy = -2; dy <= 2; ++dy) {
                int ny = mirror(y + dy * spacing, height);
                for (int dx = -2; dx <= 2; ++dx) {
                    int nx = mirror(x + dx * spacing, width);
                    float gn = src[ny * width + nx];

                    // Range weight: flat-top Gaussian with 3-sigma cutoff
                    float diff = g0 - gn;
                    float dsq = diff * diff * inv_range_sigma_sq;
                    float wr = std::exp(-std::max(0.0f, dsq - EAW_CUTOFF_SQ));

                    float w = K2D[dy + 2][dx + 2] * wr;
                    vsum += w * gn;
                    wsum += w;
                }
            }

            dst[y * width + x] = vsum / wsum;
        }
    }
}

} // namespace detail
} // namespace raw_mono
