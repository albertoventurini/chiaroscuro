#pragma once

// Lanczos-3 resampling helpers shared by the CPU warps (lens correction,
// geometry).  The GPU twin is src/shaders/geometry_warp.comp.

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace raw_mono {

inline float sinc(float x)
{
    if (std::abs(x) < 1e-7f) return 1.0f;
    float px = static_cast<float>(M_PI) * x;
    return std::sin(px) / px;
}

inline float lanczos3(float x)
{
    if (std::abs(x) >= 3.0f) return 0.0f;
    return sinc(x) * sinc(x / 3.0f);
}

// Anti-ringing: Lanczos-3 overshoots next to strong edges, and beside a
// bright highlight its negative lobes can pull a pixel below zero (a black
// dot in the output).  The result is limited to the range of the four
// nearest source pixels, as in a bilinear footprint, which keeps the
// kernel's sharpness elsewhere.  (ix, iy) = floor of the source position;
// `img` points at the channel to read, `channels` apart.
inline float clamp_to_footprint(float v, const float* img, int stride,
                                int channels, int w, int h, int ix, int iy)
{
    int x0 = std::clamp(ix, 0, w - 1), x1 = std::clamp(ix + 1, 0, w - 1);
    int y0 = std::clamp(iy, 0, h - 1), y1 = std::clamp(iy + 1, 0, h - 1);
    float a = img[(static_cast<size_t>(y0) * stride + x0) * channels];
    float b = img[(static_cast<size_t>(y0) * stride + x1) * channels];
    float c = img[(static_cast<size_t>(y1) * stride + x0) * channels];
    float d = img[(static_cast<size_t>(y1) * stride + x1) * channels];
    float lo = std::min(std::min(a, b), std::min(c, d));
    float hi = std::max(std::max(a, b), std::max(c, d));
    return std::clamp(v, lo, hi);
}

} // namespace raw_mono
