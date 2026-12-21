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

namespace {

// Range weight exp(-t) for t = d^2 / (2 sigma_r^2), tabulated on [0, kTMax)
// and linearly interpolated (max error ~3e-5); 0 beyond, where exp(-t) is
// below 1.2e-7.  Replaces one exp() per tap, which dominated the run time.
constexpr float kTMax = 16.0f;
constexpr int   kLutN = 1024;

struct RangeLut {
    float v[kLutN + 2];
    RangeLut()
    {
        for (int i = 0; i <= kLutN; ++i)
            v[i] = std::exp(-kTMax * static_cast<float>(i) / kLutN);
        v[kLutN] = 0.0f;
        v[kLutN + 1] = 0.0f;
    }
    float operator()(float t) const
    {
        float x = std::min(t * (kLutN / kTMax), static_cast<float>(kLutN));
        int i = static_cast<int>(x);
        float f = x - static_cast<float>(i);
        return v[i] + f * (v[i + 1] - v[i]);
    }
};

const RangeLut& range_lut()
{
    static const RangeLut lut;
    return lut;
}

// Spatial taps below this fraction of the centre weight are skipped: at
// sigma_d ~0.5 that keeps the 3x3 core of the 5x5 window (the rest weigh
// 3e-4 to 1e-7 of the centre).
constexpr float kMinSpatial = 1e-3f;

struct Tap { int dx, dy; float ws; };

} // namespace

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

    // Spatial taps worth evaluating, with their Gaussian weights
    std::vector<Tap> taps;
    const float inv_2sd2 = -0.5f / (sigma_d * sigma_d);
    for (int dy = -radius; dy <= radius; ++dy)
        for (int dx = -radius; dx <= radius; ++dx) {
            float ws = std::exp(static_cast<float>(dx * dx + dy * dy) * inv_2sd2);
            if (ws >= kMinSpatial)
                taps.push_back({dx, dy, ws});
        }
    int reach = 0;  // largest |offset| still in use
    for (const Tap& t : taps)
        reach = std::max(reach, std::max(std::abs(t.dx), std::abs(t.dy)));

    const RangeLut& lut = range_lut();
    const float inv_2sr2 = 0.5f / (sigma_r * sigma_r);
    const Tap* tp = taps.data();
    const int nt = static_cast<int>(taps.size());

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const bool y_border = (y < reach) || (y >= h - reach);
        for (int x = 0; x < w; ++x) {
            const bool border = y_border || (x < reach) || (x >= w - reach);
            const float g0 = guide[y * w + x];
            float wsum = 0.0f;
            float vsum = 0.0f;
            for (int k = 0; k < nt; ++k) {
                int ry = y + tp[k].dy, rx = x + tp[k].dx;
                if (border) { ry = mirror(ry, h); rx = mirror(rx, w); }
                const int idx = ry * w + rx;
                const float gd = guide[idx] - g0;
                const float wt = tp[k].ws * lut(gd * gd * inv_2sr2);
                wsum += wt;
                vsum += wt * src[idx];
            }
            dst[y * w + x] = (wsum > 0.0f) ? vsum / wsum : src[y * w + x];
        }
    }
}

} // namespace raw_mono
