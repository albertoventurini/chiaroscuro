#pragma once

// Deconvolution of one tile, for shake.cpp.

#include "raw_mono/shake.h"

#include <cstdint>
#include <vector>

namespace raw_mono {
namespace shake {

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_, float x = 0.0f)
        : w(w_), h(h_), v(static_cast<size_t>(w_) * h_, x) {}
    float* row(int y) { return v.data() + static_cast<size_t>(y) * w; }
    const float* row(int y) const { return v.data() + static_cast<size_t>(y) * w; }
    float& at(int x, int y) { return row(y)[x]; }
    float at(int x, int y) const { return row(y)[x]; }
};

using Mask = std::vector<uint8_t>;

struct SolveParams {
    float tau    = 0.3f;    // prior, in units of the noise
    int   iters  = 60;
    float rho    = 0.1f;    // speed only, not the solution
    float huber  = 2.0f;    // bound on a contradicting pixel's pull, in sigmas; 0 = off
    float eps    = kShakePathSigma;  // rms path uncertainty, px; 0 = trust the path
};

// min_x  sum phi((Kx - y) / s') + sum (tau / s') |grad x|,  x >= 0
// K: blur by the path; s: noise per pixel; s'^2 = s^2 + the error that an
// uncertain path causes; phi: quadratic up to huber, linear beyond.  Where
// clipped, Kx >= y is all that is known.  Pixels get darker than the photo
// only by more than the path's uncertainty and the unknown spill of clipped
// lights explain.
// grain, if given, receives the noise that the solution leaves out.
Plane solve(const Plane& y, const double dx[kShakeSteps], const double dy[kShakeSteps],
            const Plane& s, const Mask& clipped, const SolveParams& p,
            Plane* grain = nullptr);

} // namespace shake
} // namespace raw_mono
