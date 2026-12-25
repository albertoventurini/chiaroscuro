#pragma once

// 2-D FFT of small tiles, for deconvolution.  Real and imaginary parts are
// separate row-major arrays.  Sizes must be products of 2, 3 and 5.

#include <vector>

namespace raw_mono {

// Smallest valid size >= n.
int fft_size(int n);

class Fft2d {
public:
    Fft2d(int w, int h);
    // Unnormalised forward transform, in place.
    void forward(float* re, float* im);
    // Inverse, scaled by 1/(w*h), in place.
    void inverse(float* re, float* im);
    int width() const { return w_; }
    int height() const { return h_; }

private:
    struct Pass { int radix, m, s; std::vector<float> wr, wi; };
    struct Plan { int n = 0; std::vector<Pass> passes; };
    static Plan make_plan(int n);
    void run(const Plan& p);
    void transform(float* re, float* im);

    int w_, h_;
    Plan row_, col_;
    std::vector<float> ar_, ai_, br_, bi_;   // one batch, and its double
};

} // namespace raw_mono
