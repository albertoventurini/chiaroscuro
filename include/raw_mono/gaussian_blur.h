#ifndef RAW_MONO_GAUSSIAN_BLUR_H
#define RAW_MONO_GAUSSIAN_BLUR_H

namespace raw_mono {

// Separable Gaussian blur. Automatically selects between direct Gaussian
// convolution (small sigma < 3) and 3-pass box blur approximation
// (large sigma >= 3). src and dst must be w*h float arrays.
// dst may NOT alias src. Caller must allocate dst.
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma);

} // namespace raw_mono

#endif // RAW_MONO_GAUSSIAN_BLUR_H
