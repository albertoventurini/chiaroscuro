#ifndef RAW_MONO_BILATERAL_BLUR_H
#define RAW_MONO_BILATERAL_BLUR_H

namespace raw_mono {

// Joint bilateral filter.
// src: image to filter (e.g. correction ratio)
// dst: output (must be w*h, may NOT alias src or guide)
// guide: edge-detection image (e.g. current RL estimate)
// sigma_d: spatial Gaussian sigma (pixels)
// sigma_r: range Gaussian sigma (absolute units, e.g. range_sigma * white_level)
//          When sigma_r <= 0, falls back to regular Gaussian blur.
void bilateral_blur(const float* src, float* dst, const float* guide,
                    int w, int h, float sigma_d, float sigma_r);

} // namespace raw_mono

#endif // RAW_MONO_BILATERAL_BLUR_H
