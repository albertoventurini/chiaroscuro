#pragma once

#include <vector>

namespace raw_mono {

// Gaussian pyramid: levels[0] = original, levels[N] = coarsest
struct GaussianPyramid {
    std::vector<std::vector<float>> levels;
    std::vector<int> widths, heights;
    int num_levels = 0;  // number of downsampling steps (levels.size() == num_levels + 1)
};

// Laplacian pyramid: levels[0..num_levels-1] = detail bands,
//                    levels[num_levels] = coarsest Gaussian residual
struct LaplacianPyramid {
    std::vector<std::vector<float>> levels;
    std::vector<int> widths, heights;
    int num_levels = 0;  // number of detail bands (levels.size() == num_levels + 1)
};

// Auto-compute number of pyramid levels (coarsest >= ~16 px)
int auto_levels(int w, int h);

// Downsample by 2 with 5-tap binomial [1,4,6,4,1]/16 smoothing.
// dst dimensions: dst_w = (src_w + 1) / 2, dst_h = (src_h + 1) / 2.
// Mirror boundary extension.
void downsample_2x(const float* src, float* dst,
                   int src_w, int src_h, int dst_w, int dst_h);

// Upsample by 2 with interpolation (zero-insert + [1,4,6,4,1]/16 * 4).
// dst_w, dst_h must match the original pre-downsampled dimensions.
void upsample_2x(const float* src, float* dst,
                 int src_w, int src_h, int dst_w, int dst_h);

// Build Gaussian pyramid with the given number of levels.
GaussianPyramid build_gaussian_pyramid(const float* image, int w, int h,
                                        int num_levels);

// Build Laplacian pyramid with the given number of levels.
LaplacianPyramid build_laplacian_pyramid(const float* image, int w, int h,
                                          int num_levels);

// Build a truncated Laplacian pyramid: only computes detail bands 0..max_level-1
// and a residual at max_level.  Levels beyond max_level are left empty.
// Faster than a full build when only a subset of levels is needed.
LaplacianPyramid build_laplacian_pyramid_truncated(const float* image,
                                                     int w, int h,
                                                     int num_levels,
                                                     int max_level);

// Reconstruct image from Laplacian pyramid.
// Output buffer must have space for widths[0] * heights[0] floats.
void reconstruct_from_laplacian(const LaplacianPyramid& pyr, float* output);

// Create a zero-initialised Laplacian pyramid matching the dimensions of a
// Gaussian pyramid.
LaplacianPyramid zero_laplacian_pyramid(const GaussianPyramid& g);

} // namespace raw_mono
