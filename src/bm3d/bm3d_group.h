#ifndef RAW_MONO_BM3D_GROUP_H
#define RAW_MONO_BM3D_GROUP_H

#include "bm3d_patch.h"

namespace raw_mono {
namespace bm3d_impl {

// A 3D group of similar 8x8 patches stacked along the third dimension.
// The stack size is always a power of 2 (for Hadamard transform).
struct Group3D {
    static constexpr int MAX_PATCHES = 16;

    Patch2D patches[MAX_PATCHES];
    int num = 0;       // actual patch count (power of 2 after truncation)
    int log_num = 0;   // log2(num)
    int nonzeros = 0;  // set by hard_threshold()

    // Reset to a single reference patch at (0,0) relative offset.
    void reset();

    // Insert a candidate patch sorted by distance.
    // Ignores (0,0) and patches beyond max_dist.
    void insert(int px, int py, float d, float max_dist);

    // Truncate num to power-of-2 and load pixel values from image.
    void fill_values(const float* image, int stride);

    // 1D Hadamard transform along the stack dimension (in-place).
    // Forward and inverse are the same operation.
    void hadamard_1d();

    // Hard thresholding: zero coefficients below threshold.
    // threshold = 2.7 * sigma * sqrt(num) (caller computes this).
    // Sets nonzeros count.
    void hard_threshold(float threshold);

    // Wiener filtering using basic estimate group.
    // Applies shrinkage: coeff *= |basic|^2 / (|basic|^2 + sigma^2*num).
    // Returns sum of squared Wiener weights (for aggregation weight).
    float wiener_filter(const Group3D& basic_group, float sigma_sq_times_num);
};

} // namespace bm3d_impl
} // namespace raw_mono

#endif // RAW_MONO_BM3D_GROUP_H
