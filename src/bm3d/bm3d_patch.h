#ifndef RAW_MONO_BM3D_PATCH_H
#define RAW_MONO_BM3D_PATCH_H

namespace raw_mono {
namespace bm3d_impl {

// 8x8 patch extracted from an image.
struct Patch2D {
    float values[64] = {};
    int x = 0;       // column offset in padded image
    int y = 0;       // row offset in padded image
    float dist = 0;  // L2 distance from reference patch

    // Extract 8x8 block from image at (x, y) with given stride.
    void load(const float* image, int px, int py, int stride);

    // 2D transforms (in-place on values[]).
    void transform_2d_dct();
    void inv_transform_2d_dct();
    void transform_2d_bior();
    void inv_transform_2d_bior();
};

} // namespace bm3d_impl
} // namespace raw_mono

#endif // RAW_MONO_BM3D_PATCH_H
