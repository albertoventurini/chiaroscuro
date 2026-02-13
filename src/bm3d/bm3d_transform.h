#ifndef RAW_MONO_BM3D_TRANSFORM_H
#define RAW_MONO_BM3D_TRANSFORM_H

namespace raw_mono {
namespace bm3d_impl {

// In-place 2D 8x8 Bior-1.5 wavelet transform (forward and inverse).
// Adapted from ZoengMingWong/BM3D_cpp (MIT license), float version.
// Thread-safe: no static buffers.
void forward_bior15_8x8(float* patch);
void inverse_bior15_8x8(float* patch);

// In-place 2D 8x8 DCT-II transform (forward and inverse).
// Orthonormal: forward * inverse = identity.
// Separable: 1D DCT applied to rows, then columns.
void forward_dct2_8x8(float* patch);
void inverse_dct2_8x8(float* patch);

} // namespace bm3d_impl
} // namespace raw_mono

#endif // RAW_MONO_BM3D_TRANSFORM_H
