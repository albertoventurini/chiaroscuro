#include "bm3d_patch.h"
#include "bm3d_transform.h"

namespace raw_mono {
namespace bm3d_impl {

void Patch2D::load(const float* image, int px, int py, int stride)
{
    x = px;
    y = py;
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++)
            values[r * 8 + c] = image[(py + r) * stride + px + c];
}

void Patch2D::transform_2d_dct()   { forward_dct2_8x8(values); }
void Patch2D::inv_transform_2d_dct()  { inverse_dct2_8x8(values); }
void Patch2D::transform_2d_bior()  { forward_bior15_8x8(values); }
void Patch2D::inv_transform_2d_bior() { inverse_bior15_8x8(values); }

} // namespace bm3d_impl
} // namespace raw_mono
