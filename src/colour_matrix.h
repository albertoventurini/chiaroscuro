#ifndef RAW_MONO_COLOUR_MATRIX_H
#define RAW_MONO_COLOUR_MATRIX_H

#include <cmath>

#include "math_utils.h"

namespace raw_mono {

// White-balanced camera RGB → linear sRGB (Rec.709 primaries, D65), from
// the DNG ColorMatrix (XYZ → camera, rows R, G, B; the fourth row is
// ignored).  As LibRaw's cam_xyz_coeff(): cam_rgb = cam_xyz · xyz_rgb
// (sRGB → camera), each row normalised to sum 1 (this is the white
// balance: sRGB white → camera (1,1,1)), then inverted.  So a balanced
// neutral (R = G = B) maps to a neutral, and the rows of the result sum to
// 1.  Returns false, and leaves rgb_cam untouched, when the matrix is
// missing (all zero) or singular.
inline bool camera_to_srgb_matrix(const float cam_xyz[4][3],
                                  float rgb_cam[3][3])
{
    bool any = false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            any |= (cam_xyz[i][j] != 0.0f);
    if (!any) return false;

    static const float xyz_rgb[3][3] = {
        {0.4124564f, 0.3575761f, 0.1804375f},
        {0.2126729f, 0.7151522f, 0.0721750f},
        {0.0193339f, 0.1191920f, 0.9503041f}
    };
    float cam_rgb[3][3];
    for (int i = 0; i < 3; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < 3; ++j) {
            float v = 0.0f;
            for (int k = 0; k < 3; ++k) v += cam_xyz[i][k] * xyz_rgb[k][j];
            cam_rgb[i][j] = v;
            sum += v;
        }
        if (std::fabs(sum) < 1e-6f) return false;
        for (int j = 0; j < 3; ++j) cam_rgb[i][j] /= sum;
    }
    float inv[3][3];
    if (!invert3x3(cam_rgb, inv)) return false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            rgb_cam[i][j] = inv[i][j];
    return true;
}

} // namespace raw_mono

#endif // RAW_MONO_COLOUR_MATRIX_H
