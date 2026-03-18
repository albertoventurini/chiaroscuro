#include "raw_mono/lens_correction.h"

#include <cstdio>

#ifdef HAS_LENSFUN
#include <lensfun/lensfun.h>
#include <algorithm>
#include <cmath>
#include <vector>
#endif

namespace raw_mono {

#ifdef HAS_LENSFUN

LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& rgb,
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture)
{
    LensCorrectionResult result;

    if (cam_make.empty() || cam_model.empty())
        return result;

    // Load lens database
    lfDatabase db;
    if (db.Load() != LF_NO_ERROR)
        return result;

    // Find camera (provides crop factor)
    const lfCamera** cameras = db.FindCamerasExt(
        cam_make.c_str(), cam_model.c_str());
    if (!cameras || !cameras[0])
        return result;

    const lfCamera* camera = cameras[0];
    float crop = camera->CropFactor;
    result.camera_name = std::string(camera->Maker) + " " + camera->Model;

    // Find lens
    const char* lm = lens_make.empty() ? nullptr : lens_make.c_str();
    const char* ln = lens_model.empty() ? nullptr : lens_model.c_str();
    const lfLens** lenses = db.FindLenses(camera, lm, ln);
    if (!lenses || !lenses[0]) {
        lf_free(cameras);
        return result;
    }

    const lfLens* lens = lenses[0];
    result.lens_name = std::string(lens->Maker) + " " + lens->Model;
    result.profile_found = true;

    const int W = rgb.width;
    const int H = rgb.height;

    // Create modifier for distortion + TCA
    lfModifier modifier(lens, crop, W, H);
    int flags = LF_MODIFY_DISTORTION | LF_MODIFY_TCA;
    int enabled = modifier.Initialize(
        lens, LF_PF_F32, focal_length, aperture,
        1000.0f,  // distance: far (doesn't affect distortion/TCA)
        0.0f,     // scale: 0 = use GetAutoScale
        LF_RECTILINEAR, flags, false);

    if (!(enabled & (LF_MODIFY_DISTORTION | LF_MODIFY_TCA))) {
        // No corrections available for this lens/focal/aperture
        result.profile_found = false;
        lf_free(lenses);
        lf_free(cameras);
        return result;
    }

    // Get auto-scale to avoid black borders
    float scale = modifier.GetAutoScale(false);
    if (scale > 0.0f && scale != 1.0f) {
        // Re-initialize with the auto-scale factor
        modifier.Initialize(
            lens, LF_PF_F32, focal_length, aperture,
            1000.0f, scale, LF_RECTILINEAR, flags, false);
    }

    // Source data (copy for reading while writing output)
    std::vector<float> src(rgb.data.begin(), rgb.data.end());

    // Process each row: get per-pixel subpixel coordinates, bilinear interpolate
    std::vector<float> coords(static_cast<size_t>(W) * 6);

    #pragma omp parallel for schedule(dynamic, 16) firstprivate(coords)
    for (int y = 0; y < H; ++y) {
        modifier.ApplySubpixelGeometryDistortion(
            0.0f, static_cast<float>(y), W, 1, coords.data());

        for (int x = 0; x < W; ++x) {
            const float* c = coords.data() + x * 6;
            // c[0],c[1] = R source coords
            // c[2],c[3] = G source coords
            // c[4],c[5] = B source coords

            float out_rgb[3];
            for (int ch = 0; ch < 3; ++ch) {
                float sx = c[ch * 2];
                float sy = c[ch * 2 + 1];

                // Bilinear interpolation
                int ix = static_cast<int>(std::floor(sx));
                int iy = static_cast<int>(std::floor(sy));
                float fx = sx - ix;
                float fy = sy - iy;

                // Clamp to image bounds
                int ix0 = std::clamp(ix,     0, W - 1);
                int iy0 = std::clamp(iy,     0, H - 1);
                int ix1 = std::clamp(ix + 1, 0, W - 1);
                int iy1 = std::clamp(iy + 1, 0, H - 1);

                float p00 = src[static_cast<size_t>(iy0) * W * 3 + ix0 * 3 + ch];
                float p10 = src[static_cast<size_t>(iy0) * W * 3 + ix1 * 3 + ch];
                float p01 = src[static_cast<size_t>(iy1) * W * 3 + ix0 * 3 + ch];
                float p11 = src[static_cast<size_t>(iy1) * W * 3 + ix1 * 3 + ch];

                out_rgb[ch] = (1-fx)*(1-fy)*p00 + fx*(1-fy)*p10
                            + (1-fx)*fy*p01     + fx*fy*p11;
            }

            size_t idx = static_cast<size_t>(y) * W * 3 + x * 3;
            rgb.data[idx]     = out_rgb[0];
            rgb.data[idx + 1] = out_rgb[1];
            rgb.data[idx + 2] = out_rgb[2];
        }
    }

    lf_free(lenses);
    lf_free(cameras);
    return result;
}

#else // !HAS_LENSFUN

LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& /*rgb*/,
    const std::string& /*cam_make*/, const std::string& /*cam_model*/,
    const std::string& /*lens_make*/, const std::string& /*lens_model*/,
    float /*focal_length*/, float /*aperture*/)
{
    return LensCorrectionResult{};
}

#endif // HAS_LENSFUN

} // namespace raw_mono
