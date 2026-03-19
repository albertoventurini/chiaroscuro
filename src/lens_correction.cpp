#include "raw_mono/lens_correction.h"

#include <cstdio>

#ifdef HAS_LENSFUN
#include <lensfun/lensfun.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

inline float sinc(float x) {
    if (std::abs(x) < 1e-7f) return 1.0f;
    float px = static_cast<float>(M_PI) * x;
    return std::sin(px) / px;
}

inline float lanczos3(float x) {
    if (std::abs(x) >= 3.0f) return 0.0f;
    return sinc(x) * sinc(x / 3.0f);
}

} // anonymous namespace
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

    // Process each row: get per-pixel subpixel coordinates, Lanczos-3 interpolate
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

                // Lanczos-3 separable interpolation (6x6 kernel)
                int ix0 = static_cast<int>(std::floor(sx)) - 2;
                int iy0 = static_cast<int>(std::floor(sy)) - 2;

                // Compute 6 horizontal and vertical weights
                float wx[6], wy[6];
                float wx_sum = 0.0f, wy_sum = 0.0f;
                for (int i = 0; i < 6; ++i) {
                    wx[i] = lanczos3(sx - (ix0 + i));
                    wy[i] = lanczos3(sy - (iy0 + i));
                    wx_sum += wx[i];
                    wy_sum += wy[i];
                }
                // Normalize weights to preserve brightness
                float inv_wx = 1.0f / wx_sum;
                float inv_wy = 1.0f / wy_sum;
                for (int i = 0; i < 6; ++i) {
                    wx[i] *= inv_wx;
                    wy[i] *= inv_wy;
                }

                // Accumulate 6x6 weighted sum (separable)
                float val = 0.0f;
                for (int j = 0; j < 6; ++j) {
                    int cy = std::clamp(iy0 + j, 0, H - 1);
                    float row_val = 0.0f;
                    for (int i = 0; i < 6; ++i) {
                        int cx = std::clamp(ix0 + i, 0, W - 1);
                        row_val += wx[i] * src[static_cast<size_t>(cy) * W * 3 + cx * 3 + ch];
                    }
                    val += wy[j] * row_val;
                }
                out_rgb[ch] = val;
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
