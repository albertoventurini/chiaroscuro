#include "raw_mono/lens_correction.h"

#include <cstdio>

#ifdef HAS_LENSFUN
#include "lanczos.h"
#include <lensfun/lensfun.h>
#include <algorithm>
#include <cmath>
#include <vector>
#endif

namespace raw_mono {

#ifdef HAS_LENSFUN

namespace {

constexpr int kLensFlags = LF_MODIFY_DISTORTION | LF_MODIFY_TCA;

// Owns the LensFun lookup results for one camera/lens pair.
struct LensMatch {
    lfDatabase db;
    const lfCamera** cameras = nullptr;
    const lfLens** lenses = nullptr;
    const lfCamera* camera = nullptr;
    const lfLens* lens = nullptr;

    LensMatch() = default;
    LensMatch(const LensMatch&) = delete;
    LensMatch& operator=(const LensMatch&) = delete;
    ~LensMatch() {
        if (lenses) lf_free(lenses);
        if (cameras) lf_free(cameras);
    }

    // Returns true when both camera and lens are found in the database.
    bool find(const std::string& cam_make, const std::string& cam_model,
              const std::string& lens_make, const std::string& lens_model,
              LensCorrectionResult& result)
    {
        if (cam_make.empty() || cam_model.empty())
            return false;
        if (db.Load() != LF_NO_ERROR)
            return false;

        // Find camera (provides crop factor)
        cameras = db.FindCamerasExt(cam_make.c_str(), cam_model.c_str());
        if (!cameras || !cameras[0])
            return false;
        camera = cameras[0];
        result.camera_name = std::string(camera->Maker) + " " + camera->Model;

        // Find lens
        const char* lm = lens_make.empty() ? nullptr : lens_make.c_str();
        const char* ln = lens_model.empty() ? nullptr : lens_model.c_str();
        lenses = db.FindLenses(camera, lm, ln);
        if (!lenses || !lenses[0])
            return false;
        // With no lens name, lensfun returns every lens for the mount.  That
        // identifies the lens only for fixed-lens cameras (compacts list
        // their one lens under the camera's own mount); for an
        // interchangeable mount it would pick an arbitrary lens (BUGS.md
        // Bug 8: a manual lens got a Meike 25 mm's profile).
        if (!ln && lenses[1])
            return false;
        lens = lenses[0];
        result.lens_name = std::string(lens->Maker) + " " + lens->Model;
        return true;
    }
};

// Initialise `modifier` for distortion + TCA; returns true if either is
// available.  lensfun 0.3 appends callbacks on every Initialize(), so each
// modifier must be initialised exactly once (a second call applies the
// corrections twice).  The scale only takes effect with LF_MODIFY_SCALE.
bool init_modifier(lfModifier& modifier, const lfLens* lens,
                   float focal_length, float aperture, float scale,
                   int wanted = kLensFlags)
{
    int flags = wanted;
    if (scale != 1.0f)
        flags |= LF_MODIFY_SCALE;
    int enabled = modifier.Initialize(
        lens, LF_PF_F32, focal_length, aperture,
        1000.0f,  // distance: far (doesn't affect distortion/TCA)
        scale,    // 1 = none, 0 = automatic
        LF_RECTILINEAR, flags, false);
    return (enabled & wanted) != 0;
}

} // anonymous namespace

LensCorrectionResult find_lens_profile(
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture)
{
    LensCorrectionResult result;
    LensMatch match;
    // No focal length (manual lens): no profile can apply.
    if (!(focal_length > 0.0f))
        return result;
    if (!match.find(cam_make, cam_model, lens_make, lens_model, result))
        return result;

    // Image size does not affect which corrections are available.
    lfModifier modifier(match.lens, match.camera->CropFactor, 3000, 2000);
    result.profile_found = init_modifier(modifier, match.lens, focal_length, aperture, 1.0f);
    return result;
}

LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& rgb,
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture, bool tca_only, const Progress& progress)
{
    LensCorrectionResult result;
    LensMatch match;
    if (!(focal_length > 0.0f))
        return result;
    if (!match.find(cam_make, cam_model, lens_make, lens_model, result))
        return result;

    const lfLens* lens = match.lens;
    const int wanted = tca_only ? LF_MODIFY_TCA : kLensFlags;
    const int W = rgb.width;
    const int H = rgb.height;

    // Auto scale (no black borders), from a modifier used only for that
    float scale = 1.0f;
    {
        lfModifier probe(lens, match.camera->CropFactor, W, H);
        if (!init_modifier(probe, lens, focal_length, aperture, 1.0f, wanted)) {
            // No corrections available for this lens/focal/aperture
            return result;
        }
        float s = tca_only ? 1.0f : probe.GetAutoScale(false);
        if (s > 0.0f)
            scale = s;
    }
    result.profile_found = true;

    lfModifier modifier(lens, match.camera->CropFactor, W, H);
    init_modifier(modifier, lens, focal_length, aperture, scale, wanted);

    // Source data (copy for reading while writing output)
    std::vector<float> src(rgb.data.begin(), rgb.data.end());

    // Process each row: get per-pixel subpixel coordinates, Lanczos-3 interpolate
    std::vector<float> coords(static_cast<size_t>(W) * 6);

    RowProgress rows(progress, H);
    #pragma omp parallel for schedule(dynamic, 16) firstprivate(coords)
    for (int y = 0; y < H; ++y) {
        if (rows.cancelled()) continue;
        // One pixel per call: over a whole row, lensfun 0.3 steps x in
        // float and drifts by up to ~0.35 px across a 16 MP frame.
        for (int x = 0; x < W; ++x) {
            alignas(16) float c[6];   // lensfun asks for 16-byte alignment
            modifier.ApplySubpixelGeometryDistortion(
                static_cast<float>(x), static_cast<float>(y), 1, 1, c);
            std::copy(c, c + 6, coords.data() + x * 6);
        }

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
                // Anti-ringing, as in the geometry warp: capture and
                // pixel sharpen run after this and would amplify it.
                out_rgb[ch] = clamp_to_footprint(val, src.data() + ch, W, 3,
                                                 W, H, ix0 + 2, iy0 + 2);
            }

            size_t idx = static_cast<size_t>(y) * W * 3 + x * 3;
            rgb.data[idx]     = out_rgb[0];
            rgb.data[idx + 1] = out_rgb[1];
            rgb.data[idx + 2] = out_rgb[2];
        }
        rows.row_done();
    }
    progress.check();

    return result;
}

#else // !HAS_LENSFUN

LensCorrectionResult find_lens_profile(
    const std::string& /*cam_make*/, const std::string& /*cam_model*/,
    const std::string& /*lens_make*/, const std::string& /*lens_model*/,
    float /*focal_length*/, float /*aperture*/)
{
    return LensCorrectionResult{};
}

LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& /*rgb*/,
    const std::string& /*cam_make*/, const std::string& /*cam_model*/,
    const std::string& /*lens_make*/, const std::string& /*lens_model*/,
    float /*focal_length*/, float /*aperture*/, bool /*tca_only*/, const Progress& /*progress*/)
{
    return LensCorrectionResult{};
}

#endif // HAS_LENSFUN

} // namespace raw_mono
