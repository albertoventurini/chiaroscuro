#ifndef RAW_MONO_LENS_CORRECTION_H
#define RAW_MONO_LENS_CORRECTION_H

#include "raw_mono/progress.h"
#include "raw_mono/demosaic_common.h"

#include <string>

namespace raw_mono {

struct LensCorrectionResult {
    bool profile_found = false;
    std::string camera_name;
    std::string lens_name;
};

// Look up a LensFun profile with distortion or TCA data for this camera/lens
// at the given focal length and aperture, without touching any pixels.
// `profile_found` is true exactly when apply_lens_correction() would correct.
// Always returns profile_found = false when compiled without HAS_LENSFUN.
LensCorrectionResult find_lens_profile(
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture);

// Apply profiled lens correction (distortion + TCA) to a demosaiced RGB image.
// Modifies `rgb` in-place. Returns info about the matched profile.
// tca_only: correct only TCA, with no scaling (used to measure TCA
// correction on its own, doc/TASK_AUTO_CA.md).
// No-op when compiled without HAS_LENSFUN.
LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& rgb,
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture, bool tca_only = false,
    const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_LENS_CORRECTION_H
