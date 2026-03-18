#ifndef RAW_MONO_LENS_CORRECTION_H
#define RAW_MONO_LENS_CORRECTION_H

#include "raw_mono/demosaic_common.h"

#include <string>

namespace raw_mono {

struct LensCorrectionResult {
    bool profile_found = false;
    std::string camera_name;
    std::string lens_name;
};

// Apply profiled lens correction (distortion + TCA) to a demosaiced RGB image.
// Modifies `rgb` in-place. Returns info about the matched profile.
// No-op when compiled without HAS_LENSFUN.
LensCorrectionResult apply_lens_correction(
    DemosaicRgbImage& rgb,
    const std::string& cam_make, const std::string& cam_model,
    const std::string& lens_make, const std::string& lens_model,
    float focal_length, float aperture);

} // namespace raw_mono

#endif // RAW_MONO_LENS_CORRECTION_H
