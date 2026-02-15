#ifndef RAW_MONO_AUTO_EXPOSURE_H
#define RAW_MONO_AUTO_EXPOSURE_H

#include "raw_mono/bayer_to_mono.h"  // MonoImage

namespace raw_mono {

struct AutoExposure {
    float exposure_ev = 0.0f;   // Exposure compensation in EV (>=0)
    float gain        = 1.0f;   // Linear gain (2^exposure_ev, >=1.0)
    float black_point = 0.0f;   // Display black for tone curve [0,1]
    float contrast    = 0.0f;   // Scene-adapted contrast [-0.5, +0.5]
    float scene_dr    = 0.0f;   // Measured scene dynamic range (stops)

    // Zone placements: scene-referred pixel values that land on each zone
    // after gain + tone curve. Diagnostic for now; future zone UI controls.
    // Subset of the 11-zone scale covering the photographically useful range.
    // Additional zones (0, I, IV, VI, IX, X) can be added trivially later
    // if needed (zone_n = zone_v * 2^(n - 5)).
    float zone_ii     = 0.0f;   // 3 stops below mid-gray (deep shadow detail)
    float zone_iii    = 0.0f;   // 2 stops below mid-gray (shadow detail)
    float zone_v      = 0.0f;   // middle gray (anchor: geometric mean)
    float zone_vii    = 0.0f;   // 2 stops above mid-gray (highlight detail)
    float zone_viii   = 0.0f;   // 3 stops above mid-gray (bright highlights)
};

// Analyse image histogram and compute auto-exposure parameters.
AutoExposure compute_auto_exposure(const MonoImage& img);

// Apply exposure gain to scene-referred image data.
// Multiplies all pixels by gain, clamps to [0, white_level].
// No-op when gain == 1.0.
void apply_exposure(MonoImage& img, float gain);

} // namespace raw_mono

#endif // RAW_MONO_AUTO_EXPOSURE_H
