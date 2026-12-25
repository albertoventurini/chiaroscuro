#ifndef RAW_MONO_SHAKE_H
#define RAW_MONO_SHAKE_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/progress.h"

#include <array>
#include <cstdint>
#include <vector>

namespace raw_mono {

// Camera-shake removal on linear mono data.
//
// While the shutter is open the camera rotates by small angles (yaw, pitch,
// roll), each a low-order polynomial of time: hand tremor has little energy
// above ~10 Hz, so a short exposure sees a smooth path.  With the focal length
// this gives the blur at every point of the frame from six numbers.
//
// find_shake() measures them from the photo's own edges; remove_shake()
// deconvolves with the result.  No trained model is involved.  Subject motion
// is not handled.  Prototype and measurements: DEVLOG 2026-12-24.

constexpr int kShakeOrder = 2;                  // linear and quadratic in time
constexpr int kShakeParams = 3 * kShakeOrder;
constexpr int kShakeSteps = 33;                 // samples along the exposure

// Path uncertainty in px rms: measured on photos with known shake
// (0.1-0.4 px) and against point lights in a real one (0.2-0.3 px).
constexpr float kShakePathSigma = 0.3f;

struct ShakePath {
    bool  found = false;
    // Yaw and pitch in px of shift at the centre, roll in px at the corner;
    // a linear and a quadratic Legendre coefficient each.
    std::array<double, kShakeParams> c{};
    int   width = 0, height = 0;                // frame it was measured on
    double focal_px = 0.0;

    // Displacement over the exposure at frame position (x, y), in px.
    void at(double x, double y, double dx[kShakeSteps], double dy[kShakeSteps]) const;
};

// Rms length of the path along its main direction in excess of the one
// across it, over the frame.  A round squiggle is lens softness, not shake.
double directional_size(const ShakePath& p);

// The path of the camera, or found = false when the photo shows no shake.
// clipped: 1 where a pixel is not to be trusted (may be empty).
// focal_px: focal length in pixels; <= 0 assumes a normal lens.
ShakePath find_shake(const MonoImage& img, const std::vector<uint8_t>& clipped,
                     double focal_px, const Progress& progress = {},
                     bool verbose = false);

// The photo without shake and, apart from it, the noise that this took out.
// Both are empty when there is nothing to undo.  Kept apart so that strength
// and grain can change without solving again.
struct ShakeRemoval {
    MonoImage sharp;
    std::vector<float> grain;
};

ShakeRemoval remove_shake(const MonoImage& img, const ShakePath& path,
                          const std::vector<uint8_t>& clipped,
                          const Progress& progress = {});

// The photo with the removal applied.  strength: 0 = as shot, 1 = full.
// grain: share of the removed noise to put back; without any, a restored
// photo looks smoother than the camera's own noise makes one expect.
MonoImage apply_shake_removal(const MonoImage& img, const ShakeRemoval& removal,
                              float strength, float grain);

// 1 where any channel is at or near its clipping level, grown by the reach of
// the demosaic (4 px).
std::vector<uint8_t> shake_clip_mask(const float* data, int channels, int width,
                                     int height, const float* clip_level);

} // namespace raw_mono

#endif // RAW_MONO_SHAKE_H
