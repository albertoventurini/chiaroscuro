#ifndef RAW_MONO_AMAZE_DESAT_H
#define RAW_MONO_AMAZE_DESAT_H

#include <cstdint>
#include <vector>

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// RGB intermediate from AMaZE demosaicing.
struct AmazeRgbImage {
    std::vector<uint16_t> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width = 0;
    int height = 0;
};

// Step 1: AMaZE demosaic only -- returns full RGB image.
// preserve_orientation: if true, set user_flip=0 (no EXIF rotation) so the
// output dimensions match the raw sensor dimensions.
// filter_weights: RGGB colour filter weights applied in Bayer domain via
// LibRaw callback (before demosaic). nullptr = no filter.
AmazeRgbImage amaze_demosaic(const char* raw_path,
                              bool preserve_orientation = false,
                              const float* filter_weights = nullptr);

// Step 2: Desaturate RGB to mono.
// channel_weights: {R, G, B} (3 elements), normalised internally so sum=1.
// nullptr = Rec.709 luminance weights.
MonoImage amaze_desaturate_rgb(const AmazeRgbImage& rgb,
                                const float* channel_weights = nullptr);

// Compute per-pixel colour gain from AMaZE RGB + filter weights.
// filter_weights: {R, G, B} (3 elements) -- normalised internally so sum=1.
// Returns gain vector: exactly 1.0 for neutral filter (all weights equal),
// varies for non-neutral.
std::vector<float> compute_colour_gain_map(
    const AmazeRgbImage& rgb,
    const float filter_weights[3],
    float epsilon = 1e-6f);

// Apply camera-to-sRGB colour matrix to native AMaZE RGB in-place.
// cam_xyz is the XYZ-to-Camera matrix (DNG ColorMatrix convention).
// After this call, rgb contains sRGB-linear values and Rec.709
// desaturation weights are correct.
void apply_camera_to_srgb(AmazeRgbImage& rgb, const float cam_xyz[4][3]);

// AMaZE demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses clean-room AMaZE operating on the in-memory buffer, so virtual
// colour filters applied in the Bayer domain are visible to the demosaicer.
AmazeRgbImage amaze_demosaic_native(const ProcessingBuffer& buf);

// AHD demosaic from ProcessingBuffer (no file re-read, no LibRaw).
// Uses native AHD operating on the in-memory buffer with CIELab homogeneity.
// cam_xyz is needed for CIELab conversion (may be nullptr for luma-only).
AmazeRgbImage ahd_demosaic_native(const ProcessingBuffer& buf,
                                   const float cam_xyz[4][3]);

// Conventional "best practice" baseline: AMaZE demosaic + Rec.709 desaturation.
// Convenience wrapper: amaze_demosaic() + amaze_desaturate_rgb().
//
// preserve_orientation: if true, set user_flip=0 (no EXIF rotation) so the
// output dimensions match the raw sensor dimensions.  Default false for
// backward compat with --fusion amaze standalone mode.
MonoImage amaze_desaturate(const char* raw_path,
                            bool preserve_orientation = false);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_DESAT_H
