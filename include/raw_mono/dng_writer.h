#ifndef RAW_MONO_DNG_WRITER_H
#define RAW_MONO_DNG_WRITER_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/raw_image.h"

namespace raw_mono {

enum class ClipMode {
    clamp,   // Hard-clip pixels exceeding white level (default)
    scale    // Scale entire image so max pixel -> max output value
};

// Write a monochrome Linear DNG file.
//
// Converts the float MonoImage to integer and writes a valid DNG with
// IFD0 (thumbnail + DNG identification) and SubIFD (main image).
// Basic TIFF metadata (make, model, orientation, datetime) is written
// from the source RawImage; full EXIF copy requires a separate step
// via exiv2.
//
// clip:               How to handle values exceeding white_level.
// output_bits:        Output bit depth (16 or 8).
// baseline_exposure:  DNG BaselineExposure tag (EV).  Tells readers how
//                     much exposure compensation to apply.
//
// Throws std::runtime_error on failure.
void write_dng(const char* path,
               const MonoImage& mono,
               const RawImage& raw,
               ClipMode clip = ClipMode::clamp,
               int output_bits = 16,
               float baseline_exposure = 0.0f);

} // namespace raw_mono

#endif // RAW_MONO_DNG_WRITER_H
