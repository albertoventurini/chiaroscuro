#ifndef RAW_MONO_JPEG_WRITER_H
#define RAW_MONO_JPEG_WRITER_H

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

namespace raw_mono {

// Simple interleaved RGB image for split-tone export.
// Forward declaration — full definition in mask_composite.h.
struct RgbImage;

// ── JPEG output ─────────────────────────────────────────────────────────
// Convert float [0, 1] to uint8 [0, 255] and write grayscale JPEG.
// When split_tone is provided and active, writes RGB JPEG with colour tinting.
void write_jpeg(const char* path, const MonoImage& img, int quality = 92,
                const SplitToneParams* split_tone = nullptr,
                const Progress& progress = {});

// Write an interleaved float RGB image as JPEG.
void write_jpeg_rgb(const char* path, const RgbImage& img, int quality = 92,
                    const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_JPEG_WRITER_H
