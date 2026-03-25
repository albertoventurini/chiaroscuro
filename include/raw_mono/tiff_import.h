#ifndef RAW_MONO_TIFF_IMPORT_H
#define RAW_MONO_TIFF_IMPORT_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/raw_image.h"

namespace raw_mono {

// Detect input file type from extension (case-insensitive).
enum class InputFileType { raw, tiff, unknown };
InputFileType detect_input_type(const char* path);

// Result from loading a TIFF file.  The demosaic field contains the RGB
// intermediate (for colour TIFFs) or grayscale-only mono (for 1-channel).
struct TiffImportResult {
    DemosaicResult demosaic;     // mono + rgb (rgb empty for grayscale)
    RawImageMetadata metadata;   // EXIF extracted from TIFF
};

// Read a TIFF file (8/16-bit uint or 32-bit float, RGB or grayscale,
// stripped or tiled).  Produces a DemosaicResult ready for the post-fusion
// pipeline.  Throws std::runtime_error on failure.
TiffImportResult load_tiff(const char* path);

} // namespace raw_mono

#endif // RAW_MONO_TIFF_IMPORT_H
