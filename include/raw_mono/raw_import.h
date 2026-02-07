#ifndef RAW_MONO_RAW_IMPORT_H
#define RAW_MONO_RAW_IMPORT_H

#include "raw_image.h"

namespace raw_mono {

// Load a camera RAW file via LibRaw.
// Returns a RawImage containing the active-area Bayer pixel data and
// all metadata needed by the processing pipeline.
// Throws std::runtime_error on failure.
RawImage load_raw(const char* path);

} // namespace raw_mono

#endif // RAW_MONO_RAW_IMPORT_H
