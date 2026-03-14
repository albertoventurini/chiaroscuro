#ifndef RAW_MONO_LIBRAW_DESAT_H
#define RAW_MONO_LIBRAW_DESAT_H

#include "raw_mono/demosaic_common.h"

namespace raw_mono {

// Demosaic via LibRaw -- returns mono + full RGB image.
// Pixels are in raw sensor order (no EXIF rotation) by default, matching
// the ProcessingBuffer layout used by all other fusion modes.
DemosaicResult libraw_demosaic(const char* raw_path,
                               bool preserve_orientation = true);

} // namespace raw_mono

#endif // RAW_MONO_LIBRAW_DESAT_H
