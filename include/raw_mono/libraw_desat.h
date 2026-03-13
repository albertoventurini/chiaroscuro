#ifndef RAW_MONO_LIBRAW_DESAT_H
#define RAW_MONO_LIBRAW_DESAT_H

#include "raw_mono/demosaic_common.h"

namespace raw_mono {

// Demosaic via LibRaw -- returns mono + full RGB image.
// preserve_orientation: if true, set user_flip=0 (no EXIF rotation) so the
// output dimensions match the raw sensor dimensions.
DemosaicResult libraw_demosaic(const char* raw_path,
                               bool preserve_orientation = false);

} // namespace raw_mono

#endif // RAW_MONO_LIBRAW_DESAT_H
