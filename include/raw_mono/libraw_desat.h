#ifndef RAW_MONO_LIBRAW_DESAT_H
#define RAW_MONO_LIBRAW_DESAT_H

#include "raw_mono/demosaic_common.h"

namespace raw_mono {

// Demosaic via LibRaw -- returns full RGB image.
// preserve_orientation: if true, set user_flip=0 (no EXIF rotation) so the
// output dimensions match the raw sensor dimensions.
DemosaicRgbImage libraw_demosaic(const char* raw_path,
                                 bool preserve_orientation = false);

// Convenience wrapper: libraw_demosaic() + desaturate_rgb().
//
// preserve_orientation: if true, set user_flip=0 (no EXIF rotation) so the
// output dimensions match the raw sensor dimensions.  Default false for
// backward compat with --fusion libraw standalone mode.
MonoImage libraw_desaturate(const char* raw_path,
                            bool preserve_orientation = false);

} // namespace raw_mono

#endif // RAW_MONO_LIBRAW_DESAT_H
