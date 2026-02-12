#ifndef RAW_MONO_AMAZE_DESAT_H
#define RAW_MONO_AMAZE_DESAT_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Conventional "best practice" baseline: AMaZE demosaic → Rec.709 desaturation.
// Takes the raw file path (not a RawImage) because it needs its own LibRaw
// instance to perform full RGB demosaicing — our load_raw() only unpacks
// raw Bayer data without demosaicing.
MonoImage amaze_desaturate(const char* raw_path);

} // namespace raw_mono

#endif // RAW_MONO_AMAZE_DESAT_H
