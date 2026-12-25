#ifndef RAW_MONO_DEHAZE_H
#define RAW_MONO_DEHAZE_H

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Remove atmospheric haze from an RGB image using the Dark Channel Prior
// (He et al. 2009).  Modifies the image in-place.
//
// strength: amount of haze removal, 0.0 (off) to 1.0 (full).
// distance: depth limit — controls how aggressively far-away (heavily hazed)
//           regions are dehazed.  0.0 = conservative, 1.0 = maximum depth.
void dehaze_rgb(DemosaicRgbImage& img, float strength, float distance = 0.2f,
                const Progress& progress = {});

} // namespace raw_mono

#endif // RAW_MONO_DEHAZE_H
