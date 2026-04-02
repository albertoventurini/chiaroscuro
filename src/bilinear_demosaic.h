#pragma once

#include "raw_mono/demosaic_common.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// Fast bilinear CFA demosaic for progressive preview.
// Produces both RGB (for colour filter gain map) and mono (Rec.709 desaturation).
// Quality is low (no edge direction, no colour-difference refinement) but speed
// is near-instant (~20-40 ms for 16 Mpix).
DemosaicResult bilinear_demosaic(const ProcessingBuffer& buf);

} // namespace raw_mono
