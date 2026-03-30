#pragma once

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/pipeline.h"

#include <string>

namespace raw_mono {

// Joint demosaic + denoise using a U-Net CNN (jddcnn).
// Returns DemosaicResult with rgb and mono populated.
// Returns empty result (rgb.data.empty()) if weights cannot be loaded
// or the CFA pattern is not RGGB.
DemosaicResult jddcnn_demosaic(const ProcessingBuffer& buf,
                               const std::string& weights_path);

} // namespace raw_mono
