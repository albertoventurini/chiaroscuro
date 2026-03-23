#ifndef RAW_MONO_BAYER_TO_MONO_H
#define RAW_MONO_BAYER_TO_MONO_H

#include <cstdint>
#include <vector>

#include "raw_mono/noise_profile.h"
#include "raw_mono/pipeline.h"

namespace raw_mono {

// Output of the Bayer-to-mono conversion: a single-channel monochrome image.
struct MonoImage {
    std::vector<float> data;   // [row * width + col]
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;
};

// RGB intermediate from demosaicing (LibRaw or native).
struct DemosaicRgbImage {
    std::vector<float> data;  // RGB interleaved: [i*3+0]=R, [i*3+1]=G, [i*3+2]=B
    int width = 0;
    int height = 0;
    float white_level = 65535.0f;
};

// Combined result from any fusion/demosaic function.
struct DemosaicResult {
    MonoImage mono;
    DemosaicRgbImage rgb;
    bool has_rgb() const { return !rgb.data.empty(); }
};

// ── Stage 7: Bayer-to-mono direct readout ────────────────────────────────
// Convert a gain-normalised, filter-weighted Bayer mosaic into a single-
// channel monochrome image at full sensor resolution.  Each Bayer pixel
// is copied as-is as a luminance sample (direct readout).  Used internally
// as a baseline by other fusion modes.
DemosaicResult bayer_to_mono(const ProcessingBuffer& buf);

// Noise-aware threshold parameters used by hybrid_wavelet, native, etc.
struct NoiseAwareParams {
    NoiseCoeffs coeffs;              // from match_noise_profile()
    float raw_white_level = 0.0f;   // buf.white_level BEFORE WB/filter gains
    float eff_gain[4] = {1,1,1,1};  // wb_gain[ch] * filter_weight[ch]
    float sigma_factor = 3.0f;      // threshold = sigma_factor * noise_sigma
};

// Crop a DemosaicResult (mono + RGB) to a sub-region.
DemosaicResult crop_demosaic_result(const DemosaicResult& src,
                                    int x, int y, int w, int h);

} // namespace raw_mono

#endif // RAW_MONO_BAYER_TO_MONO_H
