#ifndef RAW_MONO_AUTO_RADIUS_H
#define RAW_MONO_AUTO_RADIUS_H

namespace raw_mono {

struct ProcessingBuffer;

// Radius used when none could be measured (e.g. TIFF input).
constexpr float AUTO_RADIUS_FALLBACK = 0.5f;

// Estimate optimal RL deconvolution sigma from raw Bayer CFA data.
// Analyses green-channel pixel ratios in the centre 60% of the image.
// Must be called BEFORE bayer-to-mono fusion (needs CFA structure).
// Returns estimated sigma clamped to [0.3, 1.5]. Returns 0.5 on failure.
float estimate_psf_sigma(const ProcessingBuffer& buf);

} // namespace raw_mono

#endif // RAW_MONO_AUTO_RADIUS_H
