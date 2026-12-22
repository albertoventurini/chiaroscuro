#ifndef RAW_MONO_COLOUR_FILTER_H
#define RAW_MONO_COLOUR_FILTER_H

#include <vector>

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Compute per-pixel colour gain from demosaiced RGB + filter weights.
// filter_weights: {R, G, B} (3 elements) -- normalised internally so sum=1.
// Returns gain vector: exactly 1.0 for neutral filter (all weights equal),
// varies for non-neutral.
std::vector<float> compute_colour_gain_map(
    const DemosaicRgbImage& rgb,
    const float filter_weights[3],
    const float* channel_brightness = nullptr,
    float /*unused_legacy_param*/ = 0.0f,
    float epsilon = 1e-6f);

// Apply strength exponent to a gain map: gain[i] = pow(gain[i], strength).
// No-op if strength == 1.0. Strength 0.0 resets all gains to 1.0.
void apply_gain_strength(std::vector<float>& gain, float strength);

// Asymmetric soft ceiling on the *final* (post-strength) gain map. Gains <= 1
// (darkening) are passed through unchanged; gains > 1 are smoothly compressed
// via Reinhard so the result asymptotically approaches `ceiling`. Apply this
// AFTER apply_gain_strength so the cap reflects the user's filter strength.
// No-op if ceiling <= 1.0.
void apply_gain_ceiling(std::vector<float>& gain, float ceiling);

// The gain a pixel actually receives: the filter's gain^strength times the
// hue mixer's gain (mix, 1 when the mixer is off), then the soft ceiling.
// The ceiling is applied last, so neither strength nor the mixer can push
// brightening past the cap.
float shaped_gain(float gain, float strength, float ceiling, float mix = 1.0f);

// out = clamp(in * shaped_gain(gain, strength, ceiling, mix), 0, white_level).
// gain is a strength-1 map from compute_colour_gain_map(), mix a map from
// compute_hue_mix_gain(); either may be empty (= 1 everywhere).  out may
// be in.
void apply_gain_map(MonoImage& out, const MonoImage& in,
                    const std::vector<float>& gain,
                    float strength, float ceiling,
                    const std::vector<float>& mix = {});

// Apply a colour filter to a MonoImage via direct (unsmoothed) gain map.
// Computes the per-pixel ratio (filtered / neutral luminance) from demosaiced
// RGB, applies strength exponent, then multiplies. No guided filter, no
// spatial smoothing — relies on the input RGB being pixel-accurate.
// No-op if filter_weights are neutral (all equal) or strength is 0.
void apply_direct_gain_map(MonoImage& mono, const DemosaicRgbImage& rgb,
                           const float filter_weights[3],
                           float strength = 1.0f,
                           const float* channel_brightness = nullptr,
                           float gain_ceiling = 0.0f);

} // namespace raw_mono

#endif // RAW_MONO_COLOUR_FILTER_H
