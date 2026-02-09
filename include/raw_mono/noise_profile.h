#ifndef RAW_MONO_NOISE_PROFILE_H
#define RAW_MONO_NOISE_PROFILE_H

#include <array>
#include <string>

namespace raw_mono {

// Per-channel Poisson-Gaussian noise coefficients from darktable's noiseprofiles.json.
// Noise model: variance(x) = a[ch] * x + b[ch]
// where x is the signal level normalised to [0,1] (linear, after black subtraction,
// before any WB gain).  Channels: 0=R, 1=G, 2=B.
struct NoiseCoeffs {
    std::array<double, 3> a = {};  // shot noise coefficient per R/G/B
    std::array<double, 3> b = {};  // read noise coefficient per R/G/B
};

// Result of a noise profile lookup.
struct NoiseProfileResult {
    bool found = false;
    NoiseCoeffs coeffs;   // interpolated for the target ISO
    std::string maker;    // matched maker string from the database
    std::string model;    // matched model string from the database
    float iso_lo = 0.0f;  // bracketing ISO (lower)
    float iso_hi = 0.0f;  // bracketing ISO (upper)
};

// Look up a noise profile for the given camera and ISO.
//
// Matching:
//   - Maker: case-insensitive prefix match (either direction — "Olympus"
//     matches "OLYMPUS CORPORATION" and vice versa).
//   - Model: case-insensitive exact match.
//   - ISO: linearly interpolate (a, b) between the two nearest profiles;
//     clamp at the range boundaries.
//
// Path discovery (json_path == nullptr):
//   1. $DARKTABLE_NOISEPROFILES env var
//   2. /usr/share/darktable/noiseprofiles.json
//   3. /usr/local/share/darktable/noiseprofiles.json
//   4. $HOME/.config/darktable/noiseprofiles.json
//
// If json_path is non-null, only that path is tried.
NoiseProfileResult match_noise_profile(
    const std::string& maker, const std::string& model,
    float target_iso, const char* json_path = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_NOISE_PROFILE_H
