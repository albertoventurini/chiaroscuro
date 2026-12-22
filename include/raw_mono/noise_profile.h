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
    std::string path;     // database file that was read
};

// Locate noiseprofiles.json:
//   1. $DARKTABLE_NOISEPROFILES, if set and readable
//   2. the bundled copy, installed: <prefix>/share/chiaroscuro/noiseprofiles.json
//   3. the bundled copy in the source tree:
//      third_party/darktable/noiseprofiles.json (development builds)
// The bundled database is darktable's, pinned to one release (see
// third_party/darktable/README.md).  A system darktable is deliberately not
// consulted, so results don't change with whatever darktable is installed.
// Returns an empty string if none is readable.
std::string find_noiseprofiles_path();

// Look up a noise profile for the given camera and ISO.
//
// Matching:
//   - Maker: case-insensitive prefix match (either direction — "Olympus"
//     matches "OLYMPUS CORPORATION" and vice versa).
//   - Model: case-insensitive exact match.
//   - ISO: linearly interpolate (a, b) between the two nearest profiles;
//     clamp at the range boundaries.
//
// json_path == nullptr: use find_noiseprofiles_path().
// If json_path is non-null, only that path is tried.
NoiseProfileResult match_noise_profile(
    const std::string& maker, const std::string& model,
    float target_iso, const char* json_path = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_NOISE_PROFILE_H
