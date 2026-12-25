#ifndef RAW_MONO_HUE_MIXER_H
#define RAW_MONO_HUE_MIXER_H

// Hue mixer: per-hue-band brightness for the colour → grey conversion.
//
// Each pixel's hue h and colour strength s are measured once, in linear sRGB
// (white-balanced RGB through the camera matrix): h is the hexagonal hue
// (as in HSV, but on linear light) and
//
//   s = (max − min) / (R + G + B) / kHueStrengthRef
//
// The mixer then gives each pixel
//
//   gain = 2^( s · Σ_b w_b(h) · ev_b )
//
// where w_b are wide, overlapping windows around the band centres.
//
// Under an optical filter, an edge pixel (a blend of two colours) comes out
// as the same blend of the two filtered colours.  A hue mixer can only come
// close to that, and three choices matter:
//   - s rises in proportion from grey and does not level off.  A ramp that
//     gives the full effect to any clearly coloured pixel acts as a switch:
//     blends fall off it and draw outlines.
//   - h and s are read in linear light, where blending is a straight line,
//     not in a perceptual space.
//   - the windows are wide: red against blue blends through purple, and a
//     narrow blue band would let go there and ring red objects on blue sky.
// No edge treatment is needed; greys never move.  See doc/TASK_HUE_MIXER.md.
//
// The colour is read from a slightly blurred copy, which takes about 30 % off
// the noise; more blur lets a bright object lighten the darkened sky beside
// it.  The luminance the gain multiplies stays sharp.
//
// The gain multiplies the colour filter's gain map; it is independent of
// the filter's choice and strength.

#include "raw_mono/progress.h"
#include <cstdint>
#include <string_view>
#include <vector>

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

constexpr int kHueBands = 8;

struct HueBand {
    std::string_view name;    // CLI and sidecar name
    std::string_view label;   // UI label
    float centre_deg;         // hexagonal hue of the swatch in linear sRGB
    float swatch[3];          // display sRGB (gamma-encoded) for the UI
};

// Red, orange, yellow, green, aqua, blue, purple, magenta; centres
// increasing, all in [0, 360).
extern const HueBand hue_bands[kHueBands];

// Band index by name, or -1.
int find_hue_band(std::string_view name);

struct HueMixParams {
    float ev[kHueBands] = {};

    bool is_zero() const {
        for (float e : ev)
            if (e != 0.0f) return false;
        return true;
    }
    friend bool operator==(const HueMixParams& a, const HueMixParams& b) {
        for (int i = 0; i < kHueBands; ++i)
            if (a.ev[i] != b.ev[i]) return false;
        return true;
    }
    friend bool operator!=(const HueMixParams& a, const HueMixParams& b) {
        return !(a == b);
    }
};

constexpr float kHueMixMaxEv = 3.0f;

// Colour strength (max − min) / (R + G + B) that gets exactly the slider's
// EV.  Deep blue sky is about 0.4–0.6, pale sky 0.2, a pure primary 1.
constexpr float kHueStrengthRef = 0.5f;

// Band weights at a hue (degrees, any value; wrapped).  Each band's weight
// peaks at 1 near its centre.  Neighbouring bands overlap, so moving two of
// them the same way adds up in between.
void hue_band_weights(float hue_deg, float w[kHueBands]);

struct HueFieldParams {
    float blur_sigma = 0.8f;    // blur of the linear colour (px); 0 = off
};

// Per-pixel hue in 1/65536 turns and (max − min) / (R + G + B), 0..1, in
// 1/65535.
struct HueField {
    int width = 0, height = 0;
    std::vector<uint16_t> hue;
    std::vector<uint16_t> weight;
    bool empty() const { return hue.empty(); }
};

// rgb_to_srgb: white-balanced source RGB → linear sRGB (identity when the
// source is already sRGB).  nullptr = identity.
HueField compute_hue_field(const DemosaicRgbImage& rgb,
                           const float rgb_to_srgb[3][3],
                           const HueFieldParams& p = {},
                           const Progress& progress = {});

// Hue and s (0..1/kHueStrengthRef) of one pixel of the field (for the targeted adjust tool).
void hue_field_at(const HueField& f, int x, int y,
                  float& hue_deg, float& s);

// Lookup table over the quantised hue: Σ_b w_b(h)·ev_b, 65536 entries.
std::vector<float> hue_mix_lut(const HueMixParams& mix);

// Per-pixel mixer gain 2^(s·lut[h]).  Empty when mix is all zero.
std::vector<float> compute_hue_mix_gain(const HueField& f,
                                        const HueMixParams& mix);

// Per-pixel weight of one band, w_b(h)·s, for the affected-area overlay.
std::vector<float> hue_band_weight_map(const HueField& f, int band);

} // namespace raw_mono

#endif // RAW_MONO_HUE_MIXER_H
