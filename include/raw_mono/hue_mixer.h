#ifndef RAW_MONO_HUE_MIXER_H
#define RAW_MONO_HUE_MIXER_H

// Hue mixer: per-hue-band brightness for the colour → grey conversion.
//
// Each pixel's hue and relative chroma are measured once, in Oklab, from
// the white-balanced RGB taken to linear sRGB through the camera matrix,
// after an edge-aware smoothing of the a/b channels (the hue field).  The
// mixer then gives each pixel
//
//   gain = 2^( s · Σ_b w_b(h) · ev_b )
//
// where w_b are raised-cosine windows between neighbouring band centres
// (they sum to 1 at every hue) and s ramps from 0 for neutral pixels to 1
// for clearly coloured ones, so greys never move.  The gain multiplies the
// colour filter's gain map; it is independent of the filter's choice and
// strength.  See doc/TASK_HUE_MIXER.md.

#include <cstdint>
#include <string_view>
#include <vector>

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

constexpr int kHueBands = 8;

struct HueBand {
    std::string_view name;    // CLI and sidecar name
    std::string_view label;   // UI label
    float centre_deg;         // Oklab hue of the reference colour
    float swatch[3];          // display sRGB (gamma-encoded) for the UI
};

// Red, orange, yellow, green, aqua, blue, purple, magenta.  The centres are
// the Oklab hues of the sRGB colours (1,0,0), (1,.5,0), (1,1,0), (0,1,0),
// (0,1,1), (0,0,1), (.5,0,1) and (1,0,1); increasing, all in [0, 360).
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

constexpr float kHueMixMaxEv = 2.0f;

// Band weights at a hue (degrees, any value; wrapped).  Sum to 1; at most
// two are non-zero.
void hue_band_weights(float hue_deg, float w[kHueBands]);

// How the hue field is measured.  Defaults set by the 2026-12 experiments
// (DEVLOG).
struct HueFieldParams {
    int   radius    = 4;       // guided filter radius on Oklab a/b (px); 0 = off
    float epsilon   = 1e-3f;   // guided filter ε, on the Oklab L scale (0..1)
    float chroma_lo = 0.02f;   // relative chroma C/L where s starts rising
    float chroma_hi = 0.08f;   // C/L where s reaches 1
};

// Per-pixel hue and chroma weight, quantised: hue in 1/65536 turns,
// s in 1/65535.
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
                           const HueFieldParams& p = {});

// Hue and s of one pixel of the field (for the targeted adjust tool).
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
