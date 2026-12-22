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
    int   radius    = 0;       // guided filter radius on Oklab a/b (px); 0 = off (decided 2026-12-22: the blend fit handles edges and noise)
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

// ── Blend fit: edge treatment for a gain map ─────────────────────────────
//
// A per-pixel hue gain gets blended pixels wrong: a pixel that is half
// darkened sky and half brightened leaf has a greyish colour, gets almost no
// gain, and ends up brighter than both sides (a rim).  An optical filter
// instead gives the blend of the two filtered colours, so within a small
// window holding two colours the filtered luminance is a straight line in
// the unfiltered one: F = a·L + b.  The blend fit finds that line per
// window from the pixels' own outputs F = g·L, averages a and b over the
// overlapping windows, and returns the gain (a·L + b) / L.
//
// Where the window has too little contrast for a line, a is pulled towards
// the window's mean gain mean(F) / mean(L), not towards 0 as in a plain
// guided filter: an area of one gain keeps exactly that gain, texture
// included.  ε is relative to the window's mean luminance squared, so the
// result does not depend on exposure.
//
// a and b are smooth, so they are fitted on a grid `subsample` times
// coarser and interpolated back (He & Sun 2015, "Fast guided filter");
// the result still uses each pixel's own luminance, so edges stay sharp.
//
// Where three or more colours share a window the line does not fit, so the
// result is clamped to the range of gains in the window.

//
// Robust second pass: the blended edge pixels themselves sit off the line
// (that is the error being fixed) and pull it, which lifts the line for
// the pure pixels nearby and leaves a soft halo.  So the line is fitted
// again with each pixel weighted by how well it agrees with the first fit,
// w = 1 / (1 + (r / τ)²), with r the pixel's residual and τ a fraction of
// its fitted luminance.

struct BlendFitParams {
    int   radius       = 8;      // window radius (full-resolution px)
    float epsilon      = 1e-3f;  // relative regularisation
    int   subsample    = 4;      // grid step for the line fits (1 = exact)
    bool  robust       = true;   // residual-weighted refits
    int   robust_iterations = 3; // number of refits
    float robust_scale = 0.1f;   // τ as a fraction of the fitted luminance
};

// The parts that depend only on the luminance, computed once per source.
struct BlendFitGuide {
    int width = 0, height = 0;    // full resolution
    int lw = 0, lh = 0, step = 1, lradius = 0;   // coarse grid
    float scale = 1.0f;           // luminance scale (1 / peak)
    std::vector<float> lum;       // full-res luminance, scaled to max 1
    std::vector<float> mean, var; // coarse: window mean and variance of lum
    bool empty() const { return lum.empty(); }
};

BlendFitGuide blend_fit_guide(const float* lum, int width, int height,
                              const BlendFitParams& p = {});

// Replaces gain (width·height) with the blend-fitted gain, kept within the
// range of gains present in the pixel's window (a blend's gain is a
// weighted mean of its components' gains).
void blend_fit_gain(const BlendFitGuide& guide, std::vector<float>& gain,
                    const BlendFitParams& p = {});

// Per-pixel weight of one band, w_b(h)·s, for the affected-area overlay.
std::vector<float> hue_band_weight_map(const HueField& f, int band);

} // namespace raw_mono

#endif // RAW_MONO_HUE_MIXER_H
