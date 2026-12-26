#ifndef RAW_MONO_ZONES_H
#define RAW_MONO_ZONES_H

#include <algorithm>
#include <cmath>

// The one definition of the zones, and of Shadows, Darks, Lights and
// Highlights.  Twin for the shaders: src/shaders/zones.glsl.
//
// Zones are even steps of lightness in the finished photo: zone n is
// CIE L* = 10n, from 0 (black) to X (white).  L* is used because it is made to
// be even to the eye, so a zone is as wide a step in the shadows as in the
// lights.  Zones are continuous: 4.5 is half way between IV and V.
//
// These are zones of the photo, not of the scene.  Exposure zones (one stop
// each, as a light meter counts them; auto_exposure.h) are a different scale:
// the tone curve decides which exposure ends up in which zone of the photo.

namespace raw_mono {

inline constexpr int NUM_ZONES = 11;
inline constexpr const char* zone_names[NUM_ZONES] = {
    "0", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"
};

// ── Conversions ─────────────────────────────────────────────────────────
// Linear values are luminance relative to display white, "sRGB" values the
// same after sRGB encoding.  Both run from 0 to 1; inputs are clamped, since a
// finished photo has nothing beyond black and white.

inline float srgb_from_linear(float y)
{
    y = std::clamp(y, 0.0f, 1.0f);
    return y <= 0.0031308f ? 12.92f * y
                           : 1.055f * std::pow(y, 1.0f / 2.4f) - 0.055f;
}

inline float linear_from_srgb(float v)
{
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.04045f ? v / 12.92f
                         : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// CIE 1976 L*, 0 to 100, with the exact constants (216/24389 and 24389/27).
inline float lstar_from_linear(float y)
{
    y = std::clamp(y, 0.0f, 1.0f);
    return y <= 216.0f / 24389.0f ? y * (24389.0f / 27.0f)
                                  : 116.0f * std::cbrt(y) - 16.0f;
}

inline float linear_from_lstar(float l)
{
    l = std::clamp(l, 0.0f, 100.0f);
    if (l <= 8.0f) return l * (27.0f / 24389.0f);
    const float f = (l + 16.0f) / 116.0f;
    return f * f * f;
}

inline float zone_from_lstar(float l)     { return l * 0.1f; }
inline float lstar_from_zone(float zone)  { return zone * 10.0f; }
inline float zone_from_linear(float y)    { return zone_from_lstar(lstar_from_linear(y)); }
inline float linear_from_zone(float zone) { return linear_from_lstar(lstar_from_zone(zone)); }
inline float zone_from_srgb(float v)      { return zone_from_linear(linear_from_srgb(v)); }
inline float srgb_from_zone(float zone)   { return srgb_from_linear(linear_from_zone(zone)); }

// ── Groups ──────────────────────────────────────────────────────────────

inline constexpr int NUM_ZONE_GROUPS = 4;
inline constexpr const char* zone_group_names[NUM_ZONE_GROUPS] = {
    "Shadows", "Darks", "Lights", "Highlights"
};

// First and last zone of each group.  Zone V belongs to none: it is the
// crossover between Darks and Lights.
struct ZoneRange { int first, last; };
inline constexpr ZoneRange zone_group_ranges[NUM_ZONE_GROUPS] = {
    {0, 2}, {3, 4}, {6, 7}, {8, 10}
};

// Zone where a group acts alone.  Shadows also do so from there down to black,
// Highlights up to white.  Two neighbours are equal half way: at 2.5, 5 and
// 7.5, the edges of the ranges above and the quarters of the lightness scale.
inline constexpr float zone_group_centres[NUM_ZONE_GROUPS] = {
    1.0f, 4.0f, 6.0f, 9.0f
};

// How strongly each group acts at a tone.  Between two centres one group fades
// out as the next fades in, so the weights add up to 1 at every tone: the same
// setting in all four groups is the same as that setting everywhere.  The fade
// is a raised cosine: its slope is 0 at both ends, so no band shows where it
// starts.
//
// Use these for anything that treats tones rather than moves them (Structure,
// Fine Details, Local Contrast, Color Tint).  Shadows and Highlights reach
// black and white in full: texture and colour there belong to the group like
// any other, and an effect that faded out would leave the deepest shadows
// untouched by the slider named after them.
inline void zone_group_weights(float zone, float w[NUM_ZONE_GROUPS])
{
    constexpr float pi = 3.14159265358979f;
    float in = 1.0f;  // how far this group has faded in
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g) {
        float next = 0.0f;
        if (g + 1 < NUM_ZONE_GROUPS) {
            const float t = (zone - zone_group_centres[g])
                          / (zone_group_centres[g + 1] - zone_group_centres[g]);
            next = 0.5f - 0.5f * std::cos(pi * std::clamp(t, 0.0f, 1.0f));
        }
        w[g] = in - next;
        in = next;
    }
}

// How much of a group's move each tone follows, for controls that make tones
// lighter or darker.  The same weights, but fading out over the last two zones
// at each end, so that black stays black and white stays white: moving those
// would only turn them grey, and setting the ends of the scale is the job of
// other controls.
//
// The fade is a cubic through 0 at the end, 0.6 one zone in and 1 (level) two
// zones in.  The 0.6 is a judgement call.  What matters is that the slope
// stays below 1: a group moved by a whole zone then still never makes a darker
// tone overtake a lighter one.
inline void zone_group_move_weights(float zone, float w[NUM_ZONE_GROUPS])
{
    zone_group_weights(zone, w);
    const float d = std::clamp(std::min(zone, 10.0f - zone), 0.0f, 2.0f);
    const float fade = d * (0.4f + d * (0.35f - 0.15f * d));
    for (int g = 0; g < NUM_ZONE_GROUPS; ++g)
        w[g] *= fade;
}

// The group that acts most at a tone.  Zone V exactly, a tie, gives Lights.
inline int zone_group_at(float zone)
{
    int g = 0;
    while (g + 1 < NUM_ZONE_GROUPS
           && zone >= 0.5f * (zone_group_centres[g] + zone_group_centres[g + 1]))
        ++g;
    return g;
}

} // namespace raw_mono

#endif // RAW_MONO_ZONES_H
