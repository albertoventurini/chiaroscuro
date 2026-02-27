#ifndef RAW_MONO_PRESETS_H
#define RAW_MONO_PRESETS_H

#include <string_view>

namespace raw_mono {

// ── Tone curve: arbitrary control points ────────────────────────────────

struct ToneCurve {
    struct Point {
        float input;    // [0, 1] normalised to white level
        float output;   // [0, 1] display-referred
    };

    static constexpr int MAX_POINTS = 32;
    Point points[MAX_POINTS];
    int num_points = 0;

    // Endpoints (input 0.0 and 1.0) must always be present.
    // Points sorted by input. Output must be monotonically non-decreasing.
};

// ── Parametric adjustments (4 region-based controls) ────────────────────

struct ParametricAdjust {
    float shadows    = 0.0f;  // [-0.3, +0.3]  deep shadows (~3 stops below mid-gray)
    float darks      = 0.0f;  // [-0.3, +0.3]  dark tones (~1 stop below mid-gray)
    float lights     = 0.0f;  // [-0.3, +0.3]  light tones (~1 stop above mid-gray)
    float highlights = 0.0f;  // [-0.3, +0.3]  bright highlights (~2.2 stops above mid-gray)

    // Indexed access for iteration
    float  operator[](int i) const { return (&shadows)[i]; }
    float& operator[](int i)       { return (&shadows)[i]; }
};

// Tonal regions for parametric adjustments.
// Each region is a smooth raised-cosine band in log-luminance space.
// Centres are expressed as linear input values [0,1] normalised to white level.
inline constexpr int    NUM_REGIONS = 4;
inline constexpr float  region_centres[NUM_REGIONS] = { 0.023f, 0.090f, 0.360f, 0.850f };
inline constexpr float  region_half_width = 2.0f; // stops (log2 domain)
inline constexpr const char* region_labels[NUM_REGIONS] = {
    "Shadows", "Darks", "Lights", "Highlights"
};

// ── Zone reference marks ────────────────────────────────────────────────
// Zone input positions (normalised to white_level), kept as UI reference.
// Zones 0-VII are stop-spaced from Zone V (18% of white).
// Zones VIII-X are compressed into the remaining highlight region.
inline constexpr float zone_inputs[11] = {
    0.000f, 0.011f, 0.023f, 0.045f, 0.090f,  // 0, I, II, III, IV
    0.180f,                                     // V (middle gray)
    0.360f, 0.720f, 0.850f, 0.950f, 1.000f     // VI, VII, VIII, IX, X
};

inline constexpr const char* zone_labels[11] = {
    "0", "I", "II", "III", "IV", "V",
    "VI", "VII", "VIII", "IX", "X"
};

// ── Film preset ─────────────────────────────────────────────────────────

struct FilmPreset {
    std::string_view name;
    std::string_view description;
    ToneCurve curve;              // arbitrary control points
    ParametricAdjust parametric;  // parametric offsets (part of preset character)
    float contrast;               // -1.0 to +1.0
    float clarity;                // -1.0 to +1.0
    float clarity_radius;         // pixels
    float black_point;            // output black (0 = true black, >0 = faded)
    float white_point;            // output white (1.0 = full white)
};

// ── Preset definitions ──────────────────────────────────────────────────

inline constexpr FilmPreset preset_flat = {
    "flat", "Maximum latitude, minimal manipulation",
    {{{0.000f, 0.00f}, {0.011f, 0.02f}, {0.023f, 0.06f}, {0.045f, 0.12f},
      {0.090f, 0.22f}, {0.180f, 0.40f}, {0.360f, 0.58f}, {0.720f, 0.76f},
      {0.850f, 0.88f}, {0.950f, 0.96f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_standard = {
    "standard", "Good default, moderate contrast",
    {{{0.000f, 0.00f}, {0.011f, 0.01f}, {0.023f, 0.04f}, {0.045f, 0.10f},
      {0.090f, 0.20f}, {0.180f, 0.42f}, {0.360f, 0.64f}, {0.720f, 0.82f},
      {0.850f, 0.92f}, {0.950f, 0.97f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_l_mono_d = {
    "l-mono-d", "Deep blacks, dimensional",
    {{{0.000f, 0.000f}, {0.010f, 0.003f}, {0.025f, 0.012f}, {0.050f, 0.045f},
      {0.090f, 0.130f}, {0.130f, 0.260f}, {0.180f, 0.390f}, {0.250f, 0.540f},
      {0.350f, 0.670f}, {0.480f, 0.785f}, {0.630f, 0.870f}, {0.780f, 0.930f},
      {0.900f, 0.965f}, {0.960f, 0.985f}, {1.000f, 1.000f}}, 15},
    {},
    0.0f, 0.10f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_tri_x = {
    "tri-x", "Punchy, shoulder rolloff",
    {{{0.000f, 0.00f}, {0.011f, 0.01f}, {0.023f, 0.04f}, {0.045f, 0.10f},
      {0.090f, 0.21f}, {0.180f, 0.44f}, {0.360f, 0.66f}, {0.720f, 0.83f},
      {0.850f, 0.91f}, {0.950f, 0.96f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_acros = {
    "acros", "Soft shadows, hard highlights",
    {{{0.000f, 0.00f}, {0.011f, 0.02f}, {0.023f, 0.06f}, {0.045f, 0.15f},
      {0.090f, 0.27f}, {0.180f, 0.46f}, {0.360f, 0.64f}, {0.720f, 0.80f},
      {0.850f, 0.90f}, {0.950f, 0.96f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_hp5 = {
    "hp5", "Soft, creamy, wide dynamic range",
    {{{0.000f, 0.00f}, {0.011f, 0.02f}, {0.023f, 0.06f}, {0.045f, 0.14f},
      {0.090f, 0.25f}, {0.180f, 0.43f}, {0.360f, 0.60f}, {0.720f, 0.77f},
      {0.850f, 0.88f}, {0.950f, 0.95f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_tmax100 = {
    "tmax100", "Precise, long tonal range",
    {{{0.000f, 0.00f}, {0.011f, 0.02f}, {0.023f, 0.05f}, {0.045f, 0.13f},
      {0.090f, 0.24f}, {0.180f, 0.42f}, {0.360f, 0.61f}, {0.720f, 0.79f},
      {0.850f, 0.90f}, {0.950f, 0.96f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

inline constexpr FilmPreset preset_high_contrast = {
    "high-contrast", "Moriyama-style, extreme contrast",
    {{{0.000f, 0.00f}, {0.011f, 0.00f}, {0.023f, 0.01f}, {0.045f, 0.03f},
      {0.090f, 0.10f}, {0.180f, 0.45f}, {0.360f, 0.75f}, {0.720f, 0.92f},
      {0.850f, 0.97f}, {0.950f, 0.99f}, {1.000f, 1.00f}}, 11},
    {},
    0.0f, 0.0f, 60.0f, 0.0f, 1.0f
};

// All presets, for iteration / lookup by name.
inline constexpr FilmPreset all_presets[] = {
    preset_flat, preset_standard, preset_l_mono_d, preset_tri_x,
    preset_acros, preset_hp5, preset_tmax100, preset_high_contrast
};

inline constexpr int num_presets = static_cast<int>(
    sizeof(all_presets) / sizeof(all_presets[0]));

// Look up a preset by name.  Returns nullptr if not found.
inline const FilmPreset* find_preset(std::string_view name)
{
    for (int i = 0; i < num_presets; ++i) {
        if (all_presets[i].name == name)
            return &all_presets[i];
    }
    return nullptr;
}

} // namespace raw_mono

#endif // RAW_MONO_PRESETS_H
