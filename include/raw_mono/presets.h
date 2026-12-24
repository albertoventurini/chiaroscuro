#ifndef RAW_MONO_PRESETS_H
#define RAW_MONO_PRESETS_H

#include <cstdint>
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
    float shadows    = 0.0f;  // [-0.1, +0.1]  deep shadows (~3 stops below mid-gray)
    float darks      = 0.0f;  // [-0.1, +0.1]  dark tones (~1 stop below mid-gray)
    float lights     = 0.0f;  // [-0.1, +0.1]  light tones (~1 stop above mid-gray)
    float highlights = 0.0f;  // [-0.1, +0.1]  bright highlights (~2.2 stops above mid-gray)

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

// ── Split toning ─────────────────────────────────────────────────────────

struct SplitToneZone {
    float hue = 0.0f;        // 0–360 degrees
    float saturation = 0.0f; // 0–1 (0 = no tint)
};

// Display-space tone where each zone acts alone.  Between two centres one zone
// fades out as the next fades in, so their weights always add up to 1; shadows
// hold down to black and highlights up to white.  preview.frag has a copy.
inline constexpr float split_tone_centres[4] = { 0.10f, 0.30f, 0.60f, 0.85f };

struct SplitToneParams {
    SplitToneZone global;      // the same at every tone, added to the zones
    SplitToneZone shadows;     // zones: see split_tone_centres
    SplitToneZone darks;
    SplitToneZone lights;
    SplitToneZone highlights;

    bool is_active() const {
        return global.saturation > 0
            || shadows.saturation > 0 || darks.saturation > 0
            || lights.saturation > 0 || highlights.saturation > 0;
    }

    const SplitToneZone& zone(int i) const { return (&global)[i]; }
    SplitToneZone& zone(int i) { return (&global)[i]; }
};

// ── Structure (mid-frequency micro-contrast) ────────────────────────────

struct StructureParams {
    float global     = 0.0f;  // [-1, +1] overall structure amount
    float shadows    = 0.0f;  // [-1, +1] additive per-zone modifier
    float darks      = 0.0f;
    float lights     = 0.0f;
    float highlights = 0.0f;
    float radius     = 10.0f; // blur sigma in pixels (5-20)

    float  operator[](int i) const { return (&shadows)[i]; }
    float& operator[](int i)       { return (&shadows)[i]; }

    bool is_zero() const {
        return global == 0.0f && shadows == 0.0f && darks == 0.0f
            && lights == 0.0f && highlights == 0.0f;
    }
};

// ── Fine details (Local Laplacian, fine pyramid levels) ─────────────────

struct FineDetailsParams {
    float global     = 0.0f;  // [-1, +1] overall fine detail amount
    float shadows    = 0.0f;  // [-1, +1] additive per-zone modifier
    float darks      = 0.0f;
    float lights     = 0.0f;
    float highlights = 0.0f;

    float  operator[](int i) const { return (&shadows)[i]; }
    float& operator[](int i)       { return (&shadows)[i]; }

    bool is_zero() const {
        return global == 0.0f && shadows == 0.0f && darks == 0.0f
            && lights == 0.0f && highlights == 0.0f;
    }
};

// ── Local contrast (Local Laplacian, coarse pyramid levels) ─────────────

struct LocalContrastParams {
    float global     = 0.0f;  // [-1, +1] overall local contrast amount
    float shadows    = 0.0f;  // [-1, +1] additive per-zone modifier
    float darks      = 0.0f;
    float lights     = 0.0f;
    float highlights = 0.0f;

    float  operator[](int i) const { return (&shadows)[i]; }
    float& operator[](int i)       { return (&shadows)[i]; }

    bool is_zero() const {
        return global == 0.0f && shadows == 0.0f && darks == 0.0f
            && lights == 0.0f && highlights == 0.0f;
    }
};

// ── Wavelet CbDL (Contrast by Detail Levels) ──────────────────────────
// À-trous wavelet decomposition with per-level gain control.
// 5 levels from finest (~1-2px) to coarsest (~16-32px).
// Slider range [-1, +1]; mapped to gain = 1 + 2*slider.

inline constexpr int WAVELET_CBDL_LEVELS = 5;

struct WaveletCbDLParams {
    float levels[WAVELET_CBDL_LEVELS] = {0, 0, 0, 0, 0};

    float  operator[](int i) const { return levels[i]; }
    float& operator[](int i)       { return levels[i]; }

    bool is_zero() const {
        for (int i = 0; i < WAVELET_CBDL_LEVELS; ++i)
            if (levels[i] != 0.0f) return false;
        return true;
    }
};

// Display-space zone centres for per-zone weighting (structure,
// fine details, local contrast).
// Zones defined in post-tone-curve [0,1] display space.
inline constexpr float  structure_zone_centres[4] = { 0.10f, 0.30f, 0.60f, 0.85f };
inline constexpr float  structure_zone_half_width = 0.25f;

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

// ── Adaptive denoise (upstream, on RGB) ─────────────────────────────────

struct AdaptiveDenoiseParams {
    bool  enabled            = false;
    float smooth_denoise     = 0.8f;    // 0-1: fraction of noise removed in flat areas
    float shadow_denoise     = 0.3f;    // 0-1: extra strength in shadows (when smooth < 1)
    float shadow_threshold   = 0.25f;   // 0-1: luminance cutoff for shadow boost
    float detail_protect     = 1.0f;    // 0-1: 1 = textured regions left untouched
    float structure_radius   = 3.0f;    // 1-8: local energy window (px, finest scale)
    float detail_threshold   = 1.0f;    // 0.2-4: detail-to-noise energy ratio counted
                                        //        as half "texture" (lower = protect more)

    bool is_active() const { return enabled && (smooth_denoise > 0 || shadow_denoise > 0); }
};

// ── Film grain ──────────────────────────────────────────────────────────

struct GrainParams {
    // Particle-model grain (see src/grain.cpp). Applied post-gamma, last in
    // the display chain. Saved under the sidecar key "film_grain".
    bool  enabled    = false;    // master toggle
    float amount     = 0.35f;    // 0 (off) – 1 (heavy): sets particles per grain cell
    float size       = 0.0006f;  // grain cell size as a fraction of the output
                                 // (cropped) frame width (0.0002–0.003)
    float clumpiness = 0.0f;     // 0 – 1: lognormal clumping micro-structure
    float tonal_bias = 0.0f;     // -1 (shadows) … 0 (model alone) … +1 (highlights)
    uint32_t seed    = 0;        // 0 = per-image hash, >0 = fixed

    bool is_active() const { return enabled && amount > 0.0f; }
};

// ── Coating unevenness ─────────────────────────────────────────────────

struct CoatingParams {
    bool     enabled = false;   // master toggle
    float    amount  = 0.0f;    // 0.0 (none) – 1.0 (heavy density variation)
    float    scale   = 200.0f;  // blur sigma in pixels (50–500)
    uint32_t seed    = 0;       // 0 = per-image hash, >0 = fixed

    bool is_active() const { return enabled && amount > 0.0f; }
};

// ── Film preset ─────────────────────────────────────────────────────────

struct FilmPreset {
    std::string_view name;
    std::string_view description;
    std::string_view category;        // e.g. "Film Stocks", "Tonal", "Alternative Processes"
    std::string_view filter_name;     // "" = don't change filter; else name from filters.h
    ToneCurve curve;              // arbitrary control points
    float clarity;                // -1.0 to +1.0
    float clarity_radius;         // pixels
    float black_point;            // output black (0 = true black, >0 = faded)
    float white_point;            // output white (1.0 = full white)
    StructureParams structure;        // mid-frequency micro-contrast
    FineDetailsParams fine_details;   // Local Laplacian fine levels
    LocalContrastParams local_contrast; // Local Laplacian coarse levels
    SplitToneParams split_tone;       // per-zone colour tinting
    CoatingParams coating;            // hand-coating density variation
};

// ── Preset definitions ──────────────────────────────────────────────────

inline constexpr FilmPreset preset_flat = {
    "flat", "Maximum latitude, minimal manipulation",
    "Tonal", "",
    {{{0.000f, 0.00f}, {0.011f, 0.02f}, {0.023f, 0.06f}, {0.045f, 0.12f},
      {0.090f, 0.22f}, {0.180f, 0.40f}, {0.360f, 0.58f}, {0.720f, 0.76f},
      {0.850f, 0.88f}, {0.950f, 0.96f}, {1.000f, 1.00f}}, 11},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_standard = {
    "standard", "Good default, moderate contrast",
    "Tonal", "",
    {{{0.000f, 0.00f}, {0.011f, 0.01f}, {0.023f, 0.04f}, {0.045f, 0.10f},
      {0.090f, 0.20f}, {0.180f, 0.42f}, {0.360f, 0.64f}, {0.720f, 0.82f},
      {0.850f, 0.92f}, {0.950f, 0.97f}, {1.000f, 1.00f}}, 11},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_l_mono_d = {
    "l-mono-d", "Deep blacks, dimensional",
    "Film Stocks", "",
    {{{0.000f, 0.000f}, {0.010f, 0.003f}, {0.025f, 0.012f}, {0.050f, 0.045f},
      {0.090f, 0.130f}, {0.130f, 0.260f}, {0.180f, 0.390f}, {0.250f, 0.540f},
      {0.350f, 0.670f}, {0.480f, 0.785f}, {0.630f, 0.870f}, {0.780f, 0.930f},
      {0.900f, 0.965f}, {0.960f, 0.985f}, {1.000f, 1.000f}}, 15},
    0.10f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_tri_x = {
    "tri-x", "Classic S-curve, punchy mids, highlight shoulder",
    "Film Stocks", "",
    {{{0.000f, 0.000f}, {0.011f, 0.005f}, {0.023f, 0.016f}, {0.045f, 0.050f},
      {0.090f, 0.155f}, {0.130f, 0.310f}, {0.180f, 0.480f}, {0.250f, 0.635f},
      {0.350f, 0.760f}, {0.480f, 0.848f}, {0.630f, 0.905f}, {0.780f, 0.940f},
      {0.850f, 0.958f}, {0.950f, 0.978f}, {1.000f, 0.990f}}, 15},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_acros = {
    "acros", "Soft shadows, hard midtones & highlights",
    "Film Stocks", "",
    {{{0.000f, 0.000f}, {0.011f, 0.015f}, {0.023f, 0.035f}, {0.045f, 0.070f},
      {0.090f, 0.155f}, {0.130f, 0.290f}, {0.180f, 0.445f}, {0.250f, 0.600f},
      {0.350f, 0.735f}, {0.480f, 0.835f}, {0.630f, 0.905f}, {0.780f, 0.950f},
      {0.850f, 0.972f}, {0.950f, 0.992f}, {1.000f, 1.000f}}, 15},
    0.08f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_hp5 = {
    "hp5", "Classic medium contrast, linear highlights, wide latitude",
    "Film Stocks", "",
    {{{0.000f, 0.000f}, {0.011f, 0.006f}, {0.023f, 0.022f}, {0.045f, 0.065f},
      {0.090f, 0.175f}, {0.130f, 0.315f}, {0.180f, 0.450f}, {0.250f, 0.585f},
      {0.350f, 0.705f}, {0.480f, 0.803f}, {0.630f, 0.878f}, {0.780f, 0.932f},
      {0.850f, 0.955f}, {0.950f, 0.982f}, {1.000f, 1.000f}}, 15},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_tmax400 = {
    "tmax400", "Even contrast, open highlights, no shoulder",
    "Film Stocks", "",
    {{{0.000f, 0.000f}, {0.011f, 0.010f}, {0.023f, 0.028f}, {0.045f, 0.068f},
      {0.090f, 0.165f}, {0.130f, 0.278f}, {0.180f, 0.400f}, {0.250f, 0.540f},
      {0.350f, 0.668f}, {0.480f, 0.778f}, {0.630f, 0.862f}, {0.780f, 0.925f},
      {0.850f, 0.952f}, {0.950f, 0.985f}, {1.000f, 1.000f}}, 15},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_kenna = {
    "kenna", "Ethereal, luminous highlights, committed blacks",
    "Tonal", "",
    {{{0.000f, 0.000f}, {0.011f, 0.002f}, {0.023f, 0.008f}, {0.045f, 0.028f},
      {0.090f, 0.095f}, {0.130f, 0.200f}, {0.180f, 0.330f}, {0.250f, 0.485f},
      {0.350f, 0.630f}, {0.480f, 0.748f}, {0.630f, 0.838f}, {0.780f, 0.905f},
      {0.850f, 0.932f}, {0.950f, 0.962f}, {1.000f, 0.978f}}, 15},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_fan_ho = {
    "fan-ho", "Cinematic noir, deep shadows, narrow midtone band",
    "Tonal", "",
    {{{0.000f, 0.000f}, {0.011f, 0.001f}, {0.023f, 0.004f}, {0.045f, 0.015f},
      {0.090f, 0.060f}, {0.130f, 0.160f}, {0.180f, 0.305f}, {0.250f, 0.490f},
      {0.350f, 0.655f}, {0.480f, 0.790f}, {0.630f, 0.888f}, {0.780f, 0.945f},
      {0.850f, 0.968f}, {0.950f, 0.990f}, {1.000f, 1.000f}}, 15},
    0.05f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_high_contrast = {
    "high-contrast", "Moriyama-style, extreme contrast",
    "Tonal", "",
    {{{0.000f, 0.00f}, {0.011f, 0.00f}, {0.023f, 0.01f}, {0.045f, 0.03f},
      {0.090f, 0.10f}, {0.180f, 0.45f}, {0.360f, 0.75f}, {0.720f, 0.92f},
      {0.850f, 0.97f}, {0.950f, 0.99f}, {1.000f, 1.00f}}, 11},
    0.0f, 60.0f, 0.0f, 1.0f, {}, {}, {}, {}, {}
};

inline constexpr FilmPreset preset_cyanotype = {
    "cyanotype",
    "Alternative process: Prussian blue tones, hand-coated character",
    "Alternative Processes", "cyanotype",
    // Tone curve: lower contrast, gentle highlight rolloff, lifted toe.
    // Cyanotype emulsion is slow to build density (long toe) and self-masks
    // in highlights (compressed shoulder).  Reduced Dmax.
    {{{0.000f, 0.000f}, {0.011f, 0.008f}, {0.023f, 0.020f}, {0.045f, 0.048f},
      {0.090f, 0.120f}, {0.130f, 0.220f}, {0.180f, 0.350f}, {0.250f, 0.490f},
      {0.350f, 0.620f}, {0.480f, 0.730f}, {0.630f, 0.815f}, {0.780f, 0.880f},
      {0.850f, 0.915f}, {0.950f, 0.955f}, {1.000f, 0.975f}}, 15},
    0.0f, 60.0f,     // clarity, clarity_radius
    0.02f,           // black_point — slight fog (paper base never fully clear)
    0.975f,          // white_point — not pure white (slightly cream paper)
    {}, {}, {},      // structure, fine_details, local_contrast
    // Split tone: Prussian blue shadows fading to faint blue highlights
    {
        {210.0f, 0.0f},    // global: off (per-zone handles the mapping)
        {215.0f, 0.85f},   // shadows: deep Prussian blue
        {210.0f, 0.70f},   // darks: rich blue
        {205.0f, 0.45f},   // lights: lighter cyan-blue
        {200.0f, 0.05f},   // highlights: very faint blue wash, up to paper white
    },
    // Coating unevenness: off by default (enable manually for hand-coated look)
    {false, 0.35f, 250.0f, 0},
};

inline constexpr FilmPreset preset_platinum_palladium = {
    "platinum-palladium",
    "Alternative process: long tonal scale, lifted blacks, faint warm tone",
    "Alternative Processes", "",
    // Tone curve: long, smooth, near-linear midtones with gradual rolloff into
    // the shoulder.  Pt/Pd has lifted blacks (matte Dmax ~1.5) but a soft,
    // self-masking shoulder — highlights extend gracefully toward paper white
    // rather than blocking up.  Toe is moderately committed (not deeply lifted
    // like cyanotype) since matte rag paper still reads as a clean white.
    {{{0.000f, 0.000f}, {0.011f, 0.005f}, {0.023f, 0.018f}, {0.045f, 0.052f},
      {0.090f, 0.135f}, {0.130f, 0.238f}, {0.180f, 0.370f}, {0.250f, 0.510f},
      {0.350f, 0.640f}, {0.480f, 0.755f}, {0.630f, 0.855f}, {0.780f, 0.918f},
      {0.850f, 0.945f}, {0.950f, 0.972f}, {1.000f, 0.980f}}, 15},
    0.0f, 60.0f,     // clarity, clarity_radius
    0.03f,           // black_point — lifted blacks (matte Dmax ~1.5, ~3% reflectance)
    0.98f,           // white_point — near-paper-white, slight allowance for warm rag base
    {}, {}, {},      // structure, fine_details, local_contrast
    // Split tone: balanced 50/50 Pt/Pd.  Faint amber-sepia warmth, perceptually
    // strongest in midtones and highlights — shadows are dense enough to read
    // as near-black regardless of underlying hue (Ware, Sandy King).  Overall
    // saturations are far below cyanotype's dramatic blue.
    {
        {30.0f, 0.00f},   // global: off
        {30.0f, 0.05f},   // shadows: barely tinted (eye reads them as black)
        {32.0f, 0.10f},   // darks: subtle warm cast emerges
        {35.0f, 0.18f},   // lights: peak warmth — sepia-warm grey
        {35.0f, 0.07f},   // highlights: faint paper-tone warmth, up to paper white
    },
    // Coating unevenness: off by default.  Slightly less amount than cyanotype
    // — visible coating texture is a defect in fine Pt/Pd printing, not a feature.
    {false, 0.30f, 250.0f, 0},
};

inline constexpr FilmPreset preset_redscale = {
    "redscale",
    "Colour film shot through its back: dark red shadows, orange midtones, yellow highlights",
    // Orange filter: the light crosses the film's orange base before it
    // reaches the emulsion, so little blue is recorded.
    "Alternative Processes", "orange",
    // Tone curve: puts each tonal region on the tint zone of the same name, so
    // only highlights turn yellow and lights stay orange.  The four middle
    // points are region_centres -> the tint zone centres (0.10, 0.30, 0.60,
    // 0.85).  That is close to sRGB gamma x 0.92, which sets the white end.
    // Tinting keeps the largest RGB channel equal to the grey value, so the
    // photo looks darker than with a neutral preset, as red and orange are.
    {{{0.000f, 0.00f}, {0.023f, 0.10f}, {0.090f, 0.30f}, {0.360f, 0.60f},
      {0.850f, 0.85f}, {1.000f, 0.92f}}, 6},
    0.0f, 60.0f,     // clarity, clarity_radius
    0.0f, 1.0f,      // black_point, white_point
    {}, {}, {},      // structure, fine_details, local_contrast
    // Split tone: the red-sensitive layer is exposed first, then green, and
    // blue hardly at all, so tones go from red to yellow with exposure.  The
    // exact hues are a judgement call (they vary with film and exposure); all
    // are editable.
    {
        {0.0f, 0.0f},     // global: off
        {12.0f, 1.0f},    // shadows: red
        {15.0f, 1.0f},    // darks
        {26.0f, 1.0f},    // lights: orange
        {60.0f, 1.0f},    // highlights: yellow, up to white
    },
    {},              // coating: off
};

// All presets, grouped by category for display order.
inline constexpr FilmPreset all_presets[] = {
    // Tonal
    preset_flat, preset_standard, preset_kenna, preset_fan_ho,
    preset_high_contrast,
    // Film Stocks
    preset_l_mono_d, preset_tri_x, preset_acros, preset_hp5, preset_tmax400,
    // Alternative Processes
    preset_cyanotype, preset_platinum_palladium, preset_redscale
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
