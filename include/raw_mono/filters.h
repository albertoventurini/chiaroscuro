#ifndef RAW_MONO_FILTERS_H
#define RAW_MONO_FILTERS_H

#include <array>
#include <string_view>

namespace raw_mono {

// Virtual colour filter: mild channel weights + chrominance-based brightness.
//
// weights {R, G, B, G2}: mild linear bias toward the target colour.
//   G2 is always equal to G (same spectral response, different position).
//   Green weight is kept ≥ 0.30 to preserve noise quality (green is the
//   least noisy Bayer channel).
//
// brightness {R, G, B}: per-channel EV offsets for chrominance-based
//   darkening/brightening.  Values sum to 0 for neutral gray stability.
//   This does the heavy lifting for colour separation without amplifying
//   noise, because it operates on chrominance ratios rather than
//   suppressing clean channels.
struct ColourFilter {
    std::string_view name;
    float weights[4];     // {R, G, B, G2}
    float brightness[3];  // {R, G, B} EV offsets (sum to 0)
};

// Preset filters — combined weights + brightness for noise-friendly
// colour separation.  Tonal intent matches traditional Wratten-series
// filters but with substantially better noise performance.

inline constexpr ColourFilter filter_neutral = {"neutral",
    {1.00f, 1.00f, 1.00f, 1.00f},  {0.0f, 0.0f, 0.0f}};
inline constexpr ColourFilter filter_yellow  = {"yellow",
    {0.42f, 0.43f, 0.15f, 0.43f},  {+0.3f, +0.1f, -0.4f}};   // Wratten #8
inline constexpr ColourFilter filter_orange  = {"orange",
    {0.45f, 0.38f, 0.17f, 0.38f},  {+0.6f, 0.0f, -0.6f}};    // Wratten #21
inline constexpr ColourFilter filter_red     = {"red",
    {0.45f, 0.40f, 0.15f, 0.40f},  {+1.0f, -0.2f, -0.8f}};   // Wratten #25
inline constexpr ColourFilter filter_green   = {"green",
    {0.15f, 0.70f, 0.15f, 0.70f},  {-0.2f, +0.4f, -0.2f}};   // Wratten #58
inline constexpr ColourFilter filter_blue    = {"blue",
    {0.15f, 0.40f, 0.45f, 0.40f},  {-0.8f, -0.2f, +1.0f}};   // Wratten #47
inline constexpr ColourFilter filter_ir      = {"ir",
    {0.45f, 0.40f, 0.15f, 0.40f},  {+1.3f, -0.3f, -1.0f}};   // Wratten #89B
inline constexpr ColourFilter filter_cyanotype = {"cyanotype",
    {0.12f, 0.38f, 0.50f, 0.38f},  {-0.6f, +0.1f, +0.5f}};   // UV/blue sensitive

// All presets, for iteration / lookup by name.
inline constexpr ColourFilter all_filters[] = {
    filter_neutral, filter_yellow, filter_orange, filter_red,
    filter_green, filter_blue, filter_ir, filter_cyanotype
};

inline constexpr int num_filters = static_cast<int>(
    sizeof(all_filters) / sizeof(all_filters[0]));

// Look up a filter by name.  Returns nullptr if not found.
inline const ColourFilter* find_filter(std::string_view name)
{
    for (int i = 0; i < num_filters; ++i) {
        if (all_filters[i].name == name)
            return &all_filters[i];
    }
    return nullptr;
}

} // namespace raw_mono

#endif // RAW_MONO_FILTERS_H
