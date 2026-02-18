#ifndef RAW_MONO_FILTERS_H
#define RAW_MONO_FILTERS_H

#include <array>
#include <string_view>

namespace raw_mono {

// Virtual colour filter: per-channel weights {R, G, B, G2}.
// G2 is always equal to G (same spectral response, different spatial position).
struct ColourFilter {
    std::string_view name;
    float weights[4];  // {R, G, B, G2}
};

// Preset filters.  Weights are applied in the Bayer domain before mono
// conversion, analogous to coloured glass filters on B&W film.
//
// All weights ≤ 1.0: a physical filter can only transmit or absorb light,
// never amplify.  Values approximate well-known Wratten-series filters
// convolved with a typical CMOS Bayer sensor spectral response.

inline constexpr ColourFilter filter_neutral   = {"neutral",  {1.00f, 1.00f, 1.00f, 1.00f}};
inline constexpr ColourFilter filter_yellow     = {"yellow",   {0.95f, 0.85f, 0.20f, 0.85f}};  // Wratten #8 (K2)
inline constexpr ColourFilter filter_orange     = {"orange",   {0.90f, 0.40f, 0.05f, 0.40f}};  // Wratten #21
inline constexpr ColourFilter filter_red        = {"red",      {0.85f, 0.10f, 0.02f, 0.10f}};  // Wratten #25
inline constexpr ColourFilter filter_green      = {"green",    {0.15f, 0.75f, 0.15f, 0.75f}};  // Wratten #58
inline constexpr ColourFilter filter_blue       = {"blue",     {0.03f, 0.12f, 0.70f, 0.12f}};  // Wratten #47
inline constexpr ColourFilter filter_ir         = {"ir",       {0.75f, 0.05f, 0.01f, 0.05f}};  // Wratten #89B

// All presets, for iteration / lookup by name.
inline constexpr ColourFilter all_filters[] = {
    filter_neutral, filter_yellow, filter_orange, filter_red,
    filter_green, filter_blue, filter_ir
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
