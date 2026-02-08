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
// Values are starting points — tune against real images to match the visual
// character of real glass filters on B&W film.

inline constexpr ColourFilter filter_neutral   = {"neutral",  {1.00f, 1.00f, 1.00f, 1.00f}};
inline constexpr ColourFilter filter_yellow     = {"yellow",   {1.20f, 1.10f, 0.60f, 1.10f}};
inline constexpr ColourFilter filter_orange     = {"orange",   {1.50f, 1.00f, 0.40f, 1.00f}};
inline constexpr ColourFilter filter_red        = {"red",      {2.00f, 0.70f, 0.25f, 0.70f}};
inline constexpr ColourFilter filter_green      = {"green",    {0.50f, 1.60f, 0.60f, 1.60f}};
inline constexpr ColourFilter filter_blue       = {"blue",     {0.30f, 0.60f, 2.00f, 0.60f}};
inline constexpr ColourFilter filter_ir         = {"ir",       {2.50f, 0.50f, 0.10f, 0.50f}};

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
