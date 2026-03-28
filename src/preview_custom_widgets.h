#pragma once

#if HAS_PREVIEW

namespace raw_mono {

// Styled slider — two-row layout:
//   Row 1: label (left-aligned) + formatted value (right-aligned, click-to-edit)
//   Row 2: thin track (2-3px) + circle thumb (~8px radius)
// Right-click on the slider resets to default_value.
// Optional tooltip shown on label hover (not on the slider track).
// Returns true if value changed.
bool StyledSlider(const char* label, float* value, float min, float max,
                  float default_value = 0.0f, const char* format = "%.2f",
                  const char* tooltip = nullptr);

// Integer variant of StyledSlider (same visual style).
bool StyledSliderInt(const char* label, int* value, int min, int max,
                     int default_value = 0, const char* tooltip = nullptr);

// Collapsing section header with subtle background.
// Returns true if section is open.
bool StyledSection(const char* label, bool default_open = true);

// Horizontal rainbow hue bar. Click/drag to select hue.
// hue: 0–360 degrees. Returns true if value changed.
bool HueBar(const char* label, float* hue, float width, float saturation = 1.0f);

} // namespace raw_mono

#endif // HAS_PREVIEW
