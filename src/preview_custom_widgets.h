#pragma once

#if HAS_PREVIEW

namespace raw_mono {

// Styled slider: label (left) | slider (middle) | value text (right, click-to-edit).
// Returns true if value changed.
bool StyledSlider(const char* label, float* value, float min, float max,
                  const char* format = "%.2f");

// Collapsing section header with subtle background.
// Returns true if section is open.
bool StyledSection(const char* label, bool default_open = true);

} // namespace raw_mono

#endif // HAS_PREVIEW
