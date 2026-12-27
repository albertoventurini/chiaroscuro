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

// ── Zones tool ──

struct ZoneRowResult {
    bool changed = false;  // *value has a new value
    bool active  = false;  // the slider is being dragged
    bool reset   = false;  // right-click: back to the groups' part (ZoneRow)
    bool pointed = false;  // the pointer is on the name or patch
};

// One group: arrow, name, its zones and a note, all one button that toggles
// *open; under them a slider from -1 to +1 that is filled from zero.
// Right-click on the slider sets 0.  The tooltip is on the number: pointing at
// the name shows its tones in the photo, which a tooltip would cover.
ZoneRowResult ZoneGroupRow(const char* name, const char* zones, const char* note,
                           bool* open, float* value, const char* tooltip);

// One zone: patch in its tone (sRGB, 0..1), slider from -1 to +1 with a tick at
// the part that comes from the groups, and the achieved value, amber if held.
ZoneRowResult ZoneRow(const char* name, float tone, float* value, float groups,
                      float achieved, bool held, const char* tooltip);

// Strip of patches, each showing a tone (sRGB, 0..1) before and after.
// Returns the clicked patch or -1; *pointed is the one under the pointer or -1.
int ZoneStrip(int count, const char* const* names, const float* before,
              const float* after, int* pointed);

// Collapsing section header with subtle background.
// Returns true if section is open.
bool StyledSection(const char* label, bool default_open = true);

// Horizontal rainbow hue bar. Click/drag to select hue.
// hue: 0–360 degrees. Returns true if value changed.
bool HueBar(const char* label, float* hue, float width, float saturation = 1.0f);

} // namespace raw_mono

#endif // HAS_PREVIEW
