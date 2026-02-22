#ifndef RAW_MONO_PREVIEW_H
#define RAW_MONO_PREVIEW_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct DisplayParams;

// Display a preview window showing the processed monochrome image.
// Takes display-referred MonoImage (sRGB [0,1]).
// Blocks until user closes the window (ESC or window close).
// Returns true on success, false if preview is unavailable.
bool show_preview(const MonoImage& img, const char* title, int orientation = 1);

// Interactive preview with exposure slider and zone system controls.
// Takes scene-referred linear image + display params (zones may be edited).
// Returns the EV offset the user chose (0.0 = no change from auto/manual).
float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation = 1);

} // namespace raw_mono

#endif // RAW_MONO_PREVIEW_H
