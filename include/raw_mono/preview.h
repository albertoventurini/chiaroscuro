#ifndef RAW_MONO_PREVIEW_H
#define RAW_MONO_PREVIEW_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Display a preview window showing the processed monochrome image.
// Takes display-referred MonoImage (sRGB [0,1]).
// Blocks until user closes the window (ESC or window close).
// Returns true on success, false if preview is unavailable.
bool show_preview(const MonoImage& img, const char* title);

} // namespace raw_mono

#endif // RAW_MONO_PREVIEW_H
