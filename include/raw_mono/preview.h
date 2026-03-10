#ifndef RAW_MONO_PREVIEW_H
#define RAW_MONO_PREVIEW_H

#include "raw_mono/bayer_to_mono.h"

struct Options;  // forward

namespace raw_mono {

struct DisplayParams;
struct EditHistory;
struct MaskList;

// Interactive preview with exposure slider and zone system controls.
// Takes scene-referred linear image + display params (zones may be edited).
// Optional sidecar params: input_path for save path, initial_history for
// restoring edit timeline, opts for saving pipeline state.
// If masks_out is non-null, receives the final mask state on exit.
// Returns the EV offset the user chose (0.0 = no change from auto/manual).
float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation = 1,
                               const char* input_path = nullptr,
                               EditHistory* initial_history = nullptr,
                               const Options* opts = nullptr,
                               MaskList* masks_out = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_PREVIEW_H
