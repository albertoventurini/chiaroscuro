#ifndef RAW_MONO_PREVIEW_H
#define RAW_MONO_PREVIEW_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/demosaic_common.h"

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
// If rgb_ref and neutral_mono are both non-null, interactive filter switching
// is enabled (gain-map fusion modes only). Both null = filter combo greyed out.
// Returns the EV offset the user chose (0.0 = no change from auto/manual).
float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation = 1,
                               const char* input_path = nullptr,
                               EditHistory* initial_history = nullptr,
                               const Options* opts = nullptr,
                               MaskList* masks_out = nullptr,
                               const DemosaicRgbImage* rgb_ref = nullptr,
                               const MonoImage* neutral_mono = nullptr);

// Top-level UI entry point: create window, load file, run interactive loop.
// initial_path may be nullptr (no image loaded yet — future open-file UI).
int show_ui(Options& opts, const char* initial_path);

} // namespace raw_mono

#endif // RAW_MONO_PREVIEW_H
