#ifndef RAW_MONO_PREVIEW_H
#define RAW_MONO_PREVIEW_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/demosaic_common.h"

struct Options;  // forward

namespace raw_mono {

struct DisplayParams;
struct EditHistory;
struct MaskList;

// Top-level UI entry point: create window, load file, run interactive loop.
// initial_path may be nullptr (no image loaded yet — future open-file UI).
int show_ui(Options& opts, const char* initial_path);

} // namespace raw_mono

#endif // RAW_MONO_PREVIEW_H
