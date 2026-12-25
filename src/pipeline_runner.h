#pragma once

#include "cli_options.h"
#include "edit_history.h"
#include "mask.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/raw_image.h"
#include "raw_mono/shake.h"

#include <string>

struct UpstreamHooks;   // src/upstream.h

// Result of loading an image: the corrected source (RGB, or a grayscale
// TIFF in filter_neutral) plus the edit state.  load_and_process() stops at
// the corrected source; render_mono() turns it into the final mono image.
// Used by both headless export and interactive preview.
struct ProcessedImage {
    raw_mono::MonoImage mono;
    raw_mono::DemosaicRgbImage rgb;          // RGB for the filter gain map
    raw_mono::DemosaicRgbImage base_rgb;     // denoised and dehazed RGB for the filter and hue mixer
    raw_mono::DemosaicRgbImage pre_dehaze_rgb; // source of the upstream steps: after lens correction
    raw_mono::DemosaicRgbImage raw_demosaic_rgb;  // uncorrected demosaic output (for toggle)
    raw_mono::MonoImage filter_neutral;
    raw_mono::DisplayParams display_params;
    raw_mono::EditHistory history;
    Options opts;                  // copy with stable pointers
    std::string preset_name_storage;
    raw_mono::RawImageMetadata metadata;
    float baseline_exposure = 0.0f;
    bool has_rgb = false;
    // rgb (white-balanced) → linear sRGB, for the hue mixer.  Identity for
    // TIFF (assumed Rec.709) and LibRaw output (already sRGB).
    float rgb_to_srgb[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    // Measured at load for render_mono()
    float auto_sharpen_sigma = 0.0f;        // PSF sigma from the Bayer data
    bool  noise_profile_loaded = false;     // noise_aware is valid
    raw_mono::NoiseAwareParams noise_aware;
    float raw_white_level = 0.0f;

    // Level at which each channel of the source clips, in its units (a
    // grayscale source uses the first).  0 = unknown.
    float clip_level[3] = {0.0f, 0.0f, 0.0f};

    // Camera shake, measured on the source the first time it is needed and
    // kept until the source changes.
    raw_mono::ShakePath shake_path;
    bool shake_measured = false;

    // Lens correction status
    bool lens_correction_applied = false;
    std::string lens_profile_camera;
    std::string lens_profile_lens;

    int orientation() const { return metadata.orientation; }
};

// Load a RAW: demosaic, lens correction, adaptive denoise, dehaze.
// mono and filter_neutral hold the neutral desaturation of base_rgb.
ProcessedImage load_and_process(const char* path, const Options& base_opts);

// Load a TIFF: enters at post-fusion, otherwise as load_and_process().
ProcessedImage load_and_process_tiff(const char* path, const Options& base_opts);

// Build pi.mono from the corrected source and pi.display_params.user alone:
// the upstream steps of update_upstream() (src/upstream.h), then geometry.
// Also refreshes base_rgb, filter_neutral and rgb.  Every export goes
// through this.  measure_noise also fills display_params.detail_noise, for
// a display chain that needs it (uses_detail_noise()).
void render_mono(ProcessedImage& pi, bool measure_noise = false,
                 const UpstreamHooks* hooks = nullptr);

// Headless export: load_and_process() + write output file.
int run_headless_export(Options opts);

// Build auto output path: replace extension with suffix + ext.
std::string make_output_path(const char* input, const char* suffix,
                             const char* ext = ".dng");

// JPEG pipeline: display processing + masks + orientation + write.
// scale: 0.1–1.0 output scaling factor (1.0 = full size).
// hooks: told of the steps and progress, if given.
void write_jpeg_with_masks(raw_mono::MonoImage& mono,
                           raw_mono::DisplayParams& dp,
                           raw_mono::MaskList& masks,
                           const char* out_path,
                           const char* src_path,
                           int jpeg_quality,
                           int orientation,
                           float scale = 1.0f,
                           const UpstreamHooks* hooks = nullptr);

// Unified export: re-apply filter at full resolution, write JPEG or DNG.
// Works for interactive, exit, and headless export paths.
// scale: 0.1–1.0 output scaling factor (1.0 = full size, JPEG only).
void export_image(ProcessedImage& pi,
                  raw_mono::MaskList& masks,
                  const char* out_path,
                  const char* src_path,
                  bool jpeg,
                  int jpeg_quality,
                  float scale,
                  raw_mono::ClipMode clip,
                  int output_bits,
                  const UpstreamHooks* hooks = nullptr);  // for progress
