#pragma once

#include "cli_options.h"
#include "edit_history.h"
#include "mask.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/raw_image.h"

#include <string>

// Result of the full RAW-to-mono pipeline (stages 1-7 + post-fusion).
// Used by both headless export and interactive preview.
struct ProcessedImage {
    raw_mono::MonoImage mono;
    raw_mono::DemosaicRgbImage rgb;          // effective (denoised+sharpened) RGB
    raw_mono::DemosaicRgbImage base_rgb;     // dehazed (or lens-corrected) RGB for downstream
    raw_mono::DemosaicRgbImage pre_dehaze_rgb; // post-lens-correction, pre-dehaze (for re-apply)
    raw_mono::DemosaicRgbImage raw_demosaic_rgb;  // uncorrected demosaic output (for toggle)
    raw_mono::MonoImage filter_neutral;
    raw_mono::DisplayParams display_params;
    raw_mono::EditHistory history;
    Options opts;                  // copy with stable pointers
    std::string preset_name_storage;
    raw_mono::RawImageMetadata metadata;
    float baseline_exposure = 0.0f;
    bool has_rgb = false;
    bool chroma_denoised = false;  // true if pi.rgb has been chroma-denoised

    // Lens correction status
    bool lens_correction_applied = false;
    std::string lens_profile_camera;
    std::string lens_profile_lens;

    int orientation() const { return metadata.orientation; }
};

// Run the full RAW-to-mono pipeline, returning all intermediates.
ProcessedImage load_and_process(const char* path, const Options& base_opts);

// TIFF-to-mono pipeline: bypasses RAW stages 1–6, enters at post-fusion.
ProcessedImage load_and_process_tiff(const char* path, const Options& base_opts);

// Headless export: load_and_process() + write output file.
int run_headless_export(Options opts);

// Build auto output path: replace extension with suffix + ext.
std::string make_output_path(const char* input, const char* suffix,
                             const char* ext = ".dng");

// JPEG pipeline: display processing + masks + orientation + write.
// scale: 0.1–1.0 output scaling factor (1.0 = full size).
void write_jpeg_with_masks(raw_mono::MonoImage& mono,
                           raw_mono::DisplayParams& dp,
                           raw_mono::MaskList& masks,
                           const char* out_path,
                           const char* src_path,
                           int jpeg_quality,
                           int orientation,
                           float scale = 1.0f);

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
                  int output_bits);
