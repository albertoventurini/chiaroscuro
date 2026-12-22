#pragma once

#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/geometry.h"
#include "raw_mono/presets.h"

#include "raw_mono/native_demosaic.h"
#include "raw_mono/denoise.h"
#include "display_processing.h"

#include <functional>
#include <set>
#include <string>
#include <vector>

static constexpr const char* VERSION = "0.1.0";

// An edit option from the command line: writes into UserParams on top of
// the saved edit or preset (see resolve_user_params()).
struct CliEdit {
    int pass;  // 0 = filter choice, 1 = everything else (wins over pass 0)
    std::function<void(raw_mono::UserParams&)> apply;
};

// Load-time and output settings.  Everything that changes the rendered
// image lives in UserParams; edit options from the command line are kept
// in `edits` and applied there.
struct Options {
    const char* input_path    = nullptr;
    const char* output_path   = nullptr;
    const char* suffix        = "_mono";

    // White balance
    enum class WbMode { camera, daylight, none };
    WbMode wb_mode            = WbMode::camera;
    bool   has_wb_mul         = false;
    float  wb_mul[4]          = {1, 1, 1, 1};
    raw_mono::NormMethod norm_method = raw_mono::NormMethod::min_gain;

    // Fusion mode
    enum class FusionMode {
        // LibRaw demosaic (delegates to LibRaw's internal algorithm)
        libraw,
        // Native clean-room AMaZE (buffer-based, sees colour filter)
        amaze_native,
        // Native AHD (buffer-based)
        ahd_native,
        // RCD (port of RawTherapee 5.11, buffer-based)
        rcd,
        native,
        // Fast bilinear demosaic
        bilinear,
        // Joint demosaic + denoise CNN (loads weights from file at runtime)
        jddcnn
    };
    FusionMode fusion         = FusionMode::rcd;
    raw_mono::NativeDemosaicParams native_params;
    const char* jddcnn_weights_path = nullptr;

    // Noise profile
    const char* noise_profile_path = nullptr;  // explicit path or nullptr for auto
    bool  noise_profile       = false;         // enable noise-aware processing
    float noise_sigma         = 3.0f;          // threshold factor (1.0-6.0)

    // Noise equalisation
    float noise_eq            = 0.5f;          // 0.0 = off, 1.0 = full

    // Output
    raw_mono::ClipMode clip   = raw_mono::ClipMode::clamp;
    int   output_bits         = 16;
    float baseline_exposure   = 0.0f;   // additional EV offset for DNG
    bool  output_jpeg         = false;
    int   jpeg_quality        = 92;

    // Exposure (JPEG pipeline)
    bool  has_manual_exposure = false;   // true when --exposure was given
    float exposure_ev         = 0.0f;    // manual exposure in EV
    bool  no_auto_exposure    = false;   // --no-auto-exposure disables auto

    // Preset: base edit when there is no sidecar, and the output black and
    // white point
    const char* preset_name   = nullptr; // film simulation preset name

    // Edit options given on the command line
    std::vector<CliEdit> edits;
    void edit(std::function<void(raw_mono::UserParams&)> f, int pass = 1) {
        edits.push_back({pass, std::move(f)});
    }

    // Lens correction
    bool  lens_correction     = false;   // LensFun profiled correction (default off)
    bool  ca_correction       = true;    // auto lateral CA correction on Bayer data (doc/TASK_AUTO_CA.md)

    // Actions
    bool  info_only           = false;
    bool  list_filters        = false;
    bool  list_presets        = false;
    bool  no_gui              = false;

    // Sidecar
    bool  no_sidecar          = false;
    std::set<std::string> cli_set;  // tracks which options were set on CLI

    // Verbosity
    bool  verbose             = false;
    bool  quiet               = false;

};
