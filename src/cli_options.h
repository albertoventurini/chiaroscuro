#pragma once

#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/geometry.h"
#include "raw_mono/presets.h"

#include "raw_mono/native_demosaic.h"
#include "raw_mono/denoise.h"

#include <set>
#include <string>

static constexpr const char* VERSION = "0.1.0";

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

    // Filter
    const raw_mono::ColourFilter* filter = &raw_mono::filter_neutral;
    bool  has_custom_weights  = false;
    float custom_weights[4]   = {1, 1, 1, 1};
    bool  has_channel_brightness = false;
    float channel_brightness[3]  = {0, 0, 0};
    float gain_ceiling           = 0.0f;  // asymmetric soft ceiling on filter gain; 0 = disabled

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

    // Denoise
    bool  denoise             = false;
    float denoise_strength    = 1.0f;   // 0.0-2.0
    float denoise_sigma       = 0.0f;   // explicit sigma (0 = auto)
    raw_mono::DenoiseMode denoise_mode = raw_mono::DenoiseMode::wavelet;
    bool  denoise_edge_aware  = true;   // edge-aware wavelet decomposition
    int   nlm_patch           = 3;      // NLM patch radius
    int   nlm_search          = 10;     // NLM search radius

    // Capture sharpening
    bool  sharpen             = false;   // true = sharpening enabled
    float sharpen_sigma       = 0.0f;    // 0 = auto, >0 = explicit sigma
    int   sharpen_iterations  = 5;
    float sharpen_damping     = 0.0f;
    bool  no_sharpen_mask     = true;    // noise-aware blend mask disabled by default
    float sharpen_range_sigma = 0.02f;  // bilateral range sigma (0 = off)

    // Exposure (JPEG pipeline)
    bool  has_manual_exposure = false;   // true when --exposure was given
    float exposure_ev         = 0.0f;    // manual exposure in EV
    bool  no_auto_exposure    = false;   // --no-auto-exposure disables auto

    // Contrast
    float contrast            = 0.0f;    // -1.0 to +1.0
    bool  has_manual_contrast = false;   // true when --contrast was given
    float soft_contrast            = 0.0f;    // -1.0 to +1.0
    bool  has_manual_soft_contrast = false;
    float tonal_shift            = 0.0f;    // -1.0 to +1.0
    bool  has_manual_tonal_shift = false;
    float lift_whites              = 0.0f;    // 0.0 to 2.0
    bool  has_manual_lift_whites   = false;
    float deepen_blacks            = 0.0f;    // 0.0 to 2.0
    bool  has_manual_deepen_blacks = false;

    // Clarity
    float clarity             = 0.0f;    // -1.0 to +1.0
    float clarity_radius      = 60.0f;   // Gaussian sigma in pixels (20-100)
    bool  has_manual_clarity  = false;   // true when --clarity was given

    // Structure
    float structure           = 0.0f;    // -1.0 to +1.0
    float structure_radius    = 10.0f;   // Gaussian sigma in pixels (5-20)
    bool  has_manual_structure = false;  // true when --structure was given

    // Fine details (Local Laplacian, fine levels)
    float fine_details             = 0.0f;    // -1.0 to +1.0
    bool  has_manual_fine_details  = false;

    // Pixel sharpen (3x3, after capture sharpen); applied via UserParams
    float pixel_sharpen            = 0.14f;   // 0 = off, max 0.4
    bool  has_manual_pixel_sharpen = false;

    // Local contrast (Local Laplacian, coarse levels)
    float local_contrast             = 0.0f;    // -1.0 to +1.0
    bool  has_manual_local_contrast  = false;

    // Film grain
    float grain_amount        = 0.0f;    // 0.0 (off) – 1.0 (heavy)
    float grain_size          = 0.0006f; // fraction of output width (CLI takes ‰)
    float grain_clumpiness    = 0.0f;    // 0.0 – 1.0
    float grain_tonal_bias    = 0.0f;    // -1 shadows … +1 highlights
    uint32_t grain_seed       = 0;       // 0 = per-image hash
    bool  has_manual_grain    = false;   // true when --grain was given

    // Preset
    const char* preset_name   = nullptr; // film simulation preset name

    // Dehaze
    float dehaze_strength     = 0.0f;    // 0.0–1.0
    float dehaze_distance     = 0.2f;    // 0.0–1.0

    // Lens correction
    bool  lens_correction     = false;   // LensFun profiled correction (default off)

    // Geometry correction
    raw_mono::GeometryParams geometry;

    // Adaptive denoise (structure-adaptive wavelet on RGB)
    raw_mono::AdaptiveDenoiseParams adaptive_denoise;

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

    // Whether the fusion mode produces demosaiced RGB for gain-map filtering.
    bool mode_has_rgb() const {
        return fusion == FusionMode::libraw
            || fusion == FusionMode::amaze_native
            || fusion == FusionMode::ahd_native
            || fusion == FusionMode::rcd
            || fusion == FusionMode::native
            || fusion == FusionMode::bilinear
            || fusion == FusionMode::jddcnn;
    }
};
