#pragma once

#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/freq_fusion.h"
#include "raw_mono/residual_fusion.h"
#include "raw_mono/direct_notch_fusion.h"
#include "raw_mono/libraw_hybrid_wavelet.h"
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

    // Fusion mode
    enum class FusionMode {
        direct, adaptive, frequency, residual, direct_notch,
        // LibRaw demosaic (delegates to LibRaw's internal algorithm)
        libraw, libraw_hybrid_wavelet,
        // Native clean-room AMaZE (buffer-based, sees colour filter)
        amaze_native,
        // Native AHD (buffer-based, smooth base for hybrid-wavelet)
        ahd_native,
        native
    };
    FusionMode fusion         = FusionMode::native;
    raw_mono::AdaptiveFusionParams adaptive_params;
    raw_mono::FreqFusionParams freq_params;
    raw_mono::ResidualFusionParams residual_params;
    raw_mono::DirectNotchParams direct_notch_params;
    raw_mono::HybridWaveletParams hybrid_wavelet_params;
    raw_mono::NativeDemosaicParams native_params;

    // Noise profile
    const char* noise_profile_path = nullptr;  // explicit path or nullptr for auto
    bool  noise_profile       = false;         // enable noise-aware processing
    float noise_sigma         = 3.0f;          // threshold factor (1.0-6.0)

    // Noise equalisation
    float noise_eq            = 0.5f;          // 0.0 = off, 1.0 = full

    // Anti-grid (Level 1 / direct mode only)
    float anti_grid           = 0.3f;
    int   anti_grid_kernel    = 3;
    float ag_centre_w         = 0.50f;
    float ag_same_w           = 0.15f;
    float ag_cross_w          = 0.05f;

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

    // Clarity
    float clarity             = 0.0f;    // -1.0 to +1.0
    float clarity_radius      = 60.0f;   // Gaussian sigma in pixels (20-100)
    bool  has_manual_clarity  = false;   // true when --clarity was given

    // Structure
    float structure           = 0.0f;    // -1.0 to +1.0
    float structure_radius    = 10.0f;   // Gaussian sigma in pixels (5-20)
    bool  has_manual_structure = false;  // true when --structure was given

    // Preset
    const char* preset_name   = nullptr; // film simulation preset name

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
            || fusion == FusionMode::libraw_hybrid_wavelet
            || fusion == FusionMode::amaze_native
            || fusion == FusionMode::ahd_native
            || fusion == FusionMode::native;
    }
};
