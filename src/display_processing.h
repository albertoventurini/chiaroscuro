#pragma once

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/denoise.h"
#include "raw_mono/geometry.h"
#include "raw_mono/hue_mixer.h"
#include "raw_mono/presets.h"
#include "raw_mono/pixel_sharpen.h"
#include "raw_mono/zone_moves.h"

#include <string>

struct Options;  // forward-declare

namespace raw_mono {

struct CropRect {
    float left = 0.0f, top = 0.0f, right = 1.0f, bottom = 1.0f; // normalised [0,1]
    bool is_full() const { return left <= 0.0f && top <= 0.0f && right >= 1.0f && bottom >= 1.0f; }
    float width() const { return right - left; }
    float height() const { return bottom - top; }
};

struct UserParams {
    float ev              = 0.0f;
    ToneCurve base_curve  = preset_flat.curve;
    ParametricAdjust parametric;
    float contrast        = 0.0f;
    float soft_contrast       = 0.0f;   // -1.0 to +1.0, soft S-curve contrast
    float tonal_shift         = 0.0f;   // -1.0 to +1.0, tone-aware brightness
    float lift_whites     = 0.0f;   // 0.0 to 2.0, push highlights brighter (LUT modifier)
    float deepen_blacks   = 0.0f;   // 0.0 to 2.0, push shadows darker (LUT modifier)
    ZoneParams zones;               // Zones tool: moves of single zones and of the groups
    float clarity         = 0.0f;
    bool  clarity_enabled = false;  // derived from clarity != 0 on load
    float clarity_radius  = 60.0f;
    StructureParams structure;
    FineDetailsParams fine_details;
    LocalContrastParams local_contrast;
    WaveletCbDLParams wavelet_cbdl;
    SplitToneParams split_tone;
    std::string filter_name = "neutral";
    float filter_strength = 1.0f;
    float filter_weights[3] = {1.0f, 1.0f, 1.0f};  // R, G, B channel weights
    float channel_brightness[3] = {0.0f, 0.0f, 0.0f};  // per-channel EV offset
    float gain_ceiling = 0.0f;  // asymmetric soft ceiling on filter gain (>1 only); 0 = disabled
    HueMixParams hue_mix;       // per-hue-band EV (red … magenta); all 0 = off
    bool  denoise_enabled     = false;  // master toggle for denoise
    float denoise_strength    = 1.0f;   // range 0.0–2.0 (applied when enabled)
    DenoiseMode denoise_mode  = DenoiseMode::wavelet;
    bool  denoise_edge_aware  = true;   // edge-aware wavelet decomposition
    float denoise_sigma       = 0.0f;   // explicit noise sigma; 0 = estimate
    int   nlm_patch           = 3;      // NLM patch radius
    int   nlm_search          = 10;     // NLM search radius
    bool  sharpen_enabled     = false;  // master toggle for sharpening
    float sharpen_sigma       = 0.5f;   // manual radius, used when sharpen_auto is off
    int   sharpen_iterations  = 5;      // range 1–20
    bool  sharpen_auto        = true;   // estimate sigma from the raw data
    float sharpen_damping     = 0.0f;   // 0 = full deconvolution, 1 = none
    float sharpen_range_sigma = 0.02f;  // bilateral adjoint; 0 = Gaussian
    bool  pixel_sharpen_enabled = true;  // 3x3 pixel-scale sharpen (after capture sharpen)
    float pixel_sharpen_amount  = PIXEL_SHARPEN_DEFAULT;  // range 0.0–0.4
    float chroma_denoise      = 0.0f;   // gain-map smoothing, range 0.0–3.0
    bool  shake_enabled       = false;   // undo camera shake
    float shake_strength      = 1.0f;    // 0.0–1.0 (0 = as shot)
    float shake_grain         = 0.5f;    // 0.0–1.0, share of the noise put back
    bool  dehaze_enabled      = false;   // master toggle for dehaze
    float dehaze_strength     = 0.0f;    // 0.0–1.0 (applied when enabled)
    float dehaze_distance     = 0.2f;    // 0.0–1.0 (depth limit)
    bool dehaze_active() const { return dehaze_enabled && dehaze_strength > 0.0f; }
    bool  lens_correction     = false;   // LensFun profiled correction (default off)
    GeometryParams geometry;
    AdaptiveDenoiseParams adaptive_denoise;
    GrainParams grain;
    CoatingParams coating;
    CropRect crop;
    int crop_aspect = 0;  // 0=Free, 1=Original, 2=1:1, 3=4:3, 4=3:2, 5=16:9
};

struct DisplayParams {
    float base_gain      = 1.0f;  // from auto-exposure or manual --exposure
    float black_point    = 0.0f;  // preset output black
    float white_point    = 1.0f;  // preset output white
    uint64_t image_seed  = 0;     // filename hash for deterministic grain
    DetailNoise detail_noise;    // of the linear scene; keeps Structure and
                                 // Clarity from boosting noise (not valid =
                                 // every pixel counts as detail)
    ZoneParams mask_zones;       // Zones setting of the mask being rendered, on
                                 // top of user.zones (with_mask_deltas)
    int llf_mode         = 0;    // DEBUG: 0=FLLF, 1=naive, 2=Fourier
    UserParams user;

    ZoneMoves zone_moves() const
    {
        return raw_mono::zone_moves(mask_zones, raw_mono::zone_moves(user.zones));
    }
};

// The edit to render: the saved edit (or, without one, the preset), then
// --preset over a saved edit, then every edit option given on the command
// line.  This is the only place command-line edits reach UserParams.
UserParams resolve_user_params(const Options& opts, const UserParams* saved);

// Display params around an already resolved edit: preset black/white point,
// grain seed, and base gain (manual --exposure or auto-exposure on scene).
DisplayParams compute_display_params(const MonoImage& scene, const Options& opts,
                                     const UserParams& user);

// True if the edit boosts Structure or Clarity, the modules that need
// DisplayParams::detail_noise.
bool uses_detail_noise(const UserParams& u);

// Apply full display chain to a working copy.
// Total gain = base_gain * 2^user.ev.
void apply_display_chain(MonoImage& working, const DisplayParams& dp);

// Cached overload: reuses intermediate results when only downstream params change.
struct PipelineCache;
void apply_display_chain(MonoImage& working, const DisplayParams& dp,
                         PipelineCache* cache, const Progress& progress = {});

// Width in pixels of the output (cropped) frame, for an image of
// image_width pixels on which the display chain runs uncropped. Grain size
// is relative to this width.
float grain_output_width(const DisplayParams& dp, int image_width);

// Crop a MonoImage to the region specified by a normalised CropRect.
MonoImage crop_image(const MonoImage& src, const CropRect& crop);

} // namespace raw_mono
