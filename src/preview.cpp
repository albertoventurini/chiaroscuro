#include "raw_mono/preview.h"
#include "raw_mono/coating.h"
#include "raw_mono/grain.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/jpeg_writer.h"
#include "raw_mono/filters.h"
#include "raw_mono/denoise.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/demosaic_common.h"
#include "denoise_wavelet_gpu.h"
#include "raw_mono/dehaze.h"
#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/lens_correction.h"
#include "raw_mono/geometry.h"
#include "raw_mono/fourier_local_laplacian.h"
#include "display_processing.h"
#include "mask_composite.h"
#include "viewport_region.h"
#include "pipeline_runner.h"
#include "pyramid.h"
#include "sidecar.h"
#include "raw_mono/tiff_import.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <variant>

#if HAS_PREVIEW

#include "engine_state.h"
#include "icon_data.h"
#include "logo_data.h"
#include "preview_layout.h"
#include "preview_crop.h"
#include "preview_theme.h"
#include "compute_dispatch.h"
#include "file_dialogs.h"

#include <SDL3/SDL.h>
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace raw_mono {

// Create an RGBA8 GPU texture from the embedded grayscale logo data.
static SDL_GPUTexture* create_logo_texture(SDL_GPUDevice* device) {
    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = LOGO_WIDTH;
    info.height = LOGO_HEIGHT;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;

    SDL_GPUTexture* tex = SDL_CreateGPUTexture(device, &info);
    if (!tex) return nullptr;

    // Upload: expand grayscale to RGBA
    const Uint32 rgba_size = LOGO_WIDTH * LOGO_HEIGHT * 4;
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = rgba_size;
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);
    if (!tbuf) { SDL_ReleaseGPUTexture(device, tex); return nullptr; }

    auto* dst = static_cast<unsigned char*>(SDL_MapGPUTransferBuffer(device, tbuf, false));
    for (int i = 0; i < LOGO_WIDTH * LOGO_HEIGHT; ++i) {
        unsigned char g = LOGO_PIXELS[i];
        dst[i * 4 + 0] = g;
        dst[i * 4 + 1] = g;
        dst[i * 4 + 2] = g;
        dst[i * 4 + 3] = 255;
    }
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo src = {};
    src.transfer_buffer = tbuf;
    src.pixels_per_row = LOGO_WIDTH;

    SDL_GPUTextureRegion dst_region = {};
    dst_region.texture = tex;
    dst_region.w = LOGO_WIDTH;
    dst_region.h = LOGO_HEIGHT;
    dst_region.d = 1;

    SDL_UploadToGPUTexture(cp, &src, &dst_region, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);

    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    return tex;
}

// Soft ceiling: identity for g <= 1, asymptotes to `ceiling` for g > 1.
// Used by both apply_debug_view (visualisation) and apply_cached_gain
// (display-time application). Must match the math in colour_filter.cpp's
// soft_ceiling_above_one — keep them in sync.
static inline float gain_soft_ceiling(float g, float ceiling) {
    if (ceiling <= 1.0f || g <= 1.0f) return g;
    float excess     = g - 1.0f;
    float max_excess = ceiling - 1.0f;
    return 1.0f + (excess * max_excess) / (max_excess + excess);
}

// Apply debug view: overwrite working image with a visualization.
// Writes display-referred [0,1] sRGB values directly (post-display-chain).
static void apply_debug_view(MonoImage& working, int debug_view,
                             const DemosaicRgbImage& base_rgb,
                             const std::vector<float>& gain_map,
                             const std::vector<float>& denoise_weight,
                             float filter_strength,
                             float gain_ceiling)
{
    if (debug_view <= 0 || base_rgb.data.empty()) return;

    const int w = base_rgb.width;
    const int h = base_rgb.height;
    const size_t n = static_cast<size_t>(w) * h;
    const float wl = base_rgb.white_level;
    constexpr float kr = 0.2126f, kg = 0.7152f, kb = 0.0722f;

    working.width = w;
    working.height = h;
    working.white_level = 1.0f;
    working.data.resize(n);

    if (debug_view == 1 && !gain_map.empty()) {
        // Gain map: 1.0 = mid-grey (0.5), >1 brighter, <1 darker.
        // Apply strength then ceiling so the visualisation matches the
        // gain that actually multiplies the mono pixel downstream.
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float g = (filter_strength == 1.0f) ? gain_map[i]
                        : std::pow(gain_map[i], filter_strength);
            g = gain_soft_ceiling(g, gain_ceiling);
            working.data[i] = std::clamp(g * 0.5f, 0.0f, 1.0f);
        }
    } else if (debug_view == 4) {
        // Denoise mask: white = fully denoised, black = untouched.
        const bool have = denoise_weight.size() == n;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            working.data[i] = have ? denoise_weight[i] : 0.0f;
    } else if (debug_view == 2 || debug_view == 3) {
        // Cb or Cr: auto-scale to fill display range
        // First pass: find min/max chroma value
        float c_min = 1e30f, c_max = -1e30f;
        for (size_t i = 0; i < n; ++i) {
            float r = base_rgb.data[i * 3 + 0];
            float g = base_rgb.data[i * 3 + 1];
            float b = base_rgb.data[i * 3 + 2];
            float y = kr * r + kg * g + kb * b;
            float c = (debug_view == 2) ? (b - y) : (r - y);
            c_min = std::min(c_min, c);
            c_max = std::max(c_max, c);
        }
        float c_range = std::max(c_max - c_min, 1e-6f);
        float c_inv = 1.0f / c_range;

        // Second pass: normalize to [0,1]
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            float r = base_rgb.data[i * 3 + 0];
            float g = base_rgb.data[i * 3 + 1];
            float b = base_rgb.data[i * 3 + 2];
            float y = kr * r + kg * g + kb * b;
            float c = (debug_view == 2) ? (b - y) : (r - y);
            working.data[i] = (c - c_min) * c_inv;
        }
    }
}

// Compute direct (unsmoothed) gain map for interactive filter switching.
// Returns per-pixel gain values (strength=1). Caller applies pow() for strength.
static std::vector<float> compute_direct_gain(
    const DemosaicRgbImage& rgb, const float filter_weights[3],
    const float* channel_brightness = nullptr,
    float gain_ceiling = 0.0f)
{
    return compute_colour_gain_map(rgb, filter_weights,
                                   channel_brightness, gain_ceiling);
}

// Apply a cached smooth gain map with strength exponent and asymmetric ceiling.
// out = neutral * soft_ceiling(pow(cached_gain, strength), ceiling), clamped.
// The ceiling MUST be applied after the strength exponent — applying it
// before would let strength re-amplify the brightening past the cap.
static void apply_cached_gain(MonoImage& out, const MonoImage& neutral,
                              const std::vector<float>& smooth_gain,
                              float strength, float gain_ceiling)
{
    const size_t N = neutral.data.size();
    const float wl = neutral.white_level;
    out.width = neutral.width;
    out.height = neutral.height;
    out.white_level = wl;
    out.data.resize(N);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; ++i) {
        float g = (strength == 1.0f) ? smooth_gain[i]
                                     : std::pow(smooth_gain[i], strength);
        g = gain_soft_ceiling(g, gain_ceiling);
        out.data[i] = std::clamp(neutral.data[i] * g, 0.0f, wl);
    }
}

// Compute crop dimensions and center in display space (orientation-aware).
static void crop_display_dims(const ViewState& v, const CropRect& c,
                              float& dw, float& dh, float& dcx, float& dcy)
{
    float tex_cx = (c.left + c.right) * 0.5f * v.img_w;
    float tex_cy = (c.top + c.bottom) * 0.5f * v.img_h;
    switch (v.orientation) {
    default:
    case 1:
        dcx = tex_cx; dcy = tex_cy;
        dw = c.width() * v.img_w; dh = c.height() * v.img_h;
        break;
    case 3:
        dcx = v.img_w - tex_cx; dcy = v.img_h - tex_cy;
        dw = c.width() * v.img_w; dh = c.height() * v.img_h;
        break;
    case 6:
        dcx = v.img_h - tex_cy; dcy = tex_cx;
        dw = c.height() * v.img_h; dh = c.width() * v.img_w;
        break;
    case 8:
        dcx = tex_cy; dcy = v.img_w - tex_cx;
        dw = c.height() * v.img_h; dh = c.width() * v.img_w;
        break;
    }
}

// Set the view region to match the current state (crop or full image)
// and reset zoom/pan to fit it.
static void fit_view(ViewState& v, const CropRect& crop, bool crop_mode)
{
    if (!crop_mode && !crop.is_full()) {
        float crop_dw, crop_dh, dcx, dcy;
        crop_display_dims(v, crop, crop_dw, crop_dh, dcx, dcy);
        v.set_view_region(dcx, dcy, crop_dw, crop_dh);
    } else {
        v.clear_view_region();
    }
    v.reset();
}

// ── Extracted engine functions ──

// Initialize all per-image state after a successful load + GPU init.
static void init_image_state(EngineState& es, const char* file_path)
{
    auto& pi = *es.image;
    DisplayParams& dp = pi.display_params;

    // Stabilise preset_name pointer after move (SSO invalidation)
    if (!pi.preset_name_storage.empty())
        pi.opts.preset_name = pi.preset_name_storage.c_str();

    // Recreate DrawState bound to image's display params
    es.ds = std::make_unique<DrawState>(DrawState{dp});
    es.ds->has_image = true;
    std::memset(es.ds->hist, 0, sizeof(es.ds->hist));

    // Store owned copy of the file path
    if (file_path)
        es.ds->file_path = file_path;

    // Sidecar state (--no-sidecar disables both loading and saving)
    if (file_path && !pi.opts.no_sidecar)
        es.ds->sidecar_input_path = file_path;
    es.ds->sidecar_opts = &pi.opts;

    // Deterministic grain seed from filename
    if (file_path)
        es.ds->dp.image_seed = std::hash<std::string>{}(std::string(file_path));
    es.ds->current_preset = pi.opts.preset_name ? pi.opts.preset_name : "standard";

    // Lens correction status
    es.ds->lens_correction_available = pi.lens_correction_applied;
    if (pi.lens_correction_applied)
        es.ds->lens_profile_info = pi.lens_profile_lens;

    // Filter state
    es.ds->rgb_ref = pi.has_rgb ? &pi.rgb : nullptr;
    es.ds->neutral_mono = pi.has_rgb ? &pi.filter_neutral : nullptr;
    es.ds->filter_interactive = (es.ds->rgb_ref != nullptr && es.ds->neutral_mono != nullptr);
    es.ds->current_filter = (pi.opts.filter) ? std::string(pi.opts.filter->name) : "neutral";
    es.ds->dp.user.filter_name = es.ds->current_filter;
    if (pi.opts.filter) {
        es.ds->dp.user.filter_weights[0] = pi.opts.filter->weights[0];
        es.ds->dp.user.filter_weights[1] = pi.opts.filter->weights[1];
        es.ds->dp.user.filter_weights[2] = pi.opts.filter->weights[2];
        es.ds->dp.user.channel_brightness[0] = pi.opts.filter->brightness[0];
        es.ds->dp.user.channel_brightness[1] = pi.opts.filter->brightness[1];
        es.ds->dp.user.channel_brightness[2] = pi.opts.filter->brightness[2];
    }

    // Initialize edit history
    EditHistory* init_hist = !pi.history.entries.empty() ? &pi.history : nullptr;
    if (init_hist && !init_hist->entries.empty()) {
        es.ds->history = std::move(*init_hist);
        if (es.ds->history.current >= 0)
            restore_snapshot(*es.ds, es.ds->history.entries[es.ds->history.current].snapshot);
        fit_view(es.view, dp.user.crop, false);
    } else {
        es.ds->history.push(capture_snapshot(*es.ds), "Initial");
    }

    // Reset upstream cache
    es.cached_smooth_gain.clear();
    es.denoised_cache = MonoImage{};
    es.applied_denoise_strength = -1.0f;
    es.applied_denoise_mode     = DenoiseMode::wavelet;
    es.applied_denoise_edge_aware = true;
    es.applied_sharpen_sigma    = -1.0f;
    es.applied_sharpen_iters    = -1;
    es.applied_sharpen_mask     = true;
    es.sharpen_stale            = false;
    es.chroma_denoise_done      = pi.chroma_denoised;
    // If chroma denoise was skipped (neutral filter), pretend it matches the
    // user param so the slider step doesn't trigger a spurious re-run.
    es.applied_chroma_denoise   = es.ds->dp.user.chroma_denoise;
    es.applied_dehaze_strength  = es.ds->dp.user.dehaze_strength;
    es.applied_dehaze_distance  = es.ds->dp.user.dehaze_distance;
    es.applied_lens_correction  = pi.lens_correction_applied;
    // Ensure pre_dehaze_rgb is available for interactive re-apply
    if (pi.has_rgb && pi.pre_dehaze_rgb.data.empty())
        pi.pre_dehaze_rgb = pi.base_rgb;

    // Set up filtered_scene and preview_scene
    es.filtered_scene = pi.mono;
    if (pi.opts.filter) {
        es.applied_weights[0] = pi.opts.filter->weights[0];
        es.applied_weights[1] = pi.opts.filter->weights[1];
        es.applied_weights[2] = pi.opts.filter->weights[2];
        es.applied_brightness[0] = pi.opts.filter->brightness[0];
        es.applied_brightness[1] = pi.opts.filter->brightness[1];
        es.applied_brightness[2] = pi.opts.filter->brightness[2];
    } else {
        es.applied_brightness[0] = 0.0f;
        es.applied_brightness[1] = 0.0f;
        es.applied_brightness[2] = 0.0f;
    }

    // View state
    int orientation = pi.orientation();
    es.view.img_w = pi.mono.width;
    es.view.img_h = pi.mono.height;
    es.view.orientation = orientation;
    {
        int ww, wh;
        SDL_GetWindowSize(es.window, &ww, &wh);
        es.view.win_w = ww;
        es.view.win_h = wh;
    }
    es.view.clear_view_region();
    es.view.reset();

    es.active_texture = es.gpu.texture;

    // Reset GPU display chain state
    es.gpu_chain_active = false;
    es.dc = {};
    es.mc = {};
    es.mc.overlay_idx = -1;
    es.overlay_spare_mask_idx = -1;
    es.prev_lut_dirty = true;
    es.deferred_compute = false;
}

// ── Progressive refinement helpers ──────────────────────────────────

static bool is_raw_file(const std::string& path) {
    return raw_mono::detect_input_type(path.c_str()) != raw_mono::InputFileType::tiff;
}

static std::future<ProcessedImage> refine_future;

static void launch_refinement(EngineState& es, const std::string& path,
                              const Options& opts) {
    es.refine_cancel.store(false);
    es.refining = true;
    auto ropts = opts;
    ropts.native_params.cancel_flag = &es.refine_cancel;
    refine_future = std::async(std::launch::async,
        [path, ropts]() {
            return load_and_process(path.c_str(), ropts);
        });
}

static void cancel_refinement(EngineState& es) {
    if (!es.refining) return;
    es.refine_cancel.store(true);
    if (refine_future.valid())
        refine_future.get();  // blocks briefly (cancelled quickly)
    es.refining = false;
}

// Hot-swap refined image data, preserving user state (params, history, zoom).
static void hot_swap_refined(EngineState& es, ProcessedImage refined) {
    auto& pi = *es.image;

    // Swap image data and pipeline opts (so sidecar saves the refined mode)
    pi.opts             = refined.opts;
    pi.mono             = std::move(refined.mono);
    pi.rgb              = std::move(refined.rgb);
    pi.base_rgb         = std::move(refined.base_rgb);
    pi.pre_dehaze_rgb   = std::move(refined.pre_dehaze_rgb);
    pi.raw_demosaic_rgb = std::move(refined.raw_demosaic_rgb);
    pi.filter_neutral   = std::move(refined.filter_neutral);
    pi.has_rgb          = refined.has_rgb;
    pi.baseline_exposure = refined.baseline_exposure;
    pi.lens_correction_applied = refined.lens_correction_applied;
    pi.lens_profile_camera     = std::move(refined.lens_profile_camera);
    pi.lens_profile_lens       = std::move(refined.lens_profile_lens);

    // Update DrawState pointers
    es.ds->rgb_ref = pi.has_rgb ? &pi.rgb : nullptr;
    es.ds->neutral_mono = pi.has_rgb ? &pi.filter_neutral : nullptr;
    es.ds->filter_interactive = (es.ds->rgb_ref && es.ds->neutral_mono);
    es.ds->lens_correction_available = pi.lens_correction_applied;
    if (pi.lens_correction_applied)
        es.ds->lens_profile_info = pi.lens_profile_lens;

    // Reset scene to new mono
    es.filtered_scene = pi.mono;

    // Invalidate all upstream caches (force full reprocessing)
    es.cached_smooth_gain.clear();
    es.denoised_cache = raw_mono::MonoImage{};
    es.applied_denoise_strength = -1.0f;
    es.applied_sharpen_sigma    = -1.0f;
    es.applied_sharpen_iters    = -1;
    es.chroma_denoise_done      = refined.chroma_denoised;
    es.applied_chroma_denoise   = es.ds->dp.user.chroma_denoise;
    es.applied_dehaze_strength  = es.ds->dp.user.dehaze_strength;
    es.applied_dehaze_distance  = es.ds->dp.user.dehaze_distance;
    es.applied_lens_correction  = pi.lens_correction_applied;
    es.sharpen_stale            = false;
    if (pi.has_rgb && pi.pre_dehaze_rgb.data.empty())
        pi.pre_dehaze_rgb = pi.base_rgb;

    // Invalidate GPU display chain
    es.gpu_chain_active = false;
    es.prev_lut_dirty = true;
    es.gpu_llf_dirty = true;
    es.viewport_cache_valid = false;

    // Trigger full reprocessing
    es.ds->dirty = true;
    es.needs_render = true;
}

static void handle_refinement_ready(EngineState& es) {
    if (!es.refining || !refine_future.valid()) return;
    if (refine_future.wait_for(std::chrono::milliseconds(0))
            != std::future_status::ready) {
        es.needs_render = true;  // keep spinner animating
        return;
    }
    ProcessedImage refined = refine_future.get();
    es.refining = false;
    if (refined.mono.data.empty()) return;  // cancelled
    hot_swap_refined(es, std::move(refined));
}

// Two-phase file open. Returns true if caller should continue (skip rest of loop).
static bool handle_pending_open(EngineState& es, Options& opts)
{
    static std::future<ProcessedImage> open_future;

    // Phase 1: kick off background load
    if (!es.pending_open.empty() && !es.open_loading) {
        es.open_loading = true;

        // Cancel any in-flight refinement
        cancel_refinement(es);

        // Save current sidecar before switching
        if (es.image && es.ds->sidecar_save_pending
            && !es.ds->sidecar_input_path.empty() && es.ds->sidecar_opts) {
            save_sidecar(es.ds->sidecar_input_path.c_str(),
                         *es.ds->sidecar_opts, es.ds->history,
                         es.ds->current_preset.c_str(),
                         es.ds->current_filter.c_str());
        }
        // Release old textures and mark UI as image-less so draw code
        // doesn't access freed data while the async load runs.
        if (es.image) {
            release_image_textures(es.gpu);
            es.image.reset();
            es.ds->has_image = false;
            es.ds->rgb_ref = nullptr;
            es.ds->neutral_mono = nullptr;
        }

        // Launch async load (bilinear for RAW files, normal for TIFF)
        std::string path = es.pending_open;  // copy for lambda
        auto load_opts = opts;
        if (is_raw_file(path))
            load_opts.fusion = Options::FusionMode::bilinear;
        open_future = std::async(std::launch::async, [path, load_opts]() {
            if (is_raw_file(path))
                return load_and_process(path.c_str(), load_opts);
            return load_and_process_tiff(path.c_str(), load_opts);
        });

        es.needs_render = true;
        return false;  // fall through to render overlay
    }

    // Phase 2: poll — keep rendering animated overlay
    if (es.open_loading && open_future.valid()) {
        if (open_future.wait_for(std::chrono::milliseconds(0))
                != std::future_status::ready) {
            es.needs_render = true;  // keep animating
            return false;
        }

        // Future ready — harvest result on main thread
        try {
            es.image = std::make_unique<ProcessedImage>(open_future.get());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
        }

        // GPU init + UI state setup (must be on main thread)
        if (es.image && !init_gpu_textures(es.gpu, es.image->mono.width, es.image->mono.height)) {
            std::fprintf(stderr, "Error: GPU texture init failed.\n");
            es.image.reset();
        }
        if (es.image) {
            init_image_state(es, es.pending_open.c_str());
        } else {
            es.ds = std::make_unique<DrawState>(DrawState{es.empty_dp});
            es.ds->has_image = false;
        }

        // Launch background refinement for RAW files
        if (es.image && is_raw_file(es.pending_open))
            launch_refinement(es, es.pending_open, opts);

        es.pending_open.clear();
        es.open_loading = false;
        es.needs_render = true;
        return true;
    }

    return false;
}

// Handle pending JPEG export from export dialog.
static void handle_pending_export(EngineState& es)
{
    auto& ex = es.ds->export_settings;
    if (ex.do_export && !ex.output_path.empty() && es.image) {
        ex.do_export = false;
        SDL_SetCursor(es.wait_cursor);
        SDL_PumpEvents();
        export_image(*es.image, es.ds->masks, ex.output_path.c_str(),
                     es.ds->file_path.c_str(),
                     true, ex.quality, ex.scale,
                     es.image->opts.clip, es.image->opts.output_bits);
        SDL_SetCursor(SDL_GetDefaultCursor());
        es.needs_render = true;
    }
    ex.do_export = false;
}

// Reprocess image if dirty: filter changes, GPU/CPU display chain, histogram.
static void reprocess_if_dirty(EngineState& es)
{
    if (!es.image || !es.ds->dirty) return;

    auto& pi = *es.image;
    DisplayParams& dp = pi.display_params;

    // ── Upstream chain: lens correction → chroma denoise → denoise → filter → sharpen ──
    {
        bool upstream_rebuilt = false;

        // Step -1: Lens correction toggle (skip during interaction — expensive)
        bool lens_changed = (es.ds->dp.user.lens_correction != es.applied_lens_correction);
        if (lens_changed && !es.ds->interacting && pi.has_rgb
            && !pi.raw_demosaic_rgb.data.empty()) {
            SDL_SetCursor(es.wait_cursor);
            SDL_PumpEvents();
            bool want_lc = es.ds->dp.user.lens_correction;
            if (want_lc && es.ds->lens_correction_available) {
                // Re-apply lens correction from raw demosaic
                DemosaicRgbImage corrected = pi.raw_demosaic_rgb;
                apply_lens_correction(
                    corrected,
                    pi.metadata.make, pi.metadata.model,
                    pi.metadata.lens_make, pi.metadata.lens_model,
                    pi.metadata.focal_length, pi.metadata.aperture);
                pi.pre_dehaze_rgb = std::move(corrected);
            } else {
                // Revert to uncorrected
                pi.pre_dehaze_rgb = pi.raw_demosaic_rgb;
            }
            pi.base_rgb = pi.pre_dehaze_rgb;
            // Rebuild neutral mono from new base_rgb
            pi.filter_neutral = desaturate_rgb(pi.base_rgb);
            es.ds->neutral_mono = &pi.filter_neutral;
            // Force full downstream rebuild
            es.applied_lens_correction = want_lc;
            es.applied_dehaze_strength = -1.0f;
            es.applied_dehaze_distance = -1.0f;
            es.applied_chroma_denoise = -1.0f;
            es.applied_denoise_strength = -1.0f;
            es.cached_smooth_gain.clear();
            es.denoised_cache = MonoImage{};
            es.sharpen_stale = true;
            upstream_rebuilt = true;
            SDL_SetCursor(SDL_GetDefaultCursor());
        }

        // Step -0.5: Dehaze RGB (skip during interaction — expensive)
        bool dehaze_changed = (es.ds->dp.user.dehaze_strength != es.applied_dehaze_strength
                            || es.ds->dp.user.dehaze_distance != es.applied_dehaze_distance);
        if (dehaze_changed && !es.ds->interacting && pi.has_rgb
            && !pi.pre_dehaze_rgb.data.empty()) {
            SDL_SetCursor(es.wait_cursor);
            es.ds->is_processing = true;
            SDL_PumpEvents();
            float dh_str = es.ds->dp.user.dehaze_strength;
            float dh_dist = es.ds->dp.user.dehaze_distance;
            pi.base_rgb = pi.pre_dehaze_rgb;  // restore clean copy
            if (dh_str > 0.0f)
                raw_mono::dehaze_rgb(pi.base_rgb, dh_str, dh_dist);
            // Rebuild neutral mono
            pi.filter_neutral = desaturate_rgb(pi.base_rgb);
            es.ds->neutral_mono = &pi.filter_neutral;
            // Cascade invalidation
            es.applied_dehaze_strength = dh_str;
            es.applied_dehaze_distance = dh_dist;
            es.applied_chroma_denoise = -1.0f;
            es.applied_denoise_strength = -1.0f;
            es.cached_smooth_gain.clear();
            es.denoised_cache = MonoImage{};
            es.sharpen_stale = true;
            upstream_rebuilt = true;
            es.ds->is_processing = false;
            SDL_SetCursor(SDL_GetDefaultCursor());
        }

        // Step -0.25: Adaptive denoise RGB (skip during interaction — expensive)
        {
            const auto& adp = es.ds->dp.user.adaptive_denoise;
            // Simple hash of all adaptive denoise params
            uint64_t ad_hash = 0;
            if (adp.is_active()) {
                std::uint32_t bits;
                auto hf = [&](float f) -> uint64_t {
                    std::memcpy(&bits, &f, sizeof(bits));
                    return static_cast<uint64_t>(bits);
                };
                ad_hash = hf(adp.smooth_denoise);
                ad_hash = ad_hash * 6364136223846793005ULL + hf(adp.shadow_denoise);
                ad_hash = ad_hash * 6364136223846793005ULL + hf(adp.shadow_threshold);
                ad_hash = ad_hash * 6364136223846793005ULL + hf(adp.detail_protect);
                ad_hash = ad_hash * 6364136223846793005ULL + hf(adp.structure_radius);
                ad_hash = ad_hash * 6364136223846793005ULL + hf(adp.detail_threshold);
                ad_hash |= 1; // ensure non-zero when active
            }
            bool ad_changed = (ad_hash != es.applied_adaptive_denoise_hash);
            if (ad_changed && !es.ds->interacting && pi.has_rgb
                && !pi.pre_dehaze_rgb.data.empty()) {
                SDL_SetCursor(es.wait_cursor);
                es.ds->is_processing = true;
                SDL_PumpEvents();
                // Restore from pre-dehaze and re-apply dehaze
                pi.base_rgb = pi.pre_dehaze_rgb;
                if (es.ds->dp.user.dehaze_strength > 0.0f)
                    raw_mono::dehaze_rgb(pi.base_rgb,
                                         es.ds->dp.user.dehaze_strength,
                                         es.ds->dp.user.dehaze_distance);
                // Apply adaptive denoise on RGB
                es.adaptive_denoise_weight.clear();
                if (adp.is_active())
                    raw_mono::adaptive_denoise_rgb(pi.base_rgb, adp,
                                                   &es.adaptive_denoise_weight);
                // Rebuild neutral mono
                pi.filter_neutral = desaturate_rgb(pi.base_rgb);
                es.ds->neutral_mono = &pi.filter_neutral;
                // Cascade invalidation
                es.applied_adaptive_denoise_hash = ad_hash;
                es.applied_chroma_denoise = -1.0f;
                es.applied_denoise_strength = -1.0f;
                es.cached_smooth_gain.clear();
                es.denoised_cache = MonoImage{};
                es.sharpen_stale = true;
                upstream_rebuilt = true;
                es.ds->is_processing = false;
                SDL_SetCursor(SDL_GetDefaultCursor());
            }
        }

        // Step 0: Chroma denoise RGB (skip during interaction — expensive)
        bool chroma_changed = (es.ds->dp.user.chroma_denoise != es.applied_chroma_denoise);
        if (chroma_changed && !es.ds->interacting && pi.has_rgb) {
            SDL_SetCursor(es.wait_cursor);
            es.ds->is_processing = true;
            SDL_PumpEvents();
            float cd = es.ds->dp.user.chroma_denoise;
            pi.rgb = pi.base_rgb;
            if (cd > 0.0f)
                raw_mono::chroma_denoise_rgb_gpu(pi.rgb, cd);
            es.cached_smooth_gain.clear();
            es.applied_chroma_denoise = cd;
            es.chroma_denoise_done = true;
            upstream_rebuilt = true;
            es.ds->is_processing = false;
            SDL_SetCursor(SDL_GetDefaultCursor());
        }

        // Step 1: Denoise (skip during interaction)
        float eff_denoise = es.ds->dp.user.denoise_enabled ? es.ds->dp.user.denoise_strength : 0.0f;
        auto eff_mode = es.ds->dp.user.denoise_mode;
        bool eff_eaw = es.ds->dp.user.denoise_edge_aware;
        bool denoise_changed = (eff_denoise != es.applied_denoise_strength)
                             || (eff_mode != es.applied_denoise_mode)
                             || (eff_eaw != es.applied_denoise_edge_aware);
        if (denoise_changed && !es.ds->interacting && es.ds->neutral_mono) {
            SDL_SetCursor(es.wait_cursor);
            SDL_PumpEvents();
            float str = eff_denoise;
            if (str > 0.0f) {
                raw_mono::DenoiseParams dp_dn;
                dp_dn.strength = str;
                dp_dn.mode = eff_mode;
                dp_dn.edge_aware = eff_eaw;
                auto t_dn0 = std::chrono::steady_clock::now();
                const char* dn_label = nullptr;

                // For wavelet mode, try GPU first
                if (eff_mode == raw_mono::DenoiseMode::wavelet) {
                    float sigma = raw_mono::estimate_sigma(*es.ds->neutral_mono, dp_dn);
                    raw_mono::WaveletDenoiseParams wp;
                    wp.strength = str;
                    wp.edge_aware = eff_eaw;
                    es.denoised_cache = raw_mono::denoise_wavelet_gpu(
                        *es.ds->neutral_mono, sigma, wp);
                    if (!es.denoised_cache.data.empty()) {
                        dn_label = "Wavelet (GPU)";
                    } else {
                        // GPU unavailable — fall back to CPU
                        es.denoised_cache = raw_mono::denoise(*es.ds->neutral_mono, dp_dn);
                        dn_label = "Wavelet";
                    }
                } else {
                    es.denoised_cache = raw_mono::denoise(*es.ds->neutral_mono, dp_dn);
                    dn_label =
                        (eff_mode == raw_mono::DenoiseMode::bm3d_gpu) ? "BM3D (GPU)" :
                        (eff_mode == raw_mono::DenoiseMode::bm3d)     ? "BM3D (CPU)" :
                        (eff_mode == raw_mono::DenoiseMode::nlm)      ? "NLM" :
                                                                        "Wavelet";
                }

                auto t_dn1 = std::chrono::steady_clock::now();
                double dn_ms = std::chrono::duration<double, std::milli>(t_dn1 - t_dn0).count();
                std::printf("  [timing] Denoise %-14s %7.1f ms\n", dn_label, dn_ms);
            } else {
                es.denoised_cache = MonoImage{};
            }
            es.applied_denoise_strength = str;
            es.applied_denoise_mode = eff_mode;
            es.applied_denoise_edge_aware = eff_eaw;
            upstream_rebuilt = true;
            es.sharpen_stale = true;
            SDL_SetCursor(SDL_GetDefaultCursor());
        }

        // Step 2: Filter gain
        const MonoImage& effective_neutral =
            (!es.denoised_cache.data.empty()) ? es.denoised_cache : *es.ds->neutral_mono;

        const float* uw = es.ds->dp.user.filter_weights;
        const float* ub = es.ds->dp.user.channel_brightness;
        const float ugc = es.ds->dp.user.gain_ceiling;
        bool filter_changed = es.ds->filter_interactive
            && (uw[0] != es.applied_weights[0]
             || uw[1] != es.applied_weights[1]
             || uw[2] != es.applied_weights[2]
             || ub[0] != es.applied_brightness[0]
             || ub[1] != es.applied_brightness[1]
             || ub[2] != es.applied_brightness[2]
             || ugc != es.applied_gain_ceiling
             || es.ds->dp.user.filter_strength != es.applied_strength);

        if (filter_changed || upstream_rebuilt) {
            bool brightness_active = (ub[0] != 0.0f || ub[1] != 0.0f || ub[2] != 0.0f);
            bool is_neutral = (uw[0] == uw[1] && uw[1] == uw[2]) && !brightness_active;

            // On-demand chroma denoise: run when a non-neutral filter is first
            // applied and we haven't evaluated the chroma denoise step yet.
            if (!es.chroma_denoise_done && !is_neutral && pi.has_rgb) {
                float cd = es.ds->dp.user.chroma_denoise;
                if (cd > 0.0f) {
                    SDL_SetCursor(es.wait_cursor);
                    es.ds->is_processing = true;
                    SDL_PumpEvents();
                    pi.rgb = pi.base_rgb;
                    raw_mono::chroma_denoise_rgb_gpu(pi.rgb, cd);
                    es.cached_smooth_gain.clear();
                    es.applied_chroma_denoise = cd;
                    es.ds->is_processing = false;
                    SDL_SetCursor(SDL_GetDefaultCursor());
                }
                es.chroma_denoise_done = true;
            }

            // The cached gain map is strength=1, ceiling-free. Both strength
            // and ceiling are applied per-pixel at display time, so changing
            // only those does not require recomputing the cache.
            bool need_gain_recompute = (uw[0] != es.applied_weights[0]
                                     || uw[1] != es.applied_weights[1]
                                     || uw[2] != es.applied_weights[2]
                                     || ub[0] != es.applied_brightness[0]
                                     || ub[1] != es.applied_brightness[1]
                                     || ub[2] != es.applied_brightness[2]);
            if (need_gain_recompute || (es.cached_smooth_gain.empty() && !is_neutral)) {
                SDL_SetCursor(es.wait_cursor);
                SDL_PumpEvents();
                if (!is_neutral) {
                    es.cached_smooth_gain = compute_direct_gain(
                        *es.ds->rgb_ref, uw, ub);
                } else {
                    es.cached_smooth_gain.clear();
                }
            }

            if (!es.cached_smooth_gain.empty()) {
                apply_cached_gain(es.filtered_scene, effective_neutral,
                                  es.cached_smooth_gain,
                                  es.ds->dp.user.filter_strength,
                                  es.ds->dp.user.gain_ceiling);
            } else {
                es.filtered_scene = effective_neutral;
            }

            es.applied_weights[0] = uw[0];
            es.applied_weights[1] = uw[1];
            es.applied_weights[2] = uw[2];
            es.applied_brightness[0] = ub[0];
            es.applied_brightness[1] = ub[1];
            es.applied_brightness[2] = ub[2];
            es.applied_gain_ceiling = ugc;
            es.applied_strength = es.ds->dp.user.filter_strength;
            es.ds->current_filter = es.ds->dp.user.filter_name;
            es.sharpen_stale = true;
            upstream_rebuilt = true;
            SDL_SetCursor(SDL_GetDefaultCursor());
            if (need_gain_recompute) {
                es.gpu_chain_active = false;
            }
        }

        // Step 3: Capture sharpen (skip during interaction)
        float eff_sharpen = es.ds->dp.user.sharpen_enabled ? es.ds->dp.user.sharpen_sigma : 0.0f;
        bool sharpen_params_changed =
            (eff_sharpen != es.applied_sharpen_sigma
          || es.ds->dp.user.sharpen_iterations != es.applied_sharpen_iters
          || es.ds->dp.user.sharpen_mask != es.applied_sharpen_mask);

        if ((sharpen_params_changed || es.sharpen_stale) && !es.ds->interacting) {
            // If only sharpen params changed (not upstream), rebuild filtered_scene
            // from filter cache to remove previously baked-in sharpening
            if (sharpen_params_changed && !es.sharpen_stale) {
                if (!es.cached_smooth_gain.empty()) {
                    apply_cached_gain(es.filtered_scene, effective_neutral,
                                      es.cached_smooth_gain,
                                      es.ds->dp.user.filter_strength,
                                      es.ds->dp.user.gain_ceiling);
                } else {
                    es.filtered_scene = effective_neutral;
                }
            }

            float sig = eff_sharpen;
            if (sig > 0.0f) {
                SDL_SetCursor(es.wait_cursor);
                SDL_PumpEvents();
                raw_mono::CaptureSharpParams sp;
                sp.sigma      = sig;
                sp.iterations = es.ds->dp.user.sharpen_iterations;
                sp.noise_mask = es.ds->dp.user.sharpen_mask;
                raw_mono::capture_sharpen(es.filtered_scene, sp);
                SDL_SetCursor(SDL_GetDefaultCursor());
            }
            es.applied_sharpen_sigma = sig;
            es.applied_sharpen_iters = es.ds->dp.user.sharpen_iterations;
            es.applied_sharpen_mask  = es.ds->dp.user.sharpen_mask;
            es.sharpen_stale = false;
            upstream_rebuilt = true;
        }

        // Step 4: Downsample if upstream changed
        if (upstream_rebuilt) {
            es.ds->dirty = true;
            es.ds->hist_dirty = true;
            es.viewport_cache_valid = false;
            es.display_cache.invalidate();
            if (es.gpu_chain_active) {
                upload_texture(es.gpu, es.filtered_scene.data.data(), false);
                es.applied_geometry_gpu = {};  // force geometry re-dispatch
                es.geometry_lanczos_done = false;
            }
        }
    }

    // Grain size is relative to the cropped width: a crop change (which
    // otherwise only redraws the overlay) must re-render the grain.
    if (es.ds->dp.user.grain.is_active()
        && es.ds->dp.user.crop.width() != es.grain_crop_width) {
        es.grain_crop_width = es.ds->dp.user.crop.width();
        es.ds->dirty = true;
    }

    uint64_t now = SDL_GetTicks();
    if (es.ds->dirty && (now - es.last_process_time >= PROCESS_INTERVAL_MS)) {
        // Histogram always reflects full display chain — recompute whenever dirty
        es.ds->hist_dirty = true;
        es.prev_lut_dirty = es.ds->curve_lut_dirty || es.ds->hist_dirty;

        bool need_cpu = needs_cpu_fallback(dp);

        // GPU Fourier LLF handles fine details + local contrast on GPU,
        // so they no longer force CPU fallback in Fourier mode.
        bool gpu_llf_available = dp.llf_mode == 2
            && es.ds->gpu_llf
            && es.gpu.fourier_accumulate_pipeline != nullptr;
        std::printf("  [debug] need_cpu=%d gpu_llf_available=%d llf_mode=%d pipeline=%p\n",
                    need_cpu, gpu_llf_available, dp.llf_mode,
                    static_cast<void*>(es.gpu.fourier_accumulate_pipeline));
        if (need_cpu && gpu_llf_available) {
            // Fine details + local contrast handled by GPU Fourier LLF
            // — no CPU-only controls remain.
            need_cpu = false;
            std::printf("  [debug] overridden need_cpu=%d\n", need_cpu);
        }
        int gpu_mask_count = 0;
        struct ActiveMask { int idx; };
        std::vector<ActiveMask> active_masks;

        for (int mi = 0; !need_cpu && mi < static_cast<int>(es.ds->masks.masks.size()); ++mi) {
            auto& m = es.ds->masks.masks[mi];
            if (!m.enabled || m.shapes.empty() || m.adjustments.is_zero()) continue;
            if (m.adjustments.clarity != 0.0f || !m.adjustments.structure.is_zero()
                || !m.adjustments.fine_details.is_zero() || !m.adjustments.local_contrast.is_zero()) { need_cpu = true; break; }
            active_masks.push_back({mi});
        }
        if (!need_cpu) gpu_mask_count = static_cast<int>(active_masks.size());

        if (!need_cpu) {
            es.viewport_region_active = false;
            bool first_gpu_frame = !es.gpu_chain_active;
            if (first_gpu_frame) {
                upload_texture(es.gpu, es.filtered_scene.data.data(), false);
                es.active_texture = es.gpu.texture;
                es.gpu_chain_active = true;
                es.applied_geometry_gpu = {};  // force geometry re-dispatch
                es.geometry_lanczos_done = false;
            }

            build_tone_lut(es.lut_atlas, GPU_LUT_SIZE,
                           dp.user.base_curve,
                           dp.black_point, dp.white_point);
            apply_region_offsets_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                       dp.user.parametric);
            apply_tonal_shift_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                            dp.user.tonal_shift);
            apply_contrast_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                  dp.user.contrast);
            apply_soft_contrast_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                       dp.user.soft_contrast);
            apply_lift_whites_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                     dp.user.lift_whites);
            apply_deepen_blacks_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                       dp.user.deepen_blacks);

            es.dc.gain = dp.base_gain * std::pow(2.0f, dp.user.ev)
                    / es.filtered_scene.white_level;
            es.dc.bypass = 0.0f;

            es.mc = {};
            es.mc.overlay_idx = -1;
            es.overlay_spare_mask_idx = -1;
            SceneRef scene_ref{es.filtered_scene.data.data(), es.filtered_scene.width, es.filtered_scene.height,
                               es.filtered_scene.white_level};

            float alpha_scale = std::min(1.0f, std::min(
                float(es.view.win_w) / es.filtered_scene.width,
                float(es.view.win_h) / es.filtered_scene.height));
            int alpha_w = std::max(1, int(es.filtered_scene.width * alpha_scale));
            int alpha_h = std::max(1, int(es.filtered_scene.height * alpha_scale));
            bool alpha_resized = (es.gpu.alpha_w != alpha_w || es.gpu.alpha_h != alpha_h);
            ensure_alpha_texture(es.gpu, alpha_w, alpha_h);

            int batch_idx = 0;
            for (int ai = 0; ai < gpu_mask_count && ai < 4; ++ai) {
                auto& mask = es.ds->masks.masks[active_masks[ai].idx];

                float* row = es.lut_atlas + (ai + 1) * GPU_LUT_SIZE;
                build_tone_lut(row, GPU_LUT_SIZE,
                               dp.user.base_curve,
                               dp.black_point, dp.white_point);
                ParametricAdjust combined_pa = dp.user.parametric;
                for (int r = 0; r < NUM_REGIONS; ++r)
                    combined_pa[r] += mask.adjustments.parametric[r];
                apply_region_offsets_to_lut(row, GPU_LUT_SIZE, combined_pa);
                apply_tonal_shift_to_lut(row, GPU_LUT_SIZE,
                    dp.user.tonal_shift + mask.adjustments.tonal_shift);
                apply_contrast_to_lut(row, GPU_LUT_SIZE,
                                      dp.user.contrast + mask.adjustments.contrast);
                apply_soft_contrast_to_lut(row, GPU_LUT_SIZE,
                                           dp.user.soft_contrast + mask.adjustments.soft_contrast);
                apply_lift_whites_to_lut(row, GPU_LUT_SIZE,
                    dp.user.lift_whites + mask.adjustments.lift_whites);
                apply_deepen_blacks_to_lut(row, GPU_LUT_SIZE,
                    dp.user.deepen_blacks + mask.adjustments.deepen_blacks);

                es.mc.gains[ai].gain = es.dc.gain * std::pow(2.0f, mask.adjustments.ev_offset);
                es.mc.gains[ai].has_split_tone = mask.adjustments.split_tone.is_active() ? 1.0f : 0.0f;

                bool was_dirty = mask.alpha_dirty;
                generate_mask_alpha(mask, alpha_w, alpha_h, &scene_ref);
                if (was_dirty || first_gpu_frame || alpha_resized) {
                    upload_alpha_layer(es.gpu, mask.alpha.data(), ai);
                }

                batch_idx++;
            }

            es.mc.mask_count = batch_idx;
            es.mc.use_prev = 0;

            int lut_rows = 1 + batch_idx;
            upload_lut_atlas(es.gpu, es.lut_atlas, lut_rows);

            bool need_structure = !dp.user.structure.is_zero();
            bool need_clarity = dp.user.clarity_enabled && dp.user.clarity != 0.0f;

            ComputeState cs = {};
            cs.first_gpu_frame = first_gpu_frame;
            cs.interacting = es.ds->interacting;
            cs.deferred_compute = es.deferred_compute;
            cs.lut_dirty = es.prev_lut_dirty;
            cs.need_structure = need_structure;
            cs.need_clarity = need_clarity;
            cs.prev_need_structure = es.prev_need_structure;
            cs.prev_need_clarity = es.prev_need_clarity;
            cs.gain = es.dc.gain;
            cs.prev_gain = es.prev_compute_gain;
            cs.clarity_radius = dp.user.clarity_radius;
            cs.prev_clarity_radius = es.prev_clarity_radius;
            cs.structure_radius = dp.user.structure.radius;
            cs.prev_structure_radius = es.prev_structure_radius;

            // Geometry warp dispatch (GPU Lanczos-3 or bilinear)
            {
                bool geo_changed = (es.ds->dp.user.geometry != es.applied_geometry_gpu);
                bool need_quality_upgrade = !es.ds->interacting && !es.geometry_lanczos_done;
                if (geo_changed || (need_quality_upgrade && !es.ds->dp.user.geometry.is_identity())) {
                    if (!es.ds->dp.user.geometry.is_identity()) {
                        bool lanczos = !es.ds->interacting;
                        float inv[3][3];
                        raw_mono::build_inverse_homography(es.ds->dp.user.geometry,
                                                          es.gpu.full_w, es.gpu.full_h, inv);
                        SDL_GPUCommandBuffer* warp_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                        if (warp_cmd) {
                            dispatch_geometry_warp(es.gpu, warp_cmd, inv, lanczos);
                            SDL_SubmitGPUCommandBuffer(warp_cmd);
                        }
                        es.geometry_lanczos_done = lanczos;
                    } else {
                        // Geometry reset to identity — release warped texture so
                        // tone/frag read from scene_tex directly
                        if (es.gpu.warped_texture) {
                            SDL_ReleaseGPUTexture(es.gpu.device, es.gpu.warped_texture);
                            es.gpu.warped_texture = nullptr;
                        }
                        es.geometry_lanczos_done = false;
                    }
                    es.applied_geometry_gpu = es.ds->dp.user.geometry;
                    // Force tone re-dispatch (reads from warped or scene texture)
                    es.prev_lut_dirty = true;
                }
            }

            ComputeAction action = decide_compute_dispatch(cs, es.deferred_compute);

            // GPU Fourier LLF: force Full action whenever LLF is active
            bool need_gpu_llf = gpu_llf_available
                && (!dp.user.fine_details.is_zero() || !dp.user.local_contrast.is_zero());
            if (need_gpu_llf && action != ComputeAction::Full) {
                action = ComputeAction::Full;
            }

            // GPU wavelet: CbDL decomposition
            bool need_wavelet_cbdl = !dp.user.wavelet_cbdl.is_zero();
            bool need_wavelet = need_wavelet_cbdl;
            if (need_wavelet && action != ComputeAction::Full) {
                action = ComputeAction::Full;
            }

            // Set up display chain parameters before dispatch
            if (need_structure || need_clarity) {
                es.dc.clarity_amount = need_clarity ? dp.user.clarity : 0.0f;
            } else {
                es.dc.clarity_amount = 0.0f;
            }

            if (need_structure) {
                es.dc.structure_enabled = 1.0f;
                es.dc.structure_global = dp.user.structure.global;
                es.dc.structure_zones[0] = dp.user.structure.shadows;
                es.dc.structure_zones[1] = dp.user.structure.darks;
                es.dc.structure_zones[2] = dp.user.structure.lights;
                es.dc.structure_zones[3] = dp.user.structure.highlights;
            } else {
                es.dc.structure_enabled = 0.0f;
                es.dc.structure_global = 0.0f;
                es.dc.structure_zones[0] = es.dc.structure_zones[1] = 0.0f;
                es.dc.structure_zones[2] = es.dc.structure_zones[3] = 0.0f;
            }

            // GPU coating: generate noise map on CPU, upload when params change
            if (dp.user.coating.is_active()) {
                uint64_t ch = std::hash<float>{}(dp.user.coating.scale);
                ch ^= std::hash<uint32_t>{}(dp.user.coating.seed) + 0x9e3779b9 + (ch << 6) + (ch >> 2);
                ch ^= dp.image_seed + 0x9e3779b9 + (ch << 6) + (ch >> 2);
                ch ^= std::hash<int>{}(es.gpu.full_w) + 0x9e3779b9 + (ch << 6) + (ch >> 2);
                ch ^= std::hash<int>{}(es.gpu.full_h) + 0x9e3779b9 + (ch << 6) + (ch >> 2);

                if (ch != es.gpu.coating_map_hash) {
                    ensure_coating_texture(es.gpu);
                    auto noise = generate_coating_map(es.gpu.full_w, es.gpu.full_h,
                                                      dp.user.coating, dp.image_seed);
                    upload_coating_map(es.gpu, noise.data());
                    es.gpu.coating_map_hash = ch;
                    std::printf("  [coating] uploaded noise map (%dx%d)\n",
                                es.gpu.full_w, es.gpu.full_h);
                }
            }

            // Build display chain compute params
            DisplayChainCompParams dcp = {};
            dcp.gain = es.dc.gain;
            dcp.width = es.gpu.full_w;
            dcp.height = es.gpu.full_h;
            dcp.clarity_amount = es.dc.clarity_amount;
            dcp.structure_global = es.dc.structure_global;
            dcp.structure_enabled = es.dc.structure_enabled;
            dcp.mask_count = es.mc.mask_count;
            std::memcpy(dcp.structure_zones, es.dc.structure_zones, sizeof(dcp.structure_zones));
            for (int i = 0; i < es.mc.mask_count && i < 4; ++i)
                dcp.mask_gains[i][0] = es.mc.gains[i].gain;

            // Grain shader params
            // (particle model, computed per pixel in the shader; size is
            // relative to the cropped width, so a crop change re-scales it)
            if (dp.user.grain.is_active()) {
                GrainModel gm = make_grain_model(
                    dp.user.grain, grain_output_width(dp, es.gpu.full_w),
                    dp.image_seed);
                dcp.grain_enabled = gm.active ? 1.0f : 0.0f;
                dcp.grain_n = gm.n_particles;
                dcp.grain_gamma = gm.gamma;
                dcp.grain_cell_px = gm.cell_px;
                dcp.grain_clump_sigma = gm.clump_sigma;
                dcp.grain_seed = gm.seed;
            }

            // Coating shader params
            if (dp.user.coating.is_active()) {
                dcp.coating_enabled = 1.0f;
                dcp.coating_amount = dp.user.coating.amount * 0.08f;  // COATING_SCALE
            }

            if (action == ComputeAction::ToneOnly) {
                SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                if (comp_cmd) {
                    ensure_clarity_textures(es.gpu);
                    dispatch_tone_pass(es.gpu, comp_cmd, es.dc.gain);
                    dispatch_display_chain(es.gpu, comp_cmd, dcp);
                    SDL_SubmitGPUCommandBuffer(comp_cmd);
                }
            } else if (action == ComputeAction::Full) {
                if (!es.ds->interacting && cs.deferred_compute) {
                    SDL_SetCursor(es.wait_cursor);
                    SDL_PumpEvents();
                }
                // Tone pass (separate cmd so it completes before LLF)
                {
                    SDL_GPUCommandBuffer* tone_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                    if (tone_cmd) {
                        ensure_clarity_textures(es.gpu);
                        dispatch_tone_pass(es.gpu, tone_cmd, es.dc.gain);
                        SDL_SubmitGPUCommandBuffer(tone_cmd);
                    }
                }

                // GPU Fourier LLF: fine details + local contrast
                // (manages its own cmd buffer with fence wait)
                if (gpu_llf_available
                    && (!dp.user.fine_details.is_zero() || !dp.user.local_contrast.is_zero())) {
                    static constexpr int FINE_DETAIL_LEVELS = 3;
                    float sigma_abs = 0.2f * es.filtered_scene.white_level;
                    int K = 6;
                    std::vector<float> c_k, omega_k;
                    compute_fourier_coefficients(sigma_abs, K, c_k, omega_k);

                    ZonedAlpha za_fine{};
                    za_fine.global = dp.user.fine_details.global;
                    for (int z = 0; z < 4; ++z)
                        za_fine.zones[z] = dp.user.fine_details[z];

                    ZonedAlpha za_contrast{};
                    za_contrast.global = dp.user.local_contrast.global;
                    for (int z = 0; z < 4; ++z)
                        za_contrast.zones[z] = dp.user.local_contrast[z];

                    int total_levels = auto_levels(es.gpu.full_w, es.gpu.full_h);
                    dispatch_fourier_llf(es.gpu,
                        es.gpu.toned_texture, es.gpu.toned_texture,
                        es.gpu.full_w, es.gpu.full_h,
                        es.filtered_scene.white_level,
                        za_fine, 1, FINE_DETAIL_LEVELS,
                        za_contrast, FINE_DETAIL_LEVELS, total_levels,
                        c_k.data(), omega_k.data(), K);
                }

                // GPU wavelet: CbDL + lift/deepen (modifies toned_texture in place)
                if (need_wavelet) {
                    SDL_GPUCommandBuffer* wav_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                    if (wav_cmd) {
                        dispatch_wavelet(es.gpu, wav_cmd,
                                         dp.user.wavelet_cbdl.levels);
                        SDL_SubmitGPUCommandBuffer(wav_cmd);
                    }
                }

                // Blur + display chain
                SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                if (comp_cmd) {
                    ensure_clarity_textures(es.gpu);

                    if (need_clarity)
                        dispatch_blur_passes(es.gpu, comp_cmd, dp.user.clarity_radius,
                                             es.gpu.toned_texture,
                                             es.gpu.blur_a, es.gpu.blur_b);

                    if (need_structure) {
                        ensure_structure_textures(es.gpu);
                        dispatch_blur_passes(es.gpu, comp_cmd, dp.user.structure.radius,
                                             es.gpu.toned_texture,
                                             es.gpu.structure_blur_a, es.gpu.structure_blur_b);
                    }

                    dispatch_display_chain(es.gpu, comp_cmd, dcp);
                    SDL_SubmitGPUCommandBuffer(comp_cmd);
                }
                if (!es.ds->interacting && cs.deferred_compute) {
                    SDL_SetCursor(SDL_GetDefaultCursor());
                }
            } else {
                // ComputeAction::None but dirty — display-chain-only params changed
                SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                if (comp_cmd) {
                    dispatch_display_chain(es.gpu, comp_cmd, dcp);
                    SDL_SubmitGPUCommandBuffer(comp_cmd);
                }
            }

            es.prev_compute_gain = es.dc.gain;
            es.prev_clarity_radius = dp.user.clarity_radius;
            es.prev_structure_radius = dp.user.structure.radius;
            es.prev_need_clarity = need_clarity;
            es.prev_need_structure = need_structure;
            es.prev_need_wavelet_cbdl = need_wavelet_cbdl;
            if (need_wavelet_cbdl)
                es.prev_wavelet_cbdl = dp.user.wavelet_cbdl;
            if (need_gpu_llf) {
                es.gpu_llf_dirty = false;
                es.prev_fine_details = dp.user.fine_details;
                es.prev_local_contrast = dp.user.local_contrast;
            }
        } else {
            // CPU fallback path
            if (es.ds->interacting) {
                // Geometry-only fast path: if only rotation/perspective changed,
                // skip the entire CPU display chain and just GPU-warp the
                // existing full-res texture (bilinear, ~1ms).
                bool geo_changed = (dp.user.geometry != es.applied_geometry_gpu);

                if (geo_changed && es.gpu.texture) {
                    // Ensure the full-res texture has the scene uploaded
                    // (it should from the last non-interacting CPU pass)
                    ensure_warped_texture(es.gpu);
                    if (!dp.user.geometry.is_identity()) {
                        float inv[3][3];
                        raw_mono::build_inverse_homography(dp.user.geometry,
                                                          es.gpu.full_w, es.gpu.full_h, inv);
                        SDL_GPUCommandBuffer* warp_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
                        if (warp_cmd) {
                            dispatch_geometry_warp(es.gpu, warp_cmd, inv, false);
                            SDL_SubmitGPUCommandBuffer(warp_cmd);
                        }
                    } else if (es.gpu.warped_texture) {
                        SDL_ReleaseGPUTexture(es.gpu.device, es.gpu.warped_texture);
                        es.gpu.warped_texture = nullptr;
                    }
                    es.applied_geometry_gpu = dp.user.geometry;
                    es.geometry_lanczos_done = false;
                    // Use full-res texture + warped overlay with standard UVs
                    es.active_texture = es.gpu.texture;
                    es.viewport_region_active = false;
                    es.dc.bypass = 1.0f;
                    es.mc = {};
                    es.mc.overlay_idx = -1;
                    es.overlay_spare_mask_idx = -1;
                    es.gpu_chain_active = false;
                } else {
                    // Non-geometry change: viewport-based interactive preview
                    ViewportRegion vr = compute_viewport_region(es.view,
                        es.filtered_scene.width, es.filtered_scene.height);

                    // Reuse cached extraction if viewport geometry hasn't changed
                    if (!es.viewport_cache_valid
                        || !viewport_region_same_geometry(vr, es.cached_viewport_vr)) {
                        es.cached_viewport_scene = extract_viewport_region(es.filtered_scene, vr);
                        es.cached_viewport_vr = vr;
                        es.viewport_cache_valid = true;
                    }

                    MonoImage vr_working = es.cached_viewport_scene;

                    // Skip grain during interactive preview (position-dependent)
                    DisplayParams dp_interactive = dp;
                    dp_interactive.user.grain = {};

                    if (es.ds->masks.has_active_masks()) {
                        AlphaViewportInfo avp{es.filtered_scene.width, es.filtered_scene.height,
                                              vr.x0, vr.y0, vr.src_w, vr.src_h};
                        MonoImage vr_input = vr_working;
                        vr_working.width = vr_input.width;
                        vr_working.height = vr_input.height;
                        vr_working.white_level = vr_input.white_level;
                        vr_working.data.resize(vr_input.data.size());
                        apply_display_chain_masked(vr_input, vr_working,
                                                  dp_interactive, es.ds->masks, &avp);
                    } else {
                        apply_display_chain(vr_working, dp_interactive,
                                            &es.display_cache);
                    }

                    MonoImage viewport_buf = trim_viewport_padding(vr_working, vr);

                    // Debug view: override viewport with visualization
                    if (es.ds->debug_view > 0 && pi.has_rgb)
                        apply_debug_view(viewport_buf, es.ds->debug_view,
                                         pi.base_rgb, es.cached_smooth_gain,
                                         es.adaptive_denoise_weight,
                                         es.ds->dp.user.filter_strength,
                                         es.ds->dp.user.gain_ceiling);

                    ensure_viewport_texture(es.gpu, viewport_buf.width, viewport_buf.height);
                    upload_texture(es.gpu, viewport_buf.data.data(), true);
                    es.active_texture = es.gpu.small_texture;

                    es.viewport_region_active = true;
                    es.active_viewport = vr;
                }
            } else {
                es.viewport_region_active = false;
                es.viewport_cache_valid = false;
                es.display_cache.invalidate();
                SDL_SetCursor(es.wait_cursor);
                SDL_PumpEvents();

                // Apply CPU geometry warp (Lanczos-3 for release quality)
                MonoImage scene_for_chain = es.filtered_scene;
                if (!dp.user.geometry.is_identity())
                    apply_geometry(scene_for_chain, dp.user.geometry);

                DisplayParams dp_release = dp;
                dp_release.user.geometry = {};  // already applied

                if (es.ds->masks.has_active_masks()) {
                    es.working.width = scene_for_chain.width;
                    es.working.height = scene_for_chain.height;
                    es.working.white_level = scene_for_chain.white_level;
                    es.working.data.resize(scene_for_chain.data.size());
                    apply_display_chain_masked(scene_for_chain, es.working,
                                               dp_release, es.ds->masks);
                } else {
                    es.working = scene_for_chain;
                    apply_display_chain(es.working, dp_release);
                }
                // Debug view: override working image with visualization
                if (es.ds->debug_view > 0 && pi.has_rgb)
                    apply_debug_view(es.working, es.ds->debug_view,
                                     pi.base_rgb, es.cached_smooth_gain,
                                         es.adaptive_denoise_weight,
                                     es.ds->dp.user.filter_strength,
                                     es.ds->dp.user.gain_ceiling);

                upload_texture(es.gpu, es.working.data.data(), false);
                es.active_texture = es.gpu.texture;
                // Clear GPU warped texture — geometry is baked into the upload
                if (es.gpu.warped_texture) {
                    SDL_ReleaseGPUTexture(es.gpu.device, es.gpu.warped_texture);
                    es.gpu.warped_texture = nullptr;
                }
                es.applied_geometry_gpu = dp.user.geometry;
                es.geometry_lanczos_done = false;
                SDL_SetCursor(SDL_GetDefaultCursor());
            }
            es.dc.bypass = 1.0f;
            es.mc = {};
            es.mc.overlay_idx = -1;
            es.overlay_spare_mask_idx = -1;
            es.gpu_chain_active = false;
        }
        es.last_process_time = now;
        es.ds->dirty = false;
        es.needs_render = true;
    }

    // Recompute histogram if needed
    if (es.ds->hist_dirty) {
        if (es.gpu_chain_active && es.gpu.final_texture && es.gpu.histogram_pipeline) {
            // GPU path: compute histogram from final_texture (data lives on GPU)
            SDL_GPUCommandBuffer* hist_cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
            if (hist_cmd) {
                dispatch_histogram(es.gpu, hist_cmd, es.gpu.final_texture,
                                   es.gpu.full_w, es.gpu.full_h);
                SDL_SubmitGPUCommandBuffer(hist_cmd);
            }

            int raw_bins[HIST_BINS];
            if (download_histogram(es.gpu, raw_bins)) {
                float max_val = 0.0f;
                for (int i = 0; i < HIST_BINS; ++i) {
                    es.ds->hist[i] = std::sqrt(static_cast<float>(raw_bins[i]));
                    max_val = std::max(max_val, es.ds->hist[i]);
                }
                if (max_val > 0.0f)
                    for (int i = 0; i < HIST_BINS; ++i)
                        es.ds->hist[i] /= max_val;
            }
        } else if (!es.working.data.empty()) {
            // CPU path: compute histogram from es.working (data lives on CPU)
            std::memset(es.ds->hist, 0, sizeof(es.ds->hist));
            int npx = es.working.width * es.working.height;

            for (int i = 0; i < npx; ++i) {
                float v = std::clamp(es.working.data[i], 0.0f, 1.0f);
                // Inverse sRGB gamma to recover linear value
                float lin = (v <= 0.04045f)
                    ? v / 12.92f
                    : std::pow((v + 0.055f) / 1.055f, 2.4f);
                // log_to_screen mapping (matches curve canvas x-axis)
                float sx = log_to_screen(lin, 1.0f);
                int bin = std::clamp(static_cast<int>(sx * HIST_BINS), 0, HIST_BINS - 1);
                es.ds->hist[bin] += 1.0f;
            }

            float max_val = 0.0f;
            for (int i = 0; i < HIST_BINS; ++i) {
                es.ds->hist[i] = std::sqrt(es.ds->hist[i]);
                max_val = std::max(max_val, es.ds->hist[i]);
            }
            if (max_val > 0.0f)
                for (int i = 0; i < HIST_BINS; ++i)
                    es.ds->hist[i] /= max_val;
        }

        es.ds->hist_dirty = false;
        es.needs_render = true;
    }
}

// SDL event poll, keyboard, mouse, file dialog events.
static void handle_events(EngineState& es)
{
    ImGuiIO& io = ImGui::GetIO();
    SDL_Event ev;
    SDL_WindowID main_wid = SDL_GetWindowID(es.window);

    while (SDL_PollEvent(&ev)) {
        // The ImGui SDL3 backend updates mouse position only from
        // SDL_EVENT_MOUSE_MOTION, not from button events.  After a
        // focus-loss/gain cycle ImGui's mouse position is (-FLT_MAX,
        // -FLT_MAX) and the first event may be a button press with no
        // preceding motion.  Inject the position so the click hits the
        // correct widget.
        if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN
            || ev.type == SDL_EVENT_MOUSE_BUTTON_UP)
            io.AddMousePosEvent(ev.button.x, ev.button.y);

        ImGui_ImplSDL3_ProcessEvent(&ev);

        switch (ev.type) {
        case SDL_EVENT_QUIT:
            es.running = false;
            break;

        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            if (ev.window.windowID == main_wid)
                es.running = false;
            break;

        case SDL_EVENT_WINDOW_FOCUS_GAINED:
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            es.needs_render = true;
            break;

        case SDL_EVENT_KEY_DOWN:
            es.needs_render = true;
            if (!io.WantCaptureKeyboard) {
                if (ev.key.key == SDLK_ESCAPE) {
                    if (es.ds->polygon_drawing && es.ds->masks.selected >= 0) {
                        // Cancel path drawing — remove incomplete shape
                        auto& mask = es.ds->masks.masks[es.ds->masks.selected];
                        int si = es.ds->polygon_draw_shape;
                        if (si >= 0 && si < static_cast<int>(mask.shapes.size()))
                            mask.shapes.erase(mask.shapes.begin() + si);
                        if (mask.selected_shape == si) mask.selected_shape = -1;
                        else if (mask.selected_shape > si) mask.selected_shape--;
                        es.ds->polygon_drawing = false;
                        es.ds->polygon_draw_shape = -1;
                        mask.alpha_dirty = true;
                        es.ds->dirty = true;
                    } else if (es.ds->crop_mode) {
                        es.ds->crop_mode = false;
                    } else if (es.ds->mask_mode) {
                        es.ds->mask_mode = false;
                    }
                }
                else if (es.image) {
                    DisplayParams& dp = es.image->display_params;
                    if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                        fit_view(es.view, dp.user.crop, es.ds->crop_mode);
                    else if (ev.key.key == SDLK_F)
                        fit_view(es.view, dp.user.crop, es.ds->crop_mode);
                    else if (ev.key.key == SDLK_1) {
                        es.view.zoom = 1.0f;
                        es.view.clamp_pan();
                    }
                    else if (ev.key.key == SDLK_H)
                        es.ds->history_panel_open = !es.ds->history_panel_open;
                    else if (ev.key.key == SDLK_M) {
                        es.ds->mask_mode = !es.ds->mask_mode;
                        if (es.ds->mask_mode) es.ds->crop_mode = false;
                    }
                    else if (ev.key.key == SDLK_C) {
                        es.ds->crop_mode = !es.ds->crop_mode;
                        if (es.ds->crop_mode) es.ds->mask_mode = false;
                    }
                }
            }
            break;

        case SDL_EVENT_WINDOW_RESIZED:
            es.needs_render = true;
            if (es.image) es.ds->dirty = true;
            break;

        case SDL_EVENT_MOUSE_WHEEL:
            if (es.image) {
                es.needs_render = true;
                DisplayParams& dp = es.image->display_params;
                if (!io.WantCaptureMouse) {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    mx -= es.ds->viewport.x; my -= es.ds->viewport.y;
                    bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                    if (shift) {
                        int col, row;
                        if (screen_to_image_pixel(es.view, mx, my, col, row)) {
                            float scene_val = es.filtered_scene.data[row * es.filtered_scene.width + col];
                            float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                            float exposed = scene_val * total_gain / es.filtered_scene.white_level;
                            int region = value_to_region(exposed);
                            dp.user.parametric[region] += 0.01f * ev.wheel.y;
                            es.ds->dirty = true;
                            es.ds->curve_lut_dirty = true;
                            es.ds->hist_dirty = true;
                            es.ds->scroll_edit_time = SDL_GetTicks();
                        }
                    } else {
                        float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                        es.view.zoom_at(mx, my, factor);
                    }
                }
            }
            break;

        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            es.needs_render = true;
            if (es.image) {
                if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
                    && es.ds->crop_mode) {
                    float btn_x = ev.button.x;
                    float btn_y = ev.button.y;
                    int handle = hit_test_crop_handle(*es.ds, es.view, btn_x, btn_y);
                    if (handle >= 0) {
                        es.ds->crop_drag_edge = handle;
                        es.ds->crop_drag_interior = false;
                        es.ds->crop_drag_start = es.ds->dp.user.crop;
                        float rel_x = btn_x - es.ds->viewport.x;
                        float rel_y = btn_y - es.ds->viewport.y;
                        int col, row;
                        screen_to_image_pixel(es.view, rel_x, rel_y, col, row);
                        es.ds->crop_drag_start_mx = static_cast<float>(col) / es.view.img_w;
                        es.ds->crop_drag_start_my = static_cast<float>(row) / es.view.img_h;
                    } else if (point_inside_crop(*es.ds, es.view, btn_x, btn_y)) {
                        es.ds->crop_drag_interior = true;
                        es.ds->crop_drag_edge = -1;
                        es.ds->crop_drag_start = es.ds->dp.user.crop;
                        float rel_x = btn_x - es.ds->viewport.x;
                        float rel_y = btn_y - es.ds->viewport.y;
                        int col, row;
                        screen_to_image_pixel(es.view, rel_x, rel_y, col, row);
                        es.ds->crop_drag_start_mx = static_cast<float>(col) / es.view.img_w;
                        es.ds->crop_drag_start_my = static_cast<float>(row) / es.view.img_h;
                    } else {
                        es.panning = true;
                    }
                } else if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT) {
                    bool alt_held = (SDL_GetModState() & SDL_KMOD_ALT) != 0;
                    if (alt_held && es.ds->masks.selected >= 0) {
                        auto& mask = es.ds->masks.masks[es.ds->masks.selected];
                        int si = mask.selected_shape;
                        float btn_x = ev.button.x - es.ds->viewport.x;
                        float btn_y = ev.button.y - es.ds->viewport.y;
                        if (si >= 0 && si < static_cast<int>(mask.shapes.size())) {
                            float nx, ny;
                            if (screen_to_image_norm(es.view, btn_x, btn_y, nx, ny)) {
                                if (auto* lum = std::get_if<LuminanceSelectionParams>(&mask.shapes[si].params)) {
                                    int col, row;
                                    if (screen_to_image_pixel(es.view, btn_x, btn_y, col, row)) {
                                        lum->sample_x = nx;
                                        lum->sample_y = ny;
                                        lum->target = es.filtered_scene.data[row * es.filtered_scene.width + col];
                                        mask.alpha_dirty = true;
                                        es.ds->dirty = true;
                                        es.ds->history.push(capture_snapshot(*es.ds), mask.name);
                                        es.ds->sidecar_save_pending = true;
                                    }
                                } else if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                                    geo->cx = nx; geo->cy = ny;
                                    es.ds->gradient_dragging = true;
                                    es.ds->gradient_drag_shape = si;
                                    mask.alpha_dirty = true;
                                    es.ds->dirty = true;
                                } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                                    geo->x0 = nx; geo->y0 = ny;
                                    geo->x1 = nx; geo->y1 = ny;
                                    es.ds->gradient_dragging = true;
                                    es.ds->gradient_drag_shape = si;
                                    mask.alpha_dirty = true;
                                    es.ds->dirty = true;
                                } else if (auto* path = std::get_if<PathParams>(&mask.shapes[si].params)) {
                                    if (es.ds->polygon_drawing) {
                                        // Drawing phase: place vertices or close
                                        bool close_click = false;
                                        if (path->vertices.size() >= 3) {
                                            // Check if click is near first vertex
                                            float fsx, fsy;
                                            image_norm_to_screen(es.view, path->vertices[0].x,
                                                                 path->vertices[0].y, fsx, fsy);
                                            fsx += es.ds->viewport.x;
                                            fsy += es.ds->viewport.y;
                                            float ddx = ev.button.x - fsx;
                                            float ddy = ev.button.y - fsy;
                                            if (ddx * ddx + ddy * ddy < 10.0f * 10.0f)
                                                close_click = true;
                                            if (ev.button.clicks == 2)
                                                close_click = true;
                                        }
                                        if (close_click) {
                                            path->closed = true;
                                            es.ds->polygon_drawing = false;
                                            es.ds->polygon_draw_shape = -1;
                                            mask.alpha_dirty = true;
                                            es.ds->dirty = true;
                                            es.ds->history.push(capture_snapshot(*es.ds), mask.name);
                                            es.ds->sidecar_save_pending = true;
                                        } else {
                                            path->vertices.push_back(PathVertex{nx, ny, false});
                                            mask.alpha_dirty = true;
                                            es.ds->dirty = true;
                                        }
                                    } else {
                                        // Editing phase
                                        bool ctrl_held = (SDL_GetModState() & SDL_KMOD_CTRL) != 0;

                                        // Find nearest vertex
                                        int nearest_vi = -1;
                                        float nearest_dist2 = 10.0f * 10.0f;
                                        for (int vi = 0; vi < static_cast<int>(path->vertices.size()); ++vi) {
                                            float vsx, vsy;
                                            image_norm_to_screen(es.view, path->vertices[vi].x,
                                                                 path->vertices[vi].y, vsx, vsy);
                                            vsx += es.ds->viewport.x;
                                            vsy += es.ds->viewport.y;
                                            float ddx = ev.button.x - vsx;
                                            float ddy = ev.button.y - vsy;
                                            float d2 = ddx * ddx + ddy * ddy;
                                            if (d2 < nearest_dist2) {
                                                nearest_dist2 = d2;
                                                nearest_vi = vi;
                                            }
                                        }

                                        if (ctrl_held && nearest_vi >= 0) {
                                            // Ctrl+Alt+Click: toggle sharp
                                            path->vertices[nearest_vi].sharp = !path->vertices[nearest_vi].sharp;
                                            mask.alpha_dirty = true;
                                            es.ds->dirty = true;
                                            es.ds->history.push(capture_snapshot(*es.ds), mask.name);
                                            es.ds->sidecar_save_pending = true;
                                        } else if (nearest_vi >= 0) {
                                            // Alt+Click near vertex: start drag
                                            es.ds->polygon_drag_vertex = nearest_vi;
                                        } else {
                                            // Alt+Click near edge: insert vertex
                                            auto poly = tessellate_path(*path, es.view.img_w, es.view.img_h);
                                            int best_seg = -1;
                                            float best_dist2 = 10.0f * 10.0f;
                                            // Map segments back to original vertex indices
                                            int np = static_cast<int>(poly.size());
                                            int nv = static_cast<int>(path->vertices.size());
                                            // Build segment-to-vertex map: for each poly segment, which original segment it belongs to
                                            // We walk the tessellation to figure out which original segment each poly point belongs to
                                            std::vector<int> seg_owner(np);
                                            {
                                                int pi_idx = 0;
                                                for (int vi = 0; vi < nv && pi_idx < np; ++vi) {
                                                    int vi1 = (vi + 1) % nv;
                                                    bool either_sharp = path->vertices[vi].sharp || path->vertices[vi1].sharp;
                                                    int count = either_sharp ? 1 : 20;
                                                    for (int c = 0; c < count && pi_idx < np; ++c, ++pi_idx)
                                                        seg_owner[pi_idx] = vi;
                                                }
                                            }

                                            for (int pi = 0; pi < np; ++pi) {
                                                int pj = (pi + 1) % np;
                                                float pnx0 = poly[pi].first / es.view.img_w;
                                                float pny0 = poly[pi].second / es.view.img_h;
                                                float pnx1 = poly[pj].first / es.view.img_w;
                                                float pny1 = poly[pj].second / es.view.img_h;
                                                float sx0, sy0, sx1, sy1;
                                                image_norm_to_screen(es.view, pnx0, pny0, sx0, sy0);
                                                image_norm_to_screen(es.view, pnx1, pny1, sx1, sy1);
                                                sx0 += es.ds->viewport.x; sy0 += es.ds->viewport.y;
                                                sx1 += es.ds->viewport.x; sy1 += es.ds->viewport.y;

                                                // Point-to-segment distance
                                                float ldx = sx1 - sx0, ldy = sy1 - sy0;
                                                float len2 = ldx * ldx + ldy * ldy;
                                                float t = (len2 > 1e-6f)
                                                    ? std::clamp(((ev.button.x - sx0) * ldx + (ev.button.y - sy0) * ldy) / len2, 0.0f, 1.0f)
                                                    : 0.0f;
                                                float cx = sx0 + t * ldx, cy = sy0 + t * ldy;
                                                float dx = ev.button.x - cx, dy = ev.button.y - cy;
                                                float d2 = dx * dx + dy * dy;
                                                if (d2 < best_dist2) {
                                                    best_dist2 = d2;
                                                    best_seg = seg_owner[pi];
                                                }
                                            }

                                            if (best_seg >= 0) {
                                                int insert_pos = best_seg + 1;
                                                path->vertices.insert(
                                                    path->vertices.begin() + insert_pos,
                                                    PathVertex{nx, ny, false});
                                                mask.alpha_dirty = true;
                                                es.ds->dirty = true;
                                                es.ds->history.push(capture_snapshot(*es.ds), mask.name);
                                                es.ds->sidecar_save_pending = true;
                                            } else {
                                                // Check if click is inside the path — drag whole shape
                                                float px = nx * es.view.img_w + 0.5f;
                                                float py = ny * es.view.img_h + 0.5f;
                                                int crossings = 0;
                                                for (int pi = 0; pi < np; ++pi) {
                                                    int pj = (pi + 1) % np;
                                                    float yi = poly[pi].second, yj = poly[pj].second;
                                                    if ((yi <= py && yj > py) || (yj <= py && yi > py)) {
                                                        float xi = poly[pi].first, xj = poly[pj].first;
                                                        float tt = (py - yi) / (yj - yi);
                                                        if (px < xi + tt * (xj - xi))
                                                            ++crossings;
                                                    }
                                                }
                                                if (crossings & 1) {
                                                    es.ds->polygon_drag_whole = true;
                                                    es.ds->polygon_drag_anchor_x = nx;
                                                    es.ds->polygon_drag_anchor_y = ny;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        es.panning = true;
                    }
                }
            }
            break;

        case SDL_EVENT_MOUSE_BUTTON_UP:
            es.needs_render = true;
            if (es.image) {
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    if (es.ds->crop_drag_edge >= 0 || es.ds->crop_drag_interior) {
                        es.ds->crop_drag_edge = -1;
                        es.ds->crop_drag_interior = false;
                        es.ds->history.push(capture_snapshot(*es.ds), "Crop");
                        es.ds->sidecar_save_pending = true;
                    }
                    if (es.ds->gradient_dragging) {
                        es.ds->gradient_dragging = false;
                        es.ds->gradient_drag_shape = -1;
                        es.ds->dirty = true;
                    }
                    if (es.ds->polygon_drag_vertex >= 0 || es.ds->polygon_drag_whole) {
                        es.ds->polygon_drag_vertex = -1;
                        es.ds->polygon_drag_whole = false;
                        if (es.ds->masks.selected >= 0) {
                            auto& mask = es.ds->masks.masks[es.ds->masks.selected];
                            es.ds->history.push(capture_snapshot(*es.ds), mask.name);
                            es.ds->sidecar_save_pending = true;
                        }
                    }
                    es.panning = false;
                }
            }
            break;

        case SDL_EVENT_MOUSE_MOTION: {
            int imx = (int)ev.motion.x, imy = (int)ev.motion.y;
            static int prev_mx = -1, prev_my = -1;
            if (imx != prev_mx || imy != prev_my) {
                es.needs_render = true;
                prev_mx = imx;
                prev_my = imy;
            }
            if (es.image) {
                if ((es.ds->crop_drag_edge >= 0 || es.ds->crop_drag_interior)
                    && !io.WantCaptureMouse) {
                    apply_crop_drag(*es.ds, es.view, ev.motion.x, ev.motion.y);
                } else if (es.ds->gradient_dragging && es.ds->masks.selected >= 0
                    && !io.WantCaptureMouse) {
                    auto& mask = es.ds->masks.masks[es.ds->masks.selected];
                    int si = es.ds->gradient_drag_shape;
                    float nx, ny;
                    float mot_x = ev.motion.x - es.ds->viewport.x;
                    float mot_y = ev.motion.y - es.ds->viewport.y;
                    if (si >= 0 && si < static_cast<int>(mask.shapes.size())
                        && screen_to_image_norm(es.view, mot_x, mot_y, nx, ny)) {
                        if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                            float dx = nx - geo->cx;
                            float dy = ny - geo->cy;
                            float aspect_dx = dx * es.view.img_w;
                            float aspect_dy = dy * es.view.img_h;
                            float diag = std::sqrt(static_cast<float>(es.view.img_w) * es.view.img_w
                                                 + static_cast<float>(es.view.img_h) * es.view.img_h);
                            geo->radius = std::sqrt(aspect_dx * aspect_dx + aspect_dy * aspect_dy) / diag;
                        } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                            geo->x1 = nx;
                            geo->y1 = ny;
                        }
                        mask.alpha_dirty = true;
                        es.ds->dirty = true;
                    }
                } else if ((es.ds->polygon_drag_vertex >= 0 || es.ds->polygon_drag_whole)
                    && es.ds->masks.selected >= 0 && !io.WantCaptureMouse) {
                    auto& mask = es.ds->masks.masks[es.ds->masks.selected];
                    int si = mask.selected_shape;
                    if (si >= 0 && si < static_cast<int>(mask.shapes.size())) {
                        if (auto* path = std::get_if<PathParams>(&mask.shapes[si].params)) {
                            float mot_x = ev.motion.x - es.ds->viewport.x;
                            float mot_y = ev.motion.y - es.ds->viewport.y;
                            float nx, ny;
                            if (screen_to_image_norm(es.view, mot_x, mot_y, nx, ny)) {
                                if (es.ds->polygon_drag_whole) {
                                    float dx = nx - es.ds->polygon_drag_anchor_x;
                                    float dy = ny - es.ds->polygon_drag_anchor_y;
                                    for (auto& v : path->vertices) {
                                        v.x += dx;
                                        v.y += dy;
                                    }
                                    es.ds->polygon_drag_anchor_x = nx;
                                    es.ds->polygon_drag_anchor_y = ny;
                                    mask.alpha_dirty = true;
                                    es.ds->dirty = true;
                                } else {
                                    int vi = es.ds->polygon_drag_vertex;
                                    if (vi >= 0 && vi < static_cast<int>(path->vertices.size())) {
                                        path->vertices[vi].x = nx;
                                        path->vertices[vi].y = ny;
                                        mask.alpha_dirty = true;
                                        es.ds->dirty = true;
                                    }
                                }
                            }
                        }
                    }
                } else if (es.panning && !io.WantCaptureMouse) {
                    es.view.pan_by(ev.motion.xrel, ev.motion.yrel);
                }
            }
            break;
        }

        case SDL_EVENT_DROP_FILE:
            if (!file_dialog_pending()) {
                es.pending_open = ev.drop.data;
                es.needs_render = true;
            }
            break;

        default: {
            bool is_open = false, is_export = false;
            char* path = consume_file_dialog_event(ev, is_open, is_export);
            if (is_open || is_export) {
                SDL_SetCursor(SDL_GetDefaultCursor());
                es.needs_render = true;  // clear overlay even if cancelled
                if (path) {
                    if (is_open)   es.pending_open = path;
                    if (is_export) es.ds->export_settings.output_path = path;
                    SDL_free(path);
                }
            }
            break;
        }
        }
    }
}

// Coalesce shift+scroll parametric edits and auto-save sidecar.
static void coalesce_and_save(EngineState& es)
{
    if (es.image && es.ds->scroll_edit_time > 0) {
        uint64_t now = SDL_GetTicks();
        if (now - es.ds->scroll_edit_time >= 500) {
            es.ds->history.push(capture_snapshot(*es.ds), "Parametric");
            es.ds->scroll_edit_time = 0;
        }
    }

    if (es.image && es.ds->sidecar_save_pending && !es.ds->sidecar_input_path.empty()
        && es.ds->sidecar_opts) {
        save_sidecar(es.ds->sidecar_input_path.c_str(),
                     *es.ds->sidecar_opts, es.ds->history,
                     es.ds->current_preset.c_str(),
                     es.ds->current_filter.c_str());
        es.ds->sidecar_save_pending = false;
    }
}

// Build the ImGui frame: layout, toolbar actions, overlays, tooltips.
static void build_imgui_frame(EngineState& es)
{
    ImGuiIO& io = ImGui::GetIO();

    ImGui::SetCurrentContext(es.main_ctx);
    ImGui_ImplSDLGPU3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();

    int scene_w = es.image ? es.filtered_scene.width : 0;
    int scene_h = es.image ? es.filtered_scene.height : 0;
    es.ds->is_loading = es.open_loading;
    es.ds->is_refining = es.refining;
    es.ds->current_zoom_pct = es.view.zoom * 100.0f;
    ViewportRect viewport = draw_layout(*es.ds, scene_w, scene_h);
    es.ds->viewport = viewport;

    // Handle toolbar file actions
    if (es.ds->open_file_requested) {
        es.ds->open_file_requested = false;
        trigger_open_dialog(es.window);
    }
    if (es.ds->export_requested && es.image) {
        es.ds->export_requested = false;
        auto& ex = es.ds->export_settings;
        // Populate default path
        if (!es.ds->file_path.empty())
            ex.output_path = make_output_path(
                es.ds->file_path.c_str(), "", ".jpg");
        // Compute full output dimensions (after crop + orientation)
        const auto& crop = es.image->display_params.user.crop;
        int cw = static_cast<int>(es.image->mono.width * crop.width() + 0.5f);
        int ch = static_cast<int>(es.image->mono.height * crop.height() + 0.5f);
        int ori = es.image->orientation();
        if (ori == 6 || ori == 8) std::swap(cw, ch);
        ex.full_w = cw;
        ex.full_h = ch;
        ex.do_export = false;
        ex.show_dialog = true;
    }
    // Handle Browse button within export dialog
    if (es.ds->export_settings.browse_requested) {
        es.ds->export_settings.browse_requested = false;
        const auto& cur = es.ds->export_settings.output_path;
        trigger_export_dialog(es.window,
            cur.empty() ? nullptr : cur.c_str());
        if (file_dialog_pending())
            SDL_SetCursor(es.wait_cursor);
    }

    if (es.image) {
        DisplayParams& dp = es.image->display_params;

        // Handle toolbar zoom actions
        if (es.ds->toolbar_fit_zoom) {
            fit_view(es.view, dp.user.crop, es.ds->crop_mode);
            es.ds->toolbar_fit_zoom = false;
            es.ds->render_dirty = true;
        }
        if (es.ds->toolbar_100_zoom) {
            es.view.zoom = 1.0f;
            es.view.clamp_pan();
            es.ds->toolbar_100_zoom = false;
            es.ds->render_dirty = true;
        }
        if (es.ds->toolbar_zoom_in) {
            es.view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.15f);
            es.ds->toolbar_zoom_in = false;
            es.ds->render_dirty = true;
        }
        if (es.ds->toolbar_zoom_out) {
            es.view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.0f / 1.15f);
            es.ds->toolbar_zoom_out = false;
            es.ds->render_dirty = true;
        }

        // Update view state to viewport dimensions
        {
            int new_vw = static_cast<int>(viewport.w);
            int new_vh = static_cast<int>(viewport.h);
            if (new_vw != es.view.win_w || new_vh != es.view.win_h) {
                bool was_at_fit = (std::fabs(es.view.zoom - es.view.fit_zoom) < 0.001f);
                es.view.win_w = new_vw;
                es.view.win_h = new_vh;
                if (!es.ds->crop_mode && !dp.user.crop.is_full()) {
                    fit_view(es.view, dp.user.crop, false);
                } else {
                    es.view.compute_fit();
                    if (was_at_fit) {
                        es.view.reset();
                    } else {
                        es.view.zoom = std::max(es.view.zoom, es.view.fit_zoom);
                        es.view.clamp_pan();
                    }
                }
                es.ds->render_dirty = true;
            }
        }

        // Crop mode transition
        if (es.ds->crop_mode != es.prev_crop_mode) {
            // Leaving crop mode: ensure crop avoids geometry black borders
            if (!es.ds->crop_mode && !dp.user.geometry.is_identity()) {
                auto safe = raw_mono::auto_inscribed_crop(
                    es.view.img_w, es.view.img_h,
                    dp.user.geometry);
                // Tighten the crop to at least the inscribed rectangle
                dp.user.crop.left   = std::max(dp.user.crop.left,   safe.left);
                dp.user.crop.top    = std::max(dp.user.crop.top,    safe.top);
                dp.user.crop.right  = std::min(dp.user.crop.right,  safe.right);
                dp.user.crop.bottom = std::min(dp.user.crop.bottom, safe.bottom);
                dp.user.crop_aspect = 0;
                es.ds->render_dirty = true;
                es.ds->dirty = true;
                es.ds->sidecar_save_pending = true;
            }
            es.prev_crop_mode = es.ds->crop_mode;
            fit_view(es.view, dp.user.crop, es.ds->crop_mode);
        }

        // Mask overlays (only while mask panel is open)
        if (es.ds->mask_mode)
            draw_mask_overlays(*es.ds, es.view, &es.filtered_scene, es.gpu_chain_active);

        // Crop overlay
        if (es.ds->crop_mode)
            draw_crop_overlay(*es.ds, es.view);

        // Letterbox
        if (!es.ds->crop_mode && !dp.user.crop.is_full()) {
            auto& c = dp.user.crop;
            float sx0, sy0, sx1, sy1;
            image_norm_to_screen(es.view, c.left, c.top, sx0, sy0);
            image_norm_to_screen(es.view, c.right, c.bottom, sx1, sy1);
            float sl = std::min(sx0, sx1) + viewport.x;
            float st = std::min(sy0, sy1) + viewport.y;
            float sr = std::max(sx0, sx1) + viewport.x;
            float sb = std::max(sy0, sy1) + viewport.y;
            float vx0 = viewport.x, vy0 = viewport.y;
            float vx1 = viewport.x + viewport.w, vy1 = viewport.y + viewport.h;
            ImDrawList* dl = ImGui::GetBackgroundDrawList();
            ImVec4 bg = ImGui::GetStyleColorVec4(ImGuiCol_WindowBg);
            ImU32 band_col = ImGui::ColorConvertFloat4ToU32(bg);
            if (st > vy0) dl->AddRectFilled({vx0, vy0}, {vx1, st}, band_col);
            if (sb < vy1) dl->AddRectFilled({vx0, sb}, {vx1, vy1}, band_col);
            if (sl > vx0) dl->AddRectFilled({vx0, std::max(vy0, st)}, {sl, std::min(vy1, sb)}, band_col);
            if (sr < vx1) dl->AddRectFilled({sr, std::max(vy0, st)}, {vx1, std::min(vy1, sb)}, band_col);
        }

        // Tone tooltip
        if (es.ds->show_tone_tooltip && !io.WantCaptureMouse) {
            float mx = io.MousePos.x - viewport.x;
            float my = io.MousePos.y - viewport.y;
            int col, row;
            if (screen_to_image_pixel(es.view, mx, my, col, row)) {
                float scene_val = es.filtered_scene.data[row * es.filtered_scene.width + col];
                float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                float exposed = std::clamp(scene_val * total_gain / es.filtered_scene.white_level,
                                           0.0f, 1.0f);
                int region = value_to_region(exposed);
                ImGui::SetNextWindowBgAlpha(0.7f);
                ImGui::BeginTooltip();
                ImGui::Text("%.1f%%  %s", exposed * 100.0f,
                            raw_mono::region_labels[region]);
                ImGui::TextDisabled("Shift+scroll to adjust");
                ImGui::EndTooltip();
            }
        }
    }

    // Loading overlay: grey out window while dialog is open or file is loading
    if (file_dialog_pending() || es.open_loading) {
        ImDrawList* fg = ImGui::GetForegroundDrawList();
        fg->AddRectFilled(ImVec2(0, 0), io.DisplaySize,
                          IM_COL32(0, 0, 0, 90));

        if (es.open_loading && !es.pending_open.empty()) {
            // Extract filename from full path
            auto slash = es.pending_open.find_last_of('/');
            const char* fname = (slash != std::string::npos)
                ? es.pending_open.c_str() + slash + 1
                : es.pending_open.c_str();

            // Draw directly on the foreground draw list so it's above everything
            // Animate dots: "Processing", "Processing.", "Processing..", "Processing..."
            int dot_count = (int)(ImGui::GetTime() / 0.4) % 4;
            char label[20];
            std::snprintf(label, sizeof(label), "Processing%.*s", dot_count, "...");
            // Size the box for the widest variant so it doesn't jiggle
            const char* label_max = "Processing...";
            ImFont* font = ImGui::GetFont();
            float base_size = ImGui::GetFontSize();
            float fname_font_size = base_size * 1.5f;
            float label_font_size = base_size * 1.3f;
            float pad = fname_font_size;
            ImVec2 fname_size = font->CalcTextSizeA(fname_font_size, FLT_MAX, 0.0f, fname);
            ImVec2 label_size = font->CalcTextSizeA(label_font_size, FLT_MAX, 0.0f, label_max);
            float box_w = std::max(fname_size.x, label_size.x) + pad * 2;
            float box_h = fname_size.y + label_size.y + base_size * 0.5f + pad * 2;
            float box_x = (io.DisplaySize.x - box_w) * 0.5f;
            float box_y = (io.DisplaySize.y - box_h) * 0.5f;

            fg->AddRectFilled(ImVec2(box_x, box_y),
                              ImVec2(box_x + box_w, box_y + box_h),
                              IM_COL32(30, 30, 30, 220), 6.0f);
            fg->AddText(font, fname_font_size,
                        ImVec2(box_x + (box_w - fname_size.x) * 0.5f,
                               box_y + pad),
                        IM_COL32(255, 255, 255, 255), fname);
            fg->AddText(font, label_font_size,
                        ImVec2(box_x + (box_w - label_size.x) * 0.5f,
                               box_y + pad + fname_size.y + base_size * 0.5f),
                        IM_COL32(160, 160, 160, 255), label);
        }
    }

    ImGui::Render();
}

// Acquire swapchain, render image quad, ImGui overlay.
static void render_gpu_frame(EngineState& es)
{
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
    if (!cmd) return;

    SDL_GPUTexture* swapchain = nullptr;
    Uint32 sc_w, sc_h;
    if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, es.window,
                                                &swapchain, &sc_w, &sc_h)) {
        SDL_SubmitGPUCommandBuffer(cmd);
        return;
    }
    if (!swapchain) {
        SDL_SubmitGPUCommandBuffer(cmd);
        return;
    }

    ImDrawData* draw_data = ImGui::GetDrawData();
    ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

    SDL_GPUColorTargetInfo ct = {};
    ct.texture = swapchain;
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    ct.store_op = SDL_GPU_STOREOP_STORE;
    ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

    if (es.image) {
        DisplayParams& dp = es.image->display_params;
        ViewportRect& viewport = es.ds->viewport;

        UVParams uv;
        if (es.viewport_region_active) {
            uv = compute_uv_for_viewport(es.view,
                es.active_viewport.disp_x0, es.active_viewport.disp_y0,
                es.active_viewport.disp_w, es.active_viewport.disp_h);
        } else {
            uv = compute_uv(es.view);
        }
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // Clip to viewport
        {
            SDL_GPUViewport vp_gpu = {};
            vp_gpu.x = viewport.x;
            vp_gpu.y = viewport.y;
            vp_gpu.w = viewport.w;
            vp_gpu.h = viewport.h;
            vp_gpu.min_depth = 0.0f;
            vp_gpu.max_depth = 1.0f;
            SDL_SetGPUViewport(pass, &vp_gpu);

            SDL_Rect scissor = {};
            scissor.x = static_cast<int>(viewport.x);
            scissor.y = static_cast<int>(viewport.y);
            scissor.w = static_cast<int>(viewport.w);
            scissor.h = static_cast<int>(viewport.h);
            SDL_SetGPUScissor(pass, &scissor);
        }

        SDL_BindGPUGraphicsPipeline(pass, es.gpu.pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = es.gpu.vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_binds[7] = {};
        // Use geometry-warped texture when available and active texture is full-res
        SDL_GPUTexture* scene_for_frag = es.active_texture;
        if (es.gpu.warped_texture && es.active_texture == es.gpu.texture)
            scene_for_frag = es.gpu.warped_texture;
        ts_binds[0].texture = scene_for_frag;
        ts_binds[0].sampler = es.gpu.sampler;
        ts_binds[1].texture = es.gpu.lut_texture;
        ts_binds[1].sampler = es.gpu.lut_sampler;
        ts_binds[2].texture = es.gpu.alpha_texture;
        ts_binds[2].sampler = es.gpu.alpha_sampler;
        ts_binds[3].texture = es.active_texture;
        ts_binds[3].sampler = es.gpu.sampler;
        ts_binds[4].texture = es.gpu.final_texture ? es.gpu.final_texture : es.active_texture;
        ts_binds[4].sampler = es.gpu.sampler;
        ts_binds[5].texture = es.active_texture;  // unused (was blurred_tex)
        ts_binds[5].sampler = es.gpu.sampler;
        ts_binds[6].texture = es.active_texture;  // unused (was structure_blurred_tex)
        ts_binds[6].sampler = es.gpu.sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, ts_binds, 7);

        ZoneHighlightParams zh = {};
        if (es.ds->zone_highlight_enabled && es.ds->hovered_zone >= 0) {
            if (es.ds->hovered_zone < dp.user.base_curve.num_points) {
                float in_lo = dp.user.base_curve.points[es.ds->hovered_zone].input;
                int idx_lo = std::clamp(static_cast<int>(in_lo * (CURVE_LUT_SIZE - 1)),
                                        0, CURVE_LUT_SIZE - 1);
                zh.zone_lo = es.ds->curve_lut[idx_lo];
                if (es.ds->hovered_zone < dp.user.base_curve.num_points - 1) {
                    float in_hi = dp.user.base_curve.points[es.ds->hovered_zone + 1].input;
                    int idx_hi = std::clamp(static_cast<int>(in_hi * (CURVE_LUT_SIZE - 1)),
                                            0, CURVE_LUT_SIZE - 1);
                    zh.zone_hi = es.ds->curve_lut[idx_hi];
                } else {
                    zh.zone_hi = 1.001f;
                }
                if (es.gpu_chain_active) {
                    auto srgb_tf = [](float x) -> float {
                        if (x <= 0.0031308f)
                            return 12.92f * x;
                        return 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
                    };
                    zh.zone_lo = srgb_tf(zh.zone_lo);
                    zh.zone_hi = (zh.zone_hi <= 1.0f)
                               ? srgb_tf(zh.zone_hi) : zh.zone_hi;
                }
                zh.enabled = 1.0f;
            }
        }
        es.dc.viewport_w = viewport.w;
        es.dc.viewport_h = viewport.h;

        // Update overlay_idx
        if (es.gpu_chain_active) {
            es.mc.overlay_idx = -1;
            for (int mi = 0; mi < static_cast<int>(es.ds->masks.masks.size()); ++mi) {
                auto& mask = es.ds->masks.masks[mi];
                if (!mask.show_overlay || mask.shapes.empty()) continue;

                int found_layer = -1;
                {
                    int slot = 0;
                    for (int mj = 0; mj < static_cast<int>(es.ds->masks.masks.size()) && slot < es.mc.mask_count; ++mj) {
                        auto& m2 = es.ds->masks.masks[mj];
                        if (!m2.enabled || m2.shapes.empty() || m2.adjustments.is_zero()) continue;
                        if (mj == mi) { found_layer = slot; break; }
                        slot++;
                    }
                }
                if (found_layer >= 0) {
                    es.mc.overlay_idx = found_layer;
                } else {
                    int layer = std::min(es.mc.mask_count, 3);
                    bool need_upload = mask.alpha_dirty || es.overlay_spare_mask_idx != mi;
                    SceneRef scene_ref{es.filtered_scene.data.data(), es.filtered_scene.width, es.filtered_scene.height,
                                       es.filtered_scene.white_level};
                    float ov_scale = std::min(1.0f, std::min(
                        float(es.view.win_w) / es.filtered_scene.width,
                        float(es.view.win_h) / es.filtered_scene.height));
                    int ov_w = std::max(1, int(es.filtered_scene.width * ov_scale));
                    int ov_h = std::max(1, int(es.filtered_scene.height * ov_scale));
                    generate_mask_alpha(mask, ov_w, ov_h, &scene_ref);
                    if (need_upload) {
                        ensure_alpha_texture(es.gpu, ov_w, ov_h);
                        upload_alpha_layer(es.gpu, mask.alpha.data(), layer);
                        es.overlay_spare_mask_idx = mi;
                    }
                    es.mc.overlay_idx = layer;
                }
                break;
            }
        }

        // Populate toning UBO: global (zones 0-4) + per-mask (zones 5-24)
        std::memset(&es.st, 0, sizeof(es.st));
        for (int z = 0; z < 5; ++z) {
            es.st.zones[z][0] = es.ds->dp.user.split_tone.zone(z).hue / 360.0f;
            es.st.zones[z][1] = es.ds->dp.user.split_tone.zone(z).saturation;
        }
        // Per-mask toning zones + any_mask_st flag
        es.mc.any_mask_st = 0.0f;
        {
            int slot = 0;
            for (auto& mask : es.ds->masks.masks) {
                if (slot >= es.mc.mask_count) break;
                if (!mask.enabled || mask.shapes.empty() || mask.adjustments.is_zero())
                    continue;
                if (mask.adjustments.split_tone.is_active()) {
                    es.mc.any_mask_st = 1.0f;
                    int base = 5 + slot * 5;
                    for (int z = 0; z < 5; ++z) {
                        es.st.zones[base + z][0] = mask.adjustments.split_tone.zone(z).hue / 360.0f;
                        es.st.zones[base + z][1] = mask.adjustments.split_tone.zone(z).saturation;
                    }
                }
                slot++;
            }
        }

        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));
        SDL_PushGPUFragmentUniformData(cmd, 1, &es.dc, sizeof(es.dc));
        SDL_PushGPUFragmentUniformData(cmd, 2, &es.mc, sizeof(es.mc));
        SDL_PushGPUFragmentUniformData(cmd, 3, &es.st, sizeof(es.st));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);
    }

    // Reset viewport/scissor to full window for ImGui overlay
    {
        SDL_GPUViewport full_vp = {};
        full_vp.x = 0;
        full_vp.y = 0;
        full_vp.w = static_cast<float>(sc_w);
        full_vp.h = static_cast<float>(sc_h);
        full_vp.min_depth = 0.0f;
        full_vp.max_depth = 1.0f;
        SDL_SetGPUViewport(pass, &full_vp);

        SDL_Rect full_scissor = {};
        full_scissor.x = 0;
        full_scissor.y = 0;
        full_scissor.w = static_cast<int>(sc_w);
        full_scissor.h = static_cast<int>(sc_h);
        SDL_SetGPUScissor(pass, &full_scissor);
    }

    ImGui_ImplSDLGPU3_RenderDrawData(draw_data, cmd, pass, nullptr);
    SDL_EndGPURenderPass(pass);
    SDL_SubmitGPUCommandBuffer(cmd);
}

// ── Main entry point ──

int show_ui(Options& opts, const char* initial_path)
{
    // ── SDL + window init ──
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    init_file_dialog_events();

    EngineState es;

    es.window = SDL_CreateWindow(
        "Chiaroscuro", 1280, 720,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_MAXIMIZED);
    if (!es.window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    // Set window icon from embedded data (grayscale → RGBA)
    {
        SDL_Surface* icon = SDL_CreateSurface(ICON_SIZE, ICON_SIZE, SDL_PIXELFORMAT_RGBA32);
        if (icon) {
            auto* dst = static_cast<unsigned char*>(icon->pixels);
            for (int i = 0; i < ICON_SIZE * ICON_SIZE; ++i) {
                unsigned char g = ICON_PIXELS[i];
                dst[i * 4 + 0] = g;
                dst[i * 4 + 1] = g;
                dst[i * 4 + 2] = g;
                dst[i * 4 + 3] = 255;
            }
            SDL_SetWindowIcon(es.window, icon);
            SDL_DestroySurface(icon);
        }
    }

    // ── GPU device init (image-independent) ──
    if (!init_gpu_device(es.gpu, es.window)) {
        SDL_DestroyWindow(es.window);
        SDL_Quit();
        return 1;
    }

    // ── ImGui init ──
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    apply_custom_theme();

    ImGui_ImplSDL3_InitForSDLGPU(es.window);
    ImGui_ImplSDLGPU3_InitInfo imgui_gpu_init = {};
    imgui_gpu_init.Device = es.gpu.device;
    imgui_gpu_init.ColorTargetFormat = es.gpu.swapchain_format;
    ImGui_ImplSDLGPU3_Init(&imgui_gpu_init);

    // ── Initial state ──
    es.ds = std::make_unique<DrawState>(DrawState{es.empty_dp});
    es.ds->has_image = false;
    es.ds->logo_texture = create_logo_texture(es.gpu.device);

    // Eagerly init GPU chroma denoise singleton on the main thread so that
    // background refinement threads find it already initialised (Vulkan driver
    // crashes if two SDL_GPUDevices are created concurrently from different threads).
    raw_mono::wavelet_gpu_available();

    // Queue initial file for the main loop's handle_pending_open()
    // (same code path as drag-and-drop / file dialog — one flow for all opens).
    if (initial_path)
        es.pending_open = initial_path;

    es.main_ctx = ImGui::GetCurrentContext();
    es.wait_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_WAIT);

    // ── Main loop ──
    while (es.running) {
        uint64_t frame_start = SDL_GetTicks();

        if (handle_pending_open(es, opts)) continue;
        handle_refinement_ready(es);
        handle_pending_export(es);
        reprocess_if_dirty(es);
        handle_events(es);
        coalesce_and_save(es);

        if (es.ds->render_dirty) {
            es.needs_render = true;
            es.ds->render_dirty = false;
        }
        if (!es.needs_render) { SDL_Delay(16); continue; }

        build_imgui_frame(es);
        render_gpu_frame(es);

        // Keep rendering while ImGui has active widgets (text inputs,
        // combos, animations) — otherwise they won't update until the
        // next SDL event (e.g. mouse move).
        ImGuiIO& io = ImGui::GetIO();
        es.needs_render = io.WantCaptureMouse || io.WantCaptureKeyboard
                       || io.WantTextInput;

        uint64_t elapsed = SDL_GetTicks() - frame_start;
        if (elapsed < 16)
            SDL_Delay((Uint32)(16 - elapsed));
    }

    // ── Cleanup ──

    // Cancel background refinement before destroying resources
    cancel_refinement(es);

    // Final sidecar save
    if (es.image && !es.ds->sidecar_input_path.empty() && es.ds->sidecar_opts)
        save_sidecar(es.ds->sidecar_input_path.c_str(),
                     *es.ds->sidecar_opts, es.ds->history,
                     es.ds->current_preset.c_str(),
                     es.ds->current_filter.c_str());

    if (es.image)
        es.masks = es.ds->masks;

    SDL_DestroyCursor(es.wait_cursor);
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    if (es.ds->logo_texture)
        SDL_ReleaseGPUTexture(es.gpu.device, es.ds->logo_texture);
    cleanup_gpu(es.gpu, es.window);
    SDL_DestroyWindow(es.window);
    SDL_Quit();

    // ── Export on exit (only if image was loaded) ──
    if (es.image && initial_path) {
        auto& pi = *es.image;

        std::string out_path;
        if (opts.output_path) {
            out_path = opts.output_path;
        } else {
            const char* ext = opts.output_jpeg ? ".jpg" : ".dng";
            out_path = make_output_path(initial_path, opts.suffix, ext);
        }

        try {
            export_image(pi, es.masks, out_path.c_str(), initial_path,
                         opts.output_jpeg, opts.jpeg_quality, 1.0f,
                         opts.clip, opts.output_bits);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error writing output: %s\n", e.what());
            return 1;
        }

        if (!opts.quiet)
            std::printf("Output: %s\n", out_path.c_str());
    }

    return 0;
}

} // namespace raw_mono

#else // !HAS_PREVIEW

#include "display_processing.h"

namespace raw_mono {

int show_ui(Options&, const char*)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 1;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
