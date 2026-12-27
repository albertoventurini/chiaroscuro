#include "raw_mono/preview.h"
#include "raw_mono/coating.h"
#include "raw_mono/grain.h"
#include "raw_mono/tone_curve.h"
#include "raw_mono/jpeg_writer.h"
#include "raw_mono/filters.h"
#include "raw_mono/colour_filter.h"
#include "denoise_wavelet_gpu.h"
#include "raw_mono/lens_correction.h"
#include "raw_mono/geometry.h"
#include "raw_mono/fourier_local_laplacian.h"
#include "display_processing.h"
#include "mask_composite.h"
#include "viewport_region.h"
#include "pipeline_runner.h"
#include "upstream.h"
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

// RGBA8 texture from pixel data (w*h*4 bytes); nullptr on failure.
static SDL_GPUTexture* create_rgba_texture(SDL_GPUDevice* device,
                                           const unsigned char* rgba, int w, int h)
{
    SDL_GPUTextureCreateInfo info = {};
    info.type = SDL_GPU_TEXTURETYPE_2D;
    info.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    info.width = w;
    info.height = h;
    info.layer_count_or_depth = 1;
    info.num_levels = 1;
    SDL_GPUTexture* tex = SDL_CreateGPUTexture(device, &info);
    if (!tex) return nullptr;

    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(w) * h * 4;
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);
    if (!tbuf) { SDL_ReleaseGPUTexture(device, tex); return nullptr; }
    void* dst = SDL_MapGPUTransferBuffer(device, tbuf, false);
    std::memcpy(dst, rgba, tbuf_info.size);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureTransferInfo src = {};
    src.transfer_buffer = tbuf;
    src.pixels_per_row = w;
    SDL_GPUTextureRegion region = {};
    region.texture = tex;
    region.w = w;
    region.h = h;
    region.d = 1;
    SDL_UploadToGPUTexture(cp, &src, &region, false);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    return tex;
}

// Hue mixer affected-area overlay: keep es.hue_overlay_tex in step with the
// hovered band.  The band weight w_b·s is averaged down to at most 1024 px
// on the long side, warped through the geometry like the image (bilinear
// is enough for an overlay), and stored as the band's colour with alpha
// proportional to the weight.
static void update_hue_overlay(EngineState& es)
{
    const int band = es.ds->hue_overlay_band;
    const raw_mono::HueField& f = es.upstream.hue_field;
    const auto& geo = es.ds->dp.user.geometry;
    if (band < 0 || f.empty()) return;
    if (es.hue_overlay_tex && band == es.hue_overlay_band
        && es.upstream.field_gen == es.hue_overlay_field_gen
        && geo == es.hue_overlay_geometry)
        return;

    const std::vector<float> full = raw_mono::hue_band_weight_map(f, band);
    const int step = std::max(1, (std::max(f.width, f.height) + 1023) / 1024);
    MonoImage m;
    m.width = f.width / step;
    m.height = f.height / step;
    m.white_level = 1.0f;
    m.data.assign(static_cast<size_t>(m.width) * m.height, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < m.height; ++y)
        for (int x = 0; x < m.width; ++x) {
            float sum = 0.0f;
            for (int j = 0; j < step; ++j)
                for (int i = 0; i < step; ++i)
                    sum += full[static_cast<size_t>(y * step + j) * f.width + x * step + i];
            m.data[static_cast<size_t>(y) * m.width + x] = sum / (step * step);
        }
    if (!geo.is_identity())
        raw_mono::apply_geometry_bilinear(m, geo);

    const float* c = raw_mono::hue_bands[band].swatch;
    std::vector<unsigned char> rgba(m.data.size() * 4);
    for (size_t i = 0; i < m.data.size(); ++i) {
        const float w = std::clamp(m.data[i], 0.0f, 1.0f);
        rgba[i * 4 + 0] = static_cast<unsigned char>(c[0] * 255.0f + 0.5f);
        rgba[i * 4 + 1] = static_cast<unsigned char>(c[1] * 255.0f + 0.5f);
        rgba[i * 4 + 2] = static_cast<unsigned char>(c[2] * 255.0f + 0.5f);
        rgba[i * 4 + 3] = static_cast<unsigned char>(w * 0.7f * 255.0f + 0.5f);
    }
    if (es.hue_overlay_tex)
        SDL_ReleaseGPUTexture(es.gpu.device, es.hue_overlay_tex);
    es.hue_overlay_tex = create_rgba_texture(es.gpu.device, rgba.data(), m.width, m.height);
    es.hue_overlay_band = band;
    es.hue_overlay_field_gen = es.upstream.field_gen;
    es.hue_overlay_geometry = geo;
}

// Hue mixer targeted tool: sample the colour under a preview point (window
// coordinates relative to the viewport) and start a drag.  The point is
// mapped back through the geometry to the hue field, which is in source
// pixels.  Returns false when there is nothing to sample.
static bool hue_pick_begin(DrawState& ds, const ViewState& view,
                           const raw_mono::HueField& field,
                           float mx, float my, float screen_y)
{
    float nx, ny;
    if (field.empty() || !screen_to_image_norm(view, mx, my, nx, ny))
        return false;
    float su = nx, sv = ny;
    const raw_mono::GeometryParams& g = ds.dp.user.geometry;
    if (!g.is_identity()) {
        float inv[3][3];
        raw_mono::build_inverse_homography(g, field.width, field.height, inv);
        const float cu = nx - 0.5f, cv = ny - 0.5f;
        const float sw = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
        su = (inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / sw + 0.5f;
        sv = (inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / sw + 0.5f;
    }
    const int x = static_cast<int>(su * field.width);
    const int y = static_cast<int>(sv * field.height);
    if (x < 0 || y < 0 || x >= field.width || y >= field.height)
        return false;
    float hue, s;
    raw_mono::hue_field_at(field, x, y, hue, s);
    raw_mono::hue_band_weights(hue, ds.hue_pick_w);
    // The windows are wide; move only the bands the colour clearly is in.
    for (float& w : ds.hue_pick_w)
        if (w < 0.3f) w = 0.0f;
    ds.hue_pick_s = s;
    ds.hue_pick_nx = nx;
    ds.hue_pick_ny = ny;
    ds.hue_pick_valid = true;
    ds.hue_pick_dragging = true;
    ds.hue_pick_start_y = screen_y;
    for (int b = 0; b < raw_mono::kHueBands; ++b)
        ds.hue_pick_start_ev[b] = ds.dp.user.hue_mix.ev[b];
    ds.last_active_control = "Hue Mixer";
    return true;
}

// Drag: the sampled point moves by Δ EV = pixels up / 150, spread over the
// bands by its weights w.  Its gain is s·Σ w_b·ev_b, so the bands move by
// Δ·w_b / (s·Σ w²); s is floored so that a near-grey point does not throw
// the sliders to their ends.
static void hue_pick_drag(DrawState& ds, float screen_y)
{
    float w2 = 0.0f;
    for (float w : ds.hue_pick_w) w2 += w * w;
    const float delta = (ds.hue_pick_start_y - screen_y) / 150.0f
                        / (std::max(ds.hue_pick_s, 0.25f) * std::max(w2, 0.5f));
    for (int b = 0; b < raw_mono::kHueBands; ++b)
        ds.dp.user.hue_mix.ev[b] = std::clamp(
            ds.hue_pick_start_ev[b] + delta * ds.hue_pick_w[b],
            -raw_mono::kHueMixMaxEv, raw_mono::kHueMixMaxEv);
    ds.dirty = true;
    ds.hist_dirty = true;
}

// Apply debug view: overwrite working image with a visualization.
// Writes display-referred [0,1] sRGB values directly (post-display-chain).
static void apply_debug_view(MonoImage& working, int debug_view,
                             const DemosaicRgbImage& base_rgb,
                             const std::vector<float>& gain_map,
                             const std::vector<float>& denoise_weight,
                             const std::vector<float>& sharpen_mask,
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
            float g = raw_mono::shaped_gain(gain_map[i], filter_strength,
                                            gain_ceiling);
            working.data[i] = std::clamp(g * 0.5f, 0.0f, 1.0f);
        }
    } else if (debug_view == 4) {
        // Denoise mask: white = fully denoised, black = untouched.
        const bool have = denoise_weight.size() == n;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            working.data[i] = have ? denoise_weight[i] : 0.0f;
    } else if (debug_view == 5) {
        // Sharpen mask: white = full pixel sharpen, black = untouched.
        const bool have = sharpen_mask.size() == n;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            working.data[i] = have ? sharpen_mask[i] : 0.0f;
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
    // The edit load_and_process() rendered with (restoring the sidecar
    // snapshot below may change dp.user).
    const raw_mono::UserParams loaded_user = dp.user;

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

    // Lens correction status: probe the profile independently of whether
    // correction was applied at load, so the toggle works when it starts off.
    {
        LensCorrectionResult lp = find_lens_profile(
            pi.metadata.make, pi.metadata.model,
            pi.metadata.lens_make, pi.metadata.lens_model,
            pi.metadata.focal_length, pi.metadata.aperture);
        es.ds->lens_correction_available = lp.profile_found;
        es.ds->lens_profile_info = lp.profile_found ? lp.lens_name : std::string();
    }

    es.ds->auto_sharpen_sigma = pi.auto_sharpen_sigma;

    // Filter state
    es.ds->filter_interactive = pi.has_rgb;
    es.ds->current_filter = es.ds->dp.user.filter_name;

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

    // Upstream steps: load_and_process() has applied dehaze to base_rgb; the
    // first frame runs the rest (all of it if a denoise is on).
    es.failed_edit.reset();
    es.applied_lens_correction = pi.lens_correction_applied;
    if (pi.has_rgb && pi.pre_dehaze_rgb.data.empty())
        pi.pre_dehaze_rgb = pi.base_rgb;
    es.upstream = UpstreamState{};
    es.detail_noise_stale = true;
    if (pi.has_rgb)
        es.upstream.mark_rgb_current(loaded_user);
    es.upstream.scene = pi.mono;
    es.finished_edit.reset();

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

static bool is_raw_file(const std::string& path) {
    return raw_mono::detect_input_type(path.c_str()) != raw_mono::InputFileType::tiff;
}

// Two-phase file open. Returns true if caller should continue (skip rest of loop).
static bool handle_pending_open(EngineState& es, Options& opts)
{
    static std::future<ProcessedImage> open_future;

    // Phase 1: kick off background load
    if (!es.pending_open.empty() && !es.open_loading) {
        // The current photo's jobs come first: exports finish, edits stop.
        if (es.exporting()) return false;
        if (es.edit_job) {
            es.edit_job->job.cancel();
            return false;
        }
        es.open_loading = true;

        // Save current sidecar before switching
        if (es.image && es.ds->sidecar_save_pending
            && !es.ds->sidecar_input_path.empty() && es.ds->sidecar_opts) {
            save_sidecar(es.ds->sidecar_input_path.c_str(),
                         *es.ds->sidecar_opts, es.ds->history,
                         es.ds->current_preset.c_str());
        }
        // Release old textures and mark UI as image-less so draw code
        // doesn't access freed data while the async load runs.
        if (es.image) {
            release_image_textures(es.gpu);
            es.image.reset();
            es.ds->has_image = false;
        }

        // Launch async load (full pipeline with the user's demosaicer)
        std::string path = es.pending_open;  // copy for lambda
        auto load_opts = opts;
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

        es.pending_open.clear();
        es.open_loading = false;
        es.needs_render = true;
        return true;
    }

    return false;
}

static void show_status(EngineState& es, std::string text)
{
    es.ds->status_text = std::move(text);
    es.status_until = SDL_GetTicks() + 6000;
    es.needs_render = true;
}

// Value of a photo pixel as displayed, before exposure: the scene is stored
// before geometry, so its own pixel there can be another part of the photo.
static float photo_value(const EngineState& es, int col, int row)
{
    const MonoImage& m = es.upstream.scene;
    return raw_mono::WarpSampler(m.data.data(), m.width, m.height,
                                 es.ds->dp.user.geometry).at(col, row);
}

// The photo as masks see it: after geometry, as in the export.
static SceneRef mask_scene_ref(const EngineState& es)
{
    const MonoImage& m = es.upstream.scene;
    return {m.data.data(), m.width, m.height, m.white_level, es.mask_geometry,
            es.masks_quick ? raw_mono::WarpQuality::bilinear
                           : raw_mono::WarpQuality::lanczos};
}

// Luminance masks and feathering follow the photo's pixels: remake them.
static void remake_photo_masks(EngineState& es)
{
    es.masks_quick = es.ds->interacting;
    for (Mask& m : es.ds->masks.masks)
        if (raw_mono::uses_photo(m)) m.alpha_dirty = true;
}

// Whether the finished picture differs from the current edit at most by
// geometry (and crop, which is not part of the picture).
static bool only_geometry_changed(const EngineState& es)
{
    if (!es.finished_edit) return false;
    EditSnapshot now = capture_snapshot(*es.ds);
    now.params.geometry = es.finished_edit->params.geometry;
    now.params.crop = es.finished_edit->params.crop;
    now.params.crop_aspect = es.finished_edit->params.crop_aspect;
    return now == *es.finished_edit;
}

// Quick rotation and perspective while dragging: turn the finished picture
// from its geometry to the new one.  Its masks turn with it, and what was
// outside the frame stays black, until release.
static void turn_finished_picture(EngineState& es)
{
    const GeometryParams& from = es.finished_edit->params.geometry;
    const GeometryParams& to = es.ds->dp.user.geometry;
    if (from == to) {
        if (es.gpu.warped_texture) {
            SDL_ReleaseGPUTexture(es.gpu.device, es.gpu.warped_texture);
            es.gpu.warped_texture = nullptr;
        }
    } else if (SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device)) {
        float inv[3][3];
        raw_mono::build_relative_inverse_homography(from, to, es.gpu.full_w,
                                                    es.gpu.full_h, inv);
        dispatch_geometry_warp(es.gpu, cmd, inv, /*use_lanczos=*/false);
        SDL_SubmitGPUCommandBuffer(cmd);
    }
    es.active_texture = es.gpu.texture;
    es.viewport_region_active = false;
}

// The displayed scene was replaced: drop what was derived from it.
static void on_scene_changed(EngineState& es)
{
    es.finished_edit.reset();
    es.ds->dirty = true;
    es.ds->hist_dirty = true;
    es.viewport_cache_valid = false;
    es.display_cache.invalidate();
    es.detail_noise_stale = true;
    remake_photo_masks(es);
    if (es.gpu_chain_active) {
        upload_texture(es.gpu, es.upstream.scene.data.data(), false);
        es.applied_geometry_gpu = {};  // force geometry re-dispatch
        es.geometry_lanczos_done = false;
    }
}

static void on_gain_changed(EngineState& es)
{
    es.ds->current_filter = es.ds->dp.user.filter_name;
    es.gpu_chain_active = false;
}

// Take back a finished (or stopped) edit job's buffers and show its result.
static void collect_edit_job(EngineState& es)
{
    const std::unique_ptr<EditJob> j = std::move(es.edit_job);
    const bool new_scene = finish_edit_job(*j, *es.image, es.upstream);
    if (j->lens_done)
        es.applied_lens_correction = j->user.lens_correction;
    if (new_scene) {
        on_scene_changed(es);
        if (j->noise.valid()) {
            es.image->display_params.detail_noise = j->noise;
            es.detail_noise_stale = false;
        }
    }
    // A stopped job may have replaced the gain without saying so.
    if (j->result.gain_changed || !j->job.succeeded())
        on_gain_changed(es);
    es.failed_edit.reset();
    if (!j->job.error().empty()) {
        std::fprintf(stderr, "Error: %s\n", j->job.error().c_str());
        show_status(es, "Processing failed: " + j->job.error());
        es.failed_edit = j->user;
    }
    es.ds->no_shake_found = es.image->shake_measured && !es.image->shake_path.found;
    // Look again: settings may have changed meanwhile, or slow steps remain.
    es.ds->dirty = true;
    es.needs_render = true;
}

// Collect finished background jobs, and start the next export.
static void handle_jobs(EngineState& es)
{
    if (es.edit_job && !es.running)
        es.edit_job->job.cancel();
    if (es.edit_job && es.edit_job->job.finished())
        collect_edit_job(es);

    if (es.export_job && es.export_job->job.finished()) {
        const auto j = std::move(es.export_job);
        if (j->job.succeeded()) {
            const std::string& out = j->request.out_path;
            show_status(es, "Exported " + out.substr(out.find_last_of('/') + 1));
        } else {
            std::fprintf(stderr, "Error: export failed: %s\n", j->job.error().c_str());
            show_status(es, "Export failed: " + j->job.error());
        }
        es.ds->dirty = true;   // edits that waited for the export
    }

    // Export dialog confirmed: keep the settings of this moment.
    auto& ex = es.ds->export_settings;
    if (ex.do_export && !ex.output_path.empty() && es.image)
        es.export_queue.push_back({es.image->display_params, es.ds->masks,
                                   ex.output_path, es.ds->file_path,
                                   ex.quality, ex.scale});
    ex.do_export = false;

    if (!es.export_queue.empty() && !es.export_job && !es.edit_job) {
        try {
            es.export_job = start_export_job(*es.image,
                                             std::move(es.export_queue.front()),
                                             es.applied_lens_correction);
        } catch (const std::exception& e) {   // out of memory
            std::fprintf(stderr, "Error: export failed: %s\n", e.what());
            show_status(es, std::string("Export failed: ") + e.what());
        }
        es.export_queue.pop_front();
    }

    // Progress for the toolbar.  Jobs that end quickly are not shown, so
    // that the bar does not flicker.
    constexpr double SHOW_AFTER_S = 0.25;
    constexpr uint64_t REDRAW_MS = 50;
    const BackgroundJob* job = es.export_job ? &es.export_job->job
                             : es.edit_job   ? &es.edit_job->job : nullptr;
    const uint64_t now = SDL_GetTicks();
    if (job && job->age().count() >= SHOW_AFTER_S) {
        es.ds->job_label = work_step_label(job->step());
        if (es.export_job)
            es.ds->job_label = "Exporting: " + es.ds->job_label;
        es.ds->job_fraction = job->fraction();
        if (now - es.last_progress_draw >= REDRAW_MS) {
            es.last_progress_draw = now;
            es.needs_render = true;
        }
    } else if (!es.ds->job_label.empty()) {
        es.ds->job_label.clear();
        es.needs_render = true;
    }
    if (!es.ds->status_text.empty() && now >= es.status_until) {
        es.ds->status_text.clear();
        es.needs_render = true;
    }
}

// Bring the scene up to date with the settings: the fast steps here, the
// slow ones in a background job after release.
static void update_scene(EngineState& es)
{
    auto& pi = *es.image;
    DisplayParams& dp = pi.display_params;
    const raw_mono::UserParams& u = dp.user;

    if (es.edit_job) {
        // The upstream buffers are in the job.  Stop it if the step it is on
        // would have to be redone anyway.
        if (!step_still_wanted(es.edit_job->job.step(), es.edit_job->user, u, pi))
            es.edit_job->job.cancel();
        return;
    }

    UpstreamHooks hooks;
    hooks.wavelet_denoise = [](const MonoImage& in, float sigma,
                               const raw_mono::WaveletDenoiseParams& wp,
                               const raw_mono::Progress& progress) {
        return raw_mono::denoise_wavelet_gpu(in, sigma, wp, progress);
    };
    hooks.chroma_denoise = [](DemosaicRgbImage& rgb, float strength,
                              const raw_mono::Progress& progress) {
        raw_mono::chroma_denoise_rgb_gpu(rgb, strength, progress);
    };
    hooks.debug_masks = true;
    hooks.need_hue_field = es.ds->hue_pick_mode || es.ds->hue_overlay_band >= 0;
    hooks.log_timing = true;

    const bool interacting = es.ds->interacting;
    const bool can_start = !es.exporting() && es.running
        && !(es.failed_edit && step_still_wanted(WorkStep::pixel_sharpen,
                                                 *es.failed_edit, u, pi));
    auto start = [&](EditJobOptions o) {
        o.keep_hue_field = hooks.need_hue_field;
        es.edit_job = start_edit_job(pi, es.upstream, u, o, hooks);
    };

    const bool lens_changed = u.lens_correction != es.applied_lens_correction
        && pi.has_rgb && !pi.raw_demosaic_rgb.data.empty();
    const bool noise_used = uses_detail_noise(u, es.ds->masks);

    bool pending = lens_changed;
    if (first_filter_pending(es.upstream, pi, u)) {
        // Even the fast pass is slow this once: run it in the background.
        // collect_edit_job() comes back here for the rest.
        if (can_start) {
            EditJobOptions o;
            o.interacting = true;
            start(o);
        }
        return;
    }
    const UpstreamResult ur = update_upstream(es.upstream, pi, u,
                                              /*interacting=*/true, hooks);
    pending |= ur.pending;
    if (ur.scene_changed) on_scene_changed(es);
    if (ur.gain_changed) on_gain_changed(es);

    if (!interacting && pending && can_start) {
        EditJobOptions o;
        o.redo_lens = lens_changed;
        o.measure_noise = noise_used;
        start(o);
    }
    // Measured as export does, on the scene before geometry.  While dragging
    // or waiting for a job, an earlier measurement will do.
    if (es.detail_noise_stale && noise_used
        && ((!interacting && !es.edit_job) || !dp.detail_noise.valid())) {
        dp.detail_noise = estimate_detail_noise(es.upstream.scene);
        es.detail_noise_stale = false;
    }
}

// Reprocess image if dirty: filter changes, GPU/CPU display chain, histogram.
static void reprocess_if_dirty(EngineState& es)
{
    if (!es.image || !es.ds->dirty) return;

    auto& pi = *es.image;
    DisplayParams& dp = pi.display_params;

    update_scene(es);

    // Grain size is relative to the cropped width: a crop change (which
    // otherwise only redraws the overlay) must re-render the grain.
    if (es.ds->dp.user.grain.is_active()
        && es.ds->dp.user.crop.width() != es.grain_crop_width) {
        es.grain_crop_width = es.ds->dp.user.crop.width();
        es.ds->dirty = true;
    }

    uint64_t now = SDL_GetTicks();
    if (es.ds->dirty && (now - es.last_process_time >= PROCESS_INTERVAL_MS)) {
        // After a geometry change, and once more in full quality on release
        if (dp.user.geometry != es.mask_geometry
            || (es.masks_quick && !es.ds->interacting)) {
            es.mask_geometry = dp.user.geometry;
            remake_photo_masks(es);
        }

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
                es.finished_edit.reset();
                upload_texture(es.gpu, es.upstream.scene.data.data(), false);
                es.active_texture = es.gpu.texture;
                es.gpu_chain_active = true;
                es.applied_geometry_gpu = {};  // force geometry re-dispatch
                es.geometry_lanczos_done = false;
            }

            build_tone_lut(es.lut_atlas, GPU_LUT_SIZE,
                           dp.user.base_curve,
                           dp.black_point, dp.white_point);
            apply_tone_controls_to_lut(es.lut_atlas, GPU_LUT_SIZE,
                                       dp.user.parametric, dp.user.contrast,
                                       dp.user.soft_contrast, dp.user.tonal_shift,
                                       dp.user.lift_whites, dp.user.deepen_blacks,
                                       dp.zone_moves());

            es.dc.gain = dp.base_gain * std::pow(2.0f, dp.user.ev)
                    / es.upstream.scene.white_level;
            es.dc.bypass = 0.0f;

            es.mc = {};
            es.mc.overlay_idx = -1;
            es.overlay_spare_mask_idx = -1;
            const SceneRef scene_ref = mask_scene_ref(es);

            float alpha_scale = std::min(1.0f, std::min(
                float(es.view.win_w) / es.upstream.scene.width,
                float(es.view.win_h) / es.upstream.scene.height));
            int alpha_w = std::max(1, int(es.upstream.scene.width * alpha_scale));
            int alpha_h = std::max(1, int(es.upstream.scene.height * alpha_scale));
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
                for (int r = 0; r < NUM_ZONE_GROUPS; ++r)
                    combined_pa[r] += mask.adjustments.parametric[r];
                apply_tone_controls_to_lut(row, GPU_LUT_SIZE, combined_pa,
                    dp.user.contrast + mask.adjustments.contrast,
                    dp.user.soft_contrast + mask.adjustments.soft_contrast,
                    dp.user.tonal_shift + mask.adjustments.tonal_shift,
                    dp.user.lift_whites + mask.adjustments.lift_whites,
                    dp.user.deepen_blacks + mask.adjustments.deepen_blacks,
                    zone_moves(mask.adjustments.zones, dp.zone_moves()));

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

            // All rows, also those no mask uses: the upload starts from a new
            // texture, and filtering row 0 can touch row 1.  Left undefined, it
            // turned white pixels black.
            upload_lut_atlas(es.gpu, es.lut_atlas, GPU_LUT_ROWS);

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
                    int K = 6;
                    std::vector<float> c_k, omega_k;
                    compute_fourier_coefficients(ZONED_SIGMA_R, 1.0f, K, c_k, omega_k);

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

                    // First: it uses the clarity blur's scratch texture.
                    es.gpu.usm_base_ready = false;
                    if (uses_detail_noise(dp.user))
                        dispatch_usm_base(es.gpu, comp_cmd, dp.detail_noise);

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
            if (es.ds->interacting && only_geometry_changed(es)) {
                turn_finished_picture(es);
            } else if (es.ds->interacting) {
                // Only the visible part, at screen resolution
                ViewportRegion vr = compute_viewport_region(es.view,
                    es.upstream.scene.width, es.upstream.scene.height);

                // Reuse cached extraction if viewport geometry hasn't changed
                if (!es.viewport_cache_valid
                    || !viewport_region_same_geometry(vr, es.cached_viewport_vr)
                    || es.cached_viewport_geometry != dp.user.geometry) {
                    es.cached_viewport_scene = extract_viewport_region(
                        es.upstream.scene, vr, dp.user.geometry);
                    es.cached_viewport_geometry = dp.user.geometry;
                    es.cached_viewport_vr = vr;
                    es.viewport_cache_valid = true;
                    es.display_cache.invalidate();
                }

                MonoImage vr_working = es.cached_viewport_scene;

                // Skip grain during interactive preview (position-dependent)
                DisplayParams dp_interactive = dp;
                dp_interactive.user.grain = {};
                // The noise was measured at full resolution; averaging
                // pixels removes most of it anyway.
                if (vr.out_w != vr.src_w || vr.out_h != vr.src_h)
                    dp_interactive.detail_noise = {};

                if (es.ds->masks.has_active_masks()) {
                    AlphaViewportInfo avp{es.upstream.scene.width, es.upstream.scene.height,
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
                                     pi.base_rgb, es.upstream.gain,
                                     es.upstream.adaptive_denoise_weight,
                                     es.upstream.pixel_sharpen_mask,
                                     es.ds->dp.user.filter_strength,
                                     es.ds->dp.user.gain_ceiling);

                ensure_viewport_texture(es.gpu, viewport_buf.width, viewport_buf.height);
                upload_texture(es.gpu, viewport_buf.data.data(), true);
                es.active_texture = es.gpu.small_texture;

                es.viewport_region_active = true;
                es.active_viewport = vr;
            } else {
                es.viewport_region_active = false;
                es.viewport_cache_valid = false;
                es.display_cache.invalidate();
                SDL_SetCursor(es.wait_cursor);
                SDL_PumpEvents();

                // Apply CPU geometry warp (Lanczos-3 for release quality)
                MonoImage scene_for_chain = es.upstream.scene;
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
                                     pi.base_rgb, es.upstream.gain,
                                         es.upstream.adaptive_denoise_weight,
                                         es.upstream.pixel_sharpen_mask,
                                     es.ds->dp.user.filter_strength,
                                     es.ds->dp.user.gain_ceiling);

                upload_texture(es.gpu, es.working.data.data(), false);
                es.finished_edit = capture_snapshot(*es.ds);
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
        } else if (es.ds->interacting && !es.gpu_chain_active) {
            // es.working changes only on release: keep the histogram until then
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

        case SDL_EVENT_KEY_UP:
            es.needs_render = true;  // the brush cursor shows Ctrl
            break;

        case SDL_EVENT_KEY_DOWN:
            es.needs_render = true;
            if (es.ds->brush_painting && ev.key.key != SDLK_ESCAPE)
                break;  // finish the stroke first
            // Undo / redo: also after a click on a slider, but not while
            // typing, where the text field has its own undo.
            if (es.image && !io.WantTextInput && ev.key.key == SDLK_Z
                && (ev.key.mod & SDL_KMOD_CTRL)) {
                if (!es.ds->interacting) {
                    if (ev.key.mod & SDL_KMOD_SHIFT) redo(*es.ds);
                    else undo(*es.ds);
                }
                break;
            }
            if (!io.WantTextInput && (ev.key.scancode == SDL_SCANCODE_LEFTBRACKET
                                      || ev.key.scancode == SDL_SCANCODE_RIGHTBRACKET)
                && active_brush(*es.ds)) {
                const float dir =
                    ev.key.scancode == SDL_SCANCODE_RIGHTBRACKET ? 1.0f : -1.0f;
                if (ev.key.mod & SDL_KMOD_SHIFT)
                    es.ds->brush_softness = std::clamp(
                        es.ds->brush_softness + 0.1f * dir, 0.0f, 1.0f);
                else
                    es.ds->brush_size = std::clamp(
                        es.ds->brush_size * std::pow(1.15f, dir),
                        BRUSH_SIZE_MIN, BRUSH_SIZE_MAX);
                break;
            }
            if (!io.WantCaptureKeyboard) {
                if (ev.key.key == SDLK_ESCAPE && es.ds->brush_painting) {
                    brush_cancel(*es.ds);
                } else if (ev.key.key == SDLK_ESCAPE) {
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
                            float scene_val = photo_value(es, col, row);
                            float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                            float exposed = scene_val * total_gain / es.upstream.scene.white_level;
                            const int group = tone_readout(dp, exposed).group;
                            dp.user.parametric[group] += 0.01f * ev.wheel.y;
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
                const bool space_held =
                    SDL_GetKeyboardState(nullptr)[SDL_SCANCODE_SPACE];
                if (es.ds->brush_painting) {
                    // Finish the stroke first
                } else if (!io.WantCaptureMouse
                           && (ev.button.button == SDL_BUTTON_MIDDLE
                               || (ev.button.button == SDL_BUTTON_LEFT && space_held))) {
                    es.panning = true;
                } else if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
                           && active_brush(*es.ds)) {
                    const bool ctrl_held = (SDL_GetModState() & SDL_KMOD_CTRL) != 0;
                    brush_begin(*es.ds, es.view, ev.button.x - es.ds->viewport.x,
                                ev.button.y - es.ds->viewport.y,
                                ctrl_held || es.ds->brush_erase);
                } else if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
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
                    if (es.ds->hue_pick_mode && !alt_held && !es.ds->mask_mode) {
                        if (!hue_pick_begin(*es.ds, es.view, es.upstream.hue_field,
                                            ev.button.x - es.ds->viewport.x,
                                            ev.button.y - es.ds->viewport.y,
                                            ev.button.y))
                            es.panning = true;
                    } else if (alt_held && es.ds->masks.selected >= 0) {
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
                                        lum->target = photo_value(es, col, row);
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
                if (ev.button.button == SDL_BUTTON_MIDDLE)
                    es.panning = false;
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    if (es.ds->brush_painting)
                        brush_finish(*es.ds, es.view);
                    if (es.ds->crop_drag_edge >= 0 || es.ds->crop_drag_interior) {
                        es.ds->crop_drag_edge = -1;
                        es.ds->crop_drag_interior = false;
                        es.ds->history.push(capture_snapshot(*es.ds), "Crop");
                        es.ds->sidecar_save_pending = true;
                    }
                    if (es.ds->hue_pick_dragging) {
                        es.ds->hue_pick_dragging = false;
                        es.ds->dirty = true;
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
                if (es.ds->brush_painting) {
                    brush_extend(*es.ds, es.view, ev.motion.x - es.ds->viewport.x,
                                 ev.motion.y - es.ds->viewport.y);
                } else if (es.ds->hue_pick_dragging) {
                    hue_pick_drag(*es.ds, ev.motion.y);
                } else if ((es.ds->crop_drag_edge >= 0 || es.ds->crop_drag_interior)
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
                     es.ds->current_preset.c_str());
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

    int scene_w = es.image ? es.upstream.scene.width : 0;
    int scene_h = es.image ? es.upstream.scene.height : 0;
    es.ds->is_loading = es.open_loading;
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

        // Hue mixer overlay: tint where the hovered band acts.  The hue field
        // is computed on first hover if the mixer and the tool are off.
        if (es.ds->hue_overlay_band >= 0 && es.ds->filter_interactive && !es.ds->crop_mode) {
            if (es.upstream.hue_field.empty()) {
                if (!es.edit_job && !es.exporting())
                    es.ds->dirty = true;
            } else {
                update_hue_overlay(es);
                if (es.hue_overlay_tex) {
                    ImVec2 q[4];
                    const float corners[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
                    for (int k = 0; k < 4; ++k) {
                        image_norm_to_screen(es.view, corners[k][0], corners[k][1], q[k].x, q[k].y);
                        q[k].x += es.ds->viewport.x;
                        q[k].y += es.ds->viewport.y;
                    }
                    ImGui::GetBackgroundDrawList()->AddImageQuad(
                        reinterpret_cast<ImTextureID>(es.hue_overlay_tex),
                        q[0], q[1], q[2], q[3],
                        ImVec2(0, 0), ImVec2(1, 0), ImVec2(1, 1), ImVec2(0, 1));
                }
            }
        }

        // Hue mixer tool: marker at the sampled point
        if (es.ds->hue_pick_mode && es.ds->hue_pick_valid) {
            float sx, sy;
            image_norm_to_screen(es.view, es.ds->hue_pick_nx, es.ds->hue_pick_ny, sx, sy);
            sx += es.ds->viewport.x;
            sy += es.ds->viewport.y;
            ImDrawList* fg = ImGui::GetBackgroundDrawList();
            fg->AddCircle(ImVec2(sx, sy), 7.0f, IM_COL32(0, 0, 0, 200), 0, 3.0f);
            fg->AddCircle(ImVec2(sx, sy), 7.0f, IM_COL32(255, 255, 255, 230), 0, 1.5f);
        }

        // Mask overlays (only while mask panel is open)
        if (es.ds->mask_mode)
            draw_mask_overlays(*es.ds, es.view, &es.upstream.scene, es.gpu_chain_active);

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
                float scene_val = photo_value(es, col, row);
                float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                float exposed = std::clamp(scene_val * total_gain / es.upstream.scene.white_level,
                                           0.0f, 1.0f);
                const ToneReadout tone = tone_readout(dp, exposed);
                ImGui::SetNextWindowBgAlpha(0.7f);
                ImGui::BeginTooltip();
                ImGui::Text("Zone %.1f", tone.zone);
                ImGui::TextDisabled("Shift+scroll: %s", zone_group_names[tone.group]);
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

// The layer of the alpha texture that holds a mask: its own if the display
// chain uses the mask, else a spare one, filled here.
static int mask_alpha_layer(EngineState& es, int mi)
{
    auto& masks = es.ds->masks.masks;
    int slot = 0;
    for (int mj = 0; mj < static_cast<int>(masks.size()) && slot < es.mc.mask_count; ++mj) {
        auto& m2 = masks[mj];
        if (!m2.enabled || m2.shapes.empty() || m2.adjustments.is_zero()) continue;
        if (mj == mi) return slot;
        slot++;
    }

    Mask& mask = masks[mi];
    const int layer = std::min(es.mc.mask_count, 3);
    const bool need_upload = mask.alpha_dirty || es.overlay_spare_mask_idx != mi;
    const SceneRef scene_ref = mask_scene_ref(es);
    const float ov_scale = std::min(1.0f, std::min(
        float(es.view.win_w) / es.upstream.scene.width,
        float(es.view.win_h) / es.upstream.scene.height));
    const int ov_w = std::max(1, int(es.upstream.scene.width * ov_scale));
    const int ov_h = std::max(1, int(es.upstream.scene.height * ov_scale));
    generate_mask_alpha(mask, ov_w, ov_h, &scene_ref);
    if (need_upload) {
        ensure_alpha_texture(es.gpu, ov_w, ov_h);
        upload_alpha_layer(es.gpu, mask.alpha.data(), layer);
        es.overlay_spare_mask_idx = mi;
    }
    return layer;
}

// Acquire swapchain, render image quad, ImGui overlay.
// Returns false if the window cannot take a frame yet: try again later.
static bool render_gpu_frame(EngineState& es)
{
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
    if (!cmd) return false;

    SDL_GPUTexture* swapchain = nullptr;
    Uint32 sc_w, sc_h;
    // Not the waiting variant: the desktop may hold on to the last frames for
    // seconds (busy GPU, hidden window), and a window that waits for them
    // does not answer it and is reported as stuck.
    if (!SDL_AcquireGPUSwapchainTexture(cmd, es.window,
                                        &swapchain, &sc_w, &sc_h)
        || !swapchain) {
        SDL_CancelGPUCommandBuffer(cmd);
        return false;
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

        // Before the textures are bound: a mask layer may need a new one.
        ZoneHighlightParams zh = {};
        // Zones tool: tint the tones of the zone under the pointer.  Zones are
        // those the sliders act on, before the tool's own move, so the tint
        // looks for them where the tool has put them.
        const int selected = es.ds->masks.selected;
        const bool in_mask = es.ds->mask_mode && selected >= 0
            && selected < static_cast<int>(es.ds->masks.masks.size());
        const bool tint = es.ds->zone_tint.first >= 0 && !es.ds->crop_mode;
        if (tint) {
            ZoneMoves moves = dp.zone_moves();
            if (in_mask)
                moves = zone_moves(es.ds->masks.masks[selected].adjustments.zones, moves);
            const ZoneMap map(moves);
            const ZoneRange r = es.ds->zone_tint;
            zh.tint_enabled = 1.0f;
            zh.tint_lo = r.first == 0 ? -1.0f : map(r.first - 0.5f);
            zh.tint_hi = r.last == NUM_ZONES - 1 ? 11.0f : map(r.last + 0.5f);
            // A mask's sliders act only inside the mask.
            zh.tint_layer = in_mask ? static_cast<float>(mask_alpha_layer(es, selected))
                                    : -1.0f;
        }

        // Update overlay_idx.  Not together with the zone tint: two tints on
        // top of each other cannot be read.
        if (es.gpu_chain_active) {
            es.mc.overlay_idx = -1;
            for (int mi = 0; !tint && mi < static_cast<int>(es.ds->masks.masks.size()); ++mi) {
                auto& mask = es.ds->masks.masks[mi];
                if (!mask.show_overlay || mask.shapes.empty()) continue;
                es.mc.overlay_idx = mask_alpha_layer(es, mi);
                break;
            }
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
    return true;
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
    // the background open thread finds it already initialised (Vulkan driver
    // crashes if two SDL_GPUDevices are created concurrently from different threads).
    raw_mono::wavelet_gpu_available();

    // Queue initial file for the main loop's handle_pending_open()
    // (same code path as drag-and-drop / file dialog — one flow for all opens).
    if (initial_path)
        es.pending_open = initial_path;

    es.main_ctx = ImGui::GetCurrentContext();
    es.wait_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_WAIT);

    // ── Main loop ──
    // Closing the window waits for exports; the loop keeps it responsive.
    while (es.running || es.exporting()) {
        uint64_t frame_start = SDL_GetTicks();

        handle_jobs(es);
        if (handle_pending_open(es, opts)) continue;
        reprocess_if_dirty(es);
        handle_events(es);
        coalesce_and_save(es);

        if (es.ds->render_dirty) {
            es.needs_render = true;
            es.ds->render_dirty = false;
        }
        // A hidden window gets no frames; needs_render stays set for later.
        const bool hidden = SDL_GetWindowFlags(es.window)
            & (SDL_WINDOW_OCCLUDED | SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN);
        if (!es.needs_render || hidden) { SDL_Delay(16); continue; }

        build_imgui_frame(es);
        const bool drawn = render_gpu_frame(es);

        // Keep rendering while ImGui has active widgets (text inputs,
        // combos, animations) — otherwise they won't update until the
        // next SDL event (e.g. mouse move).
        ImGuiIO& io = ImGui::GetIO();
        es.needs_render = io.WantCaptureMouse || io.WantCaptureKeyboard
                       || io.WantTextInput || !drawn;

        uint64_t elapsed = SDL_GetTicks() - frame_start;
        if (elapsed < 16)
            SDL_Delay((Uint32)(16 - elapsed));
    }

    // ── Cleanup ──

    if (es.edit_job) {   // the export on exit needs its buffers
        es.edit_job->job.cancel();
        finish_edit_job(*es.edit_job, *es.image, es.upstream);
        if (es.edit_job->lens_done)
            es.applied_lens_correction = es.edit_job->user.lens_correction;
        es.edit_job.reset();
    }

    // Final sidecar save
    if (es.image && !es.ds->sidecar_input_path.empty() && es.ds->sidecar_opts)
        save_sidecar(es.ds->sidecar_input_path.c_str(),
                     *es.ds->sidecar_opts, es.ds->history,
                     es.ds->current_preset.c_str());

    if (es.image)
        es.masks = es.ds->masks;

    SDL_DestroyCursor(es.wait_cursor);
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    if (es.ds->logo_texture)
        SDL_ReleaseGPUTexture(es.gpu.device, es.ds->logo_texture);
    if (es.hue_overlay_tex)
        SDL_ReleaseGPUTexture(es.gpu.device, es.hue_overlay_tex);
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
