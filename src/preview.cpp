#include "raw_mono/preview.h"
#include "raw_mono/jpeg_pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"
#include "display_processing.h"
#include "mask_composite.h"
#include "pipeline_runner.h"
#include "pyramid.h"
#include "sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <variant>

#if HAS_PREVIEW

#include "preview_state.h"
#include "preview_gpu.h"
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

// Compute direct (unsmoothed) gain map for interactive filter switching.
// Returns per-pixel gain values (strength=1). Caller applies pow() for strength.
static std::vector<float> compute_direct_gain(
    const DemosaicRgbImage& rgb, const float filter_weights[3])
{
    return compute_colour_gain_map(rgb, filter_weights);
}

// Apply a cached smooth gain map with strength exponent.
// out = neutral * pow(cached_gain, strength), clamped to [0, wl].
static void apply_cached_gain(MonoImage& out, const MonoImage& neutral,
                              const std::vector<float>& smooth_gain,
                              float strength)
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

float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation,
                               const char* input_path,
                               EditHistory* initial_history,
                               const Options* opts,
                               MaskList* masks_out,
                               const DemosaicRgbImage* rgb_ref,
                               const MonoImage* neutral_mono)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 0.0f;
    }

    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? scene.height : scene.width;
    int disp_h = rotated ? scene.width  : scene.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_MAXIMIZED);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return 0.0f;
    }

    // --- GPU resources ---
    PreviewGPU gpu;
    if (!init_gpu(gpu, window, scene)) {
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 0.0f;
    }

    // --- ImGui init ---
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini
    apply_custom_theme();

    ImGui_ImplSDL3_InitForSDLGPU(window);
    ImGui_ImplSDLGPU3_InitInfo imgui_gpu_init = {};
    imgui_gpu_init.Device = gpu.device;
    imgui_gpu_init.ColorTargetFormat = gpu.swapchain_format;
    ImGui_ImplSDLGPU3_Init(&imgui_gpu_init);

    // --- Pre-compute quarter-res scene for interactive preview ---
    int half_w = (scene.width + 1) / 2;
    int half_h = (scene.height + 1) / 2;

    MonoImage preview_scene;
    preview_scene.width = gpu.quarter_w;
    preview_scene.height = gpu.quarter_h;
    preview_scene.white_level = scene.white_level;
    preview_scene.data.resize(gpu.quarter_w * gpu.quarter_h);
    {
        std::vector<float> half_buf(half_w * half_h);
        downsample_2x(scene.data.data(), half_buf.data(),
                      scene.width, scene.height, half_w, half_h);
        downsample_2x(half_buf.data(), preview_scene.data.data(),
                      half_w, half_h, gpu.quarter_w, gpu.quarter_h);
    }

    // --- View state ---
    ViewState view;
    view.img_w = scene.width;
    view.img_h = scene.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.clear_view_region();
    view.reset();

    // --- Interactive state ---
    SharedState state{dp};
    state.original_curve = dp.user.base_curve;
    state.original_parametric = dp.user.parametric;
    state.original_contrast = dp.user.contrast;
    std::memset(state.hist, 0, sizeof(state.hist));

    // Sidecar state
    if (input_path)
        state.sidecar_input_path = input_path;
    state.sidecar_opts = opts;
    state.current_preset = (opts && opts->preset_name) ? opts->preset_name : "standard";

    // Filter state
    state.rgb_ref = rgb_ref;
    state.neutral_mono = neutral_mono;
    state.filter_interactive = (rgb_ref != nullptr && neutral_mono != nullptr);
    state.current_filter = (opts && opts->filter) ? std::string(opts->filter->name) : "neutral";
    state.dp.user.filter_name = state.current_filter;
    if (opts && opts->filter) {
        state.dp.user.filter_weights[0] = opts->filter->weights[0];
        state.dp.user.filter_weights[1] = opts->filter->weights[1];
        state.dp.user.filter_weights[2] = opts->filter->weights[2];
    }

    // Initialize edit history from sidecar or fresh
    if (initial_history && !initial_history->entries.empty()) {
        state.history = std::move(*initial_history);
        if (state.history.current >= 0)
            restore_snapshot(state, state.history.entries[state.history.current].snapshot);
        fit_view(view, dp.user.crop, false);
    } else {
        state.history.push(capture_snapshot(state), "Initial");
    }

    // Mutable copy for filter recomputation (gain-map modes only)
    MonoImage filtered_scene = scene;
    // Track which filter weights are baked into filtered_scene.
    float applied_weights[3] = {1.0f, 1.0f, 1.0f};
    float applied_strength = 1.0f;
    if (opts && opts->filter) {
        applied_weights[0] = opts->filter->weights[0];
        applied_weights[1] = opts->filter->weights[1];
        applied_weights[2] = opts->filter->weights[2];
    }
    std::vector<float> cached_smooth_gain;  // smooth gain at strength=1 for current weights

    MonoImage working;
    SDL_GPUTexture* active_texture = gpu.texture;
    uint64_t last_process_time = 0;

    // GPU display chain state
    static constexpr int GPU_LUT_SIZE = 1024;
    static constexpr int GPU_LUT_ROWS = 5;  // 1 global + 4 masks per batch
    float lut_atlas[GPU_LUT_SIZE * GPU_LUT_ROWS];
    bool gpu_chain_active = false;
    DisplayChainParams dc = {};
    MaskChainParams mc = {};
    int overlay_spare_mask_idx = -1;  // which mask index occupies the spare overlay layer

    // Cached compute-affecting params — skip GPU compute re-dispatch when
    // only fragment-shader uniforms changed (e.g. structure amount sliders).
    float prev_compute_gain = -1.0f;
    float prev_clarity_radius = -1.0f;
    float prev_structure_radius = -1.0f;
    bool prev_lut_dirty = true;  // force first dispatch
    bool prev_need_clarity = false;
    bool prev_need_structure = false;
    bool deferred_compute = false;  // blur recompute deferred during interaction

    ImGuiContext* main_ctx = ImGui::GetCurrentContext();
    ViewportRect viewport;

    SDL_Cursor* wait_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_WAIT);

    bool running = true;
    bool panning = false;
    bool needs_render = true;   // first frame always renders
    bool prev_crop_mode = false;

    while (running) {
        uint64_t frame_start = SDL_GetTicks();

        // 1. Reprocess if dirty (debounced: max ~20 fps)
        {
            // Filter change detection: recompute filtered_scene if user changed weights or strength
            {
                const float* uw = state.dp.user.filter_weights;
                bool weights_changed = state.filter_interactive
                    && (uw[0] != applied_weights[0]
                     || uw[1] != applied_weights[1]
                     || uw[2] != applied_weights[2]
                     || state.dp.user.filter_strength != applied_strength);

                if (weights_changed) {
                    bool is_neutral = (uw[0] == uw[1] && uw[1] == uw[2]);

                    // Recompute smooth gain if weights changed (not just strength)
                    bool need_gain_recompute = (uw[0] != applied_weights[0]
                                             || uw[1] != applied_weights[1]
                                             || uw[2] != applied_weights[2]);
                    if (need_gain_recompute || (cached_smooth_gain.empty() && !is_neutral)) {
                        SDL_SetCursor(wait_cursor);
                        SDL_PumpEvents();
                        if (!is_neutral) {
                            cached_smooth_gain = compute_direct_gain(
                                *state.rgb_ref, uw);
                        } else {
                            cached_smooth_gain.clear();
                        }
                    }

                    // Apply cached gain with current strength
                    if (!cached_smooth_gain.empty()) {
                        apply_cached_gain(filtered_scene, *state.neutral_mono,
                                          cached_smooth_gain,
                                          state.dp.user.filter_strength);
                    } else {
                        filtered_scene = *state.neutral_mono;
                    }

                    // Rebuild quarter-res preview_scene
                    {
                        std::vector<float> half_buf(half_w * half_h);
                        downsample_2x(filtered_scene.data.data(), half_buf.data(),
                                      filtered_scene.width, filtered_scene.height,
                                      half_w, half_h);
                        downsample_2x(half_buf.data(), preview_scene.data.data(),
                                      half_w, half_h, gpu.quarter_w, gpu.quarter_h);
                    }
                    applied_weights[0] = uw[0];
                    applied_weights[1] = uw[1];
                    applied_weights[2] = uw[2];
                    applied_strength = state.dp.user.filter_strength;
                    state.current_filter = state.dp.user.filter_name;
                    // Force full reprocess + texture re-upload
                    state.dirty = true;
                    state.hist_dirty = true;
                    SDL_SetCursor(SDL_GetDefaultCursor());
                    if (need_gain_recompute) {
                        gpu_chain_active = false;  // weights change: full re-upload
                    } else if (gpu_chain_active) {
                        // Strength-only change: re-upload scene texture directly,
                        // keep gpu_chain_active true so compute dispatch sees a soft
                        // change (lut_dirty → ToneOnly) — avoids expensive blur passes.
                        upload_texture(gpu, filtered_scene.data.data(), false);
                    }
                }
            }

            uint64_t now = SDL_GetTicks();
            if (state.dirty && (now - last_process_time >= PROCESS_INTERVAL_MS)) {
                // Capture LUT dirty flag before draw_controls consumes it
                prev_lut_dirty = state.curve_lut_dirty || state.hist_dirty;

                // Determine CPU fallback: only per-mask clarity forces CPU
                bool need_cpu = false;
                int gpu_mask_count = 0;
                struct ActiveMask { int idx; };
                std::vector<ActiveMask> active_masks;

                for (int mi = 0; mi < static_cast<int>(state.masks.masks.size()); ++mi) {
                    auto& m = state.masks.masks[mi];
                    if (!m.enabled || m.shapes.empty() || m.adjustments.is_zero()) continue;
                    if (m.adjustments.clarity != 0.0f || !m.adjustments.structure.is_zero()) { need_cpu = true; break; }
                    active_masks.push_back({mi});
                }
                if (!need_cpu) gpu_mask_count = static_cast<int>(active_masks.size());

                if (!need_cpu) {
                    // GPU path: full-res scene uploaded once, only LUT + uniforms update
                    bool first_gpu_frame = !gpu_chain_active;
                    if (first_gpu_frame) {
                        upload_texture(gpu, filtered_scene.data.data(), false);
                        active_texture = gpu.texture;
                        gpu_chain_active = true;
                    }

                    // Build global LUT (row 0)
                    build_tone_lut(lut_atlas, GPU_LUT_SIZE,
                                   dp.user.base_curve,
                                   dp.black_point, dp.white_point);
                    apply_region_offsets_to_lut(lut_atlas, GPU_LUT_SIZE,
                                               dp.user.parametric);
                    apply_contrast_to_lut(lut_atlas, GPU_LUT_SIZE,
                                          dp.user.contrast);

                    dc.gain = dp.base_gain * std::pow(2.0f, dp.user.ev)
                            / filtered_scene.white_level;
                    dc.bypass = 0.0f;

                    // Build per-mask LUTs and upload alphas
                    mc = {};
                    mc.overlay_idx = -1;
                    overlay_spare_mask_idx = -1;  // batch changed, invalidate spare layer cache
                    SceneRef scene_ref{filtered_scene.data.data(), filtered_scene.width, filtered_scene.height,
                                       filtered_scene.white_level};

                    // Viewport-derived alpha resolution: match what the user sees
                    float alpha_scale = std::min(1.0f, std::min(
                        float(view.win_w) / scene.width,
                        float(view.win_h) / scene.height));
                    int alpha_w = std::max(1, int(scene.width * alpha_scale));
                    int alpha_h = std::max(1, int(scene.height * alpha_scale));
                    bool alpha_resized = (gpu.alpha_w != alpha_w || gpu.alpha_h != alpha_h);
                    ensure_alpha_texture(gpu, alpha_w, alpha_h);

                    int batch_idx = 0;
                    for (int ai = 0; ai < gpu_mask_count && ai < 4; ++ai) {
                        auto& mask = state.masks.masks[active_masks[ai].idx];

                        // Build per-mask LUT (row ai+1): apply mask's adjustments on top of global
                        float* row = lut_atlas + (ai + 1) * GPU_LUT_SIZE;
                        build_tone_lut(row, GPU_LUT_SIZE,
                                       dp.user.base_curve,
                                       dp.black_point, dp.white_point);
                        // Apply global + mask parametric adjustments
                        ParametricAdjust combined_pa = dp.user.parametric;
                        for (int r = 0; r < NUM_REGIONS; ++r)
                            combined_pa[r] += mask.adjustments.parametric[r];
                        apply_region_offsets_to_lut(row, GPU_LUT_SIZE, combined_pa);
                        apply_contrast_to_lut(row, GPU_LUT_SIZE,
                                              dp.user.contrast + mask.adjustments.contrast);

                        // Mask gain = global gain * 2^(mask ev_offset)
                        mc.gains[ai].gain = dc.gain * std::pow(2.0f, mask.adjustments.ev_offset);

                        // Upload alpha if dirty, first GPU frame, or texture was resized
                        bool was_dirty = mask.alpha_dirty;
                        generate_mask_alpha(mask, alpha_w, alpha_h, &scene_ref);
                        if (was_dirty || first_gpu_frame || alpha_resized) {
                            upload_alpha_layer(gpu, mask.alpha.data(), ai);
                        }

                        batch_idx++;
                    }

                    mc.mask_count = batch_idx;
                    mc.use_prev = 0;

                    int lut_rows = 1 + batch_idx;
                    upload_lut_atlas(gpu, lut_atlas, lut_rows);

                    // Dispatch structure and/or clarity compute passes
                    bool need_structure = !dp.user.structure.is_zero();
                    bool need_clarity = dp.user.clarity_enabled && dp.user.clarity != 0.0f;

                    ComputeState cs = {};
                    cs.first_gpu_frame = first_gpu_frame;
                    cs.interacting = state.interacting;
                    cs.deferred_compute = deferred_compute;
                    cs.lut_dirty = prev_lut_dirty;
                    cs.need_structure = need_structure;
                    cs.need_clarity = need_clarity;
                    cs.prev_need_structure = prev_need_structure;
                    cs.prev_need_clarity = prev_need_clarity;
                    cs.gain = dc.gain;
                    cs.prev_gain = prev_compute_gain;
                    cs.clarity_radius = dp.user.clarity_radius;
                    cs.prev_clarity_radius = prev_clarity_radius;
                    cs.structure_radius = dp.user.structure.radius;
                    cs.prev_structure_radius = prev_structure_radius;

                    ComputeAction action = decide_compute_dispatch(cs, deferred_compute);

                    if (action == ComputeAction::ToneOnly) {
                        SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
                        if (comp_cmd) {
                            ensure_clarity_textures(gpu);
                            dispatch_tone_pass(gpu, comp_cmd, dc.gain);
                            SDL_SubmitGPUCommandBuffer(comp_cmd);
                        }
                    }

                    if (action == ComputeAction::Full) {
                        if (!state.interacting && cs.deferred_compute) {
                            SDL_SetCursor(wait_cursor);
                            SDL_PumpEvents();
                        }
                        SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
                        if (comp_cmd) {
                            ensure_clarity_textures(gpu);

                            // Tone pass (shared by both structure and clarity)
                            dispatch_tone_pass(gpu, comp_cmd, dc.gain);

                            // Clarity blur (large radius) — only when clarity is on
                            if (need_clarity)
                                dispatch_blur_passes(gpu, comp_cmd, dp.user.clarity_radius,
                                                     gpu.toned_texture,
                                                     gpu.blur_a, gpu.blur_b);

                            // Structure blur (small radius) — only when structure is on
                            if (need_structure) {
                                ensure_structure_textures(gpu);
                                dispatch_blur_passes(gpu, comp_cmd, dp.user.structure.radius,
                                                     gpu.toned_texture,
                                                     gpu.structure_blur_a, gpu.structure_blur_b);
                            }

                            SDL_SubmitGPUCommandBuffer(comp_cmd);
                        }
                        if (!state.interacting && cs.deferred_compute) {
                            SDL_SetCursor(SDL_GetDefaultCursor());
                        }
                    }

                    if (need_structure || need_clarity) {
                        dc.clarity_amount = need_clarity ? dp.user.clarity : 0.0f;
                    } else {
                        dc.clarity_amount = 0.0f;
                    }

                    prev_compute_gain = dc.gain;
                    prev_clarity_radius = dp.user.clarity_radius;
                    prev_structure_radius = dp.user.structure.radius;
                    prev_need_clarity = need_clarity;
                    prev_need_structure = need_structure;

                    // Set structure uniforms
                    if (need_structure) {
                        dc.structure_enabled = 1.0f;
                        dc.structure_global = dp.user.structure.global;
                        dc.structure_zones[0] = dp.user.structure.shadows;
                        dc.structure_zones[1] = dp.user.structure.darks;
                        dc.structure_zones[2] = dp.user.structure.lights;
                        dc.structure_zones[3] = dp.user.structure.highlights;
                    } else {
                        dc.structure_enabled = 0.0f;
                        dc.structure_global = 0.0f;
                        dc.structure_zones[0] = dc.structure_zones[1] = 0.0f;
                        dc.structure_zones[2] = dc.structure_zones[3] = 0.0f;
                    }

                    // TODO: multi-pass for >4 masks (not yet implemented, rare case)
                } else {
                    // CPU fallback path
                    if (state.interacting) {
                        MonoImage small_working;
                        small_working.width = preview_scene.width;
                        small_working.height = preview_scene.height;
                        small_working.white_level = preview_scene.white_level;
                        small_working.data.resize(preview_scene.data.size());
                        if (state.masks.has_active_masks()) {
                            apply_display_chain_masked(preview_scene, small_working,
                                                      dp, state.masks);
                        } else {
                            small_working = preview_scene;
                            apply_display_chain(small_working, dp);
                        }
                        upload_texture(gpu, small_working.data.data(), true);
                        active_texture = gpu.small_texture;
                    } else {
                        SDL_SetCursor(wait_cursor);
                        SDL_PumpEvents();
                        if (state.masks.has_active_masks()) {
                            working.width = filtered_scene.width;
                            working.height = filtered_scene.height;
                            working.white_level = filtered_scene.white_level;
                            working.data.resize(filtered_scene.data.size());
                            apply_display_chain_masked(filtered_scene, working,
                                                       dp, state.masks);
                        } else {
                            working = filtered_scene;
                            apply_display_chain(working, dp);
                        }
                        upload_texture(gpu, working.data.data(), false);
                        active_texture = gpu.texture;
                        SDL_SetCursor(SDL_GetDefaultCursor());
                    }
                    dc.bypass = 1.0f;
                    mc = {};
                    mc.overlay_idx = -1;
                    overlay_spare_mask_idx = -1;
                    gpu_chain_active = false;
                }
                last_process_time = now;
                state.dirty = false;
                needs_render = true;
            }
        }

        // 1b. Recompute histogram if needed (use quarter-res while interacting)
        if (state.hist_dirty) {
            std::memset(state.hist, 0, sizeof(state.hist));

            float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
            const MonoImage& hist_src = state.interacting ? preview_scene : filtered_scene;
            float inv_wl = total_gain / hist_src.white_level;
            int hist_npx = hist_src.width * hist_src.height;

            for (int i = 0; i < hist_npx; ++i) {
                float val = std::clamp(hist_src.data[i] * inv_wl, 0.0f, 1.0f);
                float sx = log_to_screen(val, 1.0f);  // normalised [0,1]
                int bin = std::clamp(static_cast<int>(sx * HIST_BINS), 0, HIST_BINS - 1);
                state.hist[bin] += 1.0f;
            }

            // Log-scale and normalise to [0, 1]
            float max_val = 0.0f;
            for (int i = 0; i < HIST_BINS; ++i) {
                state.hist[i] = std::log1p(state.hist[i]);
                max_val = std::max(max_val, state.hist[i]);
            }
            if (max_val > 0.0f)
                for (int i = 0; i < HIST_BINS; ++i)
                    state.hist[i] /= max_val;

            state.hist_dirty = false;
            needs_render = true;
        }

        // 2. Poll events
        SDL_Event ev;
        SDL_WindowID main_wid = SDL_GetWindowID(window);

        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);

            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                if (ev.window.windowID == main_wid)
                    running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                needs_render = true;
                if (!io.WantCaptureKeyboard) {
                    if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                        running = false;
                    else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                        fit_view(view, dp.user.crop, state.crop_mode);
                    else if (ev.key.key == SDLK_F)
                        fit_view(view, dp.user.crop, state.crop_mode);
                    else if (ev.key.key == SDLK_1) {
                        view.zoom = 1.0f;
                        view.clamp_pan();
                    }
                    else if (ev.key.key == SDLK_H)
                        state.history_panel_open = !state.history_panel_open;
                    else if (ev.key.key == SDLK_M) {
                        state.mask_mode = !state.mask_mode;
                        if (state.mask_mode) state.crop_mode = false;
                    }
                    else if (ev.key.key == SDLK_C) {
                        state.crop_mode = !state.crop_mode;
                        if (state.crop_mode) state.mask_mode = false;
                    }
                }
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                needs_render = true;
                state.dirty = true;
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                needs_render = true;
                if (!io.WantCaptureMouse) {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    mx -= viewport.x; my -= viewport.y;
                    bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                    if (shift) {
                        int col, row;
                        if (screen_to_image_pixel(view, mx, my, col, row)) {
                            float scene_val = filtered_scene.data[row * filtered_scene.width + col];
                            float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                            float exposed = scene_val * total_gain / filtered_scene.white_level;
                            int region = value_to_region(exposed);
                            dp.user.parametric[region] += 0.005f * ev.wheel.y;
                            dp.user.parametric[region] = std::clamp(dp.user.parametric[region], -0.05f, 0.05f);
                            state.dirty = true;
                            state.curve_lut_dirty = true;
                            state.hist_dirty = true;
                            state.scroll_edit_time = SDL_GetTicks();
                        }
                    } else {
                        float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                        view.zoom_at(mx, my, factor);
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                needs_render = true;
                if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
                    && state.crop_mode) {
                    float btn_x = ev.button.x;
                    float btn_y = ev.button.y;
                    int handle = hit_test_crop_handle(state, view, btn_x, btn_y);
                    if (handle >= 0) {
                        state.crop_drag_edge = handle;
                        state.crop_drag_interior = false;
                        state.crop_drag_start = state.dp.user.crop;
                        // Store start normalised position
                        float rel_x = btn_x - viewport.x;
                        float rel_y = btn_y - viewport.y;
                        int col, row;
                        screen_to_image_pixel(view, rel_x, rel_y, col, row);
                        state.crop_drag_start_mx = static_cast<float>(col) / view.img_w;
                        state.crop_drag_start_my = static_cast<float>(row) / view.img_h;
                    } else if (point_inside_crop(state, view, btn_x, btn_y)) {
                        state.crop_drag_interior = true;
                        state.crop_drag_edge = -1;
                        state.crop_drag_start = state.dp.user.crop;
                        float rel_x = btn_x - viewport.x;
                        float rel_y = btn_y - viewport.y;
                        int col, row;
                        screen_to_image_pixel(view, rel_x, rel_y, col, row);
                        state.crop_drag_start_mx = static_cast<float>(col) / view.img_w;
                        state.crop_drag_start_my = static_cast<float>(row) / view.img_h;
                    } else {
                        panning = true;
                    }
                } else if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT) {
                    // Gradient drag: right-click or Alt+click to define gradient
                    bool alt_held = (SDL_GetModState() & SDL_KMOD_ALT) != 0;
                    if (alt_held && state.masks.selected >= 0) {
                        auto& mask = state.masks.masks[state.masks.selected];
                        int si = mask.selected_shape;
                        float btn_x = ev.button.x - viewport.x;
                        float btn_y = ev.button.y - viewport.y;
                        if (si >= 0 && si < static_cast<int>(mask.shapes.size())) {
                            float nx, ny;
                            if (screen_to_image_norm(view, btn_x, btn_y, nx, ny)) {
                                if (auto* lum = std::get_if<LuminanceSelectionParams>(&mask.shapes[si].params)) {
                                    int col, row;
                                    if (screen_to_image_pixel(view, btn_x, btn_y, col, row)) {
                                        lum->sample_x = nx;
                                        lum->sample_y = ny;
                                        lum->target = filtered_scene.data[row * filtered_scene.width + col];
                                        mask.alpha_dirty = true;
                                        state.dirty = true;
                                        state.history.push(capture_snapshot(state), mask.name);
                                        state.sidecar_save_pending = true;
                                    }
                                } else if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                                    geo->cx = nx; geo->cy = ny;
                                    state.gradient_dragging = true;
                                    state.gradient_drag_shape = si;
                                    mask.alpha_dirty = true;
                                    state.dirty = true;
                                } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                                    geo->x0 = nx; geo->y0 = ny;
                                    geo->x1 = nx; geo->y1 = ny;
                                    state.gradient_dragging = true;
                                    state.gradient_drag_shape = si;
                                    mask.alpha_dirty = true;
                                    state.dirty = true;
                                }
                            }
                        }
                    } else {
                        panning = true;
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                needs_render = true;
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    if (state.crop_drag_edge >= 0 || state.crop_drag_interior) {
                        state.crop_drag_edge = -1;
                        state.crop_drag_interior = false;
                        state.history.push(capture_snapshot(state), "Crop");
                        state.sidecar_save_pending = true;
                    }
                    if (state.gradient_dragging) {
                        state.gradient_dragging = false;
                        state.gradient_drag_shape = -1;
                        state.dirty = true;  // full-res reprocess
                    }
                    panning = false;
                }
                break;

            case SDL_EVENT_MOUSE_MOTION: {
                // Render when the cursor actually moves (integer pixel).
                // Filters out sub-pixel jitter / phantom Wayland events.
                int imx = (int)ev.motion.x, imy = (int)ev.motion.y;
                static int prev_mx = -1, prev_my = -1;
                if (imx != prev_mx || imy != prev_my) {
                    needs_render = true;
                    prev_mx = imx;
                    prev_my = imy;
                }
                if ((state.crop_drag_edge >= 0 || state.crop_drag_interior)
                    && !io.WantCaptureMouse) {
                    apply_crop_drag(state, view, ev.motion.x, ev.motion.y);
                } else if (state.gradient_dragging && state.masks.selected >= 0
                    && !io.WantCaptureMouse) {
                    auto& mask = state.masks.masks[state.masks.selected];
                    int si = state.gradient_drag_shape;
                    float nx, ny;
                    float mot_x = ev.motion.x - viewport.x;
                    float mot_y = ev.motion.y - viewport.y;
                    if (si >= 0 && si < static_cast<int>(mask.shapes.size())
                        && screen_to_image_norm(view, mot_x, mot_y, nx, ny)) {
                        if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                            float dx = nx - geo->cx;
                            float dy = ny - geo->cy;
                            // Normalise to diagonal (same as generate_radial_gradient)
                            float aspect_dx = dx * view.img_w;
                            float aspect_dy = dy * view.img_h;
                            float diag = std::sqrt(static_cast<float>(view.img_w) * view.img_w
                                                 + static_cast<float>(view.img_h) * view.img_h);
                            geo->radius = std::sqrt(aspect_dx * aspect_dx + aspect_dy * aspect_dy) / diag;
                        } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                            geo->x1 = nx;
                            geo->y1 = ny;
                        }
                        mask.alpha_dirty = true;
                        state.dirty = true;
                    }
                } else if (panning && !io.WantCaptureMouse) {
                    view.pan_by(ev.motion.xrel, ev.motion.yrel);
                }
                break;
            }
            }
        }

        // Coalesce shift+scroll parametric edits (500ms idle → push)
        if (state.scroll_edit_time > 0) {
            uint64_t now = SDL_GetTicks();
            if (now - state.scroll_edit_time >= 500) {
                state.history.push(capture_snapshot(state), "Parametric");
                state.scroll_edit_time = 0;
            }
        }

        // Auto-save sidecar
        if (state.sidecar_save_pending && !state.sidecar_input_path.empty()
            && state.sidecar_opts) {
            save_sidecar(state.sidecar_input_path.c_str(),
                         *state.sidecar_opts, state.history,
                         state.current_preset.c_str(),
                         state.current_filter.c_str());
            state.sidecar_save_pending = false;
        }

        // Flush render requests from UI code
        if (state.render_dirty) {
            needs_render = true;
            state.render_dirty = false;
        }

        // Skip everything + sleep if nothing needs drawing
        if (!needs_render) {
            SDL_Delay(16);  // ~60 Hz idle poll
            continue;
        }

        // 3. Build main window ImGui frame
        ImGui::SetCurrentContext(main_ctx);
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        // Draw integrated layout
        viewport = draw_layout(state, filtered_scene.width, filtered_scene.height);
        state.viewport = viewport;

        // Handle toolbar zoom actions
        if (state.toolbar_fit_zoom) {
            fit_view(view, dp.user.crop, state.crop_mode);
            state.toolbar_fit_zoom = false;
        }
        if (state.toolbar_100_zoom) {
            view.zoom = 1.0f;
            view.clamp_pan();
            state.toolbar_100_zoom = false;
        }
        if (state.toolbar_zoom_in) {
            view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.15f);
            state.toolbar_zoom_in = false;
        }
        if (state.toolbar_zoom_out) {
            view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.0f / 1.15f);
            state.toolbar_zoom_out = false;
        }

        // Update view state to viewport dimensions
        {
            int new_vw = static_cast<int>(viewport.w);
            int new_vh = static_cast<int>(viewport.h);
            if (new_vw != view.win_w || new_vh != view.win_h) {
                // If user was at fit_zoom, stay at fit after resize
                bool was_at_fit = (std::fabs(view.zoom - view.fit_zoom) < 0.001f);
                view.win_w = new_vw;
                view.win_h = new_vh;
                if (!state.crop_mode && !dp.user.crop.is_full()) {
                    fit_view(view, dp.user.crop, false);
                } else {
                    view.compute_fit();
                    if (was_at_fit) {
                        view.reset();
                    } else {
                        view.zoom = std::max(view.zoom, view.fit_zoom);
                        view.clamp_pan();
                    }
                }
            }
        }

        // Crop mode transition: reset view
        if (state.crop_mode != prev_crop_mode) {
            prev_crop_mode = state.crop_mode;
            fit_view(view, dp.user.crop, state.crop_mode);
        }

        // Draw mask overlays (guide lines, alpha tint — GPU handles overlay when active)
        draw_mask_overlays(state, view, &filtered_scene, gpu_chain_active);

        // Draw crop overlay when in crop mode
        if (state.crop_mode)
            draw_crop_overlay(state, view);

        // Draw letterbox (black bars) when viewing cropped image
        if (!state.crop_mode && !dp.user.crop.is_full()) {
            auto& c = dp.user.crop;
            // Screen positions of two opposite crop corners
            float sx0, sy0, sx1, sy1;
            image_norm_to_screen(view, c.left, c.top, sx0, sy0);
            image_norm_to_screen(view, c.right, c.bottom, sx1, sy1);
            // Handle rotations: take min/max for screen-space bounds
            float sl = std::min(sx0, sx1) + viewport.x;
            float st = std::min(sy0, sy1) + viewport.y;
            float sr = std::max(sx0, sx1) + viewport.x;
            float sb = std::max(sy0, sy1) + viewport.y;
            float vx0 = viewport.x, vy0 = viewport.y;
            float vx1 = viewport.x + viewport.w, vy1 = viewport.y + viewport.h;
            ImDrawList* dl = ImGui::GetBackgroundDrawList();
            ImU32 black = IM_COL32(0, 0, 0, 255);
            if (st > vy0) dl->AddRectFilled({vx0, vy0}, {vx1, st}, black);
            if (sb < vy1) dl->AddRectFilled({vx0, sb}, {vx1, vy1}, black);
            if (sl > vx0) dl->AddRectFilled({vx0, std::max(vy0, st)}, {sl, std::min(vy1, sb)}, black);
            if (sr < vx1) dl->AddRectFilled({sr, std::max(vy0, st)}, {vx1, std::min(vy1, sb)}, black);
        }

        // Cursor readout tooltip (always in main window)
        if (state.show_tone_tooltip && !io.WantCaptureMouse) {
            float mx = io.MousePos.x - viewport.x;
            float my = io.MousePos.y - viewport.y;
            int col, row;
            if (screen_to_image_pixel(view, mx, my, col, row)) {
                float scene_val = filtered_scene.data[row * filtered_scene.width + col];
                float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                float exposed = std::clamp(scene_val * total_gain / filtered_scene.white_level,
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

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // 4. Acquire swapchain for main window
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // 5. PrepareDrawData BEFORE render pass
        ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

        // 6. Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // 7. Render pass (main window)
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

        // Clip image rendering to the viewport area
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

        // Draw image quad
        SDL_BindGPUGraphicsPipeline(pass, gpu.pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = gpu.vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        // Bind 7 fragment samplers: scene, LUT atlas, alpha array, prev_result, toned, blurred, structure_blurred
        SDL_GPUTextureSamplerBinding ts_binds[7] = {};
        ts_binds[0].texture = active_texture;
        ts_binds[0].sampler = gpu.sampler;
        ts_binds[1].texture = gpu.lut_texture;
        ts_binds[1].sampler = gpu.lut_sampler;
        ts_binds[2].texture = gpu.alpha_texture;
        ts_binds[2].sampler = gpu.alpha_sampler;
        // prev_result: use scene texture as dummy (unused in single-pass)
        ts_binds[3].texture = active_texture;
        ts_binds[3].sampler = gpu.sampler;
        // toned + blurred: use active_texture as dummy when clarity/structure is off
        ts_binds[4].texture = gpu.toned_texture ? gpu.toned_texture : active_texture;
        ts_binds[4].sampler = gpu.sampler;
        ts_binds[5].texture = gpu.blur_b ? gpu.blur_b : active_texture;
        ts_binds[5].sampler = gpu.sampler;
        // structure_blurred: use dummy when structure is off
        ts_binds[6].texture = gpu.structure_blur_b ? gpu.structure_blur_b : active_texture;
        ts_binds[6].sampler = gpu.sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, ts_binds, 7);

        ZoneHighlightParams zh = {};
        if (state.zone_highlight_enabled && state.hovered_zone >= 0) {
            if (state.hovered_zone < dp.user.base_curve.num_points) {
                float in_lo = dp.user.base_curve.points[state.hovered_zone].input;
                int idx_lo = std::clamp(static_cast<int>(in_lo * (CURVE_LUT_SIZE - 1)),
                                        0, CURVE_LUT_SIZE - 1);
                zh.zone_lo = state.curve_lut[idx_lo];
                if (state.hovered_zone < dp.user.base_curve.num_points - 1) {
                    float in_hi = dp.user.base_curve.points[state.hovered_zone + 1].input;
                    int idx_hi = std::clamp(static_cast<int>(in_hi * (CURVE_LUT_SIZE - 1)),
                                            0, CURVE_LUT_SIZE - 1);
                    zh.zone_hi = state.curve_lut[idx_hi];
                } else {
                    zh.zone_hi = 1.001f;
                }
                // In GPU path, zone highlight operates on post-gamma values
                if (gpu_chain_active) {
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
        // Set viewport dimensions for multi-pass screen-space UV
        dc.viewport_w = viewport.w;
        dc.viewport_h = viewport.h;

        // Update overlay_idx every frame (show_overlay can toggle without dirty)
        if (gpu_chain_active) {
            mc.overlay_idx = -1;
            // Check active masks first (already have alpha uploaded)
            for (int ai = 0; ai < mc.mask_count; ++ai) {
                // Find the original mask for this batch slot
                // active_masks may not be in scope here, so scan masks directly
            }
            // Scan all masks: find which one has show_overlay
            for (int mi = 0; mi < static_cast<int>(state.masks.masks.size()); ++mi) {
                auto& mask = state.masks.masks[mi];
                if (!mask.show_overlay || mask.shapes.empty()) continue;

                // Check if this mask is already in one of the active slots
                // by matching pointer identity (active masks were uploaded to layers 0..N-1)
                // We need to re-derive which layer this mask occupies
                int found_layer = -1;
                {
                    int slot = 0;
                    for (int mj = 0; mj < static_cast<int>(state.masks.masks.size()) && slot < mc.mask_count; ++mj) {
                        auto& m2 = state.masks.masks[mj];
                        if (!m2.enabled || m2.shapes.empty() || m2.adjustments.is_zero()) continue;
                        if (mj == mi) { found_layer = slot; break; }
                        slot++;
                    }
                }
                if (found_layer >= 0) {
                    mc.overlay_idx = found_layer;
                } else {
                    // Not an active mask — upload to spare layer at viewport-res
                    int layer = std::min(mc.mask_count, 3);
                    bool need_upload = mask.alpha_dirty || overlay_spare_mask_idx != mi;
                    SceneRef scene_ref{filtered_scene.data.data(), filtered_scene.width, filtered_scene.height,
                                       filtered_scene.white_level};
                    float ov_scale = std::min(1.0f, std::min(
                        float(view.win_w) / scene.width,
                        float(view.win_h) / scene.height));
                    int ov_w = std::max(1, int(scene.width * ov_scale));
                    int ov_h = std::max(1, int(scene.height * ov_scale));
                    generate_mask_alpha(mask, ov_w, ov_h, &scene_ref);
                    if (need_upload) {
                        ensure_alpha_texture(gpu, ov_w, ov_h);
                        upload_alpha_layer(gpu, mask.alpha.data(), layer);
                        overlay_spare_mask_idx = mi;
                    }
                    mc.overlay_idx = layer;
                }
                break;  // only one overlay at a time
            }
        }

        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));
        SDL_PushGPUFragmentUniformData(cmd, 1, &dc, sizeof(dc));
        SDL_PushGPUFragmentUniformData(cmd, 2, &mc, sizeof(mc));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);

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

        // Draw ImGui overlay (covers full window including panels)
        ImGui_ImplSDLGPU3_RenderDrawData(draw_data, cmd, pass, nullptr);

        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);

        // Clear render flag; dirty state from draw_controls will
        // trigger reprocessing (step 1) which sets it again.
        needs_render = false;

        // Frame rate cap (~60 fps)
        uint64_t elapsed = SDL_GetTicks() - frame_start;
        if (elapsed < 16)
            SDL_Delay((Uint32)(16 - elapsed));
    }

    // Final sidecar save on exit
    if (!state.sidecar_input_path.empty() && state.sidecar_opts)
        save_sidecar(state.sidecar_input_path.c_str(),
                     *state.sidecar_opts, state.history,
                     state.current_preset.c_str(),
                     state.current_filter.c_str());

    // --- Cleanup ---
    SDL_DestroyCursor(wait_cursor);

    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    if (masks_out)
        *masks_out = state.masks;

    cleanup_gpu(gpu, window);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return dp.user.ev;

}

int show_ui(Options& opts, const char* initial_path)
{
    // ── SDL + window init ──
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    init_file_dialog_events();

    SDL_Window* window = SDL_CreateWindow(
        "raw-mono", 1280, 720,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_MAXIMIZED);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    // ── GPU device init (image-independent) ──
    PreviewGPU gpu;
    if (!init_gpu_device(gpu, window)) {
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    // ── ImGui init ──
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    apply_custom_theme();

    ImGui_ImplSDL3_InitForSDLGPU(window);
    ImGui_ImplSDLGPU3_InitInfo imgui_gpu_init = {};
    imgui_gpu_init.Device = gpu.device;
    imgui_gpu_init.ColorTargetFormat = gpu.swapchain_format;
    ImGui_ImplSDLGPU3_Init(&imgui_gpu_init);

    // ── Image state (null when no image loaded) ──
    std::unique_ptr<ProcessedImage> image;
    DisplayParams empty_dp;
    std::unique_ptr<SharedState> state;

    // Per-image state (only valid when image != nullptr)
    ViewState view = {};
    MonoImage filtered_scene;
    MonoImage preview_scene;
    MonoImage working;
    std::vector<float> cached_smooth_gain;
    float applied_weights[3] = {1.0f, 1.0f, 1.0f};
    float applied_strength = 1.0f;
    int half_w = 0, half_h = 0;
    SDL_GPUTexture* active_texture = nullptr;
    uint64_t last_process_time = 0;
    MaskList masks;

    // GPU display chain state
    static constexpr int GPU_LUT_SIZE = 1024;
    static constexpr int GPU_LUT_ROWS = 5;
    float lut_atlas[GPU_LUT_SIZE * GPU_LUT_ROWS];
    bool gpu_chain_active = false;
    DisplayChainParams dc = {};
    MaskChainParams mc = {};
    int overlay_spare_mask_idx = -1;

    float prev_compute_gain = -1.0f;
    float prev_clarity_radius = -1.0f;
    float prev_structure_radius = -1.0f;
    bool prev_lut_dirty = true;
    bool prev_need_clarity = false;
    bool prev_need_structure = false;
    bool deferred_compute = false;

    // Create initial SharedState (empty — no image)
    state = std::make_unique<SharedState>(SharedState{empty_dp});
    state->has_image = false;

    // ── Load image if path provided ──
    if (initial_path) {
        try {
            image = std::make_unique<ProcessedImage>(load_and_process(initial_path, opts));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            // Continue with empty state instead of aborting
        }
    }

    if (image) {
        // Init GPU textures for this image
        if (!init_gpu_textures(gpu, image->mono.width, image->mono.height)) {
            std::fprintf(stderr, "Error: GPU texture init failed.\n");
            image.reset();
        }
    }

    // Lambda to initialize all per-image state after a successful load + GPU init.
    auto init_image_state = [&](const char* file_path) {
        auto& pi = *image;
        DisplayParams& dp = pi.display_params;

        // Recreate SharedState bound to image's display params
        state = std::make_unique<SharedState>(SharedState{dp});
        state->has_image = true;
        state->original_curve = dp.user.base_curve;
        state->original_parametric = dp.user.parametric;
        state->original_contrast = dp.user.contrast;
        std::memset(state->hist, 0, sizeof(state->hist));

        // Sidecar state
        if (file_path)
            state->sidecar_input_path = file_path;
        state->sidecar_opts = &pi.opts;
        state->current_preset = (pi.opts.preset_name) ? pi.opts.preset_name : "standard";

        // Filter state
        state->rgb_ref = pi.has_rgb ? &pi.rgb : nullptr;
        state->neutral_mono = pi.has_rgb ? &pi.filter_neutral : nullptr;
        state->filter_interactive = (state->rgb_ref != nullptr && state->neutral_mono != nullptr);
        state->current_filter = (pi.opts.filter) ? std::string(pi.opts.filter->name) : "neutral";
        state->dp.user.filter_name = state->current_filter;
        if (pi.opts.filter) {
            state->dp.user.filter_weights[0] = pi.opts.filter->weights[0];
            state->dp.user.filter_weights[1] = pi.opts.filter->weights[1];
            state->dp.user.filter_weights[2] = pi.opts.filter->weights[2];
        }

        // Initialize edit history
        EditHistory* init_hist = !pi.history.entries.empty() ? &pi.history : nullptr;
        if (init_hist && !init_hist->entries.empty()) {
            state->history = std::move(*init_hist);
            if (state->history.current >= 0)
                restore_snapshot(*state, state->history.entries[state->history.current].snapshot);
            fit_view(view, dp.user.crop, false);
        } else {
            state->history.push(capture_snapshot(*state), "Initial");
        }

        // Set up filtered_scene and preview_scene
        filtered_scene = pi.mono;
        if (pi.opts.filter) {
            applied_weights[0] = pi.opts.filter->weights[0];
            applied_weights[1] = pi.opts.filter->weights[1];
            applied_weights[2] = pi.opts.filter->weights[2];
        }

        half_w = (pi.mono.width + 1) / 2;
        half_h = (pi.mono.height + 1) / 2;
        preview_scene.width = gpu.quarter_w;
        preview_scene.height = gpu.quarter_h;
        preview_scene.white_level = pi.mono.white_level;
        preview_scene.data.resize(gpu.quarter_w * gpu.quarter_h);
        {
            std::vector<float> half_buf(half_w * half_h);
            downsample_2x(pi.mono.data.data(), half_buf.data(),
                          pi.mono.width, pi.mono.height, half_w, half_h);
            downsample_2x(half_buf.data(), preview_scene.data.data(),
                          half_w, half_h, gpu.quarter_w, gpu.quarter_h);
        }

        // View state
        int orientation = pi.orientation();
        view.img_w = pi.mono.width;
        view.img_h = pi.mono.height;
        view.orientation = orientation;
        {
            int ww, wh;
            SDL_GetWindowSize(window, &ww, &wh);
            view.win_w = ww;
            view.win_h = wh;
        }
        view.clear_view_region();
        view.reset();

        active_texture = gpu.texture;

        // Reset GPU display chain state
        gpu_chain_active = false;
        dc = {};
        mc = {};
        mc.overlay_idx = -1;
        overlay_spare_mask_idx = -1;
        prev_lut_dirty = true;
        deferred_compute = false;
    };

    if (image)
        init_image_state(initial_path);

    ImGuiContext* main_ctx = ImGui::GetCurrentContext();
    ViewportRect viewport;
    SDL_Cursor* wait_cursor = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_WAIT);

    std::string pending_open;
    std::string pending_export;
    bool open_loading = false;

    bool running = true;
    bool panning = false;
    bool needs_render = true;
    bool prev_crop_mode = false;

    // ── Main loop ──
    while (running) {
        uint64_t frame_start = SDL_GetTicks();

        // ── Handle pending file open (two-phase) ──
        // Phase 1: render one frame with the loading overlay visible.
        // Phase 2: do the synchronous load (overlay stays on screen).
        if (!pending_open.empty() && !open_loading) {
            open_loading = true;
            needs_render = true;
            // Fall through to render the overlay frame
        } else if (!pending_open.empty() && open_loading) {
            // Save current sidecar before switching
            if (image && state->sidecar_save_pending
                && !state->sidecar_input_path.empty() && state->sidecar_opts) {
                save_sidecar(state->sidecar_input_path.c_str(),
                             *state->sidecar_opts, state->history,
                             state->current_preset.c_str(),
                             state->current_filter.c_str());
            }
            // Release old textures
            if (image) { release_image_textures(gpu); image.reset(); }

            // Load new file
            try {
                image = std::make_unique<ProcessedImage>(
                    load_and_process(pending_open.c_str(), opts));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Error: %s\n", e.what());
            }
            if (image && !init_gpu_textures(gpu, image->mono.width, image->mono.height)) {
                std::fprintf(stderr, "Error: GPU texture init failed.\n");
                image.reset();
            }
            if (image) {
                init_image_state(pending_open.c_str());
            } else {
                state = std::make_unique<SharedState>(SharedState{empty_dp});
                state->has_image = false;
            }
            pending_open.clear();
            open_loading = false;
            needs_render = true;
            continue;
        }

        // ── Handle pending JPEG export ──
        if (!pending_export.empty() && image) {
            SDL_SetCursor(wait_cursor);
            SDL_PumpEvents();
            write_jpeg_with_masks(filtered_scene, image->display_params,
                                  state->masks, pending_export.c_str(),
                                  state->sidecar_input_path.c_str(),
                                  image->opts.jpeg_quality,
                                  image->orientation());
            pending_export.clear();
            SDL_SetCursor(SDL_GetDefaultCursor());
            needs_render = true;
        }

        // ── Reprocess if dirty (image-dependent) ──
        if (image && state->dirty) {
            auto& pi = *image;
            DisplayParams& dp = pi.display_params;

            // Filter change detection
            {
                const float* uw = state->dp.user.filter_weights;
                bool weights_changed = state->filter_interactive
                    && (uw[0] != applied_weights[0]
                     || uw[1] != applied_weights[1]
                     || uw[2] != applied_weights[2]
                     || state->dp.user.filter_strength != applied_strength);

                if (weights_changed) {
                    bool is_neutral = (uw[0] == uw[1] && uw[1] == uw[2]);
                    bool need_gain_recompute = (uw[0] != applied_weights[0]
                                             || uw[1] != applied_weights[1]
                                             || uw[2] != applied_weights[2]);
                    if (need_gain_recompute || (cached_smooth_gain.empty() && !is_neutral)) {
                        SDL_SetCursor(wait_cursor);
                        SDL_PumpEvents();
                        if (!is_neutral) {
                            cached_smooth_gain = compute_direct_gain(
                                *state->rgb_ref, uw);
                        } else {
                            cached_smooth_gain.clear();
                        }
                    }

                    if (!cached_smooth_gain.empty()) {
                        apply_cached_gain(filtered_scene, *state->neutral_mono,
                                          cached_smooth_gain,
                                          state->dp.user.filter_strength);
                    } else {
                        filtered_scene = *state->neutral_mono;
                    }

                    {
                        std::vector<float> half_buf(half_w * half_h);
                        downsample_2x(filtered_scene.data.data(), half_buf.data(),
                                      filtered_scene.width, filtered_scene.height,
                                      half_w, half_h);
                        downsample_2x(half_buf.data(), preview_scene.data.data(),
                                      half_w, half_h, gpu.quarter_w, gpu.quarter_h);
                    }
                    applied_weights[0] = uw[0];
                    applied_weights[1] = uw[1];
                    applied_weights[2] = uw[2];
                    applied_strength = state->dp.user.filter_strength;
                    state->current_filter = state->dp.user.filter_name;
                    state->dirty = true;
                    state->hist_dirty = true;
                    SDL_SetCursor(SDL_GetDefaultCursor());
                    if (need_gain_recompute) {
                        gpu_chain_active = false;
                    } else if (gpu_chain_active) {
                        upload_texture(gpu, filtered_scene.data.data(), false);
                    }
                }
            }

            uint64_t now = SDL_GetTicks();
            if (state->dirty && (now - last_process_time >= PROCESS_INTERVAL_MS)) {
                prev_lut_dirty = state->curve_lut_dirty || state->hist_dirty;

                bool need_cpu = false;
                int gpu_mask_count = 0;
                struct ActiveMask { int idx; };
                std::vector<ActiveMask> active_masks;

                for (int mi = 0; mi < static_cast<int>(state->masks.masks.size()); ++mi) {
                    auto& m = state->masks.masks[mi];
                    if (!m.enabled || m.shapes.empty() || m.adjustments.is_zero()) continue;
                    if (m.adjustments.clarity != 0.0f || !m.adjustments.structure.is_zero()) { need_cpu = true; break; }
                    active_masks.push_back({mi});
                }
                if (!need_cpu) gpu_mask_count = static_cast<int>(active_masks.size());

                if (!need_cpu) {
                    bool first_gpu_frame = !gpu_chain_active;
                    if (first_gpu_frame) {
                        upload_texture(gpu, filtered_scene.data.data(), false);
                        active_texture = gpu.texture;
                        gpu_chain_active = true;
                    }

                    build_tone_lut(lut_atlas, GPU_LUT_SIZE,
                                   dp.user.base_curve,
                                   dp.black_point, dp.white_point);
                    apply_region_offsets_to_lut(lut_atlas, GPU_LUT_SIZE,
                                               dp.user.parametric);
                    apply_contrast_to_lut(lut_atlas, GPU_LUT_SIZE,
                                          dp.user.contrast);

                    dc.gain = dp.base_gain * std::pow(2.0f, dp.user.ev)
                            / filtered_scene.white_level;
                    dc.bypass = 0.0f;

                    mc = {};
                    mc.overlay_idx = -1;
                    overlay_spare_mask_idx = -1;
                    SceneRef scene_ref{filtered_scene.data.data(), filtered_scene.width, filtered_scene.height,
                                       filtered_scene.white_level};

                    float alpha_scale = std::min(1.0f, std::min(
                        float(view.win_w) / filtered_scene.width,
                        float(view.win_h) / filtered_scene.height));
                    int alpha_w = std::max(1, int(filtered_scene.width * alpha_scale));
                    int alpha_h = std::max(1, int(filtered_scene.height * alpha_scale));
                    bool alpha_resized = (gpu.alpha_w != alpha_w || gpu.alpha_h != alpha_h);
                    ensure_alpha_texture(gpu, alpha_w, alpha_h);

                    int batch_idx = 0;
                    for (int ai = 0; ai < gpu_mask_count && ai < 4; ++ai) {
                        auto& mask = state->masks.masks[active_masks[ai].idx];

                        float* row = lut_atlas + (ai + 1) * GPU_LUT_SIZE;
                        build_tone_lut(row, GPU_LUT_SIZE,
                                       dp.user.base_curve,
                                       dp.black_point, dp.white_point);
                        ParametricAdjust combined_pa = dp.user.parametric;
                        for (int r = 0; r < NUM_REGIONS; ++r)
                            combined_pa[r] += mask.adjustments.parametric[r];
                        apply_region_offsets_to_lut(row, GPU_LUT_SIZE, combined_pa);
                        apply_contrast_to_lut(row, GPU_LUT_SIZE,
                                              dp.user.contrast + mask.adjustments.contrast);

                        mc.gains[ai].gain = dc.gain * std::pow(2.0f, mask.adjustments.ev_offset);

                        bool was_dirty = mask.alpha_dirty;
                        generate_mask_alpha(mask, alpha_w, alpha_h, &scene_ref);
                        if (was_dirty || first_gpu_frame || alpha_resized) {
                            upload_alpha_layer(gpu, mask.alpha.data(), ai);
                        }

                        batch_idx++;
                    }

                    mc.mask_count = batch_idx;
                    mc.use_prev = 0;

                    int lut_rows = 1 + batch_idx;
                    upload_lut_atlas(gpu, lut_atlas, lut_rows);

                    bool need_structure = !dp.user.structure.is_zero();
                    bool need_clarity = dp.user.clarity_enabled && dp.user.clarity != 0.0f;

                    ComputeState cs = {};
                    cs.first_gpu_frame = first_gpu_frame;
                    cs.interacting = state->interacting;
                    cs.deferred_compute = deferred_compute;
                    cs.lut_dirty = prev_lut_dirty;
                    cs.need_structure = need_structure;
                    cs.need_clarity = need_clarity;
                    cs.prev_need_structure = prev_need_structure;
                    cs.prev_need_clarity = prev_need_clarity;
                    cs.gain = dc.gain;
                    cs.prev_gain = prev_compute_gain;
                    cs.clarity_radius = dp.user.clarity_radius;
                    cs.prev_clarity_radius = prev_clarity_radius;
                    cs.structure_radius = dp.user.structure.radius;
                    cs.prev_structure_radius = prev_structure_radius;

                    ComputeAction action = decide_compute_dispatch(cs, deferred_compute);

                    if (action == ComputeAction::ToneOnly) {
                        SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
                        if (comp_cmd) {
                            ensure_clarity_textures(gpu);
                            dispatch_tone_pass(gpu, comp_cmd, dc.gain);
                            SDL_SubmitGPUCommandBuffer(comp_cmd);
                        }
                    }

                    if (action == ComputeAction::Full) {
                        if (!state->interacting && cs.deferred_compute) {
                            SDL_SetCursor(wait_cursor);
                            SDL_PumpEvents();
                        }
                        SDL_GPUCommandBuffer* comp_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
                        if (comp_cmd) {
                            ensure_clarity_textures(gpu);
                            dispatch_tone_pass(gpu, comp_cmd, dc.gain);

                            if (need_clarity)
                                dispatch_blur_passes(gpu, comp_cmd, dp.user.clarity_radius,
                                                     gpu.toned_texture,
                                                     gpu.blur_a, gpu.blur_b);

                            if (need_structure) {
                                ensure_structure_textures(gpu);
                                dispatch_blur_passes(gpu, comp_cmd, dp.user.structure.radius,
                                                     gpu.toned_texture,
                                                     gpu.structure_blur_a, gpu.structure_blur_b);
                            }

                            SDL_SubmitGPUCommandBuffer(comp_cmd);
                        }
                        if (!state->interacting && cs.deferred_compute) {
                            SDL_SetCursor(SDL_GetDefaultCursor());
                        }
                    }

                    if (need_structure || need_clarity) {
                        dc.clarity_amount = need_clarity ? dp.user.clarity : 0.0f;
                    } else {
                        dc.clarity_amount = 0.0f;
                    }

                    prev_compute_gain = dc.gain;
                    prev_clarity_radius = dp.user.clarity_radius;
                    prev_structure_radius = dp.user.structure.radius;
                    prev_need_clarity = need_clarity;
                    prev_need_structure = need_structure;

                    if (need_structure) {
                        dc.structure_enabled = 1.0f;
                        dc.structure_global = dp.user.structure.global;
                        dc.structure_zones[0] = dp.user.structure.shadows;
                        dc.structure_zones[1] = dp.user.structure.darks;
                        dc.structure_zones[2] = dp.user.structure.lights;
                        dc.structure_zones[3] = dp.user.structure.highlights;
                    } else {
                        dc.structure_enabled = 0.0f;
                        dc.structure_global = 0.0f;
                        dc.structure_zones[0] = dc.structure_zones[1] = 0.0f;
                        dc.structure_zones[2] = dc.structure_zones[3] = 0.0f;
                    }
                } else {
                    // CPU fallback path
                    if (state->interacting) {
                        MonoImage small_working;
                        small_working.width = preview_scene.width;
                        small_working.height = preview_scene.height;
                        small_working.white_level = preview_scene.white_level;
                        small_working.data.resize(preview_scene.data.size());
                        if (state->masks.has_active_masks()) {
                            apply_display_chain_masked(preview_scene, small_working,
                                                      dp, state->masks);
                        } else {
                            small_working = preview_scene;
                            apply_display_chain(small_working, dp);
                        }
                        upload_texture(gpu, small_working.data.data(), true);
                        active_texture = gpu.small_texture;
                    } else {
                        SDL_SetCursor(wait_cursor);
                        SDL_PumpEvents();
                        if (state->masks.has_active_masks()) {
                            working.width = filtered_scene.width;
                            working.height = filtered_scene.height;
                            working.white_level = filtered_scene.white_level;
                            working.data.resize(filtered_scene.data.size());
                            apply_display_chain_masked(filtered_scene, working,
                                                       dp, state->masks);
                        } else {
                            working = filtered_scene;
                            apply_display_chain(working, dp);
                        }
                        upload_texture(gpu, working.data.data(), false);
                        active_texture = gpu.texture;
                        SDL_SetCursor(SDL_GetDefaultCursor());
                    }
                    dc.bypass = 1.0f;
                    mc = {};
                    mc.overlay_idx = -1;
                    overlay_spare_mask_idx = -1;
                    gpu_chain_active = false;
                }
                last_process_time = now;
                state->dirty = false;
                needs_render = true;
            }
        }

        // Recompute histogram if needed (image-dependent)
        if (image && state->hist_dirty) {
            DisplayParams& dp = image->display_params;
            std::memset(state->hist, 0, sizeof(state->hist));

            float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
            const MonoImage& hist_src = state->interacting ? preview_scene : filtered_scene;
            float inv_wl = total_gain / hist_src.white_level;
            int hist_npx = hist_src.width * hist_src.height;

            for (int i = 0; i < hist_npx; ++i) {
                float val = std::clamp(hist_src.data[i] * inv_wl, 0.0f, 1.0f);
                float sx = log_to_screen(val, 1.0f);
                int bin = std::clamp(static_cast<int>(sx * HIST_BINS), 0, HIST_BINS - 1);
                state->hist[bin] += 1.0f;
            }

            float max_val = 0.0f;
            for (int i = 0; i < HIST_BINS; ++i) {
                state->hist[i] = std::log1p(state->hist[i]);
                max_val = std::max(max_val, state->hist[i]);
            }
            if (max_val > 0.0f)
                for (int i = 0; i < HIST_BINS; ++i)
                    state->hist[i] /= max_val;

            state->hist_dirty = false;
            needs_render = true;
        }

        // ── Event handling (always) ──
        SDL_Event ev;
        SDL_WindowID main_wid = SDL_GetWindowID(window);

        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);

            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                if (ev.window.windowID == main_wid)
                    running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                needs_render = true;
                if (!io.WantCaptureKeyboard) {
                    if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                        running = false;
                    else if (image) {
                        DisplayParams& dp = image->display_params;
                        if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                            fit_view(view, dp.user.crop, state->crop_mode);
                        else if (ev.key.key == SDLK_F)
                            fit_view(view, dp.user.crop, state->crop_mode);
                        else if (ev.key.key == SDLK_1) {
                            view.zoom = 1.0f;
                            view.clamp_pan();
                        }
                        else if (ev.key.key == SDLK_H)
                            state->history_panel_open = !state->history_panel_open;
                        else if (ev.key.key == SDLK_M) {
                            state->mask_mode = !state->mask_mode;
                            if (state->mask_mode) state->crop_mode = false;
                        }
                        else if (ev.key.key == SDLK_C) {
                            state->crop_mode = !state->crop_mode;
                            if (state->crop_mode) state->mask_mode = false;
                        }
                    }
                }
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                needs_render = true;
                if (image) state->dirty = true;
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if (image) {
                    needs_render = true;
                    DisplayParams& dp = image->display_params;
                    if (!io.WantCaptureMouse) {
                        float mx, my;
                        SDL_GetMouseState(&mx, &my);
                        mx -= viewport.x; my -= viewport.y;
                        bool shift = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
                        if (shift) {
                            int col, row;
                            if (screen_to_image_pixel(view, mx, my, col, row)) {
                                float scene_val = filtered_scene.data[row * filtered_scene.width + col];
                                float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                                float exposed = scene_val * total_gain / filtered_scene.white_level;
                                int region = value_to_region(exposed);
                                dp.user.parametric[region] += 0.005f * ev.wheel.y;
                                dp.user.parametric[region] = std::clamp(dp.user.parametric[region], -0.05f, 0.05f);
                                state->dirty = true;
                                state->curve_lut_dirty = true;
                                state->hist_dirty = true;
                                state->scroll_edit_time = SDL_GetTicks();
                            }
                        } else {
                            float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                            view.zoom_at(mx, my, factor);
                        }
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                needs_render = true;
                if (image) {
                    if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT
                        && state->crop_mode) {
                        float btn_x = ev.button.x;
                        float btn_y = ev.button.y;
                        int handle = hit_test_crop_handle(*state, view, btn_x, btn_y);
                        if (handle >= 0) {
                            state->crop_drag_edge = handle;
                            state->crop_drag_interior = false;
                            state->crop_drag_start = state->dp.user.crop;
                            float rel_x = btn_x - viewport.x;
                            float rel_y = btn_y - viewport.y;
                            int col, row;
                            screen_to_image_pixel(view, rel_x, rel_y, col, row);
                            state->crop_drag_start_mx = static_cast<float>(col) / view.img_w;
                            state->crop_drag_start_my = static_cast<float>(row) / view.img_h;
                        } else if (point_inside_crop(*state, view, btn_x, btn_y)) {
                            state->crop_drag_interior = true;
                            state->crop_drag_edge = -1;
                            state->crop_drag_start = state->dp.user.crop;
                            float rel_x = btn_x - viewport.x;
                            float rel_y = btn_y - viewport.y;
                            int col, row;
                            screen_to_image_pixel(view, rel_x, rel_y, col, row);
                            state->crop_drag_start_mx = static_cast<float>(col) / view.img_w;
                            state->crop_drag_start_my = static_cast<float>(row) / view.img_h;
                        } else {
                            panning = true;
                        }
                    } else if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT) {
                        bool alt_held = (SDL_GetModState() & SDL_KMOD_ALT) != 0;
                        if (alt_held && state->masks.selected >= 0) {
                            auto& mask = state->masks.masks[state->masks.selected];
                            int si = mask.selected_shape;
                            float btn_x = ev.button.x - viewport.x;
                            float btn_y = ev.button.y - viewport.y;
                            if (si >= 0 && si < static_cast<int>(mask.shapes.size())) {
                                float nx, ny;
                                if (screen_to_image_norm(view, btn_x, btn_y, nx, ny)) {
                                    if (auto* lum = std::get_if<LuminanceSelectionParams>(&mask.shapes[si].params)) {
                                        int col, row;
                                        if (screen_to_image_pixel(view, btn_x, btn_y, col, row)) {
                                            lum->sample_x = nx;
                                            lum->sample_y = ny;
                                            lum->target = filtered_scene.data[row * filtered_scene.width + col];
                                            mask.alpha_dirty = true;
                                            state->dirty = true;
                                            state->history.push(capture_snapshot(*state), mask.name);
                                            state->sidecar_save_pending = true;
                                        }
                                    } else if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                                        geo->cx = nx; geo->cy = ny;
                                        state->gradient_dragging = true;
                                        state->gradient_drag_shape = si;
                                        mask.alpha_dirty = true;
                                        state->dirty = true;
                                    } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                                        geo->x0 = nx; geo->y0 = ny;
                                        geo->x1 = nx; geo->y1 = ny;
                                        state->gradient_dragging = true;
                                        state->gradient_drag_shape = si;
                                        mask.alpha_dirty = true;
                                        state->dirty = true;
                                    }
                                }
                            }
                        } else {
                            panning = true;
                        }
                    }
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                needs_render = true;
                if (image) {
                    if (ev.button.button == SDL_BUTTON_LEFT) {
                        if (state->crop_drag_edge >= 0 || state->crop_drag_interior) {
                            state->crop_drag_edge = -1;
                            state->crop_drag_interior = false;
                            state->history.push(capture_snapshot(*state), "Crop");
                            state->sidecar_save_pending = true;
                        }
                        if (state->gradient_dragging) {
                            state->gradient_dragging = false;
                            state->gradient_drag_shape = -1;
                            state->dirty = true;
                        }
                        panning = false;
                    }
                }
                break;

            case SDL_EVENT_MOUSE_MOTION: {
                int imx = (int)ev.motion.x, imy = (int)ev.motion.y;
                static int prev_mx = -1, prev_my = -1;
                if (imx != prev_mx || imy != prev_my) {
                    needs_render = true;
                    prev_mx = imx;
                    prev_my = imy;
                }
                if (image) {
                    if ((state->crop_drag_edge >= 0 || state->crop_drag_interior)
                        && !io.WantCaptureMouse) {
                        apply_crop_drag(*state, view, ev.motion.x, ev.motion.y);
                    } else if (state->gradient_dragging && state->masks.selected >= 0
                        && !io.WantCaptureMouse) {
                        auto& mask = state->masks.masks[state->masks.selected];
                        int si = state->gradient_drag_shape;
                        float nx, ny;
                        float mot_x = ev.motion.x - viewport.x;
                        float mot_y = ev.motion.y - viewport.y;
                        if (si >= 0 && si < static_cast<int>(mask.shapes.size())
                            && screen_to_image_norm(view, mot_x, mot_y, nx, ny)) {
                            if (auto* geo = std::get_if<RadialGradientParams>(&mask.shapes[si].params)) {
                                float dx = nx - geo->cx;
                                float dy = ny - geo->cy;
                                float aspect_dx = dx * view.img_w;
                                float aspect_dy = dy * view.img_h;
                                float diag = std::sqrt(static_cast<float>(view.img_w) * view.img_w
                                                     + static_cast<float>(view.img_h) * view.img_h);
                                geo->radius = std::sqrt(aspect_dx * aspect_dx + aspect_dy * aspect_dy) / diag;
                            } else if (auto* geo = std::get_if<LinearGradientParams>(&mask.shapes[si].params)) {
                                geo->x1 = nx;
                                geo->y1 = ny;
                            }
                            mask.alpha_dirty = true;
                            state->dirty = true;
                        }
                    } else if (panning && !io.WantCaptureMouse) {
                        view.pan_by(ev.motion.xrel, ev.motion.yrel);
                    }
                }
                break;
            }

            case SDL_EVENT_DROP_FILE:
                if (!file_dialog_pending()) {
                    pending_open = ev.drop.data;
                    needs_render = true;
                }
                break;

            default: {
                bool is_open = false, is_export = false;
                char* path = consume_file_dialog_event(ev, is_open, is_export);
                if (is_open || is_export) {
                    SDL_SetCursor(SDL_GetDefaultCursor());
                    if (path) {
                        if (is_open)   pending_open = path;
                        if (is_export) pending_export = path;
                        SDL_free(path);
                        needs_render = true;
                    }
                }
                break;
            }
            }
        }

        // Coalesce shift+scroll parametric edits
        if (image && state->scroll_edit_time > 0) {
            uint64_t now = SDL_GetTicks();
            if (now - state->scroll_edit_time >= 500) {
                state->history.push(capture_snapshot(*state), "Parametric");
                state->scroll_edit_time = 0;
            }
        }

        // Auto-save sidecar
        if (image && state->sidecar_save_pending && !state->sidecar_input_path.empty()
            && state->sidecar_opts) {
            save_sidecar(state->sidecar_input_path.c_str(),
                         *state->sidecar_opts, state->history,
                         state->current_preset.c_str(),
                         state->current_filter.c_str());
            state->sidecar_save_pending = false;
        }

        // Flush render requests
        if (state->render_dirty) {
            needs_render = true;
            state->render_dirty = false;
        }

        if (!needs_render) {
            SDL_Delay(16);
            continue;
        }

        // ── Build ImGui frame ──
        ImGui::SetCurrentContext(main_ctx);
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        int scene_w = image ? filtered_scene.width : 0;
        int scene_h = image ? filtered_scene.height : 0;
        viewport = draw_layout(*state, scene_w, scene_h);
        state->viewport = viewport;

        // Handle toolbar file actions
        if (state->open_file_requested) {
            state->open_file_requested = false;
            trigger_open_dialog(window);
        }
        if (state->export_requested && image) {
            state->export_requested = false;
            std::string default_path;
            if (!state->sidecar_input_path.empty())
                default_path = make_output_path(
                    state->sidecar_input_path.c_str(), "", ".jpg");
            trigger_export_dialog(window,
                default_path.empty() ? nullptr : default_path.c_str());
            if (file_dialog_pending())
                SDL_SetCursor(wait_cursor);
        }

        if (image) {
            DisplayParams& dp = image->display_params;

            // Handle toolbar zoom actions
            if (state->toolbar_fit_zoom) {
                fit_view(view, dp.user.crop, state->crop_mode);
                state->toolbar_fit_zoom = false;
            }
            if (state->toolbar_100_zoom) {
                view.zoom = 1.0f;
                view.clamp_pan();
                state->toolbar_100_zoom = false;
            }
            if (state->toolbar_zoom_in) {
                view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.15f);
                state->toolbar_zoom_in = false;
            }
            if (state->toolbar_zoom_out) {
                view.zoom_at(viewport.w * 0.5f, viewport.h * 0.5f, 1.0f / 1.15f);
                state->toolbar_zoom_out = false;
            }

            // Update view state to viewport dimensions
            {
                int new_vw = static_cast<int>(viewport.w);
                int new_vh = static_cast<int>(viewport.h);
                if (new_vw != view.win_w || new_vh != view.win_h) {
                    bool was_at_fit = (std::fabs(view.zoom - view.fit_zoom) < 0.001f);
                    view.win_w = new_vw;
                    view.win_h = new_vh;
                    if (!state->crop_mode && !dp.user.crop.is_full()) {
                        fit_view(view, dp.user.crop, false);
                    } else {
                        view.compute_fit();
                        if (was_at_fit) {
                            view.reset();
                        } else {
                            view.zoom = std::max(view.zoom, view.fit_zoom);
                            view.clamp_pan();
                        }
                    }
                }
            }

            // Crop mode transition
            if (state->crop_mode != prev_crop_mode) {
                prev_crop_mode = state->crop_mode;
                fit_view(view, dp.user.crop, state->crop_mode);
            }

            // Mask overlays
            draw_mask_overlays(*state, view, &filtered_scene, gpu_chain_active);

            // Crop overlay
            if (state->crop_mode)
                draw_crop_overlay(*state, view);

            // Letterbox
            if (!state->crop_mode && !dp.user.crop.is_full()) {
                auto& c = dp.user.crop;
                float sx0, sy0, sx1, sy1;
                image_norm_to_screen(view, c.left, c.top, sx0, sy0);
                image_norm_to_screen(view, c.right, c.bottom, sx1, sy1);
                float sl = std::min(sx0, sx1) + viewport.x;
                float st = std::min(sy0, sy1) + viewport.y;
                float sr = std::max(sx0, sx1) + viewport.x;
                float sb = std::max(sy0, sy1) + viewport.y;
                float vx0 = viewport.x, vy0 = viewport.y;
                float vx1 = viewport.x + viewport.w, vy1 = viewport.y + viewport.h;
                ImDrawList* dl = ImGui::GetBackgroundDrawList();
                ImU32 black = IM_COL32(0, 0, 0, 255);
                if (st > vy0) dl->AddRectFilled({vx0, vy0}, {vx1, st}, black);
                if (sb < vy1) dl->AddRectFilled({vx0, sb}, {vx1, vy1}, black);
                if (sl > vx0) dl->AddRectFilled({vx0, std::max(vy0, st)}, {sl, std::min(vy1, sb)}, black);
                if (sr < vx1) dl->AddRectFilled({sr, std::max(vy0, st)}, {vx1, std::min(vy1, sb)}, black);
            }

            // Tone tooltip
            if (state->show_tone_tooltip && !io.WantCaptureMouse) {
                float mx = io.MousePos.x - viewport.x;
                float my = io.MousePos.y - viewport.y;
                int col, row;
                if (screen_to_image_pixel(view, mx, my, col, row)) {
                    float scene_val = filtered_scene.data[row * filtered_scene.width + col];
                    float total_gain = dp.base_gain * std::pow(2.0f, dp.user.ev);
                    float exposed = std::clamp(scene_val * total_gain / filtered_scene.white_level,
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
        if (file_dialog_pending() || open_loading) {
            ImDrawList* fg = ImGui::GetForegroundDrawList();
            fg->AddRectFilled(ImVec2(0, 0), io.DisplaySize,
                              IM_COL32(0, 0, 0, 90));
        }

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // ── GPU render ──
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

        if (image) {
            DisplayParams& dp = image->display_params;

            UVParams uv = compute_uv(view);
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

            SDL_BindGPUGraphicsPipeline(pass, gpu.pipeline);

            SDL_GPUBufferBinding vb_bind = {};
            vb_bind.buffer = gpu.vertex_buffer;
            SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

            SDL_GPUTextureSamplerBinding ts_binds[7] = {};
            ts_binds[0].texture = active_texture;
            ts_binds[0].sampler = gpu.sampler;
            ts_binds[1].texture = gpu.lut_texture;
            ts_binds[1].sampler = gpu.lut_sampler;
            ts_binds[2].texture = gpu.alpha_texture;
            ts_binds[2].sampler = gpu.alpha_sampler;
            ts_binds[3].texture = active_texture;
            ts_binds[3].sampler = gpu.sampler;
            ts_binds[4].texture = gpu.toned_texture ? gpu.toned_texture : active_texture;
            ts_binds[4].sampler = gpu.sampler;
            ts_binds[5].texture = gpu.blur_b ? gpu.blur_b : active_texture;
            ts_binds[5].sampler = gpu.sampler;
            ts_binds[6].texture = gpu.structure_blur_b ? gpu.structure_blur_b : active_texture;
            ts_binds[6].sampler = gpu.sampler;
            SDL_BindGPUFragmentSamplers(pass, 0, ts_binds, 7);

            ZoneHighlightParams zh = {};
            if (state->zone_highlight_enabled && state->hovered_zone >= 0) {
                if (state->hovered_zone < dp.user.base_curve.num_points) {
                    float in_lo = dp.user.base_curve.points[state->hovered_zone].input;
                    int idx_lo = std::clamp(static_cast<int>(in_lo * (CURVE_LUT_SIZE - 1)),
                                            0, CURVE_LUT_SIZE - 1);
                    zh.zone_lo = state->curve_lut[idx_lo];
                    if (state->hovered_zone < dp.user.base_curve.num_points - 1) {
                        float in_hi = dp.user.base_curve.points[state->hovered_zone + 1].input;
                        int idx_hi = std::clamp(static_cast<int>(in_hi * (CURVE_LUT_SIZE - 1)),
                                                0, CURVE_LUT_SIZE - 1);
                        zh.zone_hi = state->curve_lut[idx_hi];
                    } else {
                        zh.zone_hi = 1.001f;
                    }
                    if (gpu_chain_active) {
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
            dc.viewport_w = viewport.w;
            dc.viewport_h = viewport.h;

            // Update overlay_idx
            if (gpu_chain_active) {
                mc.overlay_idx = -1;
                for (int mi = 0; mi < static_cast<int>(state->masks.masks.size()); ++mi) {
                    auto& mask = state->masks.masks[mi];
                    if (!mask.show_overlay || mask.shapes.empty()) continue;

                    int found_layer = -1;
                    {
                        int slot = 0;
                        for (int mj = 0; mj < static_cast<int>(state->masks.masks.size()) && slot < mc.mask_count; ++mj) {
                            auto& m2 = state->masks.masks[mj];
                            if (!m2.enabled || m2.shapes.empty() || m2.adjustments.is_zero()) continue;
                            if (mj == mi) { found_layer = slot; break; }
                            slot++;
                        }
                    }
                    if (found_layer >= 0) {
                        mc.overlay_idx = found_layer;
                    } else {
                        int layer = std::min(mc.mask_count, 3);
                        bool need_upload = mask.alpha_dirty || overlay_spare_mask_idx != mi;
                        SceneRef scene_ref{filtered_scene.data.data(), filtered_scene.width, filtered_scene.height,
                                           filtered_scene.white_level};
                        float ov_scale = std::min(1.0f, std::min(
                            float(view.win_w) / filtered_scene.width,
                            float(view.win_h) / filtered_scene.height));
                        int ov_w = std::max(1, int(filtered_scene.width * ov_scale));
                        int ov_h = std::max(1, int(filtered_scene.height * ov_scale));
                        generate_mask_alpha(mask, ov_w, ov_h, &scene_ref);
                        if (need_upload) {
                            ensure_alpha_texture(gpu, ov_w, ov_h);
                            upload_alpha_layer(gpu, mask.alpha.data(), layer);
                            overlay_spare_mask_idx = mi;
                        }
                        mc.overlay_idx = layer;
                    }
                    break;
                }
            }

            SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));
            SDL_PushGPUFragmentUniformData(cmd, 1, &dc, sizeof(dc));
            SDL_PushGPUFragmentUniformData(cmd, 2, &mc, sizeof(mc));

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

        needs_render = false;

        uint64_t elapsed = SDL_GetTicks() - frame_start;
        if (elapsed < 16)
            SDL_Delay((Uint32)(16 - elapsed));
    }

    // ── Cleanup ──

    // Final sidecar save
    if (image && !state->sidecar_input_path.empty() && state->sidecar_opts)
        save_sidecar(state->sidecar_input_path.c_str(),
                     *state->sidecar_opts, state->history,
                     state->current_preset.c_str(),
                     state->current_filter.c_str());

    if (image)
        masks = state->masks;

    SDL_DestroyCursor(wait_cursor);
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    cleanup_gpu(gpu, window);
    SDL_DestroyWindow(window);
    SDL_Quit();

    // ── Export on exit (only if image was loaded) ──
    if (image && initial_path) {
        auto& pi = *image;
        float ev_offset = pi.display_params.user.ev;

        std::string out_path;
        if (opts.output_path) {
            out_path = opts.output_path;
        } else {
            const char* ext = opts.output_jpeg ? ".jpg" : ".dng";
            out_path = make_output_path(initial_path, opts.suffix, ext);
        }

        // Re-apply filter at full resolution
        if (pi.has_rgb) {
            const float* uw = pi.display_params.user.filter_weights;
            bool is_neutral = (uw[0] == uw[1] && uw[1] == uw[2]);
            if (!is_neutral || pi.display_params.user.filter_strength != 1.0f) {
                pi.mono = pi.filter_neutral;
                if (!is_neutral) {
                    apply_direct_gain_map(pi.mono, pi.rgb,
                                          uw,
                                          pi.display_params.user.filter_strength);
                }
            }
        }

        try {
            if (opts.output_jpeg) {
                write_jpeg_with_masks(pi.mono, pi.display_params, masks, out_path.c_str(),
                                      initial_path, opts.jpeg_quality,
                                      pi.orientation());
            } else {
                if (!pi.display_params.user.crop.is_full())
                    pi.mono = crop_image(pi.mono, pi.display_params.user.crop);
                raw_mono::RawImage img;
                img.make = pi.metadata.make;
                img.model = pi.metadata.model;
                img.timestamp = pi.metadata.timestamp;
                img.orientation = pi.metadata.orientation;
                write_dng(out_path.c_str(), pi.mono, img,
                          opts.clip, opts.output_bits,
                          pi.baseline_exposure + ev_offset);
                copy_exif(initial_path, out_path.c_str());
            }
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

float show_preview_interactive(const MonoImage&, DisplayParams&, const char*, int,
                               const char*, EditHistory*, const Options*,
                               MaskList*,
                               const DemosaicRgbImage*, const MonoImage*)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 0.0f;
}

int show_ui(Options&, const char*)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 1;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
