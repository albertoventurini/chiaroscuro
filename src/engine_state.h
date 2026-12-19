#pragma once

#if HAS_PREVIEW

#include "display_module.h"
#include "preview_state.h"
#include "preview_gpu.h"
#include "pipeline_runner.h"
#include "raw_mono/geometry.h"
#include "viewport_region.h"

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace raw_mono {

static constexpr int GPU_LUT_SIZE = 1024;
static constexpr int GPU_LUT_ROWS = 5;

struct EngineState {
    // Infrastructure
    SDL_Window* window = nullptr;
    PreviewGPU gpu = {};
    SDL_Cursor* wait_cursor = nullptr;
    ImGuiContext* main_ctx = nullptr;

    // Image + draw state
    std::unique_ptr<ProcessedImage> image;
    DisplayParams empty_dp;
    std::unique_ptr<DrawState> ds;

    // Per-image pixel buffers
    ViewState view = {};
    MonoImage filtered_scene;
    MonoImage working;

    // Filter cache
    std::vector<float> cached_smooth_gain;
    std::vector<float> adaptive_denoise_weight;  // debug view "Denoise Mask"
    float applied_weights[3] = {1.0f, 1.0f, 1.0f};
    float applied_brightness[3] = {0.0f, 0.0f, 0.0f};
    float applied_strength = 1.0f;
    float applied_gain_ceiling = 0.0f;

    // Upstream cache (denoise + sharpen)
    MonoImage denoised_cache;
    float applied_denoise_strength = -1.0f;
    DenoiseMode applied_denoise_mode = DenoiseMode::wavelet;
    bool  applied_denoise_edge_aware = true;
    float applied_sharpen_sigma    = -1.0f;
    int   applied_sharpen_iters    = -1;
    bool  applied_sharpen_mask     = true;
    bool  sharpen_stale            = false;
    float applied_chroma_denoise   = -1.0f;
    float applied_dehaze_strength  = -1.0f;
    float applied_dehaze_distance  = -1.0f;
    uint64_t applied_adaptive_denoise_hash = 0;
    bool  applied_lens_correction  = false;

    // Geometry warp GPU tracking
    raw_mono::GeometryParams applied_geometry_gpu;
    bool geometry_lanczos_done = false;

    // GPU display chain
    float lut_atlas[GPU_LUT_SIZE * GPU_LUT_ROWS] = {};
    bool gpu_chain_active = false;
    DisplayChainParams dc = {};
    MaskChainParams mc = {};
    SplitToneUBO st = {};
    int overlay_spare_mask_idx = -1;
    SDL_GPUTexture* active_texture = nullptr;

    // Viewport-based interactive preview state
    bool viewport_region_active = false;
    ViewportRegion active_viewport = {};

    // Cached viewport extraction (reused across frames while viewport is stable)
    MonoImage cached_viewport_scene;
    ViewportRegion cached_viewport_vr = {};
    bool viewport_cache_valid = false;

    // Display chain intermediate cache (skips expensive modules on downstream changes)
    PipelineCache display_cache;

    // GPU change tracking
    float prev_compute_gain = -1.0f;
    float grain_crop_width = -1.0f;  // crop width the grain was last rendered for
    float prev_clarity_radius = -1.0f;
    float prev_structure_radius = -1.0f;
    bool prev_lut_dirty = true;
    bool prev_need_clarity = false;
    bool prev_need_structure = false;
    bool deferred_compute = false;

    // GPU Fourier LLF change tracking
    bool gpu_llf_dirty = true;  // force first dispatch
    FineDetailsParams prev_fine_details;
    LocalContrastParams prev_local_contrast;

    // GPU wavelet CbDL change tracking
    bool prev_need_wavelet_cbdl = false;
    WaveletCbDLParams prev_wavelet_cbdl;

    // File dialog + loading
    std::string pending_open;
    std::string pending_export;
    bool open_loading = false;

    // Progressive refinement (bilinear preview → native in background)
    std::atomic<bool> refine_cancel{false};
    bool refining = false;

    // Deferred chroma denoise (only runs when non-neutral filter is first used)
    bool chroma_denoise_done = false;

    // Loop control
    bool running = true;
    bool panning = false;
    bool needs_render = true;
    bool prev_crop_mode = false;
    uint64_t last_process_time = 0;

    // Export state (copied from ds->masks at cleanup)
    MaskList masks;
};

} // namespace raw_mono

#endif // HAS_PREVIEW
