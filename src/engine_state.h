#pragma once

#if HAS_PREVIEW

#include "background_job.h"
#include "display_module.h"
#include "preview_state.h"
#include "preview_gpu.h"
#include "pipeline_runner.h"
#include "upstream.h"
#include "raw_mono/geometry.h"
#include "viewport_region.h"

#include <deque>
#include <memory>
#include <optional>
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
    MonoImage working;

    // Upstream steps (shared with export): scene, caches and debug masks
    UpstreamState upstream;
    bool  applied_lens_correction  = false;
    bool  detail_noise_stale       = true;   // scene changed since it was measured

    // Geometry warp GPU tracking
    raw_mono::GeometryParams applied_geometry_gpu;

    // Hue mixer affected-area overlay: the hovered band's weight map,
    // warped like the image, as an RGBA texture (band colour, alpha = w·s).
    SDL_GPUTexture* hue_overlay_tex = nullptr;
    int hue_overlay_band = -1;
    double hue_overlay_field_gen = -1;
    raw_mono::GeometryParams hue_overlay_geometry;
    bool geometry_lanczos_done = false;

    // GPU display chain
    float lut_atlas[GPU_LUT_SIZE * GPU_LUT_ROWS] = {};
    bool gpu_chain_active = false;
    DisplayChainParams dc = {};
    MaskChainParams mc = {};
    SplitToneUBO st = {};
    int overlay_spare_mask_idx = -1;
    SDL_GPUTexture* active_texture = nullptr;

    // The edit whose finished picture gpu.texture holds (CPU path, after
    // release), if any.  Rotation drags turn that picture.
    std::optional<EditSnapshot> finished_edit;

    // Viewport-based interactive preview state
    bool viewport_region_active = false;
    ViewportRegion active_viewport = {};

    // Cached viewport extraction (reused across frames while viewport is stable)
    MonoImage cached_viewport_scene;
    ViewportRegion cached_viewport_vr = {};
    raw_mono::GeometryParams cached_viewport_geometry;
    bool viewport_cache_valid = false;

    // Geometry the photo-dependent masks were made with, and whether that was
    // the quick version used while dragging
    raw_mono::GeometryParams mask_geometry;
    bool masks_quick = false;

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
    bool open_loading = false;

    // Background work, one job at a time: exports first, in order.
    std::unique_ptr<EditJob> edit_job;
    std::unique_ptr<ExportJob> export_job;
    std::deque<ExportRequest> export_queue;
    std::optional<UserParams> failed_edit;   // do not retry the same settings
    uint64_t last_progress_draw = 0;
    uint64_t status_until = 0;               // when ds->status_text goes away

    bool exporting() const { return export_job || !export_queue.empty(); }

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
