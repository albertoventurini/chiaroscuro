// Drives the window's own code (preview.cpp, included whole for its static
// functions) without a visible window, and compares what it shows with what
// an export of the same edit gives.  Needs a GPU and TEST_RAW_FILE.

#include "../src/preview.cpp"
#include "cli_options.h"

#include <cassert>

using namespace raw_mono;

#define RUN_TEST(fn) do { \
    fn(es); std::fprintf(stderr, "  %-45s OK\n", #fn); \
} while (0)

// Process frames until nothing is left to do.
static void settle(EngineState& es, bool dragging)
{
    es.ds->interacting = dragging;
    es.ds->dirty = true;
    es.last_process_time = 0;
    for (int i = 0; i < 6000; ++i) {
        handle_jobs(es);
        reprocess_if_dirty(es);
        if (!es.ds->dirty && !es.edit_job) return;
        SDL_Delay(5);
    }
    assert(!"did not settle");
}

static std::vector<float> download(EngineState& es, SDL_GPUTexture* tex, int w, int h)
{
    SDL_GPUTransferBufferCreateInfo info = {};
    info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    info.size = static_cast<Uint32>(w) * h * 4;
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(es.gpu.device, &info);
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(es.gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureRegion src = {};
    src.texture = tex; src.w = w; src.h = h; src.d = 1;
    SDL_GPUTextureTransferInfo dst = {};
    dst.transfer_buffer = tb; dst.pixels_per_row = w; dst.rows_per_layer = h;
    SDL_DownloadFromGPUTexture(cp, &src, &dst);
    SDL_EndGPUCopyPass(cp);
    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    SDL_WaitForGPUFences(es.gpu.device, true, &fence, 1);
    SDL_ReleaseGPUFence(es.gpu.device, fence);
    std::vector<float> out(static_cast<size_t>(w) * h);
    std::memcpy(out.data(), SDL_MapGPUTransferBuffer(es.gpu.device, tb, false), info.size);
    SDL_UnmapGPUTransferBuffer(es.gpu.device, tb);
    SDL_ReleaseGPUTransferBuffer(es.gpu.device, tb);
    return out;
}

// The frame shown while a slider is held; the whole photo is in view.
static MonoImage drag_frame(EngineState& es)
{
    settle(es, true);
    assert(es.viewport_region_active);
    MonoImage m;
    m.width = es.gpu.viewport_tex_w; m.height = es.gpu.viewport_tex_h;
    m.data = download(es, es.gpu.small_texture, m.width, m.height);
    return m;
}

// The frame after release, which is made as the export is.
static MonoImage release_frame(EngineState& es)
{
    settle(es, false);
    assert(!es.gpu_chain_active);
    return es.working;
}

static float rms_at_size_of(const MonoImage& small, const MonoImage& full)
{
    ViewportRegion all = {};
    all.src_w = full.width; all.src_h = full.height;
    all.out_w = small.width; all.out_h = small.height;
    const MonoImage s = extract_viewport_region(full, all);
    double sum = 0.0;
    for (size_t i = 0; i < s.data.size(); ++i) {
        const double d = s.data[i] - small.data[i];
        sum += d * d;
    }
    return static_cast<float>(std::sqrt(sum / s.data.size()));
}

static GeometryParams geometry(float rotation, float pv = 0.0f)
{
    GeometryParams g;
    g.rotation = rotation; g.perspective_v = pv;
    return g;
}

static void set_filter(EngineState& es, const char* name)
{
    const auto* f = find_filter(name);
    assert(f);
    auto& u = es.ds->dp.user;
    u.filter_name = name;
    for (int c = 0; c < 3; ++c) {
        u.filter_weights[c] = f->weights[c];
        u.channel_brightness[c] = f->brightness[c];
    }
}

// Clarity sends the preview down the CPU path.
static Mask luminance_mask(const EngineState& es, float x, float y, bool cpu)
{
    LuminanceSelectionParams p;
    p.sample_x = x; p.sample_y = y;
    p.target = photo_value(es, static_cast<int>(x * es.view.img_w),
                           static_cast<int>(y * es.view.img_h));   // as Alt+click
    Mask m;
    m.shapes.push_back(Shape{p});
    (cpu ? m.adjustments.clarity : m.adjustments.ev_offset) = 0.5f;
    return m;
}

static Mask feathered_mask(bool cpu)
{
    Mask m;
    m.shapes.push_back(Shape{LinearGradientParams{0.5f, 0.35f, 0.5f, 0.45f, 0.5f}});
    m.feathering = 150.0f;
    (cpu ? m.adjustments.clarity : m.adjustments.ev_offset) = 0.5f;
    return m;
}

static MonoImage warped_scene(const EngineState& es)
{
    MonoImage m = es.upstream.scene;
    apply_geometry(m, es.ds->dp.user.geometry);
    return m;
}

// The preview's mask is the one export makes on the warped photo.
static void check_mask(const EngineState& es, const MonoImage& photo)
{
    const Mask& shown = es.ds->masks.masks[0];
    Mask fresh = shown;
    fresh.alpha_dirty = true;
    const SceneRef ref{photo.data.data(), photo.width, photo.height, photo.white_level};
    generate_mask_alpha(fresh, shown.alpha_w, shown.alpha_h, &ref);
    assert(shown.alpha == fresh.alpha);
}

static void reset(EngineState& es)
{
    es.ds->dp.user.geometry = {};
    es.ds->masks.masks.clear();
    set_filter(es, "neutral");
    settle(es, false);
}

static void test_masks_match_export(EngineState& es)
{
    reset(es);
    es.ds->dp.user.geometry = geometry(3.0f, 20.0f);
    settle(es, false);
    const MonoImage photo = warped_scene(es);
    for (float y : {0.3f, 0.7f})
        for (float x : {0.3f, 0.7f}) {
            es.ds->masks.masks = {luminance_mask(es, x, y, false)};
            settle(es, false);
            assert(es.gpu_chain_active);
            check_mask(es, photo);
        }
    es.ds->masks.masks = {feathered_mask(false)};
    settle(es, false);
    check_mask(es, photo);
}

static void test_masks_follow_changes(EngineState& es)
{
    for (bool cpu : {false, true})
        for (bool feathered : {false, true}) {
            reset(es);
            es.ds->masks.masks = {feathered ? feathered_mask(cpu)
                                            : luminance_mask(es, 0.5f, 0.3f, cpu)};
            settle(es, false);
            const auto before = es.ds->masks.masks[0].alpha;
            set_filter(es, "red");
            settle(es, false);
            check_mask(es, warped_scene(es));
            const auto filtered = es.ds->masks.masks[0].alpha;
            assert(filtered != before);
            es.ds->dp.user.geometry = geometry(5.0f);   // dragged, then released
            settle(es, true);
            settle(es, false);
            check_mask(es, warped_scene(es));
            assert(es.ds->masks.masks[0].alpha != filtered);
        }
}

static void test_drag_shows_rotated_photo(EngineState& es)
{
    reset(es);
    es.ds->masks.masks = {feathered_mask(true)};
    const MonoImage flat = release_frame(es);
    es.ds->dp.user.geometry = geometry(10.0f, 20.0f);
    const MonoImage released = release_frame(es);
    const MonoImage dragged = drag_frame(es);
    assert(rms_at_size_of(dragged, released) < 0.04f);
    assert(rms_at_size_of(dragged, flat) > 0.1f);
}

static void test_rotation_drag_counts_once(EngineState& es)
{
    reset(es);
    es.ds->masks.masks = {feathered_mask(true)};
    es.ds->dp.user.geometry = geometry(10.0f);
    settle(es, false);
    es.ds->dp.user.geometry = geometry(12.0f);
    const MonoImage dragged = drag_frame(es);
    const MonoImage released = release_frame(es);
    assert(rms_at_size_of(dragged, released) < 0.04f);
}

static void test_photo_value(EngineState& es)
{
    reset(es);
    es.ds->dp.user.geometry = geometry(-6.0f, 30.0f);
    const MonoImage photo = warped_scene(es);
    for (int row = 100; row < photo.height; row += 700)
        for (int col = 100; col < photo.width; col += 700)
            assert(photo_value(es, col, row)
                   == photo.data[static_cast<size_t>(row) * photo.width + col]);
}

int main()
{
    const char* raw = TEST_RAW_FILE;
    if (!raw[0]) { std::printf("Skipped: TEST_RAW_FILE is not set\n"); return 0; }
    assert(SDL_Init(SDL_INIT_VIDEO));

    EngineState es;
    es.window = SDL_CreateWindow("test", 1280, 720, 0);
    assert(es.window && init_gpu_device(es.gpu, es.window));
    es.ds = std::make_unique<DrawState>(DrawState{es.empty_dp});
    wavelet_gpu_available();

    Options opts;
    opts.no_sidecar = true;
    es.pending_open = raw;
    while (!es.image) { handle_pending_open(es, opts); SDL_Delay(5); }

    RUN_TEST(test_photo_value);
    RUN_TEST(test_masks_match_export);
    RUN_TEST(test_masks_follow_changes);
    RUN_TEST(test_drag_shows_rotated_photo);
    RUN_TEST(test_rotation_drag_counts_once);

    es.image.reset();
    cleanup_gpu(es.gpu, es.window);
    SDL_DestroyWindow(es.window);
    SDL_Quit();
    return 0;
}
