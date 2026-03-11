// Test GPU alpha layer uploads for the multi-mask preview pipeline.
//
// Bug: when two masks are active, uploading layer 1's alpha causes layer 0's
// alpha to be lost. Mask 0's visual effect disappears.
//
// Root cause: SDL_UploadToGPUTexture with cycle=true on a 2D_ARRAY texture
// replaces the ENTIRE texture backing when the GPU still references it from a
// previous frame's render pass (sampler read). The new backing only contains
// the uploaded layer; other layers are zeroed. Additionally, reusing a shared
// transfer buffer with cycle=false can race when sequential uploads overlap.
//
// Fix: cycle=false on the texture upload (preserve other layers in place) and
// cycle=true on the transfer buffer map (fresh backing per upload).
//
// NOTE: The bug requires a render-pass sampler read to keep the texture
// "in-flight" — copy-pass reads don't trigger cycling on Vulkan. A full render
// pipeline would be needed to reproduce it in a test. These tests validate the
// fix produces correct results; the bug scenario is documented but may not
// reproduce without a real render pass. The user confirmed the fix visually.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <SDL3/SDL.h>

static int tests_run    = 0;
static int tests_passed = 0;

#define RUN_TEST(fn)                                                          \
    do {                                                                      \
        ++tests_run;                                                          \
        std::printf("  %-55s ", #fn);                                         \
        try {                                                                 \
            fn();                                                             \
            ++tests_passed;                                                   \
            std::printf("PASS\n");                                            \
        } catch (const std::exception& e) {                                   \
            std::printf("FAIL: %s\n", e.what());                              \
        } catch (...) {                                                       \
            std::printf("FAIL: unknown exception\n");                         \
        }                                                                     \
    } while (0)

#define ASSERT(cond)                                                          \
    do {                                                                      \
        if (!(cond))                                                          \
            throw std::runtime_error("assertion failed: " #cond);            \
    } while (0)

#define ASSERT_NEAR(a, b, eps)                                                \
    do {                                                                      \
        if (std::fabs((a) - (b)) > (eps))                                     \
            throw std::runtime_error("assertion failed: " #a " ≈ " #b       \
                " (got " + std::to_string(a) + " vs " + std::to_string(b)    \
                + ", eps=" + std::to_string(eps) + ")");                       \
    } while (0)

static SDL_GPUDevice* device = nullptr;

static SDL_GPUTexture* create_array_texture(int w, int h, int layers)
{
    SDL_GPUTextureCreateInfo tci = {};
    tci.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
    tci.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tci.width = w;
    tci.height = h;
    tci.layer_count_or_depth = layers;
    tci.num_levels = 1;
    tci.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_READ;
    SDL_GPUTexture* tex = SDL_CreateGPUTexture(device, &tci);
    ASSERT(tex != nullptr);
    return tex;
}

// Upload one layer using a shared transfer buffer (matches real code pattern).
// cycle_tbuf: cycle param for SDL_MapGPUTransferBuffer
// cycle_tex:  cycle param for SDL_UploadToGPUTexture
static void upload_layer(SDL_GPUTexture* tex, int w, int h,
                         const float* data, int layer,
                         SDL_GPUTransferBuffer* tbuf,
                         bool cycle_tbuf, bool cycle_tex)
{
    size_t bytes = static_cast<size_t>(w) * h * sizeof(float);

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, cycle_tbuf);
    ASSERT(mapped != nullptr);
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = tbuf;
    tsrc.pixels_per_row = w;
    tsrc.rows_per_layer = h;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = tex;
    tdst.layer = layer;
    tdst.w = w;
    tdst.h = h;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, cycle_tex);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

// Download one layer.
static std::vector<float> download_layer(SDL_GPUTexture* tex, int w, int h, int layer)
{
    size_t bytes = static_cast<size_t>(w) * h * sizeof(float);

    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tbci.size = static_cast<Uint32>(bytes);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    ASSERT(tbuf != nullptr);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureRegion tsrc = {};
    tsrc.texture = tex;
    tsrc.layer = layer;
    tsrc.w = w;
    tsrc.h = h;
    tsrc.d = 1;

    SDL_GPUTextureTransferInfo tdst = {};
    tdst.transfer_buffer = tbuf;
    tdst.pixels_per_row = w;
    tdst.rows_per_layer = h;

    SDL_DownloadFromGPUTexture(cp, &tsrc, &tdst);
    SDL_EndGPUCopyPass(cp);

    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    ASSERT(fence != nullptr);
    SDL_WaitForGPUFences(device, true, &fence, 1);

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, false);
    ASSERT(mapped != nullptr);
    std::vector<float> result(w * h);
    std::memcpy(result.data(), mapped, bytes);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_ReleaseGPUFence(device, fence);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    return result;
}

// Start a download from the texture but DON'T wait for it.
// This keeps the texture "in flight" on the GPU, simulating a render pass
// that is still reading the texture when we try to upload new data.
static SDL_GPUFence* start_inflight_read(SDL_GPUTexture* tex, int w, int h,
                                          SDL_GPUTransferBuffer* dl_tbuf)
{
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureRegion tsrc = {};
    tsrc.texture = tex;
    tsrc.layer = 0;
    tsrc.w = w;
    tsrc.h = h;
    tsrc.d = 1;

    SDL_GPUTextureTransferInfo tdst = {};
    tdst.transfer_buffer = dl_tbuf;
    tdst.pixels_per_row = w;
    tdst.rows_per_layer = h;

    SDL_DownloadFromGPUTexture(cp, &tsrc, &tdst);
    SDL_EndGPUCopyPass(cp);

    return SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
}

// =========================================================================
// Test 1: THE FIX — cycle=true on tbuf, cycle=false on texture.
// Validates that the corrected upload pattern preserves all layers when
// updating a single layer while the texture is referenced by the GPU.
// =========================================================================
static void test_fix_shared_tbuf_cycle_true_tex_cycle_false()
{
    const int W = 64, H = 64;
    const int LAYERS = 4;
    const int npx = W * H;

    SDL_GPUTexture* tex = create_array_texture(W, H, LAYERS);

    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    ASSERT(tbuf != nullptr);

    // Initial upload: all 4 layers with distinct values
    for (int layer = 0; layer < LAYERS; ++layer) {
        float val = 0.1f * (layer + 1);
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), layer, tbuf, true, false);
    }
    SDL_WaitForGPUIdle(device);

    // Now simulate "frame N render pass reads texture" by starting an
    // in-flight download (keeps the texture referenced by the GPU)
    SDL_GPUTransferBufferCreateInfo dl_tbci = {};
    dl_tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    dl_tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* dl_tbuf = SDL_CreateGPUTransferBuffer(device, &dl_tbci);
    SDL_GPUFence* inflight = start_inflight_read(tex, W, H, dl_tbuf);

    // "Frame N+1": upload only layer 1 while texture is still in-flight
    // Using the FIX: cycle=true on tbuf, cycle=false on texture
    {
        float val = 0.99f;
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), 1, tbuf, true, false);
    }

    // Wait for everything to complete
    SDL_WaitForGPUFences(device, true, &inflight, 1);
    SDL_WaitForGPUIdle(device);

    // Verify: layer 0 should still be 0.1 (not corrupted)
    auto rb0 = download_layer(tex, W, H, 0);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb0[i], 0.1f, 1e-6f);

    // Layer 1 should be updated to 0.99
    auto rb1 = download_layer(tex, W, H, 1);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb1[i], 0.99f, 1e-6f);

    // Layers 2,3 should still be 0.3, 0.4
    auto rb2 = download_layer(tex, W, H, 2);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb2[i], 0.3f, 1e-6f);

    auto rb3 = download_layer(tex, W, H, 3);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb3[i], 0.4f, 1e-6f);

    SDL_ReleaseGPUFence(device, inflight);
    SDL_ReleaseGPUTransferBuffer(device, dl_tbuf);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTexture(device, tex);
}

// =========================================================================
// Test 2: THE BUG — cycle=false on tbuf, cycle=true on texture.
// Documents the anti-pattern that caused the multi-mask bug. In the real
// app, a render-pass sampler read keeps the texture in-flight, causing
// cycle=true to replace backing and zero other layers. In this test,
// copy-pass reads don't trigger cycling on Vulkan, so the bug may not
// reproduce — the test is informational.
// =========================================================================
static void test_bug_shared_tbuf_cycle_false_tex_cycle_true()
{
    const int W = 64, H = 64;
    const int LAYERS = 4;
    const int npx = W * H;

    SDL_GPUTexture* tex = create_array_texture(W, H, LAYERS);

    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    ASSERT(tbuf != nullptr);

    // Initial upload: all 4 layers
    for (int layer = 0; layer < LAYERS; ++layer) {
        float val = 0.1f * (layer + 1);
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), layer, tbuf, false, false);
    }
    SDL_WaitForGPUIdle(device);

    // Start in-flight read (keeps texture referenced)
    SDL_GPUTransferBufferCreateInfo dl_tbci = {};
    dl_tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    dl_tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* dl_tbuf = SDL_CreateGPUTransferBuffer(device, &dl_tbci);
    SDL_GPUFence* inflight = start_inflight_read(tex, W, H, dl_tbuf);

    // Upload only layer 1 with THE BUG params: cycle=false tbuf, cycle=true tex
    {
        float val = 0.99f;
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), 1, tbuf, false, true);
    }

    SDL_WaitForGPUFences(device, true, &inflight, 1);
    SDL_WaitForGPUIdle(device);

    // Check if layer 0 was corrupted
    auto rb0 = download_layer(tex, W, H, 0);
    bool layer0_ok = true;
    for (int i = 0; i < npx; ++i) {
        if (std::fabs(rb0[i] - 0.1f) > 1e-6f) {
            layer0_ok = false;
            break;
        }
    }

    if (!layer0_ok) {
        std::printf("[layer 0 corrupted — bug reproduced] ");
    } else {
        std::printf("[layer 0 preserved — driver serialised] ");
    }
    // Always passes — this is informational about whether the race manifests.

    SDL_ReleaseGPUFence(device, inflight);
    SDL_ReleaseGPUTransferBuffer(device, dl_tbuf);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTexture(device, tex);
}

// =========================================================================
// Test 3: Multiple sequential uploads with shared tbuf, texture in-flight.
// Simulates the real dirty loop: upload layers 0 and 1 back-to-back while
// the texture is still referenced. Validates that the fix (cycle=true tbuf,
// cycle=false tex) produces correct results for all layers.
// =========================================================================
static void test_multi_upload_while_inflight()
{
    const int W = 64, H = 64;
    const int LAYERS = 4;
    const int npx = W * H;

    SDL_GPUTexture* tex = create_array_texture(W, H, LAYERS);

    SDL_GPUTransferBufferCreateInfo tbci = {};
    tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbci);
    ASSERT(tbuf != nullptr);

    // Initial upload
    for (int layer = 0; layer < LAYERS; ++layer) {
        float val = 0.1f * (layer + 1);
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), layer, tbuf, true, false);
    }
    SDL_WaitForGPUIdle(device);

    // Start in-flight read
    SDL_GPUTransferBufferCreateInfo dl_tbci = {};
    dl_tbci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    dl_tbci.size = static_cast<Uint32>(npx * sizeof(float));
    SDL_GPUTransferBuffer* dl_tbuf = SDL_CreateGPUTransferBuffer(device, &dl_tbci);
    SDL_GPUFence* inflight = start_inflight_read(tex, W, H, dl_tbuf);

    // Upload layers 0 and 1 back-to-back (the fix: cycle=true tbuf, cycle=false tex)
    for (int layer = 0; layer < 2; ++layer) {
        float val = 0.5f + 0.1f * layer; // 0.5, 0.6
        std::vector<float> data(npx, val);
        upload_layer(tex, W, H, data.data(), layer, tbuf, true, false);
    }

    SDL_WaitForGPUFences(device, true, &inflight, 1);
    SDL_WaitForGPUIdle(device);

    // Verify all layers
    auto rb0 = download_layer(tex, W, H, 0);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb0[i], 0.5f, 1e-6f);

    auto rb1 = download_layer(tex, W, H, 1);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb1[i], 0.6f, 1e-6f);

    // Layers 2,3 should be untouched (0.3, 0.4 from initial upload)
    auto rb2 = download_layer(tex, W, H, 2);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb2[i], 0.3f, 1e-6f);

    auto rb3 = download_layer(tex, W, H, 3);
    for (int i = 0; i < npx; ++i)
        ASSERT_NEAR(rb3[i], 0.4f, 1e-6f);

    SDL_ReleaseGPUFence(device, inflight);
    SDL_ReleaseGPUTransferBuffer(device, dl_tbuf);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTexture(device, tex);
}

int main()
{
    std::printf("test_gpu_alpha_upload:\n");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("  SKIP: SDL_Init failed: %s\n", SDL_GetError());
        return 0;
    }

    device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_MSL | SDL_GPU_SHADERFORMAT_DXIL,
        true, nullptr);
    if (!device) {
        std::printf("  SKIP: No GPU device available: %s\n", SDL_GetError());
        SDL_Quit();
        return 0;
    }

    std::printf("  GPU driver: %s\n", SDL_GetGPUDeviceDriver(device));

    RUN_TEST(test_fix_shared_tbuf_cycle_true_tex_cycle_false);
    RUN_TEST(test_bug_shared_tbuf_cycle_false_tex_cycle_true);
    RUN_TEST(test_multi_upload_while_inflight);

    std::printf("\n  %d/%d tests passed.\n", tests_passed, tests_run);

    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return (tests_passed == tests_run) ? 0 : 1;
}
