// Fine Details and Local Contrast on the GPU must match the CPU's Fourier
// filter, at every tone.  Runs the shaders and dispatch code of the app.

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "preview_gpu.h"
#include "pyramid.h"
#include "raw_mono/display_effects.h"
#include "raw_mono/fourier_local_laplacian.h"
#include "raw_mono/zones.h"

using namespace raw_mono;

static PreviewGPU gpu;

static std::vector<float> download(SDL_GPUTexture* tex, int w, int h)
{
    SDL_GPUTransferBufferCreateInfo info = {};
    info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    info.size = static_cast<Uint32>(w * h * sizeof(float));
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(gpu.device, &info);
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureRegion src = {};
    src.texture = tex;
    src.w = w; src.h = h; src.d = 1;
    SDL_GPUTextureTransferInfo dst = {};
    dst.transfer_buffer = tb;
    dst.pixels_per_row = w;
    dst.rows_per_layer = h;
    SDL_DownloadFromGPUTexture(cp, &src, &dst);
    SDL_EndGPUCopyPass(cp);
    SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    SDL_WaitForGPUFences(gpu.device, true, &fence, 1);
    SDL_ReleaseGPUFence(gpu.device, fence);
    std::vector<float> out(static_cast<size_t>(w) * h);
    std::memcpy(out.data(), SDL_MapGPUTransferBuffer(gpu.device, tb, false), info.size);
    SDL_UnmapGPUTransferBuffer(gpu.device, tb);
    SDL_ReleaseGPUTransferBuffer(gpu.device, tb);
    return out;
}

int main()
{
    assert(SDL_Init(SDL_INIT_VIDEO));
    SDL_Window* window = SDL_CreateWindow("test", 64, 64, SDL_WINDOW_HIDDEN);
    assert(window);

    // Black to white, with texture at several scales and hard edges.
    const int w = 512, h = 384;
    MonoImage in;
    in.width = w; in.height = h; in.white_level = 1.0f;
    in.data.resize(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float zone = 10.0f * x / (w - 1);
            zone += 0.4f * std::sin(0.6f * x) * std::sin(0.5f * y)
                  + 0.6f * std::sin(0.09f * x + 0.11f * y);
            if ((x / 64 + y / 64) % 3 == 0) zone = 10.0f - zone;
            in.data[y * w + x] = linear_from_zone(zone);
        }
    assert(init_gpu(gpu, window, in));
    upload_texture(gpu, in.data.data(), false);
    ensure_clarity_textures(gpu);  // makes toned_texture

    FineDetailsParams fine;
    fine.global = 0.2f; fine.shadows = 0.3f; fine.darks = 0.8f;
    fine.lights = -0.5f; fine.highlights = 0.4f;
    LocalContrastParams contrast;
    contrast.global = 0.3f; contrast.darks = 0.5f; contrast.highlights = -0.4f;

    ZonedAlpha a, b;
    a.global = fine.global;
    b.global = contrast.global;
    for (int z = 0; z < 4; ++z) { a.zones[z] = fine[z]; b.zones[z] = contrast[z]; }
    const int K = 6;
    std::vector<float> c_k, omega_k;
    compute_fourier_coefficients(ZONED_SIGMA_R, 1.0f, K, c_k, omega_k);

    // Twice: the second time in place, as the app does.
    MonoImage cpu = in;
    SDL_GPUTexture* src = gpu.texture;
    for (int pass = 0; pass < 2; ++pass) {
        apply_fine_details_and_local_contrast(cpu, fine, contrast, 2);
        dispatch_fourier_llf(gpu, src, gpu.toned_texture, w, h,
                             a, 1, 3, b, 3, auto_levels(w, h),
                             c_k.data(), omega_k.data(), K);
        src = gpu.toned_texture;
        const auto out = download(gpu.toned_texture, w, h);
        float worst = 0.0f, moved = 0.0f;
        for (int i = 0; i < w * h; ++i) {
            const float z = zone_from_linear(out[i]);
            worst = std::max(worst, std::fabs(z - zone_from_linear(cpu.data[i])));
            moved = std::max(moved, std::fabs(z - zone_from_linear(in.data[i])));
        }
        std::printf("  pass %d: largest CPU/GPU difference %.4f zones, "
                    "largest change %.2f zones\n", pass, worst, moved);
        assert(moved > 0.5f);
        assert(worst < 0.05f);  // about one 8-bit step
    }

    cleanup_gpu(gpu, window);
    SDL_DestroyWindow(window);
    SDL_Quit();
    std::printf("PASS\n");
}
