#include "preview_state.h"

#if HAS_PREVIEW

#include <SDL3/SDL.h>
#include <cstdio>
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace raw_mono {

bool create_controls_window(ControlsWindow& cw, SDL_GPUDevice* device,
                            SDL_Window* main_window)
{
    cw.window = SDL_CreateWindow("Develop", 380, 700, SDL_WINDOW_RESIZABLE);
    if (!cw.window) {
        std::fprintf(stderr, "Controls: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, cw.window)) {
        std::fprintf(stderr, "Controls: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(cw.window);
        cw.window = nullptr;
        return false;
    }

    SDL_SetGPUSwapchainParameters(device, cw.window,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);

    // Save main context, create controls context
    ImGuiContext* main_ctx = ImGui::GetCurrentContext();

    cw.ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(cw.ctx);
    ImGuiIO& cio = ImGui::GetIO();
    cio.IniFilename = nullptr;
    ImGui::StyleColorsDark();

    // Copy style from main context
    ImGui::SetCurrentContext(main_ctx);
    ImGuiStyle main_style = ImGui::GetStyle();
    ImGui::SetCurrentContext(cw.ctx);
    ImGui::GetStyle() = main_style;

    ImGui_ImplSDL3_InitForSDLGPU(cw.window);
    ImGui_ImplSDLGPU3_InitInfo gpu_init = {};
    gpu_init.Device = device;
    gpu_init.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(device, cw.window);
    ImGui_ImplSDLGPU3_Init(&gpu_init);

    // Restore main context
    ImGui::SetCurrentContext(main_ctx);
    return true;
}

void destroy_controls_window(ControlsWindow& cw, SDL_GPUDevice* device)
{
    if (!cw.ctx) return;

    ImGuiContext* saved = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(cw.ctx);
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(cw.ctx);
    cw.ctx = nullptr;

    ImGui::SetCurrentContext(saved);

    SDL_ReleaseWindowFromGPUDevice(device, cw.window);
    SDL_DestroyWindow(cw.window);
    cw.window = nullptr;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
