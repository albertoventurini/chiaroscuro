#pragma once

#if HAS_PREVIEW

#include "preview_state.h"
#include <SDL3/SDL.h>

namespace raw_mono {

// UV uniform data matching the shader std140 layout.
// mat2 columns are each padded to vec4 (16 bytes) in std140.
struct UVParams {
    float uv_offset[2];  // offset 0
    float _pad0[2];       // offset 8  (align mat2 to 16)
    float col0[4];        // offset 16 (mat2 column 0: xy used, zw padding)
    float col1[4];        // offset 32 (mat2 column 1: xy used, zw padding)
};
static_assert(sizeof(UVParams) == 48, "UVParams must match std140 layout");

// Zone highlight uniform data matching the fragment shader's ZoneHighlight block.
struct ZoneHighlightParams {
    float zone_lo;
    float zone_hi;
    float enabled;
    float _pad;
};
static_assert(sizeof(ZoneHighlightParams) == 16, "ZoneHighlightParams must be 16 bytes");

// GPU resource bundle for the preview window.
struct PreviewGPU {
    SDL_GPUDevice* device = nullptr;
    SDL_GPUGraphicsPipeline* pipeline = nullptr;
    SDL_GPUTexture* texture = nullptr;        // full-res
    SDL_GPUTexture* small_texture = nullptr;  // quarter-res
    SDL_GPUTransferBuffer* reup_tbuf = nullptr;
    SDL_GPUTransferBuffer* small_tbuf = nullptr;
    SDL_GPUBuffer* vertex_buffer = nullptr;
    SDL_GPUSampler* sampler = nullptr;
    SDL_GPUTextureFormat swapchain_format = {};

    int full_w = 0, full_h = 0;
    int quarter_w = 0, quarter_h = 0;
    size_t tex_bytes = 0;
    size_t small_tex_bytes = 0;
};

// Compute UV transform uniforms from view state.
UVParams compute_uv(const ViewState& v);

// Create a GPU shader from SPIRV bytecode.
SDL_GPUShader* create_shader(SDL_GPUDevice* device, SDL_GPUShaderStage stage,
                             const uint8_t* code, size_t code_size,
                             int num_samplers, int num_uniform_buffers);

// Initialise all GPU resources (device, pipeline, textures, buffers, sampler).
// Claims the window for the GPU device.  Returns false on failure.
bool init_gpu(PreviewGPU& gpu, SDL_Window* window, const MonoImage& scene);

// Upload pixel data to the full-res or quarter-res texture.
void upload_texture(PreviewGPU& gpu, const float* data, bool small);

// Release all GPU resources and destroy the device.
void cleanup_gpu(PreviewGPU& gpu, SDL_Window* window);

} // namespace raw_mono

#endif // HAS_PREVIEW
