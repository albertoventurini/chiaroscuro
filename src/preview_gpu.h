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

// Display chain uniform data for GPU-side tone mapping.
struct DisplayChainParams {
    float gain;        // 2^(base_ev + user_ev) / white_level
    float bypass;      // >0.5 = skip GPU chain (CPU-processed texture)
    float _pad[2];
};
static_assert(sizeof(DisplayChainParams) == 16, "DisplayChainParams must be 16 bytes");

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
    SDL_GPUTexture* lut_texture = nullptr;       // 1024x1 R32F tone curve LUT
    SDL_GPUTransferBuffer* lut_tbuf = nullptr;
    SDL_GPUSampler* lut_sampler = nullptr;       // linear filtering, clamp-to-edge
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

// Upload a 1D tone-curve LUT (1024x1 R32F) to the GPU.
void upload_lut_texture(PreviewGPU& gpu, const float* lut, int size);

// Release all GPU resources and destroy the device.
void cleanup_gpu(PreviewGPU& gpu, SDL_Window* window);

} // namespace raw_mono

#endif // HAS_PREVIEW
