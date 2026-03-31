#pragma once

#if HAS_PREVIEW

#include <SDL3/SDL.h>

namespace raw_mono {

static constexpr int GPU_PYRAMID_MAX_LEVELS = 12;

// A Gaussian or Laplacian pyramid stored as separate GPU textures per level.
// levels[0] = finest (full resolution), levels[num_levels] = coarsest.
struct GPUPyramid {
    SDL_GPUTexture* levels[GPU_PYRAMID_MAX_LEVELS + 1] = {};
    int widths[GPU_PYRAMID_MAX_LEVELS + 1] = {};
    int heights[GPU_PYRAMID_MAX_LEVELS + 1] = {};
    int num_levels = 0;
};

struct PreviewGPU;  // forward

// Create a pyramid of R32F textures with the given dimensions and level count.
// Level 0 = w×h, each subsequent level halved.
// If external_level0 is non-null, levels[0] is set to it (not allocated).
void create_gpu_pyramid(PreviewGPU& gpu, GPUPyramid& pyr,
                        int w, int h, int num_levels,
                        SDL_GPUTexture* external_level0 = nullptr);

// Release all textures in the pyramid (skips levels[0] if it was external).
void release_gpu_pyramid(PreviewGPU& gpu, GPUPyramid& pyr,
                         bool skip_level0 = false);

// Dispatch downsample chain: levels[0] → levels[1] → ... → levels[num_levels].
// levels[0] must already contain data.
void dispatch_pyramid_downsample_chain(PreviewGPU& gpu,
                                       SDL_GPUCommandBuffer* cmd,
                                       GPUPyramid& pyr);

// Dispatch a single upsample: coarse_tex (src_w × src_h) → dst_tex (dst_w × dst_h).
void dispatch_pyramid_upsample(PreviewGPU& gpu, SDL_GPUCommandBuffer* cmd,
                               SDL_GPUTexture* coarse_tex, int src_w, int src_h,
                               SDL_GPUTexture* dst_tex, int dst_w, int dst_h);

} // namespace raw_mono

#endif // HAS_PREVIEW
