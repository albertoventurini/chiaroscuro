#include "preview_gpu.h"

#if HAS_PREVIEW

#include "preview_shaders.h"

#include <cstdio>
#include <cstring>

namespace raw_mono {

UVParams compute_uv(const ViewState& v) {
    UVParams p = {};

    // Viewport extent in display-space normalised coords [0,1].
    float vw = static_cast<float>(v.win_w) / (v.zoom * v.display_w());
    float vh = static_cast<float>(v.win_h) / (v.zoom * v.display_h());

    // Pan centre in display-space normalised coords
    float cx = v.pan_x / v.display_w();
    float cy = v.pan_y / v.display_h();

    // Map display-normalised coords to texture UV based on EXIF orientation.
    // mat2 is col-major: col0 = (m00, m10), col1 = (m01, m11)
    switch (v.orientation) {
    default:
    case 1: // Normal: tex = display
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3: // 180: tex = 1 - display
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6: // 90 CW: tex_u = display_y, tex_v = 1 - display_x
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8: // 90 CCW: tex_u = 1 - display_y, tex_v = display_x
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

SDL_GPUShader* create_shader(SDL_GPUDevice* device,
                             SDL_GPUShaderStage stage,
                             const uint8_t* code, size_t code_size,
                             int num_samplers, int num_uniform_buffers)
{
    SDL_GPUShaderCreateInfo info = {};
    info.code = code;
    info.code_size = code_size;
    info.entrypoint = "main";
    info.format = SDL_GPU_SHADERFORMAT_SPIRV;
    info.stage = stage;
    info.num_samplers = num_samplers;
    info.num_uniform_buffers = num_uniform_buffers;
    return SDL_CreateGPUShader(device, &info);
}

bool init_gpu(PreviewGPU& gpu, SDL_Window* window, const MonoImage& scene) {
    gpu.device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!gpu.device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(gpu.device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(gpu.device);
        gpu.device = nullptr;
        return false;
    }

    SDL_SetGPUSwapchainParameters(gpu.device, window,
        SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_VSYNC);
    gpu.swapchain_format = SDL_GetGPUSwapchainTextureFormat(gpu.device, window);

    // --- Shaders + pipeline ---
    SDL_GPUShader* vert_shader = create_shader(
        gpu.device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);
    SDL_GPUShader* frag_shader = create_shader(
        gpu.device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        4, 3);  // 4 samplers (scene + LUT + alpha_array + prev_result), 3 UBOs
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(gpu.device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(gpu.device, frag_shader);
        cleanup_gpu(gpu, window);
        return false;
    }

    SDL_GPUVertexBufferDescription vbuf_desc = {};
    vbuf_desc.slot = 0;
    vbuf_desc.pitch = sizeof(float) * 2;
    vbuf_desc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vattr = {};
    vattr.location = 0;
    vattr.buffer_slot = 0;
    vattr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    vattr.offset = 0;

    SDL_GPUColorTargetDescription ct_desc = {};
    ct_desc.format = gpu.swapchain_format;
    // Enable blending so ImGui overlay composites correctly
    ct_desc.blend_state.enable_blend = true;
    ct_desc.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    ct_desc.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    ct_desc.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    ct_desc.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct_desc.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;

    SDL_GPUGraphicsPipelineCreateInfo pipe_info = {};
    pipe_info.vertex_shader = vert_shader;
    pipe_info.fragment_shader = frag_shader;
    pipe_info.vertex_input_state.vertex_buffer_descriptions = &vbuf_desc;
    pipe_info.vertex_input_state.num_vertex_buffers = 1;
    pipe_info.vertex_input_state.vertex_attributes = &vattr;
    pipe_info.vertex_input_state.num_vertex_attributes = 1;
    pipe_info.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLESTRIP;
    pipe_info.target_info.color_target_descriptions = &ct_desc;
    pipe_info.target_info.num_color_targets = 1;

    gpu.pipeline = SDL_CreateGPUGraphicsPipeline(gpu.device, &pipe_info);
    SDL_ReleaseGPUShader(gpu.device, vert_shader);
    SDL_ReleaseGPUShader(gpu.device, frag_shader);

    if (!gpu.pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        cleanup_gpu(gpu, window);
        return false;
    }

    // --- Full-res texture + transfer buffer ---
    gpu.full_w = scene.width;
    gpu.full_h = scene.height;
    gpu.tex_bytes = static_cast<size_t>(scene.width) * scene.height * sizeof(float);

    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = scene.width;
    tex_info.height = scene.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    gpu.texture = SDL_CreateGPUTexture(gpu.device, &tex_info);
    if (!gpu.texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        cleanup_gpu(gpu, window);
        return false;
    }

    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(gpu.tex_bytes);
    gpu.reup_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &tbuf_info);

    // --- Quarter-res texture + transfer buffer ---
    int half_w = (scene.width + 1) / 2;
    int half_h = (scene.height + 1) / 2;
    gpu.quarter_w = (half_w + 1) / 2;
    gpu.quarter_h = (half_h + 1) / 2;
    gpu.small_tex_bytes = static_cast<size_t>(gpu.quarter_w) * gpu.quarter_h * sizeof(float);

    SDL_GPUTextureCreateInfo small_tex_info = {};
    small_tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    small_tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    small_tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    small_tex_info.width = gpu.quarter_w;
    small_tex_info.height = gpu.quarter_h;
    small_tex_info.layer_count_or_depth = 1;
    small_tex_info.num_levels = 1;
    gpu.small_texture = SDL_CreateGPUTexture(gpu.device, &small_tex_info);

    SDL_GPUTransferBufferCreateInfo small_tbuf_info = {};
    small_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    small_tbuf_info.size = static_cast<Uint32>(gpu.small_tex_bytes);
    gpu.small_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &small_tbuf_info);

    // --- Vertex buffer ---
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    gpu.vertex_buffer = SDL_CreateGPUBuffer(gpu.device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(gpu.device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(gpu.device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(gpu.device, vtbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = gpu.vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);
    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(gpu.device, vtbuf);

    // --- Sampler ---
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    gpu.sampler = SDL_CreateGPUSampler(gpu.device, &samp_info);

    // --- LUT atlas texture (1024×5 R32F) + transfer buffer + sampler ---
    static constexpr int LUT_WIDTH = 1024;
    static constexpr int LUT_ROWS = 5;  // row 0 = global, rows 1–4 = per-mask
    SDL_GPUTextureCreateInfo lut_tex_info = {};
    lut_tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    lut_tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    lut_tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    lut_tex_info.width = LUT_WIDTH;
    lut_tex_info.height = LUT_ROWS;
    lut_tex_info.layer_count_or_depth = 1;
    lut_tex_info.num_levels = 1;
    gpu.lut_texture = SDL_CreateGPUTexture(gpu.device, &lut_tex_info);

    SDL_GPUTransferBufferCreateInfo lut_tbuf_info = {};
    lut_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    lut_tbuf_info.size = LUT_WIDTH * LUT_ROWS * sizeof(float);
    gpu.lut_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &lut_tbuf_info);

    // LUT sampler: linear filtering for smooth interpolation
    gpu.lut_sampler = SDL_CreateGPUSampler(gpu.device, &samp_info);

    // --- Alpha array texture (full-res, 4 layers, R32F) ---
    SDL_GPUTextureCreateInfo alpha_tex_info = {};
    alpha_tex_info.type = SDL_GPU_TEXTURETYPE_2D_ARRAY;
    alpha_tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    alpha_tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    alpha_tex_info.width = scene.width;
    alpha_tex_info.height = scene.height;
    alpha_tex_info.layer_count_or_depth = 4;
    alpha_tex_info.num_levels = 1;
    gpu.alpha_texture = SDL_CreateGPUTexture(gpu.device, &alpha_tex_info);

    SDL_GPUTransferBufferCreateInfo alpha_tbuf_info = {};
    alpha_tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    alpha_tbuf_info.size = static_cast<Uint32>(gpu.tex_bytes);  // one full-res layer
    gpu.alpha_tbuf = SDL_CreateGPUTransferBuffer(gpu.device, &alpha_tbuf_info);

    // Alpha sampler: nearest filtering (pixel-exact), clamp-to-edge
    SDL_GPUSamplerCreateInfo alpha_samp_info = {};
    alpha_samp_info.min_filter = SDL_GPU_FILTER_NEAREST;
    alpha_samp_info.mag_filter = SDL_GPU_FILTER_NEAREST;
    alpha_samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    alpha_samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    gpu.alpha_sampler = SDL_CreateGPUSampler(gpu.device, &alpha_samp_info);

    return true;
}

void upload_texture(PreviewGPU& gpu, const float* data, bool small) {
    SDL_GPUTransferBuffer* tbuf = small ? gpu.small_tbuf : gpu.reup_tbuf;
    SDL_GPUTexture* tex = small ? gpu.small_texture : gpu.texture;
    size_t bytes = small ? gpu.small_tex_bytes : gpu.tex_bytes;
    int w = small ? gpu.quarter_w : gpu.full_w;
    int h = small ? gpu.quarter_h : gpu.full_h;

    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, tbuf, false);
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = tbuf;
    tsrc.pixels_per_row = w;
    tsrc.rows_per_layer = h;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = tex;
    tdst.w = w;
    tdst.h = h;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void upload_lut_atlas(PreviewGPU& gpu, const float* data, int rows) {
    static constexpr int LUT_WIDTH = 1024;
    size_t bytes = static_cast<size_t>(LUT_WIDTH) * rows * sizeof(float);
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.lut_tbuf, false);
    std::memcpy(mapped, data, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.lut_tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = gpu.lut_tbuf;
    tsrc.pixels_per_row = LUT_WIDTH;
    tsrc.rows_per_layer = rows;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = gpu.lut_texture;
    tdst.w = LUT_WIDTH;
    tdst.h = rows;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void upload_alpha_layer(PreviewGPU& gpu, const float* alpha, int layer) {
    size_t bytes = gpu.tex_bytes;  // one full-res layer
    void* mapped = SDL_MapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf, false);
    std::memcpy(mapped, alpha, bytes);
    SDL_UnmapGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);

    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);

    SDL_GPUTextureTransferInfo tsrc = {};
    tsrc.transfer_buffer = gpu.alpha_tbuf;
    tsrc.pixels_per_row = gpu.full_w;
    tsrc.rows_per_layer = gpu.full_h;

    SDL_GPUTextureRegion tdst = {};
    tdst.texture = gpu.alpha_texture;
    tdst.layer = layer;
    tdst.w = gpu.full_w;
    tdst.h = gpu.full_h;
    tdst.d = 1;

    SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
    SDL_EndGPUCopyPass(cp);
    SDL_SubmitGPUCommandBuffer(cmd);
}

void ensure_intermediates(PreviewGPU& gpu, int w, int h) {
    if (gpu.intermediate_w == w && gpu.intermediate_h == h
        && gpu.intermediate[0] && gpu.intermediate[1])
        return;

    for (int i = 0; i < 2; ++i) {
        if (gpu.intermediate[i])
            SDL_ReleaseGPUTexture(gpu.device, gpu.intermediate[i]);
        SDL_GPUTextureCreateInfo info = {};
        info.type = SDL_GPU_TEXTURETYPE_2D;
        info.format = gpu.swapchain_format;
        info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
        info.width = w;
        info.height = h;
        info.layer_count_or_depth = 1;
        info.num_levels = 1;
        gpu.intermediate[i] = SDL_CreateGPUTexture(gpu.device, &info);
    }
    gpu.intermediate_w = w;
    gpu.intermediate_h = h;
}

void cleanup_gpu(PreviewGPU& gpu, SDL_Window* window) {
    if (!gpu.device) return;
    for (int i = 0; i < 2; ++i)
        if (gpu.intermediate[i]) SDL_ReleaseGPUTexture(gpu.device, gpu.intermediate[i]);
    if (gpu.alpha_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.alpha_tbuf);
    if (gpu.alpha_sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.alpha_sampler);
    if (gpu.alpha_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.alpha_texture);
    if (gpu.lut_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.lut_tbuf);
    if (gpu.lut_sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.lut_sampler);
    if (gpu.lut_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.lut_texture);
    if (gpu.small_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.small_tbuf);
    if (gpu.small_texture) SDL_ReleaseGPUTexture(gpu.device, gpu.small_texture);
    if (gpu.reup_tbuf) SDL_ReleaseGPUTransferBuffer(gpu.device, gpu.reup_tbuf);
    if (gpu.sampler) SDL_ReleaseGPUSampler(gpu.device, gpu.sampler);
    if (gpu.vertex_buffer) SDL_ReleaseGPUBuffer(gpu.device, gpu.vertex_buffer);
    if (gpu.texture) SDL_ReleaseGPUTexture(gpu.device, gpu.texture);
    if (gpu.pipeline) SDL_ReleaseGPUGraphicsPipeline(gpu.device, gpu.pipeline);
    if (window) SDL_ReleaseWindowFromGPUDevice(gpu.device, window);
    SDL_DestroyGPUDevice(gpu.device);
    gpu = {};
}

} // namespace raw_mono

#endif // HAS_PREVIEW
