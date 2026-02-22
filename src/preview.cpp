#include "raw_mono/preview.h"
#include "display_processing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#if HAS_PREVIEW

#include <SDL3/SDL.h>
#include "preview_shaders.h"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_impl_sdlgpu3.h"

namespace raw_mono {

// Zoom/pan view state
struct ViewState {
    float zoom;       // image pixels per screen pixel
    float pan_x;      // display-space x coord of viewport centre
    float pan_y;      // display-space y coord of viewport centre
    float fit_zoom;   // zoom that fits entire image in window
    int   win_w;
    int   win_h;
    int   img_w;      // raw texture width (unrotated)
    int   img_h;      // raw texture height (unrotated)
    int   orientation = 1;

    // Display dimensions (after EXIF rotation)
    int display_w() const { return (orientation == 6 || orientation == 8) ? img_h : img_w; }
    int display_h() const { return (orientation == 6 || orientation == 8) ? img_w : img_h; }

    void compute_fit() {
        fit_zoom = std::min(static_cast<float>(win_w) / display_w(),
                            static_cast<float>(win_h) / display_h());
    }

    void reset() {
        compute_fit();
        zoom = fit_zoom;
        pan_x = display_w() * 0.5f;
        pan_y = display_h() * 0.5f;
    }

    void zoom_at(float mx, float my, float factor) {
        float disp_x = pan_x + (mx - win_w * 0.5f) / zoom;
        float disp_y = pan_y + (my - win_h * 0.5f) / zoom;
        zoom *= factor;
        zoom = std::clamp(zoom, fit_zoom, fit_zoom * 8.0f);
        pan_x = disp_x - (mx - win_w * 0.5f) / zoom;
        pan_y = disp_y - (my - win_h * 0.5f) / zoom;
        clamp_pan();
    }

    void pan(float dx, float dy) {
        pan_x -= dx / zoom;
        pan_y -= dy / zoom;
        clamp_pan();
    }

    void clamp_pan() {
        float half_vw = win_w * 0.5f / zoom;
        float half_vh = win_h * 0.5f / zoom;
        float lo_x = half_vw, hi_x = display_w() - half_vw;
        float lo_y = half_vh, hi_y = display_h() - half_vh;
        pan_x = (lo_x <= hi_x) ? std::clamp(pan_x, lo_x, hi_x) : display_w() * 0.5f;
        pan_y = (lo_y <= hi_y) ? std::clamp(pan_y, lo_y, hi_y) : display_h() * 0.5f;
    }
};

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

static UVParams compute_uv(const ViewState& v) {
    UVParams p = {};

    // Viewport extent in display-space normalised coords [0,1].
    // At fit zoom these are both 1.0 (entire image visible).
    float vw = static_cast<float>(v.win_w) / (v.zoom * v.display_w());
    float vh = static_cast<float>(v.win_h) / (v.zoom * v.display_h());

    // Pan centre in display-space normalised coords
    float cx = v.pan_x / v.display_w();
    float cy = v.pan_y / v.display_h();

    // Map display-normalised coords to texture UV based on EXIF orientation.
    // display_uv = (cx, cy) + (base_uv - 0.5) * (vw, vh)
    // Then rotate display_uv → texture_uv per orientation.
    // mat2 is col-major: col0 = (m00, m10), col1 = (m01, m11)
    switch (v.orientation) {
    default:
    case 1: // Normal: tex = display
        p.col0[0] = vw;   p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = vh;
        p.uv_offset[0] = cx - vw * 0.5f;
        p.uv_offset[1] = cy - vh * 0.5f;
        break;

    case 3: // 180°: tex = 1 - display
        p.col0[0] = -vw;  p.col0[1] = 0.0f;
        p.col1[0] = 0.0f; p.col1[1] = -vh;
        p.uv_offset[0] = 1.0f - cx + vw * 0.5f;
        p.uv_offset[1] = 1.0f - cy + vh * 0.5f;
        break;

    case 6: // 90° CW: tex_u = display_y, tex_v = 1 - display_x
        p.col0[0] = 0.0f;  p.col0[1] = -vw;
        p.col1[0] = vh;    p.col1[1] = 0.0f;
        p.uv_offset[0] = cy - vh * 0.5f;
        p.uv_offset[1] = 1.0f - cx + vw * 0.5f;
        break;

    case 8: // 90° CCW: tex_u = 1 - display_y, tex_v = display_x
        p.col0[0] = 0.0f;  p.col0[1] = vw;
        p.col1[0] = -vh;   p.col1[1] = 0.0f;
        p.uv_offset[0] = 1.0f - cy + vh * 0.5f;
        p.uv_offset[1] = cx - vw * 0.5f;
        break;
    }

    return p;
}

static SDL_GPUShader* create_shader(SDL_GPUDevice* device,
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

bool show_preview(const MonoImage& img, const char* title, int orientation)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }

    // Create GPU device (prefer Vulkan for SPIRV)
    SDL_GPUDevice* device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return false;
    }

    // Determine initial window size: 80% of display, using display dimensions
    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? img.height : img.width;
    int disp_h = rotated ? img.width  : img.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create shaders
    SDL_GPUShader* vert_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);  // 0 samplers, 1 uniform buffer (Params)
    SDL_GPUShader* frag_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        1, 1);  // 1 sampler, 1 uniform buffer (ZoneHighlight)
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(device, frag_shader);
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create graphics pipeline
    SDL_GPUVertexBufferDescription vbuf_desc = {};
    vbuf_desc.slot = 0;
    vbuf_desc.pitch = sizeof(float) * 2;  // vec2 per vertex
    vbuf_desc.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;

    SDL_GPUVertexAttribute vattr = {};
    vattr.location = 0;
    vattr.buffer_slot = 0;
    vattr.format = SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2;
    vattr.offset = 0;

    SDL_GPUColorTargetDescription ct_desc = {};
    ct_desc.format = SDL_GetGPUSwapchainTextureFormat(device, window);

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

    SDL_GPUGraphicsPipeline* pipeline =
        SDL_CreateGPUGraphicsPipeline(device, &pipe_info);
    SDL_ReleaseGPUShader(device, vert_shader);
    SDL_ReleaseGPUShader(device, frag_shader);

    if (!pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Create image texture (R32_FLOAT)
    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = img.width;
    tex_info.height = img.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &tex_info);
    if (!texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return false;
    }

    // Upload image data via transfer buffer
    size_t tex_bytes = static_cast<size_t>(img.width) * img.height * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(tex_bytes);
    SDL_GPUTransferBuffer* tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);

    void* mapped = SDL_MapGPUTransferBuffer(device, tbuf, false);
    std::memcpy(mapped, img.data.data(), tex_bytes);
    SDL_UnmapGPUTransferBuffer(device, tbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* copy_pass = SDL_BeginGPUCopyPass(upload_cmd);

    SDL_GPUTextureTransferInfo src = {};
    src.transfer_buffer = tbuf;
    src.pixels_per_row = img.width;
    src.rows_per_layer = img.height;

    SDL_GPUTextureRegion dst = {};
    dst.texture = texture;
    dst.w = img.width;
    dst.h = img.height;
    dst.d = 1;

    SDL_UploadToGPUTexture(copy_pass, &src, &dst, false);
    SDL_EndGPUCopyPass(copy_pass);

    // Also upload vertex buffer in same command buffer
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    SDL_GPUBuffer* vertex_buffer = SDL_CreateGPUBuffer(device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(device, vtbuf);

    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);

    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(device, tbuf);
    SDL_ReleaseGPUTransferBuffer(device, vtbuf);

    // Create sampler (linear filtering, clamp to border)
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &samp_info);

    // Initialise view state
    ViewState view;
    view.img_w = img.width;
    view.img_h = img.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.reset();

    // Event loop
    bool running = true;
    bool dragging = false;

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                    running = false;
                else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                    view.reset();
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                view.win_w = ev.window.data1;
                view.win_h = ev.window.data2;
                view.compute_fit();
                view.zoom = std::max(view.zoom, view.fit_zoom);
                view.clamp_pan();
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                    view.zoom_at(mx, my, factor);
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    dragging = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    dragging = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if (dragging)
                    view.pan(ev.motion.xrel, ev.motion.yrel);
                break;
            }
        }

        // Render frame
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // Begin render pass
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(pass, pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_bind = {};
        ts_bind.texture = texture;
        ts_bind.sampler = sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, &ts_bind, 1);

        ZoneHighlightParams zh = {};
        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);
        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    // Cleanup
    SDL_ReleaseGPUSampler(device, sampler);
    SDL_ReleaseGPUBuffer(device, vertex_buffer);
    SDL_ReleaseGPUTexture(device, texture);
    SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return true;
}

static void enforce_zone_monotonicity(float zones[11], int changed) {
    constexpr float gap = 0.005f;
    zones[changed] = std::clamp(zones[changed],
                                 changed * gap,
                                 1.0f - (10 - changed) * gap);
    for (int i = changed - 1; i >= 1; --i) {
        float ceil = zones[i + 1] - gap;
        if (zones[i] > ceil) zones[i] = std::max(0.0f, ceil);
    }
    for (int i = changed + 1; i <= 9; ++i) {
        float floor = zones[i - 1] + gap;
        if (zones[i] < floor) zones[i] = std::min(1.0f, floor);
    }
}

float show_preview_interactive(const MonoImage& scene,
                               DisplayParams& dp,
                               const char* title,
                               int orientation)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "Preview: SDL_Init failed: %s\n", SDL_GetError());
        return 0.0f;
    }

    SDL_GPUDevice* device = SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, false, nullptr);
    if (!device) {
        std::fprintf(stderr, "Preview: SDL_CreateGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_Quit();
        return 0.0f;
    }

    bool rotated = (orientation == 6 || orientation == 8);
    int disp_w = rotated ? scene.height : scene.width;
    int disp_h = rotated ? scene.width  : scene.height;

    SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(display);
    int init_w = disp_w, init_h = disp_h;
    if (dm) {
        int max_w = static_cast<int>(dm->w * 0.8f);
        int max_h = static_cast<int>(dm->h * 0.8f);
        if (init_w > max_w || init_h > max_h) {
            float scale = std::min(static_cast<float>(max_w) / init_w,
                                   static_cast<float>(max_h) / init_h);
            init_w = static_cast<int>(init_w * scale);
            init_h = static_cast<int>(init_h * scale);
        }
    }

    SDL_Window* window = SDL_CreateWindow(
        title ? title : "raw-mono preview",
        init_w, init_h,
        SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "Preview: SDL_CreateWindow failed: %s\n",
                     SDL_GetError());
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    if (!SDL_ClaimWindowForGPUDevice(device, window)) {
        std::fprintf(stderr, "Preview: SDL_ClaimWindowForGPUDevice failed: %s\n",
                     SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- ImGui init ---
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini
    ImGui::StyleColorsDark();

    ImGui_ImplSDL3_InitForSDLGPU(window);
    ImGui_ImplSDLGPU3_InitInfo gpu_init = {};
    gpu_init.Device = device;
    gpu_init.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(device, window);
    ImGui_ImplSDLGPU3_Init(&gpu_init);

    // --- Create shaders and pipeline (same as show_preview) ---
    SDL_GPUShader* vert_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_VERTEX,
        preview_vert_spv, preview_vert_spv_len,
        0, 1);
    SDL_GPUShader* frag_shader = create_shader(
        device, SDL_GPU_SHADERSTAGE_FRAGMENT,
        preview_frag_spv, preview_frag_spv_len,
        1, 1);  // 1 sampler, 1 uniform buffer (ZoneHighlight)
    if (!vert_shader || !frag_shader) {
        std::fprintf(stderr, "Preview: shader creation failed: %s\n",
                     SDL_GetError());
        if (vert_shader) SDL_ReleaseGPUShader(device, vert_shader);
        if (frag_shader) SDL_ReleaseGPUShader(device, frag_shader);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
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
    ct_desc.format = SDL_GetGPUSwapchainTextureFormat(device, window);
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

    SDL_GPUGraphicsPipeline* pipeline =
        SDL_CreateGPUGraphicsPipeline(device, &pipe_info);
    SDL_ReleaseGPUShader(device, vert_shader);
    SDL_ReleaseGPUShader(device, frag_shader);

    if (!pipeline) {
        std::fprintf(stderr, "Preview: pipeline creation failed: %s\n",
                     SDL_GetError());
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Create texture ---
    SDL_GPUTextureCreateInfo tex_info = {};
    tex_info.type = SDL_GPU_TEXTURETYPE_2D;
    tex_info.format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;
    tex_info.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    tex_info.width = scene.width;
    tex_info.height = scene.height;
    tex_info.layer_count_or_depth = 1;
    tex_info.num_levels = 1;

    SDL_GPUTexture* texture = SDL_CreateGPUTexture(device, &tex_info);
    if (!texture) {
        std::fprintf(stderr, "Preview: texture creation failed: %s\n",
                     SDL_GetError());
        SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
        ImGui_ImplSDLGPU3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        SDL_ReleaseWindowFromGPUDevice(device, window);
        SDL_DestroyWindow(window);
        SDL_DestroyGPUDevice(device);
        SDL_Quit();
        return 0.0f;
    }

    // --- Persistent transfer buffer for re-upload on slider change ---
    size_t tex_bytes = static_cast<size_t>(scene.width) * scene.height * sizeof(float);
    SDL_GPUTransferBufferCreateInfo tbuf_info = {};
    tbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tbuf_info.size = static_cast<Uint32>(tex_bytes);
    SDL_GPUTransferBuffer* reup_tbuf = SDL_CreateGPUTransferBuffer(device, &tbuf_info);

    // --- Upload vertex buffer ---
    static constexpr float quad_verts[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    SDL_GPUBufferCreateInfo vbuf_create = {};
    vbuf_create.usage = SDL_GPU_BUFFERUSAGE_VERTEX;
    vbuf_create.size = sizeof(quad_verts);
    SDL_GPUBuffer* vertex_buffer = SDL_CreateGPUBuffer(device, &vbuf_create);

    SDL_GPUTransferBufferCreateInfo vtbuf_info = {};
    vtbuf_info.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    vtbuf_info.size = sizeof(quad_verts);
    SDL_GPUTransferBuffer* vtbuf = SDL_CreateGPUTransferBuffer(device, &vtbuf_info);

    void* vmapped = SDL_MapGPUTransferBuffer(device, vtbuf, false);
    std::memcpy(vmapped, quad_verts, sizeof(quad_verts));
    SDL_UnmapGPUTransferBuffer(device, vtbuf);

    SDL_GPUCommandBuffer* upload_cmd = SDL_AcquireGPUCommandBuffer(device);
    SDL_GPUCopyPass* vcopy = SDL_BeginGPUCopyPass(upload_cmd);
    SDL_GPUTransferBufferLocation vt_src = {};
    vt_src.transfer_buffer = vtbuf;
    SDL_GPUBufferRegion vb_dst = {};
    vb_dst.buffer = vertex_buffer;
    vb_dst.size = sizeof(quad_verts);
    SDL_UploadToGPUBuffer(vcopy, &vt_src, &vb_dst, false);
    SDL_EndGPUCopyPass(vcopy);
    SDL_SubmitGPUCommandBuffer(upload_cmd);
    SDL_ReleaseGPUTransferBuffer(device, vtbuf);

    // --- Sampler ---
    SDL_GPUSamplerCreateInfo samp_info = {};
    samp_info.min_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.mag_filter = SDL_GPU_FILTER_LINEAR;
    samp_info.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    samp_info.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    SDL_GPUSampler* sampler = SDL_CreateGPUSampler(device, &samp_info);

    // --- View state ---
    ViewState view;
    view.img_w = scene.width;
    view.img_h = scene.height;
    view.orientation = orientation;
    view.win_w = init_w;
    view.win_h = init_h;
    view.reset();

    // --- Interactive state ---
    float ev_slider  = 0.0f;
    bool  dirty      = true;
    bool  zone_highlight_enabled = false;
    int   hovered_zone = -1;
    MonoImage working;

    // Zone system working copy
    float zone_values[11];
    float original_zones[11];
    std::memcpy(zone_values, dp.curve.zones, sizeof(zone_values));
    std::memcpy(original_zones, dp.curve.zones, sizeof(original_zones));

    bool running = true;
    bool dragging = false;

    while (running) {
        // 1. Reprocess if dirty
        if (dirty) {
            working = scene;  // reset to scene-referred
            apply_display_chain(working, dp, ev_slider);

            void* mapped = SDL_MapGPUTransferBuffer(device, reup_tbuf, false);
            std::memcpy(mapped, working.data.data(), tex_bytes);
            SDL_UnmapGPUTransferBuffer(device, reup_tbuf);

            SDL_GPUCommandBuffer* copy_cmd = SDL_AcquireGPUCommandBuffer(device);
            SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(copy_cmd);

            SDL_GPUTextureTransferInfo tsrc = {};
            tsrc.transfer_buffer = reup_tbuf;
            tsrc.pixels_per_row = scene.width;
            tsrc.rows_per_layer = scene.height;

            SDL_GPUTextureRegion tdst = {};
            tdst.texture = texture;
            tdst.w = scene.width;
            tdst.h = scene.height;
            tdst.d = 1;

            SDL_UploadToGPUTexture(cp, &tsrc, &tdst, true);
            SDL_EndGPUCopyPass(cp);
            SDL_SubmitGPUCommandBuffer(copy_cmd);

            dirty = false;
        }

        // 2. Poll events
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);

            switch (ev.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;

            case SDL_EVENT_KEY_DOWN:
                if (!io.WantCaptureKeyboard) {
                    if (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)
                        running = false;
                    else if (ev.key.key == SDLK_0 || ev.key.key == SDLK_HOME)
                        view.reset();
                }
                break;

            case SDL_EVENT_WINDOW_RESIZED:
                view.win_w = ev.window.data1;
                view.win_h = ev.window.data2;
                view.compute_fit();
                view.zoom = std::max(view.zoom, view.fit_zoom);
                view.clamp_pan();
                break;

            case SDL_EVENT_MOUSE_WHEEL:
                if (!io.WantCaptureMouse) {
                    float mx, my;
                    SDL_GetMouseState(&mx, &my);
                    float factor = (ev.wheel.y > 0) ? 1.15f : (1.0f / 1.15f);
                    view.zoom_at(mx, my, factor);
                }
                break;

            case SDL_EVENT_MOUSE_BUTTON_DOWN:
                if (!io.WantCaptureMouse && ev.button.button == SDL_BUTTON_LEFT)
                    dragging = true;
                break;

            case SDL_EVENT_MOUSE_BUTTON_UP:
                if (ev.button.button == SDL_BUTTON_LEFT)
                    dragging = false;
                break;

            case SDL_EVENT_MOUSE_MOTION:
                if (dragging && !io.WantCaptureMouse)
                    view.pan(ev.motion.xrel, ev.motion.yrel);
                break;
            }
        }

        // 3. Build ImGui frame
        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        // Zone System panel: top-left, semi-transparent, collapsed by default
        {
            ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowBgAlpha(0.75f);

            ImGui::Begin("Zone System", nullptr,
                         ImGuiWindowFlags_AlwaysAutoResize |
                         ImGuiWindowFlags_NoFocusOnAppearing);

            static const char* zone_labels[] = {
                "0", "I", "II", "III", "IV", "V",
                "VI", "VII", "VIII", "IX", "X"
            };

            ImGui::Checkbox("Highlight zones", &zone_highlight_enabled);

            hovered_zone = -1;

            if (ImGui::CollapsingHeader("Zones")) {
                // Zone 0 — fixed
                ImGui::Text("%-5s", zone_labels[0]);
                ImGui::SameLine(50.0f);
                ImGui::Text("%.3f (fixed)", zone_values[0]);
                if (zone_highlight_enabled && ImGui::IsItemHovered())
                    hovered_zone = 0;

                // Zones I–IX — editable
                for (int z = 1; z <= 9; ++z) {
                    ImGui::PushID(z);

                    ImGui::Text("%-5s", zone_labels[z]);
                    ImGui::SameLine(50.0f);

                    if (ImGui::Button("-", ImVec2(20.0f, 0.0f))) {
                        zone_values[z] -= 0.01f;
                        enforce_zone_monotonicity(zone_values, z);
                        std::memcpy(dp.curve.zones, zone_values, sizeof(zone_values));
                        dirty = true;
                    }
                    ImGui::SameLine();

                    ImGui::SetNextItemWidth(160.0f);
                    char label[16];
                    std::snprintf(label, sizeof(label), "##zone%d", z);
                    if (ImGui::SliderFloat(label, &zone_values[z], 0.0f, 1.0f, "%.3f")) {
                        enforce_zone_monotonicity(zone_values, z);
                        std::memcpy(dp.curve.zones, zone_values, sizeof(zone_values));
                        dirty = true;
                    }
                    if (zone_highlight_enabled && ImGui::IsItemHovered())
                        hovered_zone = z;
                    ImGui::SameLine();

                    if (ImGui::Button("+", ImVec2(20.0f, 0.0f))) {
                        zone_values[z] += 0.01f;
                        enforce_zone_monotonicity(zone_values, z);
                        std::memcpy(dp.curve.zones, zone_values, sizeof(zone_values));
                        dirty = true;
                    }

                    ImGui::PopID();
                }

                // Zone X — fixed
                ImGui::Text("%-5s", zone_labels[10]);
                ImGui::SameLine(50.0f);
                ImGui::Text("%.3f (fixed)", zone_values[10]);
                if (zone_highlight_enabled && ImGui::IsItemHovered())
                    hovered_zone = 10;

                // Reset button
                if (ImGui::Button("Reset Zones")) {
                    std::memcpy(zone_values, original_zones, sizeof(zone_values));
                    std::memcpy(dp.curve.zones, zone_values, sizeof(zone_values));
                    dirty = true;
                }
            }

            ImGui::End();
        }

        // Exposure panel: bottom-centre, semi-transparent
        {
            const float panel_w = 400.0f;
            const float panel_h = 0.0f;  // auto-size height
            ImGui::SetNextWindowPos(
                ImVec2(view.win_w * 0.5f, view.win_h - 10.0f),
                ImGuiCond_Always,
                ImVec2(0.5f, 1.0f));  // anchor bottom-centre
            ImGui::SetNextWindowSize(ImVec2(panel_w, panel_h), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.75f);

            ImGui::Begin("##exposure", nullptr,
                         ImGuiWindowFlags_NoTitleBar |
                         ImGuiWindowFlags_NoResize |
                         ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoScrollbar |
                         ImGuiWindowFlags_AlwaysAutoResize);

            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 60.0f);
            if (ImGui::SliderFloat("##ev", &ev_slider, -3.0f, 5.0f, "%+.2f EV"))
                dirty = true;

            ImGui::SameLine();
            if (ImGui::Button("Reset")) {
                ev_slider = 0.0f;
                dirty = true;
            }

            ImGui::End();
        }

        ImGui::Render();
        ImDrawData* draw_data = ImGui::GetDrawData();

        // 4. Acquire swapchain
        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device);
        if (!cmd) continue;

        SDL_GPUTexture* swapchain = nullptr;
        Uint32 sc_w, sc_h;
        if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, window,
                                                    &swapchain, &sc_w, &sc_h)) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!swapchain) {
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }

        // 5. PrepareDrawData BEFORE render pass
        ImGui_ImplSDLGPU3_PrepareDrawData(draw_data, cmd);

        // 6. Push uniforms
        UVParams uv = compute_uv(view);
        SDL_PushGPUVertexUniformData(cmd, 0, &uv, sizeof(uv));

        // 7. Render pass
        SDL_GPUColorTargetInfo ct = {};
        ct.texture = swapchain;
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.clear_color = {0.18f, 0.18f, 0.18f, 1.0f};

        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);

        // Draw image quad
        SDL_BindGPUGraphicsPipeline(pass, pipeline);

        SDL_GPUBufferBinding vb_bind = {};
        vb_bind.buffer = vertex_buffer;
        SDL_BindGPUVertexBuffers(pass, 0, &vb_bind, 1);

        SDL_GPUTextureSamplerBinding ts_bind = {};
        ts_bind.texture = texture;
        ts_bind.sampler = sampler;
        SDL_BindGPUFragmentSamplers(pass, 0, &ts_bind, 1);

        ZoneHighlightParams zh = {};
        if (zone_highlight_enabled && hovered_zone >= 0) {
            zh.zone_lo = zone_values[hovered_zone];
            zh.zone_hi = (hovered_zone < 10) ? zone_values[hovered_zone + 1] : 1.001f;
            zh.enabled = 1.0f;
        }
        SDL_PushGPUFragmentUniformData(cmd, 0, &zh, sizeof(zh));

        SDL_DrawGPUPrimitives(pass, 4, 1, 0, 0);

        // Draw ImGui overlay
        ImGui_ImplSDLGPU3_RenderDrawData(draw_data, cmd, pass, nullptr);

        SDL_EndGPURenderPass(pass);
        SDL_SubmitGPUCommandBuffer(cmd);
    }

    // --- Cleanup ---
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    SDL_ReleaseGPUTransferBuffer(device, reup_tbuf);
    SDL_ReleaseGPUSampler(device, sampler);
    SDL_ReleaseGPUBuffer(device, vertex_buffer);
    SDL_ReleaseGPUTexture(device, texture);
    SDL_ReleaseGPUGraphicsPipeline(device, pipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
    SDL_Quit();
    return ev_slider;
}

} // namespace raw_mono

#else // !HAS_PREVIEW

#include "display_processing.h"

namespace raw_mono {

bool show_preview(const MonoImage&, const char*, int)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return false;
}

float show_preview_interactive(const MonoImage&, DisplayParams&, const char*, int)
{
    std::fprintf(stderr, "Preview: not available (built without SDL3).\n");
    return 0.0f;
}

} // namespace raw_mono

#endif // HAS_PREVIEW
