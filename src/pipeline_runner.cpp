#include "pipeline_runner.h"
#include "cli_parser.h"
#include "sidecar.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/bayer_to_mono.h"

#include "raw_mono/demosaic_common.h"
#include "raw_mono/libraw_desat.h"
#include "bilinear_demosaic.h"
#include "colour_matrix.h"
#include "denoise_wavelet_gpu.h"
#include "jddcnn.h"
#include "jddcnn_weights.h"

#include "raw_mono/noise_profile.h"
#include "raw_mono/denoise.h"
#include "raw_mono/ca_correct.h"
#include "raw_mono/lens_correction.h"
#include "raw_mono/geometry.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/pixel_sharpen.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"
#include "raw_mono/jpeg_writer.h"
#include "raw_mono/auto_exposure.h"
#include "raw_mono/dehaze.h"
#include "raw_mono/adaptive_denoise_rgb.h"
#include "raw_mono/tiff_import.h"
#include "display_processing.h"
#include "edit_history.h"
#include "mask_composite.h"
#include "upstream.h"

// Build auto output path: replace extension with suffix + ext
std::string make_output_path(const char* input, const char* suffix,
                             const char* ext)
{
    std::string out(input);
    auto dot = out.rfind('.');
    if (dot != std::string::npos)
        out = out.substr(0, dot);
    out += suffix;
    out += ext;
    return out;
}

// Scale a MonoImage by a factor using area-averaging (box filter).
// Returns the image unchanged if scale >= 1.0.
static raw_mono::MonoImage scale_mono_image(raw_mono::MonoImage&& src, float scale)
{
    if (scale >= 1.0f) return std::move(src);
    int dst_w = std::max(1, static_cast<int>(src.width * scale + 0.5f));
    int dst_h = std::max(1, static_cast<int>(src.height * scale + 0.5f));
    raw_mono::MonoImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.white_level = src.white_level;
    dst.data.resize(static_cast<size_t>(dst_w) * dst_h);
    float inv_scale = 1.0f / scale;
    for (int dy = 0; dy < dst_h; ++dy) {
        float sy0 = dy * inv_scale;
        float sy1 = (dy + 1) * inv_scale;
        int iy0 = static_cast<int>(sy0);
        int iy1 = std::min(static_cast<int>(std::ceil(sy1)), src.height);
        for (int dx = 0; dx < dst_w; ++dx) {
            float sx0 = dx * inv_scale;
            float sx1 = (dx + 1) * inv_scale;
            int ix0 = static_cast<int>(sx0);
            int ix1 = std::min(static_cast<int>(std::ceil(sx1)), src.width);
            float sum = 0.0f, weight = 0.0f;
            for (int sy = iy0; sy < iy1; ++sy) {
                float wy = std::min(static_cast<float>(sy + 1), sy1) - std::max(static_cast<float>(sy), sy0);
                for (int sx = ix0; sx < ix1; ++sx) {
                    float wx = std::min(static_cast<float>(sx + 1), sx1) - std::max(static_cast<float>(sx), sx0);
                    float w = wx * wy;
                    sum += src.data[sy * src.width + sx] * w;
                    weight += w;
                }
            }
            dst.data[dy * dst_w + dx] = (weight > 0.0f) ? sum / weight : 0.0f;
        }
    }
    return dst;
}

// Scale an RgbImage by a factor using area-averaging (box filter).
static raw_mono::RgbImage scale_rgb_image(raw_mono::RgbImage&& src, float scale)
{
    if (scale >= 1.0f) return std::move(src);
    int dst_w = std::max(1, static_cast<int>(src.width * scale + 0.5f));
    int dst_h = std::max(1, static_cast<int>(src.height * scale + 0.5f));
    raw_mono::RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.data.resize(static_cast<size_t>(dst_w) * dst_h * 3);
    float inv_scale = 1.0f / scale;
    for (int dy = 0; dy < dst_h; ++dy) {
        float sy0 = dy * inv_scale;
        float sy1 = (dy + 1) * inv_scale;
        int iy0 = static_cast<int>(sy0);
        int iy1 = std::min(static_cast<int>(std::ceil(sy1)), src.height);
        for (int dx = 0; dx < dst_w; ++dx) {
            float sx0 = dx * inv_scale;
            float sx1 = (dx + 1) * inv_scale;
            int ix0 = static_cast<int>(sx0);
            int ix1 = std::min(static_cast<int>(std::ceil(sx1)), src.width);
            float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, weight = 0.0f;
            for (int sy = iy0; sy < iy1; ++sy) {
                float wy = std::min(static_cast<float>(sy + 1), sy1) - std::max(static_cast<float>(sy), sy0);
                for (int sx = ix0; sx < ix1; ++sx) {
                    float wx = std::min(static_cast<float>(sx + 1), sx1) - std::max(static_cast<float>(sx), sx0);
                    float w = wx * wy;
                    const float* p = &src.data[(sy * src.width + sx) * 3];
                    sum_r += p[0] * w;
                    sum_g += p[1] * w;
                    sum_b += p[2] * w;
                    weight += w;
                }
            }
            float* dp = &dst.data[(dy * dst_w + dx) * 3];
            float inv_w = (weight > 0.0f) ? 1.0f / weight : 0.0f;
            dp[0] = sum_r * inv_w;
            dp[1] = sum_g * inv_w;
            dp[2] = sum_b * inv_w;
        }
    }
    return dst;
}

// Rotate a MonoImage to display orientation based on EXIF Orientation tag.
// Returns the image unchanged for orientation 1 (normal).
static raw_mono::MonoImage rotate_to_orientation(raw_mono::MonoImage&& src,
                                                  int orientation)
{
    if (orientation <= 1 || orientation > 8)
        return std::move(src);

    const int W = src.width;
    const int H = src.height;
    const size_t N = static_cast<size_t>(W) * H;

    raw_mono::MonoImage dst;
    dst.white_level = src.white_level;

    // Orientations 5-8 swap width/height
    bool swaps = (orientation >= 5);
    dst.width  = swaps ? H : W;
    dst.height = swaps ? W : H;
    dst.data.resize(N);

    const int dW = dst.width;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int dr, dc;
            switch (orientation) {
            case 2: dr = r;          dc = W - 1 - c; break; // flip horizontal
            case 3: dr = H - 1 - r;  dc = W - 1 - c; break; // rotate 180
            case 4: dr = H - 1 - r;  dc = c;         break; // flip vertical
            case 5: dr = c;          dc = r;          break; // transpose
            case 6: dr = c;          dc = H - 1 - r;  break; // rotate 90 CW
            case 7: dr = W - 1 - c;  dc = H - 1 - r;  break; // transverse
            case 8: dr = W - 1 - c;  dc = r;          break; // rotate 90 CCW
            default: dr = r; dc = c; break;
            }
            dst.data[static_cast<size_t>(dr) * dW + dc] =
                src.data[static_cast<size_t>(r) * W + c];
        }
    }

    return dst;
}

// Check if any mask in the list has per-mask split tone.
static bool any_mask_has_split_tone(const raw_mono::MaskList& masks) {
    for (auto& m : masks.masks)
        if (m.enabled && !m.shapes.empty() && m.adjustments.split_tone.is_active())
            return true;
    return false;
}

// Crop an RGB image using normalised crop rect.
static raw_mono::RgbImage crop_rgb_image(const raw_mono::RgbImage& src,
                                          const raw_mono::CropRect& crop)
{
    if (crop.is_full()) return src;

    int x0 = std::clamp(static_cast<int>(crop.left   * src.width),  0, src.width);
    int y0 = std::clamp(static_cast<int>(crop.top    * src.height), 0, src.height);
    int x1 = std::clamp(static_cast<int>(crop.right  * src.width),  0, src.width);
    int y1 = std::clamp(static_cast<int>(crop.bottom * src.height), 0, src.height);

    int cw = std::max(x1 - x0, 1);
    int ch = std::max(y1 - y0, 1);

    raw_mono::RgbImage dst;
    dst.width = cw;
    dst.height = ch;
    dst.data.resize(static_cast<size_t>(cw) * ch * 3);

    for (int y = 0; y < ch; ++y) {
        const float* sr = src.data.data() + (static_cast<size_t>(y + y0) * src.width + x0) * 3;
        float* dr = dst.data.data() + static_cast<size_t>(y) * cw * 3;
        std::copy(sr, sr + cw * 3, dr);
    }
    return dst;
}

// Rotate an RGB image to display orientation.
static raw_mono::RgbImage rotate_rgb_to_orientation(raw_mono::RgbImage&& src,
                                                     int orientation)
{
    if (orientation <= 1 || orientation > 8)
        return std::move(src);

    const int W = src.width;
    const int H = src.height;

    raw_mono::RgbImage dst;
    bool swaps = (orientation >= 5);
    dst.width  = swaps ? H : W;
    dst.height = swaps ? W : H;
    dst.data.resize(static_cast<size_t>(dst.width) * dst.height * 3);

    const int dW = dst.width;
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int dr, dc;
            switch (orientation) {
            case 2: dr = r;          dc = W - 1 - c;  break;
            case 3: dr = H - 1 - r;  dc = W - 1 - c;  break;
            case 4: dr = H - 1 - r;  dc = c;          break;
            case 5: dr = c;          dc = r;           break;
            case 6: dr = c;          dc = H - 1 - r;   break;
            case 7: dr = W - 1 - c;  dc = H - 1 - r;   break;
            case 8: dr = W - 1 - c;  dc = r;           break;
            default: dr = r; dc = c; break;
            }
            size_t si = (static_cast<size_t>(r) * W + c) * 3;
            size_t di = (static_cast<size_t>(dr) * dW + dc) * 3;
            dst.data[di + 0] = src.data[si + 0];
            dst.data[di + 1] = src.data[si + 1];
            dst.data[di + 2] = src.data[si + 2];
        }
    }
    return dst;
}

// JPEG pipeline: display processing → JPEG
// Apply display chain (with optional masks), rotate to display orientation,
// and write JPEG. dp/masks are the final processing state. mono is consumed.
void write_jpeg_with_masks(raw_mono::MonoImage& mono,
                           raw_mono::DisplayParams& dp,
                           raw_mono::MaskList& masks,
                           const char* out_path,
                           const char* src_path,
                           int jpeg_quality,
                           int orientation,
                           float scale,
                           const UpstreamHooks* hooks)
{
    const raw_mono::Progress progress = hooks ? hooks->progress : raw_mono::Progress{};
    auto begin = [&](WorkStep s) { if (hooks && hooks->step) hooks->step(s); };

    begin(WorkStep::effects);
    // Per-mask split tone → use RGB compositing path
    if (masks.has_active_masks() && any_mask_has_split_tone(masks)) {
        auto rgb = raw_mono::apply_display_chain_masked_rgb(mono, dp, masks, progress);
        begin(WorkStep::write_file);
        if (!dp.user.crop.is_full())
            rgb = crop_rgb_image(rgb, dp.user.crop);
        rgb = rotate_rgb_to_orientation(std::move(rgb), orientation);
        if (scale < 1.0f)
            rgb = scale_rgb_image(std::move(rgb), scale);
        raw_mono::write_jpeg_rgb(out_path, rgb, jpeg_quality, progress);
        raw_mono::copy_exif_jpeg(src_path, out_path);
        return;
    }

    // Mono path (existing)
    if (masks.has_active_masks()) {
        raw_mono::MonoImage output;
        output.width = mono.width;
        output.height = mono.height;
        output.white_level = mono.white_level;
        output.data.resize(mono.data.size());
        raw_mono::apply_display_chain_masked(mono, output, dp, masks, nullptr, progress);
        mono = std::move(output);
    } else {
        raw_mono::apply_display_chain(mono, dp, nullptr, progress);
    }
    begin(WorkStep::write_file);
    if (!dp.user.crop.is_full())
        mono = raw_mono::crop_image(mono, dp.user.crop);
    mono = rotate_to_orientation(std::move(mono), orientation);
    if (scale < 1.0f)
        mono = scale_mono_image(std::move(mono), scale);
    const auto& st = dp.user.split_tone;
    raw_mono::write_jpeg(out_path, mono, jpeg_quality,
                         st.is_active() ? &st : nullptr, progress);
    raw_mono::copy_exif_jpeg(src_path, out_path);
}

// ─────────────────────────────────────────────────────────────────────────────
// render_mono(): the one place that turns the corrected source into the final
// mono image, from UserParams alone.
// ─────────────────────────────────────────────────────────────────────────────

void render_mono(ProcessedImage& pi, bool measure_noise,
                 const UpstreamHooks* extra)
{
    const raw_mono::UserParams& u = pi.display_params.user;

    // The same steps the preview runs (src/upstream.cpp), from scratch and
    // on the CPU.
    UpstreamState st;
    UpstreamHooks hooks;
    if (extra) hooks = *extra;
    hooks.log_timing = pi.opts.verbose;
    update_upstream(st, pi, u, /*interacting=*/false, hooks);
    pi.mono = std::move(st.scene);
    if (measure_noise) {
        if (hooks.step) hooks.step(WorkStep::measure_noise);
        pi.display_params.detail_noise =
            raw_mono::estimate_detail_noise(pi.mono, hooks.progress);
    }

    // Geometry after the sensor-space steps, as in the preview.
    if (!u.geometry.is_identity()) {
        if (hooks.step) hooks.step(WorkStep::geometry);
        auto t0 = std::chrono::steady_clock::now();
        raw_mono::apply_geometry(pi.mono, u.geometry, hooks.progress);
        if (pi.opts.verbose)
            std::printf("  [timing] %-22s %7.1f ms\n", "Geometry",
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// export_image(): unified export — re-apply filter, write JPEG or DNG.
// ─────────────────────────────────────────────────────────────────────────────

void export_image(ProcessedImage& pi,
                  raw_mono::MaskList& masks,
                  const char* out_path,
                  const char* src_path,
                  bool jpeg,
                  int jpeg_quality,
                  float scale,
                  raw_mono::ClipMode clip,
                  int output_bits,
                  const UpstreamHooks* hooks)
{
    render_mono(pi, jpeg && raw_mono::uses_detail_noise(pi.display_params.user, masks),
                hooks);

    const auto t_write = std::chrono::steady_clock::now();
    if (jpeg) {
        write_jpeg_with_masks(pi.mono, pi.display_params, masks, out_path,
                              src_path, jpeg_quality, pi.orientation(), scale, hooks);
    } else {
        if (!pi.display_params.user.crop.is_full())
            pi.mono = raw_mono::crop_image(pi.mono, pi.display_params.user.crop);
        raw_mono::RawImage img;
        img.make = pi.metadata.make;
        img.model = pi.metadata.model;
        img.timestamp = pi.metadata.timestamp;
        img.orientation = pi.metadata.orientation;
        float be = pi.baseline_exposure + pi.display_params.user.ev;
        raw_mono::write_dng(out_path, pi.mono, img, clip, output_bits, be);
        raw_mono::copy_exif(src_path, out_path);
    }
    if (pi.opts.verbose)
        std::printf("  [timing] %-22s %7.1f ms\n", jpeg ? "Display + JPEG write" : "DNG write",
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_write).count());
}

// Helper: rebuild MaskList from a sidecar snapshot.
static raw_mono::MaskList masks_from_snapshot(
    const raw_mono::EditSnapshot& snap)
{
    raw_mono::MaskList masks;
    for (auto& ms : snap.masks) {
        raw_mono::Mask m;
        m.name = ms.name;
        m.enabled = ms.enabled;
        m.inverted = ms.inverted;
        m.combine = ms.combine;
        m.shapes = ms.shapes;
        m.adjustments = ms.adjustments;
        m.blur = ms.blur;
        m.feathering = ms.feathering;
        m.alpha_dirty = true;
        masks.masks.push_back(std::move(m));
    }
    return masks;
}

// The edit to render: the sidecar's current state (if any) with the
// command-line edits on top.
static raw_mono::UserParams resolve_user_params(const Options& opts,
                                                const SidecarData& sidecar)
{
    const raw_mono::UserParams* saved = nullptr;
    if (sidecar.loaded && sidecar.history.current >= 0)
        saved = &sidecar.history.entries[sidecar.history.current].snapshot.params;
    return raw_mono::resolve_user_params(opts, saved);
}

// Adaptive denoise and dehaze as at load, in the order of update_upstream()
// but without denoise.  render_mono() runs all steps again from the source.
static void apply_load_rgb_steps(raw_mono::DemosaicRgbImage& rgb,
                                 const raw_mono::UserParams& user, bool quiet)
{
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point t0) {
        return static_cast<long long>(std::chrono::duration_cast<
            std::chrono::milliseconds>(clock::now() - t0).count());
    };
    if (user.adaptive_denoise.is_active()) {
        auto t0 = clock::now();
        raw_mono::adaptive_denoise_rgb(rgb, user.adaptive_denoise);
        if (!quiet)
            std::printf("  Adaptive denoise RGB: %lld ms\n", ms(t0));
    }
    if (user.dehaze_strength > 0.0f) {
        auto t0 = clock::now();
        raw_mono::dehaze_rgb(rgb, user.dehaze_strength, user.dehaze_distance);
        if (!quiet)
            std::printf("  Dehaze:     strength=%.2f distance=%.2f (%lld ms)\n",
                        user.dehaze_strength, user.dehaze_distance, ms(t0));
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── RAW cache (avoids re-loading when the same file is reopened) ──
// Once loaded, the RawImage is read-only
// (subtract_black takes const ref), so sharing via shared_ptr is safe.
static std::mutex raw_cache_mutex;
static std::string raw_cache_path;
static std::shared_ptr<raw_mono::RawImage> raw_cache;

// load_and_process(): full RAW-to-mono pipeline, returns all intermediates.
// ─────────────────────────────────────────────────────────────────────────────

ProcessedImage load_and_process(const char* path, const Options& base_opts)
{
    auto pipeline_t0 = std::chrono::steady_clock::now();

    ProcessedImage out;
    out.opts = base_opts;
    Options& opts = out.opts;

    // Stabilise input_path pointer into the Options copy
    // (base_opts.input_path may point into argv, which is fine for the
    //  caller's lifetime, but we need opts.input_path to stay valid inside
    //  ProcessedImage.  The simplest approach: just keep the original pointer,
    //  since it comes from argv and outlives everything.  But also accept
    //  the explicit `path` arg as authoritative.)
    opts.input_path = path;

    // ── Load sidecar ──
    SidecarData sidecar;
    if (!opts.no_sidecar)
        sidecar = load_sidecar(path, opts);
    if (!sidecar.preset_name_storage.empty()) {
        out.preset_name_storage = sidecar.preset_name_storage;
        opts.preset_name = out.preset_name_storage.c_str();
    }
    const raw_mono::UserParams user = resolve_user_params(opts, sidecar);

    // ── Load RAW (cached per path) ──
    auto t_raw0 = std::chrono::steady_clock::now();
    bool raw_cache_hit = false;
    std::shared_ptr<raw_mono::RawImage> img_ptr;
    {
        std::lock_guard<std::mutex> lock(raw_cache_mutex);
        if (raw_cache && raw_cache_path == path) {
            img_ptr = raw_cache;
            raw_cache_hit = true;
        }
    }
    if (!img_ptr) {
        img_ptr = std::make_shared<raw_mono::RawImage>(raw_mono::load_raw(path));
        std::lock_guard<std::mutex> lock(raw_cache_mutex);
        raw_cache_path = path;
        raw_cache = img_ptr;
    }
    const raw_mono::RawImage& img = *img_ptr;

    out.metadata = raw_mono::RawImageMetadata::from(img);

    if (!opts.quiet) {
        auto t_raw1 = std::chrono::steady_clock::now();
        std::printf("Input:  %s (%s %s, %dx%d)\n",
                    path, img.make.c_str(), img.model.c_str(),
                    img.active_w, img.active_h);
        std::printf("  RAW load:   %lld ms%s\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_raw1 - t_raw0).count()),
                    raw_cache_hit ? " (cached)" : "");
    }

    // ── Pipeline ──

    // ── Pre-fusion stages (3–6): only for non-libraw modes ──
    raw_mono::ProcessingBuffer buf;
    float raw_white_level = 0.0f;
    const float* wb = nullptr;
    bool wb_applied = false;
    raw_mono::NoiseAwareParams noise_aware;
    bool noise_profile_loaded = false;

    auto t_preproc0 = std::chrono::steady_clock::now();

    if (opts.fusion != Options::FusionMode::libraw) {

    // Stage 3: Black level subtraction
    buf = raw_mono::subtract_black(img);
    raw_white_level = buf.white_level;

    if (opts.verbose) {
        std::printf("  Black sub:  levels R=%.0f G=%.0f B=%.0f G2=%.0f,"
                    " white=%.1f\n",
                    img.black_level[0], img.black_level[1],
                    img.black_level[2], img.black_level[3],
                    buf.white_level);
    }

    // Stage 5: Channel normalisation
    if (opts.has_wb_mul) {
        wb = opts.wb_mul;
    } else {
        switch (opts.wb_mode) {
        case Options::WbMode::camera:   wb = img.cam_mul; break;
        case Options::WbMode::daylight: wb = img.pre_mul; break;
        case Options::WbMode::none:     break;
        }
    }

    if (wb) {
        wb_applied = raw_mono::normalise_channels(buf, wb, opts.norm_method);
        if (!wb_applied && !opts.quiet) {
            std::fprintf(stderr, "Warning: WB multipliers unusable, "
                         "skipping channel normalisation.\n");
        }
        if (opts.verbose && wb_applied) {
            std::printf("  WB:         %.4f, %.4f, %.4f, %.4f (%s)\n",
                        wb[0], wb[1], wb[2], wb[3],
                        opts.has_wb_mul ? "custom" :
                        opts.wb_mode == Options::WbMode::camera ?
                        "camera" : "daylight");
        }
    } else if (opts.verbose) {
        std::printf("  WB:         none (skipped)\n");
    }

    // Stage 5.5: Per-channel noise equalisation
    if (opts.noise_profile && opts.noise_eq > 0.0f && wb_applied) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            raw_mono::NoiseEqParams neq;
            neq.coeffs = np.coeffs;
            neq.raw_white_level = raw_white_level;
            neq.strength = opts.noise_eq;

            float divisor = 1.0f;
            switch (opts.norm_method) {
            case raw_mono::NormMethod::min_gain:
                divisor = wb[0];
                for (int c = 1; c < 4; ++c)
                    if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                break;
            case raw_mono::NormMethod::green:
                divisor = wb[1];
                if (divisor <= 0.0f) divisor = wb[3];
                break;
            }
            for (int c = 0; c < 4; ++c)
                neq.eff_gain[c] = wb[c] / divisor;

            raw_mono::equalise_channel_noise(buf, neq);

            if (opts.verbose) {
                auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };
                float sigma[4];
                for (int c = 0; c < 4; ++c) {
                    int rgb = cfa_to_rgb(c);
                    double var = neq.coeffs.a[rgb] * 0.18 + neq.coeffs.b[rgb];
                    if (var < 0.0) var = 0.0;
                    sigma[c] = static_cast<float>(std::sqrt(var)) * neq.eff_gain[c];
                }
                float target = sigma[0];
                for (int c = 1; c < 4; ++c)
                    if (sigma[c] < target) target = sigma[c];
                float atten[4];
                for (int c = 0; c < 4; ++c)
                    atten[c] = (sigma[c] > 0.0f) ? std::min(target / sigma[c], 1.0f) : 1.0f;

                std::printf("  Noise EQ:   strength=%.1f, atten R=%.3f G=%.3f B=%.3f G2=%.3f\n",
                            opts.noise_eq, atten[0], atten[1], atten[2], atten[3]);
                std::printf("              %s %s, ISO %.0f, database: %s\n",
                            np.maker.c_str(), np.model.c_str(), img.iso,
                            np.path.c_str());
            }
        } else if (opts.verbose) {
            std::printf("  Noise EQ:   no profile found, skipping\n");
        }
    } else if (opts.verbose) {
        if (!opts.noise_profile)
            std::printf("  Noise EQ:   disabled (no --noise-profile)\n");
        else if (!wb_applied)
            std::printf("  Noise EQ:   skipped (no WB applied)\n");
    }

    // ── Noise profile lookup ──
    // For denoise after the demosaic, and for native fusion's CFA denoiser.
    if (opts.noise_profile) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            noise_profile_loaded = true;
            noise_aware.coeffs = np.coeffs;
            noise_aware.raw_white_level = raw_white_level;

            float wb_gain[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (wb && wb_applied) {
                float divisor = 1.0f;
                switch (opts.norm_method) {
                case raw_mono::NormMethod::min_gain:
                    divisor = wb[0];
                    for (int c = 1; c < 4; ++c)
                        if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                    break;
                case raw_mono::NormMethod::green:
                    divisor = wb[1];
                    if (divisor <= 0.0f) divisor = wb[3];
                    break;
                }
                for (int c = 0; c < 4; ++c)
                    wb_gain[c] = wb[c] / divisor;
            }
            for (int c = 0; c < 4; ++c)
                noise_aware.eff_gain[c] = wb_gain[c];

            if (opts.verbose) {
                std::printf("  Noise:      %s %s, ISO %.0f"
                            " (bracket %.0f–%.0f)\n",
                            np.maker.c_str(), np.model.c_str(),
                            img.iso, np.iso_lo, np.iso_hi);
                std::printf("              a=[%.2e, %.2e, %.2e]"
                            " b=[%.2e, %.2e, %.2e]\n",
                            np.coeffs.a[0], np.coeffs.a[1], np.coeffs.a[2],
                            np.coeffs.b[0], np.coeffs.b[1], np.coeffs.b[2]);
                std::printf("              database: %s\n", np.path.c_str());
                std::printf("              eff_gain=[%.2f, %.2f, %.2f, %.2f]\n",
                            noise_aware.eff_gain[0], noise_aware.eff_gain[1],
                            noise_aware.eff_gain[2], noise_aware.eff_gain[3]);
            }
        } else if (opts.verbose) {
            std::printf("  Noise:      no profile found for %s %s\n",
                        img.make.c_str(), img.model.c_str());
        }
    } else if (opts.verbose && !opts.noise_profile) {
        std::printf("  Noise:      disabled (use --noise-profile to enable)\n");
    }

    // Automatic lateral CA correction: realign R and B to G on the
    // white-balanced Bayer data, before demosaic and the PSF estimate.
    if (opts.ca_correction) {
        auto t0 = std::chrono::steady_clock::now();
        raw_mono::CaFit fit;
        const bool ok = raw_mono::correct_lateral_ca(buf, {}, &fit);
        if (opts.verbose) {
            const long long ms = static_cast<long long>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            if (ok) {
                // Shift at the frame corners (outermost real blocks).
                double r[2], b[2];
                const double vb = fit.vblsz - 2, hb = fit.hblsz - 2;
                raw_mono::ca_fit_shift(fit, 0, vb, hb, r);
                raw_mono::ca_fit_shift(fit, 1, vb, hb, b);
                std::printf("  CA:         corrected (%lld ms); last pass at"
                            " bottom-right R %+.2f,%+.2f B %+.2f,%+.2f px\n",
                            ms, r[1], r[0], b[1], b[0]);
            } else {
                std::printf("  CA:         not corrected (too little"
                            " structure to measure)\n");
            }
        }
    }

    // Auto capture-sharpen radius, measured on the Bayer data. Always
    // measured (it is cheap) so the preview can switch to auto later.
    out.auto_sharpen_sigma = raw_mono::estimate_psf_sigma(buf);
    if (opts.verbose && user.sharpen_enabled && user.sharpen_auto)
        std::printf("  Auto-radius: sigma=%.3f\n", out.auto_sharpen_sigma);

    if (!opts.quiet) {
        auto t_preproc1 = std::chrono::steady_clock::now();
        std::printf("  Preprocess: %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_preproc1 - t_preproc0).count()));
    }

    } // end non-libraw pre-fusion

    // ── Stage 7: Fusion dispatch — all modes return DemosaicResult ──
    raw_mono::DemosaicResult result;
    bool denoised_in_demosaic = false;
    auto fusion_t0 = std::chrono::steady_clock::now();

    if (opts.fusion == Options::FusionMode::libraw) {
        result = raw_mono::libraw_demosaic(path);

        if (opts.verbose) {
            std::printf("  Fusion:     libraw (LibRaw demosaic + Rec.709 desaturation)\n");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_native) {
        result = raw_mono::amaze_demosaic_native(buf);

        if (opts.verbose) {
            std::printf("  Fusion:     amaze-native (clean-room AMaZE + Rec.709)\n");
        }
    } else if (opts.fusion == Options::FusionMode::rcd) {
        result = raw_mono::rcd_demosaic_native(buf, opts.native_params.cancel_flag);

        if (opts.verbose) {
            std::printf("  Fusion:     rcd (RCD + Rec.709)\n");
        }
    } else if (opts.fusion == Options::FusionMode::native) {
        auto np = opts.native_params;
        np.cam_xyz = img.cam_xyz;
        if (noise_profile_loaded)
            np.noise_aware = &noise_aware;

        result = raw_mono::bayer_to_mono_native(buf, np);


        if (opts.verbose) {
            std::printf("  Fusion:     native (arthresh=%.2f,"
                        " lum=%.3f/%.3f, refine=%d%s)\n",
                        np.arthresh,
                        np.lum_weight_r,
                        np.lum_weight_b,
                        np.refine_iters,
                        np.xtalk_correct ? ", xtalk-correct" : "");
            std::printf("              cd_sharp=%.2f, edge_gamma=%.2f,"
                        " lpf_spread=%.2f,"
                        " zipper=%.2f/%.4f/%d\n",
                        np.cd_sharpness,
                        np.edge_gamma,
                        np.lpf_spread,
                        np.zipper_strength,
                        np.zipper_threshold,
                        np.zipper_iters);
        }
    } else if (opts.fusion == Options::FusionMode::bilinear) {
        result = raw_mono::bilinear_demosaic(buf);

        if (opts.verbose)
            std::printf("  Fusion:     bilinear (fast preview)\n");
    } else if (opts.fusion == Options::FusionMode::jddcnn) {
        std::string wpath = raw_mono::find_jddcnn_weights(
            opts.jddcnn_weights_path);
        if (!wpath.empty())
            result = raw_mono::jddcnn_demosaic(buf, wpath);
        denoised_in_demosaic = !result.rgb.data.empty();

        if (result.rgb.data.empty()) {
            // Weights not found or non-RGGB CFA — fall back to native.
            if (!opts.quiet)
                std::fprintf(stderr, "Warning: jddcnn unavailable"
                             " (weights not found or non-RGGB CFA),"
                             " falling back to native.\n");
            auto np = opts.native_params;
            np.cam_xyz = img.cam_xyz;
            if (noise_profile_loaded)
                np.noise_aware = &noise_aware;
            result = raw_mono::bayer_to_mono_native(buf, np);
        }

        if (opts.verbose)
            std::printf("  Fusion:     jddcnn (joint demosaic+denoise CNN)\n");
    }

    auto fusion_t1 = std::chrono::steady_clock::now();
    if (!opts.quiet) {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(fusion_t1 - fusion_t0).count();
        std::printf("  Demosaic:   %lld ms\n", static_cast<long long>(ms));
    }

    // Early return if demosaic was cancelled or produced no output.
    if (result.mono.data.empty() && result.rgb.data.empty())
        return out;

    // Crop demosaic output to active area (non-libraw modes process the
    // full sensor including margins; crop removes the border region where
    // the demosaic used simplified interpolation).
    if (opts.fusion != Options::FusionMode::libraw &&
        (img.active_w > 0 && img.active_h > 0) &&
        (result.mono.width != img.active_w || result.mono.height != img.active_h)) {
        result = raw_mono::crop_demosaic_result(
            result, img.active_x, img.active_y, img.active_w, img.active_h);
    }

    if (opts.verbose) {
        std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                    result.rgb.width, result.rgb.height, opts.output_bits,
                    opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
    }

    // ── Shared post-fusion path (RGB domain) ──
    auto t_post0 = std::chrono::steady_clock::now();

    out.has_rgb = result.has_rgb();
    if (out.has_rgb && opts.fusion != Options::FusionMode::libraw)
        raw_mono::camera_to_srgb_matrix(img.cam_xyz, out.rgb_to_srgb);

    // Cache uncorrected RGB for interactive toggle
    auto t_copy0 = std::chrono::steady_clock::now();
    if (out.has_rgb)
        out.raw_demosaic_rgb = result.rgb;

    // 0. Lens correction (distortion + TCA) on demosaiced RGB
    if (out.has_rgb && opts.lens_correction) {
        auto lcr = raw_mono::apply_lens_correction(
            result.rgb, out.metadata.make, out.metadata.model,
            out.metadata.lens_make, out.metadata.lens_model,
            out.metadata.focal_length, out.metadata.aperture);
        out.lens_correction_applied = lcr.profile_found;
        if (lcr.profile_found) {
            out.lens_profile_camera = lcr.camera_name;
            out.lens_profile_lens   = lcr.lens_name;
            if (opts.verbose)
                std::printf("  Lens corr:  %s / %s\n",
                            lcr.lens_name.c_str(), lcr.camera_name.c_str());
        }
    }

    // B. Cache base RGB (after lens correction; geometry is applied by
    //    render_mono() and, in the preview, on the GPU)
    if (out.has_rgb) {
        out.pre_dehaze_rgb = result.rgb;  // pre-dehaze copy for interactive re-apply
        out.base_rgb = result.rgb;        // working copy
    }

    if (!opts.quiet) {
        auto t_copy1 = std::chrono::steady_clock::now();
        std::printf("  RGB copies: %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_copy1 - t_copy0).count()));
    }

    // B2. Adaptive denoise and dehaze, for the auto exposure and as the preview's
    //     starting point
    if (out.has_rgb)
        apply_load_rgb_steps(out.base_rgb, user, opts.quiet);

    // D. Neutral mono.  Denoise, filter and sharpen are not applied here:
    //    render_mono() applies them from UserParams at export, and the
    //    preview applies them on its first frame.
    if (out.has_rgb)
        out.filter_neutral = raw_mono::desaturate_rgb(out.base_rgb);

    // ── Compute DNG BaselineExposure ──
    float auto_baseline = 0.0f;
    {
        float eff[4] = {1.0f, 1.0f, 1.0f, 1.0f};

        if (wb && wb_applied) {
            float divisor = 1.0f;
            switch (opts.norm_method) {
            case raw_mono::NormMethod::min_gain:
                divisor = wb[0];
                for (int c = 1; c < 4; ++c)
                    if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                break;
            case raw_mono::NormMethod::green:
                divisor = wb[1];
                if (divisor <= 0.0f) divisor = wb[3];
                break;
            }
            for (int c = 0; c < 4; ++c)
                eff[c] = wb[c] / divisor;
        }

        // LibRaw's own demosaic returns finished sRGB; the others keep the
        // white-balanced sensor values.
        const bool finished = opts.fusion == Options::FusionMode::libraw;
        for (int c = 0; c < 3; ++c)
            out.clip_level[c] = finished ? result.rgb.white_level
                                         : raw_white_level * eff[c];

        float max_g = *std::max_element(eff, eff + 4);
        float avg_g = 0.2126f * eff[0]
                    + 0.7152f * 0.5f * (eff[1] + eff[3])
                    + 0.0722f * eff[2];
        if (max_g > avg_g && avg_g > 0.0f)
            auto_baseline = std::log2f(max_g / avg_g);
    }

    out.baseline_exposure = auto_baseline + opts.baseline_exposure;

    if (opts.verbose) {
        std::printf("  Baseline:   auto=%.2f + user=%.2f = %.2f EV\n",
                    auto_baseline, opts.baseline_exposure, out.baseline_exposure);
    }

    // The profile no longer describes the noise once jddcnn has removed it.
    out.noise_profile_loaded = noise_profile_loaded && !denoised_in_demosaic;
    out.noise_aware = noise_aware;
    out.raw_white_level = raw_white_level;

    // Move results into output struct
    out.mono = out.filter_neutral;
    out.rgb = std::move(result.rgb);
    auto t_dp0 = std::chrono::steady_clock::now();
    out.display_params = raw_mono::compute_display_params(out.mono, opts, user);
    if (!opts.quiet) {
        auto t_dp1 = std::chrono::steady_clock::now();
        std::printf("  DisplayP:   %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_dp1 - t_dp0).count()));
    }

    // Edit history from sidecar
    if (sidecar.loaded)
        out.history = std::move(sidecar.history);

    if (!opts.quiet) {
        auto pipeline_t1 = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(pipeline_t1 - pipeline_t0).count();
        std::printf("  Pipeline:   %lld ms total\n", static_cast<long long>(ms));
    }

    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// load_and_process_tiff(): TIFF-to-mono pipeline (bypasses RAW stages 1–6).
// ─────────────────────────────────────────────────────────────────────────────

ProcessedImage load_and_process_tiff(const char* path, const Options& base_opts)
{
    ProcessedImage out;
    out.opts = base_opts;
    Options& opts = out.opts;
    opts.input_path = path;

    // ── Load sidecar ──
    SidecarData sidecar;
    if (!opts.no_sidecar)
        sidecar = load_sidecar(path, opts);
    if (!sidecar.preset_name_storage.empty()) {
        out.preset_name_storage = sidecar.preset_name_storage;
        opts.preset_name = out.preset_name_storage.c_str();
    }
    const raw_mono::UserParams user = resolve_user_params(opts, sidecar);

    // ── Load TIFF ──
    auto tiff = raw_mono::load_tiff(path);
    out.metadata = tiff.metadata;

    if (!opts.quiet) {
        std::printf("Input:  %s (TIFF, %dx%d)\n",
                    path, tiff.demosaic.mono.width, tiff.demosaic.mono.height);
    }

    auto& result = tiff.demosaic;
    out.has_rgb = result.has_rgb();

    // Cache uncorrected RGB for interactive toggle
    if (out.has_rgb)
        out.raw_demosaic_rgb = result.rgb;

    // Lens correction
    if (out.has_rgb && opts.lens_correction) {
        auto lcr = raw_mono::apply_lens_correction(
            result.rgb, out.metadata.make, out.metadata.model,
            out.metadata.lens_make, out.metadata.lens_model,
            out.metadata.focal_length, out.metadata.aperture);
        out.lens_correction_applied = lcr.profile_found;
        if (lcr.profile_found) {
            out.lens_profile_camera = lcr.camera_name;
            out.lens_profile_lens   = lcr.lens_name;
            if (opts.verbose)
                std::printf("  Lens corr:  %s / %s\n",
                            lcr.lens_name.c_str(), lcr.camera_name.c_str());
        }
    }

    // Cache base RGB before chroma denoise
    if (out.has_rgb) {
        out.pre_dehaze_rgb = result.rgb;
        out.base_rgb = result.rgb;
    }

    if (out.has_rgb)
        apply_load_rgb_steps(out.base_rgb, user, opts.quiet);

    // Neutral mono (Rec.709 for TIFF input); a grayscale TIFF is kept as is.
    // render_mono() does the rest from UserParams.
    if (out.has_rgb)
        out.filter_neutral = raw_mono::desaturate_rgb(out.base_rgb);
    else
        out.filter_neutral = std::move(result.mono);

    for (float& c : out.clip_level)
        c = out.has_rgb ? result.rgb.white_level : out.filter_neutral.white_level;

    // Baseline exposure — no WB gain computation for TIFF
    out.baseline_exposure = opts.baseline_exposure;

    // Move results into output struct
    out.mono = out.filter_neutral;
    out.rgb = std::move(result.rgb);
    out.display_params = raw_mono::compute_display_params(out.mono, opts, user);

    // Edit history from sidecar
    if (sidecar.loaded)
        out.history = std::move(sidecar.history);

    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// run_headless_export(): headless pipeline — load, process, write output.
// ─────────────────────────────────────────────────────────────────────────────

int run_headless_export(Options opts)
{
    const auto file_type = raw_mono::detect_input_type(opts.input_path);

    // --info requires special handling (load RAW only for metadata)
    if (opts.info_only) {
        if (file_type == raw_mono::InputFileType::tiff) {
            try {
                auto tiff = raw_mono::load_tiff(opts.input_path);
                std::printf("File:   %s (TIFF)\n", opts.input_path);
                std::printf("Size:   %dx%d\n",
                            tiff.demosaic.mono.width, tiff.demosaic.mono.height);
                std::printf("RGB:    %s\n", tiff.demosaic.has_rgb() ? "yes" : "no (grayscale)");
                if (!tiff.metadata.make.empty())
                    std::printf("Camera: %s %s\n",
                                tiff.metadata.make.c_str(), tiff.metadata.model.c_str());
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Error: %s\n", e.what());
                return 1;
            }
            return 0;
        }
        raw_mono::RawImage img;
        try {
            img = raw_mono::load_raw(opts.input_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        print_info(img);
        return 0;
    }

    ProcessedImage pi;
    try {
        if (file_type == raw_mono::InputFileType::tiff)
            pi = load_and_process_tiff(opts.input_path, opts);
        else
            pi = load_and_process(opts.input_path, opts);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    // ── Determine output path ──
    std::string out_path;
    if (opts.output_path) {
        out_path = opts.output_path;
    } else {
        const char* ext = opts.output_jpeg ? ".jpg" : ".dng";
        out_path = make_output_path(opts.input_path, opts.suffix, ext);
    }

    // ── Write output (the edit was resolved at load; masks come from the
    //    sidecar) ──
    raw_mono::MaskList masks;
    if (!pi.history.entries.empty() && pi.history.current >= 0)
        masks = masks_from_snapshot(pi.history.entries[pi.history.current].snapshot);

    try {
        export_image(pi, masks, out_path.c_str(), opts.input_path,
                     opts.output_jpeg, opts.jpeg_quality, 1.0f,
                     opts.clip, opts.output_bits);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error writing output: %s\n", e.what());
        return 1;
    }

    if (!opts.quiet) {
        std::printf("Output: %s\n", out_path.c_str());
    }

    return 0;
}
