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
#include "denoise_wavelet_gpu.h"
#include "jddcnn.h"
#include "jddcnn_weights.h"

#include "raw_mono/noise_profile.h"
#include "raw_mono/denoise.h"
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
                           float scale)
{
    // Per-mask split tone → use RGB compositing path
    if (masks.has_active_masks() && any_mask_has_split_tone(masks)) {
        auto rgb = raw_mono::apply_display_chain_masked_rgb(mono, dp, masks);
        if (!dp.user.crop.is_full())
            rgb = crop_rgb_image(rgb, dp.user.crop);
        rgb = rotate_rgb_to_orientation(std::move(rgb), orientation);
        if (scale < 1.0f)
            rgb = scale_rgb_image(std::move(rgb), scale);
        raw_mono::write_jpeg_rgb(out_path, rgb, jpeg_quality);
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
        raw_mono::apply_display_chain_masked(mono, output, dp, masks);
        mono = std::move(output);
    } else {
        raw_mono::apply_display_chain(mono, dp);
    }
    if (!dp.user.crop.is_full())
        mono = raw_mono::crop_image(mono, dp.user.crop);
    mono = rotate_to_orientation(std::move(mono), orientation);
    if (scale < 1.0f)
        mono = scale_mono_image(std::move(mono), scale);
    const auto& st = dp.user.split_tone;
    raw_mono::write_jpeg(out_path, mono, jpeg_quality,
                         st.is_active() ? &st : nullptr);
    raw_mono::copy_exif_jpeg(src_path, out_path);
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
                  int output_bits)
{
    // Re-apply upstream chain at full resolution: geometry → denoise → filter → sharpen
    if (pi.has_rgb) {
        // Start from the pre-dehaze RGB: base_rgb may already carry dehaze
        // and adaptive denoise (the preview applies them, and so does
        // load_and_process() for CLI options), and both are re-applied
        // below from UserParams.
        if (!pi.pre_dehaze_rgb.data.empty())
            pi.base_rgb = pi.pre_dehaze_rgb;

        // Geometry correction: base_rgb/filter_neutral are pre-geometry during
        // preview (geometry is GPU-only).  Bake it in for export.
        if (!pi.display_params.user.geometry.is_identity()) {
            raw_mono::apply_geometry(pi.base_rgb, pi.display_params.user.geometry);
        }

        // Dehaze (on base_rgb, before desaturation)
        if (pi.display_params.user.dehaze_strength > 0.0f)
            raw_mono::dehaze_rgb(pi.base_rgb, pi.display_params.user.dehaze_strength,
                                 pi.display_params.user.dehaze_distance);

        // Adaptive denoise RGB (structure-adaptive wavelet)
        if (pi.display_params.user.adaptive_denoise.is_active())
            raw_mono::adaptive_denoise_rgb(pi.base_rgb, pi.display_params.user.adaptive_denoise);

        pi.filter_neutral = raw_mono::desaturate_rgb(pi.base_rgb);
        pi.mono = pi.filter_neutral;

        // Denoise
        if (pi.display_params.user.denoise_enabled && pi.display_params.user.denoise_strength > 0.0f) {
            raw_mono::DenoiseParams dp_dn;
            dp_dn.strength = pi.display_params.user.denoise_strength;
            dp_dn.edge_aware = pi.display_params.user.denoise_edge_aware;
            pi.mono = raw_mono::denoise(pi.mono, dp_dn);
        }

        // Rebuild chroma-denoised RGB for gain map
        float cd = pi.display_params.user.chroma_denoise;
        pi.rgb = pi.base_rgb;
        if (cd > 0.0f)
            raw_mono::chroma_denoise_rgb(pi.rgb, cd);

        // Filter
        const float* uw = pi.display_params.user.filter_weights;
        const float* ub = pi.display_params.user.channel_brightness;
        bool weights_neutral = (uw[0] == uw[1] && uw[1] == uw[2]);
        bool brightness_neutral = (ub[0] == 0.0f && ub[1] == 0.0f && ub[2] == 0.0f);
        if (!weights_neutral || !brightness_neutral) {
            raw_mono::apply_direct_gain_map(pi.mono, pi.rgb,
                                            uw,
                                            pi.display_params.user.filter_strength,
                                            ub,
                                            pi.display_params.user.gain_ceiling);
        }

        // Capture sharpen
        if (pi.display_params.user.sharpen_enabled && pi.display_params.user.sharpen_sigma > 0.0f) {
            raw_mono::CaptureSharpParams sp;
            sp.sigma      = pi.display_params.user.sharpen_sigma;
            sp.iterations = pi.display_params.user.sharpen_iterations;
            sp.noise_mask = pi.display_params.user.sharpen_mask;
            raw_mono::capture_sharpen(pi.mono, sp);
        }

        // Pixel sharpen
        if (pi.display_params.user.pixel_sharpen_enabled)
            raw_mono::pixel_sharpen(pi.mono, pi.display_params.user.pixel_sharpen_amount);
    }

    if (jpeg) {
        write_jpeg_with_masks(pi.mono, pi.display_params, masks, out_path,
                              src_path, jpeg_quality, pi.orientation(), scale);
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

// Apply the saved edit to display_params, then re-apply whatever was set
// explicitly on the command line.  On entry dp.user holds the CLI/preset
// values from compute_display_params(); the saved edit replaces all of it
// except the settings the user overrode on this invocation.
static void apply_sidecar_to_display(raw_mono::DisplayParams& dp,
                                     const raw_mono::EditSnapshot& snap,
                                     const Options& opts)
{
    const raw_mono::UserParams cli = dp.user;
    dp.user = snap.params;
    auto& u = dp.user;
    auto set = [&](const char* key) { return opts.cli_set.count(key) > 0; };

    if (set("preset")) {
        u.base_curve     = cli.base_curve;
        u.parametric     = cli.parametric;
        u.clarity        = cli.clarity;
        u.clarity_enabled = cli.clarity_enabled;
        u.clarity_radius = cli.clarity_radius;
        u.structure      = cli.structure;
        u.fine_details   = cli.fine_details;
        u.local_contrast = cli.local_contrast;
        u.split_tone     = cli.split_tone;
        u.coating        = cli.coating;
        if (!cli.filter_name.empty()) {
            u.filter_name = cli.filter_name;
            for (int c = 0; c < 3; ++c) {
                u.filter_weights[c]     = cli.filter_weights[c];
                u.channel_brightness[c] = cli.channel_brightness[c];
            }
        }
    }
    if (set("filter") || set("weights")) {
        u.filter_name = cli.filter_name;
        for (int c = 0; c < 3; ++c) u.filter_weights[c] = cli.filter_weights[c];
        if (set("filter"))
            for (int c = 0; c < 3; ++c) u.channel_brightness[c] = cli.channel_brightness[c];
    }
    if (opts.has_manual_exposure)      u.ev = cli.ev;
    if (opts.has_manual_contrast)      u.contrast = cli.contrast;
    if (opts.has_manual_soft_contrast) u.soft_contrast = cli.soft_contrast;
    if (opts.has_manual_tonal_shift)   u.tonal_shift = cli.tonal_shift;
    if (opts.has_manual_lift_whites)   u.lift_whites = cli.lift_whites;
    if (opts.has_manual_deepen_blacks) u.deepen_blacks = cli.deepen_blacks;
    if (opts.has_manual_clarity) {
        u.clarity         = cli.clarity;
        u.clarity_enabled = cli.clarity_enabled;
        u.clarity_radius  = cli.clarity_radius;
    }
    if (opts.has_manual_structure)      u.structure = cli.structure;
    if (opts.has_manual_fine_details)   u.fine_details = cli.fine_details;
    if (opts.has_manual_local_contrast) u.local_contrast = cli.local_contrast;
    if (opts.has_manual_pixel_sharpen) {
        u.pixel_sharpen_enabled = cli.pixel_sharpen_enabled;
        u.pixel_sharpen_amount  = cli.pixel_sharpen_amount;
    }
    if (opts.has_manual_grain) u.grain = cli.grain;
    if (opts.has_channel_brightness)
        for (int c = 0; c < 3; ++c) u.channel_brightness[c] = cli.channel_brightness[c];

    // Upstream RGB settings (export_image() rebuilds from these)
    if (set("dehaze_strength")) u.dehaze_strength = cli.dehaze_strength;
    if (set("dehaze_distance")) u.dehaze_distance = cli.dehaze_distance;
    if (set("denoise"))            u.denoise_enabled = cli.denoise_enabled;
    if (set("denoise_strength"))   u.denoise_strength = cli.denoise_strength;
    if (set("denoise_edge_aware")) u.denoise_edge_aware = cli.denoise_edge_aware;

    // Geometry from the CLI is already baked into the RGB by
    // load_and_process(); keep the CLI value (identity) so it is not
    // applied twice.
    if (set("geometry")) u.geometry = cli.geometry;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Linearised RAW cache (avoids re-loading when the same file is reopened) ──
// After linearise(), the RawImage is read-only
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
        raw_mono::linearise(*img_ptr);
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

    // Stage 6: Virtual colour filter weights (needed for all paths)
    const float* filter_weights = opts.has_custom_weights
        ? opts.custom_weights
        : opts.filter->weights;
    const bool uses_gain_map = opts.mode_has_rgb();

    // ── Pre-fusion stages (3–6): only for non-libraw modes ──
    raw_mono::ProcessingBuffer buf;
    float raw_white_level = 0.0f;
    const float* wb = nullptr;
    bool wb_applied = false;
    raw_mono::NoiseAwareParams noise_aware;
    bool noise_profile_loaded = false;
    float auto_sigma = 0.0f;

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

    // Apply colour filter in the Bayer domain.
    if (!uses_gain_map)
        raw_mono::apply_colour_filter(buf, filter_weights);

    if (opts.verbose) {
        if (opts.has_custom_weights) {
            std::printf("  Filter:     custom (%.2f, %.2f, %.2f)\n",
                        filter_weights[0], filter_weights[1], filter_weights[2]);
        } else {
            std::printf("  Filter:     %.*s (%.2f, %.2f, %.2f)\n",
                        static_cast<int>(opts.filter->name.size()),
                        opts.filter->name.data(),
                        filter_weights[0], filter_weights[1], filter_weights[2]);
        }
    }

    // ── Noise profile lookup ──
    if (opts.noise_profile && opts.fusion == Options::FusionMode::native) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            noise_profile_loaded = true;
            noise_aware.coeffs = np.coeffs;
            noise_aware.raw_white_level = raw_white_level;
            noise_aware.sigma_factor = opts.noise_sigma;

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
                noise_aware.eff_gain[c] = wb_gain[c]
                    * (uses_gain_map ? 1.0f : filter_weights[c]);

            if (opts.verbose) {
                std::printf("  Noise:      %s %s, ISO %.0f"
                            " (bracket %.0f–%.0f)\n",
                            np.maker.c_str(), np.model.c_str(),
                            img.iso, np.iso_lo, np.iso_hi);
                std::printf("              a=[%.2e, %.2e, %.2e]"
                            " b=[%.2e, %.2e, %.2e]\n",
                            np.coeffs.a[0], np.coeffs.a[1], np.coeffs.a[2],
                            np.coeffs.b[0], np.coeffs.b[1], np.coeffs.b[2]);
                std::printf("              sigma_factor=%.1f"
                            " eff_gain=[%.2f, %.2f, %.2f, %.2f]\n",
                            opts.noise_sigma,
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

    // Auto-radius estimation
    if (opts.sharpen && opts.sharpen_sigma <= 0.0f) {
        auto_sigma = raw_mono::estimate_psf_sigma(buf);
        if (opts.verbose)
            std::printf("  Auto-radius: sigma=%.3f\n", auto_sigma);
    }

    if (!opts.quiet) {
        auto t_preproc1 = std::chrono::steady_clock::now();
        std::printf("  Preprocess: %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_preproc1 - t_preproc0).count()));
    }

    } // end non-libraw pre-fusion

    // ── Stage 7: Fusion dispatch — all modes return DemosaicResult ──
    raw_mono::DemosaicResult result;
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
    } else if (opts.fusion == Options::FusionMode::ahd_native) {
        result = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);

        if (opts.verbose) {
            std::printf("  Fusion:     ahd-native (native AHD + Rec.709)\n");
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

    // A. Geometry correction (rotation + perspective) on demosaiced RGB
    if (out.has_rgb && !opts.geometry.is_identity()) {
        raw_mono::apply_geometry(result.rgb, opts.geometry);
        if (opts.verbose)
            std::printf("  Geometry:   rotate=%.2f° perspective_v=%.1f perspective_h=%.1f\n",
                        opts.geometry.rotation, opts.geometry.perspective_v,
                        opts.geometry.perspective_h);
    }

    // B. Cache base RGB BEFORE chroma denoise (after lens + geometry correction)
    if (out.has_rgb) {
        out.pre_dehaze_rgb = result.rgb;  // pre-dehaze copy for interactive re-apply
        out.base_rgb = result.rgb;        // working copy (dehaze modifies this)
    }

    // B2. Dehaze (on base_rgb, before desaturation)
    if (out.has_rgb && opts.dehaze_strength > 0.0f) {
        auto t_dh0 = std::chrono::steady_clock::now();
        raw_mono::dehaze_rgb(out.base_rgb, opts.dehaze_strength, opts.dehaze_distance);
        if (!opts.quiet) {
            auto t_dh1 = std::chrono::steady_clock::now();
            std::printf("  Dehaze:     strength=%.2f distance=%.2f (%lld ms)\n",
                        opts.dehaze_strength, opts.dehaze_distance,
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_dh1 - t_dh0).count()));
        }
    }

    if (!opts.quiet) {
        auto t_copy1 = std::chrono::steady_clock::now();
        std::printf("  RGB copies: %lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_copy1 - t_copy0).count()));
    }

    // B3. Adaptive denoise RGB (structure-adaptive wavelet on YCbCr)
    if (out.has_rgb && opts.adaptive_denoise.is_active()) {
        auto t_ad0 = std::chrono::steady_clock::now();
        raw_mono::adaptive_denoise_rgb(out.base_rgb, opts.adaptive_denoise);
        if (!opts.quiet) {
            auto t_ad1 = std::chrono::steady_clock::now();
            std::printf("  Adaptive denoise RGB: %lld ms\n",
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_ad1 - t_ad0).count()));
        }
    }

    // C. Chroma denoise is deferred — only applied when the user explicitly
    //    sets filter denoise > 0.  The preview on-demand path and the export
    //    path both read UserParams::chroma_denoise and apply it downstream.
    bool filter_neutral = (filter_weights[0] == filter_weights[1]
                        && filter_weights[1] == filter_weights[2]);

    // C. Compute desaturation weights based on fusion mode
    const float* desat_weights = nullptr;  // nullptr = Rec.709 default
    float native_weights[3];
    if (opts.fusion == Options::FusionMode::native) {
        native_weights[0] = opts.native_params.lum_weight_r;
        native_weights[1] = 1.0f - opts.native_params.lum_weight_r
                                 - opts.native_params.lum_weight_b;
        native_weights[2] = opts.native_params.lum_weight_b;
        desat_weights = native_weights;
    }

    // D. Derive mono — always desaturate from unclamped base_rgb
    //    (chroma_denoise_rgb only affects result.rgb, used solely for gain map)
    auto t_desat0 = std::chrono::steady_clock::now();
    raw_mono::MonoImage mono = raw_mono::desaturate_rgb(out.base_rgb, desat_weights);

    // E. Denoise/sharpen on mono (when requested)
    if (opts.denoise) {
        raw_mono::DenoiseParams dp;
        dp.mode = opts.denoise_mode;
        dp.sigma = opts.denoise_sigma;
        dp.strength = opts.denoise_strength;
        dp.edge_aware = opts.denoise_edge_aware;
        dp.nlm_patch = opts.nlm_patch;
        dp.nlm_search = opts.nlm_search;
        if (noise_profile_loaded) {
            dp.noise_coeffs = &noise_aware.coeffs;
            dp.raw_white_level = raw_white_level;
            for (int c = 0; c < 4; ++c)
                dp.eff_gain[c] = noise_aware.eff_gain[c];
        }
        const char* mode_str = "wavelet";
        if (dp.mode == raw_mono::DenoiseMode::nlm) mode_str = "NLM";
        else if (dp.mode == raw_mono::DenoiseMode::bm3d) mode_str = "BM3D";
        else if (dp.mode == raw_mono::DenoiseMode::bm3d_gpu) mode_str = "BM3D (GPU)";
        if (!opts.quiet) {
            std::printf("  Denoise:    %s (strength=%.2f, sigma=%s)\n",
                        mode_str, dp.strength,
                        dp.sigma > 0 ? "explicit" : "auto");
        }
        auto t_denoise0 = std::chrono::steady_clock::now();
        mono = raw_mono::denoise(mono, dp);
        if (!opts.quiet) {
            auto t_denoise1 = std::chrono::steady_clock::now();
            std::printf("  Denoise:    %lld ms\n",
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_denoise1 - t_denoise0).count()));
        }
    }

    if (opts.sharpen) {
        raw_mono::CaptureSharpParams sp;
        sp.sigma      = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma
                      : (auto_sigma > 0.0f ? auto_sigma : 0.5f);
        sp.iterations = opts.sharpen_iterations;
        sp.damping    = opts.sharpen_damping;
        sp.range_sigma = opts.sharpen_range_sigma;
        sp.verbose    = opts.verbose;
        sp.noise_mask = !opts.no_sharpen_mask;
        sp.iso             = out.metadata.iso;
        sp.bits_per_sample = static_cast<int>(std::ceil(std::log2(out.metadata.white_level + 1.0f)));
        if (!opts.quiet)
            std::printf("  Sharpen:    RL deconv (sigma=%.2f, iter=%d, damp=%.2f%s%s)\n",
                        sp.sigma, sp.iterations, sp.damping,
                        sp.noise_mask ? ", mask=on" : "",
                        sp.range_sigma > 0 ? ", bilateral=on" : "");
        raw_mono::capture_sharpen(mono, sp);
    }



    // F. Save neutral mono and apply colour filter gain map
    //    (gain map always from chroma-denoised result.rgb, matching main)
    if (out.has_rgb)
        out.filter_neutral = mono;

    if (out.has_rgb && !(filter_weights[0] == filter_weights[1]
                  && filter_weights[1] == filter_weights[2])) {
        raw_mono::apply_direct_gain_map(mono, result.rgb, filter_weights,
                                        1.0f, nullptr, opts.gain_ceiling);
    }

    if (!opts.quiet) {
        auto t_desat1 = std::chrono::steady_clock::now();
        std::printf("  Post-fusion:%lld ms\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_desat1 - t_desat0).count()));
    }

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

        if (!uses_gain_map) {
            for (int c = 0; c < 4; ++c)
                eff[c] *= filter_weights[c];
        }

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

    // Move results into output struct
    out.mono = std::move(mono);
    out.rgb = std::move(result.rgb);
    auto t_dp0 = std::chrono::steady_clock::now();
    out.display_params = raw_mono::compute_display_params(out.mono, opts);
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

    // ── Load TIFF ──
    auto tiff = raw_mono::load_tiff(path);
    out.metadata = tiff.metadata;

    if (!opts.quiet) {
        std::printf("Input:  %s (TIFF, %dx%d)\n",
                    path, tiff.demosaic.mono.width, tiff.demosaic.mono.height);
    }

    // ── Virtual colour filter weights ──
    const float* filter_weights = opts.has_custom_weights
        ? opts.custom_weights
        : opts.filter->weights;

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

    // Geometry correction (rotation + perspective) on demosaiced RGB
    if (out.has_rgb && !opts.geometry.is_identity())
        raw_mono::apply_geometry(result.rgb, opts.geometry);

    // Cache base RGB before chroma denoise
    if (out.has_rgb) {
        out.pre_dehaze_rgb = result.rgb;
        out.base_rgb = result.rgb;
    }

    // Dehaze (on base_rgb, before desaturation)
    if (out.has_rgb && opts.dehaze_strength > 0.0f) {
        raw_mono::dehaze_rgb(out.base_rgb, opts.dehaze_strength, opts.dehaze_distance);
        if (!opts.quiet)
            std::printf("  Dehaze:     strength=%.2f distance=%.2f\n",
                        opts.dehaze_strength, opts.dehaze_distance);
    }

    // Adaptive denoise RGB (structure-adaptive wavelet on YCbCr)
    if (out.has_rgb && opts.adaptive_denoise.is_active()) {
        raw_mono::adaptive_denoise_rgb(out.base_rgb, opts.adaptive_denoise);
        if (!opts.quiet)
            std::printf("  Adaptive denoise RGB\n");
    }

    // Chroma denoise deferred — applied downstream when user sets filter
    // denoise > 0 (preview on-demand or export path).

    // Desaturate to mono (always Rec.709 for TIFF input)
    raw_mono::MonoImage mono;
    if (out.has_rgb)
        mono = raw_mono::desaturate_rgb(out.base_rgb);
    else
        mono = std::move(result.mono);

    // Denoise
    if (opts.denoise) {
        raw_mono::DenoiseParams dp;
        dp.mode = opts.denoise_mode;
        dp.sigma = opts.denoise_sigma;
        dp.strength = opts.denoise_strength;
        dp.edge_aware = opts.denoise_edge_aware;
        dp.nlm_patch = opts.nlm_patch;
        dp.nlm_search = opts.nlm_search;
        const char* mode_str = "wavelet";
        if (dp.mode == raw_mono::DenoiseMode::nlm) mode_str = "NLM";
        else if (dp.mode == raw_mono::DenoiseMode::bm3d) mode_str = "BM3D";
        else if (dp.mode == raw_mono::DenoiseMode::bm3d_gpu) mode_str = "BM3D (GPU)";
        if (!opts.quiet) {
            std::printf("  Denoise:    %s (strength=%.2f, sigma=%s)\n",
                        mode_str, dp.strength,
                        dp.sigma > 0 ? "explicit" : "auto");
        }
        auto t_denoise0 = std::chrono::steady_clock::now();
        mono = raw_mono::denoise(mono, dp);
        if (!opts.quiet) {
            auto t_denoise1 = std::chrono::steady_clock::now();
            std::printf("  Denoise:    %lld ms\n",
                        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(t_denoise1 - t_denoise0).count()));
        }
    }

    // Sharpen
    if (opts.sharpen) {
        raw_mono::CaptureSharpParams sp;
        sp.sigma      = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma : 0.5f;
        sp.iterations = opts.sharpen_iterations;
        sp.damping    = opts.sharpen_damping;
        sp.range_sigma = opts.sharpen_range_sigma;
        sp.verbose    = opts.verbose;
        sp.noise_mask = !opts.no_sharpen_mask;
        sp.iso             = out.metadata.iso;
        sp.bits_per_sample = static_cast<int>(std::ceil(std::log2(out.metadata.white_level + 1.0f)));
        if (!opts.quiet)
            std::printf("  Sharpen:    RL deconv (sigma=%.2f, iter=%d, damp=%.2f%s%s)\n",
                        sp.sigma, sp.iterations, sp.damping,
                        sp.noise_mask ? ", mask=on" : "",
                        sp.range_sigma > 0 ? ", bilateral=on" : "");
        raw_mono::capture_sharpen(mono, sp);
    }

    // Save neutral mono and apply colour filter gain map
    if (out.has_rgb)
        out.filter_neutral = mono;

    if (out.has_rgb && !(filter_weights[0] == filter_weights[1]
                  && filter_weights[1] == filter_weights[2])) {
        raw_mono::apply_direct_gain_map(mono, result.rgb, filter_weights,
                                        1.0f, nullptr, opts.gain_ceiling);
    }

    // Baseline exposure — no WB gain computation for TIFF
    out.baseline_exposure = opts.baseline_exposure;

    // Move results into output struct
    out.mono = std::move(mono);
    out.rgb = std::move(result.rgb);
    out.display_params = raw_mono::compute_display_params(out.mono, opts);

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

    // ── Apply sidecar edits and write output ──
    raw_mono::MaskList masks;
    if (!pi.history.entries.empty() && pi.history.current >= 0) {
        auto& snap = pi.history.entries[pi.history.current].snapshot;
        apply_sidecar_to_display(pi.display_params, snap, pi.opts);
        masks = masks_from_snapshot(snap);
    }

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
