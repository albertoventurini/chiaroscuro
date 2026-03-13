#include "pipeline_runner.h"
#include "cli_parser.h"
#include "sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/freq_fusion.h"
#include "raw_mono/residual_fusion.h"
#include "raw_mono/direct_notch_fusion.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/libraw_desat.h"
#include "raw_mono/libraw_hybrid_wavelet.h"

#include "raw_mono/noise_profile.h"
#include "raw_mono/denoise.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"
#include "raw_mono/jpeg_pipeline.h"
#include "raw_mono/auto_exposure.h"
#include "raw_mono/preview.h"
#include "display_processing.h"
#include "edit_history.h"
#include "mask_composite.h"

// Build auto output path: replace extension with suffix + ext
static std::string make_output_path(const char* input, const char* suffix,
                                    const char* ext = ".dng")
{
    std::string out(input);
    auto dot = out.rfind('.');
    if (dot != std::string::npos)
        out = out.substr(0, dot);
    out += suffix;
    out += ext;
    return out;
}

// JPEG pipeline: display processing → JPEG
// If sidecar is loaded, apply the current snapshot's UserParams + masks.
// Apply display chain (with optional masks) and write JPEG.
// dp/masks are the final processing state. mono is consumed (overwritten).
static void write_jpeg_with_masks(raw_mono::MonoImage& mono,
                                  raw_mono::DisplayParams& dp,
                                  raw_mono::MaskList& masks,
                                  const char* out_path,
                                  const char* src_path,
                                  int jpeg_quality)
{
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
    raw_mono::write_jpeg(out_path, mono, jpeg_quality);
    raw_mono::copy_exif_jpeg(src_path, out_path);
}

// Build DisplayParams + MaskList from sidecar and write JPEG (--no-gui path).
static void write_jpeg_from_sidecar(raw_mono::MonoImage& mono,
                                    const Options& opts,
                                    const char* out_path,
                                    const char* src_path,
                                    const SidecarData* sidecar = nullptr)
{
    auto dp = raw_mono::compute_display_params(mono, opts);
    raw_mono::MaskList masks;
    if (sidecar && sidecar->loaded && sidecar->history.current >= 0) {
        auto& snap = sidecar->history.entries[sidecar->history.current].snapshot;
        // Apply sidecar UserParams, respecting CLI overrides
        if (!opts.has_manual_exposure)
            dp.user.ev = snap.params.ev;
        if (!opts.has_manual_contrast)
            dp.user.contrast = snap.params.contrast;
        if (!opts.has_manual_clarity) {
            dp.user.clarity = snap.params.clarity;
            dp.user.clarity_enabled = snap.params.clarity_enabled;
            dp.user.clarity_radius = snap.params.clarity_radius;
        }
        dp.user.base_curve = snap.params.base_curve;
        dp.user.parametric = snap.params.parametric;
        dp.user.crop = snap.params.crop;
        // Rebuild masks from sidecar snapshot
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
    }
    write_jpeg_with_masks(mono, dp, masks, out_path, src_path, opts.jpeg_quality);
}

int run_pipeline(Options opts)
{
    // ── Load sidecar ──
    SidecarData sidecar;
    if (!opts.no_sidecar && opts.input_path)
        sidecar = load_sidecar(opts.input_path, opts);
    // Re-point preset_name to the stable storage (load_sidecar's local
    // was destroyed by return-by-value, so the pointer set inside would dangle).
    if (!sidecar.preset_name_storage.empty())
        opts.preset_name = sidecar.preset_name_storage.c_str();

    // ── Load RAW ──
    raw_mono::RawImage img;
    try {
        img = raw_mono::load_raw(opts.input_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    // --info: print metadata and exit
    if (opts.info_only) {
        print_info(img);
        return 0;
    }

    // ── Determine output path ──
    std::string out_path;
    if (opts.output_path) {
        out_path = opts.output_path;
    } else {
        const char* ext = opts.output_jpeg ? ".jpg" : ".dng";
        out_path = make_output_path(opts.input_path, opts.suffix, ext);
    }

    if (!opts.quiet) {
        std::printf("Input:  %s (%s %s, %dx%d)\n",
                    opts.input_path, img.make.c_str(), img.model.c_str(),
                    img.width, img.height);
    }

    // ── Pipeline ──

    // LibRaw desaturation: completely separate code path — LibRaw handles
    // black sub, WB, demosaic internally; we just desaturate the RGB output.
    // Colour filter is applied post-fusion as a guided gain map.
    if (opts.fusion == Options::FusionMode::libraw) {
        raw_mono::MonoImage mono;
        raw_mono::DemosaicRgbImage libraw_rgb;
        raw_mono::MonoImage libraw_neutral;
        try {
            auto result = raw_mono::libraw_demosaic(opts.input_path);
            mono = std::move(result.mono);
            libraw_rgb = std::move(result.rgb);
            raw_mono::chroma_denoise_rgb(libraw_rgb);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }

        if (opts.verbose) {
            std::printf("  Fusion:     libraw (LibRaw demosaic + Rec.709 desaturation)\n");
            std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                        mono.width, mono.height, opts.output_bits,
                        opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
        }

        // Post-fusion denoise (LibRaw path)
        if (opts.denoise) {
            raw_mono::DenoiseParams dp;
            dp.mode = opts.denoise_mode;
            dp.sigma = opts.denoise_sigma;
            dp.strength = opts.denoise_strength;
            dp.nlm_patch = opts.nlm_patch;
            dp.nlm_search = opts.nlm_search;
            // No noise profile available in libraw path — use explicit sigma
            const char* mode_str = "wavelet";
            if (dp.mode == raw_mono::DenoiseMode::nlm) mode_str = "NLM";
            else if (dp.mode == raw_mono::DenoiseMode::bm3d) mode_str = "BM3D";
            if (!opts.quiet) {
                std::printf("  Denoise:    %s (strength=%.2f, sigma=%s)\n",
                            mode_str, dp.strength,
                            dp.sigma > 0 ? "explicit" : "auto");
            }
            mono = raw_mono::denoise(mono, dp);
            if (opts.verbose) {
                std::printf("  Denoise:    complete\n");
            }
        }

        // Save denoised neutral and apply filter gain map
        libraw_neutral = mono;
        {
            const float* fw = opts.has_custom_weights
                ? opts.custom_weights
                : opts.filter->weights;
            raw_mono::apply_direct_gain_map(mono, libraw_rgb, fw);
        }

        // Capture sharpening (LibRaw path)
        if (opts.sharpen) {
            raw_mono::CaptureSharpParams sp;
            sp.sigma      = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma : 0.5f;
            sp.iterations = opts.sharpen_iterations;
            sp.damping    = opts.sharpen_damping;
            sp.range_sigma = opts.sharpen_range_sigma;
            sp.verbose    = opts.verbose;
            sp.noise_mask = !opts.no_sharpen_mask;
            sp.iso             = img.iso;
            sp.bits_per_sample = static_cast<int>(std::ceil(std::log2(img.white_level + 1.0f)));
            if (opts.sharpen_sigma <= 0.0f && opts.verbose)
                std::printf("  Auto-radius: N/A for LibRaw mode, using default 0.5\n");
            if (!opts.quiet)
                std::printf("  Sharpen:    RL deconv (sigma=%.2f, iter=%d, damp=%.2f%s%s)\n",
                            sp.sigma, sp.iterations, sp.damping,
                            sp.noise_mask ? ", mask=on" : "",
                            sp.range_sigma > 0 ? ", bilateral=on" : "");
            raw_mono::capture_sharpen(mono, sp);
        }

        float baseline_exp = opts.baseline_exposure;
        if (opts.verbose) {
            std::printf("  Baseline:   user=%.2f EV\n", baseline_exp);
        }

        if (!opts.no_gui) {
            auto dp = raw_mono::compute_display_params(mono, opts);
            raw_mono::EditHistory* init_hist = sidecar.loaded ? &sidecar.history : nullptr;
            raw_mono::MaskList masks;
            float ev_offset = raw_mono::show_preview_interactive(
                mono, dp, "raw-mono preview", 1,
                opts.input_path, init_hist, &opts, &masks,
                &libraw_rgb, &libraw_neutral);

            // Re-apply filter at full resolution if the user changed it
            if (dp.user.filter_name != std::string(opts.filter->name)
                || dp.user.filter_strength != 1.0f) {
                mono = libraw_neutral;
                auto* fw = raw_mono::find_filter(dp.user.filter_name);
                if (fw && !(fw->weights[0] == fw->weights[1]
                         && fw->weights[1] == fw->weights[2])) {
                    raw_mono::apply_direct_gain_map(mono, libraw_rgb,
                                                    fw->weights,
                                                    dp.user.filter_strength);
                }
            }

            try {
                if (opts.output_jpeg) {
                    write_jpeg_with_masks(mono, dp, masks, out_path.c_str(),
                                          opts.input_path, opts.jpeg_quality);
                } else {
                    if (!dp.user.crop.is_full())
                        mono = raw_mono::crop_image(mono, dp.user.crop);
                    raw_mono::write_dng(out_path.c_str(), mono, img,
                                        opts.clip, opts.output_bits,
                                        baseline_exp + ev_offset);
                    raw_mono::copy_exif(opts.input_path, out_path.c_str());
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Error writing output: %s\n", e.what());
                return 1;
            }
        } else {
            try {
                if (opts.output_jpeg) {
                    write_jpeg_from_sidecar(mono, opts, out_path.c_str(),
                                            opts.input_path, &sidecar);
                } else {
                    // Apply crop from sidecar if loaded
                    if (sidecar.loaded && sidecar.history.current >= 0) {
                        auto& snap = sidecar.history.entries[sidecar.history.current].snapshot;
                        if (!snap.params.crop.is_full())
                            mono = raw_mono::crop_image(mono, snap.params.crop);
                    }
                    raw_mono::write_dng(out_path.c_str(), mono, img,
                                        opts.clip, opts.output_bits, baseline_exp);
                    raw_mono::copy_exif(opts.input_path, out_path.c_str());
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "Error writing output: %s\n", e.what());
                return 1;
            }
        }

        if (!opts.quiet)
            std::printf("Output: %s\n", out_path.c_str());
        return 0;
    }

    // Stage 4: Linearisation (before black subtraction — see PLAN.md)
    raw_mono::linearise(img);

    // Stage 3: Black level subtraction
    auto buf = raw_mono::subtract_black(img);
    const float raw_white_level = buf.white_level;  // before WB/filter gains

    if (opts.verbose) {
        std::printf("  Black sub:  levels R=%.0f G=%.0f B=%.0f G2=%.0f,"
                    " white=%.1f\n",
                    img.black_level[0], img.black_level[1],
                    img.black_level[2], img.black_level[3],
                    buf.white_level);
    }

    // Stage 5: Channel normalisation
    const float* wb = nullptr;
    bool wb_applied = false;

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
    // Applied after WB normalisation, before colour filter.
    // Uses WB gains only (not filter weights).
    if (opts.noise_profile && opts.noise_eq > 0.0f && wb_applied) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            raw_mono::NoiseEqParams neq;
            neq.coeffs = np.coeffs;
            neq.raw_white_level = raw_white_level;
            neq.strength = opts.noise_eq;

            // WB gains only (not filter weights)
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
                // Show attenuation factors for user info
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

    // Stage 6: Virtual colour filter
    const float* filter_weights = opts.has_custom_weights
        ? opts.custom_weights
        : opts.filter->weights;

    // Apply colour filter in the Bayer domain.
    // Modes that produce demosaiced RGB skip this: they keep buf unfiltered
    // and apply the filter effect post-fusion as a guided gain map on the
    // mono image. This avoids CFA-frequency spatial modulation artefacts.
    bool uses_gain_map = (opts.fusion == Options::FusionMode::libraw_hybrid_wavelet
                       || opts.fusion == Options::FusionMode::amaze_native
                       || opts.fusion == Options::FusionMode::ahd_native
                       || opts.fusion == Options::FusionMode::native);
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
    raw_mono::NoiseAwareParams noise_aware;
    bool noise_profile_loaded = false;

    if (opts.noise_profile && (opts.fusion == Options::FusionMode::adaptive
                              || opts.fusion == Options::FusionMode::frequency
                              || opts.fusion == Options::FusionMode::residual
                              || opts.fusion == Options::FusionMode::direct_notch
                              || opts.fusion == Options::FusionMode::libraw_hybrid_wavelet
                              || opts.fusion == Options::FusionMode::native)) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            noise_profile_loaded = true;
            noise_aware.coeffs = np.coeffs;
            noise_aware.raw_white_level = raw_white_level;
            noise_aware.sigma_factor = opts.noise_sigma;

            // Compute effective gains: wb_gain[ch] * filter_weight[ch]
            // For hybrid modes, buf is neutral (no filter), so eff_gain
            // reflects WB only — the gain map is applied post-fusion.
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

    // Auto-radius estimation (needs CFA structure, must run before fusion)
    float auto_sigma = 0.0f;
    if (opts.sharpen && opts.sharpen_sigma <= 0.0f) {
        auto_sigma = raw_mono::estimate_psf_sigma(buf);
        if (opts.verbose)
            std::printf("  Auto-radius: sigma=%.3f\n", auto_sigma);
    }

    // Stage 7: Bayer-to-mono conversion
    raw_mono::MonoImage mono;

    // For LibRaw hybrid wavelet, pass non-neutral filter weights as
    // desaturation weights.  Neutral weights ({1,1,1}) would produce
    // equal-weight desaturation instead of Rec.709, so pass nullptr.
    const float* desat_weights = nullptr;
    if (opts.fusion == Options::FusionMode::libraw_hybrid_wavelet
        && !(filter_weights[0] == filter_weights[1]
          && filter_weights[1] == filter_weights[2])) {
        desat_weights = filter_weights;  // {R, G, B} — first 3 elements
    }

    // RGB reference and neutral mono for interactive filter switching
    raw_mono::DemosaicRgbImage filter_rgb_ref;
    raw_mono::MonoImage filter_neutral_mono;
    bool filter_interactive = false;

    bool apply_gain_guided = false;
    bool apply_gain_deferred = false;  // true = gain map applied in shared section

    if (opts.fusion == Options::FusionMode::libraw_hybrid_wavelet) {
        // Wire shared thresholds, noise profile, and channel weights
        // Note: opts is const, so we copy the params locally
        auto hwp = opts.hybrid_wavelet_params;
        hwp.lo_threshold = opts.adaptive_params.lo_threshold;
        hwp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            hwp.noise_aware = &noise_aware;
        try {
            mono = raw_mono::libraw_hybrid_wavelet(opts.input_path, buf, hwp,
                                                   nullptr,
                                                   &filter_rgb_ref,
                                                   nullptr);
            raw_mono::chroma_denoise_rgb(filter_rgb_ref);
            filter_interactive = true;
            apply_gain_guided = true;
            apply_gain_deferred = true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        if (opts.verbose) {
            std::printf("  Fusion:     libraw-hybrid-wavelet (strength=%.2f,"
                        " s1=%.2f, scales=%d, lo=%.2f, hi=%.2f%s)\n",
                        hwp.strength,
                        hwp.scale1_strength,
                        hwp.num_scales,
                        hwp.lo_threshold,
                        hwp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_native) {
        filter_rgb_ref = raw_mono::amaze_demosaic_native(buf);
        mono = raw_mono::desaturate_rgb(filter_rgb_ref);
        filter_neutral_mono = mono;
        raw_mono::apply_guided_gain_map(mono, filter_rgb_ref, filter_weights);
        filter_interactive = true;

        if (opts.verbose) {
            std::printf("  Fusion:     amaze-native (clean-room AMaZE + Rec.709)\n");
        }
    } else if (opts.fusion == Options::FusionMode::ahd_native) {
        filter_rgb_ref = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
        mono = raw_mono::desaturate_rgb(filter_rgb_ref);
        filter_neutral_mono = mono;
        raw_mono::apply_guided_gain_map(mono, filter_rgb_ref, filter_weights);

        filter_interactive = true;

        if (opts.verbose) {
            std::printf("  Fusion:     ahd-native (native AHD + Rec.709)\n");
        }
    } else if (opts.fusion == Options::FusionMode::direct_notch) {
        // Wire shared thresholds and noise profile
        auto dnp = opts.direct_notch_params;
        dnp.lo_threshold = opts.adaptive_params.lo_threshold;
        dnp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            dnp.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_direct_notch(buf, dnp);
        if (opts.verbose) {
            std::printf("  Fusion:     direct-notch (scales=%d, lo=%.2f,"
                        " hi=%.2f%s)\n",
                        dnp.num_scales,
                        dnp.lo_threshold,
                        dnp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::residual) {
        // Wire shared adaptive params and noise profile
        auto rp = opts.residual_params;
        rp.adaptive = opts.adaptive_params;
        if (noise_profile_loaded)
            rp.adaptive.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_residual(buf, rp);
        if (opts.verbose) {
            std::printf("  Fusion:     residual (strength=%.2f, scales=%d,"
                        " lo=%.2f, hi=%.2f%s)\n",
                        rp.strength,
                        rp.num_scales,
                        opts.adaptive_params.lo_threshold,
                        opts.adaptive_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
            std::printf("              Pass 1: adaptive (base=%.2f, gs=%.2f,"
                        " rs=%.3f)\n",
                        opts.adaptive_params.base_blend,
                        opts.adaptive_params.grid_suppress,
                        opts.adaptive_params.range_sigma);
            std::printf("              Pass 2: residual wavelet injection"
                        " (%d scales)\n",
                        rp.num_scales);
        }
    } else if (opts.fusion == Options::FusionMode::frequency) {
        // Wire shared thresholds and noise profile
        auto fp = opts.freq_params;
        fp.lo_threshold = opts.adaptive_params.lo_threshold;
        fp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            fp.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_frequency(buf, fp);
        if (opts.verbose) {
            std::printf("  Fusion:     frequency (scales=%d, rb_base=%.2f,"
                        " lo=%.2f, hi=%.2f%s)\n",
                        fp.num_scales,
                        fp.rb_base,
                        fp.lo_threshold,
                        fp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::native) {
        auto np = opts.native_params;
        np.cam_xyz = img.cam_xyz;
        if (noise_profile_loaded)
            np.noise_aware = &noise_aware;

        {
            auto result = raw_mono::bayer_to_mono_native(buf, np);
            mono = std::move(result.mono);
            filter_rgb_ref = std::move(result.rgb);
        }
        raw_mono::chroma_denoise_rgb(filter_rgb_ref);
        filter_interactive = true;
        apply_gain_deferred = true;

        if (opts.verbose) {
            std::printf("  Fusion:     native (lo=%.2f, hi=%.2f, arthresh=%.2f,"
                        " notch=%.2f, lum=%.3f/%.3f, refine=%d%s%s%s)\n",
                        np.lo_threshold,
                        np.hi_threshold,
                        np.arthresh,
                        np.notch_strength,
                        np.lum_weight_r,
                        np.lum_weight_b,
                        np.refine_iters,
                        noise_profile_loaded ? ", noise-aware" : "",
                        np.nyquist_refine ? ", nyquist" : "",
                        np.xtalk_correct ? ", xtalk-correct" : "");
            std::printf("              cd_sharp=%.2f, edge_gamma=%.2f,"
                        " lpf_spread=%.2f, nyq_thresh=%.2f,"
                        " zipper=%.2f/%.4f/%d\n",
                        np.cd_sharpness,
                        np.edge_gamma,
                        np.lpf_spread,
                        np.nyquist_thresh,
                        np.zipper_strength,
                        np.zipper_threshold,
                        np.zipper_iters);
        }
    } else if (opts.fusion == Options::FusionMode::adaptive) {
        auto ap = opts.adaptive_params;
        if (noise_profile_loaded)
            ap.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_adaptive(buf, ap);
        if (opts.verbose) {
            std::printf("  Fusion:     adaptive (base=%.2f, gs=%.2f,"
                        " rs=%.3f, lo=%.2f, hi=%.2f%s)\n",
                        ap.base_blend,
                        ap.grid_suppress,
                        ap.range_sigma,
                        ap.lo_threshold,
                        ap.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else {
        mono = raw_mono::bayer_to_mono(buf,
                                       opts.anti_grid,
                                       opts.anti_grid_kernel,
                                       opts.ag_centre_w,
                                       opts.ag_same_w,
                                       opts.ag_cross_w);
        if (opts.verbose) {
            std::printf("  Fusion:     direct (anti-grid=%.2f, kernel=%d, "
                        "weights=%.2f,%.2f,%.2f)\n",
                        opts.anti_grid, opts.anti_grid_kernel,
                        opts.ag_centre_w, opts.ag_same_w, opts.ag_cross_w);
        }
    }

    if (opts.verbose) {
        std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                    mono.width, mono.height, opts.output_bits,
                    opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
    }

    // ── Post-fusion denoise ──
    if (opts.denoise) {
        raw_mono::DenoiseParams dp;
        dp.mode = opts.denoise_mode;
        dp.sigma = opts.denoise_sigma;
        dp.strength = opts.denoise_strength;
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
        if (!opts.quiet) {
            std::printf("  Denoise:    %s (strength=%.2f, sigma=%s)\n",
                        mode_str, dp.strength,
                        dp.sigma > 0 ? "explicit" : "auto");
        }
        mono = raw_mono::denoise(mono, dp);
        if (opts.verbose) {
            std::printf("  Denoise:    complete\n");
        }
    }

    // ── Post-denoise: save neutral mono and apply colour filter gain map ──
    // Deferred from per-mode blocks so that filter_neutral_mono is denoised
    // and the gain map is derived from chroma-denoised RGB.
    if (filter_interactive)
        filter_neutral_mono = mono;

    if (apply_gain_deferred && !(filter_weights[0] == filter_weights[1]
                             && filter_weights[1] == filter_weights[2])) {
        if (apply_gain_guided)
            raw_mono::apply_guided_gain_map(mono, filter_rgb_ref, filter_weights);
        else
            raw_mono::apply_direct_gain_map(mono, filter_rgb_ref, filter_weights);
    }

    // ── Capture sharpening ──
    if (opts.sharpen) {
        raw_mono::CaptureSharpParams sp;
        sp.sigma      = (opts.sharpen_sigma > 0.0f) ? opts.sharpen_sigma : auto_sigma;
        sp.iterations = opts.sharpen_iterations;
        sp.damping    = opts.sharpen_damping;
        sp.range_sigma = opts.sharpen_range_sigma;
        sp.verbose    = opts.verbose;
        sp.noise_mask = !opts.no_sharpen_mask;
        sp.iso             = img.iso;
        sp.bits_per_sample = static_cast<int>(std::ceil(std::log2(img.white_level + 1.0f)));
        if (!opts.quiet)
            std::printf("  Sharpen:    RL deconv (sigma=%.2f, iter=%d, damp=%.2f%s%s)\n",
                        sp.sigma, sp.iterations, sp.damping,
                        sp.noise_mask ? ", mask=on" : "",
                        sp.range_sigma > 0 ? ", bilateral=on" : "");
        raw_mono::capture_sharpen(mono, sp);
    }

    // ── Compute DNG BaselineExposure ──
    // Auto-component: compensate for WB gain inflation of white_level.
    // After normalisation, white_level is scaled by max_gain, but the
    // average luminance pixel is scaled by a luminance-weighted average
    // of the per-channel gains.  The difference makes the image appear
    // darker than expected in readers that don't auto-expose.
    //
    // We use Rec.709 luminance weights (R=0.2126, G=0.7152, B=0.0722)
    // to approximate how the native demosaic combines channels.  This
    // is more accurate than a simple arithmetic mean of channel gains,
    // because green dominates luminance (~71%) and typically has the
    // lowest WB gain.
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

        // Gain-map modes apply the filter post-fusion, so filter weights
        // don't inflate the Bayer white_level and shouldn't affect baseline.
        if (!uses_gain_map) {
            for (int c = 0; c < 4; ++c)
                eff[c] *= filter_weights[c];
        }

        float max_g = *std::max_element(eff, eff + 4);
        // Luminance-weighted average: eff[0]=R, eff[1]=G, eff[2]=B, eff[3]=G2
        // G and G2 have the same spectral response, average them for the G weight.
        float avg_g = 0.2126f * eff[0]
                    + 0.7152f * 0.5f * (eff[1] + eff[3])
                    + 0.0722f * eff[2];
        if (max_g > avg_g && avg_g > 0.0f)
            auto_baseline = std::log2f(max_g / avg_g);
    }

    float baseline_exp = auto_baseline + opts.baseline_exposure;

    if (opts.verbose) {
        std::printf("  Baseline:   auto=%.2f + user=%.2f = %.2f EV\n",
                    auto_baseline, opts.baseline_exposure, baseline_exp);
    }

    // ── Output ──
    if (!opts.no_gui) {
        auto disp_params = raw_mono::compute_display_params(mono, opts);
        raw_mono::EditHistory* init_hist = sidecar.loaded ? &sidecar.history : nullptr;
        raw_mono::MaskList masks;
        float ev_offset = raw_mono::show_preview_interactive(
            mono, disp_params, "raw-mono preview", img.orientation,
            opts.input_path, init_hist, &opts, &masks,
            filter_interactive ? &filter_rgb_ref : nullptr,
            filter_interactive ? &filter_neutral_mono : nullptr);

        // Re-apply filter at full resolution if the user changed it in the preview
        if (filter_interactive
            && (disp_params.user.filter_name != std::string(opts.filter->name)
                || disp_params.user.filter_strength != 1.0f)) {
            mono = filter_neutral_mono;
            auto* fw = raw_mono::find_filter(disp_params.user.filter_name);
            if (fw && !(fw->weights[0] == fw->weights[1]
                     && fw->weights[1] == fw->weights[2])) {
                raw_mono::apply_direct_gain_map(mono, filter_rgb_ref,
                                                fw->weights,
                                                disp_params.user.filter_strength);
            }
        }

        try {
            if (opts.output_jpeg) {
                write_jpeg_with_masks(mono, disp_params, masks, out_path.c_str(),
                                      opts.input_path, opts.jpeg_quality);
            } else {
                if (!disp_params.user.crop.is_full())
                    mono = raw_mono::crop_image(mono, disp_params.user.crop);
                raw_mono::write_dng(out_path.c_str(), mono, img,
                                    opts.clip, opts.output_bits,
                                    baseline_exp + ev_offset);
                raw_mono::copy_exif(opts.input_path, out_path.c_str());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error writing output: %s\n", e.what());
            return 1;
        }
    } else {
        try {
            if (opts.output_jpeg) {
                write_jpeg_from_sidecar(mono, opts, out_path.c_str(),
                                        opts.input_path, &sidecar);
            } else {
                // Apply crop from sidecar if loaded
                if (sidecar.loaded && sidecar.history.current >= 0) {
                    auto& snap = sidecar.history.entries[sidecar.history.current].snapshot;
                    if (!snap.params.crop.is_full())
                        mono = raw_mono::crop_image(mono, snap.params.crop);
                }
                raw_mono::write_dng(out_path.c_str(), mono, img,
                                    opts.clip, opts.output_bits, baseline_exp);
                raw_mono::copy_exif(opts.input_path, out_path.c_str());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error writing output: %s\n", e.what());
            return 1;
        }
    }

    if (!opts.quiet) {
        std::printf("Output: %s\n", out_path.c_str());
    }

    return 0;
}
