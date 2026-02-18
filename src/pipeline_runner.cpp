#include "pipeline_runner.h"
#include "cli_parser.h"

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
#include "raw_mono/amaze_desat.h"
#include "raw_mono/amaze_hybrid.h"
#include "raw_mono/amaze_hybrid_wavelet.h"

#include "raw_mono/noise_profile.h"
#include "raw_mono/denoise.h"
#include "raw_mono/capture_sharpen.h"
#include "raw_mono/auto_radius.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"
#include "raw_mono/jpeg_pipeline.h"
#include "raw_mono/auto_exposure.h"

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

// JPEG pipeline: auto-exposure → tone curve → clarity → sRGB gamma → JPEG
static void write_jpeg_output(raw_mono::MonoImage& mono,
                              const Options& opts,
                              const char* out_path,
                              const char* src_path)
{
    // ── Auto-exposure (JPEG only -- DNG uses BaselineExposure metadata) ──
    float contrast = 0.0f;
    float black_point = 0.0f;
    if (opts.has_manual_exposure) {
        float gain = std::pow(2.0f, opts.exposure_ev);
        raw_mono::apply_exposure(mono, gain);
        if (opts.verbose)
            std::printf("  Exposure:   manual %+.2f EV (gain %.2f)\n",
                        opts.exposure_ev, gain);
    } else if (!opts.no_auto_exposure) {
        auto ae = raw_mono::compute_auto_exposure(mono);
        raw_mono::apply_exposure(mono, ae.gain);
        contrast = ae.contrast;
        black_point = ae.black_point;
        if (opts.verbose)
            std::printf("  Auto-exposure: %+.2f EV (gain %.2f), "
                        "scene DR %.1f stops, contrast %+.2f\n"
                        "    Zone V at %.0f, Zone III at %.0f, "
                        "Zone VII at %.0f\n",
                        ae.exposure_ev, ae.gain, ae.scene_dr,
                        ae.contrast, ae.zone_v, ae.zone_iii,
                        ae.zone_vii);
    }

    raw_mono::ToneCurve tc;
    raw_mono::apply_tone_curve(mono, tc, black_point, 1.0f, contrast);
    if (opts.clarity != 0.0f)
        raw_mono::apply_clarity(mono, opts.clarity, opts.clarity_radius);
    raw_mono::apply_srgb_gamma(mono);
    raw_mono::write_jpeg(out_path, mono, opts.jpeg_quality);
    raw_mono::copy_exif_jpeg(src_path, out_path);
}

int run_pipeline(const Options& opts)
{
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

    // AHD + desaturation: completely separate code path — LibRaw handles
    // black sub, WB, demosaic internally; we just desaturate the RGB output.
    // (LibRaw 0.21 falls back to AHD when AMaZE quality=10 is requested.)
    if (opts.fusion == Options::FusionMode::ahd) {
        raw_mono::MonoImage mono;
        try {
            mono = raw_mono::amaze_desaturate(opts.input_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }

        if (opts.verbose) {
            std::printf("  Fusion:     ahd (AHD demosaic + Rec.709 desaturation)\n");
            std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                        mono.width, mono.height, opts.output_bits,
                        opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
        }

        // Capture sharpening (AMaZE path)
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
                std::printf("  Auto-radius: N/A for AMaZE mode, using default 0.5\n");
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

        try {
            if (opts.output_jpeg) {
                write_jpeg_output(mono, opts, out_path.c_str(),
                                  opts.input_path);
            } else {
                raw_mono::write_dng(out_path.c_str(), mono, img,
                                    opts.clip, opts.output_bits, baseline_exp);
                raw_mono::copy_exif(opts.input_path, out_path.c_str());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error writing output: %s\n", e.what());
            return 1;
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

    // Hybrid modes operate on neutral (camera-WB) data: the colour filter
    // effect is applied post-fusion via a per-pixel gain map derived from
    // AMaZE RGB.  Non-hybrid modes apply the filter in the Bayer domain.
    // LibRaw hybrid modes skip the Bayer-domain filter and use a gain map;
    // native hybrid modes apply the filter in the Bayer domain (the whole point).
    bool is_libraw_hybrid = (opts.fusion == Options::FusionMode::ahd_hybrid ||
                             opts.fusion == Options::FusionMode::ahd_hybrid_wavelet);

    if (!is_libraw_hybrid)
        raw_mono::apply_colour_filter(buf, filter_weights);

    if (opts.verbose) {
        if (opts.has_custom_weights) {
            std::printf("  Filter:     custom (%.2f, %.2f, %.2f)%s\n",
                        filter_weights[0], filter_weights[1], filter_weights[2],
                        is_libraw_hybrid ? " (gain map)" : "");
        } else {
            std::printf("  Filter:     %.*s (%.2f, %.2f, %.2f)%s\n",
                        static_cast<int>(opts.filter->name.size()),
                        opts.filter->name.data(),
                        filter_weights[0], filter_weights[1], filter_weights[2],
                        is_libraw_hybrid ? " (gain map)" : "");
        }
    }

    // ── Noise profile lookup ──
    raw_mono::NoiseAwareParams noise_aware;
    bool noise_profile_loaded = false;

    if (opts.noise_profile && (opts.fusion == Options::FusionMode::adaptive
                              || opts.fusion == Options::FusionMode::frequency
                              || opts.fusion == Options::FusionMode::residual
                              || opts.fusion == Options::FusionMode::direct_notch
                              || opts.fusion == Options::FusionMode::ahd_hybrid_wavelet
                              || opts.fusion == Options::FusionMode::amaze_native_hybrid_wavelet
                              || opts.fusion == Options::FusionMode::amaze_native_hybrid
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
                noise_aware.eff_gain[c] = is_libraw_hybrid
                    ? wb_gain[c]
                    : wb_gain[c] * filter_weights[c];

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
    std::vector<float> gain_map;

    if (opts.fusion == Options::FusionMode::ahd_hybrid_wavelet) {
        // Wire shared thresholds, noise profile, and channel weights
        // Note: opts is const, so we copy the params locally
        auto hwp = opts.hybrid_wavelet_params;
        hwp.lo_threshold = opts.adaptive_params.lo_threshold;
        hwp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            hwp.noise_aware = &noise_aware;
        hwp.channel_weights = filter_weights;

        try {
            mono = raw_mono::amaze_hybrid_wavelet(opts.input_path, buf, hwp,
                                                   &gain_map);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        if (opts.verbose) {
            std::printf("  Fusion:     ahd-hybrid-wavelet (strength=%.2f,"
                        " s1=%.2f, scales=%d, lo=%.2f, hi=%.2f%s)\n",
                        hwp.strength,
                        hwp.scale1_strength,
                        hwp.num_scales,
                        hwp.lo_threshold,
                        hwp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::ahd_hybrid) {
        raw_mono::AmazeHybridParams hybrid_params;
        hybrid_params.channel_weights = filter_weights;
        try {
            mono = raw_mono::amaze_hybrid(opts.input_path, buf, hybrid_params,
                                           &gain_map);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        if (opts.verbose) {
            std::printf("  Fusion:     ahd-hybrid (AHD base + genuine detail)\n");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_native_hybrid_wavelet) {
        auto hwp = opts.hybrid_wavelet_params;
        hwp.lo_threshold = opts.adaptive_params.lo_threshold;
        hwp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            hwp.noise_aware = &noise_aware;
        // No channel_weights — filter already applied in Bayer domain

        auto rgb = raw_mono::amaze_demosaic_native(buf);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_hybrid_wavelet_from_rgb(rgb, buf, hwp, nullptr);

        if (opts.verbose) {
            std::printf("  Fusion:     amaze-native-hybrid-wavelet (strength=%.2f,"
                        " s1=%.2f, scales=%d, lo=%.2f, hi=%.2f%s)\n",
                        hwp.strength,
                        hwp.scale1_strength,
                        hwp.num_scales,
                        hwp.lo_threshold,
                        hwp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_native_hybrid) {
        raw_mono::AmazeHybridParams hp;  // no channel_weights
        auto rgb = raw_mono::amaze_demosaic_native(buf);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_hybrid_from_rgb(rgb, buf, hp, nullptr);

        if (opts.verbose) {
            std::printf("  Fusion:     amaze-native-hybrid (AMaZE native + genuine detail)\n");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_native) {
        auto rgb = raw_mono::amaze_demosaic_native(buf);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_desaturate_rgb(rgb);

        if (opts.verbose) {
            std::printf("  Fusion:     amaze-native (clean-room AMaZE + Rec.709)\n");
        }
    } else if (opts.fusion == Options::FusionMode::ahd_native_hybrid_wavelet) {
        auto hwp = opts.hybrid_wavelet_params;
        hwp.lo_threshold = opts.adaptive_params.lo_threshold;
        hwp.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            hwp.noise_aware = &noise_aware;

        auto rgb = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_hybrid_wavelet_from_rgb(rgb, buf, hwp, nullptr);

        if (opts.verbose) {
            std::printf("  Fusion:     ahd-native-hybrid-wavelet (strength=%.2f,"
                        " s1=%.2f, scales=%d, lo=%.2f, hi=%.2f%s)\n",
                        hwp.strength,
                        hwp.scale1_strength,
                        hwp.num_scales,
                        hwp.lo_threshold,
                        hwp.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::ahd_native_hybrid) {
        raw_mono::AmazeHybridParams hp;
        auto rgb = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_hybrid_from_rgb(rgb, buf, hp, nullptr);

        if (opts.verbose) {
            std::printf("  Fusion:     ahd-native-hybrid (AHD native + genuine detail)\n");
        }
    } else if (opts.fusion == Options::FusionMode::ahd_native) {
        auto rgb = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
        raw_mono::apply_camera_to_srgb(rgb, img.cam_xyz);
        mono = raw_mono::amaze_desaturate_rgb(rgb);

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
        np.lo_threshold = opts.adaptive_params.lo_threshold;
        np.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            np.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_native(buf, np);
        if (opts.verbose) {
            std::printf("  Fusion:     native (lo=%.2f, hi=%.2f, arthresh=%.2f%s%s)\n",
                        np.lo_threshold,
                        np.hi_threshold,
                        np.arthresh,
                        noise_profile_loaded ? ", noise-aware" : "",
                        np.nyquist_refine ? ", nyquist" : "");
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

    // ── Apply colour gain map (hybrid modes only) ──
    // The gain map applies the colour filter effect as a smooth per-pixel
    // multiplier derived from AMaZE RGB.  Applied before denoise so that
    // BM3D cleans up any noise in the gain map together with sensor noise.
    if (!gain_map.empty()) {
        const float wl = mono.white_level;
        for (size_t i = 0; i < gain_map.size(); ++i) {
            mono.data[i] *= gain_map[i];
            mono.data[i] = std::clamp(mono.data[i], 0.0f, wl);
        }
        if (opts.verbose)
            std::printf("  Gain map:   applied (%zu pixels)\n", gain_map.size());
        gain_map.clear();  // free memory before denoise
    }

    // ── Post-fusion denoise ──
    if (opts.denoise) {
        raw_mono::DenoiseParams dp;
        dp.sigma = opts.denoise_sigma;
        dp.strength = opts.denoise_strength;
        if (noise_profile_loaded) {
            dp.noise_coeffs = &noise_aware.coeffs;
            dp.raw_white_level = raw_white_level;
            for (int c = 0; c < 4; ++c)
                dp.eff_gain[c] = noise_aware.eff_gain[c];
        }
        if (!opts.quiet) {
            std::printf("  Denoise:    BM3D (strength=%.2f, sigma=%s)\n",
                        dp.strength,
                        dp.sigma > 0 ? "explicit" : "auto");
        }
        mono = raw_mono::denoise_bm3d(mono, dp);
        if (opts.verbose) {
            std::printf("  Denoise:    complete\n");
        }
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
    // average Bayer pixel (across RGGB) is scaled by avg_gain.  The
    // difference makes the image appear darker than expected in readers
    // that don't auto-expose (e.g. darktable).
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

        // Hybrid modes: filter is applied via gain map (avg gain ~1.0 on
        // neutral scenes), so only WB contributes to systematic darkening.
        if (!is_libraw_hybrid) {
            for (int c = 0; c < 4; ++c)
                eff[c] *= filter_weights[c];
        }

        float max_g = *std::max_element(eff, eff + 4);
        float avg_g = (eff[0] + eff[1] + eff[2] + eff[3]) / 4.0f;
        if (max_g > avg_g && avg_g > 0.0f)
            auto_baseline = std::log2f(max_g / avg_g);
    }

    float baseline_exp = auto_baseline + opts.baseline_exposure;

    if (opts.verbose) {
        std::printf("  Baseline:   auto=%.2f + user=%.2f = %.2f EV\n",
                    auto_baseline, opts.baseline_exposure, baseline_exp);
    }

    // ── Output ──
    try {
        if (opts.output_jpeg) {
            write_jpeg_output(mono, opts, out_path.c_str(),
                              opts.input_path);
        } else {
            // DNG output (existing behaviour)
            raw_mono::write_dng(out_path.c_str(), mono, img,
                                opts.clip, opts.output_bits, baseline_exp);
            raw_mono::copy_exif(opts.input_path, out_path.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error writing output: %s\n", e.what());
        return 1;
    }

    if (!opts.quiet) {
        std::printf("Output: %s\n", out_path.c_str());
    }

    return 0;
}
