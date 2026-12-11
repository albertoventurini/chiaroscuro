// demosaic_eval — measurement helper for the ground-truth demosaic harness
// (scripts/demosaic_ground_truth.py).  Not part of the Chiaroscuro app.
//
// Two subcommands:
//
//   demosaic_eval bin <raw> <out.tif> [--factor N]
//       Load a Bayer RAW, subtract black, apply camera WB (same stages 3–5 as
//       the main pipeline), then average each N×N block per CFA channel into
//       one full-RGB pixel.  No interpolation is involved, so the result is a
//       genuine full-colour image (at 1/N resolution) in WB'd camera space.
//       Writes float32 RGB TIFF, values divided by the WB'd white level.
//
//   demosaic_eval run <mode> <in.dng> <out.tif> [--lum-weights R,B]
//                                               [--no-xtalk] [--zipper-strength F]
//                                               [--refine-iters N] [--jddcnn-weights P]
//       Run one demosaic mode exactly as pipeline_runner does (stages 3–5 with
//       camera WB, neutral filter, then the demosaic) and write the
//       demosaiced float32 RGB TIFF, values divided by the output white level.
//       Modes: native, amaze-native, ahd-native, libraw, jddcnn, bilinear.
//       Exits with status 3 if jddcnn weights are unavailable (no fallback).

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/demosaic_common.h"
#include "raw_mono/libraw_desat.h"
#include "raw_mono/native_demosaic.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/raw_import.h"
#include "bilinear_demosaic.h"
#include "jddcnn.h"
#include "jddcnn_weights.h"

#include <tiffio.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void write_float_rgb_tiff(const char* path, const float* data, int w, int h,
                          float scale)
{
    TIFF* tif = TIFFOpen(path, "w");
    if (!tif)
        throw std::runtime_error(std::string("cannot open for writing: ") + path);

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 32);
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_NONE);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 64);

    std::vector<float> row(static_cast<size_t>(w) * 3);
    for (int r = 0; r < h; ++r) {
        const float* src = data + static_cast<size_t>(r) * w * 3;
        for (size_t i = 0; i < row.size(); ++i)
            row[i] = src[i] * scale;
        if (TIFFWriteScanline(tif, row.data(), r, 0) < 0) {
            TIFFClose(tif);
            throw std::runtime_error(std::string("write failed: ") + path);
        }
    }
    TIFFClose(tif);
}

// Stages 1, 3, 4, 5 of the main pipeline with its defaults
// (camera WB, min_gain normalisation, neutral filter).
raw_mono::ProcessingBuffer prepare_buffer(raw_mono::RawImage& img)
{
    raw_mono::linearise(img);
    raw_mono::ProcessingBuffer buf = raw_mono::subtract_black(img);
    raw_mono::normalise_channels(buf, img.cam_mul, raw_mono::NormMethod::min_gain);
    return buf;
}

int cmd_bin(int argc, char** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: demosaic_eval bin <raw> <out.tif> [--factor N]\n");
        return 2;
    }
    const char* in = argv[2];
    const char* out = argv[3];
    int factor = 4;
    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--factor") == 0 && i + 1 < argc)
            factor = std::atoi(argv[++i]);
    }
    if (factor < 2 || factor % 2 != 0) {
        std::fprintf(stderr, "--factor must be an even number >= 2\n");
        return 2;
    }

    raw_mono::RawImage img = raw_mono::load_raw(in);
    raw_mono::ProcessingBuffer buf = prepare_buffer(img);

    // Restrict to the active area, aligned to the 2×2 CFA period.
    int x0 = img.active_w > 0 ? img.active_x : 0;
    int y0 = img.active_h > 0 ? img.active_y : 0;
    int aw = img.active_w > 0 ? img.active_w : buf.width;
    int ah = img.active_h > 0 ? img.active_h : buf.height;

    const int ow = aw / factor;
    const int oh = ah / factor;
    std::vector<float> rgb(static_cast<size_t>(ow) * oh * 3, 0.0f);

    for (int by = 0; by < oh; ++by) {
        for (int bx = 0; bx < ow; ++bx) {
            double sum[3] = {0, 0, 0};
            int cnt[3] = {0, 0, 0};
            for (int dy = 0; dy < factor; ++dy) {
                const int r = y0 + by * factor + dy;
                for (int dx = 0; dx < factor; ++dx) {
                    const int c = x0 + bx * factor + dx;
                    int ch = buf.cfa_color(r, c);
                    if (ch == 3) ch = 1;
                    sum[ch] += buf.data[static_cast<size_t>(r) * buf.width + c];
                    ++cnt[ch];
                }
            }
            float* px = &rgb[(static_cast<size_t>(by) * ow + bx) * 3];
            for (int k = 0; k < 3; ++k)
                px[k] = cnt[k] ? static_cast<float>(sum[k] / cnt[k]) : 0.0f;
        }
    }

    write_float_rgb_tiff(out, rgb.data(), ow, oh, 1.0f / buf.white_level);
    std::printf("%s: %dx%d -> %dx%d (factor %d), %s %s, wb=%.3f/%.3f/%.3f\n",
                in, aw, ah, ow, oh, factor, img.make.c_str(), img.model.c_str(),
                img.cam_mul[0], img.cam_mul[1], img.cam_mul[2]);
    return 0;
}

int cmd_run(int argc, char** argv)
{
    if (argc < 5) {
        std::fprintf(stderr,
            "usage: demosaic_eval run <mode> <in.dng> <out.tif>"
            " [--lum-weights R,B] [--no-xtalk] [--jddcnn-weights P]\n");
        return 2;
    }
    const std::string mode = argv[2];
    const char* in = argv[3];
    const char* out = argv[4];

    raw_mono::NativeDemosaicParams np;
    const char* jdd_path = nullptr;
    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lum-weights") == 0 && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%f,%f", &np.lum_weight_r, &np.lum_weight_b) != 2) {
                std::fprintf(stderr, "bad --lum-weights\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--no-xtalk") == 0) {
            np.xtalk_correct = false;
        } else if (std::strcmp(argv[i], "--zipper-strength") == 0 && i + 1 < argc) {
            np.zipper_strength = std::strtof(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--refine-iters") == 0 && i + 1 < argc) {
            np.refine_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--jddcnn-weights") == 0 && i + 1 < argc) {
            jdd_path = argv[++i];
        } else {
            std::fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    raw_mono::RawImage img = raw_mono::load_raw(in);
    raw_mono::DemosaicResult result;

    if (mode == "libraw") {
        result = raw_mono::libraw_demosaic(in, /*preserve_orientation=*/true);
        // LibRaw auto-scales to the 16-bit range.
        result.rgb.white_level = 65535.0f;
    } else {
        raw_mono::ProcessingBuffer buf = prepare_buffer(img);
        if (mode == "native") {
            np.cam_xyz = img.cam_xyz;
            result = raw_mono::bayer_to_mono_native(buf, np);
        } else if (mode == "amaze-native") {
            result = raw_mono::amaze_demosaic_native(buf);
        } else if (mode == "rcd") {
            result = raw_mono::rcd_demosaic_native(buf);
        } else if (mode == "ahd-native") {
            result = raw_mono::ahd_demosaic_native(buf, img.cam_xyz);
        } else if (mode == "bilinear") {
            result = raw_mono::bilinear_demosaic(buf);
        } else if (mode == "jddcnn") {
            std::string wpath = raw_mono::find_jddcnn_weights(jdd_path);
            if (wpath.empty()) {
                std::fprintf(stderr, "jddcnn weights not found\n");
                return 3;
            }
            result = raw_mono::jddcnn_demosaic(buf, wpath);
            if (result.rgb.data.empty()) {
                std::fprintf(stderr, "jddcnn produced no output (non-RGGB CFA?)\n");
                return 3;
            }
        } else {
            std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
            return 2;
        }
        result.rgb.white_level = buf.white_level;

        if (img.active_w > 0 && img.active_h > 0 &&
            (result.rgb.width != img.active_w || result.rgb.height != img.active_h)) {
            float wl = result.rgb.white_level;
            result = raw_mono::crop_demosaic_result(
                result, img.active_x, img.active_y, img.active_w, img.active_h);
            result.rgb.white_level = wl;
        }
    }

    if (!result.has_rgb()) {
        std::fprintf(stderr, "mode %s produced no RGB output\n", mode.c_str());
        return 1;
    }
    write_float_rgb_tiff(out, result.rgb.data.data(), result.rgb.width,
                         result.rgb.height, 1.0f / result.rgb.white_level);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: demosaic_eval bin|run ...\n");
        return 2;
    }
    try {
        if (std::strcmp(argv[1], "bin") == 0) return cmd_bin(argc, argv);
        if (std::strcmp(argv[1], "run") == 0) return cmd_run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "unknown subcommand: %s\n", argv[1]);
    return 2;
}
