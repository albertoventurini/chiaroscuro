#include "raw_mono/dng_writer.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#include <tiffio.h>

namespace raw_mono {

// Generate a small 8-bit grayscale thumbnail by area-averaging and
// applying gamma 2.2 for display (the main image stays linear).
static std::vector<uint8_t> make_thumbnail(const MonoImage& mono,
                                            float scale,
                                            int& out_w, int& out_h)
{
    const int max_dim = 256;
    float ratio;
    if (mono.width >= mono.height) {
        ratio  = static_cast<float>(mono.width) / max_dim;
        out_w  = max_dim;
        out_h  = std::max(1, static_cast<int>(mono.height / ratio));
    } else {
        ratio  = static_cast<float>(mono.height) / max_dim;
        out_h  = max_dim;
        out_w  = std::max(1, static_cast<int>(mono.width / ratio));
    }

    std::vector<uint8_t> thumb(static_cast<size_t>(out_w) * out_h);

    for (int ty = 0; ty < out_h; ++ty) {
        int sy0 = static_cast<int>(ty * ratio);
        int sy1 = std::min(static_cast<int>((ty + 1) * ratio), mono.height);

        for (int tx = 0; tx < out_w; ++tx) {
            int sx0 = static_cast<int>(tx * ratio);
            int sx1 = std::min(static_cast<int>((tx + 1) * ratio), mono.width);

            float sum = 0.0f;
            int count = 0;
            for (int sy = sy0; sy < sy1; ++sy) {
                for (int sx = sx0; sx < sx1; ++sx) {
                    sum += mono.data[sy * mono.width + sx];
                    ++count;
                }
            }

            float linear = (count > 0) ? (sum / count / scale) : 0.0f;
            linear = std::max(0.0f, std::min(1.0f, linear));

            // Gamma 2.2 for display
            float gamma = std::pow(linear, 1.0f / 2.2f);
            thumb[ty * out_w + tx] = static_cast<uint8_t>(gamma * 255.0f + 0.5f);
        }
    }

    return thumb;
}

void write_dng(const char* path,
               const MonoImage& mono,
               const RawImage& raw,
               ClipMode clip,
               int output_bits,
               float baseline_exposure)
{
    if (mono.data.empty() || mono.width <= 0 || mono.height <= 0)
        throw std::runtime_error("write_dng: empty image");

    // --- Determine scale for float -> integer conversion ---
    float scale;
    if (clip == ClipMode::scale) {
        scale = 0.0f;
        for (float v : mono.data)
            if (v > scale) scale = v;
        if (scale <= 0.0f) scale = 1.0f;
    } else {
        scale = mono.white_level;
        if (scale <= 0.0f) scale = 1.0f;
    }

    const int bits = (output_bits == 8) ? 8 : 16;
    const float max_out = (bits == 16) ? 65535.0f : 255.0f;

    // --- Convert float -> integer for main image ---
    const size_t npix = static_cast<size_t>(mono.width) * mono.height;
    std::vector<uint16_t> main16;
    std::vector<uint8_t>  main8;

    if (bits == 16) {
        main16.resize(npix);
        for (size_t i = 0; i < npix; ++i) {
            float v = mono.data[i] * max_out / scale;
            v = std::max(0.0f, std::min(max_out, v));
            main16[i] = static_cast<uint16_t>(v + 0.5f);
        }
    } else {
        main8.resize(npix);
        for (size_t i = 0; i < npix; ++i) {
            float v = mono.data[i] * max_out / scale;
            v = std::max(0.0f, std::min(max_out, v));
            main8[i] = static_cast<uint8_t>(v + 0.5f);
        }
    }

    // --- Generate thumbnail ---
    int thumb_w = 0, thumb_h = 0;
    auto thumb = make_thumbnail(mono, scale, thumb_w, thumb_h);

    // --- Open TIFF for writing ---
    TIFF* tif = TIFFOpen(path, "w");
    if (!tif)
        throw std::runtime_error(std::string("write_dng: cannot create ") + path);

    // === IFD0: Thumbnail + DNG identification ===

    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, FILETYPE_REDUCEDIMAGE);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<uint32_t>(thumb_w));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<uint32_t>(thumb_h));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(8));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(1));
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_NONE);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, static_cast<uint16_t>(raw.orientation));
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, static_cast<uint32_t>(thumb_h));

    // DNG identification tags
    // DNGVersion is a fixed-count (4) BYTE tag — no count parameter.
    uint8_t dng_ver[] = {1, 4, 0, 0};
    TIFFSetField(tif, TIFFTAG_DNGVERSION, dng_ver);
    TIFFSetField(tif, TIFFTAG_DNGBACKWARDVERSION, dng_ver);

    std::string unique_model = raw.make + " " + raw.model;
    TIFFSetField(tif, TIFFTAG_UNIQUECAMERAMODEL, unique_model.c_str());

    // Exposure compensation hint for DNG readers (e.g. darktable).
    TIFFSetField(tif, TIFFTAG_BASELINEEXPOSURE,
                 static_cast<double>(baseline_exposure));

    // Standard TIFF metadata
    if (!raw.make.empty())
        TIFFSetField(tif, TIFFTAG_MAKE, raw.make.c_str());
    if (!raw.model.empty())
        TIFFSetField(tif, TIFFTAG_MODEL, raw.model.c_str());
    TIFFSetField(tif, TIFFTAG_SOFTWARE, "raw-mono 0.1.0");

    if (raw.timestamp != 0) {
        char datetime[20];
        std::strftime(datetime, sizeof(datetime), "%Y:%m:%d %H:%M:%S",
                      std::localtime(&raw.timestamp));
        TIFFSetField(tif, TIFFTAG_DATETIME, datetime);
    }

    // SubIFD pointer (offset filled in by libtiff after SubIFD is written)
    uint64_t sub_offsets[1] = {0};
    TIFFSetField(tif, TIFFTAG_SUBIFD, static_cast<uint16_t>(1), sub_offsets);

    // Write thumbnail scanlines
    for (int row = 0; row < thumb_h; ++row) {
        if (TIFFWriteScanline(tif, &thumb[row * thumb_w], row) < 0) {
            TIFFClose(tif);
            throw std::runtime_error("write_dng: failed writing thumbnail");
        }
    }

    TIFFWriteDirectory(tif);

    // === SubIFD: Main image (full resolution, linear) ===

    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, static_cast<uint32_t>(0));
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<uint32_t>(mono.width));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<uint32_t>(mono.height));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(bits));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(1));
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_NONE);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, static_cast<uint16_t>(raw.orientation));
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, static_cast<uint32_t>(1));

    // DNG black/white level (our pipeline already subtracts black).
    uint32_t white_lvl = static_cast<uint32_t>(max_out);
    TIFFSetField(tif, TIFFTAG_WHITELEVEL, static_cast<uint16_t>(1), &white_lvl);
    float black_lvl = 0.0f;
    TIFFSetField(tif, TIFFTAG_BLACKLEVEL, static_cast<uint16_t>(1), &black_lvl);

    // Write main image scanlines
    for (int row = 0; row < mono.height; ++row) {
        void* buf = (bits == 16)
            ? static_cast<void*>(&main16[row * mono.width])
            : static_cast<void*>(&main8[row * mono.width]);
        if (TIFFWriteScanline(tif, buf, row) < 0) {
            TIFFClose(tif);
            throw std::runtime_error("write_dng: failed writing image row");
        }
    }

    TIFFWriteDirectory(tif);
    TIFFClose(tif);
}

} // namespace raw_mono
