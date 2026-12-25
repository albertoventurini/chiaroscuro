#include "raw_mono/tiff_import.h"
#include "raw_mono/demosaic_common.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <tiffio.h>
#include <exiv2/exiv2.hpp>

namespace raw_mono {

// ─────────────────────────────────────────────────────────────────────────────
// detect_input_type() — classify file by extension
// ─────────────────────────────────────────────────────────────────────────────

InputFileType detect_input_type(const char* path)
{
    if (!path) return InputFileType::unknown;

    const char* dot = std::strrchr(path, '.');
    if (!dot) return InputFileType::unknown;

    // Lower-case the extension for comparison
    std::string ext(dot + 1);
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (ext == "tif" || ext == "tiff")
        return InputFileType::tiff;

    // Known RAW extensions
    static const char* raw_exts[] = {
        "orf", "cr3", "cr2", "nef", "arw", "raf", "rw2", "dng",
        "pef", "srw", "3fr", "mrw", "iiq", "raw", "rwl", "sr2",
        nullptr
    };
    for (const char** p = raw_exts; *p; ++p) {
        if (ext == *p) return InputFileType::raw;
    }

    return InputFileType::unknown;
}

// ─────────────────────────────────────────────────────────────────────────────
// EXIF extraction via exiv2
// ─────────────────────────────────────────────────────────────────────────────

static RawImageMetadata read_tiff_exif(const char* path)
{
    RawImageMetadata meta;
    meta.orientation = 1;  // default: normal

    try {
        auto image = Exiv2::ImageFactory::open(path);
        image->readMetadata();
        const Exiv2::ExifData& exif = image->exifData();

        if (exif.empty()) return meta;

        auto get_string = [&](const char* key) -> std::string {
            auto it = exif.findKey(Exiv2::ExifKey(key));
            if (it != exif.end()) return it->toString();
            return {};
        };

        auto get_float = [&](const char* key) -> float {
            auto it = exif.findKey(Exiv2::ExifKey(key));
            if (it != exif.end()) return it->toFloat();
            return 0.0f;
        };

        auto get_int = [&](const char* key) -> int64_t {
            auto it = exif.findKey(Exiv2::ExifKey(key));
#if EXIV2_TEST_VERSION(0,28,0)
            if (it != exif.end()) return it->toInt64();
#else
            if (it != exif.end()) return static_cast<int64_t>(it->toLong());
#endif
            return 0;
        };

        meta.make = get_string("Exif.Image.Make");
        meta.model = get_string("Exif.Image.Model");
        meta.lens_make = get_string("Exif.Photo.LensMake");
        meta.lens_model = get_string("Exif.Photo.LensModel");
        meta.iso = get_float("Exif.Photo.ISOSpeedRatings");
        meta.focal_length = get_float("Exif.Photo.FocalLength");
        meta.focal_length_35 = get_float("Exif.Photo.FocalLengthIn35mmFilm");
        meta.aperture = get_float("Exif.Photo.FNumber");

        int64_t orient = get_int("Exif.Image.Orientation");
        if (orient >= 1 && orient <= 8)
            meta.orientation = static_cast<int>(orient);

        // Timestamp from DateTimeOriginal or DateTime
        std::string dt = get_string("Exif.Photo.DateTimeOriginal");
        if (dt.empty()) dt = get_string("Exif.Image.DateTime");
        if (dt.size() >= 19) {
            struct tm tm = {};
            if (std::sscanf(dt.c_str(), "%d:%d:%d %d:%d:%d",
                            &tm.tm_year, &tm.tm_mon, &tm.tm_mday,
                            &tm.tm_hour, &tm.tm_min, &tm.tm_sec) == 6) {
                tm.tm_year -= 1900;
                tm.tm_mon  -= 1;
                meta.timestamp = std::mktime(&tm);
            }
        }

        // Shutter speed (ExposureTime)
        {
            auto it = exif.findKey(Exiv2::ExifKey("Exif.Photo.ExposureTime"));
            if (it != exif.end()) {
                Exiv2::Rational r = it->toRational();
                if (r.second != 0)
                    meta.white_level = 0.0f; // will be set from pixel data
            }
        }

    } catch (...) {
        // EXIF extraction is best-effort; proceed with defaults
    }

    return meta;
}

// ─────────────────────────────────────────────────────────────────────────────
// load_tiff() — read TIFF into DemosaicResult
// ─────────────────────────────────────────────────────────────────────────────

TiffImportResult load_tiff(const char* path)
{
    TIFF* tif = TIFFOpen(path, "r");
    if (!tif)
        throw std::runtime_error(std::string("load_tiff: cannot open '") + path + "'");

    // Read structural tags
    uint32_t width = 0, height = 0;
    uint16_t spp = 1, bps = 8, fmt = SAMPLEFORMAT_UINT;
    uint16_t photometric = PHOTOMETRIC_MINISBLACK;
    uint16_t planar = PLANARCONFIG_CONTIG;
    uint16_t orientation = 1;

    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &width);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    TIFFGetField(tif, TIFFTAG_SAMPLEFORMAT, &fmt);
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC, &photometric);
    TIFFGetField(tif, TIFFTAG_PLANARCONFIG, &planar);
    if (TIFFGetField(tif, TIFFTAG_ORIENTATION, &orientation))
        ; // got it
    else
        orientation = 1;

    if (width == 0 || height == 0) {
        TIFFClose(tif);
        throw std::runtime_error("load_tiff: image has zero dimensions");
    }

    // Validate photometric interpretation
    if (photometric != PHOTOMETRIC_MINISBLACK &&
        photometric != PHOTOMETRIC_MINISWHITE &&
        photometric != PHOTOMETRIC_RGB) {
        TIFFClose(tif);
        throw std::runtime_error(
            "load_tiff: unsupported photometric interpretation (only RGB and grayscale supported)");
    }

    // Validate bits per sample
    if (bps != 8 && bps != 16 && bps != 32) {
        TIFFClose(tif);
        throw std::runtime_error(
            "load_tiff: unsupported bits per sample " + std::to_string(bps) +
            " (only 8, 16, or 32 supported)");
    }

    if (bps == 32 && fmt != SAMPLEFORMAT_IEEEFP) {
        TIFFClose(tif);
        throw std::runtime_error("load_tiff: 32-bit TIFF must be floating-point");
    }

    // Warn about extra channels (alpha) — we'll ignore them
    const int channels_used = (photometric == PHOTOMETRIC_RGB) ? 3 : 1;
    if (spp > static_cast<uint16_t>(channels_used)) {
        std::fprintf(stderr, "load_tiff: ignoring %d extra channel(s)\n",
                     spp - channels_used);
    }

    // Check for multi-page
    {
        int dirs = 0;
        do { ++dirs; } while (TIFFReadDirectory(tif));
        if (dirs > 1)
            std::fprintf(stderr, "load_tiff: multi-page TIFF (%d pages), reading first page only\n", dirs);
        TIFFSetDirectory(tif, 0);
    }

    // Determine white level from bit depth
    float white_level;
    if (bps == 8)       white_level = 255.0f;
    else if (bps == 16) white_level = 65535.0f;
    else                white_level = 1.0f;  // 32-bit float, assume [0,1]; adjusted below

    // Read pixel data
    const bool is_rgb = (channels_used == 3);
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<float> pixels(npix * (is_rgb ? 3 : 1));

    const bool tiled = TIFFIsTiled(tif);
    const tmsize_t scanline_size = TIFFScanlineSize(tif);

    if (tiled) {
        // Tiled TIFF reading
        uint32_t tw = 0, th = 0;
        TIFFGetField(tif, TIFFTAG_TILEWIDTH, &tw);
        TIFFGetField(tif, TIFFTAG_TILELENGTH, &th);

        std::vector<uint8_t> tile_buf(TIFFTileSize(tif));

        for (uint32_t ty = 0; ty < height; ty += th) {
            for (uint32_t tx = 0; tx < width; tx += tw) {
                tmsize_t read = TIFFReadTile(tif, tile_buf.data(), tx, ty, 0, 0);
                if (read < 0) {
                    TIFFClose(tif);
                    throw std::runtime_error("load_tiff: failed reading tile");
                }

                uint32_t ey = std::min(ty + th, height);
                uint32_t ex = std::min(tx + tw, width);

                for (uint32_t y = ty; y < ey; ++y) {
                    for (uint32_t x = tx; x < ex; ++x) {
                        size_t tile_off = ((y - ty) * tw + (x - tx)) * spp;
                        size_t dst_idx;

                        if (is_rgb) {
                            dst_idx = (static_cast<size_t>(y) * width + x) * 3;
                            for (int c = 0; c < 3; ++c) {
                                size_t src_off = tile_off + c;
                                if (bps == 8)
                                    pixels[dst_idx + c] = static_cast<float>(tile_buf[src_off]);
                                else if (bps == 16)
                                    pixels[dst_idx + c] = static_cast<float>(
                                        reinterpret_cast<const uint16_t*>(tile_buf.data())[
                                            (y - ty) * tw * spp + (x - tx) * spp + c]);
                                else
                                    pixels[dst_idx + c] =
                                        reinterpret_cast<const float*>(tile_buf.data())[
                                            (y - ty) * tw * spp + (x - tx) * spp + c];
                            }
                        } else {
                            dst_idx = static_cast<size_t>(y) * width + x;
                            size_t src_off = tile_off;
                            if (bps == 8)
                                pixels[dst_idx] = static_cast<float>(tile_buf[src_off]);
                            else if (bps == 16)
                                pixels[dst_idx] = static_cast<float>(
                                    reinterpret_cast<const uint16_t*>(tile_buf.data())[
                                        (y - ty) * tw * spp + (x - tx) * spp]);
                            else
                                pixels[dst_idx] =
                                    reinterpret_cast<const float*>(tile_buf.data())[
                                        (y - ty) * tw * spp + (x - tx) * spp];
                        }
                    }
                }
            }
        }
    } else if (planar == PLANARCONFIG_SEPARATE && is_rgb) {
        // Planar RGB: each channel stored as separate planes
        std::vector<uint8_t> row_buf(scanline_size);
        for (uint16_t ch = 0; ch < 3; ++ch) {
            for (uint32_t y = 0; y < height; ++y) {
                if (TIFFReadScanline(tif, row_buf.data(), y, ch) < 0) {
                    TIFFClose(tif);
                    throw std::runtime_error("load_tiff: failed reading scanline");
                }
                for (uint32_t x = 0; x < width; ++x) {
                    size_t dst_idx = (static_cast<size_t>(y) * width + x) * 3 + ch;
                    if (bps == 8)
                        pixels[dst_idx] = static_cast<float>(row_buf[x]);
                    else if (bps == 16)
                        pixels[dst_idx] = static_cast<float>(
                            reinterpret_cast<const uint16_t*>(row_buf.data())[x]);
                    else
                        pixels[dst_idx] =
                            reinterpret_cast<const float*>(row_buf.data())[x];
                }
            }
        }
    } else {
        // Contiguous stripped (most common case)
        std::vector<uint8_t> row_buf(scanline_size);
        for (uint32_t y = 0; y < height; ++y) {
            if (TIFFReadScanline(tif, row_buf.data(), y) < 0) {
                TIFFClose(tif);
                throw std::runtime_error("load_tiff: failed reading scanline");
            }

            if (is_rgb) {
                for (uint32_t x = 0; x < width; ++x) {
                    size_t dst_idx = (static_cast<size_t>(y) * width + x) * 3;
                    for (int c = 0; c < 3; ++c) {
                        size_t src_off = x * spp + c;
                        if (bps == 8)
                            pixels[dst_idx + c] = static_cast<float>(row_buf[src_off]);
                        else if (bps == 16)
                            pixels[dst_idx + c] = static_cast<float>(
                                reinterpret_cast<const uint16_t*>(row_buf.data())[
                                    x * spp + c]);
                        else
                            pixels[dst_idx + c] =
                                reinterpret_cast<const float*>(row_buf.data())[
                                    x * spp + c];
                    }
                }
            } else {
                for (uint32_t x = 0; x < width; ++x) {
                    size_t dst_idx = static_cast<size_t>(y) * width + x;
                    if (bps == 8) {
                        float v = static_cast<float>(row_buf[x * spp]);
                        if (photometric == PHOTOMETRIC_MINISWHITE)
                            v = 255.0f - v;
                        pixels[dst_idx] = v;
                    } else if (bps == 16) {
                        float v = static_cast<float>(
                            reinterpret_cast<const uint16_t*>(row_buf.data())[x * spp]);
                        if (photometric == PHOTOMETRIC_MINISWHITE)
                            v = 65535.0f - v;
                        pixels[dst_idx] = v;
                    } else {
                        float v = reinterpret_cast<const float*>(row_buf.data())[x * spp];
                        if (photometric == PHOTOMETRIC_MINISWHITE)
                            v = 1.0f - v;
                        pixels[dst_idx] = v;
                    }
                }
            }
        }
    }

    TIFFClose(tif);

    // For 32-bit float, scan for actual max if it exceeds 1.0
    if (bps == 32) {
        float max_val = 0.0f;
        for (float v : pixels)
            if (v > max_val) max_val = v;
        if (max_val > 1.5f)
            white_level = max_val;  // data not in [0,1] range
    }

    // Handle MINISWHITE for RGB (rare but handle it)
    if (is_rgb && photometric == PHOTOMETRIC_MINISWHITE) {
        for (float& v : pixels)
            v = white_level - v;
    }

    // Build result
    TiffImportResult result;

    if (is_rgb) {
        DemosaicRgbImage rgb;
        rgb.width = static_cast<int>(width);
        rgb.height = static_cast<int>(height);
        rgb.white_level = white_level;
        rgb.data = std::move(pixels);

        MonoImage mono = desaturate_rgb(rgb);
        result.demosaic = DemosaicResult{std::move(mono), std::move(rgb)};
    } else {
        MonoImage mono;
        mono.width = static_cast<int>(width);
        mono.height = static_cast<int>(height);
        mono.white_level = white_level;
        mono.data = std::move(pixels);

        result.demosaic = DemosaicResult{std::move(mono), DemosaicRgbImage{}};
    }

    // Extract EXIF metadata
    result.metadata = read_tiff_exif(path);
    result.metadata.white_level = result.demosaic.mono.white_level;
    if (orientation >= 1 && orientation <= 8)
        result.metadata.orientation = orientation;

    return result;
}

} // namespace raw_mono
