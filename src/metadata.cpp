#include "raw_mono/metadata.h"

#include <stdexcept>
#include <string>

#include <exiv2/exiv2.hpp>

namespace raw_mono {

// Tags that must NOT be copied — they describe the image/file structure
// or are already set correctly by the output writer.
//
// for_jpeg=false (DNG): skip Make, Model, DateTime, Orientation, Software
//   because the DNG writer sets them via libtiff.
// for_jpeg=true (JPEG): allow Make, Model, DateTime, Orientation through
//   because libjpeg sets none of these.
static bool should_skip(const std::string& key, bool for_jpeg = false)
{
    // Only copy from standard EXIF groups; skip manufacturer-specific
    // groups (Exif.Olympus.*, Exif.Nikon.*, Exif.Canon.*, etc.) to
    // avoid MakerNote reconstruction issues.
    bool is_photo = (key.compare(0, 11, "Exif.Photo.") == 0);
    bool is_image = (key.compare(0, 11, "Exif.Image.") == 0);

    if (!is_photo && !is_image)
        return true;

    // MakerNote — large, camera-specific, contains internal offsets
    // that break when copied to a different file.
    if (key == "Exif.Photo.MakerNote")
        return true;

    // Structural TIFF tags — describe the image dimensions/format
    static const char* skip[] = {
        "Exif.Image.ImageWidth",
        "Exif.Image.ImageLength",
        "Exif.Image.BitsPerSample",
        "Exif.Image.Compression",
        "Exif.Image.PhotometricInterpretation",
        "Exif.Image.StripOffsets",
        "Exif.Image.SamplesPerPixel",
        "Exif.Image.RowsPerStrip",
        "Exif.Image.StripByteCounts",
        "Exif.Image.PlanarConfiguration",
        "Exif.Image.SubIFDs",
        "Exif.Image.TileWidth",
        "Exif.Image.TileLength",
        "Exif.Image.TileOffsets",
        "Exif.Image.TileByteCounts",
        "Exif.Image.NewSubfileType",
        "Exif.Image.SubfileType",
        // DNG-specific tags already written by dng_writer
        "Exif.Image.DNGVersion",
        "Exif.Image.DNGBackwardVersion",
        "Exif.Image.UniqueCameraModel",
        // CFA / colour tags — not applicable to monochrome
        "Exif.Image.CFARepeatPatternDim",
        "Exif.Image.CFAPattern",
        "Exif.Photo.CFAPattern",
        "Exif.Image.ColorMatrix1",
        "Exif.Image.ColorMatrix2",
        "Exif.Image.AsShotNeutral",
        "Exif.Image.AsShotWhiteXY",
        "Exif.Image.CalibrationIlluminant1",
        "Exif.Image.CalibrationIlluminant2",
        "Exif.Image.AnalogBalance",
        "Exif.Image.ForwardMatrix1",
        "Exif.Image.ForwardMatrix2",
        "Exif.Image.CameraCalibration1",
        "Exif.Image.CameraCalibration2",
        "Exif.Image.BayerGreenSplit",
        "Exif.Image.BlackLevel",
        "Exif.Image.BlackLevelRepeatDim",
        "Exif.Image.WhiteLevel",
        "Exif.Image.DefaultScale",
        "Exif.Image.DefaultCropOrigin",
        "Exif.Image.DefaultCropSize",
        "Exif.Image.ActiveArea",
        "Exif.Image.LinearizationTable",
        "Exif.Image.OpcodeList1",
        "Exif.Image.OpcodeList2",
        "Exif.Image.OpcodeList3",
        "Exif.Image.NoiseProfile",
        nullptr
    };

    for (const char** p = skip; *p; ++p) {
        if (key == *p)
            return true;
    }

    // Tags written by the DNG writer — skip for DNG, allow for JPEG
    if (!for_jpeg) {
        if (key == "Exif.Image.Make"  || key == "Exif.Image.Model" ||
            key == "Exif.Image.Software" || key == "Exif.Image.DateTime" ||
            key == "Exif.Image.Orientation")
            return true;
    }

    return false;
}

void copy_exif(const char* src_path, const char* dst_path)
{
    // Read metadata from source RAW
    auto src = Exiv2::ImageFactory::open(src_path);
    src->readMetadata();
    const Exiv2::ExifData& src_exif = src->exifData();

    if (src_exif.empty())
        return;  // nothing to copy

    // Open destination DNG and read its existing metadata
    auto dst = Exiv2::ImageFactory::open(dst_path);
    dst->readMetadata();
    Exiv2::ExifData& dst_exif = dst->exifData();

    // Copy non-structural EXIF tags from standard groups only
    for (const auto& tag : src_exif) {
        const std::string& key = tag.key();

        if (should_skip(key))
            continue;

        dst_exif[key] = tag.value();
    }

    dst->writeMetadata();
}

void copy_exif_jpeg(const char* src_path, const char* dst_path)
{
    auto src = Exiv2::ImageFactory::open(src_path);
    src->readMetadata();
    const Exiv2::ExifData& src_exif = src->exifData();

    if (src_exif.empty())
        return;

    auto dst = Exiv2::ImageFactory::open(dst_path);
    dst->readMetadata();
    Exiv2::ExifData& dst_exif = dst->exifData();

    for (const auto& tag : src_exif) {
        const std::string& key = tag.key();

        if (should_skip(key, /*for_jpeg=*/true))
            continue;

        dst_exif[key] = tag.value();
    }

    // Pixels are already rotated to display orientation — override tag
    dst_exif["Exif.Image.Orientation"] = uint16_t(1);

    // Set Software tag (libjpeg doesn't write one)
    dst_exif["Exif.Image.Software"] = "raw-mono";

    dst->writeMetadata();
}

} // namespace raw_mono
