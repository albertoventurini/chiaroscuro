#ifndef RAW_MONO_RAW_IMAGE_H
#define RAW_MONO_RAW_IMAGE_H

#include <cstdint>
#include <ctime>
#include <string>
#include <vector>

namespace raw_mono {

struct RawImage {
    // Bayer mosaic pixel data (full sensor including margins).
    // Indexed as: data[row * width + col]
    std::vector<uint16_t> data;
    int width  = 0;   // full sensor width
    int height = 0;   // full sensor height

    // Active area within the full sensor data.
    // The demosaic processes the full buffer; output is cropped to this area.
    int active_x = 0;
    int active_y = 0;
    int active_w = 0;
    int active_h = 0;

    // CFA pattern info.
    // 'filters' is the LibRaw-style bitmask encoding the 2x2 Bayer pattern.
    // top_margin / left_margin are the offsets from the full sensor origin
    // to the active area origin — needed to compute correct CFA alignment.
    unsigned filters   = 0;
    int top_margin     = 0;
    int left_margin    = 0;

    // Per-channel black levels, combined from LibRaw's three components:
    // color.black (global) + cblack[ch] (per-channel) + cblack[6+] pattern
    // (per-position, folded into per-channel by CFA mapping).
    // Index by CFA channel: 0=R, 1=G, 2=B, 3=G2.
    float black_level[4] = {};

    // Sensor saturation (white) level.
    float white_level = 0.0f;

    // White balance multipliers.
    float cam_mul[4] = {};   // camera (as-shot) WB
    float pre_mul[4] = {};   // daylight WB
    float cam_xyz[4][3] = {};  // XYZ → Camera colour matrix (DNG ColorMatrix convention)

    // Camera identification.
    std::string make;
    std::string model;

    // Lens identification.
    std::string lens_make;
    std::string lens_model;

    // EXIF shooting parameters.
    float  iso          = 0.0f;
    float  shutter      = 0.0f;   // seconds
    float  aperture     = 0.0f;   // f-number
    float  focal_length = 0.0f;   // mm
    float  focal_length_35 = 0.0f;  // 35 mm equivalent; 0 = unknown
    time_t timestamp    = 0;
    int    orientation  = 1;      // EXIF orientation tag (1 = normal)

    // Return the CFA colour channel index at position (row, col)
    // within the active area.  0=R, 1=G, 2=B, 3=G2.
    int cfa_color(int row, int col) const
    {
        int r = row + top_margin;
        int c = col + left_margin;
        return static_cast<int>(
            (filters >> (((r << 1 & 14) | (c & 1)) << 1)) & 3);
    }
};

// Lightweight metadata subset of RawImage for output stages that don't
// need pixel data (e.g. DNG writing, EXIF copy).
struct RawImageMetadata {
    std::string make;
    std::string model;
    std::string lens_make;
    std::string lens_model;
    time_t timestamp    = 0;
    int    orientation  = 1;
    float  iso          = 0.0f;
    float  white_level  = 0.0f;
    float  focal_length = 0.0f;
    float  focal_length_35 = 0.0f;
    float  aperture     = 0.0f;

    // Populate from a full RawImage.
    static RawImageMetadata from(const RawImage& img) {
        RawImageMetadata m;
        m.make = img.make;
        m.model = img.model;
        m.lens_make = img.lens_make;
        m.lens_model = img.lens_model;
        m.timestamp = img.timestamp;
        m.orientation = img.orientation;
        m.iso = img.iso;
        m.white_level = img.white_level;
        m.focal_length = img.focal_length;
        m.focal_length_35 = img.focal_length_35;
        m.aperture = img.aperture;
        return m;
    }
};

} // namespace raw_mono

#endif // RAW_MONO_RAW_IMAGE_H
