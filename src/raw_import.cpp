#include "raw_mono/raw_import.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include <libraw/libraw.h>

namespace raw_mono {

// ---------------------------------------------------------------------------
// cfa_color — re-implements LibRaw's FC() for standard Bayer patterns.
// ---------------------------------------------------------------------------
int RawImage::cfa_color(int row, int col) const
{
    int r = row + top_margin;
    int c = col + left_margin;
    return static_cast<int>(
        (filters >> (((r << 1 & 14) | (c & 1)) << 1)) & 3);
}

// ---------------------------------------------------------------------------
// load_raw
// ---------------------------------------------------------------------------
RawImage load_raw(const char* path)
{
    LibRaw raw;

    // Open file.
    int ret = raw.open_file(path);
    if (ret != LIBRAW_SUCCESS) {
        throw std::runtime_error(
            std::string("Failed to open RAW file: ") + libraw_strerror(ret));
    }

    // Unpack raw sensor data.
    ret = raw.unpack();
    if (ret != LIBRAW_SUCCESS) {
        raw.recycle();
        throw std::runtime_error(
            std::string("Failed to unpack RAW data: ") + libraw_strerror(ret));
    }

    // Validate: we need a standard Bayer raw_image (uint16).
    if (raw.imgdata.rawdata.raw_image == nullptr) {
        raw.recycle();
        throw std::runtime_error(
            "Unsupported RAW format: no uint16 Bayer data "
            "(float-only sensors are not supported yet)");
    }

    // Validate: standard Bayer CFA pattern (filters >= 1000).
    if (raw.imgdata.idata.filters < 1000) {
        raw.recycle();
        throw std::runtime_error(
            "Unsupported CFA pattern (X-Trans and non-Bayer sensors "
            "are not supported yet)");
    }

    const auto& sizes = raw.imgdata.sizes;
    const auto& color = raw.imgdata.color;
    const auto& idata = raw.imgdata.idata;
    const auto& other = raw.imgdata.other;

    RawImage img;

    // --- Dimensions (active area) ---
    img.width       = sizes.width;
    img.height      = sizes.height;
    img.top_margin  = sizes.top_margin;
    img.left_margin = sizes.left_margin;
    img.filters     = idata.filters;

    // --- Copy active-area pixels ---
    const int raw_width = sizes.raw_width;
    const uint16_t* src = raw.imgdata.rawdata.raw_image;

    img.data.resize(static_cast<size_t>(img.width) * img.height);

    for (int row = 0; row < img.height; ++row) {
        const uint16_t* src_row =
            src + static_cast<size_t>(row + img.top_margin) * raw_width
                + img.left_margin;
        uint16_t* dst_row = img.data.data() + static_cast<size_t>(row) * img.width;
        std::memcpy(dst_row, src_row, img.width * sizeof(uint16_t));
    }

    // --- Black levels (combined: global + per-channel) ---
    for (int ch = 0; ch < 4; ++ch) {
        img.black_level[ch] =
            static_cast<float>(color.black + color.cblack[ch]);
    }

    // --- White level ---
    img.white_level = static_cast<float>(color.maximum);

    // --- WB multipliers ---
    // For standard 3-colour Bayer sensors, cam_mul[3] and pre_mul[3] may be 0.
    // Channel 3 is the second green (G2), which should match channel 1 (G).
    for (int ch = 0; ch < 4; ++ch) {
        img.cam_mul[ch] = color.cam_mul[ch];
        img.pre_mul[ch] = color.pre_mul[ch];
    }
    if (img.cam_mul[3] == 0.0f) img.cam_mul[3] = img.cam_mul[1];
    if (img.pre_mul[3] == 0.0f) img.pre_mul[3] = img.pre_mul[1];

    // --- Camera → XYZ colour matrix ---
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 3; ++c)
            img.cam_xyz[r][c] = color.cam_xyz[r][c];
    // G2 (row 3) fallback: if all zeros, copy G (row 1).
    if (img.cam_xyz[3][0] == 0.0f && img.cam_xyz[3][1] == 0.0f
        && img.cam_xyz[3][2] == 0.0f) {
        for (int c = 0; c < 3; ++c)
            img.cam_xyz[3][c] = img.cam_xyz[1][c];
    }

    // --- Linearisation table ---
    // Check if a non-identity curve exists.  If curve[i] == i for all i
    // up to the white level, there's no useful linearisation to store.
    {
        bool is_identity = true;
        unsigned max_val = std::min(static_cast<unsigned>(color.maximum),
                                    static_cast<unsigned>(0xFFFF));
        for (unsigned i = 0; i <= max_val; ++i) {
            if (color.curve[i] != static_cast<uint16_t>(i)) {
                is_identity = false;
                break;
            }
        }
        if (!is_identity) {
            img.linearisation_table.assign(color.curve, color.curve + 0x10000);
        }
    }

    // --- Camera identification ---
    img.make  = idata.make;
    img.model = idata.model;

    // --- EXIF shooting parameters ---
    img.iso          = other.iso_speed;
    img.shutter      = other.shutter;
    img.aperture     = other.aperture;
    img.focal_length = other.focal_len;
    img.timestamp    = other.timestamp;

    // Convert LibRaw's flip encoding to EXIF Orientation tag values.
    // flip: 0=normal, 3=180°, 5=90°CCW, 6=90°CW
    // EXIF: 1=normal, 3=180°, 6=90°CW,  8=90°CCW
    switch (sizes.flip) {
    case 0:  img.orientation = 1; break;
    case 3:  img.orientation = 3; break;
    case 5:  img.orientation = 8; break;
    case 6:  img.orientation = 6; break;
    default: img.orientation = 1; break;
    }

    raw.recycle();
    return img;
}

} // namespace raw_mono
