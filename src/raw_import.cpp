#include "raw_mono/raw_import.h"

#include <algorithm>
#include <cstring>
#include <memory>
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
    // LibRaw is ~768KB — too large for macOS secondary thread stacks (512KB).
    auto raw_ptr = std::make_unique<LibRaw>();
    LibRaw& raw = *raw_ptr;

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

    // --- Dimensions (full sensor + active area) ---
    img.width       = sizes.raw_width;
    img.height      = sizes.raw_height;
    img.active_x    = sizes.left_margin;
    img.active_y    = sizes.top_margin;
    img.active_w    = sizes.width;
    img.active_h    = sizes.height;
    img.top_margin  = 0;   // data starts at sensor origin
    img.left_margin = 0;
    img.filters     = idata.filters;

    // --- Copy full sensor pixels ---
    const int raw_width = sizes.raw_width;
    const uint16_t* src = raw.imgdata.rawdata.raw_image;

    img.data.resize(static_cast<size_t>(img.width) * img.height);

    for (int row = 0; row < img.height; ++row) {
        const uint16_t* src_row =
            src + static_cast<size_t>(row) * raw_width;
        uint16_t* dst_row = img.data.data() + static_cast<size_t>(row) * img.width;
        std::memcpy(dst_row, src_row, img.width * sizeof(uint16_t));
    }

    // --- Black levels (combined: global + per-channel + per-position pattern) ---
    for (int ch = 0; ch < 4; ++ch) {
        img.black_level[ch] =
            static_cast<float>(color.black + color.cblack[ch]);
    }

    // LibRaw stores an optional repeating black-level pattern in
    // cblack[6+], with dimensions cblack[4] × cblack[5].  Some cameras
    // (e.g. Fujifilm) encode their entire black level here rather than
    // in color.black or cblack[0..3].  Fold pattern values into
    // per-channel black levels by mapping each pattern position to its
    // CFA channel and averaging.
    {
        unsigned pat_h = color.cblack[4];
        unsigned pat_w = color.cblack[5];
        if (pat_h > 0 && pat_w > 0) {
            // Iterate over LCM(CFA period, pattern period) to visit
            // every unique (channel, pattern value) combination.
            unsigned iter_h = (pat_h % 2 == 0) ? pat_h : pat_h * 2;
            unsigned iter_w = (pat_w % 2 == 0) ? pat_w : pat_w * 2;

            float pat_sum[4]  = {};
            int   pat_count[4] = {};

            for (unsigned r = 0; r < iter_h; ++r) {
                for (unsigned c = 0; c < iter_w; ++c) {
                    int raw_r = static_cast<int>(r) + img.top_margin;
                    int raw_c = static_cast<int>(c) + img.left_margin;
                    int ch = static_cast<int>(
                        (img.filters >>
                         (((raw_r << 1 & 14) | (raw_c & 1)) << 1)) & 3);

                    unsigned pr = r % pat_h;
                    unsigned pc = c % pat_w;
                    pat_sum[ch] += static_cast<float>(
                        color.cblack[6 + pr * pat_w + pc]);
                    pat_count[ch]++;
                }
            }

            for (int ch = 0; ch < 4; ++ch) {
                if (pat_count[ch] > 0)
                    img.black_level[ch] += pat_sum[ch] / pat_count[ch];
            }
        }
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

    // --- Lens identification ---
    img.lens_make  = raw.imgdata.lens.LensMake;
    img.lens_model = raw.imgdata.lens.Lens;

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
