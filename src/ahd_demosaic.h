#pragma once

#include <cstdint>
#include <vector>

namespace raw_mono {

struct AhdResult {
    std::vector<uint16_t> rgb;  // interleaved [R,G,B,...], range [0, 65535]
    int width, height;
};

// AHD (Adaptive Homogeneity-Directed) demosaicing on a float CFA buffer.
//
// Faithful adaptation of LibRaw 0.21.4's AHD: the input float data is
// quantised to uint16 (0-65535) and processed with integer arithmetic
// matching LibRaw's pipeline (integer Lab, cbrt lookup table, >> shifts).
//
// Parameters:
//   cfa_data      — one float per pixel, range [0, white_level]
//   width, height — image dimensions
//   filters       — LibRaw-style CFA bitmask
//   top_margin, left_margin — CFA phase offsets for FC() alignment
//   clip_pt       — highlight clipping threshold (typically white_level)
//   cam_xyz       — XYZ-to-Camera matrix for CIELab conversion (may be nullptr
//                   to use luminance-only homogeneity)
AhdResult ahd_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt,
    const float cam_xyz[4][3]);

} // namespace raw_mono
