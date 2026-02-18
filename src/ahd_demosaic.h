#pragma once

#include <vector>

namespace raw_mono {

struct AhdResult {
    std::vector<float> rgb;  // interleaved [R,G,B,...], range [0, white_level]
    int width, height;
};

// AHD (Adaptive Homogeneity-Directed) demosaicing on a float CFA buffer.
// Reference: Hirakawa & Parks, IEEE Trans. Image Processing, Vol. 14, No. 3,
// March 2005.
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
