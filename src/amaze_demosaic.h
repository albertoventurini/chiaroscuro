#pragma once

#include <vector>

namespace raw_mono {

struct AmazeResult {
    std::vector<float> rgb;  // interleaved [R,G,B,...], range [0, white_level]
    int width, height;
};

// Clean-room AMaZE demosaicing operating on a float CFA buffer.
// Input: ProcessingBuffer-style data (one float per pixel, Bayer mosaic).
// Output: full RGB image as interleaved float triplets.
//
// Parameters:
//   cfa_data      — one float per pixel, range [0, white_level]
//   width, height — image dimensions
//   filters       — LibRaw-style CFA bitmask
//   top_margin, left_margin — CFA phase offsets for FC() alignment
//   clip_pt       — highlight clipping threshold (typically white_level)
AmazeResult amaze_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt);

} // namespace raw_mono
