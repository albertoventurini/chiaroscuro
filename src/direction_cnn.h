#pragma once

namespace raw_mono {

// Run the direction-selection CNN on packed Bayer data.
//
// Input:  packed[4][Hh][Wh] in CHW layout — R, Gr, Gb, B at half resolution
// Output: output[2][Hh][Wh] in CHW layout — V-weight at R-sites (ch0),
//         V-weight at B-sites (ch1), sigmoid-activated to [0,1]
//
// Blend as: G_est = w * V_est + (1-w) * H_est
void direction_cnn(const float* packed, int Hh, int Wh, float* output);

} // namespace raw_mono
