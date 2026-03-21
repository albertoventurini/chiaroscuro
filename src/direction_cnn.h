#pragma once

namespace raw_mono {

// Run the direction-selection CNN on packed input data.
//
// Input:  packed[8][Hh][Wh] in CHW layout at half resolution:
//         ch0-3: Bayer channels (R, Gr, Gb, B)
//         ch4-5: V_est at R-sites (ch4) and B-sites (ch5)
//         ch6-7: H_est at R-sites (ch6) and B-sites (ch7)
// Output: output[2][Hh][Wh] in CHW layout — V-weight at R-sites (ch0),
//         V-weight at B-sites (ch1), sigmoid-activated to [0,1]
//
// Blend as: G_est = w * V_est + (1-w) * H_est
void direction_cnn(const float* packed, int Hh, int Wh, float* output);

} // namespace raw_mono
