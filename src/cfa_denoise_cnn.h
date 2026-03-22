#pragma once

namespace raw_mono {

// Run the CFA denoiser CNN on packed input data.
//
// Input:  input[5][Hh][Wh] in CHW layout at half resolution:
//         ch0-3: Bayer channels (R, Gr, Gb, B)
//         ch4:   noise sigma (averaged over 2x2 block)
// Output: output[4][Hh][Wh] in CHW layout — noise residual.
//         Caller adds to input Bayer channels: denoised = input + output.
void cfa_denoise_cnn(const float* input, int Hh, int Wh, float* output);

} // namespace raw_mono
