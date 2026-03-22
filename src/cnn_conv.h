#pragma once

namespace raw_mono {

enum class ConvActivation { relu, sigmoid, none };

// 3x3 convolution with reflect padding over entire feature map.
// Weight layout: [out_ch][in_ch][3][3] (row-major).
// Feature map layout: [ch][H][W] (CHW, contiguous).
void conv3x3(const float* __restrict__ input,
             float* __restrict__ output,
             const float* weight,
             const float* bias,
             int in_ch, int out_ch,
             int H, int W,
             ConvActivation act);

} // namespace raw_mono
