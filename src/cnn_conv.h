#pragma once

namespace raw_mono {

enum class ConvActivation { relu, leaky_relu, sigmoid, none };
enum class ConvPadMode    { reflect, zero };

// 3x3 convolution over entire feature map.
// Weight layout: [out_ch][in_ch][3][3] (row-major).
// Feature map layout: [ch][H][W] (CHW, contiguous).
void conv3x3(const float* __restrict__ input,
             float* __restrict__ output,
             const float* weight,
             const float* bias,
             int in_ch, int out_ch,
             int H, int W,
             ConvActivation act,
             ConvPadMode pad = ConvPadMode::reflect);

// 2x2 stride-2 max pooling.  Output: channels x H/2 x W/2.
void maxpool2x2(const float* input, float* output, int channels, int H, int W);

// Nearest-neighbor 2x upsampling.  Output: channels x 2H x 2W.
void upsample2x_nearest(const float* input, float* output, int channels, int H, int W);

// Concatenate two CHW buffers along the channel axis.
// Output: (ch_a + ch_b) x H x W.
void concat_channels(const float* a, const float* b, float* output,
                     int ch_a, int ch_b, int H, int W);

// PixelUnshuffle with factor 2.  1 channel at HxW -> 4 channels at H/2 x W/2.
// Channel order: top-left, top-right, bottom-left, bottom-right of each 2x2 block.
void pixel_unshuffle2(const float* input, float* output, int H, int W);

// PixelShuffle with factor 2.  in_ch channels at Hh x Wh -> (in_ch/4) channels at 2Hh x 2Wh.
// Follows PyTorch convention: output[c][2h+i][2w+j] = input[c*4 + i*2 + j][h][w].
void pixel_shuffle2(const float* input, float* output, int in_ch, int Hh, int Wh);

} // namespace raw_mono
