#include "cnn_conv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace raw_mono {

namespace {

// Reflect index at boundary (matches PyTorch padding_mode="reflect")
inline int reflect(int i, int N) {
    if (i < 0) return -i;
    if (i >= N) return 2 * (N - 1) - i;
    return i;
}

inline float activate(float x, ConvActivation act) {
    switch (act) {
    case ConvActivation::relu:       return std::max(0.0f, x);
    case ConvActivation::leaky_relu: return x > 0.0f ? x : 0.001f * x;
    case ConvActivation::sigmoid:    return 1.0f / (1.0f + std::exp(-x));
    case ConvActivation::none:       return x;
    }
    return x;
}

// Read input value with boundary handling.
inline float pad_read(const float* plane, int r, int c, int H, int W,
                      ConvPadMode pad) {
    if (r >= 0 && r < H && c >= 0 && c < W)
        return plane[r * W + c];
    if (pad == ConvPadMode::zero)
        return 0.0f;
    return plane[reflect(r, H) * W + reflect(c, W)];
}

} // anonymous namespace

void conv3x3(const float* __restrict__ input,
             float* __restrict__ output,
             const float* weight,
             const float* bias,
             int in_ch, int out_ch,
             int H, int W,
             ConvActivation act,
             ConvPadMode pad) {
    const int HW = H * W;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int co = 0; co < out_ch; ++co) {
        for (int r = 0; r < H; ++r) {
            const float b = bias[co];
            float* __restrict__ out_row = output + co * HW + r * W;

            const bool interior_row = (r >= 1 && r < H - 1);

            if (interior_row && pad == ConvPadMode::reflect) {
                // Interior row, reflect padding: unrolled 3x3, no vertical reflect.

                // c = 0: left border column (reflect: c-1 → c+1)
                {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += w[0]*r0[1] + w[1]*r0[0] + w[2]*r0[1]
                             + w[3]*r1[1] + w[4]*r1[0] + w[5]*r1[1]
                             + w[6]*r2[1] + w[7]*r2[0] + w[8]*r2[1];
                    }
                    out_row[0] = activate(sum, act);
                }

                // Interior columns: no reflect — direct indexing
                for (int c = 1; c < W - 1; ++c) {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += w[0]*r0[c-1] + w[1]*r0[c] + w[2]*r0[c+1]
                             + w[3]*r1[c-1] + w[4]*r1[c] + w[5]*r1[c+1]
                             + w[6]*r2[c-1] + w[7]*r2[c] + w[8]*r2[c+1];
                    }
                    out_row[c] = activate(sum, act);
                }

                // c = W-1: right border column (reflect: c+1 → c-1)
                if (W > 1) {
                    int c = W - 1;
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += w[0]*r0[c-1] + w[1]*r0[c] + w[2]*r0[c-1]
                             + w[3]*r1[c-1] + w[4]*r1[c] + w[5]*r1[c-1]
                             + w[6]*r2[c-1] + w[7]*r2[c] + w[8]*r2[c-1];
                    }
                    out_row[c] = activate(sum, act);
                }
            } else if (interior_row) {
                // Interior row, zero padding: only left/right borders need special handling.

                // c = 0: left border (c-1 is OOB -> 0)
                {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += /* w[0]*0 + */ w[1]*r0[0] + w[2]*r0[1]
                             + /* w[3]*0 + */ w[4]*r1[0] + w[5]*r1[1]
                             + /* w[6]*0 + */ w[7]*r2[0] + w[8]*r2[1];
                    }
                    out_row[0] = activate(sum, act);
                }

                // Interior columns
                for (int c = 1; c < W - 1; ++c) {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += w[0]*r0[c-1] + w[1]*r0[c] + w[2]*r0[c+1]
                             + w[3]*r1[c-1] + w[4]*r1[c] + w[5]*r1[c+1]
                             + w[6]*r2[c-1] + w[7]*r2[c] + w[8]*r2[c+1];
                    }
                    out_row[c] = activate(sum, act);
                }

                // c = W-1: right border (c+1 is OOB -> 0)
                if (W > 1) {
                    int c = W - 1;
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* r0 = input + ci * HW + (r - 1) * W;
                        const float* r1 = input + ci * HW + r * W;
                        const float* r2 = input + ci * HW + (r + 1) * W;
                        sum += w[0]*r0[c-1] + w[1]*r0[c] /* + w[2]*0 */
                             + w[3]*r1[c-1] + w[4]*r1[c] /* + w[5]*0 */
                             + w[6]*r2[c-1] + w[7]*r2[c] /* + w[8]*0 */;
                    }
                    out_row[c] = activate(sum, act);
                }
            } else {
                // Border rows: generic path using pad_read
                for (int c = 0; c < W; ++c) {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        const float* plane = input + ci * HW;
                        for (int kr = 0; kr < 3; ++kr) {
                            for (int kc = 0; kc < 3; ++kc) {
                                sum += w[kr * 3 + kc] *
                                       pad_read(plane, r + kr - 1,
                                                c + kc - 1, H, W, pad);
                            }
                        }
                    }
                    out_row[c] = activate(sum, act);
                }
            }
        }
    }
}

void maxpool2x2(const float* input, float* output,
                int channels, int H, int W) {
    const int Hh = H / 2;
    const int Wh = W / 2;
    const int HW  = H * W;
    const int HhWh = Hh * Wh;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int c = 0; c < channels; ++c) {
        for (int r = 0; r < Hh; ++r) {
            const float* in_plane = input + c * HW;
            float* out_plane = output + c * HhWh;
            for (int col = 0; col < Wh; ++col) {
                int r2 = r * 2, c2 = col * 2;
                float v00 = in_plane[r2 * W + c2];
                float v01 = in_plane[r2 * W + c2 + 1];
                float v10 = in_plane[(r2 + 1) * W + c2];
                float v11 = in_plane[(r2 + 1) * W + c2 + 1];
                out_plane[r * Wh + col] = std::max(std::max(v00, v01),
                                                   std::max(v10, v11));
            }
        }
    }
}

void upsample2x_nearest(const float* input, float* output,
                         int channels, int H, int W) {
    const int W2 = W * 2;
    const int HW  = H * W;
    const int HW4 = H * 2 * W2;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int c = 0; c < channels; ++c) {
        for (int r = 0; r < H; ++r) {
            const float* in_row = input + c * HW + r * W;
            float* out_r0 = output + c * HW4 + (r * 2) * W2;
            float* out_r1 = output + c * HW4 + (r * 2 + 1) * W2;
            for (int col = 0; col < W; ++col) {
                float v = in_row[col];
                out_r0[col * 2]     = v;
                out_r0[col * 2 + 1] = v;
                out_r1[col * 2]     = v;
                out_r1[col * 2 + 1] = v;
            }
        }
    }
}

void concat_channels(const float* a, const float* b, float* output,
                     int ch_a, int ch_b, int H, int W) {
    const size_t plane = static_cast<size_t>(H) * W;
    std::memcpy(output, a, ch_a * plane * sizeof(float));
    std::memcpy(output + ch_a * plane, b, ch_b * plane * sizeof(float));
}

void pixel_unshuffle2(const float* input, float* output, int H, int W) {
    const int Hh = H / 2;
    const int Wh = W / 2;
    const int HhWh = Hh * Wh;

    // Channel mapping (PyTorch PixelUnshuffle with factor 2):
    //   ch0 = input[2r  ][2c  ]   (top-left)
    //   ch1 = input[2r  ][2c+1]   (top-right)
    //   ch2 = input[2r+1][2c  ]   (bottom-left)
    //   ch3 = input[2r+1][2c+1]   (bottom-right)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < Hh; ++r) {
        for (int c = 0; c < Wh; ++c) {
            int idx = r * Wh + c;
            output[0 * HhWh + idx] = input[(2*r)     * W + 2*c];
            output[1 * HhWh + idx] = input[(2*r)     * W + 2*c + 1];
            output[2 * HhWh + idx] = input[(2*r + 1) * W + 2*c];
            output[3 * HhWh + idx] = input[(2*r + 1) * W + 2*c + 1];
        }
    }
}

void pixel_shuffle2(const float* input, float* output,
                    int in_ch, int Hh, int Wh) {
    const int out_ch = in_ch / 4;
    const int H = Hh * 2;
    const int W = Wh * 2;
    const int HhWh = Hh * Wh;
    const int HW   = H * W;

    // PyTorch PixelShuffle(2):
    //   output[c][2h+i][2w+j] = input[c*4 + i*2 + j][h][w]
    #pragma omp parallel for collapse(2) schedule(static)
    for (int c = 0; c < out_ch; ++c) {
        for (int r = 0; r < Hh; ++r) {
            for (int col = 0; col < Wh; ++col) {
                int src_base = c * 4;
                int hi = r * Wh + col;
                float* out_plane = output + c * HW;
                out_plane[(2*r)     * W + 2*col]     = input[(src_base + 0) * HhWh + hi];
                out_plane[(2*r)     * W + 2*col + 1] = input[(src_base + 1) * HhWh + hi];
                out_plane[(2*r + 1) * W + 2*col]     = input[(src_base + 2) * HhWh + hi];
                out_plane[(2*r + 1) * W + 2*col + 1] = input[(src_base + 3) * HhWh + hi];
            }
        }
    }
}

} // namespace raw_mono
