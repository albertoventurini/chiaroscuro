#include "direction_cnn.h"
#include "direction_weights.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

namespace {

// Reflect index at boundary (matches PyTorch padding_mode="reflect")
inline int reflect(int i, int N) {
    if (i < 0) return -i;
    if (i >= N) return 2 * (N - 1) - i;
    return i;
}

// 3x3 convolution with reflect padding over entire feature map.
// Weight layout: [out_ch][in_ch][3][3] (row-major, matches export format).
// Feature map layout: [ch][H][W] (CHW, contiguous).
// If use_sigmoid: applies sigmoid activation; otherwise ReLU.
void conv3x3(const float* __restrict__ input,
             float* __restrict__ output,
             const float* weight,
             const float* bias,
             int in_ch, int out_ch,
             int H, int W,
             bool use_sigmoid) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int co = 0; co < out_ch; ++co) {
        for (int r = 0; r < H; ++r) {
            const float b = bias[co];
            for (int c = 0; c < W; ++c) {
                float sum = b;
                for (int ci = 0; ci < in_ch; ++ci) {
                    // Weight index base: weight[co][ci][0][0]
                    const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                    for (int kr = 0; kr < 3; ++kr) {
                        int rr = reflect(r + kr - 1, H);
                        int row_off = ci * H * W + rr * W;
                        for (int kc = 0; kc < 3; ++kc) {
                            int cc = reflect(c + kc - 1, W);
                            sum += w[kr * 3 + kc] * input[row_off + cc];
                        }
                    }
                }
                if (use_sigmoid)
                    sum = 1.0f / (1.0f + std::exp(-sum));
                else
                    sum = std::max(0.0f, sum);
                output[co * H * W + r * W + c] = sum;
            }
        }
    }
}

} // anonymous namespace

void direction_cnn(const float* packed, int Hh, int Wh, float* output) {
    const int N = Hh * Wh;

    // Two intermediate buffers for ping-pong between layers
    std::vector<float> buf_a(DIRECTION_HIDDEN_CH * N);
    std::vector<float> buf_b(DIRECTION_HIDDEN_CH * N);

    // Layer 0: IN_CH → HIDDEN_CH, ReLU
    conv3x3(packed, buf_a.data(),
            &direction_conv0_weight[0][0][0][0],
            direction_conv0_bias,
            DIRECTION_IN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, false);

    // Layer 1: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_a.data(), buf_b.data(),
            &direction_conv1_weight[0][0][0][0],
            direction_conv1_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, false);

    // Layer 2: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_b.data(), buf_a.data(),
            &direction_conv2_weight[0][0][0][0],
            direction_conv2_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, false);

    // Layer 3: HIDDEN_CH → OUT_CH, Sigmoid
    conv3x3(buf_a.data(), output,
            &direction_conv3_weight[0][0][0][0],
            direction_conv3_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_OUT_CH,
            Hh, Wh, true);
}

} // namespace raw_mono
