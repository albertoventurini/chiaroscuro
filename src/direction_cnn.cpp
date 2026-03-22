#include "direction_cnn.h"
#include "direction_weights.h"
#include "cnn_conv.h"

#include <vector>

namespace raw_mono {

void direction_cnn(const float* packed, int Hh, int Wh, float* output) {
    const int N = Hh * Wh;

    std::vector<float> buf_a(DIRECTION_HIDDEN_CH * N);
    std::vector<float> buf_b(DIRECTION_HIDDEN_CH * N);

    // Layer 0: IN_CH → HIDDEN_CH, ReLU
    conv3x3(packed, buf_a.data(),
            &direction_conv0_weight[0][0][0][0],
            direction_conv0_bias,
            DIRECTION_IN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 1: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_a.data(), buf_b.data(),
            &direction_conv1_weight[0][0][0][0],
            direction_conv1_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 2: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_b.data(), buf_a.data(),
            &direction_conv2_weight[0][0][0][0],
            direction_conv2_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 3: HIDDEN_CH → OUT_CH, Sigmoid
    conv3x3(buf_a.data(), output,
            &direction_conv3_weight[0][0][0][0],
            direction_conv3_bias,
            DIRECTION_HIDDEN_CH, DIRECTION_OUT_CH,
            Hh, Wh, ConvActivation::sigmoid);
}

} // namespace raw_mono
