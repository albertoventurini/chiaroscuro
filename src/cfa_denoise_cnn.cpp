#include "cfa_denoise_cnn.h"
#include "cfa_denoise_weights.h"
#include "cnn_conv.h"

#include <vector>

namespace raw_mono {

void cfa_denoise_cnn(const float* input, int Hh, int Wh, float* output) {
    const int N = Hh * Wh;

    std::vector<float> buf_a(CFA_DENOISE_HIDDEN_CH * N);
    std::vector<float> buf_b(CFA_DENOISE_HIDDEN_CH * N);

    // Layer 0: IN_CH → HIDDEN_CH, ReLU
    conv3x3(input, buf_a.data(),
            &cfa_denoise_conv0_weight[0][0][0][0],
            cfa_denoise_conv0_bias,
            CFA_DENOISE_IN_CH, CFA_DENOISE_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 1: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_a.data(), buf_b.data(),
            &cfa_denoise_conv1_weight[0][0][0][0],
            cfa_denoise_conv1_bias,
            CFA_DENOISE_HIDDEN_CH, CFA_DENOISE_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 2: HIDDEN_CH → HIDDEN_CH, ReLU
    conv3x3(buf_b.data(), buf_a.data(),
            &cfa_denoise_conv2_weight[0][0][0][0],
            cfa_denoise_conv2_bias,
            CFA_DENOISE_HIDDEN_CH, CFA_DENOISE_HIDDEN_CH,
            Hh, Wh, ConvActivation::relu);

    // Layer 3: HIDDEN_CH → OUT_CH, no activation (linear residual)
    conv3x3(buf_a.data(), output,
            &cfa_denoise_conv3_weight[0][0][0][0],
            cfa_denoise_conv3_bias,
            CFA_DENOISE_HIDDEN_CH, CFA_DENOISE_OUT_CH,
            Hh, Wh, ConvActivation::none);
}

} // namespace raw_mono
