#include "cnn_conv.h"

#include <algorithm>
#include <cmath>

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
    case ConvActivation::relu:    return std::max(0.0f, x);
    case ConvActivation::sigmoid: return 1.0f / (1.0f + std::exp(-x));
    case ConvActivation::none:    return x;
    }
    return x;
}

} // anonymous namespace

void conv3x3(const float* __restrict__ input,
             float* __restrict__ output,
             const float* weight,
             const float* bias,
             int in_ch, int out_ch,
             int H, int W,
             ConvActivation act) {
    const int HW = H * W;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int co = 0; co < out_ch; ++co) {
        for (int r = 0; r < H; ++r) {
            const float b = bias[co];
            float* __restrict__ out_row = output + co * HW + r * W;

            if (r >= 1 && r < H - 1) {
                // Interior row: unrolled 3x3, no vertical reflect.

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
            } else {
                // Border rows (r=0 or r=H-1): generic reflect path
                for (int c = 0; c < W; ++c) {
                    float sum = b;
                    for (int ci = 0; ci < in_ch; ++ci) {
                        const float* w = weight + ((co * in_ch + ci) * 3) * 3;
                        for (int kr = 0; kr < 3; ++kr) {
                            int rr = reflect(r + kr - 1, H);
                            int row_off = ci * HW + rr * W;
                            for (int kc = 0; kc < 3; ++kc) {
                                int cc = reflect(c + kc - 1, W);
                                sum += w[kr * 3 + kc] * input[row_off + cc];
                            }
                        }
                    }
                    out_row[c] = activate(sum, act);
                }
            }
        }
    }
}

} // namespace raw_mono
