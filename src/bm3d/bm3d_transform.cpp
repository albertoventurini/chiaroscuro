#include "bm3d_transform.h"
#include <cmath>

namespace raw_mono {
namespace bm3d_impl {

// ── Bior-1.5 wavelet transform ───────────────────────────────────────────
// Adapted from ZoengMingWong/BM3D_cpp (MIT license).
// Key fix: static float buf[4] → local float buf[4] for thread safety.
//
// Three-level lifting: 8→4→2→1 (forward), 1→2→4→8 (inverse).
// Level 1 (8-point): Bior-1.5 filter bank with multipliers 64, 11.
// Level 2 (4-point): Haar.
// Level 3 (2-point): Haar.

void forward_bior15_8x8(float* src)
{
    float buf[4];
    float* org_src = src;

    // Horizontal transform, level 1 (8-point per row)
    for (int i = 0; i < 8; i++) {
        buf[0] = src[0] - src[1];
        buf[1] = src[2] - src[3];
        buf[2] = src[4] - src[5];
        buf[3] = src[6] - src[7];

        src[0] = 64 * (src[0] + src[1]) + 11 * (buf[1] - buf[3]);
        src[1] = 64 * (src[2] + src[3]) + 11 * (buf[2] - buf[0]);
        src[2] = 64 * (src[4] + src[5]) + 11 * (buf[3] - buf[1]);
        src[3] = 64 * (src[6] + src[7]) + 11 * (buf[0] - buf[2]);

        src[4] = buf[0] * 64;
        src[5] = buf[1] * 64;
        src[6] = buf[2] * 64;
        src[7] = buf[3] * 64;
        src += 8;
    }

    // Vertical transform, level 1 (8-point per column)
    src = org_src;
    for (int j = 0; j < 8; j++) {
        buf[0] = src[0 * 8 + j] - src[1 * 8 + j];
        buf[1] = src[2 * 8 + j] - src[3 * 8 + j];
        buf[2] = src[4 * 8 + j] - src[5 * 8 + j];
        buf[3] = src[6 * 8 + j] - src[7 * 8 + j];

        src[0 * 8 + j] = 64 * (src[0 * 8 + j] + src[1 * 8 + j]) + 11 * (buf[1] - buf[3]);
        src[1 * 8 + j] = 64 * (src[2 * 8 + j] + src[3 * 8 + j]) + 11 * (buf[2] - buf[0]);
        src[2 * 8 + j] = 64 * (src[4 * 8 + j] + src[5 * 8 + j]) + 11 * (buf[3] - buf[1]);
        src[3 * 8 + j] = 64 * (src[6 * 8 + j] + src[7 * 8 + j]) + 11 * (buf[0] - buf[2]);

        src[4 * 8 + j] = buf[0] * 64;
        src[5 * 8 + j] = buf[1] * 64;
        src[6 * 8 + j] = buf[2] * 64;
        src[7 * 8 + j] = buf[3] * 64;
    }

    // Normalise level 1: (64 * sqrt(2))^2 = 8192
    for (int i = 0; i < 64; i++)
        src[i] /= 8192.0f;

    // Horizontal transform, level 2 (4-point Haar, top-left 4x4)
    for (int i = 0; i < 4; i++) {
        buf[0] = src[0] - src[1];
        buf[1] = src[2] - src[3];
        src[0] = src[0] + src[1];
        src[1] = src[2] + src[3];
        src[2] = buf[0];
        src[3] = buf[1];
        src += 8;
    }

    // Vertical transform, level 2
    src = org_src;
    for (int j = 0; j < 4; j++) {
        buf[0] = src[0 * 8 + j] - src[1 * 8 + j];
        buf[1] = src[2 * 8 + j] - src[3 * 8 + j];
        src[0 * 8 + j] = src[0 * 8 + j] + src[1 * 8 + j];
        src[1 * 8 + j] = src[2 * 8 + j] + src[3 * 8 + j];
        src[2 * 8 + j] = buf[0];
        src[3 * 8 + j] = buf[1];
    }

    // Normalise level 2: (sqrt(2))^2 = 2
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            src[8 * i + j] /= 2.0f;

    // Horizontal transform, level 3 (2-point Haar, top-left 2x2)
    for (int i = 0; i < 2; i++) {
        buf[0] = src[0] - src[1];
        src[0] = src[0] + src[1];
        src[1] = buf[0];
        src += 8;
    }

    // Vertical transform, level 3
    src = org_src;
    for (int j = 0; j < 2; j++) {
        buf[0] = src[0 * 8 + j] - src[1 * 8 + j];
        src[0 * 8 + j] = src[0 * 8 + j] + src[1 * 8 + j];
        src[1 * 8 + j] = buf[0];
    }

    // Normalise level 3
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            src[8 * i + j] /= 2.0f;
}

void inverse_bior15_8x8(float* src)
{
    float buf[4];
    float* org_src = src;

    // Inverse level 3 (2-point Haar, top-left 2x2)
    for (int j = 0; j < 2; j++) {
        buf[0] = src[0 * 8 + j] - src[1 * 8 + j];
        src[0 * 8 + j] = src[0 * 8 + j] + src[1 * 8 + j];
        src[1 * 8 + j] = buf[0];
    }
    for (int i = 0; i < 2; i++) {
        buf[0] = src[0] - src[1];
        src[0] = src[0] + src[1];
        src[1] = buf[0];
        src += 8;
    }
    src = org_src;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            src[8 * i + j] /= 2.0f;

    // Inverse level 2 (4-point Haar, top-left 4x4)
    for (int j = 0; j < 4; j++) {
        buf[0] = src[0 * 8 + j] - src[2 * 8 + j];
        buf[1] = src[1 * 8 + j] - src[3 * 8 + j];
        src[0 * 8 + j] = src[0 * 8 + j] + src[2 * 8 + j];
        src[2 * 8 + j] = src[1 * 8 + j] + src[3 * 8 + j];
        src[1 * 8 + j] = buf[0];
        src[3 * 8 + j] = buf[1];
    }
    for (int i = 0; i < 4; i++) {
        buf[0] = src[0] - src[2];
        buf[1] = src[1] - src[3];
        src[0] = src[0] + src[2];
        src[2] = src[1] + src[3];
        src[1] = buf[0];
        src[3] = buf[1];
        src += 8;
    }
    src = org_src;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            src[8 * i + j] /= 2.0f;

    // Inverse level 1 (8-point Bior-1.5)
    // Vertical first
    for (int j = 0; j < 8; j++) {
        buf[0] = (src[0 * 8 + j] - src[4 * 8 + j]) * 64;
        buf[1] = (src[1 * 8 + j] - src[5 * 8 + j]) * 64;
        buf[2] = (src[2 * 8 + j] - src[6 * 8 + j]) * 64;
        buf[3] = (src[3 * 8 + j] - src[7 * 8 + j]) * 64;

        src[0 * 8 + j] = (src[0 * 8 + j] + src[4 * 8 + j]) * 64;
        src[1 * 8 + j] = (src[1 * 8 + j] + src[5 * 8 + j]) * 64;
        src[2 * 8 + j] = (src[2 * 8 + j] + src[6 * 8 + j]) * 64;
        src[3 * 8 + j] = (src[3 * 8 + j] + src[7 * 8 + j]) * 64;

        src[5 * 8 + j] = (src[5 * 8 + j] - src[7 * 8 + j]) * 11;
        src[6 * 8 + j] = (src[6 * 8 + j] - src[4 * 8 + j]) * 11;

        src[4 * 8 + j] = src[5 * 8 + j];
        src[5 * 8 + j] = buf[2] + src[5 * 8 + j];
        src[7 * 8 + j] = buf[3] + src[6 * 8 + j];
        src[0 * 8 + j] = src[0 * 8 + j] - src[4 * 8 + j];

        float t2 = src[1 * 8 + j];
        float t3 = src[2 * 8 + j];
        src[1 * 8 + j] = buf[0] - src[4 * 8 + j];
        src[2 * 8 + j] = t2 - src[6 * 8 + j];
        float t0 = src[3 * 8 + j];
        src[3 * 8 + j] = buf[1] - src[6 * 8 + j];
        src[4 * 8 + j] = t3 + src[4 * 8 + j];
        src[6 * 8 + j] = t0 + src[6 * 8 + j];
    }

    // Then horizontal
    for (int i = 0; i < 8; i++) {
        buf[0] = (src[0] - src[4]) * 64;
        src[0] = (src[0] + src[4]) * 64;
        buf[1] = (src[1] - src[5]) * 64;
        src[1] = (src[1] + src[5]) * 64;
        buf[2] = (src[2] - src[6]) * 64;
        src[2] = (src[2] + src[6]) * 64;
        buf[3] = (src[3] - src[7]) * 64;
        src[3] = (src[3] + src[7]) * 64;

        src[5] = (src[5] - src[7]) * 11;
        src[6] = (src[6] - src[4]) * 11;
        src[4] = src[5];
        src[5] = buf[2] + src[5];
        src[7] = buf[3] + src[6];
        src[0] = src[0] - src[4];

        float t2 = src[1];
        float t3 = src[2];
        src[1] = buf[0] - src[4];
        src[2] = t2 - src[6];
        float t0 = src[3];
        src[3] = buf[1] - src[6];
        src[4] = t3 + src[4];
        src[6] = t0 + src[6];
        src += 8;
    }
    src = org_src;

    // Normalise: (64 * sqrt(2))^2 = 8192
    for (int i = 0; i < 64; i++)
        src[i] /= 8192.0f;
}

// ── DCT-II 8x8 transform ────────────────────────────────────────────────
// Orthonormal Type-II DCT.
// C[k][n] = alpha_k * cos(pi * (n + 0.5) * k / 8)
// where alpha_0 = sqrt(1/8), alpha_k = sqrt(2/8) for k > 0.
// Separable: rows first, then columns.

// Pre-computed orthonormal 8x8 DCT-II matrix.
// dct_coeff[k][n] = alpha_k * cos(pi * (n + 0.5) * k / 8)
static float dct_coeff[8][8];
static bool dct_initialised = false;

static void init_dct_coefficients()
{
    if (dct_initialised) return;
    const float pi = 3.14159265358979323846f;
    const float alpha0 = std::sqrt(1.0f / 8.0f);
    const float alphak = std::sqrt(2.0f / 8.0f);
    for (int k = 0; k < 8; k++) {
        float alpha = (k == 0) ? alpha0 : alphak;
        for (int n = 0; n < 8; n++) {
            dct_coeff[k][n] = alpha * std::cos(pi * (n + 0.5f) * k / 8.0f);
        }
    }
    dct_initialised = true;
}

void forward_dct2_8x8(float* patch)
{
    init_dct_coefficients();
    float tmp[64];

    // Forward DCT on rows
    for (int r = 0; r < 8; r++) {
        for (int k = 0; k < 8; k++) {
            float sum = 0.0f;
            for (int n = 0; n < 8; n++)
                sum += dct_coeff[k][n] * patch[r * 8 + n];
            tmp[r * 8 + k] = sum;
        }
    }

    // Forward DCT on columns
    for (int c = 0; c < 8; c++) {
        for (int k = 0; k < 8; k++) {
            float sum = 0.0f;
            for (int n = 0; n < 8; n++)
                sum += dct_coeff[k][n] * tmp[n * 8 + c];
            patch[k * 8 + c] = sum;
        }
    }
}

void inverse_dct2_8x8(float* patch)
{
    init_dct_coefficients();
    float tmp[64];

    // Inverse DCT on columns (transpose of forward matrix)
    for (int c = 0; c < 8; c++) {
        for (int n = 0; n < 8; n++) {
            float sum = 0.0f;
            for (int k = 0; k < 8; k++)
                sum += dct_coeff[k][n] * patch[k * 8 + c];
            tmp[n * 8 + c] = sum;
        }
    }

    // Inverse DCT on rows
    for (int r = 0; r < 8; r++) {
        for (int n = 0; n < 8; n++) {
            float sum = 0.0f;
            for (int k = 0; k < 8; k++)
                sum += dct_coeff[k][n] * tmp[r * 8 + k];
            patch[r * 8 + n] = sum;
        }
    }
}

} // namespace bm3d_impl
} // namespace raw_mono
