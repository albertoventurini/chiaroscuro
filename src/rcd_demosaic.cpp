// SPDX-License-Identifier: GPL-3.0-or-later
/*
 *  RCD demosaicing for Chiaroscuro.
 *
 *  Ported from RawTherapee 5.11, rtengine/rcd_demosaic.cc (tag 5.11,
 *  sha256 b2247de93b2f97287664bc88f11a1f864d63b7e316d15a3b9d61b4b04566a272)
 *  and RawImageSource::border_interpolate() from rtengine/demosaic_algos.cc.
 *
 *  Copyright (c) 2017-2020 Luis Sanz Rodriguez
 *      (luis.sanz.rodriguez(at)gmail(dot)com) and Ingo Weyrich
 *      (heckflosse67@gmx.de)
 *  RawTherapee is free software: you can redistribute it and/or modify it
 *  under the terms of the GNU General Public License as published by the
 *  Free Software Foundation, either version 3 of the License, or (at your
 *  option) any later version.
 *
 *  RATIO CORRECTED DEMOSAICING
 *  Luis Sanz Rodriguez — Release 2.3 @ 171125
 *  Original code from https://github.com/LuisSR/RCD-Demosaicing
 *  Licensed under the GNU GPL version 3
 *
 *  Tiled version by Ingo Weyrich.  Luis Sanz Rodriguez significantly
 *  optimised the v2.3 code and simplified the directional coefficients.
 *  Tuned for performance in cooperation with Hanno Schwalm.
 *
 *  One change affects output values, deliberately:
 *   - Upstream Steps 3 and 4.3 read VH_Dir one row/column outside the area
 *     Step 1.2 computes for the tile.  Upstream's per-thread buffer is never
 *     cleared, so those reads see values left by whichever tile the thread
 *     processed before: the first and last output row and column of every
 *     tile (a 1-px grid with a 176-px period) vary with OpenMP scheduling.
 *     This port fills that ring by replicating the nearest computed value,
 *     making the output deterministic.  All other pixels are bit-identical
 *     to upstream (checked by test/test_rcd_demosaic.cpp).
 *
 *  Changes from upstream that do not affect output values:
 *   - RawImageSource members (rawData, red/green/blue, W, H, FC) are
 *     replaced by function arguments; planar float buffers replace array2D.
 *   - Progress reporting is replaced by an optional cancel flag, checked
 *     once per tile.
 *   - Scratch buffers are zero-initialised std::vectors instead of
 *     malloc/calloc (upstream leaves `rgb` uninitialised; those values only
 *     reach tile-border pixels that are never written to the output).
 *   - The non-RGB-CFA fallback to igv_interpolate is dropped: callers map
 *     the second green to 1 and Chiaroscuro rejects non-Bayer sensors.
 *
 *  Must be compiled without -ffast-math and with -ffp-contract=off so that
 *  it stays bit-identical to upstream (see CMakeLists.txt).
 */
#include "rcd_demosaic.h"

#include "raw_mono/demosaic_common.h"
#include "raw_mono/pipeline.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

namespace {

template <typename T>
constexpr T SQR(T x) { return x * x; }

template <typename T>
constexpr T LIM01(const T& a) { return std::max(T(0), std::min(a, T(1))); }

// a * b + (1 - a) * c
template <typename T>
constexpr T intp(T a, T b, T c) { return a * (b - c) + c; }

inline unsigned fc(const unsigned cfa[2][2], int r, int c)
{
    return cfa[r & 1][c & 1];
}

// RawImageSource::border_interpolate (RawTherapee 5.11 demosaic_algos.cc).
void border_interpolate(int winw, int winh, int lborders,
                        const unsigned cfarray[2][2], const float* rawData,
                        float* red, float* green, float* blue)
{
    const int bord = lborders;
    const int width = winw;
    const int height = winh;
    auto RAW = [&](int i, int j) { return rawData[static_cast<size_t>(i) * width + j]; };
    auto at  = [&](float* p, int i, int j) -> float& { return p[static_cast<size_t>(i) * width + j]; };

    // Upstream's neighbour tests, verbatim: the "first" loops check
    // j1 > -1, the "last" loops check j1 < width (neither checks both).
    auto fill = [&](int i, int j, bool lowSide) {
        float sum[6];
        for (int c = 0; c < 6; c++) {
            sum[c] = 0;
        }
        for (int i1 = i - 1; i1 < i + 2; i1++)
            for (int j1 = j - 1; j1 < j + 2; j1++) {
                const bool inRange = lowSide
                    ? ((i1 > -1) && (i1 < height) && (j1 > -1))
                    : ((i1 > -1) && (i1 < height) && (j1 < width));
                if (inRange) {
                    int c = fc(cfarray, i1, j1);
                    sum[c] += RAW(i1, j1);
                    sum[c + 3]++;
                }
            }
        int c = fc(cfarray, i, j);
        if (c == 1) {
            at(red, i, j) = sum[0] / sum[3];
            at(green, i, j) = RAW(i, j);
            at(blue, i, j) = sum[2] / sum[5];
        } else {
            at(green, i, j) = sum[1] / sum[4];
            if (c == 0) {
                at(red, i, j) = RAW(i, j);
                at(blue, i, j) = sum[2] / sum[5];
            } else {
                at(red, i, j) = sum[0] / sum[3];
                at(blue, i, j) = RAW(i, j);
            }
        }
    };

    for (int i = 0; i < height; i++) {
        for (int j = 0; j < bord; j++) {              // first few columns
            fill(i, j, true);
        }
        for (int j = width - bord; j < width; j++) {  // last few columns
            fill(i, j, false);
        }
    }
    for (int i = 0; i < bord; i++) {
        for (int j = bord; j < width - bord; j++) {   // first few rows
            fill(i, j, true);
        }
    }
    for (int i = height - bord; i < height; i++) {
        for (int j = bord; j < width - bord; j++) {   // last few rows
            fill(i, j, false);
        }
    }
}

} // namespace

bool rcd_demosaic_core(const float* rawData, int W, int H,
                       const unsigned cfarray[2][2],
                       float* red, float* green, float* blue,
                       const std::atomic<bool>* cancel)
{
    constexpr int tileBorder = 9; // avoid tile-overlap errors
    constexpr int rcdBorder = 9;
    constexpr int tileSize = 194;
    constexpr int tileSizeN = tileSize - 2 * tileBorder;
    const int numTh = H / (tileSizeN) + ((H % (tileSizeN)) ? 1 : 0);
    const int numTw = W / (tileSizeN) + ((W % (tileSizeN)) ? 1 : 0);
    constexpr int w1 = tileSize, w2 = 2 * tileSize, w3 = 3 * tileSize, w4 = 4 * tileSize;
    // Tolerance to avoid dividing by zero
    constexpr float eps = 1e-5f;
    constexpr float epssq = 1e-10f;
    constexpr float scale = 65536.f;

    auto RAW = [&](int row, int col) { return rawData[static_cast<size_t>(row) * W + col]; };
    auto OUT = [&](float* p, int row, int col) -> float& { return p[static_cast<size_t>(row) * W + col]; };

    bool cancelled = false;

#ifdef _OPENMP
#pragma omp parallel
#endif
{
    std::vector<float> cfaBuf(tileSize * tileSize, 0.f);
    std::vector<float> rgbBuf(3 * tileSize * tileSize, 0.f);
    std::vector<float> vhBuf(tileSize * tileSize, 0.f);
    std::vector<float> pqBuf(tileSize * tileSize / 2, 0.f);
    std::vector<float> pHpfBuf(tileSize * tileSize / 2, 0.f);
    std::vector<float> qHpfBuf(tileSize * tileSize / 2, 0.f);

    float* const cfa = cfaBuf.data();
    float* const rgb[3] = { rgbBuf.data(),
                            rgbBuf.data() + tileSize * tileSize,
                            rgbBuf.data() + 2 * tileSize * tileSize };
    float* const VH_Dir = vhBuf.data();
    float* const PQ_Dir = pqBuf.data();
    float* const lpf = PQ_Dir; // reuse buffer, they don't overlap in usage
    float* const P_CDiff_Hpf = pHpfBuf.data();
    float* const Q_CDiff_Hpf = qHpfBuf.data();

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 2) collapse(2) nowait
#endif
    for (int tr = 0; tr < numTh; ++tr) {
        for (int tc = 0; tc < numTw; ++tc) {
            if (cancel && cancel->load(std::memory_order_relaxed)) {
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                cancelled = true;
                continue;
            }
            const int rowStart = tr * tileSizeN;
            const int rowEnd = std::min(rowStart + tileSize, H);
            if (rowStart + tileBorder == rowEnd - tileBorder) {
                continue;
            }
            const int colStart = tc * tileSizeN;
            const int colEnd = std::min(colStart + tileSize, W);
            if (colStart + tileBorder == colEnd - tileBorder) {
                continue;
            }

            const int tileRows = std::min(rowEnd - rowStart, tileSize);
            const int tilecols = std::min(colEnd - colStart, tileSize);

            for (int row = rowStart; row < rowEnd; row++) {
                const int c0 = fc(cfarray, row, colStart);
                const int c1 = fc(cfarray, row, colStart + 1);
                for (int col = colStart, indx = (row - rowStart) * tileSize; col < colEnd; ++col, ++indx) {
                    cfa[indx] = rgb[c0][indx] = rgb[c1][indx] = LIM01(RAW(row, col) / scale);
                }
            }

            // Step 1: Find cardinal and diagonal interpolation directions
            float bufferV[3][tileSize - 8];

            // Step 1.1: Calculate the square of the vertical and horizontal color difference high pass filter
            for (int row = 3; row < std::min(tileRows - 3, 5); ++row) {
                for (int col = 4, indx = row * tileSize + col; col < tilecols - 4; ++col, ++indx) {
                    bufferV[row - 3][col - 4] = SQR((cfa[indx - w3] - cfa[indx - w1] - cfa[indx + w1] + cfa[indx + w3]) - 3.f * (cfa[indx - w2] + cfa[indx + w2])  + 6.f * cfa[indx]);
                }
            }

            // Step 1.2: Obtain the vertical and horizontal directional discrimination strength
            float bufferH[tileSize - 6];
            float* V0 = bufferV[0];
            float* V1 = bufferV[1];
            float* V2 = bufferV[2];
            for (int row = 4; row < tileRows - 4; ++row) {
                for (int col = 3, indx = row * tileSize + col; col < tilecols - 3; ++col, ++indx) {
                    bufferH[col - 3] = SQR((cfa[indx -  3] - cfa[indx -  1] - cfa[indx +  1] + cfa[indx +  3]) - 3.f * (cfa[indx -  2] + cfa[indx +  2]) + 6.f * cfa[indx]);
                }
                for (int col = 4, indx = (row + 1) * tileSize + col; col < tilecols - 4; ++col, ++indx) {
                    V2[col - 4] = SQR((cfa[indx - w3] - cfa[indx - w1] - cfa[indx + w1] + cfa[indx + w3]) - 3.f * (cfa[indx - w2] + cfa[indx + w2])  + 6.f * cfa[indx]);
                }
                for (int col = 4, indx = row * tileSize + col; col < tilecols - 4; ++col, ++indx) {

                    float V_Stat = std::max(epssq, V0[col - 4] + V1[col - 4] + V2[col - 4]);
                    float H_Stat = std::max(epssq, bufferH[col -  4] + bufferH[col - 3] + bufferH[col -  2]);

                    VH_Dir[indx] = V_Stat / (V_Stat + H_Stat);
                }
                // rotate pointers from row0, row1, row2 to row1, row2, row0
                std::swap(V0, V2);
                std::swap(V0, V1);
            }

            // Deviation from upstream (see header): Steps 3 and 4.3 read
            // VH_Dir at (row ± 1, col ± 1), i.e. one row/column outside the
            // area filled above.  Upstream reads whatever an earlier tile
            // left there, which makes the first and last output row/column
            // of every tile depend on thread scheduling.  Replicate the
            // nearest computed value instead (deterministic).
            if (tileRows > 9 && tilecols > 9) {
                for (int col = 4; col < tilecols - 4; ++col) {
                    VH_Dir[3 * tileSize + col] = VH_Dir[4 * tileSize + col];
                    VH_Dir[(tileRows - 4) * tileSize + col] = VH_Dir[(tileRows - 5) * tileSize + col];
                }
                for (int row = 3; row <= tileRows - 4; ++row) {
                    VH_Dir[row * tileSize + 3] = VH_Dir[row * tileSize + 4];
                    VH_Dir[row * tileSize + tilecols - 4] = VH_Dir[row * tileSize + tilecols - 5];
                }
            }

            // Step 2: Low pass filter incorporating green, red and blue local samples from the raw data
            for (int row = 2; row < tileRows - 2; ++row) {
                for (int col = 2 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, lpindx = indx / 2; col < tilecols - 2; col += 2, indx += 2, ++lpindx) {
                    lpf[lpindx] = cfa[indx] +
                                  0.5f * (cfa[indx - w1] + cfa[indx + w1] + cfa[indx - 1] + cfa[indx + 1]) +
                                  0.25f * (cfa[indx - w1 - 1] + cfa[indx - w1 + 1] + cfa[indx + w1 - 1] + cfa[indx + w1 + 1]);
                }
            }

            // Step 3: Populate the green channel at blue and red CFA positions
            for (int row = 4; row < tileRows - 4; ++row) {
                for (int col = 4 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, lpindx = indx / 2; col < tilecols - 4; col += 2, indx += 2, ++lpindx) {
                    // Cardinal gradients
                    const float cfai = cfa[indx];
                    const float N_Grad = eps + (std::fabs(cfa[indx - w1] - cfa[indx + w1]) + std::fabs(cfai - cfa[indx - w2])) + (std::fabs(cfa[indx - w1] - cfa[indx - w3]) + std::fabs(cfa[indx - w2] - cfa[indx - w4]));
                    const float S_Grad = eps + (std::fabs(cfa[indx - w1] - cfa[indx + w1]) + std::fabs(cfai - cfa[indx + w2])) + (std::fabs(cfa[indx + w1] - cfa[indx + w3]) + std::fabs(cfa[indx + w2] - cfa[indx + w4]));
                    const float W_Grad = eps + (std::fabs(cfa[indx -  1] - cfa[indx +  1]) + std::fabs(cfai - cfa[indx -  2])) + (std::fabs(cfa[indx -  1] - cfa[indx -  3]) + std::fabs(cfa[indx -  2] - cfa[indx -  4]));
                    const float E_Grad = eps + (std::fabs(cfa[indx -  1] - cfa[indx +  1]) + std::fabs(cfai - cfa[indx +  2])) + (std::fabs(cfa[indx +  1] - cfa[indx +  3]) + std::fabs(cfa[indx +  2] - cfa[indx +  4]));

                    // Cardinal pixel estimations
                    const float lpfi = lpf[lpindx];
                    const float N_Est = cfa[indx - w1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx - w1]);
                    const float S_Est = cfa[indx + w1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx + w1]);
                    const float W_Est = cfa[indx -  1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx -  1]);
                    const float E_Est = cfa[indx +  1] * (lpfi + lpfi) / (eps + lpfi + lpf[lpindx +  1]);

                    // Vertical and horizontal estimations
                    const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
                    const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);

                    // G@B and G@R interpolation
                    // Refined vertical and horizontal local discrimination
                    const float VH_Central_Value = VH_Dir[indx];
                    const float VH_Neighbourhood_Value = 0.25f * ((VH_Dir[indx - w1 - 1] + VH_Dir[indx - w1 + 1]) + (VH_Dir[indx + w1 - 1] + VH_Dir[indx + w1 + 1]));

                    const float VH_Disc = std::fabs(0.5f - VH_Central_Value) < std::fabs(0.5f - VH_Neighbourhood_Value) ? VH_Neighbourhood_Value : VH_Central_Value;
                    rgb[1][indx] = intp(VH_Disc, H_Est, V_Est);
                }
            }

            /**
            * STEP 4: Populate the red and blue channels
            */

            // Step 4.0: Calculate the square of the P/Q diagonals color difference high pass filter
            for (int row = 3; row < tileRows - 3; ++row) {
                for (int col = 3, indx = row * tileSize + col, indx2 = indx / 2; col < tilecols - 3; col+=2, indx+=2, indx2++ ) {
                    P_CDiff_Hpf[indx2] = SQR((cfa[indx - w3 - 3] - cfa[indx - w1 - 1] - cfa[indx + w1 + 1] + cfa[indx + w3 + 3]) - 3.f * (cfa[indx - w2 - 2] + cfa[indx + w2 + 2]) + 6.f * cfa[indx]);
                    Q_CDiff_Hpf[indx2] = SQR((cfa[indx - w3 + 3] - cfa[indx - w1 + 1] - cfa[indx + w1 - 1] + cfa[indx + w3 - 3]) - 3.f * (cfa[indx - w2 + 2] + cfa[indx + w2 - 2]) + 6.f * cfa[indx]);
                }
            }

            // Step 4.1: Obtain the P/Q diagonals directional discrimination strength
            for (int row = 4; row < tileRows - 4; ++row) {
                for (int col = 4 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, indx2 = indx / 2, indx3 = (indx - w1 - 1) / 2, indx4 = (indx + w1 - 1) / 2; col < tilecols - 4; col += 2, indx += 2, indx2++, indx3++, indx4++ ) {
                    float P_Stat = std::max(epssq, P_CDiff_Hpf[indx3] + P_CDiff_Hpf[indx2] + P_CDiff_Hpf[indx4 + 1]);
                    float Q_Stat = std::max(epssq, Q_CDiff_Hpf[indx3 + 1] + Q_CDiff_Hpf[indx2] + Q_CDiff_Hpf[indx4]);
                    PQ_Dir[indx2] = P_Stat / (P_Stat + Q_Stat);
                }
            }

            // Step 4.2: Populate the red and blue channels at blue and red CFA positions
            for (int row = 4; row < tileRows - 4; ++row) {
                for (int col = 4 + (fc(cfarray, row, 0) & 1), indx = row * tileSize + col, c = 2 - fc(cfarray, row, col), pqindx = indx / 2, pqindx2 = (indx - w1 - 1) / 2, pqindx3 = (indx + w1 - 1) / 2; col < tilecols - 4; col += 2, indx += 2, ++pqindx, ++pqindx2, ++pqindx3) {

                    // Refined P/Q diagonal local discrimination
                    float PQ_Central_Value   = PQ_Dir[pqindx];
                    float PQ_Neighbourhood_Value = 0.25f * (PQ_Dir[pqindx2] + PQ_Dir[pqindx2 + 1] + PQ_Dir[pqindx3] + PQ_Dir[pqindx3 + 1]);

                    float PQ_Disc = (std::fabs(0.5f - PQ_Central_Value) < std::fabs(0.5f - PQ_Neighbourhood_Value)) ? PQ_Neighbourhood_Value : PQ_Central_Value;

                    // Diagonal gradients
                    float NW_Grad = eps + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx + w1 + 1]) + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx - w3 - 3]) + std::fabs(rgb[1][indx] - rgb[1][indx - w2 - 2]);
                    float NE_Grad = eps + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx + w1 - 1]) + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx - w3 + 3]) + std::fabs(rgb[1][indx] - rgb[1][indx - w2 + 2]);
                    float SW_Grad = eps + std::fabs(rgb[c][indx - w1 + 1] - rgb[c][indx + w1 - 1]) + std::fabs(rgb[c][indx + w1 - 1] - rgb[c][indx + w3 - 3]) + std::fabs(rgb[1][indx] - rgb[1][indx + w2 - 2]);
                    float SE_Grad = eps + std::fabs(rgb[c][indx - w1 - 1] - rgb[c][indx + w1 + 1]) + std::fabs(rgb[c][indx + w1 + 1] - rgb[c][indx + w3 + 3]) + std::fabs(rgb[1][indx] - rgb[1][indx + w2 + 2]);

                    // Diagonal colour differences
                    float NW_Est = rgb[c][indx - w1 - 1] - rgb[1][indx - w1 - 1];
                    float NE_Est = rgb[c][indx - w1 + 1] - rgb[1][indx - w1 + 1];
                    float SW_Est = rgb[c][indx + w1 - 1] - rgb[1][indx + w1 - 1];
                    float SE_Est = rgb[c][indx + w1 + 1] - rgb[1][indx + w1 + 1];

                    // P/Q estimations
                    float P_Est = (NW_Grad * SE_Est + SE_Grad * NW_Est) / (NW_Grad + SE_Grad);
                    float Q_Est = (NE_Grad * SW_Est + SW_Grad * NE_Est) / (NE_Grad + SW_Grad);

                    // R@B and B@R interpolation
                    rgb[c][indx] = rgb[1][indx] + intp(PQ_Disc, Q_Est, P_Est);
                }
            }

            // Step 4.3: Populate the red and blue channels at green CFA positions
            for (int row = 4; row < tileRows - 4; ++row) {
                for (int col = 4 + (fc(cfarray, row, 1) & 1), indx = row * tileSize + col; col < tilecols - 4; col += 2, indx += 2) {

                    // Refined vertical and horizontal local discrimination
                    float VH_Central_Value = VH_Dir[indx];
                    float VH_Neighbourhood_Value = 0.25f * ((VH_Dir[indx - w1 - 1] + VH_Dir[indx - w1 + 1]) + (VH_Dir[indx + w1 - 1] + VH_Dir[indx + w1 + 1]));

                    float VH_Disc = (std::fabs(0.5f - VH_Central_Value) < std::fabs(0.5f - VH_Neighbourhood_Value)) ? VH_Neighbourhood_Value : VH_Central_Value;
                    float rgb1 = rgb[1][indx];
                    float N1 = eps + std::fabs(rgb1 - rgb[1][indx - w2]);
                    float S1 = eps + std::fabs(rgb1 - rgb[1][indx + w2]);
                    float W1 = eps + std::fabs(rgb1 - rgb[1][indx -  2]);
                    float E1 = eps + std::fabs(rgb1 - rgb[1][indx +  2]);

                    float rgb1mw1 = rgb[1][indx - w1];
                    float rgb1pw1 = rgb[1][indx + w1];
                    float rgb1m1 = rgb[1][indx - 1];
                    float rgb1p1 = rgb[1][indx + 1];
                    for (int c = 0; c <= 2; c += 2) {
                        // Cardinal gradients
                        float SNabs = std::fabs(rgb[c][indx - w1] - rgb[c][indx + w1]);
                        float EWabs = std::fabs(rgb[c][indx -  1] - rgb[c][indx +  1]);
                        float N_Grad = N1 + SNabs + std::fabs(rgb[c][indx - w1] - rgb[c][indx - w3]);
                        float S_Grad = S1 + SNabs + std::fabs(rgb[c][indx + w1] - rgb[c][indx + w3]);
                        float W_Grad = W1 + EWabs + std::fabs(rgb[c][indx -  1] - rgb[c][indx -  3]);
                        float E_Grad = E1 + EWabs + std::fabs(rgb[c][indx +  1] - rgb[c][indx +  3]);

                        // Cardinal colour differences
                        float N_Est = rgb[c][indx - w1] - rgb1mw1;
                        float S_Est = rgb[c][indx + w1] - rgb1pw1;
                        float W_Est = rgb[c][indx -  1] - rgb1m1;
                        float E_Est = rgb[c][indx +  1] - rgb1p1;

                        // Vertical and horizontal estimations
                        float V_Est = (N_Grad * S_Est + S_Grad * N_Est) / (N_Grad + S_Grad);
                        float H_Est = (E_Grad * W_Est + W_Grad * E_Est) / (E_Grad + W_Grad);

                        // R@G and B@G interpolation
                        rgb[c][indx] = rgb1 + intp(VH_Disc, H_Est, V_Est);
                    }
                }
            }

            // For the outermost tiles in all directions we can use a smaller border margin
            const int firstVertical = rowStart + ((tr == 0) ? rcdBorder : tileBorder);
            const int lastVertical = rowEnd - ((tr == numTh - 1) ? rcdBorder : tileBorder);
            const int firstHorizontal = colStart + ((tc == 0) ? rcdBorder : tileBorder);
            const int lastHorizontal =  colEnd - ((tc == numTw - 1) ? rcdBorder : tileBorder);
            for (int row = firstVertical; row < lastVertical; ++row) {
                for (int col = firstHorizontal; col < lastHorizontal; ++col) {
                    int idx = (row - rowStart) * tileSize + col - colStart ;
                    OUT(red, row, col) = std::max(0.f, rgb[0][idx] * scale);
                    OUT(green, row, col) = std::max(0.f, rgb[1][idx] * scale);
                    OUT(blue, row, col) = std::max(0.f, rgb[2][idx] * scale);
                }
            }
        }
    }
} // omp parallel

    if (cancelled) {
        return false;
    }

    border_interpolate(W, H, rcdBorder, cfarray, rawData, red, green, blue);
    return true;
}

DemosaicResult rcd_demosaic_native(const ProcessingBuffer& buf,
                                   const std::atomic<bool>* cancel)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t n = static_cast<size_t>(W) * H;
    const float wl = buf.white_level > 0.0f ? buf.white_level : 1.0f;

    // CFA colour per 2x2 phase; the second green (3) is green.
    unsigned cfarray[2][2];
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            int ch = buf.cfa_color(r, c);
            cfarray[r][c] = (ch == 3) ? 1u : static_cast<unsigned>(ch);
        }

    // Map [0, white_level] onto RawTherapee's [0, 65535] range.  After WB
    // normalisation white_level already covers the largest channel gain,
    // so no sample reaches the core's clamp at 65536.
    const float to_rt = 65535.0f / wl;
    std::vector<float> raw(n);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        raw[i] = buf.data[i] * to_rt;

    std::vector<float> r(n), g(n), b(n);
    if (!rcd_demosaic_core(raw.data(), W, H, cfarray,
                           r.data(), g.data(), b.data(), cancel))
        return {};

    const float from_rt = wl / 65535.0f;
    DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.white_level = buf.white_level;
    rgb.data.resize(n * 3);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        rgb.data[i * 3 + 0] = r[i] * from_rt;
        rgb.data[i * 3 + 1] = g[i] * from_rt;
        rgb.data[i * 3 + 2] = b[i] * from_rt;
    }

    auto mono = desaturate_float(rgb.data.data(), W, H, buf.white_level);
    return {std::move(mono), std::move(rgb)};
}

} // namespace raw_mono
