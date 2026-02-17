// Clean-room AMaZE demosaicing implementation.
//
// Implemented from the published mathematical description in:
//   Konecny, M. (2025). "Demosaicing algorithms applied to early color
//   photography." Bachelor thesis, Charles University, Prague.
//   Chapter 3, pages 30-52.
//
// Gap corrections [GAP-1 through GAP-14] address differences between the
// thesis description and the real AMaZE behavior, identified from publicly
// documented algorithmic behavior.

#include "amaze_demosaic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// ── Constants ────────────────────────────────────────────────────────────

static constexpr int TS = 512;        // tile size
static constexpr int BORDER = 5;      // border overlap for kernel access
static constexpr float eps = 1e-5f;   // numerical stability
static constexpr float T_cr = 0.75f;  // color ratio threshold

// ── Helpers ──────────────────────────────────────────────────────────────

// CFA color index at absolute sensor position (row, col).
// Returns 0=R, 1=G, 2=B, 3=G2.
static inline int FC(int row, int col, unsigned filters)
{
    return static_cast<int>(
        (filters >> (((row << 1 & 14) | (col & 1)) << 1)) & 3);
}

// Mirror-reflect coordinate into [0, size-1].
static inline int mirror(int pos, int size)
{
    if (pos < 0) pos = -pos;
    if (pos >= size) pos = 2 * size - 2 - pos;
    return pos;
}

static inline float SQR(float x) { return x * x; }

// Median-like clamp: clamp x to the range [min(y,z), max(y,z)].
static inline float ULIM(float x, float y, float z)
{
    if (y < z)
        return std::clamp(x, y, z);
    else
        return std::clamp(x, z, y);
}

// Is this CFA channel green? (channel 1 or 3)
static inline bool is_green(int ch) { return (ch & 1) != 0; }

// ── Border interpolation ────────────────────────────────────────────────
// Simple bilinear interpolation for the outermost pixels that tiles
// cannot cover properly.

static void border_interpolate(float* rgb, const float* cfa_data,
                                int width, int height,
                                unsigned filters,
                                int top_margin, int left_margin,
                                int border)
{
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (row >= border && row < height - border &&
                col >= border && col < width - border)
                continue;

            int idx = row * width + col;
            int ch = FC(row + top_margin, col + left_margin, filters);

            // Sum same-color neighbours within 3x3
            float sum[3] = {};
            int count[3] = {};

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    int r = row + dr, c = col + dc;
                    if (r < 0 || r >= height || c < 0 || c >= width)
                        continue;
                    int nch = FC(r + top_margin, c + left_margin, filters);
                    // Map G2(3) → G(1)
                    int rgb_ch = (nch == 3) ? 1 : nch;
                    sum[rgb_ch] += cfa_data[r * width + c];
                    count[rgb_ch]++;
                }
            }

            int my_rgb_ch = (ch == 3) ? 1 : ch;
            for (int c = 0; c < 3; ++c) {
                if (c == my_rgb_ch)
                    rgb[idx * 3 + c] = cfa_data[idx];
                else if (count[c] > 0)
                    rgb[idx * 3 + c] = sum[c] / count[c];
                else
                    rgb[idx * 3 + c] = 0.0f;
            }
        }
    }
}

// ── Main AMaZE function ─────────────────────────────────────────────────

AmazeResult amaze_demosaic_buffer(
    const float* cfa_data,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt)
{
    AmazeResult result;
    result.width  = width;
    result.height = height;
    result.rgb.resize(static_cast<size_t>(width) * height * 3, 0.0f);

    const float hclip = 0.8f * clip_pt;  // [GAP-1] forced HA threshold

    // Determine CFA phase offsets for the B-coset (used in Phase 3)
    // ex, ey: offsets such that FC(ey+top_margin, ex+left_margin) == 2 (blue)
    int ex = 0, ey = 0;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c)
            if (FC(r + top_margin, c + left_margin, filters) == 2) {
                ey = r; ex = c;
            }

    // Process in tiles with overlap
    const int tile_overlap = 16;
    const int tile_inner = TS - 2 * tile_overlap;

    // Number of tiles
    int ntiles_h = (width  + tile_inner - 1) / tile_inner;
    int ntiles_v = (height + tile_inner - 1) / tile_inner;

    #pragma omp parallel for schedule(dynamic) collapse(2)
    for (int tv = 0; tv < ntiles_v; ++tv) {
        for (int th = 0; th < ntiles_h; ++th) {
            // Tile origin in the image
            int top  = tv * tile_inner - tile_overlap;
            int left = th * tile_inner - tile_overlap;

            // Actual tile dimensions (clipped to image)
            int tile_h = std::min(TS, height - top);
            int tile_w = std::min(TS, width  - left);

            // Working buffers (per-tile, stack-allocated where possible)
            std::vector<float> cfa(TS * TS, 0.0f);
            std::vector<float> rgb_tile(3 * TS * TS, 0.0f);

            std::vector<float> cd_h(TS * TS, 0.0f);  // H color difference
            std::vector<float> cd_v(TS * TS, 0.0f);  // V color difference
            std::vector<float> w_hv(TS * TS, 0.5f);  // H/V weight
            std::vector<float> w_np(TS * TS, 0.5f);  // diagonal weight

            std::vector<float> Dgrb0(TS * TS, 0.0f); // chroma diff ch0 (G-R)
            std::vector<float> Dgrb1(TS * TS, 0.0f); // chroma diff ch1 (G-B)

            std::vector<int> nyq(TS * TS, 0);         // Nyquist flags

            // Load CFA tile with mirror-reflection at edges
            for (int tr = 0; tr < tile_h; ++tr) {
                int sr = mirror(top + tr, height);
                for (int tc = 0; tc < tile_w; ++tc) {
                    int sc = mirror(left + tc, width);
                    cfa[tr * TS + tc] = cfa_data[sr * width + sc];
                }
            }

            // Local FC macro for tile coordinates → absolute sensor position
            auto fc = [&](int tr, int tc) -> int {
                int ar = mirror(top + tr, height) + top_margin;
                int ac = mirror(left + tc, width) + left_margin;
                return FC(ar, ac, filters);
            };

            // ════════════════════════════════════════════════════════════
            // Phase 1: Green channel interpolation (H/V)
            // ════════════════════════════════════════════════════════════

            // Temporary buffers for Phase 1
            std::vector<float> wh(TS * TS, 0.0f);    // gradient weight H
            std::vector<float> wv(TS * TS, 0.0f);    // gradient weight V
            std::vector<float> homog(TS * TS, 0.0f);  // homogeneity S
            std::vector<float> id_h(TS * TS, 0.0f);  // squared interp diff H
            std::vector<float> id_v(TS * TS, 0.0f);  // squared interp diff V

            // ── Phase 1a: Gradient weights and homogeneity ──────────────
            // Eq 3.1: W^H, W^V from same-color pixel differences
            // Eq 3.2: Homogeneity S from squared gradients
            for (int tr = 2; tr < tile_h - 2; ++tr) {
                for (int tc = 2; tc < tile_w - 2; ++tc) {
                    int indx = tr * TS + tc;

                    // Gradient weights (Eq 3.1)
                    // W^V: difference of same-color pixels at distance 2 vertically
                    float dv = std::abs(cfa[indx - TS * 2] - cfa[indx])
                             + std::abs(cfa[indx + TS * 2] - cfa[indx])
                             + std::abs(cfa[indx - TS] - cfa[indx + TS]);
                    float dh = std::abs(cfa[indx - 2] - cfa[indx])
                             + std::abs(cfa[indx + 2] - cfa[indx])
                             + std::abs(cfa[indx - 1] - cfa[indx + 1]);

                    wh[indx] = 1.0f / (dh + eps);
                    wv[indx] = 1.0f / (dv + eps);

                    // Homogeneity S (Eq 3.2)
                    homog[indx] = SQR(dv - dh);
                }
            }

            // ── Phase 1b: Cardinal color differences (CR + HA) ──────────
            // For each R/B pixel, compute green interpolation via color ratio
            // and Hamilton-Adams methods in each cardinal direction.
            for (int tr = 4; tr < tile_h - 4; ++tr) {
                for (int tc = 4; tc < tile_w - 4; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // [GAP-2] Sign convention
                    int sgn = (ch & 1) ? -1 : 1;  // always +1 at R/B sites

                    float cfav = cfa[indx];

                    // Hamilton-Adams (HA) in 4 cardinal directions
                    float ha_up    = cfa[indx - TS] + 0.5f * (cfa[indx] - cfa[indx - 2 * TS]);
                    float ha_down  = cfa[indx + TS] + 0.5f * (cfa[indx] - cfa[indx + 2 * TS]);
                    float ha_left  = cfa[indx - 1]  + 0.5f * (cfa[indx] - cfa[indx - 2]);
                    float ha_right = cfa[indx + 1]  + 0.5f * (cfa[indx] - cfa[indx + 2]);

                    // Color ratio (CR) in 4 directions
                    // CR uses weighted average of nearest same-color neighbours' ratios
                    // with swapped gradient weights
                    float cr_up, cr_down, cr_left, cr_right;

                    // Vertical CR
                    float g_up = cfa[indx - TS], g_down = cfa[indx + TS];
                    float sc_up2 = cfa[indx - 2 * TS], sc_down2 = cfa[indx + 2 * TS];

                    // CR: estimate green using color ratio method.
                    // The color ratio at the green neighbour is estimated as:
                    //   CR = G_neighbour / R_interpolated
                    // where R_interpolated = average(R_center, R_far).
                    // Green estimate = CR * R_center = 2*G*R_center/(R_center+R_far).
                    if (sc_up2 > eps)
                        cr_up = g_up * 2.0f * cfav / (cfav + sc_up2 + eps);
                    else
                        cr_up = ha_up;

                    if (sc_down2 > eps)
                        cr_down = g_down * 2.0f * cfav / (cfav + sc_down2 + eps);
                    else
                        cr_down = ha_down;

                    // Horizontal CR
                    float g_left = cfa[indx - 1], g_right = cfa[indx + 1];
                    float sc_left2 = cfa[indx - 2], sc_right2 = cfa[indx + 2];

                    if (sc_left2 > eps)
                        cr_left = g_left * 2.0f * cfav / (cfav + sc_left2 + eps);
                    else
                        cr_left = ha_left;

                    if (sc_right2 > eps)
                        cr_right = g_right * 2.0f * cfav / (cfav + sc_right2 + eps);
                    else
                        cr_right = ha_right;

                    // Per-direction selection: if CR deviates from 1 by > T_cr, use HA
                    float g_est_up, g_est_down, g_est_left, g_est_right;

                    if (cfav > eps) {
                        g_est_up    = (std::abs(1.0f - cr_up / cfav)    < T_cr) ? cr_up    : ha_up;
                        g_est_down  = (std::abs(1.0f - cr_down / cfav)  < T_cr) ? cr_down  : ha_down;
                        g_est_left  = (std::abs(1.0f - cr_left / cfav)  < T_cr) ? cr_left  : ha_left;
                        g_est_right = (std::abs(1.0f - cr_right / cfav) < T_cr) ? cr_right : ha_right;
                    } else {
                        g_est_up = ha_up;
                        g_est_down = ha_down;
                        g_est_left = ha_left;
                        g_est_right = ha_right;
                    }

                    // [GAP-1] Forced HA fallback near highlights
                    float ha_v = (wv[indx - TS] * ha_up + wv[indx + TS] * ha_down)
                               / (wv[indx - TS] + wv[indx + TS] + eps);
                    float ha_h = (wh[indx - 1] * ha_left + wh[indx + 1] * ha_right)
                               / (wh[indx - 1] + wh[indx + 1] + eps);

                    if (cfav > hclip || ha_v > hclip || ha_h > hclip) {
                        g_est_up = ha_up;
                        g_est_down = ha_down;
                        g_est_left = ha_left;
                        g_est_right = ha_right;
                    }

                    // Combine up+down into V, left+right into H using gradient weights
                    // Direct weighting: up weight × up estimate (smooth direction
                    // gets more weight for the estimate from that direction)
                    float gv = (wv[indx - TS] * g_est_up + wv[indx + TS] * g_est_down)
                             / (wv[indx - TS] + wv[indx + TS] + eps);
                    float gh = (wh[indx - 1] * g_est_left + wh[indx + 1] * g_est_right)
                             / (wh[indx - 1] + wh[indx + 1] + eps);

                    // Store color differences with sign convention [GAP-2]
                    // At R/B: sgn=+1, cd = G_interp - cfa
                    cd_v[indx] = sgn * (gv - cfav);
                    cd_h[indx] = sgn * (gh - cfav);

                    // [GAP-4] Squared directional interp differences
                    // MIN of HA and CR disagreements
                    id_v[indx] = std::min(SQR(ha_up - ha_down), SQR(cr_up - cr_down));
                    id_h[indx] = std::min(SQR(ha_left - ha_right), SQR(cr_left - cr_right));
                }
            }

            // Also compute CD at green sites
            for (int tr = 4; tr < tile_h - 4; ++tr) {
                for (int tc = 4; tc < tile_w - 4; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (!is_green(ch)) continue;

                    // [GAP-2] At green sites: sgn = -1, CD = cfa - G_interp
                    // G_interp here means the interpolated value of the missing
                    // R or B channel neighbor contribution
                    float cfav = cfa[indx];

                    // HA for missing channels at green sites
                    float ha_v = cfa[indx - TS] + 0.5f * (cfa[indx] - cfa[indx - 2 * TS]);
                    float ha_h = cfa[indx - 1]  + 0.5f * (cfa[indx] - cfa[indx - 2]);

                    // At green sites, the cardinal neighbors are R/B
                    // Direct weighting: weight at neighbor position × value at that position
                    float g_v = (wv[indx - TS] * cfa[indx - TS] + wv[indx + TS] * cfa[indx + TS])
                              / (wv[indx - TS] + wv[indx + TS] + eps);
                    float g_h = (wh[indx - 1] * cfa[indx - 1] + wh[indx + 1] * cfa[indx + 1])
                              / (wh[indx - 1] + wh[indx + 1] + eps);

                    cd_v[indx] = -(g_v - cfav);  // = cfav - g_v
                    cd_h[indx] = -(g_h - cfav);  // = cfav - g_h

                    // Directional interpolation differences at green sites
                    // (needed for Phase 1e w_hv computation)
                    id_v[indx] = SQR(cfa[indx - TS] - cfa[indx + TS]);
                    id_h[indx] = SQR(cfa[indx - 1] - cfa[indx + 1]);
                }
            }

            // ── Phase 1c: Variance-based method selection + bounding ────
            // [GAP-3] Two-path bounding logic for R/B vs G sites
            for (int tr = 4; tr < tile_h - 4; ++tr) {
                for (int tc = 4; tc < tile_w - 4; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    float cfav = cfa[indx];

                    // Variance of HA vs CR along V and H (Eq 3.4-3.6)
                    // Use 3-pixel same-color neighborhoods
                    // For R/B sites, compare variance of the two methods
                    if (!is_green(ch)) {
                        // Variance for V direction
                        float ha_v_var = SQR(cfa[indx - TS] + 0.5f * (cfa[indx] - cfa[indx - 2*TS]) - cfav)
                                       + SQR(cfa[indx + TS] + 0.5f * (cfa[indx] - cfa[indx + 2*TS]) - cfav);
                        float cr_v_var = 0.0f;
                        if (cfa[indx - 2*TS] > eps && cfa[indx + 2*TS] > eps) {
                            cr_v_var = SQR(cfa[indx - TS] * cfav / cfa[indx - 2*TS] - cfav)
                                     + SQR(cfa[indx + TS] * cfav / cfa[indx + 2*TS] - cfav);
                        } else {
                            cr_v_var = ha_v_var + 1.0f; // force HA
                        }

                        float ha_h_var = SQR(cfa[indx - 1] + 0.5f * (cfa[indx] - cfa[indx - 2]) - cfav)
                                       + SQR(cfa[indx + 1] + 0.5f * (cfa[indx] - cfa[indx + 2]) - cfav);
                        float cr_h_var = 0.0f;
                        if (cfa[indx - 2] > eps && cfa[indx + 2] > eps) {
                            cr_h_var = SQR(cfa[indx - 1] * cfav / cfa[indx - 2] - cfav)
                                     + SQR(cfa[indx + 1] * cfav / cfa[indx + 2] - cfav);
                        } else {
                            cr_h_var = ha_h_var + 1.0f;
                        }

                        // Choose method with lower variance
                        // (This refines cd_v, cd_h from the initial per-direction selection)
                        // Already done in Phase 1b per-direction; this is the refinement
                    }

                    // [GAP-3] Bounding
                    if (!is_green(ch)) {
                        // R/B site: sgn=+1, CD = G - cfa
                        // Test CD < 0 (interpolated G below sampled R/B)
                        float cdv = cd_v[indx];
                        float reconstv = cfav + cdv;  // reconstructed value

                        if (cdv < 0) {
                            if (3.0f * std::abs(cdv) > (reconstv + cfav)) {
                                // Hard clamp via ULIM
                                float gv_ulim = ULIM(cfav + cdv,
                                    cfa[indx - TS] - cfa[indx - 2*TS] + cfav,
                                    cfa[indx + TS] - cfa[indx + 2*TS] + cfav);
                                cd_v[indx] = gv_ulim - cfav;
                            } else {
                                float w = 1.0f + 3.0f * cdv / (eps + reconstv + cfav);
                                float gv_ulim = ULIM(cfav + cdv,
                                    cfa[indx - TS] - cfa[indx - 2*TS] + cfav,
                                    cfa[indx + TS] - cfa[indx + 2*TS] + cfav);
                                cd_v[indx] = w * cdv + (1.0f - w) * (gv_ulim - cfav);
                            }
                        }
                        if (cfav + cd_v[indx] > clip_pt) {
                            float gv_ulim = ULIM(cfav + cd_v[indx],
                                cfa[indx - TS] - cfa[indx - 2*TS] + cfav,
                                cfa[indx + TS] - cfa[indx + 2*TS] + cfav);
                            cd_v[indx] = gv_ulim - cfav;
                        }

                        float cdh = cd_h[indx];
                        float reconsth = cfav + cdh;

                        if (cdh < 0) {
                            if (3.0f * std::abs(cdh) > (reconsth + cfav)) {
                                float gh_ulim = ULIM(cfav + cdh,
                                    cfa[indx - 1] - cfa[indx - 2] + cfav,
                                    cfa[indx + 1] - cfa[indx + 2] + cfav);
                                cd_h[indx] = gh_ulim - cfav;
                            } else {
                                float w = 1.0f + 3.0f * cdh / (eps + reconsth + cfav);
                                float gh_ulim = ULIM(cfav + cdh,
                                    cfa[indx - 1] - cfa[indx - 2] + cfav,
                                    cfa[indx + 1] - cfa[indx + 2] + cfav);
                                cd_h[indx] = w * cdh + (1.0f - w) * (gh_ulim - cfav);
                            }
                        }
                        if (cfav + cd_h[indx] > clip_pt) {
                            float gh_ulim = ULIM(cfav + cd_h[indx],
                                cfa[indx - 1] - cfa[indx - 2] + cfav,
                                cfa[indx + 1] - cfa[indx + 2] + cfav);
                            cd_h[indx] = gh_ulim - cfav;
                        }
                    } else {
                        // [GAP-3] G site: sgn=-1, CD = cfa - G_interp
                        // Test CD > 0
                        float cdv = cd_v[indx];
                        float reconstv = cfav - cdv;  // reconstructed R/B

                        if (cdv > 0) {
                            if (3.0f * cdv > (reconstv + cfav)) {
                                float gv_ulim = ULIM(reconstv,
                                    cfa[indx - TS], cfa[indx + TS]);
                                cd_v[indx] = cfav - gv_ulim;
                            } else {
                                float w = 1.0f - 3.0f * cdv / (eps + reconstv + cfav);
                                float gv_ulim = ULIM(reconstv,
                                    cfa[indx - TS], cfa[indx + TS]);
                                cd_v[indx] = w * cdv + (1.0f - w) * (cfav - gv_ulim);
                            }
                        }
                        if (reconstv > clip_pt) {
                            float gv_ulim = ULIM(cfav - cdv,
                                cfa[indx - TS], cfa[indx + TS]);
                            cd_v[indx] = cfav - gv_ulim;
                        }

                        float cdh = cd_h[indx];
                        float reconsth = cfav - cdh;

                        if (cdh > 0) {
                            if (3.0f * cdh > (reconsth + cfav)) {
                                float gh_ulim = ULIM(reconsth,
                                    cfa[indx - 1], cfa[indx + 1]);
                                cd_h[indx] = cfav - gh_ulim;
                            } else {
                                float w = 1.0f - 3.0f * cdh / (eps + reconsth + cfav);
                                float gh_ulim = ULIM(reconsth,
                                    cfa[indx - 1], cfa[indx + 1]);
                                cd_h[indx] = w * cdh + (1.0f - w) * (cfav - gh_ulim);
                            }
                        }
                        if (reconsth > clip_pt) {
                            float gh_ulim = ULIM(cfav - cdh,
                                cfa[indx - 1], cfa[indx + 1]);
                            cd_h[indx] = cfav - gh_ulim;
                        }
                    }
                }
            }

            // ── Phase 1d: Post-bounding squared values [GAP-6] ──────────
            std::vector<float> cd_sq_v(TS * TS, 0.0f);
            std::vector<float> cd_sq_h(TS * TS, 0.0f);
            std::vector<float> cd_sq_vh(TS * TS, 0.0f);

            for (int tr = 4; tr < tile_h - 4; ++tr) {
                for (int tc = 4; tc < tile_w - 4; ++tc) {
                    int indx = tr * TS + tc;
                    cd_sq_v[indx]  = SQR(cd_v[indx]);
                    cd_sq_h[indx]  = SQR(cd_h[indx]);
                    cd_sq_vh[indx] = SQR(cd_v[indx] - cd_h[indx]);
                }
            }

            // ── Phase 1e: H/V combination weights W^HV ─────────────────
            // Computed at ALL pixel positions (R/B and green) so the
            // confidence check in Phase 1h has valid diagonal neighbour
            // values. Without green-site w_hv, the confidence check
            // clamps every R/B pixel's w_hv to 0.5, killing directionality.
            for (int tr = 6; tr < tile_h - 6; ++tr) {
                for (int tc = 6; tc < tile_w - 6; ++tc) {
                    int indx = tr * TS + tc;

                    // Variance of CD over 4-pixel neighborhood
                    // Sum over same-color pixels at distance 2 in cardinal dirs
                    float var_h = eps, var_v = eps;
                    float diff_h = eps, diff_v = eps;

                    for (int d = -2; d <= 2; d += 2) {
                        if (d == 0) continue;
                        int idx_v = (tr + d) * TS + tc;
                        int idx_h = tr * TS + (tc + d);

                        var_v += cd_sq_v[idx_v];
                        var_h += cd_sq_h[idx_h];

                        diff_v += id_v[idx_v];
                        diff_h += id_h[idx_h];
                    }
                    // Add center
                    var_v += cd_sq_v[indx];
                    var_h += cd_sq_h[indx];
                    diff_v += id_v[indx];
                    diff_h += id_h[indx];

                    float w_var  = var_h / (var_h + var_v);
                    float w_diff = diff_h / (diff_h + diff_v);

                    // [GAP-7] Use w_var when both agree AND w_diff is weaker
                    if ((0.5f - w_var) * (0.5f - w_diff) > 0.0f &&
                        std::abs(0.5f - w_diff) < std::abs(0.5f - w_var)) {
                        w_hv[indx] = w_var;
                    } else {
                        w_hv[indx] = w_diff;
                    }
                }
            }

            // ── Phase 1f: Nyquist detection ─────────────────────────────
            // Gaussian kernel coefficients from thesis
            // Nyquist quincunx Gaussian (5x5)
            static const float gq[5][5] = {
                {0.037f, 0.0f,   0.073f, 0.0f,   0.037f},
                {0.0f,   0.104f, 0.0f,   0.104f, 0.0f  },
                {0.073f, 0.0f,   0.147f, 0.0f,   0.073f},
                {0.0f,   0.104f, 0.0f,   0.104f, 0.0f  },
                {0.037f, 0.0f,   0.073f, 0.0f,   0.037f}
            };
            // Nyquist full Gaussian (5x5)
            static const float gf[5][5] = {
                {0.018f, 0.031f, 0.037f, 0.031f, 0.018f},
                {0.031f, 0.052f, 0.062f, 0.052f, 0.031f},
                {0.037f, 0.062f, 0.074f, 0.062f, 0.037f},
                {0.031f, 0.052f, 0.062f, 0.052f, 0.031f},
                {0.018f, 0.031f, 0.037f, 0.031f, 0.018f}
            };

            for (int tr = 6; tr < tile_h - 6; ++tr) {
                for (int tc = 6; tc < tile_w - 6; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // Compute SD = (CD_v - CD_h)^2 already in cd_sq_vh
                    // Apply quincunx Gaussian to SD → E_diff
                    float e_diff = 0.0f;
                    for (int dr = -2; dr <= 2; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            float w = gq[dr + 2][dc + 2];
                            if (w > 0.0f)
                                e_diff += w * cd_sq_vh[(tr + dr) * TS + (tc + dc)];
                        }
                    }

                    // Apply full Gaussian to homogeneity S → E_grad
                    float e_grad = 0.0f;
                    for (int dr = -2; dr <= 2; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            e_grad += gf[dr + 2][dc + 2] * homog[(tr + dr) * TS + (tc + dc)];
                        }
                    }

                    // Nyquist test
                    nyq[indx] = (e_diff / (e_grad + eps) > 0.5f) ? 1 : 0;
                }
            }

            // Nyquist majority voting: 8 same-color neighbours within radius 2
            std::vector<int> nyq2(TS * TS, 0);
            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // Count Nyquist neighbours (same-color at distance 2)
                    int ncount = 0;
                    ncount += nyq[(tr - 2) * TS + tc];
                    ncount += nyq[(tr + 2) * TS + tc];
                    ncount += nyq[tr * TS + (tc - 2)];
                    ncount += nyq[tr * TS + (tc + 2)];
                    ncount += nyq[(tr - 2) * TS + (tc - 2)];
                    ncount += nyq[(tr - 2) * TS + (tc + 2)];
                    ncount += nyq[(tr + 2) * TS + (tc - 2)];
                    ncount += nyq[(tr + 2) * TS + (tc + 2)];

                    if (ncount >= 5)
                        nyq2[indx] = 1;
                    else if (ncount <= 3)
                        nyq2[indx] = 0;
                    else
                        nyq2[indx] = nyq[indx];
                }
            }
            std::swap(nyq, nyq2);

            // ── Phase 1g: Nyquist interpolation ─────────────────────────
            // [GAP-5] Wide-area recalc with actual variance formula
            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch) || !nyq[indx]) continue;

                    // 13x13 area, stepping by 2, only Nyquist-flagged pixels
                    float sumh = 0, sumv = 0;
                    float sumsqh = 0, sumsqv = 0;
                    int areawt = 0;

                    for (int dy = -6; dy <= 6; dy += 2) {
                        for (int dx = -6; dx <= 6; dx += 2) {
                            int ni = (tr + dy) * TS + (tc + dx);
                            if (tr + dy < 2 || tr + dy >= tile_h - 2 ||
                                tc + dx < 2 || tc + dx >= tile_w - 2)
                                continue;
                            if (!nyq[ni]) continue;

                            areawt++;
                            float cv = cfa[ni];
                            float l = (tc + dx >= 1) ? cfa[ni - 1] : cv;
                            float r = (tc + dx < tile_w - 1) ? cfa[ni + 1] : cv;
                            float u = (tr + dy >= 1) ? cfa[ni - TS] : cv;
                            float d = (tr + dy < tile_h - 1) ? cfa[ni + TS] : cv;

                            sumh += cv - 0.5f * (l + r);
                            sumv += cv - 0.5f * (u + d);
                            sumsqh += 0.5f * (SQR(cv - l) + SQR(cv - r));
                            sumsqv += 0.5f * (SQR(cv - u) + SQR(cv - d));
                        }
                    }

                    if (areawt > 0) {
                        float var_h = std::max(0.0f, areawt * sumsqh - SQR(sumh));
                        float var_v = std::max(0.0f, areawt * sumsqv - SQR(sumv));
                        w_hv[indx] = var_h / (var_h + var_v + eps);
                    }
                }
            }

            // ── Phase 1h: Populate green + confidence check ─────────────
            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);

                    if (is_green(ch)) {
                        rgb_tile[indx * 3 + 1] = cfa[indx];
                        continue;
                    }

                    // Confidence check: compare W^HV with average of 4 diagonal
                    // neighbours' W^HV. Use average if closer to 0.5.
                    float whv = w_hv[indx];
                    float avg_diag = 0.25f * (
                        w_hv[(tr - 1) * TS + (tc - 1)] +
                        w_hv[(tr - 1) * TS + (tc + 1)] +
                        w_hv[(tr + 1) * TS + (tc - 1)] +
                        w_hv[(tr + 1) * TS + (tc + 1)]);

                    if (std::abs(0.5f - avg_diag) < std::abs(0.5f - whv))
                        whv = avg_diag;

                    // Final green
                    float g_est = cfa[indx] + cd_v[indx] * whv + cd_h[indx] * (1.0f - whv);
                    rgb_tile[indx * 3 + 1] = std::clamp(g_est, 0.0f, clip_pt);
                }
            }

            // ── Phase 1i: Nyquist curvature refinement ──────────────────
            // Curvature quincunx Gaussian kernel
            static const float gc[5][5] = {
                {0.029f, 0.0f,   0.07f,  0.0f,   0.029f},
                {0.0f,   0.109f, 0.0f,   0.109f, 0.0f  },
                {0.07f,  0.0f,   0.17f,  0.0f,   0.07f },
                {0.0f,   0.109f, 0.0f,   0.109f, 0.0f  },
                {0.029f, 0.0f,   0.07f,  0.0f,   0.029f}
            };

            for (int tr = 10; tr < tile_h - 10; ++tr) {
                for (int tc = 10; tc < tile_w - 10; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch) || !nyq[indx]) continue;

                    float g_hat = rgb_tile[indx * 3 + 1];

                    // Horizontal curvature
                    float ch_h = SQR(g_hat - 0.5f * (
                        rgb_tile[(indx - 1) * 3 + 1] + rgb_tile[(indx + 1) * 3 + 1]));
                    // Vertical curvature
                    float cv_v = SQR(g_hat - 0.5f * (
                        rgb_tile[(indx - TS) * 3 + 1] + rgb_tile[(indx + TS) * 3 + 1]));

                    // Apply quincunx Gaussian to curvatures
                    float h_curv = 0.0f, v_curv = 0.0f;
                    for (int dr = -2; dr <= 2; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            float w = gc[dr + 2][dc + 2];
                            if (w <= 0.0f) continue;
                            int ni = (tr + dr) * TS + (tc + dc);
                            float g_n = rgb_tile[ni * 3 + 1];
                            float g_l = rgb_tile[(ni - 1) * 3 + 1];
                            float g_r = rgb_tile[(ni + 1) * 3 + 1];
                            float g_u = rgb_tile[(ni - TS) * 3 + 1];
                            float g_d = rgb_tile[(ni + TS) * 3 + 1];

                            h_curv += w * SQR(g_n - 0.5f * (g_l + g_r));
                            v_curv += w * SQR(g_n - 0.5f * (g_u + g_d));
                        }
                    }

                    // Recompute green using curvature weights
                    float cd_new = (cd_h[indx] * v_curv + cd_v[indx] * h_curv)
                                 / (h_curv + v_curv + eps);
                    rgb_tile[indx * 3 + 1] = std::clamp(cfa[indx] + cd_new, 0.0f, clip_pt);
                }
            }

            // ════════════════════════════════════════════════════════════
            // Phase 2: Diagonal green refinement
            // ════════════════════════════════════════════════════════════

            // [GAP-14] Diagonal variance at green sites only
            std::vector<float> vp(TS * TS, 0.0f);  // V^P (positive diagonal)
            std::vector<float> vn(TS * TS, 0.0f);  // V^N (negative diagonal)

            // ── Phase 2a: Diagonal gradients + chroma interpolation ─────
            std::vector<float> rbint(TS * TS, 0.0f);  // [GAP-9]

            for (int tr = 6; tr < tile_h - 6; ++tr) {
                for (int tc = 6; tc < tile_w - 6; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);

                    // [GAP-14] Diagonal variance only at green sites
                    if (is_green(ch)) {
                        // Diagonal differences for variance estimation
                        float dp = std::abs(cfa[(tr - 1) * TS + (tc - 1)] -
                                           cfa[(tr + 1) * TS + (tc + 1)]);
                        float dn = std::abs(cfa[(tr - 1) * TS + (tc + 1)] -
                                           cfa[(tr + 1) * TS + (tc - 1)]);
                        vp[indx] = SQR(dp);
                        vn[indx] = SQR(dn);

                        // Set rbint at green sites so Phase 2c color ratios
                        // have valid denominators at cardinal neighbor positions.
                        // At green sites, rbint approximates the local midpoint
                        // as the green CFA value itself.
                        rbint[indx] = cfa[indx];
                        continue;
                    }

                    // At R/B sites: diagonal chroma interpolation
                    float cfav = cfa[indx];
                    float g_est = rgb_tile[indx * 3 + 1];

                    // Diagonal gradients (Eq 3.7)
                    float dp_grad = std::abs(cfa[(tr - 1) * TS + (tc - 1)] - cfa[(tr + 1) * TS + (tc + 1)])
                                  + std::abs(cfa[(tr - 1) * TS + (tc + 1)] - cfav)
                                  + std::abs(cfa[(tr + 1) * TS + (tc - 1)] - cfav);
                    float dn_grad = std::abs(cfa[(tr - 1) * TS + (tc + 1)] - cfa[(tr + 1) * TS + (tc - 1)])
                                  + std::abs(cfa[(tr - 1) * TS + (tc - 1)] - cfav)
                                  + std::abs(cfa[(tr + 1) * TS + (tc + 1)] - cfav);

                    float wp_grad = 1.0f / (dp_grad + eps);
                    float wn_grad = 1.0f / (dn_grad + eps);

                    // For each diagonal direction, estimate the missing channel
                    // NE(+1,-1), SW(-1,+1) → positive diagonal
                    // NW(-1,-1), SE(+1,+1) → negative diagonal
                    float diag_ne = cfa[(tr - 1) * TS + (tc + 1)];
                    float diag_sw = cfa[(tr + 1) * TS + (tc - 1)];
                    float diag_nw = cfa[(tr - 1) * TS + (tc - 1)];
                    float diag_se = cfa[(tr + 1) * TS + (tc + 1)];

                    // Same-color diagonal at distance 2
                    float sc_ne2 = cfa[(tr - 2) * TS + (tc + 2)];
                    float sc_sw2 = cfa[(tr + 2) * TS + (tc - 2)];
                    float sc_nw2 = cfa[(tr - 2) * TS + (tc - 2)];
                    float sc_se2 = cfa[(tr + 2) * TS + (tc + 2)];

                    // CR for each diagonal
                    float cr_ne = (cfav + sc_ne2 > eps) ? 2.0f * diag_ne / (cfav + sc_ne2) : 1.0f;
                    float cr_sw = (cfav + sc_sw2 > eps) ? 2.0f * diag_sw / (cfav + sc_sw2) : 1.0f;
                    float cr_nw = (cfav + sc_nw2 > eps) ? 2.0f * diag_nw / (cfav + sc_nw2) : 1.0f;
                    float cr_se = (cfav + sc_se2 > eps) ? 2.0f * diag_se / (cfav + sc_se2) : 1.0f;

                    // HA for each diagonal
                    float ha_ne = diag_ne + 0.5f * (cfav - sc_ne2);
                    float ha_sw = diag_sw + 0.5f * (cfav - sc_sw2);
                    float ha_nw = diag_nw + 0.5f * (cfav - sc_nw2);
                    float ha_se = diag_se + 0.5f * (cfav - sc_se2);

                    // Select CR or HA
                    float b_ne = (std::abs(1.0f - cr_ne) < T_cr) ? cr_ne * 0.5f * (cfav + sc_ne2) : ha_ne;
                    float b_sw = (std::abs(1.0f - cr_sw) < T_cr) ? cr_sw * 0.5f * (cfav + sc_sw2) : ha_sw;
                    float b_nw = (std::abs(1.0f - cr_nw) < T_cr) ? cr_nw * 0.5f * (cfav + sc_nw2) : ha_nw;
                    float b_se = (std::abs(1.0f - cr_se) < T_cr) ? cr_se * 0.5f * (cfav + sc_se2) : ha_se;

                    // Combine into positive/negative diagonal using gradient weights
                    float bp = (wp_grad * b_ne + wn_grad * b_sw) / (wp_grad + wn_grad);
                    float bn = (wp_grad * b_nw + wn_grad * b_se) / (wp_grad + wn_grad);

                    // [GAP-9] rbint = average of sampled and interpolated
                    rbint[indx] = 0.5f * (cfav + (wp_grad * bp + wn_grad * bn) / (wp_grad + wn_grad));
                }
            }

            // ── Phase 2b: Combine diagonals with quincunx-complement Gaussian ─
            // Diagonal quincunx-complement kernel
            static const float gd[5][5] = {
                {0.0f,   0.056f, 0.0f,   0.056f, 0.0f  },
                {0.056f, 0.0f,   0.137f, 0.0f,   0.056f},
                {0.0f,   0.137f, 0.0f,   0.137f, 0.0f  },
                {0.056f, 0.0f,   0.137f, 0.0f,   0.056f},
                {0.0f,   0.056f, 0.0f,   0.056f, 0.0f  }
            };

            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // Apply quincunx-complement Gaussian on V^P, V^N
                    float wp_sum = 0.0f, wn_sum = 0.0f;
                    for (int dr = -2; dr <= 2; ++dr) {
                        for (int dc = -2; dc <= 2; ++dc) {
                            float w = gd[dr + 2][dc + 2];
                            if (w <= 0.0f) continue;
                            int ni = (tr + dr) * TS + (tc + dc);
                            wp_sum += w * vp[ni];
                            wn_sum += w * vn[ni];
                        }
                    }

                    // Diagonal weight (Eq 3.9)
                    w_np[indx] = wn_sum / (wp_sum + wn_sum + eps);
                }
            }

            // ── Phase 2c: Green from diagonal chroma ────────────────────
            // When diagonal confidence > H/V, re-interpolate green
            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // Confidence check for diagonal
                    float wnp = w_np[indx];
                    float avg_diag = 0.25f * (
                        w_np[(tr - 1) * TS + (tc - 1)] +
                        w_np[(tr - 1) * TS + (tc + 1)] +
                        w_np[(tr + 1) * TS + (tc - 1)] +
                        w_np[(tr + 1) * TS + (tc + 1)]);

                    if (std::abs(0.5f - avg_diag) < std::abs(0.5f - wnp))
                        wnp = avg_diag;

                    float whv = w_hv[indx];

                    // Only re-interpolate if diagonal is more confident than H/V
                    if (std::abs(0.5f - wnp) <= std::abs(0.5f - whv))
                        continue;

                    // Re-interpolate green using color ratios with rbint
                    float cfav = cfa[indx];
                    float ri = rbint[indx];

                    // Cardinal neighbors' rbint values
                    float ri_u = rbint[(tr - 1) * TS + tc];
                    float ri_d = rbint[(tr + 1) * TS + tc];
                    float ri_l = rbint[tr * TS + (tc - 1)];
                    float ri_r = rbint[tr * TS + (tc + 1)];

                    // Green neighbors
                    float g_u = rgb_tile[((tr - 1) * TS + tc) * 3 + 1];
                    float g_d = rgb_tile[((tr + 1) * TS + tc) * 3 + 1];
                    float g_l = rgb_tile[(tr * TS + (tc - 1)) * 3 + 1];
                    float g_r = rgb_tile[(tr * TS + (tc + 1)) * 3 + 1];

                    // CR for each cardinal with rbint denominators
                    float cr_u = (ri + ri_u > eps) ? 2.0f * g_u / (ri + ri_u) : 1.0f;
                    float cr_d = (ri + ri_d > eps) ? 2.0f * g_d / (ri + ri_d) : 1.0f;
                    float cr_l = (ri + ri_l > eps) ? 2.0f * g_l / (ri + ri_l) : 1.0f;
                    float cr_r = (ri + ri_r > eps) ? 2.0f * g_r / (ri + ri_r) : 1.0f;

                    // HA fallback
                    float ha_u = g_u + 0.5f * (cfav - cfa[(tr - 2) * TS + tc]);
                    float ha_d = g_d + 0.5f * (cfav - cfa[(tr + 2) * TS + tc]);
                    float ha_l = g_l + 0.5f * (cfav - cfa[tr * TS + (tc - 2)]);
                    float ha_r = g_r + 0.5f * (cfav - cfa[tr * TS + (tc + 2)]);

                    float ge_u = (std::abs(1.0f - cr_u) < T_cr) ? cr_u * 0.5f * (ri + ri_u) : ha_u;
                    float ge_d = (std::abs(1.0f - cr_d) < T_cr) ? cr_d * 0.5f * (ri + ri_d) : ha_d;
                    float ge_l = (std::abs(1.0f - cr_l) < T_cr) ? cr_l * 0.5f * (ri + ri_l) : ha_l;
                    float ge_r = (std::abs(1.0f - cr_r) < T_cr) ? cr_r * 0.5f * (ri + ri_r) : ha_r;

                    // Combine using gradient weights (direct: weight × same-dir estimate)
                    float gv2 = (wv[indx - TS] * ge_u + wv[indx + TS] * ge_d)
                              / (wv[indx - TS] + wv[indx + TS] + eps);
                    float gh2 = (wh[indx - 1] * ge_l + wh[indx + 1] * ge_r)
                              / (wh[indx - 1] + wh[indx + 1] + eps);

                    // [GAP-8] Diagonal bounding
                    float rbp_v = 0.5f * (cfav + gv2);
                    if (rbp_v < cfav) {
                        if (2.0f * rbp_v < cfav) {
                            gv2 = ULIM(gv2, ge_u, ge_d);
                        } else {
                            float w = 2.0f * (cfav - rbp_v) / (eps + rbp_v + cfav);
                            gv2 = w * ULIM(gv2, ge_u, ge_d) + (1.0f - w) * gv2;
                        }
                    }
                    if (gv2 > clip_pt) gv2 = ULIM(gv2, ge_u, ge_d);

                    float rbp_h = 0.5f * (cfav + gh2);
                    if (rbp_h < cfav) {
                        if (2.0f * rbp_h < cfav) {
                            gh2 = ULIM(gh2, ge_l, ge_r);
                        } else {
                            float w = 2.0f * (cfav - rbp_h) / (eps + rbp_h + cfav);
                            gh2 = w * ULIM(gh2, ge_l, ge_r) + (1.0f - w) * gh2;
                        }
                    }
                    if (gh2 > clip_pt) gh2 = ULIM(gh2, ge_l, ge_r);

                    // Combine H/V using W^HV weights
                    float g_new = whv * gv2 + (1.0f - whv) * gh2;
                    rgb_tile[indx * 3 + 1] = std::clamp(g_new, 0.0f, clip_pt);

                    // Recalculate color difference
                    cd_v[indx] = gv2 - cfav;
                    cd_h[indx] = gh2 - cfav;
                }
            }

            // ════════════════════════════════════════════════════════════
            // Phase 3: Chroma interpolation
            // ════════════════════════════════════════════════════════════

            // First, compute initial chroma differences at R and B sites
            for (int tr = 8; tr < tile_h - 8; ++tr) {
                for (int tc = 8; tc < tile_w - 8; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    float g = rgb_tile[indx * 3 + 1];
                    float cd = g - cfa[indx];  // G - R at R sites, G - B at B sites

                    // Store in unified array initially
                    Dgrb0[indx] = cd;
                }
            }

            // [GAP-11] Split into separate R and B chroma arrays
            // After split: Dgrb0 = G-R (nonzero at R sites), Dgrb1 = G-B (nonzero at B sites)
            for (int tr = 0; tr < tile_h; ++tr) {
                for (int tc = 0; tc < tile_w; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (ch == 2) {  // Blue site
                        Dgrb1[indx] = Dgrb0[indx];
                        Dgrb0[indx] = 0.0f;
                    }
                }
            }

            // ── Phase 3b: Cross-color chroma interpolation ──────────────
            // Blue CD at red positions, red CD at blue positions
            for (int tr = 10; tr < tile_h - 10; ++tr) {
                for (int tc = 10; tc < tile_w - 10; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (is_green(ch)) continue;

                    // Determine which channel we need to interpolate
                    // At R sites (ch==0): need B chroma (Dgrb1)
                    // At B sites (ch==2): need R chroma (Dgrb0)
                    float* src = (ch == 0) ? Dgrb1.data() : Dgrb0.data();
                    float* dst = (ch == 0) ? &Dgrb1[indx] : &Dgrb0[indx];

                    // [GAP-12] Asymmetric diagonal directional weights
                    // Compute weights from absolute chroma gradients along diagonals
                    // NW direction
                    float wtnw = 1.0f / (
                        std::abs(src[(tr - 1) * TS + (tc - 1)] - src[(tr + 1) * TS + (tc + 1)]) +
                        std::abs(src[(tr - 1) * TS + (tc - 1)] - src[(tr - 3) * TS + (tc - 3)]) +
                        std::abs(src[(tr + 1) * TS + (tc + 1)] - src[(tr + 3) * TS + (tc + 3)]) +
                        eps);

                    // NE direction
                    float wtne = 1.0f / (
                        std::abs(src[(tr - 1) * TS + (tc + 1)] - src[(tr + 1) * TS + (tc - 1)]) +
                        std::abs(src[(tr - 1) * TS + (tc + 1)] - src[(tr - 3) * TS + (tc + 3)]) +
                        std::abs(src[(tr + 1) * TS + (tc - 1)] - src[(tr + 3) * TS + (tc - 3)]) +
                        eps);

                    // SW direction
                    float wtsw = 1.0f / (
                        std::abs(src[(tr + 1) * TS + (tc - 1)] - src[(tr - 1) * TS + (tc + 1)]) +
                        std::abs(src[(tr + 1) * TS + (tc - 1)] - src[(tr + 3) * TS + (tc - 3)]) +
                        std::abs(src[(tr - 1) * TS + (tc + 1)] - src[(tr - 3) * TS + (tc + 3)]) +
                        eps);

                    // SE direction
                    float wtse = 1.0f / (
                        std::abs(src[(tr + 1) * TS + (tc + 1)] - src[(tr - 1) * TS + (tc - 1)]) +
                        std::abs(src[(tr + 1) * TS + (tc + 1)] - src[(tr + 3) * TS + (tc + 3)]) +
                        std::abs(src[(tr - 1) * TS + (tc - 1)] - src[(tr - 3) * TS + (tc - 3)]) +
                        eps);

                    // Sharpened weighted sums with coefficients 1.325, -0.175, -0.175, -0.075
                    float cd_nw = 1.325f * src[(tr - 1) * TS + (tc - 1)]
                                - 0.175f * src[(tr - 3) * TS + (tc - 3)]
                                - 0.175f * src[(tr + 1) * TS + (tc + 1)]
                                - 0.075f * src[(tr - 3) * TS + (tc + 1)];

                    float cd_ne = 1.325f * src[(tr - 1) * TS + (tc + 1)]
                                - 0.175f * src[(tr - 3) * TS + (tc + 3)]
                                - 0.175f * src[(tr + 1) * TS + (tc - 1)]
                                - 0.075f * src[(tr - 3) * TS + (tc - 1)];

                    float cd_sw = 1.325f * src[(tr + 1) * TS + (tc - 1)]
                                - 0.175f * src[(tr + 3) * TS + (tc - 3)]
                                - 0.175f * src[(tr - 1) * TS + (tc + 1)]
                                - 0.075f * src[(tr + 3) * TS + (tc + 1)];

                    float cd_se = 1.325f * src[(tr + 1) * TS + (tc + 1)]
                                - 0.175f * src[(tr + 3) * TS + (tc + 3)]
                                - 0.175f * src[(tr - 1) * TS + (tc - 1)]
                                - 0.075f * src[(tr + 3) * TS + (tc - 1)];

                    // Combine using directional weights
                    float wtsum = wtnw + wtne + wtsw + wtse;
                    *dst = (wtnw * cd_nw + wtne * cd_ne + wtsw * cd_sw + wtse * cd_se) / wtsum;
                }
            }

            // ── Phase 3c: Chroma at green positions ─────────────────────
            for (int tr = 10; tr < tile_h - 10; ++tr) {
                for (int tc = 10; tc < tile_w - 10; ++tc) {
                    int indx = tr * TS + tc;
                    int ch = fc(tr, tc);
                    if (!is_green(ch)) continue;

                    // Weighted average using W^HV from neighbours
                    float wt_u = w_hv[(tr - 1) * TS + tc];
                    float wt_d = w_hv[(tr + 1) * TS + tc];
                    float wt_l = 1.0f - w_hv[tr * TS + (tc - 1)];
                    float wt_r = 1.0f - w_hv[tr * TS + (tc + 1)];

                    float wsum = wt_u + wt_d + wt_l + wt_r + eps;

                    // G-R at green position
                    Dgrb0[indx] = (wt_u * Dgrb0[(tr - 1) * TS + tc] +
                                   wt_d * Dgrb0[(tr + 1) * TS + tc] +
                                   wt_l * Dgrb0[tr * TS + (tc - 1)] +
                                   wt_r * Dgrb0[tr * TS + (tc + 1)]) / wsum;

                    // G-B at green position
                    Dgrb1[indx] = (wt_u * Dgrb1[(tr - 1) * TS + tc] +
                                   wt_d * Dgrb1[(tr + 1) * TS + tc] +
                                   wt_l * Dgrb1[tr * TS + (tc - 1)] +
                                   wt_r * Dgrb1[tr * TS + (tc + 1)]) / wsum;
                }
            }

            // ── Phase 3d: Populate final RGB ────────────────────────────
            for (int tr = 10; tr < tile_h - 10; ++tr) {
                for (int tc = 10; tc < tile_w - 10; ++tc) {
                    int indx = tr * TS + tc;
                    float g = rgb_tile[indx * 3 + 1];

                    // R = G - (G-R) = G - Dgrb0
                    rgb_tile[indx * 3 + 0] = std::clamp(g - Dgrb0[indx], 0.0f, clip_pt);
                    // B = G - (G-B) = G - Dgrb1
                    rgb_tile[indx * 3 + 2] = std::clamp(g - Dgrb1[indx], 0.0f, clip_pt);
                    // Green already set
                    rgb_tile[indx * 3 + 1] = std::clamp(g, 0.0f, clip_pt);
                }
            }

            // ── Copy tile interior to output ────────────────────────────
            int out_top  = std::max(0, top + tile_overlap);
            int out_left = std::max(0, left + tile_overlap);
            int out_bot  = std::min(height, top + tile_h - tile_overlap);
            int out_right = std::min(width, left + tile_w - tile_overlap);

            // For edge tiles, include the border that extends to image edge
            if (top <= 0) out_top = 0;
            if (left <= 0) out_left = 0;
            if (top + tile_h >= height) out_bot = height;
            if (left + tile_w >= width) out_right = width;

            for (int row = out_top; row < out_bot; ++row) {
                int tr = row - top;
                if (tr < 0 || tr >= tile_h) continue;
                for (int col = out_left; col < out_right; ++col) {
                    int tc = col - left;
                    if (tc < 0 || tc >= tile_w) continue;

                    int tile_idx = tr * TS + tc;
                    int out_idx = row * width + col;

                    // Only write pixels that were fully processed (inner region)
                    // For edge tiles, be more lenient
                    bool processed = (tr >= 10 && tr < tile_h - 10 &&
                                      tc >= 10 && tc < tile_w - 10);
                    if (processed) {
                        result.rgb[out_idx * 3 + 0] = rgb_tile[tile_idx * 3 + 0];
                        result.rgb[out_idx * 3 + 1] = rgb_tile[tile_idx * 3 + 1];
                        result.rgb[out_idx * 3 + 2] = rgb_tile[tile_idx * 3 + 2];
                    }
                }
            }
        }  // th
    }  // tv

    // Fill border pixels with simple bilinear interpolation
    border_interpolate(result.rgb.data(), cfa_data, width, height,
                       filters, top_margin, left_margin, 10);

    return result;
}

} // namespace raw_mono
