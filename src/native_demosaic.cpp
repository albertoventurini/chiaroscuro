#include "raw_mono/native_demosaic.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace raw_mono {

// ── Helpers ──────────────────────────────────────────────────────────

static inline float sqr(float x) { return x * x; }

static inline float px(const std::vector<float>& data, int r, int c, int W, int H)
{
    r = detail::mirror(r, H);
    c = detail::mirror(c, W);
    return data[static_cast<size_t>(r) * W + c];
}

static inline size_t idx(int r, int c, int W)
{
    return static_cast<size_t>(r) * W + c;
}

// Is this pixel a green site?
static inline bool is_green(int cfa) { return cfa == 1 || cfa == 3; }

// ── Main function ────────────────────────────────────────────────────

MonoImage bayer_to_mono_native(const ProcessingBuffer& buf,
                               const NativeDemosaicParams& params)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t N = static_cast<size_t>(W) * H;
    constexpr int BORDER = 5;

    const auto& cfa = buf.data;
    const float eps = params.eps;

    // ═══════════════════════════════════════════════════════════════════
    // Phase 1: Directional Analysis
    // ═══════════════════════════════════════════════════════════════════

    std::vector<float> VH_Dir(N, 0.5f);
    std::vector<float> PQ_Dir(N, 0.5f);

    // 1a: Cardinal oscillation energy
    {
        std::vector<float> H_osc(N, 0.0f);
        std::vector<float> V_osc(N, 0.0f);

        for (int r = 3; r < H - 3; ++r) {
            for (int c = 3; c < W - 3; ++c) {
                float h = cfa[idx(r, c-3, W)] - cfa[idx(r, c-1, W)]
                        - cfa[idx(r, c+1, W)] + cfa[idx(r, c+3, W)]
                        - 3.0f * (cfa[idx(r, c-2, W)] + cfa[idx(r, c+2, W)])
                        + 6.0f * cfa[idx(r, c, W)];
                H_osc[idx(r, c, W)] = sqr(h);

                float v = cfa[idx(r-3, c, W)] - cfa[idx(r-1, c, W)]
                        - cfa[idx(r+1, c, W)] + cfa[idx(r+3, c, W)]
                        - 3.0f * (cfa[idx(r-2, c, W)] + cfa[idx(r+2, c, W)])
                        + 6.0f * cfa[idx(r, c, W)];
                V_osc[idx(r, c, W)] = sqr(v);
            }
        }

        // Aggregate and normalise → VH_Dir_raw (stored in VH_Dir)
        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                float h_stat = std::max(sqr(eps),
                    H_osc[idx(r-1, c, W)] + H_osc[idx(r, c, W)] + H_osc[idx(r+1, c, W)]);
                float v_stat = std::max(sqr(eps),
                    V_osc[idx(r, c-1, W)] + V_osc[idx(r, c, W)] + V_osc[idx(r, c+1, W)]);
                VH_Dir[idx(r, c, W)] = v_stat / (v_stat + h_stat);
            }
        }

        // 1b: Diagonal oscillation energy — reuse buffers for P/Q
        std::fill(H_osc.begin(), H_osc.end(), 0.0f);
        std::fill(V_osc.begin(), V_osc.end(), 0.0f);

        for (int r = 3; r < H - 3; ++r) {
            for (int c = 3; c < W - 3; ++c) {
                float p = px(cfa, r-3, c-3, W, H) - px(cfa, r-1, c-1, W, H)
                        - px(cfa, r+1, c+1, W, H) + px(cfa, r+3, c+3, W, H)
                        - 3.0f * (px(cfa, r-2, c-2, W, H) + px(cfa, r+2, c+2, W, H))
                        + 6.0f * cfa[idx(r, c, W)];
                H_osc[idx(r, c, W)] = sqr(p);

                float q = px(cfa, r-3, c+3, W, H) - px(cfa, r-1, c+1, W, H)
                        - px(cfa, r+1, c-1, W, H) + px(cfa, r+3, c-3, W, H)
                        - 3.0f * (px(cfa, r-2, c+2, W, H) + px(cfa, r+2, c-2, W, H))
                        + 6.0f * cfa[idx(r, c, W)];
                V_osc[idx(r, c, W)] = sqr(q);
            }
        }

        // Aggregate: P along Q diagonal, Q along P diagonal
        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                float p_stat = std::max(sqr(eps),
                    H_osc[idx(r-1, c+1, W)] + H_osc[idx(r, c, W)] + H_osc[idx(r+1, c-1, W)]);
                float q_stat = std::max(sqr(eps),
                    V_osc[idx(r-1, c-1, W)] + V_osc[idx(r, c, W)] + V_osc[idx(r+1, c+1, W)]);
                PQ_Dir[idx(r, c, W)] = p_stat / (p_stat + q_stat);
            }
        }
    }  // H_osc, V_osc freed

    // Neighbourhood refinement for VH_Dir
    {
        std::vector<float> raw(VH_Dir);
        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                float central = raw[idx(r, c, W)];
                float neigh = 0.25f * (raw[idx(r-1, c-1, W)] + raw[idx(r-1, c+1, W)]
                                      + raw[idx(r+1, c-1, W)] + raw[idx(r+1, c+1, W)]);
                if (std::fabs(0.5f - central) < std::fabs(0.5f - neigh))
                    VH_Dir[idx(r, c, W)] = neigh;
            }
        }
    }

    // Neighbourhood refinement for PQ_Dir
    {
        std::vector<float> raw(PQ_Dir);
        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                float central = raw[idx(r, c, W)];
                float neigh = 0.25f * (raw[idx(r-1, c, W)] + raw[idx(r+1, c, W)]
                                      + raw[idx(r, c-1, W)] + raw[idx(r, c+1, W)]);
                if (std::fabs(0.5f - central) < std::fabs(0.5f - neigh))
                    PQ_Dir[idx(r, c, W)] = neigh;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 2: Green Channel Interpolation (two-pass)
    // ═══════════════════════════════════════════════════════════════════

    // 2a: Low-pass filter
    std::vector<float> LPF(N);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            float v = cfa[idx(r, c, W)];
            v += 0.5f * (px(cfa, r-1, c, W, H) + px(cfa, r+1, c, W, H)
                       + px(cfa, r, c-1, W, H) + px(cfa, r, c+1, W, H));
            v += 0.25f * (px(cfa, r-1, c-1, W, H) + px(cfa, r-1, c+1, W, H)
                        + px(cfa, r+1, c-1, W, H) + px(cfa, r+1, c+1, W, H));
            LPF[idx(r, c, W)] = v;
        }
    }

    std::vector<float> G_est(N);
    // vcd[i] = V_est - cfa[i], hcd[i] = H_est - cfa[i] at R/B sites; 0 at green
    std::vector<float> vcd(N, 0.0f);
    std::vector<float> hcd(N, 0.0f);

    // Fill green sites directly
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            if (is_green(buf.cfa_color(r, c)))
                G_est[idx(r, c, W)] = cfa[idx(r, c, W)];

    // Pass 1: Compute V_est and H_est at all R/B sites → store as vcd/hcd
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            if (is_green(buf.cfa_color(r, c))) continue;

            if (r < BORDER || r >= H - BORDER || c < BORDER || c >= W - BORDER) {
                // Border: bilinear green estimate, vcd=hcd=0 (no directional info)
                float g = 0.25f * (px(cfa, r-1, c, W, H) + px(cfa, r+1, c, W, H)
                                 + px(cfa, r, c-1, W, H) + px(cfa, r, c+1, W, H));
                G_est[idx(r, c, W)] = g;
                // vcd/hcd remain 0 — border pixels use VH_Dir only
                continue;
            }

            float lpf_c = LPF[idx(r, c, W)];

            auto ratio_est = [&](int dr, int dc) -> float {
                float green_nb = cfa[idx(r+dr, c+dc, W)];
                float lpf_nb = LPF[idx(r+2*dr, c+2*dc, W)];
                float ratio = 2.0f * lpf_c / (lpf_c + lpf_nb + eps);
                if (std::fabs(1.0f - ratio) >= params.arthresh)
                    return green_nb + (cfa[idx(r, c, W)] - cfa[idx(r+2*dr, c+2*dc, W)]) * 0.5f;
                return green_nb * ratio;
            };

            float N_est = ratio_est(-1, 0);
            float S_est = ratio_est(1, 0);
            float E_est = ratio_est(0, 1);
            float W_est = ratio_est(0, -1);

            float N_grad = eps
                + std::fabs(cfa[idx(r-1, c, W)] - cfa[idx(r+1, c, W)])
                + std::fabs(cfa[idx(r, c, W)]   - cfa[idx(r-2, c, W)])
                + std::fabs(cfa[idx(r-1, c, W)] - cfa[idx(r-3, c, W)])
                + std::fabs(cfa[idx(r-2, c, W)] - cfa[idx(r-4, c, W)]);
            float S_grad = eps
                + std::fabs(cfa[idx(r+1, c, W)] - cfa[idx(r-1, c, W)])
                + std::fabs(cfa[idx(r, c, W)]   - cfa[idx(r+2, c, W)])
                + std::fabs(cfa[idx(r+1, c, W)] - cfa[idx(r+3, c, W)])
                + std::fabs(cfa[idx(r+2, c, W)] - cfa[idx(r+4, c, W)]);
            float E_grad = eps
                + std::fabs(cfa[idx(r, c+1, W)] - cfa[idx(r, c-1, W)])
                + std::fabs(cfa[idx(r, c, W)]   - cfa[idx(r, c+2, W)])
                + std::fabs(cfa[idx(r, c+1, W)] - cfa[idx(r, c+3, W)])
                + std::fabs(cfa[idx(r, c+2, W)] - cfa[idx(r, c+4, W)]);
            float W_grad = eps
                + std::fabs(cfa[idx(r, c-1, W)] - cfa[idx(r, c+1, W)])
                + std::fabs(cfa[idx(r, c, W)]   - cfa[idx(r, c-2, W)])
                + std::fabs(cfa[idx(r, c-1, W)] - cfa[idx(r, c-3, W)])
                + std::fabs(cfa[idx(r, c-2, W)] - cfa[idx(r, c-4, W)]);

            float V_est_val = (S_grad * N_est + N_grad * S_est) / (N_grad + S_grad);
            float H_est_val = (W_grad * E_est + E_grad * W_est) / (E_grad + W_grad);

            vcd[idx(r, c, W)] = V_est_val - cfa[idx(r, c, W)];
            hcd[idx(r, c, W)] = H_est_val - cfa[idx(r, c, W)];
        }
    }

    // Free LPF
    { std::vector<float>().swap(LPF); }

    // Pass 2: Homogeneity-directed selection → final G_est
    // Also build dir_map: 0=V chosen, 1=H chosen at R/B sites (for median pre-filter)
    std::vector<uint8_t> dir_map(N, 0);

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            if (is_green(buf.cfa_color(r, c))) continue;
            if (r < BORDER || r >= H - BORDER || c < BORDER || c >= W - BORDER)
                continue;  // border G_est already set in pass 1

            size_t i = idx(r, c, W);
            float cd_H = hcd[i];
            float cd_V = vcd[i];

            // Adaptive threshold: fraction of local signal level
            float threshold = params.homo_eps * cfa[i] + eps;

            // Count consistent same-colour neighbors for each direction
            // Same-colour sites at distance 2 in cardinal and diagonal directions
            int h_H = 0, h_V = 0;

            // Offsets to 8 same-colour neighbors (distance 2 in row/col)
            static constexpr int nb_dr[] = {-2, -2, -2, 0, 0, 2, 2, 2};
            static constexpr int nb_dc[] = {-2,  0,  2,-2, 2,-2, 0, 2};

            for (int k = 0; k < 8; ++k) {
                int rn = r + nb_dr[k];
                int cn = c + nb_dc[k];
                if (rn < BORDER || rn >= H - BORDER || cn < BORDER || cn >= W - BORDER)
                    continue;
                if (std::fabs(hcd[idx(rn, cn, W)] - cd_H) < threshold) h_H++;
                if (std::fabs(vcd[idx(rn, cn, W)] - cd_V) < threshold) h_V++;
            }

            float V_est_val = cd_V + cfa[i];
            float H_est_val = cd_H + cfa[i];

            if (h_H > h_V) {
                G_est[i] = std::clamp(H_est_val, 0.0f, buf.white_level);
                dir_map[i] = 1;
            } else if (h_V > h_H) {
                G_est[i] = std::clamp(V_est_val, 0.0f, buf.white_level);
                dir_map[i] = 0;
            } else {
                // Tie: use VH_Dir to decide
                float vh = VH_Dir[i];
                if (vh > 0.5f) {
                    G_est[i] = std::clamp(H_est_val, 0.0f, buf.white_level);
                    dir_map[i] = 1;
                } else {
                    G_est[i] = std::clamp(V_est_val, 0.0f, buf.white_level);
                    dir_map[i] = 0;
                }
            }
        }
    }

    // Free VH_Dir
    { std::vector<float>().swap(VH_Dir); }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 3: Colour Difference Computation and Interpolation
    // ═══════════════════════════════════════════════════════════════════

    std::vector<float> dGR(N, 0.0f);
    std::vector<float> dGB(N, 0.0f);

    // 3a: Compute known colour differences at R and B sites
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = buf.cfa_color(r, c);
            size_t i = idx(r, c, W);
            if (ch == 0)
                dGR[i] = G_est[i] - cfa[i];
            else if (ch == 2)
                dGB[i] = G_est[i] - cfa[i];
        }
    }

    // 3a½: Median pre-filter — reduce noise in known colour differences
    // Uses direction from Phase 2 to pick 2 same-colour neighbors along
    // the selected interpolation direction.
    {
        auto median3 = [](float a, float b, float c) -> float {
            return std::max(std::min(a, b), std::min(std::max(a, b), c));
        };

        std::vector<float> dGR_filt(dGR);
        std::vector<float> dGB_filt(dGB);

        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                int ch = buf.cfa_color(r, c);
                size_t i = idx(r, c, W);
                if (ch == 0) {
                    // R site: median-filter dGR along selected direction
                    if (dir_map[i] == 1) {
                        // H selected: use (r, c-2) and (r, c+2)
                        dGR_filt[i] = median3(dGR[i], dGR[idx(r, c-2, W)], dGR[idx(r, c+2, W)]);
                    } else {
                        // V selected: use (r-2, c) and (r+2, c)
                        dGR_filt[i] = median3(dGR[i], dGR[idx(r-2, c, W)], dGR[idx(r+2, c, W)]);
                    }
                } else if (ch == 2) {
                    // B site: median-filter dGB along selected direction
                    if (dir_map[i] == 1) {
                        dGB_filt[i] = median3(dGB[i], dGB[idx(r, c-2, W)], dGB[idx(r, c+2, W)]);
                    } else {
                        dGB_filt[i] = median3(dGB[i], dGB[idx(r-2, c, W)], dGB[idx(r+2, c, W)]);
                    }
                }
            }
        }
        dGR.swap(dGR_filt);
        dGB.swap(dGB_filt);
    }

    // Free dir_map
    { std::vector<uint8_t>().swap(dir_map); }

    // 3b-3c: Interpolate dGR to non-R sites and dGB to non-B sites.
    // All reads are from original grid sites (R for dGR, B for dGB),
    // so there are no ordering dependencies — single pass is correct.
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = buf.cfa_color(r, c);
            size_t i = idx(r, c, W);
            bool in_border = (r < BORDER || r >= H - BORDER
                           || c < BORDER || c >= W - BORDER);

            // ── dGR at non-R sites ──
            if (ch != 0) {
                if (in_border) {
                    if (ch == 1) {
                        // Gr: R neighbours horizontal at c±1
                        float d_w = (c > 0) ? dGR[idx(r, c-1, W)] : 0.0f;
                        float d_e = (c+1 < W) ? dGR[idx(r, c+1, W)] : 0.0f;
                        dGR[i] = (c > 0 && c+1 < W) ? 0.5f*(d_w+d_e) : (c>0) ? d_w : d_e;
                    } else if (ch == 3) {
                        // Gb: R neighbours vertical at r±1
                        float d_n = (r > 0) ? dGR[idx(r-1, c, W)] : 0.0f;
                        float d_s = (r+1 < H) ? dGR[idx(r+1, c, W)] : 0.0f;
                        dGR[i] = (r > 0 && r+1 < H) ? 0.5f*(d_n+d_s) : (r>0) ? d_n : d_s;
                    } else {
                        // B: R at 4 diagonals
                        float sum = 0.0f; int cnt = 0;
                        if (r>0 && c>0)     { sum += dGR[idx(r-1,c-1,W)]; cnt++; }
                        if (r>0 && c+1<W)   { sum += dGR[idx(r-1,c+1,W)]; cnt++; }
                        if (r+1<H && c>0)   { sum += dGR[idx(r+1,c-1,W)]; cnt++; }
                        if (r+1<H && c+1<W) { sum += dGR[idx(r+1,c+1,W)]; cnt++; }
                        dGR[i] = (cnt > 0) ? sum / cnt : 0.0f;
                    }
                } else if (ch == 1) {
                    // Case 1: dGR at Gr site (even row, odd col)
                    float dGR_W  = dGR[idx(r, c-1, W)];
                    float dGR_E  = dGR[idx(r, c+1, W)];
                    float dGR_NW = dGR[idx(r-2, c-1, W)];
                    float dGR_NE = dGR[idx(r-2, c+1, W)];
                    float dGR_SW = dGR[idx(r+2, c-1, W)];
                    float dGR_SE = dGR[idx(r+2, c+1, W)];

                    float est_W = 1.125f * dGR_W - 0.125f * dGR[idx(r, c-3, W)];
                    float est_E = 1.125f * dGR_E - 0.125f * dGR[idx(r, c+3, W)];
                    float est_VL = 0.5f * (1.125f * dGR_NW - 0.125f * dGR[idx(r-4, c-1, W)]
                                         + 1.125f * dGR_SW - 0.125f * dGR[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (1.125f * dGR_NE - 0.125f * dGR[idx(r-4, c+1, W)]
                                         + 1.125f * dGR_SE - 0.125f * dGR[idx(r+4, c+1, W)]);

                    float wt_W  = 1.0f / (std::fabs(dGR_W - dGR_E) + eps);
                    float wt_E  = wt_W;  // symmetric gradient
                    float wt_VL = 1.0f / (std::fabs(dGR_NW - dGR_SW) + eps);
                    float wt_VR = 1.0f / (std::fabs(dGR_NE - dGR_SE) + eps);

                    dGR[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 3) {
                    // Case 2: dGR at Gb site (odd row, even col)
                    float dGR_N  = dGR[idx(r-1, c, W)];
                    float dGR_S  = dGR[idx(r+1, c, W)];
                    float dGR_NL = dGR[idx(r-1, c-2, W)];
                    float dGR_NR = dGR[idx(r-1, c+2, W)];
                    float dGR_SL = dGR[idx(r+1, c-2, W)];
                    float dGR_SR = dGR[idx(r+1, c+2, W)];

                    float est_N = 1.125f * dGR_N - 0.125f * dGR[idx(r-3, c, W)];
                    float est_S = 1.125f * dGR_S - 0.125f * dGR[idx(r+3, c, W)];
                    float est_HL = 0.5f * (1.125f * dGR_NL - 0.125f * dGR[idx(r-1, c-4, W)]
                                         + 1.125f * dGR_SL - 0.125f * dGR[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (1.125f * dGR_NR - 0.125f * dGR[idx(r-1, c+4, W)]
                                         + 1.125f * dGR_SR - 0.125f * dGR[idx(r+1, c+4, W)]);

                    float wt_N  = 1.0f / (std::fabs(dGR_N - dGR_S) + eps);
                    float wt_S  = wt_N;
                    float wt_HL = 1.0f / (std::fabs(dGR_NL - dGR_SL) + eps);
                    float wt_HR = 1.0f / (std::fabs(dGR_NR - dGR_SR) + eps);

                    dGR[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    // Case 3: dGR at B site (odd row, odd col)
                    float dGR_NW = dGR[idx(r-1, c-1, W)];
                    float dGR_NE = dGR[idx(r-1, c+1, W)];
                    float dGR_SW = dGR[idx(r+1, c-1, W)];
                    float dGR_SE = dGR[idx(r+1, c+1, W)];

                    float est_NW = 1.125f * dGR_NW - 0.125f * dGR[idx(r-3, c-3, W)];
                    float est_SE = 1.125f * dGR_SE - 0.125f * dGR[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = 1.125f * dGR_NE - 0.125f * dGR[idx(r-3, c+3, W)];
                    float est_SW = 1.125f * dGR_SW - 0.125f * dGR[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = 1.0f / (std::fabs(dGR_NW - dGR_SE) + eps);
                    float wt_Q = 1.0f / (std::fabs(dGR_NE - dGR_SW) + eps);
                    float pq = PQ_Dir[i];
                    wt_P *= (1.0f - pq);
                    wt_Q *= pq;

                    dGR[i] = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q + eps);
                }
            }

            // ── dGB at non-B sites ──
            if (ch != 2) {
                if (in_border) {
                    if (ch == 3) {
                        // Gb: B neighbours horizontal at c±1
                        float d_w = (c > 0) ? dGB[idx(r, c-1, W)] : 0.0f;
                        float d_e = (c+1 < W) ? dGB[idx(r, c+1, W)] : 0.0f;
                        dGB[i] = (c > 0 && c+1 < W) ? 0.5f*(d_w+d_e) : (c>0) ? d_w : d_e;
                    } else if (ch == 1) {
                        // Gr: B neighbours vertical at r±1
                        float d_n = (r > 0) ? dGB[idx(r-1, c, W)] : 0.0f;
                        float d_s = (r+1 < H) ? dGB[idx(r+1, c, W)] : 0.0f;
                        dGB[i] = (r > 0 && r+1 < H) ? 0.5f*(d_n+d_s) : (r>0) ? d_n : d_s;
                    } else {
                        // R: B at 4 diagonals
                        float sum = 0.0f; int cnt = 0;
                        if (r>0 && c>0)     { sum += dGB[idx(r-1,c-1,W)]; cnt++; }
                        if (r>0 && c+1<W)   { sum += dGB[idx(r-1,c+1,W)]; cnt++; }
                        if (r+1<H && c>0)   { sum += dGB[idx(r+1,c-1,W)]; cnt++; }
                        if (r+1<H && c+1<W) { sum += dGB[idx(r+1,c+1,W)]; cnt++; }
                        dGB[i] = (cnt > 0) ? sum / cnt : 0.0f;
                    }
                } else if (ch == 3) {
                    // Case 4: dGB at Gb site (odd row, even col) — horizontal nearest
                    float dGB_W  = dGB[idx(r, c-1, W)];
                    float dGB_E  = dGB[idx(r, c+1, W)];
                    float dGB_NW = dGB[idx(r-2, c-1, W)];
                    float dGB_NE = dGB[idx(r-2, c+1, W)];
                    float dGB_SW = dGB[idx(r+2, c-1, W)];
                    float dGB_SE = dGB[idx(r+2, c+1, W)];

                    float est_W = 1.125f * dGB_W - 0.125f * dGB[idx(r, c-3, W)];
                    float est_E = 1.125f * dGB_E - 0.125f * dGB[idx(r, c+3, W)];
                    float est_VL = 0.5f * (1.125f * dGB_NW - 0.125f * dGB[idx(r-4, c-1, W)]
                                         + 1.125f * dGB_SW - 0.125f * dGB[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (1.125f * dGB_NE - 0.125f * dGB[idx(r-4, c+1, W)]
                                         + 1.125f * dGB_SE - 0.125f * dGB[idx(r+4, c+1, W)]);

                    float wt_W  = 1.0f / (std::fabs(dGB_W - dGB_E) + eps);
                    float wt_E  = wt_W;
                    float wt_VL = 1.0f / (std::fabs(dGB_NW - dGB_SW) + eps);
                    float wt_VR = 1.0f / (std::fabs(dGB_NE - dGB_SE) + eps);

                    dGB[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 1) {
                    // Case 5: dGB at Gr site (even row, odd col) — vertical nearest
                    float dGB_N  = dGB[idx(r-1, c, W)];
                    float dGB_S  = dGB[idx(r+1, c, W)];
                    float dGB_NL = dGB[idx(r-1, c-2, W)];
                    float dGB_NR = dGB[idx(r-1, c+2, W)];
                    float dGB_SL = dGB[idx(r+1, c-2, W)];
                    float dGB_SR = dGB[idx(r+1, c+2, W)];

                    float est_N = 1.125f * dGB_N - 0.125f * dGB[idx(r-3, c, W)];
                    float est_S = 1.125f * dGB_S - 0.125f * dGB[idx(r+3, c, W)];
                    float est_HL = 0.5f * (1.125f * dGB_NL - 0.125f * dGB[idx(r-1, c-4, W)]
                                         + 1.125f * dGB_SL - 0.125f * dGB[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (1.125f * dGB_NR - 0.125f * dGB[idx(r-1, c+4, W)]
                                         + 1.125f * dGB_SR - 0.125f * dGB[idx(r+1, c+4, W)]);

                    float wt_N  = 1.0f / (std::fabs(dGB_N - dGB_S) + eps);
                    float wt_S  = wt_N;
                    float wt_HL = 1.0f / (std::fabs(dGB_NL - dGB_SL) + eps);
                    float wt_HR = 1.0f / (std::fabs(dGB_NR - dGB_SR) + eps);

                    dGB[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    // Case 6: dGB at R site (even row, even col) — 4 diagonal B sites
                    float dGB_NW = dGB[idx(r-1, c-1, W)];
                    float dGB_NE = dGB[idx(r-1, c+1, W)];
                    float dGB_SW = dGB[idx(r+1, c-1, W)];
                    float dGB_SE = dGB[idx(r+1, c+1, W)];

                    float est_NW = 1.125f * dGB_NW - 0.125f * dGB[idx(r-3, c-3, W)];
                    float est_SE = 1.125f * dGB_SE - 0.125f * dGB[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = 1.125f * dGB_NE - 0.125f * dGB[idx(r-3, c+3, W)];
                    float est_SW = 1.125f * dGB_SW - 0.125f * dGB[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = 1.0f / (std::fabs(dGB_NW - dGB_SE) + eps);
                    float wt_Q = 1.0f / (std::fabs(dGB_NE - dGB_SW) + eps);
                    float pq = PQ_Dir[i];
                    wt_P *= (1.0f - pq);
                    wt_Q *= pq;

                    dGB[i] = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q + eps);
                }
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 2b: Iterative Green Refinement
    // ═══════════════════════════════════════════════════════════════════
    // Refine G_est at R/B sites using the now-interpolated colour differences,
    // then recompute and re-interpolate dGR/dGB once.

    // Step 1: Refine G_est at R/B sites
    for (int r = BORDER; r < H - BORDER; ++r) {
        for (int c = BORDER; c < W - BORDER; ++c) {
            int ch = buf.cfa_color(r, c);
            if (is_green(ch)) continue;
            size_t i = idx(r, c, W);
            if (ch == 0)
                G_est[i] = std::clamp(cfa[i] + dGR[i], 0.0f, buf.white_level);
            else
                G_est[i] = std::clamp(cfa[i] + dGB[i], 0.0f, buf.white_level);
        }
    }

    // Step 2: Recompute known colour differences with refined G_est
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = buf.cfa_color(r, c);
            size_t i = idx(r, c, W);
            if (ch == 0)
                dGR[i] = G_est[i] - cfa[i];
            else if (ch == 2)
                dGB[i] = G_est[i] - cfa[i];
        }
    }

    // Step 3: Re-interpolate dGR/dGB to non-source sites
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = buf.cfa_color(r, c);
            size_t i = idx(r, c, W);
            bool in_border = (r < BORDER || r >= H - BORDER
                           || c < BORDER || c >= W - BORDER);

            if (ch != 0) {
                if (in_border) {
                    if (ch == 1) {
                        float d_w = (c > 0) ? dGR[idx(r, c-1, W)] : 0.0f;
                        float d_e = (c+1 < W) ? dGR[idx(r, c+1, W)] : 0.0f;
                        dGR[i] = (c > 0 && c+1 < W) ? 0.5f*(d_w+d_e) : (c>0) ? d_w : d_e;
                    } else if (ch == 3) {
                        float d_n = (r > 0) ? dGR[idx(r-1, c, W)] : 0.0f;
                        float d_s = (r+1 < H) ? dGR[idx(r+1, c, W)] : 0.0f;
                        dGR[i] = (r > 0 && r+1 < H) ? 0.5f*(d_n+d_s) : (r>0) ? d_n : d_s;
                    } else {
                        float sum = 0.0f; int cnt = 0;
                        if (r>0 && c>0)     { sum += dGR[idx(r-1,c-1,W)]; cnt++; }
                        if (r>0 && c+1<W)   { sum += dGR[idx(r-1,c+1,W)]; cnt++; }
                        if (r+1<H && c>0)   { sum += dGR[idx(r+1,c-1,W)]; cnt++; }
                        if (r+1<H && c+1<W) { sum += dGR[idx(r+1,c+1,W)]; cnt++; }
                        dGR[i] = (cnt > 0) ? sum / cnt : 0.0f;
                    }
                } else if (ch == 1) {
                    float dGR_W  = dGR[idx(r, c-1, W)];
                    float dGR_E  = dGR[idx(r, c+1, W)];
                    float dGR_NW = dGR[idx(r-2, c-1, W)];
                    float dGR_NE = dGR[idx(r-2, c+1, W)];
                    float dGR_SW = dGR[idx(r+2, c-1, W)];
                    float dGR_SE = dGR[idx(r+2, c+1, W)];

                    float est_W = 1.125f * dGR_W - 0.125f * dGR[idx(r, c-3, W)];
                    float est_E = 1.125f * dGR_E - 0.125f * dGR[idx(r, c+3, W)];
                    float est_VL = 0.5f * (1.125f * dGR_NW - 0.125f * dGR[idx(r-4, c-1, W)]
                                         + 1.125f * dGR_SW - 0.125f * dGR[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (1.125f * dGR_NE - 0.125f * dGR[idx(r-4, c+1, W)]
                                         + 1.125f * dGR_SE - 0.125f * dGR[idx(r+4, c+1, W)]);

                    float wt_W  = 1.0f / (std::fabs(dGR_W - dGR_E) + eps);
                    float wt_E  = wt_W;
                    float wt_VL = 1.0f / (std::fabs(dGR_NW - dGR_SW) + eps);
                    float wt_VR = 1.0f / (std::fabs(dGR_NE - dGR_SE) + eps);

                    dGR[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 3) {
                    float dGR_N  = dGR[idx(r-1, c, W)];
                    float dGR_S  = dGR[idx(r+1, c, W)];
                    float dGR_NL = dGR[idx(r-1, c-2, W)];
                    float dGR_NR = dGR[idx(r-1, c+2, W)];
                    float dGR_SL = dGR[idx(r+1, c-2, W)];
                    float dGR_SR = dGR[idx(r+1, c+2, W)];

                    float est_N = 1.125f * dGR_N - 0.125f * dGR[idx(r-3, c, W)];
                    float est_S = 1.125f * dGR_S - 0.125f * dGR[idx(r+3, c, W)];
                    float est_HL = 0.5f * (1.125f * dGR_NL - 0.125f * dGR[idx(r-1, c-4, W)]
                                         + 1.125f * dGR_SL - 0.125f * dGR[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (1.125f * dGR_NR - 0.125f * dGR[idx(r-1, c+4, W)]
                                         + 1.125f * dGR_SR - 0.125f * dGR[idx(r+1, c+4, W)]);

                    float wt_N  = 1.0f / (std::fabs(dGR_N - dGR_S) + eps);
                    float wt_S  = wt_N;
                    float wt_HL = 1.0f / (std::fabs(dGR_NL - dGR_SL) + eps);
                    float wt_HR = 1.0f / (std::fabs(dGR_NR - dGR_SR) + eps);

                    dGR[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    float dGR_NW = dGR[idx(r-1, c-1, W)];
                    float dGR_NE = dGR[idx(r-1, c+1, W)];
                    float dGR_SW = dGR[idx(r+1, c-1, W)];
                    float dGR_SE = dGR[idx(r+1, c+1, W)];

                    float est_NW = 1.125f * dGR_NW - 0.125f * dGR[idx(r-3, c-3, W)];
                    float est_SE = 1.125f * dGR_SE - 0.125f * dGR[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = 1.125f * dGR_NE - 0.125f * dGR[idx(r-3, c+3, W)];
                    float est_SW = 1.125f * dGR_SW - 0.125f * dGR[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = 1.0f / (std::fabs(dGR_NW - dGR_SE) + eps);
                    float wt_Q = 1.0f / (std::fabs(dGR_NE - dGR_SW) + eps);
                    float pq = PQ_Dir[i];
                    wt_P *= (1.0f - pq);
                    wt_Q *= pq;

                    dGR[i] = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q + eps);
                }
            }

            if (ch != 2) {
                if (in_border) {
                    if (ch == 3) {
                        float d_w = (c > 0) ? dGB[idx(r, c-1, W)] : 0.0f;
                        float d_e = (c+1 < W) ? dGB[idx(r, c+1, W)] : 0.0f;
                        dGB[i] = (c > 0 && c+1 < W) ? 0.5f*(d_w+d_e) : (c>0) ? d_w : d_e;
                    } else if (ch == 1) {
                        float d_n = (r > 0) ? dGB[idx(r-1, c, W)] : 0.0f;
                        float d_s = (r+1 < H) ? dGB[idx(r+1, c, W)] : 0.0f;
                        dGB[i] = (r > 0 && r+1 < H) ? 0.5f*(d_n+d_s) : (r>0) ? d_n : d_s;
                    } else {
                        float sum = 0.0f; int cnt = 0;
                        if (r>0 && c>0)     { sum += dGB[idx(r-1,c-1,W)]; cnt++; }
                        if (r>0 && c+1<W)   { sum += dGB[idx(r-1,c+1,W)]; cnt++; }
                        if (r+1<H && c>0)   { sum += dGB[idx(r+1,c-1,W)]; cnt++; }
                        if (r+1<H && c+1<W) { sum += dGB[idx(r+1,c+1,W)]; cnt++; }
                        dGB[i] = (cnt > 0) ? sum / cnt : 0.0f;
                    }
                } else if (ch == 3) {
                    float dGB_W  = dGB[idx(r, c-1, W)];
                    float dGB_E  = dGB[idx(r, c+1, W)];
                    float dGB_NW = dGB[idx(r-2, c-1, W)];
                    float dGB_NE = dGB[idx(r-2, c+1, W)];
                    float dGB_SW = dGB[idx(r+2, c-1, W)];
                    float dGB_SE = dGB[idx(r+2, c+1, W)];

                    float est_W = 1.125f * dGB_W - 0.125f * dGB[idx(r, c-3, W)];
                    float est_E = 1.125f * dGB_E - 0.125f * dGB[idx(r, c+3, W)];
                    float est_VL = 0.5f * (1.125f * dGB_NW - 0.125f * dGB[idx(r-4, c-1, W)]
                                         + 1.125f * dGB_SW - 0.125f * dGB[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (1.125f * dGB_NE - 0.125f * dGB[idx(r-4, c+1, W)]
                                         + 1.125f * dGB_SE - 0.125f * dGB[idx(r+4, c+1, W)]);

                    float wt_W  = 1.0f / (std::fabs(dGB_W - dGB_E) + eps);
                    float wt_E  = wt_W;
                    float wt_VL = 1.0f / (std::fabs(dGB_NW - dGB_SW) + eps);
                    float wt_VR = 1.0f / (std::fabs(dGB_NE - dGB_SE) + eps);

                    dGB[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 1) {
                    float dGB_N  = dGB[idx(r-1, c, W)];
                    float dGB_S  = dGB[idx(r+1, c, W)];
                    float dGB_NL = dGB[idx(r-1, c-2, W)];
                    float dGB_NR = dGB[idx(r-1, c+2, W)];
                    float dGB_SL = dGB[idx(r+1, c-2, W)];
                    float dGB_SR = dGB[idx(r+1, c+2, W)];

                    float est_N = 1.125f * dGB_N - 0.125f * dGB[idx(r-3, c, W)];
                    float est_S = 1.125f * dGB_S - 0.125f * dGB[idx(r+3, c, W)];
                    float est_HL = 0.5f * (1.125f * dGB_NL - 0.125f * dGB[idx(r-1, c-4, W)]
                                         + 1.125f * dGB_SL - 0.125f * dGB[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (1.125f * dGB_NR - 0.125f * dGB[idx(r-1, c+4, W)]
                                         + 1.125f * dGB_SR - 0.125f * dGB[idx(r+1, c+4, W)]);

                    float wt_N  = 1.0f / (std::fabs(dGB_N - dGB_S) + eps);
                    float wt_S  = wt_N;
                    float wt_HL = 1.0f / (std::fabs(dGB_NL - dGB_SL) + eps);
                    float wt_HR = 1.0f / (std::fabs(dGB_NR - dGB_SR) + eps);

                    dGB[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    float dGB_NW = dGB[idx(r-1, c-1, W)];
                    float dGB_NE = dGB[idx(r-1, c+1, W)];
                    float dGB_SW = dGB[idx(r+1, c-1, W)];
                    float dGB_SE = dGB[idx(r+1, c+1, W)];

                    float est_NW = 1.125f * dGB_NW - 0.125f * dGB[idx(r-3, c-3, W)];
                    float est_SE = 1.125f * dGB_SE - 0.125f * dGB[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = 1.125f * dGB_NE - 0.125f * dGB[idx(r-3, c+3, W)];
                    float est_SW = 1.125f * dGB_SW - 0.125f * dGB[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = 1.0f / (std::fabs(dGB_NW - dGB_SE) + eps);
                    float wt_Q = 1.0f / (std::fabs(dGB_NE - dGB_SW) + eps);
                    float pq = PQ_Dir[i];
                    wt_P *= (1.0f - pq);
                    wt_Q *= pq;

                    dGB[i] = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q + eps);
                }
            }
        }
    }

    // Free PQ_Dir
    { std::vector<float>().swap(PQ_Dir); }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 4: Luminance Assembly
    // ═══════════════════════════════════════════════════════════════════

    std::vector<float> alpha_map(N, 0.0f);
    detail::compute_alpha_map(buf, alpha_map.data(),
                              params.lo_threshold, params.hi_threshold,
                              params.eps, params.noise_aware);

    const bool have_noise = (params.noise_aware != nullptr);

    MonoImage out;
    out.width = W;
    out.height = H;
    out.white_level = buf.white_level;
    out.data.resize(N);

    // 4a: Compute L_demosaic into out.data, and diff = cfa - L_demosaic
    std::vector<float> diff(N);

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            size_t i = idx(r, c, W);

            float w_R = 0.2126f;
            float w_B = 0.0722f;

            if (have_noise) {
                const auto& na = *params.noise_aware;
                const auto& coeff = na.coeffs;
                float wl = na.raw_white_level;
                float gain_R = na.eff_gain[0];
                float gain_G = na.eff_gain[1];
                float gain_B = na.eff_gain[2];

                float raw_norm = G_est[i] / (gain_G * wl + eps);
                raw_norm = std::clamp(raw_norm, 0.0f, 1.0f);

                float var_R = sqr(gain_R) * static_cast<float>(coeff.a[0]*raw_norm + coeff.b[0]);
                float var_G = sqr(gain_G) * static_cast<float>(coeff.a[1]*raw_norm + coeff.b[1]);
                float var_B = sqr(gain_B) * static_cast<float>(coeff.a[2]*raw_norm + coeff.b[2]);
                var_R = std::max(var_R, eps);
                var_G = std::max(var_G, eps);
                var_B = std::max(var_B, eps);

                float inv_sum = 1.0f/var_R + 1.0f/var_G + 1.0f/var_B;
                w_R = (1.0f/var_R) / inv_sum;
                w_B = (1.0f/var_B) / inv_sum;
            }

            float L_demosaic = G_est[i] - w_R * dGR[i] - w_B * dGB[i];
            out.data[i] = L_demosaic;
            diff[i] = cfa[i] - L_demosaic;
        }
    }

    // 4b: Notch-filter the difference to suppress checkerboard at (pi,pi)
    std::vector<float> tmp(N);
    detail::notch_filter_3tap(diff.data(), diff.data(), tmp.data(), W, H);
    { std::vector<float>().swap(tmp); }

    // 4c: Blend — apply Nyquist refinement to alpha, then combine
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            size_t i = idx(r, c, W);
            float alpha = alpha_map[i];

            // Phase 5 (optional): Nyquist refinement
            if (params.nyquist_refine && !is_green(buf.cfa_color(r, c))
                && r >= BORDER && r < H - BORDER && c >= BORDER && c < W - BORDER) {
                float cddiff_sq = sqr(vcd[i] - hcd[i]);
                float local_var = sqr(vcd[i]) + sqr(hcd[i]) + eps;
                if (cddiff_sq > 0.5f * local_var)
                    alpha *= params.nyquist_reduction;
            }

            float L = out.data[i] + (1.0f - alpha) * diff[i];
            out.data[i] = std::clamp(L, 0.0f, buf.white_level);
        }
    }

    return out;
}

} // namespace raw_mono
