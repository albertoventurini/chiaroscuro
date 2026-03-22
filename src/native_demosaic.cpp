#include "raw_mono/native_demosaic.h"
#include "raw_mono/demosaic_common.h"
#include "cfa_denoise_cnn.h"
#include "direction_cnn.h"
#include "math_utils.h"
#include "wavelet_utils.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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

// ── Spectral crosstalk coefficients ─────────────────────────────────

struct CrosstalkCoeffs {
    float mix[3][3] = {};  // mix[i][j] = fraction of channel j leaking into channel i
    bool valid = false;
};

static CrosstalkCoeffs compute_crosstalk_coeffs()
{
    // Typical Bayer CFA spectral crosstalk estimates.
    //
    // Each colour filter transmits mostly its own band but also passes
    // ~5-15% of adjacent bands.  Green filters are broadest (they sit
    // between R and B in wavelength) so they leak the most.  Red and
    // blue filters have less overlap with each other because their
    // bands are far apart in wavelength.
    //
    // These are conservative estimates based on published CFA filter
    // transmission curves for typical consumer sensors.  Only the
    // off-diagonal (leakage) terms are stored; diagonals are zero
    // because the correction formula is:
    //   corrected[i] = raw[i] - sum_{j!=i} mix[i][j] * neighbour_est[j]

    CrosstalkCoeffs ct;

    // R filter: ~87% R, ~10% G, ~3% B
    ct.mix[0][1] = 0.10f;  // G leaking into R
    ct.mix[0][2] = 0.03f;  // B leaking into R

    // G filter: ~85% G, ~8% R, ~7% B
    ct.mix[1][0] = 0.08f;  // R leaking into G
    ct.mix[1][2] = 0.07f;  // B leaking into G

    // B filter: ~88% B, ~9% G, ~3% R
    ct.mix[2][0] = 0.03f;  // R leaking into B
    ct.mix[2][1] = 0.09f;  // G leaking into B

    ct.valid = true;
    return ct;
}

// Edge-aware estimation: average two same-channel neighbours with edge rejection.
// Returns the estimated value of the other channel at the current pixel.
static inline float edge_aware_avg2(float a, float b, float centre,
                                     float edge_thresh)
{
    float mx = std::max(a, b);
    if (mx < 1e-6f) return 0.5f * (a + b);  // both near zero

    float grad = std::fabs(a - b) / mx;
    if (grad < edge_thresh) {
        // No edge: simple average
        return 0.5f * (a + b);
    }
    // Edge detected: use the neighbour closer in value to centre
    return (std::fabs(a - centre) <= std::fabs(b - centre)) ? a : b;
}

// Edge-aware estimation for 4 cardinal neighbours (2 pairs).
// Returns average, or uses only the non-edge pair(s).
static inline float edge_aware_avg4_cardinal(float n, float s, float e, float w,
                                              float centre, float edge_thresh,
                                              bool& valid)
{
    float mx_ns = std::max(n, s);
    float mx_ew = std::max(e, w);
    bool ns_ok = (mx_ns < 1e-6f) || (std::fabs(n - s) / mx_ns < edge_thresh);
    bool ew_ok = (mx_ew < 1e-6f) || (std::fabs(e - w) / mx_ew < edge_thresh);

    if (ns_ok && ew_ok) {
        valid = true;
        return 0.25f * (n + s + e + w);
    } else if (ns_ok) {
        valid = true;
        return 0.5f * (n + s);
    } else if (ew_ok) {
        valid = true;
        return 0.5f * (e + w);
    }
    // Both axes have edges — skip correction
    valid = false;
    return 0.0f;
}

// Edge-aware estimation for 4 diagonal neighbours (2 pairs).
static inline float edge_aware_avg4_diagonal(float nw, float se, float ne, float sw,
                                              float centre, float edge_thresh,
                                              bool& valid)
{
    float mx_p = std::max(nw, se);
    float mx_q = std::max(ne, sw);
    bool p_ok = (mx_p < 1e-6f) || (std::fabs(nw - se) / mx_p < edge_thresh);
    bool q_ok = (mx_q < 1e-6f) || (std::fabs(ne - sw) / mx_q < edge_thresh);

    if (p_ok && q_ok) {
        valid = true;
        return 0.25f * (nw + se + ne + sw);
    } else if (p_ok) {
        valid = true;
        return 0.5f * (nw + se);
    } else if (q_ok) {
        valid = true;
        return 0.5f * (ne + sw);
    }
    valid = false;
    return 0.0f;
}

// ── Main function ────────────────────────────────────────────────────

DemosaicResult bayer_to_mono_native(const ProcessingBuffer& buf,
                                    const NativeDemosaicParams& params)
{
    const int W = buf.width;
    const int H = buf.height;
    const size_t N = static_cast<size_t>(W) * H;
    constexpr int BORDER = 5;

    // Work on a mutable copy of CFA data so Phase 0 can correct in place
    std::vector<float> cfa_buf(buf.data.begin(), buf.data.end());
    const auto& cfa = cfa_buf;
    const float eps = params.eps;

    // Precompute CFA colour lookup table — avoids calling buf.cfa_color()
    // (defined in pipeline.cpp, not inlinable without LTO) on every pixel.
    int cfa_lut[2][2];
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 2; c++)
            cfa_lut[r][c] = buf.cfa_color(r, c);

    // Non-green column start per row parity — for R/B-only loops (step by 2).
    int rb_c_start[2];
    for (int rp = 0; rp < 2; rp++)
        rb_c_start[rp] = is_green(cfa_lut[rp][0]) ? 1 : 0;

    // ═══════════════════════════════════════════════════════════════════
    // Phase 0: Spectral Crosstalk Correction
    // ═══════════════════════════════════════════════════════════════════
    //
    // Each CFA filter transmits ~5-15% of "wrong" wavelengths.  After WB
    // normalisation, this creates different effective luminance weights at
    // R/G/B sites, producing a subtle CFA grid pattern in coloured areas.
    // We correct each pixel by subtracting the estimated contamination from
    // neighbouring other-channel pixels.

    if (params.xtalk_correct) {
        CrosstalkCoeffs ct = compute_crosstalk_coeffs();
        if (ct.valid) {
            // Scale coefficients by strength parameter
            const float s = params.xtalk_strength;
            if (s != 1.0f) {
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        ct.mix[i][j] *= s;
            }
            const float et = params.xtalk_edge_thresh;

            for (int r = 1; r < H - 1; ++r) {
                for (int c = 1; c < W - 1; ++c) {
                    int ch = cfa_lut[r & 1][c & 1];
                    size_t i = idx(r, c, W);
                    float raw = cfa_buf[i];

                    if (ch == 1) {
                        // Gr (green on red row): R at c-1,c+1; B at r-1,r+1
                        float R_est = edge_aware_avg2(
                            cfa_buf[idx(r, c-1, W)], cfa_buf[idx(r, c+1, W)],
                            raw, et);
                        float B_est = edge_aware_avg2(
                            cfa_buf[idx(r-1, c, W)], cfa_buf[idx(r+1, c, W)],
                            raw, et);
                        cfa_buf[i] = raw - ct.mix[1][0] * R_est
                                         - ct.mix[1][2] * B_est;

                    } else if (ch == 3) {
                        // Gb (green on blue row): R at r-1,r+1; B at c-1,c+1
                        float R_est = edge_aware_avg2(
                            cfa_buf[idx(r-1, c, W)], cfa_buf[idx(r+1, c, W)],
                            raw, et);
                        float B_est = edge_aware_avg2(
                            cfa_buf[idx(r, c-1, W)], cfa_buf[idx(r, c+1, W)],
                            raw, et);
                        cfa_buf[i] = raw - ct.mix[1][0] * R_est
                                         - ct.mix[1][2] * B_est;

                    } else if (ch == 0) {
                        // R pixel: G at 4 cardinal, B at 4 diagonals
                        if (r < 2 || r >= H - 2 || c < 2 || c >= W - 2)
                            continue;
                        bool g_valid = false;
                        float G_est = edge_aware_avg4_cardinal(
                            cfa_buf[idx(r-1, c, W)], cfa_buf[idx(r+1, c, W)],
                            cfa_buf[idx(r, c+1, W)], cfa_buf[idx(r, c-1, W)],
                            raw, et, g_valid);
                        bool b_valid = false;
                        float B_est = edge_aware_avg4_diagonal(
                            cfa_buf[idx(r-1, c-1, W)], cfa_buf[idx(r+1, c+1, W)],
                            cfa_buf[idx(r-1, c+1, W)], cfa_buf[idx(r+1, c-1, W)],
                            raw, et, b_valid);
                        if (g_valid || b_valid) {
                            float correction = 0.0f;
                            if (g_valid) correction += ct.mix[0][1] * G_est;
                            if (b_valid) correction += ct.mix[0][2] * B_est;
                            cfa_buf[i] = raw - correction;
                        }

                    } else {
                        // B pixel: G at 4 cardinal, R at 4 diagonals
                        if (r < 2 || r >= H - 2 || c < 2 || c >= W - 2)
                            continue;
                        bool g_valid = false;
                        float G_est = edge_aware_avg4_cardinal(
                            cfa_buf[idx(r-1, c, W)], cfa_buf[idx(r+1, c, W)],
                            cfa_buf[idx(r, c+1, W)], cfa_buf[idx(r, c-1, W)],
                            raw, et, g_valid);
                        bool r_valid = false;
                        float R_est = edge_aware_avg4_diagonal(
                            cfa_buf[idx(r-1, c-1, W)], cfa_buf[idx(r+1, c+1, W)],
                            cfa_buf[idx(r-1, c+1, W)], cfa_buf[idx(r+1, c-1, W)],
                            raw, et, r_valid);
                        if (g_valid || r_valid) {
                            float correction = 0.0f;
                            if (g_valid) correction += ct.mix[2][1] * G_est;
                            if (r_valid) correction += ct.mix[2][0] * R_est;
                            cfa_buf[i] = raw - correction;
                        }
                    }
                }
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 0.5: CFA Denoise (CNN)
    // ═══════════════════════════════════════════════════════════════════

    if (params.cfa_denoise && params.noise_aware) {
        const int Hh = H / 2;
        const int Wh = W / 2;
        const size_t HW = Hh * Wh;

        // Find R position in 2x2 CFA pattern
        int r_r = 0, c_r = 0;
        for (int rp = 0; rp < 2; ++rp)
            for (int cp = 0; cp < 2; ++cp)
                if (cfa_lut[rp][cp] == 0) { r_r = rp; c_r = cp; }

        // Pack 5-channel input: Bayer [R,Gr,Gb,B] + noise sigma
        std::vector<float> packed(5 * HW);
        const float wl = buf.white_level;
        const auto& nc = params.noise_aware->coeffs;
        const int ch_map[4] = {0, 1, 1, 2};  // R, G, G, B noise profile channels

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < Hh; ++r) {
            for (int c = 0; c < Wh; ++c) {
                size_t pi = r * Wh + c;
                size_t fi[4] = {
                    idx(2*r + r_r,   2*c + c_r,   W),   // R
                    idx(2*r + r_r,   2*c + 1-c_r, W),   // Gr
                    idx(2*r + 1-r_r, 2*c + c_r,   W),   // Gb
                    idx(2*r + 1-r_r, 2*c + 1-c_r, W),   // B
                };

                float sigma_sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    float val = cfa[fi[k]];
                    packed[k * HW + pi] = val;
                    float x = std::max(val / wl, 0.0f);
                    sigma_sum += std::sqrt(
                        static_cast<float>(std::max(nc.a[ch_map[k]] * x + nc.b[ch_map[k]], 0.0)));
                }
                packed[4 * HW + pi] = sigma_sum * 0.25f;
            }
        }

        // Run CFA denoise CNN (predicts residual)
        std::vector<float> residual(4 * HW);
        cfa_denoise_cnn(packed.data(), Hh, Wh, residual.data());

        // Apply residual and unpack back to cfa_buf
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < Hh; ++r) {
            for (int c = 0; c < Wh; ++c) {
                size_t pi = r * Wh + c;
                size_t fi[4] = {
                    idx(2*r + r_r,   2*c + c_r,   W),
                    idx(2*r + r_r,   2*c + 1-c_r, W),
                    idx(2*r + 1-r_r, 2*c + c_r,   W),
                    idx(2*r + 1-r_r, 2*c + 1-c_r, W),
                };
                for (int k = 0; k < 4; ++k)
                    cfa_buf[fi[k]] = packed[k * HW + pi] + residual[k * HW + pi];
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 1: Directional Analysis
    // ═══════════════════════════════════════════════════════════════════

    std::vector<float> VH_Dir(N, 0.5f);
    std::vector<float> PQ_Dir(N, 0.5f);

    // 1a: Cardinal oscillation energy (skipped when using CNN direction)
    {
        std::vector<float> H_osc(N, 0.0f);
        std::vector<float> V_osc(N, 0.0f);

        if (!params.direction_cnn) {
            #pragma omp parallel for schedule(static)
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
            #pragma omp parallel for schedule(static)
            for (int r = BORDER; r < H - BORDER; ++r) {
                for (int c = BORDER; c < W - BORDER; ++c) {
                    float h_stat = std::max(sqr(eps),
                        H_osc[idx(r-1, c, W)] + H_osc[idx(r, c, W)] + H_osc[idx(r+1, c, W)]);
                    float v_stat = std::max(sqr(eps),
                        V_osc[idx(r, c-1, W)] + V_osc[idx(r, c, W)] + V_osc[idx(r, c+1, W)]);
                    VH_Dir[idx(r, c, W)] = v_stat / (v_stat + h_stat);
                }
            }
        }

        // 1b: Diagonal oscillation energy — reuse buffers for P/Q
        std::fill(H_osc.begin(), H_osc.end(), 0.0f);
        std::fill(V_osc.begin(), V_osc.end(), 0.0f);

        #pragma omp parallel for schedule(static)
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
        #pragma omp parallel for schedule(static)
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

    // Neighbourhood refinement for VH_Dir and PQ_Dir — shared temp buffer
    {
        std::vector<float> refine_tmp(N);

        // VH_Dir refinement (skipped when using CNN direction)
        if (!params.direction_cnn) {
            std::copy(VH_Dir.begin(), VH_Dir.end(), refine_tmp.begin());
            #pragma omp parallel for schedule(static)
            for (int r = BORDER; r < H - BORDER; ++r) {
                for (int c = BORDER; c < W - BORDER; ++c) {
                    float central = refine_tmp[idx(r, c, W)];
                    float neigh = 0.25f * (refine_tmp[idx(r-1, c-1, W)] + refine_tmp[idx(r-1, c+1, W)]
                                          + refine_tmp[idx(r+1, c-1, W)] + refine_tmp[idx(r+1, c+1, W)]);
                    if (std::fabs(0.5f - central) < std::fabs(0.5f - neigh))
                        VH_Dir[idx(r, c, W)] = neigh;
                }
            }
        }

        // PQ_Dir refinement — reuse same temp buffer
        std::copy(PQ_Dir.begin(), PQ_Dir.end(), refine_tmp.begin());
        #pragma omp parallel for schedule(static)
        for (int r = BORDER; r < H - BORDER; ++r) {
            for (int c = BORDER; c < W - BORDER; ++c) {
                float central = refine_tmp[idx(r, c, W)];
                float neigh = 0.25f * (refine_tmp[idx(r-1, c, W)] + refine_tmp[idx(r+1, c, W)]
                                      + refine_tmp[idx(r, c-1, W)] + refine_tmp[idx(r, c+1, W)]);
                if (std::fabs(0.5f - central) < std::fabs(0.5f - neigh))
                    PQ_Dir[idx(r, c, W)] = neigh;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 2: Green Channel Interpolation (two-pass)
    // ═══════════════════════════════════════════════════════════════════

    // 2a: Green-only low-pass filter
    // Build a green field first: actual values at green sites, bilinear
    // estimate (average of 4 cardinal green neighbours) at R/B sites.
    // Then smooth with the same weighted 3x3 kernel.
    const float lpf_card = 0.5f * params.lpf_spread;
    const float lpf_diag = 0.25f * params.lpf_spread;
    std::vector<float> LPF(N);

    // Step 1: Green field — green sites get CFA value, R/B get bilinear green
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            size_t i = idx(r, c, W);
            if (is_green(cfa_lut[r & 1][c & 1])) {
                LPF[i] = cfa[i];
            } else {
                // R/B site: 4 cardinal neighbours are all green
                if (r >= 1 && r < H - 1 && c >= 1 && c < W - 1) {
                    LPF[i] = 0.25f * (cfa[idx(r-1, c, W)] + cfa[idx(r+1, c, W)]
                                     + cfa[idx(r, c-1, W)] + cfa[idx(r, c+1, W)]);
                } else {
                    LPF[i] = 0.25f * (px(cfa, r-1, c, W, H) + px(cfa, r+1, c, W, H)
                                     + px(cfa, r, c-1, W, H) + px(cfa, r, c+1, W, H));
                }
            }
        }
    }

    // Step 2: Smooth the green field with weighted 3x3 kernel
    {
        std::vector<float> green_field(LPF);  // read-only copy
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < H; ++r) {
            if (r >= 1 && r < H - 1) {
                for (int c = 1; c < W - 1; ++c) {
                    float v = green_field[idx(r, c, W)];
                    v += lpf_card * (green_field[idx(r-1, c, W)] + green_field[idx(r+1, c, W)]
                                   + green_field[idx(r, c-1, W)] + green_field[idx(r, c+1, W)]);
                    v += lpf_diag * (green_field[idx(r-1, c-1, W)] + green_field[idx(r-1, c+1, W)]
                                   + green_field[idx(r+1, c-1, W)] + green_field[idx(r+1, c+1, W)]);
                    LPF[idx(r, c, W)] = v;
                }
                for (int c : {0, W - 1}) {
                    size_t i = idx(r, c, W);
                    float v = green_field[i];
                    v += lpf_card * (green_field[idx(r-1, c, W)] + green_field[idx(r+1, c, W)]
                                   + px(green_field, r, c-1, W, H) + px(green_field, r, c+1, W, H));
                    v += lpf_diag * (px(green_field, r-1, c-1, W, H) + px(green_field, r-1, c+1, W, H)
                                   + px(green_field, r+1, c-1, W, H) + px(green_field, r+1, c+1, W, H));
                    LPF[i] = v;
                }
            } else {
                for (int c = 0; c < W; ++c) {
                    size_t i = idx(r, c, W);
                    float v = green_field[i];
                    v += lpf_card * (px(green_field, r-1, c, W, H) + px(green_field, r+1, c, W, H)
                                   + px(green_field, r, c-1, W, H) + px(green_field, r, c+1, W, H));
                    v += lpf_diag * (px(green_field, r-1, c-1, W, H) + px(green_field, r-1, c+1, W, H)
                                   + px(green_field, r+1, c-1, W, H) + px(green_field, r+1, c+1, W, H));
                    LPF[i] = v;
                }
            }
        }
    }

    std::vector<float> G_est(N);
    // vcd[i] = V_est - cfa[i], hcd[i] = H_est - cfa[i] at R/B sites; 0 at green
    std::vector<float> vcd(N, 0.0f);
    std::vector<float> hcd(N, 0.0f);

    // Fill green sites directly
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c)
            if (is_green(cfa_lut[r & 1][c & 1]))
                G_est[idx(r, c, W)] = cfa[idx(r, c, W)];

    // Pass 1: Compute V_est and H_est at all R/B sites → store as vcd/hcd
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        for (int c = rb_c_start[r & 1]; c < W; c += 2) {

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

    // Pass 2: Direction selection → final G_est at R/B sites
    if (params.direction_cnn) {
        // CNN-based direction selection
        const int Hh = H / 2;
        const int Wh = W / 2;

        // Find R position in 2x2 CFA pattern
        int r_r = 0, c_r = 0;
        for (int rp = 0; rp < 2; ++rp)
            for (int cp = 0; cp < 2; ++cp)
                if (cfa_lut[rp][cp] == 0) { r_r = rp; c_r = cp; }

        // Pack 8-channel input: Bayer [R, Gr, Gb, B] + V/H estimates
        const size_t HW = Hh * Wh;
        std::vector<float> packed(8 * HW);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < Hh; ++r) {
            for (int c = 0; c < Wh; ++c) {
                size_t pi = r * Wh + c;
                size_t fi_r = idx(2*r + r_r,   2*c + c_r,   W);
                size_t fi_b = idx(2*r + 1-r_r, 2*c + 1-c_r, W);
                // Channels 0-3: packed Bayer
                packed[0*HW + pi] = cfa[fi_r];
                packed[1*HW + pi] = cfa[idx(2*r + r_r,   2*c + 1-c_r, W)];
                packed[2*HW + pi] = cfa[idx(2*r + 1-r_r, 2*c + c_r,   W)];
                packed[3*HW + pi] = cfa[fi_b];
                // Channels 4-5: V_est at R and B sites
                packed[4*HW + pi] = vcd[fi_r] + cfa[fi_r];
                packed[5*HW + pi] = vcd[fi_b] + cfa[fi_b];
                // Channels 6-7: H_est at R and B sites
                packed[6*HW + pi] = hcd[fi_r] + cfa[fi_r];
                packed[7*HW + pi] = hcd[fi_b] + cfa[fi_b];
            }
        }

        // Run direction CNN
        std::vector<float> cnn_out(2 * Hh * Wh);
        direction_cnn(packed.data(), Hh, Wh, cnn_out.data());
        { std::vector<float>().swap(packed); }

        // Blend V/H estimates using CNN weights
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < Hh; ++r) {
            for (int c = 0; c < Wh; ++c) {
                size_t pi = r * Wh + c;
                // R-site
                {
                    size_t fi = idx(2*r + r_r, 2*c + c_r, W);
                    float w = cnn_out[0*Hh*Wh + pi];
                    G_est[fi] = w * (vcd[fi] + cfa[fi]) + (1.0f - w) * (hcd[fi] + cfa[fi]);
                }
                // B-site
                {
                    size_t fi = idx(2*r + 1-r_r, 2*c + 1-c_r, W);
                    float w = cnn_out[1*Hh*Wh + pi];
                    G_est[fi] = w * (vcd[fi] + cfa[fi]) + (1.0f - w) * (hcd[fi] + cfa[fi]);
                }
            }
        }
    } else {
        // Homogeneity-directed selection
        std::vector<uint8_t> dir_map(N, 0);

        #pragma omp parallel for schedule(static)
        for (int r = BORDER; r < H - BORDER; ++r) {
            int cs = rb_c_start[r & 1];
            int c0 = BORDER + ((cs - (BORDER & 1) + 2) & 1);
            for (int c = c0; c < W - BORDER; c += 2) {
                size_t i = idx(r, c, W);
                float cd_H = hcd[i];
                float cd_V = vcd[i];

                float threshold = params.homo_eps * cfa[i] + eps;

                int h_H = 0, h_V = 0;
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
                    G_est[i] = H_est_val;
                    dir_map[i] = 1;
                } else if (h_V > h_H) {
                    G_est[i] = V_est_val;
                    dir_map[i] = 0;
                } else {
                    float vh = VH_Dir[i];
                    if (vh > 0.5f) {
                        G_est[i] = H_est_val;
                        dir_map[i] = 1;
                    } else {
                        G_est[i] = V_est_val;
                        dir_map[i] = 0;
                    }
                }
            }
        }
        // dir_map no longer needed (was used by removed median pre-filter)
        { std::vector<uint8_t>().swap(dir_map); }
    }

    // Free VH_Dir
    { std::vector<float>().swap(VH_Dir); }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 3: Colour Difference Computation and Interpolation
    // ═══════════════════════════════════════════════════════════════════

    // Colour-difference interpolation coefficients.
    // cd_sharpness=1 → cubic (1.125, -0.125), cd_sharpness=0 → bilinear (1, 0).
    const float cd_near = 1.0f + 0.125f * params.cd_sharpness;
    const float cd_far  = -0.125f * params.cd_sharpness;
    // Edge-weight exponent for directional weighting.
    const float eg = params.edge_gamma;
    // Inverse-gradient weight with tunable exponent.
    auto ew = [eps, eg](float diff) -> float {
        float d = std::fabs(diff) + eps;
        return (eg == 1.0f) ? 1.0f / d : 1.0f / std::pow(d, eg);
    };

    std::vector<float> dGR(N, 0.0f);
    std::vector<float> dGB(N, 0.0f);

    // 3a: Compute known colour differences at R and B sites
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        int ch = cfa_lut[r & 1][rb_c_start[r & 1] & 1];
        for (int c = rb_c_start[r & 1]; c < W; c += 2) {
            size_t i = idx(r, c, W);
            if (ch == 0)
                dGR[i] = G_est[i] - cfa[i];
            else
                dGB[i] = G_est[i] - cfa[i];
        }
    }

    // 3b-3c: Interpolate dGR to non-R sites and dGB to non-B sites.
    // All reads are from original grid sites (R for dGR, B for dGB),
    // so there are no ordering dependencies — single pass is correct.
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = cfa_lut[r & 1][c & 1];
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

                    float est_W = cd_near * dGR_W + cd_far * dGR[idx(r, c-3, W)];
                    float est_E = cd_near * dGR_E + cd_far * dGR[idx(r, c+3, W)];
                    float est_VL = 0.5f * (cd_near * dGR_NW + cd_far * dGR[idx(r-4, c-1, W)]
                                         + cd_near * dGR_SW + cd_far * dGR[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (cd_near * dGR_NE + cd_far * dGR[idx(r-4, c+1, W)]
                                         + cd_near * dGR_SE + cd_far * dGR[idx(r+4, c+1, W)]);

                    float wt_W  = ew(dGR_W - dGR_E);
                    float wt_E  = wt_W;  // symmetric gradient
                    float wt_VL = ew(dGR_NW - dGR_SW);
                    float wt_VR = ew(dGR_NE - dGR_SE);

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

                    float est_N = cd_near * dGR_N + cd_far * dGR[idx(r-3, c, W)];
                    float est_S = cd_near * dGR_S + cd_far * dGR[idx(r+3, c, W)];
                    float est_HL = 0.5f * (cd_near * dGR_NL + cd_far * dGR[idx(r-1, c-4, W)]
                                         + cd_near * dGR_SL + cd_far * dGR[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (cd_near * dGR_NR + cd_far * dGR[idx(r-1, c+4, W)]
                                         + cd_near * dGR_SR + cd_far * dGR[idx(r+1, c+4, W)]);

                    float wt_N  = ew(dGR_N - dGR_S);
                    float wt_S  = wt_N;
                    float wt_HL = ew(dGR_NL - dGR_SL);
                    float wt_HR = ew(dGR_NR - dGR_SR);

                    dGR[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    // Case 3: dGR at B site (odd row, odd col)
                    float dGR_NW = dGR[idx(r-1, c-1, W)];
                    float dGR_NE = dGR[idx(r-1, c+1, W)];
                    float dGR_SW = dGR[idx(r+1, c-1, W)];
                    float dGR_SE = dGR[idx(r+1, c+1, W)];

                    float est_NW = cd_near * dGR_NW + cd_far * dGR[idx(r-3, c-3, W)];
                    float est_SE = cd_near * dGR_SE + cd_far * dGR[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = cd_near * dGR_NE + cd_far * dGR[idx(r-3, c+3, W)];
                    float est_SW = cd_near * dGR_SW + cd_far * dGR[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = ew(dGR_NW - dGR_SE);
                    float wt_Q = ew(dGR_NE - dGR_SW);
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

                    float est_W = cd_near * dGB_W + cd_far * dGB[idx(r, c-3, W)];
                    float est_E = cd_near * dGB_E + cd_far * dGB[idx(r, c+3, W)];
                    float est_VL = 0.5f * (cd_near * dGB_NW + cd_far * dGB[idx(r-4, c-1, W)]
                                         + cd_near * dGB_SW + cd_far * dGB[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (cd_near * dGB_NE + cd_far * dGB[idx(r-4, c+1, W)]
                                         + cd_near * dGB_SE + cd_far * dGB[idx(r+4, c+1, W)]);

                    float wt_W  = ew(dGB_W - dGB_E);
                    float wt_E  = wt_W;
                    float wt_VL = ew(dGB_NW - dGB_SW);
                    float wt_VR = ew(dGB_NE - dGB_SE);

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

                    float est_N = cd_near * dGB_N + cd_far * dGB[idx(r-3, c, W)];
                    float est_S = cd_near * dGB_S + cd_far * dGB[idx(r+3, c, W)];
                    float est_HL = 0.5f * (cd_near * dGB_NL + cd_far * dGB[idx(r-1, c-4, W)]
                                         + cd_near * dGB_SL + cd_far * dGB[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (cd_near * dGB_NR + cd_far * dGB[idx(r-1, c+4, W)]
                                         + cd_near * dGB_SR + cd_far * dGB[idx(r+1, c+4, W)]);

                    float wt_N  = ew(dGB_N - dGB_S);
                    float wt_S  = wt_N;
                    float wt_HL = ew(dGB_NL - dGB_SL);
                    float wt_HR = ew(dGB_NR - dGB_SR);

                    dGB[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    // Case 6: dGB at R site (even row, even col) — 4 diagonal B sites
                    float dGB_NW = dGB[idx(r-1, c-1, W)];
                    float dGB_NE = dGB[idx(r-1, c+1, W)];
                    float dGB_SW = dGB[idx(r+1, c-1, W)];
                    float dGB_SE = dGB[idx(r+1, c+1, W)];

                    float est_NW = cd_near * dGB_NW + cd_far * dGB[idx(r-3, c-3, W)];
                    float est_SE = cd_near * dGB_SE + cd_far * dGB[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = cd_near * dGB_NE + cd_far * dGB[idx(r-3, c+3, W)];
                    float est_SW = cd_near * dGB_SW + cd_far * dGB[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = ew(dGB_NW - dGB_SE);
                    float wt_Q = ew(dGB_NE - dGB_SW);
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
    // then recompute and re-interpolate dGR/dGB.  Wrapped in a loop controlled
    // by params.refine_iters (default 1 = original single-pass behaviour).

    for (int refine_iter = 0; refine_iter < params.refine_iters; ++refine_iter) {

    // Step 1: Refine G_est at R/B sites
    #pragma omp parallel for schedule(static)
    for (int r = BORDER; r < H - BORDER; ++r) {
        int cs = rb_c_start[r & 1];
        int c0 = BORDER + ((cs ^ BORDER) & 1);
        int ch = cfa_lut[r & 1][cs];
        for (int c = c0; c < W - BORDER; c += 2) {
            size_t i = idx(r, c, W);
            if (ch == 0)
                G_est[i] = cfa[i] + dGR[i];
            else
                G_est[i] = cfa[i] + dGB[i];
        }
    }

    // Step 2: Recompute known colour differences with refined G_est
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        int cs = rb_c_start[r & 1];
        int ch = cfa_lut[r & 1][cs];
        for (int c = cs; c < W; c += 2) {
            size_t i = idx(r, c, W);
            if (ch == 0)
                dGR[i] = G_est[i] - cfa[i];
            else
                dGB[i] = G_est[i] - cfa[i];
        }
    }

    // Step 3: Re-interpolate dGR/dGB to non-source sites
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            int ch = cfa_lut[r & 1][c & 1];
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

                    float est_W = cd_near * dGR_W + cd_far * dGR[idx(r, c-3, W)];
                    float est_E = cd_near * dGR_E + cd_far * dGR[idx(r, c+3, W)];
                    float est_VL = 0.5f * (cd_near * dGR_NW + cd_far * dGR[idx(r-4, c-1, W)]
                                         + cd_near * dGR_SW + cd_far * dGR[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (cd_near * dGR_NE + cd_far * dGR[idx(r-4, c+1, W)]
                                         + cd_near * dGR_SE + cd_far * dGR[idx(r+4, c+1, W)]);

                    float wt_W  = ew(dGR_W - dGR_E);
                    float wt_E  = wt_W;
                    float wt_VL = ew(dGR_NW - dGR_SW);
                    float wt_VR = ew(dGR_NE - dGR_SE);

                    dGR[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 3) {
                    float dGR_N  = dGR[idx(r-1, c, W)];
                    float dGR_S  = dGR[idx(r+1, c, W)];
                    float dGR_NL = dGR[idx(r-1, c-2, W)];
                    float dGR_NR = dGR[idx(r-1, c+2, W)];
                    float dGR_SL = dGR[idx(r+1, c-2, W)];
                    float dGR_SR = dGR[idx(r+1, c+2, W)];

                    float est_N = cd_near * dGR_N + cd_far * dGR[idx(r-3, c, W)];
                    float est_S = cd_near * dGR_S + cd_far * dGR[idx(r+3, c, W)];
                    float est_HL = 0.5f * (cd_near * dGR_NL + cd_far * dGR[idx(r-1, c-4, W)]
                                         + cd_near * dGR_SL + cd_far * dGR[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (cd_near * dGR_NR + cd_far * dGR[idx(r-1, c+4, W)]
                                         + cd_near * dGR_SR + cd_far * dGR[idx(r+1, c+4, W)]);

                    float wt_N  = ew(dGR_N - dGR_S);
                    float wt_S  = wt_N;
                    float wt_HL = ew(dGR_NL - dGR_SL);
                    float wt_HR = ew(dGR_NR - dGR_SR);

                    dGR[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    float dGR_NW = dGR[idx(r-1, c-1, W)];
                    float dGR_NE = dGR[idx(r-1, c+1, W)];
                    float dGR_SW = dGR[idx(r+1, c-1, W)];
                    float dGR_SE = dGR[idx(r+1, c+1, W)];

                    float est_NW = cd_near * dGR_NW + cd_far * dGR[idx(r-3, c-3, W)];
                    float est_SE = cd_near * dGR_SE + cd_far * dGR[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = cd_near * dGR_NE + cd_far * dGR[idx(r-3, c+3, W)];
                    float est_SW = cd_near * dGR_SW + cd_far * dGR[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = ew(dGR_NW - dGR_SE);
                    float wt_Q = ew(dGR_NE - dGR_SW);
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

                    float est_W = cd_near * dGB_W + cd_far * dGB[idx(r, c-3, W)];
                    float est_E = cd_near * dGB_E + cd_far * dGB[idx(r, c+3, W)];
                    float est_VL = 0.5f * (cd_near * dGB_NW + cd_far * dGB[idx(r-4, c-1, W)]
                                         + cd_near * dGB_SW + cd_far * dGB[idx(r+4, c-1, W)]);
                    float est_VR = 0.5f * (cd_near * dGB_NE + cd_far * dGB[idx(r-4, c+1, W)]
                                         + cd_near * dGB_SE + cd_far * dGB[idx(r+4, c+1, W)]);

                    float wt_W  = ew(dGB_W - dGB_E);
                    float wt_E  = wt_W;
                    float wt_VL = ew(dGB_NW - dGB_SW);
                    float wt_VR = ew(dGB_NE - dGB_SE);

                    dGB[i] = (wt_W*est_W + wt_E*est_E + wt_VL*est_VL + wt_VR*est_VR)
                           / (wt_W + wt_E + wt_VL + wt_VR);

                } else if (ch == 1) {
                    float dGB_N  = dGB[idx(r-1, c, W)];
                    float dGB_S  = dGB[idx(r+1, c, W)];
                    float dGB_NL = dGB[idx(r-1, c-2, W)];
                    float dGB_NR = dGB[idx(r-1, c+2, W)];
                    float dGB_SL = dGB[idx(r+1, c-2, W)];
                    float dGB_SR = dGB[idx(r+1, c+2, W)];

                    float est_N = cd_near * dGB_N + cd_far * dGB[idx(r-3, c, W)];
                    float est_S = cd_near * dGB_S + cd_far * dGB[idx(r+3, c, W)];
                    float est_HL = 0.5f * (cd_near * dGB_NL + cd_far * dGB[idx(r-1, c-4, W)]
                                         + cd_near * dGB_SL + cd_far * dGB[idx(r+1, c-4, W)]);
                    float est_HR = 0.5f * (cd_near * dGB_NR + cd_far * dGB[idx(r-1, c+4, W)]
                                         + cd_near * dGB_SR + cd_far * dGB[idx(r+1, c+4, W)]);

                    float wt_N  = ew(dGB_N - dGB_S);
                    float wt_S  = wt_N;
                    float wt_HL = ew(dGB_NL - dGB_SL);
                    float wt_HR = ew(dGB_NR - dGB_SR);

                    dGB[i] = (wt_N*est_N + wt_S*est_S + wt_HL*est_HL + wt_HR*est_HR)
                           / (wt_N + wt_S + wt_HL + wt_HR);

                } else {
                    float dGB_NW = dGB[idx(r-1, c-1, W)];
                    float dGB_NE = dGB[idx(r-1, c+1, W)];
                    float dGB_SW = dGB[idx(r+1, c-1, W)];
                    float dGB_SE = dGB[idx(r+1, c+1, W)];

                    float est_NW = cd_near * dGB_NW + cd_far * dGB[idx(r-3, c-3, W)];
                    float est_SE = cd_near * dGB_SE + cd_far * dGB[idx(r+3, c+3, W)];
                    float est_P = 0.5f * (est_NW + est_SE);

                    float est_NE = cd_near * dGB_NE + cd_far * dGB[idx(r-3, c+3, W)];
                    float est_SW = cd_near * dGB_SW + cd_far * dGB[idx(r+3, c-3, W)];
                    float est_Q = 0.5f * (est_NE + est_SW);

                    float wt_P = ew(dGB_NW - dGB_SE);
                    float wt_Q = ew(dGB_NE - dGB_SW);
                    float pq = PQ_Dir[i];
                    wt_P *= (1.0f - pq);
                    wt_Q *= pq;

                    dGB[i] = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q + eps);
                }
            }
        }
    }

    } // end refine_iters loop

    // Free PQ_Dir
    { std::vector<float>().swap(PQ_Dir); }

    // ═══════════════════════════════════════════════════════════════════
    // RGB extraction (for colour filter gain map)
    // ═══════════════════════════════════════════════════════════════════
    // Reconstruct full-colour RGB from the demosaiced colour differences.
    // This RGB is pixel-accurate (no spatial smoothing needed) because it
    // comes from the edge-directed interpolation in Phases 2-3.
    DemosaicRgbImage rgb_out;
    rgb_out.width = W;
    rgb_out.height = H;
    rgb_out.data.resize(static_cast<size_t>(N) * 3);
    rgb_out.white_level = buf.white_level;
    {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; ++i) {
            float r = G_est[i] - dGR[i];  // R = G - (G-R) = G - dGR
            float g = G_est[i];
            float b = G_est[i] - dGB[i];  // B = G - (G-B) = G - dGB
            rgb_out.data[i * 3 + 0] = r;  // unclamped, sensor range
            rgb_out.data[i * 3 + 1] = g;
            rgb_out.data[i * 3 + 2] = b;
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 4: Zipper correction (RGB domain)
    // ═══════════════════════════════════════════════════════════════════
    // Suppress sawtooth/zipper along high-contrast edges caused by
    // inconsistent H/V direction selection in Phase 2.  Detects edges
    // in 4 directions (H, V, and two diagonals) and applies a 1-2-1
    // lowpass along the edge for each direction that passes both a
    // gradient threshold and an extremum (sawtooth) test.  Corrections
    // are blended using gradient-magnitude weights.  This handles
    // diagonal edges
    // and H≈V boundaries gracefully instead of picking a single winner.
    if (params.zipper_strength > 0.0f && params.zipper_iters > 0) {
        const float z_thr = params.zipper_threshold * buf.white_level;
        const int iters = std::clamp(params.zipper_iters, 1, 5);
        const float wr = params.lum_weight_r;
        const float wg = 1.0f - params.lum_weight_r - params.lum_weight_b;
        const float wb = params.lum_weight_b;

        // Helper: luminance from interleaved RGB at pixel index p
        auto lum = [&](const std::vector<float>& src, size_t p) {
            return wr * src[p * 3] + wg * src[p * 3 + 1] + wb * src[p * 3 + 2];
        };

        for (int it = 0; it < iters; ++it) {
            const std::vector<float> rgb_src(rgb_out.data);  // fresh read-only copy

            #pragma omp parallel for schedule(static)
            for (int r = 2; r < H - 2; ++r) {
                for (int c = 2; c < W - 2; ++c) {
                    const size_t i = idx(r, c, W);

                    const float Lc = lum(rgb_src, i);
                    const float Ln = lum(rgb_src, idx(r-1, c,   W));
                    const float Ls = lum(rgb_src, idx(r+1, c,   W));
                    const float Lw = lum(rgb_src, idx(r,   c-1, W));
                    const float Le = lum(rgb_src, idx(r,   c+1, W));

                    const float gx = std::abs(Le - Lw);
                    const float gy = std::abs(Ls - Ln);

                    if (params.zipper_diag) {
                        // 4-direction mode: H, V, and two diagonals
                        const float Lnw = lum(rgb_src, idx(r-1, c-1, W));
                        const float Lne = lum(rgb_src, idx(r-1, c+1, W));
                        const float Lsw = lum(rgb_src, idx(r+1, c-1, W));
                        const float Lse = lum(rgb_src, idx(r+1, c+1, W));

                        const float gP = std::abs(Lse - Lnw);
                        const float gQ = std::abs(Lsw - Lne);

                        const float gMax = std::max({gx, gy, gP, gQ});
                        const float gMin = params.zipper_dominance * gMax;

                        float wH = 0.0f, wV = 0.0f, wP = 0.0f, wQ = 0.0f;
                        if (gx > z_thr && gx >= gMin && (Lc - Ln) * (Lc - Ls) > 0.0f) wH = gx;
                        if (gy > z_thr && gy >= gMin && (Lc - Lw) * (Lc - Le) > 0.0f) wV = gy;
                        if (gP > z_thr && gP >= gMin && (Lc - Lne) * (Lc - Lsw) > 0.0f) wP = gP;
                        if (gQ > z_thr && gQ >= gMin && (Lc - Lnw) * (Lc - Lse) > 0.0f) wQ = gQ;

                        const float wSum = wH + wV + wP + wQ;
                        if (wSum == 0.0f) continue;

                        const float invW = 1.0f / wSum;
                        wH *= invW; wV *= invW; wP *= invW; wQ *= invW;

                        for (int ch = 0; ch < 3; ++ch) {
                            const float Cc = rgb_src[i * 3 + ch];
                            float smoothed = 0.0f;
                            if (wH > 0.0f)
                                smoothed += wH * (0.25f * rgb_src[idx(r-1, c, W) * 3 + ch]
                                    + 0.50f * Cc + 0.25f * rgb_src[idx(r+1, c, W) * 3 + ch]);
                            if (wV > 0.0f)
                                smoothed += wV * (0.25f * rgb_src[idx(r, c-1, W) * 3 + ch]
                                    + 0.50f * Cc + 0.25f * rgb_src[idx(r, c+1, W) * 3 + ch]);
                            if (wP > 0.0f)
                                smoothed += wP * (0.25f * rgb_src[idx(r-1, c+1, W) * 3 + ch]
                                    + 0.50f * Cc + 0.25f * rgb_src[idx(r+1, c-1, W) * 3 + ch]);
                            if (wQ > 0.0f)
                                smoothed += wQ * (0.25f * rgb_src[idx(r-1, c-1, W) * 3 + ch]
                                    + 0.50f * Cc + 0.25f * rgb_src[idx(r+1, c+1, W) * 3 + ch]);
                            rgb_out.data[i * 3 + ch] = Cc + params.zipper_strength * (smoothed - Cc);
                        }
                    } else {
                        // 2-direction mode: cardinal only, mutual exclusion
                        bool vert_correct = false, horiz_correct = false;

                        if (gx > z_thr && gx > gy) {
                            if ((Lc - Ln) * (Lc - Ls) > 0.0f)
                                vert_correct = true;
                        } else if (gy > z_thr && gy > gx) {
                            if ((Lc - Lw) * (Lc - Le) > 0.0f)
                                horiz_correct = true;
                        }

                        if (vert_correct) {
                            for (int ch = 0; ch < 3; ++ch) {
                                float Cc = rgb_src[i * 3 + ch];
                                float Cn = rgb_src[idx(r-1, c, W) * 3 + ch];
                                float Cs = rgb_src[idx(r+1, c, W) * 3 + ch];
                                float sm = 0.25f * Cn + 0.5f * Cc + 0.25f * Cs;
                                rgb_out.data[i * 3 + ch] = Cc + params.zipper_strength * (sm - Cc);
                            }
                        } else if (horiz_correct) {
                            for (int ch = 0; ch < 3; ++ch) {
                                float Cc = rgb_src[i * 3 + ch];
                                float Cw = rgb_src[idx(r, c-1, W) * 3 + ch];
                                float Ce = rgb_src[idx(r, c+1, W) * 3 + ch];
                                float sm = 0.25f * Cw + 0.5f * Cc + 0.25f * Ce;
                                rgb_out.data[i * 3 + ch] = Cc + params.zipper_strength * (sm - Cc);
                            }
                        }
                    }
                }
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Phase 4b: Luminance Assembly
    // ═══════════════════════════════════════════════════════════════════
    // Desaturate from zipper-corrected RGB using native weights.

    MonoImage out;
    out.width = W;
    out.height = H;
    out.white_level = buf.white_level;
    out.data.resize(N);

    const float w_R = params.lum_weight_r;
    const float w_G = 1.0f - params.lum_weight_r - params.lum_weight_b;
    const float w_B = params.lum_weight_b;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            size_t i = idx(r, c, W);
            float L = w_R * rgb_out.data[i * 3 + 0]
                    + w_G * rgb_out.data[i * 3 + 1]
                    + w_B * rgb_out.data[i * 3 + 2];
            out.data[i] = std::clamp(L, 0.0f, buf.white_level);
        }
    }

    return DemosaicResult{std::move(out), std::move(rgb_out)};
}

} // namespace raw_mono
