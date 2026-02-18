// Native AHD (Adaptive Homogeneity-Directed) demosaicing.
//
// Direct adaptation of LibRaw 0.21.4's AHD implementation.
// LibRaw is copyright 2019-2021 LibRaw LLC (LGPL-2.1 / CDDL-1.0).
// Original algorithm from dcraw by Dave Coffin, based on the work of
// Keigo Hirakawa, Thomas Parks, and Paul Lee.
//
// Changes from LibRaw:
//   - Operates on float32 CFA buffer instead of ushort image[N][4]
//   - Float Lab via std::cbrt instead of integer Lab with lookup table
//   - Single-threaded (no OpenMP)
//   - Self-contained: no LibRaw class state; all inputs are parameters

#include "ahd_demosaic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace raw_mono {

static constexpr int TS = 512;   // tile size (matches LIBRAW_AHD_TILE)

// ── CFA helpers ──────────────────────────────────────────────────────────

// Raw CFA colour at (row,col).  Returns 0=R, 1=G1, 2=B, 3=G2.
static inline int FCr(int row, int col, unsigned filters)
{
    return (filters >> (((row << 1 & 14) | (col & 1)) << 1)) & 3;
}

// CFA colour mapped to RGB channel: G2 (3) → G (1).
static inline int FC(int row, int col, unsigned filters)
{
    int c = FCr(row, col, filters);
    return (c == 3) ? 1 : c;
}

static inline float ULIM(float x, float y, float z)
{
    return (y < z) ? std::clamp(x, y, z) : std::clamp(x, z, y);
}

// ── Lab conversion ───────────────────────────────────────────────────────

struct LabState {
    float xyz_cam[3][3];
    bool valid = false;
};

static bool invert3x3(const float m[3][3], float inv[3][3])
{
    float det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
              - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
              + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if (std::fabs(det) < 1e-10f) return false;
    float id = 1.0f / det;
    inv[0][0] =  (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id;
    inv[0][1] = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * id;
    inv[0][2] =  (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id;
    inv[1][0] = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * id;
    inv[1][1] =  (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id;
    inv[1][2] = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * id;
    inv[2][0] =  (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id;
    inv[2][1] = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * id;
    inv[2][2] =  (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id;
    return true;
}

// Build xyz_cam matrix matching LibRaw's cielab() initialisation:
//   xyz_cam[i][j] = sum_k(xyz_rgb[i][k] * rgb_cam[k][j]) / d65_white[i]
// We derive rgb_cam from cam_xyz (DNG ColorMatrix) by:
//   Camera→XYZ = inv(cam_xyz)
//   rgb_cam = sRGB-from-XYZ × Camera→XYZ, rows normalised.
static LabState build_lab_state(const float cam_xyz[4][3])
{
    LabState st{};
    if (!cam_xyz) return st;

    float cx[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cx[i][j] = cam_xyz[i][j];

    float cam_to_xyz[3][3];
    if (!invert3x3(cx, cam_to_xyz)) return st;

    static const float srgb_from_xyz[3][3] = {
        { 3.2404542f, -1.5371385f, -0.4985314f},
        {-0.9692660f,  1.8760108f,  0.0415560f},
        { 0.0556434f, -0.2040259f,  1.0572252f}
    };

    float rgb_cam[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            rgb_cam[i][j] = 0;
            for (int k = 0; k < 3; ++k)
                rgb_cam[i][j] += srgb_from_xyz[i][k] * cam_to_xyz[k][j];
        }
    // Normalise rows so neutral maps to (1,1,1)
    for (int i = 0; i < 3; ++i) {
        float s = rgb_cam[i][0] + rgb_cam[i][1] + rgb_cam[i][2];
        if (std::fabs(s) > 1e-6f)
            for (int j = 0; j < 3; ++j)
                rgb_cam[i][j] /= s;
    }

    // xyz_cam = xyz_rgb × rgb_cam / d65_white
    static const float xyz_rgb[3][3] = {
        {0.4124564f, 0.3575761f, 0.1804375f},
        {0.2126729f, 0.7151522f, 0.0721750f},
        {0.0193339f, 0.1191920f, 0.9503041f}
    };
    static const float d65_white[3] = {0.95047f, 1.0f, 1.08883f};

    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            st.xyz_cam[i][j] = 0;
            for (int k = 0; k < 3; ++k)
                st.xyz_cam[i][j] += xyz_rgb[i][k] * rgb_cam[k][j];
            st.xyz_cam[i][j] /= d65_white[i];
        }

    st.valid = true;
    return st;
}

static inline float lab_f(float t)
{
    return (t > 0.008856f) ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f;
}

// Float Lab conversion matching LibRaw's cielab().
// Input: normalised RGB in [0,1].  Output: Lab (L in [0,100], a/b unbounded).
static inline void cielab_float(const float rgb[3], const LabState& ls,
                                float lab[3])
{
    float xyz[3] = {};
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c)
            xyz[i] += ls.xyz_cam[i][c] * rgb[c];
    for (int i = 0; i < 3; ++i)
        xyz[i] = lab_f(std::max(xyz[i], 0.0f));
    lab[0] = 116.0f * xyz[1] - 16.0f;
    lab[1] = 500.0f * (xyz[0] - xyz[1]);
    lab[2] = 200.0f * (xyz[1] - xyz[2]);
}

// ── Border interpolation (matches LibRaw::border_interpolate) ────────────

static void border_interpolate(float* rgb, const float* cfa,
                               int width, int height,
                               unsigned filters, int tm, int lm, int border)
{
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            // Skip interior (same jump as LibRaw)
            if (col == border && row >= border && row < height - border) {
                col = width - border;
                if (col >= width) break;
            }

            float sum[3] = {};
            int cnt[3] = {};

            for (int y = row - 1; y <= row + 1; ++y)
                for (int x = col - 1; x <= col + 1; ++x)
                    if (y >= 0 && y < height && x >= 0 && x < width) {
                        int f = FC(y + tm, x + lm, filters);
                        sum[f] += cfa[y * width + x];
                        cnt[f]++;
                    }

            int f = FC(row + tm, col + lm, filters);
            int idx = (row * width + col) * 3;
            for (int c = 0; c < 3; ++c) {
                if (c == f)
                    rgb[idx + c] = cfa[row * width + col];
                else if (cnt[c] > 0)
                    rgb[idx + c] = sum[c] / cnt[c];
                else
                    rgb[idx + c] = 0.0f;
            }
        }
    }
}

// ── Tile-buffer access macros ────────────────────────────────────────────
//
// rgb_buf: 2 directions × TS × TS × 3 channels (float)
// lab_buf: 2 directions × TS × TS × 3 channels (float)
// homo_buf: TS × TS × 2 directions (int)

#define RGB(d,r,c,ch)  rgb_buf[((d)*TS*TS + (r)*TS + (c))*3 + (ch)]
#define LAB(d,r,c,ch)  lab_buf[((d)*TS*TS + (r)*TS + (c))*3 + (ch)]
#define HOMO(r,c,d)    homo_buf[((r)*TS + (c))*2 + (d)]

// ── Main AHD function ───────────────────────────────────────────────────

AhdResult ahd_demosaic_buffer(
    const float* cfa,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt,
    const float cam_xyz[4][3])
{
    AhdResult result;
    result.width  = width;
    result.height = height;
    result.rgb.resize(static_cast<size_t>(width) * height * 3, 0.0f);

    const int tm = top_margin;
    const int lm = left_margin;
    const float inv_clip = 1.0f / clip_pt;

    // Build Lab colour-space state (matches LibRaw's cielab(0,0))
    LabState ls = build_lab_state(cam_xyz);

    // Border interpolation first (matches LibRaw calling border_interpolate(5))
    border_interpolate(result.rgb.data(), cfa, width, height, filters,
                       tm, lm, 5);

    // Tile loop (matches LibRaw: top starts at 2, stride = TS-6)
    for (int top = 2; top < height - 5; top += TS - 6) {
        for (int left = 2; left < width - 5; left += TS - 6) {

            // Allocate and zero tile buffers
            std::vector<float> rgb_buf(2 * TS * TS * 3, 0.0f);
            std::vector<float> lab_buf(2 * TS * TS * 3, 0.0f);
            std::vector<int>   homo_buf(TS * TS * 2, 0);

            // ── Phase 1: Green interpolation (H and V) ──────────────
            //
            // Matches LibRaw::ahd_interpolate_green_h_and_v()
            {
                const int rowlimit = std::min(top + TS, height - 2);
                const int collimit = std::min(left + TS, width - 2);

                for (int row = top; row < rowlimit; ++row) {
                    // First non-green column (LibRaw: col = left + (FC(row,left)&1))
                    int col = left + (FCr(row + tm, left + lm, filters) & 1);
                    int c = FC(row + tm, col + lm, filters);
                    (void)c;  // c used only for documentation; CFA colour is implicit

                    for (; col < collimit; col += 2) {
                        int tr = row - top;
                        int tc = col - left;
                        int ri = row * width + col;  // flat CFA index

                        // Horizontal green estimate
                        // val = ((pix[-1][1] + pix[0][c] + pix[1][1])*2
                        //       - pix[-2][c] - pix[2][c]) >> 2
                        float val_h = (cfa[ri - 1] + cfa[ri] + cfa[ri + 1]) * 0.5f
                                    - (cfa[ri - 2] + cfa[ri + 2]) * 0.25f;
                        RGB(0, tr, tc, 1) = ULIM(val_h, cfa[ri - 1], cfa[ri + 1]);

                        // Vertical green estimate
                        float val_v = (cfa[ri - width] + cfa[ri] + cfa[ri + width]) * 0.5f
                                    - (cfa[ri - 2*width] + cfa[ri + 2*width]) * 0.25f;
                        RGB(1, tr, tc, 1) = ULIM(val_v, cfa[ri - width], cfa[ri + width]);
                    }
                }
            }

            // ── Phase 2: R/B interpolation + Lab conversion ─────────
            //
            // Matches LibRaw::ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab()
            // run for both directions.

            for (int dir = 0; dir < 2; ++dir) {
                const int rowlimit = std::min(top + TS - 1, height - 3);
                const int collimit = std::min(left + TS - 1, width - 3);

                for (int row = top + 1; row < rowlimit; ++row) {
                    int tr = row - top;

                    for (int col = left + 1; col < collimit; ++col) {
                        int tc = col - left;
                        int ri = row * width + col;   // flat CFA index
                        int ar = row + tm, ac = col + lm;

                        int c = 2 - FC(ar, ac, filters);
                        float val;

                        if (c == 1) {
                            // Green site — interpolate R and B
                            //
                            // c = FC(row+1, col): colour on vertical axis
                            // t1 = 2 - c:        colour on horizontal axis
                            c = FC(ar + 1, ac, filters);
                            int t1 = 2 - c;

                            // t1 from horizontal neighbours
                            // val = pix[0][1] + ((pix[-1][t1] + pix[1][t1]
                            //       - rix[-1][1] - rix[1][1]) >> 1)
                            val = cfa[ri]
                                + (cfa[ri - 1] - RGB(dir, tr, tc - 1, 1)
                                 + cfa[ri + 1] - RGB(dir, tr, tc + 1, 1)) * 0.5f;
                            RGB(dir, tr, tc, t1) = std::clamp(val, 0.0f, clip_pt);

                            // c from vertical neighbours
                            // val = pix[0][1] + ((pix_above[c] + pix_below[c]
                            //       - rix[-TS][1] - rix[TS][1]) >> 1)
                            val = cfa[ri]
                                + (cfa[ri - width] - RGB(dir, tr - 1, tc, 1)
                                 + cfa[ri + width] - RGB(dir, tr + 1, tc, 1)) * 0.5f;

                        } else {
                            // R or B site — interpolate complementary from diagonals
                            //
                            // val = rix[0][1] + ((pix_above[t1]+pix_above[t2]
                            //       + pix_below[t1]+pix_below[t2]
                            //       - rix[-TS-1][1] - rix[-TS+1][1]
                            //       - rix[TS-1][1] - rix[TS+1][1] + 1) >> 2)
                            val = RGB(dir, tr, tc, 1)
                                + (cfa[ri - width - 1] - RGB(dir, tr-1, tc-1, 1)
                                 + cfa[ri - width + 1] - RGB(dir, tr-1, tc+1, 1)
                                 + cfa[ri + width - 1] - RGB(dir, tr+1, tc-1, 1)
                                 + cfa[ri + width + 1] - RGB(dir, tr+1, tc+1, 1))
                                * 0.25f;
                        }

                        RGB(dir, tr, tc, c) = std::clamp(val, 0.0f, clip_pt);

                        // Copy known CFA value to its channel
                        // (LibRaw: c = FC(row,col); rix[0][c] = pix[0][c])
                        c = FC(ar, ac, filters);
                        RGB(dir, tr, tc, c) = cfa[ri];

                        // Convert to Lab
                        // (LibRaw: cielab(rix[0], lix[0]))
                        if (ls.valid) {
                            float rn[3] = {
                                RGB(dir, tr, tc, 0) * inv_clip,
                                RGB(dir, tr, tc, 1) * inv_clip,
                                RGB(dir, tr, tc, 2) * inv_clip
                            };
                            cielab_float(rn, ls,
                                         &lab_buf[((dir)*TS*TS + tr*TS + tc)*3]);
                        } else {
                            float r = RGB(dir, tr, tc, 0);
                            float g = RGB(dir, tr, tc, 1);
                            float b = RGB(dir, tr, tc, 2);
                            LAB(dir, tr, tc, 0) = 0.2126f*r + 0.7152f*g + 0.0722f*b;
                            LAB(dir, tr, tc, 1) = r - g;
                            LAB(dir, tr, tc, 2) = b - g;
                        }
                    }
                }
            }

            // ── Phase 3: Homogeneity map ─────────────────────────────
            //
            // Matches LibRaw::ahd_interpolate_build_homogeneity_map()
            {
                const int rowlimit = std::min(top + TS - 2, height - 4);
                const int collimit = std::min(left + TS - 2, width - 4);

                // LibRaw: dir[4] = {-1, 1, -TS, TS}  (flat offsets in lab[][TS][3])
                // In our macro scheme the offsets map to:
                //   -1  → (tr, tc-1)    (W)
                //   +1  → (tr, tc+1)    (E)
                //   -TS → (tr-1, tc)    (N)
                //   +TS → (tr+1, tc)    (S)
                // LibRaw iterates i=0..3 with dir = {-1,1,-TS,TS}.
                // So ldiff[dir][0] = W, [1] = E, [2] = N, [3] = S.
                // The leps formula uses:
                //   leps  = min(max(ldiff[0][0], ldiff[0][1]),
                //               max(ldiff[1][2], ldiff[1][3]))
                // = min(max(H_W, H_E), max(V_N, V_S))
                //
                // This compares H-direction's horizontal spread vs
                // V-direction's vertical spread.

                static const int dtr[4] = {0, 0, -1, 1};  // W E N S
                static const int dtc[4] = {-1, 1, 0, 0};

                for (int row = top + 2; row < rowlimit; ++row) {
                    int tr = row - top;

                    for (int col = left + 2; col < collimit; ++col) {
                        int tc = col - left;

                        float ldiff[2][4], abdiff[2][4];

                        for (int d = 0; d < 2; ++d) {
                            for (int i = 0; i < 4; ++i) {
                                int nr = tr + dtr[i];
                                int nc = tc + dtc[i];
                                ldiff[d][i] = std::fabs(
                                    LAB(d, tr, tc, 0) - LAB(d, nr, nc, 0));
                                float da = LAB(d, tr, tc, 1) - LAB(d, nr, nc, 1);
                                float db = LAB(d, tr, tc, 2) - LAB(d, nr, nc, 2);
                                abdiff[d][i] = da * da + db * db;
                            }
                        }

                        // Adaptive thresholds (matches LibRaw exactly)
                        float leps  = std::min(std::max(ldiff[0][0], ldiff[0][1]),
                                               std::max(ldiff[1][2], ldiff[1][3]));
                        float abeps = std::min(std::max(abdiff[0][0], abdiff[0][1]),
                                               std::max(abdiff[1][2], abdiff[1][3]));

                        for (int d = 0; d < 2; ++d) {
                            int h = 0;
                            for (int i = 0; i < 4; ++i)
                                if (ldiff[d][i] <= leps && abdiff[d][i] <= abeps)
                                    ++h;
                            HOMO(tr, tc, d) = h;
                        }
                    }
                }
            }

            // ── Phase 4: Combine homogeneous pixels ──────────────────
            //
            // Matches LibRaw::ahd_interpolate_combine_homogeneous_pixels()
            {
                const int rowlimit = std::min(top + TS - 3, height - 5);
                const int collimit = std::min(left + TS - 3, width - 5);

                for (int row = top + 3; row < rowlimit; ++row) {
                    int tr = row - top;

                    for (int col = left + 3; col < collimit; ++col) {
                        int tc = col - left;

                        // Sum homogeneity in 3×3 neighbourhood
                        int hm[2] = {};
                        for (int i = tr - 1; i <= tr + 1; ++i)
                            for (int j = tc - 1; j <= tc + 1; ++j) {
                                hm[0] += HOMO(i, j, 0);
                                hm[1] += HOMO(i, j, 1);
                            }

                        int oi = (row * width + col) * 3;

                        if (hm[0] != hm[1]) {
                            // Pick the more homogeneous direction
                            int d = (hm[1] > hm[0]) ? 1 : 0;
                            result.rgb[oi + 0] = RGB(d, tr, tc, 0);
                            result.rgb[oi + 1] = RGB(d, tr, tc, 1);
                            result.rgb[oi + 2] = RGB(d, tr, tc, 2);
                        } else {
                            // Average both directions
                            result.rgb[oi + 0] = (RGB(0, tr, tc, 0) + RGB(1, tr, tc, 0)) * 0.5f;
                            result.rgb[oi + 1] = (RGB(0, tr, tc, 1) + RGB(1, tr, tc, 1)) * 0.5f;
                            result.rgb[oi + 2] = (RGB(0, tr, tc, 2) + RGB(1, tr, tc, 2)) * 0.5f;
                        }
                    }
                }
            }

        } // left
    } // top

    return result;
}

#undef RGB
#undef LAB
#undef HOMO

} // namespace raw_mono
