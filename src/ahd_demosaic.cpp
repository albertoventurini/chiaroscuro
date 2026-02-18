// Native AHD (Adaptive Homogeneity-Directed) demosaicing.
//
// Faithful adaptation of LibRaw 0.21.4's AHD (LGPL-2.1 / CDDL-1.0).
// Original: dcraw by Dave Coffin; algorithm by Hirakawa & Parks.
//
// Float CFA input is quantised to uint16 (0–65535), then processed with
// integer arithmetic matching LibRaw exactly: >> shifts, integer Lab via
// 65536-entry cbrt lookup, short-typed Lab scaled ×64, char homogeneity map.
// This ensures the implicit smoothing from integer quantisation is preserved,
// producing results on par with LibRaw's AHD.

#include "ahd_demosaic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace raw_mono {

static constexpr int TS = 512;  // tile size (matches LIBRAW_AHD_TILE)

// ── Helpers (matching LibRaw/dcraw macros) ───────────────────────────────

// CFA colour mapped to RGB channel: G2 (3) → G (1).
static inline int FC(int row, int col, unsigned filters)
{
    int c = (filters >> (((row << 1 & 14) | (col & 1)) << 1)) & 3;
    return (c == 3) ? 1 : c;
}

// Raw CFA index (may return 3 for G2)
static inline int FCr(int row, int col, unsigned filters)
{
    return (filters >> (((row << 1 & 14) | (col & 1)) << 1)) & 3;
}

static inline int CLIP(int x) { return std::max(0, std::min(x, 65535)); }

static inline int ULIM(int x, int y, int z)
{
    if (y < z) return std::max(y, std::min(x, z));
    return std::max(z, std::min(x, y));
}

static inline int ABS(int x)
{
    return (x ^ (x >> 31)) - (x >> 31);
}

static inline unsigned SQR(int x) { return static_cast<unsigned>(x) * x; }

// ── Lab conversion state ─────────────────────────────────────────────────

struct LabState {
    float cbrt_lut[0x10000];   // 65536-entry cube-root lookup (matches LibRaw)
    float xyz_cam[3][3];       // Camera→XYZ-D65 for Lab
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

static LabState build_lab_state(const float cam_xyz[4][3])
{
    LabState st{};

    // Build cbrt lookup table (matches LibRaw's cielab() init exactly)
    for (int i = 0; i < 0x10000; i++) {
        float r = i / 65535.0f;
        st.cbrt_lut[i] = (r > 0.008856f)
            ? std::pow(r, 1.0f / 3.0f)
            : 7.787f * r + 16.0f / 116.0f;
    }

    if (!cam_xyz) return st;

    // Derive rgb_cam (Camera→sRGB) from cam_xyz (DNG ColorMatrix XYZ→Camera)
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
    // Normalise rows (matches LibRaw's cam_xyz_coeff)
    for (int i = 0; i < 3; ++i) {
        float s = rgb_cam[i][0] + rgb_cam[i][1] + rgb_cam[i][2];
        if (std::fabs(s) > 1e-6f)
            for (int j = 0; j < 3; ++j)
                rgb_cam[i][j] /= s;
    }

    // xyz_cam = xyz_rgb × rgb_cam / d65_white  (matches LibRaw's cielab init)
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

// Integer Lab conversion matching LibRaw's cielab() exactly.
// Input: uint16 RGB (0-65535).  Output: short Lab (scaled ×64).
static inline void cielab_int(const uint16_t rgb[3], const LabState& ls,
                              short lab[3])
{
    float xyz[3] = {0.5f, 0.5f, 0.5f};
    for (int c = 0; c < 3; ++c) {
        xyz[0] += ls.xyz_cam[0][c] * rgb[c];
        xyz[1] += ls.xyz_cam[1][c] * rgb[c];
        xyz[2] += ls.xyz_cam[2][c] * rgb[c];
    }
    float fx = ls.cbrt_lut[CLIP(static_cast<int>(xyz[0]))];
    float fy = ls.cbrt_lut[CLIP(static_cast<int>(xyz[1]))];
    float fz = ls.cbrt_lut[CLIP(static_cast<int>(xyz[2]))];

    lab[0] = static_cast<short>(64 * (116 * fy - 16));
    lab[1] = static_cast<short>(64 * 500 * (fx - fy));
    lab[2] = static_cast<short>(64 * 200 * (fy - fz));
}

// Pseudo-Lab fallback (no camera matrix).
static inline void pseudo_lab(const uint16_t rgb[3], short lab[3])
{
    // Luminance-based L, colour-difference a,b (scaled to short range)
    float r = rgb[0], g = rgb[1], b = rgb[2];
    lab[0] = static_cast<short>(0.2126f * r + 0.7152f * g + 0.0722f * b);
    lab[1] = static_cast<short>(r - g);
    lab[2] = static_cast<short>(b - g);
}

// ── Border interpolation (matches LibRaw::border_interpolate) ────────────

static void border_interpolate(uint16_t (*image)[4],
                               int width, int height,
                               unsigned filters, int tm, int lm, int border)
{
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            if (col == border && row >= border && row < height - border) {
                col = width - border;
                if (col >= width) break;
            }

            unsigned sum[8] = {};
            for (int y = row - 1; y <= row + 1; ++y)
                for (int x = col - 1; x <= col + 1; ++x)
                    if (y >= 0 && y < height && x >= 0 && x < width) {
                        int f = FC(y + tm, x + lm, filters);
                        sum[f] += image[y * width + x][f];
                        sum[f + 4]++;
                    }

            int f = FC(row + tm, col + lm, filters);
            for (int c = 0; c < 3; ++c)
                if (c != f && sum[c + 4])
                    image[row * width + col][c] =
                        static_cast<uint16_t>(sum[c] / sum[c + 4]);
        }
    }
}

// ── Main AHD function ───────────────────────────────────────────────────

AhdResult ahd_demosaic_buffer(
    const float* cfa,
    int width, int height,
    unsigned filters,
    int top_margin, int left_margin,
    float clip_pt,
    const float cam_xyz[4][3])
{
    const int tm = top_margin;
    const int lm = left_margin;

    // ── Step 1: Convert float CFA → uint16 image[N][4] ─────────────
    //
    // Matches LibRaw's scale_colors(): maps [0, clip_pt] → [0, 65535].
    // Only the CFA channel is populated; others remain 0.

    const float scale = 65535.0f / clip_pt;
    std::vector<uint16_t> img_data(
        static_cast<size_t>(width) * height * 4, 0);
    auto* image = reinterpret_cast<uint16_t (*)[4]>(img_data.data());

    for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col) {
            int c = FC(row + tm, col + lm, filters);
            float v = cfa[row * width + col] * scale;
            image[row * width + col][c] = static_cast<uint16_t>(
                std::clamp(static_cast<int>(std::roundf(v)), 0, 65535));
        }

    // ── Step 2: Build Lab state ─────────────────────────────────────

    LabState ls = build_lab_state(cam_xyz);

    // ── Step 3: Border interpolation (matches LibRaw) ───────────────

    border_interpolate(image, width, height, filters, tm, lm, 5);

    // ── Step 4: Tile loop ───────────────────────────────────────────
    //
    // Tile buffer layout (matches LibRaw exactly):
    //   rgb:  uint16_t [2][TS][TS][3]  =  12 × TS × TS bytes
    //   lab:  short    [2][TS][TS][3]  =  12 × TS × TS bytes
    //   homo: char     [TS][TS][2]     =   2 × TS × TS bytes
    //   Total:                            26 × TS × TS bytes

    const size_t tile_bytes = 26ULL * TS * TS;
    std::vector<char> tile_buf(tile_bytes);

    for (int top = 2; top < height - 5; top += TS - 6) {
        for (int left = 2; left < width - 5; left += TS - 6) {

            std::memset(tile_buf.data(), 0, tile_bytes);

            auto* rgb  = reinterpret_cast<uint16_t (*)[TS][TS][3]>(
                             tile_buf.data());
            auto* lab  = reinterpret_cast<short (*)[TS][TS][3]>(
                             tile_buf.data() + 12ULL * TS * TS);
            auto* homo = reinterpret_cast<char (*)[2]>(
                             tile_buf.data() + 24ULL * TS * TS);

            // ── Phase 1: Green interpolation (H and V) ──────────
            //
            // Matches LibRaw::ahd_interpolate_green_h_and_v()
            {
                const int rowlimit = std::min(top + TS, height - 2);
                const int collimit = std::min(left + TS, width - 2);

                for (int row = top; row < rowlimit; ++row) {
                    int col = left + (FCr(row + tm, left + lm, filters) & 1);
                    int c = FC(row + tm, col + lm, filters);

                    for (; col < collimit; col += 2) {
                        uint16_t (*pix)[4] = image + row * width + col;
                        int tr = row - top;
                        int tc = col - left;

                        // Horizontal
                        int val = ((pix[-1][1] + pix[0][c] + pix[1][1]) * 2
                                   - pix[-2][c] - pix[2][c]) >> 2;
                        rgb[0][tr][tc][1] = static_cast<uint16_t>(
                            ULIM(val, pix[-1][1], pix[1][1]));

                        // Vertical
                        val = ((pix[-width][1] + pix[0][c] + pix[width][1]) * 2
                               - pix[-2 * width][c] - pix[2 * width][c]) >> 2;
                        rgb[1][tr][tc][1] = static_cast<uint16_t>(
                            ULIM(val, pix[-width][1], pix[width][1]));
                    }
                }
            }

            // ── Phase 2: R/B interpolation + Lab conversion ─────
            //
            // Matches LibRaw::ahd_interpolate_r_and_b_in_rgb_and_convert_to_cielab()

            for (int dir = 0; dir < 2; ++dir) {
                const int rowlimit = std::min(top + TS - 1, height - 3);
                const int collimit = std::min(left + TS - 1, width - 3);
                const int num_pix_per_row = 4 * width;

                for (int row = top + 1; row < rowlimit; ++row) {
                    uint16_t (*pix)[4] = image + row * width + left;
                    uint16_t (*rix)[3] = &rgb[dir][row - top][0];
                    short    (*lix)[3] = &lab[dir][row - top][0];

                    for (int col = left + 1; col < collimit; ++col) {
                        ++pix;
                        uint16_t* pix_above = &pix[0][0] - num_pix_per_row;
                        uint16_t* pix_below = &pix[0][0] + num_pix_per_row;
                        ++rix;
                        ++lix;

                        int c = 2 - FC(row + tm, col + lm, filters);
                        int val;

                        if (c == 1) {
                            // Green site
                            c = FC(row + 1 + tm, col + lm, filters);
                            int t1 = 2 - c;

                            // t1 from horizontal neighbours
                            val = pix[0][1]
                                + ((pix[-1][t1] + pix[1][t1]
                                    - rix[-1][1] - rix[1][1]) >> 1);
                            rix[0][t1] = static_cast<uint16_t>(CLIP(val));

                            // c from vertical neighbours
                            val = pix[0][1]
                                + ((pix_above[c] + pix_below[c]
                                    - rix[-TS][1] - rix[TS][1]) >> 1);
                        } else {
                            // R or B site — interpolate from diagonals
                            int t1 = -4 + c;
                            int t2 =  4 + c;
                            val = rix[0][1]
                                + ((pix_above[t1] + pix_above[t2]
                                    + pix_below[t1] + pix_below[t2]
                                    - rix[-TS - 1][1] - rix[-TS + 1][1]
                                    - rix[+TS - 1][1] - rix[+TS + 1][1]
                                    + 1) >> 2);
                        }

                        rix[0][c] = static_cast<uint16_t>(CLIP(val));

                        // Copy known CFA value
                        c = FC(row + tm, col + lm, filters);
                        rix[0][c] = pix[0][c];

                        // Convert to Lab
                        if (ls.valid)
                            cielab_int(rix[0], ls, lix[0]);
                        else
                            pseudo_lab(rix[0], lix[0]);
                    }
                }
            }

            // ── Phase 3: Homogeneity map ────────────────────────
            //
            // Matches LibRaw::ahd_interpolate_build_homogeneity_map()
            {
                static const int adj[4] = {-1, 1, -TS, TS};
                const int rowlimit = std::min(top + TS - 2, height - 4);
                const int collimit = std::min(left + TS - 2, width - 4);

                for (int row = top + 2; row < rowlimit; ++row) {
                    int tr = row - top;
                    char (*hm_p)[2] = &homo[tr * TS + 1];
                    short (*lixs[2])[3];
                    for (int d = 0; d < 2; ++d)
                        lixs[d] = &lab[d][tr][1];

                    for (int col = left + 2; col < collimit; ++col) {
                        ++hm_p;
                        unsigned ldiff[2][4], abdiff[2][4];

                        for (int d = 0; d < 2; ++d) {
                            short (*lix)[3] = ++lixs[d];
                            for (int i = 0; i < 4; ++i) {
                                short* al = lix[adj[i]];
                                ldiff[d][i] = ABS(lix[0][0] - al[0]);
                                abdiff[d][i] = SQR(lix[0][1] - al[1])
                                             + SQR(lix[0][2] - al[2]);
                            }
                        }

                        unsigned leps = std::min(
                            std::max(ldiff[0][0], ldiff[0][1]),
                            std::max(ldiff[1][2], ldiff[1][3]));
                        unsigned abeps = std::min(
                            std::max(abdiff[0][0], abdiff[0][1]),
                            std::max(abdiff[1][2], abdiff[1][3]));

                        for (int d = 0; d < 2; ++d) {
                            int h = 0;
                            for (int i = 0; i < 4; ++i)
                                if (ldiff[d][i] <= leps
                                    && abdiff[d][i] <= abeps)
                                    ++h;
                            hm_p[0][d] = static_cast<char>(h);
                        }
                    }
                }
            }

            // ── Phase 4: Combine homogeneous pixels ─────────────
            //
            // Matches LibRaw::ahd_interpolate_combine_homogeneous_pixels()
            {
                const int rowlimit = std::min(top + TS - 3, height - 5);
                const int collimit = std::min(left + TS - 3, width - 5);

                for (int row = top + 3; row < rowlimit; ++row) {
                    int tr = row - top;
                    uint16_t (*pix)[4] = &image[row * width + left + 2];
                    uint16_t (*rix[2])[3];
                    for (int d = 0; d < 2; ++d)
                        rix[d] = &rgb[d][tr][2];

                    for (int col = left + 3; col < collimit; ++col) {
                        int tc = col - left;
                        ++pix;
                        for (int d = 0; d < 2; ++d) ++rix[d];

                        int hm[2] = {};
                        for (int i = tr - 1; i <= tr + 1; ++i)
                            for (int j = tc - 1; j <= tc + 1; ++j) {
                                hm[0] += homo[i * TS + j][0];
                                hm[1] += homo[i * TS + j][1];
                            }

                        if (hm[0] != hm[1]) {
                            int d = (hm[1] > hm[0]) ? 1 : 0;
                            std::memcpy(pix[0], rix[d][0],
                                        3 * sizeof(uint16_t));
                        } else {
                            for (int c = 0; c < 3; ++c)
                                pix[0][c] = static_cast<uint16_t>(
                                    (rix[0][0][c] + rix[1][0][c]) >> 1);
                        }
                    }
                }
            }

        } // left
    } // top

    // ── Step 5: Extract result ──────────────────────────────────────

    AhdResult result;
    result.width  = width;
    result.height = height;
    result.rgb.resize(static_cast<size_t>(width) * height * 3);

    for (int i = 0; i < width * height; ++i) {
        result.rgb[i * 3 + 0] = image[i][0];
        result.rgb[i * 3 + 1] = image[i][1];
        result.rgb[i * 3 + 2] = image[i][2];
    }

    return result;
}

} // namespace raw_mono
