#include "jddcnn.h"
#include "jddcnn_weights.h"
#include "cnn_conv.h"
#include "raw_mono/demosaic_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace raw_mono {

namespace {

// ── PU transfer function (constants from vkdt pu.glsl) ─────────────

constexpr float PU_Y0 =  1.57945760e-06f, PU_Y1 =  3.22087631e-02f;
constexpr float PU_X0 =  2.23151711e-03f, PU_X1 =  3.70974749e-01f;
constexpr float PU_A  =  1.41283765e+03f;
constexpr float PU_B  =  1.64593172e+00f;
constexpr float PU_C  =  4.31384981e-01f;
constexpr float PU_D  = -2.94139609e-03f;
constexpr float PU_E  =  1.92653254e-01f;
constexpr float PU_F  =  6.26026094e-03f;
constexpr float PU_G  =  9.98620152e-01f;
constexpr float PU_NORM = 0.31896715517604124f;

inline float pu_forward(float y) {
    if (y <= PU_Y0) return PU_A * y;
    if (y <= PU_Y1) return PU_B * std::pow(y, PU_C) + PU_D;
    return PU_E * std::log(y + PU_F) + PU_G;
}

inline float pu_encode(float y) { return pu_forward(y) * PU_NORM; }

inline float pu_inverse(float x) {
    if (x <= PU_X0) return x / PU_A;
    if (x <= PU_X1) return std::pow((x - PU_D) / PU_B, 1.0f / PU_C);
    return std::exp((x - PU_G) / PU_E) - PU_F;
}

inline float pu_decode(float x) { return pu_inverse(x / PU_NORM); }

// ── Buffer helpers ──────────────────────────────────────────────────

using Buf = std::vector<float>;

Buf alloc(int ch, int H, int W) {
    return Buf(static_cast<size_t>(ch) * H * W);
}

// Run conv3x3 with leaky_relu and zero padding (jddcnn defaults).
void jconv(const float* in, float* out,
           WeightCursor& cur, int in_ch, int out_ch, int H, int W) {
    const float* w = cur.weight(out_ch, in_ch);
    const float* b = cur.bias(out_ch);
    conv3x3(in, out, w, b, in_ch, out_ch, H, W,
            ConvActivation::leaky_relu, ConvPadMode::zero);
}

// Round up to next multiple of n.
inline int round_up(int x, int n) {
    return ((x + n - 1) / n) * n;
}

// Pad a CHW buffer from (ch, H, W) to (ch, Hp, Wp) by zero-filling.
Buf pad_buffer(const float* src, int ch, int H, int W, int Hp, int Wp) {
    Buf dst(static_cast<size_t>(ch) * Hp * Wp, 0.0f);
    for (int c = 0; c < ch; ++c) {
        for (int r = 0; r < H; ++r) {
            std::copy(src + c * H * W + r * W,
                      src + c * H * W + r * W + W,
                      dst.data() + c * Hp * Wp + r * Wp);
        }
    }
    return dst;
}

// Crop a CHW buffer from (ch, Hp, Wp) to (ch, H, W).
void crop_buffer(const float* src, float* dst,
                 int ch, int Hp, int Wp, int H, int W) {
    for (int c = 0; c < ch; ++c) {
        for (int r = 0; r < H; ++r) {
            std::copy(src + c * Hp * Wp + r * Wp,
                      src + c * Hp * Wp + r * Wp + W,
                      dst + c * H * W + r * W);
        }
    }
}

} // anonymous namespace

DemosaicResult jddcnn_demosaic(const ProcessingBuffer& buf,
                               const std::string& weights_path) {
    // ── Validate RGGB CFA ──
    if (buf.cfa_color(0, 0) != 0 ||   // R
        buf.cfa_color(0, 1) != 1 ||   // Gr
        buf.cfa_color(1, 1) != 2) {   // B
        return {};
    }

    // ── Load weights ──
    JddcnnWeights weights = load_jddcnn_weights(weights_path);
    if (weights.funit == 0)
        return {};

    const int f = weights.funit;
    const int H = buf.height;
    const int W = buf.width;

    if (H < 32 || W < 32 || (H & 1) || (W & 1))
        return {};

    const int Hh = H / 2;
    const int Wh = W / 2;

    // Pad to multiple of 16 at half-res (32 at full-res) for 4 pool levels.
    const int Hh_p = round_up(Hh, 16);
    const int Wh_p = round_up(Wh, 16);
    const bool needs_pad = (Hh_p != Hh || Wh_p != Wh);

    WeightCursor cur{weights.data.data(), 0};

    // ── 1. PixelUnshuffle + PU encode ──
    Buf input_raw = alloc(4, Hh, Wh);
    pixel_unshuffle2(buf.data.data(), input_raw.data(), H, W);

    // Normalize to [0,1] and apply PU.
    {
        const float inv_wl = 1.0f / buf.white_level;
        const size_t n = static_cast<size_t>(4) * Hh * Wh;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            input_raw[i] = pu_encode(std::max(0.0f, input_raw[i] * inv_wl));
    }

    // Pad if needed.
    Buf input_pu;
    if (needs_pad) {
        input_pu = pad_buffer(input_raw.data(), 4, Hh, Wh, Hh_p, Wh_p);
        input_raw.resize(0);
    } else {
        input_pu = std::move(input_raw);
    }

    // Working dimensions (padded).
    const int H0 = Hh_p, W0 = Wh_p;
    const int H1 = H0/2,  W1 = W0/2;
    const int H2 = H1/2,  W2 = W1/2;
    const int H3 = H2/2,  W3 = W2/2;
    const int H4 = H3/2,  W4 = W3/2;

    // ── Encoder ──
    // PyTorch forward():
    //   x  = relu(con0a(I))
    //   l1 = pool(relu(enc0(x)))        ← skip saved AFTER pool
    //   x  = relu(con1a(l1))
    //   l2 = pool(relu(enc1(x)))
    //   x  = relu(con2a(l2))
    //   l3 = pool(relu(enc2(x)))
    //   x  = relu(con3a(l3))
    //   x  = pool(relu(enc3(x)))
    //   x  = relu(con4a(x))

    // con0a: 4 -> f
    Buf tmp = alloc(f, H0, W0);
    jconv(input_pu.data(), tmp.data(), cur, 4, f, H0, W0);

    // enc0: f -> 2f
    Buf enc_out = alloc(2*f, H0, W0);
    jconv(tmp.data(), enc_out.data(), cur, f, 2*f, H0, W0);

    // l1 = pool(enc0) → skip at level 1 dims
    Buf skip0 = alloc(2*f, H1, W1);
    maxpool2x2(enc_out.data(), skip0.data(), 2*f, H0, W0);
    enc_out.resize(0);

    // con1a: 2f -> 2f (input: skip0 = l1)
    tmp.resize(0);
    tmp = alloc(2*f, H1, W1);
    jconv(skip0.data(), tmp.data(), cur, 2*f, 2*f, H1, W1);

    // enc1: 2f -> 4f
    enc_out = alloc(4*f, H1, W1);
    jconv(tmp.data(), enc_out.data(), cur, 2*f, 4*f, H1, W1);

    // l2 = pool(enc1) → skip at level 2 dims
    Buf skip1 = alloc(4*f, H2, W2);
    maxpool2x2(enc_out.data(), skip1.data(), 4*f, H1, W1);
    enc_out.resize(0);

    // con2a: 4f -> 4f (input: skip1 = l2)
    tmp.resize(0);
    tmp = alloc(4*f, H2, W2);
    jconv(skip1.data(), tmp.data(), cur, 4*f, 4*f, H2, W2);

    // enc2: 4f -> 8f
    enc_out = alloc(8*f, H2, W2);
    jconv(tmp.data(), enc_out.data(), cur, 4*f, 8*f, H2, W2);

    // l3 = pool(enc2) → skip at level 3 dims
    Buf skip2 = alloc(8*f, H3, W3);
    maxpool2x2(enc_out.data(), skip2.data(), 8*f, H2, W2);
    enc_out.resize(0);

    // con3a: 8f -> 8f (input: skip2 = l3)
    tmp.resize(0);
    tmp = alloc(8*f, H3, W3);
    jconv(skip2.data(), tmp.data(), cur, 8*f, 8*f, H3, W3);

    // enc3: 8f -> 16f
    enc_out = alloc(16*f, H3, W3);
    jconv(tmp.data(), enc_out.data(), cur, 8*f, 16*f, H3, W3);

    // pool(enc3) → bottleneck input
    Buf bot = alloc(16*f, H4, W4);
    maxpool2x2(enc_out.data(), bot.data(), 16*f, H3, W3);
    enc_out.resize(0);

    // ── Bottleneck ──
    // con4a: 16f -> 16f
    tmp.resize(0);
    tmp = alloc(16*f, H4, W4);
    jconv(bot.data(), tmp.data(), cur, 16*f, 16*f, H4, W4);
    bot.resize(0);

    // ── Decoder ──
    // con0(upsample(x)) → concat with l3 → dec0 → con0b
    Buf up = alloc(16*f, H3, W3);
    upsample2x_nearest(tmp.data(), up.data(), 16*f, H4, W4);
    tmp.resize(0);

    tmp = alloc(8*f, H3, W3);
    jconv(up.data(), tmp.data(), cur, 16*f, 8*f, H3, W3);
    up.resize(0);

    Buf cat = alloc(16*f, H3, W3);
    concat_channels(tmp.data(), skip2.data(), cat.data(), 8*f, 8*f, H3, W3);
    tmp.resize(0);
    skip2.resize(0);

    tmp = alloc(8*f, H3, W3);
    jconv(cat.data(), tmp.data(), cur, 16*f, 8*f, H3, W3);
    cat.resize(0);

    // con0b: 8f -> 8f
    Buf dec_out = alloc(8*f, H3, W3);
    jconv(tmp.data(), dec_out.data(), cur, 8*f, 8*f, H3, W3);
    tmp.resize(0);

    // con1(upsample(x)) → concat with l2 → dec1 → con1b
    up = alloc(8*f, H2, W2);
    upsample2x_nearest(dec_out.data(), up.data(), 8*f, H3, W3);
    dec_out.resize(0);

    tmp = alloc(4*f, H2, W2);
    jconv(up.data(), tmp.data(), cur, 8*f, 4*f, H2, W2);
    up.resize(0);

    cat = alloc(8*f, H2, W2);
    concat_channels(tmp.data(), skip1.data(), cat.data(), 4*f, 4*f, H2, W2);
    tmp.resize(0);
    skip1.resize(0);

    tmp = alloc(4*f, H2, W2);
    jconv(cat.data(), tmp.data(), cur, 8*f, 4*f, H2, W2);
    cat.resize(0);

    // con1b: 4f -> 4f
    dec_out = alloc(4*f, H2, W2);
    jconv(tmp.data(), dec_out.data(), cur, 4*f, 4*f, H2, W2);
    tmp.resize(0);

    // con2(upsample(x)) → concat with l1 → dec2 → con2b
    up = alloc(4*f, H1, W1);
    upsample2x_nearest(dec_out.data(), up.data(), 4*f, H2, W2);
    dec_out.resize(0);

    tmp = alloc(2*f, H1, W1);
    jconv(up.data(), tmp.data(), cur, 4*f, 2*f, H1, W1);
    up.resize(0);

    cat = alloc(4*f, H1, W1);
    concat_channels(tmp.data(), skip0.data(), cat.data(), 2*f, 2*f, H1, W1);
    tmp.resize(0);
    skip0.resize(0);

    tmp = alloc(2*f, H1, W1);
    jconv(cat.data(), tmp.data(), cur, 4*f, 2*f, H1, W1);
    cat.resize(0);

    // con2b: 2f -> 2f
    dec_out = alloc(2*f, H1, W1);
    jconv(tmp.data(), dec_out.data(), cur, 2*f, 2*f, H1, W1);
    tmp.resize(0);

    // con3(upsample(x)) → concat with I → dec3 → con3b
    up = alloc(2*f, H0, W0);
    upsample2x_nearest(dec_out.data(), up.data(), 2*f, H1, W1);
    dec_out.resize(0);

    tmp = alloc(f, H0, W0);
    jconv(up.data(), tmp.data(), cur, 2*f, f, H0, W0);
    up.resize(0);

    cat = alloc(f + 4, H0, W0);
    concat_channels(tmp.data(), input_pu.data(), cat.data(), f, 4, H0, W0);
    tmp.resize(0);
    input_pu.resize(0);

    tmp = alloc(f, H0, W0);
    jconv(cat.data(), tmp.data(), cur, f + 4, f, H0, W0);
    cat.resize(0);

    // con3b: f -> 12
    Buf final_buf = alloc(12, H0, W0);
    jconv(tmp.data(), final_buf.data(), cur, f, 12, H0, W0);
    tmp.resize(0);

    // ── 2. PU decode ──
    {
        const size_t n = static_cast<size_t>(12) * H0 * W0;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            final_buf[i] = pu_decode(final_buf[i]);
    }

    // ── 3. Crop back to original half-res if padded ──
    Buf final_cropped;
    if (needs_pad) {
        final_cropped = alloc(12, Hh, Wh);
        crop_buffer(final_buf.data(), final_cropped.data(),
                    12, H0, W0, Hh, Wh);
        final_buf.resize(0);
    } else {
        final_cropped = std::move(final_buf);
    }

    // ── 4. PixelShuffle: 12ch half-res -> 3ch full-res ──
    Buf rgb_chw = alloc(3, H, W);
    pixel_shuffle2(final_cropped.data(), rgb_chw.data(), 12, Hh, Wh);
    final_cropped.resize(0);

    // ── 5. Rescale and clamp ──
    {
        const float wl = buf.white_level;
        const size_t n = static_cast<size_t>(3) * H * W;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i)
            rgb_chw[i] = std::clamp(rgb_chw[i] * wl, 0.0f, wl);
    }

    // ── 6. CHW -> interleaved RGB ──
    const size_t npix = static_cast<size_t>(H) * W;
    DemosaicRgbImage rgb;
    rgb.width = W;
    rgb.height = H;
    rgb.white_level = buf.white_level;
    rgb.data.resize(npix * 3);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < npix; ++i) {
        rgb.data[i * 3 + 0] = rgb_chw[0 * npix + i];
        rgb.data[i * 3 + 1] = rgb_chw[1 * npix + i];
        rgb.data[i * 3 + 2] = rgb_chw[2 * npix + i];
    }
    rgb_chw.resize(0);

    // ── 7. Desaturate to mono ──
    MonoImage mono = desaturate_float(rgb.data.data(), W, H, buf.white_level);

    DemosaicResult result;
    result.mono = std::move(mono);
    result.rgb  = std::move(rgb);
    return result;
}

} // namespace raw_mono
