#ifndef RAW_MONO_JPEG_PIPELINE_H
#define RAW_MONO_JPEG_PIPELINE_H

#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

// Tone curve parameters — Hable filmic piecewise power curve.
// Default values produce a pleasant, general-purpose filmic response.
struct ToneCurve {
    float toe_strength      = 0.50f;   // 0.0-1.0: shadow compression
    float toe_length        = 0.50f;   // 0.0-1.0: extent of toe region
    float shoulder_strength = 0.50f;   // 0.0-1.0: highlight compression
    float shoulder_length   = 0.50f;   // 0.0-1.0: extent of shoulder region
    float shoulder_angle    = 0.0f;    // 0.0-1.0 (reserved)
    float gamma             = 1.0f;    // output gamma (applied within curve)
};

// ── Stage 11: Tone curve ────────────────────────────────────────────────
// Maps scene-referred linear data to display-referred [0, 1].
// Uses a Hable filmic curve implemented as a LUT for performance.
//
//   black_point: output black (0.0 = true black, >0 = lifted/faded)
//   white_point: output white (1.0 = full white, <1 = subdued highlights)
//   contrast:    additional S-curve strength (-1.0 to +1.0, 0 = none)
void apply_tone_curve(MonoImage& img, const ToneCurve& curve,
                      float black_point = 0.0f,
                      float white_point = 1.0f,
                      float contrast    = 0.0f);

// ── Gaussian blur utility ──────────────────────────────────────────────
// Separable Gaussian blur. Automatically selects between direct Gaussian
// convolution (small sigma < 3) and 3-pass box blur approximation
// (large sigma >= 3). src and dst must be w*h float arrays.
// dst may NOT alias src. Caller must allocate dst.
void gaussian_blur(const float* src, float* dst, int w, int h, float sigma);

// ── Stage 12: Local contrast / clarity ────────────────────────────────
// Large-radius unsharp mask for local contrast enhancement.
//   amount > 0: increases local contrast ("pop")
//   amount < 0: decreases local contrast (soft, dreamy)
//   radius: Gaussian sigma in pixels for the low-pass filter (20-100)
// Operates on display-referred [0, 1] data. Clamps output to [0, 1].
// No-op when amount == 0.
void apply_clarity(MonoImage& img, float amount, float radius);

// ── Stage 16: sRGB gamma encoding ──────────────────────────────────────
// Applies the piecewise sRGB transfer function (LUT-based).
// After this, pixel values are perceptually encoded and ready for
// 8-bit quantisation.
void apply_srgb_gamma(MonoImage& img);

// ── Stage 18: JPEG output ──────────────────────────────────────────────
// Convert float [0, 1] to uint8 [0, 255] and write grayscale JPEG.
void write_jpeg(const char* path, const MonoImage& img, int quality = 92);

} // namespace raw_mono

#endif // RAW_MONO_JPEG_PIPELINE_H
