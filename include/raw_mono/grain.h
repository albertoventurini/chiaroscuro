#ifndef RAW_MONO_GRAIN_H
#define RAW_MONO_GRAIN_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/presets.h"

#include <cstdint>

namespace raw_mono {

// Particle-model film grain, adapted to one channel from Spektrafilm's
// model/grain.py. Applied to display-referred [0,1] values (post-gamma).
//
// Per pixel: density D = -log10(linear brightness); development probability
// p = D / D_max; the developed particle count is Poisson-then-binomial,
// which is exactly Poisson(n p / (1 - u p)) (u = grain uniformity), so the
// grain is skewed and its variance scales with p(1 - u p) / n, peaking in
// the mid-tones. Three particle sizes (area scales 2, 1, 0.5) are averaged,
// a lognormal clumping field multiplies the result, and the density is
// converted back to a display value.
//
// Spatial structure: each pixel's random draw comes from a smooth Gaussian
// field (sparse lattice noise) whose blob size is relative to the output
// frame width, mapped through the Poisson quantile function (a Gaussian
// copula). The field is a pure function of seed and pixel position, so CPU
// and GPU (display_chain.comp) compute the same grain per pixel.

// Image-independent constants of the model, derived from GrainParams and
// the output frame width. Shared by the CPU path and the GPU uniforms.
struct GrainModel {
    bool     active      = false;
    float    n_particles = 0.0f;  // particles per sample, scale-1 layer
    float    gamma       = 1.0f;  // tonal bias: p' = p^gamma
    float    cell_px     = 1.0f;  // grain cell (lattice spacing), image pixels
    float    clump_sigma = 0.0f;  // lognormal sigma of the clumping field
    uint32_t seed        = 0;     // 32-bit hashed seed
};

// Build the model. output_width_px: width of the output (cropped) frame in
// the pixel grid the grain is applied on.
GrainModel make_grain_model(const GrainParams& params, float output_width_px,
                            uint64_t image_seed);

// Grain one display value v at pixel (x, y). Pure function; matches the GPU.
float grain_pixel(float v, int x, int y, const GrainModel& m);

// Apply grain to a whole display-referred image. Pixel (x, y) of img is
// pixel (x, y) of the grain field.
void apply_grain(MonoImage& img, const GrainParams& params,
                 uint64_t image_seed, float output_width_px);

// ── Internals exposed for tests ─────────────────────────────────────────

// Smooth zero-mean, unit-variance Gaussian field at lattice spacing
// spacing_px, for one layer index.
float grain_field(int x, int y, float spacing_px, uint32_t seed,
                  uint32_t layer);

// Continuous Poisson quantile at standard-normal score z: exact inverse CDF
// (interpolated within each step) for mu < kGrainApproxMu, Cornish-Fisher
// skewed-normal approximation above. Mean mu, skewed like Poisson(mu).
float grain_poisson_quantile(float mu, float z);

constexpr float kGrainDensityMax = 2.2f;   // D_max (Spektrafilm default)
constexpr float kGrainUniformity = 0.98f;  // Spektrafilm default
constexpr float kGrainApproxMu   = 30.0f;  // exact/approximate switch

} // namespace raw_mono

#endif // RAW_MONO_GRAIN_H
