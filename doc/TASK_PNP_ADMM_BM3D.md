# Task: Plug-and-Play ADMM Capture Sharpening with BM3D

## Goal

Replace (or complement) the current Richardson-Lucy deconvolution with a
**Plug-and-Play ADMM** (Alternating Direction Method of Multipliers) framework
that uses the project's existing BM3D denoiser as its regulariser. This
produces joint denoising + deblurring in ~10 outer iterations, with
BM3D-quality noise handling and substantially fewer halo artifacts than
unregularised RL.

## Motivation

The current RL deconvolution (`src/capture_sharpen.cpp`) has three
fundamental problems:

1. **RL is ill-convergent.** A 2025 Nature Communications paper (Liu et al.)
   proved via Cramér-Rao Lower Bound analysis that noise variance per pixel
   diverges for spatial frequency components approaching the diffraction
   limit. There is no "correct" number of iterations — all RL methods
   require regularisation or early stopping.

2. **Damping is a crude regulariser.** The current damping parameter and
   noise-aware blend mask mitigate artifacts but don't address the root
   cause: RL has no prior model of what a "good" image looks like.

3. **Separate denoise + sharpen is suboptimal.** Running BM3D denoising
   followed by RL sharpening means the sharpening step can re-amplify
   noise that BM3D removed, and BM3D can smooth details that sharpening
   would have recovered. Joint processing avoids this.

PnP-ADMM solves all three: BM3D acts as an implicit image prior that
enforces natural image statistics at every iteration, preventing the noise
amplification and ringing that plague RL.

### Single-channel context

This algorithm operates on `MonoImage` — a single-channel float32 image
produced by Bayer-to-mono fusion. The PnP-ADMM literature often
demonstrates the framework on colour images (separate per-channel FFTs,
or CBM3D as the denoiser). Our case is simpler:

- **FFT x-update:** One real-to-complex FFT pair per iteration, not three.
  Frequency-domain buffers are `W × (H/2+1) × 8` bytes — ~1/3 the memory
  of an RGB pipeline.
- **BM3D v-update:** Calls the existing single-channel `denoise_bm3d()`.
  No cross-channel grouping (CBM3D) or colour-space transforms needed.
- **ADMM variables:** `x`, `v`, `u` are each one scalar image, not three.

All pseudocode and memory estimates in this document reflect the
single-channel case.

## Background

### Plug-and-Play ADMM (Venkatakrishnan et al., 2013)

The standard image deblurring problem is:

```
minimise  (1/2) ||Ax - b||²  +  λ R(x)
```

where `A` is the blur operator (convolution with PSF), `b` is the observed
(blurry) image, `x` is the sharp image to recover, and `R(x)` is a
regularisation term.

ADMM splits this into two alternating subproblems:

```
x-update:  x^{k+1} = argmin_x  (1/2)||Ax - b||²  +  (ρ/2)||x - v^k + u^k||²
v-update:  v^{k+1} = argmin_v  λ R(v)  +  (ρ/2)||x^{k+1} - v + u^k||²
u-update:  u^{k+1} = u^k + x^{k+1} - v^{k+1}
```

The **Plug-and-Play insight**: the v-update with many common regularisers
is equivalent to applying a denoiser with noise level `σ = sqrt(λ/ρ)`. So
instead of defining `R(x)` explicitly, we simply plug in any denoiser:

```
v^{k+1} = Denoise(x^{k+1} + u^k,  σ_pnp)
```

This works with any denoiser — BM3D, NLM, wavelet, neural network — without
requiring it to have a corresponding mathematical regulariser.

### x-update: Efficient Fourier-domain solution

When the blur `A` is a convolution (spatially invariant PSF), the x-update
has a closed-form solution in the Fourier domain:

```
X^{k+1} = (A^H A + ρ I)^{-1} (A^H b_hat + ρ (V^k - U^k)_hat)
```

where `^H` denotes conjugate transpose and `_hat` denotes FFT. Since `A` is
a convolution, `A^H A` is diagonal in the Fourier domain, so the division
is element-wise:

```
X_hat = (conj(H) .* B_hat + ρ * (V_hat - U_hat)) ./ (|H|² + ρ)
```

where `H` is the FFT of the PSF kernel. This is a single FFT + element-wise
division + inverse FFT — no iterative CG solver needed.

### Why this fits raw-mono

- **BM3D already implemented** — used as a black box, zero modifications
  needed to `src/bm3d/`
- **Joint denoise + sharpen** — if capture sharpening follows denoising in
  the pipeline, PnP-ADMM can replace both stages with a single joint step
- **Principled regularisation** — BM3D enforces natural image statistics
  (sparse patches, self-similarity) instead of ad-hoc damping
- **~10 iterations** — each iteration = 1 FFT-based x-update + 1 BM3D pass;
  competitive with current 5 RL iterations + separate BM3D denoise

### References

- Venkatakrishnan, Bouman, Wohlberg (2013). "Plug-and-Play priors for model
  based reconstruction." IEEE GlobalSIP.
- Chan, Wang, Elgendy (2017). "Plug-and-Play ADMM for Image Restoration:
  Fixed-Point Convergence and Applications." IEEE TCI.
- SCICO library documentation: deconv_ppp_bm3d_admm example.

## Current State

### Files involved

- `src/capture_sharpen.cpp` — current RL implementation (will remain as
  fallback/alternative)
- `include/raw_mono/capture_sharpen.h` — `CaptureSharpParams` struct
- `include/raw_mono/denoise.h` — `denoise_bm3d()` public API
- `src/denoise.cpp` — BM3D entry point, sigma estimation
- `src/bm3d/` — BM3D internals (not modified by this task)
- `src/pipeline_runner.cpp` — pipeline integration, both AMaZE and main paths
- `include/raw_mono/bayer_to_mono.h` — `MonoImage` struct

### BM3D calling convention

```cpp
MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params = {});
```

The function takes a `MonoImage` and returns a new `MonoImage`. For
PnP-ADMM we need to call it repeatedly (~10 times) on intermediate
estimates. Each call allocates internal buffers and runs both BM3D stages.

### MonoImage struct

```cpp
struct MonoImage {
    std::vector<float> data;
    int width, height;
    float white_level;
};
```

## Algorithm

### PnP-ADMM for Image Deblurring (Pseudocode)

```
Input:  b (observed blurry image, MonoImage)
        h (PSF kernel, Gaussian with sigma_psf)
        σ_noise (noise standard deviation, native pixel units)
        K (number of iterations, default 10)
        ρ (ADMM penalty parameter, normalised scale)

Precompute:
    b_norm = b / white_level     // normalise to [0,1] for FFT domain
    H = FFT2(h_padded)           // PSF in frequency domain
    H_conj = conj(H)
    |H|² = H_conj .* H          // power spectrum (real-valued)
    B = FFT2(b_norm)             // observed image in frequency domain

Initialise:
    x = b_norm                   // start from observed image ([0,1])
    v = b_norm                   // auxiliary variable ([0,1])
    u = zeros(w, h)              // scaled dual variable
    σ_pnp = σ_noise              // denoiser noise level (native units)

For k = 1 to K:
    // x-update (Fourier-domain closed form, normalised scale)
    rhs = H_conj .* B + ρ * FFT2(v - u)
    X = rhs ./ (|H|² + ρ)
    x = clamp(real(IFFT2(X)) / (w*h), 0, 1)   // FFTW normalisation

    // v-update (BM3D denoising, native pixel units)
    input_v = (x + u) * white_level   // back to native scale, NO clamp
    v_native = BM3D(input_v, σ_pnp)
    v = clamp(v_native / white_level, 0, 1)

    // u-update (dual variable, normalised scale)
    u = u + x - v

Output: x * white_level (restore native scale, write to img.data)
```

### Parameter Selection

**ρ (ADMM penalty):** Controls the balance between data fidelity
(matching the blurry observation) and regularisation (BM3D prior).

- Higher ρ → more weight on BM3D prior → smoother, fewer artifacts
- Lower ρ → more weight on data fidelity → sharper, more noise/ringing

**Scaling consideration:** The x-update denominator is `|H|² + ρ`, where
`|H|²` values are near 1.0 (the PSF is normalised). For ρ to have
meaningful effect, it must be comparable to `|H|²`. Working in native
pixel units (0–4095 for 12-bit) makes ρ scale-dependent, which
complicates auto-tuning.

**Solution:** Normalise the image to [0, 1] internally for the FFT
x-update. This puts ρ in a well-understood range (~0.01–1.0) regardless
of bit depth. The sigma passed to BM3D remains in native pixel units
(scale back by `white_level` when constructing the BM3D input).

Auto-tuning (normalised scale):
```
ρ = max(0.01, 10 * (σ_noise / white_level)²)
```
- Low noise (σ/wl ≈ 0.0024): ρ ≈ 0.01 (floor)
- Moderate noise (σ/wl ≈ 0.012): ρ ≈ 0.0015 → floor → 0.01
- High noise (σ/wl ≈ 0.024): ρ ≈ 0.006 → floor → 0.01

The formula-derived values are quite small; in practice `ρ = 0.1` works
well as a fixed default. Start with that and tune empirically — the
auto-tuning formula can be refined after initial testing.

**σ_pnp (denoiser noise level):** The noise level passed to BM3D at each
iteration. Start with `σ_pnp = σ_noise` (in native pixel units). This
is kept fixed across iterations, which is standard for basic PnP-ADMM
but is a known limitation: the intermediate estimates get cleaner across
iterations, so a decreasing σ_pnp schedule could improve quality.
Implementing a schedule is an optional enhancement (e.g.,
`σ_pnp_k = σ_noise * max(0.3, 1 - k/K)`).

**K (iterations):** 8-15 iterations typically suffice. Convergence can be
monitored via `||x^{k+1} - x^k||_∞` — stop when below a threshold.

**λ (regularisation weight):** Controls overall regularisation strength.
`λ = σ_pnp² * ρ`. Can be exposed as a user-facing "strength" parameter.

### PSF Construction

Reuse the existing Gaussian PSF model from `capture_sharpen.cpp`. The PSF
kernel is a 2D Gaussian with standard deviation `sigma_psf`:

```cpp
// Build a (2*radius+1) × (2*radius+1) normalised Gaussian kernel
int radius = std::max(1, (int)std::ceil(3.0f * sigma_psf));
int ksize = 2 * radius + 1;
std::vector<float> kernel(ksize * ksize);
float sum = 0;
for (int y = -radius; y <= radius; ++y)
    for (int x = -radius; x <= radius; ++x) {
        float v = std::exp(-0.5f * (x*x + y*y) / (sigma_psf * sigma_psf));
        kernel[(y + radius) * ksize + (x + radius)] = v;
        sum += v;
    }
for (auto& v : kernel) v /= sum;
```

This kernel is zero-padded to image size and FFT'd once during
precomputation.

### FFT Implementation

**Option A: FFTW (recommended)**

FFTW is the standard FFT library, widely available, and provides
`fftwf_plan_dft_r2c_2d` / `fftwf_plan_dft_c2r_2d` for real-to-complex
and complex-to-real 2D transforms. Single-precision (`fftwf_*`) is
sufficient for our float32 pipeline.

```cpp
#include <fftw3.h>

// Use fftwf_alloc_* for SIMD-aligned memory:
float* real_buf         = fftwf_alloc_real(w * h);
fftwf_complex* freq_buf = fftwf_alloc_complex(w * (h / 2 + 1));

// Plan creation (once, before iteration loop):
// FFTW_MEASURE takes ~1s but produces faster plans for the 20+ FFTs
// across 10 iterations. r2c/c2r plans use half-complex layout:
// output is h × (w/2+1) complex values.
fftwf_plan fwd = fftwf_plan_dft_r2c_2d(h, w, real_buf, freq_buf,
                                         FFTW_MEASURE);
fftwf_plan inv = fftwf_plan_dft_c2r_2d(h, w, freq_buf, real_buf,
                                         FFTW_MEASURE);

// Execution (per iteration, using "new-array" execute):
fftwf_execute_dft_r2c(fwd, input_real, output_complex);
fftwf_execute_dft_c2r(inv, input_complex, output_real);
// Note: c2r output needs division by (w*h) for normalisation

// IMPORTANT: plan creation is NOT thread-safe — call from the main
// thread before any OpenMP parallel regions.

// Cleanup:
fftwf_destroy_plan(fwd);
fftwf_destroy_plan(inv);
fftwf_free(real_buf);
fftwf_free(freq_buf);
```

For a 4640×3472 image, each FFT takes ~50-100ms (single-threaded) or
~10-20ms (with FFTW_MEASURE). With 10 iterations × ~2 FFTs per
iteration = ~20 FFTs total.

**Option B: Kiss FFT (header-only, no dependency)**

If adding FFTW as a dependency is undesirable, Kiss FFT is a lightweight
alternative. Slower than FFTW but sufficient for 10 iterations.

**Recommendation:** Use FFTW. It's available on all major platforms via
package managers (`fftw` on Arch, `libfftw3-dev` on Debian).

### Boundary Handling

FFT-based convolution assumes periodic boundaries, which creates wrap-around
artifacts. Mitigate by:

1. **Edge tapering** (recommended): Apply a raised-cosine taper to the
   image borders before processing. Taper width = `3 * psf_sigma` pixels
   (same as the PSF truncation radius). The taper smoothly blends border
   pixels toward the image mean, preventing discontinuities at the
   wrap-around boundary. Apply once before the ADMM loop; restore original
   border pixels after. Implementation is ~20 lines (1D cosine ramp
   applied to each border strip).

2. **Padding**: Extend the image by the PSF radius on all sides (mirror
   reflection), compute on the padded image, then crop. This is more
   expensive (larger FFTs) but eliminates boundary artifacts entirely.

Recommendation: Start with edge tapering (simpler, faster, negligible
overhead). Add padding if boundary artifacts are visible in practice.

## Implementation Plan

### New files

- `src/pnp_admm.cpp` — PnP-ADMM implementation
- `include/raw_mono/pnp_admm.h` — public API and parameter struct

### Item 1: Parameter struct and public API

```cpp
// include/raw_mono/pnp_admm.h
#ifndef RAW_MONO_PNP_ADMM_H
#define RAW_MONO_PNP_ADMM_H

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/denoise.h"

namespace raw_mono {

struct PnPAdmmParams {
    // PSF parameters
    float psf_sigma     = 0.5f;    // Gaussian PSF sigma (pixels)

    // ADMM parameters
    int   iterations    = 10;       // outer ADMM iterations
    float rho           = 0.0f;     // penalty parameter (0 = auto from noise)
    float sigma_pnp     = 0.0f;    // denoiser noise level (0 = auto)

    // BM3D parameters for v-update
    int   bm3d_pstep    = 4;       // BM3D patch step (4 = faster for iterative)

    // Noise estimation (for auto-tuning rho and sigma_pnp)
    float sigma_noise   = 0.0f;    // noise stdev (0 = estimate from image)
    const NoiseCoeffs* noise_coeffs = nullptr;
    float raw_white_level = 0.0f;
    float eff_gain[4]   = {1,1,1,1};

    // Convergence (internally, ADMM works in [0,1] normalised scale,
    // so this threshold is relative to 1.0, not white_level)
    float convergence   = 1e-3f;   // ||x^{k+1} - x^k||_∞ in [0,1] scale
    bool  verbose       = false;
};

// Joint deblurring + denoising via Plug-and-Play ADMM with BM3D.
// Modifies img in-place. No-op when psf_sigma <= 0 or iterations <= 0.
void pnp_admm_sharpen(MonoImage& img, const PnPAdmmParams& params = {});

} // namespace raw_mono
#endif
```

### Item 2: Core ADMM loop

```cpp
// src/pnp_admm.cpp (sketch)

#include "raw_mono/pnp_admm.h"
#include "raw_mono/denoise.h"
#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

namespace raw_mono {

// RAII wrapper for FFTW plans (prevents leaks if BM3D throws)
struct FftwPlanDeleter {
    void operator()(fftwf_plan_s* p) const { if (p) fftwf_destroy_plan(p); }
};
using FftwPlan = std::unique_ptr<fftwf_plan_s, FftwPlanDeleter>;

// Build zero-padded PSF kernel in spatial domain, size w×h,
// centred at (0,0) with wrap-around for FFT compatibility.
static std::vector<float> build_psf_image(float sigma, int w, int h) {
    int radius = std::max(1, (int)std::ceil(3.0f * sigma));
    std::vector<float> psf(w * h, 0.0f);
    float sum = 0;
    for (int y = -radius; y <= radius; ++y)
        for (int x = -radius; x <= radius; ++x) {
            float v = std::exp(-0.5f * (x*x + y*y) / (sigma * sigma));
            int py = (y + h) % h;
            int px = (x + w) % w;
            psf[py * w + px] = v;
            sum += v;
        }
    for (auto& v : psf) v /= sum;
    return psf;
}

// Sigma estimation helpers — these are currently static in denoise.cpp
// and must be extracted to a shared header (e.g. src/noise_estimate.h)
// or duplicated here. See "Sigma estimation extraction" note below.
//
// For now, the implementation should:
// 1. If params.sigma_noise > 0: use it directly.
// 2. If params.noise_coeffs != nullptr: call the profile-based estimator.
// 3. Otherwise: call the MAD-based estimator.
//
// The extraction of estimate_sigma_from_profile() and estimate_sigma_mad()
// from denoise.cpp into a shared header is a prerequisite for this file.
// This is a small refactoring: move the two functions to
// src/noise_estimate.h/.cpp, #include from both denoise.cpp and
// pnp_admm.cpp. No API changes.

void pnp_admm_sharpen(MonoImage& img, const PnPAdmmParams& params) {
    if (params.psf_sigma <= 0.0f || params.iterations <= 0)
        return;

    const int w = img.width, h = img.height;
    const int n = w * h;
    const float wl = img.white_level;

    // --- Determine noise level ---
    float sigma_noise = params.sigma_noise;
    if (sigma_noise <= 0.0f && params.noise_coeffs) {
        // Call extracted estimate_sigma_from_profile()
        sigma_noise = estimate_sigma_from_profile(
            img, *params.noise_coeffs, params.raw_white_level, params.eff_gain);
    }
    if (sigma_noise <= 0.0f) {
        // Call extracted estimate_sigma_mad()
        sigma_noise = estimate_sigma_mad(img);
    }

    // --- Auto-tune ADMM parameters ---
    // ρ should be in ~[0.01, 1.0] range when image is normalised to [0,1].
    // Since we work in native pixel units, we normalise internally for the
    // FFT x-update and use ρ in normalised scale.
    float rho = params.rho;
    if (rho <= 0.0f) {
        float snr = sigma_noise / wl;
        rho = std::max(0.01f, 10.0f * snr * snr);  // floor at 0.01
    }

    float sigma_pnp = params.sigma_pnp;
    if (sigma_pnp <= 0.0f)
        sigma_pnp = sigma_noise;  // in native pixel units, for BM3D

    // --- Precompute PSF in frequency domain ---
    // FFTW r2c output: h rows × (w/2+1) complex values (half-complex layout)
    const int cw = w / 2 + 1;
    const int fft_n = cw * h;
    std::vector<float> psf_spatial = build_psf_image(params.psf_sigma, w, h);

    // Use fftwf_alloc_* for SIMD-aligned memory (required for FFTW
    // optimised kernels; std::vector does not guarantee alignment).
    float* real_buf            = fftwf_alloc_real(n);
    fftwf_complex* H_fft      = fftwf_alloc_complex(fft_n);
    fftwf_complex* B_fft      = fftwf_alloc_complex(fft_n);
    fftwf_complex* freq_buf   = fftwf_alloc_complex(fft_n);

    // Create plans ONCE before the iteration loop.
    // FFTW_MEASURE takes ~1s but amortises over 10+ iterations on large
    // images. Use FFTW_ESTIMATE if startup latency is critical.
    // IMPORTANT: plan creation is NOT thread-safe — must be called from
    // the main thread, before any OpenMP parallel regions.
    FftwPlan fwd(fftwf_plan_dft_r2c_2d(h, w, real_buf, freq_buf,
                                         FFTW_MEASURE));
    FftwPlan inv(fftwf_plan_dft_c2r_2d(h, w, freq_buf, real_buf,
                                         FFTW_MEASURE));

    // H = FFT(psf)
    std::copy(psf_spatial.begin(), psf_spatial.end(), real_buf);
    fftwf_execute_dft_r2c(fwd.get(), real_buf, H_fft);

    // B = FFT(observed) — normalise to [0,1] for the FFT domain
    float inv_wl = 1.0f / wl;
    for (int i = 0; i < n; ++i)
        real_buf[i] = img.data[i] * inv_wl;
    fftwf_execute_dft_r2c(fwd.get(), real_buf, B_fft);

    // Precompute |H|² and conj(H) .* B
    std::vector<float> H_sq(fft_n);
    std::vector<fftwf_complex> HcB(fft_n);
    for (int i = 0; i < fft_n; ++i) {
        float hr = H_fft[i][0], hi = H_fft[i][1];
        H_sq[i] = hr * hr + hi * hi;
        HcB[i][0] = hr * B_fft[i][0] + hi * B_fft[i][1];
        HcB[i][1] = hr * B_fft[i][1] - hi * B_fft[i][0];
    }

    // --- Initialise ADMM variables (normalised to [0,1]) ---
    std::vector<float> x(n), v(n), u(n, 0.0f), x_prev(n);
    for (int i = 0; i < n; ++i)
        x[i] = v[i] = img.data[i] * inv_wl;

    // --- ADMM iterations ---
    for (int k = 0; k < params.iterations; ++k) {
        std::copy(x.begin(), x.end(), x_prev.begin());

        // x-update: x = IFFT( (conj(H).*B + ρ*FFT(v - u)) / (|H|² + ρ) )
        for (int i = 0; i < n; ++i)
            real_buf[i] = v[i] - u[i];
        fftwf_execute_dft_r2c(fwd.get(), real_buf, freq_buf);

        for (int i = 0; i < fft_n; ++i) {
            float denom = H_sq[i] + rho;
            freq_buf[i][0] = (HcB[i][0] + rho * freq_buf[i][0]) / denom;
            freq_buf[i][1] = (HcB[i][1] + rho * freq_buf[i][1]) / denom;
        }

        fftwf_execute_dft_c2r(inv.get(), freq_buf, real_buf);
        float inv_nn = 1.0f / (float)n;  // FFTW normalisation
        for (int i = 0; i < n; ++i)
            x[i] = std::clamp(real_buf[i] * inv_nn, 0.0f, 1.0f);

        // v-update: v = BM3D(x + u, sigma_pnp)
        //
        // NOTE on clamping x + u: The standard PnP-ADMM formulation passes
        // x + u to the denoiser WITHOUT clamping — the dual variable u
        // carries residual information and clamping discards it, which can
        // slow convergence. However, BM3D may produce unexpected results
        // with significantly negative or out-of-range values.
        //
        // Decision: Do NOT clamp x + u before BM3D. Since dp.sigma is set
        // explicitly (not estimated from the input), BM3D's noise estimation
        // is bypassed and out-of-range values only affect the thresholding
        // and aggregation steps, which handle them gracefully. Clamp v
        // AFTER BM3D (v should represent a natural image).
        MonoImage tmp_img;
        tmp_img.width = w;
        tmp_img.height = h;
        tmp_img.white_level = wl;
        tmp_img.data.resize(n);
        for (int i = 0; i < n; ++i)
            tmp_img.data[i] = (x[i] + u[i]) * wl;  // back to native scale

        DenoiseParams dp;
        dp.sigma = sigma_pnp;      // native pixel units
        dp.strength = 1.0f;
        dp.pstep = params.bm3d_pstep;
        MonoImage denoised = denoise_bm3d(tmp_img, dp);

        for (int i = 0; i < n; ++i)
            v[i] = std::clamp(denoised.data[i] * inv_wl, 0.0f, 1.0f);

        // u-update: u = u + x - v
        for (int i = 0; i < n; ++i)
            u[i] += x[i] - v[i];

        // Convergence check (in normalised scale, threshold relative to 1.0)
        if (params.convergence > 0.0f) {
            float max_change = 0.0f;
            for (int i = 0; i < n; ++i)
                max_change = std::max(max_change,
                                      std::abs(x[i] - x_prev[i]));
            if (params.verbose)
                std::printf("  PnP-ADMM iter %d/%d: max_change=%.2e\n",
                            k + 1, params.iterations, max_change);
            if (max_change < params.convergence)
                break;
        }
    }

    // Write result back (restore native scale)
    for (int i = 0; i < n; ++i)
        img.data[i] = x[i] * wl;

    // FFTW cleanup (RAII handles plan destruction; free aligned buffers)
    fftwf_free(real_buf);
    fftwf_free(H_fft);
    fftwf_free(B_fft);
    fftwf_free(freq_buf);
}

} // namespace raw_mono
```

**Sigma estimation extraction:** The sigma estimation functions
(`estimate_sigma_from_profile`, `estimate_sigma_mad`) are currently
`static` in `src/denoise.cpp` and cannot be called from `pnp_admm.cpp`.
Before implementing PnP-ADMM, extract them into a shared internal header:

```
src/noise_estimate.h   — declarations
src/noise_estimate.cpp — definitions (moved from denoise.cpp)
```

Then `#include "noise_estimate.h"` from both `denoise.cpp` and
`pnp_admm.cpp`. This is a small, safe refactoring with no public API
changes. The same extraction benefits IDD-BM3D if implemented later.

### Item 3: FFTW dependency

**CMakeLists.txt additions:**

```cmake
# Find FFTW3 (single precision)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F IMPORTED_TARGET fftw3f)

if(FFTW3F_FOUND)
    target_compile_definitions(raw-mono PRIVATE HAS_FFTW3=1)
    target_link_libraries(raw-mono PRIVATE PkgConfig::FFTW3F)
else()
    message(WARNING "FFTW3 (single precision) not found. "
                    "PnP-ADMM sharpening will not be available.")
endif()
```

The pkg-config module name is `fftw3f` (the `f` suffix = single precision).
On Arch Linux: `pacman -S fftw`. On Debian: `apt install libfftw3-dev`.

Guard the entire `pnp_admm.cpp` with `#ifdef HAS_FFTW3` and provide a
stub that prints a warning if called without FFTW.

### Item 4: Pipeline integration

In `src/pipeline_runner.cpp`, add a new sharpening mode. The CLI flag
`--sharpen-method` selects between methods:

```cpp
// In cli_options.h:
enum class SharpenMethod { rl, pnp_admm, idd_bm3d, none };
SharpenMethod sharpen_method = SharpenMethod::rl;  // default: current RL
// Note: idd_bm3d is a placeholder for TASK_IDD_BM3D; if PnP-ADMM is
// implemented first, include all enum values for forward compatibility.

// In pipeline_runner.cpp (main pipeline path):
if (opts.sharpen_method == SharpenMethod::pnp_admm) {
    raw_mono::PnPAdmmParams ap;
    ap.psf_sigma    = sigma;
    ap.iterations   = opts.admm_iterations;      // from --admm-iterations
    ap.sigma_noise  = /* from noise profile or auto */;
    ap.verbose      = opts.verbose;
    raw_mono::pnp_admm_sharpen(mono, ap);
} else if (opts.sharpen_method == SharpenMethod::rl) {
    // existing RL path
}
```

**CLI:**

```
--sharpen-method rl|admm|idd|none   Sharpening algorithm (default: rl)
--admm-iterations N                  PnP-ADMM outer iterations (default: 10)
--admm-rho F                         PnP-ADMM penalty parameter (0 = auto)
```

The `--sharpen-method none` option disables capture sharpening entirely
(equivalent to not passing `--capture-sharpen`). The `--admm-*` flags are
separate from `--sharpen-iterations` (which controls RL iterations) to
avoid ambiguity — each method has its own parameter namespace.

### Item 5: Joint denoise+sharpen mode

When `--sharpen-method admm` is used, the separate BM3D denoise step
(`--denoise`) becomes redundant — PnP-ADMM already runs BM3D at every
iteration. Options:

**Option A (recommended):** When both `--denoise` and `--sharpen-method admm`
are specified, skip the standalone BM3D denoise and let PnP-ADMM handle
both. Print a note: "PnP-ADMM performs joint denoising; standalone denoise
step skipped."

**Option B:** Run standalone BM3D first, then PnP-ADMM with reduced
sigma_pnp (since input is already partially denoised). More conservative
but redundant.

## Performance Estimate

Per iteration:
- FFT forward: ~15ms (4640×3472, FFTW with FFTW_MEASURE)
- Element-wise operations: ~5ms
- FFT inverse: ~15ms
- BM3D (pstep=4): ~40s single-threaded, ~8s with OpenMP

**Total for 10 iterations: ~80-400s** depending on BM3D threading.

**Comparison with current pipeline:**
- Current RL sharpening: ~2s (5 iterations)
- Current BM3D denoise: ~10-60s (depends on threading)
- Sequential denoise + sharpen: ~12-62s
- PnP-ADMM (10 iters, OpenMP): ~80s → **~1.3-6.5× vs sequential**

PnP-ADMM is slower than running denoise and sharpen separately, but
produces better quality (joint optimization). For faster turnaround,
reduce to 5-8 iterations or use pstep=6.

**Optimisation opportunities:**
- Use pstep=4 or pstep=6 for BM3D in ADMM iterations (lower quality per
  iteration, but 10 iterations compensate)
- Run only BM3D Stage 1 (hard threshold) instead of full 2-stage BM3D for
  inner iterations; use full 2-stage only on the final iteration
- Reduce BM3D search radius for inner iterations
- Cache BM3D block-matching results across iterations (patches move slowly)

## Testing

### Unit tests (synthetic images)

1. **No-op test:** `psf_sigma = 0` or `iterations = 0` → output unchanged.

2. **Identity PSF test:** `psf_sigma` very small (e.g. 0.01, effectively a
   delta function). Output should approximately equal input (BM3D denoising
   effect only, no deblurring).

3. **Known blur recovery:** Create a sharp synthetic image (step edge),
   convolve with known Gaussian PSF, add small noise. Run PnP-ADMM with
   the correct PSF sigma. Verify edge contrast is recovered (higher than
   blurred input, approaching original).

4. **Halo comparison:** Same as test 3 but compare halo magnitude (overshoot
   beyond original edge values) against RL deconvolution. PnP-ADMM should
   produce smaller overshoot.

5. **Convergence test:** Verify that `max_change` decreases monotonically
   (or approximately so) and that early termination works.

6. **Noise test:** Create a uniform image + Gaussian noise. Run PnP-ADMM.
   Output variance should be lower than input variance (denoising works).

### Integration tests (require TEST_RAW_FILE)

7. **Full pipeline test:** Run with `--sharpen-method admm` on test RAW
   file. When `--sharpen-method admm` is active, it replaces both the
   standalone denoise step and `--capture-sharpen`; the PSF sigma is taken
   from `--admm-psf-sigma` (or auto-estimated). Verify output is a valid
   JPEG/DNG with reasonable pixel values.

8. **Joint mode test:** Run with both `--denoise` and `--sharpen-method admm`.
   Verify the standalone denoise is skipped and output is reasonable.

## What NOT to Do

- Do NOT modify `src/bm3d/` — BM3D is used as a black box.
- Do NOT remove the existing RL implementation — it remains as a fast
  alternative for users who don't need BM3D-quality regularisation.
- Do NOT assume FFTW is always available — guard with `#ifdef HAS_FFTW3`.
- Do NOT use `std::vector` for FFTW buffers — use `fftwf_alloc_real()` /
  `fftwf_alloc_complex()` for SIMD-aligned memory. `std::vector` does not
  guarantee the alignment FFTW needs for optimised kernels.
- Do NOT clamp `x + u` before passing to BM3D — clamping the ADMM
  splitting variable discards dual-variable information and degrades
  convergence. Clamp `v` (BM3D output) instead, since v should represent
  a natural image.
- Do NOT create FFTW plans inside OpenMP parallel regions — plan creation
  is not thread-safe. Create plans from the main thread before the loop.

## Codebase Context

Essential project context for implementing this task in a fresh
conversation without prior knowledge of the codebase.

### BM3D denoiser API

```cpp
// include/raw_mono/denoise.h
struct DenoiseParams {
    float sigma = 0.0f;           // 0 = auto-estimate
    float strength = 1.0f;        // scales sigma (0 = no-op, 1 = full)
    const NoiseCoeffs* noise_coeffs = nullptr;  // from noise profile
    float raw_white_level = 0.0f;
    float eff_gain[4] = {1, 1, 1, 1};
    int pstep = 3;                // patch step (3 = quality, 4 = faster)
};

// Returns a NEW MonoImage (does not modify input).
MonoImage denoise_bm3d(const MonoImage& input, const DenoiseParams& params = {});
```

PnP-ADMM calls `denoise_bm3d()` as a black box in the v-update step.
Each call runs both BM3D stages and allocates internal buffers.

### Noise estimation functions to extract

The following functions are currently `static` in `src/denoise.cpp` and
must be extracted to `src/noise_estimate.h/.cpp` (shared with IDD-BM3D):

```cpp
// Estimate sigma from darktable noise profile at the image's median signal level.
// Uses per-channel (a,b) Poisson-Gaussian coefficients, weighted-averaged
// across Bayer channels using eff_gain[].
float estimate_sigma_from_profile(const MonoImage& img,
                                  const NoiseCoeffs& coeffs,
                                  float raw_white_level,
                                  const float eff_gain[4]);

// Estimate sigma via Donoho MAD on finest-scale wavelet detail coefficients.
// Fallback when no noise profile is available.
float estimate_sigma_mad(const MonoImage& img);
```

### Options struct pattern

```cpp
// src/cli_options.h
struct Options {
    // ... existing fields ...
    // Capture sharpening
    bool  sharpen             = false;
    float sharpen_sigma       = 0.0f;
    int   sharpen_iterations  = 5;
    float sharpen_damping     = 0.0f;
    bool  no_sharpen_mask     = false;
    // Add new fields here:
    // SharpenMethod sharpen_method = SharpenMethod::rl;
    // int   admm_iterations = 10;
    // float admm_rho        = 0.0f;  // 0 = auto
};
```

### Pipeline integration points

`src/pipeline_runner.cpp` has **two** code paths that apply capture
sharpening — both must be updated:
1. **AMaZE-only path** (~line 122): constructs `CaptureSharpParams`,
   calls `capture_sharpen(mono, sp)`.
2. **Main pipeline path** (~line 536): same pattern with auto-sigma.

When adding PnP-ADMM, wrap both in a `sharpen_method` switch.

### FFTW3 CMake integration

```cmake
# Add to CMakeLists.txt:
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

# For the main executable:
target_link_libraries(raw-mono PRIVATE PkgConfig::FFTW3F)

# For test executables that need FFTW:
target_link_libraries(test_pnp_admm PRIVATE PkgConfig::FFTW3F)
```

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DTEST_RAW_FILE=test/samples/olympus_em10.ORF
cmake --build build
ctest --test-dir build
```

### Test framework

Tests use project-local macros (no external framework):

```cpp
#define RUN_TEST(fn) do { ++tests_run; printf("  %-50s ", #fn); \
    try { fn(); ++tests_passed; printf("PASS\n"); } \
    catch (const std::exception& e) { printf("FAIL: %s\n", e.what()); } \
    } while(0)
#define ASSERT(cond) do { if (!(cond)) \
    throw std::runtime_error("assertion failed: " #cond); } while(0)
#define ASSERT_NEAR(a, b, tol) // checks |a - b| <= tol

int main() {
    RUN_TEST(test_foo);
    printf("\n%d/%d passed\n", tests_passed, tests_run);
    return tests_passed == tests_run ? 0 : 1;
}
```

See `test/test_denoise.cpp` for a full example.

## Dependencies

- **FFTW3** (single precision): `fftw3f` via pkg-config
  - Arch: `pacman -S fftw`
  - Debian/Ubuntu: `apt install libfftw3-dev`
  - The library provides both double (`fftw3`) and single precision
    (`fftw3f`); we need only single precision.
