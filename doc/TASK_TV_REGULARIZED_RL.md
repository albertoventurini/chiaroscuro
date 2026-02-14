# Task: TV-Regularized Richardson-Lucy Deconvolution

## Goal

Add **Total Variation (TV) regularization** to the existing Richardson-Lucy
deconvolution in `src/capture_sharpen.cpp`. TV regularization directly
penalises oscillatory artifacts (ringing/halos) while preserving sharp
edges, addressing the root cause of RL's artifact problem rather than
mitigating symptoms with damping.

This is the **smallest-scope upgrade** to capture sharpening — it modifies
the existing RL loop rather than replacing it with a new algorithm. The
existing noise-aware blend mask, convergence monitoring, and damping all
remain compatible.

### Single-channel context

This algorithm operates on `MonoImage` — a single-channel float32 image
produced by Bayer-to-mono fusion. For colour images, TV regularization
would require vector TV (coupling gradients across channels to avoid
colour fringing). Since our image is monochrome, standard scalar TV
suffices — the gradient magnitude is simply `|∇x|`, not
`√(|∇R|² + |∇G|² + |∇B|²)`. This makes the implementation simpler and
the `tv_gradient_simple()` / `tv_gradient_aniso()` functions operate on a
single float array.

## Motivation

### The Problem with Plain RL

Standard RL maximises the Poisson likelihood:

```
x^{k+1} = x^k * (h^T * (b / (h * x^k)))
```

This has no prior on what `x` should look like. As iterations increase,
RL amplifies high-frequency noise because these frequencies have the
smallest PSF response — small denominators in the implicit inversion
produce large corrections. The result: ringing and halos at high-contrast
edges, noise amplification in smooth regions.

### Why TV

Total Variation penalises the sum of gradient magnitudes:

```
TV(x) = Σ_i sqrt((∂x/∂x_i)² + (∂x/∂y_i)²)
```

This is the **ideal penalty for capture sharpening**:
- Smooth regions: TV penalises any intensity variation → suppresses noise
- Edges: TV allows sharp transitions (the L1 nature of the gradient norm
  permits discontinuities, unlike L2 which forces smoothness)
- Ringing: the oscillatory overshoot/undershoot at edges increases TV
  enormously → the penalty directly targets halos

The result: edges remain sharp while ringing is suppressed. This is
exactly what "sharpen without artifacts" means.

### Comparison with Current Mitigations

| Current approach | What it does | Limitation |
|---|---|---|
| Damping | Blend toward original | Reduces *all* sharpening, not just artifacts |
| Blend mask | Skip smooth regions | Doesn't help at edges (where halos live) |
| Convergence exit | Stop early | Global — can't stop one region while continuing another |
| **TV regularization** | **Penalise oscillations** | **Directly targets the artifact mechanism** |

TV is complementary to all three — it works inside the RL loop alongside
the blend mask and convergence check.

## Background

### TV-Regularized RL (Dey et al., 2006)

The standard approach splits each RL iteration into two half-steps:

**Half-step 1: Standard RL update**
```
x_rl = x^k * (h^T * (b / (h * x^k + eps)))
```

**Half-step 2: TV proximal step**
```
x^{k+1} = prox_{λ·TV}(x_rl)
```

The TV proximal operator `prox_{λ·TV}` solves:

```
x^{k+1} = argmin_x  (1/2)||x - x_rl||²  +  λ · TV(x)
```

This doesn't have a closed-form solution, but can be approximated
efficiently.

### TV Proximal Operator — Chambolle's Projection (2004)

The most widely used algorithm for computing the TV proximal operator.
It projects onto the dual of the TV ball using fixed-point iteration:

```
Input: x_rl (RL estimate), λ (regularization weight), N_inner (iterations)

Initialise: p = (0, 0) at each pixel  // dual variable (2D vector field)

For n = 1 to N_inner:
    // Compute divergence of p
    div_p[i] = divergence of p at pixel i

    // Gradient of (x_rl + λ * div_p) normalized by gradient magnitude
    g = ∇(x_rl + λ * div_p)
    p = (p + τ * g) / max(1, |p + τ * g|)   // project onto unit ball

Output: x^{k+1} = x_rl + λ * div_p
```

where `τ = 1/8` (step size for dual ascent; determined by the operator norm
of the discrete gradient in 2D, not by λ) and `N_inner` is typically 5-20
inner iterations per RL outer iteration.

**Simplified version (adequate for capture sharpening):** Since capture
sharpening uses few RL iterations (5-10), a single Chambolle iteration
per RL iteration is often sufficient — the TV proximal only needs to
nudge the estimate toward smoothness, not fully solve the TV problem.

### Alternative: Explicit TV Gradient Descent Step

An even simpler approach replaces the Chambolle projection with a single
gradient descent step on the TV term:

```
// After standard RL update:
for each pixel i:
    // Compute TV gradient at pixel i
    grad_tv = -divergence(∇x / |∇x|)

    // TV gradient step
    x[i] -= λ * grad_tv[i]
```

This is less accurate than Chambolle but much simpler to implement and
sufficient for the modest regularization needed in capture sharpening.

The TV gradient (negative divergence of normalised gradient) at pixel `(r,c)`
is the discrete divergence of the vector field `(∂x/|∇x|, ∂y/|∇x|)`. The
standard discretisation uses forward differences for the gradient and backward
differences for the divergence, which requires evaluating the gradient magnitude
at shifted positions. See the C++ implementation below for the exact
discretisation (Option B: anisotropic) or the simplified isotropic version
(Option A: recommended starting point).

### References

- Rudin, Osher, Fatemi (1992). "Nonlinear total variation based noise
  removal algorithms." Physica D.
- Chambolle (2004). "An Algorithm for Total Variation Minimization and
  Applications." J. Math. Imaging Vis.
- Dey et al. (2006). "Richardson–Lucy Algorithm with Total Variation
  Regularization for 3D Confocal Microscope Deconvolution." Microscopy
  Research and Technique.
- PixInsight documentation on regularized RL deconvolution.

## Current Implementation

The RL loop in `src/capture_sharpen.cpp` (simplified; the actual code has
four branches for convergence × mask combinations):

```cpp
for (int iter = 0; iter < params.iterations; ++iter) {
    // Standard RL
    gaussian_blur(estimate, blurred, w, h, sigma, tmp);   // h * x
    ratio = observed / (blurred + eps);                    // b / (h*x)
    gaussian_blur(ratio, correction, w, h, sigma, tmp);   // h^T * ratio

    // Apply update (with optional blend mask)
    // NOTE: currently fused with clamping in one loop — must be split
    // to insert TV between update and clamp (see Item 2)
    if (use_mask)
        effective = 1 + blend * (correction - 1);
    else
        effective = correction;
    estimate *= effective;
    estimate = clamp(estimate, 0, white_level);
}
```

The TV step inserts between the RL multiplicative update and the clamping.
This requires splitting the existing fused update+clamp loops (see Item 2
for the detailed restructuring).

## Algorithm

### Modified RL Loop with TV Regularization

```
For each RL iteration:
    1. Standard RL multiplicative update  (existing code)
    2. TV proximal step                   (NEW)
    3. Clamp to [0, white_level]          (existing code)
```

### Pseudocode

```
Input:  b (observed image), h (PSF), λ_tv (TV weight)

For iter = 1 to K:
    // Step 1: Standard RL update (existing)
    blurred = convolve(x, h)
    ratio = b / (blurred + eps)
    correction = convolve(ratio, h)    // h is symmetric
    x = x * correction                 // or blend-masked version

    // Step 2: TV regularization (NEW)
    // Option A: Simplified isotropic gradient step (recommended)
    for each pixel (r, c):
        gt = tv_gradient_simple(x, r, c)
        x[r][c] -= λ_tv * gt

    // Option B: Anisotropic gradient step (more accurate)
    // Option C: Chambolle projection (most accurate, more complex)

    // Step 3: Clamp
    x = clamp(x, 0, white_level)
```

### TV Gradient Implementation (Option A — Simplified Isotropic, Recommended)

Use this for the initial implementation. It is simpler, easier to debug,
and sufficient for the modest regularisation needed in capture sharpening.

```cpp
// Simplified isotropic TV gradient at pixel (r, c).
// Computes Σ_neighbours (x_c - x_n) / |x_c - x_n|, the gradient of the
// 4-connected isotropic discrete TV with respect to x_c.
// Near edges (large |diff|): force is weak → edge preserved.
// In smooth regions (small |diff|): force is strong → noise smoothed.
// Neumann boundary: at image edges, fewer neighbours contribute (the
// gradient is implicitly zero at boundaries).
static float tv_gradient_simple(const float* img, int w, int h,
                                 int r, int c, float eps_tv)
{
    float xc = img[r * w + c];
    float sum = 0.0f;

    auto add_neighbour = [&](int nr, int nc) {
        if (nr >= 0 && nr < h && nc >= 0 && nc < w) {
            float diff = xc - img[nr * w + nc];
            float mag = std::abs(diff) + eps_tv;
            sum += diff / mag;
        }
    };

    add_neighbour(r - 1, c);
    add_neighbour(r + 1, c);
    add_neighbour(r, c - 1);
    add_neighbour(r, c + 1);

    return sum;
}
```

### TV Gradient Implementation (Option B — Anisotropic, More Accurate)

This uses the standard Chambolle/ROF discretisation: forward differences
for the gradient, backward differences for the divergence. The gradient
magnitude at shifted positions must be evaluated to compute the divergence
correctly. Only use this if Option A proves insufficient.

```cpp
// Anisotropic TV gradient at pixel (r, c).
// Uses forward/backward finite differences with Neumann boundary conditions.
// The divergence is computed as backward differences of the normalised
// gradient field, which requires evaluating the gradient at (r,c), (r,c-1),
// and (r-1,c) separately.
static float tv_gradient_aniso(const float* img, int w, int h, int r, int c,
                                float eps_tv)
{
    float xc = img[r * w + c];

    // Forward differences at (r, c)
    float dx_fw = (c + 1 < w) ? img[r * w + c + 1] - xc : 0.0f;
    float dy_fw = (r + 1 < h) ? img[(r + 1) * w + c] - xc : 0.0f;

    // Backward differences at (r, c) (= forward differences at shifted pos)
    float dx_bw = (c > 0) ? xc - img[r * w + c - 1] : 0.0f;
    float dy_bw = (r > 0) ? xc - img[(r - 1) * w + c] : 0.0f;

    // Gradient magnitude at (r, c): |∇(r,c)|
    float mag_fw = std::sqrt(dx_fw * dx_fw + dy_fw * dy_fw + eps_tv);

    // Gradient magnitude at (r, c-1): need dx_fw and dy_fw at that position
    float dy_at_left = (c > 0 && r + 1 < h)
        ? img[(r + 1) * w + c - 1] - img[r * w + c - 1] : 0.0f;
    float mag_bw_x = std::sqrt(dx_bw * dx_bw + dy_at_left * dy_at_left
                                + eps_tv);

    // Gradient magnitude at (r-1, c): need dx_fw and dy_fw at that position
    float dx_at_above = (r > 0 && c + 1 < w)
        ? img[(r - 1) * w + c + 1] - img[(r - 1) * w + c] : 0.0f;
    float mag_bw_y = std::sqrt(dx_at_above * dx_at_above + dy_bw * dy_bw
                                + eps_tv);

    // Divergence = backward_diff_x(dx/|∇|) + backward_diff_y(dy/|∇|)
    //            = [dx_fw(r,c)/|∇(r,c)| - dx_fw(r,c-1)/|∇(r,c-1)|]
    //            + [dy_fw(r,c)/|∇(r,c)| - dy_fw(r-1,c)/|∇(r-1,c)|]
    float div = dx_fw / mag_fw + dy_fw / mag_fw
              - dx_bw / mag_bw_x - dy_bw / mag_bw_y;

    return -div;  // negative divergence = TV gradient
}
```

### Lambda (TV Weight) Selection

The TV weight `λ_tv` controls regularization strength:
- Too small: negligible effect, halos persist
- Too large: over-smoothing, loss of detail
- Sweet spot: suppresses ringing without visible smoothing

**Auto-tuning from noise level:**

Auto-lambda is computed in `pipeline_runner.cpp` (where noise profile
information is available), not inside `capture_sharpen()`. This avoids
adding noise estimation as a dependency of the sharpening module.

```cpp
// In pipeline_runner.cpp, after noise profile lookup:
if (opts.tv_lambda < 0.0f && noise_profile_loaded) {
    // Auto: scale with white_level (noise-proportional heuristic)
    sp.tv_lambda = 0.002f * mono.white_level;
} else if (opts.tv_lambda > 0.0f) {
    sp.tv_lambda = opts.tv_lambda;
}
// else: tv_lambda stays 0.0 → TV disabled
```

**Practical range:** For a 12-bit image (white_level ~4000):
- Subtle: `λ_tv = 0.5-2.0`
- Moderate: `λ_tv = 2.0-10.0`
- Strong: `λ_tv = 10.0-50.0`

The exact value depends on the image content and noise level. A reasonable
default: `λ_tv = 0.002 * white_level` (≈ 8 for 12-bit).

**Decay schedule (optional):** Reduce λ_tv over iterations to allow
sharpening to progress in later iterations while controlling early
ringing. This is an optional enhancement — if implemented, gate it with
a parameter (e.g. `tv_decay = true`). For the initial implementation,
use constant λ_tv:

```cpp
// Optional future enhancement (not for initial implementation):
// float lambda_k = lambda_tv / (1.0f + 0.1f * iter);
```

## Implementation Plan

### Item 1: Add TV parameter to CaptureSharpParams

**File:** `include/raw_mono/capture_sharpen.h`

```cpp
struct CaptureSharpParams {
    // ... existing fields ...

    // TV regularization
    float tv_lambda   = 0.0f;   // TV weight (0 = disabled, >0 = enabled)
                                 // recommended: 0.002 * white_level
    // Note: Chambolle projection (tv_inner > 1) is a future enhancement.
    // Do NOT add tv_inner to the struct until Chambolle is implemented —
    // having a parameter that silently does nothing is confusing.
};
```

### Item 2: Implement TV gradient step

**File:** `src/capture_sharpen.cpp`

Add `tv_gradient_simple()` (Option A) as a `static` function. Define the
epsilon constant at file scope:

```cpp
static constexpr float eps_tv = 1e-8f;
```

**Critical restructuring note:** The existing RL loop in
`capture_sharpen.cpp` fuses the multiplicative update and clamping into a
single loop for each of the four branches (with/without convergence ×
with/without mask). To insert the TV step between update and clamp, **all
four branches must be split**: first do the multiplicative update (without
clamping), then apply TV, then clamp in a separate pass. The convergence
`max_change` measurement stays in the multiplicative update loop (it
measures the RL correction magnitude, which is unaffected by TV).

```cpp
// Allocate tv_tmp outside the RL loop (only if TV is enabled)
std::vector<float> tv_tmp;
if (params.tv_lambda > 0.0f)
    tv_tmp.resize(n);

for (int iter = 0; iter < params.iterations; ++iter) {
    // ... existing RL update (Steps 1: blur, ratio, correction) ...

    // Step 1: Multiplicative update — WITHOUT clamping
    // (Split from the existing fused update+clamp loops)
    if (use_convergence) {
        float max_change = 0.0f;
        if (use_mask) {
            #pragma omp parallel for reduction(max:max_change) schedule(static)
            for (int i = 0; i < n; ++i) {
                float correction = blurred[i];
                float effective = 1.0f + blend[i] * (correction - 1.0f);
                max_change = std::max(max_change,
                                      std::abs(effective - 1.0f));
                img.data[i] *= effective;  // NO clamp here
            }
        } else {
            #pragma omp parallel for reduction(max:max_change) schedule(static)
            for (int i = 0; i < n; ++i) {
                float correction = blurred[i];
                max_change = std::max(max_change,
                                      std::abs(correction - 1.0f));
                img.data[i] *= correction;  // NO clamp here
            }
        }
        if (max_change < params.convergence) {
            // ... convergence exit (existing) ...
            // Still clamp before breaking:
            for (int i = 0; i < n; ++i)
                img.data[i] = std::clamp(img.data[i], 0.0f, wl);
            break;
        }
    } else {
        if (use_mask) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) {
                float effective = 1.0f + blend[i] * (blurred[i] - 1.0f);
                img.data[i] *= effective;  // NO clamp here
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                img.data[i] *= blurred[i];  // NO clamp here
        }
    }

    // Step 2: TV regularization (NEW)
    if (params.tv_lambda > 0.0f) {
        float lambda_k = params.tv_lambda;

        // Copy current estimate — the TV gradient reads neighbours,
        // so writing in-place would create data races under OpenMP.
        // std::copy is sequential; the implicit barrier before the
        // subsequent #pragma omp parallel for ensures all threads
        // see the completed copy.
        std::copy(img.data.begin(), img.data.end(), tv_tmp.begin());

        #pragma omp parallel for schedule(static)
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                float gt = tv_gradient_simple(tv_tmp.data(), w, h,
                                              r, c, eps_tv);
                img.data[r * w + c] -= lambda_k * gt;
            }
        }
    }

    // Step 3: Clamp (now a separate pass)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        img.data[i] = std::clamp(img.data[i], 0.0f, wl);
}
```

**When `tv_lambda == 0`**: The restructured loop is functionally equivalent
to the original fused loop — the only difference is an extra pass for
clamping. The performance cost of the extra pass is negligible (~5ms) but
if desired, the original fused branches can be kept as a fast path guarded
by `if (params.tv_lambda <= 0.0f) { /* original fused code */ } else { /* split code */ }`.

### Item 3: Chambolle projection (future enhancement, not for initial implementation)

For higher quality, Chambolle's algorithm can replace the gradient descent
step. The dual variable `p` (2D vector field) is stored as two float
buffers (`px`, `py`). When this is implemented, add `int tv_inner` to
`CaptureSharpParams` (default 1 = gradient descent, >1 = Chambolle).

```cpp
// Future: Chambolle TV proximal operator
std::vector<float> px(n, 0.0f), py(n, 0.0f);
float tau = 1.0f / 8.0f;  // step size (operator norm of discrete ∇ in 2D)

for (int inner = 0; inner < tv_inner; ++inner) {
    // Compute divergence of p
    // div_p[i] = backward_diff_x(px) + backward_diff_y(py)

    // Update p
    // g = forward_gradient(img + lambda * div_p)
    // p = (p + tau * g) / max(1, |p + tau * g|)  // project onto unit ball
}

// Apply: img += lambda * div_p
```

Start with Item 2 (single gradient step) and upgrade to Chambolle only if
testing shows the simple approach is insufficient.

### Item 4: CLI and pipeline integration

**`src/cli_options.h`** — add to the "Capture sharpening" section:

```cpp
float tv_lambda = 0.0f;   // TV regularization weight (0 = disabled)
```

**`src/cli_parser.cpp`** — add flag parsing (follows existing `next_arg` +
`strtof` pattern):

```cpp
else if (arg == "--tv-lambda") {
    opts.tv_lambda = std::strtof(next_arg(i, argc, argv), nullptr);
    if (opts.tv_lambda < 0.0f) {
        std::fprintf(stderr, "Error: --tv-lambda must be >= 0\n");
        return false;
    }
}
```

Add to the help text (`print_usage`):

```
  --tv-lambda F         TV regularization weight (0=off, default: 0)
                        Recommended: 0.002 * white_level (≈8 for 12-bit)
                        Only effective with --capture-sharpen
```

**`pipeline_runner.cpp`** — wire `opts.tv_lambda` in **both** code paths
that construct `CaptureSharpParams`:

```cpp
// AMaZE-only path (after existing sp.bits_per_sample line, ~line 130):
sp.tv_lambda = opts.tv_lambda;

// Main pipeline path (after existing sp.bits_per_sample line, ~line 544):
sp.tv_lambda = opts.tv_lambda;
```

Add verbose output in both paths:

```cpp
if (sp.tv_lambda > 0.0f && !opts.quiet)
    std::printf("  TV reg:     lambda=%.2f\n", sp.tv_lambda);
```

**SharpenMethod note:** TV regularization is a parameter of the existing
RL method, not a separate sharpening method. When the `SharpenMethod` enum
is added by the PnP-ADMM or IDD-BM3D tasks, `--tv-lambda` applies only
when `sharpen_method == rl` (or is unset). No new `SharpenMethod` variant
is needed for TV.

**`--tv-lambda` without `--capture-sharpen`:** Silently ignored (the TV
code path is inside `capture_sharpen()`, which is only called when
sharpening is enabled).

### Item 5: Auto-lambda from noise profile (optional enhancement)

When the user specifies `--tv-lambda auto` (or a sentinel like `-1`),
compute lambda automatically in `pipeline_runner.cpp` where noise profile
information is already available:

```cpp
// In pipeline_runner.cpp, after constructing CaptureSharpParams sp:
if (opts.tv_lambda < 0.0f) {
    // Auto-lambda: scale with white_level as a simple heuristic
    sp.tv_lambda = 0.002f * mono.white_level;  // ≈8 for 12-bit

    // If noise profile is loaded, could refine:
    // float sigma_noise = ... (from noise_aware.coeffs, already computed)
    // sp.tv_lambda = 2.0f * sigma_noise;
}
```

This is computed in `pipeline_runner.cpp` (not inside `capture_sharpen()`)
because noise profile information is only available in the pipeline runner.
The `capture_sharpen()` function just sees the final `tv_lambda` value.

When no explicit lambda is set and auto is not requested, TV is disabled
(`tv_lambda = 0.0`), preserving current RL behaviour.

## Interaction with Existing Features

### Blend mask

TV regularization and the blend mask are **complementary**:
- Blend mask controls **how much** RL correction is applied per pixel
- TV controls **what the estimate looks like** after correction

The blend mask attenuates the RL correction in smooth regions (preventing
noise amplification). TV smooths the estimate after correction (preventing
ringing at edges). Both are useful:

- In smooth regions: blend mask reduces correction → TV has little to do
- At edges: blend mask allows full correction → TV prevents ringing

### Damping

TV reduces the need for damping. With TV regularization, the `damping`
parameter can typically be set to 0. However, they can coexist — damping
provides a final blend toward the original, which may be useful for
very conservative processing.

### Convergence monitoring

TV changes the convergence behaviour: the max_change per iteration may
increase slightly in the first few iterations (TV moves the estimate away
from the RL direction) but should still converge overall. The existing
convergence threshold works unchanged.

## Performance Estimate

The TV gradient step adds:
- 1 full image copy: ~10ms (4640×3472, memcpy)
- 4 neighbour reads + 4 divisions + 1 subtraction per pixel: ~15ms (OpenMP)
- **Total: ~25ms per RL iteration, ~125ms for 5 iterations**

This is negligible compared to the Gaussian blur operations (~200ms per
RL iteration) and practically free compared to BM3D-based methods.

**Memory:** One additional `tv_tmp` buffer (same size as image, ~61 MB
for 4640×3472 float32). Allocated once outside the RL loop, only when
`tv_lambda > 0`.

## Testing

**File:** Add TV tests to the existing `test/test_pipeline.cpp` (since TV
modifies the existing `capture_sharpen()` function, not a new module). If
the file grows too large, split into `test/test_capture_sharpen.cpp`.

**CMakeLists.txt:** No new test executable needed if tests are added to
`test_pipeline`. If split into a new file:

```cmake
add_executable(test_capture_sharpen
    test/test_capture_sharpen.cpp
    src/capture_sharpen.cpp
    src/gaussian_blur.cpp)
target_include_directories(test_capture_sharpen PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test_capture_sharpen PRIVATE OpenMP::OpenMP_CXX)
add_test(NAME test_capture_sharpen COMMAND test_capture_sharpen)
```

### Unit tests (no external files needed)

Use small synthetic images (64×64) for fast tests.

1. **TV disabled test:** `tv_lambda = 0` → output identical to current RL
   (exact float equality, bit-for-bit). This verifies the TV code path
   doesn't accidentally activate.

2. **TV smoothing test:** Create a 64×64 uniform image (value = 0.5 × wl)
   with additive Gaussian noise (sigma = 0.02 × wl). Run one RL iteration
   with `tv_lambda = 0.002 * wl`. Verify output variance < 80% of input
   variance (TV smoothed the noise).

3. **Edge preservation test:** Create a 64×64 sharp step edge (left = 0.2 × wl,
   right = 0.8 × wl, no blur, no noise). Run RL with TV (5 iterations,
   `tv_lambda = 0.002 * wl`). Verify the gradient at the edge pixel
   >= 90% of the original gradient.

4. **Anti-halo test:** Create a 64×64 sharp step edge, blur with known PSF
   (sigma = 1.0), add small noise (0.01 × wl). Run RL with and without TV
   (same iterations = 10, same sigma). Measure overshoot = max pixel value
   on bright side minus original bright value. Verify:
   - Without TV: measurable overshoot (> 0.01 × wl)
   - With TV: overshoot < 50% of no-TV overshoot

5. **Clamping preserved:** After running RL with TV, verify all output
   pixel values are in `[0, white_level]`.

6. **TV + blend mask test:** Run with both TV and blend mask enabled on
   a 64×64 image with a step edge + smooth region. Verify:
   - Smooth region variance < 90% of input smooth region variance
   - Edge pixel overshoot reduced by at least 25% vs TV-only (no mask)

### Integration tests (require `TEST_RAW_FILE`)

7. **Full pipeline:** Run on test RAW file:
   `./raw-mono <RAW> --capture-sharpen auto --tv-lambda 8 --output-jpeg -o test_tv.jpg`
   Verify output file is non-empty and all pixel values are in [0, 255].

8. **Comparison test:** Run same image with and without TV, produce
   side-by-side JPEGs for visual inspection:
   ```
   ./raw-mono <RAW> --capture-sharpen auto --output-jpeg -o test_no_tv.jpg
   ./raw-mono <RAW> --capture-sharpen auto --tv-lambda 8 --output-jpeg -o test_tv.jpg
   ```

## What NOT to Do

- Do NOT remove the existing RL code or the damping/blend mask features.
  TV is an additional option, not a replacement for the mask.
- Do NOT implement Chambolle projection first — start with the simple
  gradient descent step. It's adequate for capture sharpening and much
  easier to debug.
- Do NOT compute the TV gradient in-place — the gradient depends on
  neighbours, so a read-only copy is necessary.
- Do NOT auto-enable TV by default until tested on a variety of images.
  Default to `tv_lambda = 0` (disabled) and let users opt in.
- Do NOT use a very large `eps_tv` — it needs to be small (1e-8, defined
  as `constexpr float eps_tv = 1e-8f` in `capture_sharpen.cpp`) to
  preserve the L1 nature of TV. Too large → TV degenerates to L2
  (Tikhonov), which over-smooths edges.

## Codebase Context

Essential project context for implementing this task in a fresh
conversation without prior knowledge of the codebase.

### Core data type

```cpp
// include/raw_mono/bayer_to_mono.h
namespace raw_mono {
struct MonoImage {
    std::vector<float> data;   // [row * width + col], single channel
    int width  = 0;
    int height = 0;
    float white_level = 0.0f;  // max valid pixel value (e.g. ~4095 for 12-bit)
};
}
```

All capture sharpening operates on `MonoImage` — the output of
Bayer-to-mono fusion (stage 7). Pixel values are float32 in `[0, white_level]`.

### Existing capture sharpening

```cpp
// include/raw_mono/capture_sharpen.h
struct CaptureSharpParams {
    float sigma      = 0.5f;   // Gaussian PSF sigma (pixels)
    int   iterations = 5;      // RL iterations
    float damping    = 0.0f;   // 0 = full deconv, 1 = no change
    float convergence = 1e-3f; // relative change threshold for early exit
    bool  verbose     = false;
    bool  noise_mask      = true;
    float iso             = 0.0f;
    int   bits_per_sample = 12;
};
void capture_sharpen(MonoImage& img, const CaptureSharpParams& params = {});
```

The RL loop in `src/capture_sharpen.cpp` has four branches (convergence ×
mask). Each branch currently fuses the multiplicative update and clamping
into a single loop. See Item 2 for the restructuring needed.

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

None — pure arithmetic on the existing float buffers. No new libraries.
