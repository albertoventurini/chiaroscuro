# Task: Noise-Variance-Weighted Bayer-to-Mono Fusion

## Goal

Modify the adaptive fusion (Stage 7 Level 2) so that when computing the
cross-channel average, each neighbour pixel is weighted by the inverse of its
noise variance. Noisier channels (typically red and blue after WB amplification)
contribute less; cleaner channels (typically green) contribute more. This
improves output SNR, especially at high ISO.

## Background

The current adaptive fusion in `bayer_to_mono_adaptive()` computes `cross_avg`
as an edge-directed average of 4 cross-channel neighbours at distance 1:

```
cross_H = 0.5 * (left + right)       // horizontal pair
cross_V = 0.5 * (above + below)      // vertical pair
cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV)
```

where `wH`, `wV` are inverse-gradient weights for edge direction. The 4
neighbours are always cross-channel (different CFA colour than the centre
pixel), but their channel identity is never considered — a noisy red neighbour
contributes equally to a clean green neighbour.

The noise profile infrastructure already exists: `NoiseAwareParams` carries
per-channel Poisson-Gaussian coefficients (`a[3]`, `b[3]`) and effective gains
(`eff_gain[4]`). This data is currently used only for computing noise-aware
thresholds (deciding blend *strength*). This task extends it to influence blend
*weighting*.

## Algorithm

### Current code (bayer_to_mono.cpp, lines 239-248)

```cpp
float cx_left  = buf.data[r * width + (c - 1)];
float cx_right = buf.data[r * width + (c + 1)];
float cx_above = buf.data[(r - 1) * width + c];
float cx_below = buf.data[(r + 1) * width + c];

float cross_H = 0.5f * (cx_left + cx_right);
float cross_V = 0.5f * (cx_above + cx_below);

float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);
```

### Modified algorithm

When `params.noise_aware` is non-null, replace the simple 0.5 average within
each directional pair with a noise-variance-weighted average. Each of the 4
neighbours has a CFA channel, and we can compute its noise variance from the
Poisson-Gaussian model.

```
For each cross-channel neighbour at position (nr, nc):
    ch = buf.cfa_color(nr, nc)            // CFA channel index (0-3)
    rgb = (ch == 3) ? 1 : ch              // map G2→G for noise coeffs
    g = na.eff_gain[ch]                   // combined WB + filter gain
    x_norm = pixel_value / (wl * g + eps) // normalise to [0,1] raw domain
    var = a[rgb] * x_norm + b[rgb]        // noise variance in normalised domain
    var_buf = var * (wl * g)²             // variance in buffer domain
    inv_var = 1.0 / (var_buf + eps)       // inverse variance = weight
```

Then the directional averages become weighted:

```
// Horizontal pair
inv_var_left  = compute_inv_var(cx_left,  buf.cfa_color(r, c-1))
inv_var_right = compute_inv_var(cx_right, buf.cfa_color(r, c+1))
cross_H = (inv_var_left * cx_left + inv_var_right * cx_right)
         / (inv_var_left + inv_var_right)

// Vertical pair
inv_var_above = compute_inv_var(cx_above, buf.cfa_color(r-1, c))
inv_var_below = compute_inv_var(cx_below, buf.cfa_color(r+1, c))
cross_V = (inv_var_above * cx_above + inv_var_below * cx_below)
         / (inv_var_above + inv_var_below)

// Edge-directed combination (unchanged)
cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV)
```

When `params.noise_aware` is null (no noise profile), the code path is
unchanged — the simple 0.5 average is used as before.

### Also weight the centre pixel in the final blend

The final blend is currently:

```cpp
output = (1 - blend) * val_c + blend * cross_avg;
```

The centre pixel (`val_c`) also has a noise variance. When noise weighting is
active, modulate the blend to account for the centre pixel's noise relative to
the cross-channel average's noise. Specifically, compute:

```
var_centre = compute_var(val_c, buf.cfa_color(r, c))
var_cross  = effective variance of cross_avg (from the weighted combination)
noise_ratio = var_centre / (var_cross + eps)
```

If the centre is noisier than the cross average (`noise_ratio > 1`), increase
the effective blend slightly. If cleaner, decrease it. A simple approach:

```
noise_blend_boost = clamp((noise_ratio - 1.0) * 0.5, -0.2, 0.2)
blend = clamp(blend + noise_blend_boost, 0.0, 1.0)
```

**However**, this part is optional and more speculative. Start with just the
cross-channel weighting (within the `cross_H` / `cross_V` computation). The
centre-pixel modulation can be added later if testing shows benefit.

## Files to Modify

### 1. `src/bayer_to_mono.cpp` — Core change

**Add a helper function** (file-local, before `bayer_to_mono_adaptive`):

```cpp
// Compute inverse noise variance for a pixel in buffer domain.
// Returns 1.0 when noise_aware is null (uniform weighting).
static inline float inv_noise_var(float pixel_val, int cfa_ch,
                                  const NoiseAwareParams& na, float eps)
{
    int rgb = (cfa_ch == 3) ? 1 : cfa_ch;
    float g = na.eff_gain[cfa_ch];
    float wl = na.raw_white_level;
    float x_norm = pixel_val / (wl * g + eps);
    x_norm = std::clamp(x_norm, 0.0f, 1.0f);
    float var_raw = static_cast<float>(na.coeffs.a[rgb] * x_norm + na.coeffs.b[rgb]);
    if (var_raw < 1e-12f) var_raw = 1e-12f;
    float scale = wl * g;
    float var_buf = var_raw * scale * scale;
    return 1.0f / (var_buf + eps);
}
```

**Modify the cross-channel averaging** (around lines 239-248). The change is
inside the existing `if (blend >= 0.001f)` block. Replace the simple 0.5
averages with noise-weighted averages when `params.noise_aware` is non-null:

```cpp
float cx_left  = buf.data[r * width + (c - 1)];
float cx_right = buf.data[r * width + (c + 1)];
float cx_above = buf.data[(r - 1) * width + c];
float cx_below = buf.data[(r + 1) * width + c];

float cross_H, cross_V;
if (params.noise_aware) {
    const auto& na = *params.noise_aware;
    float ivL = inv_noise_var(cx_left,  buf.cfa_color(r, c - 1), na, eps);
    float ivR = inv_noise_var(cx_right, buf.cfa_color(r, c + 1), na, eps);
    float ivA = inv_noise_var(cx_above, buf.cfa_color(r - 1, c), na, eps);
    float ivB = inv_noise_var(cx_below, buf.cfa_color(r + 1, c), na, eps);
    cross_H = (ivL * cx_left + ivR * cx_right) / (ivL + ivR);
    cross_V = (ivA * cx_above + ivB * cx_below) / (ivA + ivB);
} else {
    cross_H = 0.5f * (cx_left + cx_right);
    cross_V = 0.5f * (cx_above + cx_below);
}

float cross_avg = (wH * cross_H + wV * cross_V) / (wH + wV);
```

### 2. No other files need changes

The `NoiseAwareParams` struct already carries everything needed (`coeffs`,
`eff_gain`, `raw_white_level`). The pipeline in `main.cpp` already builds and
passes `NoiseAwareParams` to `AdaptiveFusionParams`. No CLI changes, no struct
changes, no new parameters.

### 3. `test/test_pipeline.cpp` — Unit tests

Add tests to the existing file:

- **test_adaptive_fusion_noise_weighted_uniform**: Build a synthetic 8×8 Bayer
  image where all channels have the same signal level. Set noise coefficients
  so R has 4× the variance of G (e.g. `a={0.04, 0.01, 0.04}`, `b` similar).
  Run adaptive fusion with a coloured-enough region to trigger blending. Verify
  that the output differs from a non-noise-aware run — specifically, the
  cross-channel average should lean toward the lower-noise channel.

- **test_adaptive_fusion_noise_weighted_no_profile**: Verify that when
  `noise_aware` is null, the output is identical to the current behaviour
  (regression test).

- **test_inv_noise_var_helper**: Test the helper function directly. Given known
  coefficients and gains, verify the inverse variance computation produces
  expected values. Test edge cases: very dark pixels (var ≈ b), very bright
  pixels (var ≈ a*x + b), G2 channel mapping.

## Performance Consideration

The `inv_noise_var` helper adds 4 evaluations per pixel (one per cross-channel
neighbour) in the coloured path. Each evaluation is ~10 FLOPs (a divide, a
clamp, a multiply-add, an inverse). On a 20 MP image this adds ~80M FLOPs in
the worst case (all pixels coloured). This is negligible — the existing loop is
already memory-bandwidth-limited, and the extra arithmetic fits in the ALU
budget. `buf.cfa_color()` is a bit-shift operation (no branch, no lookup).

## Acceptance Criteria

1. When a noise profile is available, high-ISO images should show measurably
   lower noise in the mono output compared to before (test with a real high-ISO
   RAW file).
2. When no noise profile is available (`--no-noise-profile`), output is
   bit-identical to before (the simple 0.5 average path is unchanged).
3. Low-ISO images (where channel noise is similar) should show negligible
   difference — the weights degenerate toward 0.5 when variances are equal.
4. All existing tests pass.
5. New unit tests pass.
6. Build: `cmake -B build && cmake --build build && ctest --test-dir build`.

## What NOT to Do

- Do NOT add new CLI parameters for this. It activates automatically when a
  noise profile is available (same trigger as noise-aware thresholds).
- Do NOT modify the edge-direction weighting (`wH`, `wV`). Those are spatial
  weights derived from same-channel gradients — they remain unchanged.
- Do NOT weight the centre pixel's contribution in the `(1-blend)*val_c` term
  for the initial implementation. That's a separate enhancement to consider
  after testing.
- Do NOT change `NoiseAwareParams` or `AdaptiveFusionParams` structs — they
  already carry all needed data.
- Do NOT change how the noise-aware thresholds are computed (lines 151-214 in
  bayer_to_mono.cpp). That logic is orthogonal to this change.

## Key Data Structures Reference

```cpp
// include/raw_mono/bayer_to_mono.h
struct NoiseAwareParams {
    NoiseCoeffs coeffs;              // from match_noise_profile()
    float raw_white_level = 0.0f;    // buf.white_level BEFORE WB/filter gains
    float eff_gain[4] = {1,1,1,1};   // wb_gain[ch] * filter_weight[ch]
    float sigma_factor = 3.0f;       // threshold = sigma_factor * noise_sigma
};

// include/raw_mono/noise_profile.h
struct NoiseCoeffs {
    std::array<double, 3> a = {};    // shot noise per R/G/B
    std::array<double, 3> b = {};    // read noise per R/G/B
};
// Model: variance(x) = a[ch] * x + b[ch], x normalised to [0,1]

// include/raw_mono/pipeline.h
struct ProcessingBuffer {
    std::vector<float> data;
    int width, height;
    unsigned filters;
    int top_margin, left_margin;
    float white_level;
    int cfa_color(int row, int col) const;  // bit-shift from filters
};
```
