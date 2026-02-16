# Task: Native Monochrome Demosaicing

A CFA-aware, edge-directed demosaicing algorithm that operates directly on the
Bayer mosaic to produce an optimal luminance image.  Takes the best ideas from
AMaZE (variance-based direction weighting, adaptive ratio/HA fallback, Nyquist
awareness) and RCD (ratio-corrected interpolation, clean multi-phase structure),
redesigned for monochrome-only output.

Replaces both the spatial-filter fusion approaches (adaptive, direct-notch) and
the AMaZE hybrid (which depends on LibRaw's demosaic).


## Motivation

### Why the current approaches fall short

**Spatial-filter fusion** (adaptive, direct-notch, residual wavelet): treats the
Bayer buffer as a grayscale image with a periodic artifact.  Applies isotropic
spatial filters (notch filter, wavelet decomposition) modulated by a colour-
strength alpha map.  The filters have no concept of edge direction — at a strong
diagonal edge, the notch filter blurs across the edge because it doesn't know
the edge is there.  At a colour boundary, the grid has spatial structure that
isn't purely periodic, and the notch can't fully remove it.

**AMaZE hybrid**: produces excellent results but depends on LibRaw's embedded
AMaZE demosaic, which we cannot control.  This creates problems with colour
filter application (our pipeline applies virtual colour filters before fusion,
but LibRaw applies its own WB internally), alignment verification, and the
overhead of running two complete processing pipelines.  It's a permanent
dependency on a third-party black box for our most critical stage.

### What a native demosaic buys us

1. **Edge-directed interpolation.** Estimates missing channel values along
   edges, not across them.  This is the core advantage of AMaZE/RCD over
   simpler methods, now applied to our monochrome pipeline.

2. **CFA-aware.** Explicitly models which pixel is R, G, or B.  Knows that the
   "grid artifact" is chrominance, not arbitrary noise.  Computes chrominance
   corrections in the colour-difference domain, where they vary smoothly and
   interpolate well.

3. **Full pipeline control.** No LibRaw demosaic dependency.  Our colour filter
   (stage 6), noise EQ (stage 5.5), and WB normalisation (stage 5) are
   properly applied before the algorithm runs.  No alignment issues.

4. **Monochrome-specific tradeoffs.** Standard demosaicing must reconstruct 3
   channels faithfully.  We only need their weighted average.  This means we
   can be more aggressive about preserving detail near Nyquist (chrominance
   errors produce only subtle luminance patterns, not ugly colour moiré) and
   less precise about chrominance recovery (just good enough to subtract).

5. **Noise-optimal channel weighting.** With our noise profiles, we can weight
   channels by reliability: green (denser, lower noise) gets more weight than
   WB-amplified R/B channels.

### The monochrome simplification

Standard demosaicing reconstructs R, G, B at every pixel.  We need only
luminance L = (R + G + B) / 3 (equal weights after normalisation, since stages
5-6 have already compensated for spectral sensitivity and applied the creative
colour filter).

Since R = G - dGR and B = G - dGB (where dGR = G-R, dGB = G-B are colour
differences), the luminance is:

```
L = G_est - w_R * dGR - w_B * dGB
```

With equal weights: w_R = w_B = 1/3.  With noise-optimal weights: w_R, w_B
proportional to 1/σ² of the respective channels.

We never need to reconstruct separate R, G, B images.  The entire algorithm
reduces to: (1) interpolate green to full resolution, (2) compute and
interpolate colour differences, (3) assemble luminance.


## Key Types and Utilities

Types used throughout (defined in existing headers):

- **`ProcessingBuffer`** (`include/raw_mono/pipeline.h`) — Bayer mosaic in
  float32 after stages 3–6.  Fields: `data` (float vector), `width`, `height`,
  `white_level`, CFA pattern info.  `cfa_color(row, col)` returns 0=R, 1=G,
  2=B, 3=G2.

- **`MonoImage`** (`include/raw_mono/bayer_to_mono.h`) — single-channel output:
  `data` (float vector), `width`, `height`, `white_level`.

- **`NoiseAwareParams`** (`include/raw_mono/bayer_to_mono.h`) — noise profile
  parameters for spatially-adaptive thresholds.

- **`NoiseCoeffs`** (`include/raw_mono/noise_profile.h`) — per-channel (a, b)
  Poisson-Gaussian model.  `variance(x) = a[ch] * x + b[ch]` where x is
  normalised signal.

Existing shared utilities (`src/wavelet_utils.h`):

- **`detail::compute_alpha_map(buf, alpha, lo, hi, eps, noise_aware)`** —
  per-pixel colour-strength [0,1] from 2x2 Bayer cells.  0 = neutral, 1 =
  coloured.  Reused in Phase 5.

- **`detail::smoothstep(lo, hi, x)`** — smooth interpolation for thresholds.

- **`detail::mirror(pos, size)`** — reflect position into [0, size-1] for
  boundary handling.


## Bayer Geometry Reference

Throughout this document, RGGB layout is assumed (the algorithm handles all
4 orientations via `cfa_color()`):

```
Col:   0    1    2    3    4    5    6    7
Row 0: R   Gr    R   Gr    R   Gr    R   Gr
Row 1: Gb   B   Gb    B   Gb    B   Gb    B
Row 2: R   Gr    R   Gr    R   Gr    R   Gr
Row 3: Gb   B   Gb    B   Gb    B   Gb    B
```

CFA colour mapping (from `cfa_color(row, col)`):
- **0 = R** (Red): even row, even col
- **1 = Gr** (Green on red row): even row, odd col
- **2 = B** (Blue): odd row, odd col
- **3 = Gb** (Green on blue row): odd row, even col
- **Green sites** = cfa_color returns 1 OR 3.  Both are green; the algorithm
  treats them identically for green channel operations.
- **R/B sites** = cfa_color returns 0 or 2 respectively.

Key spatial relationships:
- Same-channel (R-R, B-B): distance 2 in cardinal directions
- Same-channel (Gr-Gr, Gb-Gb): distance 2 in cardinal directions
- Cross-channel (R↔G, B↔G): distance 1 in cardinal directions
- R↔B: distance √2 (diagonal only)
- Green sampling density: 50% (quincunx/diamond pattern)
- R/B sampling density: 25% each (rectangular grid, spacing 2)


## Algorithm

### Design choices

- **Border = 5 pixels.**  Supports the full extent of AMaZE-style extended
  gradients (same-channel at distance 4), RCD-style oscillation energy kernels
  (reach 3 + aggregation), diagonal discrimination (3 diagonal steps), and
  Nyquist texture detection.  Favours maximum detail recovery over
  computational efficiency.  Border pixels fall back to direct readout.

- **Pass-based processing** (full-image per phase, not tiled).  Simpler to
  implement and reason about.  Working memory: ~6 full-image float buffers
  (~384 MB for 16MP).  Tile-based optimisation can be added later without
  changing the algorithm.

- **4-directional analysis** (H, V, D+, D−).  Not just H/V like basic RCD.
  Diagonal discrimination is essential for proper interpolation at 45° edges
  and for colour-difference interpolation at R↔B positions.

- **Full colour-difference interpolation** from all available neighbours with
  edge-directed weighting.  Not simplified to 1D.  Every interpolation case
  uses the full 2D neighbourhood of known values.

- **Noise-optimal luminance weighting** using existing noise profiles.
  Channels are weighted inversely by their noise variance when computing
  final luminance.

---

### Phase 1: Directional Analysis

Compute edge direction at every pixel.  Produces two direction maps:
- **VH_Dir**: cardinal direction weight [0,1].  0 = prefer vertical
  interpolation (vertical edge detected — horizontal is unreliable),
  1 = prefer horizontal (horizontal edge detected — vertical is unreliable).
- **PQ_Dir**: diagonal direction weight [0,1].  0 = prefer NW-SE (P)
  interpolation, 1 = prefer NE-SW (Q).

Both are used in later phases for edge-directed interpolation.

#### 1a. Cardinal direction discrimination (VH_Dir)

RCD-style extended high-pass oscillation energy.  The kernel
`[1, -3, -1, 6, -1, -3, 1]` acts as a band-pass tuned to distinguish Bayer
grid frequency from real edge structure:

```
H_osc(r,c) = SQR( cfa[r, c-3] - cfa[r, c-1] - cfa[r, c+1] + cfa[r, c+3]
                 - 3*(cfa[r, c-2] + cfa[r, c+2]) + 6*cfa[r, c] )

V_osc(r,c) = SQR( cfa[r-3, c] - cfa[r-1, c] - cfa[r+1, c] + cfa[r+3, c]
                 - 3*(cfa[r-2, c] + cfa[r+2, c]) + 6*cfa[r, c] )
```

Aggregate over 3 neighbouring rows/columns for robustness:

```
H_stat(r,c) = max(eps², H_osc[r-1,c] + H_osc[r,c] + H_osc[r+1,c])
V_stat(r,c) = max(eps², V_osc[r,c-1] + V_osc[r,c] + V_osc[r,c+1])

VH_Dir_raw(r,c) = V_stat / (V_stat + H_stat)
```

Refine with AMaZE-style neighbourhood comparison:

```
VH_central = VH_Dir_raw(r,c)
VH_neighbourhood = mean of VH_Dir_raw at 4 diagonal neighbours (r±1, c±1)

if |0.5 - VH_central| < |0.5 - VH_neighbourhood|:
    VH_Dir(r,c) = VH_neighbourhood   // central is indecisive, trust neighbourhood
else:
    VH_Dir(r,c) = VH_central         // central is decisive, keep it
```

The refinement helps near complex textures where the local estimate may be
noisy.  The more decisive estimate (further from 0.5) is preferred.

#### 1b. Diagonal direction discrimination (PQ_Dir)

Same approach along diagonal axes.  P = NW-SE, Q = NE-SW:

```
P_osc(r,c) = SQR( cfa[r-3, c-3] - cfa[r-1, c-1] - cfa[r+1, c+1] + cfa[r+3, c+3]
                 - 3*(cfa[r-2, c-2] + cfa[r+2, c+2]) + 6*cfa[r, c] )

Q_osc(r,c) = SQR( cfa[r-3, c+3] - cfa[r-1, c+1] - cfa[r+1, c-1] + cfa[r+3, c-3]
                 - 3*(cfa[r-2, c+2] + cfa[r+2, c-2]) + 6*cfa[r, c] )
```

Aggregate along the perpendicular diagonal for robustness:

```
P_stat(r,c) = max(eps², P_osc[r-1,c+1] + P_osc[r,c] + P_osc[r+1,c-1])
Q_stat(r,c) = max(eps², Q_osc[r-1,c-1] + Q_osc[r,c] + Q_osc[r+1,c+1])

PQ_Dir(r,c) = P_stat / (P_stat + Q_stat)
```

Refine with neighbourhood comparison (same logic as VH_Dir, but using the
4 cardinal neighbours (r±1, c) and (r, c±1) — the perpendicular directions
for diagonal discrimination):

```
PQ_central = PQ_Dir_raw(r,c)
PQ_neighbourhood = mean of PQ_Dir_raw at (r-1,c), (r+1,c), (r,c-1), (r,c+1)

if |0.5 - PQ_central| < |0.5 - PQ_neighbourhood|:
    PQ_Dir(r,c) = PQ_neighbourhood
else:
    PQ_Dir(r,c) = PQ_central
```

PQ_Dir is needed in Phase 3 (for diagonal colour-difference interpolation at
R and B sites, Cases 3 & 6).

#### Memory

Two full-image float buffers: VH_Dir, PQ_Dir.  Oscillation energy maps are
computed and consumed in-place during aggregation (no extra storage).

---

### Phase 2: Green Channel Interpolation

Estimate green at every R and B pixel position.  At green sites, G_est equals
the pixel value directly.  This is the most critical phase — the green estimate
carries the dominant luminance information.

#### 2a. Low-pass filter (LPF)

Compute a local intensity estimate at every pixel using a 3×3 weighted average
of raw CFA values:

```
LPF(r,c) = cfa[r,c]
          + 0.5  * (cfa[r-1,c] + cfa[r+1,c] + cfa[r,c-1] + cfa[r,c+1])
          + 0.25 * (cfa[r-1,c-1] + cfa[r-1,c+1] + cfa[r+1,c-1] + cfa[r+1,c+1])
```

Total weight = 4.0 (unnormalised).  Used as the denominator in ratio-corrected
interpolation.  The LPF smooths out the CFA modulation and provides a stable
local intensity reference.

#### 2b. Cardinal green estimates at R/B sites

At each R or B pixel (r,c), estimate green from the 4 cardinal green neighbours
at distance 1: N=(r-1,c), S=(r+1,c), E=(r,c+1), W=(r,c-1).

**RCD-style ratio correction** (the core formula):

```
N_est = cfa[r-1,c] * 2*LPF[r,c] / (LPF[r,c] + LPF[r-2,c] + eps)
S_est = cfa[r+1,c] * 2*LPF[r,c] / (LPF[r,c] + LPF[r+2,c] + eps)
E_est = cfa[r,c+1] * 2*LPF[r,c] / (LPF[r,c] + LPF[r,c+2] + eps)
W_est = cfa[r,c-1] * 2*LPF[r,c] / (LPF[r,c] + LPF[r,c-2] + eps)
```

The ratio `2*LPF_center / (LPF_center + LPF_neighbour)` is bounded in [0, 2]
and acts as a normalised gradient.  When centre and neighbour intensities are
equal, the ratio is 1.0 and the estimate equals the raw green neighbour.  When
they differ, the estimate is scaled proportionally.  This prevents overshooting
at hard edges (unlike additive HA correction, which adds a fixed offset
regardless of intensity).

**AMaZE-style fallback**: When the ratio deviates too far from unity, the
estimate becomes unreliable (near-zero denominators, extreme ratios).  Fall back
to Hamilton-Adams additive correction:

```
arthresh = 0.75

ratio_N = 2*LPF[r,c] / (LPF[r,c] + LPF[r-2,c] + eps)
if |1.0 - ratio_N| >= arthresh:
    N_est = cfa[r-1,c] + (cfa[r,c] - cfa[r-2,c]) / 2    // HA correction
```

Similarly for S, E, W.

**Extended cardinal gradients** for weighting opposing directions:

```
N_grad = eps + |cfa[r-1,c] - cfa[r+1,c]| + |cfa[r,c] - cfa[r-2,c]|
             + |cfa[r-1,c] - cfa[r-3,c]| + |cfa[r-2,c] - cfa[r-4,c]|
S_grad = eps + |cfa[r+1,c] - cfa[r-1,c]| + |cfa[r,c] - cfa[r+2,c]|
             + |cfa[r+1,c] - cfa[r+3,c]| + |cfa[r+2,c] - cfa[r+4,c]|
E_grad = eps + |cfa[r,c+1] - cfa[r,c-1]| + |cfa[r,c] - cfa[r,c+2]|
             + |cfa[r,c+1] - cfa[r,c+3]| + |cfa[r,c+2] - cfa[r,c+4]|
W_grad = eps + |cfa[r,c-1] - cfa[r,c+1]| + |cfa[r,c] - cfa[r,c-2]|
             + |cfa[r,c-1] - cfa[r,c-3]| + |cfa[r,c-2] - cfa[r,c-4]|
```

These reach to distance 4 (within border=5).  The direction with higher
gradient (more variation = less reliable) gets less weight:

```
V_est = (S_grad * N_est + N_grad * S_est) / (N_grad + S_grad)
H_est = (W_grad * E_est + E_grad * W_est) / (E_grad + W_grad)
```

#### 2c. Variance-based direction selection

Instead of blending V_est and H_est directly with VH_Dir, use AMaZE-style
**colour-difference variance** as a secondary discriminant.  This catches cases
where the oscillation energy (Phase 1) is ambiguous but the colour-difference
smoothness clearly favours one direction.

Compute colour differences of each directional estimate:

```
vcd(r,c) = V_est(r,c) - cfa[r,c]    // vertical colour difference
hcd(r,c) = H_est(r,c) - cfa[r,c]    // horizontal colour difference
```

Colour-difference variance (unnormalised, over 3 same-channel pixels at
distance 2 in the respective direction):

```
vcdvar = 3*(vcd[r-2,c]² + vcd[r,c]² + vcd[r+2,c]²)
       - (vcd[r-2,c] + vcd[r,c] + vcd[r+2,c])²

hcdvar = 3*(hcd[r,c-2]² + hcd[r,c]² + hcd[r,c+2]²)
       - (hcd[r,c-2] + hcd[r,c] + hcd[r,c+2])²
```

The direction with **lower** colour-difference variance is more reliable.
Normalised weight (high varwt = prefer horizontal, matching VH_Dir semantics):

```
varwt = vcdvar / (vcdvar + hcdvar + eps)
```

Select the more decisive metric (AMaZE's approach):

```
if |0.5 - VH_Dir(r,c)| > |0.5 - varwt|:
    hvwt = VH_Dir(r,c)     // oscillation energy is more decisive
else:
    hvwt = varwt            // variance is more decisive
```

Final green estimate (high hvwt = horizontal edge detected → prefer
horizontal interpolation):

```
G_est(r,c) = hvwt * H_est + (1 - hvwt) * V_est
```

Clamped to [0, white_level].

At green sites:

```
G_est(r,c) = cfa[r,c]    // known directly
```

At R/B sites within the border (r < BORDER or r >= H-BORDER, etc.), G_est
falls back to bilinear interpolation of the 4 cardinal green neighbours:

```
G_est(r,c) = (cfa[r-1,c] + cfa[r+1,c] + cfa[r,c-1] + cfa[r,c+1]) / 4
```

(with mirror boundary for the outermost rows/columns).  This ensures G_est
is defined everywhere, which Phase 3 and Phase 4 require.

#### Memory

One full-image float buffer: G_est.  LPF can be computed into a temp buffer
and discarded after this phase (or computed on-the-fly per-row if memory is a
concern).  Two full-image float buffers: vcd, hcd (colour differences of the
vertical and horizontal estimates).  These are needed in Phase 5 for Nyquist
detection (vcd[r,c] - hcd[r,c] disagreement).  If Phase 5 is disabled, they
can be computed as per-row temporaries.  When Phase 5 is enabled, they must be
retained as full-image buffers until Phase 5 completes.

---

### Phase 3: Colour Difference Computation and Interpolation

Compute the colour differences dGR = G-R and dGB = G-B at their respective
known positions, then interpolate to all positions using 2D edge-directed
weighting from all available neighbours.

#### 3a. Compute known colour differences

At R sites (even row, even col in RGGB):
```
dGR(r,c) = G_est(r,c) - cfa[r,c]
```

At B sites (odd row, odd col in RGGB):
```
dGB(r,c) = G_est(r,c) - cfa[r,c]
```

These are defined on regular grids with spacing 2 in both dimensions.  The dGR
grid and dGB grid are offset by (1,1) from each other.

#### 3b. Interpolation geometry

There are 6 interpolation cases.  For each, the known values in the
neighbourhood and their arrangement are listed.

**Cases 1 & 2: dGR at green sites** (and symmetrically, Cases 4 & 5 for dGB)

At a **Gr site** (even row, odd col), the nearest known dGR values are:

```
NW=(r-2,c-1)        NE=(r-2,c+1)           dist √5 ≈ 2.24

 W=(r,  c-1)  [TARGET]  E=(r,  c+1)         dist 1

SW=(r+2,c-1)        SE=(r+2,c+1)           dist √5 ≈ 2.24
```

Extended values for Laplacian correction:
- Horizontal: (r, c-3), (r, c+3)                    dist 3
- Upper: (r-4, c-1), (r-4, c+1)                     dist √17 ≈ 4.12
- Lower: (r+4, c-1), (r+4, c+1)                     dist √17 ≈ 4.12
- Diagonal-extended: (r-2, c-3), (r-2, c+3), etc.   dist √13 ≈ 3.61

At a **Gb site** (odd row, even col), the pattern is rotated 90°: the two
nearest known dGR values are at (r-1, c) and (r+1, c) (vertical, distance 1),
with 4 more at (r-1, c±2) and (r+1, c±2) (distance √5).

Cases 4 & 5 (dGB at green sites) are identical but the known values are on the
B grid instead of the R grid: at a Gr site, dGB is known vertically at distance
1; at a Gb site, dGB is known horizontally at distance 1.

**Cases 3 & 6: dGR at B sites and dGB at R sites** (the diagonal cases)

At a **B site** (odd row, odd col), the nearest known dGR values are at the
4 surrounding R sites:

```
NW=(r-1,c-1)        NE=(r-1,c+1)           dist √2 ≈ 1.41

        [TARGET]

SW=(r+1,c-1)        SE=(r+1,c+1)           dist √2 ≈ 1.41
```

Extended diagonal values: (r-3, c-3), (r-3, c+3), (r+3, c-3), (r+3, c+3) at
distance 3√2 ≈ 4.24.  Within border=5.

At an **R site** (even row, even col), interpolating dGB from the 4 surrounding
B sites has the same geometry.

#### 3c. Multi-directional gradient-weighted interpolation

All 6 cases use the same interpolation strategy: **multi-directional
inverse-gradient weighting from all available neighbours, with Laplacian
curvature correction from extended values.**

For each known value in the neighbourhood, compute a directional estimate of
the colour difference at the target and a gradient weight.  Directions that
cross a colour edge get high gradients → low weights → suppressed.  Directions
along the edge get low gradients → high weights → dominate.

**Cases 1 & 4 (Gr sites, 2 cardinal + 4 offset known values):**

```
// Horizontal directional estimates (from W and E, distance 1)
est_W = dGR_W + curvature correction from (r, c-3)
est_E = dGR_E + curvature correction from (r, c+3)

// Vertical-left directional estimate (from NW and SW, along left column)
est_VL = (dGR_NW + dGR_SW) / 2
       + curvature correction from (r-4,c-1), (r+4,c-1)

// Vertical-right directional estimate (from NE and SE, along right column)
est_VR = (dGR_NE + dGR_SE) / 2
       + curvature correction from (r-4,c+1), (r+4,c+1)

// Gradient weights (inverse gradient, prefer smooth directions)
wt_W  = 1 / (|dGR_W  - dGR_E|  + eps)
wt_E  = 1 / (|dGR_E  - dGR_W|  + eps)
wt_VL = 1 / (|dGR_NW - dGR_SW| + eps)
wt_VR = 1 / (|dGR_NE - dGR_SE| + eps)

dGR(r,c) = (wt_W * est_W + wt_E * est_E + wt_VL * est_VL + wt_VR * est_VR)
         / (wt_W + wt_E + wt_VL + wt_VR)
```

The curvature correction uses AMaZE-style overshooting correction from extended
neighbours.  For the horizontal estimates (nearest at distance 1, extended at
distance 3):

```
est_W = 1.125 * dGR_W - 0.125 * dGR(r, c-3)    // emphasise near, correct with far
est_E = 1.125 * dGR_E - 0.125 * dGR(r, c+3)
```

The coefficients 1.125 and -0.125 (sum = 1.0) provide a conservative curvature
correction from AMaZE.  Pure linear extrapolation from distances 1 and 3 to
distance 0 would give coefficients 1.5 / -0.5, but AMaZE uses a damped version
(25% of full extrapolation strength) to avoid overshooting at noise or texture.
The near value dominates; the far value provides a mild correction for curvature.

**Cases 2 & 5 (Gb sites):** identical structure, rotated 90°.  Two nearest
known values are vertical (distance 1), four offset values are at distance √5.

**Cases 3 & 6 (B and R sites, 4 diagonal known values):**

```
// P direction: NW-SE
// Nearest known at distance sqrt(2), extended at distance 3*sqrt(2).
// Same damped curvature correction as cardinal cases (25% of full extrapolation):
est_NW = 1.125 * dGR_NW - 0.125 * dGR(r-3, c-3)
est_SE = 1.125 * dGR_SE - 0.125 * dGR(r+3, c+3)
est_P = (est_NW + est_SE) / 2

// Q direction: NE-SW
est_NE = 1.125 * dGR_NE - 0.125 * dGR(r-3, c+3)
est_SW = 1.125 * dGR_SW - 0.125 * dGR(r+3, c-3)
est_Q = (est_NE + est_SW) / 2

// Gradient weights
wt_P = 1 / (|dGR_NW - dGR_SE| + eps)
wt_Q = 1 / (|dGR_NE - dGR_SW| + eps)

// Also incorporate PQ_Dir from Phase 1 as a prior:
// If PQ_Dir strongly favours one diagonal, boost that weight
wt_P *= (1 - PQ_Dir(r,c))    // PQ_Dir=0 → prefer P
wt_Q *= PQ_Dir(r,c)          // PQ_Dir=1 → prefer Q

dGR(r,c) = (wt_P * est_P + wt_Q * est_Q) / (wt_P + wt_Q)
```

#### 3d. Summary: interpolation patterns

| Case | Target  | Known values geometry          | Directions used       |
|------|---------|-------------------------------|-----------------------|
| 1    | Gr site | 2 horiz (d=1) + 4 offset (d=√5) | W, E, VL, VR        |
| 2    | Gb site | 2 vert (d=1) + 4 offset (d=√5)  | N, S, HL, HR        |
| 3    | B site  | 4 diagonal (d=√2)               | P (NW-SE), Q (NE-SW)|
| 4    | Gb site | 2 horiz (d=1) + 4 offset (d=√5) | W, E, VL, VR        |
| 5    | Gr site | 2 vert (d=1) + 4 offset (d=√5)  | N, S, HL, HR        |
| 6    | R site  | 4 diagonal (d=√2)               | P (NW-SE), Q (NE-SW)|

Cases 1/4 share a kernel (dGR/dGB at Gr/Gb with horizontal nearest).
Cases 2/5 share a kernel (dGR/dGB at Gb/Gr with vertical nearest).
Cases 3/6 share a kernel (dGR/dGB at B/R with diagonal nearest).

Three interpolation kernels total, each used twice.

#### Memory

Two full-image float buffers: dGR, dGB.  Computation proceeds in-place: first
fill known values (at R/B sites), then interpolate to the remaining positions.
The interpolation for each target pixel depends only on values at OTHER grid
positions (R/B sites) which are all already computed in step 3a, so there are
no ordering dependencies.

**Border handling:** Phase 3's extended values reach up to distance 4 from the
target (e.g., `(r-4, c-1)` for Cases 1/4), so the same BORDER=5 applies.
Within the border, fall back to simple bilinear interpolation of the nearest
known colour-difference values (same-channel at distance 2), or nearest-
neighbour for the outermost row/column.  The border fallback is low-quality
but only affects 5 pixels on each edge.

---

### Phase 4: Luminance Assembly

Combine green estimate and colour differences into the final luminance image.

#### 4a. Noise-optimal channel weights

From the noise profile, compute per-pixel luminance weights that favour
lower-noise channels:

The noise profile (`NoiseCoeffs`) provides per-channel (a, b) for the raw
sensor data before WB/filter gains.  Since our `ProcessingBuffer` has been
through WB normalisation (stage 5) and optional colour filter (stage 6), the
effective gain per channel is:

```
gain_ch = wb_gain[ch] * filter_weight[ch]    // from pipeline stages 5-6
```

To compute noise variance in ProcessingBuffer units, scale the profile:

```
σ²_ch(v) = gain_ch² * (a[ch] * (v / gain_ch) / white_level_raw + b[ch])
```

where `v / gain_ch` reverses the gain to get back to the raw signal level that
the noise profile expects, and `white_level_raw` is the pre-gain white level.

In practice, use the local pixel intensity as a proxy for signal level.  At
each pixel, use `G_est` (the green estimate) as the reference intensity for
all three channels — it's the best local luminance estimate available.

The noise profile expects a raw-domain normalised signal.  To convert from
ProcessingBuffer units back to raw-domain normalised units, divide by both
the per-channel gain and the raw white level:

```
// Raw-domain normalised signal (same for all channels as a proxy)
raw_norm = G_est(r,c) / (gain_G * white_level_raw)

// Noise variance in ProcessingBuffer units (scaled by gain²)
σ²_R = gain_R² * (a_R * raw_norm + b_R)
σ²_G = gain_G² * (a_G * raw_norm + b_G)
σ²_B = gain_B² * (a_B * raw_norm + b_B)

// Inverse-variance weights
w_R = (1/σ²_R) / (1/σ²_R + 1/σ²_G + 1/σ²_B)
w_G = (1/σ²_G) / (1/σ²_R + 1/σ²_G + 1/σ²_B)
w_B = (1/σ²_B) / (1/σ²_R + 1/σ²_G + 1/σ²_B)
```

The WB and filter gains are available from `ProcessingBuffer`'s pipeline
context (same values used by `compute_alpha_map()` for noise-aware thresholds
— see `src/wavelet_utils.cpp` for the gain-reversal pattern).

The luminance formula becomes:

```
L_corrected = G_est - w_R * dGR - w_B * dGB
```

For equal weights (no noise profile): w_R = w_B = 1/3.
For high ISO (noisy R/B): w_R, w_B → small, L → G_est.
For low ISO (clean data): w_R ≈ w_B ≈ 1/3, full correction.

The noise variance depends on local intensity, so w_R and w_B vary per-pixel.
In practice, the variation is smooth (intensity changes gradually), so this
doesn't introduce artifacts.

When no noise profile is available, fall back to equal weights.

#### 4b. Direct-readout preservation

For neutral subjects (dGR ≈ 0, dGB ≈ 0), the corrected luminance L_corrected
= G_est.  But G_est at R/B sites is an interpolated value — it has been
through Phase 2's directional filter.  For perfectly neutral data, the raw
sensor value at each pixel IS the exact luminance, and the interpolated green
is a (very good) approximation.

To preserve the direct-readout property at neutral pixels, blend between the
raw sensor value and the demosaiced luminance using the colour-strength alpha
map:

```
alpha(r,c) = colour_strength from compute_alpha_map()

L(r,c) = (1 - alpha) * cfa[r,c]                         // direct readout
        +      alpha  * (G_est - w_R * dGR - w_B * dGB) // demosaiced luminance
```

For neutral (alpha ≈ 0): L = cfa[r,c] — raw sensor measurement, full sensor
resolution, zero interpolation, zero filtering.

For coloured (alpha ≈ 1): L = demosaiced luminance — full edge-directed
chrominance correction.

The smoothstep transition (same as existing pipeline) provides a gradual blend.
This is conceptually identical to the current adaptive fusion's alpha-modulated
blending, but the "coloured area" path is now an explicit chrominance estimate
computed from edge-directed interpolation, not an isotropic spatial filter.

#### 4c. Final assembly

```
for each pixel (r,c):
    alpha = alpha_map[r, c]
    L_direct = cfa[r, c]
    L_demosaic = G_est[r, c] - w_R(r,c) * dGR[r, c] - w_B(r,c) * dGB[r, c]

    L = (1 - alpha) * L_direct + alpha * L_demosaic
    output[r, c] = clamp(L, 0, white_level)
```

#### Memory

Output MonoImage (1 buffer).  Intermediate buffers (G_est, dGR, dGB, alpha_map)
can be freed after this phase.

---

### Phase 5 (optional): Nyquist Texture Refinement

Near the Nyquist frequency of the CFA pattern, the luminance signal and
chrominance modulation overlap in frequency space.  Phase 2's green
interpolation becomes unreliable, and the colour-difference estimates in
Phase 3 become noisy.  This phase detects Nyquist-frequency texture and
adjusts the luminance estimate to preserve detail.

#### 5a. Nyquist detection (AMaZE-style)

Compute the difference between the vertical and horizontal colour-difference
estimates from Phase 2c:

```
cddiff_sq(r,c) = (vcd[r,c] - hcd[r,c])²
```

Where vcd and hcd are the colour differences of the V and H green estimates
(saved from Phase 2c).  Large cddiff_sq indicates the two directional
estimates disagree — a signature of Nyquist-frequency content.

Gaussian-weighted sum over a local neighbourhood:

```
nyq_energy = gaussian_weighted_sum(cddiff_sq, neighbourhood)
```

Compare against a threshold derived from local gradient energy:

```
nyq_threshold = k * gaussian_weighted_sum(gradient_energy, neighbourhood)

if nyq_energy > nyq_threshold:
    nyquist[r,c] = 1    // Nyquist texture detected
```

Morphological cleanup: if fewer than 4 of 9 neighbours are Nyquist, clear the
flag; if more than 4, set it.

#### 5b. Nyquist luminance adjustment

At Nyquist-flagged pixels, the chrominance correction is unreliable.  Reduce
the correction strength:

```
if nyquist[r,c]:
    alpha_effective = alpha * nyquist_reduction    // e.g. nyquist_reduction = 0.3
```

This preserves more of the raw pixel value (and its fine texture detail) at
the cost of potentially retaining a small chrominance grid pattern.  For
monochrome output, this is the right tradeoff — a subtle grid is far less
objectionable than smeared texture.

#### 5c. Monochrome-specific Nyquist tradeoff

Standard demosaicing must suppress chrominance at Nyquist aggressively because
leakage produces visible colour moiré.  In monochrome, chrominance leakage
produces only a subtle luminance pattern.  Our algorithm can therefore be more
permissive at Nyquist:

- Default `nyquist_reduction = 0.3` (reduce correction to 30%, keep 70% of
  raw detail).  Standard demosaicing would use 0.0 (drop the correction
  entirely).

- This parameter is tunable per image/ISO.  At high ISO, noise dominates the
  Nyquist band and the correction should be reduced further.  At low ISO, the
  Nyquist band contains real detail worth preserving.

This phase is optional for the initial implementation.  It's a refinement that
matters most for images with fine repetitive textures (fabric, brick, foliage).


## Parameters

```cpp
struct NativeDemosaicParams {
    // Phase 1: directional analysis
    float eps               = 1e-6f;   // numerical stability

    // Phase 2: green interpolation
    float arthresh          = 0.75f;   // ratio threshold for HA fallback

    // Phase 3: colour difference interpolation
    // (no tunable parameters — geometry-driven)

    // Phase 4: luminance assembly
    float lo_threshold      = 0.05f;   // alpha map: neutral below this
    float hi_threshold      = 0.20f;   // alpha map: fully coloured above this
    const NoiseAwareParams* noise_aware = nullptr;  // noise-adaptive alpha + weights

    // Phase 5: Nyquist refinement (optional)
    bool  nyquist_refine    = false;   // enable Nyquist texture handling
    float nyquist_reduction = 0.3f;    // correction reduction at Nyquist pixels
};
```

### CLI options

```
--fusion native               Select native mono demosaic
--fusion-lo <f>               Alpha map neutral threshold (default 0.05)
--fusion-hi <f>               Alpha map coloured threshold (default 0.20)
--noise-sigma <f>             Noise threshold factor (default 3.0)
--noise-profile <path>        Noise profile for noise-aware thresholds & weights
--nyquist-refine              Enable Nyquist texture handling
--nyquist-reduction <f>       Correction strength at Nyquist pixels (default 0.3)
```


## Implementation Plan

### Files to create

1. **`include/raw_mono/native_demosaic.h`** — `NativeDemosaicParams` struct,
   `bayer_to_mono_native()` declaration.

2. **`src/native_demosaic.cpp`** — implementation.  Uses existing utilities
   from `src/wavelet_utils.h` (`compute_alpha_map`, `mirror`, `smoothstep`).
   All new interpolation logic is self-contained.

3. **`test/test_native_demosaic.cpp`** — unit tests.

### Files to modify

1. **`src/main.cpp`** — add `native` to `FusionMode` enum and CLI parser.
   Wire up as a Stage 7 alternative.

2. **`CMakeLists.txt`** — add new source files and test target.

### Pseudocode

```cpp
MonoImage bayer_to_mono_native(const ProcessingBuffer& buf,
                                const NativeDemosaicParams& params)
{
    const int W = buf.width, H = buf.height;
    const size_t N = (size_t)W * H;
    constexpr int BORDER = 5;

    // ─── Phase 1: Directional Analysis ───────────────────────

    std::vector<float> VH_Dir(N, 0.5f);
    std::vector<float> PQ_Dir(N, 0.5f);

    for (int r = BORDER; r < H - BORDER; ++r) {
        for (int c = BORDER; c < W - BORDER; ++c) {
            // 1a: Cardinal oscillation energy
            float h_osc = sqr(cfa[r,c-3] - cfa[r,c-1] - cfa[r,c+1] + cfa[r,c+3]
                             - 3*(cfa[r,c-2] + cfa[r,c+2]) + 6*cfa[r,c]);
            float v_osc = sqr(cfa[r-3,c] - cfa[r-1,c] - cfa[r+1,c] + cfa[r+3,c]
                             - 3*(cfa[r-2,c] + cfa[r+2,c]) + 6*cfa[r,c]);
            // aggregate and normalise → VH_Dir_raw

            // 1b: Diagonal oscillation energy
            float p_osc = sqr(cfa[r-3,c-3] - cfa[r-1,c-1] - cfa[r+1,c+1] + cfa[r+3,c+3]
                             - 3*(cfa[r-2,c-2] + cfa[r+2,c+2]) + 6*cfa[r,c]);
            float q_osc = sqr(cfa[r-3,c+3] - cfa[r-1,c+1] - cfa[r+1,c-1] + cfa[r+3,c-3]
                             - 3*(cfa[r-2,c+2] + cfa[r+2,c-2]) + 6*cfa[r,c]);
            // aggregate and normalise → PQ_Dir_raw
        }
    }
    // Neighbourhood refinement pass for VH_Dir and PQ_Dir

    // ─── Phase 2: Green Channel Interpolation ────────────────

    std::vector<float> G_est(N);
    // Copy green sites directly: G_est[i] = cfa[i]
    // Border R/B sites: bilinear of 4 cardinal green neighbours
    // Interior R/B sites: LPF → ratio-corrected cardinal estimates → gradient
    // weighting → variance-based direction selection → G_est

    // vcd, hcd retained from Phase 2 if Phase 5 (Nyquist) is enabled
    // std::vector<float> vcd(N), hcd(N);  // V_est - cfa, H_est - cfa

    // ─── Phase 3: Colour Differences ─────────────────────────

    std::vector<float> dGR(N, 0.0f);
    std::vector<float> dGB(N, 0.0f);

    // 3a: Compute known values
    for each R site: dGR[i] = G_est[i] - cfa[i];
    for each B site: dGB[i] = G_est[i] - cfa[i];

    // 3b-3c: Interpolate dGR to non-R sites (cases 1, 2, 3)
    //         Interpolate dGB to non-B sites (cases 4, 5, 6)
    // Each case: multi-directional gradient-weighted interpolation

    // ─── Phase 4: Luminance Assembly ─────────────────────────

    std::vector<float> alpha(N);
    detail::compute_alpha_map(buf, alpha.data(), ...);

    // Noise-optimal weights (per-pixel or per-cell)
    // w_R, w_B from noise profile, or 1/3 if no profile

    MonoImage out;
    out.width = W; out.height = H; out.white_level = buf.white_level;
    out.data.resize(N);

    for (size_t i = 0; i < N; ++i) {
        float L_direct = buf.data[i];
        float L_demosaic = G_est[i] - w_R * dGR[i] - w_B * dGB[i];
        float L = (1 - alpha[i]) * L_direct + alpha[i] * L_demosaic;
        out.data[i] = clamp(L, 0, buf.white_level);
    }

    return out;
}
```

### Working memory budget

| Buffer        | Size (16MP) | Lifetime                           |
|---------------|-------------|------------------------------------|
| VH_Dir        | 64 MB       | Phase 1 → Phase 2                  |
| PQ_Dir        | 64 MB       | Phase 1 → Phase 3                  |
| LPF           | 64 MB       | Phase 2 only (can free after)      |
| G_est         | 64 MB       | Phase 2 → Phase 4                  |
| vcd           | 64 MB       | Phase 2 → Phase 5 (if enabled)     |
| hcd           | 64 MB       | Phase 2 → Phase 5 (if enabled)     |
| dGR           | 64 MB       | Phase 3 → Phase 4                  |
| dGB           | 64 MB       | Phase 3 → Phase 4                  |
| alpha_map     | 64 MB       | Phase 4 only                       |
| output        | 64 MB       | Phase 4 → return                   |
| **Peak**      | **~640 MB** | During Phase 3-4 (Phase 5 enabled) |

With careful buffer reuse (VH_Dir freed after Phase 2, LPF freed after Phase
2) and Phase 5 disabled (vcd/hcd as per-row temps), peak drops to ~384 MB.
With Phase 5 enabled, peak is ~512 MB after freeing VH_Dir and LPF.
Acceptable for desktop use.


## Evaluation

### Metrics

All from `compare_images.py`:

- **cb/hf** (checkerboard / high-frequency ratio): target ≤ 0.01.  The native
  demosaic should achieve near-zero because chrominance is explicitly estimated
  and subtracted, not filtered.
- **p99 sharpness**: target > 85 (current adaptive: 69.9, AMaZE hybrid: ~75).
- **hf_rms_edges**: target > 9.0 (current: 6.98).  Edge detail preserved by
  directional interpolation.
- **MF%**: target > 3.0 (current: 1.88).
- **hf_rms_flat**: target < 5.0 (current: 3.97).  Should not amplify noise.

### Comparison images

```bash
# Current best fusion methods
./build/raw-mono --jpeg --fusion adaptive -o /tmp/out_adaptive.jpg input.ORF
./build/raw-mono --jpeg --fusion direct-notch -o /tmp/out_notch.jpg input.ORF
./build/raw-mono --jpeg --fusion amaze-hybrid -o /tmp/out_hybrid.jpg input.ORF

# New native demosaic
./build/raw-mono --jpeg --fusion native -o /tmp/out_native.jpg input.ORF

# Compare all
python3 compare_images.py /tmp/out_adaptive.jpg /tmp/out_notch.jpg \
    /tmp/out_hybrid.jpg /tmp/out_native.jpg
```

### Visual inspection

1. **Coloured areas** (e.g. red "SALE" sign in test image): should show zero
   grid pattern — chrominance explicitly subtracted.
2. **Textured neutral areas** (building facade): should match or exceed AMaZE
   hybrid sharpness.
3. **Diagonal edges**: should be clean (no zipper artifacts) — the 4-direction
   analysis and diagonal discrimination handle this.
4. **Colour boundaries**: transitions between different-coloured objects should
   be smooth — edge-directed colour-difference interpolation follows the edge.
5. **Fine textures at Nyquist** (if Phase 5 enabled): fabric, brickwork should
   retain texture without visible grid.


## Incremental Implementation Strategy

Phase 2 is the most complex and most impactful.  The following order allows
testing at each step:

1. **Phase 1 + Phase 2 only, simple luminance.**  Implement directional
   analysis and green interpolation.  Output L = G_est at all pixels (ignore
   R/B contribution entirely).  This is a "green-only luminance" that already
   captures 50% of sensor data at green sites and interpolated green at R/B
   sites.  Compare against direct readout to verify direction-dependent
   behaviour.

2. **Add Phase 3 + Phase 4 with equal weights.**  Implement colour-difference
   interpolation and luminance assembly with w_R = w_B = 1/3 and alpha
   blending.  This is the full algorithm without noise optimisation.

3. **Add noise-optimal weighting.**  Integrate noise profile for per-pixel
   w_R, w_B computation.  Compare low-ISO and high-ISO results against
   step 2.

4. **Add Phase 5 (Nyquist refinement).**  Implement detection and correction
   reduction.  Compare on textured test images.

5. **Tune parameters.**  Optimise arthresh, alpha thresholds, nyquist
   parameters against the test image suite.


## References

### Algorithms

- Hamilton, Adams: "Adaptive Color Plane Interpolation in Single Sensor Color
  Electronic Camera" (US Patent 5,629,734, 1997).  Foundation for gradient-
  corrected directional interpolation.

- Martinec: AMaZE (Aliasing Minimization and Zipper Elimination, 2010).
  Variance-based direction selection, adaptive ratio/HA fallback, Nyquist
  texture detection.  Implemented in RawTherapee.

- Sanz Rodriguez: RCD (Ratio Corrected Demosaicing, 2017).  Ratio-based
  correction in LPF domain, extended high-pass direction discrimination.
  https://github.com/LuisSR/RCD-Demosaicing

- Alleysson, Susstrunk, Herault: "Linear demosaicing inspired by the human
  visual system" (IEEE TIP 2005).  Frequency-domain CFA model:
  CFA(x,y) = L(x,y) + chrominance carriers at (π,0), (0,π), (π,π).

- Zhang, Wu: "Color Demosaicking via Directional LMMSE Estimation" (IEEE TIP
  2005).  LMMSE-optimal direction fusion weights.

### Implementations

- RawTherapee AMaZE: `rtengine/amaze_demosaic_RT.cc`
- RawTherapee RCD: `rtengine/rcd_demosaic.cc`
- LibRaw AMaZE: `LibRaw-demosaic-pack-GPL3/amaze_demosaic_RT.cc`
- darktable RCD: `src/iop/demosaic/rcd.c`

### Internal

- `doc/TASK_ADVANCED_FUSION.md` — prior fusion approaches (guided filter,
  residual correction, notch filter, LMMSE, green detail injection).
- `doc/TASK_AMAZE_HYBRID_FUSION.md` — AMaZE hybrid approach and its
  limitations.
- `doc/TASK_DIRECT_NOTCH_FUSION.md` — direct-source notch fusion.
