# Task: Improve Native Demosaic Quality

## Goal

Close the quality gap between `--fusion native` and `--fusion libraw`, then
surpass it. Two complementary strategies:

1. **Spectral crosstalk correction** — correct each CFA pixel for light leaking
   through from other wavelengths before demosaicing begins
2. **Parameter optimisation** — expose tunable parameters and use Bayesian
   optimisation (Optuna) to find optimal settings

This is a multi-session effort:
- **Phase A** (first session): Parts 1-2 (diagnostic + crosstalk correction)
- **Phase B** (future session): Parts 3-4 (new parameters + optimisation)

---

## Phase A: Diagnostics + Crosstalk Correction

### Part 1: Diagnostic Comparison

**Goal:** Quantify the quality gap between native and libraw across diverse images.

#### 1.1 Diagnostic script `scripts/compare_fusion_modes.sh`

- Iterates over all RAW files in `/home/alberto/Pictures/raw-monochrome/` (*.ORF, *.CR2)
- For each file, runs `native` and `libraw` fusion modes producing JPEG outputs
- Runs `scripts/compare_images.py` on the 2 JPEG outputs per file
- Accepts optional `--crop x,y,w,h` to focus on a specific region
- Collects results into a summary table

**Test RAW files** (2 cameras, diverse scenes):
- `IMG_0277.CR2`, `IMG_0309.CR2`, `IMG_0934.CR2`, `IMG_0935.CR2`, `IMG_0936.CR2` (Canon)
- `P1310272.ORF`, `P1310287.ORF`, `P1310292.ORF`, `P3150359.ORF`, `P5250643.ORF` (Olympus)

#### 1.2 Add `--json` flag to `compare_images.py`

- Machine-readable JSON output (one object with all metrics)
- Needed for the optimisation script (Part 4)
- Keep existing ASCII table as default

---

### Part 2: Spectral Crosstalk Correction

**Goal:** Correct CFA pixel values for spectral leakage before demosaicing,
reducing CFA-correlated luminance inconsistencies (grid artifacts), especially
in coloured areas.

#### 2.0 Physics and Rationale

A Bayer CFA filter is NOT a perfect bandpass. A typical green filter transmits:
- ~85-95% of green wavelengths (500-570nm)
- ~5-15% of red wavelengths (600-700nm) — spectral crosstalk
- ~5-15% of blue wavelengths (400-500nm) — spectral crosstalk

So the actual measurement at a green site is:
```
G_measured ≈ 0.85·G_scene + 0.08·R_scene + 0.07·B_scene
```
(approximate — varies by sensor)

The current code assumes `G_est = G_measured` at green sites, treating the
measured value as pure green. This introduces a CFA-correlated luminance error:

**Phase 4 luminance assembly** computes `L = 0.2126·R + 0.7152·G + 0.0722·B`.
If G already contains ~8% R leakage, the effective R contribution at a green
site becomes `0.7152 × 0.08 + 0.2126 = 0.270` instead of `0.2126`. The
effective luminance weights differ between G sites and R/B sites, creating a
subtle CFA grid pattern — exactly the kind of residual grid artifact we're
trying to eliminate.

**Why coloured areas matter most:** After channel normalisation (Stage 5),
neutral grey gives equal values across R, G, B. So in a neutral area, the
crosstalk is invisible — all channels read the same, and a few percent of
"wrong colour" leaking through makes no difference. But in a **coloured**
area — say a red subject — the R neighbours are high, B neighbours are low,
and the G pixel has red light leaking through its filter that inflates
G_measured. That inflation creates the inconsistency between G-site and
R/B-site luminance estimates.

Coloured areas are **exactly** where CFA grid artifacts are worst. So the
correction has its strongest effect precisely where it's most needed.

**Relationship to existing approaches:**
- This is NOT the same as camera-specific luminance weights (using the Y row
  of cam_to_xyz). That approach adjusts weights globally. This approach
  corrects each pixel locally based on its neighbours' spectral content.
- The two approaches are complementary: crosstalk correction makes pixels more
  spectrally pure, so any luminance formula works more accurately afterward.

#### 2.1 Derive crosstalk coefficients from `cam_xyz`

The `cam_xyz[4][3]` matrix (XYZ→Camera, same as DNG ColorMatrix) encodes the
spectral relationship between camera channels and CIE XYZ. Its inverse gives
us how camera channels map to colour coordinates; normalising rows reveals how
much "wrong" light each filter passes relative to its "right" light.

```
cam_xyz_3x3 = cam_xyz[0..2][0..2]   (drop G2 row — same spectral response as G1)
cam_to_xyz = inverse(cam_xyz_3x3)    (reuse invert3x3, moved to math_utils.h)
```

Normalise each row of `cam_to_xyz` so it sums to 1.0. The off-diagonal
elements approximate the crosstalk coefficients:

```cpp
struct CrosstalkCoeffs {
    float mix[3][3];  // mix[i][j] = fraction of channel j leaking into channel i
                      // Diagonal elements ≈ 0.85-0.95 (self-transmission)
                      // Off-diagonal ≈ 0.03-0.10 (crosstalk)
    bool valid = false;
};

CrosstalkCoeffs compute_crosstalk_coeffs(const float cam_xyz[4][3]);
```

Note: `cam_xyz` is available via `img.cam_xyz` from LibRaw for every supported
RAW format. See MEMORY.md for the cam_xyz gotcha (it's XYZ→Camera despite the
name).

#### 2.2 Plumb `cam_xyz` to native demosaic

- Add to `NativeDemosaicParams`:
  ```cpp
  const float (*cam_xyz)[3] = nullptr;   // XYZ→Camera matrix (for crosstalk)
  bool  xtalk_correct    = true;         // enable/disable correction
  float xtalk_edge_thresh = 0.3f;        // relative gradient threshold
  ```
- In `pipeline_runner.cpp`, set `np.cam_xyz = img.cam_xyz` before calling
  `bayer_to_mono_native()`.
- If `cam_xyz` is null or `xtalk_correct` is false, skip Phase 0 entirely.

#### 2.3 Implement edge-aware crosstalk correction (Phase 0)

New Phase 0 at the very start of `bayer_to_mono_native()`, before Phase 1
(directional analysis). Operates on the raw CFA data, correcting all known-site
values for spectral crosstalk so everything downstream starts from a more
physically accurate basis.

**Overview:** For each pixel, estimate the contamination from other channels
using neighbouring pixel values, then subtract it:
```
corrected = raw - mix[self][other1] * estimate_of_other1
                - mix[self][other2] * estimate_of_other2
```

**Edge-aware neighbour estimation:** The key challenge is that the other-channel
neighbours are at different spatial positions. At a sharp colour edge, a
neighbour's value doesn't represent the light at the current pixel's location.

**Design decision:** Use **same-channel gradient** (NOT cross-channel) as the
edge detector. Comparing R_left vs R_right is pure spatial gradient detection;
comparing R vs G confuses spatial edges with colour differences.

```
Example at a Gr pixel:

R_left    Gr    R_right
  ↑                ↑
  └── compare ─────┘

If |R_left - R_right| / max(R_left, R_right) < threshold:
    R_est = (R_left + R_right) / 2    ← reliable, no edge
If threshold exceeded:
    R_est = whichever R is closer in value to Gr    ← edge, use safe side
```

**Per-pixel-type correction:**

**Gr pixels (green on red row, e.g. row 0, col 1 in RGGB):**
- R neighbours: c-1, c+1 (horizontal, distance 1)
  - Edge test: `|R_left - R_right|` as fraction of their max
  - If no edge: `R_est = (R_left + R_right) / 2`
  - If edge: `R_est = closer_to(Gr, R_left, R_right)`
- B neighbours: r-1, r+1 (vertical, distance 1)
  - Edge test: `|B_above - B_below|` as fraction of their max
  - If no edge: `B_est = (B_above + B_below) / 2`
  - If edge: `B_est = closer_to(Gr, B_above, B_below)`
- Correction: `Gr_corrected = Gr_raw - mix[1][0] * R_est - mix[1][2] * B_est`

**Gb pixels (green on blue row, e.g. row 1, col 0 in RGGB):**
- Same logic, axes swapped:
  - R neighbours: r-1, r+1 (vertical)
  - B neighbours: c-1, c+1 (horizontal)
- Correction: `Gb_corrected = Gb_raw - mix[1][0] * R_est - mix[1][2] * B_est`

**R pixels (e.g. row 0, col 0 in RGGB):**
- G at 4 cardinal positions (distance 1): average with edge-aware weighting
  - Each pair (N/S, E/W) tested independently for edges
  - If one axis has edge: use only the other axis
  - If both have edges: skip correction for this pixel
- B at 4 diagonal positions (distance √2): same edge-aware averaging
  - Pairs: (NW/SE) and (NE/SW) tested for diagonal edges
- Correction: `R_corrected = R_raw - mix[0][1] * G_est - mix[0][2] * B_est`

**B pixels (e.g. row 1, col 1 in RGGB):**
- Symmetric to R:
  - G at 4 cardinal positions
  - R at 4 diagonal positions
- Correction: `B_corrected = B_raw - mix[2][1] * G_est - mix[2][0] * R_est`

**Border handling:** Skip correction for pixels within BORDER (5) of edges,
since they lack full neighbour sets. The rest of the algorithm already handles
borders separately.

**Magnitude:** The correction is small — typically 3-10% of pixel value in
coloured areas, zero in neutral areas. This makes it safe against edge
artifacts (even an imperfect edge estimate causes only a ~1% error on the
correction itself, which is negligible).

#### 2.4 CLI flags

```
--xtalk-correct / --no-xtalk-correct   (default: off — see Phase A Results)
--xtalk-edge-thresh <f>                (default: 0.3, range 0.0-1.0)
```

#### 2.5 Files modified (Part 2)

- `src/math_utils.h` — NEW: move `invert3x3` from `src/ahd_demosaic.cpp`
- `src/ahd_demosaic.cpp` — remove local `invert3x3`, include `math_utils.h`
- `include/raw_mono/native_demosaic.h` — add cam_xyz, xtalk params to struct
- `src/native_demosaic.cpp` — add `compute_crosstalk_coeffs()`, Phase 0 loop
- `src/pipeline_runner.cpp` — pass `img.cam_xyz` to native params
- `src/cli_parser.cpp` — parse --xtalk-correct, --no-xtalk-correct, --xtalk-edge-thresh
- `src/cli_options.h` — (no change needed; native_params already in Options)

---

## Phase B: Parameter Optimisation

### Part 3: Expose New Tunable Parameters

#### 3.1 Notch filter strength (`--notch-strength <f>`, default 1.0)

Phase 4 currently applies a hard notch filter to the diff signal (cfa - L_demosaic)
to suppress checkerboard artifacts at (π,π). At full strength (1.0), this
suppresses all CFA-frequency energy including legitimate detail. Reducing it
preserves more sharpness at the cost of potential grid artifacts.

```cpp
// In Phase 4c, blend between filtered and raw diff:
float diff_used = notch_strength * diff_filtered + (1 - notch_strength) * diff_raw;
float L = L_demosaic + (1.0f - alpha) * diff_used;
```

This is likely the most impactful parameter for sharpness vs artifact tradeoff.

#### 3.2 Luminance weights (`--lum-weights <R,B>`, default "0.2126,0.0722")

Override the hardcoded Rec.709 weights `w_R = 0.2126, w_B = 0.0722` used in
Phase 4a: `L = G_est - w_R * dGR - w_B * dGB`.

Green weight is always `1 - w_R - w_B` (weights sum to 1).

Special value `--lum-weights auto` derives camera-specific weights from
cam_xyz (the Y row of its inverse), which accounts for the sensor's actual
spectral response rather than assuming ideal Rec.709 primaries.

#### 3.3 Green refinement iterations (`--refine-iters <N>`, default 1)

Allow 0-3 iterations of Phase 2b (iterative green refinement). Currently
hardcoded to 1 iteration. More iterations may improve accuracy but with
diminishing returns.

#### Files modified (Part 3)
- `include/raw_mono/native_demosaic.h` — add notch_strength, w_R, w_B, refine_iters
- `src/native_demosaic.cpp` — use new params in Phase 4 and Phase 2b loop
- `src/cli_parser.cpp`, `src/cli_options.h` — CLI flags

### Part 4: Parameter Optimisation Infrastructure

#### 4.1 Create `scripts/optimize_native.py`

Optuna-based Bayesian optimisation:
- Parameters: arthresh, homo_eps, fusion_lo, fusion_hi, notch_strength,
  lum_weight_r, lum_weight_b, xtalk_edge_thresh, refine_iters
- For each trial: run pipeline → run compare_images.py --json → compute score
- Score = weighted combination of sharpness (p90_gradient), artifacts
  (cb_fraction_of_hf), noise (flat_noise_std), Nyquist energy
- Average score across all test images (10 RAW files, 2 cameras)

#### 4.2 Reference baseline

Run `--fusion libraw` once per test image. Report each trial's metrics relative
to libraw so we can see when native matches or surpasses it.

---

## Phase A Results (2026-02-23)

### Crosstalk correction: counterproductive for monochrome

**Finding:** Spectral crosstalk (filter overlap) makes channels *more* similar to
each other, which *reduces* CFA grid artifacts when converting to monochrome.
Correcting crosstalk pushes channels apart, amplifying the grid. This is the
opposite of what the correction was designed to achieve.

Diagnostic evidence (Canon G16, IMG_0277):
- cb/hf: 0.0009 (no xtalk) → 0.0061 (with xtalk correction) — **6.8x worse**
- hf_rms: 2.04 → 4.24 — doubled high-frequency energy

Additionally, the `inverse(cam_xyz)` approach for deriving coefficients produces
nonsensical values: G←R = 0.383, G←B = -0.287 (negative, and far too large for
physical crosstalk of ~5-15%). The inverse of the XYZ→Camera matrix is a colour
science transform (Camera→XYZ), not a spectral mixing matrix.

**Decision:** Disabled by default (`xtalk_correct = false`). Code retained for
potential future use if a valid coefficient source is found.

### Diagnostic comparison (10 images, Canon G16 + OM-5)

| Metric | Native vs LibRaw | Notes |
|--------|-----------------|-------|
| Sharpness (p90) | -5% to -24% | Consistent gap, worst on low-detail scenes |
| cb/hf (global) | Mixed (~4 native wins, ~5 libraw wins) | |
| cb_at_edges | Native significantly worse on coloured scenes | Up to 0.116 vs 0.002 |
| Noise | Comparable | Both near-zero in flat regions |

**Main quality gap:** Sharpness (native undershoots) and edge-region CFA grid on
coloured scenes. The notch filter strength (Phase B, Part 3.1) is the most
promising lever for closing the sharpness gap.

---

## Verification

1. **Unit test:** Synthetic Bayer data with known crosstalk → correction reduces contamination
2. **Integration:** Native with/without crosstalk on real RAW → reduced `cb_fraction_of_hf`
3. **Regression:** Existing native demosaic tests pass
4. **Build:** `cmake -B build && cmake --build build && ctest --test-dir build -LE slow`
5. **Optimisation:** ~100 Optuna trials, best params beat defaults and match/beat libraw baseline
