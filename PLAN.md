# Raw Monochrome — Project Plan

A specialised monochrome RAW processor that converts Bayer sensor data directly to
a luminance-optimised monochrome Linear DNG, bypassing colour demosaicing entirely.

## 1. Problem Statement

When photographers convert colour RAW files to black-and-white using conventional
tools (darktable, Lightroom, RawTherapee), the pipeline is:

```
Bayer mosaic → colour demosaic → RGB image → desaturate to grayscale
```

This is suboptimal for monochrome because:

1. **Demosaicing is optimised for colour fidelity, not luminance fidelity.**
   Standard algorithms (AMaZE, RCD, etc.) minimise *colour* artifacts (false colour,
   zipper patterns). They don't optimise for *luminance* detail.

2. **Interpolation dilutes real data.** Each Bayer pixel measured one channel; the
   other two are interpolated guesses. Desaturating afterwards averages real sensor
   data with interpolated data — reducing effective resolution.

3. **Spectral overlap is discarded.** The R, G, B colour filters have significantly
   overlapping spectral responses. Colour processors *subtract* this overlap to get
   clean colour separation. But that overlap is pure luminance information — a
   monochrome processor can *keep* it, yielding better shadow detail and dynamic
   range.

**Our approach:** treat every Bayer pixel as a direct luminance sample (after
per-channel gain normalisation), producing a single-channel monochrome image at
full sensor resolution with no colour interpolation artifacts.


## 2. Architecture Overview

The tool is a focused **monochrome pre-processor**. It does the minimum processing
that must happen before channel mixing (the destructive step), then outputs a
Linear DNG that can be developed further in darktable or any DNG-compatible tool.

```
  Camera RAW (.CR3, .NEF, .ARW, .RAF, .DNG, ...)
                │
                ▼
  ┌─────────────────────────────────────┐
  │  raw-mono (this tool)               │
  │                                     │
  │  1. RAW import        (LibRaw)      │
  │  2. Defect correction               │
  │  3. Black level subtraction         │
  │  4. Linearisation                   │
  │  5. Channel normalisation           │
  │  6. Virtual colour filter           │
  │  7. Bayer → Mono conversion         │
  │                                     │
  │  Output: Linear Monochrome DNG      │
  └─────────────────────────────────────┘
                │
                ▼
  ┌─────────────────────────────────────┐
  │  darktable / RawTherapee / etc.     │
  │                                     │
  │  Recognises monochrome DNG →        │
  │  disables demosaic, WB modules      │
  │                                     │
  │  User applies:                      │
  │  • Exposure adjustment              │
  │  • Tone mapping (filmic/sigmoid)    │
  │  • Local contrast / clarity         │
  │  • Noise reduction                  │
  │  • Sharpening                       │
  │  • Film grain (optional)            │
  │  • Export                           │
  └─────────────────────────────────────┘
                │
                ▼
          Final TIFF / JPEG
```


## 3. Processing Pipeline — Detailed Design

### Stage 1: RAW Import (implemented)

Read raw sensor data and camera metadata via LibRaw (`open_file()` → `unpack()`).
Extracts Bayer mosaic, black/white levels, WB multipliers, CFA pattern, and EXIF.
See `src/raw_import.cpp`.


### Stage 2: Defect Correction

**Purpose:** Fix hot pixels, dead pixels, and sensor banding before any channel
mixing (defects are per-pixel properties that must be corrected in the Bayer domain).

**Algorithm — hot/dead pixel detection:**
1. For each pixel at position `(row, col)`:
2. Find its same-channel neighbours (nearest 4-8 pixels with the same CFA colour,
   typically in a 5×5 window — every other pixel in each direction).
3. Compute the median of these neighbours.
4. If `|pixel - median| > threshold * median`, flag as defective.
5. Replace defective pixel value with the median.

**Algorithm — row/column banding (optional, phase 2):**
1. For each row, compute the median offset relative to adjacent rows (same channel).
2. Subtract the systematic offset.
3. Repeat for columns.

**Threshold:** Configurable, default ~3-5x the local noise estimate. Can also
accept an external defect map (some cameras provide one).

**MVP simplification:** Skip this stage initially. Most modern cameras have
in-camera defect correction. Add in phase 2.


### Stage 3: Black Level Subtraction (implemented)

Per-channel dark current subtraction, converting to 32-bit float. Supports
CLI override via `--black-level` / `--black-level-ch`. See `src/pipeline.cpp`.


### Stage 4: Linearisation (implemented)

Applies linearisation LUT (if present) to correct non-linear ADC response.
No-op for most cameras. See `src/pipeline.cpp`.

**Execution order gotcha:** Despite the stage numbering, `linearise()` runs
BEFORE `subtract_black()`. The DNG spec requires linearisation first because
`L[raw - black] ≠ L[raw] - L[black]`. The LUT transforms pixel data, black
levels, AND white level.


### Stage 5: Channel Normalisation (implemented)

Equalise per-channel gain so neutral grey produces equal values across all CFA
channels. Normalise so `min(multiplier) = 1.0` to avoid amplifying noise.
See `src/pipeline.cpp`.

**WB modes** (referenced by CLI and future tasks):
- `camera` (default): `cam_mul[]` — respects photographer's intent.
- `daylight`: `pre_mul[]` — fixed reference illuminant.
- `none`: skip normalisation (raw channel gains preserved).
- Custom: `--wb-multipliers R,G,B,G2`.
- Normalisation method: `--normalise-method min|green`.

**Note:** Differential WB amplification creates Bayer-pattern noise; mitigated
by Stage 5.5 (noise equalisation).


### Stage 5.5: Per-Channel Noise Equalisation (implemented)

Attenuate excess noise on WB-amplified channels using darktable noise profiles.
Blends toward same-channel local mean with per-channel attenuation factors.
CLI: `--noise-eq <strength>`, `--no-noise-eq`. See `src/pipeline.cpp`.


### Stage 6: Virtual Colour Filter (implemented)

Per-channel weights applied in the Bayer domain (before mono conversion) to
control how scene colours map to grey tones. See `src/pipeline.cpp` and
`include/raw_mono/filters.h`.

**Preset filters** (quick reference):

| Filter      | R    | G    | B    | Photographic effect |
|-------------|------|------|------|---------------------|
| Neutral     | 1.00 | 1.00 | 1.00 | Equal weighting, no filter |
| Yellow #8   | 1.20 | 1.10 | 0.60 | Subtle sky darkening, natural tones |
| Orange #21  | 1.50 | 1.00 | 0.40 | Classic landscape, moderate contrast |
| Red #25     | 2.00 | 0.70 | 0.25 | Dramatic dark skies, bright skin |
| Green #11   | 0.50 | 1.60 | 0.60 | Bright foliage, dark skin |
| Blue #47    | 0.30 | 0.60 | 2.00 | Bright skies, dark foliage, ethereal |
| IR (approx) | 2.50 | 0.50 | 0.10 | Simulates infrared: white foliage, black sky |

CLI: `--filter <name>` or `--weights R,G,B`.


### Stage 7: Bayer-to-Mono Conversion (Core Innovation)

Fuse gain-normalised, filter-weighted Bayer pixels into a single monochrome
channel at full sensor resolution. See `src/bayer_to_mono.cpp`.

#### Direct Readout (internal utility)

Direct pixel passthrough — each normalised/weighted pixel is already a luminance
estimate. Used internally as a baseline by other fusion modes. See
`bayer_to_mono()` in `src/bayer_to_mono.cpp`.

#### Adaptive Local Fusion (implemented)

Edge-directed cross-channel blending adapted to local colour content. Uses 2×2
Bayer cell colour metric, smoothstep transition, and edge-directed cross-channel
neighbours. Includes noise-aware thresholds when a noise profile is available.
See `src/bayer_to_mono.cpp` and `doc/BAYER_TO_MONO_RESEARCH.md`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_blend` | 0.0 | Always-on base grid suppression (0–1) |
| `grid_suppress` | 0.5 | Additional cross-channel blend for coloured areas (0–1) |
| `range_sigma` | 0.01 | Bilateral range sigma as fraction of white_level (0=off) |
| `lo_threshold` | 0.05 | colour_strength below this → base blend only |
| `hi_threshold` | 0.20 | colour_strength above this → full suppression |

CLI: `--fusion adaptive`, `--base-blend`, `--grid-suppress`,
`--range-sigma`, `--fusion-lo`, `--fusion-hi`, `--noise-sigma <n>`,
`--no-noise-profile`.

#### Level 3 — Frequency-Domain Fusion (implemented)

À trous wavelet decomposition with spatially-adaptive channel weighting.  Low
frequencies: all channels averaged (noise reduction).  High frequencies in
coloured areas: green dominant (grid suppressed).  High frequencies in neutral
areas: all channels full weight (max detail).  Uses the same 2×2 Bayer cell
colour-strength metric as Level 2 for spatial adaptivity.  Optional noise-aware
mode derives per-channel weights from noise variance.  See `src/freq_fusion.cpp`
and `doc/TASK_FREQUENCY_FUSION.md` for the full design.

CLI: `--fusion frequency`, `--freq-scales <N>`, `--freq-detail <f>`.
Shared: `--fusion-lo`, `--fusion-hi`, `--noise-profile`.

#### Residual Wavelet Fusion (implemented)

Two-pass fusion decoupling artifact suppression from detail preservation.
Pass 1: adaptive fusion produces a clean base. Pass 2: wavelet decomposition
of the residual (direct - adaptive), lossless injection of scales 2+, and
notch-filtered injection of scale 1 modulated by a colour-strength alpha map.
See `src/residual_fusion.cpp` and `doc/TASK_RESIDUAL_WAVELET_FUSION.md`.

CLI: `--fusion residual`, `--residual-strength <f>`, `--residual-scales <N>`.
Shared: `--fusion-lo`, `--fusion-hi`, `--base-blend`, `--grid-suppress`,
`--range-sigma`, `--noise-profile`.

#### Direct-Source Wavelet Notch Fusion (implemented)

Single-pass fusion: decompose the direct readout into wavelet scales,
notch-filter scale 1 (where the Bayer grid has a clean alternating pattern
the notch is mathematically designed to remove), alpha-modulate to preserve
detail in neutral areas, and reassemble.  No adaptive fusion needed.
See `src/direct_notch_fusion.cpp` and `doc/TASK_DIRECT_NOTCH_FUSION.md`.

Note: the notch filter's gradual roll-off attenuates some real detail along
with the grid in coloured areas (~37% gradient reduction vs adaptive on test
images).  Evaluate with `compare_images.py` to assess cb/hf vs sharpness
tradeoff for specific images.

CLI: `--fusion direct-notch`.
Shared: `--fusion-lo`, `--fusion-hi`, `--noise-profile`.

#### Native Monochrome Demosaic

CFA-aware, edge-directed demosaicing that operates directly on the Bayer mosaic
to produce an optimal luminance image.  Takes ideas from AMaZE (variance-based
direction weighting, adaptive ratio/HA fallback, Nyquist awareness) and RCD
(ratio-corrected interpolation, extended oscillation-energy direction
discrimination), redesigned for monochrome-only output.  Five phases:

1. **Directional analysis**: 4-direction (H, V, D+, D−) extended high-pass
   oscillation energy with neighbourhood refinement.
2. **Green channel interpolation**: RCD ratio-corrected estimates at R/B sites
   with AMaZE HA fallback, extended gradients (reach 4), variance-based
   direction selection.
3. **Colour difference interpolation**: Compute dGR=G−R at R sites and dGB=G−B
   at B sites, interpolate to all positions using 2D multi-directional
   inverse-gradient weighting from all available neighbours.
4. **Luminance assembly**: L = G_est − w_R·dGR − w_B·dGB with noise-optimal
   channel weights.  Alpha-blended with direct readout to preserve raw sensor
   values in neutral areas.
5. **Nyquist texture refinement** (optional): detect Nyquist-frequency texture
   and reduce chrominance correction to preserve detail.

Border = 5 pixels.  Pass-based processing.  No LibRaw demosaic dependency.
See `doc/TASK_NATIVE_MONO_DEMOSAIC.md` for full algorithm specification.

CLI: `--fusion native`.
Shared: `--fusion-lo`, `--fusion-hi`, `--noise-profile`.


## 4. Output: Linear Monochrome DNG (implemented)

Two-IFD DNG: IFD0 = thumbnail (NewSubFileType=1, 8-bit), SubIFD = main image
(NewSubFileType=0, 16-bit). Key tags: DNGVersion 1.4, UniqueCameraModel,
PhotometricInterpretation=1 (BlackIsZero), SamplesPerPixel=1. No CFA/ColorMatrix
tags needed. EXIF copied via exiv2. See `src/dng_writer.cpp` and `src/metadata.cpp`.

CLI: `--clip clamp|scale`, `--output-bits 16|8`.

darktable auto-detects monochrome DNG and disables demosaic/WB/colour modules.


## 5. Dependencies

| Library | Purpose | License | Notes |
|---------|---------|---------|-------|
| **LibRaw** | RAW file reading | LGPL 2.1 / CDDL | Supports 1000+ cameras. C++ API. |
| **libtiff** | DNG/TIFF writing | MIT-like | Supports DNG tags natively. Mature, universal. |
| **exiv2** | EXIF metadata copy | GPL 2+ | Read EXIF from source RAW, write to output DNG. |
| **FFTW3** (optional) | FFT for deconvolution | GPL 2+ | Single-precision (`fftwf`). Required by PnP-ADMM and IDD-BM3D sharpening methods. Not needed for RL, TV-RL, or Local Laplacian. |

**Build requirements:**
- C++17 compiler (GCC 10+, Clang 12+)
- CMake 3.16+
- pkg-config (for library discovery)

**Optional future dependencies:**
- Vulkan SDK (for GPU compute shaders in later phases)
- OpenMP (for CPU parallelism as an intermediate step)


## 6. CLI Interface

### Basic Usage

```bash
# Default: neutral filter, 16-bit, camera white balance
raw-mono input.ARW -o output.dng

# Short form (output name auto-generated)
raw-mono input.ARW
# → produces input_mono.dng

# With a virtual colour filter preset
raw-mono input.ARW -o output.dng --filter red
raw-mono input.ARW -o output.dng --filter orange
raw-mono input.ARW -o output.dng --filter yellow
raw-mono input.ARW -o output.dng --filter green
raw-mono input.ARW -o output.dng --filter blue

# Custom channel weights (R,G,B)
raw-mono input.ARW -o output.dng --weights 1.5,1.0,0.4

# Use daylight white balance instead of camera WB
raw-mono input.ARW -o output.dng --wb daylight

# Batch processing
raw-mono *.ARW --outdir ./mono/

# Info: show RAW metadata without converting
raw-mono --info input.ARW

# List available filter presets
raw-mono --list-filters
```

### Full CLI Options

```
raw-mono [OPTIONS] <input-file(s)>

INPUT:
  <input-file(s)>            One or more RAW files (any format LibRaw supports)

OUTPUT:
  -o, --output <path>        Output DNG path (single file mode)
  --outdir <dir>             Output directory (batch mode)
  --suffix <str>             Suffix for auto-named files (default: "_mono")

BLACK LEVEL:
  --black-level <value>      Override global black level (default: auto from camera)
  --black-level-ch <R,G,B,G2> Override per-channel black levels

WHITE BALANCE / NORMALISATION:
  --wb <mode>                White balance source: camera (default) | daylight | none
  --wb-multipliers <R,G,B,G2> Custom WB multipliers (overrides --wb)
  --normalise-method <method> Channel normalisation: min (default) | green

SHARPENING:
  --capture-sharpen <sigma|auto> RL deconvolution PSF sigma. 'auto' estimates
                             sigma from raw Bayer CFA data (centre 60%).
                             Typical values: 0.5-1.5
  --sharpen-method <method>  Sharpening algorithm: rl (default) | pnp_admm |
                             idd_bm3d | none
  --sharpen-iterations <n>   RL iterations (default: 5, range 1-100)
  --sharpen-damping <f>      Damping 0.0-1.0 (default: 0.0)
  --no-sharpen-mask          Disable noise-aware blend mask
  --tv-lambda <F>            TV regularization weight for RL (0=off, default: 0)
  --admm-iterations <N>      PnP-ADMM outer iterations (default: 10)
  --admm-rho <F>             PnP-ADMM penalty parameter (default: auto)

CONVERSION:
  --filter <name>            Virtual colour filter preset
                             (neutral|yellow|orange|red|green|blue|ir)
  --weights <R,G,B>          Custom channel weights (comma-separated floats)
  --no-defect-correction     Skip hot/dead pixel correction
  --anti-grid <strength>     Bayer grid suppression: 0.0 (off) to 1.0 (full)
                             Default: 0.3
  --anti-grid-kernel <size>  Anti-grid filter kernel: 3 (default) | 5
  --anti-grid-weights <c,s,x> Anti-grid kernel weights: centre, same-channel,
                             cross-channel (default: 0.50,0.15,0.05)
  --fusion <mode>            Bayer-to-mono: libraw-hybrid-wavelet (default) |
                             native | adaptive | direct | frequency |
                             residual | direct-notch | libraw |
                             ahd-native | amaze-native
  --freq-scales <N>          Frequency fusion: wavelet scales (default: 4, 2-6)
  --freq-detail <f>          Frequency fusion: R/B fine detail 0-1 (default: 0.25)
  --residual-strength <f>    Residual fusion: recovery strength 0-1 (default: 1.0)
  --residual-scales <N>      Residual fusion: wavelet scales (default: 3, 2-5)
  --clip <mode>              Highlight clipping: clamp (default) | scale

NOISE:
  --noise-profile <path>     Explicit path to noiseprofiles.json
  --no-noise-profile         Disable noise-aware adaptive fusion thresholds
  --noise-sigma <n>          Noise threshold factor (default: 3.0, range 1-6)
  --noise-eq <strength>      Noise equalisation 0.0-1.0 (default: 1.0)
  --no-noise-eq              Disable noise equalisation

OUTPUT:
  --output-bits <n>          Output bit depth: 16 (default) | 8

METADATA:
  --info                     Print RAW metadata and exit (no conversion)
  --list-filters             List available filter presets and exit

GENERAL:
  -v, --verbose              Verbose output
  -q, --quiet                Suppress all output except errors
  -h, --help                 Show help
  --version                  Show version
```


## 7. Project Structure

```
raw_monochrome/
├── PLAN.md                  # This document
├── CMakeLists.txt           # Build configuration
├── src/
│   ├── main.cpp             # CLI entry point, argument parsing
│   ├── raw_import.h/.cpp    # Stage 1: LibRaw wrapper
│   ├── defect.h/.cpp        # Stage 2: Hot/dead pixel correction
│   ├── pipeline.h/.cpp      # Stages 3-7: The processing pipeline
│   ├── bayer_to_mono.h/.cpp # Stage 7: The core conversion algorithm (L1/L2)
│   ├── freq_fusion.h/.cpp  # Stage 7 Level 3: Frequency-domain fusion
│   ├── residual_fusion.h/.cpp # Stage 7: Residual wavelet fusion
│   ├── direct_notch_fusion.h/.cpp # Stage 7: Direct-source wavelet notch fusion
│   ├── native_demosaic.h/.cpp # Stage 7: Native monochrome demosaicing (RCD/AMaZE-inspired)
│   ├── amaze_demosaic.h/.cpp # Clean-room AMaZE demosaicing (buffer-based)
│   ├── ahd_demosaic.h/.cpp  # Native AHD demosaicing (buffer-based)
│   ├── wavelet_utils.h/.cpp # Shared wavelet utilities (à trous, alpha map, notch filter)
│   ├── auto_radius.h/.cpp  # PSF sigma estimation from Bayer CFA data
│   ├── pyramid.h/.cpp      # Gaussian/Laplacian pyramid utilities
│   ├── local_laplacian.cpp  # Local Laplacian halo-free detail enhancement
│   ├── dng_writer.h/.cpp    # DNG output via libtiff
│   └── metadata.h/.cpp      # EXIF copying via exiv2
├── include/
│   └── raw_mono/
│       └── filters.h        # Virtual colour filter presets
├── test/
│   ├── test_pipeline.cpp    # Unit tests for pipeline stages
│   └── samples/             # Sample RAW files for testing
└── doc/
    ├── filters.md           # Documentation of filter presets
    ├── TASK_LUMINANCE_WEIGHTS.md    # Research: cam_xyz analysis (superseded, see below)
    ├── TASK_LUMINANCE_FILTER.md     # Task: luminance filter preset using sRGB Y coefficients
    ├── TASK_NOISE_WEIGHTED_FUSION.md # Task: noise-variance-weighted Bayer-to-mono fusion
    ├── TASK_ADAPTIVE_FUSION_TUNING.md # Task: incremental improvements to adaptive fusion
    ├── TASK_ADVANCED_FUSION.md      # Task: new algorithmic approaches (guided, residual, notch, LMMSE)
    ├── TASK_TV_REGULARIZED_RL.md   # Task: TV regularisation for existing RL deconvolution
    ├── TASK_LOCAL_LAPLACIAN.md     # Task: Local Laplacian halo-free detail enhancement
    ├── TASK_PNP_ADMM_BM3D.md      # Task: PnP-ADMM joint denoise+deblur with BM3D
    ├── TASK_IDD_BM3D.md           # Task: IDD-BM3D joint denoise+deblur (BM3D frames)
    ├── TASK_NATIVE_MONO_DEMOSAIC.md # Task: Native monochrome demosaicing (RCD/AMaZE-inspired)
    └── TASK_CLEANROOM_AMAZE.md    # Task: Clean-room AMaZE demosaicing
```


## 8. Implementation Roadmap

### Principles

- **All tasks are independent.** Any task below can be implemented in any order
  unless it explicitly depends on another. Two tracks exist: "upstream" (stages
  1–7, RAW → MonoImage) and "JPEG pipeline" (scene-referred and display-referred
  processing → JPEG). They can be mixed and matched freely.
- **Priority groups signal impact, not ordering.** Priority 1 items deliver
  the biggest quality improvements — they exploit sensor information that
  conventional tools discard. But any task from any group can be picked up
  at any time.
- **Detailed JPEG pipeline design** is in `doc/JPEG_PIPELINE_PLAN.md`.
- **JPEG pipeline research** (film stocks, camera approaches, algorithms) is in
  `doc/JPEG_PIPELINE_RESEARCH.md`.

### Completed

- [x] Project setup (CMake, dependencies)
- [x] Stage 1: RAW import via LibRaw (unpack + metadata extraction)
- [x] Stage 3: Black level subtraction
- [x] Stage 4: Linearisation
- [x] Stage 5: Channel normalisation (camera WB)
- [x] Stage 6: Virtual colour filter (neutral + 6 presets)
- [x] Stage 7: Bayer-to-mono direct readout (internal utility for other fusion modes)
- [x] DNG writer: write valid monochrome Linear DNG via libtiff
- [x] EXIF: copy basic metadata via exiv2
- [x] CLI: basic argument parsing, single-file conversion
- [x] JPEG pipeline: tone curve + sRGB gamma + JPEG writer (libjpeg-turbo)
- [x] JPEG pipeline: local contrast / clarity (large-radius USM)
- [x] Noise profile parser (darktable noiseprofiles.json, maker+model match, ISO interpolation)
- [x] Stage 5.5: Per-channel noise variance equalisation
- [x] Stage 7 Level 2: Noise-aware adaptive fusion thresholds

### Priority 1 — Core Quality (Information Extraction)

These are the features that make this tool genuinely superior. Each one exploits
information that conventional colour-then-desaturate pipelines discard.

- [x] **Stage 7 Level 2: Adaptive local fusion** — the single biggest quality
  jump. Neutral areas: average all 4 Bayer samples per 2×2 block for ~2×
  noise reduction (better than a native mono sensor). Coloured edges:
  edge-directed interpolation to suppress grid artifacts while preserving
  detail. See §3.7 Level 2 for algorithm. CLI: `--fusion adaptive`.
  Now includes noise-aware thresholds: when a noise profile is available,
  replaces fixed lo/hi with per-pixel noise-derived thresholds.
- [ ] **Highlight recovery** — cross-channel Bayer reconstruction for clipped
  pixels. When one channel saturates, unclipped channels at adjacent positions
  still have valid luminance measurements. Unique advantage: neither native
  mono sensors nor colour-desaturate pipelines can do this.
- [x] **Per-channel noise variance equalisation** — Stage 5.5, after WB
  normalisation, before colour filter. Uses darktable's per-channel noise
  profiles to attenuate excess noise on amplified channels. Per-channel
  constant attenuation at mid-tone: blend toward same-channel local mean.
  CLI: `--noise-eq`, `--no-noise-eq`.
- [ ] **Stage 2: Hot/dead pixel correction** — defect correction in the Bayer
  domain (comparing against same-channel neighbours) is strictly more correct
  than post-conversion correction.
- [ ] **Luminance filter preset** — add `--filter luminance` using sRGB Y
  coefficients `{0.297, 1.0, 0.101, 1.0}` as a Stage 6 colour filter preset.
  This is a tonal rendering choice (perceptual luminance), not an information
  extraction optimisation — 1:1:1 (neutral filter) already maximises sensor
  information. The original plan to derive weights from `cam_xyz` was abandoned:
  `cam_xyz` is XYZ→Camera (not Camera→XYZ), and per-pixel luminance weights
  cannot be extracted from a 3×3 matrix. See `doc/TASK_LUMINANCE_WEIGHTS.md`
  for the full analysis and `doc/TASK_LUMINANCE_FILTER.md` for the implementation
  spec.
- [ ] **Noise-variance-weighted Bayer-to-mono fusion** — in the adaptive fusion
  (Stage 7 Level 2), all pixels currently contribute equally to the fused
  output. Instead, weight each pixel's contribution by its inverse noise
  variance: a red pixel at high ISO with 2× WB gain carries much more noise
  than a green pixel and should contribute proportionally less. The per-channel
  Poisson-Gaussian noise model (`var = a*signal + b`) is already available from
  darktable's noise profiles and the WB effective gains. At each 2×2 cell,
  compute per-channel weight `w[ch] = 1 / (a[ch]*signal + b[ch]) / gain[ch]²`,
  normalise, and use in the cross-channel blend. Sensor+ISO specific;
  leverages existing noise profile infrastructure. Biggest impact at high ISO
  where channel noise disparity is largest. See `doc/TASK_NOISE_WEIGHTED_FUSION.md`
  for detailed design.
- [ ] **Adaptive fusion tuning (Avenue 1)** — incremental improvements to the
  existing adaptive fusion inner loop to recover mid-frequency detail lost
  during cross-channel blending. Five sub-tasks: ~~(A) Hamilton-Adams Laplacian
  correction~~ (tested, reduces sharpness — Laplacian pushes cross_avg toward
  val_c, weakening the blend), ~~(B) gradient-modulated blend strength~~ (tested,
  reintroduces grid at edges — grid and edge detail are inseparable at blend
  site), (C) diagonal cross-channel interpolation directions, ~~(D) bilateral
  range weighting~~ (implemented, default `range_sigma=0.01`; Cauchy range
  weights on cross-channel neighbors reject cross-edge outliers while passing
  grid-level residuals), (E) capture sharpening via Richardson-Lucy
  deconvolution as a post-fusion step. See DEVLOG.md for A+B+D findings.
  See `doc/TASK_ADAPTIVE_FUSION_TUNING.md` for detailed design.
- [x] **Wavelet-scale-selective residual fusion** — two-pass fusion that
  decouples artifact suppression from detail preservation. Pass 1: adaptive
  fusion produces a clean base. Pass 2: compute residual (direct - adaptive),
  decompose into à trous wavelet scales, inject scales 2+ losslessly, notch-
  filter only scale 1 in coloured areas (alpha-modulated). Shared wavelet
  utilities extracted to `src/wavelet_utils.h/.cpp`. See
  `src/residual_fusion.cpp` and `include/raw_mono/residual_fusion.h`.
  CLI: `--fusion residual`, `--residual-strength`, `--residual-scales`.
- [x] **Native monochrome demosaicing** — CFA-aware, edge-directed demosaicing
  inspired by RCD (ratio-corrected interpolation, oscillation-energy direction
  discrimination) and AMaZE (variance-based direction selection, adaptive
  ratio/HA fallback), redesigned for monochrome-only output.  Operates directly
  on the ProcessingBuffer — no LibRaw demosaic dependency.  4+1 phases:
  directional analysis (4-direction: H/V/D+/D−), green channel interpolation,
  2D edge-directed colour-difference interpolation, noise-optimal luminance
  assembly, optional Nyquist refinement.  See `src/native_demosaic.cpp` and
  `doc/TASK_NATIVE_MONO_DEMOSAIC.md`.
  CLI: `--fusion native`.  Phase B tunable params: `--notch-strength`,
  `--lum-weights`, `--refine-iters`, `--arthresh`, `--homo-eps`.
  Optimisation: `scripts/optimize_native.py` (Optuna Bayesian search).
- [x] ~~**Native hybrid wavelet**~~ — **removed.** The `(direct − native)` diff
  is near-zero (mean 0.39% of wl) because native already incorporates raw CFA
  values via alpha blending.  The wavelet decomposes noise-floor signal and the
  blur smears edges, making the result marginally softer than plain native.
- [ ] **Advanced fusion approaches (Avenue 2)** — new algorithmic approaches
  for Bayer-to-mono fusion with a higher quality ceiling than adaptive. Five
  sub-tasks: (A) guided filter fusion (transfer edges from direct readout to
  adaptive output), ~~(B) residual correction~~ (superseded by wavelet-scale-
  selective residual fusion above), (C) frequency-domain notch filter
  (surgically remove chrominance at modulation frequencies), (D) LMMSE
  luminance estimation (statistically optimal linear fusion), (E) green-channel
  detail injection (exploit 2× green sampling density). See
  `doc/TASK_ADVANCED_FUSION.md` for detailed design.

### Priority 2 — Upstream Refinements

Further upstream improvements. Lower urgency but still benefit core quality.

- [x] **LibRaw desaturation comparison mode** — `--fusion libraw` uses LibRaw's
  demosaic → Rec.709 desaturation as a conventional baseline. Source:
  `src/libraw_desat.cpp`. Completely separate code path (own LibRaw instance).
- [x] **LibRaw hybrid wavelet fusion** — spatially-selective wavelet-domain
  hybrid. Decomposes (direct − ref) into wavelet scales, notch-filters
  scale 1 only in coloured areas (alpha-modulated), passes scales 2+ and
  neutral areas untouched. See `src/libraw_hybrid_wavelet.cpp`.
  CLI: `--fusion libraw-hybrid-wavelet`, `--hybrid-strength`, `--hybrid-s1`.
  Shared: `--fusion-lo`, `--fusion-hi`, `--noise-profile`.
- [x] **Native AHD demosaicing** — AHD (Hirakawa & Parks 2005) on ProcessingBuffer
  with CIELab homogeneity-directed selection. CLI: `--fusion ahd-native`.
  See `src/ahd_demosaic.{h,cpp}`, `doc/TASK_NATIVE_AHD.md`.
- [x] **Clean-room AMaZE demosaicing** — independent implementation from
  Konecny's thesis (2025), operating on in-memory ProcessingBuffer.
  CLI: `--fusion amaze-native`.
  See `src/amaze_demosaic.{h,cpp}`, `doc/TASK_CLEANROOM_AMAZE.md`.
- [ ] Row/column banding correction
- [x] Stage 7 Level 3: Frequency-domain fusion
- [x] **Colour filter strength slider** — power-curve exponent on the gain map
  (`gain = pow(raw_gain, strength)`). Range 1–3, default 1.0, no numeric readout. UI-only (not CLI).
  Applies to gain-map fusion modes. Deferred blur during drag.
  See `src/demosaic_common.cpp` (`apply_gain_strength`), `src/preview_widgets.cpp`.
- [ ] Virtual colour filter preset tuning (against real images)
- [x] **Pre-output noise reduction** — Multi-backend denoiser with shared sigma
  estimation (noise profile or MAD fallback). Three modes: a-trous wavelet +
  BayesShrink (default, fast), NLM with integral-image acceleration, BM3D
  (slow, highest quality). CLI: `--denoise`, `--denoise-mode wavelet|nlm|bm3d`,
  `--nlm-patch`, `--nlm-search`. See `src/denoise.cpp`, `src/denoise_wavelet.cpp`,
  `src/denoise_nlm.cpp`.
- [x] Capture sharpening (Richardson-Lucy deconvolution on linear MonoImage; `src/capture_sharpen.cpp`, `--capture-sharpen`)
- [x] **Capture sharpening optimisation & improvements** — OpenMP threading
  on blur passes and RL per-pixel loops, buffer reuse across RL iterations,
  mirror elimination from interior pixels, convergence early-exit, noise-aware
  per-pixel blend mask (darktable-style), auto-radius estimation from Bayer
  CFA data (max green-pair ratio × 0.8 conservative scale). Defaults tuned
  to iter=5, auto-sigma ~0.52 on E-M10 (+17% p99 sharpness, no visible halos).
  See `src/capture_sharpen.cpp`, `src/gaussian_blur.cpp`,
  `src/auto_radius.cpp`. CLI: `--capture-sharpen auto`, `--no-sharpen-mask`.
- [x] **Joint bilateral adjoint for RL sharpening** — Replaces the second
  Gaussian blur (adjoint step) with a joint bilateral filter that uses the
  current estimate as guide. Prevents correction ratios from leaking across
  strong edges, suppressing halos in textured regions. Enabled by default
  (`range_sigma=0.02`). See `src/bilateral_blur.cpp`,
  `include/raw_mono/bilateral_blur.h`.
  CLI: `--sharpen-bilateral <f>`, `--no-sharpen-bilateral`.
- ~~**TV-Regularized RL**~~ — **abandoned.** Simple explicit TV gradient
  descent (both pure L1 and Huber-smoothed) causes unacceptable detail loss
  on real images. L1 produces staircasing; Huber softens fine texture. The
  approach is too blunt without spatially-adaptive lambda or full Chambolle
  projection. See DEVLOG 2026-02-14.
- ~~**Local Laplacian detail enhancement**~~ — **moved to JPEG pipeline**
  (Priority 3). Algorithm implemented (`src/local_laplacian.cpp`,
  `src/pyramid.{h,cpp}`) but removed from the upstream linear pipeline:
  Local Laplacian is designed for perceptual (gamma-encoded) images and
  produces severe distortion on linear scene-referred data (over-amplified
  shadow micro-contrast, unnatural HDR look). Belongs in display-referred
  creative sharpening, not capture sharpening. See DEVLOG 2026-02-14.
- [ ] **PnP-ADMM capture sharpening** — Plug-and-Play ADMM framework using
  the existing BM3D denoiser as a black-box regulariser for joint
  denoise+deblur. FFT-domain x-update + BM3D v-update in ~10 outer
  iterations. Treats BM3D as a black box — no BM3D internals modified.
  Depends on FFTW3 (new external dependency). Also requires extracting
  noise estimation from `denoise.cpp` into shared `noise_estimate.h/.cpp`.
  Effort: **medium-large** (~500-700 LoC).
  CLI: `--sharpen-method pnp_admm`, `--admm-iterations`, `--admm-rho`.
  See `doc/TASK_PNP_ADMM_BM3D.md`.
- [x] ~~**IDD-BM3D capture sharpening**~~ — **abandoned**. Implemented and
  tested; no mu value produced results better than plain BM3D denoise.
  Iterative hard-threshold shrinkage erodes fine texture that the Fourier
  update cannot restore. RL deconvolution remains the better approach.
  See DEVLOG 2026-02-14 and `doc/TASK_IDD_BM3D.md`.
- [ ] Support for X-Trans sensors (Fujifilm)
- [ ] Support for CFA-removed (monochrome-converted) cameras
- [ ] Sensor-specific adaptive fusion tuning — the adaptive fusion parameters
  (`lo_threshold`, `hi_threshold`, `grid_suppress`, `base_blend`) are currently
  generic. Different sensors produce different amounts of Bayer grid artifact
  depending on CFA dye separation characteristics. Per-sensor tuning from
  calibration images (neutral grey card, colour checker, high-contrast edges
  at multiple ISOs) could optimise these thresholds. Lower priority than the
  ColorMatrix and noise-weighted approaches above because those are
  physics-based and automatic, while this requires manual calibration.

### Priority 3 — JPEG Pipeline & Convenience

Delivery mechanism. Useful but doesn't improve core information extraction.

JPEG artistic controls (each adds one visual knob, any order):

- [x] **Auto-exposure** — zone-system-based auto-exposure for JPEG output.
  Log2 histogram analysis, geometric mean as Zone V candidate, gain to map
  to 18% of white_level, highlight protection, contrast adaptation (N+/N-).
  See `src/auto_exposure.cpp`, `include/raw_mono/auto_exposure.h`.
  CLI: `--exposure <EV>` (manual), `--no-auto-exposure` (disable).
- [ ] Auto levels (histogram-based black/white point stretch)
- [ ] Creative sharpening (USM with threshold) — needs Gaussian blur utility.
  Local Laplacian Filters also available as a halo-free alternative
  (code implemented in `src/local_laplacian.cpp`, `src/pyramid.{h,cpp}`;
  apply in display-referred space after tone curve + gamma)
- [ ] Film grain (noise + blur + luminance modulation) — needs Gaussian blur utility
- [ ] Vignette (radial falloff)
- [ ] Highlight / shadow recovery (Gaussian-masked local adjustment)
- [x] Tone curve redesign: ToneCurve (arbitrary control points) + ParametricAdjust
  (shadow lift, highlight comp, midtone contrast). Replaces fixed 11-zone ZoneCurve.
  Parametric sliders + curve display in preview UI. See `include/raw_mono/presets.h`.
- [x] EXIF copying to JPEG

JPEG presets & batch:

- [x] Film simulation presets (built-in definitions + `--preset` CLI + GUI selector)
  ToneCurve control points + Fritsch-Carlson monotone cubic → 65536-entry LUT.
  8 presets: flat, standard, l-mono-d, tri-x, acros, hp5, tmax100, high-contrast.
  Preview GUI combo box in Develop panel (global mode only). Persists via sidecar.
  See `include/raw_mono/presets.h`.
- [ ] Resize (Lanczos-3 downsampling, `--resize WxH`)
- [ ] Output sharpening (USM after resize)
- [ ] Batch processing (`--outdir`, `--parallel`)
- [ ] JSON preset loading (`--preset-file`)
- [ ] Preset tuning against real film scans and camera JPEGs

### Priority 4 — Infrastructure

- [ ] Comprehensive EXIF copying (GPS, XMP, IPTC, lens data)
- [ ] Embedded thumbnail in DNG
- [x] GPU compute shaders for clarity (SDL3 compute, SPIRV)
- [x] Structure control (mid-frequency micro-contrast with per-zone weighting).
  Per-pixel zone-weighted USM at small radius (~10px). 4 display-space zones
  (shadows/darks/lights/highlights). CPU `apply_structure()` in jpeg_pipeline,
  GPU via structure blur textures + fragment shader. CLI: `--structure`,
  `--structure-radius`. Preview UI: collapsible Structure section with global +
  per-zone sliders. Sidecar, mask composite, edit history all wired up.
  See `src/jpeg_pipeline.cpp`, `src/shaders/preview.frag`.
- [ ] GUI (optional)


## 9. Key Design Decisions

### Why Linear DNG and not TIFF?

- DNG carries camera metadata in a standardised way that darktable understands
- darktable auto-detects monochrome DNG and adjusts its module stack
- A plain TIFF would lose the camera identity, breaking noise profiling and lens
  correction
- DNG is an open format (Adobe, but no licensing restrictions)

### Why not output a mosaic DNG with monochrome metadata hints?

- darktable's "passthrough (monochrome)" demosaic is designed for CFA-removed
  cameras. It just sets R=G=B at each pixel — no gain normalisation, no virtual
  filter.
- Our value is in the intelligent channel normalisation and fusion. That must
  happen in our tool, and the result is a demosaiced (linear) image.
- A linear DNG is the correct container for "partially processed but still
  scene-referred linear data."

### Why 32-bit float internal, 16-bit integer output?

- 32-bit float throughout the pipeline avoids quantisation errors during
  multi-step processing (especially the multiply-heavy normalisation/weighting).
- 16-bit unsigned integer output (0-65535) is the standard for linear DNG and
  is universally supported. The quantisation at output is negligible for 14-bit
  sensor data.
- EXR (32-bit float) output can be added later for maximum fidelity.

### Why exiv2 for metadata instead of just libtiff?

- libtiff can write basic TIFF/DNG tags, but camera-specific EXIF (MakerNote,
  lens info, GPS, etc.) is complex.
- exiv2 can read the full EXIF/XMP/IPTC block from the source RAW and write it
  to the output DNG in one operation, preserving everything.

### Virtual colour filter: why apply before Bayer-to-mono, not after?

- After mono conversion, all channel information is lost — you can't recover
  "what was the red channel's contribution."
- Applying the filter in the Bayer domain means each pixel is weighted according
  to both its channel identity and the user's filter preference. This is physically
  analogous to how a real glass filter works: it attenuates light *before* it
  hits the (monochrome) film.


## 10. References

### Software References

- [AccuRaw Monochrome](https://www.mcguffogco.com/accurawmonochromemac) — the
  closest existing product to what we're building; monochrome-optimised demosaic
- [Monochrome2DNG (FastRawViewer)](https://www.fastrawviewer.com/Monochrome2DNG) —
  converts CFA-removed camera RAWs to true monochrome DNG
- [darktable](https://docs.darktable.org/usermanual/development/en/guides-tutorials/monochrome/) —
  monochrome workflow documentation
- [darktable demosaic module](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/demosaic/) —
  passthrough monochrome mode
- [darktable sigmoid module](https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/sigmoid/) —
  scene-referred tone mapping
- [RawTherapee toolchain pipeline](https://rawpedia.rawtherapee.com/Toolchain_Pipeline) —
  reference processing order
- [makeDNG](https://github.com/ifb/makeDNG) — reference for writing DNG files
  with libtiff

### Library Documentation

- [LibRaw C++ API](https://www.libraw.org/docs/API-CXX.html)
- [LibRaw data structures](https://www.libraw.org/docs/API-datastruct-eng.html)
- [LibRaw: order of operations](https://www.libraw.org/node/2514)
- [libtiff documentation](https://libtiff.gitlab.io/libtiff/libtiff.html)
- [exiv2](https://exiv2.org/)

### Technical References

- [LibRaw: decoding RAW without Bayer interpolation](https://www.libraw.org/node/1993) —
  discussion of approaches for greyscale from Bayer data
- [darktable: bypassing demosaicing without Bayer filter](https://discuss.pixls.us/t/by-passing-demosaicing-when-no-bayer-filter/25736) —
  technical discussion of monochrome sensor handling
- [Monochrome processing (MaxMax)](https://maxmax.com/faq/camera-tech/monochrome-processing) —
  technical details on monochrome-specific RAW processing
- [DNG Specification 1.6.0.0](https://paulbourke.net/dataformats/dng/dng_spec_1_6_0_0.pdf)
- [Megapixels 2.0: DNG exporting](https://blog.brixit.nl/megapixels-2-0-dng-exporting/) —
  practical guide to writing DNG with libtiff
- [DNG minimum required tags (Adobe forum)](https://community.adobe.com/t5/camera-raw-discussions/what-are-the-minimum-required-tags-for-a-dng-file/m-p/8962268)

### Academic / Algorithm References

- [Stanford CS448A: Post-processing pipeline](https://graphics.stanford.edu/courses/cs448a-10/post-processing-21jan10-opt.pdf) —
  ISP pipeline lecture notes
- [Tone mapping survey (Cambridge)](https://www.cl.cam.ac.uk/~rkm38/pdfs/eilertsen2017tmo_star.pdf) —
  comparative review of tone mapping operators
- [Realistic Film Grain Rendering (IPOL)](https://www.ipol.im/pub/art/2017/192/article_lr.pdf) —
  physically-based grain synthesis
- [Stochastic grain synthesis from crystallographic simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/) —
  Aurélien Pierre's approach (darktable developer)
- [Bayer filter and resolution (DPReview)](https://www.dpreview.com/articles/3560214217/resolution-aliasing-and-light-loss-why-we-love-bryce-bayers-baby-anyway) —
  technical analysis of Bayer sampling
- [Zone System (Wikipedia)](https://en.wikipedia.org/wiki/Zone_System) —
  Ansel Adams' tonal control framework
