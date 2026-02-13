# Noise Reduction & Film Grain Research

Date: 2026-02-13

## 1. Problem Statement

raw-mono needs best-in-class noise reduction for monochrome images produced from
Bayer sensor data. The tool operates in linear 32-bit float space on single-channel
grayscale images after Bayer-to-mono fusion. Key constraints:

- **Single-channel only** — no chrominance, only luminance
- **Linear domain** — before any tone curve or gamma
- **No dedicated GPU** — must run on CPU (Intel integrated GPU available)
- **Information preservation** — consistent with the project's mission of extracting
  maximum sensor information rather than hallucinating detail
- **Known noise model** — Poisson-Gaussian per-channel coefficients available from
  darktable's noise profiles (already implemented)

### Monochrome Advantages for Denoising

1. No chrominance channel to worry about — no colour artifacts, no channel-dependent
   treatment needed.
2. No cross-channel correlation to model — single-channel denoising avoids this
   complexity entirely.
3. Self-similarity is stronger in grayscale — BM3D and NLMeans find more matching
   patches because patches that differ only in colour (e.g. blue wall vs red wall
   with identical texture) now match. Genuine quality advantage.
4. Computational cost is 1/3 of colour — one channel instead of three.
5. Fusion already provides partial noise reduction — see section 2.1 for details.


## 2. Pipeline Placement: Before or After Fusion?

### 2.1 How Fusion Algorithms Already Reduce Noise

Each fusion mode has different implicit noise reduction characteristics:

**Adaptive fusion** (`--fusion adaptive`):
- Blends cross-channel neighbours with edge-directed and bilateral range weighting.
- In neutral areas: `output = (1-blend) * direct + blend * cross_avg` where
  `cross_avg` is a weighted average of adjacent cross-channel pixels.
- This is weighted spatial averaging — reduces noise but is NOT a simple 4-sample
  mean of the 2x2 cell. Noise reduction depends on `range_sigma` and blend strength.
- Superseded by amaze-hybrid-wavelet for quality.

**AMaZE-hybrid-wavelet fusion** (`--fusion amaze-hybrid-wavelet`, current best):
- Starts from AMaZE demosaiced+desaturated base. AMaZE inherently smooths noise
  because demosaicing interpolates 2/3 of each pixel from spatial neighbours —
  this is spatial low-pass filtering, not cross-channel averaging at the same
  position.
- Computes `diff = direct - AMaZE`, decomposes into wavelet scales.
- **Scale 1 (finest) is dropped by default** (`--hybrid-s1 0`) because it is
  dominated by checkerboard artifacts mixed with noise. This implicitly removes
  the noisiest fine-scale content.
- Scales 2+ (mid-frequency detail) are added back losslessly — these carry genuine
  detail with moderate noise.
- Net effect: AMaZE's smooth base + recovered mid-frequency detail, with the
  noisiest spectral band discarded.

**Implication for post-fusion denoising:** The amaze-hybrid-wavelet output already
has reduced fine-scale noise (from the scale 1 drop). A post-fusion wavelet denoiser
should account for this — the noise spectrum is no longer white but has reduced
energy at the finest scale. The denoiser's primary targets are:
- Remaining noise at wavelet scales 1-2 (mid-frequency, from the recovered detail)
- Low-frequency noise (banding, mottle) at coarser scales
- Any residual single-pixel noise that survived the AMaZE base

| Fusion Mode            | Noise Reduction Mechanism                  | Amount   |
|------------------------|--------------------------------------------|----------|
| Direct                 | None                                       | None     |
| Adaptive               | Cross-channel bilateral blending           | Moderate |
| Residual               | Adaptive base + cautious detail recovery   | Moderate |
| AMaZE hybrid           | AMaZE interpolation + global notch filter  | High     |
| AMaZE hybrid wavelet   | AMaZE interpolation + scale 1 drop         | High     |
| Direct notch           | Scale 1 notch in coloured areas only       | Low      |
| Frequency              | Channel attenuation at fine scales         | Low-Med  |

### 2.2 The Interaction Between Noise and the Bayer Mosaic

The Bayer mosaic pattern and sensor noise both manifest as high-frequency signals:

- **Mosaic pattern**: deterministic, exactly at Nyquist frequency of the 2x2 cell,
  caused by inter-channel gain differences.
- **Sensor noise**: stochastic, broadband (white spectrum), per-pixel independent.

The fusion algorithm's colour-strength alpha map measures max-min spread within each
2x2 cell to detect mosaic artifacts. Noise inflates this spread, making neutral areas
look coloured and triggering unnecessary grid suppression — losing detail.

### 2.3 Placement Options

#### Option A: After fusion (single-channel denoise)
```
RAW → fusion → denoise(grayscale) → output
```
- Simplest. Fused output is clean single-channel grayscale — exactly what standard
  denoisers (BM3D, wavelet, NLMeans) expect.
- No risk of interfering with fusion's grid detection.
- Fused noise model is spatially varying but derivable.
- **Limitation:** Cannot exploit cross-channel redundancy. The 4 independent
  measurements per 2x2 cell have already been merged by fusion — the denoiser sees
  only the result, not the raw evidence.

#### Option B: Before fusion on 4 independent CFA sub-images (traditional)
```
RAW → extract 4 CFA sub-images → denoise each independently → reassemble → fusion → output
```
- Clean per-channel noise model (pure Poisson-Gaussian).
- But each sub-image is 1/4 resolution — over-smoothing is irreversible.
- Denoises each channel independently — cannot exploit cross-channel correlation.
- Reduces inter-channel variance that fusion needs for edge detection.
- 4x the denoising work.
- **Not recommended.** The worst of both worlds: loses spatial resolution AND can't
  use cross-channel information.

#### Option C: Before fusion on 4-channel RGGB tensor (ML)
```
RAW → pixel_unshuffle → [4, H/2, W/2] RGGB → ML model → [4, H/2, W/2] → pixel_shuffle → cleaner Bayer → fusion → output
```
This is how advanced RAW denoisers work (DxO PureRAW, research literature). The ML
model takes all 4 channels as input simultaneously and learns their correlations:

- **Cross-channel exploitation.** The 4 pixels in a 2x2 cell are 4 independent
  measurements of approximately the same scene luminance (in neutral areas). The
  model learns to average them intelligently — achieving cross-channel noise
  reduction while preserving genuine colour differences at edges.
- **Channel-aware noise handling.** The model learns that R pixels (amplified ~2x by
  WB) are noisier than G pixels and weights accordingly — exactly what our planned
  "noise-variance-weighted fusion" would do, but learned rather than hand-engineered.
- **Cleaner downstream fusion.** The colour-strength alpha map (max-min of 2x2 cell)
  is less contaminated by noise → fewer false colour detections → less unnecessary
  grid suppression → more detail preserved. Scale 1 recovery may become feasible
  (currently dropped because it's noise+CB contaminated).
- **Full spatial information.** Unlike Option B, the model sees all 4 channels at
  once and can exploit spatial context across channels. The [4, H/2, W/2] tensor
  preserves all information from the full-resolution Bayer mosaic.
- **Requires a 4-channel model** trained on RGGB data (not available off-the-shelf
  for monochrome; would need training).

#### Option D: Joint denoise + monochrome fusion (ML, replaces fusion)
```
RAW → pixel_unshuffle → [4, H/2, W/2] RGGB → ML model → [1, H, W] clean monochrome → output
```
A single model that takes noisy RGGB Bayer data and outputs a clean single-channel
monochrome image. It learns to denoise AND fuse optimally in one step — the model
discovers the best way to combine the 4 channels for luminance while suppressing
noise and Bayer grid artifacts.

- Most powerful option: the model can jointly optimise denoise + fusion.
- Completely replaces hand-crafted fusion algorithms.
- Requires monochrome-specific training data (paired noisy RGGB → clean monochrome).
- Most radical approach — abandons the hand-tuned fusion pipeline.
- Risk: the model becomes a black box; harder to tune, debug, or understand why a
  particular image looks the way it does.

#### Option E: Light pre-fusion + full post-fusion
```
RAW → light CFA denoise → fusion → full denoise → output
```
Hybrid approach. Complex, two denoising steps. Could combine a light traditional
pre-denoise (wavelet shrinkage on CFA sub-images) with full post-fusion denoise.

### 2.4 Decision: Tiered by Method

The optimal placement depends on the denoising method:

**Traditional denoisers (wavelet BayesShrink, BM3D): after fusion (Option A).**
These algorithms operate on single-channel grayscale and cannot take multi-channel
input. After fusion is correct because:
1. The noise-aware threshold system (already implemented) mitigates noise
   contamination of fusion decisions.
2. Post-fusion, the Nyquist-frequency mosaic artifact is gone — the denoiser sees
   a normal grayscale image with broadband noise.
3. The fused noise model is derivable from per-channel noise profiles + fusion
   weights:
   ```
   var_fused(x) = sum_ch (w_ch * g_ch)^2 * (a_ch * x_ch + b_ch)
   ```

**ML denoisers: before fusion on 4-channel RGGB (Option C) or joint (Option D).**
This is the state of the art for RAW denoising (DxO PureRAW, RawRefinery, research
literature). The model exploits cross-channel redundancy and produces a cleaner Bayer
mosaic that enables better downstream fusion. Benefits:
- Cleaner alpha map → better fusion decisions → more detail preserved.
- Cross-channel noise reduction learned from data.
- Scale 1 of the direct-AMaZE residual may become recoverable (currently dropped
  because noise+CB contaminated; with pre-denoised input, the CB is still there but
  the noise is reduced, potentially allowing scale 1 recovery).

**Refinement for Option A: alpha-modulated denoising strength.** Use the colour-
strength alpha map to vary denoising spatially:
- Neutral areas (low alpha): fusion blended multiple channels, noise already
  partially reduced → lighter denoising.
- Coloured areas (high alpha): fusion relied on fewer channels, noise is higher →
  stronger denoising.

### 2.5 Pipeline Position

For traditional denoisers (Tiers 1-2):
```
Stage 1-6:  RAW → normalisation → virtual colour filter
Stage 7:    Bayer-to-mono fusion (amaze-hybrid-wavelet)
Stage 7.5:  Denoise (wavelet/BM3D on fused monochrome)
Stage 8:    DNG output / JPEG pipeline
```

For ML denoisers (Tiers 3-4):
```
Stage 1-6:  RAW → normalisation → virtual colour filter
Stage 6.5:  ML denoise (4-channel RGGB tensor, before fusion)
Stage 7:    Bayer-to-mono fusion (on denoised Bayer data)
Stage 8:    DNG output / JPEG pipeline
```

Or joint ML denoise+fuse (Tier 4 alternative):
```
Stage 1-6:  RAW → normalisation → virtual colour filter
Stage 7':   ML joint denoise+fuse (4-ch RGGB → 1-ch mono)
Stage 8:    DNG output / JPEG pipeline
```


## 3. Traditional (Non-ML) Denoising Algorithms

### 3.1 BM3D (Block-Matching and 3D Filtering)

**Reference:** Dabov, Foi, Katkovnik, Egiazarian (2007), "Image denoising by sparse
3D transform-domain collaborative filtering." IEEE TIP 16(8).

**Algorithm (two-stage):**

Stage 1 (Hard Thresholding — Basic Estimate):
1. For each reference block (8x8), search a local neighbourhood (39x39) for similar
   blocks using L2 distance.
2. Stack matched blocks into a 3D array ("group").
3. Apply 3D transform (2D DCT within block + 1D Haar across stack).
4. Hard-threshold 3D coefficients.
5. Inverse-transform, aggregate overlapping blocks with Wiener-derived weights.

Stage 2 (Wiener Filtering — Final Estimate):
1. Repeat block matching using Stage 1 output as clean reference.
2. Apply 3D transform to both noisy and basic-estimate groups.
3. Apply empirical Wiener filter.
4. Inverse-transform, aggregate.

**Quality:** Gold standard for traditional methods. Typically 0.5-1.5 dB better than
NLMeans on standard benchmarks.

**Strengths for monochrome:**
- Natively single-channel (designed for grayscale; CBM3D is the colour extension).
- Excellent texture preservation via self-similarity exploitation.
- Well-understood parameters (noise sigma, block size, search window).

**Weaknesses:**
- Computational cost: 30-80 seconds for 16MP (single-threaded). With FFTW + OpenMP:
  5-15 seconds.
- Memory: ~250-500 MB for 16MP.
- Parameter sensitivity: sigma must be accurate.

**Open-source C/C++ implementations:**
- IPOL reference (Marc Lebrun): http://www.ipol.im/pub/art/2012/l-bm3d/ — peer-
  reviewed, well-documented C++. Uses FFTW. Most reliable reference.
- GitHub (gfacciol/bm3d): C with FFTW dependency.
- Note: OpenCV does NOT include BM3D (only NLMeans).

**License:** IPOL reference is typically non-commercial. BSD/MIT reimplementations
exist.

### 3.2 Non-Local Means (NLMeans)

**Reference:** Buades, Coll, Morel (2005), "A non-local algorithm for image
denoising." CVPR 2005.

**Algorithm:**
1. For each pixel, define a patch (e.g. 7x7).
2. Search neighbourhood (e.g. 21x21) for similar patches.
3. Weight by distance: `w(i,j) = exp(-||P_i - P_j||^2 / h^2)`.
4. Denoised value = weighted average of matched patch centres.

**Quality:** 0.5-1.0 dB below BM3D. Weak on unique textures (few matches → blurring).

**Strengths:** Simple, good edge preservation, no block artifacts.

**Weaknesses:** Slow without acceleration (naive: minutes per megapixel). Texture
over-smoothing on unique patterns. "Rare steak" appearance in flat regions.

**Speed:** With integral image trick: 10-30 seconds for 16MP.

**Open-source:**
- OpenCV: `cv::fastNlMeansDenoising()` (expects 8-bit; float variant in contrib).
- IPOL reference: http://www.ipol.im/pub/art/2011/bcm_nlm/
- darktable: `src/iop/nlmeans.c` (profiled denoise module).

### 3.3 Wavelet Denoising (BayesShrink)

**Reference:** Donoho & Johnstone (1994), "Ideal spatial adaptation via wavelet
shrinkage." Also: Chang et al. (2000), "Adaptive wavelet thresholding for image
denoising and compression."

**Algorithm:**
1. Decompose image with undecimated wavelet transform (a trous).
2. At each scale, estimate noise and signal variance.
3. Apply shrinkage to detail coefficients:
   - **Hard thresholding:** `x' = x if |x| > T, else 0`. Preserves peaks, creates
     artifacts at threshold boundary.
   - **Soft thresholding:** `x' = sign(x) * max(0, |x| - T)`. Smoother but
     over-attenuates.
   - **BayesShrink:** Adaptive threshold `T = sigma_n^2 / sigma_s` per subband.
     Best soft-thresholding method.
4. Reconstruct.

**Quality:** 1.5-2.5 dB below BM3D with simple thresholding. BLS-GSM (Bayesian
Least Squares with Gaussian Scale Mixtures, Portilla et al. 2003) approaches BM3D
quality but is much more complex.

**Strengths:**
- Very fast: 0.5-2 seconds for 16MP. By far the fastest option.
- Already partially implemented in raw-mono (a trous wavelet in wavelet_utils.cpp).
- Scale-selective: can target specific frequency bands.
- Well-suited to signal-dependent noise with variance stabilisation.
- Memory efficient.

**Weaknesses:**
- Lower quality ceiling than patch-based methods.
- Ringing/pseudo-Gibbs near edges (hard threshold) or over-smoothing (soft).
- Fine detail loss at moderate-to-high noise.

### 3.4 Bilateral Filter

**Reference:** Tomasi & Manduchi (1998).

**Not recommended as primary denoiser.** Quality 2-4 dB below BM3D. Creates
staircase/cartoon effects. Already implicitly present in the adaptive fusion's range
weighting. Useful only as a component in other algorithms.

### 3.5 Algorithm Comparison

| Algorithm         | Quality vs BM3D    | Speed (16MP, 1 core) | Detail Preservation | Complexity |
|-------------------|--------------------|----------------------|---------------------|------------|
| **BM3D**          | Baseline (best)    | 30-80s               | Excellent           | High       |
| **BLS-GSM**       | -0.5 to -1.0 dB   | 5-15s                | Good                | High       |
| **NLMeans**       | -0.5 to -1.0 dB   | 10-30s               | Good                | Medium     |
| **Wavelet Bayes** | -1.5 to -2.5 dB   | 0.5-2s               | Fair                | Low        |
| **Bilateral**     | -2.0 to -4.0 dB   | 1-3s                 | Poor                | Low        |
| **Deep Learning** | +1.0 to +2.0 dB   | Needs GPU            | Very Good           | Low (inf.) |


## 4. ML/Neural Network Denoising

### 4.1 Model Landscape

| Model       | Year | Architecture       | Params | Grayscale? | Noise-aware? | CPU Speed (512x512) | License    |
|-------------|------|--------------------|--------|------------|--------------|---------------------|------------|
| **DnCNN**   | 2017 | Plain 17-layer CNN | 550K   | YES        | Fixed/blind  | 50-200ms            | MIT        |
| **FFDNet**  | 2018 | CNN + sub-pixel    | 500K   | YES        | Noise map    | 30-100ms            | MIT        |
| **DRUNet**  | 2021 | Residual U-Net     | 32M    | YES        | Noise map    | 1-3s                | MIT        |
| **SwinIR**  | 2021 | Swin Transformer   | 12M    | YES        | Fixed sigma  | 3-10s               | Apache 2.0 |
| **NAFNet**  | 2022 | SimpleGate U-Net   | 17-67M | No (RGB)   | No           | 0.5-2s              | MIT        |
| **SCUNet**  | 2022 | Swin+Conv U-Net    | 15M    | No (RGB)   | Blind        | 3-8s                | MIT        |
| **Restormer** | 2022 | Transposed Attn  | 26M    | No (RGB)   | Blind        | 10-30s              | Unclear    |

### 4.2 Best Candidates for raw-mono

**DRUNet** (grayscale variant) is the strongest ML candidate:
- Noise-level-aware: takes a noise map as second input channel, critical for RAW
  where noise varies with signal (Poisson-Gaussian model).
- Native grayscale pretrained model available.
- Good quality approaching transformer-level.
- Reasonable CPU speed: 1-3s per 512x512 tile.
- MIT license, easy ONNX export.
- Available in KAIR repository (github.com/cszn/KAIR).

**FFDNet** as fast fallback:
- Also noise-level-aware and natively grayscale.
- 10-20x faster than DRUNet.
- Lower quality but suitable for preview/interactive use.

### 4.3 C++ Integration Path

**ONNX Runtime** is the recommended approach:
- C++ API, mature and well-documented.
- Supports CPU (default), Intel GPU (via OpenVINO EP).
- OpenVINO EP specifically optimised for Intel hardware (AVX-512, iGPU), 2-5x
  speedup over default CPU provider.
- Workflow: obtain PyTorch model → export to ONNX → load in C++ via ONNX Runtime.

For a 4640x3472 image processed in overlapping 512x512 tiles:
- DRUNet: 30-90 seconds on CPU, 10-30 seconds with OpenVINO.
- FFDNet: 3-10 seconds on CPU.

### 4.4 Training Requirements

**From scratch:**
- 400-5000 high-quality images. BSD400 is the classic minimum.
- Each image yields many patches (128x128 with stride 64 → 100K+ patches from 400
  images).
- Training time: weeks on CPU (impractical), 2-5 days on Intel iGPU for DnCNN.

**Fine-tuning a pretrained model (recommended):**
- 50-200 image pairs sufficient.
- Start from Gaussian-noise pretrained weights, fine-tune on sensor-specific pairs.
- Learning rate: 1/10 to 1/100 of original.
- 50-200 epochs. 1-2 days on Intel iGPU for DnCNN/FFDNet.

**Generating training pairs:**
- Shoot same scene at low ISO (clean reference) and high ISO (noisy input), tripod.
- Or: average many exposures of static scene → clean reference.
- Process through raw-mono pipeline (everything except denoising) for aligned pairs.
- Minimum: 200-500 unique scenes x 2-3 ISO levels = 600-1500 pairs.

**Self-supervised alternative: Noise2Void** — trains on noisy images only, no clean
targets needed. BSD license. Lower quality but eliminates the paired data requirement.

### 4.5 ML Denoising: Philosophical Tension

ML denoisers learn statistical priors about natural images, then use those priors to
"fill in" what they think the clean image should look like. This fundamentally means
they can **hallucinate detail that was never in the sensor data** — directly at odds
with raw-mono's mission of extracting real sensor information.

For monochrome photography, this is especially concerning: fine texture, grain
character, and micro-contrast are artistically important. An ML denoiser that
replaces genuine sensor texture with learned "texture-like" patterns may produce
higher PSNR numbers while destroying the photograph's character.

**Recommendation:** ML denoising should be optional and clearly labelled, not default.
Traditional methods (wavelet, BM3D) are more philosophically aligned with the project.


## 5. Tool & Library Assessment

### 5.1 G'MIC (libgmic)

**What:** Full-featured open-source image processing framework (GREYC research lab,
CNRS/ENSICAEN, France). 500+ filters, CLI + C++ library.

**Denoising filters:**
- `-denoise` (default): patch-PCA approach, G'MIC's best general-purpose denoiser.
- `denoise_nlm`: Non-Local Means implementation.
- `-smooth`: anisotropic diffusion (Perona-Malik style).
- `-denoise_haar`: Haar wavelet thresholding.

**Integration:**
```cpp
#include "gmic.h"
gmic_list<float> images;
gmic_list<char> names;
// Load float buffer into images[0]
gmic("denoise 10", images, names);
// Read result from images[0]
```

- Native float32, single-channel support. Channel-agnostic internal representation.
- Dependencies: libfftw3, optional libpng/libjpeg/libcurl. No GPU required. OpenMP.
- **License: CeCILL-C** (LGPL-compatible). Favorable for library integration.

**Relevance: High.** Best "batteries-included" option if we want proven denoising
without implementing algorithms from scratch.

### 5.2 Upscayl

AI upscaler (Real-ESRGAN family), not a denoiser. GAN-based approach hallucinates
detail. AGPL-3.0. **Relevance: Low.**

### 5.3 chaiNNer

Node-based image processing GUI wrapping ML models (SCUNet, DnCNN, NAFNet, SwinIR).
Python/Electron, not embeddable. GPL-3.0. **Relevance: Low** (useful as model
reference only).

### 5.4 RawRefinery (github.com/rymuelle/RawRefinery)

**What:** MIT-licensed Python desktop app for deep-learning RAW denoising. Pre-release
alpha (v1.3.4). Introduced on pixls.us December 2025. Reads RAW files (Canon, Nikon,
Sony, DNG) via rawpy/libraw, applies neural denoiser, outputs denoised DNG.

**Architecture:** Modified **NAFNet** (Chen et al., ECCV 2022) with ISO conditioning.
NAFNet is a U-Net encoder-decoder where all nonlinear activations (ReLU, GELU) are
replaced with **SimpleGate** (element-wise multiplication of channel-split halves).
Uses Simplified Channel Attention (SCA) and LayerNorm throughout. RawRefinery's
modification adds **FiLM-style ISO conditioning** — the model takes `[ISO/6400]` as
a continuous input parameter, modulating channel attention via learned affine
transforms `alpha * x + beta`. A single model handles all noise levels.

**Available pretrained models (GitHub releases v1.2.1-alpha):**

| Model                    | File                                  | Size   |
|--------------------------|---------------------------------------|--------|
| Tree Net Denoise         | ShadowWeightedL1.pt                  | 19.3 MB |
| Tree Net Denoise Light   | ShadowWeightedL1_light.pt            | 3.0 MB  |
| Tree Net Denoise Super Light | ShadowWeightedL1_super_light.pt  | 1.7 MB  |
| Tree Net Denoise Heavy   | ShadowWeightedL1_24_deep_500.pt      | 41.9 MB |
| Conditioned Gaussian     | conditioned_gaussian_lpips.pt         | 11.1 MB |

Models are TorchScript (`.pt`) files, cryptographically signed (RSA-PSS).

**Training data:** RAWNIND dataset (UCLouvain, Brummer & De Vleeschouwer, 2025) —
2,831 real paired RAW images across 310 scenes and 11+ cameras. Clean images at
ISO 200 or lower. Training on 256x256 random crops, shadow-weighted L1 and LPIPS
losses, in linear Rec.2020 colorspace. Overnight training on rented Google GPUs.

**Inference pipeline:**
```
RAW Bayer → align to RGGB → black/white level correction
  → colorspace transform (camera RGB → linear Rec.2020, in Bayer domain)
  → Malvar 2004 demosaic → [B, 3, H, W] RGB
  → tile into 256x256 with 25% overlap
  → NAFNet(rgb_tiles, iso_conditioning) → denoised RGB tiles
  → blend overlapping tiles (cosine window)
  → blend with original: final = denoised*(1-alpha) + original*alpha
  → inverse colorspace → re-mosaic to CFA → DNG output
```

**Critical finding: incompatible with raw-mono.** The pipeline is fundamentally
color-oriented:

1. **Demosaics to RGB before the model** — the Malvar 2004 demosaic introduces the
   interpolation artifacts that raw-mono exists to avoid.
2. **No grayscale pathway** — code asserts `color_desc == "RGBG"`, model input is
   `[B, 3, H, W]` RGB.
3. **Pretrained weights are RGB-specific** — learned features, kernels, and attention
   patterns encode color relationships. Cannot be meaningfully applied to single-
   channel luminance data.
4. **Re-mosaicing for DNG output** adds another lossy step.

**Can we use their pretrained models?** No. The weights are trained on 3-channel RGB.
Feeding replicated grayscale into a 3-channel model would apply color-learned priors
to luminance data, likely producing artifacts. The model would need to be retrained
from scratch on single-channel data.

**What IS transferable to raw-mono (architecture patterns, not weights):**

1. **NAFNet + ISO conditioning** — excellent architecture choice. SimpleGate is fast
   and effective. FiLM-style ISO conditioning maps naturally to our noise profile
   infrastructure (pass `sigma` derived from noise profile instead of raw ISO).
   A single-channel NAFNet variant could be trained for monochrome.

2. **Tile-based inference with blended overlaps** — 256x256 tiles, 25% overlap,
   cosine-blended seams. Good pattern for any tile-based ML inference on large images.

3. **RAWNIND dataset structure** — the paired noisy/clean capture methodology (same
   scene on tripod, low ISO = clean, high ISO = noisy) is exactly how to build a
   monochrome training set. Process both through raw-mono fusion to get aligned
   monochrome pairs.

4. **Shadow-weighted loss** — weighting the loss function to prioritise shadow
   regions (where noise is worst) is a good training strategy for photography.

5. **MIT license** — all code patterns freely reusable.

**What would it take to train a monochrome NAFNet?**
- Modify NAFNet: `in_channels=1, out_channels=1`, keep ISO conditioning.
- Generate 200-500 paired scenes via raw-mono pipeline (low ISO clean, high ISO
  noisy, both fused to monochrome).
- Train overnight on a rented GPU (~$5-10 on cloud). Not feasible on Intel iGPU
  (NAFNet is 32M params). A smaller variant (DnCNN, 550K params) would be feasible
  on iGPU.
- Export to ONNX for C++ integration.


## 6. Noise Estimation

### 6.1 Primary: Noise Profile Database (Already Implemented)

`noise_profile.h/cpp` provides per-channel Poisson-Gaussian coefficients `(a, b)`
where `var(x) = a[ch] * x + b[ch]`, matched by camera maker/model/ISO from
darktable's noiseprofiles.json.

For the fused monochrome output, derive per-pixel noise variance by propagating
per-channel noise through fusion weights and WB gains.

### 6.2 Fallback: Donoho MAD Estimator

When no noise profile matches:
1. Compute finest-scale wavelet detail coefficients (already available via a trous).
2. `sigma = MAD(detail_coefficients) / 0.6745`
3. MAD = median absolute deviation.

Assumes noise dominates at finest scale (true for natural images). Works on any
image without calibration. Less accurate for signal-dependent noise without variance
stabilisation.

### 6.3 Variance Stabilising Transform (VST)

Most denoisers assume constant-variance Gaussian noise. Real sensor noise is signal-
dependent (Poisson-Gaussian). Solution: apply a transform to stabilise variance.

**Generalised Anscombe Transform (GAT):**
```
f(y) = (2/gain) * sqrt(max(0, gain*y + (3/8)*gain^2 + sigma_read^2))
```

After denoising in transformed domain, apply exact unbiased inverse (Makitalo & Foi,
2011). The noise profile already provides the `a` (gain) and `b` (sigma_read^2)
parameters needed.

**Alternative:** Adapt wavelet threshold per coefficient based on local signal level:
`T(x) = k * sqrt(a*x + b)`. Avoids forward/inverse transform but requires spatially
varying thresholds.

### 6.4 Operating Domain: Linear RAW

Denoising in linear space (before gamma) is correct because:
1. Noise model is simplest (Poisson-Gaussian holds directly).
2. Variance stabilisation via GAT is clean.
3. No gamma-induced bias (`gamma(mean(x)) != mean(gamma(x))`).
4. Output remains truly linear for downstream DNG.


## 7. Film Grain: The Artistic Noise Approach

### 7.1 Digital Noise vs Film Grain

| Property              | Digital Sensor Noise                | Film Grain                              |
|-----------------------|-------------------------------------|-----------------------------------------|
| **Spectrum**          | White (flat PSD) + structured banding | Band-limited, peaked at mid-frequencies |
| **Minimum size**      | Single pixel                        | 2-8 pixel clumps                        |
| **Spatial correlation** | Uncorrelated pixel-to-pixel       | Positively correlated (clumps)          |
| **Isotropy**          | Often anisotropic (Bayer, banding)  | Isotropic                               |
| **Luminance correlation** | **Worst in shadows** (low SNR) | **Peak in mid-tones**, recedes in shadows and highlights |
| **Distribution**      | Gaussian (Poisson approx.)          | Non-Gaussian (threshold process)        |

The luminance correlation difference is the most important reason digital noise looks
"ugly" while film grain looks "organic" — digital noise attacks shadows where the eye
is most sensitive to it, while film grain peaks in mid-tones where it is least
objectionable and recedes in both extremes.

### 7.2 Grain Synthesis Algorithms

**Spectral synthesis (simplest practical approach):**
1. Generate white Gaussian noise.
2. Band-pass filter in frequency domain to match target grain PSD.
3. Apply luminance-dependent gain curve (peak in mid-tones).
4. Optionally apply nonlinear transfer for non-Gaussian distribution.
5. Blend with image.

**Auto-regressive model (AV1 film grain):**
- Generate spatially correlated noise via AR process.
- AR coefficients control grain size and shape.
- Scale by luminance-dependent function.
- Used in AV1/HEVC codecs for grain preservation. Clean, well-tested code.

**Poisson/Boolean random set (academic, most accurate):**
- Scatter random points (Poisson process) on image plane.
- Place grain shapes (random ellipsoids) at each point.
- Convolve with PSF. Naturally produces clumping.
- Key paper: Newson, Delon, Galerne (IPOL 2017), "A Stochastic Film Grain Model
  for Resolution-Independent Rendering."

**Photographic process simulation (Aurelien Pierre / darktable):**
- Model 3D emulsion volume of silver halide crystals.
- Simulate exposure and development probabilistically.
- Most realistic but computationally expensive.

### 7.3 Noise Reshaping Approaches

**Denoise-then-add-grain (conventional):**
- Fully denoise, then add synthetic grain on top.
- Creates a "plastic" look — grain floats above smooth base.

**Partial denoise + grain (better):**
- Remove only worst artifacts (banding, hot pixels, low-frequency mottle).
- Add reduced synthetic grain. Residual real noise blends with synthetic.
- Spectrally targeted: remove low-frequency and single-pixel noise, preserve mid-
  frequency band where grain lives.

**Wavelet-domain reshaping (recommended for raw-mono):**
1. Decompose with a trous wavelet.
2. Per scale:
   - Coarsest scales: aggressive denoise (remove banding, mottle).
   - Mid-frequency scales (grain frequency): light denoise + grain injection.
   - Finest scale: moderate denoise (remove hot pixels, single-pixel noise).
3. Apply luminance-dependent gain to grain component:
   - Suppress in shadows (unlike digital noise).
   - Peak in mid-tones (like real film).
   - Reduce in highlights (like real film).
4. Reconstruct.

**Why combined is better than sequential:**
- No plastic look — mid-frequency texture always populated.
- Detail preservation — aggressive denoising only where noise is problematic.
- Spectral correctness — grain at correct frequency band via wavelet scales.
- Efficiency — one transform, one pass.

### 7.4 Film Stock Parameters

| Film Stock      | Dominant Scale | RMS Intensity | Shadow Floor | Mid-tone Peak | Highlight Ceiling | Size Variance |
|-----------------|----------------|---------------|--------------|---------------|-------------------|---------------|
| T-Max 100       | Scale 1        | 0.008         | 0.15         | 0.45          | 0.10              | Narrow        |
| T-Max 400       | Scale 1-2      | 0.014         | 0.20         | 0.50          | 0.15              | Narrow        |
| HP5+ 400        | Scale 2        | 0.016         | 0.22         | 0.50          | 0.18              | Medium        |
| Tri-X 400       | Scale 2        | 0.018         | 0.25         | 0.55          | 0.20              | Wide          |
| Delta 3200      | Scale 2-3      | 0.028         | 0.30         | 0.55          | 0.25              | Wide          |
| Tri-X push +2   | Scale 2-3      | 0.030         | 0.35         | 0.60          | 0.30              | Wide          |

Values are starting points for tuning (assume 24MP image). "Scale" refers to a trous
wavelet levels. "Size variance" = bandwidth of the band-pass filter (narrow = T-grain
films with uniform clump size, wide = traditional cubic-grain films).

Key parameters per film stock:
- **Grain size** (center frequency): spatial scale of clumps.
- **Grain size variance** (bandwidth): narrow = T-grain, wide = traditional.
- **RMS intensity**: overall amplitude.
- **Luminance response curve**: grain intensity as f(luminance). Defined by shadow
  floor, mid-tone peak position, and highlight ceiling.

### 7.5 Film Stock Character Notes

**Kodak Tri-X 400:** Medium clumps, classic "gritty" photojournalistic look. Peak
grain in Zone V-VI. Grain increases dramatically with push processing. The most
iconic B&W grain.

**Ilford HP5+ 400:** Similar to Tri-X but slightly finer, more "rounded" clumps with
softer edges. More continuous tonal texture vs Tri-X's discrete punchy grain.

**Kodak T-Max 100/400:** Tabular (T-grain) crystals produce very fine, uniform grain.
Narrow size distribution creates "regular" texture. Clean, modern, clinical look.
T-Max 100 is nearly grainless at moderate enlargements.

**Ilford Delta 3200:** Large prominent clumps. Atmospheric, moody. Actually ISO 1000
designed for push processing — grain at EI 3200 is characteristic.

### 7.6 Open Source Grain Implementations

- **AV1 codec (aom):** `av1/decoder/grain_synthesis.c` — AR-process noise with
  luminance scaling. Clean C, well-tested. Most practical reference.
- **Newson et al. (IPOL 2017):** Stochastic grain model, resolution-independent.
  Reference implementation via IPOL journal. Most rigorous academic model.
- **darktable:** `iop/grain.c` — simplex noise with luminance modulation. Simple
  but functional.
- **libplacebo/mpv:** AV1 film grain synthesis (both AOM and H.274 models).
- **FFmpeg:** `grain_apply` filter implements SMPTE H.274 film grain standard.
- **PLAN.md already references** the IPOL paper and Aurelien Pierre's crystallographic
  grain synthesis.


## 8. Existing Infrastructure in raw-mono

The following components already exist and can be directly reused:

- **A trous wavelet decomposition:** `src/wavelet_utils.cpp` — `atrous_blur()`,
  B3-spline kernel, separable implementation. Used by residual fusion and
  amaze-hybrid-wavelet fusion.
- **Noise profile database:** `include/raw_mono/noise_profile.h` — Poisson-Gaussian
  coefficients `(a, b)` per R/G/B channel, matched by camera maker/model/ISO from
  darktable's noiseprofiles.json.
- **Per-channel noise model:** `NoiseCoeffs` struct provides `a[ch]` and `b[ch]`
  needed for GAT and noise-aware thresholds.
- **Colour-strength alpha map:** `wavelet_utils.cpp` — `compute_alpha_map()` can be
  repurposed for spatially varying denoising strength (denoise more in coloured
  areas where fusion blended fewer channels, less in neutral areas).
- **Noise-aware fusion thresholds:** Already adjust fusion parameters based on noise
  variance. The same infrastructure provides noise estimates.

**Gap to fill:**
- Wavelet thresholding/shrinkage functions (BayesShrink).
- GAT forward/inverse transforms.
- Noise sigma derivation for fused monochrome output.
- Denoising pipeline integration (CLI flags, stage orchestration).
- Film grain synthesis (noise generation + luminance modulation).
- Film stock preset definitions.


## 9. Recommended Implementation Roadmap

### Phase 1: Wavelet BayesShrink Denoising

The lowest-hanging fruit. Builds directly on existing infrastructure.

**Algorithm:**
1. Derive fused-output noise parameters from per-channel noise profile + fusion
   weights + WB gains.
2. Apply Generalised Anscombe Transform (GAT) to stabilise variance.
3. Decompose into 4-5 a trous wavelet scales.
4. Apply BayesShrink per scale: `T = sigma_n^2 / sigma_s` (adaptive soft threshold).
5. Optionally modulate threshold by alpha map (stronger in coloured areas).
6. Reconstruct + inverse GAT.

**CLI:** `--denoise <0.0-1.0>` (strength multiplier on threshold, 0 = off).

**Expected performance:** Sub-second for 16MP. Quality ~1.5-2.5 dB below BM3D but
adequate for subtle-to-moderate denoising. Fast enough to be default-on.

**Implementation effort:** ~200-400 lines of C++. Most infrastructure exists.

### Phase 2: Wavelet-Domain Noise Reshaping + Film Grain

The unique differentiator. No other FOSS monochrome tool does this.

**Algorithm:** Combined denoise+grain in wavelet domain (see section 7.3).

**CLI:** `--grain tri-x|hp5|tmax100|tmax400|delta3200` (film stock presets).
Additional: `--grain-strength <0.0-1.0>`, `--grain-size <fine|medium|coarse>`.

**Implementation effort:** ~400-600 lines on top of Phase 1.

### Phase 3: BM3D (Optional Premium Denoising)

For high-ISO work where wavelet denoising isn't sufficient.

**Approach:** Adapt IPOL reference implementation for float32 linear data. Apply GAT
before and inverse GAT after.

**CLI:** `--denoise-method bm3d` (vs default `wavelet`).

**Expected performance:** 5-15 seconds for 16MP with FFTW + OpenMP.

**Implementation effort:** Medium-high. ~1000-2000 lines, or integrate IPOL code.
FFTW dependency.

### Phase 4: ML Bayer-Domain Denoising (Future/Optional)

**Placement: before fusion (Stage 6.5), on 4-channel RGGB tensor.** This is the
state of the art for RAW denoising — the model sees all 4 CFA channels simultaneously
and learns cross-channel correlations, channel-specific noise levels, and how to
average intelligently. See section 2.3 Option C for rationale.

**Architecture:** NAFNet with ISO/noise conditioning (FiLM-style, as in RawRefinery)
is the recommended starting point. Input: `[B, 4, H/2, W/2]` RGGB via
`pixel_unshuffle`. Output: `[B, 4, H/2, W/2]` denoised RGGB. Conditioning input:
noise sigma derived from noise profile (more principled than raw ISO).

**Inference pipeline:**
1. Channel-normalised Bayer mosaic → `pixel_unshuffle` → `[4, H/2, W/2]` RGGB tensor.
2. Tile into 256x256 patches with 25% overlap.
3. Model inference with noise conditioning.
4. Blend overlapping tiles (cosine window).
5. `pixel_shuffle` → full-resolution denoised Bayer mosaic.
6. Feed into existing fusion pipeline (amaze-hybrid-wavelet).

**Expected benefits for downstream fusion:**
- Cleaner alpha map → better fusion decisions → more detail preserved.
- Scale 1 of the direct-AMaZE residual may become recoverable (currently dropped
  due to noise+CB contamination; with pre-denoised input the noise is reduced).

**Dependencies:** ONNX Runtime library (~50MB). Optional OpenVINO EP for Intel
hardware acceleration.

**CLI:** `--denoise-method ml` with `--denoise-model <path-to-onnx>`.

**Training:**
- Requires paired data: noisy RGGB Bayer → clean RGGB Bayer (same scene, tripod,
  high ISO vs low ISO). Process through raw-mono stages 1-6 only (normalisation,
  no fusion).
- 200-500 scenes x 2-3 ISO levels. Overnight training on rented GPU (~$5-10).
- Not feasible on Intel iGPU for NAFNet (32M params). A smaller model (DnCNN-style,
  550K params, modified for 4-channel input) would be feasible on iGPU.
- Export to ONNX for C++ integration.

### Phase 5 (Speculative): Joint ML Denoise + Monochrome Fusion

The most ambitious option: a single model that takes noisy RGGB Bayer and outputs
clean single-channel monochrome. See section 2.3 Option D.

**Architecture:** NAFNet with `in_channels=4, out_channels=1`. The model learns
to jointly denoise and fuse — discovering the optimal way to combine channels for
luminance while suppressing noise and Bayer grid artifacts.

**Training data:** Paired noisy RGGB → clean monochrome. Clean targets generated
by processing low-ISO RAW through the full raw-mono pipeline (fusion included).

**Trade-off:** Most powerful but replaces the hand-crafted fusion pipeline with a
learned black box. Harder to tune, debug, or understand. May be worth exploring
once Phases 1-4 establish baseline quality.


## 10. Key References

| Topic                | Paper/Source                                                              | Year |
|----------------------|---------------------------------------------------------------------------|------|
| BM3D                 | Dabov et al., "Image denoising by sparse 3D transform-domain..."         | 2007 |
| NLMeans              | Buades et al., "A non-local algorithm for image denoising"               | 2005 |
| Wavelet shrinkage    | Donoho & Johnstone, "Ideal spatial adaptation via wavelet shrinkage"     | 1994 |
| BayesShrink          | Chang et al., "Adaptive wavelet thresholding for image denoising"        | 2000 |
| BLS-GSM              | Portilla et al., "Image denoising using scale mixtures of Gaussians"     | 2003 |
| Generalised Anscombe | Makitalo & Foi, "Optimal inversion of the generalised Anscombe transform" | 2011 |
| Noise estimation     | Donoho & Johnstone, "Ideal spatial adaptation"                           | 1994 |
| Sensor noise model   | Foi et al., "Practical Poissonian-Gaussian noise modeling"               | 2008 |
| Film grain (IPOL)    | Newson et al., "A Stochastic Film Grain Model..."                        | 2017 |
| Film grain (Pierre)  | Pierre, "Stochastic grain synthesis from crystallographic simulation"    | 2023 |
| DnCNN                | Zhang et al., "Beyond a Gaussian denoiser"                              | 2017 |
| DRUNet               | Zhang et al., "Plug-and-play image restoration with deep denoiser prior" | 2021 |
| FFDNet               | Zhang et al., "FFDNet: Toward a fast and flexible solution..."           | 2018 |
| IPOL BM3D impl.      | Lebrun, "An Analysis and Implementation of the BM3D Algorithm"           | 2012 |
| AV1 film grain       | AOM reference decoder, `grain_synthesis.c`                               | 2018 |
