# Option D: Joint ML Denoise + Monochrome Fusion

Date: 2026-02-13

A single neural network that takes noisy Bayer RGGB data and outputs a clean
full-resolution monochrome image, replacing the hand-crafted fusion pipeline.

```
RAW → pixel_unshuffle → [4, H/2, W/2] RGGB → ML model → [1, H, W] clean mono
```

## 1. Why This Is Interesting

Option D is the only approach that jointly optimises denoising and fusion. Every
other approach treats them as separate stages — denoise then fuse, or fuse then
denoise — which means neither stage can account for the other's behavior.

The core appeal: the model has access to all H x W sensor samples as 4 separate
channels, with their individual noise realisations. It can learn to:

- Exploit cross-channel noise independence (noise in R is independent of noise in
  G at the same spatial location) while preserving genuine inter-channel signal
  differences at colour edges.
- Weight channels by their noise level (R and B are amplified ~2x by white balance,
  so they're noisier than G — the model learns to trust G more in noisy conditions).
- Suppress Bayer grid artifacts without a hand-tuned alpha map (which is itself
  noise-contaminated at high ISO).
- Recover fine detail that the current pipeline discards (scale 1 of the
  direct-AMaZE residual is dropped because it's dominated by noise + checkerboard
  artifacts; a joint model could learn to separate detail from artifacts).

This is exactly what raw-mono's mission statement describes: "treating every Bayer
pixel as a direct luminance sample and fusing them intelligently." The model just
learns the fusion function from data.


## 2. Model Architecture

### 2.1 No Existing Pretrained Model Works

Existing denoisers are either:
- **Grayscale (1→1)**: DnCNN, FFDNet, DRUNet grayscale variants. "Grayscale" means
  both input AND output are single-channel. They're symmetric architectures.
- **Colour (3→3)**: NAFNet, SCUNet, Restormer. Operate on RGB.
- **RAW denoisers (4→4)**: Operate on RGGB and output RGGB. Still need fusion after.

Option D needs an **asymmetric** model: 4 channels in, 1 channel out. No pretrained
model does this. Must be trained from scratch.

### 2.2 Architecture Is Trivially Modified

The change is only in the first and last convolutional layers:

```
Standard grayscale:  Conv(1→64) → [internal blocks] → Conv(64→1)
Standard RGB:        Conv(3→64) → [internal blocks] → Conv(64→3)
Option D:            Conv(4→64) → [internal blocks] → Conv(64→1) + upsampling
```

The entire internal architecture (residual blocks, attention, normalisation) stays
identical. Any of the standard architectures can be adapted.

### 2.3 Recommended Architecture: NAFNet

| Architecture | Quality     | CPU Speed | Params | Best fit? |
|-------------|-------------|-----------|--------|-----------|
| NAFNet      | Excellent   | Fast      | 4-17M  | **Yes**   |
| DRUNet      | Very good   | Moderate  | 32M    | Yes       |
| DnCNN       | Good        | Very fast | 550K   | Prototype |
| Restormer   | State-of-art| Slow      | 26M    | No (CPU)  |

NAFNet is the best balance of quality and CPU inference speed:
- **SimpleGate**: replaces nonlinear activations (ReLU, GELU) with element-wise
  multiplication of channel-split halves. Fast, effective, no activation function.
- **Simplified Channel Attention (SCA)**: lightweight attention mechanism.
- **LayerNorm**: stable training.
- **FiLM-style noise conditioning**: add a continuous noise-level input
  (sigma from noise profile) via learned affine transform `alpha * x + beta`.
  One model handles all noise levels. (Pattern from RawRefinery.)

### 2.4 Output Resolution: The Upsampling Question

Input is `pixel_unshuffle`'d Bayer: 4 x H/2 x W/2.
Output should be: 1 x H x W (full-resolution monochrome).

**This is NOT super-resolution. No pixels are synthesised.**

Sample count:
- Input:  4 x H/2 x W/2 = H x W total samples
- Output: 1 x H x W     = H x W total samples
- Ratio: **1:1**

Super-resolution goes from H/2 x W/2 to H x W — a 4:1 deficit that requires the
model to hallucinate plausible detail. That's not what's happening here. The model
has exactly as many input samples as output pixels.

The "upsampling" is really **spatial rearrangement + learned combination**. The 4
quarter-resolution planes each contain real sensor measurements at different spatial
positions within each 2x2 Bayer cell:

```
Full-res Bayer grid:          pixel_unshuffle into 4 planes:
R G R G R G                   Plane 0 (R):  R R R    Plane 1 (G1): G G G
G B G B G B        →          Plane 2 (G2): G G G    Plane 3 (B):  B B B
R G R G R G                   (each at H/2 x W/2)
G B G B G B
```

The network processes all 4 planes jointly, then the final layer uses `pixel_shuffle`
(or transposed convolution) to interleave its output features back onto the full-res
grid — the exact inverse of `pixel_unshuffle`. The model learns the optimal way to
combine the 4 samples that contribute to each output pixel, considering spatial
neighbours for edge awareness and noise suppression.

This is exactly what AMaZE-hybrid-wavelet fusion already does — takes H x W Bayer
samples, produces H x W mono pixels, 1:1. The difference is the combination function
is learned from data rather than hand-designed.


## 3. Training Data

### 3.1 The Ground Truth Problem

What is a "perfect" monochrome conversion of a Bayer image? This is the core
philosophical question. Options for obtaining ground truth:

#### Option GT-A: Synthetic from Clean RGB Images (Cheapest)

1. Take a large clean RGB image dataset (DIV2K: 1000 images, Flickr2K: 2650 images).
2. Convert to luminance: `Y = 0.2126R + 0.7152G + 0.0722B` → ground truth mono.
3. Simulate Bayer mosaic from original RGB (sample R at R sites, G at G sites, etc.).
4. Add synthetic Poisson-Gaussian noise → noisy input.

**Pro:** Thousands of images, free, no data collection.
**Con:** CFA simulation is imperfect (see section 3.2). Luminance formula bakes in
a design choice. Ground truth has never been through a real sensor.

#### Option GT-B: Self-Supervised from raw-mono's Pipeline (Knowledge Distillation)

1. Collect low-ISO RAW files (real sensor data, real CFA).
2. Process through AMaZE-hybrid-wavelet fusion → ground truth mono.
3. Add synthetic noise to the original Bayer data → noisy input.

**Pro:** Real CFA, ground truth matches raw-mono's existing quality baseline.
**Con:** Model's ceiling is the existing pipeline's quality. Noise is still synthetic.

#### Option GT-C: DxO PureRAW Distillation

1. Take real RAW files (MIT-Adobe FiveK: 5000 RAW files, own cameras).
2. Process through DxO PureRAW → denoised RGB.
3. Convert DxO RGB to luminance → ground truth mono.
4. Original noisy RAW Bayer → noisy input.

**Pro:** Best-in-class denoising quality as ground truth. Real CFA, real noise.
No synthetic noise simulation needed. Every RAW file is a training pair.
**Con:** DxO applies lens corrections (distortion, CA, vignetting) that break
spatial correspondence — mitigable at patch scale (128-256px) where geometric
distortion is sub-pixel. DxO optimises for colour, not mono — the model learns
luminance quality constrained by colour-preservation decisions. Luminance
conversion formula adds another design variable. DxO's aesthetic becomes the
model's ceiling.

#### Option GT-D: Real Paired Captures (Highest Quality, Hardest)

1. Shoot identical scenes: low ISO (clean) + high ISO (noisy), tripod, static.
2. Low-ISO processed through pipeline → ground truth.
3. High-ISO raw Bayer → noisy input.

**Pro:** Real noise, real CFA, real everything.
**Con:** Expensive to collect at scale. Requires careful alignment. Motion between
shots (wind, vibration) creates misaligned pairs.

#### Option GT-E: Noise2Noise (No Clean Target Needed)

1. Shoot two independent noisy captures of the same scene (two high-ISO frames).
2. Train on pairs of (noisy1, noisy2) — the model learns to predict the common
   signal, since noise is independent between frames.

**Pro:** No clean reference needed. 100% real noise.
**Con:** Requires two shots per scene (burst mode works). Lower quality ceiling
than supervised training with clean targets.

### 3.2 CFA Simulation: How Accurate Is It?

When synthesising a Bayer mosaic from a clean RGB image, you sample R at red pixel
positions, G at green positions, B at blue positions. This is accurate for the
spatial sampling pattern but misses:

1. **The RGB image has been processed.** It was demosaiced, white-balanced, tone-
   mapped, and colour-corrected. Inverting all of that ("unprocessing") is
   approximate. The reconstructed Bayer data doesn't match what the sensor would
   have actually captured.

2. **Spectral response curves vary per sensor.** The R/G/B filter transmittances
   differ between cameras. A Canon 5D's red pixels see a different spectral band
   than an Olympus E-M10's. Simulated Bayer from generic RGB ignores this.

3. **Inter-channel crosstalk.** Real Bayer sensors have optical crosstalk between
   adjacent pixels (light from the "red" scene area leaks into adjacent green/blue
   pixels through microlens diffraction). Simulated Bayer has none.

4. **Optical low-pass filter (OLPF).** Many cameras blur the image slightly before
   the sensor to reduce aliasing. This spatial correlation is absent in simulated
   Bayer data.

**Bottom line:** CFA simulation from RGB is a reasonable approximation for training
but introduces a domain gap. Starting from real RAW files (Options GT-B through GT-E)
avoids this entirely.

### 3.3 Noise Simulation: How Realistic Is It?

#### What the Poisson-Gaussian model captures well

The physics is genuinely well-understood:

```
noisy_pixel = poisson(photon_count) / gain + gaussian(0, sigma_read)
```

- **Shot noise** (Poisson): from photon counting statistics. This is quantum
  mechanics — not an approximation, it's the actual physical process. Very accurate.
- **Read noise** (Gaussian): thermal + electronic noise from readout. Well-
  characterised per camera. Parameters available in darktable's noiseprofiles.json,
  already implemented in noise_profile.h.

For a well-exposed image, this model is very accurate. It's the standard model used
by every camera manufacturer for sensor characterisation.

#### What it misses

| Noise source                   | In model? | Impact                          |
|-------------------------------|-----------|----------------------------------|
| Shot noise (photon counting)  | Yes       | Dominant at high signal          |
| Read noise (electronics)      | Yes       | Dominant at low signal           |
| Fixed pattern noise (per-pixel)| **No**   | Visible in long exposures/shadows|
| Row/column banding            | **No**    | Visible at high ISO, some cameras|
| Dark current non-uniformity   | **No**    | Minor for short exposures        |
| Hot/dead pixels               | **No**    | Sparse, usually handled separately|
| Spatial correlations (readout)| **No**    | Subtle but real                  |
| Quantisation (12/14-bit)      | **No**    | Negligible                       |

The key gap: the Poisson-Gaussian model treats noise as **spatially independent** —
each pixel's noise is drawn independently. Real sensor noise has subtle spatial
structure: banding from row-by-row readout, correlated noise from shared amplifiers,
fixed pattern noise from manufacturing variation.

#### The domain gap in practice

This is well-studied. The honest summary:

- Models trained on **simple Gaussian (AWGN)** generalise poorly to real images.
- Models trained on **Poisson-Gaussian** with realistic parameters generalise
  **reasonably well** but there's a measurable gap.
- Models trained on **real noise pairs** perform best on real data from similar
  cameras.
- The gap is largest for **structured noise** (banding, fixed patterns) that the
  synthetic model doesn't capture.

Brooks et al. (CVPR 2019, "Unprocessing Images for Learned Raw Denoising")
measured this gap and found that realistic Poisson-Gaussian simulation gets ~80-90%
of the way to real-noise-trained performance.

#### Mitigations

1. **Camera-specific noise calibration.** Use actual E-M10/etc. noise profile from
   darktable rather than generic values.
2. **Fine-tune on real pairs.** Train on synthetic first (cheap, abundant), then
   fine-tune on a small set of real pairs. Even 50-100 real pairs close most of the
   gap.
3. **Structured noise augmentation.** During training, randomly add simulated
   banding (row/column offsets) and fixed-pattern noise. Not physically exact but
   teaches the model that noise can have spatial structure.
4. **Noise2Noise.** Train on pairs of independently noisy images (two high-ISO
   shots of the same scene). 100% real noise, no clean reference needed.

### 3.4 Camera Dependence

The model can be camera-independent, with caveats:

- **Noise characteristics** vary per sensor, but the Poisson-Gaussian model with
  varying parameters covers the range. Training with diverse gain/read_noise values
  generalises across cameras.
- **Noise-level conditioning** (FiLM modulation) helps — the model receives noise
  sigma as continuous input rather than estimating it from the image.
- **Bayer pattern orientation** (RGGB vs GRBG vs BGGR vs GBRG) — always rotate to
  RGGB before inference (pattern is known from LibRaw metadata).
- **Colour filter spectral response** varies per sensor. Affects how much luminance
  information each channel carries. Training on diverse cameras helps; camera-
  specific fine-tuning helps more.

A single camera-independent model trained on diverse data is a solid baseline.
Fine-tuning on data from a specific camera improves results further.

### 3.5 Existing Datasets

| Dataset          | Size                  | Contains RAW? | Use for                  |
|------------------|-----------------------|---------------|--------------------------|
| DIV2K            | 1000 images, 2K res   | No            | GT-A (synthetic CFA)     |
| Flickr2K         | 2650 images, 2K res   | No            | GT-A (synthetic CFA)     |
| MIT-Adobe FiveK  | 5000 images           | **Yes** (RAW) | GT-B, GT-C (real CFA)    |
| RAWNIND           | 2831 paired RAW images| **Yes** (RAW) | GT-D (real noise pairs)  |
| SIDD             | 30000 pairs           | Partially     | Reference (phone cameras)|

### 3.6 Recommended Data Strategy

**Phase 1 — Quick prototype (synthetic):**
Use DIV2K + Flickr2K. Synthetic CFA + Poisson-Gaussian noise. Fast to set up,
validates the full pipeline (training → ONNX export → C++ inference). Accept the
domain gap for now.

**Phase 2 — Real RAW data:**
Use MIT-Adobe FiveK RAW files + own camera files. Real CFA, synthetic noise added
at varying levels. Process low-ISO versions through raw-mono pipeline → ground
truth. Much more realistic than Phase 1.

**Phase 3 — DxO distillation (optional):**
Process the same RAW files through DxO PureRAW. Use DxO output (converted to
luminance) as alternative ground truth. The model bootstraps noise handling from
DxO's quality. Later fine-tune with raw-mono's own pipeline output as ground truth
so the model's monochrome aesthetic is defined by raw-mono, not DxO.

**Phase 4 — Real noise pairs (optional):**
Collect tripod shots: same scene at ISO 200 + ISO 3200/6400/12800. Fine-tune on
these for maximum real-world performance. Even 50-100 scenes (x 2-3 ISO levels)
substantially closes the synthetic-to-real gap.


## 4. Training Practicalities

### 4.1 GPU Requirements

For NAFNet-scale (~4M params), 3650 training images with augmentation:

| GPU        | Approx. time | Rental cost/hr        | Total cost |
|-----------|-------------|------------------------|------------|
| RTX 3090  | 12-20 hours | ~$0.25 (Vast.ai)       | ~$3-5      |
| RTX 4090  | 8-14 hours  | ~$0.45 (Vast.ai)       | ~$4-6      |
| A100      | 4-8 hours   | ~$1.50 (RunPod)        | ~$6-12     |
| T4 (Colab)| 24-36 hours | ~$0 (free tier)        | $0         |

VRAM needed: ~6-8 GB at batch size 8, 256x256 patches. A modest GPU suffices.

**Training is the only part that needs a GPU.** Inference runs on CPU/iGPU via
ONNX Runtime.

Google Colab free tier with a T4 is viable for a first experiment (slow, session
time limits, needs checkpointing to survive disconnects).

Practical recommendation: rent an RTX 3090 on Vast.ai or RunPod for one day.
Budget $10 for several training runs with hyperparameter iteration.

### 4.2 Training Configuration (Starting Point)

```yaml
model:
  architecture: NAFNet (modified)
  in_channels: 4    # RGGB from pixel_unshuffle
  out_channels: 1   # monochrome, upsampled via pixel_shuffle
  width: 32         # base channel width
  blocks: [2, 2, 4, 8]  # encoder block counts per stage
  conditioning: FiLM  # noise-level input via affine modulation

data:
  patch_size: 256
  batch_size: 8
  augmentation: [random_crop, horizontal_flip, vertical_flip, rotate_90]
  noise_range: [sigma_min, sigma_max]  # from noise profiles, ISO 100-25600

training:
  optimizer: AdamW
  learning_rate: 1e-3
  scheduler: cosine_annealing
  iterations: 200K-400K
  loss: L1 + 0.1 * LPIPS  # perceptual loss for texture preservation

export:
  format: ONNX
  opset: 17
  dynamic_axes: [height, width]  # variable input size
```

### 4.3 Inference Pipeline (C++)

```
1. Load raw Bayer mosaic (after stages 1-6: normalisation, WB, virtual colour filter)
2. Rotate Bayer pattern to RGGB if needed (known from LibRaw metadata)
3. pixel_unshuffle → [4, H/2, W/2] RGGB tensor
4. Compute noise sigma from noise_profile.h (per-channel, derive aggregate)
5. Tile into 256x256 patches with 25% overlap (64px border)
6. For each tile:
   a. Run ONNX Runtime inference: model(tile, sigma) → [1, 512, 512] output
      (output is 2x input spatial resolution due to learned upsampling)
   b. Collect output tile
7. Blend overlapping output tiles (cosine window)
8. Result: [1, H, W] clean monochrome image
9. Continue to DNG/JPEG output (skip fusion — model replaced it)
```

Integration via ONNX Runtime C++ API. Optional OpenVINO execution provider for
Intel iGPU acceleration (2-5x speedup).

For a 4640x3472 image (Olympus E-M10):
- ~270 tiles at 256x256 with 25% overlap
- NAFNet inference: ~5-15ms per tile on CPU → ~2-4 seconds total
- With OpenVINO on Intel iGPU: ~1-2 seconds total


## 5. Comparison: Option D vs Pretrained DRUNet After Fusion

Before pursuing Option D, consider whether pretrained DRUNet after fusion is
sufficient. This comparison should inform the decision.

### DRUNet after fusion (the simple path)

```
RAW → AMaZE-hybrid-wavelet fusion → DRUNet(mono, sigma) → output
```

- Download pretrained grayscale weights (published by authors, KAIR repository).
- Export to ONNX, integrate into raw-mono.
- **Working in days, not weeks. No training, no GPU rental.**
- DRUNet handles non-Gaussian noise reasonably well.
- Fusion already partially denoises (AMaZE smoothing + scale 1 drop).

### What Option D theoretically gains

1. **Cleaner noise model at input.** After fusion, noise is complex — AMaZE
   interpolation, wavelet decomposition, bilateral weighting, alpha blending all
   transform noise in spatially-varying, hard-to-characterise ways. Before fusion,
   each Bayer channel has clean Poisson-Gaussian noise. Denoising well-characterised
   noise is easier.

2. **No fusion artifacts from noisy data.** The alpha map in AMaZE-hybrid-wavelet
   is computed from noisy data. At high ISO, the alpha map itself is noisy, causing
   wrong blending decisions. Option D has no alpha map.

3. **More information available.** The model sees 4 separate channels with
   independent noise realisations. It can exploit the fact that noise is independent
   across channels while signal is correlated. After fusion, this cross-channel
   information is already baked in and can't be recovered.

4. **Detail recovery.** Scale 1 of the direct-AMaZE residual is dropped because
   it's dominated by noise + checkerboard artifacts. A joint model might learn to
   separate recoverable detail from artifacts.

### Honest assessment

The practical advantages may be small for typical use (ISO 800-3200). They matter
most in extreme cases (ISO 12800+, deep shadows) where noise dominates and fusion
decisions are most error-prone.

The synthetic training data domain gap might negate the theoretical advantage of
seeing raw Bayer data — you're trading "denoiser sees post-fusion noise" for
"denoiser was trained on simulated noise."

**Recommended approach:** Try DRUNet after fusion first. It costs days of work,
zero dollars, and gives a concrete baseline. Then evaluate: where does it fail?

- If it fails from fusion artifacts at high ISO → real case for Option D.
- If it fails from residual noise → maybe just need better noise estimation.
- If it looks good enough → done.

Option D is the theoretically optimal long-term goal. Pretrained DRUNet after
fusion is the experiment that tells you whether you actually need it.


## 6. Risks and Open Questions

### 6.1 Risks

- **Black box.** The model replaces a hand-tuned fusion pipeline with a learned
  function. Harder to debug, tune, or understand why a particular image looks wrong.
  No knobs to adjust per-image (except noise sigma).

- **Training data defines quality ceiling.** If the ground truth mono images are
  suboptimal (wrong luminance formula, DxO's colour-oriented choices, etc.), the
  model inherits those limitations.

- **Domain gap.** Synthetic CFA + noise vs real sensor data. Mitigable but always
  present unless training on real RAW pairs.

- **Generalization across cameras.** A model trained on one sensor's characteristics
  may not perform optimally on another. Noise-level conditioning helps but doesn't
  fully solve sensor-specific spectral response differences.

### 6.2 Open Questions

- **Luminance formula.** What defines "correct" monochrome conversion for the ground
  truth? Equal-weight channels? Rec.709 luminance? Perceptual? Should the model
  learn this, or should it be a design choice baked into training data?

- **Edge handling.** How well does the model preserve edges vs the hand-crafted
  pipeline? The alpha map / edge-directed interpolation in AMaZE is specifically
  designed for edge preservation. Can a generic architecture match this?

- **Virtual colour filter interaction.** raw-mono applies a virtual colour filter
  (stage 4) that re-weights Bayer channels before fusion. Does the model need to
  be trained with various filter settings, or does noise conditioning subsume this?

- **Perceptual quality vs PSNR.** The model optimised for L1/MSE loss may over-
  smooth textures. LPIPS perceptual loss helps but adds complexity. What's the right
  loss balance for monochrome photography where texture and micro-contrast matter?

- **Inference on different image sizes.** NAFNet uses LayerNorm — does it generalise
  across image resolutions? Tile-based inference mitigates this (fixed tile size)
  but border effects may vary.


## 7. Implementation Phases (If Pursuing Option D)

### Phase D-1: Prototype with DnCNN (Synthetic Data)
- Simplest architecture (17-layer plain CNN, ~550K params).
- Modify to 4→1 channels with pixel_shuffle output.
- Train on DIV2K + Flickr2K with synthetic CFA + noise.
- Validate full pipeline: training → ONNX export → C++ inference.
- **Goal:** Prove the pipeline works end-to-end, not quality.

### Phase D-2: NAFNet with Real RAW Data
- Switch to NAFNet architecture with FiLM noise conditioning.
- Train on MIT-Adobe FiveK RAW files + own camera RAW files.
- Ground truth: low-ISO → raw-mono pipeline → mono.
- Noisy input: same Bayer data + synthetic noise at varying levels.
- **Goal:** Camera-quality output, real CFA.

### Phase D-3: DxO Distillation (Optional)
- Process same RAW files through DxO PureRAW.
- Train on [noisy RAW, DxO luminance] pairs.
- Bootstraps noise handling from DxO's quality.
- Fine-tune with raw-mono pipeline output as ground truth.
- **Goal:** DxO-level noise handling + raw-mono's monochrome aesthetic.

### Phase D-4: Real Noise Pairs (Optional)
- Collect tripod shots: ISO 200 + ISO 3200/6400/12800.
- Fine-tune on real noise pairs for maximum real-world performance.
- **Goal:** Close the synthetic-to-real domain gap.

### Phase D-5: Evaluation and Comparison
- Compare against: pretrained DRUNet after fusion, wavelet BayesShrink, BM3D.
- Test on: low ISO (should be nearly no-op), moderate ISO (detail preservation),
  high ISO (aggressive denoising), extreme ISO (12800+).
- Evaluate: PSNR, SSIM, LPIPS, and subjective visual quality on real photos.
- **Decision point:** Is Option D worth keeping, or is DRUNet after fusion sufficient?
