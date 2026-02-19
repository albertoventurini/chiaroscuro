# Idea: Learned Bayer-to-Mono via Lightweight CNN

## Summary

Replace the demosaic → colour filter → desaturate pipeline with a single
learned CNN that maps directly from a local Bayer mosaic patch to monochrome
luminance, conditioned on desired colour filter weights and noise level. The
network jointly learns demosaicing and channel mixing end-to-end, eliminating
the sequential error accumulation that causes checkerboard artifacts,
CFA-frequency contamination in hybrid diffs, and gain-map noise.

Denoising remains a separate downstream step (BM3D). Demosaicing is a local
problem (5-15px radius) — a good fit for a small CNN. Denoising done well is a
non-local problem — BM3D matches similar patches across the entire image, an
operation that requires global context no small CNN can replicate. The noise σ
input to the CNN controls interpolation robustness under noise (how much to
trust individual pixels vs priors), not denoising strength.

## Motivation

### The channel mixer problem

raw-mono's core pipeline converts Bayer CFA data to monochrome luminance. For
neutral (no colour filter) images, several fusion modes work well. But
simulating a **colour filter** (the digital equivalent of a physical red/orange/
green/yellow filter in front of the lens) has proven architecturally difficult:

1. **Bayer-domain gain** (`apply_colour_filter`): Multiply each pixel by its
   channel weight before demosaicing. Works for non-hybrid modes, but breaks
   hybrid modes because the direct readout sees per-pixel CFA modulation while
   the demosaiced base averages it away. The hybrid diff contains a systematic
   CFA-frequency artifact at every pixel. (DEVLOG 2026-02-16)

2. **Weighted desaturation**: Keep Bayer data neutral, demosaic normally, apply
   filter weights during RGB→mono desaturation. Clean, but the filter only
   affects the tonal rendering — not the wavelet detail injection in
   hybrid-wavelet modes. Less physically accurate than a real filter.

3. **Post-fusion gain map** (`compute_colour_gain_map`): Fuse on neutral data,
   compute `gain = weighted_lum / neutral_lum` from demosaiced RGB, multiply.
   Works, but the gain map carries per-pixel noise from the demosaicer that
   must be cleaned up by BM3D downstream. (DEVLOG 2026-02-16, "v6" approach)

None of these approaches are fully satisfying. They all stem from the same
fundamental tension: the pipeline has separate stages (demosaic, filter, fuse,
denoise) that make conflicting assumptions about the data.

### The checkerboard problem

The native demosaicer's checkerboard artifacts have resisted extensive
post-filtering efforts (DEVLOG 2026-02-19). The root cause: interpolation
errors at edges create CFA-frequency artifacts that are entangled with genuine
high-frequency detail. Post-filtering cannot separate them without collateral
damage. AMaZE is better but still imperfect, and the hybrid-wavelet
architecture inherits whatever artifacts the base demosaicer produces.

### The sequential pipeline problem

The current pipeline is:

    Bayer → WB → colour filter → demosaic → desaturate → denoise → sharpen

The demosaic and colour filter stages interact badly (see above), and each
stage operates on the output of the previous one. A joint model that maps
directly from Bayer to mono for the demosaic + filter + desaturate stages
sidesteps these interactions. Denoising stays downstream — it's a different
class of problem (non-local) that benefits from a dedicated algorithm (BM3D).

## Approach: Conditional CNN

### Conceptual model

A physical colour filter modifies the spectral sensitivity of each sensor
pixel. For a Bayer sensor, this changes the effective gain per CFA channel.
The result is that the same scene produces different raw values depending on
the filter. A monochrome conversion from filtered data is simply a weighted
linear combination of the colour channels — but because we only observe one
channel per pixel (the CFA mosaic), we need to estimate the others from
neighbours.

This is exactly what a CNN with a local receptive field does: it looks at a
patch of mosaic data and predicts the luminance at the centre pixel. The
filter weights and noise level are conditioning inputs that modulate the
network's behaviour.

### Input representation

The standard approach for learned demosaicing (Gharbi et al. 2016, "Deep Joint
Demosaicking and Denoising") packs the Bayer mosaic into 4 half-resolution
planes, one per CFA position. For a 2×2 RGGB pattern on a sensor of size
H × W, this produces 4 planes of size (H/2) × (W/2):

    Plane 0 (R):  mosaic[2i,   2j  ]
    Plane 1 (Gr): mosaic[2i,   2j+1]
    Plane 2 (Gb): mosaic[2i+1, 2j  ]
    Plane 3 (B):  mosaic[2i+1, 2j+1]

This eliminates the CFA spatial structure — the network sees 4 "colour" channels
at half resolution rather than 1 channel with a periodic pattern. The output is
a single full-resolution luminance plane (H × W), so the network also learns to
upscale 2×.

Alternatively, the network can operate at full resolution with explicit CFA
position encoding (4 binary masks concatenated as channels). This avoids the
resolution mismatch but requires the network to learn the CFA pattern. Both
approaches are established in the literature; the half-resolution packing is
simpler and more common.

### Conditioning inputs

Two scalar conditioning signals control the network's behaviour:

**1. Colour filter weights** — 3 floats (R, G, B), normalised to sum to 1.
Neutral is (0.33, 0.33, 0.33) or Rec.709 (0.2126, 0.7152, 0.0722). A red
filter might be (0.7, 0.2, 0.1). These are continuous inputs, so the trained
model generalises to any filter — no retraining needed.

**2. Noise level (option B only)** — 1 float, the estimated noise standard
deviation (σ) in normalised [0, 1] units. Not used in option A.

This can come from:
- The Poisson-Gaussian noise model: `σ² = a·μ + b` (from darktable profiles)
- A global frequency-domain estimate (analyse high-frequency energy in flat regions)
- A simple proxy like `log(ISO / base_ISO)`

The noise level tells the network how much to trust individual pixel values vs
learned interpolation priors. At σ ≈ 0 (low ISO, clean data) the network can
rely heavily on each pixel's actual value. At high σ it should lean more on
neighbour-based interpolation. This is *not* a denoising control — BM3D handles
actual noise removal downstream. The σ input prevents the demosaic from
amplifying noise (e.g. by trusting a noisy R pixel too much when estimating
luminance at that site).

### Conditioning mechanism: FiLM

Feature-wise Linear Modulation (Perez et al. 2018) is the standard way to
inject conditioning into a CNN. After each convolutional layer, the feature maps
are scaled and shifted by learned functions of the conditioning vector:

    FiLM(F, c) = γ(c) ⊙ F + β(c)

where `c = [w_R, w_G, w_B]` is the conditioning vector (3D for option A; 4D
`[w_R, w_G, w_B, σ]` for option B), and γ, β are learned linear projections
from c to the feature dimension. This lets the same spatial features be
reweighted for different filters without changing the convolutional weights.

### Architecture

Residual-block architecture with FiLM conditioning. The channel count `C` is
configurable — wider networks have more capacity but cost more at inference.
The default is C=128 (quality-first); C=96 or C=64 are practical alternatives
if inference time is a concern. All variants share the same depth (4 ResBlocks,
34×34 receptive field) and training pipeline — only the `--channels` CLI flag
differs.

```
Input:  4 × (H/2) × (W/2)          — packed Bayer planes (R, Gr, Gb, B)
Cond:   3 floats                    — [w_R, w_G, w_B]
        (option B adds a 4th: noise_sigma)

Projection:
  Conv2d(4, C, 1×1)             → LeakyReLU(0.1)

ResBlock 1 (layers 1-2):
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1)
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1) + skip
ResBlock 2 (layers 3-4):
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1)
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1) + skip
ResBlock 3 (layers 5-6):
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1)
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1) + skip
ResBlock 4 (layers 7-8):
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1)
  Conv2d(C, C, 3×3, pad=1)    → FiLM(cond) → LeakyReLU(0.1) + skip

PixelShuffle(2) on C channels  → C/4 × H × W
Conv2d(C/4, 1, 1×1)           → 1 × H × W  (luminance output)

Receptive field: 17×17 in half-res = 34×34 in full-res Bayer pixels
```

**Size variants** (4640×3472 image, naive estimate at ~100 GFLOPS / 8-core AVX2):

| Channels | Parameters | Weight file | Est. MACs | Est. time |
|----------|------------|-------------|-----------|-----------|
| 128      | ~1.2M      | ~4.8 MB     | ~4.8T     | ~48s      |
| 96       | ~680K      | ~2.7 MB     | ~2.7T     | ~27s      |
| 64       | ~300K      | ~1.2 MB     | ~1.2T     | ~12s      |

Times are rough upper bounds — im2col + BLAS, cache-friendly tiling, or FP16
can cut 2-3× in practice. Train at 128 for maximum quality; if inference is
too slow after benchmarking the real C++ code, retrain at 96 or 64 (same
pipeline, same `--channels` flag). Even 64ch with ResBlocks is better than the
original 4-layer design without skip connections.

A separate 1×1 projection maps from 4 Bayer planes to C feature channels
before the first ResBlock, so all skip connections operate on matching channel
dimensions (C → C). Each ResBlock adds a skip connection: the block's input
is added to its output after the second conv+FiLM+ReLU. This prevents gradient
vanishing in deeper networks and lets the network learn residual corrections
rather than the full mapping.

The PixelShuffle (sub-pixel convolution, Shi et al. 2016) upscales from
half-res to full-res without transposed convolution artifacts. The 1×1 final
conv produces the scalar luminance output.

**Receptive field analysis.** 8 layers of 3×3 convolutions give 17×17 receptive
field in the half-resolution domain, which corresponds to 34×34 Bayer pixels.
AMaZE uses ~30px diameter for direction detection, so 34×34 comfortably exceeds
this. The network has enough spatial context for complex edge structures,
texture boundaries, and gradual colour transitions.

**Training time.** ~1.2M parameters is small by ML standards. Training 200
epochs on DIV2K: ~30 min on an NVIDIA RTX 3060+, ~6-12 hours on CPU (8 cores).
CPU training is viable — run overnight, have weights in the morning. This is
a one-time cost per camera model. Training data volume does not need to
increase vs a smaller network; DIV2K (800 images × augmentation) is abundant.

**C++ inference.** 1.2M parameters is still feasible for hand-coded C++
inference. The ResBlock structure is repetitive (4 identical blocks), so the
code is a loop over blocks rather than separate layer implementations. The
weight file (~4.8 MB) is loaded at startup. No external ML library needed.

## Training

### Ground truth generation

The network needs (input, target) pairs where:
- **Input**: raw Bayer patch + filter weights
- **Target**: ideal monochrome luminance at full resolution (noise-free for
  option A; same noise as input for option B)

The CNN is a demosaicer + channel mixer. It must NOT learn to denoise — that
is BM3D's job downstream. The training procedure must reflect this: the ground
truth should contain the same noise as the input, so the network has no
incentive to smooth.

There are two viable approaches to noise handling during synthetic pre-training.
Both are documented here; the choice affects architecture and fine-tuning.

### Option A: noise-free synthetic pre-training (preferred)

The simplest approach: don't simulate noise at all during synthetic
pre-training. Use clean RGB images as-is.

1. Sample a filter weight vector `w = (w_R, w_G, w_B)` from realistic anchors
   (see below)
2. Compute ground truth mono: `L = w_R·R + w_G·G + w_B·B`
3. Simulate Bayer sampling with spectral crosstalk: apply a random 3×3
   crosstalk matrix (modelling real CFA dye overlap), then extract the mosaic
4. Pack the mosaic into 4 half-res planes → network input

No noise simulation, no noise σ conditioning. The conditioning vector is just
`[w_R, w_G, w_B]` (3 floats). The network learns pure demosaic + channel
mixing geometry on clean data.

Note: "noise-free" is relative. Standard training datasets (DIV2K, MIT-Adobe
FiveK) were captured with real cameras and contain some residual sensor noise
even at base ISO. This trace noise is not a problem — the network treats it as
part of the signal and passes it through, which is the correct behaviour.

**Trade-off:** simpler architecture and training, but the network has never seen
significant noise. Fine-tuning on real RAW data (which always contains noise)
must teach noise-robust interpolation. This requires a larger and more varied
fine-tuning set (see below).

### Option B: noisy synthetic pre-training (alternative)

Add synthetic Poisson-Gaussian noise during pre-training, but to BOTH the
input AND the ground truth (same noise realisation), so the network has no
incentive to denoise.

1. Sample a filter weight vector `w = (w_R, w_G, w_B)` from realistic anchors
2. Add Poisson-Gaussian noise at a random σ level to the full RGB image
   (all 3 channels at all pixels)
3. Compute ground truth mono from the noisy RGB:
   `L = w_R·R_noisy + w_G·G_noisy + w_B·B_noisy`
   (noisy, but perfectly demosaiced and filtered)
4. Simulate Bayer sampling with spectral crosstalk on the noisy RGB, then
   extract one channel per pixel
5. Pack the noisy mosaic into 4 half-res planes → network input

The conditioning vector includes noise level: `[w_R, w_G, w_B, σ]` (4 floats).
The σ input tells the network how much to trust individual pixel values vs
interpolation priors — NOT how much to denoise.

**Trade-off:** more complex training (noise simulation, σ conditioning, 4D FiLM
instead of 3D), but the network arrives at fine-tuning already noise-robust.
Fine-tuning is lighter (fewer images, low-ISO only). Use this option if
option A's fine-tuning proves insufficient.

### Synthetic pre-training: data pipeline

**Source images:** high-quality full-colour photographs in **lossless** formats
only (PNG, TIFF). NOT camera RAWs, and NOT JPEGs — JPEG compression introduces
blocking artifacts, colour banding in gradients, and mosquito noise around
edges, which the network would learn as "real image structure." Datasets like
DIV2K provide high-resolution PNG images. MIT-Adobe FiveK provides RAW+TIFF
pairs (use the TIFFs). These are sRGB; the training script converts them to
linear RGB (approximate gamma 2.2 decode).

**What we have:** a complete RGB image — all 3 channels at every pixel.

**What the network must learn:** given only one channel per pixel (the Bayer
mosaic), reconstruct the weighted sum of all three channels (the filtered
luminance). This is demosaicing + channel mixing in one step.

**Concrete pipeline for each training crop:**

1. Load an RGB image, extract a random 64×64 crop, convert to linear RGB.
2. Sample filter weights `w = (w_R, w_G, w_B)` from realistic anchors.
   Weights are normalised to sum to 1.
3. **Ground truth** = `w_R·R + w_G·G + w_B·B` at every pixel (64×64 mono).
   This is a channel mixer applied to the full RGB — exactly what a perfect
   demosaicer + weighted desaturation would produce. Because the weights sum
   to 1, the output stays in the same value range as the input channels.
4. **Input** = simulate Bayer CFA from the same RGB crop. Apply a random
   spectral crosstalk matrix (see below), then extract one channel per pixel
   (R at R sites, G at G sites, B at B sites). Pack into 4 half-res planes
   (32×32×4).
5. The network sees the mosaic + filter weights and must output the GT.

The filter weights act as a channel mixer: different weights produce different
ground truths from the same RGB crop. The network learns to reconstruct any
weighted combination, not just Rec.709 luminance.

**Spectral crosstalk simulation.** Real CFA colour filters are broad
overlapping dyes. A "red" photosite sees ~60-80% red but also ~15-25% green
and ~5-10% blue. The training script models this by applying a 3×3 crosstalk
matrix before CFA sampling: `sensor_rgb = rgb @ M.T`.

During pre-training, the crosstalk matrix is randomised within a realistic
range (diagonal-dominant, off-diagonal 3-25%). This makes pre-training
camera-agnostic — the network learns that CFA pixels see a mix of colours,
not just their nominal channel. For fine-tuning, crosstalk is not simulated;
real RAW data already contains the real sensor's crosstalk.

For a specific camera, the crosstalk matrix can be derived from the camera's
colour matrix: `M = cam_xyz[0:3] @ inv(srgb_from_xyz)`. raw-mono already has
`cam_xyz` per camera. This is useful if you want camera-specific pre-training
(see per-camera models below).

### Camera-specific fine-tuning: data pipeline

The synthetic data has a domain gap with real sensor data (real CFA spectral
crosstalk, pixel response non-uniformity, microlens behaviour, and noise
characteristics). Fine-tuning on real RAW data closes this gap.

**Source data:** (RAW file, DxO-processed TIFF) pairs from the target camera.

**Concrete pipeline:**

1. Shoot 50-100 images with the target camera at various ISOs (for option A)
   or 20-50 images at low ISO (for option B). Prioritise scene diversity.
2. Process each RAW through DxO PureRAW with **denoising OFF** and
   **sharpening OFF**. Export as **linear TIFF** (16-bit, no gamma curve).
   DxO is used strictly as a high-quality demosaicer — not a denoiser.
3. **Ground truth** = desaturate the DxO TIFF with Rec.709 weights
   (0.2126·R + 0.7152·G + 0.0722·B). The result contains real sensor noise
   (since DxO denoise was off), which is correct — the network must not learn
   to remove noise.
4. **Input** = the original Bayer mosaic from the RAW file, extracted via
   rawpy or LibRaw. Apply WB normalisation (same as the raw-mono pipeline),
   then pack into 4 half-res planes.
5. The network sees the real Bayer mosaic + neutral filter weights (Rec.709)
   and must output the DxO-quality desaturated luminance.

**Fine-tuning uses neutral filter weights only.** The filter weight
conditioning was already learned during synthetic pre-training, where we had
full RGB and could generate ground truth for any filter. Fine-tuning only
corrects the domain gap in spatial/sensor characteristics — it doesn't need
to re-learn filter behaviour.

**Dataset size depends on the pre-training option chosen:**

- **Option A (noise-free pre-training):** 50-100 images per camera model,
  distributed across the ISO range (roughly a third each at low/medium/high
  ISO). The network has never seen noise during pre-training, so fine-tuning
  must teach noise-robust interpolation in addition to sensor characteristics.
  The ISO spread exposes the network to different noise levels and
  sensor-specific noise behaviour (spatial correlation, dual-gain switches,
  banding at high ISO).

- **Option B (noisy pre-training):** 20-50 low-ISO images per camera model.
  Noise robustness was already learned from synthetic noise simulation.
  Fine-tuning only corrects the sensor-specific domain gap (CFA crosstalk,
  pixel response), which is ISO-invariant.

In both cases, each 4640×3472 image yields thousands of 64×64 crops, so even
50 images produce ~50,000 training patches — more than enough for fine-tuning.
Prioritise scene diversity (foliage, architecture, skin, sky gradients, fine
text, fabric, high-contrast edges) over volume.

### Per-camera model workflow

The training pipeline is designed to produce **one weight file per camera
model**. The workflow for supporting a new camera:

1. **Synthetic pre-training** (run once, shared across all cameras): train on
   DIV2K/FiveK with random crosstalk matrices → produces `base_model.pt`.
2. **Camera-specific fine-tuning**: collect RAW+DxO pairs for the target
   camera, fine-tune from `base_model.pt` → produces e.g.
   `olympus_em10.pt`.
3. **Export**: convert to binary weights → `olympus_em10.bin` (~4.8 MB).

At runtime, raw-mono loads the weight file matching the camera (identified
from EXIF make/model). If no camera-specific model exists, the base model
is used as a fallback (good but not camera-optimised).

The training scripts should be structured as a reproducible pipeline:

```
train_base.py      --data-dir div2k/ --output models/base_model.pt
finetune_camera.py --base models/base_model.pt \
                   --raw-dir cameras/olympus_em10/raw/ \
                   --dxo-dir cameras/olympus_em10/dxo/ \
                   --output models/olympus_em10.pt
export_weights.py  --model models/olympus_em10.pt \
                   --output weights/olympus_em10.bin
```

Adding a new camera is just steps 2-3: shoot images, run DxO, run two
scripts. The base model never needs retraining.

### Filter weight sampling

Purely random weights (e.g. Dirichlet) waste training capacity on degenerate
cases like (0.03, 0.95, 0.02) that no photographer would use. Real B&W filters
cluster around a few well-known presets:

| Filter   | R    | G    | B    |
|----------|------|------|------|
| Neutral  | 0.21 | 0.72 | 0.07 |
| Yellow   | 0.40 | 0.50 | 0.10 |
| Orange   | 0.55 | 0.38 | 0.07 |
| Red      | 0.70 | 0.25 | 0.05 |
| Green    | 0.15 | 0.65 | 0.20 |
| Blue     | 0.10 | 0.25 | 0.65 |

**Sampling strategy:** pick a random anchor from the table above, add Gaussian
noise (σ ≈ 0.05 per component), clamp to [0.01, ∞), re-normalise to sum to 1.
This gives dense coverage around realistic operating points with enough
variation for smooth interpolation, but never strays into degenerate territory
where one channel dominates 95%+.

### Loss function

L1 loss (mean absolute error) is standard for image reconstruction tasks and
produces sharper results than L2/MSE:

    L = (1/N) Σ |L_pred(i,j) - L_gt(i,j)|

Optionally add a gradient loss to preserve edges:

    L_grad = (1/N) Σ |∇L_pred - ∇L_gt|

Combined: `L_total = L1 + λ_grad · L_grad` with λ_grad ≈ 0.1.

### Training procedure

- **Architecture**: 128 channels, 4 ResBlocks, PixelShuffle 2×, ~1.2M parameters
- **Optimiser**: Adam, lr=1e-4, cosine annealing to 1e-6 over 200 epochs
- **Batch size**: 32 crops of 64×64 (full-res) = 32×32 half-res input
- **Augmentation**: random flips, 90° rotations, random spectral crosstalk
  matrix, filter weights sampled from realistic anchors + Gaussian noise
  (σ=0.05). No synthetic sensor noise (option A).
- **Validation**: held-out crops + real RAW file comparisons (vs AMaZE HW)
- **Hardware**: the model is small (~1.2M params, 64×64 crops) and trains
  comfortably on a rented cloud GPU. A basic GPU (T4, RTX 3090) finishes
  200 epochs in 10-60 minutes for well under $1 on services like vast.ai,
  Lambda Cloud, or Google Colab (free tier). Upload the training images
  (~2 GB for DIV2K), run the script, download the `.pt` file. The training
  script is self-contained PyTorch (torch + numpy + Pillow) with no special
  setup. CPU training (laptop, overnight) is also viable but slower.

## Integration into raw-mono

### Inference in C++

With ~1.2M parameters in a repetitive ResBlock structure, hand-coded C++
inference is feasible:

```cpp
// Pseudocode for inference
struct ConvWeights {
    std::vector<float> w;  // [out_ch][in_ch][kH][kW] (3×3 or 1×1)
    std::vector<float> b;  // [out_ch]
};

struct FiLMWeights {
    std::vector<float> gamma_w;  // [out_ch × cond_dim]
    std::vector<float> gamma_b;  // [out_ch]
    std::vector<float> beta_w;   // [out_ch × cond_dim]
    std::vector<float> beta_b;   // [out_ch]
};

struct ResBlockWeights {
    ConvWeights conv1, conv2;
    FiLMWeights film1, film2;
};

struct CnnWeights {
    ConvWeights proj;                // 1×1 input projection: 4 → C
    ResBlockWeights blocks[4];       // 4 identical ResBlocks
    ConvWeights head;                // 1×1 output: C/4 → 1
};

// Forward pass: 1×1 project + LeakyReLU
//               → 4× (conv+FiLM+ReLU+conv+FiLM+ReLU+skip)
//               → PixelShuffle → 1×1 head
MonoImage cnn_bayer_to_mono(const ProcessingBuffer& buf,
                            const float filter_weights[3],
                            const CnnWeights& weights);
// Option B adds: float noise_sigma as an additional parameter.
```

The weights are stored as a binary blob (~4.8 MB for 1.2M float32 parameters)
per camera model, loaded at startup. No external ML library needed.

**Performance estimate.** See the size variants table in §Architecture. At the
default 128 channels, naive inference is ~48s for a 16M-pixel image — comparable
to BM3D (~60s). With im2col + BLAS or FP16, expect 2-3× better. If inference
is still too slow after benchmarking, retrain at 96ch (~27s) or 64ch (~12s)
with no pipeline changes.

### Pipeline integration

The CNN fusion mode would slot in as a new `FusionMode::cnn`:

    Bayer → WB normalise → CNN(buf, filter_weights) → MonoImage → BM3D → sharpen → ...
    (option B: CNN also takes noise_sigma)

This replaces stages 6 (colour filter) and 7 (fusion/demosaic) with a single
step. Stage 8 (BM3D denoise) remains unchanged — denoising is a non-local
problem where BM3D's cross-image patch matching provides information that no
local CNN can access. The noise σ input to the CNN controls interpolation
robustness (how much to trust noisy pixel values vs learned priors), not
denoising strength. Downstream stages (sharpen, tone map, JPEG output) are
also unchanged.

### Fallback

The CNN mode would coexist with existing fusion modes. Users can choose
`--fusion cnn` or stick with `amaze-native-hybrid-wavelet`. The CNN is not a
replacement for the entire project — it's an alternative fusion path that
trades interpretability for joint optimality.

## Risks and open questions

1. **Receptive field.** 34×34 Bayer pixels (8-layer architecture) comfortably
   exceeds AMaZE's ~30px context. If artifacts still appear at very large-scale
   edges, dilated convolutions could extend the field further without adding
   layers.

2. **Generalisation across cameras.** Different cameras have different colour
   matrices (`cam_xyz`), spectral sensitivities, and noise characteristics. The
   noise σ input handles noise variation, but colour response differences may
   require camera-specific fine-tuning or an additional conditioning input
   (e.g. the 3×3 colour matrix flattened to 9 floats).

3. **Training data quality ceiling.** If trained on synthetic data, the network
   is limited by the realism of the simulation (noise model, spectral crosstalk
   model — the crosstalk matrix is randomised during training to cover a range
   of sensors, but may not match a specific camera perfectly). If fine-tuned with
   DxO PureRAW ground truth, it's limited by DxO's demosaic quality (which is
   excellent but not perfect). The network cannot discover information that
   isn't in the training signal.

4. **Interpretability.** The current pipeline is transparent: each stage has
   clear inputs, outputs, and tunable parameters. A CNN is a black box. If it
   produces artifacts, debugging is harder. This tension with the project's
   "solid solutions based on fundamentals" principle should be weighed carefully.

5. **Upscaling quality.** The half-res → full-res PixelShuffle step must
   reconstruct detail at every pixel. For green-site pixels (which have a real
   measurement at full resolution), the network should learn near-identity
   mapping. For R/B sites, it must interpolate — the same task as demosaicing,
   but learned rather than hand-coded.

## Fundamental limitation: the CNN learns to demosaic, not to transcend demosaicing

The claimed advantage — "jointly learns demosaicing and channel mixing end-to-end,
eliminating sequential error accumulation" — does not survive scrutiny. The CNN
would converge to approximately what AMaZE + weighted desaturation already
produces, because that is exactly what the training signal defines as "correct."

### The ground truth IS demosaic + weighted desaturation

The training target is `L = w_R·R + w_G·G + w_B·B` computed from full-resolution
RGB images where all three channels are known at every pixel. This is identically
what a perfect demosaicer followed by weighted desaturation would produce. The
CNN's quality ceiling is defined by this ground truth — it cannot discover
information that isn't in the training signal.

### The information-theoretic constraint is unchanged

At any Bayer pixel site, one colour channel is observed; the other two must be
estimated from neighbours. This is true whether the estimation uses AMaZE's
hand-crafted directional interpolation or learned CNN weights. Same input
information, same target output, same underdetermined system.

The DEVLOG (2026-02-14) quantified this ceiling: the genuine detail advantage of
using all Bayer pixels over AMaZE + desaturation is only ~9%, concentrated at the
Nyquist limit — exactly where checkerboard artifacts also live. A CNN trained
against `w·RGB` ground truth will not find this 9% because the ground truth is
computed from full RGB, not from raw Bayer data. The CNN converges toward
AMaZE-quality interpolation because that is what the loss function rewards.

### The colour filter case: kernel of truth, but already solved

The colour filter problem (§Motivation) is the one scenario where joint
optimisation has a theoretical edge. With a red filter (0.7, 0.2, 0.1), the CNN
knows from the start that R matters 7× more than B and could weight spatial
R-channel correlation over inter-channel colour-difference smoothness, potentially
avoiding the CFA-frequency artifact in the hybrid diff.

However, the gain map approach (DEVLOG 2026-02-16, "v6") already solves this
pragmatically: apply the gain map before BM3D, let the denoiser clean up the
noise. The residual problem is gain map noise, which BM3D handles. The CNN trades
a well-understood, debuggable fix for a black box that achieves the same ceiling.

### The "sequential error accumulation" claim is misleading

The errors in the current pipeline are not caused by its sequential structure.
They are caused by the interpolation problem itself: estimating missing channels
from spatially displaced neighbours at edges. Whether you interpolate with
directional gradients (AMaZE) or learned convolutions (CNN), you are solving the
same problem with the same information. The CNN might make slightly different
trade-offs (perhaps fewer checkerboard artifacts in exchange for slightly softer
edges), but it operates within the same information budget.

### What would actually beat AMaZE + desaturation

Something that uses genuinely different information: multi-frame fusion (multiple
exposures of the same scene), or a physically different sensor (monochrome sensor
without a CFA). Within the single-frame Bayer constraint, the ceiling is firm and
AMaZE is already close to it.

### Verdict

This idea should stay parked unless a specific, measurable failure mode in the
current pipeline resists all hand-crafted fixes. The complexity (training
infrastructure, per-camera fine-tuning, ~5 MB weight files, black-box debugging)
is not justified by the marginal improvement over AMaZE + v6 gain map.

## PyTorch training prototype

The following is a self-contained training script for initial validation. It
uses synthetic data from RGB images and trains a small CNN with FiLM
conditioning.

```python
#!/usr/bin/env python3
"""
Learned Bayer-to-Mono: training prototype.

Trains a lightweight CNN to map Bayer mosaic patches to monochrome luminance,
conditioned on colour filter weights and noise level.

Usage:
    python train_bayer_to_mono.py --data-dir /path/to/rgb/images

Requires: torch, torchvision, PIL/Pillow, numpy
"""

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: scale and shift feature maps
    based on a conditioning vector."""

    def __init__(self, num_features: int, cond_dim: int):
        super().__init__()
        self.gamma_fc = nn.Linear(cond_dim, num_features)
        self.beta_fc = nn.Linear(cond_dim, num_features)
        # Initialise gamma to 1, beta to 0 (identity at init)
        nn.init.ones_(self.gamma_fc.bias)
        nn.init.zeros_(self.gamma_fc.weight)
        nn.init.zeros_(self.beta_fc.bias)
        nn.init.zeros_(self.beta_fc.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W), cond: (B, cond_dim)
        gamma = self.gamma_fc(cond).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta_fc(cond).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class FiLMResBlock(nn.Module):
    """Residual block with FiLM conditioning on both conv layers.

    Structure: conv → FiLM → ReLU → conv → FiLM → ReLU + skip
    """

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film1 = FiLMLayer(channels, cond_dim)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film2 = FiLMLayer(channels, cond_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.film1(h, cond)
        h = F.leaky_relu(h, 0.1)
        h = self.conv2(h)
        h = self.film2(h, cond)
        h = F.leaky_relu(h + x, 0.1)  # residual connection
        return h


class BayerToMonoNet(nn.Module):
    """Quality-first CNN: 4 half-res Bayer planes → 1 full-res luminance.

    Architecture:
        1×1 projection (4 → channels)
        N ResBlocks (conv+FiLM+ReLU+conv+FiLM+ReLU+skip)
        PixelShuffle(2)  (upscale to full-res)
        Conv2d(1×1)      (project to scalar luminance)
    """

    def __init__(self, channels: int = 128, cond_dim: int = 3,
                 num_blocks: int = 4):
        super().__init__()

        # 1×1 projection from 4 Bayer planes to feature channels
        self.proj = nn.Conv2d(4, channels, 1)

        # Residual blocks
        self.blocks = nn.ModuleList([
            FiLMResBlock(channels, cond_dim)
            for _ in range(num_blocks)
        ])

        # PixelShuffle: channels → channels//4 at 2× resolution
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
        shuffle_out = channels // 4  # 128 // 4 = 32

        # Final 1×1 conv to produce scalar luminance
        self.head = nn.Conv2d(shuffle_out, 1, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:    (B, 4, H/2, W/2) — packed Bayer half-res planes
            cond: (B, 3) — [w_R, w_G, w_B]  (option B: 4D with noise_sigma)

        Returns:
            (B, 1, H, W) — predicted luminance at full resolution
        """
        h = F.leaky_relu(self.proj(x), 0.1)

        for block in self.blocks:
            h = block(h, cond)

        h = self.pixel_shuffle(h)  # (B, 32, H, W)
        h = self.head(h)           # (B, 1, H, W)
        return h


# ---------------------------------------------------------------------------
# Dataset: synthetic Bayer from RGB images
# ---------------------------------------------------------------------------

def random_crosstalk_matrix(diag_range=(0.55, 0.85)) -> np.ndarray:
    """Generate a random but realistic 3×3 spectral crosstalk matrix.

    Real CFA colour filters are broad overlapping dyes, not ideal bandpass
    filters.  A "red" photosite sees ~60-80% red light but also ~15-25% green
    and ~5-15% blue.  This matrix models that: sensor = M @ sRGB_linear.

    The matrix is diagonal-dominant (each channel primarily sees its own
    colour) with random off-diagonal leakage.  Rows are normalised to sum
    to 1 (energy conservation).

    Args:
        diag_range: (min, max) for diagonal dominance before normalisation.

    Returns:
        (3, 3) float32 matrix, rows sum to 1.
    """
    M = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        # Diagonal: primary response
        M[i, i] = random.uniform(*diag_range)
        # Off-diagonal: leakage
        for j in range(3):
            if j != i:
                M[i, j] = random.uniform(0.03, 0.25)
        # Normalise row to 1
        M[i] /= M[i].sum()
    return M


def pack_bayer(rgb: np.ndarray,
               crosstalk: np.ndarray = None) -> np.ndarray:
    """Simulate Bayer CFA sampling and pack into 4 half-res planes.

    If a crosstalk matrix is provided, it is applied before CFA sampling
    to model real sensor spectral overlap (each photosite sees a weighted
    mix of all wavelengths, not just its nominal colour).

    Args:
        rgb:       (H, W, 3) float32, linear RGB in [0, 1]
        crosstalk: (3, 3) float32 matrix mapping scene RGB to sensor
                   response per channel.  None = ideal (no crosstalk).

    Returns:
        (4, H//2, W//2) float32 — R, Gr, Gb, B planes
    """
    H, W, _ = rgb.shape
    # Ensure even dimensions
    H = H - H % 2
    W = W - W % 2
    rgb = rgb[:H, :W, :]

    # Apply spectral crosstalk: sensor_rgb = rgb @ M.T
    # After this, rgb[..., 0] at an R site is no longer pure red —
    # it's the R photosite's actual response to the scene spectrum.
    if crosstalk is not None:
        rgb = rgb @ crosstalk.T

    # RGGB Bayer pattern:
    #   (even_row, even_col) = R
    #   (even_row, odd_col)  = Gr
    #   (odd_row,  even_col) = Gb
    #   (odd_row,  odd_col)  = B
    r  = rgb[0::2, 0::2, 0]   # R-filtered photosite response
    gr = rgb[0::2, 1::2, 1]   # Gr-filtered photosite response
    gb = rgb[1::2, 0::2, 1]   # Gb-filtered photosite response
    b  = rgb[1::2, 1::2, 2]   # B-filtered photosite response

    return np.stack([r, gr, gb, b], axis=0)


def add_poisson_gaussian_noise(img: np.ndarray, sigma: float,
                                shot_fraction: float = 0.7) -> np.ndarray:
    """Add Poisson-Gaussian noise to an RGB image.  (Option B only —
    not used in option A's noise-free pre-training.)

    IMPORTANT: noise must be added to the full RGB image BEFORE computing the
    ground truth and BEFORE Bayer sampling, so that both GT and input see the
    same noise realisation. This prevents the network from learning to denoise.

    The Poisson-Gaussian model: var(x) = a * mu + b, where a models
    shot noise (signal-dependent) and b models read noise (constant).

    Args:
        img: (H, W, 3) float32, clean RGB image in [0, 1]
        sigma: overall noise standard deviation at mid-tone (0.5)
        shot_fraction: fraction of total variance from shot noise at mid-tone

    Returns:
        noisy RGB image, same shape
    """
    if sigma <= 0:
        return img.copy()

    # Derive a, b from sigma at mid-tone (mu = 0.5):
    #   sigma² = a * 0.5 + b
    #   shot_fraction = a * 0.5 / sigma²
    # => a = 2 * shot_fraction * sigma²
    # => b = sigma² * (1 - shot_fraction)
    var_total = sigma ** 2
    a = 2.0 * shot_fraction * var_total
    b = var_total * (1.0 - shot_fraction)

    # Per-pixel variance: a * mu + b  (clamp mu >= 0)
    mu = np.clip(img, 0, None)
    per_pixel_std = np.sqrt(a * mu + b)

    noise = np.random.randn(*img.shape).astype(np.float32) * per_pixel_std
    return img + noise


## Realistic B&W filter anchors: (R, G, B) weights
FILTER_ANCHORS = np.array([
    [0.21, 0.72, 0.07],   # Neutral (Rec.709)
    [0.40, 0.50, 0.10],   # Yellow
    [0.55, 0.38, 0.07],   # Orange
    [0.70, 0.25, 0.05],   # Red
    [0.15, 0.65, 0.20],   # Green
    [0.10, 0.25, 0.65],   # Blue
], dtype=np.float32)


def random_filter_weights(noise_sigma: float = 0.05) -> np.ndarray:
    """Sample colour filter weights from realistic anchors + Gaussian noise.

    Picks a random preset (neutral, yellow, orange, red, green, blue),
    adds Gaussian perturbation, clamps, and re-normalises. This keeps
    training focused on the region of weight space that photographers
    actually use, while providing enough variation for smooth interpolation.

    Returns:
        (3,) float32, sums to 1.
    """
    anchor = FILTER_ANCHORS[random.randint(0, len(FILTER_ANCHORS) - 1)]
    w = anchor + np.random.randn(3).astype(np.float32) * noise_sigma
    w = np.clip(w, 0.01, None)  # prevent zero/negative weights
    w /= w.sum()
    return w


class SyntheticBayerDataset(Dataset):
    """Generates (Bayer mosaic, filter weights) → luminance pairs from a
    directory of RGB images.  Option A: no synthetic noise.

    Each __getitem__ call:
    1. Loads a random image, takes a random crop
    2. Applies sRGB → linear conversion (approximate gamma 2.2)
    3. Generates random filter weights
    4. Computes ground truth: L = w_R * R + w_G * G + w_B * B
    5. Simulates Bayer CFA sampling with spectral crosstalk
    """

    def __init__(self, image_dir: str, crop_size: int = 64,
                 samples_per_epoch: int = 10000):
        self.image_paths = []
        for ext in ('*.png', '*.tif', '*.tiff'):  # lossless only, no JPEG
            self.image_paths.extend(Path(image_dir).glob(ext))
        if not self.image_paths:
            raise ValueError(f"No images found in {image_dir}")
        self.crop_size = crop_size
        self.samples_per_epoch = samples_per_epoch

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        # Load random image
        path = random.choice(self.image_paths)
        img = Image.open(path).convert('RGB')
        img = np.array(img, dtype=np.float32) / 255.0

        # sRGB → linear (approximate)
        img = np.power(np.clip(img, 0, 1), 2.2)

        H, W, _ = img.shape
        cs = self.crop_size

        # Ensure image is large enough; resize if needed
        if H < cs or W < cs:
            scale = max(cs / H, cs / W) + 0.01
            new_H, new_W = int(H * scale) + 2, int(W * scale) + 2
            img_pil = Image.fromarray((np.power(img, 1/2.2) * 255).astype(np.uint8))
            img_pil = img_pil.resize((new_W, new_H), Image.LANCZOS)
            img = np.power(np.array(img_pil, dtype=np.float32) / 255.0, 2.2)
            H, W, _ = img.shape

        # Random crop (must be even-sized for Bayer packing)
        cs = cs - cs % 2
        top = random.randint(0, H - cs)
        left = random.randint(0, W - cs)
        crop = img[top:top+cs, left:left+cs, :]

        # Random augmentation: flip and rotate
        if random.random() > 0.5:
            crop = np.flip(crop, axis=0).copy()
        if random.random() > 0.5:
            crop = np.flip(crop, axis=1).copy()
        k = random.randint(0, 3)
        crop = np.rot90(crop, k, axes=(0, 1)).copy()
        # Ensure even dims after rotation
        h, w, _ = crop.shape
        h -= h % 2; w -= w % 2
        crop = crop[:h, :w, :]

        # Random filter weights
        weights = random_filter_weights()

        # Ground truth luminance (full resolution)
        # This is the ideal output: perfect demosaic + weighted desaturation.
        # No noise is added — the CNN learns pure demosaic + channel mixing.
        # Any residual noise in the source images passes through as signal.
        gt_lum = (weights[0] * crop[:, :, 0] +
                  weights[1] * crop[:, :, 1] +
                  weights[2] * crop[:, :, 2])

        # Simulate Bayer CFA with spectral crosstalk
        crosstalk = random_crosstalk_matrix()
        mosaic = pack_bayer(crop, crosstalk)  # (4, H/2, W/2)

        # Convert to tensors
        mosaic_t = torch.from_numpy(mosaic)               # (4, H/2, W/2)
        gt_t = torch.from_numpy(gt_lum).unsqueeze(0)     # (1, H, W)
        cond_t = torch.tensor([weights[0], weights[1], weights[2]],
                              dtype=torch.float32)        # (3,)

        return mosaic_t, cond_t, gt_t


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Dataset
    dataset = SyntheticBayerDataset(
        args.data_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.samples_per_epoch,
    )
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % (2**32)
        np.random.seed(seed + worker_id)
        import random; random.seed(seed + worker_id)

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=4, pin_memory=True,
                        worker_init_fn=worker_init_fn)

    # Validation set (smaller)
    val_dataset = SyntheticBayerDataset(
        args.data_dir,
        crop_size=args.crop_size,
        samples_per_epoch=args.val_samples,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=2)

    # Model
    model = BayerToMonoNet(
        channels=args.channels,
        cond_dim=3,  # option B: use 4
        num_blocks=args.num_blocks,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.num_blocks} ResBlocks, {args.channels} channels, "
          f"{num_params:,} parameters")

    # Optimiser
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-6)

    # Training
    best_val_psnr = 0.0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for mosaic, cond, gt in loader:
            mosaic = mosaic.to(device)
            cond = cond.to(device)
            gt = gt.to(device)

            pred = model(mosaic, cond)

            # L1 loss
            loss = F.l1_loss(pred, gt)

            # Optional gradient loss
            if args.grad_weight > 0:
                # Sobel-like gradient magnitude
                pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
                pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
                gt_dx = gt[:, :, :, 1:] - gt[:, :, :, :-1]
                gt_dy = gt[:, :, 1:, :] - gt[:, :, :-1, :]
                loss_grad = (F.l1_loss(pred_dx, gt_dx) +
                             F.l1_loss(pred_dy, gt_dy))
                loss = loss + args.grad_weight * loss_grad

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)

        # Validation
        if (epoch + 1) % args.val_every == 0:
            model.eval()
            val_mse = 0.0
            val_n = 0
            with torch.no_grad():
                for mosaic, cond, gt in val_loader:
                    mosaic = mosaic.to(device)
                    cond = cond.to(device)
                    gt = gt.to(device)
                    pred = model(mosaic, cond)
                    val_mse += F.mse_loss(pred, gt, reduction='sum').item()
                    val_n += gt.numel()

            val_mse /= val_n
            val_psnr = -10 * math.log10(val_mse + 1e-10)

            is_best = val_psnr > best_val_psnr
            if is_best:
                best_val_psnr = val_psnr
                torch.save(model.state_dict(), args.output / 'best.pt')

            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"val_PSNR {val_psnr:.2f} dB {'*' if is_best else ''} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")
        else:
            print(f"Epoch {epoch+1:3d}/{args.epochs} | "
                  f"loss {avg_loss:.6f} | "
                  f"lr {scheduler.get_last_lr()[0]:.2e}")

    # Save final model
    torch.save(model.state_dict(), args.output / 'final.pt')

    # Export to ONNX for potential C++ inference
    model.eval()
    dummy_mosaic = torch.randn(1, 4, 32, 32).to(device)
    dummy_cond = torch.tensor([[0.33, 0.33, 0.34]]).to(device)
    torch.onnx.export(
        model, (dummy_mosaic, dummy_cond),
        str(args.output / 'bayer_to_mono.onnx'),
        input_names=['mosaic', 'cond'],
        output_names=['luminance'],
        dynamic_axes={
            'mosaic': {0: 'batch', 2: 'height', 3: 'width'},
            'cond': {0: 'batch'},
            'luminance': {0: 'batch', 2: 'out_height', 3: 'out_width'},
        },
        opset_version=17,
    )
    print(f"\nSaved: {args.output / 'best.pt'}, {args.output / 'final.pt'}, "
          f"{args.output / 'bayer_to_mono.onnx'}")
    print(f"Best validation PSNR: {best_val_psnr:.2f} dB")


# ---------------------------------------------------------------------------
# Inference helper: apply to a raw-mono ProcessingBuffer (via numpy)
# ---------------------------------------------------------------------------

def cfa_pattern_from_filters(filters: int) -> list:
    """Decode LibRaw-style CFA bitmask to 2×2 channel indices.

    Returns:
        [ch_00, ch_01, ch_10, ch_11] — list of 4 ints, one per 2×2 position.
        Values: 0=R, 1=G, 2=B (LibRaw encoding; G appears twice for Bayer).
    """
    # LibRaw encodes the 2×2 pattern in a bitmask.  Each 2-bit pair at
    # position (row*2+col)*2 gives the colour: 0=R, 1=G, 2=B, 3=G2.
    # We map to our plane order: R=0, Gr=1, Gb=2, B=3.
    pattern = []
    for row in range(2):
        for col in range(2):
            ch = (filters >> (((row << 1) + col) << 1)) & 3
            pattern.append(ch)
    return pattern


def pack_bayer_real(bayer: np.ndarray, filters: int) -> np.ndarray:
    """Pack a real Bayer mosaic into 4 half-res planes using CFA pattern.

    Unlike pack_bayer() (which operates on synthetic RGB), this takes an
    already-mosaiced single-channel sensor image and separates it into
    4 planes based on the CFA layout.

    Args:
        bayer:   (H, W) float32, single-channel Bayer mosaic
        filters: LibRaw-style CFA pattern bitmask

    Returns:
        (4, H//2, W//2) float32 — planes in order [R, Gr, Gb, B]
    """
    H, W = bayer.shape
    H = H - H % 2
    W = W - W % 2
    bayer = bayer[:H, :W]

    # Extract the 4 sub-sampled planes from the 2×2 CFA positions
    planes_raw = [bayer[r::2, c::2] for r in range(2) for c in range(2)]

    # Decode CFA pattern and reorder to [R, Gr, Gb, B]
    pattern = cfa_pattern_from_filters(filters)
    # pattern[i] is the colour at 2×2 position i (0=R, 1=G, 2=B, 3=G2)
    # Map to output plane order: R→0, first G→1, second G→2, B→3
    planes_out = [None] * 4
    g_count = 0
    for i, ch in enumerate(pattern):
        if ch == 0:    # R
            planes_out[0] = planes_raw[i]
        elif ch == 2:  # B
            planes_out[3] = planes_raw[i]
        else:          # G or G2
            planes_out[1 + g_count] = planes_raw[i]
            g_count += 1

    return np.stack(planes_out, axis=0)


def infer_raw(model_path: str, raw_bayer: np.ndarray, height: int, width: int,
              filters: int, filter_weights: tuple,
              device: str = 'cpu', channels: int = 128) -> np.ndarray:
    """Apply the trained model to a raw Bayer buffer.

    This is a reference implementation for validating the model on real
    RAW data before writing the C++ inference path.

    Args:
        model_path:     path to saved .pt weights
        raw_bayer:      (H, W) float32 array, the Bayer mosaic (after WB)
        height, width:  image dimensions
        filters:        LibRaw-style CFA pattern bitmask
        filter_weights: (w_R, w_G, w_B) colour filter
        device:         'cpu' or 'cuda'
        channels:       must match the --channels used during training

    Returns:
        (H, W) float32 luminance image
    """
    mosaic = pack_bayer_real(raw_bayer[:height, :width], filters)
    mosaic_t = torch.from_numpy(mosaic).unsqueeze(0)  # (1, 4, H/2, W/2)

    w = np.array(filter_weights, dtype=np.float32)
    w = w / w.sum()
    cond_t = torch.tensor([[w[0], w[1], w[2]]])

    # Load model (channels must match training config)
    model = BayerToMonoNet(channels=channels)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        mosaic_t = mosaic_t.to(device)
        cond_t = cond_t.to(device)
        pred = model(mosaic_t, cond_t)  # (1, 1, H, W)

    return pred.squeeze().cpu().numpy()


# ---------------------------------------------------------------------------
# Weight export for C++ hand-coded inference
# ---------------------------------------------------------------------------

def export_weights_binary(model_path: str, output_path: str):
    """Export model weights as a flat binary file for C++ inference.

    Format: all tensors concatenated as little-endian float32, in the
    order they appear in state_dict. A companion header file with
    offset/shape constants is printed to stdout.
    """
    state = torch.load(model_path, map_location='cpu')

    offset = 0
    print("// Auto-generated weight layout")
    print("// Total tensors:", len(state))
    print()

    with open(output_path, 'wb') as f:
        for name, tensor in state.items():
            data = tensor.numpy().astype(np.float32)
            shape_str = '×'.join(str(s) for s in data.shape)
            print(f"// {name}: {shape_str} @ offset {offset}")
            f.write(data.tobytes())
            offset += data.nbytes

    print(f"\n// Total size: {offset} bytes ({offset / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Bayer-to-Mono CNN')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Directory of RGB training images')
    parser.add_argument('--output', type=Path, default=Path('models'),
                        help='Output directory for model checkpoints')
    parser.add_argument('--crop-size', type=int, default=64,
                        help='Training crop size (full-res pixels)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--channels', type=int, default=128,
                        help='Feature channels per conv layer')
    parser.add_argument('--num-blocks', type=int, default=4,
                        help='Number of residual blocks (2 conv layers each)')
    # Option B would add: --max-sigma for noise simulation
    parser.add_argument('--grad-weight', type=float, default=0.1,
                        help='Weight of gradient loss (0 to disable)')
    parser.add_argument('--samples-per-epoch', type=int, default=10000)
    parser.add_argument('--val-samples', type=int, default=500)
    parser.add_argument('--val-every', type=int, default=5,
                        help='Validate every N epochs')

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train(args)
```

## Validation experiment plan

Before committing to full implementation, run this quick experiment:

1. **Collect training images.** Download DIV2K (800 high-resolution RGB images,
   standard super-resolution benchmark) or use any collection of high-quality
   linear RGB images.

2. **Train for 50 epochs** (~30 min on a laptop GPU, ~2h on CPU).

3. **Evaluate on a real RAW file** using the `infer_raw()` helper:
   - Load `test/samples/olympus_em10.ORF` via rawpy (Python LibRaw bindings)
   - Apply the trained model with neutral filter (0.33, 0.33, 0.33)
   - Compare against AMaZE hybrid-wavelet output *before BM3D* (PSNR,
     gradient magnitude, checkerboard metric). The comparison should be
     pre-denoise since the CNN also outputs pre-denoise data.
   - Repeat with a red filter (0.7, 0.2, 0.1) and compare against the current
     gain-map approach
   - Optionally run BM3D on the CNN output and compare the full pipeline
     (CNN + BM3D) against (AMaZE HW + BM3D)

4. **Success criteria:**
   - Neutral filter: within 1 dB PSNR of AMaZE hybrid-wavelet (pre-denoise)
   - Red filter: no CFA-frequency artifacts (checkerboard ratio < 0.005)
   - Visual quality: no obvious artifacts at edges or in flat regions
   - Noise should not be amplified relative to the input (the CNN should be at
     least as friendly to downstream BM3D as AMaZE HW is)
   - If these are met, proceed to C++ integration. If not, analyse failure
     modes and decide whether to scale up the network or abandon the approach.

## References

- Gharbi et al. (2016), "Deep Joint Demosaicking and Denoising", ACM TOG
- Perez et al. (2018), "FiLM: Visual Reasoning with a General Conditioning
  Layer", AAAI
- Shi et al. (2016), "Real-Time Single Image and Video Super-Resolution Using
  an Efficient Sub-Pixel Convolutional Neural Network", CVPR
- Zhang et al. (2017), "Beyond a Gaussian Denoiser: Residual Learning of Deep
  CNN for Image Denoising" (DnCNN)
- Brooks et al. (2019), "Unprocessing Images for Learned Raw Denoising", CVPR
  (synthetic RAW training methodology)
