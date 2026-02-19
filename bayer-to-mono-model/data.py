"""Dataset and data utilities for Bayer-to-Mono training.

Contains:
- Synthetic Bayer dataset (for pre-training on DIV2K or similar RGB images)
- Camera fine-tune dataset (for training on real RAW + DxO TIFF pairs)
- Bayer packing utilities (synthetic and real)
- Spectral crosstalk simulation
- B&W filter weight sampling
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


# ---------------------------------------------------------------------------
# Spectral crosstalk simulation
# ---------------------------------------------------------------------------

def random_crosstalk_matrix(diag_range=(0.55, 0.85)) -> np.ndarray:
    """Generate a random but realistic 3x3 spectral crosstalk matrix.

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


# ---------------------------------------------------------------------------
# Bayer packing
# ---------------------------------------------------------------------------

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


def cfa_pattern_from_filters(filters: int) -> list:
    """Decode LibRaw-style CFA bitmask to 2x2 channel indices.

    Returns:
        [ch_00, ch_01, ch_10, ch_11] — list of 4 ints, one per 2x2 position.
        Values: 0=R, 1=G, 2=B (LibRaw encoding; G appears twice for Bayer).
    """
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

    # Extract the 4 sub-sampled planes from the 2x2 CFA positions
    planes_raw = [bayer[r::2, c::2] for r in range(2) for c in range(2)]

    # Decode CFA pattern and reorder to [R, Gr, Gb, B]
    pattern = cfa_pattern_from_filters(filters)
    # Map to output plane order: R->0, first G->1, second G->2, B->3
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


# ---------------------------------------------------------------------------
# Noise simulation (Option B — not used in Option A pre-training)
# ---------------------------------------------------------------------------

def add_poisson_gaussian_noise(img: np.ndarray, sigma: float,
                                shot_fraction: float = 0.7) -> np.ndarray:
    """Add Poisson-Gaussian noise to an RGB image.  (Option B only —
    not used in Option A's noise-free pre-training.)

    IMPORTANT: noise must be added to the full RGB image BEFORE computing the
    ground truth and BEFORE Bayer sampling, so that both GT and input see the
    same noise realisation. This prevents the network from learning to denoise.

    Args:
        img: (H, W, 3) float32, clean RGB image in [0, 1]
        sigma: overall noise standard deviation at mid-tone (0.5)
        shot_fraction: fraction of total variance from shot noise at mid-tone

    Returns:
        noisy RGB image, same shape
    """
    if sigma <= 0:
        return img.copy()

    var_total = sigma ** 2
    a = 2.0 * shot_fraction * var_total
    b = var_total * (1.0 - shot_fraction)

    mu = np.clip(img, 0, None)
    per_pixel_std = np.sqrt(a * mu + b)

    noise = np.random.randn(*img.shape).astype(np.float32) * per_pixel_std
    return img + noise


# ---------------------------------------------------------------------------
# B&W filter weight sampling
# ---------------------------------------------------------------------------

# Realistic B&W filter anchors: (R, G, B) weights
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


# ---------------------------------------------------------------------------
# Synthetic Bayer dataset (pre-training)
# ---------------------------------------------------------------------------

class SyntheticBayerDataset(Dataset):
    """Generates (Bayer mosaic, filter weights) -> luminance pairs from a
    directory of RGB images.  Option A: no synthetic noise.

    Each __getitem__ call:
    1. Loads a random image, takes a random crop
    2. Applies sRGB -> linear conversion (approximate gamma 2.2)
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

        # sRGB -> linear (approximate)
        img = np.power(np.clip(img, 0, 1), 2.2)

        H, W, _ = img.shape
        cs = self.crop_size

        # Ensure image is large enough; resize if needed
        if H < cs or W < cs:
            scale = max(cs / H, cs / W) + 0.01
            new_H, new_W = int(H * scale) + 2, int(W * scale) + 2
            img_pil = Image.fromarray(
                (np.power(img, 1/2.2) * 255).astype(np.uint8))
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


def worker_init_fn(worker_id):
    """Seed each DataLoader worker independently for proper randomisation."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


# ---------------------------------------------------------------------------
# Camera fine-tune dataset (real RAW files)
# ---------------------------------------------------------------------------

class CameraFineTuneDataset(Dataset):
    """Dataset for camera-specific fine-tuning from real RAW files.

    Two modes:

    1. **rawpy-only** (ref_dir=None): Ground truth is generated by running
       rawpy's AMaZE demosaic on each RAW file internally. No external
       software needed.

    2. **External TIFF** (ref_dir provided): Reads pre-demosaiced linear
       TIFFs from a reference directory (e.g. from DxO PureRAW, Capture
       One, or any high-quality demosaicer). Files are matched by stem name.

    In both modes:
    - Input = real Bayer mosaic from the RAW file, packed into 4 planes
    - Ground truth = Rec.709 luminance from the demosaiced RGB
    - Conditioning = fixed neutral weights [0.2126, 0.7152, 0.0722]
    """

    RAW_EXTS = {'.orf', '.arw', '.cr2', '.cr3', '.nef', '.dng', '.raf',
                '.rw2', '.pef', '.srw'}

    def __init__(self, raw_dir: str, ref_dir: str = None,
                 crop_size: int = 64, samples_per_epoch: int = 5000):
        import rawpy
        self._rawpy = rawpy

        raw_dir = Path(raw_dir)
        self.ref_mode = ref_dir is not None

        if self.ref_mode:
            # External TIFF mode: match RAW + TIFF by stem name
            ref_dir = Path(ref_dir)
            tiff_exts = {'.tif', '.tiff'}

            raw_by_stem = {}
            for f in raw_dir.iterdir():
                if f.suffix.lower() in self.RAW_EXTS:
                    raw_by_stem[f.stem.lower()] = f

            self.pairs = []
            for f in ref_dir.iterdir():
                if f.suffix.lower() in tiff_exts:
                    stem = f.stem.lower()
                    # External tools often append suffixes — try prefix match
                    for key in raw_by_stem:
                        if stem.startswith(key):
                            self.pairs.append((raw_by_stem[key], f))
                            break

            if not self.pairs:
                raise ValueError(
                    f"No matching RAW+TIFF pairs in {raw_dir} / {ref_dir}")
        else:
            # rawpy-only mode: just collect RAW files
            self.raw_files = sorted(
                f for f in raw_dir.iterdir()
                if f.suffix.lower() in self.RAW_EXTS)
            if not self.raw_files:
                raise ValueError(f"No RAW files found in {raw_dir}")

        self.crop_size = crop_size
        self.samples_per_epoch = samples_per_epoch
        # Fixed neutral weights for fine-tuning (Rec.709)
        self.weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    def __len__(self):
        return self.samples_per_epoch

    def _load_raw(self, raw_path):
        """Load a RAW file, returning (bayer, rgb_or_none, filters_int).

        In rawpy-only mode, rgb is the AMaZE-demosaiced linear output.
        In external TIFF mode, rgb is None (loaded separately).
        """
        with self._rawpy.imread(str(raw_path)) as raw:
            bayer = raw.raw_image_visible.astype(np.float32)
            black = np.array(raw.black_level_per_channel,
                             dtype=np.float32).mean()
            white = float(raw.white_level)
            bayer = (bayer - black) / (white - black)
            bayer = np.clip(bayer, 0, 1)

            filters_int = (int(raw.raw_pattern[0, 0]) << 0 |
                           int(raw.raw_pattern[0, 1]) << 2 |
                           int(raw.raw_pattern[1, 0]) << 4 |
                           int(raw.raw_pattern[1, 1]) << 6)

            if not self.ref_mode:
                # AMaZE demosaic -> linear RGB ground truth
                rgb = raw.postprocess(
                    demosaic_algorithm=self._rawpy.DemosaicAlgorithm.AMAZE,
                    no_auto_bright=True,
                    output_bps=16,
                    gamma=(1, 1),        # linear, no gamma curve
                    use_camera_wb=True,
                    no_auto_scale=True,
                )
                rgb = rgb.astype(np.float32) / 65535.0
            else:
                rgb = None

        return bayer, rgb, filters_int

    def __getitem__(self, idx):
        if self.ref_mode:
            raw_path, tiff_path = random.choice(self.pairs)
        else:
            raw_path = random.choice(self.raw_files)

        bayer, rgb, filters_int = self._load_raw(raw_path)

        if self.ref_mode:
            # Load external TIFF for ground truth (linear 16-bit)
            tiff_img = Image.open(tiff_path)
            rgb = np.array(tiff_img, dtype=np.float32)
            if rgb.max() > 1.0:
                rgb /= 65535.0
            if rgb.ndim == 2:
                rgb = np.stack([rgb] * 3, axis=-1)
            elif rgb.shape[2] > 3:
                rgb = rgb[:, :, :3]

        # Ensure same dimensions, make even
        h = min(bayer.shape[0], rgb.shape[0])
        w = min(bayer.shape[1], rgb.shape[1])
        h -= h % 2; w -= w % 2
        bayer = bayer[:h, :w]
        rgb = rgb[:h, :w, :]

        cs = self.crop_size
        cs = cs - cs % 2

        # Random crop — same location for both Bayer and RGB
        top = random.randint(0, h - cs)
        left = random.randint(0, w - cs)
        # Align to even coordinates for Bayer packing
        top -= top % 2
        left -= left % 2

        bayer_crop = bayer[top:top+cs, left:left+cs]
        rgb_crop = rgb[top:top+cs, left:left+cs, :]

        # Random augmentation: flips (rotations skipped — Bayer pattern is
        # orientation-dependent for real data, and flips along both axes
        # preserve the 2x2 Bayer cell alignment)
        if random.random() > 0.5:
            bayer_crop = np.flip(bayer_crop, axis=0).copy()
            rgb_crop = np.flip(rgb_crop, axis=0).copy()
        if random.random() > 0.5:
            bayer_crop = np.flip(bayer_crop, axis=1).copy()
            rgb_crop = np.flip(rgb_crop, axis=1).copy()

        # Pack Bayer into 4 planes
        mosaic = pack_bayer_real(bayer_crop, filters_int)  # (4, cs/2, cs/2)

        # Ground truth: Rec.709 luminance from demosaiced RGB
        gt_lum = (self.weights[0] * rgb_crop[:, :, 0] +
                  self.weights[1] * rgb_crop[:, :, 1] +
                  self.weights[2] * rgb_crop[:, :, 2])

        mosaic_t = torch.from_numpy(mosaic)
        gt_t = torch.from_numpy(gt_lum).unsqueeze(0)
        cond_t = torch.from_numpy(self.weights.copy())

        return mosaic_t, cond_t, gt_t
