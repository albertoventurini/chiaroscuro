"""Shared image analysis metrics for monochrome quality evaluation.

Provides functions for analysing checkerboard artifacts, noise, sharpness,
frequency spectrum, edge quality, and zipper artifacts.

Callers are responsible for setting OMP_NUM_THREADS=1 etc. before importing
numpy if they want single-threaded BLAS (for their own parallelism).
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_grey(path: Path, crop=None) -> np.ndarray:
    """Load an image as float64 greyscale, with optional (x, y, w, h) crop."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    if crop:
        x, y, w, h = crop
        img = img.crop((x, y, x + w, y + h))
    return np.array(img, dtype=np.float64)


def checkerboard_mask(rows: int, cols: int) -> np.ndarray:
    cb = np.ones((rows, cols))
    cb[0::2, 1::2] = -1
    cb[1::2, 0::2] = -1
    return cb


def sobel_magnitude(arr: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(arr)
    gx[:, 1:-1] = -arr[:, :-2] + arr[:, 2:]
    gy = np.zeros_like(arr)
    gy[1:-1, :] = -arr[:-2, :] + arr[2:, :]
    return np.sqrt(gx**2 + gy**2)


def analyse_checkerboard(arr: np.ndarray) -> dict:
    rows, cols = arr.shape
    cb = checkerboard_mask(rows, cols)

    cb_energy = np.abs(np.mean(arr * cb))
    img_energy = np.mean(np.abs(arr - arr.mean()))
    cb_ratio = cb_energy / (img_energy + 1e-10)

    # Local high-frequency: pixel minus average of 4-neighbours
    inner = arr[1:-1, 1:-1]
    neighbours = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    ) / 4.0
    local_diff = inner - neighbours

    r2, c2 = local_diff.shape
    cb2 = checkerboard_mask(r2, c2)
    cb_local = np.mean(local_diff * cb2)
    rms_local = np.sqrt(np.mean(local_diff**2))

    return {
        "global_cb_corr": cb_energy,
        "global_cb_ratio": cb_ratio,
        "hf_rms": rms_local,
        "cb_component": cb_local,
        "cb_fraction_of_hf": abs(cb_local) / (rms_local + 1e-10),
    }


def analyse_noise(arr: np.ndarray, block_size: int = 8, n_blocks: int = 20) -> dict:
    bh = bw = block_size
    rows, cols = arr.shape
    # Trim to exact multiples of block_size, reshape into (N, bh, bw) blocks
    nr, nc = rows // bh, cols // bw
    blocks = (arr[:nr * bh, :nc * bw]
              .reshape(nr, bh, nc, bw)
              .transpose(0, 2, 1, 3)
              .reshape(-1, bh, bw))
    block_vars = blocks.var(axis=(1, 2))
    block_means = blocks.mean(axis=(1, 2))
    # Select the n_blocks flattest (lowest variance)
    idx = np.argpartition(block_vars, n_blocks)[:n_blocks]
    return {
        "flat_noise_std": np.sqrt(block_vars[idx]).mean(),
        "flat_mean_lum": block_means[idx].mean(),
    }


def analyse_sharpness(arr: np.ndarray, grad: np.ndarray = None) -> dict:
    if grad is None:
        grad = sobel_magnitude(arr)
    return {
        "mean_gradient": grad.mean(),
        "p90_gradient": np.percentile(grad, 90),
        "p99_gradient": np.percentile(grad, 99),
    }


def analyse_spectrum(arr: np.ndarray) -> dict:
    rows, cols = arr.shape
    fft = np.fft.fft2(arr - arr.mean())
    power = np.abs(fft) ** 2
    total = power.sum()

    freq_r = np.fft.fftfreq(rows)
    freq_c = np.fft.fftfreq(cols)
    FR, FC = np.meshgrid(freq_r, freq_c, indexing="ij")
    freq_mag = np.sqrt(FR**2 + FC**2)

    lf = power[freq_mag <= 0.1].sum()
    mf = power[(freq_mag > 0.1) & (freq_mag <= 0.35)].sum()
    hf = power[freq_mag > 0.35].sum()

    nr, nc = rows // 2, cols // 2
    m = 3
    nyquist = power[nr - m : nr + m + 1, nc - m : nc + m + 1].sum()

    return {
        "lf_pct": lf / total * 100,
        "mf_pct": mf / total * 100,
        "hf_pct": hf / total * 100,
        "nyquist_pct": nyquist / total * 100,
    }


def analyse_edges(arr: np.ndarray, edge_mask: np.ndarray) -> dict:
    inner = arr[1:-1, 1:-1]
    neighbours = (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    ) / 4.0
    local_diff = inner - neighbours
    edge_inner = edge_mask[1:-1, 1:-1]

    r2, c2 = local_diff.shape
    cb2 = checkerboard_mask(r2, c2)

    return {
        "hf_rms_edges": np.sqrt(np.mean(local_diff[edge_inner] ** 2)),
        "hf_rms_flat": np.sqrt(np.mean(local_diff[~edge_inner] ** 2)),
        "cb_at_edges": np.mean((local_diff * cb2)[edge_inner]),
    }


def analyse_zipper(arr: np.ndarray, grad: np.ndarray,
                   edge_threshold_pctile: int = 90) -> dict:
    """Zipper artifact detection: perpendicular extremum fraction & amplitude at edges.

    At a zipper edge, pixels alternate min/max perpendicular to the edge direction.
    At a clean edge, the perpendicular profile is monotonic (few extrema).
    """
    # Work on interior (2:-2) so we have ±1 neighbours for extremum check
    interior = arr[2:-2, 2:-2]
    gx_full = np.zeros_like(arr)
    gy_full = np.zeros_like(arr)
    gx_full[:, 1:-1] = -arr[:, :-2] + arr[:, 2:]
    gy_full[1:-1, :] = -arr[:-2, :] + arr[2:, :]
    gx_int = gx_full[2:-2, 2:-2]
    gy_int = gy_full[2:-2, 2:-2]
    grad_int = grad[2:-2, 2:-2]
    edge_int = grad_int > np.percentile(grad, edge_threshold_pctile)

    if not edge_int.any():
        return {"zipper_frac": 0.0, "zipper_rms": 0.0}

    agx = np.abs(gx_int)
    agy = np.abs(gy_int)

    # Vertical edges (|gx| > |gy|): check vertical extremum
    v_edge = edge_int & (agx > agy)
    # Horizontal edges (|gy| > |gx|): check horizontal extremum
    h_edge = edge_int & (agy > agx)

    # Perpendicular deviations
    N = arr[1:-3, 2:-2]  # north of interior
    S = arr[3:-1, 2:-2]  # south of interior
    W = arr[2:-2, 1:-3]  # west of interior
    E = arr[2:-2, 3:-1]  # east of interior

    # Vertical extremum: (c-n)*(c-s) > 0
    v_ext = v_edge & ((interior - N) * (interior - S) > 0)
    # Horizontal extremum: (c-w)*(c-e) > 0
    h_ext = h_edge & ((interior - W) * (interior - E) > 0)

    all_edge_count = int(v_edge.sum() + h_edge.sum())
    ext_count = int(v_ext.sum() + h_ext.sum())

    if all_edge_count == 0:
        return {"zipper_frac": 0.0, "zipper_rms": 0.0}

    zipper_frac = ext_count / all_edge_count

    # RMS amplitude of the extremum deviations
    devs = []
    if v_ext.any():
        v_dev = interior[v_ext] - 0.5 * (N[v_ext] + S[v_ext])
        devs.append(v_dev)
    if h_ext.any():
        h_dev = interior[h_ext] - 0.5 * (W[h_ext] + E[h_ext])
        devs.append(h_dev)

    zipper_rms = 0.0
    if devs:
        all_devs = np.concatenate(devs)
        zipper_rms = float(np.sqrt(np.mean(all_devs ** 2)))

    return {"zipper_frac": zipper_frac, "zipper_rms": zipper_rms}


def analyse_all(arr: np.ndarray, edge_mask: np.ndarray = None) -> dict:
    """Run all analyses and return a merged metrics dict.

    Computes grad once and reuses it. If edge_mask is None, computes a
    per-image mask from the 90th percentile of gradient magnitude.
    """
    grad = sobel_magnitude(arr)

    if edge_mask is None:
        edge_mask = grad > np.percentile(grad, 90)

    m = {}
    m.update(analyse_checkerboard(arr))
    m.update(analyse_noise(arr))
    m.update(analyse_sharpness(arr, grad=grad))
    m.update(analyse_spectrum(arr))
    m.update(analyse_edges(arr, edge_mask))
    m.update(analyse_zipper(arr, grad))
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Full-reference metrics (used by demosaic_ground_truth.py)
#
# These operate on linear float images in [0, 1] and compare a test image
# against a known-correct reference, unlike the no-reference analyses above.
# ─────────────────────────────────────────────────────────────────────────────


def fit_gain(test: np.ndarray, ref: np.ndarray) -> float:
    """Least-squares scalar g minimising ||g*test - ref||².

    Absorbs exposure/white-level scaling differences between processing
    paths so the error measures spatial reconstruction, not global gain.
    """
    t = test.astype(np.float64)
    denom = float(np.sum(t * t))
    if denom <= 0.0:
        return 1.0
    return float(np.sum(t * ref) / denom)


def psnr(test: np.ndarray, ref: np.ndarray, mask: np.ndarray = None,
         peak: float = 1.0) -> float:
    """PSNR in dB over all pixels, or over `mask` if given."""
    d = (test.astype(np.float64) - ref.astype(np.float64)) ** 2
    if mask is not None:
        if not np.any(mask):
            return float("nan")
        d = d[mask]
    mse = float(np.mean(d))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * np.log10(peak * peak / mse)


def ssim(test: np.ndarray, ref: np.ndarray, data_range: float = 1.0,
         sigma: float = 1.5, mask: np.ndarray = None) -> float:
    """Mean SSIM (Wang et al. 2004) with a Gaussian window, averaged over
    all pixels or over `mask` if given."""
    from scipy.ndimage import gaussian_filter

    x = test.astype(np.float64)
    y = ref.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mx = gaussian_filter(x, sigma)
    my = gaussian_filter(y, sigma)
    sxx = gaussian_filter(x * x, sigma) - mx * mx
    syy = gaussian_filter(y * y, sigma) - my * my
    sxy = gaussian_filter(x * y, sigma) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / \
        ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(np.mean(s[mask])) if mask is not None else float(np.mean(s))


def classify_regions(ref: np.ndarray, flat_pct: float = 40.0,
                     coherence_thresh: float = 0.5,
                     sigma: float = 1.5) -> dict:
    """Split a reference image into flat / edge / texture masks.

    Uses the structure tensor of the reference:
      - flat:    local gradient energy at or below the `flat_pct` percentile
      - edge:    above it, with coherence ((l1-l2)/(l1+l2))² > threshold
                 (one dominant orientation)
      - texture: above it, with low coherence (no dominant orientation)
    """
    from scipy.ndimage import gaussian_filter

    y = ref.astype(np.float64)
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = 0.5 * (y[:, 2:] - y[:, :-2])
    gy[1:-1, :] = 0.5 * (y[2:, :] - y[:-2, :])
    jxx = gaussian_filter(gx * gx, sigma)
    jyy = gaussian_filter(gy * gy, sigma)
    jxy = gaussian_filter(gx * gy, sigma)
    tr = jxx + jyy
    diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2)
    coherence = np.where(tr > 1e-12, (diff / np.maximum(tr, 1e-12)) ** 2, 0.0)

    flat = tr <= np.percentile(tr, flat_pct)
    edge = ~flat & (coherence > coherence_thresh)
    texture = ~flat & ~edge
    return {"flat": flat, "edge": edge, "texture": texture}
