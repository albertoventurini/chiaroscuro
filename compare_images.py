#!/usr/bin/env python3
"""Compare monochrome conversion outputs.

Analyses a set of images for:
  - Checkerboard artifacts (Nyquist-corner energy, CB correlation)
  - Noise in flat regions (local variance in 8x8 blocks)
  - Sharpness / edge acutance (gradient percentiles)
  - Frequency spectrum breakdown (LF / MF / HF power)

Accepts any image format supported by Pillow (PNG, JPG, TIFF, etc.).

Usage:
    # Compare all images in a directory:
    python3 compare_images.py /path/to/directory

    # Compare specific files:
    python3 compare_images.py img1.jpg img2.png img3.tiff

    # Analyse only a crop region:
    python3 compare_images.py --crop 100,200,800,600 /path/to/directory

    # Crop is specified as x,y,w,h (top-left corner + dimensions).
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path

# Restrict NumPy/BLAS internal threading — must be set before numpy import
# so that worker subprocesses (forked from this process) inherit single-threaded
# BLAS.  This lets our inter-image parallelism use the cores instead.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}


def load_grey(path: Path, crop=None) -> np.ndarray:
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


def sobel_magnitude(arr: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(arr)
    gx[:, 1:-1] = -arr[:, :-2] + arr[:, 2:]
    gy = np.zeros_like(arr)
    gy[1:-1, :] = -arr[:-2, :] + arr[2:, :]
    return np.sqrt(gx**2 + gy**2)


def analyse_sharpness(arr: np.ndarray) -> dict:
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


def print_table(headers: list, rows: list):
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def parse_crop(s: str):
    parts = s.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x,y,w,h")
    return tuple(int(p) for p in parts)


def collect_images(inputs: list, extensions=IMAGE_EXTENSIONS):
    """Resolve a list of paths into (label, path) pairs."""
    results = []
    for p in inputs:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.suffix.lower() in extensions:
                    results.append((f.stem, f))
        elif p.is_file():
            results.append((p.stem, p))
        else:
            print(f"Warning: {p} not found, skipping", file=sys.stderr)
    return results


# ── Shared-memory helpers ────────────────────────────────────────────

def _shm_put(arr: np.ndarray) -> tuple:
    """Copy array into a new shared-memory block.  Returns (name, shape, dtype)."""
    shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    buf = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
    buf[:] = arr
    return (shm.name, arr.shape, arr.dtype.str)


def _shm_get(desc: tuple) -> tuple:
    """Attach to shared memory described by (name, shape, dtype).
    Returns (numpy_array, shm_handle) — caller must NOT close/unlink."""
    name, shape, dtype = desc
    shm = shared_memory.SharedMemory(name=name, create=False)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return arr, shm


def _analyse_worker(img_desc, edge_desc):
    """Worker: attach to shared arrays, analyse, return metrics dict."""
    import time as _time
    arr, shm_img = _shm_get(img_desc)
    edge_mask, shm_edge = _shm_get(edge_desc)

    timings = {}
    m = {}
    for name, fn in [
        ("checkerboard", lambda: analyse_checkerboard(arr)),
        ("noise", lambda: analyse_noise(arr)),
        ("sharpness", lambda: analyse_sharpness(arr)),
        ("spectrum", lambda: analyse_spectrum(arr)),
        ("edges", lambda: analyse_edges(arr, edge_mask)),
    ]:
        t0 = _time.monotonic()
        m.update(fn())
        timings[name] = _time.monotonic() - t0

    shm_img.close()
    shm_edge.close()
    m["_timings"] = timings
    return m


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Image files or directories containing images",
    )
    parser.add_argument(
        "--crop",
        type=parse_crop,
        default=None,
        help="Crop region as x,y,w,h (top-left corner + dimensions)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON (one object per image)",
    )
    args = parser.parse_args()

    paths = collect_images(args.inputs)
    if len(paths) < 1:
        print("No images found.", file=sys.stderr)
        sys.exit(1)

    crop = args.crop
    if crop:
        print(f"Crop region: x={crop[0]}, y={crop[1]}, w={crop[2]}, h={crop[3]}\n")

    imgs = {}
    for name, p in paths:
        try:
            imgs[name] = load_grey(p, crop)
        except Exception as e:
            print(f"Warning: could not load {p}: {e}", file=sys.stderr)

    print(f"Loaded {len(imgs)} images\n")
    for name, arr in imgs.items():
        print(f"  {name}: {arr.shape[1]}x{arr.shape[0]}")
    print()

    # Crop to common size for fair comparison
    min_h = min(a.shape[0] for a in imgs.values())
    min_w = min(a.shape[1] for a in imgs.values())
    imgs = {name: arr[:min_h, :min_w] for name, arr in imgs.items()}

    names = list(imgs.keys())

    # Compute edge mask from reference image
    ref = imgs[names[0]]
    ref_edges = sobel_magnitude(ref)
    edge_mask = ref_edges > np.percentile(ref_edges, 90)

    # Place arrays in shared memory (zero-copy for workers)
    shm_blocks = []
    img_descs = {}
    for name in names:
        desc = _shm_put(imgs[name])
        img_descs[name] = desc
        shm_blocks.append(desc[0])
    edge_desc = _shm_put(edge_mask)
    shm_blocks.append(edge_desc[0])

    try:
        workers = min(len(names), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {name: pool.submit(_analyse_worker, img_descs[name], edge_desc)
                       for name in names}
            all_metrics = {name: fut.result() for name, fut in futures.items()}
    finally:
        # Clean up shared memory
        for shm_name in shm_blocks:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
            shm.close()
            shm.unlink()

    # Print per-function timings
    print("=== Per-image analysis timings (seconds) ===\n")
    timing_headers = ["image", "checkerboard", "noise", "sharpness", "spectrum", "edges", "total"]
    timing_rows = []
    for name in names:
        t = all_metrics[name].pop("_timings")
        total = sum(t.values())
        timing_rows.append([name] + [f"{t[k]:.2f}" for k in
            ["checkerboard", "noise", "sharpness", "spectrum", "edges"]] + [f"{total:.2f}"])
    print_table(timing_headers, timing_rows)
    print()

    if args.json:
        # Convert numpy types to plain Python for JSON serialisation
        def to_python(obj):
            if isinstance(obj, (np.floating, np.float64)):
                return float(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            return obj

        out = {name: {k: to_python(v) for k, v in m.items()}
               for name, m in all_metrics.items()}
        json.dump(out, sys.stdout, indent=2)
        print()
        return

    # --- Checkerboard ---
    print("=== Checkerboard artifact detection ===\n")
    headers = ["image", "global_cb", "cb_ratio", "hf_rms", "cb_component", "cb/hf"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([
            name,
            f"{r['global_cb_corr']:.4f}",
            f"{r['global_cb_ratio']:.6f}",
            f"{r['hf_rms']:.4f}",
            f"{r['cb_component']:.4f}",
            f"{r['cb_fraction_of_hf']:.4f}",
        ])
    print_table(headers, rows)

    # --- Noise ---
    print("\n=== Noise in flat regions (20 flattest 8x8 blocks) ===\n")
    headers = ["image", "flat_noise_std", "flat_mean_lum"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([name, f"{r['flat_noise_std']:.3f}", f"{r['flat_mean_lum']:.1f}"])
    print_table(headers, rows)

    # --- Sharpness ---
    print("\n=== Sharpness (gradient magnitude) ===\n")
    headers = ["image", "mean", "p90", "p99"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([
            name,
            f"{r['mean_gradient']:.2f}",
            f"{r['p90_gradient']:.2f}",
            f"{r['p99_gradient']:.2f}",
        ])
    print_table(headers, rows)

    # --- Spectrum ---
    print("\n=== Frequency spectrum ===\n")
    headers = ["image", "LF%", "MF%", "HF%", "nyquist%"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([
            name,
            f"{r['lf_pct']:.2f}",
            f"{r['mf_pct']:.2f}",
            f"{r['hf_pct']:.2f}",
            f"{r['nyquist_pct']:.6f}",
        ])
    print_table(headers, rows)

    # --- Edge-specific analysis ---
    print(f"\n=== Edge-region analysis (edges from '{names[0]}') ===\n")
    headers = ["image", "hf_rms_edges", "hf_rms_flat", "cb_at_edges"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([
            name,
            f"{r['hf_rms_edges']:.3f}",
            f"{r['hf_rms_flat']:.3f}",
            f"{r['cb_at_edges']:.4f}",
        ])
    print_table(headers, rows)


if __name__ == "__main__":
    main()
