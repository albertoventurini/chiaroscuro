#!/usr/bin/env python3
"""Compare monochrome conversion outputs.

Analyses a set of images for:
  - Checkerboard artifacts (Nyquist-corner energy, CB correlation)
  - Noise in flat regions (local variance in 8x8 blocks)
  - Sharpness / edge acutance (gradient percentiles)
  - Frequency spectrum breakdown (LF / MF / HF power)
  - Zipper artifact detection (perpendicular extrema at edges)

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

from image_metrics import (
    analyse_checkerboard,
    analyse_edges,
    analyse_noise,
    analyse_sharpness,
    analyse_spectrum,
    analyse_zipper,
    load_grey,
    sobel_magnitude,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}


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

    # Compute gradient once, reuse for sharpness and zipper
    t0 = _time.monotonic()
    grad = sobel_magnitude(arr)
    grad_time = _time.monotonic() - t0

    for name, fn in [
        ("checkerboard", lambda: analyse_checkerboard(arr)),
        ("noise", lambda: analyse_noise(arr)),
        ("sharpness", lambda: analyse_sharpness(arr, grad=grad)),
        ("spectrum", lambda: analyse_spectrum(arr)),
        ("edges", lambda: analyse_edges(arr, edge_mask)),
        ("zipper", lambda: analyse_zipper(arr, grad)),
    ]:
        t0 = _time.monotonic()
        m.update(fn())
        timings[name] = _time.monotonic() - t0

    # Include grad computation time in sharpness timing
    timings["sharpness"] += grad_time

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
    timing_keys = ["checkerboard", "noise", "sharpness", "spectrum", "edges", "zipper"]
    timing_headers = ["image"] + timing_keys + ["total"]
    timing_rows = []
    for name in names:
        t = all_metrics[name].pop("_timings")
        total = sum(t.values())
        timing_rows.append([name] + [f"{t[k]:.2f}" for k in timing_keys] + [f"{total:.2f}"])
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

    # --- Zipper artifact detection ---
    print(f"\n=== Zipper artifact detection ===\n")
    headers = ["image", "zipper_frac", "zipper_rms"]
    rows = []
    for name in names:
        r = all_metrics[name]
        rows.append([
            name,
            f"{r['zipper_frac']:.4f}",
            f"{r['zipper_rms']:.2f}",
        ])
    print_table(headers, rows)


if __name__ == "__main__":
    main()
