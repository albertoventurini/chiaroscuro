#!/usr/bin/env python3
"""Extract 1D tone curves from B&W HaldCLUTs, composing linear→sRGB→HaldCLUT.

Usage:
    python3 scripts/extract_haldclut_curve.py <haldclut.png> [<haldclut2.png> ...]

Extracts the neutral diagonal (R=G=B) from each HaldCLUT and composes it with
sRGB gamma to produce a linear-input → display-output tone curve suitable for
raw_mono preset definitions.
"""

import sys
import numpy as np
from PIL import Image


def linear_to_srgb(x):
    """Linear [0,1] → sRGB [0,1] gamma encoding."""
    return np.where(x <= 0.0031308, x * 12.92,
                    1.055 * np.power(np.maximum(x, 0.0031308), 1.0/2.4) - 0.055)


def extract_diagonal(path):
    """Extract neutral diagonal from HaldCLUT (works for both RGB and grayscale)."""
    img = Image.open(path)
    total = img.size[0] * img.size[1]
    level = round(total ** (1.0/6.0))
    clut_size = level * level

    if img.mode == 'L':
        px = np.array(img).flatten().astype(np.float64) / 255.0
        lut_in, lut_out = [], []
        for v in range(clut_size):
            idx = v + clut_size * v + clut_size * clut_size * v
            if idx < total:
                lut_in.append(v / (clut_size - 1))
                lut_out.append(px[idx])
    else:
        pixels = np.array(img).reshape(-1, 3).astype(np.float64) / 255.0
        lut_in, lut_out = [], []
        for v in range(clut_size):
            idx = v + clut_size * v + clut_size * clut_size * v
            if idx < len(pixels):
                lut_in.append(v / (clut_size - 1))
                lut_out.append(np.mean(pixels[idx]))

    return np.array(lut_in), np.array(lut_out)


def compose_linear_to_display(lut_in, lut_out, linear_inputs):
    """Compose linear→sRGB→HaldCLUT for each linear input value."""
    results = []
    for lin in linear_inputs:
        srgb_val = float(linear_to_srgb(np.array([lin]))[0])
        out_val = float(np.interp(srgb_val, lut_in, lut_out))
        results.append((lin, out_val, srgb_val))
    return results


# 15-point sample inputs matching raw_mono preset format
SAMPLE_15 = [0.000, 0.011, 0.023, 0.045, 0.090, 0.130, 0.180, 0.250,
             0.350, 0.480, 0.630, 0.780, 0.850, 0.950, 1.000]


def analyse_film(name, path):
    print(f"\n{'='*60}")
    print(f"  {name}  ({path})")
    print(f"{'='*60}")

    lut_in, lut_out = extract_diagonal(path)

    # Raw sRGB→sRGB transform (the HaldCLUT character itself)
    print(f"\nRaw HaldCLUT diagonal (sRGB→sRGB) at key points:")
    for srgb in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        out = float(np.interp(srgb, lut_in, lut_out))
        slope = (float(np.interp(srgb + 0.02, lut_in, lut_out)) -
                 float(np.interp(srgb - 0.02, lut_in, lut_out))) / 0.04
        print(f"  sRGB {srgb:.2f} → {out:.3f}  (local slope: {slope:.2f})")

    # Composed linear→display curve
    results = compose_linear_to_display(lut_in, lut_out, SAMPLE_15)
    print(f"\n15-point curve (linear→display) for presets.h:")
    for lin, out, srgb in results:
        print(f"  {{{lin:.3f}f, {out:.3f}f}},")

    # Slope analysis
    print(f"\nSlope analysis (output_delta / input_delta):")
    for i in range(1, len(results)):
        lin_prev, out_prev, _ = results[i-1]
        lin_curr, out_curr, _ = results[i]
        dx = lin_curr - lin_prev
        dy = out_curr - out_prev
        slope = dy / dx if dx > 0 else float('inf')
        print(f"  {lin_prev:.3f}→{lin_curr:.3f}: slope={slope:.2f}")

    return results


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <haldclut.png> [<haldclut2.png> ...]")
        sys.exit(1)

    all_results = {}
    for path in sys.argv[1:]:
        name = path.rsplit('/', 1)[-1].replace('.png', '')
        all_results[name] = analyse_film(name, path)

    # Comparison table if multiple films
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print(f"  COMPARISON TABLE")
        print(f"{'='*60}")
        names = list(all_results.keys())
        header = f"{'Input':>7s}"
        for n in names:
            short = n[:16]
            header += f"  {short:>16s}"
        print(header)
        for i, lin in enumerate(SAMPLE_15):
            row = f"{lin:7.3f}"
            for n in names:
                _, out, _ = all_results[n][i]
                row += f"  {out:16.3f}"
            print(row)
