#!/usr/bin/env python3
"""Ground-truth evaluation of Bayer-to-mono demosaic modes.

Every earlier comparison in this project used no-reference metrics
(gradient percentiles, checkerboard fraction, MF%), which reward artefacts
as readily as detail.  This harness instead builds Bayer mosaics from
images whose full RGB is *known*, runs each demosaic mode, and compares the
mono result against the true w·RGB for several channel weightings.

Ground-truth sources
--------------------
1. Real RAWs, binned: each N×N block of a real Bayer RAW is averaged per
   CFA channel into one RGB pixel (`demosaic_eval bin`).  No interpolation
   is involved, so the result is genuine full-colour camera data at 1/N
   resolution (default N=4; channel centroids differ by ≤1/4 output pixel).
   Caveat: box downsampling leaves more energy near Nyquist than a real
   lens-limited capture, so this is a harder test than a typical photo.
2. Synthetic: a colour dead-leaves chart and a colour zone plate, rendered
   with 4× supersampling.

Mosaic simulation
-----------------
The WB'd RGB reference is divided by typical daylight WB gains (R 2.0,
B 1.6) to get sensor-domain values, optionally given Poisson–Gaussian noise
(var = a·s + b, s in [0,1] of full scale), quantised to 14 bits with black
512, sampled on an RGGB pattern and written as a CFA DNG with an identity
camera→sRGB matrix and AsShotNeutral = 1/gains.  The pipeline's own WB
step therefore maps it straight back to the reference space.

Measurement
-----------
`demosaic_eval run <mode>` reproduces pipeline_runner's stages 3–7 for one
mode and dumps the demosaiced float RGB.  For each weighting w (normalised
to sum 1) the test mono is w·RGB_out, the reference is w·RGB_ref.  A single
least-squares gain per (image, mode) absorbs white-level/exposure scaling;
the fitted gain is reported so systematic tonal shifts stay visible.
Metrics: PSNR (peak 1.0) and SSIM over the frame minus a 10 px border, and
PSNR within flat / edge / texture regions classified from the Rec.709
reference with the structure tensor.

This measures the idealised mono w·RGB.  The app itself renders colour
filters through a gain map from chroma-denoised RGB, which this does not
reproduce.

Usage:
    python3 scripts/demosaic_ground_truth.py --raw-dir ~/Syncthing/raw-mono \\
        --work /tmp/gt --out results/  [--noise none,moderate,high] [--jobs 7]
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_metrics import classify_regions, fit_gain, psnr, ssim  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DEFAULT_TOOL = REPO / "build" / "demosaic_eval"

BAYER_EXTS = {".orf", ".cr2", ".cr3", ".nef", ".arw", ".rw2", ".pef", ".dng"}

# Simulated camera WB gains (sensor → WB'd), typical daylight.
SIM_WB = np.array([2.0, 1.0, 1.6])
BLACK = 512
WHITE = 16383
BORDER = 10
CLIP_REF = 0.95   # WB'd value (green full scale = 1) above which a pixel is excluded

# Noise levels: (a, b) for var = a·s + b, s = sensor signal in [0, 1].
NOISE_LEVELS = {
    "none":     (0.0, 0.0),
    "moderate": (1.0 / 4000.0, (3.0 / 4000.0) ** 2),   # ~4000 e- full scale
    "high":     (1.0 / 500.0, (3.0 / 500.0) ** 2),     # ~500 e- full scale
}

# Target mono weightings (R, G, B), normalised to sum 1 before use.
WEIGHTINGS = {
    "cfa":        (0.25, 0.50, 0.25),      # CFA-native luminance (Alleysson)
    "rec709":     (0.2126, 0.7152, 0.0722),
    "native_opt": (0.1095, 0.8595, 0.0310),  # current native Optuna defaults
    "red":        (0.45, 0.40, 0.15),      # 'red' filter preset
    "red_strong": (0.70, 0.20, 0.10),      # deep red (e.g. Wratten 25-like)
}

# Demosaic modes producing RGB via demosaic_eval.  native-w is added per
# weighting (native with --lum-weights matched to the target).
RGB_MODES = {
    "native":       ["native"],
    "native-noxt":  ["native", "--no-xtalk"],
    # Ablation: no crosstalk correction and no zipper correction, so the
    # measured CFA samples pass through untouched (diagnostic, not a default).
    "native-raw":   ["native", "--no-xtalk", "--zipper-strength", "0"],
    "amaze-native": ["amaze-native"],
    "ahd-native":   ["ahd-native"],
    "rcd":          ["rcd"],
    "libraw":       ["libraw"],
    "bilinear":     ["bilinear"],
    "jddcnn":       ["jddcnn"],
}

# XYZ (D65) → linear sRGB.  Used as DNG ColorMatrix1 (XYZ → camera) so that
# camera space == linear sRGB and LibRaw's camera→sRGB matrix is identity.
XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic charts
# ─────────────────────────────────────────────────────────────────────────────

def _box_down(img, f):
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    img = img[:h, :w]
    return img.reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))


def _hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(np.shape(h) + (3,))
    for k, (r, g, b) in enumerate(table):
        m = i == k
        out[m] = np.stack([np.broadcast_to(r, np.shape(h))[m],
                           np.broadcast_to(g, np.shape(h))[m],
                           np.broadcast_to(b, np.shape(h))[m]], axis=-1)
    return out


def make_dead_leaves(w=1024, h=768, ss=4, n=30000, seed=1):
    """Colour dead-leaves chart: occluding disks, power-law radii, random hues."""
    rng = np.random.default_rng(seed)
    W, H = w * ss, h * ss
    img = np.zeros((H, W, 3), np.float32)
    rmin, rmax = 1.5 * ss, 120.0 * ss
    # Radius ~ r^-3 (scale-invariant dead leaves).
    u = rng.random(n)
    radii = 1.0 / np.sqrt(u * (rmin ** -2 - rmax ** -2) + rmax ** -2)
    cols = _hsv_to_rgb(rng.random(n), rng.uniform(0.0, 1.0, n) ** 0.7,
                       rng.uniform(0.05, 1.0, n))
    cx, cy = rng.uniform(0, W, n), rng.uniform(0, H, n)
    for k in range(n):  # painter's order: later disks occlude earlier ones
        r = radii[k]
        x0, x1 = int(max(0, cx[k] - r)), int(min(W, cx[k] + r + 1))
        y0, y1 = int(max(0, cy[k] - r)), int(min(H, cy[k] + r + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m = (xx - cx[k]) ** 2 + (yy - cy[k]) ** 2 <= r * r
        img[y0:y1, x0:x1][m] = cols[k]
    return _box_down(img, ss).astype(np.float32)


def make_zone_plate(w=1024, h=768, ss=4):
    """Colour zone plate: luminance chirp reaching Nyquist at the corners,
    tinted with a saturated hue that rotates with angle."""
    W, H = w * ss, h * ss
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    x = (x - W / 2) / ss
    y = (y - H / 2) / ss
    r2 = x * x + y * y
    rmax = np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
    alpha = np.pi / (2 * rmax)  # local frequency 2·alpha·r = π at r = rmax
    lum = 0.5 + 0.45 * np.cos(alpha * r2)
    hue = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    tint = _hsv_to_rgb(hue, np.full_like(hue, 0.6), np.ones_like(hue))
    img = (lum[..., None] * tint).astype(np.float32)
    return _box_down(img, ss).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Mosaic + DNG
# ─────────────────────────────────────────────────────────────────────────────

def normalise_reference(rgb):
    """Scale WB'd RGB so the 99.9th-percentile sensor value is 0.9, clip the
    rest to full scale, and return (reference_rgb, sensor_rgb)."""
    rgb = np.maximum(rgb.astype(np.float64), 0.0)
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    rgb = rgb[:h, :w]
    sensor = rgb / SIM_WB
    p = np.percentile(sensor.max(axis=2), 99.9)
    sensor = np.clip(sensor * (0.9 / max(p, 1e-9)), 0.0, 1.0)
    return sensor * SIM_WB, sensor


def mosaic_rggb(sensor):
    h, w, _ = sensor.shape
    cfa = np.empty((h, w))
    cfa[0::2, 0::2] = sensor[0::2, 0::2, 0]
    cfa[0::2, 1::2] = sensor[0::2, 1::2, 1]
    cfa[1::2, 0::2] = sensor[1::2, 0::2, 1]
    cfa[1::2, 1::2] = sensor[1::2, 1::2, 2]
    return cfa


def _srational(vals, den=10000):
    out = []
    for v in vals:
        out += [int(round(v * den)), den]
    return out


def write_cfa_dng(path, cfa_dn):
    neutral = 1.0 / SIM_WB
    extratags = [
        (33421, 3, 2, (2, 2), True),               # CFARepeatPatternDim
        (33422, 1, 4, (0, 1, 1, 2), True),         # CFAPattern RGGB
        (50706, 1, 4, (1, 4, 0, 0), True),         # DNGVersion
        (50707, 1, 4, (1, 1, 0, 0), True),         # DNGBackwardVersion
        (50708, 2, 0, "Chiaroscuro Synthetic", True),  # UniqueCameraModel
        (50710, 1, 3, (0, 1, 2), True),            # CFAPlaneColor
        (50711, 3, 1, 1, True),                    # CFALayout
        (50713, 3, 2, (1, 1), True),               # BlackLevelRepeatDim
        (50714, 4, 1, BLACK, True),                # BlackLevel
        (50717, 4, 1, WHITE, True),                # WhiteLevel
        (50721, 10, 9, _srational(XYZ_TO_SRGB.ravel()), True),  # ColorMatrix1
        (50778, 3, 1, 21, True),                   # CalibrationIlluminant1 D65
        (50728, 5, 3, _srational(neutral, 1000000), True),  # AsShotNeutral
        (271, 2, 0, "Chiaroscuro", True),          # Make
        (272, 2, 0, "Synthetic", True),            # Model
    ]
    tifffile.imwrite(
        path, cfa_dn.astype(np.uint16), photometric=32803,
        subfiletype=0, extratags=extratags,
        metadata=None,
        software="Chiaroscuro demosaic_ground_truth",
    )


def simulate(sensor, noise, seed):
    a, b = NOISE_LEVELS[noise]
    cfa = mosaic_rggb(sensor)
    if a > 0 or b > 0:
        rng = np.random.default_rng(seed)
        cfa = cfa + rng.standard_normal(cfa.shape) * np.sqrt(a * cfa + b)
    dn = np.round(cfa * (WHITE - BLACK) + BLACK)
    return np.clip(dn, 0, WHITE)


def direct_readout(cfa_dn):
    """WB'd CFA values used as a mono image directly (no demosaic)."""
    s = (cfa_dn - BLACK) / (WHITE - BLACK)
    g = np.empty_like(s)
    g[0::2, 0::2] = SIM_WB[0]
    g[0::2, 1::2] = SIM_WB[1]
    g[1::2, 0::2] = SIM_WB[1]
    g[1::2, 1::2] = SIM_WB[2]
    return s * g


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_tool(tool, args, timeout=600):
    env = dict(os.environ, OMP_NUM_THREADS="2")
    r = subprocess.run([str(tool)] + args, capture_output=True, text=True,
                       timeout=timeout, env=env)
    return r.returncode, r.stderr.strip()


def norm_w(w):
    w = np.asarray(w, np.float64)
    return w / w.sum()


def valid_mask(ref):
    """Pixels safely below the WB'd clip point (green full scale = 1.0).

    LibRaw clips WB'd channels at full scale, while our pipeline keeps the
    headroom; highlight handling is not what this harness measures, so
    near-clip pixels (dilated by 3 px) are excluded for every mode.
    """
    from scipy.ndimage import binary_erosion
    ok = ref.max(axis=2) < CLIP_REF
    return binary_erosion(ok, iterations=3, border_value=1)


def colour_fit(rgb, ref, mask):
    """Least-squares 3×3 matrix M with rgb·M ≈ ref over `mask`.

    Applying it removes any global colour transform a mode applies (e.g.
    native's crosstalk correction), leaving spatial reconstruction error.
    """
    a = rgb[mask].reshape(-1, 3)
    b = ref[mask].reshape(-1, 3)
    m, *_ = np.linalg.lstsq(a, b, rcond=None)
    return rgb @ m


def evaluate(out_mono, ref_mono, regions, valid, cfit_mono=None):
    s = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    t, r, v = out_mono[s], ref_mono[s], valid[s]
    g = fit_gain(t[v], r[v])
    t = t * g
    res = {"gain": g, "psnr": psnr(t, r, mask=v), "ssim": ssim(t, r, mask=v)}
    for name, m in regions.items():
        res["psnr_" + name] = psnr(t, r, mask=m[s] & v)
    res["psnr_cfit"] = (psnr(cfit_mono[s], r, mask=v)
                        if cfit_mono is not None else res["psnr"])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", action="append", default=[],
                    help="directory of Bayer RAWs to bin as ground truth "
                         "(repeatable)")
    ap.add_argument("--raw", action="append", default=[],
                    help="individual Bayer RAW file (repeatable)")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--bin-factor", type=int, default=4)
    ap.add_argument("--noise", default="none,moderate,high")
    ap.add_argument("--modes", default=",".join(list(RGB_MODES) + ["native-w", "direct"]))
    ap.add_argument("--tool", default=str(DEFAULT_TOOL))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--work", required=True, help="cache directory")
    ap.add_argument("--out", required=True, help="results directory")
    args = ap.parse_args()

    tool = Path(args.tool)
    if not tool.exists():
        sys.exit(f"demosaic_eval not found at {tool}; build it with "
                 "`cmake --build build --target demosaic_eval`")
    work, out = Path(args.work), Path(args.out)
    for d in ("ref", "dng", "rgb"):
        (work / d).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    noises = args.noise.split(",")
    modes = args.modes.split(",")

    # ── 1. Ground-truth RGB references ──
    raws = [Path(p) for p in args.raw]
    for d in args.raw_dir:
        raws += sorted(p for p in Path(d).expanduser().iterdir()
                       if p.suffix.lower() in BAYER_EXTS)
    sources = {}  # name -> (kind, path to float RGB tiff)
    for rp in raws:
        name = rp.stem
        tif = work / "ref" / f"{name}_bin{args.bin_factor}.tif"
        if not tif.exists():
            rc, err = run_tool(tool, ["bin", str(rp), str(tif),
                                      "--factor", str(args.bin_factor)])
            if rc != 0:
                print(f"skip {rp}: {err}")
                continue
        sources[name] = ("real", tif)
    if not args.no_synthetic:
        for name, fn in (("synth_deadleaves", make_dead_leaves),
                         ("synth_zoneplate", make_zone_plate)):
            tif = work / "ref" / f"{name}.tif"
            if not tif.exists():
                print(f"rendering {name} ...")
                tifffile.imwrite(tif, fn())
            sources[name] = ("synthetic", tif)

    # ── 2. Mosaics ──
    refs, dngs = {}, {}
    for si, (name, (kind, tif)) in enumerate(sorted(sources.items())):
        ref, sensor = normalise_reference(tifffile.imread(tif))
        refs[name] = ref
        for ni, noise in enumerate(noises):
            dng = work / "dng" / f"{name}_{noise}.dng"
            if not dng.exists():
                write_cfa_dng(dng, simulate(sensor, noise, seed=1000 * si + ni))
            dngs[(name, noise)] = dng

    # ── 3. Demosaic runs ──
    jobs = {}  # key -> args
    for (name, noise), dng in dngs.items():
        for mode in modes:
            if mode in RGB_MODES:
                key = (name, noise, mode)
                jobs[key] = RGB_MODES[mode]
            elif mode == "native-w":
                for wname, w in WEIGHTINGS.items():
                    wn = norm_w(w)
                    key = (name, noise, f"native-w:{wname}")
                    jobs[key] = ["native", "--lum-weights",
                                 f"{wn[0]:.4f},{wn[2]:.4f}"]

    def do(item):
        (name, noise, mode), margs = item
        dst = work / "rgb" / f"{name}_{noise}_{mode.replace(':', '_')}.tif"
        if dst.exists():
            return item[0], dst, 0, ""
        rc, err = run_tool(tool, ["run", margs[0], str(dngs[(name, noise)]),
                                  str(dst)] + margs[1:])
        return item[0], dst, rc, err

    outputs, unavailable = {}, set()
    print(f"{len(jobs)} demosaic runs ({args.jobs} parallel) ...")
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for key, dst, rc, err in ex.map(do, jobs.items()):
            if rc == 0:
                outputs[key] = dst
            else:
                unavailable.add(key[2])
                if rc != 3:
                    print(f"FAILED {key}: {err}")
    if unavailable:
        print("unavailable/failed modes:", ", ".join(sorted(unavailable)))

    # ── 4. Metrics ──
    rows = []
    for name, ref in sorted(refs.items()):
        kind = sources[name][0]
        regions = classify_regions(ref @ norm_w(WEIGHTINGS["rec709"]))
        valid = valid_mask(ref)
        for noise in noises:
            direct = None
            if "direct" in modes:
                direct = direct_readout(
                    tifffile.imread(dngs[(name, noise)]).astype(np.float64))
            rgb_cache = {}
            for wname, w in WEIGHTINGS.items():
                wn = norm_w(w)
                ref_mono = ref @ wn
                cands = {}
                for mode in modes:
                    if mode in RGB_MODES:
                        cands[mode] = (name, noise, mode)
                    elif mode == "native-w":
                        cands["native-w"] = (name, noise, f"native-w:{wname}")
                for label, key in cands.items():
                    if key not in outputs:
                        continue
                    if key not in rgb_cache:
                        rgb = tifffile.imread(outputs[key]).astype(np.float64)
                        if rgb.shape != ref.shape:
                            print(f"shape mismatch {key}: {rgb.shape} vs {ref.shape}")
                            rgb_cache[key] = None
                        else:
                            rgb_cache[key] = (rgb, colour_fit(rgb, ref, valid))
                    if rgb_cache[key] is None:
                        continue
                    rgb, rgb_cfit = rgb_cache[key]
                    m = evaluate(rgb @ wn, ref_mono, regions, valid, rgb_cfit @ wn)
                    rows.append(dict(image=name, kind=kind, noise=noise,
                                     weighting=wname, mode=label, **m))
                if direct is not None:
                    m = evaluate(direct, ref_mono, regions, valid)
                    rows.append(dict(image=name, kind=kind, noise=noise,
                                     weighting=wname, mode="direct", **m))
            print(f"  scored {name} / {noise}")

    (out / "ground_truth_results.json").write_text(json.dumps(
        {"weightings": WEIGHTINGS, "noise_levels": NOISE_LEVELS,
         "sim_wb": SIM_WB.tolist(), "bin_factor": args.bin_factor,
         "rows": rows}, indent=1))
    md = summarise(rows, noises)
    (out / "ground_truth_results.md").write_text(md)
    print(md)


# ─────────────────────────────────────────────────────────────────────────────
# Summary tables
# ─────────────────────────────────────────────────────────────────────────────

MODE_ORDER = ["native", "native-noxt", "native-raw", "native-w", "rcd", "amaze-native", "ahd-native",
              "libraw", "jddcnn", "bilinear", "direct"]


def _mean(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def pivot(rows, kind, noises, metric):
    """Compact table: Δ<metric> vs amaze-native per weighting × noise."""
    modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in rows)]
    out = [f"| noise | weighting | AMaZE | " + " | ".join(modes) + " |",
           "|---|---|---|" + "---|" * len(modes)]
    for noise in noises:
        for wname in WEIGHTINGS:
            sel = [r for r in rows if r["kind"] == kind and r["noise"] == noise
                   and r["weighting"] == wname]
            am = {r["image"]: r[metric] for r in sel if r["mode"] == "amaze-native"}
            if not am:
                continue
            cells = []
            for m in modes:
                d = [r[metric] - am[r["image"]] for r in sel
                     if r["mode"] == m and r["image"] in am]
                cells.append(f"{_mean(d):+.2f}" if d else "–")
            out.append(f"| {noise} | {wname} | {_mean(am.values()):.2f} | "
                       + " | ".join(cells) + " |")
    return "\n".join(out)


def summarise(rows, noises):
    lines = []
    kinds = sorted({r["kind"] for r in rows})
    for kind in kinds:
        imgs = sorted({r["image"] for r in rows if r["kind"] == kind})
        lines.append(f"## {kind} set ({len(imgs)} images: {', '.join(imgs)})\n")
        lines.append("### Summary: ΔPSNR vs amaze-native (dB, mean over images)\n")
        lines.append(pivot(rows, kind, noises, "psnr"))
        lines.append("\n### Summary: ΔPSNR vs amaze-native after a per-image "
                     "3×3 colour fit (spatial error only)\n")
        lines.append(pivot(rows, kind, noises, "psnr_cfit"))
        lines.append("")
        lines.append("Detail tables: mean over images. PSNR in dB vs true w·RGB "
                     "(after a single fitted gain, near-clip pixels excluded); "
                     "Δ = PSNR − amaze-native PSNR on the same image, averaged; "
                     "wins = images where the mode beats amaze-native; cfit = "
                     "PSNR after a per-image 3×3 colour fit.\n")
        for noise in noises:
            for wname in WEIGHTINGS:
                sel = [r for r in rows if r["kind"] == kind and r["noise"] == noise
                       and r["weighting"] == wname]
                if not sel:
                    continue
                amaze = {r["image"]: r["psnr"] for r in sel if r["mode"] == "amaze-native"}
                lines.append(f"### noise={noise}, weighting={wname} "
                             f"{tuple(round(x, 4) for x in WEIGHTINGS[wname])}\n")
                lines.append("| mode | PSNR | Δ vs AMaZE | wins | SSIM | flat | edge | texture | cfit | gain |")
                lines.append("|---|---|---|---|---|---|---|---|---|---|")
                for mode in MODE_ORDER:
                    mr = [r for r in sel if r["mode"] == mode]
                    if not mr:
                        continue
                    f = lambda k: _mean([r[k] for r in mr])
                    d = [r["psnr"] - amaze[r["image"]] for r in mr if r["image"] in amaze]
                    wins = sum(1 for x in d if x > 0)
                    lines.append(
                        f"| {mode} | {f('psnr'):.2f} | "
                        f"{_mean(d):+.2f} | {wins}/{len(d)} | {f('ssim'):.4f} | "
                        f"{f('psnr_flat'):.2f} | {f('psnr_edge'):.2f} | "
                        f"{f('psnr_texture'):.2f} | {f('psnr_cfit'):.2f} | "
                        f"{f('gain'):.3f} |")
                lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
