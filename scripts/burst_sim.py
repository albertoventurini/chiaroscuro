#!/usr/bin/env python3
"""Synthetic handheld-burst test with a known answer (TASK_BURST_MERGE step 1).

Scene
-----
A fine RGB image S at F× the simulated sensor resolution (default F=2) stands
in for the continuous scene:
- real RAWs binned 2× by `demosaic_eval bin` (measured R, G, B per pixel,
  no interpolation), centre-cropped;
- the colour dead-leaves chart and zone plate from demosaic_ground_truth.py,
  rendered at the fine resolution.

Frames
------
Frame k sees the scene through a random handheld motion T_k (translation
uniform in ±3 px, rotation N(0, 0.1°); frame 0 is the identity). For each
frame, S is resampled (cubic) at T_k of the frame's fine grid, box-averaged
F×F (100 % fill-factor pixel aperture), sampled on RGGB, given
Poisson–Gaussian noise at the same levels as the single-frame harness, and
quantised to 14 bits. Every frame has the full exposure, so a burst of N
frames collects N× the light, as a real burst does.

Truth
-----
The base frame as a perfect full-colour sensor would record it:
box-average of S, white-balanced. That is the same target the single-frame
harness uses.

Methods (scored on mono w·RGB, as in the single-frame harness)
---------------------------------------------------------------
- rt-amaze, rt-rcd: RawTherapee 5.11 on the base frame alone (single frame).
- tripod-rcd: N frames with no motion (tripod), averaged in the CFA domain,
  then RawTherapee RCD. Same light as the burst, but no new sample positions.
- stack-rcd: RCD on every handheld frame, each warped (cubic) to the base
  grid with the estimated transform, then averaged ("demosaic then stack").
- merge-oracle: burst_merge splat with the true transforms.
- merge: burst_merge splat with estimated transforms (the real thing).

The merge kernel width per (N, noise) is chosen on the two synthetic charts
only (merge-oracle over a grid, best mean rec709 PSNR) and then applied unchanged to the real
images, so the real-image scores are not tuned on themselves.

Usage:
    python3 scripts/burst_sim.py --raw-dir ~/Devel/chiaroscuro-heldout-raws \\
        --work /var/tmp/chiaroscuro-burst-sim --out results/
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tifffile
from scipy import ndimage, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_merge as bm  # noqa: E402
import demosaic_ground_truth as gt  # noqa: E402
from image_metrics import classify_regions, fit_gain, psnr, ssim  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "build" / "demosaic_eval"
RT_CLI = shutil.which("rawtherapee-cli")

FINE = 2                      # scene pixels per sensor pixel
SENSOR_W, SENSOR_H = 960, 704
NFRAMES = [1, 2, 4, 8, 16]
SHIFT_MAX = 3.0               # px, uniform per axis
ROT_SD_DEG = 0.1
BORDER = 24
SIGMAS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.45]
SCORE_WEIGHTINGS = {"rec709": gt.WEIGHTINGS["rec709"],
                    "red_strong": gt.WEIGHTINGS["red_strong"]}
RT_BORDER = 4                 # RawTherapee crops this many px per side

RT_PP3 = """[Version]
AppVersion=5.11
Version=351
[Exposure]
Auto=false
Clip=0
Compensation=0
Brightness=0
Contrast=0
Saturation=0
Black=0
HighlightCompr=0
CurveMode=Standard
Curve=0;
CurveMode2=Standard
Curve2=0;
[HLRecovery]
Enabled=false
[Color Management]
InputProfile=(camera)
ToneCurve=false
WorkingProfile=sRGB
OutputProfile=RTv4_sRGB
[RAW]
CA=false
HotPixelFilter=false
DeadPixelFilter=false
[RAW Bayer]
Method={method}
Border=4
[Sharpening]
Enabled=false
[Directional Pyramid Denoising]
Enabled=false
[LensProfile]
LcMode=none
[White Balance]
Enabled=true
Setting=Camera
"""


# ─────────────────────────────────────────────────────────────────────────────
# Scene, frames, truth
# ─────────────────────────────────────────────────────────────────────────────

def build_scenes(args, work):
    """name -> path of fine-resolution float RGB tiff (WB'd domain)."""
    fw, fh = SENSOR_W * FINE, SENSOR_H * FINE
    scenes = {}
    raws = []
    for d in args.raw_dir:
        raws += sorted(p for p in Path(d).expanduser().iterdir()
                       if p.suffix.lower() in gt.BAYER_EXTS)
    for rp in raws:
        dst = work / "scene" / f"{rp.stem}.tif"
        if not dst.exists():
            tmp = work / "scene" / f"{rp.stem}_bin2.tif"
            r = subprocess.run([str(TOOL), "bin", str(rp), str(tmp), "--factor", "2"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"skip {rp.name}: {r.stderr.strip()}")
                continue
            img = tifffile.imread(tmp)
            tmp.unlink()
            h, w = img.shape[:2]
            if h < fh or w < fw:
                print(f"skip {rp.name}: too small ({w}x{h})")
                continue
            y0, x0 = (h - fh) // 2 // 2 * 2, (w - fw) // 2 // 2 * 2
            tifffile.imwrite(dst, img[y0:y0 + fh, x0:x0 + fw].astype(np.float32))
        scenes[rp.stem] = ("real", dst)
    if not args.no_synthetic:
        for name, fn in (("synth_deadleaves",
                          lambda: gt.make_dead_leaves(fw, fh, ss=2, n=110000, seed=3)),
                         ("synth_zoneplate", lambda: gt.make_zone_plate(fw, fh, ss=2))):
            dst = work / "scene" / f"{name}.tif"
            if not dst.exists():
                print(f"rendering {name} ...")
                tifffile.imwrite(dst, fn().astype(np.float32))
            scenes[name] = ("synthetic", dst)
    return scenes


def random_motions(n, rng):
    """Frame → base transforms (A, t) in sensor coordinates. Frame 0 = identity."""
    out = [(np.eye(2), np.zeros(2))]
    cx, cy = (SENSOR_W - 1) / 2, (SENSOR_H - 1) / 2
    for _ in range(n - 1):
        th = np.deg2rad(rng.normal(0.0, ROT_SD_DEG))
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        shift = rng.uniform(-SHIFT_MAX, SHIFT_MAX, 2)
        c = np.array([cx, cy])
        t = c - A @ c + shift          # rotate about the centre, then shift
        out.append((A, t))
    return out


def render_frame(scene_sensor, A, t):
    """Full-RGB sensor image (sensor domain) of one frame: warp then box."""
    fh, fw, _ = scene_sensor.shape
    # Fine index u ↔ sensor coord s = (u − (F−1)/2) / F.
    v, u = np.mgrid[0:fh, 0:fw].astype(np.float64)
    off = (FINE - 1) / 2
    sx, sy = (u - off) / FINE, (v - off) / FINE
    bx = A[0, 0] * sx + A[0, 1] * sy + t[0]
    by = A[1, 0] * sx + A[1, 1] * sy + t[1]
    U, V = bx * FINE + off, by * FINE + off
    out = np.empty_like(scene_sensor)
    for c in range(3):
        out[..., c] = ndimage.map_coordinates(scene_sensor[..., c], [V, U],
                                              order=3, mode="reflect")
    return np.clip(gt._box_down(out, FINE), 0.0, 1.0)


def expose(rgb_sensor, noise, rng):
    """RGGB DN frame (14-bit, black 512) with Poisson–Gaussian noise."""
    a, b = gt.NOISE_LEVELS[noise]
    cfa = bm.mosaic_rggb(rgb_sensor)
    if a > 0 or b > 0:
        cfa = cfa + rng.standard_normal(cfa.shape) * np.sqrt(a * cfa + b)
    dn = np.round(cfa * (gt.WHITE - gt.BLACK) + gt.BLACK)
    return np.clip(dn, 0, gt.WHITE)


def dn_to_wb(dn):
    """DN CFA → white-balanced linear CFA (green full scale = 1)."""
    s = (dn - gt.BLACK) / (gt.WHITE - gt.BLACK)
    g = np.array([[gt.SIM_WB[0], gt.SIM_WB[1]], [gt.SIM_WB[1], gt.SIM_WB[2]]])
    h, w = s.shape
    return s * np.tile(g, (h // 2 + 1, w // 2 + 1))[:h, :w]


# ─────────────────────────────────────────────────────────────────────────────
# RawTherapee baselines
# ─────────────────────────────────────────────────────────────────────────────

def rt_demosaic(dn, method, tmpdir):
    """Demosaic a DN CFA with RawTherapee → WB'd linear RGB, full size.

    RawTherapee crops RT_BORDER px per side; those are filled by edge
    replication (they fall inside the scoring border anyway).
    """
    dng = Path(tmpdir) / f"in_{method}.dng"
    tif = Path(tmpdir) / f"out_{method}.tif"
    pp3 = Path(tmpdir) / f"{method}.pp3"
    pp3.write_text(RT_PP3.format(method=method))
    gt.write_cfa_dng(dng, dn)
    r = subprocess.run([RT_CLI, "-o", str(tif), "-p", str(pp3), "-tz", "-b16",
                        "-Y", "-c", str(dng)], capture_output=True, text=True)
    if r.returncode != 0 or not tif.exists():
        raise RuntimeError(f"rawtherapee-cli failed: {r.stderr[-500:]}")
    x = tifffile.imread(tif).astype(np.float64) / 65535.0
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return np.pad(x, ((RT_BORDER, RT_BORDER), (RT_BORDER, RT_BORDER), (0, 0)),
                  mode="edge")


def warp_to_base(rgb, A, t):
    """Resample a frame-grid RGB image onto the base grid (cubic)."""
    Ai = np.linalg.inv(A)
    ti = -Ai @ t
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    X = Ai[0, 0] * xx + Ai[0, 1] * yy + ti[0]
    Y = Ai[1, 0] * xx + Ai[1, 1] * yy + ti[1]
    out = np.empty_like(rgb)
    for c in range(3):
        out[..., c] = ndimage.map_coordinates(rgb[..., c], [Y, X], order=3,
                                              mode="nearest")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def score(rgb, ref, regions, valid):
    s = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    v = valid[s]
    res = {}
    for wname, w in SCORE_WEIGHTINGS.items():
        wn = gt.norm_w(w)
        t, r = (rgb @ wn)[s], (ref @ wn)[s]
        g = fit_gain(t[v], r[v])
        t = t * g
        res[f"{wname}_psnr"] = psnr(t, r, mask=v)
        res[f"{wname}_gain"] = g
        if wname == "rec709":
            res["rec709_ssim"] = ssim(t, r, mask=v)
            for rn, m in regions.items():
                res[f"rec709_psnr_{rn}"] = psnr(t, r, mask=m[s] & v)
    return res


def align_error(est, true, h, w):
    """RMS and max displacement error (px) of est vs true over the frame."""
    yy, xx = np.mgrid[0:h:16, 0:w:16].astype(np.float64)
    P = np.stack([xx.ravel(), yy.ravel()])
    (Ae, te), (At, tt) = est, true
    d = (Ae @ P + te[:, None]) - (At @ P + tt[:, None])
    n = np.linalg.norm(d, axis=0)
    return float(np.sqrt((n ** 2).mean())), float(n.max())


# ─────────────────────────────────────────────────────────────────────────────
# Per-scene job
# ─────────────────────────────────────────────────────────────────────────────

def run_scene(job):
    name, kind, scene_path, noises, seed, sigma_grid, cache = job
    rng = np.random.default_rng(seed)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out_rows, align_rows = [], []

    scene_wb, scene_sensor = gt.normalise_reference(tifffile.imread(scene_path))
    nmax = max(NFRAMES)
    motions = random_motions(nmax, rng)
    clean = [render_frame(scene_sensor, A, t) for A, t in motions]
    ref = clean[0] * gt.SIM_WB                  # truth: base frame, full RGB, WB'd
    regions = classify_regions(ref @ gt.norm_w(gt.WEIGHTINGS["rec709"]))
    valid = gt.valid_mask(ref)

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        for ni, noise in enumerate(noises):
            nrng = np.random.default_rng(seed * 100 + ni)
            dns = [expose(c, noise, nrng) for c in clean]
            # Tripod frames: same base view, independent noise.
            tripod = [dns[0]] + [expose(clean[0], noise, nrng) for _ in range(nmax - 1)]
            frames = [dn_to_wb(d) for d in dns]

            est = bm.align_burst(frames)
            for k in range(1, nmax):
                rms, mx = align_error(est[k], motions[k], *frames[0].shape)
                align_rows.append(dict(image=name, noise=noise, frame=k,
                                       rms=rms, max=mx))

            def emit(method, n, rgb, **extra):
                m = score(rgb, ref, regions, valid)
                out_rows.append(dict(image=name, kind=kind, noise=noise,
                                     method=method, n=n, **m, **extra))

            # Single-frame baselines.
            for meth in ("amaze", "rcd"):
                emit(f"rt-{meth}", 1, rt_demosaic(dns[0], meth, tmp))

            rcd_frames = {}
            for n in NFRAMES:
                if n > 1:
                    avg = np.mean(tripod[:n], axis=0)
                    emit("tripod-rcd", n, rt_demosaic(avg, "rcd", tmp))
                    for k in range(n):
                        if k not in rcd_frames:
                            rcd_frames[k] = rt_demosaic(dns[k], "rcd", tmp)
                    stack = np.mean([warp_to_base(rcd_frames[k], *est[k])
                                     for k in range(n)], axis=0)
                    emit("stack-rcd", n, stack)
                sigmas = sigma_grid if kind == "synthetic" else sorted(
                    set(sigma_grid.get((n, noise), [])))
                for s in sigmas:
                    emit("merge-oracle", n,
                         bm.merge_burst(frames[:n], motions[:n], sigma=s), sigma=s)
                    if kind != "synthetic":   # charts only choose sigma
                        emit("merge", n,
                             bm.merge_burst(frames[:n], est[:n], sigma=s), sigma=s)
            print(f"  {name} / {noise} done", flush=True)
    return out_rows, align_rows


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def paired(rows, a_sel, b_sel, metric):
    """Mean paired difference a − b over images, 95 % t-interval, wins."""
    a = {r["image"]: r[metric] for r in rows if a_sel(r)}
    b = {r["image"]: r[metric] for r in rows if b_sel(r)}
    common = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in common])
    if len(d) < 2:
        return None
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    lo, hi = m - h, m + h
    verdict = "better" if lo > 0.2 else "worse" if hi < -0.2 else "tie"
    return dict(mean=m, lo=lo, hi=hi, wins=int((d > 0).sum()), n=len(d),
                verdict=verdict)


def summarise(rows, aligns, noises, sigma_choice):
    real = [r for r in rows if r["kind"] == "real"]
    L = ["# Burst merge — synthetic test (step 1)", ""]
    L.append(f"Real images: {len({r['image'] for r in real})}; sensor crop "
             f"{SENSOR_W}×{SENSOR_H}; scene {FINE}× finer; motion ±{SHIFT_MAX} px, "
             f"rotation σ {ROT_SD_DEG}°.")
    L.append("")
    L.append("## Kernel width chosen on synthetic charts (merge-oracle, rec709)")
    L.append("")
    L.append("| N | " + " | ".join(noises) + " |")
    L.append("|---|" + "---|" * len(noises))
    for n in NFRAMES:
        L.append(f"| {n} | " + " | ".join(f"{sigma_choice[(n, z)]:.2f}"
                                          for z in noises) + " |")
    L.append("")
    L.append("## Alignment error (estimated vs true transform)")
    L.append("")
    L.append("| noise | RMS px (mean) | RMS px (worst frame) | max px (worst) |")
    L.append("|---|---|---|---|")
    for z in noises:
        a = [x for x in aligns if x["noise"] == z]
        L.append(f"| {z} | {np.mean([x['rms'] for x in a]):.3f} | "
                 f"{max(x['rms'] for x in a):.3f} | {max(x['max'] for x in a):.3f} |")
    L.append("")
    for metric, title in (("rec709_psnr", "Rec.709"),
                          ("red_strong_psnr", "strong red"),
                          ("rec709_psnr_texture", "Rec.709, texture regions"),
                          ("rec709_psnr_edge", "Rec.709, edge regions")):
        L.append(f"## Mean mono PSNR (dB), real images, {title}")
        L.append("")
        L.append("| noise | method | " + " | ".join(f"N={n}" for n in NFRAMES) + " |")
        L.append("|---|---|" + "---|" * len(NFRAMES))
        for z in noises:
            for meth in ("rt-amaze", "rt-rcd", "tripod-rcd", "stack-rcd",
                         "merge-oracle", "merge"):
                cells = []
                for n in NFRAMES:
                    v = [r[metric] for r in real if r["noise"] == z and r["method"] == meth
                         and r["n"] == n and r.get("sigma", sigma_choice[(n, z)])
                         == sigma_choice[(n, z)]]
                    cells.append(f"{np.mean(v):.2f}" if v else "")
                if any(cells):
                    L.append(f"| {z} | {meth} | " + " | ".join(cells) + " |")
        L.append("")

    def sel(meth, n, z):
        return lambda r: (r["kind"] == "real" and r["noise"] == z and r["method"] == meth
                          and r["n"] == n and r.get("sigma", sigma_choice[(n, z)])
                          == sigma_choice[(n, z)])

    L.append("## Paired comparisons, real images (Rec.709 PSNR, dB)")
    L.append("")
    L.append("95 % t-interval over images; better/worse when the whole interval "
             "is beyond ±0.2 dB.")
    L.append("")
    L.append("| noise | N | merge − rt-rcd (1 frame) | merge − tripod-rcd | "
             "merge − stack-rcd | merge − merge-oracle |")
    L.append("|---|---|---|---|---|---|")

    def fmt(p):
        if p is None:
            return ""
        return (f"{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] "
                f"{p['verdict']} {p['wins']}/{p['n']}")
    for z in noises:
        for n in NFRAMES:
            m = sel("merge", n, z)
            L.append(f"| {z} | {n} | "
                     f"{fmt(paired(rows, m, sel('rt-rcd', 1, z), 'rec709_psnr'))} | "
                     f"{fmt(paired(rows, m, sel('tripod-rcd', n, z), 'rec709_psnr'))} | "
                     f"{fmt(paired(rows, m, sel('stack-rcd', n, z), 'rec709_psnr'))} | "
                     f"{fmt(paired(rows, m, sel('merge-oracle', n, z), 'rec709_psnr'))} |")
    L.append("")
    return "\n".join(L)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", action="append", default=[])
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--noise", default="none,moderate,high")
    ap.add_argument("--limit", type=int, default=0, help="max real images")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if RT_CLI is None:
        sys.exit("rawtherapee-cli not found")
    work, out = Path(args.work), Path(args.out)
    (work / "scene").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    noises = args.noise.split(",")

    scenes = build_scenes(args, work)
    synth = {k: v for k, v in scenes.items() if v[0] == "synthetic"}
    real = {k: v for k, v in scenes.items() if v[0] == "real"}
    if args.limit:
        real = dict(list(real.items())[:args.limit])

    # Pass 1: synthetic charts with the full sigma grid → choose sigma.
    rows, aligns = [], []
    seeds = {n: 7919 * (i + 1) for i, n in enumerate(sorted(scenes))}
    jobs = [(n, k, str(p), noises, seeds[n], SIGMAS, str(work / "tmp"))
            for n, (k, p) in synth.items()]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r, a in ex.map(run_scene, jobs):
            rows += r
            aligns += a
    sigma_choice = {}
    for n in NFRAMES:
        for z in noises:
            best = max(SIGMAS, key=lambda s: np.mean(
                [r["rec709_psnr"] for r in rows if r["method"] == "merge-oracle"
                 and r["n"] == n and r["noise"] == z and r["sigma"] == s]))
            sigma_choice[(n, z)] = best
    print("sigma choice:", sigma_choice)

    # Pass 2: real images with the chosen sigma only.
    grid = {k: [v] for k, v in sigma_choice.items()}
    jobs = [(n, k, str(p), noises, seeds[n], grid, str(work / "tmp"))
            for n, (k, p) in real.items()]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r, a in ex.map(run_scene, jobs):
            rows += r
            aligns += a

    (out / "burst_sim_results.json").write_text(json.dumps(
        {"sigma_choice": {f"{n}_{z}": s for (n, z), s in sigma_choice.items()},
         "rows": rows, "align": aligns}, indent=1, default=float))
    md = summarise(rows, [a for a in aligns if a["image"] in real], noises, sigma_choice)
    (out / "burst_sim_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
