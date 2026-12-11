#!/usr/bin/env python3
"""Synthetic handheld-burst test with a known answer (TASK_BURST_MERGE steps 1, 1b).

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
- merge-iso: step 1 isotropic splat (burst_merge.merge_burst), estimated
  transforms.
- merge-aniso: adaptive anisotropic kernel (burst_merge.merge_adaptive).
- merge-guided: merge-aniso with R/B rebuilt from G by a guided filter.
- merge-aniso-oracle (N=8 only): merge-aniso with the true transforms.
Bursts of N = 2, 4, 8 frames.

All merge parameters per (N, noise) are chosen on the two synthetic charts
only (true transforms; iso σ over a grid, adaptive kernel by coordinate
descent, guided R/B over a grid; objective: mean of Rec.709 and strong-red
PSNR), then applied unchanged to the real images, so the real-image scores
are not tuned on themselves. The merges get the simulated noise model
(a calibrated noise profile, in a real camera).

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
NFRAMES = [2, 4, 8]           # target bursts are 4–8 frames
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

def score(rgb, ref, regions, valid, regions_too=True):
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
        if wname == "rec709" and regions_too:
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
# Simulation of one scene
# ─────────────────────────────────────────────────────────────────────────────

def noise_model(noise):
    """burst_merge noise argument: sensor-unit Poisson–Gaussian (a, b) and
    the WB gains (dn_to_wb multiplies each sample by its channel gain)."""
    a, b = gt.NOISE_LEVELS[noise]
    return a, b, tuple(gt.SIM_WB)


def simulate(scene_path, noises, seed):
    """Yield (noise, dict) with frames, tripod frames, motions and truth."""
    rng = np.random.default_rng(seed)
    scene_wb, scene_sensor = gt.normalise_reference(tifffile.imread(scene_path))
    nmax = max(NFRAMES)
    motions = random_motions(nmax, rng)
    clean = [render_frame(scene_sensor, A, t) for A, t in motions]
    ref = clean[0] * gt.SIM_WB                  # truth: base frame, full RGB, WB'd
    valid = gt.valid_mask(ref)
    for ni, noise in enumerate(noises):
        nrng = np.random.default_rng(seed * 100 + ni)
        dns = [expose(c, noise, nrng) for c in clean]
        # Tripod frames: same base view, independent noise.
        tripod = [dns[0]] + [expose(clean[0], noise, nrng) for _ in range(nmax - 1)]
        yield noise, dict(dns=dns, tripod=tripod, frames=[dn_to_wb(d) for d in dns],
                          motions=motions, ref=ref, valid=valid)


# ─────────────────────────────────────────────────────────────────────────────
# Pass 1: kernel parameters chosen on the synthetic charts only
# ─────────────────────────────────────────────────────────────────────────────

# Coordinate-descent grids for the adaptive kernel (burst_merge.ADAPTIVE_DEFAULTS).
ANISO_GRID = {
    "k_detail": [0.15, 0.2, 0.25, 0.3, 0.35, 0.45],
    "k_stretch": [1.0, 2.0, 3.0, 4.0, 6.0],
    "k_flat": [0.4, 0.6, 0.8, 1.0, 1.4, 2.0],
    "z_lo": [0.5, 1.0, 2.0, 3.0, 5.0, 8.0],
    "z_w": [1.0, 2.0, 4.0, 8.0, 16.0],
    "n_min": [0.25, 0.5, 1.0, 2.0, 4.0],
    "guide": ["base", "mean", "merge"],
    "rho": [1.0, 1.5, 2.0, 3.0],
}
GUIDED_GRID = {"gf_sigma": [0.75, 1.0, 1.5, 2.0, 3.0],
               "gf_eps": [0.001, 0.003, 0.01, 0.03, 0.1]}
CD_SWEEPS = 2


def _aniso_params(p):
    q = {k: v for k, v in p.items() if k != "z_w"}
    q["z_hi"] = p["z_lo"] + p["z_w"]
    return q


def chart_frames(job):
    """Simulate a chart and cache its frames per noise level (npz)."""
    name, scene_path, noises, seed, cache = job
    out = {}
    for noise, d in simulate(scene_path, noises, seed):
        f = Path(cache) / f"chart_{name}_{noise}.npz"
        np.savez(f, frames=np.array(d["frames"]), ref=d["ref"], valid=d["valid"],
                 A=np.array([m[0] for m in d["motions"]]),
                 t=np.array([m[1] for m in d["motions"]]))
        out[noise] = str(f)
    print(f"  chart {name} simulated", flush=True)
    return name, out


def _chart_score(rgb, c):
    m = score(rgb, c["ref"], {}, c["valid"], regions_too=False)
    return 0.5 * (m["rec709_psnr"] + m["red_strong_psnr"]), m


def tune_cell(job):
    """Choose iso σ, adaptive-kernel and guided-R/B parameters for one
    (N, noise) cell on the charts (true motion). Objective: mean over charts
    of the mean of Rec.709 and strong-red PSNR."""
    n, noise, chart_files = job
    charts = []
    for f in chart_files:
        z = np.load(f)
        charts.append(dict(frames=list(z["frames"][:n]), ref=z["ref"], valid=z["valid"],
                           motions=list(zip(z["A"][:n], z["t"][:n]))))
    ng = noise_model(noise)
    log = []

    def evaluate(fn):
        vals = [_chart_score(fn(c), c)[0] for c in charts]
        return float(np.mean(vals)), vals

    # Isotropic kernel (step 1 merge).
    iso = {s: evaluate(lambda c: bm.merge_burst(c["frames"], c["motions"], sigma=s))[0]
           for s in SIGMAS}
    sigma = max(iso, key=iso.get)

    # Adaptive kernel: coordinate descent from the defaults.
    p = {k: bm.ADAPTIVE_DEFAULTS[k] for k in
         ("k_detail", "k_stretch", "k_flat", "z_lo", "n_min", "guide", "rho")}
    p["guide"] = "base"           # Wronski's choice as the starting point
    p["k_detail"] = sigma
    p["z_w"] = bm.ADAPTIVE_DEFAULTS["z_hi"] - bm.ADAPTIVE_DEFAULTS["z_lo"]
    seen = {}

    def obj(pp):
        key = tuple(sorted(pp.items()))
        if key not in seen:
            seen[key] = evaluate(lambda c: bm.merge_adaptive(
                c["frames"], c["motions"], _aniso_params(pp), noise=ng))[0]
            log.append(dict(pp, score=seen[key]))
        return seen[key]
    best = obj(p)
    for _ in range(CD_SWEEPS):
        improved = False
        for k, grid in ANISO_GRID.items():
            for v in grid:
                cand = dict(p, **{k: v})
                s = obj(cand)
                if s > best + 1e-4:
                    best, p, improved = s, cand, True
        if not improved:
            break
    aniso = _aniso_params(p)

    # Green-guided R/B on top of the chosen adaptive kernel.
    base = []
    for c in charts:
        H, W = c["frames"][0].shape
        base.append((bm.merge_adaptive(c["frames"], c["motions"], aniso, noise=ng),
                     [bm._sample_positions(H, W, A, t) for A, t in c["motions"]],
                     bm._cfa_chan(H, W)))
    gscore = {}
    for gs in GUIDED_GRID["gf_sigma"]:
        for ge in GUIDED_GRID["gf_eps"]:
            pp = dict(bm.ADAPTIVE_DEFAULTS, **aniso, gf_sigma=gs, gf_eps=ge)
            vals = [_chart_score(bm.merge_guided_rb(rgb, c["frames"], pos, ch, pp), c)[0]
                    for (rgb, pos, ch), c in zip(base, charts)]
            gscore[(gs, ge)] = float(np.mean(vals))
    gs, ge = max(gscore, key=gscore.get)
    guided = dict(aniso, gf_sigma=gs, gf_eps=ge)
    print(f"  tuned N={n} {noise}: iso σ={sigma} {iso[sigma]:.2f}, "
          f"aniso {best:.2f}, guided {gscore[(gs, ge)]:.2f}", flush=True)
    return (n, noise), dict(sigma=sigma, iso_score=iso[sigma], aniso=aniso,
                            aniso_score=best, guided=guided,
                            guided_score=gscore[(gs, ge)], iso_grid=iso,
                            n_evals=len(seen), log=log)


# ─────────────────────────────────────────────────────────────────────────────
# Pass 2: held-out real scenes
# ─────────────────────────────────────────────────────────────────────────────

def run_scene(job):
    name, kind, scene_path, noises, seed, tuned, cache = job
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    out_rows, align_rows = [], []
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        for noise, d in simulate(scene_path, noises, seed):
            dns, tripod, frames, motions = d["dns"], d["tripod"], d["frames"], d["motions"]
            ref, valid = d["ref"], d["valid"]
            regions = classify_regions(ref @ gt.norm_w(gt.WEIGHTINGS["rec709"]))
            ng = noise_model(noise)
            nmax = len(frames)

            est = bm.align_burst(frames)
            for k in range(1, nmax):
                rms, mx = align_error(est[k], motions[k], *frames[0].shape)
                align_rows.append(dict(image=name, noise=noise, frame=k,
                                       rms=rms, max=mx))

            def emit(method, n, rgb):
                m = score(rgb, ref, regions, valid)
                out_rows.append(dict(image=name, kind=kind, noise=noise,
                                     method=method, n=n, **m))

            for meth in ("amaze", "rcd"):
                emit(f"rt-{meth}", 1, rt_demosaic(dns[0], meth, tmp))
            rcd_frames = {}
            for n in NFRAMES:
                avg = np.mean(tripod[:n], axis=0)
                emit("tripod-rcd", n, rt_demosaic(avg, "rcd", tmp))
                for k in range(n):
                    if k not in rcd_frames:
                        rcd_frames[k] = rt_demosaic(dns[k], "rcd", tmp)
                emit("stack-rcd", n, np.mean([warp_to_base(rcd_frames[k], *est[k])
                                              for k in range(n)], axis=0))
                tp = tuned[(n, noise)]
                emit("merge-iso", n, bm.merge_burst(frames[:n], est[:n],
                                                    sigma=tp["sigma"]))
                rgb = bm.merge_adaptive(frames[:n], est[:n], tp["aniso"], noise=ng)
                emit("merge-aniso", n, rgb)
                emit("merge-guided", n, bm.merge_adaptive(
                    frames[:n], est[:n], tp["guided"], noise=ng, guided_rb=True))
                if n == max(NFRAMES):
                    emit("merge-aniso-oracle", n, bm.merge_adaptive(
                        frames[:n], motions[:n], tp["aniso"], noise=ng))
            print(f"  {name} / {noise} done", flush=True)
    return out_rows, align_rows


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

MERGES = ("merge-iso", "merge-aniso", "merge-guided")
METHODS = ("rt-amaze", "rt-rcd", "tripod-rcd", "stack-rcd") + MERGES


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


def _fmt(p):
    if p is None:
        return ""
    return (f"{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] "
            f"{p['verdict']} {p['wins']}/{p['n']}")


def _sel(meth, n, z):
    return lambda r: (r["kind"] == "real" and r["noise"] == z
                      and r["method"] == meth and r["n"] == n)


def bar_check(rows, noises, merge):
    """Step 1b success bar for one merge variant → (list of lines, passed)."""
    lines, ok_all = [], True
    for metric, wname in (("rec709_psnr", "Rec.709"), ("red_strong_psnr", "strong red")):
        for z in noises:
            for n in (4, 8):
                m = _sel(merge, n, z)
                checks = [("RCD", paired(rows, m, _sel("rt-rcd", 1, z), metric), "better")]
                if n == 8:
                    need = "better" if z == "none" else "not worse"
                    checks += [("tripod", paired(rows, m, _sel("tripod-rcd", n, z), metric), need),
                               ("stack", paired(rows, m, _sel("stack-rcd", n, z), metric), need)]
                cells = []
                for lab, p, need in checks:
                    ok = p is not None and (p["verdict"] == "better" if need == "better"
                                            else p["verdict"] != "worse")
                    ok_all &= ok
                    cells.append(f"vs {lab}: {_fmt(p)} → {'pass' if ok else '**FAIL**'}")
                lines.append(f"| {wname} | {z} | {n} | " + "<br>".join(cells) + " |")
    return lines, ok_all


def summarise(rows, aligns, noises, tuned):
    real = [r for r in rows if r["kind"] == "real"]
    L = ["# Burst merge — synthetic test (step 1b: adaptive kernel, 2–8 frames)", ""]
    L.append(f"Real images: {len({r['image'] for r in real})}; sensor crop "
             f"{SENSOR_W}×{SENSOR_H}; scene {FINE}× finer; motion ±{SHIFT_MAX} px, "
             f"rotation σ {ROT_SD_DEG}°.")
    L.append("")
    L.append("## Parameters chosen on the synthetic charts (true motion)")
    L.append("")
    L.append("Objective: mean over the two charts of (Rec.709 + strong-red PSNR)/2.")
    L.append("")
    L.append("| N | noise | iso σ | iso | aniso | guided | adaptive kernel | guided R/B |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n in NFRAMES:
        for z in noises:
            t = tuned[(n, z)]
            a = t["aniso"]
            L.append(f"| {n} | {z} | {t['sigma']:.2f} | {t['iso_score']:.2f} | "
                     f"{t['aniso_score']:.2f} | {t['guided_score']:.2f} | "
                     f"detail {a['k_detail']}, stretch {a['k_stretch']}, "
                     f"flat {a['k_flat']}, z {a['z_lo']}–{a['z_hi']}, "
                     f"n_min {a['n_min']}, guide {a['guide']}, ρ {a['rho']} | "
                     f"σ {t['guided']['gf_sigma']}, ε {t['guided']['gf_eps']} |")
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
    nmax = max(NFRAMES)
    L.append(f"Adaptive merge with estimated vs true motion (N={nmax}, Rec.709): " + ", ".join(
        f"{z} {_fmt(paired(rows, _sel('merge-aniso', nmax, z), _sel('merge-aniso-oracle', nmax, z), 'rec709_psnr'))}"
        for z in noises))
    L.append("")
    for metric, title in (("rec709_psnr", "Rec.709"),
                          ("red_strong_psnr", "strong red"),
                          ("rec709_psnr_flat", "Rec.709, flat regions"),
                          ("rec709_psnr_texture", "Rec.709, texture regions"),
                          ("rec709_psnr_edge", "Rec.709, edge regions")):
        L.append(f"## Mean mono PSNR (dB), real images, {title}")
        L.append("")
        L.append("| noise | method | N=1 | " + " | ".join(f"N={n}" for n in NFRAMES) + " |")
        L.append("|---|---|---|" + "---|" * len(NFRAMES))
        for z in noises:
            for meth in METHODS:
                cells = []
                for n in [1] + NFRAMES:
                    v = [r[metric] for r in real if r["noise"] == z
                         and r["method"] == meth and r["n"] == n]
                    cells.append(f"{np.mean(v):.2f}" if v else "")
                if any(cells):
                    L.append(f"| {z} | {meth} | " + " | ".join(cells) + " |")
        L.append("")

    for metric, title in (("rec709_psnr", "Rec.709"), ("red_strong_psnr", "strong red")):
        L.append(f"## Paired comparisons, real images ({title} PSNR, dB)")
        L.append("")
        L.append("Mean difference, 95 % t-interval over images, verdict (better/worse "
                 "when the whole interval is beyond ±0.2 dB), wins/images.")
        L.append("")
        L.append("| noise | N | merge | − rt-rcd (1 frame) | − tripod-rcd | − stack-rcd | − merge-iso |")
        L.append("|---|---|---|---|---|---|---|")
        for z in noises:
            for n in NFRAMES:
                for mg in MERGES:
                    m = _sel(mg, n, z)
                    iso = "" if mg == "merge-iso" else _fmt(
                        paired(rows, m, _sel("merge-iso", n, z), metric))
                    L.append(f"| {z} | {n} | {mg} | "
                             f"{_fmt(paired(rows, m, _sel('rt-rcd', 1, z), metric))} | "
                             f"{_fmt(paired(rows, m, _sel('tripod-rcd', n, z), metric))} | "
                             f"{_fmt(paired(rows, m, _sel('stack-rcd', n, z), metric))} | "
                             f"{iso} |")
        L.append("")
        L.append(f"## Guided R/B − adaptive alone ({title})")
        L.append("")
        L.append("| noise | " + " | ".join(f"N={n}" for n in NFRAMES) + " |")
        L.append("|---|" + "---|" * len(NFRAMES))
        for z in noises:
            L.append(f"| {z} | " + " | ".join(
                _fmt(paired(rows, _sel("merge-guided", n, z), _sel("merge-aniso", n, z), metric))
                for n in NFRAMES) + " |")
        L.append("")

    L.append("## Step 1b success bar")
    L.append("")
    L.append("4 frames: better than single-frame RCD at every noise level. 8 frames: "
             "better than RCD, not worse than tripod-rcd or stack-rcd at any noise "
             "level, better than both when clean. Rec.709 and strong red, paired 95 % "
             "CI, ±0.2 dB rule.")
    L.append("")
    for mg in MERGES:
        lines, ok = bar_check(rows, noises, mg)
        L.append(f"### {mg}: {'**met**' if ok else '**not met**'}")
        L.append("")
        L.append("| weighting | noise | N | checks |")
        L.append("|---|---|---|---|")
        L += lines
        L.append("")

    L.append("## Per-scene Rec.709 PSNR differences, N=8 (dB)")
    L.append("")
    L.append("| noise | image | aniso − rcd | aniso − stack | aniso − tripod | guided − aniso | aniso − iso |")
    L.append("|---|---|---|---|---|---|---|")
    for z in noises:
        imgs = sorted({r["image"] for r in real})
        for im in imgs:
            def g(meth, n):
                v = [r["rec709_psnr"] for r in real if r["image"] == im and r["noise"] == z
                     and r["method"] == meth and r["n"] == n]
                return v[0] if v else np.nan
            a = g("merge-aniso", 8)
            L.append(f"| {z} | {im} | {a - g('rt-rcd', 1):+.2f} | {a - g('stack-rcd', 8):+.2f} | "
                     f"{a - g('tripod-rcd', 8):+.2f} | {g('merge-guided', 8) - a:+.2f} | "
                     f"{a - g('merge-iso', 8):+.2f} |")
    L.append("")
    return "\n".join(L)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", action="append", default=[])
    ap.add_argument("--noise", default="none,moderate,high")
    ap.add_argument("--limit", type=int, default=0, help="max real images")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--tuned", help="reuse tuned parameters from this json")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.no_synthetic = False
    if RT_CLI is None:
        sys.exit("rawtherapee-cli not found")
    work, out = Path(args.work), Path(args.out)
    (work / "scene").mkdir(parents=True, exist_ok=True)
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    noises = args.noise.split(",")

    scenes = build_scenes(args, work)
    synth = {k: v for k, v in scenes.items() if v[0] == "synthetic"}
    real = {k: v for k, v in scenes.items() if v[0] == "real"}
    if args.limit:
        real = dict(list(real.items())[:args.limit])
    seeds = {n: 7919 * (i + 1) for i, n in enumerate(sorted(scenes))}

    # Pass 1: tune on the synthetic charts only.
    if args.tuned:
        tj = json.loads(Path(args.tuned).read_text())
        tuned = {(int(k.split("_")[0]), k.split("_", 1)[1]): v for k, v in tj.items()}
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            files = dict(ex.map(chart_frames, [(n, str(p), noises, seeds[n], str(work / "tmp"))
                                               for n, (k, p) in synth.items()]))
        cells = [(n, z, [files[c][z] for c in sorted(files)]) for n in NFRAMES for z in noises]
        with ProcessPoolExecutor(max_workers=min(len(cells), 9)) as ex:
            tuned = dict(ex.map(tune_cell, cells))
        (out / "burst_sim_tuned.json").write_text(json.dumps(
            {f"{n}_{z}": v for (n, z), v in tuned.items()}, indent=1, default=float))
    print("tuned:", {k: (v["sigma"], v["aniso"], v["guided"]["gf_sigma"],
                         v["guided"]["gf_eps"]) for k, v in tuned.items()}, flush=True)

    # Pass 2: real images with the chosen parameters only.
    jobs = [(n, k, str(p), noises, seeds[n], tuned, str(work / "tmp"))
            for n, (k, p) in real.items()]
    rows, aligns = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r, a in ex.map(run_scene, jobs):
            rows += r
            aligns += a

    (out / "burst_sim_results.json").write_text(json.dumps(
        {"tuned": {f"{n}_{z}": {k: v for k, v in t.items() if k != "log"}
                   for (n, z), t in tuned.items()},
         "rows": rows, "align": aligns}, indent=1, default=float))
    md = summarise(rows, aligns, noises, tuned)
    (out / "burst_sim_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
