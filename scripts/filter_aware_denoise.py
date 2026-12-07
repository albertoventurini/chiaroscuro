#!/usr/bin/env python3
"""Filter-aware cross-channel denoise vs standard denoisers, single frame.

See doc/TASK_FILTER_AWARE_DENOISE.md for the question and the results.

Ground truth and mosaics come from demosaic_ground_truth.py: 4×-binned real
RAWs (real full-colour camera data) and the two synthetic charts, white
balance divided out, Poisson–Gaussian noise (NOISE_LEVELS), RGGB, 14-bit.
Every mosaic is demosaiced once with RawTherapee 5.11 RCD (burst_sim's
rt_demosaic). All methods below start from that RCD output.

Noise model (identical for every method)
----------------------------------------
For WB'd channel c with gain g_c and local signal v_c, the CFA sample
variance is D_c = g_c·a·v_c + g_c²·(b + q) (q = 14-bit quantisation).
RCD mixes neighbouring samples and channels, so the demosaiced noise
covariance is modelled as Σ(x) = √D(x) · K · √D(x), with a constant 3×3
matrix K measured once on the *tuning* images (RCD(noisy) − RCD(clean)).
The variance of any mono mix w is wᵀΣw. v is a σ=1.5 Gaussian blur of the
noisy RCD output, so no method sees the clean image.

Methods (all scored as mono w·RGB against the true w·RGB)
----------------------------------------------------------
- rcd        no denoise.
- nlm-mono   (a) NL-means on the mono mix m = w·RGB, with m's noise model.
- nlm-rgb    (b) the same NL-means on R, G and B separately, then the mix.
- joint      (c1) NL-means on m whose patch distance also includes G:
             d = [d_m + λ·d_G] / (1 + λ), each term noise-normalised. λ=0 is
             exactly (a), so the tuning decides whether green helps.
- gfit       (c2) G is NL-means denoised; m is fitted locally as
             m ≈ a·G_dn + b (guided filter, Gaussian window σ_gf, ε); the
             residual e = m − (ā·G_dn + b̄) holds m's own detail plus nearly
             all of m's noise and is NL-means denoised with the joint
             distance; output = ā·G_dn + b̄ + NLM(e).
             This is merge_guided_rb from burst_merge.py made single-frame,
             plus the residual it threw away.

NL-means: noise-normalised patch distance d = mean_patch[(x_p − x_q)² /
(σ²_p + σ²_q)] (expectation 1 for patches differing only by noise), weight
exp(−max(d − 1, 0)/h²), 7×7 patches, 17×17 search window.

Tuning and scoring
------------------
Every parameter is tuned per (noise, weighting) on the tuning set only
(the RAWs in --tune-dir plus the two charts, 512² centre crops, objective
mean PSNR), by coordinate descent on a grid. Scores on the held-out RAWs
(--heldout-dir) are full-frame and never used for tuning. Results: paired
per-image differences with a 95 % t-interval; "better"/"worse" only when
the whole interval clears ±0.2 dB.

Usage:
    python3 scripts/filter_aware_denoise.py \\
        --tune-dir ~/Syncthing/raw-mono \\
        --heldout-dir ~/Devel/chiaroscuro-heldout-raws \\
        --work /var/tmp/chiaroscuro-fad --out results-fad [--jobs 7]
"""

import argparse
import json
import os
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tifffile
from scipy import ndimage, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_sim as bs  # noqa: E402
import demosaic_ground_truth as gt  # noqa: E402
from image_metrics import fit_gain, psnr  # noqa: E402

NOISES = ["none", "moderate", "high"]
SCORE_W = {k: gt.norm_w(gt.WEIGHTINGS[k]) for k in ("rec709", "red_strong", "cfa")}
METHODS = ["rcd", "nlm-mono", "nlm-rgb", "joint", "gfit"]
BORDER = 12
CROP = 512
PATCH = 7
SEARCH = 8            # search radius → 17×17 window
QVAR = (1.0 / (gt.WHITE - gt.BLACK)) ** 2 / 12.0


# ─────────────────────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────────────────────

def list_raws(d):
    return sorted(p for p in Path(d).expanduser().iterdir()
                  if p.suffix.lower() in gt.BAYER_EXTS)


def prep_one(job):
    """Reference + RCD output for every noise level, cached as .npy."""
    name, src, work = job
    ref_p = work / "ref" / f"{name}.npy"
    if not ref_p.exists():
        if src.endswith(".tif"):
            raw_rgb = tifffile.imread(src)
        else:
            tif = work / "ref" / f"{name}_bin4.tif"
            if not tif.exists():
                rc, err = gt.run_tool(gt.DEFAULT_TOOL, ["bin", src, str(tif),
                                                        "--factor", "4"])
                if rc != 0:
                    return name, f"bin failed: {err}"
            raw_rgb = tifffile.imread(tif)
        ref, _ = gt.normalise_reference(raw_rgb)
        np.save(ref_p, ref.astype(np.float32))
    ref = np.load(ref_p).astype(np.float64)
    sensor = ref / gt.SIM_WB
    seed = zlib.crc32(name.encode())
    for ni, noise in enumerate(NOISES):
        out = work / "rcd" / f"{name}_{noise}.npy"
        if out.exists():
            continue
        dn = gt.simulate(sensor, noise, seed=seed + ni)
        with tempfile.TemporaryDirectory(dir=work / "tmp") as td:
            rgb = bs.rt_demosaic(dn, "rcd", td)
        if rgb.shape != ref.shape:
            return name, f"shape mismatch {rgb.shape} vs {ref.shape}"
        np.save(out, rgb.astype(np.float32))
    return name, "ok"


def load(work, name, noise, crop=None):
    ref = np.load(work / "ref" / f"{name}.npy").astype(np.float64)
    rgb = np.load(work / "rcd" / f"{name}_{noise}.npy").astype(np.float64)
    if crop:
        h, w, _ = ref.shape
        y0, x0 = max(0, (h - crop) // 2), max(0, (w - crop) // 2)
        ref, rgb = ref[y0:y0 + crop, x0:x0 + crop], rgb[y0:y0 + crop, x0:x0 + crop]
    return ref, rgb


# ─────────────────────────────────────────────────────────────────────────────
# Noise model
# ─────────────────────────────────────────────────────────────────────────────

def cfa_var(v, noise):
    """Per-channel WB'd CFA sample variance D_c at signal v (H, W, 3)."""
    a, b = gt.NOISE_LEVELS[noise]
    g = gt.SIM_WB
    return g * a * np.maximum(v, 0.0) + g * g * (b + QVAR)


def signal_estimate(rgb):
    return np.stack([ndimage.gaussian_filter(rgb[..., c], 1.5) for c in range(3)],
                    axis=-1)


def calibrate_K(work, names, noise):
    """K_ij = E[n_i n_j / √(D_i D_j)], n = RCD(noisy) − RCD(clean)."""
    acc, cnt = np.zeros((3, 3)), 0
    for name in names:
        ref, clean = load(work, name, "none")
        _, noisy = load(work, name, noise)
        n = noisy - clean
        D = cfa_var(signal_estimate(noisy), noise)
        z = n / np.sqrt(D)
        s = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
        v = gt.valid_mask(ref)[s]
        zz = z[s][v]
        acc += zz.T @ zz
        cnt += len(zz)
    return acc / cnt


def mix_var(D, K, w):
    """Variance map of w·RGB under Σ = √D K √D."""
    sd = np.sqrt(D)
    out = np.zeros(D.shape[:2])
    for i in range(3):
        for j in range(3):
            out += w[i] * w[j] * K[i, j] * sd[..., i] * sd[..., j]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# NL-means
# ─────────────────────────────────────────────────────────────────────────────

def nlm(target, dist, h, patch=PATCH, R=SEARCH):
    """NL-means average of `target` with weights from noise-normalised
    distances over `dist` = [(image, variance, λ), ...]."""
    target = target.astype(np.float32)
    H, W = target.shape
    pad = lambda x: np.pad(x.astype(np.float32), R, mode="reflect")
    tp = pad(target)
    dp = [(pad(x), pad(v), lam) for x, v, lam in dist if lam > 0]
    lam_sum = sum(lam for _, _, lam in dp)
    inv_h2 = np.float32(1.0 / (h * h))
    S = np.zeros((H, W), np.float32)
    Wt = np.zeros((H, W), np.float32)
    c = (slice(R, R + H), slice(R, R + W))
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            o = (slice(R + dy, R + dy + H), slice(R + dx, R + dx + W))
            d = np.zeros((H, W), np.float32)
            for x, v, lam in dp:
                diff = x[c] - x[o]
                d += np.float32(lam) * diff * diff / (v[c] + v[o])
            d = ndimage.uniform_filter(d, patch, mode="reflect") / np.float32(lam_sum)
            w = np.exp(-np.maximum(d - 1.0, 0.0) * inv_h2)
            S += w * tp[o]
            Wt += w
    return (S / Wt).astype(np.float64)


def guided_fit(m, G, sigma, eps):
    """Local linear fit m ≈ a·G + b (Gaussian window), smoothed a, b."""
    f = lambda x: ndimage.gaussian_filter(x, sigma)
    mg, mm = f(G), f(m)
    var_g = np.maximum(f(G * G) - mg * mg, 0.0)
    a = (f(G * m) - mg * mm) / (var_g + eps * eps)
    b = mm - a * mg
    return f(a) * G + f(b)


# ─────────────────────────────────────────────────────────────────────────────
# Methods
# ─────────────────────────────────────────────────────────────────────────────

class Ctx:
    """Noisy RCD image with its noise model, plus caches across params."""

    def __init__(self, rgb, noise, K):
        self.rgb = rgb
        D = cfa_var(signal_estimate(rgb), noise)
        self.var = [mix_var(D, K, e) for e in np.eye(3)]
        self.D, self.K = D, K
        self.cache = {}

    def mono(self, w):
        return self.rgb @ w, mix_var(self.D, self.K, w)

    def chan_dn(self, c, h):
        key = ("chan", c, round(h, 4))
        if key not in self.cache:
            x = self.rgb[..., c]
            self.cache[key] = nlm(x, [(x, self.var[c], 1.0)], h)
        return self.cache[key]


def run_method(ctx, method, w, p):
    if method == "rcd":
        return ctx.rgb @ w
    m, vm = ctx.mono(w)
    G, vG = ctx.rgb[..., 1], ctx.var[1]
    if method == "nlm-mono":
        return nlm(m, [(m, vm, 1.0)], p["h"])
    if method == "nlm-rgb":
        return sum(w[c] * ctx.chan_dn(c, p["h"]) for c in range(3))
    if method == "joint":
        return nlm(m, [(m, vm, 1.0), (G, vG, p["lam"])], p["h"])
    if method == "gfit":
        Gd = ctx.chan_dn(1, p["hg"])
        base = guided_fit(m, Gd, p["gf_sigma"], p["gf_eps"])
        e = m - base
        if p["he"] <= 0:
            return base + e
        return base + nlm(e, [(e, vm, 1.0), (G, vG, p["lam"])], p["he"])
    raise ValueError(method)


# Grids (coordinate descent starts from the first listed value of each).
GRIDS = {
    "nlm-mono": {"h": [0.6, 0.3, 0.45, 0.8, 1.0, 1.3, 1.7]},
    "nlm-rgb":  {"h": [0.6, 0.3, 0.45, 0.8, 1.0, 1.3, 1.7]},
    "joint":    {"h": [0.6, 0.3, 0.45, 0.8, 1.0, 1.3, 1.7],
                 "lam": [1.0, 0.0, 0.25, 0.5, 2.0, 4.0]},
    "gfit":     {"hg": [0.6, 0.3, 0.45, 0.8, 1.0, 1.3],
                 "gf_sigma": [2.0, 1.0, 1.5, 3.0, 4.0],
                 "gf_eps": [0.01, 0.003, 0.03, 0.1],
                 "he": [0.6, 0.0, 0.3, 0.45, 0.8, 1.0, 1.3],
                 "lam": [1.0, 0.0, 0.5, 2.0, 4.0]},
}


def score_mono(out, ref_m, valid):
    s = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    t, r, v = out[s], ref_m[s], valid[s]
    g = fit_gain(t[v], r[v])
    return psnr(t * g, r, mask=v)


# ─────────────────────────────────────────────────────────────────────────────
# Tuning (worker per tuning image keeps its context for all evaluations)
# ─────────────────────────────────────────────────────────────────────────────

_W = {}


def _tune_init(work, names, noise, K):
    os.environ["OMP_NUM_THREADS"] = "1"
    _W["imgs"] = {}
    _W["args"] = (work, noise, K)
    _W["names"] = names


def _tune_eval(task):
    name, method, wname, p = task
    work, noise, K = _W["args"]
    if name not in _W["imgs"]:
        ref, rgb = load(work, name, noise, crop=CROP)
        _W["imgs"][name] = (ref, Ctx(rgb, noise, K), gt.valid_mask(ref))
    ref, ctx, valid = _W["imgs"][name]
    w = SCORE_W[wname]
    return score_mono(run_method(ctx, method, w, p), ref @ w, valid)


def tune(work, names, noise, K, jobs, log):
    """Coordinate descent per (method, weighting). Returns params dict."""
    best = {}
    seen = {}
    with ProcessPoolExecutor(jobs, initializer=_tune_init,
                             initargs=(work, names, noise, K)) as ex:
        def evaluate(method, wname, p):
            key = (method, wname, tuple(sorted(p.items())))
            if key not in seen:
                tasks = [(n, method, wname, p) for n in names]
                seen[key] = float(np.mean(list(ex.map(_tune_eval, tasks))))
                log(f"  {noise} {wname} {method} {p} -> {seen[key]:.3f}")
            return seen[key]

        for wname in SCORE_W:
            for method, grid in GRIDS.items():
                p = {k: v[0] for k, v in grid.items()}
                cur = evaluate(method, wname, p)
                for _ in range(3):
                    improved = False
                    for k, vals in grid.items():
                        for v in vals:
                            q = dict(p, **{k: v})
                            s = evaluate(method, wname, q)
                            if s > cur + 1e-4:
                                p, cur, improved = q, s, True
                    if not improved:
                        break
                best[(method, wname)] = (p, cur)
                log(f"BEST {noise} {wname} {method} {p} {cur:.3f}")
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Held-out scoring
# ─────────────────────────────────────────────────────────────────────────────

def _score_one(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    work, name, kind, noise, K, params = job
    ref, rgb = load(work, name, noise)
    ctx = Ctx(rgb, noise, K)
    valid = gt.valid_mask(ref)
    rows = []
    for wname, w in SCORE_W.items():
        for method in METHODS:
            p = params.get((method, wname), {})
            out = run_method(ctx, method, w, p)
            rows.append(dict(image=name, kind=kind, noise=noise, weighting=wname,
                             method=method, psnr=score_mono(out, ref @ w, valid)))
    return rows


def paired(rows, a, b):
    da = {r["image"]: r["psnr"] for r in rows if r["method"] == a}
    db = {r["image"]: r["psnr"] for r in rows if r["method"] == b}
    common = sorted(set(da) & set(db))
    d = np.array([da[i] - db[i] for i in common])
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    hw = stats.t.ppf(0.975, len(d) - 1) * se
    lo, hi = m - hw, m + hw
    verdict = "better" if lo > 0.2 else "worse" if hi < -0.2 else "tie"
    return dict(mean=m, lo=lo, hi=hi, wins=int((d > 0).sum()), n=len(d),
                verdict=verdict)


def summarise(rows, params, Ks, tune_names, held_names):
    L = ["# Filter-aware cross-channel denoise: results\n",
         f"Tuning set ({len(tune_names)}): {', '.join(tune_names)}  ",
         f"Held-out set ({len(held_names)}): {', '.join(held_names)}\n",
         "PSNR (dB) of mono w·RGB vs truth, held-out, full frame. Paired "
         "differences: mean [95 % CI] verdict wins/n; verdict needs the whole "
         "CI beyond ±0.2 dB.\n"]
    for noise in NOISES:
        for wname in SCORE_W:
            sel = [r for r in rows if r["noise"] == noise and r["weighting"] == wname]
            if not sel:
                continue
            L.append(f"## noise={noise}, weighting={wname}\n")
            L.append("| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |")
            L.append("|---|---|---|---|---|")
            for meth in METHODS:
                ms = [r for r in sel if r["method"] == meth]
                f = lambda p: (f"{p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] "
                               f"{p['verdict']} {p['wins']}/{p['n']}")
                pa = f(paired(sel, meth, "nlm-mono")) if meth != "nlm-mono" else "–"
                pb = f(paired(sel, meth, "nlm-rgb")) if meth != "nlm-rgb" else "–"
                pp = params.get(noise, {}).get((meth, wname), ({}, None))[0]
                L.append(f"| {meth} | {np.mean([r['psnr'] for r in ms]):.2f} | "
                         f"{pa} | {pb} | {pp} |")
            L.append("")
    L.append("## Per-image ΔPSNR (best cross-channel − nlm-mono)\n")
    for noise in NOISES:
        for wname in SCORE_W:
            sel = [r for r in rows if r["noise"] == noise and r["weighting"] == wname]
            if not sel:
                continue
            byi = {}
            for r in sel:
                byi.setdefault(r["image"], {})[r["method"]] = r["psnr"]
            cells = [f"{i}: joint {v['joint'] - v['nlm-mono']:+.2f} / gfit "
                     f"{v['gfit'] - v['nlm-mono']:+.2f}" for i, v in sorted(byi.items())]
            L.append(f"- {noise}/{wname}: " + "; ".join(cells))
    L.append("\n## Calibrated RCD noise transfer K (tuning set)\n")
    for noise, K in Ks.items():
        L.append(f"- {noise}: " + np.array2string(np.asarray(K), precision=3))
    return "\n".join(L) + "\n"


# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tune-dir", required=True)
    ap.add_argument("--heldout-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--noise", default="none,moderate,high",
                    help="noise levels to tune and score (none is always prepared)")
    ap.add_argument("--stage", default="all", choices=["prep", "tune", "score", "all"])
    args = ap.parse_args()

    work, out = Path(args.work), Path(args.out)
    for d in ("ref", "rcd", "tmp"):
        (work / d).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    tune_src = {p.stem: str(p) for p in list_raws(args.tune_dir)}
    held_src = {p.stem: str(p) for p in list_raws(args.heldout_dir)}
    assert not set(tune_src) & set(held_src)
    for name, fn in (("synth_deadleaves", gt.make_dead_leaves),
                     ("synth_zoneplate", gt.make_zone_plate)):
        tif = work / "ref" / f"{name}.tif"
        if not tif.exists():
            tifffile.imwrite(tif, fn())
        tune_src[name] = str(tif)

    # ── prep ──
    jobs = [(n, s, work) for n, s in {**tune_src, **held_src}.items()]
    ok = set()
    with ProcessPoolExecutor(args.jobs) as ex:
        for name, status in ex.map(prep_one, jobs):
            if status == "ok":
                ok.add(name)
            else:
                log(f"skip {name}: {status}")
    tune_names = sorted(n for n in tune_src if n in ok)
    held_names = sorted(n for n in held_src if n in ok)
    log(f"tuning: {tune_names}\nheld-out: {held_names}")
    if args.stage == "prep":
        return
    noises = args.noise.split(",")

    # ── noise calibration (tuning set only) ──
    Ks = {"none": np.eye(3)}
    for noise in noises:
        if noise != "none":
            Ks[noise] = calibrate_K(work, tune_names, noise)
            log(f"K[{noise}] =\n{Ks[noise]}")

    # ── tuning ──
    pfile = out / "params.json"
    params = {}
    if pfile.exists():
        raw = json.loads(pfile.read_text())
        params = {z: {tuple(k.split("|")): (v[0], v[1]) for k, v in d.items()}
                  for z, d in raw.items()}
    if args.stage in ("tune", "all"):
        for noise in noises:
            if noise in params:
                continue
            params[noise] = tune(work, tune_names, noise, Ks[noise], args.jobs, log)
            pfile.write_text(json.dumps(
                {z: {"|".join(k): v for k, v in d.items()} for z, d in params.items()},
                indent=1))
    if args.stage == "tune":
        return

    # ── held-out scoring ──
    flat = lambda z: {k: v[0] for k, v in params[z].items()}
    sjobs = [(work, n, "real", z, Ks[z], flat(z)) for z in noises for n in held_names]
    rows = []
    with ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(_score_one, sjobs):
            rows += r
            log(f"scored {r[0]['image']} / {r[0]['noise']}")
    (out / "rows.json").write_text(json.dumps(rows, indent=1))
    md = summarise(rows, params, {k: v.tolist() for k, v in Ks.items()},
                   tune_names, held_names)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
