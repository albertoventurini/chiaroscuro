#!/usr/bin/env python3
"""Validate Chiaroscuro's RCD port against RawTherapee 5.11 (TASK_RCD_DEFAULT).

Ground truth, mosaics and noise come from demosaic_ground_truth.py: 4×-binned
real RAWs (real full-colour camera data) and the two synthetic charts, white
balance divided out, Poisson–Gaussian noise (NOISE_LEVELS), RGGB, 14-bit,
written as CFA DNGs.  Every mode demosaics the *same* DNG:

- rcd, native, amaze-native: Chiaroscuro via `demosaic_eval run <mode>`.
- rt-rcd, rt-amaze: rawtherapee-cli 5.11 (burst_sim's profile: WB=camera,
  no highlight recovery, sharpening, denoise or CA correction; sRGB output
  decoded back to linear).

Scoring (per image, noise level, weighting w, mode)
---------------------------------------------------
Each output is first scaled to the reference's units with one least-squares
gain on Rec.709 (so every mode sees the same noise model).  Mono = w·RGB.
- noise none: scored directly.
- moderate / high: the same NL-means (filter_aware_denoise.nlm, 7×7 patch,
  17×17 search) is applied to every mode's mono, with the noise model
  Σ = √D·K·√D (K calibrated on rt-rcd over the tuning set) and h = 0.8
  (moderate) / 0.6 (high), the values tuned for nlm-mono in the
  filter-aware denoise study.
Metrics as gt.evaluate: gain-fitted PSNR / SSIM over the frame minus a
10 px border with near-clip pixels excluded, plus PSNR on flat / edge /
texture regions.

End-to-end check: PSNR between our rcd RGB and rt-rcd RGB on a clean DNG of
the same scene exposed 2 stops down (E2E_SCALE, so no value reaches
RawTherapee's output clip at 1.0) whose AsShotNeutral is set to 1 / RT's
pre_mul.  RawTherapee 5.11 scales the CFA by an image-dependent "raw
reference white balance" (pre_mul) before demosaicing and applies the user
WB afterwards; Chiaroscuro demosaics as-shot-balanced data.  Matching the two
makes both demosaic identical CFA values (verified: RT's pre_mul must not
change between the probe and the matched DNG).  Peak 1.0 = green full scale;
reported with one gain and after a global 3×3 colour fit (a global linear map
cannot hide spatial differences).  The unmatched normal-exposure comparison
is reported for reference.

Note for the equivalence study: rt-rcd there runs RawTherapee's own
conditioning (reference-WB pre_mul), rcd runs Chiaroscuro's (as-shot WB).
That is the intended comparison — each program as it would actually process
the raw — so it measures the pipelines, not just the RCD code.

Success bar (fixed in doc/TASK_RCD_DEFAULT.md before the run): per set ×
noise × weighting, paired Δ(rcd − rt-rcd) 95 % t-interval lower bound
≥ −0.10 dB and no image below −0.25 dB, for the whole image and for edge and
texture regions; end-to-end ≥ 80 dB on every image.

Usage:
    python3 scripts/rcd_validation.py --tune-dir ~/Syncthing/raw-mono \\
        --heldout-dir ~/Devel/chiaroscuro-heldout-raws \\
        --work /var/tmp/chiaroscuro-rcd-val --out results-rcd [--jobs 7]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import tifffile
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_sim as bs  # noqa: E402
import demosaic_ground_truth as gt  # noqa: E402
import filter_aware_denoise as fad  # noqa: E402
from image_metrics import classify_regions, fit_gain  # noqa: E402

NOISES = ["none", "moderate", "high"]
NLM_H = {"moderate": 0.8, "high": 0.6}
OURS = ["rcd", "native", "amaze-native"]
RT = {"rt-rcd": "rcd", "rt-amaze": "amaze"}
MODES = OURS + list(RT)
WEIGHTINGS = {k: gt.norm_w(v) for k, v in gt.WEIGHTINGS.items()}
SETS = ["heldout", "tuning", "charts"]
METRICS = ["psnr", "psnr_edge", "psnr_texture"]
CI_BAR = -0.10      # lower bound of the paired 95 % CI, dB
IMAGE_BAR = -0.25   # worst single image, dB
E2E_BAR = 80.0      # dB
E2E_SCALE = 0.25    # end-to-end DNGs are exposed 2 stops down (see below)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Preparation: references, DNGs, demosaic outputs
# ─────────────────────────────────────────────────────────────────────────────

def prep_ref(job):
    name, src, work = job
    out = work / "ref" / f"{name}.npy"
    if out.exists():
        return name, "ok"
    if src == "synth_deadleaves":
        rgb = gt.make_dead_leaves()
    elif src == "synth_zoneplate":
        rgb = gt.make_zone_plate()
    else:
        tif = work / "ref" / f"{name}_bin4.tif"
        if not tif.exists():
            rc, err = gt.run_tool(gt.DEFAULT_TOOL, ["bin", src, str(tif), "--factor", "4"])
            if rc != 0:
                return name, f"bin failed: {err}"
        rgb = tifffile.imread(tif)
    ref, _ = gt.normalise_reference(rgb)
    np.save(out, ref)
    return name, "ok"


def prep_dng(job):
    name, ni, noise, work = job
    dng = work / "dng" / f"{name}_{noise}.dng"
    if not dng.exists():
        ref = np.load(work / "ref" / f"{name}.npy")
        if noise == "e2e":
            # Clean, 2 stops darker: values stay ≤ ~0.45 of full scale, so
            # RCD's overshoot never reaches RawTherapee's output clip at 1.0.
            #
            # RawTherapee 5.11 does not demosaic as-shot-balanced data: it
            # scales the CFA by an image-dependent "raw reference white
            # balance" (pre_mul, printed in its verbose log) and applies the
            # user WB after demosaicing.  Chiaroscuro demosaics data scaled
            # by the as-shot WB (1 / AsShotNeutral).  RCD is not invariant to
            # per-channel scaling, so for a like-for-like comparison the DNG
            # is written twice: once to read RT's pre_mul, then with
            # AsShotNeutral = 1 / pre_mul so both demosaic the same CFA.
            dn = gt.simulate(ref * E2E_SCALE, "none", seed=zlib.crc32(name.encode()) + 99)
            probe = work / "dng" / f"{name}_e2e_probe.dng"
            write_dng_with_gains(probe, dn, np.ones(3))
            pre_mul, err = rt_pre_mul(probe, work)
            if pre_mul is None:
                raise RuntimeError(f"{name}: could not read RT pre_mul: {err}")
            write_dng_with_gains(dng, dn, pre_mul)
            (work / "dng" / f"{name}_e2e_premul.json").write_text(json.dumps(list(pre_mul)))
            return dng
        else:
            dn = gt.simulate(ref / gt.SIM_WB, noise, seed=zlib.crc32(name.encode()) + ni)
        gt.write_cfa_dng(dng, dn)
    return dng


def write_dng_with_gains(path, dn, gains):
    """CFA DNG whose as-shot WB gains (1 / AsShotNeutral) are `gains`."""
    saved, gt.SIM_WB = gt.SIM_WB, np.asarray(gains, np.float64)
    try:
        gt.write_cfa_dng(path, dn)
    finally:
        gt.SIM_WB = saved


def rt_settings(work):
    """RawTherapee settings dir with Verbose=true (prints pre_mul)."""
    d = work / "rt-verbose"
    d.mkdir(exist_ok=True)
    (d / "options").write_text("[General]\nVerbose=true\n")
    return d


# RawTherapee's "preprocess white balance": the channel balance applied to the
# CFA before demosaicing.  RT 5.11 defaults to auto (Mode=1); camera (Mode=0)
# balances by the as-shot WB, exactly as Chiaroscuro does, so both demosaic
# the same input.  Chosen with --rt-preprocess-wb (passed to worker processes
# through the environment).
RT_PREWB_MODES = {"camera": 0, "auto": 1}


def rt_prewb():
    return os.environ.get("RCDVAL_RT_PREPROCESS_WB", "camera")


def rawtherapee(dng, tif, method, work):
    """Run rawtherapee-cli; returns (returncode, verbose log)."""
    pp3 = tif.with_suffix(".pp3")
    pp3.write_text(bs.RT_PP3.format(method=method) +
                   f"[RAW Preprocess WB]\nMode={RT_PREWB_MODES[rt_prewb()]}\n")
    env = dict(os.environ, RT_SETTINGS=str(rt_settings(work)))
    r = subprocess.run([bs.RT_CLI, "-o", str(tif), "-p", str(pp3), "-tz", "-b16",
                        "-Y", "-c", str(dng)], capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def parse_pre_mul(text):
    """RT's demosaic-time channel multipliers (R, G, B), normalised to G = 1.

    The log prints pre_mul twice: as loaded, then after the raw reference
    white balance; the last one is what scales the CFA before demosaicing.
    """
    m = re.findall(r"pre_mul:\[([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)\]", text)
    if not m:
        return None
    r, g, b, _ = (float(v) for v in m[-1])
    return np.array([r / g, 1.0, b / g])


def rt_pre_mul(dng, work):
    with tempfile.TemporaryDirectory(dir=work / "tmp") as td:
        rc, text = rawtherapee(dng, Path(td) / "out.tif", "rcd", work)
    return parse_pre_mul(text), text[-300:]


def rgb_path(work, name, noise, mode):
    return work / "rgb" / f"{name}_{noise}_{mode}.npy"


def run_mode(job):
    """One demosaic of one DNG; output saved as float32 .npy."""
    name, noise, mode, work = job
    dst = rgb_path(work, name, noise, mode)
    if dst.exists():
        return job[:3], "ok"
    dng = work / "dng" / f"{name}_{noise}.dng"
    with tempfile.TemporaryDirectory(dir=work / "tmp") as td:
        tif = Path(td) / "out.tif"
        if mode in RT:
            rc, text = rawtherapee(dng, tif, RT[mode], work)
            if rc != 0 or not tif.exists():
                return job[:3], f"rawtherapee-cli failed: {text[-300:]}"
            if noise == "e2e":
                pm = parse_pre_mul(text)
                (work / "rgb" / f"{name}_e2e_{mode}_premul.json").write_text(
                    json.dumps(None if pm is None else list(pm)))
            x = tifffile.imread(tif).astype(np.float64) / 65535.0
            x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
            x = np.pad(x, ((bs.RT_BORDER,) * 2, (bs.RT_BORDER,) * 2, (0, 0)), mode="edge")
        else:
            rc, err = gt.run_tool(gt.DEFAULT_TOOL, ["run", mode, str(dng), str(tif)])
            if rc != 0:
                return job[:3], f"demosaic_eval failed: {err}"
            x = tifffile.imread(tif).astype(np.float64)
    np.save(dst, x.astype(np.float32))
    return job[:3], "ok"


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def to_ref_units(rgb, ref, valid):
    """One least-squares gain on Rec.709 so all modes share the ref's units."""
    s = (slice(gt.BORDER, -gt.BORDER), slice(gt.BORDER, -gt.BORDER))
    w = WEIGHTINGS["rec709"]
    g = fit_gain((rgb @ w)[s][valid[s]], (ref @ w)[s][valid[s]])
    return rgb * g


def load_all(work, name, noise, ref, valid):
    out = {}
    for mode in MODES:
        p = rgb_path(work, name, noise, mode)
        if p.exists():
            x = np.load(p).astype(np.float64)
            if x.shape == ref.shape:
                out[mode] = to_ref_units(x, ref, valid)
    return out


def calibrate_K(work, names, noise):
    """K_ij = E[n_i n_j / √(D_i D_j)] for rt-rcd (as filter_aware_denoise)."""
    acc, cnt = np.zeros((3, 3)), 0
    s = (slice(fad.BORDER, -fad.BORDER), slice(fad.BORDER, -fad.BORDER))
    for name in names:
        ref = np.load(work / "ref" / f"{name}.npy").astype(np.float64)
        valid = gt.valid_mask(ref)
        clean = load_all(work, name, "none", ref, valid).get("rt-rcd")
        noisy = load_all(work, name, noise, ref, valid).get("rt-rcd")
        if clean is None or noisy is None:
            continue
        D = fad.cfa_var(fad.signal_estimate(noisy), noise)
        z = ((noisy - clean) / np.sqrt(D))[s][valid[s]]
        acc += z.T @ z
        cnt += len(z)
    return acc / cnt


def score_one(job):
    name, kind, noise, work, K = job
    ref = np.load(work / "ref" / f"{name}.npy").astype(np.float64)
    valid = gt.valid_mask(ref)
    regions = classify_regions(ref @ WEIGHTINGS["rec709"])
    rgbs = load_all(work, name, noise, ref, valid)
    rows = []
    for wname, w in WEIGHTINGS.items():
        ref_m = ref @ w
        for mode, rgb in rgbs.items():
            m = rgb @ w
            if noise != "none":
                D = fad.cfa_var(fad.signal_estimate(rgb), noise)
                m = fad.nlm(m, [(m, fad.mix_var(D, K, w), 1.0)], NLM_H[noise])
            r = gt.evaluate(m, ref_m, regions, valid)
            rows.append(dict(image=name, set=kind, noise=noise, weighting=wname,
                             mode=mode, **{k: float(v) for k, v in r.items()}))
    e2e = None
    if noise == "none":
        e2e = dict(image=name, set=kind)
        e2e.update(e2e_compare(work, name, "none", ref, ref, valid, "full_"))
        e2e.update(e2e_compare(work, name, "e2e", ref, ref * E2E_SCALE,
                               np.ones(ref.shape[:2], bool), ""))
    return rows, e2e


def e2e_compare(work, name, tag, ref, scene, valid, prefix):
    """PSNR(rcd, rt-rcd) in scene units (peak 1.0 = green full scale).

    Both outputs are scaled to the scene with one Rec.709 gain; `cfit` then
    maps ours onto RT with a global 3×3 colour fit (RT's colour pipeline is
    not an exact identity), which cannot hide spatial differences.  Pixels
    where RT's encoded output is clipped (≤ 0 or ≥ 1) are excluded.
    """
    pa, pb = rgb_path(work, name, tag, "rcd"), rgb_path(work, name, tag, "rt-rcd")
    if not (pa.exists() and pb.exists()):
        return {}
    a = np.load(pa).astype(np.float64)
    b_raw = np.load(pb).astype(np.float64)
    a, b = to_ref_units(a, scene, valid), to_ref_units(b_raw, scene, valid)
    s = (slice(gt.BORDER, -gt.BORDER), slice(gt.BORDER, -gt.BORDER))
    unclipped = (b_raw.min(axis=2) > 0) & (b_raw.max(axis=2) < 1)
    v = (valid & unclipped)[s]
    a, b = a[s], b[s]
    a_fit = gt.colour_fit(a, b, v)
    mse_raw = np.mean((a[v] - b[v]) ** 2)
    mse_fit = np.mean((a_fit[v] - b[v]) ** 2)
    out = {}
    if tag == "e2e":
        probe = work / "dng" / f"{name}_e2e_premul.json"
        final = work / "rgb" / f"{name}_e2e_rt-rcd_premul.json"
        if probe.exists() and final.exists():
            pm0, pm1 = json.loads(probe.read_text()), json.loads(final.read_text())
            out["pre_mul"] = pm0
            out["pre_mul_drift"] = (None if pm1 is None else
                                    float(np.abs(np.array(pm0) - np.array(pm1)).max()))
    return {**out, prefix + "psnr_raw": float(10 * np.log10(1.0 / mse_raw)),
            prefix + "psnr_cfit": float(10 * np.log10(1.0 / mse_fit)),
            prefix + "max_abs_cfit": float(np.abs(a_fit[v] - b[v]).max()),
            prefix + "frac": float(v.mean())}


# ─────────────────────────────────────────────────────────────────────────────
# Statistics and report
# ─────────────────────────────────────────────────────────────────────────────

def paired(rows, a, b, metric):
    da = {r["image"]: r[metric] for r in rows if r["mode"] == a}
    db = {r["image"]: r[metric] for r in rows if r["mode"] == b}
    d = np.array([da[i] - db[i] for i in sorted(set(da) & set(db))])
    if len(d) == 0:
        return None
    m = d.mean()
    if len(d) > 1:
        hw = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    else:
        hw = float("inf")
    return dict(mean=m, lo=m - hw, hi=m + hw, min=d.min(), n=len(d),
                wins=int((d > 0).sum()))


def verdict(p):
    return "better" if p["lo"] > 0.2 else "worse" if p["hi"] < -0.2 else "tie"


def fmt(p, digits=2):
    if p is None:
        return "—"
    f = f"{{:+.{digits}f}}"
    ci = "" if not np.isfinite(p["lo"]) else f" [{f.format(p['lo'])}, {f.format(p['hi'])}]"
    return f"{f.format(p['mean'])}{ci}"


def summarise(rows, e2e, K, meta):
    sel = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    L = ["# RCD validation results", "",
         "Generated by `scripts/rcd_validation.py`; method and success bar in "
         "`doc/TASK_RCD_DEFAULT.md`.", "",
         f"- RawTherapee preprocess WB: **{meta.get('rt_preprocess_wb', 'auto')}** "
         "(camera = RT demosaics the same as-shot-balanced CFA as Chiaroscuro; "
         "auto = RT's default image-dependent balance).",
         f"- Sets: held-out {meta['heldout']} RAWs, tuning {meta['tuning']} RAWs, "
         "charts 2 (dead leaves, zone plate). References are 4×-binned.",
         "- Δ = paired per-image ΔPSNR (dB), mean [95 % t-interval]; "
         "charts have n = 2 so only the mean and worst image are shown.",
         f"- Moderate/high noise: identical NL-means after every mode "
         f"(h = {NLM_H['moderate']} / {NLM_H['high']}).", ""]

    # 1. Equivalence: rcd vs rt-rcd
    L += ["## 1. Equivalence: rcd − rt-rcd", "",
          f"Bar: CI lower bound ≥ {CI_BAR} dB and worst image ≥ {IMAGE_BAR} dB, "
          "for whole image, edge and texture regions. A region an image does "
          "not contain (texture on the synthetic charts) is n/a. Charts are "
          "judged on the worst image only: with n = 2 the t-interval uses "
          "t = 12.7 and cannot show equivalence (deviation from the spec, "
          "which applies the CI bar to charts too).", ""]
    failures = []
    for st in SETS:
        L += [f"### {st}", "",
              "| noise | weighting | whole: Δ | worst | edge: Δ | worst | texture: Δ | worst | pass |",
              "|---|---|---|---|---|---|---|---|---|"]
        for noise in NOISES:
            for wname in WEIGHTINGS:
                rs = sel(set=st, noise=noise, weighting=wname)
                cells, ok = [], True
                for metric in METRICS:
                    p = paired(rs, "rcd", "rt-rcd", metric)
                    if p is None:
                        cells += ["—", "—"]
                        continue
                    if not np.isfinite(p["mean"]):
                        cells += ["n/a", "n/a"]
                        continue
                    lo_ok = (st == "charts" or not np.isfinite(p["lo"])
                             or p["lo"] >= CI_BAR)
                    img_ok = p["min"] >= IMAGE_BAR
                    ok &= lo_ok and img_ok
                    cells += [fmt(p, 3), f"{p['min']:+.3f}"]
                if not ok:
                    failures.append((st, noise, wname))
                L.append(f"| {noise} | {wname} | " + " | ".join(cells) +
                         f" | {'yes' if ok else '**NO**'} |")
        L.append("")

    # 2. End-to-end
    L += ["## 2. End-to-end: rcd vs rawtherapee-cli RCD (clean)", "",
          f"Bar: ≥ {E2E_BAR} dB on every image (peak 1.0 = green full scale, "
          "3×3 colour fit), on the **matched** DNG: clean, 2 stops down (no "
          "value reaches RT's output clip), with AsShotNeutral = 1 / RT's "
          "pre_mul so both programs demosaic the same CFA values. RawTherapee "
          "scales the CFA by an image-dependent raw reference white balance "
          "(`pre_mul`, from its verbose log) before demosaicing; Chiaroscuro "
          "scales by the as-shot WB. *pre_mul drift* is the change in RT's "
          "pre_mul between the probe DNG and the matched DNG (must be 0).", "",
          "The last two columns are the unmatched normal-exposure DNG, for "
          "reference only: there the two programs demosaic differently scaled "
          "CFAs, which RCD is not invariant to, and highlights clip.", "",
          "| set | image | RT pre_mul (R, B) | pre_mul drift | matched: one gain | "
          "matched: 3×3 fit | max abs diff | unmatched normal: 3×3 fit | "
          "pixels used (unmatched) |",
          "|---|---|---|---|---|---|---|---|---|"]
    g = lambda e, k, f: f.format(e[k]) if k in e else "—"
    for e in sorted(e2e, key=lambda e: (SETS.index(e["set"]), e["image"])):
        pm = (f"{e['pre_mul'][0]:.4f}, {e['pre_mul'][2]:.4f}" if e.get("pre_mul") else "—")
        L.append(f"| {e['set']} | {e['image']} | {pm} | {g(e, 'pre_mul_drift', '{:.1e}')} | "
                 f"{g(e, 'psnr_raw', '{:.1f}')} | "
                 f"{g(e, 'psnr_cfit', '{:.1f}')} | {g(e, 'max_abs_cfit', '{:.1e}')} | "
                 f"{g(e, 'full_psnr_cfit', '{:.1f}')} | {g(e, 'full_frac', '{:.3f}')} |")
    L.append("")

    # 3. Ranking sanity check
    L += ["## 3. Ranking (reproduces the investigation?)", "",
          "Expected on held-out, clean: rcd vs native **better**, rcd vs rt-amaze **tie**.", "",
          "| set | noise | weighting | rcd − native | rcd − rt-amaze | rcd − amaze-native |",
          "|---|---|---|---|---|---|"]
    for st in ("heldout", "tuning"):
        for noise in NOISES:
            for wname in ("rec709", "red_strong", "cfa"):
                rs = sel(set=st, noise=noise, weighting=wname)
                cells = []
                for other in ("native", "rt-amaze", "amaze-native"):
                    p = paired(rs, "rcd", other, "psnr")
                    cells.append("—" if p is None else
                                 f"{fmt(p)} {verdict(p)}, {p['wins']}/{p['n']}")
                L.append(f"| {st} | {noise} | {wname} | " + " | ".join(cells) + " |")
    L.append("")

    # 4. Absolute PSNR
    L += ["## 4. Mean PSNR (dB), whole image", "",
          "| set | noise | weighting | " + " | ".join(MODES) + " |",
          "|---|---|---|" + "---|" * len(MODES)]
    for st in SETS:
        for noise in NOISES:
            for wname in WEIGHTINGS:
                rs = sel(set=st, noise=noise, weighting=wname)
                vals = []
                for mode in MODES:
                    v = [r["psnr"] for r in rs if r["mode"] == mode]
                    vals.append(f"{np.mean(v):.2f}" if v else "—")
                L.append(f"| {st} | {noise} | {wname} | " + " | ".join(vals) + " |")
    L.append("")
    L += ["## Noise transfer K (rt-rcd, tuning set)", ""]
    for noise, k in K.items():
        L.append(f"- {noise}: " + "; ".join(" ".join(f"{v:.3f}" for v in row) for row in k))
    L.append("")

    e2e_fail = [e["image"] for e in e2e
                if e.get("psnr_cfit", 0) < E2E_BAR or e.get("pre_mul_drift") != 0.0]
    L += ["## Verdict", "",
          f"- Equivalence cells failing: {len(failures)}" +
          ("" if not failures else ": " + ", ".join("/".join(f) for f in failures)),
          f"- End-to-end images below {E2E_BAR} dB (colour-fitted): {len(e2e_fail)}" +
          ("" if not e2e_fail else ": " + ", ".join(e2e_fail)), ""]
    return "\n".join(L), failures, e2e_fail


# ─────────────────────────────────────────────────────────────────────────────

def rerender(out):
    """Rebuild the report from a saved rcd_validation.json (no rescoring)."""
    d = json.loads((out / "rcd_validation.json").read_text())
    K = {k: np.array(v) for k, v in d["K"].items()}
    md, failures, e2e_fail = summarise(d["rows"], d["e2e"], K, d["meta"])
    (out / "RCD_VALIDATION_RESULTS.md").write_text(md)
    print(md)
    return failures, e2e_fail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tune-dir", required=True)
    ap.add_argument("--heldout-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--only", default="", help="comma-separated image names (smoke test)")
    ap.add_argument("--rt-preprocess-wb", choices=sorted(RT_PREWB_MODES), default="camera",
                    help="RawTherapee's pre-demosaic channel balance (default: camera, "
                         "i.e. the same input Chiaroscuro demosaics; auto = RT's default)")
    args = ap.parse_args()
    os.environ["RCDVAL_RT_PREPROCESS_WB"] = args.rt_preprocess_wb

    if not gt.DEFAULT_TOOL.exists() or not bs.RT_CLI:
        sys.exit("need build/demosaic_eval and rawtherapee-cli")
    work, out = Path(args.work), Path(args.out)
    for d in ("ref", "dng", "rgb", "tmp"):
        (work / d).mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    sources = {}
    for st, d in (("tuning", args.tune_dir), ("heldout", args.heldout_dir)):
        for p in fad.list_raws(d):
            sources[p.stem] = (st, str(p))
    sources["synth_deadleaves"] = ("charts", "synth_deadleaves")
    sources["synth_zoneplate"] = ("charts", "synth_zoneplate")
    if args.only:
        keep = set(args.only.split(","))
        sources = {k: v for k, v in sources.items() if k in keep}

    log(f"references for {len(sources)} images")
    with ProcessPoolExecutor(args.jobs) as ex:
        for name, status in ex.map(prep_ref, [(n, s, work) for n, (_, s) in sources.items()]):
            if status != "ok":
                log(f"  skip {name}: {status}")
                sources.pop(name)
    names = sorted(sources)

    with ProcessPoolExecutor(args.jobs) as ex:
        list(ex.map(prep_dng, [(n, ni, z, work) for n in names
                               for ni, z in enumerate(NOISES + ["e2e"])]))

    jobs = [(n, z, m, work) for n in names for z in NOISES for m in MODES]
    jobs += [(n, "e2e", m, work) for n in names for m in ("rcd", "rt-rcd")]
    log(f"{len(jobs)} demosaic runs")
    with ThreadPoolExecutor(args.jobs) as ex:
        for key, status in ex.map(run_mode, jobs):
            if status != "ok":
                log(f"  FAILED {key}: {status}")

    tune_names = [n for n in names if sources[n][0] == "tuning"]
    K = {z: calibrate_K(work, tune_names, z) for z in NOISES[1:]}
    log("K calibrated")

    rows, e2e = [], []
    sjobs = [(n, sources[n][0], z, work, K.get(z)) for n in names for z in NOISES]
    with ProcessPoolExecutor(args.jobs) as ex:
        for (r, e), j in zip(ex.map(score_one, sjobs), sjobs):
            rows += r
            if e:
                e2e.append(e)
            log(f"  scored {j[0]} / {j[2]}")

    meta = {st: sum(1 for n in names if sources[n][0] == st) for st in SETS}
    meta["rt_preprocess_wb"] = args.rt_preprocess_wb
    (out / "rcd_validation.json").write_text(json.dumps(
        {"meta": meta, "K": {k: v.tolist() for k, v in K.items()},
         "nlm_h": NLM_H, "rows": rows, "e2e": e2e}, indent=1))
    md, failures, e2e_fail = summarise(rows, e2e, K, meta)
    (out / "RCD_VALIDATION_RESULTS.md").write_text(md)
    print(md)
    log(f"done: {len(failures)} equivalence failures, {len(e2e_fail)} e2e failures")


if __name__ == "__main__":
    main()
