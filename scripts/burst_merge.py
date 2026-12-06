#!/usr/bin/env python3
"""Handheld burst merging: align Bayer frames and splat their samples.

Prototype for doc/TASK_BURST_MERGE.md. Pure numpy/scipy so it runs without
extra dependencies. It is used by the synthetic test (burst_sim.py) and is
meant to be reused for real bursts.

Conventions
-----------
- A frame is a 2-D float CFA array in white-balanced units (each sample
  already multiplied by its channel's WB gain), RGGB pattern, with pixel
  (row i, col j) centred at sensor coordinate (x=j, y=i).
- A frame's transform T maps frame sensor coordinates to base-frame sensor
  coordinates: T(s) = A @ s + t, with s = (x, y). Frame pixel s recorded the
  scene point that the base frame sees at T(s).
- Output: an (H, W, 3) linear RGB image on the base frame's pixel grid.

Alignment
---------
1. A half-resolution grey image per frame (2×2 CFA block mean).
2. Coarse translation by phase correlation.
3. Per-tile Lucas–Kanade translation on the grey image, then a robust
   affine fit to the tile displacements.
4. Gauss–Newton refinement of the global affine on the whole grey image,
   coarse to fine.
A global affine is enough for static, distant scenes and for the synthetic
test. Real scenes with parallax or local motion will need a per-tile flow
field and robustness weights (not implemented yet).

Merge
-----
Every CFA sample of every frame is mapped to base coordinates and splatted
onto the output grid of its colour channel with an isotropic Gaussian
kernel. Output = Σ w·v / Σ w per channel. Where a channel has too little
weight (sparse coverage, few frames), a wider kernel fills it in.
"""

import ctypes
import hashlib
import os
import subprocess
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage

# Channel index per RGGB site.
CFA_RGGB = np.array([[0, 1], [1, 2]])


# ─────────────────────────────────────────────────────────────────────────────
# Grey proxy
# ─────────────────────────────────────────────────────────────────────────────

def grey_half(cfa):
    """2×2 block mean of a WB'd CFA frame: half-res luminance proxy.

    Half-res pixel (a, b) is centred at sensor coordinate (2b + 0.5, 2a + 0.5).
    Every frame uses the same filter, so frames align consistently.
    """
    h, w = cfa.shape[0] // 2 * 2, cfa.shape[1] // 2 * 2
    c = cfa[:h, :w]
    return 0.25 * (c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2])


def _half_to_sensor(A, th):
    """Convert an affine in half-res grey coords to sensor coords."""
    # s = 2h + 0.5  →  T_s(s) = 2·T_h((s − 0.5)/2) + 0.5
    #             = A s − A·0.5 + 2 th + 0.5
    return A, 2.0 * th + 0.5 - A @ np.array([0.5, 0.5])


# ─────────────────────────────────────────────────────────────────────────────
# Alignment
# ─────────────────────────────────────────────────────────────────────────────

def phase_correlation(base, img):
    """Integer-ish translation t with img(x) ≈ base(x + t)."""
    win = np.outer(np.hanning(base.shape[0]), np.hanning(base.shape[1]))
    fb = np.fft.fft2((base - base.mean()) * win)
    fi = np.fft.fft2((img - img.mean()) * win)
    r = fb * np.conj(fi)
    r /= np.abs(r) + 1e-12
    c = np.real(np.fft.ifft2(r))
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    if dy > c.shape[0] // 2:
        dy -= c.shape[0]
    if dx > c.shape[1] // 2:
        dx -= c.shape[1]
    return np.array([dx, dy], np.float64)


def _warp(img, A, t, order=1):
    """Sample img at T(x) for every pixel x of an img-sized grid."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    X = A[0, 0] * xx + A[0, 1] * yy + t[0]
    Y = A[1, 0] * xx + A[1, 1] * yy + t[1]
    return ndimage.map_coordinates(img, [Y, X], order=order, mode="nearest"), X, Y


def _lk_tile_shift(base, img, t0, y0, y1, x0, x1, iters=8):
    """Translation t for one tile: img(x) ≈ base(x + t), starting at t0."""
    t = t0.copy()
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    f = img[y0:y1, x0:x1]
    gy_full, gx_full = np.gradient(base)
    for _ in range(iters):
        coords = [yy + t[1], xx + t[0]]
        b = ndimage.map_coordinates(base, coords, order=1, mode="nearest")
        gx = ndimage.map_coordinates(gx_full, coords, order=1, mode="nearest")
        gy = ndimage.map_coordinates(gy_full, coords, order=1, mode="nearest")
        r = (b - f).ravel()
        J = np.stack([gx.ravel(), gy.ravel()], axis=1)
        H = J.T @ J
        if np.linalg.cond(H) > 1e6:
            return None
        dt = -np.linalg.solve(H, J.T @ r)
        t += dt
        if np.abs(dt).max() < 1e-3:
            break
    return t


def _robust_affine(pts, disp, iters=5):
    """Fit disp ≈ (A − I)·pts + t robustly (IRLS, Huber-like)."""
    n = len(pts)
    X = np.hstack([pts, np.ones((n, 1))])
    w = np.ones(n)
    for _ in range(iters):
        W = np.sqrt(w)[:, None]
        P, *_ = np.linalg.lstsq(X * W, disp * W, rcond=None)
        res = np.linalg.norm(X @ P - disp, axis=1)
        s = 1.4826 * np.median(res) + 1e-6
        w = 1.0 / np.maximum(1.0, res / (2.0 * s))
    A = np.eye(2) + P[:2].T
    t = P[2]
    return A, t, res


def _gn_affine(base, img, A, t, iters=15, border=8):
    """Gauss–Newton refinement of img(x) ≈ base(A x + t) (forward additive)."""
    h, w = img.shape
    gy_full, gx_full = np.gradient(base)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sl = (slice(border, h - border), slice(border, w - border))
    xx_s, yy_s, f = xx[sl].ravel(), yy[sl].ravel(), img[sl].ravel()
    for _ in range(iters):
        X = A[0, 0] * xx_s + A[0, 1] * yy_s + t[0]
        Y = A[1, 0] * xx_s + A[1, 1] * yy_s + t[1]
        inside = (X > 1) & (X < w - 2) & (Y > 1) & (Y < h - 2)
        b = ndimage.map_coordinates(base, [Y, X], order=3, mode="nearest")
        gx = ndimage.map_coordinates(gx_full, [Y, X], order=1, mode="nearest")
        gy = ndimage.map_coordinates(gy_full, [Y, X], order=1, mode="nearest")
        r = (b - f)[inside]
        x_, y_, gx, gy = xx_s[inside], yy_s[inside], gx[inside], gy[inside]
        # params: a00 a01 a10 a11 t0 t1
        J = np.stack([gx * x_, gx * y_, gy * x_, gy * y_, gx, gy], axis=1)
        # Huber weights against outliers (occlusion, clipping).
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        wgt = 1.0 / np.maximum(1.0, np.abs(r) / (3.0 * s))
        Jw = J * wgt[:, None]
        dp = -np.linalg.solve(Jw.T @ J + 1e-9 * np.eye(6), Jw.T @ r)
        A = A + dp[:4].reshape(2, 2)
        t = t + dp[4:]
        if np.abs(dp[4:]).max() < 1e-4 and np.abs(dp[:4]).max() < 1e-6:
            break
    return A, t


def align_frame(base_grey, grey, tile=48, levels=3, blur=0.7):
    """Affine (A, t) in *sensor* coordinates mapping frame → base.

    base_grey/grey are half-res grey proxies (grey_half).
    """
    b = ndimage.gaussian_filter(base_grey, blur)
    g = ndimage.gaussian_filter(grey, blur)

    # Pyramid (level 0 = half-res grey).
    pyr_b, pyr_g = [b], [g]
    for _ in range(levels - 1):
        pyr_b.append(ndimage.zoom(ndimage.gaussian_filter(pyr_b[-1], 1.0), 0.5, order=1))
        pyr_g.append(ndimage.zoom(ndimage.gaussian_filter(pyr_g[-1], 1.0), 0.5, order=1))

    # Coarse translation at the top level.
    t = phase_correlation(pyr_b[-1], pyr_g[-1])
    A = np.eye(2)

    for lvl in range(levels - 1, -1, -1):
        bl, gl = pyr_b[lvl], pyr_g[lvl]
        if lvl < levels - 1:
            t = t * 2.0  # affine part is scale-invariant
        h, w = gl.shape
        ts = max(16, tile >> lvl)
        pts, disp = [], []
        for y0 in range(4, h - ts - 4, ts // 2):
            for x0 in range(4, w - ts - 4, ts // 2):
                cy, cx = y0 + ts / 2 - 0.5, x0 + ts / 2 - 0.5
                c = np.array([cx, cy])
                t0 = A @ c + t - c
                tt = _lk_tile_shift(bl, gl, t0, y0, y0 + ts, x0, x0 + ts)
                if tt is not None and np.all(np.isfinite(tt)):
                    pts.append(c)
                    disp.append(tt)
        if len(pts) >= 6:
            A, t, _ = _robust_affine(np.array(pts), np.array(disp))
        A, t = _gn_affine(bl, gl, A, t)

    return _half_to_sensor(A, t)


def align_burst(frames, base=0, **kw):
    """Transforms (list of (A, t)) for every frame relative to frames[base]."""
    greys = [grey_half(f) for f in frames]
    out = []
    for k, g in enumerate(greys):
        if k == base:
            out.append((np.eye(2), np.zeros(2)))
        else:
            out.append(align_frame(greys[base], g, **kw))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Merge
# ─────────────────────────────────────────────────────────────────────────────

# Compiled splat (scripts/burst_splat.c) with a numpy reference fallback.

_SPLAT_FN = None
_WMIN = 1e-4
_EMAX = -np.log(_WMIN)          # quadratic-form cutoff matching _WMIN


def _load_splat():
    """Compile burst_splat.c once (cached by source hash) and load it."""
    global _SPLAT_FN
    if _SPLAT_FN is not None:
        return _SPLAT_FN or None
    try:
        src = Path(__file__).with_name("burst_splat.c")
        code = src.read_bytes()
        tag = hashlib.sha1(code).hexdigest()[:12]
        cdir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "chiaroscuro"
        cdir.mkdir(parents=True, exist_ok=True)
        so = cdir / f"burst_splat_{tag}.so"
        if not so.exists():
            tmp = cdir / f"burst_splat_{tag}.{os.getpid()}.tmp.so"
            subprocess.run([os.environ.get("CC", "cc"), "-O3", "-fPIC", "-shared",
                            "-o", str(tmp), str(src), "-lm"],
                           check=True, capture_output=True)
            os.replace(tmp, so)
        lib = ctypes.CDLL(str(so))
        f = lib.splat
        dptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        f.restype = None
        f.argtypes = [ctypes.c_int64, dptr, dptr, dptr, ctypes.c_int,
                      np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
                      ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                      ctypes.c_double, dptr, dptr]
        _SPLAT_FN = f
    except Exception as e:  # no compiler, etc.
        warnings.warn(f"compiled splat unavailable ({e}); using numpy")
        _SPLAT_FN = False
    return _SPLAT_FN or None


def _splat_numpy(acc, wacc, px, py, vals, chan, H, W, radius, iso_inv, q, rad, fw):
    """Reference implementation of burst_splat.c (slow; one pass per offset)."""
    fx, fy = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    n = H * W
    nv = vals.shape[1]
    if rad is not None:
        nx = np.clip(np.floor(px + 0.5).astype(np.int64), 0, W - 1)
        ny = np.clip(np.floor(py + 0.5).astype(np.int64), 0, H - 1)
        r_s = np.minimum(rad[chan * n + ny * W + nx].astype(np.int64), radius)
    for dy in range(-radius + 1, radius + 1):
        iy = fy + dy
        ddy = iy - py
        oky = (iy >= 0) & (iy < H)
        if rad is not None:
            oky &= (dy >= -r_s + 1) & (dy <= r_s)
        for dx in range(-radius + 1, radius + 1):
            ix = fx + dx
            ok = oky & (ix >= 0) & (ix < W)
            if rad is not None:
                ok &= (dx >= -r_s + 1) & (dx <= r_s)
            ddx = ix - px
            if q is None:
                e = (ddx ** 2 + ddy ** 2) * iso_inv
            else:
                o = np.where(ok, chan * n + iy * W + ix, 0)
                qq = q[o]
                e = qq[:, 0] * ddx ** 2 + 2 * qq[:, 1] * ddx * ddy + qq[:, 2] * ddy ** 2
            wgt = np.exp(-e)
            ok &= (e < _EMAX) & (wgt > _WMIN)
            idx = chan[ok] * n + iy[ok] * W + ix[ok]
            w = fw * wgt[ok]
            wacc += np.bincount(idx, weights=w, minlength=3 * n)
            for k in range(nv):
                acc[k] += np.bincount(idx, weights=w * vals[ok, k], minlength=3 * n)


def splat(acc, wacc, px, py, vals, chan, H, W, radius, sigma=None, q=None,
          rad=None, fw=1.0, backend="auto"):
    """Accumulate Gaussian-weighted samples onto per-channel grids.

    acc: (nv, 3·H·W) value sums, wacc: (3·H·W,) weight sums (both float64,
    accumulated in place). vals: (n, nv). chan: (n,) channel per sample.
    Isotropic kernel when sigma is given, else q: (3·H·W, 3) quadratic form
    per output pixel and channel (see burst_splat.c). rad: optional int8
    per-pixel window radius (capped at radius).
    """
    vals = np.ascontiguousarray(vals, np.float64).reshape(len(px), -1)
    iso_inv = 0.0 if sigma is None else 1.0 / (2.0 * sigma * sigma)
    fn = _load_splat() if backend != "numpy" else None
    if fn is None:
        _splat_numpy(acc, wacc, px, py, vals, chan, H, W, radius, iso_inv,
                     None if q is None else q.reshape(-1, 3), rad, fw)
        return
    assert acc.flags.c_contiguous and wacc.flags.c_contiguous
    qp = None if q is None else np.ascontiguousarray(q, np.float64)
    rp = None if rad is None else np.ascontiguousarray(rad, np.int8)
    fn(len(px), np.ascontiguousarray(px, np.float64),
       np.ascontiguousarray(py, np.float64), vals, vals.shape[1],
       np.ascontiguousarray(chan, np.int32), H, W, radius, iso_inv,
       None if qp is None else qp.ctypes.data,
       None if rp is None else rp.ctypes.data, _WMIN, fw,
       acc.reshape(-1), wacc)


def _sample_positions(H, W, A, t):
    """Base-frame coordinates of every sample of a frame (flattened)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    px = (A[0, 0] * xx + A[0, 1] * yy + t[0]).ravel()
    py = (A[1, 0] * xx + A[1, 1] * yy + t[1]).ravel()
    return px, py


def _cfa_chan(H, W):
    return np.tile(CFA_RGGB, (H // 2 + 1, W // 2 + 1))[:H, :W].ravel().astype(np.int32)


# ─────────────────────────────────────────────────────────────────────────────
# Merge: isotropic kernel (step 1)
# ─────────────────────────────────────────────────────────────────────────────

def merge_burst(frames, transforms, sigma=0.6, sigma_fill=1.2,
                fill_thresh=0.15, frame_weights=None, backend="auto"):
    """Splat all frames' CFA samples onto the base grid (isotropic kernel).

    sigma: kernel std (output pixels) for the main pass.
    sigma_fill: wider kernel used where the main pass has less than
        fill_thresh total weight in a channel (sparse coverage).
    """
    H, W = frames[0].shape
    chan = _cfa_chan(H, W)
    n3 = 3 * H * W
    acc = [np.zeros((1, n3)), np.zeros((1, n3))]
    wac = [np.zeros(n3), np.zeros(n3)]
    for k, (f, (A, t)) in enumerate(zip(frames, transforms)):
        fw = 1.0 if frame_weights is None else frame_weights[k]
        px, py = _sample_positions(H, W, A, t)
        v = f.ravel()
        for i, (s, r) in enumerate(((sigma, 3), (sigma_fill, 4))):
            splat(acc[i], wac[i], px, py, v, chan, H, W, r, sigma=s, fw=fw,
                  backend=backend)
    a0, w0 = acc[0][0], wac[0]
    a1, w1 = acc[1][0], wac[1]
    main = a0 / np.maximum(w0, 1e-12)
    fill = a1 / np.maximum(w1, 1e-12)
    # Smooth blend between passes as main-pass weight drops.
    alpha = np.clip(w0 / fill_thresh, 0.0, 1.0)
    out = alpha * main + (1 - alpha) * fill
    return out.reshape(3, H, W).transpose(1, 2, 0)


# ─────────────────────────────────────────────────────────────────────────────
# Merge: adaptive anisotropic kernel (step 1b, after Wronski et al. 2019)
# ─────────────────────────────────────────────────────────────────────────────
#
# Per output pixel, a Gaussian kernel with covariance Σ built from the local
# structure tensor of a guide grey image (base frame, or the mean of the
# aligned frames):
#   z    = √(λ1 / (σ_n²/2))     gradient SNR (σ_n²: guide noise variance,
#                                 propagated from the sample noise model)
#   D    = clip((z_hi − z)/(z_hi − z_lo), 0, 1)     1 = flat, 0 = edge/detail
#   Aniso= √((λ1 − λ2)/(λ1 + λ2))                   0 = isotropic, 1 = edge
#   σ_across = (1 − D)·k_detail                       + D·k_flat
#   σ_along  = (1 − D)·k_detail·(1 + (k_stretch − 1)·Aniso) + D·k_flat
# "across" is the gradient direction (narrow), "along" the edge (long).
# The guide is the base frame's half-res grey (as in Wronski), the aligned
# mean of all frames' greys, or a full-res preliminary isotropic merge; ρ
# (tensor integration) is in output pixels. Noise enters through z: the noisier the image, the more of it counts as
# flat and gets the wide kernel; k_detail and k_flat are chosen per noise
# level and frame count.
# Sample sparsity: a cheap splat with a small fixed kernel measures the local
# sample density ρ_c(p) of each channel; the effective sample count under Σ
# is n_c = ρ_c·2π·√det Σ. Each channel's kernel is scaled by
# s_c = clip(√(n_min / n_c), 1, s_max), so sparse channels (R/B, few frames,
# clustered shifts) get wider kernels where they need them.

ADAPTIVE_DEFAULTS = dict(
    k_detail=0.30, k_stretch=3.0, k_flat=1.0, z_lo=2.0, z_hi=6.0,
    n_min=1.0, s_max=3.0, rho=2.0, guide="merge", guide_sigma=0.5,
    noise_floor=2e-4,
    max_radius=7,
    # green-guided R/B (guided_rb=True)
    gf_sigma=1.5, gf_eps=0.01,
)


def estimate_noise(frame):
    """Signal-independent noise model from one WB'd CFA frame: MAD of a
    Laplacian-like residual of its grey_half proxy. Returns (a, b, gains)
    as merge_adaptive's noise argument (a = 0, unit gains)."""
    g = grey_half(frame)
    d = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    s = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(20.0)
    return 0.0, float(4 * s * s), (1.0, 1.0, 1.0)   # grey_half averages 4 samples


def _sample_var(noise, c, v):
    """Variance of one WB'd sample of channel c at WB'd level v."""
    a, b, g = noise
    return np.maximum(g[c] * a * v + g[c] ** 2 * b, 0.0)


def guide_image(frames, transforms, rho_c, mode, p, noise):
    """Grey guide for the structure tensor: (image, noise variance, pitch).

    pitch is the guide's pixel size in output pixels (2 for half-res guides).
    base:  grey_half of the base frame (as in Wronski et al.).
    mean:  grey_half of every frame, warped to the base and averaged.
    merge: full-resolution (R + 2G + B)/4 of a preliminary isotropic merge
           (σ = guide_sigma); unlike the half-res guides it sees detail up
           to the full-res Nyquist limit, which the merge can recover.
    """
    if mode in ("base", "mean"):
        greys = [grey_half(f) for f in frames]
        L, nf = greys[0], 1
        if mode == "mean" and len(frames) > 1:
            h, w = L.shape
            aa, bb = np.mgrid[0:h, 0:w].astype(np.float64)
            S = np.stack([2 * bb.ravel() + 0.5, 2 * aa.ravel() + 0.5])  # base sensor
            acc = greys[0].copy()
            for g, (A, t) in zip(greys[1:], transforms[1:]):
                s = np.linalg.solve(A, S - t[:, None])                   # frame sensor
                acc += ndimage.map_coordinates(g, [(s[1] - 0.5) / 2, (s[0] - 0.5) / 2],
                                               order=3, mode="nearest").reshape(h, w)
            L, nf = acc / len(frames), len(frames)
        m = ndimage.gaussian_filter(L, 1.0)
        var = sum(_sample_var(noise, c, m) for c in (0, 1, 1, 2)) / 16.0 / nf
        return L, var, 2
    if mode == "merge":
        sg = p["guide_sigma"]
        rgb = merge_burst(frames, transforms, sigma=sg)
        L = (rgb[..., 0] + 2 * rgb[..., 1] + rgb[..., 2]) / 4.0
        # Variance of a Gaussian-weighted mean of samples at density ρ:
        # σ²·Σw²/(Σw)² ≈ σ²/(4πρσ_k²).
        var = 0.0
        for c, wc in ((0, 1.0), (1, 2.0), (2, 1.0)):
            m = ndimage.gaussian_filter(rgb[..., c], 1.0)
            var = var + wc * wc * _sample_var(noise, c, m) / (
                4 * np.pi * np.maximum(rho_c[c], 0.05) * sg * sg)
        return L, var / 16.0, 1
    raise ValueError(f"unknown guide {mode!r}")


def kernel_field(L, var, pitch, H, W, p):
    """Per-pixel kernel covariance (sxx, sxy, syy), each (H, W), in output px."""
    rho = p["rho"] / pitch
    gy, gx = np.gradient(L)
    Jxx = ndimage.gaussian_filter(gx * gx, rho)
    Jxy = ndimage.gaussian_filter(gx * gy, rho)
    Jyy = ndimage.gaussian_filter(gy * gy, rho)
    var_n = ndimage.gaussian_filter(var, rho) + p["noise_floor"] ** 2
    if pitch == 2:
        # Half-res pixel (u, v) is centred at sensor (2v + 0.5, 2u + 0.5).
        ii, jj = np.mgrid[0:H, 0:W].astype(np.float64)
        co = [(ii - 0.5) / 2, (jj - 0.5) / 2]

        def up(x):
            return ndimage.map_coordinates(x, co, order=1, mode="nearest")
        Jxx, Jxy, Jyy, var_n = up(Jxx), up(Jxy), up(Jyy), up(var_n)
    tr = Jxx + Jyy
    disc = np.sqrt(0.25 * (Jxx - Jyy) ** 2 + Jxy ** 2)
    l1 = 0.5 * tr + disc
    aniso = np.sqrt(np.clip(2 * disc / np.maximum(tr, 1e-30), 0.0, 1.0))
    # Gradient SNR. Gradients are per guide pixel; the noise of a central
    # difference is var/2 per component, so z is about 1 on pure noise.
    z = np.sqrt(np.maximum(l1, 0.0) / (0.5 * var_n))
    D = np.clip((p["z_hi"] - z) / max(p["z_hi"] - p["z_lo"], 1e-6), 0.0, 1.0)
    s_across = (1 - D) * p["k_detail"] + D * p["k_flat"]
    s_along = ((1 - D) * p["k_detail"] * (1 + (p["k_stretch"] - 1) * aniso)
               + D * p["k_flat"])
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)        # gradient direction
    c, s = np.cos(th), np.sin(th)
    va, vl = s_across ** 2, s_along ** 2
    sxx = va * c * c + vl * s * s
    syy = va * s * s + vl * c * c
    sxy = (va - vl) * c * s
    return sxx, sxy, syy, dict(D=D, aniso=aniso, z=z)


def _quad_and_radius(sxx, sxy, syy, scale2, max_radius):
    """Quadratic form (3·H·W, 3) and int8 radius for kernels Σ·scale2."""
    Sxx, Sxy, Syy = sxx * scale2, sxy * scale2, syy * scale2
    det = np.maximum(Sxx * Syy - Sxy ** 2, 1e-12)
    q = np.stack([0.5 * Syy / det, -0.5 * Sxy / det, 0.5 * Sxx / det], axis=-1)
    lmax = 0.5 * (Sxx + Syy) + np.sqrt(0.25 * (Sxx - Syy) ** 2 + Sxy ** 2)
    r = np.ceil(np.sqrt(2 * _EMAX * lmax)) + 1
    return q.reshape(-1, 3), np.clip(r, 1, max_radius).astype(np.int8).ravel()


def merge_adaptive(frames, transforms, params=None, noise=None,
                   guided_rb=False, return_info=False, backend="auto"):
    """Splat all frames' CFA samples with adaptive anisotropic kernels.

    noise: (a, b, gains): a WB'd sample of channel c at WB'd level v has
        variance gains[c]·a·v + gains[c]²·b (Poisson–Gaussian noise in
        sensor units, then white balance). Estimated when None.
    guided_rb: reconstruct R and B from G with a local linear (guided-filter)
        model fitted to their own samples (merge_guided_rb).
    """
    p = dict(ADAPTIVE_DEFAULTS, **(params or {}))
    H, W = frames[0].shape
    n = H * W
    chan = _cfa_chan(H, W)
    noise = noise if noise is not None else estimate_noise(frames[0])
    R = int(p["max_radius"])
    pos = [_sample_positions(H, W, A, t) for A, t in transforms]

    # Local sample density per channel (samples / px²), from a small fixed
    # kernel.
    sd = 0.5
    dummy, cnt = np.zeros((0, 3 * n)), np.zeros(3 * n)
    for px, py in pos:
        splat(dummy, cnt, px, py, np.zeros((len(px), 0)), chan, H, W, 3,
              sigma=sd, backend=backend)
    rho_c = cnt.reshape(3, H, W) / (2 * np.pi * sd * sd)

    L, var, pitch = guide_image(frames, transforms, rho_c, p["guide"], p, noise)
    sxx, sxy, syy, info = kernel_field(L, var, pitch, H, W, p)

    # Effective sample count under Σ is ρ·2π·√det Σ; widen sparse channels.
    neff = rho_c * 2 * np.pi * np.sqrt(np.maximum(sxx * syy - sxy ** 2, 1e-12))
    sc = np.clip(np.sqrt(p["n_min"] / np.maximum(neff, 1e-9)), 1.0, p["s_max"])
    sc = np.stack([ndimage.gaussian_filter(x, 1.0) for x in sc])

    # Pass 2: values, each channel's kernel widened by its sparsity scale.
    qs, rs = zip(*(_quad_and_radius(sxx, sxy, syy, sc[c] ** 2, R) for c in range(3)))
    q2, r2 = np.concatenate(qs), np.concatenate(rs)
    acc, wacc = np.zeros((1, 3 * n)), np.zeros(3 * n)
    for (px, py), f in zip(pos, frames):
        splat(acc, wacc, px, py, f.ravel(), chan, H, W, R, q=q2, rad=r2,
              backend=backend)
    out = acc[0] / np.maximum(wacc, 1e-12)
    hole = wacc < 1e-6
    if hole.any():                       # far from every sample: wide fill
        fa, fwt = np.zeros((1, 3 * n)), np.zeros(3 * n)
        for (px, py), f in zip(pos, frames):
            splat(fa, fwt, px, py, f.ravel(), chan, H, W, 6, sigma=2.0,
                  backend=backend)
        out[hole] = fa[0][hole] / np.maximum(fwt[hole], 1e-12)
    rgb = out.reshape(3, H, W).transpose(1, 2, 0).copy()
    if guided_rb:
        rgb = merge_guided_rb(rgb, frames, pos, chan, p, backend=backend)
    if return_info:
        info.update(scale=sc, density=rho_c)
        return rgb, info
    return rgb


def merge_guided_rb(rgb, frames, pos, chan, p, backend="auto"):
    """Rebuild R and B from the merged G with a local linear model.

    For each R/B sample i at position s_i with value v_i, g_i = G(s_i)
    (bilinear on the merged green). Gaussian-weighted moments of (g, v)
    around each output pixel give a guided-filter fit v ≈ a·g + b
    (a = cov/(var_g + ε²)); a and b are then smoothed with the same window
    and the channel becomes a·G + b. R/B detail that follows G is kept at
    G's resolution; where R/B and G are locally unrelated, a → 0 and the
    channel falls back to its own smoothed samples.
    """
    H, W, _ = rgb.shape
    n = H * W
    G = rgb[..., 1]
    sg, eps = p["gf_sigma"], p["gf_eps"]
    r = int(min(np.ceil(np.sqrt(2 * _EMAX) * sg) + 1, p["max_radius"] + 2))
    acc, wacc = np.zeros((4, 3 * n)), np.zeros(3 * n)
    for (px, py), f in zip(pos, frames):
        m = chan != 1
        x, y, v, c = px[m], py[m], f.ravel()[m], chan[m]
        g = ndimage.map_coordinates(G, [y, x], order=1, mode="nearest")
        splat(acc, wacc, x, y, np.stack([v, g, g * g, g * v], axis=1), c,
              H, W, r, sigma=sg, backend=backend)
    out = rgb.copy()
    for ci in (0, 2):
        sl = slice(ci * n, (ci + 1) * n)
        wv = np.maximum(wacc[sl], 1e-12)
        mv, mg, mgg, mgv = (acc[k, sl] / wv for k in range(4))
        var_g = np.maximum(mgg - mg * mg, 0.0)
        a = (mgv - mg * mv) / (var_g + eps * eps)
        b = mv - a * mg
        a = ndimage.gaussian_filter(a.reshape(H, W), sg)
        b = ndimage.gaussian_filter(b.reshape(H, W), sg)
        out[..., ci] = a * G + b
    return out


def mosaic_rggb(rgb):
    """Sample an (H, W, 3) image on the RGGB pattern."""
    h, w, _ = rgb.shape
    ch = np.tile(CFA_RGGB, (h // 2 + 1, w // 2 + 1))[:h, :w]
    return np.take_along_axis(rgb, ch[..., None], axis=2)[..., 0]
