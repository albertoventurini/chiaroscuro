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

def _splat(acc, wacc, px, py, v, chan, sigma, radius, H, W):
    """Accumulate Gaussian-weighted samples onto per-channel grids."""
    fx, fy = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    inv = 1.0 / (2.0 * sigma * sigma)
    n = H * W
    for dy in range(-radius + 1, radius + 1):
        iy = fy + dy
        ddy = (iy - py) ** 2
        oky = (iy >= 0) & (iy < H)
        for dx in range(-radius + 1, radius + 1):
            ix = fx + dx
            ok = oky & (ix >= 0) & (ix < W)
            wgt = np.exp(-((ix - px) ** 2 + ddy) * inv)
            ok &= wgt > 1e-4
            idx = (chan[ok] * n + iy[ok] * W + ix[ok])
            acc += np.bincount(idx, weights=wgt[ok] * v[ok], minlength=3 * n)
            wacc += np.bincount(idx, weights=wgt[ok], minlength=3 * n)


def merge_burst(frames, transforms, sigma=0.6, sigma_fill=1.2,
                fill_thresh=0.15, frame_weights=None):
    """Splat all frames' CFA samples onto the base grid.

    sigma: kernel std (output pixels) for the main pass.
    sigma_fill: wider kernel used where the main pass has less than
        fill_thresh total weight in a channel (sparse coverage).
    """
    H, W = frames[0].shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    chan = np.tile(CFA_RGGB, (H // 2 + 1, W // 2 + 1))[:H, :W].ravel()
    acc = [np.zeros(3 * H * W), np.zeros(3 * H * W)]
    wac = [np.zeros(3 * H * W), np.zeros(3 * H * W)]
    for k, (f, (A, t)) in enumerate(zip(frames, transforms)):
        fw = 1.0 if frame_weights is None else frame_weights[k]
        px = (A[0, 0] * xx + A[0, 1] * yy + t[0]).ravel()
        py = (A[1, 0] * xx + A[1, 1] * yy + t[1]).ravel()
        v = f.ravel()
        for i, (s, r) in enumerate(((sigma, 3), (sigma_fill, 4))):
            a_, w_ = np.zeros(3 * H * W), np.zeros(3 * H * W)
            _splat(a_, w_, px, py, v, chan, s, r, H, W)
            acc[i] += fw * a_
            wac[i] += fw * w_
    out = np.empty((3, H * W))
    for c in range(3):
        sl = slice(c * H * W, (c + 1) * H * W)
        a0, w0 = acc[0][sl], wac[0][sl]
        a1, w1 = acc[1][sl], wac[1][sl]
        main = a0 / np.maximum(w0, 1e-12)
        fill = a1 / np.maximum(w1, 1e-12)
        # Smooth blend between passes as main-pass weight drops.
        alpha = np.clip(w0 / fill_thresh, 0.0, 1.0)
        out[c] = alpha * main + (1 - alpha) * fill
    return out.reshape(3, H, W).transpose(1, 2, 0)


def mosaic_rggb(rgb):
    """Sample an (H, W, 3) image on the RGGB pattern."""
    h, w, _ = rgb.shape
    ch = np.tile(CFA_RGGB, (h // 2 + 1, w // 2 + 1))[:h, :w]
    return np.take_along_axis(rgb, ch[..., None], axis=2)[..., 0]
