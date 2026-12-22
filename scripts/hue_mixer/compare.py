#!/usr/bin/env python3
"""Compare hue-mixer gain formulas on real photos (doc/TASK_HUE_MIXER.md).

  compare.py <dir with huedump output> <name>:<x>,<y> ...

For each 640x560 crop (full-resolution x, y of its corner, with some blue sky
in it) every variant is scaled to darken the sky by 1.55 EV, so that a weaker
effect cannot pass for a cleaner one.  Prints sky noise, the worst rim on
synthetic blends of the sky with a twig and with a red berry, and the blue EV
needed; writes compare.png.
Needs numpy, scipy, Pillow.
"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter as gauss, gaussian_filter1d as gauss1d
from scipy.ndimage import uniform_filter as box

Y = np.array([.2126, .7152, .0722])
TARGET = 2 ** -1.55
M1 = np.array([[.4122214708, .5363325363, .0514459929],
               [.2119034982, .6806995451, .1073969566],
               [.0883024619, .2817188376, .6299787005]])
M2 = np.array([[.2104542553, .7936177850, -.0040720468],
               [1.9779984951, -2.4285922050, .4505937099],
               [.0259040371, .7827717662, -.8086757660]])
OK_CENTRES = np.array([29.2, 52.8, 109.8, 142.5, 194.8, 264.1, 293.8, 328.4])
W, H = 640, 560

# name: (formula, blur sigma of the linear colour)
VARIANTS = {
    'first version, no fit': ('switch', 0),
    'Oklab, levelling off': ('levelled', 1.2),
    'shipped, no blur': ('shipped', 0),
    'shipped': ('shipped', .8),
    'linear RGB mix': ('linear', 0),
}


def blur(s, g):
    return np.stack([gauss(s[..., i], g) for i in range(3)], -1) if g else s


def oklab_hue_chroma(s):
    lab = np.cbrt(s @ M1.T) @ M2.T
    return (np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360,
            np.hypot(lab[..., 1], lab[..., 2]) / np.maximum(lab[..., 0], 1e-4))


def blue_window():
    """hue_mixer.cpp's blue window: triangle 180-240-260, widened by 20 deg."""
    h = np.arange(360.)
    tri = np.maximum(0, np.where(h < 240, 1 - (240 - h) / 60, 1 - (h - 240) / 20))
    w = gauss1d(tri, 20, mode='wrap', truncate=5)
    return w / w.max()


WINDOW = blue_window()


def gain(s, formula, sigma, k):
    """Gain with the blue slider at -k EV."""
    s = blur(s, sigma)
    if formula == 'shipped':
        s = np.maximum(s, 0)
        r, g, b = s[..., 0], s[..., 1], s[..., 2]
        hi, lo = s.max(-1), s.min(-1)
        d = np.maximum(hi - lo, 1e-9)
        h = 60 * np.where(hi == r, ((g - b) / d) % 6,
                          np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4))
        return 2 ** (-k * WINDOW[h.astype(int) % 360] * d / s.sum(-1) / .5)
    h, c = oklab_hue_chroma(s)
    lo, mid, hi = OK_CENTRES[4:7]
    t = np.where(h < mid, (mid - h) / (mid - lo), (h - mid) / (hi - mid))
    w = np.where(t < 1, .5 + .5 * np.cos(np.pi * np.minimum(t, 1)), 0)
    if formula == 'switch':
        t = np.clip((c - .02) / .06, 0, 1)
        return 2 ** (-k * w * t * t * (3 - 2 * t))
    t = c / .12
    return 2 ** (-k * w * t / np.sqrt(1 + t * t))


def scale_for(sky, formula):
    lo, hi = 0., 60.
    for _ in range(40):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if gain(sky[None, None], formula, 0, k)[0, 0] > TARGET else (lo, k)
    return lo


def linear_weights(sky):
    """RGB weights nearest Rec.709 that keep grey and darken the sky."""
    a = np.stack([np.ones(3), sky])
    return Y + a.T @ np.linalg.solve(a @ a.T, np.array([0, (TARGET - 1) * (sky @ Y)]))


def main():
    d, crops = sys.argv[1], sys.argv[2:]
    sheet = Image.new('L', (len(VARIANTS) * (W + 8), len(crops) * (H + 26)), 255)
    draw = ImageDraw.Draw(sheet)
    print(f'{"photo":14} {"variant":22} noise%  twig%  berry%  blue EV')
    for row, crop in enumerate(crops):
        name, xy = crop.split(':')
        x, y = map(int, xy.split(','))
        t = open(f'{d}/{name}.txt').read().split()
        iw, ih, m = int(t[0]), int(t[1]), np.array(t[2:], float).reshape(3, 3)
        a = np.memmap(f'{d}/{name}.u16', np.uint16, 'r', shape=(ih, iw, 3))
        s = np.maximum(a[y:y + H, x:x + W] / 60000. @ m.T, 1e-6)
        lum = s @ Y
        h, c = oklab_hue_chroma(blur(s, 1))
        sd = np.sqrt(np.maximum(box(lum * lum, 31) - box(lum, 31) ** 2, 0)) / box(lum, 31)
        blue = (h > 215) & (h < 290) & (c > .05) & (lum < .95)
        if blue.sum() < 2000:
            print(name, 'no blue sky in this crop')
            continue
        flat = blue & (sd <= np.percentile(sd[blue], 12))
        sky = np.median(s[flat], 0)
        ys = sky @ Y
        others = [np.array([.32, .31, .27]) * ys,             # twig
                  np.array([.96, .22, .23]) * sky.max()]      # red berry
        share = np.linspace(0, 1, 101)[:, None]
        for col, (vn, (formula, sigma)) in enumerate(VARIANTS.items()):
            if formula == 'linear':
                w = linear_weights(sky)
                out, k = np.maximum(s @ w, 1e-6), float('nan')
                rims = [0., 0.]
            else:
                k = scale_for(sky, formula)
                out = lum * gain(s, formula, sigma, k)
                rims = []
                for o in others:
                    mix = share * sky + (1 - share) * o
                    f = gain(mix[None], formula, 0, k)[0] * (mix @ Y)
                    chord = f[0] * (1 - share[:, 0]) + f[-1] * share[:, 0]
                    rims.append(100 * np.max(f / chord - 1))
            print(f'{name:14} {vn:22} {100 * np.std((out / gauss(out, 12))[flat]):5.1f} '
                  f'{rims[0]:+6.0f} {rims[1]:+6.0f} {-k:8.2f}')
            q = np.clip(out / np.percentile(out, 99.3), 0, 1) ** (1 / 2.2)
            px, py = col * (W + 8), row * (H + 26)
            sheet.paste(Image.fromarray((q * 255).astype('u1')), (px, py + 26))
            draw.text((px, py + 4), f'{name}: {vn}', fill=0)
    sheet.save('compare.png')


if __name__ == '__main__':
    main()
