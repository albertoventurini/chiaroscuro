#!/usr/bin/env python3
"""Golden-output tests for headless export.

Runs the real `chiaroscuro` binary on fixed inputs with a table of CLI options
and sidecars, and compares a SHA-256 of each output file against
test/golden/exports.json. It goes through the binary on purpose: the CLI and
the sidecar format are the interfaces these tests pin, so they keep working
while the code behind them is restructured.

Two checks per case:
  1. golden:  the output's hash matches the recorded one.
  2. effect:  the output differs from its baseline case (the option did
              something). Cases in KNOWN_NO_EFFECT are expected to match their
              baseline because of a known bug; if one starts to differ, the
              test fails so the marker gets removed.

Usage:
  golden_exports.py --binary build/chiaroscuro --raw test/samples/olympus_em10.ORF
  golden_exports.py ... --update          # re-record every hash
  golden_exports.py ... --only dng_       # run cases whose name contains dng_

Uses only the Python standard library.
"""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN_FILE = os.path.join(HERE, "exports.json")

# Cases expected to have no effect today, with the reason. Remove an entry
# when the bug is fixed (the test fails until you do).
KNOWN_NO_EFFECT = {}


# ── Inputs ──────────────────────────────────────────────────────────────────

def write_test_tiff(path, width=480, height=320):
    """Deterministic 8-bit RGB TIFF: colour gradients, a hard edge, fine
    stripes and pseudo-random noise, so filters, sharpening and denoising all
    have something to act on."""
    rows = []
    seed = 12345
    for y in range(height):
        row = bytearray()
        for x in range(width):
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            n = (seed >> 16) % 25 - 12
            r = int(255 * x / (width - 1))
            g = int(255 * y / (height - 1))
            b = int(127 + 100 * math.sin(x * 0.05) * math.cos(y * 0.07))
            if x > width // 2 and y > height // 2:      # hard-edged block
                r, g, b = 220, 60, 40
            if width // 4 < x < width // 3:             # fine stripes
                v = 200 if (x // 2) % 2 else 50
                r = g = b = v
            row += bytes(max(0, min(255, c + n)) for c in (r, g, b))
        rows.append(bytes(row))
    save_tiff(path, width, height, b"".join(rows))


def write_shaken_tiff(path, width=2048, height=1536, shake=9):
    """Boxes seen by a camera that turned sideways during the exposure: each
    pixel is the mean of `shake` neighbours in its row.  Large enough for
    shake to be measured."""
    rng = random.Random(5)
    boxes = [(rng.randrange(width), rng.randrange(height), rng.randrange(8, 60),
              rng.randrange(8, 60), rng.randrange(20, 190)) for _ in range(4000)]
    by_row = [[] for _ in range(height)]
    for x, y, w, h, v in boxes:
        for j in range(y, min(y + h, height)):
            by_row[j].append((x, min(x + w, width), v))
    out = bytearray()
    for y in range(height):
        row = bytearray([90]) * width
        for x0, x1, v in by_row[y]:
            row[x0:x1] = bytes([v]) * (x1 - x0)
        c = [0, *itertools.accumulate(row[:1] * (shake // 2) + row
                                      + row[-1:] * (shake // 2))]
        noise = rng.randbytes(width)
        for a, b, n in zip(c, c[shake:], noise):
            v = (b - a) // shake + n % 5
            out += bytes((v, v, v))
    save_tiff(path, width, height, bytes(out))


def save_tiff(path, width, height, pixels):
    entries = [  # (tag, type, count, value)  type 3=SHORT 4=LONG 5=RATIONAL
        (256, 4, 1, width), (257, 4, 1, height), (258, 3, 3, None),
        (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, None), (277, 3, 1, 3),
        (278, 4, 1, height), (279, 4, 1, len(pixels)), (282, 5, 1, None),
        (283, 5, 1, None), (284, 3, 1, 1), (296, 3, 1, 2),
    ]
    ifd_offset = 8
    ifd_size = 2 + 12 * len(entries) + 4
    extra_offset = ifd_offset + ifd_size
    bps_offset = extra_offset            # 3 SHORTs
    xres_offset = bps_offset + 6         # RATIONAL
    yres_offset = xres_offset + 8        # RATIONAL
    data_offset = yres_offset + 8

    out = bytearray(b"II*\x00" + struct.pack("<I", ifd_offset))
    out += struct.pack("<H", len(entries))
    for tag, typ, count, value in entries:
        if tag == 258:
            value = bps_offset
        elif tag == 273:
            value = data_offset
        elif tag == 282:
            value = xres_offset
        elif tag == 283:
            value = yres_offset
        if typ == 3 and count == 1:
            out += struct.pack("<HHIHH", tag, typ, count, value, 0)
        else:
            out += struct.pack("<HHII", tag, typ, count, value)
    out += struct.pack("<I", 0)
    out += struct.pack("<HHH", 8, 8, 8)
    out += struct.pack("<II", 72, 1) + struct.pack("<II", 72, 1)
    out += pixels
    with open(path, "wb") as f:
        f.write(out)


# ── Sidecars ────────────────────────────────────────────────────────────────

def sidecar(params, masks=None, pipeline=None):
    # Sidecars written by the app always carry these keys. Without them the
    # loader's backward-compatibility rules switch denoise and capture
    # sharpen on, which is not what these cases mean to test.
    params = {"denoise_enabled": False, "sharpen_enabled": False, **params}
    root = {
        "version": 1,
        "history": {
            "current": 0,
            "entries": [{"control": "golden", "params": params,
                         "masks": masks or []}],
        },
        "snapshots": [],
    }
    if pipeline:
        root["pipeline"] = pipeline
    return root


SC_DISPLAY = sidecar({
    "ev": 0.3, "contrast": 0.25, "soft_contrast": 0.2, "tonal_shift": 0.1,
    "lift_whites": 0.3, "deepen_blacks": 0.3,
    "clarity": 0.3, "clarity_radius": 40.0,
    "structure": {"global": 0.3, "shadows": 0.0, "darks": 0.1, "lights": 0.0,
                  "highlights": -0.1, "radius": 8.0},
    "fine_details": {"global": 0.3, "shadows": 0.0, "darks": 0.0,
                     "lights": 0.1, "highlights": 0.0},
    "local_contrast": {"global": 0.25, "shadows": 0.1, "darks": 0.0,
                       "lights": 0.0, "highlights": 0.0},
    "wavelet_cbdl": [0.2, 0.1, 0.0, -0.1, 0.0],
    "parametric": [0.1, -0.1, 0.05, 0.0],
    "film_grain": {"enabled": True, "amount": 0.4, "size": 0.0008,
                   "clumpiness": 0.3, "tonal_bias": 0.2, "seed": 7},
    "crop": {"left": 0.05, "top": 0.1, "right": 0.9, "bottom": 0.95},
    "geometry": {"rotation": 2.0, "perspective_v": 10.0,
                 "perspective_h": 0.0},
})

SC_UPSTREAM = sidecar({
    "filter_name": "custom", "filter_weights": [1.5, 1.0, 0.4],
    "filter_strength": 1.5, "channel_brightness": [0.3, 0.0, -0.3],
    "gain_ceiling": 1.5, "chroma_denoise": 1.0,
    "denoise_enabled": True, "denoise_strength": 1.2,
    "denoise_edge_aware": False,
    "sharpen_enabled": True, "sharpen_sigma": 1.2, "sharpen_iterations": 8,
    "pixel_sharpen_enabled": True, "pixel_sharpen_amount": 0.2,
    "dehaze_strength": 0.4, "dehaze_distance": 0.5,
    "adaptive_denoise": {"enabled": True, "smooth_denoise": 0.8,
                         "shadow_denoise": 0.5, "shadow_threshold": 0.2,
                         "detail_protect": 1.0, "structure_radius": 2.0,
                         "detail_threshold": 3.0},
})

SC_SHAKE = sidecar({"shake_enabled": True, "shake_strength": 0.7,
                    "shake_grain": 0.2})

SC_MASKS = sidecar({"contrast": 0.1}, masks=[
    {"name": "sky", "enabled": True, "inverted": False, "combine": "union",
     "shapes": [{"type": "linear", "x0": 0.5, "y0": 0.0, "x1": 0.5,
                 "y1": 0.4, "feather": 0.5}],
     "adjustments": {"ev_offset": -0.7, "contrast": 0.3, "clarity": 0.2,
                     "split_tone": {
                         "global": {"hue": 210.0, "saturation": 0.3},
                         "shadows": {"hue": 0.0, "saturation": 0.0},
                         "darks": {"hue": 0.0, "saturation": 0.0},
                         "lights": {"hue": 0.0, "saturation": 0.0},
                         "highlights": {"hue": 0.0, "saturation": 0.0}}},
     "blur": 0.0, "feathering": 0.0},
    {"name": "spot", "enabled": True, "inverted": True, "combine": "union",
     "shapes": [{"type": "radial", "cx": 0.5, "cy": 0.6, "radius": 0.3,
                 "feather": 0.4}],
     "adjustments": {"ev_offset": -0.5, "deepen_blacks": 0.5},
     "blur": 0.0, "feathering": 0.0},
    {"name": "lum", "enabled": True, "inverted": False, "combine": "union",
     "shapes": [{"type": "luminance_selection", "sample_x": 0.3,
                 "sample_y": 0.3, "target": 0.5, "range_ev": 1.0,
                 "feather_ev": 0.5}],
     "adjustments": {"lift_whites": 0.6},
     "blur": 0.0, "feathering": 0.0},
])

SC_BRUSH = sidecar({}, masks=[
    {"name": "brush", "enabled": True, "inverted": False,
     "shapes": [{"type": "brush", "strokes": [0, 1], "combine": "union",
                 "inverted": False},
                {"type": "linear", "x0": 0.5, "y0": 0.8, "x1": 0.5, "y1": 0.2,
                 "feather": 0.5, "combine": "intersect", "inverted": False}],
     "adjustments": {"ev_offset": -1.0}, "blur": 0.0, "feathering": 0.0}])
SC_BRUSH["strokes"] = [
    {"size": 0.12, "softness": 0.7, "strength": 0.8, "erase": False,
     "points": "0.2,0.4 0.5,0.3 0.9,0.5"},
    {"size": 0.05, "softness": 0.3, "strength": 1.0, "erase": True,
     "points": "0.5,0.1 0.5,0.9"}]

ZONES = {"groups": [0.3, 0.0, -0.4, 0.0],
         "fine": [0, 0, 0, 0.4, 0, 0, 0, 0, 0, 0, -0.3]}
SC_ZONES = sidecar({"zones": ZONES})
SC_ZONES_MASK = sidecar({"zones": ZONES}, masks=[
    {"name": "sky", "enabled": True, "inverted": False,
     "shapes": [{"type": "linear", "x0": 0.5, "y0": 0.0, "x1": 0.5,
                 "y1": 0.6, "feather": 0.5}],
     "adjustments": {"zones": {
         "groups": [0, 0, -0.8, -0.5],
         "fine": [0, 0, 0, 0, 0, -0.3, 0, 0, 0, 0, 0]}},
     "blur": 0.0, "feathering": 0.0}])

SC_FILTER = sidecar({"filter_name": "custom",
                    "filter_weights": [1.5, 1.0, 0.4]})

SC_PIPELINE = sidecar({"contrast": 0.2},
                      pipeline={"fusion": "amaze-native", "preset": "tri-x"})


# ── Cases ───────────────────────────────────────────────────────────────────
# name: (input, output, args, sidecar, baseline)
#   input:    "raw" | "tif"
#   output:   "dng" | "jpg"
#   sidecar:  None (run with --no-sidecar) or a sidecar dict
#   baseline: case the effect check compares against; default is
#             "<input>_<output>_default"

def build_cases():
    c = {}

    def add(name, inp, out, args=(), sc=None, base=None):
        c[name] = (inp, out, list(args), sc, base)

    # RAW → DNG: upstream options (the DNG is linear; no display chain)
    add("raw_dng_default", "raw", "dng")
    add("raw_dng_filter_red", "raw", "dng", ["--filter", "red"])
    add("raw_dng_filter_ir", "raw", "dng", ["--filter", "ir"])
    add("raw_dng_weights", "raw", "dng", ["--weights", "1.4,1.0,0.5"])
    add("raw_dng_brightness", "raw", "dng", ["--brightness", "0.5,0,-0.5"])
    add("raw_dng_hue_mix", "raw", "dng",
        ["--hue-mix", "blue=-2,aqua=-1,green=1,orange=0.5"])
    add("raw_dng_wb_daylight", "raw", "dng", ["--wb", "daylight"])
    add("raw_dng_wb_none", "raw", "dng", ["--wb", "none"])
    add("raw_dng_wb_mul", "raw", "dng", ["--wb-multipliers", "2.0,1.0,1.5,1.0"])
    # The sample's camera WB has green as the smallest multiplier, so min and
    # green normalisation coincide; use multipliers where they differ.
    add("raw_dng_wb_mul_low_red", "raw", "dng",
        ["--wb-multipliers", "0.8,1.0,1.5,1.0"])
    add("raw_dng_norm_green", "raw", "dng",
        ["--wb-multipliers", "0.8,1.0,1.5,1.0", "--normalise-method", "green"],
        base="raw_dng_wb_mul_low_red")
    # Noise profile: the bundled darktable database (third_party/darktable),
    # pinned by run_case clearing $DARKTABLE_NOISEPROFILES.
    add("raw_dng_noise_profile", "raw", "dng", ["--noise-profile"])
    add("raw_dng_noise_eq_full", "raw", "dng",
        ["--noise-profile", "--noise-eq", "1"], base="raw_dng_noise_profile")
    add("raw_dng_denoise", "raw", "dng", ["--denoise"])
    # Strength 1 and 2 give identical output on the sample (BayesShrink
    # already zeroes every detail band at 1), so test a lower strength.
    add("tif_dng_denoise_light", "tif", "dng", ["--denoise", "0.5"],
        base="tif_dng_denoise")
    add("raw_dng_denoise_no_edge", "raw", "dng",
        ["--denoise", "--no-denoise-edge-aware"], base="raw_dng_denoise")
    # Denoise with the profile's noise level (noise EQ off, so that denoise is
    # the only step that can differ).
    add("raw_dng_denoise_noise_profile", "raw", "dng",
        ["--denoise", "--noise-profile", "--noise-eq", "0"],
        base="raw_dng_denoise")
    add("raw_dng_capture_sharpen", "raw", "dng", ["--capture-sharpen", "1.0"])
    add("raw_dng_capture_sharpen_auto", "raw", "dng",
        ["--capture-sharpen", "auto"])
    add("raw_dng_pixel_sharpen_off", "raw", "dng", ["--pixel-sharpen", "0"])
    add("raw_dng_pixel_sharpen_max", "raw", "dng", ["--pixel-sharpen", "0.4"])
    add("raw_dng_dehaze", "raw", "dng", ["--dehaze", "0.6"])
    add("raw_dng_dehaze_distance", "raw", "dng",
        ["--dehaze", "0.6", "--dehaze-distance", "0.8"], base="raw_dng_dehaze")
    add("raw_dng_rotate", "raw", "dng", ["--rotate", "3"])
    add("raw_dng_perspective", "raw", "dng",
        ["--perspective-v", "20", "--perspective-h", "-10"])
    add("raw_dng_lens", "raw", "dng", ["--lens-correction"])
    add("raw_dng_no_ca", "raw", "dng", ["--no-ca-correction"])
    add("raw_dng_clip_scale", "raw", "dng", ["--clip", "scale"])
    add("raw_dng_bits8", "raw", "dng", ["--output-bits", "8"])
    add("raw_dng_baseline_exposure", "raw", "dng", ["-E", "1.0"])
    for mode in ("amaze-native", "bilinear", "libraw", "native"):
        add("raw_dng_fusion_" + mode.replace("-", "_"), "raw", "dng",
            ["--fusion", mode])
    add("raw_dng_native_filter_red", "raw", "dng",
        ["--fusion", "native", "--filter", "red"], base="raw_dng_fusion_native")
    add("raw_dng_native_denoise", "raw", "dng",
        ["--fusion", "native", "--denoise"], base="raw_dng_fusion_native")
    add("raw_dng_native_denoise_noise_profile", "raw", "dng",
        ["--fusion", "native", "--denoise", "--noise-profile", "--noise-eq", "0"],
        base="raw_dng_native_denoise")

    # RAW → JPEG: display options
    add("raw_jpg_default", "raw", "jpg")
    add("raw_jpg_quality", "raw", "jpg", ["--quality", "70"])
    add("raw_jpg_exposure", "raw", "jpg", ["--exposure", "0.7"])
    add("raw_jpg_no_auto_exposure", "raw", "jpg", ["--no-auto-exposure"])
    for p in ("flat", "tri-x", "kenna", "cyanotype", "platinum-palladium"):
        add("raw_jpg_preset_" + p.replace("-", "_"), "raw", "jpg",
            ["--preset", p])
    add("raw_jpg_contrast", "raw", "jpg", ["--contrast", "0.4"])
    add("raw_jpg_soft_contrast", "raw", "jpg", ["--soft-contrast", "0.4"])
    add("raw_jpg_tonal_shift", "raw", "jpg", ["--tonal-shift", "0.3"])
    add("raw_jpg_lift_whites", "raw", "jpg", ["--lift-whites", "0.5"])
    add("raw_jpg_deepen_blacks", "raw", "jpg", ["--deepen-blacks", "0.5"])
    add("raw_jpg_zones_group", "raw", "jpg", ["--zones", "shadows=0.5"])
    add("raw_jpg_zones", "raw", "jpg",
        ["--zones", "shadows=-0.2,lights=0.4,VII=-0.5"])
    # Asks for more than there is room for: V and VI are held back
    add("raw_jpg_zones_held", "raw", "jpg", ["--zones", "V=1,VI=-1,0=0.5"])
    add("raw_jpg_clarity", "raw", "jpg", ["--clarity", "0.5"])
    add("raw_jpg_clarity_radius", "raw", "jpg",
        ["--clarity", "0.5", "--clarity-radius", "30"], base="raw_jpg_clarity")
    add("raw_jpg_fine_details", "raw", "jpg", ["--fine-details", "0.5"])
    add("raw_jpg_local_contrast", "raw", "jpg", ["--local-contrast", "0.5"])
    add("raw_jpg_structure", "raw", "jpg", ["--structure", "0.5"])
    add("raw_jpg_structure_radius", "raw", "jpg",
        ["--structure", "0.5", "--structure-radius", "18"],
        base="raw_jpg_structure")
    add("raw_jpg_grain", "raw", "jpg", ["--grain", "0.5"])
    add("raw_jpg_grain_params", "raw", "jpg",
        ["--grain", "0.5", "--grain-size", "1.5", "--grain-clumpiness", "0.6",
         "--grain-tonal-bias", "0.5", "--grain-seed", "42"],
        base="raw_jpg_grain")
    add("raw_jpg_filter_red", "raw", "jpg", ["--filter", "red"])

    # Sidecars (RAW)
    add("raw_jpg_sc_display", "raw", "jpg", sc=SC_DISPLAY)
    add("raw_dng_sc_display", "raw", "dng", sc=SC_DISPLAY)
    add("raw_dng_sc_upstream", "raw", "dng", sc=SC_UPSTREAM)
    add("raw_jpg_sc_masks", "raw", "jpg", sc=SC_MASKS)
    add("raw_jpg_sc_brush", "raw", "jpg", sc=SC_BRUSH)
    add("raw_jpg_sc_pipeline", "raw", "jpg", sc=SC_PIPELINE)
    add("raw_jpg_sc_cli_override", "raw", "jpg", ["--contrast", "0.8"],
        sc=SC_DISPLAY, base="raw_jpg_sc_display")
    add("raw_dng_sc_filter", "raw", "dng", sc=SC_FILTER)
    add("raw_dng_sc_cli_override", "raw", "dng", ["--filter", "red"],
        sc=SC_FILTER, base="raw_dng_sc_filter")
    # Hue mixer combined with a filter and the ceiling, from the sidecar
    add("raw_dng_sc_hue_mix", "raw", "dng", sc=sidecar({
        "filter_name": "yellow", "filter_weights": [1.2, 1.0, 0.6],
        "gain_ceiling": 1.3,
        "hue_mix": [0.5, 0.0, 0.0, 1.0, 0.0, -1.5, 0.0, 0.0]}),
        base="raw_dng_default")

    # Zones tool, globally and on top of that in a mask
    add("raw_jpg_sc_zones", "raw", "jpg", sc=SC_ZONES)
    add("raw_jpg_sc_zones_mask", "raw", "jpg", sc=SC_ZONES_MASK,
        base="raw_jpg_sc_zones")

    # TIFF input: small, so slow algorithms are affordable here
    add("tif_dng_default", "tif", "dng")
    add("tif_jpg_default", "tif", "jpg")
    add("tif_dng_filter_red", "tif", "dng", ["--filter", "red"])
    add("tif_dng_denoise", "tif", "dng", ["--denoise"])
    add("tif_dng_denoise_nlm", "tif", "dng",
        ["--denoise", "--denoise-mode", "nlm"], base="tif_dng_denoise")
    add("tif_dng_denoise_bm3d", "tif", "dng",
        ["--denoise", "--denoise-mode", "bm3d"], base="tif_dng_denoise")
    add("tif_dng_denoise_sigma", "tif", "dng",
        ["--denoise", "--denoise-sigma", "0.05"], base="tif_dng_denoise")
    add("tif_dng_capture_sharpen", "tif", "dng", ["--capture-sharpen", "1.0"])
    add("tif_dng_pixel_sharpen_off", "tif", "dng", ["--pixel-sharpen", "0"])
    add("tif_dng_dehaze", "tif", "dng", ["--dehaze", "0.6"])
    add("tif_dng_rotate", "tif", "dng", ["--rotate", "5"])
    add("tif_jpg_contrast", "tif", "jpg", ["--contrast", "0.5"])
    add("tif_jpg_grain", "tif", "jpg", ["--grain", "0.6"])
    add("tif_jpg_sc_display", "tif", "jpg", sc=SC_DISPLAY)
    add("tif_dng_sc_upstream", "tif", "dng", sc=SC_UPSTREAM)
    add("tif_jpg_sc_upstream", "tif", "jpg", sc=SC_UPSTREAM)
    add("tif_jpg_sc_masks", "tif", "jpg", sc=SC_MASKS)

    # ── Camera shake: needs a photo that has some ──
    add("shaken_dng_default", "shaken", "dng")
    add("shaken_dng_removal", "shaken", "dng", ["--shake-removal"])
    add("shaken_dng_removal_half", "shaken", "dng", ["--shake-removal", "0.5"],
        base="shaken_dng_removal")
    add("shaken_dng_removal_grain", "shaken", "dng",
        ["--shake-removal", "--shake-grain", "1"], base="shaken_dng_removal")
    add("shaken_dng_sc_shake", "shaken", "dng", sc=SC_SHAKE)
    return c


# ── Runner ──────────────────────────────────────────────────────────────────

def run_case(name, case, binary, inputs, workdir):
    inp, out, args, sc, _ = case
    case_dir = os.path.join(workdir, name)
    os.makedirs(case_dir)
    src = inputs[inp]
    link = os.path.join(case_dir, "input" + os.path.splitext(src)[1])
    os.symlink(src, link)
    out_path = os.path.join(case_dir, "out." + out)
    cmd = [binary, "--no-gui", "-q", "-o", out_path]
    if out == "jpg":
        cmd.append("--jpeg")
    if sc is None:
        cmd.append("--no-sidecar")
    else:
        with open(link + ".json", "w") as f:
            json.dump(sc, f, indent=2)
    # Input first: some flags take an optional value (--noise-profile [path],
    # --denoise [strength]) and would swallow a trailing input path.
    cmd.insert(1, link)
    cmd += args
    t0 = time.monotonic()
    # The bundled noise profile database, not whatever the environment names.
    env = {k: v for k, v in os.environ.items()
           if k != "DARKTABLE_NOISEPROFILES"}
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0 or not os.path.exists(out_path):
        return name, None, elapsed, f"exit {proc.returncode}: {proc.stderr.strip()[-400:]}"
    with open(out_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    # Drop the output now: the work directory is often on a RAM-backed
    # tmpfs, and 79 outputs would hold ~2 GB until the end of the run.
    os.remove(out_path)
    return name, digest, elapsed, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--update", action="store_true",
                    help="re-record the golden hashes")
    ap.add_argument("--only", help="run only cases whose name contains this")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    cases = build_cases()
    selected = {n: c for n, c in cases.items()
                if not a.only or a.only in n}
    # Effect checks need each selected case's baseline too.
    for n, c in list(selected.items()):
        base = c[4] or f"{c[0]}_{c[1]}_default"
        if base != n:
            selected.setdefault(base, cases[base])

    goldens = {}
    if os.path.exists(GOLDEN_FILE):
        with open(GOLDEN_FILE) as f:
            goldens = json.load(f)

    binary = os.path.abspath(a.binary)
    results, errors, times = {}, {}, {}
    # A fixed work directory: default grain seeds from a hash of the input
    # path, so the path must not change between runs.
    work = os.path.join(tempfile.gettempdir(),
                        f"chiaroscuro-golden-{os.getuid()}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        tif = os.path.join(work, "test.tif")
        write_test_tiff(tif)
        inputs = {"raw": os.path.abspath(a.raw), "tif": tif}
        if any(c[0] == "shaken" for c in selected.values()):
            inputs["shaken"] = os.path.join(work, "shaken.tif")
            write_shaken_tiff(inputs["shaken"])
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
            futs = [ex.submit(run_case, n, c, binary, inputs, work)
                    for n, c in selected.items()]
            for fut in concurrent.futures.as_completed(futs):
                n, digest, elapsed, err = fut.result()
                times[n] = elapsed
                if err:
                    errors[n] = err
                else:
                    results[n] = digest
    finally:
        shutil.rmtree(work, ignore_errors=True)

    failures = [f"{n}: run failed: {e}" for n, e in sorted(errors.items())]

    # Effect check
    for n, (inp, out, _, _, base) in sorted(selected.items()):
        base = base or f"{inp}_{out}_default"
        if base == n or n not in results or base not in results:
            continue
        same = results[n] == results[base]
        if n in KNOWN_NO_EFFECT:
            if not same:
                failures.append(f"{n}: now differs from {base}; the known bug "
                                f"({KNOWN_NO_EFFECT[n]}) looks fixed, remove "
                                f"it from KNOWN_NO_EFFECT")
        elif same:
            failures.append(f"{n}: output identical to {base}; the option "
                            f"had no effect")

    if a.update:
        goldens = {n: d for n, d in goldens.items() if n in cases}
        goldens.update(results)
        with open(GOLDEN_FILE, "w") as f:
            json.dump(dict(sorted(goldens.items())), f, indent=2)
            f.write("\n")
        print(f"Recorded {len(results)} hashes in {GOLDEN_FILE}")
    else:
        for n, digest in sorted(results.items()):
            if n not in goldens:
                failures.append(f"{n}: no golden recorded (run with --update)")
            elif goldens[n] != digest:
                failures.append(f"{n}: output changed from golden")

    slowest = sorted(times.items(), key=lambda kv: -kv[1])[:5]
    print("slowest: " + ", ".join(f"{n} {t:.0f}s" for n, t in slowest))
    print(f"{len(results)} cases run, {len(failures)} problems")
    for f in failures:
        print("  FAIL " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
