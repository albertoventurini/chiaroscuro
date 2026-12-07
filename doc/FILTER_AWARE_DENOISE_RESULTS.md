# Filter-aware cross-channel denoise: results

Tuning set (12): IMG_0277, IMG_0309, IMG_0934, IMG_0935, IMG_0936, P1310272, P1310287, P1310292, P3150359, P5250643, synth_deadleaves, synth_zoneplate  
Held-out set (9): ADG_RPUsubmit_compressed_L1006373, B13A0734, DSC01542, DSC_0752, EOS_6D_RAW, IMGP4424, PANA2373_4x3, _DSC0009, lossless_compressed_14_bit

PSNR (dB) of mono w·RGB vs truth, held-out, full frame. Paired differences: mean [95 % CI] verdict wins/n; verdict needs the whole CI beyond ±0.2 dB.

## noise=none, weighting=rec709

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 45.02 | -0.00 [-0.00, +0.00] tie 2/9 | -0.00 [-0.00, +0.00] tie 0/9 | {} |
| nlm-mono | 45.02 | – | -0.00 [-0.00, +0.00] tie 6/9 | {'h': 0.6} |
| nlm-rgb | 45.02 | +0.00 [-0.00, +0.00] tie 3/9 | – | {'h': 0.6} |
| joint | 45.02 | +0.00 [-0.00, +0.00] tie 1/9 | -0.00 [-0.00, +0.00] tie 6/9 | {'h': 0.6, 'lam': 1.0} |
| gfit | 45.02 | +0.00 [-0.00, +0.00] tie 3/9 | -0.00 [-0.00, +0.00] tie 6/9 | {'hg': 0.6, 'gf_sigma': 2.0, 'gf_eps': 0.01, 'he': 0.6, 'lam': 1.0} |

## noise=none, weighting=red_strong

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 43.38 | -0.00 [-0.00, +0.00] tie 3/9 | -0.00 [-0.00, +0.00] tie 0/9 | {} |
| nlm-mono | 43.38 | – | -0.00 [-0.00, +0.00] tie 5/9 | {'h': 0.6} |
| nlm-rgb | 43.38 | +0.00 [-0.00, +0.00] tie 4/9 | – | {'h': 0.6} |
| joint | 43.38 | +0.00 [-0.00, +0.00] tie 1/9 | -0.00 [-0.00, +0.00] tie 5/9 | {'h': 0.6, 'lam': 1.0} |
| gfit | 43.38 | +0.00 [-0.00, +0.00] tie 4/9 | -0.00 [-0.00, +0.00] tie 6/9 | {'hg': 0.6, 'gf_sigma': 2.0, 'gf_eps': 0.01, 'he': 0.6, 'lam': 1.0} |

## noise=none, weighting=cfa

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 45.43 | -0.00 [-0.00, +0.00] tie 3/9 | -0.00 [-0.00, +0.00] tie 1/9 | {} |
| nlm-mono | 45.43 | – | -0.00 [-0.00, +0.00] tie 5/9 | {'h': 0.6} |
| nlm-rgb | 45.43 | +0.00 [-0.00, +0.00] tie 4/9 | – | {'h': 0.6} |
| joint | 45.43 | +0.00 [-0.00, +0.00] tie 1/9 | -0.00 [-0.00, +0.00] tie 5/9 | {'h': 0.6, 'lam': 1.0} |
| gfit | 45.43 | +0.00 [-0.00, +0.00] tie 4/9 | -0.00 [-0.00, +0.00] tie 5/9 | {'hg': 0.6, 'gf_sigma': 2.0, 'gf_eps': 0.01, 'he': 0.6, 'lam': 1.0} |

## noise=moderate, weighting=rec709

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 41.24 | -1.65 [-3.09, -0.21] worse 0/9 | -1.68 [-3.15, -0.22] worse 0/9 | {} |
| nlm-mono | 42.89 | – | -0.04 [-0.08, +0.01] tie 1/9 | {'h': 0.8} |
| nlm-rgb | 42.93 | +0.04 [-0.01, +0.08] tie 8/9 | – | {'h': 0.6} |
| joint | 42.88 | -0.02 [-0.06, +0.02] tie 5/9 | -0.05 [-0.09, -0.01] tie 0/9 | {'h': 0.6, 'lam': 0.25} |
| gfit | 43.00 | +0.11 [+0.00, +0.21] tie 8/9 | +0.07 [+0.00, +0.14] tie 5/9 | {'hg': 1.3, 'gf_sigma': 1.5, 'gf_eps': 0.03, 'he': 0.6, 'lam': 0.5} |

## noise=moderate, weighting=red_strong

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 39.93 | -1.59 [-2.88, -0.30] worse 1/9 | -1.63 [-2.97, -0.30] worse 0/9 | {} |
| nlm-mono | 41.52 | – | -0.04 [-0.11, +0.03] tie 3/9 | {'h': 0.8} |
| nlm-rgb | 41.56 | +0.04 [-0.03, +0.11] tie 6/9 | – | {'h': 0.6} |
| joint | 41.60 | +0.08 [+0.01, +0.15] tie 9/9 | +0.03 [-0.01, +0.08] tie 7/9 | {'h': 0.8, 'lam': 2.0} |
| gfit | 41.72 | +0.21 [+0.05, +0.36] tie 9/9 | +0.16 [+0.03, +0.29] tie 9/9 | {'hg': 1.0, 'gf_sigma': 4.0, 'gf_eps': 0.003, 'he': 0.8, 'lam': 0.5} |

## noise=moderate, weighting=cfa

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 41.55 | -1.68 [-3.15, -0.20] worse 0/9 | -1.75 [-3.26, -0.24] worse 0/9 | {} |
| nlm-mono | 43.22 | – | -0.07 [-0.13, -0.02] tie 0/9 | {'h': 0.6} |
| nlm-rgb | 43.30 | +0.07 [+0.02, +0.13] tie 9/9 | – | {'h': 0.6} |
| joint | 43.24 | +0.01 [+0.00, +0.03] tie 8/9 | -0.06 [-0.10, -0.02] tie 0/9 | {'h': 0.6, 'lam': 1.0} |
| gfit | 43.37 | +0.15 [+0.03, +0.26] tie 8/9 | +0.07 [-0.00, +0.15] tie 7/9 | {'hg': 1.3, 'gf_sigma': 1.5, 'gf_eps': 0.01, 'he': 0.6, 'lam': 0.5} |

## noise=high, weighting=rec709

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 35.44 | -4.17 [-6.79, -1.54] worse 0/9 | -4.19 [-6.86, -1.52] worse 0/9 | {} |
| nlm-mono | 39.61 | – | -0.02 [-0.13, +0.09] tie 3/9 | {'h': 0.6} |
| nlm-rgb | 39.63 | +0.02 [-0.09, +0.13] tie 6/9 | – | {'h': 0.6} |
| joint | 39.61 | +0.00 [+0.00, +0.00] tie 0/9 | -0.02 [-0.13, +0.09] tie 3/9 | {'h': 0.6, 'lam': 0.0} |
| gfit | 39.74 | +0.13 [-0.03, +0.28] tie 8/9 | +0.11 [+0.02, +0.19] tie 8/9 | {'hg': 1.3, 'gf_sigma': 2.0, 'gf_eps': 0.03, 'he': 0.6, 'lam': 0.5} |

## noise=high, weighting=red_strong

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 34.09 | -4.24 [-6.72, -1.77] worse 0/9 | -4.29 [-6.78, -1.81] worse 0/9 | {} |
| nlm-mono | 38.34 | – | -0.05 [-0.12, +0.02] tie 3/9 | {'h': 0.6} |
| nlm-rgb | 38.39 | +0.05 [-0.02, +0.12] tie 6/9 | – | {'h': 0.6} |
| joint | 38.56 | +0.22 [+0.08, +0.37] tie 8/9 | +0.17 [-0.01, +0.35] tie 7/9 | {'h': 0.6, 'lam': 2.0} |
| gfit | 38.79 | +0.45 [+0.28, +0.62] better 9/9 | +0.40 [+0.21, +0.59] better 9/9 | {'hg': 0.8, 'gf_sigma': 4.0, 'gf_eps': 0.003, 'he': 0.8, 'lam': 0.5} |

## noise=high, weighting=cfa

| method | mean PSNR | Δ vs nlm-mono | Δ vs nlm-rgb | params |
|---|---|---|---|---|
| rcd | 35.62 | -4.23 [-6.84, -1.62] worse 0/9 | -4.25 [-6.91, -1.59] worse 0/9 | {} |
| nlm-mono | 39.85 | – | -0.02 [-0.18, +0.14] tie 3/9 | {'h': 0.6} |
| nlm-rgb | 39.87 | +0.02 [-0.14, +0.18] tie 6/9 | – | {'h': 0.6} |
| joint | 39.87 | +0.02 [-0.00, +0.04] tie 6/9 | +0.00 [-0.14, +0.15] tie 4/9 | {'h': 0.6, 'lam': 0.5} |
| gfit | 40.01 | +0.16 [-0.01, +0.32] tie 9/9 | +0.14 [+0.04, +0.24] tie 7/9 | {'hg': 1.3, 'gf_sigma': 2.0, 'gf_eps': 0.03, 'he': 0.6, 'lam': 0.5} |

## Per-image ΔPSNR (best cross-channel − nlm-mono)

- none/rec709: ADG_RPUsubmit_compressed_L1006373: joint +0.00 / gfit -0.00; B13A0734: joint +0.00 / gfit -0.00; DSC01542: joint +0.00 / gfit -0.00; DSC_0752: joint +0.00 / gfit +0.00; EOS_6D_RAW: joint +0.00 / gfit -0.00; IMGP4424: joint +0.00 / gfit -0.00; PANA2373_4x3: joint +0.00 / gfit -0.00; _DSC0009: joint +0.00 / gfit +0.00; lossless_compressed_14_bit: joint +0.00 / gfit +0.00
- none/red_strong: ADG_RPUsubmit_compressed_L1006373: joint +0.00 / gfit -0.00; B13A0734: joint +0.00 / gfit +0.00; DSC01542: joint +0.00 / gfit -0.00; DSC_0752: joint +0.00 / gfit +0.00; EOS_6D_RAW: joint +0.00 / gfit -0.00; IMGP4424: joint +0.00 / gfit -0.00; PANA2373_4x3: joint +0.00 / gfit +0.00; _DSC0009: joint +0.00 / gfit -0.00; lossless_compressed_14_bit: joint +0.00 / gfit +0.00
- none/cfa: ADG_RPUsubmit_compressed_L1006373: joint +0.00 / gfit -0.00; B13A0734: joint +0.00 / gfit -0.00; DSC01542: joint +0.00 / gfit +0.00; DSC_0752: joint +0.00 / gfit +0.00; EOS_6D_RAW: joint +0.00 / gfit -0.00; IMGP4424: joint +0.00 / gfit -0.00; PANA2373_4x3: joint +0.00 / gfit +0.00; _DSC0009: joint +0.00 / gfit -0.00; lossless_compressed_14_bit: joint +0.00 / gfit +0.00
- moderate/rec709: ADG_RPUsubmit_compressed_L1006373: joint -0.00 / gfit -0.00; B13A0734: joint -0.04 / gfit +0.11; DSC01542: joint +0.00 / gfit +0.00; DSC_0752: joint +0.00 / gfit +0.18; EOS_6D_RAW: joint +0.07 / gfit +0.40; IMGP4424: joint +0.01 / gfit +0.03; PANA2373_4x3: joint -0.09 / gfit +0.02; _DSC0009: joint +0.00 / gfit +0.00; lossless_compressed_14_bit: joint -0.10 / gfit +0.20
- moderate/red_strong: ADG_RPUsubmit_compressed_L1006373: joint +0.01 / gfit +0.01; B13A0734: joint +0.23 / gfit +0.32; DSC01542: joint +0.02 / gfit +0.03; DSC_0752: joint +0.07 / gfit +0.50; EOS_6D_RAW: joint +0.24 / gfit +0.51; IMGP4424: joint +0.08 / gfit +0.10; PANA2373_4x3: joint +0.01 / gfit +0.17; _DSC0009: joint +0.00 / gfit +0.00; lossless_compressed_14_bit: joint +0.04 / gfit +0.24
- moderate/cfa: ADG_RPUsubmit_compressed_L1006373: joint +0.00 / gfit -0.00; B13A0734: joint +0.01 / gfit +0.15; DSC01542: joint +0.00 / gfit +0.00; DSC_0752: joint +0.01 / gfit +0.23; EOS_6D_RAW: joint +0.03 / gfit +0.38; IMGP4424: joint +0.02 / gfit +0.07; PANA2373_4x3: joint +0.01 / gfit +0.13; _DSC0009: joint -0.00 / gfit +0.00; lossless_compressed_14_bit: joint +0.04 / gfit +0.36
- high/rec709: ADG_RPUsubmit_compressed_L1006373: joint +0.00 / gfit -0.02; B13A0734: joint +0.00 / gfit +0.07; DSC01542: joint +0.00 / gfit +0.02; DSC_0752: joint +0.00 / gfit +0.04; EOS_6D_RAW: joint +0.00 / gfit +0.39; IMGP4424: joint +0.00 / gfit +0.02; PANA2373_4x3: joint +0.00 / gfit +0.05; _DSC0009: joint +0.00 / gfit +0.03; lossless_compressed_14_bit: joint +0.00 / gfit +0.56
- high/red_strong: ADG_RPUsubmit_compressed_L1006373: joint +0.05 / gfit +0.09; B13A0734: joint +0.58 / gfit +0.62; DSC01542: joint +0.12 / gfit +0.30; DSC_0752: joint +0.36 / gfit +0.55; EOS_6D_RAW: joint +0.27 / gfit +0.60; IMGP4424: joint +0.20 / gfit +0.41; PANA2373_4x3: joint +0.32 / gfit +0.68; _DSC0009: joint -0.04 / gfit +0.15; lossless_compressed_14_bit: joint +0.13 / gfit +0.65
- high/cfa: ADG_RPUsubmit_compressed_L1006373: joint +0.01 / gfit +0.01; B13A0734: joint +0.05 / gfit +0.12; DSC01542: joint +0.02 / gfit +0.05; DSC_0752: joint -0.01 / gfit +0.05; EOS_6D_RAW: joint +0.06 / gfit +0.51; IMGP4424: joint -0.02 / gfit +0.04; PANA2373_4x3: joint +0.02 / gfit +0.05; _DSC0009: joint -0.00 / gfit +0.04; lossless_compressed_14_bit: joint +0.06 / gfit +0.56

## Calibrated RCD noise transfer K (tuning set)

- none: [[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
- moderate: [[0.799 0.411 0.262]
 [0.411 0.77  0.453]
 [0.262 0.453 0.905]]
- high: [[0.659 0.363 0.235]
 [0.363 0.722 0.41 ]
 [0.235 0.41  0.748]]
