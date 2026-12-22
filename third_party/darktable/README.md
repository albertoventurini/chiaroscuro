# darktable noise profile database

Unmodified file from darktable **5.8.0**
(https://github.com/darktable-org/darktable, tag `release-5.8.0`),
GPL-3.0-or-later.

| file | upstream path | sha256 |
|---|---|---|
| `noiseprofiles.json` | `data/noiseprofiles.json` | `58fa4cb6f66826c5c33fbaf0f1c81df357759fe4881c01748f1910e583a5ce04` |

Copyright (C) darktable developers. darktable is free software: you can
redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. The data file carries no
separate licence; at that tag the only licence files in darktable's tree are
the top-level `LICENSE` (GPL-3) and ones for unrelated vendored code.

Per-camera Poisson-Gaussian noise coefficients (variance = a·x + b per R/G/B,
by ISO), used by `--noise-profile`: channel noise equalisation and
noise-aware denoise. `src/noise_profile.cpp` reads this copy, installed to
`<prefix>/share/chiaroscuro/noiseprofiles.json` or from the source tree, unless
`$DARKTABLE_NOISEPROFILES` points elsewhere. A system darktable is not
consulted, so results don't change with whatever darktable is installed.

To update: download `data/noiseprofiles.json` from a newer darktable release
tag, replace the file, update the version, tag and sha256 above, and re-record
the golden exports if their hashes change.
