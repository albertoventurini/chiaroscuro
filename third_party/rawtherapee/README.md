# RawTherapee reference sources (test only)

Unmodified files from RawTherapee **5.11**
(https://github.com/Beep6581/RawTherapee, tag `5.11`), GPL-3.0-or-later.
They are compiled only into `test_rcd_demosaic`, which checks that
Chiaroscuro's port (`src/rcd_demosaic.cpp`) is bit-identical to upstream.
They are never linked into the application.

| file | upstream path | sha256 |
|---|---|---|
| `rtengine/rcd_demosaic.cc` | `rtengine/rcd_demosaic.cc` | `b2247de93b2f97287664bc88f11a1f864d63b7e316d15a3b9d61b4b04566a272` |
| `rtengine/rt_math.h` | `rtengine/rt_math.h` | `88c382a75bcb5dcafb62f6a527c713b2368f0d61b86e811ce3b97504a704706e` |
| `rtengine/border_interpolate.cc` | lines 46–200 of `rtengine/demosaic_algos.cc` (sha256 `8f182d2f9fa7024ccd5fedae87029a3424dec6d691e764a51a864be567f31855`), i.e. `RawImageSource::border_interpolate` verbatim, with the file's licence header and a namespace wrapper | — |

Shims written for the test (not RawTherapee code): `rtengine/rawimagesource.h`,
`rtengine/StopWatch.h`, `rtgui/multilangmgr.h`. They provide just enough of
RawTherapee's types for the two upstream functions to compile.
