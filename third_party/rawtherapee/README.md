# RawTherapee reference sources (test only)

Unmodified files from RawTherapee **5.11**
(https://github.com/Beep6581/RawTherapee, tag `5.11`), GPL-3.0-or-later.
They are compiled only into the tests that check Chiaroscuro's ports are
bit-identical to upstream: `test_rcd_demosaic` (`src/rcd_demosaic.cpp`)
and `test_ca_correct` (`src/ca_correct.cpp`, generated from
`CA_correct_RT.cc` by `scripts/ca_port/make_port.py`). They are never
linked into the application.

| file | upstream path | sha256 |
|---|---|---|
| `rtengine/rcd_demosaic.cc` | `rtengine/rcd_demosaic.cc` | `b2247de93b2f97287664bc88f11a1f864d63b7e316d15a3b9d61b4b04566a272` |
| `rtengine/rt_math.h` | `rtengine/rt_math.h` | `88c382a75bcb5dcafb62f6a527c713b2368f0d61b86e811ce3b97504a704706e` |
| `rtengine/CA_correct_RT.cc` | `rtengine/CA_correct_RT.cc` | `7127700caa34f19304ba66d385b8b4fc5393df9cba21e12ec8464d14ab00185b` |
| `rtengine/gauss.cc` | `rtengine/gauss.cc` | `1b1e0d40fdf411e6a5768fa5b0fc6b989eb4bc9c86b3c26c160dbc9c0820b689` |
| `rtengine/gauss.h` | `rtengine/gauss.h` | `21c795d771c8efa18619f6de0e44b9fa4cb35cfd2fceeab1ab5f502d1cd60c80` |
| `rtengine/median.h` | `rtengine/median.h` | `d25a22370e04913cbe99b4aee265780408ae7b476d2e7903546b987f727cbd63` |
| `rtengine/boxblur.h` | `rtengine/boxblur.h` | `7e8b3a0cc1d2b2669438bf913e4147e32e461ddc5b93a8f35c3abcc0cdeb9566` |
| `rtengine/opthelper.h` | `rtengine/opthelper.h` | `4dcbe8df5759ae0dfc5464383571de4c17345ffde9c0b9272cdc18825b1b08a7` |
| `rtengine/border_interpolate.cc` | lines 46–200 of `rtengine/demosaic_algos.cc` (sha256 `8f182d2f9fa7024ccd5fedae87029a3424dec6d691e764a51a864be567f31855`), i.e. `RawImageSource::border_interpolate` verbatim, with the file's licence header and a namespace wrapper | — |

Shims written for the tests (not RawTherapee code): `rtengine/rawimagesource.h`
(also standing in for `array2D.h`), `rtengine/rtengine.h`,
`rtengine/StopWatch.h`, `rtgui/multilangmgr.h`, and the wrapper
`rtengine/ca_reference.cc`, which compiles `CA_correct_RT.cc` and
`gauss.cc` on their scalar (non-SSE) path. They provide just enough of
RawTherapee's types for the upstream functions to compile.
