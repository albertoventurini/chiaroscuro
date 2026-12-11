// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>

namespace raw_mono {

// RCD (Ratio Corrected Demosaicing) by Luis Sanz Rodríguez — a port of
// RawTherapee 5.11's rtengine/rcd_demosaic.cc (tiled version by Ingo
// Weyrich), including RawTherapee's border_interpolate().  The port is
// required to be bit-identical to upstream; test/test_rcd_demosaic.cpp
// checks it against the unmodified upstream source.
//
// Same data conventions as RawTherapee:
//   raw       — W*H floats, row-major, CFA mosaic in RawTherapee's range
//               (nominally [0, 65535]; values are divided by 65536 and
//               clamped to [0, 1] internally, exactly as upstream).
//   cfarray   — colour at (row & 1, col & 1): 0 = R, 1 = G, 2 = B.
//   red/green/blue — W*H floats each (planar), same range as raw.
//   cancel    — optional; when set, remaining tiles are skipped and the
//               function returns false (outputs are then incomplete).
//
// Returns true on completion.
bool rcd_demosaic_core(const float* raw, int W, int H,
                       const unsigned cfarray[2][2],
                       float* red, float* green, float* blue,
                       const std::atomic<bool>* cancel = nullptr);

} // namespace raw_mono
