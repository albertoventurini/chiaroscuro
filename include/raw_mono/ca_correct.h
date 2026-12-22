#ifndef RAW_MONO_CA_CORRECT_H
#define RAW_MONO_CA_CORRECT_H

// Automatic lateral chromatic aberration correction on Bayer data, before
// demosaic: a port of RawTherapee 5.11 CA_correct_RT (auto mode).  It
// measures the displacement of R and B against G in 128 px tiles, fits a
// smooth polynomial field over the frame, and resamples R and B onto the
// G grid.  See doc/TASK_AUTO_CA.md.

#include "raw_mono/pipeline.h"

namespace raw_mono {

struct CaCorrectParams {
    int  iterations = 2;            // upstream default
    bool avoid_colour_shift = true; // upstream default
};

// The fitted shift field of the last iteration.  params[c][dir][i*polyord+j]
// is the coefficient of vblock^i hblock^j for colour c (0 = R, 1 = B) and
// direction dir (0 = vertical, 1 = horizontal), in pixels.  Block (v, h)
// covers rows (v-1)*112-8 .. +128 and columns (h-1)*112-8 .. +128.
struct CaFit {
    bool valid = false;
    int polyord = 0;
    int vblsz = 0, hblsz = 0;
    double params[2][2][16] = {};
};

// Shift of R (c = 0) or B (c = 1) at a block, as the correction applies it
// (clamped to ±3.99 px): out[0] vertical, out[1] horizontal.
void ca_fit_shift(const CaFit& fit, int c, double vblock, double hblock,
                  double out[2]);

// The upstream algorithm on row pointers, data white-balanced in 0..65535.
// cfa holds 0 = R, 1 = G, 2 = B.  Returns false (data untouched apart from
// earlier iterations) when the detection pass finds too little structure.
bool ca_correct_rt(float** rawData, int W, int H, const unsigned int cfa[2][2],
                   int autoIterations, bool avoidColourshift, int border_crop,
                   CaFit* fitOut = nullptr);

// Correct a white-balanced Bayer buffer in place.  G samples are left
// bit-identical.  Returns false when nothing was corrected.
bool correct_lateral_ca(ProcessingBuffer& buf, const CaCorrectParams& p = {},
                        CaFit* fitOut = nullptr);

} // namespace raw_mono

#endif // RAW_MONO_CA_CORRECT_H
