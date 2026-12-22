#ifndef RAW_MONO_GUIDED_FILTER_H
#define RAW_MONO_GUIDED_FILTER_H

namespace raw_mono {

// Edge-preserving guided filter (He et al. 2013).
// Smooths `input` while preserving edges present in `guide`.
// O(N) complexity via box filter decomposition.
//
// guide, input, output: w*h float arrays. output may alias input but not guide.
// radius: box filter radius (window = 2*radius+1).
// epsilon: regularisation (controls edge sensitivity on the guide's scale).
void guided_filter(const float* guide, const float* input, float* output,
                   int w, int h, int radius, float epsilon);

// Mean over a (2r+1)² window, edges mirrored.  tmp: w*h scratch; dst may
// alias src.
void box_mean(const float* src, float* dst, float* tmp, int w, int h, int radius);

} // namespace raw_mono

#endif // RAW_MONO_GUIDED_FILTER_H
