#ifndef RAW_MONO_GEOMETRY_H
#define RAW_MONO_GEOMETRY_H

#include "raw_mono/progress.h"
#include "raw_mono/bayer_to_mono.h"

namespace raw_mono {

struct CropRect;  // forward-declare; defined in display_processing.h

struct GeometryParams {
    float rotation     = 0.0f;  // degrees, range [-45, +45]
    float perspective_v = 0.0f;  // vertical keystone, range [-100, +100]
    float perspective_h = 0.0f;  // horizontal keystone, range [-100, +100]

    bool is_identity() const {
        return rotation == 0.0f && perspective_v == 0.0f && perspective_h == 0.0f;
    }

    bool operator==(const GeometryParams& o) const {
        return rotation == o.rotation
            && perspective_v == o.perspective_v
            && perspective_h == o.perspective_h;
    }
    bool operator!=(const GeometryParams& o) const { return !(*this == o); }
};

// Build the inverse homography matrix from GeometryParams.
// The matrix maps output normalised UV [0,1] → source normalised UV [0,1].
// width/height are needed for aspect ratio correction (rotation must be
// circular in pixel space, not elliptical in UV space).
void build_inverse_homography(const GeometryParams& params,
                              int width, int height,
                              float out_mat[3][3]);

// The same for an image that already has geometry `from` and should get `to`
// instead.  The parts `from` moved out of the frame are lost.
void build_relative_inverse_homography(const GeometryParams& from,
                                       const GeometryParams& to,
                                       int width, int height,
                                       float out_mat[3][3]);

enum class WarpQuality { lanczos, bilinear };

// Reads single pixels of a mono image as apply_geometry() (or, with bilinear,
// apply_geometry_bilinear()) would output them, for callers that need only
// some of them.  Keeps a pointer to the data.
class WarpSampler {
public:
    WarpSampler(const float* data, int width, int height,
                const GeometryParams& params,
                WarpQuality quality = WarpQuality::lanczos);
    float at(int x, int y) const
    {
        return identity_ ? data_[static_cast<size_t>(y) * w_ + x] : warped(x, y);
    }

private:
    float warped(int x, int y) const;
    const float* data_;
    int w_, h_;
    bool identity_;
    WarpQuality quality_;
    float inv_[3][3] = {};
};

// Apply geometry transform to a mono image in-place (CPU, Lanczos-3).
// No-op if params.is_identity().
void apply_geometry(MonoImage& mono, const GeometryParams& params,
                    const Progress& progress = {});

// Apply geometry transform to a mono image in-place (CPU, bilinear).
// Faster than Lanczos-3; suitable for interactive preview during drag.
// No-op if params.is_identity().
void apply_geometry_bilinear(MonoImage& mono, const GeometryParams& params);

// Apply geometry transform to an RGB image in-place (CPU, Lanczos-3).
// No-op if params.is_identity().
void apply_geometry(DemosaicRgbImage& rgb, const GeometryParams& params);

// Compute the largest axis-aligned rectangle inscribed in the transformed
// image (handles rotation + perspective).  Returns normalised [0,1] crop
// coordinates that avoid all black borders.
CropRect auto_inscribed_crop(int width, int height,
                             const GeometryParams& params);

} // namespace raw_mono

#endif // RAW_MONO_GEOMETRY_H
