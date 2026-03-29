#pragma once

#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/geometry.h"
#include "preview_state.h"

namespace raw_mono {

// Fixed padding (pixels in source image space) for spatial filter context.
// Modest value: minor border artifacts during interactive drag are acceptable
// since full recalculation on slider release produces the exact result.
static constexpr int VIEWPORT_PAD = 48;

struct ViewportRegion {
    int x0, y0;              // top-left in filtered_scene (sensor-space) pixels
    int src_w, src_h;        // source region size in full-res pixels (incl. padding)
    int pad_left, pad_top;   // actual padding on each side (may be < requested if at edge)
    int pad_right, pad_bottom;
    int out_w, out_h;        // output dimensions after downsampling
    // Display-space visible rect (excluding padding) -- for UV computation:
    float disp_x0, disp_y0, disp_w, disp_h;
};

// Check if two viewport regions have the same extraction geometry
// (same source rect and output dimensions — i.e., can reuse the cached extraction).
inline bool viewport_region_same_geometry(const ViewportRegion& a, const ViewportRegion& b)
{
    return a.x0 == b.x0 && a.y0 == b.y0
        && a.src_w == b.src_w && a.src_h == b.src_h
        && a.out_w == b.out_w && a.out_h == b.out_h;
}

// Compute the viewport region for interactive preview processing.
// Returns the visible image rect (in sensor-space pixels) with padding,
// and the output dimensions after downsampling to display resolution.
ViewportRegion compute_viewport_region(const ViewState& view, int img_w, int img_h);

// Extract the viewport region from the scene and downsample to output dimensions.
MonoImage extract_viewport_region(const MonoImage& scene, const ViewportRegion& vr);

// Remove padding from processed viewport region, returning only the visible portion.
MonoImage trim_viewport_padding(const MonoImage& processed, const ViewportRegion& vr);

// Apply bilinear geometry warp to a viewport-resolution image, using
// full-image UV mapping.  The viewport region covers source pixels
// [vr.x0, vr.x0+vr.src_w) × [vr.y0, vr.y0+vr.src_h) of an image
// with dimensions full_w × full_h.  The homography is built for the
// full image so that rotation/perspective are spatially correct.
void apply_geometry_viewport(MonoImage& img, const ViewportRegion& vr,
                             int full_w, int full_h,
                             const GeometryParams& params);

} // namespace raw_mono
