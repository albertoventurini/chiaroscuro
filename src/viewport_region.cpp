#include "viewport_region.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace raw_mono {

// Area-average downsample from src (src_w x src_h) to dst (dst_w x dst_h).
// Each output pixel is the average of the corresponding source rectangle.
static void downsample_area(const float* src, float* dst,
                            int src_w, int src_h, int dst_w, int dst_h)
{
    float sx = static_cast<float>(src_w) / dst_w;
    float sy = static_cast<float>(src_h) / dst_h;

    #pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dst_h; ++dy) {
        float y0f = dy * sy;
        float y1f = (dy + 1) * sy;
        int y0 = static_cast<int>(y0f);
        int y1 = std::min(static_cast<int>(std::ceil(y1f)), src_h);

        for (int dx = 0; dx < dst_w; ++dx) {
            float x0f = dx * sx;
            float x1f = (dx + 1) * sx;
            int x0 = static_cast<int>(x0f);
            int x1 = std::min(static_cast<int>(std::ceil(x1f)), src_w);

            float sum = 0.0f;
            float weight = 0.0f;

            for (int iy = y0; iy < y1; ++iy) {
                // Fractional weight for border pixels
                float wy = 1.0f;
                if (iy == y0) wy = 1.0f - (y0f - y0);
                if (iy == y1 - 1 && y1f < y1) wy = std::min(wy, y1f - (y1 - 1));

                for (int ix = x0; ix < x1; ++ix) {
                    float wx = 1.0f;
                    if (ix == x0) wx = 1.0f - (x0f - x0);
                    if (ix == x1 - 1 && x1f < x1) wx = std::min(wx, x1f - (x1 - 1));

                    float w = wx * wy;
                    sum += src[iy * src_w + ix] * w;
                    weight += w;
                }
            }

            dst[dy * dst_w + dx] = (weight > 0.0f) ? sum / weight : 0.0f;
        }
    }
}

ViewportRegion compute_viewport_region(const ViewState& view, int img_w, int img_h)
{
    ViewportRegion vr = {};

    // 1. Compute visible rect in display-space
    float half_vw = view.win_w * 0.5f / view.zoom;
    float half_vh = view.win_h * 0.5f / view.zoom;
    float vis_d_x0 = view.pan_x - half_vw;
    float vis_d_y0 = view.pan_y - half_vh;
    float vis_d_x1 = view.pan_x + half_vw;
    float vis_d_y1 = view.pan_y + half_vh;

    // Store display-space visible rect (pre-padding, pre-clamping to image)
    // for UV computation. Clamped to the display image bounds.
    float dw = static_cast<float>(view.display_w());
    float dh = static_cast<float>(view.display_h());
    vr.disp_x0 = std::max(vis_d_x0, 0.0f);
    vr.disp_y0 = std::max(vis_d_y0, 0.0f);
    float disp_x1 = std::min(vis_d_x1, dw);
    float disp_y1 = std::min(vis_d_y1, dh);
    vr.disp_w = disp_x1 - vr.disp_x0;
    vr.disp_h = disp_y1 - vr.disp_y0;

    // 2. Transform display-space visible rect corners to sensor-space
    //    (reverse EXIF orientation, same logic as screen_to_image_pixel)
    float corners_d[4][2] = {
        {vis_d_x0, vis_d_y0}, {vis_d_x1, vis_d_y0},
        {vis_d_x0, vis_d_y1}, {vis_d_x1, vis_d_y1}
    };
    float min_tx = 1e9f, min_ty = 1e9f, max_tx = -1e9f, max_ty = -1e9f;

    for (auto& c : corners_d) {
        float tx, ty;
        switch (view.orientation) {
        default:
        case 1: tx = c[0]; ty = c[1]; break;
        case 3: tx = img_w - c[0]; ty = img_h - c[1]; break;
        case 6: tx = c[1]; ty = img_h - c[0]; break;
        case 8: tx = img_w - c[1]; ty = c[0]; break;
        }
        min_tx = std::min(min_tx, tx);
        min_ty = std::min(min_ty, ty);
        max_tx = std::max(max_tx, tx);
        max_ty = std::max(max_ty, ty);
    }

    // Clamp to image bounds (visible region without padding)
    int vis_x0 = std::max(0, static_cast<int>(std::floor(min_tx)));
    int vis_y0 = std::max(0, static_cast<int>(std::floor(min_ty)));
    int vis_x1 = std::min(img_w, static_cast<int>(std::ceil(max_tx)));
    int vis_y1 = std::min(img_h, static_cast<int>(std::ceil(max_ty)));
    int vis_w = std::max(1, vis_x1 - vis_x0);
    int vis_h = std::max(1, vis_y1 - vis_y0);

    // 3. Add padding, clamp to image bounds, track actual padding per side
    int pad_x0 = std::min(VIEWPORT_PAD, vis_x0);
    int pad_y0 = std::min(VIEWPORT_PAD, vis_y0);
    int pad_x1 = std::min(VIEWPORT_PAD, img_w - vis_x1);
    int pad_y1 = std::min(VIEWPORT_PAD, img_h - vis_y1);

    vr.x0 = vis_x0 - pad_x0;
    vr.y0 = vis_y0 - pad_y0;
    vr.src_w = vis_w + pad_x0 + pad_x1;
    vr.src_h = vis_h + pad_y0 + pad_y1;
    vr.pad_left   = pad_x0;
    vr.pad_top    = pad_y0;
    vr.pad_right  = pad_x1;
    vr.pad_bottom = pad_y1;

    // 4. Compute output dimensions: downsample so the visible region
    //    (excluding padding) is at most viewport_px in each dimension.
    //    Padding is scaled proportionally.
    float scale = std::min(1.0f, std::min(
        static_cast<float>(view.win_w) / vis_w,
        static_cast<float>(view.win_h) / vis_h));

    vr.out_w = std::max(1, static_cast<int>(std::round(vr.src_w * scale)));
    vr.out_h = std::max(1, static_cast<int>(std::round(vr.src_h * scale)));

    return vr;
}

MonoImage extract_viewport_region(const MonoImage& scene, const ViewportRegion& vr)
{
    // Extract the source region
    int sw = vr.src_w;
    int sh = vr.src_h;
    bool need_downsample = (vr.out_w != sw || vr.out_h != sh);

    if (!need_downsample) {
        // No downsampling: just copy the region
        MonoImage result;
        result.width = sw;
        result.height = sh;
        result.white_level = scene.white_level;
        result.data.resize(static_cast<size_t>(sw) * sh);

        for (int y = 0; y < sh; ++y) {
            const float* src_row = scene.data.data()
                + static_cast<size_t>(vr.y0 + y) * scene.width + vr.x0;
            float* dst_row = result.data.data() + static_cast<size_t>(y) * sw;
            std::copy(src_row, src_row + sw, dst_row);
        }
        return result;
    }

    // Extract source region into temp buffer, then area-average downsample
    std::vector<float> src_buf(static_cast<size_t>(sw) * sh);
    for (int y = 0; y < sh; ++y) {
        const float* src_row = scene.data.data()
            + static_cast<size_t>(vr.y0 + y) * scene.width + vr.x0;
        float* dst_row = src_buf.data() + static_cast<size_t>(y) * sw;
        std::copy(src_row, src_row + sw, dst_row);
    }

    MonoImage result;
    result.width = vr.out_w;
    result.height = vr.out_h;
    result.white_level = scene.white_level;
    result.data.resize(static_cast<size_t>(vr.out_w) * vr.out_h);

    downsample_area(src_buf.data(), result.data.data(), sw, sh, vr.out_w, vr.out_h);

    return result;
}

MonoImage trim_viewport_padding(const MonoImage& processed, const ViewportRegion& vr)
{
    // Compute scaled padding in output-space pixels
    float scale_x = static_cast<float>(vr.out_w) / vr.src_w;
    float scale_y = static_cast<float>(vr.out_h) / vr.src_h;

    int trim_left   = static_cast<int>(std::round(vr.pad_left * scale_x));
    int trim_top    = static_cast<int>(std::round(vr.pad_top * scale_y));
    int trim_right  = static_cast<int>(std::round(vr.pad_right * scale_x));
    int trim_bottom = static_cast<int>(std::round(vr.pad_bottom * scale_y));

    int inner_w = std::max(1, processed.width - trim_left - trim_right);
    int inner_h = std::max(1, processed.height - trim_top - trim_bottom);

    MonoImage result;
    result.width = inner_w;
    result.height = inner_h;
    result.white_level = processed.white_level;
    result.data.resize(static_cast<size_t>(inner_w) * inner_h);

    for (int y = 0; y < inner_h; ++y) {
        const float* src_row = processed.data.data()
            + static_cast<size_t>(y + trim_top) * processed.width + trim_left;
        float* dst_row = result.data.data() + static_cast<size_t>(y) * inner_w;
        std::copy(src_row, src_row + inner_w, dst_row);
    }

    return result;
}

MonoImage extract_viewport_region(const MonoImage& scene, const ViewportRegion& vr,
                                  const GeometryParams& geometry)
{
    if (geometry.is_identity()) return extract_viewport_region(scene, vr);

    const int fw = scene.width, fh = scene.height;
    float inv[3][3];
    build_inverse_homography(geometry, fw, fh, inv);
    // Point of the output photo -> point of the source photo, in pixels
    auto to_source = [&](float x, float y, float& sx, float& sy) {
        const float cu = x / fw - 0.5f, cv = y / fh - 0.5f;
        const float d = inv[2][0] * cu + inv[2][1] * cv + inv[2][2];
        sx = ((inv[0][0] * cu + inv[0][1] * cv + inv[0][2]) / d + 0.5f) * fw;
        sy = ((inv[1][0] * cu + inv[1][1] * cv + inv[1][2]) / d + 0.5f) * fh;
    };

    MonoImage result;
    result.width = vr.out_w;
    result.height = vr.out_h;
    result.white_level = scene.white_level;
    result.data.assign(static_cast<size_t>(vr.out_w) * vr.out_h, 0.0f);

    // The part of the source under the viewport.  A homography keeps lines
    // straight, so the corners bound it.
    float lo_x = 1e9f, lo_y = 1e9f, hi_x = -1e9f, hi_y = -1e9f;
    for (int c = 0; c < 4; ++c) {
        float sx, sy;
        to_source(static_cast<float>(vr.x0 + (c & 1 ? vr.src_w : 0)),
                  static_cast<float>(vr.y0 + (c & 2 ? vr.src_h : 0)), sx, sy);
        lo_x = std::min(lo_x, sx); hi_x = std::max(hi_x, sx);
        lo_y = std::min(lo_y, sy); hi_y = std::max(hi_y, sy);
    }
    const float step_x = static_cast<float>(vr.src_w) / vr.out_w;
    const float step_y = static_cast<float>(vr.src_h) / vr.out_h;
    // One output pixel more on each side, for the interpolation
    const int x0 = std::max(0, static_cast<int>(std::floor(lo_x - step_x)));
    const int y0 = std::max(0, static_cast<int>(std::floor(lo_y - step_y)));
    const int x1 = std::min(fw, static_cast<int>(std::ceil(hi_x + step_x)));
    const int y1 = std::min(fh, static_cast<int>(std::ceil(hi_y + step_y)));
    if (x1 <= x0 || y1 <= y0) return result;   // only black border in view

    // Shrink it to the viewport's scale first, so the warp does not alias.
    ViewportRegion src = {};
    src.x0 = x0; src.y0 = y0;
    src.src_w = x1 - x0; src.src_h = y1 - y0;
    src.out_w = std::max(1, static_cast<int>(std::round(src.src_w / step_x)));
    src.out_h = std::max(1, static_cast<int>(std::round(src.src_h / step_y)));
    const MonoImage part = extract_viewport_region(scene, src);
    const int pw = part.width, ph = part.height;
    const float inv_step_x = static_cast<float>(pw) / src.src_w;
    const float inv_step_y = static_cast<float>(ph) / src.src_h;

    #pragma omp parallel for schedule(static)
    for (int oy = 0; oy < vr.out_h; ++oy) {
        for (int ox = 0; ox < vr.out_w; ++ox) {
            float sx, sy;
            to_source(vr.x0 + (ox + 0.5f) * step_x, vr.y0 + (oy + 0.5f) * step_y, sx, sy);
            if (sx < 0.0f || sx >= fw || sy < 0.0f || sy >= fh) continue;
            const float px = std::clamp((sx - x0) * inv_step_x - 0.5f, 0.0f, pw - 1.0f);
            const float py = std::clamp((sy - y0) * inv_step_y - 0.5f, 0.0f, ph - 1.0f);
            const int ix = static_cast<int>(px), iy = static_cast<int>(py);
            const float fx = px - ix, fy = py - iy;
            const float* r0 = part.data.data() + static_cast<size_t>(iy) * pw;
            const float* r1 = part.data.data() + static_cast<size_t>(std::min(iy + 1, ph - 1)) * pw;
            const int ix1 = std::min(ix + 1, pw - 1);
            result.data[static_cast<size_t>(oy) * vr.out_w + ox] =
                (1 - fy) * ((1 - fx) * r0[ix] + fx * r0[ix1])
                + fy * ((1 - fx) * r1[ix] + fx * r1[ix1]);
        }
    }
    return result;
}

} // namespace raw_mono
