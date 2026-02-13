#include "bm3d_group.h"
#include <cmath>

namespace raw_mono {
namespace bm3d_impl {

void Group3D::reset()
{
    patches[0].x = 0;
    patches[0].y = 0;
    patches[0].dist = 0;
    num = 1;
}

void Group3D::insert(int px, int py, float d, float max_dist)
{
    if (px == 0 && py == 0) return;  // skip self
    if (d > max_dist) return;

    // Binary search for insertion point (sorted by distance)
    int lo = 0, hi = num;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (patches[mid].dist <= d)
            lo = mid + 1;
        else
            hi = mid;
    }
    int idx = lo;
    if (idx >= MAX_PATCHES) return;
    if (num >= MAX_PATCHES) num--;

    // Shift patches right to make room
    for (int i = num; i > idx; i--)
        patches[i] = patches[i - 1];

    patches[idx].x = px;
    patches[idx].y = py;
    patches[idx].dist = d;
    num++;
}

void Group3D::fill_values(const float* image, int stride)
{
    // Truncate to power of 2
    log_num = 0;
    int n = num;
    while (n > 1) {
        n >>= 1;
        log_num++;
    }
    num = 1 << log_num;

    // Load pixel values using each patch's stored (x, y) as RELATIVE offsets
    // from the reference position. The caller has already set patches[*].x/y
    // as relative offsets; the image pointer points to the reference patch.
    for (int p = 0; p < num; p++)
        patches[p].load(image, patches[p].x, patches[p].y, stride);
}

void Group3D::hadamard_1d()
{
    // In-place Hadamard along the stack dimension.
    // For each of the 64 pixel positions, apply 1D Hadamard across patches.
    // Algorithm: butterfly structure, log_num stages.
    for (int stage = 0; stage < log_num; stage++) {
        int half = 1 << stage;
        int full = half << 1;
        for (int base = 0; base < num; base += full) {
            for (int k = 0; k < half; k++) {
                int a = base + k;
                int b = base + k + half;
                for (int i = 0; i < 64; i++) {
                    float va = patches[a].values[i];
                    float vb = patches[b].values[i];
                    patches[a].values[i] = va + vb;
                    patches[b].values[i] = va - vb;
                }
            }
        }
    }
}

void Group3D::hard_threshold(float threshold)
{
    nonzeros = 0;
    for (int p = 0; p < num; p++) {
        for (int i = 0; i < 64; i++) {
            float v = patches[p].values[i];
            if (v >= threshold || v <= -threshold)
                nonzeros++;
            else
                patches[p].values[i] = 0.0f;
        }
    }
}

float Group3D::wiener_filter(const Group3D& basic_group, float sigma_sq_times_num)
{
    float wie_wgt_sum = 0.0f;
    for (int p = 0; p < num; p++) {
        for (int i = 0; i < 64; i++) {
            float bval = basic_group.patches[p].values[i];
            float power = bval * bval;
            float wie_wgt = power / (power + sigma_sq_times_num);
            wie_wgt_sum += wie_wgt * wie_wgt;
            patches[p].values[i] *= wie_wgt;
        }
    }
    return wie_wgt_sum;
}

} // namespace bm3d_impl
} // namespace raw_mono
