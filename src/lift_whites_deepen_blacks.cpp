#include "lift_whites_deepen_blacks.h"
#include "raw_mono/guided_filter.h"

#include <algorithm>
#include <vector>

namespace raw_mono {

void apply_lift_whites_deepen_blacks(MonoImage& img, float whites, float blacks)
{
    if (whites == 0.0f && blacks == 0.0f) return;

    int n = img.width * img.height;
    std::vector<float> local_ref(n);

    // Guided filter: image guides itself, producing edge-preserving local mean.
    // radius=80 for region-level locality, epsilon=0.01 for moderate edge preservation.
    guided_filter(img.data.data(), img.data.data(), local_ref.data(),
                  img.width, img.height, 80, 0.01f);

    for (int i = 0; i < n; ++i) {
        float delta = img.data[i] - local_ref[i];
        float adj = 0.0f;
        if (whites > 0.0f && delta > 0.0f)
            adj += whites * delta;     // boost local highlights
        if (blacks > 0.0f && delta < 0.0f)
            adj += blacks * delta;     // deepen local shadows (delta is negative)
        img.data[i] = std::clamp(img.data[i] + adj, 0.0f, 1.0f);
    }
}

} // namespace raw_mono
