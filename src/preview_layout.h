#pragma once

#if HAS_PREVIEW

namespace raw_mono {

struct SharedState;
struct MonoImage;
struct ViewportRect;

// Draw the integrated single-window layout (toolbar, left history, right controls, center viewport).
// Returns the viewport rectangle for image rendering.
ViewportRect draw_layout(SharedState& s, const MonoImage& scene);

} // namespace raw_mono

#endif // HAS_PREVIEW
