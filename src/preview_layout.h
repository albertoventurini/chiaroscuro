#pragma once

#if HAS_PREVIEW

namespace raw_mono {

struct SharedState;
struct MonoImage;
struct ViewportRect;

// Draw the integrated single-window layout (toolbar, left history, right controls, center viewport).
// scene_w/scene_h are the image dimensions (0 when no image is loaded).
// Returns the viewport rectangle for image rendering.
ViewportRect draw_layout(SharedState& s, int scene_w, int scene_h);

} // namespace raw_mono

#endif // HAS_PREVIEW
