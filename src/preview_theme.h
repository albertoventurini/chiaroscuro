#pragma once

#if HAS_PREVIEW

namespace raw_mono {

// Apply custom dark flat theme, load Roboto font + Font Awesome icons.
// Must be called after ImGui::CreateContext() and before the first frame.
void apply_custom_theme();

} // namespace raw_mono

#endif // HAS_PREVIEW
