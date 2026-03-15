#pragma once
#include <SDL3/SDL_events.h>

struct SDL_Window;

namespace raw_mono {

// Call once after SDL_Init(). Registers two custom event types.
void init_file_dialog_events();

// Custom event type IDs (valid after init_file_dialog_events()).
Uint32 file_opened_event_type();
Uint32 export_path_event_type();

// True while an async dialog is open (prevents launching a second one).
bool file_dialog_pending();

// Launch async open-file dialog with RAW file filters.
// No-op if a dialog is already pending.
void trigger_open_dialog(SDL_Window* window);

// Launch async save-file dialog with JPEG filter.
// default_path may be null. No-op if a dialog is already pending.
void trigger_export_dialog(SDL_Window* window, const char* default_path);

// Check if an SDL event is a file-dialog result. If so, returns the
// path (caller must SDL_free it) and sets is_open / is_export.
// Returns nullptr if the event is unrelated.
char* consume_file_dialog_event(const SDL_Event& ev, bool& is_open, bool& is_export);

} // namespace raw_mono
