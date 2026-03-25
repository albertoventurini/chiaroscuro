#include "file_dialogs.h"
#include <SDL3/SDL.h>

namespace raw_mono {

static Uint32 s_file_opened_type = 0;
static Uint32 s_export_path_type = 0;
static bool s_dialog_pending = false;

void init_file_dialog_events()
{
    s_file_opened_type = SDL_RegisterEvents(2);
    s_export_path_type = s_file_opened_type + 1;
}

Uint32 file_opened_event_type() { return s_file_opened_type; }
Uint32 export_path_event_type() { return s_export_path_type; }

// --- Filters ---

static const SDL_DialogFileFilter open_filters[] = {
    {"Supported files", "orf;cr3;cr2;nef;arw;raf;rw2;dng;pef;srw;3fr;mrw;ORF;CR3;CR2;NEF;ARW;RAF;RW2;DNG;PEF;SRW;3FR;MRW;tif;tiff;TIF;TIFF"},
    {"RAW files", "orf;cr3;cr2;nef;arw;raf;rw2;dng;pef;srw;3fr;mrw;ORF;CR3;CR2;NEF;ARW;RAF;RW2;DNG;PEF;SRW;3FR;MRW"},
    {"TIFF files", "tif;tiff;TIF;TIFF"},
    {"All files", "*"},
};

static const SDL_DialogFileFilter export_filters[] = {
    {"JPEG", "jpg;jpeg"},
};

// --- Callbacks ---

static void SDLCALL open_dialog_cb(void* /*userdata*/,
                                   const char* const* filelist, int /*filter*/)
{
    SDL_Event ev = {};
    ev.type = s_file_opened_type;
    ev.user.data1 = (filelist && filelist[0]) ? SDL_strdup(filelist[0]) : nullptr;
    SDL_PushEvent(&ev);
}

static void SDLCALL export_dialog_cb(void* /*userdata*/,
                                     const char* const* filelist, int /*filter*/)
{
    SDL_Event ev = {};
    ev.type = s_export_path_type;
    ev.user.data1 = (filelist && filelist[0]) ? SDL_strdup(filelist[0]) : nullptr;
    SDL_PushEvent(&ev);
}

// --- Public API ---

bool file_dialog_pending() { return s_dialog_pending; }

void trigger_open_dialog(SDL_Window* window)
{
    if (s_dialog_pending) return;
    s_dialog_pending = true;
    SDL_ShowOpenFileDialog(open_dialog_cb, nullptr, window,
                           open_filters, 4, nullptr, false);
}

void trigger_export_dialog(SDL_Window* window, const char* default_path)
{
    if (s_dialog_pending) return;
    s_dialog_pending = true;
    SDL_ShowSaveFileDialog(export_dialog_cb, nullptr, window,
                           export_filters, 1, default_path);
}

char* consume_file_dialog_event(const SDL_Event& ev, bool& is_open, bool& is_export)
{
    is_open = false;
    is_export = false;

    if (ev.type == s_file_opened_type) {
        s_dialog_pending = false;
        is_open = true;
        return static_cast<char*>(ev.user.data1);  // nullptr if cancelled
    }
    if (ev.type == s_export_path_type) {
        s_dialog_pending = false;
        is_export = true;
        return static_cast<char*>(ev.user.data1);  // nullptr if cancelled
    }
    return nullptr;
}

} // namespace raw_mono
