#include "file_dialogs.h"
#include <SDL3/SDL.h>
#include <cassert>
#include <cstdio>
#include <cstring>

#define RUN_TEST(fn) do { std::printf("  %-50s", #fn); fn(); std::printf("PASS\n"); } while(0)

static void test_event_registration()
{
    // Event type IDs must be non-zero and distinct after init
    auto open_id = raw_mono::file_opened_event_type();
    auto export_id = raw_mono::export_path_event_type();
    assert(open_id != 0);
    assert(export_id != 0);
    assert(open_id != export_id);
}

static void test_consume_unrelated_event()
{
    SDL_Event ev = {};
    ev.type = SDL_EVENT_QUIT;
    bool is_open = false, is_export = false;
    char* path = raw_mono::consume_file_dialog_event(ev, is_open, is_export);
    assert(path == nullptr);
    assert(!is_open);
    assert(!is_export);
}

static void test_consume_open_event()
{
    SDL_Event ev = {};
    ev.type = raw_mono::file_opened_event_type();
    ev.user.data1 = SDL_strdup("/tmp/test.ORF");

    bool is_open = false, is_export = false;
    char* path = raw_mono::consume_file_dialog_event(ev, is_open, is_export);
    assert(path != nullptr);
    assert(is_open);
    assert(!is_export);
    assert(std::strcmp(path, "/tmp/test.ORF") == 0);
    SDL_free(path);
}

static void test_consume_export_event()
{
    SDL_Event ev = {};
    ev.type = raw_mono::export_path_event_type();
    ev.user.data1 = SDL_strdup("/tmp/output.jpg");

    bool is_open = false, is_export = false;
    char* path = raw_mono::consume_file_dialog_event(ev, is_open, is_export);
    assert(path != nullptr);
    assert(!is_open);
    assert(is_export);
    assert(std::strcmp(path, "/tmp/output.jpg") == 0);
    SDL_free(path);
}

static void test_cancel_clears_pending()
{
    // Simulate a cancelled open dialog (data1 = nullptr)
    SDL_Event ev = {};
    ev.type = raw_mono::file_opened_event_type();
    ev.user.data1 = nullptr;

    bool is_open = false, is_export = false;
    char* path = raw_mono::consume_file_dialog_event(ev, is_open, is_export);
    assert(path == nullptr);
    assert(is_open);
    assert(!is_export);
    // pending flag should be cleared so a new dialog can open
    assert(!raw_mono::file_dialog_pending());
}

int main()
{
    std::printf("test_file_dialogs\n");

    if (!SDL_Init(SDL_INIT_EVENTS)) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    raw_mono::init_file_dialog_events();

    RUN_TEST(test_event_registration);
    RUN_TEST(test_consume_unrelated_event);
    RUN_TEST(test_consume_open_event);
    RUN_TEST(test_consume_export_event);
    RUN_TEST(test_cancel_clears_pending);

    SDL_Quit();
    std::printf("All tests passed.\n");
    return 0;
}
