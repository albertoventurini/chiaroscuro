#include <cstdio>

#include "cli_options.h"
#include "cli_parser.h"
#include "pipeline_runner.h"
#include "raw_mono/preview.h"

int main(int argc, char* argv[])
{
    Options opts;

    if (argc >= 2) {
        if (!parse_args(argc, argv, opts))
            return 1;

        // --list-filters / --list-presets: print and exit (no input file needed)
        if (opts.list_filters) {
            print_filter_list();
            return 0;
        }
        if (opts.list_presets) {
            print_preset_list();
            return 0;
        }
    }

    // --info prints and exits, so it never opens the window either
    if (opts.no_gui || opts.info_only) {
        if (!opts.input_path) {
            std::fprintf(stderr, "Error: %s requires an input file.\n",
                         opts.info_only ? "--info" : "--no-gui");
            return 1;
        }
        return run_headless_export(opts);
    }

    // GUI mode — opens empty state if no file given
    return raw_mono::show_ui(opts, opts.input_path);
}
