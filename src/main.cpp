#include <cstdio>

#include "cli_options.h"
#include "cli_parser.h"
#include "pipeline_runner.h"

int main(int argc, char* argv[])
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    Options opts;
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

    // All other modes require an input file
    if (!opts.input_path) {
        std::fprintf(stderr, "Error: no input file specified.\n");
        print_usage(argv[0]);
        return 1;
    }

    return run_pipeline(opts);
}
