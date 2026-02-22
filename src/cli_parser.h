#pragma once

#include "cli_options.h"
#include "raw_mono/raw_import.h"

bool parse_floats(const char* str, float* out, int n);
bool parse_args(int argc, char* argv[], Options& opts);
void print_usage(const char* prog);
void print_info(const raw_mono::RawImage& img);
void print_filter_list();
void print_preset_list();
