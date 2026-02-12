#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>

#include "raw_mono/raw_import.h"
#include "raw_mono/pipeline.h"
#include "raw_mono/filters.h"
#include "raw_mono/bayer_to_mono.h"
#include "raw_mono/freq_fusion.h"
#include "raw_mono/residual_fusion.h"
#include "raw_mono/direct_notch_fusion.h"
#include "raw_mono/amaze_desat.h"
#include "raw_mono/amaze_hybrid.h"
#include "raw_mono/amaze_hybrid_wavelet.h"
#include "raw_mono/noise_profile.h"
#include "raw_mono/dng_writer.h"
#include "raw_mono/metadata.h"
#include "raw_mono/jpeg_pipeline.h"

static constexpr const char* VERSION = "0.1.0";

// ── Helpers ──────────────────────────────────────────────────────────────

static const char* orientation_str(int exif_orient)
{
    switch (exif_orient) {
    case 1: return "Normal";
    case 2: return "Mirrored";
    case 3: return "180\xC2\xB0";
    case 4: return "Mirrored 180\xC2\xB0";
    case 5: return "Mirrored 90\xC2\xB0 CW";
    case 6: return "90\xC2\xB0 CW";
    case 7: return "Mirrored 90\xC2\xB0 CCW";
    case 8: return "90\xC2\xB0 CCW";
    default: return "Unknown";
    }
}

// Parse a comma-separated list of N floats.  Returns true on success.
static bool parse_floats(const char* str, float* out, int n)
{
    for (int i = 0; i < n; ++i) {
        char* end = nullptr;
        out[i] = std::strtof(str, &end);
        if (end == str) return false;
        if (i < n - 1) {
            if (*end != ',') return false;
            str = end + 1;
        }
    }
    return true;
}

// Build auto output path: replace extension with suffix + ext
static std::string make_output_path(const char* input, const char* suffix,
                                    const char* ext = ".dng")
{
    std::string out(input);
    auto dot = out.rfind('.');
    if (dot != std::string::npos)
        out = out.substr(0, dot);
    out += suffix;
    out += ext;
    return out;
}

// ── CLI options ──────────────────────────────────────────────────────────

struct Options {
    const char* input_path    = nullptr;
    const char* output_path   = nullptr;
    const char* suffix        = "_mono";

    // White balance
    enum class WbMode { camera, daylight, none };
    WbMode wb_mode            = WbMode::camera;
    bool   has_wb_mul         = false;
    float  wb_mul[4]          = {1, 1, 1, 1};
    raw_mono::NormMethod norm_method = raw_mono::NormMethod::min_gain;

    // Filter
    const raw_mono::ColourFilter* filter = &raw_mono::filter_neutral;
    bool  has_custom_weights  = false;
    float custom_weights[4]   = {1, 1, 1, 1};

    // Fusion mode
    enum class FusionMode { direct, adaptive, frequency, residual, direct_notch, amaze, amaze_hybrid, amaze_hybrid_wavelet };
    FusionMode fusion         = FusionMode::amaze_hybrid_wavelet;
    raw_mono::AdaptiveFusionParams adaptive_params;
    raw_mono::FreqFusionParams freq_params;
    raw_mono::ResidualFusionParams residual_params;
    raw_mono::DirectNotchParams direct_notch_params;
    raw_mono::AmazeHybridWaveletParams hybrid_wavelet_params;

    // Noise profile
    const char* noise_profile_path = nullptr;  // explicit path or nullptr for auto
    bool  noise_profile       = false;         // enable noise-aware processing
    float noise_sigma         = 3.0f;          // threshold factor (1.0–6.0)

    // Noise equalisation
    float noise_eq            = 0.5f;          // 0.0 = off, 1.0 = full

    // Anti-grid (Level 1 / direct mode only)
    float anti_grid           = 0.3f;
    int   anti_grid_kernel    = 3;
    float ag_centre_w         = 0.50f;
    float ag_same_w           = 0.15f;
    float ag_cross_w          = 0.05f;

    // Output
    raw_mono::ClipMode clip   = raw_mono::ClipMode::clamp;
    int   output_bits         = 16;
    float baseline_exposure   = 0.0f;   // additional EV offset for DNG
    bool  output_jpeg         = false;
    int   jpeg_quality        = 92;

    // Clarity
    float clarity             = 0.0f;    // -1.0 to +1.0
    float clarity_radius      = 60.0f;   // Gaussian sigma in pixels (20-100)

    // Actions
    bool  info_only           = false;
    bool  list_filters        = false;

    // Verbosity
    bool  verbose             = false;
    bool  quiet               = false;
};

// ── Usage / help ─────────────────────────────────────────────────────────

static void print_usage(const char* prog)
{
    std::fprintf(stderr,
        "Usage: %s [OPTIONS] <input-file>\n"
        "Try '%s --help' for more information.\n",
        prog, prog);
}

static void print_help(const char* prog)
{
    std::printf(
"raw-mono %s — Monochrome RAW processor\n"
"\n"
"Converts Bayer sensor RAW files to luminance-optimised monochrome\n"
"Linear DNG, bypassing colour demosaicing entirely.\n"
"\n"
"Usage: %s [OPTIONS] <input-file>\n"
"\n"
"OUTPUT:\n"
"  -o, --output <path>          Output file path\n"
"  --suffix <str>               Suffix for auto-named output (default: _mono)\n"
"  --jpeg                       Output JPEG instead of DNG\n"
"  --quality <n>                JPEG quality 1-100 (default: 92)\n"
"\n"
"LOCAL CONTRAST:\n"
"  --clarity <amount>           Local contrast (-1.0 to +1.0, default: 0)\n"
"  --clarity-radius <px>        Clarity blur radius (20-100, default: 60)\n"
"\n"
"WHITE BALANCE / NORMALISATION:\n"
"  --wb <mode>                  WB source: camera (default) | daylight | none\n"
"  --wb-multipliers <R,G,B,G2> Custom WB multipliers (overrides --wb)\n"
"  --normalise-method <method>  Normalisation: min (default) | green\n"
"\n"
"CONVERSION:\n"
"  --filter <name>              Virtual colour filter preset\n"
"                               (neutral|yellow|orange|red|green|blue|ir)\n"
"  --weights <R,G,B>            Custom channel weights (comma-separated)\n"
"  --fusion <mode>              Bayer-to-mono: amaze-hybrid-wavelet (default) |\n"
"                               adaptive | direct | frequency | residual |\n"
"                               direct-notch | amaze | amaze-hybrid\n"
"  --freq-scales <N>           Frequency fusion: wavelet scales (default: 4, 2-6)\n"
"  --freq-detail <f>           Frequency fusion: R/B fine detail 0-1 (default: 0.25)\n"
"  --residual-strength <f>     Residual fusion: recovery strength 0-1 (default: 1.0)\n"
"  --residual-scales <N>       Residual fusion: wavelet scales (default: 3, 2-5)\n"
"  --hybrid-strength <f>       Hybrid wavelet: detail injection 0-2 (default: 1.0)\n"
"  --hybrid-s1 <f>             Hybrid wavelet: scale 1 strength 0-1 (default: 0.0)\n"
"  --fusion-lo <f>              Adaptive: neutral threshold (default: 0.05)\n"
"  --fusion-hi <f>              Adaptive: coloured threshold (default: 0.20)\n"
"  --grid-suppress <f>          Adaptive: colour grid suppression 0-1 (default: 0.5)\n"
"  --range-sigma <f>            Adaptive: bilateral range sigma 0-1 (default: 0.01)\n"
"  --anti-grid <strength>       Direct mode: grid suppression 0.0-1.0 (default: 0.3)\n"
"  --anti-grid-kernel <size>    Direct mode: kernel size 3 or 5 (default: 3)\n"
"  --anti-grid-weights <c,s,x>  Direct mode: centre,same,cross weights\n"
"                               (default: 0.50,0.15,0.05)\n"
"  --clip <mode>                Highlight handling: clamp (default) | scale\n"
"  --output-bits <n>            Output bit depth: 16 (default) | 8\n"
"  -E, --baseline-exposure <EV> Additional DNG exposure offset (default: 0)\n"
"                               Added on top of auto-computed WB compensation.\n"
"                               Typical values: 1.5-2.5 for most cameras.\n"
"\n"
"NOISE (off by default, useful for high-ISO files):\n"
"  --noise-profile [path]       Enable profiled noise reduction. Optional path to\n"
"                               noiseprofiles.json (auto-detected if omitted).\n"
"                               Enables noise-aware fusion thresholds and channel\n"
"                               noise equalisation.\n"
"  --noise-sigma <n>            Noise threshold factor (default: 3.0, range 1-6)\n"
"  --noise-eq <strength>        Noise equalisation strength 0.0-1.0 (default: 0.5)\n"
"\n"
"INFORMATION:\n"
"  --info                       Print RAW metadata and exit (no conversion)\n"
"  --list-filters               List available filter presets and exit\n"
"\n"
"GENERAL:\n"
"  -v, --verbose                Verbose output\n"
"  -q, --quiet                  Suppress all output except errors\n"
"  -h, --help                   Show this help\n"
"  --version                    Show version\n",
        VERSION, prog);
}

static void print_version()
{
    std::printf("raw-mono %s\n", VERSION);
}

static void print_filter_list()
{
    std::printf("Available filter presets:\n\n");
    std::printf("  %-10s  %5s  %5s  %5s  %s\n",
                "Name", "R", "G", "B", "Description");
    std::printf("  %-10s  %5s  %5s  %5s  %s\n",
                "----", "---", "---", "---", "-----------");

    struct FilterDesc {
        std::string_view name;
        const char* desc;
    };
    static constexpr FilterDesc descs[] = {
        {"neutral",  "Equal weighting, no filter"},
        {"yellow",   "Subtle sky darkening, natural tones"},
        {"orange",   "Classic landscape, moderate contrast"},
        {"red",      "Dramatic dark skies, bright skin"},
        {"green",    "Bright foliage, dark skin"},
        {"blue",     "Bright skies, dark foliage, ethereal"},
        {"ir",       "Simulated infrared: white foliage, black sky"},
    };

    for (const auto& f : raw_mono::all_filters) {
        const char* desc = "";
        for (const auto& d : descs) {
            if (d.name == f.name) { desc = d.desc; break; }
        }
        std::printf("  %-10.*s  %5.2f  %5.2f  %5.2f  %s\n",
                    static_cast<int>(f.name.size()), f.name.data(),
                    f.weights[0], f.weights[1], f.weights[2], desc);
    }
}

// ── Argument parsing ─────────────────────────────────────────────────────

// Consume the next argument value; returns nullptr if missing.
static const char* next_arg(int argc, char* argv[], int& i, const char* opt)
{
    if (i + 1 >= argc) {
        std::fprintf(stderr, "Error: %s requires an argument.\n", opt);
        return nullptr;
    }
    return argv[++i];
}

static bool parse_args(int argc, char* argv[], Options& opts)
{
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);

        // ── Flags (no argument) ──
        if (arg == "-h" || arg == "--help") {
            print_help(argv[0]);
            std::exit(0);
        }
        if (arg == "--version") {
            print_version();
            std::exit(0);
        }
        if (arg == "--list-filters") {
            opts.list_filters = true;
            return true;
        }
        if (arg == "--info") {
            opts.info_only = true;
            continue;
        }
        if (arg == "-v" || arg == "--verbose") {
            opts.verbose = true;
            opts.quiet = false;
            continue;
        }
        if (arg == "-q" || arg == "--quiet") {
            opts.quiet = true;
            opts.verbose = false;
            continue;
        }
        if (arg == "--jpeg") {
            opts.output_jpeg = true;
            continue;
        }

        // ── Options with argument ──
        if (arg == "-o" || arg == "--output") {
            opts.output_path = next_arg(argc, argv, i, argv[i]);
            if (!opts.output_path) return false;
            continue;
        }
        if (arg == "--suffix") {
            opts.suffix = next_arg(argc, argv, i, "--suffix");
            if (!opts.suffix) return false;
            continue;
        }
        if (arg == "--wb") {
            const char* val = next_arg(argc, argv, i, "--wb");
            if (!val) return false;
            if (std::strcmp(val, "camera") == 0)
                opts.wb_mode = Options::WbMode::camera;
            else if (std::strcmp(val, "daylight") == 0)
                opts.wb_mode = Options::WbMode::daylight;
            else if (std::strcmp(val, "none") == 0)
                opts.wb_mode = Options::WbMode::none;
            else {
                std::fprintf(stderr, "Error: unknown --wb mode '%s'"
                             " (use: camera, daylight, none).\n", val);
                return false;
            }
            continue;
        }
        if (arg == "--wb-multipliers") {
            const char* val = next_arg(argc, argv, i, "--wb-multipliers");
            if (!val) return false;
            if (!parse_floats(val, opts.wb_mul, 4)) {
                std::fprintf(stderr, "Error: --wb-multipliers expects 4 "
                             "comma-separated floats (R,G,B,G2).\n");
                return false;
            }
            opts.has_wb_mul = true;
            continue;
        }
        if (arg == "--normalise-method") {
            const char* val = next_arg(argc, argv, i, "--normalise-method");
            if (!val) return false;
            if (std::strcmp(val, "min") == 0)
                opts.norm_method = raw_mono::NormMethod::min_gain;
            else if (std::strcmp(val, "green") == 0)
                opts.norm_method = raw_mono::NormMethod::green;
            else {
                std::fprintf(stderr, "Error: unknown --normalise-method '%s'"
                             " (use: min, green).\n", val);
                return false;
            }
            continue;
        }
        if (arg == "--filter") {
            const char* val = next_arg(argc, argv, i, "--filter");
            if (!val) return false;
            opts.filter = raw_mono::find_filter(val);
            if (!opts.filter) {
                std::fprintf(stderr, "Error: unknown filter '%s'."
                             " Use --list-filters to see available presets.\n",
                             val);
                return false;
            }
            continue;
        }
        if (arg == "--weights") {
            const char* val = next_arg(argc, argv, i, "--weights");
            if (!val) return false;
            float w[3];
            if (!parse_floats(val, w, 3)) {
                std::fprintf(stderr, "Error: --weights expects 3 "
                             "comma-separated floats (R,G,B).\n");
                return false;
            }
            opts.custom_weights[0] = w[0];  // R
            opts.custom_weights[1] = w[1];  // G
            opts.custom_weights[2] = w[2];  // B
            opts.custom_weights[3] = w[1];  // G2 = G
            opts.has_custom_weights = true;
            continue;
        }
        if (arg == "--fusion") {
            const char* val = next_arg(argc, argv, i, "--fusion");
            if (!val) return false;
            if (std::strcmp(val, "adaptive") == 0)
                opts.fusion = Options::FusionMode::adaptive;
            else if (std::strcmp(val, "direct") == 0)
                opts.fusion = Options::FusionMode::direct;
            else if (std::strcmp(val, "frequency") == 0)
                opts.fusion = Options::FusionMode::frequency;
            else if (std::strcmp(val, "residual") == 0)
                opts.fusion = Options::FusionMode::residual;
            else if (std::strcmp(val, "direct-notch") == 0)
                opts.fusion = Options::FusionMode::direct_notch;
            else if (std::strcmp(val, "amaze") == 0)
                opts.fusion = Options::FusionMode::amaze;
            else if (std::strcmp(val, "amaze-hybrid") == 0)
                opts.fusion = Options::FusionMode::amaze_hybrid;
            else if (std::strcmp(val, "amaze-hybrid-wavelet") == 0)
                opts.fusion = Options::FusionMode::amaze_hybrid_wavelet;
            else {
                std::fprintf(stderr, "Error: unknown --fusion mode '%s'"
                             " (use: adaptive, direct, frequency, residual, direct-notch, amaze, amaze-hybrid, amaze-hybrid-wavelet).\n", val);
                return false;
            }
            continue;
        }
        if (arg == "--fusion-lo") {
            const char* val = next_arg(argc, argv, i, "--fusion-lo");
            if (!val) return false;
            char* end = nullptr;
            opts.adaptive_params.lo_threshold = std::strtof(val, &end);
            if (end == val || opts.adaptive_params.lo_threshold < 0.0f) {
                std::fprintf(stderr, "Error: --fusion-lo must be >= 0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--fusion-hi") {
            const char* val = next_arg(argc, argv, i, "--fusion-hi");
            if (!val) return false;
            char* end = nullptr;
            opts.adaptive_params.hi_threshold = std::strtof(val, &end);
            if (end == val || opts.adaptive_params.hi_threshold < 0.0f) {
                std::fprintf(stderr, "Error: --fusion-hi must be >= 0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--freq-scales") {
            const char* val = next_arg(argc, argv, i, "--freq-scales");
            if (!val) return false;
            opts.freq_params.num_scales = std::atoi(val);
            if (opts.freq_params.num_scales < 2 || opts.freq_params.num_scales > 6) {
                std::fprintf(stderr, "Error: --freq-scales must be 2-6.\n");
                return false;
            }
            continue;
        }
        if (arg == "--freq-detail") {
            const char* val = next_arg(argc, argv, i, "--freq-detail");
            if (!val) return false;
            char* end = nullptr;
            opts.freq_params.rb_base = std::strtof(val, &end);
            if (end == val || opts.freq_params.rb_base < 0.0f
                           || opts.freq_params.rb_base > 1.0f) {
                std::fprintf(stderr, "Error: --freq-detail must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--base-blend") {
            const char* val = next_arg(argc, argv, i, "--base-blend");
            if (!val) return false;
            char* end = nullptr;
            opts.adaptive_params.base_blend = std::strtof(val, &end);
            if (end == val || opts.adaptive_params.base_blend < 0.0f
                           || opts.adaptive_params.base_blend > 1.0f) {
                std::fprintf(stderr, "Error: --base-blend must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--grid-suppress") {
            const char* val = next_arg(argc, argv, i, "--grid-suppress");
            if (!val) return false;
            char* end = nullptr;
            opts.adaptive_params.grid_suppress = std::strtof(val, &end);
            if (end == val || opts.adaptive_params.grid_suppress < 0.0f
                           || opts.adaptive_params.grid_suppress > 1.0f) {
                std::fprintf(stderr, "Error: --grid-suppress must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--range-sigma") {
            const char* val = next_arg(argc, argv, i, "--range-sigma");
            if (!val) return false;
            char* end = nullptr;
            opts.adaptive_params.range_sigma = std::strtof(val, &end);
            if (end == val || opts.adaptive_params.range_sigma < 0.0f
                           || opts.adaptive_params.range_sigma > 1.0f) {
                std::fprintf(stderr, "Error: --range-sigma must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--residual-strength") {
            const char* val = next_arg(argc, argv, i, "--residual-strength");
            if (!val) return false;
            char* end = nullptr;
            opts.residual_params.strength = std::strtof(val, &end);
            if (end == val || opts.residual_params.strength < 0.0f
                           || opts.residual_params.strength > 1.0f) {
                std::fprintf(stderr, "Error: --residual-strength must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--residual-scales") {
            const char* val = next_arg(argc, argv, i, "--residual-scales");
            if (!val) return false;
            opts.residual_params.num_scales = std::atoi(val);
            if (opts.residual_params.num_scales < 2 || opts.residual_params.num_scales > 5) {
                std::fprintf(stderr, "Error: --residual-scales must be 2-5.\n");
                return false;
            }
            continue;
        }
        if (arg == "--residual-s1") {
            const char* val = next_arg(argc, argv, i, "--residual-s1");
            if (!val) return false;
            char* end = nullptr;
            opts.residual_params.scale1_strength = std::strtof(val, &end);
            if (end == val || opts.residual_params.scale1_strength < 0.0f
                           || opts.residual_params.scale1_strength > 1.0f) {
                std::fprintf(stderr, "Error: --residual-s1 must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--hybrid-strength") {
            const char* val = next_arg(argc, argv, i, "--hybrid-strength");
            if (!val) return false;
            char* end = nullptr;
            opts.hybrid_wavelet_params.strength = std::strtof(val, &end);
            if (end == val || opts.hybrid_wavelet_params.strength < 0.0f
                           || opts.hybrid_wavelet_params.strength > 2.0f) {
                std::fprintf(stderr, "Error: --hybrid-strength must be 0.0-2.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--hybrid-s1") {
            const char* val = next_arg(argc, argv, i, "--hybrid-s1");
            if (!val) return false;
            char* end = nullptr;
            opts.hybrid_wavelet_params.scale1_strength = std::strtof(val, &end);
            if (end == val || opts.hybrid_wavelet_params.scale1_strength < 0.0f
                           || opts.hybrid_wavelet_params.scale1_strength > 1.0f) {
                std::fprintf(stderr, "Error: --hybrid-s1 must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--anti-grid") {
            const char* val = next_arg(argc, argv, i, "--anti-grid");
            if (!val) return false;
            char* end = nullptr;
            opts.anti_grid = std::strtof(val, &end);
            if (end == val || opts.anti_grid < 0.0f || opts.anti_grid > 1.0f) {
                std::fprintf(stderr, "Error: --anti-grid must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--anti-grid-kernel") {
            const char* val = next_arg(argc, argv, i, "--anti-grid-kernel");
            if (!val) return false;
            opts.anti_grid_kernel = std::atoi(val);
            if (opts.anti_grid_kernel != 3 && opts.anti_grid_kernel != 5) {
                std::fprintf(stderr, "Error: --anti-grid-kernel must be 3 or 5.\n");
                return false;
            }
            continue;
        }
        if (arg == "--anti-grid-weights") {
            const char* val = next_arg(argc, argv, i, "--anti-grid-weights");
            if (!val) return false;
            float w[3];
            if (!parse_floats(val, w, 3)) {
                std::fprintf(stderr, "Error: --anti-grid-weights expects 3 "
                             "comma-separated floats (centre,same,cross).\n");
                return false;
            }
            opts.ag_centre_w = w[0];
            opts.ag_same_w   = w[1];
            opts.ag_cross_w  = w[2];
            continue;
        }
        if (arg == "--clip") {
            const char* val = next_arg(argc, argv, i, "--clip");
            if (!val) return false;
            if (std::strcmp(val, "clamp") == 0)
                opts.clip = raw_mono::ClipMode::clamp;
            else if (std::strcmp(val, "scale") == 0)
                opts.clip = raw_mono::ClipMode::scale;
            else {
                std::fprintf(stderr, "Error: unknown --clip mode '%s'"
                             " (use: clamp, scale).\n", val);
                return false;
            }
            continue;
        }
        if (arg == "--output-bits") {
            const char* val = next_arg(argc, argv, i, "--output-bits");
            if (!val) return false;
            opts.output_bits = std::atoi(val);
            if (opts.output_bits != 16 && opts.output_bits != 8) {
                std::fprintf(stderr, "Error: --output-bits must be 16 or 8.\n");
                return false;
            }
            continue;
        }
        if (arg == "--quality") {
            const char* val = next_arg(argc, argv, i, "--quality");
            if (!val) return false;
            opts.jpeg_quality = std::atoi(val);
            if (opts.jpeg_quality < 1 || opts.jpeg_quality > 100) {
                std::fprintf(stderr, "Error: --quality must be 1-100.\n");
                return false;
            }
            continue;
        }
        if (arg == "--clarity") {
            const char* val = next_arg(argc, argv, i, "--clarity");
            if (!val) return false;
            char* end = nullptr;
            opts.clarity = std::strtof(val, &end);
            if (end == val || opts.clarity < -1.0f || opts.clarity > 1.0f) {
                std::fprintf(stderr, "Error: --clarity must be -1.0 to +1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--clarity-radius") {
            const char* val = next_arg(argc, argv, i, "--clarity-radius");
            if (!val) return false;
            char* end = nullptr;
            opts.clarity_radius = std::strtof(val, &end);
            if (end == val || opts.clarity_radius < 1.0f || opts.clarity_radius > 500.0f) {
                std::fprintf(stderr, "Error: --clarity-radius must be 1-500.\n");
                return false;
            }
            continue;
        }
        if (arg == "-E" || arg == "--baseline-exposure") {
            const char* val = next_arg(argc, argv, i, argv[i]);
            if (!val) return false;
            char* end = nullptr;
            opts.baseline_exposure = std::strtof(val, &end);
            if (end == val) {
                std::fprintf(stderr, "Error: --baseline-exposure requires a number.\n");
                return false;
            }
            continue;
        }
        if (arg == "--noise-profile") {
            opts.noise_profile = true;
            // Optional path argument: use next arg if it doesn't look like a flag
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                opts.noise_profile_path = argv[++i];
            }
            continue;
        }
        if (arg == "--noise-sigma") {
            const char* val = next_arg(argc, argv, i, "--noise-sigma");
            if (!val) return false;
            char* end = nullptr;
            opts.noise_sigma = std::strtof(val, &end);
            if (end == val || opts.noise_sigma < 1.0f || opts.noise_sigma > 6.0f) {
                std::fprintf(stderr, "Error: --noise-sigma must be 1.0-6.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--noise-eq") {
            const char* val = next_arg(argc, argv, i, "--noise-eq");
            if (!val) return false;
            char* end = nullptr;
            opts.noise_eq = std::strtof(val, &end);
            if (end == val || opts.noise_eq < 0.0f || opts.noise_eq > 1.0f) {
                std::fprintf(stderr, "Error: --noise-eq must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }

        // ── Positional argument (input file) ──
        if (arg[0] == '-') {
            std::fprintf(stderr, "Error: unknown option '%s'.\n", argv[i]);
            return false;
        }

        if (opts.input_path) {
            std::fprintf(stderr, "Error: multiple input files not supported "
                         "(got '%s' and '%s').\n", opts.input_path, argv[i]);
            return false;
        }
        opts.input_path = argv[i];
    }

    return true;
}

// ── --info command ───────────────────────────────────────────────────────

static void print_info(const raw_mono::RawImage& img)
{
    std::printf("Camera:       %s %s\n", img.make.c_str(), img.model.c_str());
    std::printf("Image size:   %d x %d\n", img.width, img.height);
    std::printf("Orientation:  %s (%d)\n",
                orientation_str(img.orientation), img.orientation);

    std::printf("\nBlack levels: R=%.0f  G=%.0f  B=%.0f  G2=%.0f\n",
                img.black_level[0], img.black_level[1],
                img.black_level[2], img.black_level[3]);
    std::printf("White level:  %.0f\n", img.white_level);
    std::printf("Linearisation table: %s\n",
                img.linearisation_table.empty() ? "none (linear sensor)"
                                                : "present");

    std::printf("\nWB (camera):  R=%.4f  G=%.4f  B=%.4f  G2=%.4f\n",
                img.cam_mul[0], img.cam_mul[1],
                img.cam_mul[2], img.cam_mul[3]);
    std::printf("WB (daylight):R=%.4f  G=%.4f  B=%.4f  G2=%.4f\n",
                img.pre_mul[0], img.pre_mul[1],
                img.pre_mul[2], img.pre_mul[3]);

    const char* ch_name[] = {"R", "G", "B", "G2"};
    std::printf("\nCFA pattern:  [%s %s / %s %s]\n",
                ch_name[img.cfa_color(0, 0)], ch_name[img.cfa_color(0, 1)],
                ch_name[img.cfa_color(1, 0)], ch_name[img.cfa_color(1, 1)]);

    std::printf("\nISO:          %.0f\n", img.iso);
    if (img.shutter >= 1.0f)
        std::printf("Shutter:      %.1f s\n", img.shutter);
    else if (img.shutter > 0.0f)
        std::printf("Shutter:      1/%.0f s\n", 1.0f / img.shutter);
    std::printf("Aperture:     f/%.1f\n", img.aperture);
    std::printf("Focal length: %.0f mm\n", img.focal_length);

    if (img.timestamp != 0) {
        char timebuf[64];
        std::strftime(timebuf, sizeof(timebuf), "%Y-%m-%d %H:%M:%S",
                      std::localtime(&img.timestamp));
        std::printf("Date/time:    %s\n", timebuf);
    }

    uint16_t pmin = img.data[0], pmax = img.data[0];
    for (uint16_t v : img.data) {
        if (v < pmin) pmin = v;
        if (v > pmax) pmax = v;
    }
    std::printf("\nPixel count:  %zu\n", img.data.size());
    std::printf("Pixel range:  %u .. %u\n",
                static_cast<unsigned>(pmin), static_cast<unsigned>(pmax));
}

// ── Main ─────────────────────────────────────────────────────────────────

int main(int argc, char* argv[])
{
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    Options opts;
    if (!parse_args(argc, argv, opts))
        return 1;

    // --list-filters: print and exit (no input file needed)
    if (opts.list_filters) {
        print_filter_list();
        return 0;
    }

    // All other modes require an input file
    if (!opts.input_path) {
        std::fprintf(stderr, "Error: no input file specified.\n");
        print_usage(argv[0]);
        return 1;
    }

    // ── Load RAW ──
    raw_mono::RawImage img;
    try {
        img = raw_mono::load_raw(opts.input_path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    // --info: print metadata and exit
    if (opts.info_only) {
        print_info(img);
        return 0;
    }

    // ── Determine output path ──
    std::string out_path;
    if (opts.output_path) {
        out_path = opts.output_path;
    } else {
        const char* ext = opts.output_jpeg ? ".jpg" : ".dng";
        out_path = make_output_path(opts.input_path, opts.suffix, ext);
    }

    if (!opts.quiet) {
        std::printf("Input:  %s (%s %s, %dx%d)\n",
                    opts.input_path, img.make.c_str(), img.model.c_str(),
                    img.width, img.height);
    }

    // ── Pipeline ──

    // AMaZE + desaturation: completely separate code path — LibRaw handles
    // black sub, WB, demosaic internally; we just desaturate the RGB output.
    if (opts.fusion == Options::FusionMode::amaze) {
        raw_mono::MonoImage mono;
        try {
            mono = raw_mono::amaze_desaturate(opts.input_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }

        if (opts.verbose) {
            std::printf("  Fusion:     amaze (AMaZE demosaic + Rec.709 desaturation)\n");
            std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                        mono.width, mono.height, opts.output_bits,
                        opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
        }

        float baseline_exp = opts.baseline_exposure;
        if (opts.verbose) {
            std::printf("  Baseline:   user=%.2f EV\n", baseline_exp);
        }

        try {
            if (opts.output_jpeg) {
                raw_mono::ToneCurve tc;
                raw_mono::apply_tone_curve(mono, tc);
                if (opts.clarity != 0.0f)
                    raw_mono::apply_clarity(mono, opts.clarity, opts.clarity_radius);
                raw_mono::apply_srgb_gamma(mono);
                raw_mono::write_jpeg(out_path.c_str(), mono, opts.jpeg_quality);
            } else {
                raw_mono::write_dng(out_path.c_str(), mono, img,
                                    opts.clip, opts.output_bits, baseline_exp);
                raw_mono::copy_exif(opts.input_path, out_path.c_str());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error writing output: %s\n", e.what());
            return 1;
        }

        if (!opts.quiet)
            std::printf("Output: %s\n", out_path.c_str());
        return 0;
    }

    // Stage 4: Linearisation (before black subtraction — see PLAN.md)
    raw_mono::linearise(img);

    // Stage 3: Black level subtraction
    auto buf = raw_mono::subtract_black(img);
    const float raw_white_level = buf.white_level;  // before WB/filter gains

    if (opts.verbose) {
        std::printf("  Black sub:  levels R=%.0f G=%.0f B=%.0f G2=%.0f,"
                    " white=%.1f\n",
                    img.black_level[0], img.black_level[1],
                    img.black_level[2], img.black_level[3],
                    buf.white_level);
    }

    // Stage 5: Channel normalisation
    const float* wb = nullptr;
    bool wb_applied = false;

    if (opts.has_wb_mul) {
        wb = opts.wb_mul;
    } else {
        switch (opts.wb_mode) {
        case Options::WbMode::camera:   wb = img.cam_mul; break;
        case Options::WbMode::daylight: wb = img.pre_mul; break;
        case Options::WbMode::none:     break;
        }
    }

    if (wb) {
        wb_applied = raw_mono::normalise_channels(buf, wb, opts.norm_method);
        if (!wb_applied && !opts.quiet) {
            std::fprintf(stderr, "Warning: WB multipliers unusable, "
                         "skipping channel normalisation.\n");
        }
        if (opts.verbose && wb_applied) {
            std::printf("  WB:         %.4f, %.4f, %.4f, %.4f (%s)\n",
                        wb[0], wb[1], wb[2], wb[3],
                        opts.has_wb_mul ? "custom" :
                        opts.wb_mode == Options::WbMode::camera ?
                        "camera" : "daylight");
        }
    } else if (opts.verbose) {
        std::printf("  WB:         none (skipped)\n");
    }

    // Stage 5.5: Per-channel noise equalisation
    // Applied after WB normalisation, before colour filter.
    // Uses WB gains only (not filter weights).
    if (opts.noise_profile && opts.noise_eq > 0.0f && wb_applied) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            raw_mono::NoiseEqParams neq;
            neq.coeffs = np.coeffs;
            neq.raw_white_level = raw_white_level;
            neq.strength = opts.noise_eq;

            // WB gains only (not filter weights)
            float divisor = 1.0f;
            switch (opts.norm_method) {
            case raw_mono::NormMethod::min_gain:
                divisor = wb[0];
                for (int c = 1; c < 4; ++c)
                    if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                break;
            case raw_mono::NormMethod::green:
                divisor = wb[1];
                if (divisor <= 0.0f) divisor = wb[3];
                break;
            }
            for (int c = 0; c < 4; ++c)
                neq.eff_gain[c] = wb[c] / divisor;

            raw_mono::equalise_channel_noise(buf, neq);

            if (opts.verbose) {
                // Show attenuation factors for user info
                auto cfa_to_rgb = [](int cfa) { return (cfa == 3) ? 1 : cfa; };
                float sigma[4];
                for (int c = 0; c < 4; ++c) {
                    int rgb = cfa_to_rgb(c);
                    double var = neq.coeffs.a[rgb] * 0.18 + neq.coeffs.b[rgb];
                    if (var < 0.0) var = 0.0;
                    sigma[c] = static_cast<float>(std::sqrt(var)) * neq.eff_gain[c];
                }
                float target = sigma[0];
                for (int c = 1; c < 4; ++c)
                    if (sigma[c] < target) target = sigma[c];
                float atten[4];
                for (int c = 0; c < 4; ++c)
                    atten[c] = (sigma[c] > 0.0f) ? std::min(target / sigma[c], 1.0f) : 1.0f;

                std::printf("  Noise EQ:   strength=%.1f, atten R=%.3f G=%.3f B=%.3f G2=%.3f\n",
                            opts.noise_eq, atten[0], atten[1], atten[2], atten[3]);
            }
        } else if (opts.verbose) {
            std::printf("  Noise EQ:   no profile found, skipping\n");
        }
    } else if (opts.verbose) {
        if (!opts.noise_profile)
            std::printf("  Noise EQ:   disabled (no --noise-profile)\n");
        else if (!wb_applied)
            std::printf("  Noise EQ:   skipped (no WB applied)\n");
    }

    // Stage 6: Virtual colour filter
    const float* filter_weights = opts.has_custom_weights
        ? opts.custom_weights
        : opts.filter->weights;

    bool is_hybrid = (opts.fusion == Options::FusionMode::amaze_hybrid_wavelet
                   || opts.fusion == Options::FusionMode::amaze_hybrid);

    // For hybrid modes, the colour filter is applied as a post-fusion gain map
    // (not in the Bayer domain) to avoid spatial modulation artifacts.
    if (!is_hybrid) {
        raw_mono::apply_colour_filter(buf, filter_weights);
    }

    if (opts.verbose) {
        const char* method = is_hybrid ? " (gain map)" : "";
        if (opts.has_custom_weights) {
            std::printf("  Filter:     custom (%.2f, %.2f, %.2f)%s\n",
                        filter_weights[0], filter_weights[1], filter_weights[2],
                        method);
        } else {
            std::printf("  Filter:     %.*s (%.2f, %.2f, %.2f)%s\n",
                        static_cast<int>(opts.filter->name.size()),
                        opts.filter->name.data(),
                        filter_weights[0], filter_weights[1], filter_weights[2],
                        method);
        }
    }

    // ── Noise profile lookup ──
    raw_mono::NoiseAwareParams noise_aware;
    bool noise_profile_loaded = false;

    if (opts.noise_profile && (opts.fusion == Options::FusionMode::adaptive
                              || opts.fusion == Options::FusionMode::frequency
                              || opts.fusion == Options::FusionMode::residual
                              || opts.fusion == Options::FusionMode::direct_notch
                              || opts.fusion == Options::FusionMode::amaze_hybrid_wavelet)) {
        auto np = raw_mono::match_noise_profile(
            img.make, img.model, img.iso, opts.noise_profile_path);

        if (np.found) {
            noise_profile_loaded = true;
            noise_aware.coeffs = np.coeffs;
            noise_aware.raw_white_level = raw_white_level;
            noise_aware.sigma_factor = opts.noise_sigma;

            // Compute effective gains: wb_gain[ch] * filter_weight[ch]
            float wb_gain[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (wb && wb_applied) {
                float divisor = 1.0f;
                switch (opts.norm_method) {
                case raw_mono::NormMethod::min_gain:
                    divisor = wb[0];
                    for (int c = 1; c < 4; ++c)
                        if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                    break;
                case raw_mono::NormMethod::green:
                    divisor = wb[1];
                    if (divisor <= 0.0f) divisor = wb[3];
                    break;
                }
                for (int c = 0; c < 4; ++c)
                    wb_gain[c] = wb[c] / divisor;
            }
            // For hybrid modes, buf is neutral (no filter applied), so
            // the noise model should reflect WB-only gains.
            for (int c = 0; c < 4; ++c)
                noise_aware.eff_gain[c] = wb_gain[c] * (is_hybrid ? 1.0f : filter_weights[c]);

            if (opts.verbose) {
                std::printf("  Noise:      %s %s, ISO %.0f"
                            " (bracket %.0f–%.0f)\n",
                            np.maker.c_str(), np.model.c_str(),
                            img.iso, np.iso_lo, np.iso_hi);
                std::printf("              a=[%.2e, %.2e, %.2e]"
                            " b=[%.2e, %.2e, %.2e]\n",
                            np.coeffs.a[0], np.coeffs.a[1], np.coeffs.a[2],
                            np.coeffs.b[0], np.coeffs.b[1], np.coeffs.b[2]);
                std::printf("              sigma_factor=%.1f"
                            " eff_gain=[%.2f, %.2f, %.2f, %.2f]\n",
                            opts.noise_sigma,
                            noise_aware.eff_gain[0], noise_aware.eff_gain[1],
                            noise_aware.eff_gain[2], noise_aware.eff_gain[3]);
            }
        } else if (opts.verbose) {
            std::printf("  Noise:      no profile found for %s %s\n",
                        img.make.c_str(), img.model.c_str());
        }
    } else if (opts.verbose && !opts.noise_profile) {
        std::printf("  Noise:      disabled (use --noise-profile to enable)\n");
    }

    // Stage 7: Bayer-to-mono conversion
    raw_mono::MonoImage mono;
    std::vector<float> gain_map;  // deferred gain map for JPEG output
    if (opts.fusion == Options::FusionMode::amaze_hybrid_wavelet) {
        // Wire shared thresholds, noise profile, and channel weights
        opts.hybrid_wavelet_params.lo_threshold = opts.adaptive_params.lo_threshold;
        opts.hybrid_wavelet_params.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            opts.hybrid_wavelet_params.noise_aware = &noise_aware;
        opts.hybrid_wavelet_params.channel_weights = filter_weights;

        try {
            mono = raw_mono::amaze_hybrid_wavelet(opts.input_path, buf,
                                                   opts.hybrid_wavelet_params,
                                                   opts.output_jpeg ? &gain_map : nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        if (opts.verbose) {
            std::printf("  Fusion:     amaze-hybrid-wavelet (strength=%.2f,"
                        " s1=%.2f, scales=%d, lo=%.2f, hi=%.2f%s)\n",
                        opts.hybrid_wavelet_params.strength,
                        opts.hybrid_wavelet_params.scale1_strength,
                        opts.hybrid_wavelet_params.num_scales,
                        opts.hybrid_wavelet_params.lo_threshold,
                        opts.hybrid_wavelet_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::amaze_hybrid) {
        raw_mono::AmazeHybridParams hybrid_params;
        hybrid_params.channel_weights = filter_weights;
        try {
            mono = raw_mono::amaze_hybrid(opts.input_path, buf, hybrid_params,
                                          opts.output_jpeg ? &gain_map : nullptr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        if (opts.verbose) {
            std::printf("  Fusion:     amaze-hybrid (AMaZE base + genuine detail)\n");
        }
    } else if (opts.fusion == Options::FusionMode::direct_notch) {
        // Wire shared thresholds and noise profile
        opts.direct_notch_params.lo_threshold = opts.adaptive_params.lo_threshold;
        opts.direct_notch_params.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            opts.direct_notch_params.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_direct_notch(buf, opts.direct_notch_params);
        if (opts.verbose) {
            std::printf("  Fusion:     direct-notch (scales=%d, lo=%.2f,"
                        " hi=%.2f%s)\n",
                        opts.direct_notch_params.num_scales,
                        opts.direct_notch_params.lo_threshold,
                        opts.direct_notch_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::residual) {
        // Wire shared adaptive params and noise profile
        opts.residual_params.adaptive = opts.adaptive_params;
        if (noise_profile_loaded)
            opts.residual_params.adaptive.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_residual(buf, opts.residual_params);
        if (opts.verbose) {
            std::printf("  Fusion:     residual (strength=%.2f, scales=%d,"
                        " lo=%.2f, hi=%.2f%s)\n",
                        opts.residual_params.strength,
                        opts.residual_params.num_scales,
                        opts.adaptive_params.lo_threshold,
                        opts.adaptive_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
            std::printf("              Pass 1: adaptive (base=%.2f, gs=%.2f,"
                        " rs=%.3f)\n",
                        opts.adaptive_params.base_blend,
                        opts.adaptive_params.grid_suppress,
                        opts.adaptive_params.range_sigma);
            std::printf("              Pass 2: residual wavelet injection"
                        " (%d scales)\n",
                        opts.residual_params.num_scales);
        }
    } else if (opts.fusion == Options::FusionMode::frequency) {
        // Wire shared thresholds and noise profile
        opts.freq_params.lo_threshold = opts.adaptive_params.lo_threshold;
        opts.freq_params.hi_threshold = opts.adaptive_params.hi_threshold;
        if (noise_profile_loaded)
            opts.freq_params.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_frequency(buf, opts.freq_params);
        if (opts.verbose) {
            std::printf("  Fusion:     frequency (scales=%d, rb_base=%.2f,"
                        " lo=%.2f, hi=%.2f%s)\n",
                        opts.freq_params.num_scales,
                        opts.freq_params.rb_base,
                        opts.freq_params.lo_threshold,
                        opts.freq_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else if (opts.fusion == Options::FusionMode::adaptive) {
        if (noise_profile_loaded)
            opts.adaptive_params.noise_aware = &noise_aware;

        mono = raw_mono::bayer_to_mono_adaptive(buf, opts.adaptive_params);
        if (opts.verbose) {
            std::printf("  Fusion:     adaptive (base=%.2f, gs=%.2f,"
                        " rs=%.3f, lo=%.2f, hi=%.2f%s)\n",
                        opts.adaptive_params.base_blend,
                        opts.adaptive_params.grid_suppress,
                        opts.adaptive_params.range_sigma,
                        opts.adaptive_params.lo_threshold,
                        opts.adaptive_params.hi_threshold,
                        noise_profile_loaded ? ", noise-aware" : "");
        }
    } else {
        mono = raw_mono::bayer_to_mono(buf,
                                       opts.anti_grid,
                                       opts.anti_grid_kernel,
                                       opts.ag_centre_w,
                                       opts.ag_same_w,
                                       opts.ag_cross_w);
        if (opts.verbose) {
            std::printf("  Fusion:     direct (anti-grid=%.2f, kernel=%d, "
                        "weights=%.2f,%.2f,%.2f)\n",
                        opts.anti_grid, opts.anti_grid_kernel,
                        opts.ag_centre_w, opts.ag_same_w, opts.ag_cross_w);
        }
    }

    if (opts.verbose) {
        std::printf("  Output:     %dx%d, %d-bit, clip=%s\n",
                    mono.width, mono.height, opts.output_bits,
                    opts.clip == raw_mono::ClipMode::clamp ? "clamp" : "scale");
    }

    // ── Compute DNG BaselineExposure ──
    // Auto-component: compensate for WB gain inflation of white_level.
    // After normalisation, white_level is scaled by max_gain, but the
    // average Bayer pixel (across RGGB) is scaled by avg_gain.  The
    // difference makes the image appear darker than expected in readers
    // that don't auto-expose (e.g. darktable).
    float auto_baseline = 0.0f;
    {
        float eff[4] = {1.0f, 1.0f, 1.0f, 1.0f};

        if (wb && wb_applied) {
            float divisor = 1.0f;
            switch (opts.norm_method) {
            case raw_mono::NormMethod::min_gain:
                divisor = wb[0];
                for (int c = 1; c < 4; ++c)
                    if (wb[c] > 0.0f && wb[c] < divisor) divisor = wb[c];
                break;
            case raw_mono::NormMethod::green:
                divisor = wb[1];
                if (divisor <= 0.0f) divisor = wb[3];
                break;
            }
            for (int c = 0; c < 4; ++c)
                eff[c] = wb[c] / divisor;
        }

        // For hybrid modes, the gain map doesn't inflate white_level,
        // so there's no filter-induced exposure compensation needed.
        if (!is_hybrid) {
            for (int c = 0; c < 4; ++c)
                eff[c] *= filter_weights[c];
        }

        float max_g = *std::max_element(eff, eff + 4);
        float avg_g = (eff[0] + eff[1] + eff[2] + eff[3]) / 4.0f;
        if (max_g > avg_g && avg_g > 0.0f)
            auto_baseline = std::log2f(max_g / avg_g);
    }

    float baseline_exp = auto_baseline + opts.baseline_exposure;

    if (opts.verbose) {
        std::printf("  Baseline:   auto=%.2f + user=%.2f = %.2f EV\n",
                    auto_baseline, opts.baseline_exposure, baseline_exp);
    }

    // ── Output ──
    try {
        if (opts.output_jpeg) {
            // JPEG pipeline: tone curve → gain map → clarity → sRGB gamma → JPEG
            raw_mono::ToneCurve tc;
            raw_mono::apply_tone_curve(mono, tc);
            // Apply deferred gain map in display-referred domain.
            // Tone curve has already operated on well-exposed neutral data,
            // so noise in attenuated-colour regions is not amplified.
            // Applied before clarity so local contrast sees the filtered
            // tonal distribution.
            if (!gain_map.empty()) {
                const float wl = mono.white_level;
                for (size_t i = 0; i < mono.data.size(); ++i) {
                    mono.data[i] *= gain_map[i];
                    mono.data[i] = std::clamp(mono.data[i], 0.0f, wl);
                }
            }
            if (opts.clarity != 0.0f)
                raw_mono::apply_clarity(mono, opts.clarity, opts.clarity_radius);
            raw_mono::apply_srgb_gamma(mono);
            raw_mono::write_jpeg(out_path.c_str(), mono, opts.jpeg_quality);
        } else {
            // DNG output (existing behaviour)
            raw_mono::write_dng(out_path.c_str(), mono, img,
                                opts.clip, opts.output_bits, baseline_exp);
            raw_mono::copy_exif(opts.input_path, out_path.c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error writing output: %s\n", e.what());
        return 1;
    }

    if (!opts.quiet) {
        std::printf("Output: %s\n", out_path.c_str());
    }

    return 0;
}
