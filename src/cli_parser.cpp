#include "cli_parser.h"
#include "raw_mono/presets.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string_view>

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

bool parse_floats(const char* str, float* out, int n)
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

// Consume the next argument value; returns nullptr if missing.
static const char* next_arg(int argc, char* argv[], int& i, const char* opt)
{
    if (i + 1 >= argc) {
        std::fprintf(stderr, "Error: %s requires an argument.\n", opt);
        return nullptr;
    }
    return argv[++i];
}

// ── Usage / help ─────────────────────────────────────────────────────────

static void print_help(const char* prog)
{
    std::printf(
"chiaroscuro %s — Monochrome RAW processor\n"
"\n"
"Converts Bayer sensor RAW files and TIFF images to luminance-optimised\n"
"monochrome. Accepts RAW files (.CR3, .NEF, .ARW, ...) and TIFF files\n"
"(.tif, .tiff — 8/16/32-bit, RGB or grayscale).\n"
"\n"
"Usage: %s [OPTIONS] <input-file>\n"
"\n"
"OUTPUT:\n"
"  -o, --output <path>          Output file path\n"
"  --suffix <str>               Suffix for auto-named output (default: _mono)\n"
"  --jpeg                       Output JPEG instead of DNG\n"
"  --quality <n>                JPEG quality 1-100 (default: 92)\n"
"\n"
"EXPOSURE (JPEG only):\n"
"  --exposure <EV>              Manual exposure compensation in EV.\n"
"                               Disables auto-exposure. Negative values darken.\n"
"  --no-auto-exposure           Disable auto-exposure (legacy behaviour)\n"
"\n"
"PRESET:\n"
"  --preset <name>              Film simulation preset (default: standard for\n"
"                               JPEG/preview, flat otherwise).\n"
"                               Use --list-presets to see available presets.\n"
"\n"
"CONTRAST:\n"
"  --contrast <amount>          Global contrast (-1.0 to +1.0, default: from preset)\n"
"  --soft-contrast <amount>     Soft contrast S-curve (-1.0 to +1.0, default: 0)\n"
"  --tonal-shift <amount>       Tone-aware brightness (-1.0 to +1.0, default: 0)\n"
"                               Positive: lift shadows. Negative: darken highlights.\n"
"  --lift-whites <amount>       Push highlights brighter (0.0 to 2.0, default: 0)\n"
"  --deepen-blacks <amount>     Push shadows darker (0.0 to 2.0, default: 0)\n"
"\n"
"LOCAL CONTRAST:\n"
"  --fine-details <amount>      Fine detail enhancement (-1.0 to +1.0, halo-free)\n"
"  --local-contrast <amount>    Local contrast enhancement (-1.0 to +1.0, halo-free)\n"
"  --clarity <amount>           Local contrast / USM (-1.0 to +1.0, default: from preset)\n"
"  --clarity-radius <px>        Clarity blur radius (20-100, default: 60)\n"
"  --structure <amount>         Micro-contrast / structure (-1.0 to +1.0, default: 0)\n"
"  --structure-radius <px>      Structure blur radius (5-20, default: 10)\n"
"\n"
"FILM GRAIN:\n"
"  --grain <amount>             Grain amount (0.0 to 1.0, default: 0)\n"
"  --grain-size <permille>      Grain size in thousandths of the output (cropped)\n"
"                               frame width (0.2-3.0, default: 0.6)\n"
"  --grain-clumpiness <amount>  Clumping micro-structure (0.0 to 1.0, default: 0)\n"
"  --grain-tonal-bias <amount>  Lean grain into shadows (-1) or highlights (+1);\n"
"                               0 = the particle model alone (default: 0)\n"
"  --grain-seed <n>             RNG seed: 0=per-image hash (default: 0)\n"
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
"  --brightness <R,G,B>         Per-channel brightness EV offsets (comma-separated)\n"
"  --fusion <mode>              Demosaicer: rcd (default) | amaze-native |\n"
"                               ahd-native | bilinear | libraw | jddcnn |\n"
"                               native (legacy)\n"
"  --jddcnn-weights <path>     Path to jddcnn weight file (.dat)\n"
"  Legacy --fusion native only (ignored by other modes):\n"
"  --lum-weights <R,B>           Luminance weights R,B (default: 0.1095,0.0310)\n"
"  --refine-iters <N>            Green refinement iterations 0-3 (default: 2)\n"
"  --cfa-denoise / --no-cfa-denoise  CNN CFA denoiser (default: off, needs --noise-profile)\n"
"  --direction-cnn / --no-direction-cnn  CNN direction selection (default: off)\n"
"  --arthresh <f>                Ratio threshold for HA fallback (default: 0.8185)\n"
"  --homo-eps <f>                Homogeneity threshold (default: 0.1344)\n"
"  --xtalk-correct              Enable spectral crosstalk correction (default: on)\n"
"  --no-xtalk-correct           Disable spectral crosstalk correction\n"
"  --xtalk-strength <f>         Crosstalk coefficient scale 0-3 (default: 1.9717)\n"
"  --xtalk-edge-thresh <f>      Crosstalk edge rejection threshold 0-1 (default: 0.4640)\n"
"  --cd-sharpness <f>           Colour-diff interpolation 0-2 (default: 1.0,\n"
"                               0=bilinear, 1=cubic)\n"
"  --edge-gamma <f>             Edge-weight exponent 0.1-3.0 (default: 1.0,\n"
"                               >1=sharper, <1=smoother)\n"
"  --lpf-spread <f>             LPF kernel spread 0-3 (default: 1.0)\n"
"  --zipper-strength <f>        Zipper correction 0-1 (default: 1.0, native mode)\n"
"  --zipper-threshold <f>       Zipper edge threshold 0-0.1 (default: 0.01)\n"
"  --zipper-dominance <f>       Zipper direction dominance 0-1 (default: 0.5)\n"
"  --zipper-diag / --no-zipper-diag  Enable/disable diagonal zipper directions (default: off)\n"
"  --zipper-iters <N>           Zipper correction iterations 1-5 (default: 1)\n"
"  --clip <mode>                Highlight handling: clamp (default) | scale\n"
"  --output-bits <n>            Output bit depth: 16 (default) | 8\n"
"  -E, --baseline-exposure <EV> Additional DNG exposure offset (default: 0)\n"
"                               Added on top of auto-computed WB compensation.\n"
"                               Typical values: 1.5-2.5 for most cameras.\n"
"\n"
"SHARPENING:\n"
"  --pixel-sharpen <amount>     Noise-adaptive 3x3 pixel-scale sharpen after\n"
"                               demosaic, 0.0-0.4 (default: 0.3; 0 = off).\n"
"                               Skips areas where there is only noise.\n"
"  --capture-sharpen <sigma|auto> RL deconvolution PSF sigma (default: off)\n"
"                               Typical values: 0.5-1.5. 'auto' estimates\n"
"                               sigma from raw Bayer CFA data.\n"
"  --sharpen-iterations <n>     RL iterations (default: 5, range 1-100)\n"
"  --sharpen-damping <f>        Damping 0.0-1.0 (default: 0.0)\n"
"  --no-sharpen-mask            Disable noise-aware blend mask\n"
"  --sharpen-bilateral <f>      Bilateral range sigma 0.0-1.0 (default: 0.02)\n"
"                               Controls edge-aware halo suppression.\n"
"  --no-sharpen-bilateral       Disable bilateral adjoint (use plain Gaussian)\n"
"\n"
"DENOISE:\n"
"  --denoise [strength]         Enable denoising (optional strength 0-2,\n"
"                               default: 1.0)\n"
"  --denoise-mode <mode>        Algorithm: wavelet (default) | nlm | bm3d |\n"
"                               bm3d_gpu\n"
"  --no-denoise-edge-aware      Disable edge-aware wavelet decomposition\n"
"  --denoise-sigma <value>      Explicit noise sigma (implies --denoise).\n"
"                               Default: auto-estimated from noise profile or MAD.\n"
"  --nlm-patch <n>              NLM patch radius (default: 3, NLM mode only)\n"
"  --nlm-search <n>             NLM search radius (default: 10, NLM mode only)\n"
"\n"
"NOISE (off by default, useful for high-ISO files):\n"
"  --noise-profile [path]       Enable profiled noise reduction. Optional path to\n"
"                               noiseprofiles.json (auto-detected if omitted).\n"
"                               Enables channel noise equalisation (and noise-aware\n"
"                               thresholds in legacy --fusion native).\n"
"  --noise-sigma <n>            Noise threshold factor (default: 3.0, range 1-6)\n"
"  --noise-eq <strength>        Noise equalisation strength 0.0-1.0 (default: 0.5)\n"
"\n"
"DEHAZE:\n"
"  --dehaze [strength]          Enable haze removal (optional strength 0-1,\n"
"                               default: 0.5)\n"
"  --dehaze-distance <value>    Depth limit 0.0-1.0 (default: 0.2)\n"
"\n"
"LENS CORRECTION:\n"
"  --lens-correction            Enable LensFun profiled lens correction\n"
"                               (distortion + TCA; default: off)\n"
"  --no-lens-correction         Disable lens correction\n"
"\n"
"GEOMETRY:\n"
"  --rotate <degrees>           Rotation angle, range -45 to +45\n"
"  --perspective-v <value>      Vertical keystone, range -100 to +100\n"
"  --perspective-h <value>      Horizontal keystone, range -100 to +100\n"
"\n"
"PREVIEW:\n"
"  --no-gui                     Skip the preview window and write output\n"
"                               directly (headless mode).\n"
"\n"
"INFORMATION:\n"
"  --info                       Print RAW metadata and exit (no conversion)\n"
"  --list-filters               List available filter presets and exit\n"
"  --list-presets               List available film simulation presets and exit\n"
"\n"
"SIDECAR:\n"
"  --no-sidecar                 Do not load or save sidecar file\n"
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
    std::printf("chiaroscuro %s\n", VERSION);
}

void print_filter_list()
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

void print_preset_list()
{
    std::printf("Available presets:\n");

    std::string_view prev_category;
    for (const auto& p : raw_mono::all_presets) {
        if (p.category != prev_category) {
            std::printf("\n  [%.*s]\n",
                        static_cast<int>(p.category.size()), p.category.data());
            prev_category = p.category;
        }
        std::printf("    %-16.*s  %.*s\n",
                    static_cast<int>(p.name.size()), p.name.data(),
                    static_cast<int>(p.description.size()), p.description.data());
    }
}

// ── Argument parsing ─────────────────────────────────────────────────────

bool parse_args(int argc, char* argv[], Options& opts)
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
        if (arg == "--list-presets") {
            opts.list_presets = true;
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
            opts.cli_set.insert("output_jpeg");
            continue;
        }
        if (arg == "--no-gui") {
            opts.no_gui = true;
            continue;
        }
        if (arg == "--no-sidecar") {
            opts.no_sidecar = true;
            continue;
        }
        // ── Dehaze flags ──
        if (arg == "--dehaze") {
            opts.dehaze_strength = 0.5f;  // default when flag given without value
            // Optional strength argument
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                char* end = nullptr;
                float v = std::strtof(argv[i + 1], &end);
                if (end != argv[i + 1] && *end == '\0' && v >= 0.0f && v <= 1.0f) {
                    opts.dehaze_strength = v;
                    i++;
                }
            }
            opts.cli_set.insert("dehaze_strength");
            continue;
        }
        if (arg == "--dehaze-distance") {
            const char* val = next_arg(argc, argv, i, "--dehaze-distance");
            if (!val) return false;
            char* end = nullptr;
            opts.dehaze_distance = std::strtof(val, &end);
            if (end == val || opts.dehaze_distance < 0.0f || opts.dehaze_distance > 1.0f) {
                std::fprintf(stderr, "Error: --dehaze-distance must be 0.0-1.0.\n");
                return false;
            }
            opts.cli_set.insert("dehaze_distance");
            continue;
        }

        if (arg == "--no-lens-correction") {
            opts.lens_correction = false;
            opts.cli_set.insert("lens_correction");
            continue;
        }
        if (arg == "--lens-correction") {
            opts.lens_correction = true;
            opts.cli_set.insert("lens_correction");
            continue;
        }

        // ── Geometry flags ──
        if (arg == "--rotate") {
            const char* val = next_arg(argc, argv, i, "--rotate");
            if (!val) return false;
            opts.geometry.rotation = static_cast<float>(std::atof(val));
            opts.cli_set.insert("geometry");
            continue;
        }
        if (arg == "--perspective-v") {
            const char* val = next_arg(argc, argv, i, "--perspective-v");
            if (!val) return false;
            opts.geometry.perspective_v = static_cast<float>(std::atof(val));
            opts.cli_set.insert("geometry");
            continue;
        }
        if (arg == "--perspective-h") {
            const char* val = next_arg(argc, argv, i, "--perspective-h");
            if (!val) return false;
            opts.geometry.perspective_h = static_cast<float>(std::atof(val));
            opts.cli_set.insert("geometry");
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
            opts.cli_set.insert("wb_mode");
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
            opts.cli_set.insert("norm_method");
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
            opts.cli_set.insert("filter");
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
            opts.cli_set.insert("weights");
            continue;
        }
        if (arg == "--brightness") {
            const char* val = next_arg(argc, argv, i, "--brightness");
            if (!val) return false;
            float b[3];
            if (!parse_floats(val, b, 3)) {
                std::fprintf(stderr, "Error: --brightness expects 3 "
                             "comma-separated floats (R,G,B).\n");
                return false;
            }
            opts.channel_brightness[0] = b[0];
            opts.channel_brightness[1] = b[1];
            opts.channel_brightness[2] = b[2];
            opts.has_channel_brightness = true;
            opts.cli_set.insert("channel_brightness");
            continue;
        }
        if (arg == "--fusion") {
            const char* val = next_arg(argc, argv, i, "--fusion");
            if (!val) return false;
            if (std::strcmp(val, "libraw") == 0)
                opts.fusion = Options::FusionMode::libraw;
            else if (std::strcmp(val, "amaze-native") == 0)
                opts.fusion = Options::FusionMode::amaze_native;
            else if (std::strcmp(val, "ahd-native") == 0)
                opts.fusion = Options::FusionMode::ahd_native;
            else if (std::strcmp(val, "rcd") == 0)
                opts.fusion = Options::FusionMode::rcd;
            else if (std::strcmp(val, "native") == 0)
                opts.fusion = Options::FusionMode::native;
            else if (std::strcmp(val, "bilinear") == 0)
                opts.fusion = Options::FusionMode::bilinear;
            else if (std::strcmp(val, "jddcnn") == 0)
                opts.fusion = Options::FusionMode::jddcnn;
            else {
                std::fprintf(stderr, "Error: unknown --fusion mode '%s'"
                             " (use: native, rcd, ahd-native,"
                             " amaze-native, bilinear, libraw, jddcnn).\n", val);
                return false;
            }
            opts.cli_set.insert("fusion");
            continue;
        }
        if (arg == "--jddcnn-weights") {
            const char* val = next_arg(argc, argv, i, "--jddcnn-weights");
            if (!val) return false;
            opts.jddcnn_weights_path = val;
            opts.cli_set.insert("jddcnn_weights_path");
            continue;
        }
        if (arg == "--lum-weights") {
            const char* val = next_arg(argc, argv, i, "--lum-weights");
            if (!val) return false;
            float w[2];
            if (!parse_floats(val, w, 2)) {
                std::fprintf(stderr, "Error: --lum-weights expects 2 "
                             "comma-separated floats (R,B).\n");
                return false;
            }
            opts.native_params.lum_weight_r = w[0];
            opts.native_params.lum_weight_b = w[1];
            if (w[0] + w[1] >= 1.0f) {
                std::fprintf(stderr, "Error: --lum-weights R+B must be < 1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--refine-iters") {
            const char* val = next_arg(argc, argv, i, "--refine-iters");
            if (!val) return false;
            opts.native_params.refine_iters = std::atoi(val);
            if (opts.native_params.refine_iters < 0 || opts.native_params.refine_iters > 3) {
                std::fprintf(stderr, "Error: --refine-iters must be 0-3.\n");
                return false;
            }
            continue;
        }
        if (arg == "--cfa-denoise") {
            opts.native_params.cfa_denoise = true;
            continue;
        }
        if (arg == "--no-cfa-denoise") {
            opts.native_params.cfa_denoise = false;
            continue;
        }
        if (arg == "--direction-cnn") {
            opts.native_params.direction_cnn = true;
            continue;
        }
        if (arg == "--no-direction-cnn") {
            opts.native_params.direction_cnn = false;
            continue;
        }
        if (arg == "--arthresh") {
            const char* val = next_arg(argc, argv, i, "--arthresh");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.arthresh = std::strtof(val, &end);
            if (end == val || opts.native_params.arthresh < 0.0f
                           || opts.native_params.arthresh > 2.0f) {
                std::fprintf(stderr, "Error: --arthresh must be 0.0-2.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--homo-eps") {
            const char* val = next_arg(argc, argv, i, "--homo-eps");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.homo_eps = std::strtof(val, &end);
            if (end == val || opts.native_params.homo_eps < 0.0f
                           || opts.native_params.homo_eps > 1.0f) {
                std::fprintf(stderr, "Error: --homo-eps must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--xtalk-correct") {
            opts.native_params.xtalk_correct = true;
            continue;
        }
        if (arg == "--no-xtalk-correct") {
            opts.native_params.xtalk_correct = false;
            continue;
        }
        if (arg == "--xtalk-strength") {
            const char* val = next_arg(argc, argv, i, "--xtalk-strength");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.xtalk_strength = std::strtof(val, &end);
            if (end == val || opts.native_params.xtalk_strength < 0.0f
                           || opts.native_params.xtalk_strength > 3.0f) {
                std::fprintf(stderr, "Error: --xtalk-strength must be 0.0-3.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--xtalk-edge-thresh") {
            const char* val = next_arg(argc, argv, i, "--xtalk-edge-thresh");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.xtalk_edge_thresh = std::strtof(val, &end);
            if (end == val || opts.native_params.xtalk_edge_thresh < 0.0f
                           || opts.native_params.xtalk_edge_thresh > 1.0f) {
                std::fprintf(stderr, "Error: --xtalk-edge-thresh must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--cd-sharpness") {
            const char* val = next_arg(argc, argv, i, "--cd-sharpness");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.cd_sharpness = std::strtof(val, &end);
            if (end == val || opts.native_params.cd_sharpness < 0.0f
                           || opts.native_params.cd_sharpness > 2.0f) {
                std::fprintf(stderr, "Error: --cd-sharpness must be 0.0-2.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--edge-gamma") {
            const char* val = next_arg(argc, argv, i, "--edge-gamma");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.edge_gamma = std::strtof(val, &end);
            if (end == val || opts.native_params.edge_gamma < 0.1f
                           || opts.native_params.edge_gamma > 3.0f) {
                std::fprintf(stderr, "Error: --edge-gamma must be 0.1-3.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--lpf-spread") {
            const char* val = next_arg(argc, argv, i, "--lpf-spread");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.lpf_spread = std::strtof(val, &end);
            if (end == val || opts.native_params.lpf_spread < 0.0f
                           || opts.native_params.lpf_spread > 3.0f) {
                std::fprintf(stderr, "Error: --lpf-spread must be 0.0-3.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--zipper-strength") {
            const char* val = next_arg(argc, argv, i, "--zipper-strength");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.zipper_strength = std::strtof(val, &end);
            if (end == val || opts.native_params.zipper_strength < 0.0f
                           || opts.native_params.zipper_strength > 1.0f) {
                std::fprintf(stderr, "Error: --zipper-strength must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--zipper-threshold") {
            const char* val = next_arg(argc, argv, i, "--zipper-threshold");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.zipper_threshold = std::strtof(val, &end);
            if (end == val || opts.native_params.zipper_threshold < 0.0f
                           || opts.native_params.zipper_threshold > 0.1f) {
                std::fprintf(stderr, "Error: --zipper-threshold must be 0.0-0.1.\n");
                return false;
            }
            continue;
        }
        if (arg == "--zipper-dominance") {
            const char* val = next_arg(argc, argv, i, "--zipper-dominance");
            if (!val) return false;
            char* end = nullptr;
            opts.native_params.zipper_dominance = std::strtof(val, &end);
            if (end == val || opts.native_params.zipper_dominance < 0.0f
                           || opts.native_params.zipper_dominance > 1.0f) {
                std::fprintf(stderr, "Error: --zipper-dominance must be 0.0-1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--zipper-diag") {
            opts.native_params.zipper_diag = true;
            continue;
        }
        if (arg == "--no-zipper-diag") {
            opts.native_params.zipper_diag = false;
            continue;
        }
        if (arg == "--zipper-iters") {
            const char* val = next_arg(argc, argv, i, "--zipper-iters");
            if (!val) return false;
            opts.native_params.zipper_iters = std::atoi(val);
            if (opts.native_params.zipper_iters < 1 || opts.native_params.zipper_iters > 5) {
                std::fprintf(stderr, "Error: --zipper-iters must be 1-5.\n");
                return false;
            }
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
            opts.cli_set.insert("clip");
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
            opts.cli_set.insert("output_bits");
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
            opts.cli_set.insert("jpeg_quality");
            continue;
        }
        if (arg == "--preset") {
            const char* val = next_arg(argc, argv, i, "--preset");
            if (!val) return false;
            if (!raw_mono::find_preset(val)) {
                std::fprintf(stderr, "Error: unknown preset '%s'."
                             " Use --list-presets to see available presets.\n",
                             val);
                return false;
            }
            opts.preset_name = val;
            opts.cli_set.insert("preset");
            continue;
        }
        if (arg == "--contrast") {
            const char* val = next_arg(argc, argv, i, "--contrast");
            if (!val) return false;
            char* end = nullptr;
            opts.contrast = std::strtof(val, &end);
            if (end == val || opts.contrast < -1.0f || opts.contrast > 1.0f) {
                std::fprintf(stderr, "Error: --contrast must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_contrast = true;
            continue;
        }
        if (arg == "--soft-contrast") {
            const char* val = next_arg(argc, argv, i, "--soft-contrast");
            if (!val) return false;
            char* end = nullptr;
            opts.soft_contrast = std::strtof(val, &end);
            if (end == val || opts.soft_contrast < -1.0f || opts.soft_contrast > 1.0f) {
                std::fprintf(stderr, "Error: --soft-contrast must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_soft_contrast = true;
            continue;
        }
        if (arg == "--tonal-shift") {
            const char* val = next_arg(argc, argv, i, "--tonal-shift");
            if (!val) return false;
            char* end = nullptr;
            opts.tonal_shift = std::strtof(val, &end);
            if (end == val || opts.tonal_shift < -1.0f || opts.tonal_shift > 1.0f) {
                std::fprintf(stderr, "Error: --tonal-shift must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_tonal_shift = true;
            continue;
        }
        if (arg == "--lift-whites") {
            const char* val = next_arg(argc, argv, i, "--lift-whites");
            if (!val) return false;
            char* end = nullptr;
            opts.lift_whites = std::strtof(val, &end);
            if (end == val || opts.lift_whites < 0.0f || opts.lift_whites > 2.0f) {
                std::fprintf(stderr, "Error: --lift-whites must be 0.0 to 2.0.\n");
                return false;
            }
            opts.has_manual_lift_whites = true;
            continue;
        }
        if (arg == "--deepen-blacks") {
            const char* val = next_arg(argc, argv, i, "--deepen-blacks");
            if (!val) return false;
            char* end = nullptr;
            opts.deepen_blacks = std::strtof(val, &end);
            if (end == val || opts.deepen_blacks < 0.0f || opts.deepen_blacks > 2.0f) {
                std::fprintf(stderr, "Error: --deepen-blacks must be 0.0 to 2.0.\n");
                return false;
            }
            opts.has_manual_deepen_blacks = true;
            continue;
        }
        if (arg == "--fine-details") {
            const char* val = next_arg(argc, argv, i, "--fine-details");
            if (!val) return false;
            char* end = nullptr;
            opts.fine_details = std::strtof(val, &end);
            if (end == val || opts.fine_details < -1.0f || opts.fine_details > 1.0f) {
                std::fprintf(stderr, "Error: --fine-details must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_fine_details = true;
            continue;
        }
        if (arg == "--pixel-sharpen") {
            const char* val = next_arg(argc, argv, i, "--pixel-sharpen");
            if (!val) return false;
            char* end = nullptr;
            opts.pixel_sharpen = std::strtof(val, &end);
            if (end == val || opts.pixel_sharpen < 0.0f || opts.pixel_sharpen > 0.4f) {
                std::fprintf(stderr, "Error: --pixel-sharpen must be 0.0 to 0.4.\n");
                return false;
            }
            opts.has_manual_pixel_sharpen = true;
            continue;
        }
        if (arg == "--local-contrast") {
            const char* val = next_arg(argc, argv, i, "--local-contrast");
            if (!val) return false;
            char* end = nullptr;
            opts.local_contrast = std::strtof(val, &end);
            if (end == val || opts.local_contrast < -1.0f || opts.local_contrast > 1.0f) {
                std::fprintf(stderr, "Error: --local-contrast must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_local_contrast = true;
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
            opts.has_manual_clarity = true;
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
        if (arg == "--structure") {
            const char* val = next_arg(argc, argv, i, "--structure");
            if (!val) return false;
            char* end = nullptr;
            opts.structure = std::strtof(val, &end);
            if (end == val || opts.structure < -1.0f || opts.structure > 1.0f) {
                std::fprintf(stderr, "Error: --structure must be -1.0 to +1.0.\n");
                return false;
            }
            opts.has_manual_structure = true;
            continue;
        }
        if (arg == "--structure-radius") {
            const char* val = next_arg(argc, argv, i, "--structure-radius");
            if (!val) return false;
            char* end = nullptr;
            opts.structure_radius = std::strtof(val, &end);
            if (end == val || opts.structure_radius < 1.0f || opts.structure_radius > 100.0f) {
                std::fprintf(stderr, "Error: --structure-radius must be 1-100.\n");
                return false;
            }
            continue;
        }
        if (arg == "--grain") {
            const char* val = next_arg(argc, argv, i, "--grain");
            if (!val) return false;
            char* end = nullptr;
            opts.grain_amount = std::strtof(val, &end);
            if (end == val || opts.grain_amount < 0.0f || opts.grain_amount > 1.0f) {
                std::fprintf(stderr, "Error: --grain must be 0.0 to 1.0.\n");
                return false;
            }
            opts.has_manual_grain = true;
            continue;
        }
        if (arg == "--grain-size") {
            const char* val = next_arg(argc, argv, i, "--grain-size");
            if (!val) return false;
            char* end = nullptr;
            float permille = std::strtof(val, &end);
            if (end == val || permille < 0.2f || permille > 3.0f) {
                std::fprintf(stderr, "Error: --grain-size must be 0.2 to 3.0.\n");
                return false;
            }
            opts.grain_size = permille * 0.001f;
            continue;
        }
        if (arg == "--grain-clumpiness") {
            const char* val = next_arg(argc, argv, i, "--grain-clumpiness");
            if (!val) return false;
            char* end = nullptr;
            opts.grain_clumpiness = std::strtof(val, &end);
            if (end == val || opts.grain_clumpiness < 0.0f || opts.grain_clumpiness > 1.0f) {
                std::fprintf(stderr, "Error: --grain-clumpiness must be 0.0 to 1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--grain-tonal-bias") {
            const char* val = next_arg(argc, argv, i, "--grain-tonal-bias");
            if (!val) return false;
            char* end = nullptr;
            opts.grain_tonal_bias = std::strtof(val, &end);
            if (end == val || opts.grain_tonal_bias < -1.0f || opts.grain_tonal_bias > 1.0f) {
                std::fprintf(stderr, "Error: --grain-tonal-bias must be -1.0 to 1.0.\n");
                return false;
            }
            continue;
        }
        if (arg == "--grain-seed") {
            const char* val = next_arg(argc, argv, i, "--grain-seed");
            if (!val) return false;
            char* end = nullptr;
            long v = std::strtol(val, &end, 10);
            if (end == val || v < 0) {
                std::fprintf(stderr, "Error: --grain-seed must be a non-negative integer.\n");
                return false;
            }
            opts.grain_seed = static_cast<uint32_t>(v);
            continue;
        }
        if (arg == "--exposure") {
            const char* val = next_arg(argc, argv, i, "--exposure");
            if (!val) return false;
            char* end = nullptr;
            opts.exposure_ev = std::strtof(val, &end);
            if (end == val) {
                std::fprintf(stderr, "Error: --exposure requires a number (EV).\n");
                return false;
            }
            opts.has_manual_exposure = true;
            continue;
        }
        if (arg == "--no-auto-exposure") {
            opts.no_auto_exposure = true;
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
            opts.cli_set.insert("baseline_exposure");
            continue;
        }
        if (arg == "--noise-profile") {
            opts.noise_profile = true;
            // Optional path argument: use next arg if it doesn't look like a flag
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                opts.noise_profile_path = argv[++i];
            }
            opts.cli_set.insert("noise_profile");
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
            opts.cli_set.insert("noise_sigma");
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
            opts.cli_set.insert("noise_eq");
            continue;
        }
        if (arg == "--denoise") {
            opts.denoise = true;
            // Optional strength argument: use next arg if it doesn't look like a flag
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                char* end = nullptr;
                float v = std::strtof(argv[i + 1], &end);
                if (end != argv[i + 1] && *end == '\0' && v >= 0.0f && v <= 2.0f) {
                    opts.denoise_strength = v;
                    i++;
                }
            }
            opts.cli_set.insert("denoise");
            opts.cli_set.insert("denoise_strength");
            continue;
        }
        if (arg == "--denoise-sigma") {
            const char* val = next_arg(argc, argv, i, "--denoise-sigma");
            if (!val) return false;
            char* end = nullptr;
            opts.denoise_sigma = std::strtof(val, &end);
            if (end == val || opts.denoise_sigma < 0.0f) {
                std::fprintf(stderr, "Error: --denoise-sigma must be >= 0.\n");
                return false;
            }
            opts.denoise = true;  // implies --denoise
            opts.cli_set.insert("denoise");
            opts.cli_set.insert("denoise_sigma");
            continue;
        }
        if (arg == "--denoise-mode") {
            const char* val = next_arg(argc, argv, i, "--denoise-mode");
            if (!val) return false;
            if (std::strcmp(val, "wavelet") == 0)
                opts.denoise_mode = raw_mono::DenoiseMode::wavelet;
            else if (std::strcmp(val, "nlm") == 0)
                opts.denoise_mode = raw_mono::DenoiseMode::nlm;
            else if (std::strcmp(val, "bm3d") == 0)
                opts.denoise_mode = raw_mono::DenoiseMode::bm3d;
            else if (std::strcmp(val, "bm3d_gpu") == 0)
                opts.denoise_mode = raw_mono::DenoiseMode::bm3d_gpu;
            else {
                std::fprintf(stderr, "Error: unknown --denoise-mode '%s'"
                             " (use: wavelet, nlm, bm3d, bm3d_gpu).\n", val);
                return false;
            }
            opts.denoise = true;  // implies --denoise
            opts.cli_set.insert("denoise");
            opts.cli_set.insert("denoise_mode");
            continue;
        }
        if (arg == "--denoise-edge-aware") {
            opts.denoise_edge_aware = true;
            opts.cli_set.insert("denoise_edge_aware");
            continue;
        }
        if (arg == "--no-denoise-edge-aware") {
            opts.denoise_edge_aware = false;
            opts.cli_set.insert("denoise_edge_aware");
            continue;
        }
        if (arg == "--nlm-patch") {
            const char* val = next_arg(argc, argv, i, "--nlm-patch");
            if (!val) return false;
            opts.nlm_patch = std::atoi(val);
            if (opts.nlm_patch < 1 || opts.nlm_patch > 10) {
                std::fprintf(stderr, "Error: --nlm-patch must be 1-10.\n");
                return false;
            }
            continue;
        }
        if (arg == "--nlm-search") {
            const char* val = next_arg(argc, argv, i, "--nlm-search");
            if (!val) return false;
            opts.nlm_search = std::atoi(val);
            if (opts.nlm_search < 1 || opts.nlm_search > 30) {
                std::fprintf(stderr, "Error: --nlm-search must be 1-30.\n");
                return false;
            }
            continue;
        }
        if (arg == "--capture-sharpen") {
            const char* val = next_arg(argc, argv, i, "--capture-sharpen");
            if (!val) return false;
            opts.sharpen = true;
            if (std::strcmp(val, "auto") == 0) {
                opts.sharpen_sigma = 0.0f;  // 0 = auto
            } else {
                char* end = nullptr;
                opts.sharpen_sigma = std::strtof(val, &end);
                if (end == val || opts.sharpen_sigma < 0.0f) {
                    std::fprintf(stderr, "Error: --capture-sharpen must be"
                                 " 'auto' or >= 0.\n");
                    return false;
                }
            }
            opts.cli_set.insert("sharpen");
            opts.cli_set.insert("sharpen_sigma");
            continue;
        }
        if (arg == "--no-sharpen-mask") {
            opts.no_sharpen_mask = true;
            opts.cli_set.insert("no_sharpen_mask");
            continue;
        }
        if (arg == "--sharpen-bilateral") {
            const char* val = next_arg(argc, argv, i, "--sharpen-bilateral");
            if (!val) return false;
            char* end = nullptr;
            opts.sharpen_range_sigma = std::strtof(val, &end);
            if (end == val || opts.sharpen_range_sigma < 0.0f || opts.sharpen_range_sigma > 1.0f) {
                std::fprintf(stderr, "Error: --sharpen-bilateral must be 0.0-1.0.\n");
                return false;
            }
            opts.cli_set.insert("sharpen_range_sigma");
            continue;
        }
        if (arg == "--no-sharpen-bilateral") {
            opts.sharpen_range_sigma = 0.0f;
            opts.cli_set.insert("sharpen_range_sigma");
            continue;
        }
        if (arg == "--sharpen-iterations") {
            const char* val = next_arg(argc, argv, i, "--sharpen-iterations");
            if (!val) return false;
            opts.sharpen_iterations = std::atoi(val);
            if (opts.sharpen_iterations < 1 || opts.sharpen_iterations > 100) {
                std::fprintf(stderr, "Error: --sharpen-iterations must be 1-100.\n");
                return false;
            }
            opts.cli_set.insert("sharpen_iterations");
            continue;
        }
        if (arg == "--sharpen-damping") {
            const char* val = next_arg(argc, argv, i, "--sharpen-damping");
            if (!val) return false;
            char* end = nullptr;
            opts.sharpen_damping = std::strtof(val, &end);
            if (end == val || opts.sharpen_damping < 0.0f || opts.sharpen_damping > 1.0f) {
                std::fprintf(stderr, "Error: --sharpen-damping must be 0.0-1.0.\n");
                return false;
            }
            opts.cli_set.insert("sharpen_damping");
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

    // Infer --jpeg from output file extension if not explicitly set
    if (!opts.output_jpeg && opts.output_path) {
        const char* dot = std::strrchr(opts.output_path, '.');
        if (dot && (std::strcmp(dot, ".jpg") == 0 || std::strcmp(dot, ".jpeg") == 0 ||
                    std::strcmp(dot, ".JPG") == 0 || std::strcmp(dot, ".JPEG") == 0)) {
            opts.output_jpeg = true;
        }
    }

    return true;
}

// ── --info command ───────────────────────────────────────────────────────

void print_info(const raw_mono::RawImage& img)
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
    if (!img.lens_model.empty())
        std::printf("Lens:         %s %s\n",
                    img.lens_make.c_str(), img.lens_model.c_str());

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
