#!/bin/bash
# Generate preview_shaders.h from GLSL sources.
# Produces SPIR-V bytecode arrays and MSL source string literals.
#
# Requirements: glslc (Vulkan SDK), spirv-cross
# Usage: cd src/shaders && ./compile_shaders.sh

set -euo pipefail

OUTFILE="../preview_shaders.h"

# Check tools
for tool in glslc spirv-cross; do
    if ! command -v "$tool" &>/dev/null; then
        echo "Error: $tool not found in PATH" >&2
        exit 1
    fi
done

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

# Shader list: name, source file, stage (for spirv-cross)
SHADERS=(
    "preview_vert:preview.vert:vert"
    "preview_frag:preview.frag:frag"
    "tone_comp:tone.comp:comp"
    "box_blur_comp:box_blur.comp:comp"
    "geometry_warp_comp:geometry_warp.comp:comp"
    "display_chain_comp:display_chain.comp:comp"
    "usm_base_comp:usm_base.comp:comp"
    "histogram_comp:histogram.comp:comp"
    "pyramid_downsample_comp:pyramid_downsample.comp:comp"
    "pyramid_upsample_comp:pyramid_upsample.comp:comp"
    "lightness_comp:lightness.comp:comp"
    "fourier_sincos_comp:fourier_sincos.comp:comp"
    "fourier_init_laplacian_comp:fourier_init_laplacian.comp:comp"
    "fourier_boost_comp:fourier_boost.comp:comp"
    "fourier_accumulate_comp:fourier_accumulate.comp:comp"
    "pyramid_reconstruct_comp:pyramid_reconstruct.comp:comp"
    "atrous_b3_comp:atrous_b3.comp:comp"
    "wavelet_detail_accum_comp:wavelet_detail_accum.comp:comp"
    "atrous_b3_eaw_comp:atrous_b3_eaw.comp:comp"
    "chroma_dn_detail_reduce_comp:chroma_dn_detail_reduce.comp:comp"
    "chroma_dn_reduce_sq_comp:chroma_dn_reduce_sq.comp:comp"
    "chroma_dn_threshold_accum_comp:chroma_dn_threshold_accum.comp:comp"
    "chroma_dn_clear_comp:chroma_dn_clear.comp:comp"
    "chroma_dn_tex_to_buf_comp:chroma_dn_tex_to_buf.comp:comp"
)

# Compile GLSL -> SPIR-V -> MSL
for entry in "${SHADERS[@]}"; do
    IFS=: read -r name src stage <<< "$entry"
    echo "  $src -> SPIR-V + MSL"
    glslc -o "$TMPDIR/$name.spv" "$src"
    spirv-cross --msl "$TMPDIR/$name.spv" \
        --msl-version 20100 \
        --msl-decoration-binding \
        --rename-entry-point main main0 "$stage" \
        > "$TMPDIR/$name.metal"
done

# Helper: emit a C byte array from a binary file
emit_spv_array() {
    local varname="$1" file="$2"
    echo "static constexpr uint8_t ${varname}[] = {"
    xxd -i < "$file" | sed 's/^/    /'
    echo "};"
    echo "static constexpr size_t ${varname}_len = sizeof(${varname});"
}

# Helper: emit a C string literal from a text file
emit_msl_string() {
    local varname="$1" file="$2"
    echo "static constexpr char ${varname}[] ="
    while IFS= read -r line; do
        # Escape backslashes and quotes
        line="${line//\\/\\\\}"
        line="${line//\"/\\\"}"
        echo "    \"${line}\\n\""
    done < "$file"
    echo ";"
}

# Generate header
{
    echo "#pragma once"
    echo "// Auto-generated from GLSL sources. Do not edit manually."
    echo "// Regenerate with: cd src/shaders && ./compile_shaders.sh"
    echo "//"
    echo "// Sources: preview.vert, preview.frag, tone.comp, box_blur.comp, geometry_warp.comp, display_chain.comp, histogram.comp"
    echo ""
    echo "#include <cstddef>"
    echo "#include <cstdint>"
    echo ""
    echo "// ── SPIR-V bytecode (Vulkan / Linux) ──"
    echo ""
    for entry in "${SHADERS[@]}"; do
        IFS=: read -r name src stage <<< "$entry"
        emit_spv_array "${name}_spv" "$TMPDIR/$name.spv"
        echo ""
    done

    echo "// ── MSL source (Metal / macOS) ──"
    echo ""
    for entry in "${SHADERS[@]}"; do
        IFS=: read -r name src stage <<< "$entry"
        emit_msl_string "${name}_msl" "$TMPDIR/$name.metal"
        echo ""
    done
} > "$OUTFILE"

echo "Generated $OUTFILE"
