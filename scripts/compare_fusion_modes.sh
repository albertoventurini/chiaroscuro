#!/usr/bin/env bash
# Compare native vs libraw fusion modes across a set of RAW files.
#
# Usage:
#   scripts/compare_fusion_modes.sh [--crop x,y,w,h] [--json] [--raw-dir DIR]
#
# Produces JPEG outputs for each mode, then runs compare_images.py
# on each pair. Prints a summary table at the end.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
RAW_MONO="$REPO_DIR/build/raw-mono"
COMPARE="$REPO_DIR/scripts/compare_images.py"

RAW_DIR="/home/alberto/Pictures/raw-monochrome"
CROP=""
JSON_FLAG=""
EXTRA_NATIVE_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --crop)
            CROP="$2"; shift 2 ;;
        --json)
            JSON_FLAG="--json"; shift ;;
        --raw-dir)
            RAW_DIR="$2"; shift 2 ;;
        --native-args)
            EXTRA_NATIVE_ARGS="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ ! -x "$RAW_MONO" ]]; then
    echo "Error: $RAW_MONO not found. Run 'cmake --build build' first." >&2
    exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

# Collect RAW files
mapfile -t RAW_FILES < <(find "$RAW_DIR" -maxdepth 1 \( -name '*.ORF' -o -name '*.CR2' -o -name '*.cr2' -o -name '*.orf' \) | sort)

if [[ ${#RAW_FILES[@]} -eq 0 ]]; then
    echo "No RAW files found in $RAW_DIR" >&2
    exit 1
fi

echo "Found ${#RAW_FILES[@]} RAW files in $RAW_DIR"
echo "Output directory: $TMPDIR"
echo ""

CROP_ARG=""
if [[ -n "$CROP" ]]; then
    CROP_ARG="--crop $CROP"
    echo "Crop region: $CROP"
    echo ""
fi

# Process each file
for raw in "${RAW_FILES[@]}"; do
    base=$(basename "$raw" | sed 's/\.[^.]*$//')
    echo "--- $base ---"

    native_out="$TMPDIR/${base}_native.jpg"
    libraw_out="$TMPDIR/${base}_libraw.jpg"

    # Run native fusion
    echo -n "  native... "
    # shellcheck disable=SC2086
    "$RAW_MONO" --fusion native --jpeg -o "$native_out" -q $EXTRA_NATIVE_ARGS "$raw" 2>&1 | grep -v '^$' || true
    echo "done"

    # Run libraw fusion
    echo -n "  libraw... "
    "$RAW_MONO" --fusion libraw --jpeg -o "$libraw_out" -q "$raw" 2>&1 | grep -v '^$' || true
    echo "done"

    # Compare
    echo "  comparing..."
    # shellcheck disable=SC2086
    python3 "$COMPARE" $CROP_ARG $JSON_FLAG "$native_out" "$libraw_out"
    echo ""
done
