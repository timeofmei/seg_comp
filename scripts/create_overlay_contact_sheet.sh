#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# This script only combines existing overlay images; it does not run inference.
CONDA_BASE="$(conda info --base 2>/dev/null)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate segcomp

INPUT_ROOT="${ROOT_DIR}/outputs/full_comparison_target"
OUTPUT_ROOT="${INPUT_ROOT}/overlay_comparison"
CAMERAS=(cam_20 cam_40 cam_80)
MODELS=(sam3 grounded-sam2 mask2former)
TILE_WIDTH=600
TILE_HEIGHT=800
OVERWRITE=0

usage() {
    cat <<'EOF'
Usage: scripts/create_overlay_contact_sheet.sh [options]

Combine existing model overlay.png files for three camera viewpoints.
The columns are ordered: SAM3 | Grounded SAM2 | Mask2Former.

Options:
  --cameras LIST       Comma-separated camera names (default: cam_20,cam_40,cam_80)
  --input-root DIR     Full comparison result directory
  --output-root DIR    Directory for the combined images
  --width N            Width of each tile (default: 600)
  --height N           Height of each tile (default: 800)
  --overwrite          Replace existing generated images
  -h, --help           Show this help
EOF
}

die() {
    echo "Error: $*" >&2
    exit 1
}

is_positive_integer() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

while (($# > 0)); do
    case "$1" in
        --cameras)
            (($# >= 2)) || die "--cameras requires a value"
            IFS=',' read -r -a CAMERAS <<< "$2"
            shift 2
            ;;
        --input-root)
            (($# >= 2)) || die "--input-root requires a value"
            INPUT_ROOT="$(realpath -m -- "$2")"
            shift 2
            ;;
        --output-root)
            (($# >= 2)) || die "--output-root requires a value"
            OUTPUT_ROOT="$(realpath -m -- "$2")"
            shift 2
            ;;
        --width)
            (($# >= 2)) || die "--width requires a value"
            TILE_WIDTH="$2"
            shift 2
            ;;
        --height)
            (($# >= 2)) || die "--height requires a value"
            TILE_HEIGHT="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

((${#CAMERAS[@]} == 3)) || die "exactly three cameras are required"
is_positive_integer "$TILE_WIDTH" || die "--width must be a positive integer"
is_positive_integer "$TILE_HEIGHT" || die "--height must be a positive integer"

for camera in "${CAMERAS[@]}"; do
    row_path="${OUTPUT_ROOT}/${camera}_horizontal.png"

    for model in "${MODELS[@]}"; do
        source_image="${INPUT_ROOT}/${model}/${camera}/overlay.png"
        [[ -f "$source_image" ]] || die "missing overlay: $source_image"
    done

    if (( ! OVERWRITE )) && [[ -e "$row_path" ]]; then
        die "output exists (use --overwrite): $row_path"
    fi
done

CONTACT_SHEET="${OUTPUT_ROOT}/contact_sheet.png"
if (( ! OVERWRITE )) && [[ -e "$CONTACT_SHEET" ]]; then
    die "output exists (use --overwrite): $CONTACT_SHEET"
fi

mkdir -p -- "$OUTPUT_ROOT"

python - "$INPUT_ROOT" "$OUTPUT_ROOT" "$TILE_WIDTH" "$TILE_HEIGHT" \
    "${CAMERAS[@]}" <<'PY'
import sys
from pathlib import Path

from PIL import Image


input_root = Path(sys.argv[1])
output_root = Path(sys.argv[2])
tile_width = int(sys.argv[3])
tile_height = int(sys.argv[4])
cameras = sys.argv[5:8]
models = ("sam3", "grounded-sam2", "mask2former")


def make_tile(image_path: Path) -> Image.Image:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (tile_width, tile_height), "black")
    offset = ((tile_width - image.width) // 2, (tile_height - image.height) // 2)
    tile.paste(image, offset)
    return tile


rows = []
for camera in cameras:
    row = Image.new("RGB", (3 * tile_width, tile_height), "black")
    for model_index, model in enumerate(models):
        source_path = input_root / model / camera / "overlay.png"
        row.paste(make_tile(source_path), (model_index * tile_width, 0))
    row_path = output_root / f"{camera}_horizontal.png"
    row.save(row_path)
    rows.append(row)
    print(f"Created {row_path}")

contact_sheet = Image.new("RGB", (3 * tile_width, 3 * tile_height), "black")
for row_index, row in enumerate(rows):
    contact_sheet.paste(row, (0, row_index * tile_height))
contact_sheet.save(output_root / "contact_sheet.png")
print(f"Created {output_root / 'contact_sheet.png'}")
print("Column order: SAM3 | Grounded SAM2 | Mask2Former")
print(f"Viewpoints: {', '.join(cameras)}")
PY
