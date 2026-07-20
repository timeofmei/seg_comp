#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="all"
IMAGE_ROOT="$REPO_ROOT/data/80vp/first_frame_static/images"
TARGET_CLASS_CONFIG="$REPO_ROOT/config/full_comparison_targets.txt"
TARGET_CLASSES=""
OUTPUT_ROOT="$REPO_ROOT/outputs/full_comparison_target"
OVERWRITE=false

if [[ ! -f "$TARGET_CLASS_CONFIG" ]]; then
    echo "错误：目标类别配置不存在：$TARGET_CLASS_CONFIG" >&2
    exit 1
fi
TARGET_CLASSES="$(< "$TARGET_CLASS_CONFIG")"

usage() {
    cat <<'EOF'
用法：
  ./scripts/run_full_comparison.sh [选项]

选项：
  --model NAME       all、sam3、grounded-sam2 或 mask2former，默认 all
  --image-root PATH  图片目录，默认 data/80vp/first_frame_static/images
  --classes TEXT     逗号分隔的统一目标类别，默认读取 config/full_comparison_targets.txt
  --output-root PATH 输出目录，默认 outputs/full_comparison_target
  --overwrite        允许复用已有输出目录
  -h, --help         显示帮助

该脚本每个模型只加载一次，然后处理每个 cam_*/frame_00000.jpg。
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --image-root)
            IMAGE_ROOT="$2"
            shift 2
            ;;
        --classes)
            TARGET_CLASSES="$2"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "未知选项：$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$MODEL" in
    all|sam3|grounded-sam2|mask2former)
        ;;
    *)
        echo "错误：--model 必须是 all、sam3、grounded-sam2 或 mask2former。" >&2
        exit 2
        ;;
esac

if [[ ! -d "$IMAGE_ROOT" ]]; then
    echo "错误：图片目录不存在：$IMAGE_ROOT" >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "错误：找不到 conda。" >&2
    exit 1
fi

OVERWRITE_ARGS=()
if [[ "$OVERWRITE" == true ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi

run_sam3() {
    conda run --no-capture-output -n segcomp-sam3 \
        python "$SCRIPT_DIR/run_sam3_comparison.py" \
        --image-root "$IMAGE_ROOT" \
        --checkpoint "$REPO_ROOT/projects/sam3/checkpoints/sam3.pt" \
        --classes "$TARGET_CLASSES" \
        --output-root "$OUTPUT_ROOT/sam3" \
        "${OVERWRITE_ARGS[@]}"
}

run_grounded_sam2() {
    conda run --no-capture-output -n segcomp-grounded-sam2-5090 \
        python "$SCRIPT_DIR/run_grounded_sam2_comparison.py" \
        --image-root "$IMAGE_ROOT" \
        --classes "$TARGET_CLASSES" \
        --output-root "$OUTPUT_ROOT/grounded-sam2" \
        "${OVERWRITE_ARGS[@]}"
}

run_mask2former() {
    conda run --no-capture-output -n segcomp-mask2former-5090 \
        python "$SCRIPT_DIR/run_mask2former_comparison.py" \
        --image-root "$IMAGE_ROOT" \
        --classes "$TARGET_CLASSES" \
        --output-root "$OUTPUT_ROOT/mask2former" \
        "${OVERWRITE_ARGS[@]}"
}

case "$MODEL" in
    sam3)
        run_sam3
        ;;
    grounded-sam2)
        run_grounded_sam2
        ;;
    mask2former)
        run_mask2former
        ;;
    all)
        run_sam3
        run_grounded_sam2
        run_mask2former
        ;;
esac

echo "Full comparison completed: $OUTPUT_ROOT"
