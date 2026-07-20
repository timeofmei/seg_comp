#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="all"
IMAGE="$REPO_ROOT/data/80vp/first_frame_static/images/cam_1/frame_00000.jpg"
PROMPT="person."
OUTPUT_ROOT="$REPO_ROOT/outputs/smoke/cam_1"

usage() {
    cat <<'EOF'
用法：
  ./scripts/run_single_image_smoke_test.sh [选项]

选项：
  --model NAME       all、sam3、grounded-sam2 或 mask2former，默认 all
  --image PATH       输入图片，默认 data/80vp/first_frame_static/images/cam_1/frame_00000.jpg
  --prompt TEXT      SAM3/Grounded SAM2 prompt，默认 "person."
  --output-root PATH 输出根目录，默认 outputs/smoke/cam_1
  -h, --help         显示帮助

该脚本会显式调用三个独立 Conda 环境，但不会自动下载模型权重。
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --image)
            IMAGE="$2"
            shift 2
            ;;
        --prompt)
            PROMPT="$2"
            shift 2
            ;;
        --output-root)
            OUTPUT_ROOT="$2"
            shift 2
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

if [[ ! -f "$IMAGE" ]]; then
    echo "错误：输入图片不存在：$IMAGE" >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "错误：找不到 conda。" >&2
    exit 1
fi

run_sam3() {
    conda run --no-capture-output -n segcomp-sam3 \
        python "$SCRIPT_DIR/smoke_test_sam3.py" \
        --image "$IMAGE" \
        --checkpoint "$REPO_ROOT/projects/sam3/checkpoints/sam3.pt" \
        --prompt "$PROMPT" \
        --output-dir "$OUTPUT_ROOT/sam3"
}

run_grounded_sam2() {
    conda run --no-capture-output -n segcomp-grounded-sam2-5090 \
        python "$SCRIPT_DIR/smoke_test_grounded_sam2.py" \
        --image "$IMAGE" \
        --prompt "$PROMPT" \
        --output-dir "$OUTPUT_ROOT/grounded-sam2"
}

run_mask2former() {
    conda run --no-capture-output -n segcomp-mask2former-5090 \
        python "$SCRIPT_DIR/smoke_test_mask2former.py" \
        --image "$IMAGE" \
        --output-dir "$OUTPUT_ROOT/mask2former"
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

echo "单图 smoke test 完成，结果目录：$OUTPUT_ROOT"
