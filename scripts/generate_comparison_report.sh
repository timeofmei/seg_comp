#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INPUT_ROOT="$REPO_ROOT/outputs/full_comparison_target"
OVERWRITE=false
REPORT_ARGS=()
METRICS_ARGS=()

usage() {
    cat <<'EOF'
用法：
  ./scripts/generate_comparison_report.sh [选项]

选项：
  --input-root PATH  全量结果目录，默认 outputs/full_comparison_target
  --report PATH      Markdown 报告路径，默认 <input-root>/comparison_report.md
  --metrics PATH     JSON 指标路径，默认 <input-root>/comparison_metrics.json
  --overwrite        覆盖已有报告
  -h, --help         显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-root)
            INPUT_ROOT="$2"
            shift 2
            ;;
        --report)
            REPORT_ARGS=(--report "$2")
            shift 2
            ;;
        --metrics)
            METRICS_ARGS=(--metrics "$2")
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

if [[ ! -d "$INPUT_ROOT" ]]; then
    echo "错误：结果目录不存在：$INPUT_ROOT" >&2
    exit 1
fi

OVERWRITE_ARGS=()
if [[ "$OVERWRITE" == true ]]; then
    OVERWRITE_ARGS=(--overwrite)
fi

conda run --no-capture-output -n segcomp-sam3 \
    python "$SCRIPT_DIR/analyze_full_comparison.py" \
    --input-root "$INPUT_ROOT" \
    "${REPORT_ARGS[@]}" \
    "${METRICS_ARGS[@]}" \
    "${OVERWRITE_ARGS[@]}"
