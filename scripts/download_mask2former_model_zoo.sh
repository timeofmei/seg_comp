#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_ZOO="$REPO_ROOT/projects/mask2former/MODEL_ZOO.md"
CHECKPOINT_DIR="$REPO_ROOT/projects/mask2former/checkpoints"
MAX_RETRIES="${MAX_RETRIES:-10}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-2}"

if ! command -v wget >/dev/null 2>&1; then
    echo "错误：找不到 wget。" >&2
    exit 1
fi

if [[ ! -f "$MODEL_ZOO" ]]; then
    echo "错误：找不到 $MODEL_ZOO" >&2
    exit 1
fi

if [[ ! "$MAX_RETRIES" =~ ^[1-9][0-9]*$ ]] || [[ ! "$RETRY_DELAY_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "错误：MAX_RETRIES 必须为正整数，RETRY_DELAY_SECONDS 必须为非负整数。" >&2
    exit 1
fi

mkdir -p "$CHECKPOINT_DIR"

mapfile -t URLS < <(
    grep -oE 'https://dl\.fbaipublicfiles\.com/[^" ]+/model_final_[^" ]+\.pkl' "$MODEL_ZOO" \
        | sort -u
)

if [[ "${#URLS[@]}" -eq 0 ]]; then
    echo "错误：MODEL_ZOO.md 中没有找到 model_final_*.pkl 下载链接。" >&2
    exit 1
fi

echo "将下载 ${#URLS[@]} 个 Mask2Former model_final checkpoint："
printf '  %s\n' "${URLS[@]}"
echo "保存目录：$CHECKPOINT_DIR"

download_with_retry() {
    local url="$1"
    local attempt=1

    while (( attempt <= MAX_RETRIES )); do
        echo "下载尝试 ${attempt}/${MAX_RETRIES}：$url"
        if wget \
            --continue \
            --tries=1 \
            --timeout=60 \
            --directory-prefix="$CHECKPOINT_DIR" \
            "$url"; then
            return 0
        fi

        if (( attempt == MAX_RETRIES )); then
            echo "错误：重试 ${MAX_RETRIES} 次后仍无法下载：$url" >&2
            return 1
        fi

        local delay=$((RETRY_DELAY_SECONDS * attempt))
        echo "下载失败，将在 ${delay} 秒后重试。" >&2
        sleep "$delay"
        attempt=$((attempt + 1))
    done
}

for url in "${URLS[@]}"; do
    download_with_retry "$url"
done

echo "下载完成。"
