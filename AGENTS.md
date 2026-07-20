# 运行说明

本仓库用于比较 SAM 3、Grounded SAM 2 和 Mask2Former 在 `data/80vp` 上的单图分割结果。

## 环境与权重

- SAM 3：`segcomp-sam3`，Python 3.12，PyTorch 2.10.0+cu128；权重为 `projects/sam3/checkpoints/sam3.pt`。
- Grounded SAM 2：`segcomp-grounded-sam2-5090`，Python 3.10，PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128；SAM 2 权重放在 `projects/grounded-sam2/checkpoints/`，Grounding DINO 权重放在 `projects/grounded-sam2/gdino_checkpoints/`。
- Mask2Former：`segcomp-mask2former-5090`，Python 3.10，PyTorch 2.7.1+cu128；权重放在 `projects/mask2former/checkpoints/`，配置和权重对应关系参考 `projects/mask2former/MODEL_ZOO.md`。

SAM 3 checkpoint 必须使用本地文件，不从 Hugging Face 下载。Grounded SAM 2 允许按上游实现从 Hugging Face 加载 `bert-base-uncased`。

## 单图 smoke test

默认输入图片为：

```text
data/80vp/first_frame_static/images/cam_1/frame_00000.jpg
```

运行全部模型：

```bash
./scripts/run_single_image_smoke_test.sh --model all
```

单独运行模型：

```bash
./scripts/run_single_image_smoke_test.sh --model sam3
./scripts/run_single_image_smoke_test.sh --model grounded-sam2 --prompt "person."
./scripts/run_single_image_smoke_test.sh --model mask2former
```

自定义图片、prompt 和输出目录：

```bash
./scripts/run_single_image_smoke_test.sh \
  --model grounded-sam2 \
  --image data/80vp/first_frame_static/images/cam_1/frame_00000.jpg \
  --prompt "person." \
  --output-root outputs/smoke/cam_1
```

输出位于 `outputs/smoke/`，包括 `predictions.json`、`masks/` 和 `overlay.png`。

Grounded SAM 2 的 prompt 使用小写短语并以句点分隔，例如 `person.` 或 `person. car.`。

## 全量比较

处理 `data/80vp/first_frame_static/images/cam_*/frame_00000.jpg` 下的 80 张首帧：

```bash
./scripts/run_full_comparison.sh --model all
```

默认统一目标类别从 `config/full_comparison_targets.txt` 读取。每个模型只加载一次。输出位于 `outputs/full_comparison_target/`，已有输出目录默认不会覆盖；确认需要重跑时显式添加 `--overwrite`。

生成横向统计报告：

```bash
./scripts/generate_comparison_report.sh
```

报告输出为 `outputs/full_comparison_target/comparison_report.md`，机器可读指标为 `comparison_metrics.json`。

拼接三个视点的 overlay（只处理已有结果，不调用模型）：

```bash
./scripts/create_overlay_contact_sheet.sh
```

默认视点为 `cam_20、cam_40、cam_80`，列顺序为 `SAM3 | Grounded SAM2 | Mask2Former`；输出在 `outputs/full_comparison_target/overlay_comparison/`。该脚本使用 `segcomp` 环境中的 Pillow。

## Git 提交

提交更改时使用详细的 commit message，说明改动的功能、涉及的脚本或文档，以及重要的行为变化；不要只写 `update`、`fix` 等笼统描述。
