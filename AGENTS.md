# Segmentation Comparison Repository Instructions

本文档是本仓库后续开发、实验和提交时的基础约定。

## 项目范围

本仓库用于比较 SAM 3、Grounded SAM 2 和 Mask2Former 在 `data/80vp` 图片上的分割结果。三个分割项目和 Detectron2 都通过 Git submodule 管理，代码版本必须以主仓库锁定的 submodule commit 为准。

不要把数据集、模型权重、实验输出或 Conda 环境提交到 Git。

## 基础运行环境

- Linux x86_64。
- NVIDIA GPU 和可用的 CUDA 驱动。
- 使用独立 Conda 环境，不要把三个项目安装到同一个 Python 环境。
- `data/80vp` 是外部数据集符号链接，默认静态输入为 `data/80vp/first_frame_static/images/` 下的 80 张 `frame_00000.jpg`。
- 权重已经下载到本地，后续推理必须显式指定本地 checkpoint；不要使用 Hugging Face 自动下载、在线模型缓存、`HF_HOME` 或 `hf auth login`。

## Conda 环境要求

### SAM 3

- 环境：`segcomp-sam3`。
- Python：3.12。
- PyTorch：2.10.0，CUDA 12.8 wheel（`2.10.0+cu128`）。
- 本地 checkpoint：`projects/sam3/checkpoints/sam3.pt`。
- SAM 3 上游代码仍导入 `pkg_resources`。当前 setuptools 83 已移除该模块，因此该环境需要使用包含 `pkg_resources` 的版本，例如：

  ```bash
  conda activate segcomp-sam3
  python -m pip install --force-reinstall setuptools==80.9.0
  ```

- SAM 3 的核心导入链还需要 `einops`、`pycocotools` 和 `psutil`；如果只安装基础项目依赖，应额外安装这些包。需要 notebook、开发或训练功能时，再按 SAM 3 的 `pyproject.toml` 安装相应 optional extras。
- 运行 smoke test 时必须使用本地 checkpoint，并确保构造模型时设置 `load_from_HF=False`。

### Grounded SAM 2

- 环境：`segcomp-grounded-sam2`。
- Python：3.10。
- PyTorch：至少 2.3.1，torchvision 至少 0.18.1；两者的 CUDA 构建必须匹配本机驱动和 CUDA toolkit。
- SAM 2 checkpoint 位于 `projects/grounded-sam2/checkpoints/`。
- Grounding DINO checkpoint 位于 `projects/grounded-sam2/gdino_checkpoints/`。
- Grounding DINO 的 CUDA Deformable Attention 需要使用本机 CUDA toolkit 编译；`CUDA_HOME` 必须指向包含 `bin/nvcc` 的 CUDA 安装目录。
- 基础对比使用本地 Grounding DINO pipeline，不使用 `grounded_sam2_hf_model_demo.py`，也不使用需要外部 API token 的 DINO-X/GDINO 1.5 pipeline。
- Grounding DINO 文本 prompt 使用小写短语，并以句点分隔，例如 `person.` 或 `person. car.`。

### Mask2Former

- 环境：`segcomp-mask2former-5090`。
- Python：3.10。
- PyTorch：2.7.1，CUDA 12.8 wheel（`2.7.1+cu128`）。
- GPU：RTX 5090，compute capability `(12, 0)`。
- 编译 CUDA 扩展时使用 CUDA 12.8，而不是系统默认的 CUDA 13.0：

  ```bash
  export CUDA_HOME=/usr/local/cuda-12.8
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export TORCH_CUDA_ARCH_LIST="12.0"
  ```

- Detectron2 必须从 `projects/detectron2` 源码安装。
- Mask2Former 的 `MultiScaleDeformableAttention` 必须从 `projects/mask2former/mask2former/modeling/pixel_decoder/ops` 编译；当前 submodule commit `eecc292` 包含面向现代 PyTorch 的 CUDA API 兼容修复。
- Mask2Former 权重必须先参考项目内的 `projects/mask2former/MODEL_ZOO.md`，按数据集、任务类型、backbone 和 config 选择对应的 `model_final_*.pkl`，保存到 `projects/mask2former/checkpoints/`。
- 当前 smoke test 默认使用 COCO 全景分割模型：

  ```text
  config: configs/coco/panoptic-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_100ep.yaml
  checkpoint: checkpoints/model_final_f07440.pkl
  ```

- `R-50.pkl` 和 `R-103.pkl` 是 backbone 预训练权重，不是完整推理 checkpoint。

## 单图 smoke test

根目录入口为：

```bash
./scripts/run_single_image_smoke_test.sh --model all
```

默认输入为：

```text
data/80vp/first_frame_static/images/cam_1/frame_00000.jpg
```

也可以单独运行某个项目：

```bash
./scripts/run_single_image_smoke_test.sh --model sam3
./scripts/run_single_image_smoke_test.sh --model grounded-sam2 --prompt "person."
./scripts/run_single_image_smoke_test.sh --model mask2former
```

输出位于 `outputs/smoke/`，每个模型目录包含：

- `predictions.json`：checkpoint、输入图片、prompt、耗时和统一实例记录；
- `masks/mask_*.png`：二值 mask；
- `overlay.png`：人工检查用可视化结果。

smoke test 只验证依赖、checkpoint、单图推理和输出格式，不代表最终 benchmark。当前 `80vp` 没有与目标类别对应的人工 mask 标注，因此不能仅凭 smoke test 计算真实 mIoU、AP 或召回率。

## 实验约定

- 第一阶段使用 `first_frame_static/images` 的 80 张首帧，不直接跑全部视频帧。
- 三个模型应使用相同的输入 manifest、目标类别和尽可能一致的分辨率策略。
- SAM 3 和 Grounded SAM 2 使用相同文本 prompt；Mask2Former 只比较其 COCO 类别集合中的类别。
- 对 Mask2Former 等不支持目标类别的模型，标记为“不适用”，不要把空结果当作模型失败。
- 统一保存 mask、bbox、score、类别、实例 ID、耗时和运行环境信息；可视化图片不能作为唯一结果。
- 不要把不同模型的原生 demo 输出直接混作 benchmark 结果。

## Git 与提交约定

- 新增或更新 submodule 时，使用完整历史克隆，不使用 `--depth`。
- 修改 submodule 内的代码时，先在 submodule 仓库内创建 commit，再在主仓库提交更新后的 gitlink。
- 提交前检查 `git status`、`git diff --check` 和各 submodule 状态。
- 不提交 `data/`、checkpoint、`outputs/`、`.env`、`__pycache__/` 或 `*.py[cod]`。
- commit subject 应说明改动目标；commit body 应说明：
  - 修改了哪些模块或文件；
  - 解决了什么问题或增加了什么能力；
  - 关键版本、checkpoint、CUDA 或兼容性约束；
  - 做过哪些验证，以及哪些验证尚未执行。

## 当前 submodule

```text
projects/detectron2       02b5c4e295e990042a714712c21dc79b731e8833
projects/grounded-sam2    b7a9c29f196edff0eb54dbe14588d7ae5e3dde28
projects/mask2former      eecc2925367e5d7a3a420faae22e53d830f86204
projects/sam3             46957e47805eaa273f4aa7bbbd25a88bca9108ce
```
