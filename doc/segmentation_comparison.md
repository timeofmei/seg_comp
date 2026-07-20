# 80vp 图片分割项目对比

本文档记录本目录下多个分割项目的统一管理方式、独立 Conda 环境和 `data/80vp` 对比实验方案。

## 1. 当前状态

已完成：

- 以 Git submodule 方式加入三个项目，并使用完整历史克隆：
  - SAM 3：`projects/sam3`
  - Grounded SAM 2：`projects/grounded-sam2`
  - Mask2Former：`projects/mask2former`
- 创建三个独立 Conda 环境：
  - `segcomp-sam3`：Python 3.12
  - `segcomp-grounded-sam2-5090`：Python 3.10，PyTorch 2.7.1/cu128
  - `segcomp-mask2former-5090`：Python 3.10，已安装 PyTorch 2.7.1/cu128

三个项目的主要模型权重已经下载完成，并放在各自项目目录内。SAM3 checkpoint 必须继续使用本地文件，禁止从 Hugging Face 自动下载 SAM3 权重；Grounded SAM2 等其他项目可以按上游实现使用 Hugging Face。为了保证实验可复现，主要模型 checkpoint 仍应优先显式指定本地文件。

当前子模块指针（2026-07-19）：

| 项目 | 本地路径 | 上游仓库 | 当前 commit |
| --- | --- | --- | --- |
| SAM 3 | `projects/sam3` | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | `46957e47805eaa273f4aa7bbbd25a88bca9108ce` |
| Grounded SAM 2 | `projects/grounded-sam2` | [IDEA-Research/Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2) | `b7a9c29f196edff0eb54dbe14588d7ae5e3dde28` |
| Mask2Former | `projects/mask2former` | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former) | `9b0651c6c1d5b3af2e6da0589b719c514ec0d69` |

## 2. 目录约定

```text
seg_comp/
├── .gitmodules
├── data/
│   └── 80vp -> /home/yangyankun/Dynamic-2DGS/dataset/80vp
├── doc/
│   └── segmentation_comparison.md
├── projects/
│   ├── sam3/              # Git submodule；权重放在 projects/sam3/checkpoints/
│   ├── grounded-sam2/     # Git submodule；权重放在项目自身的 checkpoints/ 下
│   └── mask2former/       # Git submodule；权重放在 projects/mask2former/checkpoints/
└── outputs/               # 实验输出，不提交
```

`data/80vp` 是指向外部数据集的符号链接，不把数据复制进本仓库，也不把数据文件提交到 Git。模型权重放在各自项目目录下的 `checkpoints/`，不要统一放在项目根目录；模型权重和实验输出同样不应进入版本库。

### 子模块常用操作

在新机器上初始化全部子模块：

```bash
git clone <本仓库地址> seg_comp
cd seg_comp
git submodule update --init --recursive
```

查看每个项目当前锁定的版本：

```bash
git submodule status
git -C projects/sam3 rev-parse HEAD
git -C projects/grounded-sam2 rev-parse HEAD
git -C projects/mask2former rev-parse HEAD
```

更新某个项目时，应明确记录新的 commit，避免比较实验在代码版本变化后无法复现：

```bash
git -C projects/sam3 fetch origin
git -C projects/sam3 checkout origin/main
git add projects/sam3
```

新增项目时沿用同样的布局；不使用 `--depth`：

```bash
git submodule add <官方仓库地址> projects/<project-name>
git add .gitmodules projects/<project-name>
```

## 3. 三个独立环境

三个项目不要共用 Python 环境。它们的依赖版本、CUDA 扩展和 Detectron2/PyTorch 兼容性差异较大。

### 3.1 SAM 3

上游当前 README 要求 Python >= 3.12、PyTorch >= 2.7、CUDA >= 12.6；官方示例使用 PyTorch 2.10.0 和 CUDA 12.8 wheel。安装时先进入独立环境：

```bash
conda activate segcomp-sam3
cd projects/sam3

python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision \\
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

只有需要 notebook 或训练功能时才额外安装：

```bash
python -m pip install -e ".[notebooks]"
# 或：python -m pip install -e ".[train,dev]"
```

运行 SAM 3 时必须显式传入本地 checkpoint，并关闭自动下载。图像模型和视频模型都遵循这个约定：

```python
from sam3.model_builder import build_sam3_image_model, build_sam3_video_model

sam3_checkpoint = "projects/sam3/checkpoints/<已下载的-sam3-checkpoint>.pt"

image_model = build_sam3_image_model(
    checkpoint_path=sam3_checkpoint,
    load_from_HF=False,
)

video_model = build_sam3_video_model(
    checkpoint_path=sam3_checkpoint,
    load_from_HF=False,
)
```

`<已下载的-sam3-checkpoint>.pt` 替换为实际文件名。不要调用默认会自动获取 SAM3 checkpoint 的构造方式，也不要让 SAM3 回退到 Hugging Face。SAM3 的 tokenizer/BPE 资源应使用项目内文件。

### 3.2 Grounded SAM 2

Grounded SAM 2 由 SAM 2、Grounding DINO 以及可选的 Florence-2/DINO-X 组成。上游示例使用 Python 3.10、PyTorch >= 2.3.1、torchvision >= 0.18.1，并需要编译 Grounding DINO 的 CUDA Deformable Attention：

```bash
conda activate segcomp-grounded-sam2-5090
cd projects/grounded-sam2

python -m pip install --upgrade pip
python -m pip install \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128

# CUDA_HOME 必须指向 CUDA 12.8，并确保 RTX 5090 编译目标为 sm_120
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="12.0"

python -m pip install -e .
python -m pip install -r grounding_dino/requirements.txt
python -m pip install --no-build-isolation -e grounding_dino
```

Grounded SAM 2 的权重已经下载到以下项目目录，不要重复下载，也不要提交到本仓库：

```text
projects/grounded-sam2/checkpoints/
projects/grounded-sam2/gdino_checkpoints/
```

基础对比继续使用 `grounded_sam2_local_demo.py`，它读取上述本地 SAM 2 和 Grounding DINO 权重；Grounding DINO 默认的 `bert-base-uncased` tokenizer/language model 可以从 Hugging Face 加载。`grounded_sam2_hf_model_demo.py` 以及 Grounding DINO 1.5/1.6、DINO-X 等切换检测器或依赖外部 API 的 pipeline 不纳入第一轮基线。

### 3.3 Mask2Former（RTX 5090）

Mask2Former 上游仓库较旧，官方示例中的 Python 3.8、PyTorch 1.9.0、torchvision 0.10.0 和 CUDA 11.1 组合不支持 RTX 5090 的 `sm_120`。当前使用单独的 5090 环境，并从源码编译 Detectron2 和 Mask2Former 的 `MSDeformAttn` CUDA 算子。

当前环境：

| 项目 | 版本/路径 |
| --- | --- |
| Conda 环境 | `segcomp-mask2former-5090` |
| Python | 3.10 |
| PyTorch | 2.7.1+cu128 |
| GPU | RTX 5090，compute capability `(12, 0)` |
| CUDA toolkit | `/usr/local/cuda-12.8` |
| 编译架构 | `sm_120` |

编译前必须使用 CUDA 12.8。当前 `/usr/local/cuda` 指向 CUDA 13.0，不能直接用于编译 cu128 的 PyTorch 扩展：

```bash
conda activate segcomp-mask2former-5090

export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="12.0"

nvcc --version
```

安装 Detectron2。为锁定源码版本，建议后续将 Detectron2 加入 `projects/detectron2` 子模块；也可以先使用已有的本地源码目录：

```bash
git submodule add https://github.com/facebookresearch/detectron2.git projects/detectron2
python -m pip install --upgrade pip ninja
python -m pip install -e projects/detectron2
```

安装 Mask2Former 依赖：

```bash
python -m pip install -r projects/mask2former/requirements.txt
python -m pip install opencv-python pycocotools
```

编译 Mask2Former 的自定义 CUDA 算子：

```bash
cd projects/mask2former/mask2former/modeling/pixel_decoder/ops
python setup.py build install
```

编译后运行算子测试：

```bash
python test.py
```

Mask2Former 的权重下载必须先参考项目内的 [MODEL_ZOO.md](../projects/mask2former/MODEL_ZOO.md)。该文件按数据集、任务类型和 backbone 列出了对应的 config、完整模型 checkpoint 下载地址及 model id；不要只按文件名搜索一个通用的 `model_final.pkl`。

从 [Mask2Former Model Zoo](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md) 获取的权重放在：

```text
projects/mask2former/checkpoints/
```

`R-50.pkl` 和 `R-103.pkl` 是 backbone 预训练权重，不是完整的 Mask2Former 推理权重。运行 demo 需要与 config 匹配的 `model_final_*.pkl`，并通过 `MODEL.WEIGHTS` 显式传入。

RTX 5090 兼容性检查：

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())'
python -m detectron2.utils.collect_env
```

不要再安装官方旧示例中的 `torch==1.9.0`、`torchvision==0.10.0` 或 `cudatoolkit=11.1`。Detectron2、PyTorch、torchvision 和本地 CUDA 编译器必须保持版本匹配。

### 3.4 单图 smoke test

根目录提供了统一入口和三个项目的本地权重适配器。默认使用
`data/80vp/first_frame_static/images/cam_1/frame_00000.jpg`；SAM3 和 Grounded SAM2
默认 prompt 为 `person.`，Mask2Former 使用 COCO 全景分割配置，不使用文本 prompt。

实现文件：

```text
scripts/run_single_image_smoke_test.sh
scripts/smoke_test_sam3.py
scripts/smoke_test_grounded_sam2.py
scripts/smoke_test_mask2former.py
scripts/smoke_test_common.py
```

执行入口如下（SAM3 不会自动下载 Hugging Face checkpoint，Grounded SAM2 允许按需从 Hugging Face 加载其文本编码器资源）：

```bash
./scripts/run_single_image_smoke_test.sh --model all
```

也可以只测试一个项目：

```bash
./scripts/run_single_image_smoke_test.sh --model sam3
./scripts/run_single_image_smoke_test.sh --model grounded-sam2 --prompt "person."
./scripts/run_single_image_smoke_test.sh --model mask2former
```

输出目录默认为 `outputs/smoke/cam_1/`，每个项目下包含：

- `predictions.json`：统一的图片尺寸、checkpoint、prompt、耗时和实例记录；
- `masks/mask_*.png`：单实例二值 mask；
- `overlay.png`：用于人工检查的可视化结果。

当前阶段只做接口、checkpoint 和输出格式验证，不把 smoke test 结果当作最终 benchmark 指标。

### 3.5 80 张首帧全量比较

新增的全量入口会在每个 Conda 环境中只加载一次模型，然后处理
`data/80vp/first_frame_static/images/cam_*/frame_00000.jpg` 的 80 张图片：

```bash
./scripts/run_full_comparison.sh --model all
```

默认统一目标类别配置为：

```text
config/full_comparison_targets.txt
```

Mask2Former 使用 COCO 类别；其中 `table` 映射到 `dining table/table-merged`，`pliers` 不在该模型的类别集合中，会被标记为不支持并过滤掉。

也可以只运行一个项目：

```bash
./scripts/run_full_comparison.sh --model sam3
./scripts/run_full_comparison.sh --model grounded-sam2
./scripts/run_full_comparison.sh --model mask2former
```

也可以覆盖统一类别：

```bash
./scripts/run_full_comparison.sh \
  --model all \
  --classes "person,table,chair,keyboard,mouse,cell phone"
```

默认输出到 `outputs/full_comparison_target/`，目录结构为：

```text
outputs/full_comparison_target/
├── sam3/
│   ├── summary.json
│   └── cam_*/
├── grounded-sam2/
│   ├── summary.json
│   └── cam_*/
└── mask2former/
    ├── summary.json
    └── cam_*/
```

每个 `cam_*` 目录包含 `predictions.json`、`masks/` 和 `overlay.png`；`summary.json` 汇总图片数量、模型加载时间、逐图推理时间和结果路径。为避免误覆盖已有实验，输出目录存在时脚本会退出；确认需要重跑时添加 `--overwrite`。

生成横向比较报告：

```bash
./scripts/generate_comparison_report.sh
```

报告包括模型总实例数、类别覆盖率、mask 面积、score、推理耗时，以及同一相机和类别下模型两两的 mask IoU/Dice、一致性和不支持类别说明。报告路径为 `outputs/full_comparison_target/comparison_report.md`，原始指标保存为 `comparison_metrics.json`。

从已有结果中挑选三个视点，横向拼接三个模型的 `overlay.png`：

```bash
./scripts/create_overlay_contact_sheet.sh
```

默认使用 `cam_20、cam_40、cam_80`，列顺序为 `SAM3 | Grounded SAM2 | Mask2Former`，结果写入 `outputs/full_comparison_target/overlay_comparison/`。如需换视点，可传入三个相机名：

```bash
./scripts/create_overlay_contact_sheet.sh --cameras cam_1,cam_40,cam_80
```

## 4. `data/80vp` 输入定义

第一阶段建议做静态图片对比，不直接把三个项目的 video pipeline 混在一起。统一输入目录：

```bash
ROOT_DIR=$(git rev-parse --show-toplevel)
DATA_ROOT="$ROOT_DIR/data/80vp"
IMAGE_ROOT="$DATA_ROOT/first_frame_static/images"
VIDEO_ROOT="$DATA_ROOT/2026-07-08_00-07-40/_video"
```

数据目录目前包含：

| 路径 | 内容 | 用途 |
| --- | --- | --- |
| `first_frame_static/images` | 80 个相机目录，每个目录一张 `frame_00000.jpg` | 第一阶段静态图片对比，推荐主输入 |
| `colmap_staging/images` | 80 张整理后的相机图片 | 需要与 COLMAP 命名严格对应时使用 |
| `2026-07-08_00-07-40/_video` | 80 个相机视频 | 第二阶段做视频传播、跟踪和时序稳定性对比 |
| `dynamic2dgs/images` | 全部视频帧及 Dynamic-2DGS 相关数据 | 需要全量帧实验时使用，第一阶段不建议直接跑全量 |

静态阶段先固定一份输入 manifest，例如：

```json
{
  "dataset": "80vp",
  "split": "first_frame_static",
  "images": [
    {
      "image_id": "cam_1",
      "path": "first_frame_static/images/cam_1/frame_00000.jpg",
      "width": 3000,
      "height": 4096
    }
  ]
}
```

真实 manifest 应包含全部 80 张图，并固定排序。所有模型都读取这份 manifest，避免由于 glob 排序或相机编号解析不同造成结果错位。

## 5. 统一比较协议

### 5.1 第一阶段：静态实例分割

1. 固定同一批 80 张首帧图片。
2. 先选择 1 个或少量目标类别，并把类别写入配置文件，例如 `person`、`car` 等；不要让每个模型使用不同的目标定义。
3. SAM 3 和 Grounded SAM 2 使用同一份文本 prompt、同一套阈值记录。
4. Mask2Former 使用 COCO 等预训练模型时，选择其已支持的同名类别；如果目标类别不在其训练类别中，该模型应标记为“不适用”，不能把空结果当作模型失败。
5. 尽量使用原图推理。若显存不足需要 resize，三个项目使用同样的长边尺寸，并记录 resize、padding 和后处理方式。
6. 不使用人工点、框或 mask 作为额外提示，除非实验明确命名为 interactive/prompted 对比。

### 5.2 第二阶段：视频与多视角

静态结果稳定后，再使用 `VIDEO_ROOT`：

- SAM 3：评估视频中的文本目标分割和跟踪。
- Grounded SAM 2：评估 Grounding DINO 首帧检测后由 SAM 2 传播的效果。
- Mask2Former：原仓库主要是逐帧图片/视频实例分割，需明确是否逐帧推理；不要把逐帧结果与带 tracker 的结果直接混为一个指标。

视频阶段应额外记录帧率、每帧耗时、目标 ID 切换、mask 的时序 IoU 和短时遮挡后的恢复情况。

### 5.3 统一输出格式

每个项目都应转换成相同的实例级结果格式，而不是直接比较各项目的可视化图片：

```json
{
  "image_id": "cam_1",
  "model": "sam3",
  "checkpoint": "<checkpoint-id>",
  "prompt": "person",
  "instances": [
    {
      "instance_id": 0,
      "class_name": "person",
      "score": 0.0,
      "bbox_xyxy": [0, 0, 0, 0],
      "mask_path": "masks/cam_1/instance_000.png"
    }
  ]
}
```

建议统一保存：

- 二值 mask：原图坐标系下的单通道 PNG 或压缩 RLE；
- `bbox_xyxy`、置信度、类别名和实例 ID；
- `run.json`：项目 commit、checkpoint、prompt、阈值、输入 manifest、图像尺寸、GPU、PyTorch/CUDA 版本和时间；
- 可视化 overlay：只用于人工检查，不能作为唯一结果。

推荐输出布局：

```text
outputs/
├── manifests/80vp_static.json
├── sam3/<run-id>/
├── grounded-sam2/<run-id>/
├── mask2former/<run-id>/
└── comparisons/<run-id>/
```

## 6. 指标与结果解读

目前 `80vp` 目录看起来没有与目标类别对应的人工分割标注，因此第一轮不能声称得到真实的 mIoU、Precision、Recall 或 AP。建议分两层记录：

### 没有人工标注时

- 人工可视化：边界是否贴合、漏检、误检、粘连和过分割；
- 模型间 mask IoU/Dice：只表示一致性，不表示正确性；
- 每张图的实例数、覆盖面积占比和置信度分布；
- 单张图耗时、吞吐、显存峰值和失败率；
- 对 prompt、阈值、分辨率变化的敏感性。

### 有人工标注后

- 实例分割：AP50、AP75、COCO-style AP、召回率；
- 语义分割：mIoU、Dice、像素准确率；
- 边界质量：Boundary F-score 或边界 IoU；
- 视频：时序 IoU、ID switch、track recall 和遮挡恢复率。

所有指标都按 `image_id` 对齐，并同时报告平均值和按相机/场景分组的结果，避免少数容易视角掩盖困难视角。

## 7. 推荐执行顺序

1. 锁定三个子模块 commit 和静态输入 manifest。
2. 分别完成三个环境的 PyTorch、项目依赖和 CUDA 扩展安装，并确认代码显式指向各项目目录内的本地 checkpoint。
3. 每个项目先跑 1 张图，确认 mask 尺寸、坐标和类别都能转换到统一格式。
4. 扩展到 80 张首帧图片，生成三套原始结果和 overlay。
5. 对没有标注的数据先做人审和一致性统计。
6. 再决定是否加入视频、全量帧、人工标注和更多分割项目。

## 8. 后续新增项目模板

每增加一个项目，至少补充以下信息：

| 字段 | 示例 |
| --- | --- |
| 上游仓库 | 官方 Git URL |
| submodule 路径 | `projects/<name>` |
| Conda 环境 | `segcomp-<name>` |
| Python/PyTorch/CUDA | 精确版本 |
| checkpoint | 下载地址、文件名和 hash |
| 输入类型 | 图片/视频/点/框/文本 |
| 输出转换 | mask、bbox、score、类别和坐标系 |
| 可比较类别 | 与当前 benchmark 的交集 |
| 已知限制 | 许可证、API、显存、CUDA 扩展等 |

新增项目必须先完成单图 smoke test，再加入 80 张批量比较；不要直接把各项目原生 demo 的输出目录当作统一 benchmark 结果。

## 9. 参考资料

- [SAM 3 官方仓库与安装说明](https://github.com/facebookresearch/sam3)
- [Grounded SAM 2 官方仓库与安装说明](https://github.com/IDEA-Research/Grounded-SAM-2)
- [Mask2Former 官方仓库与安装说明](https://github.com/facebookresearch/Mask2Former)
- [Mask2Former 模型 Zoo](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)
