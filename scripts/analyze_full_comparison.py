#!/usr/bin/env python3

"""Generate cross-model statistics for a completed full comparison."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MODEL_NAMES = ("sam3", "grounded-sam2", "mask2former")

sys.path.insert(0, str(SCRIPT_DIR))
from full_comparison_common import DEFAULT_TARGET_CLASSES  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_root = REPO_ROOT / "outputs" / "full_comparison_target"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=default_root)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: str | Path, base: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else base / path


def camera_key(camera: str) -> tuple[int, str]:
    suffix = camera.removeprefix("cam_")
    return (int(suffix) if suffix.isdigit() else 10**9, camera)


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percent / 100.0
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def load_results(input_root: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    models: dict[str, Any] = {}
    target_classes: list[str] | None = None

    for model in MODEL_NAMES:
        summary_path = input_root / model / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing model summary: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        current_classes = summary.get("target_classes", list(DEFAULT_TARGET_CLASSES))
        if target_classes is None:
            target_classes = list(current_classes)
        elif list(current_classes) != target_classes:
            raise ValueError(
                f"Target classes differ for {model}: {current_classes} != {target_classes}"
            )

        unsupported = set(summary.get("unsupported_classes", []))
        predictions: dict[str, dict[str, Any]] = {}
        for result in summary.get("results", []):
            result_path = resolve_path(result["result_path"], input_root)
            if not result_path.is_file():
                raise FileNotFoundError(f"Missing prediction file: {result_path}")
            prediction = json.loads(result_path.read_text(encoding="utf-8"))
            camera = Path(prediction["image_path"]).parent.name
            prediction["_result_path"] = str(result_path)
            prediction["_camera"] = camera
            predictions[camera] = prediction

        expected = int(summary.get("num_images", len(predictions)))
        if len(predictions) != expected:
            raise ValueError(
                f"Incomplete {model} results: summary says {expected}, "
                f"found {len(predictions)}"
            )
        models[model] = {
            "name": model,
            "summary": summary,
            "predictions": predictions,
            "unsupported_classes": sorted(unsupported),
        }

    cameras = set(models[MODEL_NAMES[0]]["predictions"])
    for model in MODEL_NAMES[1:]:
        cameras &= set(models[model]["predictions"])
    if not cameras:
        raise ValueError("No common camera results found across the three models")

    return models, sorted(cameras, key=camera_key), target_classes or []


def build_mask_loader() -> Callable[[Path], np.ndarray]:
    def load(mask_path: Path) -> np.ndarray:
        with Image.open(mask_path) as image:
            return np.asarray(image.convert("L"), dtype=np.uint8).copy() > 0

    return load


def class_masks(
    model_data: dict[str, Any],
    camera: str,
    class_name: str,
    load_mask: Callable[[Path], np.ndarray],
) -> list[np.ndarray]:
    prediction = model_data["predictions"][camera]
    result_dir = Path(prediction["_result_path"]).parent
    masks = []
    expected_shape = (
        int(prediction["image_height"]),
        int(prediction["image_width"]),
    )
    for instance in prediction.get("instances", []):
        if instance.get("class_name") != class_name:
            continue
        mask_path = result_dir / instance["mask_path"]
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask file: {mask_path}")
        mask = load_mask(mask_path)
        if mask.shape != expected_shape:
            raise ValueError(
                f"Mask shape mismatch in {mask_path}: {mask.shape} != {expected_shape}"
            )
        masks.append(mask)
    return masks


def union_mask(
    model_data: dict[str, Any],
    camera: str,
    class_name: str,
    load_mask: Callable[[Path], np.ndarray],
) -> np.ndarray:
    prediction = model_data["predictions"][camera]
    shape = (int(prediction["image_height"]), int(prediction["image_width"]))
    result = np.zeros(shape, dtype=bool)
    for mask in class_masks(model_data, camera, class_name, load_mask):
        result |= mask
    return result


def combined_mask(
    model_data: dict[str, Any],
    camera: str,
    class_names: list[str],
    load_mask: Callable[[Path], np.ndarray],
) -> np.ndarray:
    prediction = model_data["predictions"][camera]
    shape = (int(prediction["image_height"]), int(prediction["image_width"]))
    result = np.zeros(shape, dtype=bool)
    for class_name in class_names:
        result |= union_mask(model_data, camera, class_name, load_mask)
    return result


def iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    union = np.logical_or(first, second).sum()
    return 1.0 if union == 0 else float(intersection / union)


def dice(first: np.ndarray, second: np.ndarray) -> float:
    intersection = np.logical_and(first, second).sum()
    denominator = first.sum() + second.sum()
    return 1.0 if denominator == 0 else float(2 * intersection / denominator)


def class_statistics(
    model_data: dict[str, Any],
    cameras: list[str],
    class_name: str,
    load_mask: Callable[[Path], np.ndarray],
) -> dict[str, Any]:
    areas = []
    present = []
    for camera in cameras:
        mask = union_mask(model_data, camera, class_name, load_mask)
        areas.append(float(mask.mean()))
        present.append(bool(mask.any()))
    scores = []
    instances = 0
    for camera in cameras:
        prediction = model_data["predictions"][camera]
        for instance in prediction.get("instances", []):
            if instance.get("class_name") != class_name:
                continue
            instances += 1
            if instance.get("score") is not None:
                scores.append(float(instance["score"]))
    detected_areas = [area for area, is_present in zip(areas, present) if is_present]
    return {
        "class": class_name,
        "instances": instances,
        "images_detected": sum(present),
        "coverage": float(sum(present) / len(cameras)),
        "mean_instances_per_image": float(instances / len(cameras)),
        "mean_mask_area_ratio": mean_or_none(areas),
        "mean_mask_area_ratio_when_detected": mean_or_none(detected_areas),
        "mean_score": mean_or_none(scores),
        "median_score": median_or_none(scores),
    }


def model_statistics(
    model_data: dict[str, Any],
    cameras: list[str],
    target_classes: list[str],
    load_mask: Callable[[Path], np.ndarray],
) -> dict[str, Any]:
    summary = model_data["summary"]
    timings = [float(item["inference_seconds"]) for item in summary["results"]]
    supported_targets = [
        class_name
        for class_name in target_classes
        if class_name not in model_data["unsupported_classes"]
    ]
    target_area_ratios = []
    target_present = 0
    for camera in cameras:
        mask = combined_mask(model_data, camera, supported_targets, load_mask)
        target_area_ratios.append(float(mask.mean()))
        target_present += int(mask.any())
    total_instances = sum(
        len(model_data["predictions"][camera].get("instances", [])) for camera in cameras
    )
    return {
        "model": summary["model"],
        "images": len(cameras),
        "total_instances": total_instances,
        "mean_instances_per_image": float(total_instances / len(cameras)),
        "images_with_any_target": target_present,
        "target_coverage": float(target_present / len(cameras)),
        "mean_target_union_area_ratio": mean_or_none(target_area_ratios),
        "model_load_seconds": float(summary.get("model_load_seconds", 0.0)),
        "total_inference_seconds": float(sum(timings)),
        "mean_inference_seconds": mean_or_none(timings),
        "median_inference_seconds": median_or_none(timings),
        "p95_inference_seconds": percentile(timings, 95),
        "unsupported_classes": model_data["unsupported_classes"],
    }


def pairwise_statistics(
    first_data: dict[str, Any],
    second_data: dict[str, Any],
    cameras: list[str],
    class_name: str,
    load_mask: Callable[[Path], np.ndarray],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    unsupported = set(first_data["unsupported_classes"]) | set(
        second_data["unsupported_classes"]
    )
    if class_name in unsupported:
        return {
            "class": class_name,
            "status": "unsupported",
            "unsupported_by": [
                first_data["name"] if class_name in first_data["unsupported_classes"] else None,
                second_data["name"] if class_name in second_data["unsupported_classes"] else None,
            ],
        }

    ious_all = []
    ious_either_present = []
    dices_either_present = []
    presence_agreement = []
    both_present = 0
    either_present = 0
    for camera in cameras:
        if class_names is None:
            first = union_mask(first_data, camera, class_name, load_mask)
            second = union_mask(second_data, camera, class_name, load_mask)
        else:
            first = combined_mask(first_data, camera, class_names, load_mask)
            second = combined_mask(second_data, camera, class_names, load_mask)
        first_present = bool(first.any())
        second_present = bool(second.any())
        both_present += int(first_present and second_present)
        either_present += int(first_present or second_present)
        presence_agreement.append(first_present == second_present)
        current_iou = iou(first, second)
        ious_all.append(current_iou)
        if first_present or second_present:
            ious_either_present.append(current_iou)
            dices_either_present.append(dice(first, second))

    return {
        "class": class_name,
        "status": "supported",
        "images": len(cameras),
        "both_present": both_present,
        "either_present": either_present,
        "presence_agreement": float(sum(presence_agreement) / len(cameras)),
        "mean_iou_all_images": mean_or_none(ious_all),
        "mean_iou_when_either_present": mean_or_none(ious_either_present),
        "median_iou_when_either_present": median_or_none(ious_either_present),
        "mean_dice_when_either_present": mean_or_none(dices_either_present),
    }


def build_metrics(
    models: dict[str, Any],
    cameras: list[str],
    target_classes: list[str],
) -> dict[str, Any]:
    load_mask = build_mask_loader()
    model_metrics = {
        model: model_statistics(data, cameras, target_classes, load_mask)
        for model, data in models.items()
    }
    per_class = {
        model: [
            class_statistics(data, cameras, class_name, load_mask)
            for class_name in target_classes
        ]
        for model, data in models.items()
    }

    pairs = {}
    for index, first_model in enumerate(MODEL_NAMES):
        for second_model in MODEL_NAMES[index + 1 :]:
            pair_name = f"{first_model}_vs_{second_model}"
            supported_targets = [
                class_name
                for class_name in target_classes
                if class_name not in models[first_model]["unsupported_classes"]
                and class_name not in models[second_model]["unsupported_classes"]
            ]
            pairs[pair_name] = {
                "classes": [
                    pairwise_statistics(
                        models[first_model],
                        models[second_model],
                        cameras,
                        class_name,
                        load_mask,
                    )
                    for class_name in target_classes
                ],
                "all_supported_targets": pairwise_statistics(
                    models[first_model],
                    models[second_model],
                    cameras,
                    "all_supported_targets",
                    load_mask,
                    class_names=supported_targets,
                ),
            }

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(Path(models[MODEL_NAMES[0]]["summary"]["image_root"]).resolve()),
        "cameras": cameras,
        "target_classes": target_classes,
        "models": model_metrics,
        "per_class": per_class,
        "pairwise": pairs,
        "notes": [
            "Pairwise IoU/Dice measure agreement between models, not accuracy against ground truth.",
            "Images where both models produce no mask have IoU=1 in mean_iou_all_images.",
            "Use mean_iou_when_either_present to avoid hiding missed detections behind empty-empty cases.",
        ],
    }


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: Any) -> str:
    return "N/A" if value is None else f"{float(value) * 100:.1f}%"


def markdown_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# Full Comparison Report",
        "",
        f"生成时间：`{metrics['generated_at']}`",
        f"输入相机数：`{len(metrics['cameras'])}`",
        f"目标类别：`{', '.join(metrics['target_classes'])}`",
        "",
        "> 注意：当前数据没有人工标注。下面的 IoU/Dice 是模型之间的一致性，不是真实精度。",
        "> `mean_iou_when_either_present` 更适合观察模型在至少一个模型检测到目标时的分割一致性。",
        "",
        "## 1. 模型总体统计",
        "",
        "| 模型 | 图片数 | 总实例数 | 平均实例数/图 | 目标覆盖率 | 平均目标 union 面积 | 平均推理时间 | P95 推理时间 | 模型加载时间 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODEL_NAMES:
        item = metrics["models"][model]
        lines.append(
            "| {model} | {images} | {instances} | {mean_instances} | {coverage} | {area} | {mean_time}s | {p95}s | {load}s |".format(
                model=model,
                images=item["images"],
                instances=item["total_instances"],
                mean_instances=fmt(item["mean_instances_per_image"]),
                coverage=pct(item["target_coverage"]),
                area=pct(item["mean_target_union_area_ratio"]),
                mean_time=fmt(item["mean_inference_seconds"]),
                p95=fmt(item["p95_inference_seconds"]),
                load=fmt(item["model_load_seconds"]),
            )
        )

    lines.extend(
        [
            "",
            "## 2. 按模型和类别统计",
            "",
            "| 模型 | 类别 | 实例数 | 检出图片数 | 覆盖率 | 平均实例数/图 | 平均 mask 面积 | 检出时平均面积 | 平均 score |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model in MODEL_NAMES:
        unsupported = set(metrics["models"][model]["unsupported_classes"])
        for item in metrics["per_class"][model]:
            if item["class"] in unsupported:
                lines.append(
                    f"| {model} | {item['class']} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |"
                )
            else:
                lines.append(
                    "| {model} | {class_name} | {instances} | {images} | {coverage} | {mean_instances} | {area} | {detected_area} | {score} |".format(
                        model=model,
                        class_name=item["class"],
                        instances=item["instances"],
                        images=item["images_detected"],
                        coverage=pct(item["coverage"]),
                        mean_instances=fmt(item["mean_instances_per_image"]),
                        area=pct(item["mean_mask_area_ratio"]),
                        detected_area=pct(item["mean_mask_area_ratio_when_detected"]),
                        score=fmt(item["mean_score"]),
                    )
                )

    lines.extend(["", "## 3. 模型两两一致性", ""])
    for pair_name, pair in metrics["pairwise"].items():
        lines.extend(
            [
                f"### {pair_name}",
                "",
                "| 类别 | 状态 | 两者都检出 | 至少一者检出 | 检出一致率 | mean IoU（全部图片） | mean IoU（至少一者检出） | mean Dice（至少一者检出） |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        rows = list(pair["classes"]) + [pair["all_supported_targets"]]
        for item in rows:
            if item["status"] == "unsupported":
                lines.append(
                    f"| {item['class']} | unsupported | N/A | N/A | N/A | N/A | N/A | N/A |"
                )
            else:
                lines.append(
                    "| {class_name} | supported | {both} | {either} | {agreement} | {all_iou} | {either_iou} | {dice} |".format(
                        class_name=item["class"],
                        both=item["both_present"],
                        either=item["either_present"],
                        agreement=pct(item["presence_agreement"]),
                        all_iou=fmt(item["mean_iou_all_images"]),
                        either_iou=fmt(item["mean_iou_when_either_present"]),
                        dice=fmt(item["mean_dice_when_either_present"]),
                    )
                )
        lines.append("")

    lines.extend(
        [
            "## 4. 解读限制",
            "",
            "- 没有人工 mask 时，不能根据这些统计声称某个模型准确率更高。",
            "- Mask2Former 的 `pliers` 在当前 COCO checkpoint 中不支持，相关指标为 N/A。",
            "- `mean_iou_all_images` 会把两个模型都没有检出的图片计为 1；判断分割形状时优先看 `mean_iou_when_either_present`。",
            "- 置信度来自不同模型的不同评分头，不建议直接把三个模型的 score 排名。",
            "",
            "## 5. 原始结果位置",
            "",
            "```text",
            "outputs/full_comparison_target/<model>/summary.json",
            "outputs/full_comparison_target/<model>/cam_*/predictions.json",
            "outputs/full_comparison_target/<model>/cam_*/masks/",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    report_path = (args.report or input_root / "comparison_report.md").resolve()
    metrics_path = (args.metrics or input_root / "comparison_metrics.json").resolve()
    if not args.overwrite:
        existing = [path for path in (report_path, metrics_path) if path.exists()]
        if existing:
            raise FileExistsError(
                "Report already exists; choose another path or pass --overwrite: "
                + ", ".join(str(path) for path in existing)
            )

    models, cameras, target_classes = load_results(input_root)
    metrics = build_metrics(models, cameras, target_classes)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(markdown_report(metrics), encoding="utf-8")
    print(f"Comparison report: {report_path}")
    print(f"Comparison metrics: {metrics_path}")


if __name__ == "__main__":
    main()
