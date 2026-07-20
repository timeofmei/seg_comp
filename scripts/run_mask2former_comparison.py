#!/usr/bin/env python3

"""Run Mask2Former over all static camera images."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = REPO_ROOT / "projects" / "mask2former"
sys.path.insert(0, str(PROJECT_ROOT))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import MetadataCatalog  # noqa: E402
from detectron2.engine import DefaultPredictor  # noqa: E402
from detectron2.projects.deeplab import add_deeplab_config  # noqa: E402
from full_comparison_common import (  # noqa: E402
    DEFAULT_TARGET_CLASSES,
    canonical_mask2former_label,
    check_output_paths,
    collect_images,
    image_output_dir,
    parse_target_classes,
    target_prompt,
    write_summary,
)
from mask2former import add_maskformer2_config  # noqa: E402
from smoke_test_common import save_predictions, synchronize_cuda  # noqa: E402


DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "configs/coco/panoptic-segmentation/swin/"
    / "maskformer2_swin_large_IN21k_384_bs16_100ep.yaml"
)
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints/model_final_f07440.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_TARGET_CLASSES),
        help="Comma-separated target classes.",
    )
    parser.add_argument("--config-file", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def category_name(metadata, category_id: int, isthing: bool) -> str:
    names = metadata.thing_classes if isthing else metadata.stuff_classes
    if 0 <= category_id < len(names):
        return names[category_id]
    return str(category_id)


def main() -> None:
    args = parse_args()
    image_root = args.image_root.resolve()
    output_root = args.output_root.resolve()
    config_file = args.config_file.resolve()
    checkpoint = args.checkpoint.resolve()
    target_classes = parse_target_classes(args.classes)
    prompt = target_prompt(target_classes)
    supported_classes = {
        "person",
        "table",
        "chair",
        "keyboard",
        "mouse",
        "cell phone",
    }
    unsupported_classes = [
        class_name for class_name in target_classes if class_name not in supported_classes
    ]
    if unsupported_classes:
        print(
            "Mask2Former unsupported target classes: "
            + ", ".join(unsupported_classes)
        )
    images = collect_images(image_root)
    for path in (config_file, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    check_output_paths(
        output_root=output_root,
        images=images,
        overwrite=args.overwrite,
    )

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(config_file))
    cfg.MODEL.WEIGHTS = str(checkpoint)
    cfg.MODEL.DEVICE = args.device
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.freeze()

    load_start = time.perf_counter()
    predictor = DefaultPredictor(cfg)
    synchronize_cuda(torch)
    model_load_seconds = time.perf_counter() - load_start
    metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])

    results = []
    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"OpenCV failed to read {image_path}")

        inference_start = time.perf_counter()
        outputs = predictor(image_bgr)
        synchronize_cuda(torch)
        inference_seconds = time.perf_counter() - inference_start

        records = []
        if "panoptic_seg" in outputs:
            panoptic_seg, segments_info = outputs["panoptic_seg"]
            panoptic_seg = panoptic_seg.detach().cpu().numpy()
            for segment in segments_info:
                segment_id = int(segment["id"])
                category_id = int(segment["category_id"])
                isthing = bool(segment.get("isthing", False))
                class_name = canonical_mask2former_label(
                    category_name(metadata, category_id, isthing)
                )
                if class_name not in target_classes:
                    continue
                records.append(
                    {
                        "mask": panoptic_seg == segment_id,
                        "bbox_xyxy": None,
                        "score": segment.get("score"),
                        "class_id": category_id,
                        "class_name": class_name,
                        "task": "panoptic_segmentation",
                    }
                )
        elif "instances" in outputs:
            instances = outputs["instances"].to("cpu")
            masks = instances.pred_masks.numpy() if instances.has("pred_masks") else []
            boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else []
            scores = instances.scores.numpy() if instances.has("scores") else []
            classes = instances.pred_classes.numpy() if instances.has("pred_classes") else []
            for mask, box, score, class_id in zip(masks, boxes, scores, classes):
                class_id = int(class_id)
                class_name = canonical_mask2former_label(
                    category_name(metadata, class_id, True)
                )
                if class_name not in target_classes:
                    continue
                records.append(
                    {
                        "mask": mask,
                        "bbox_xyxy": box,
                        "score": score,
                        "class_id": class_id,
                        "class_name": class_name,
                        "task": "instance_segmentation",
                    }
                )

        result_path = save_predictions(
            output_dir=image_output_dir(output_root, image_path),
            image=image,
            image_path=image_path,
            model="mask2former",
            checkpoint=checkpoint,
            prompt=prompt,
            records=records,
            timings={
                "model_load": model_load_seconds,
                "inference": inference_seconds,
            },
            raw_output_keys=sorted(outputs.keys()),
        )
        results.append(
            {
                "image_path": str(image_path),
                "result_path": str(result_path),
                "num_instances": len(records),
                "inference_seconds": inference_seconds,
            }
        )
        print(
            f"[{index}/{len(images)}] Mask2Former: "
            f"{image_path.name} -> {len(records)} masks"
        )

    summary_path = write_summary(
        output_root=output_root,
        model="mask2former",
        image_root=image_root,
        checkpoint=checkpoint,
        prompt=prompt,
        target_classes=target_classes,
        unsupported_classes=unsupported_classes,
        model_load_seconds=model_load_seconds,
        results=results,
    )
    print(f"Mask2Former comparison completed: {len(results)} images -> {summary_path}")


if __name__ == "__main__":
    main()
