#!/usr/bin/env python3

"""Run one local Mask2Former image inference for smoke testing."""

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
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-file", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def category_name(metadata, category_id: int, isthing: bool) -> str:
    names = metadata.thing_classes if isthing else metadata.stuff_classes
    if 0 <= category_id < len(names):
        return names[category_id]
    return str(category_id)


def main() -> None:
    args = parse_args()
    image_path = args.image.resolve()
    config_file = args.config_file.resolve()
    checkpoint = args.checkpoint.resolve()
    for path in (image_path, config_file, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    image = Image.open(image_path).convert("RGB")
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"OpenCV failed to read {image_path}")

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
    load_seconds = time.perf_counter() - load_start

    inference_start = time.perf_counter()
    outputs = predictor(image_bgr)
    synchronize_cuda(torch)
    inference_seconds = time.perf_counter() - inference_start

    metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])
    records = []
    if "panoptic_seg" in outputs:
        panoptic_seg, segments_info = outputs["panoptic_seg"]
        panoptic_seg = panoptic_seg.detach().cpu().numpy()
        for segment in segments_info:
            segment_id = int(segment["id"])
            category_id = int(segment["category_id"])
            isthing = bool(segment.get("isthing", False))
            records.append(
                {
                    "mask": panoptic_seg == segment_id,
                    "bbox_xyxy": None,
                    "score": segment.get("score"),
                    "class_id": category_id,
                    "class_name": category_name(metadata, category_id, isthing),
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
            records.append(
                {
                    "mask": mask,
                    "bbox_xyxy": box,
                    "score": score,
                    "class_id": class_id,
                    "class_name": category_name(metadata, class_id, True),
                    "task": "instance_segmentation",
                }
            )

    result_path = save_predictions(
        output_dir=args.output_dir,
        image=image,
        image_path=image_path,
        model="mask2former",
        checkpoint=checkpoint,
        prompt=None,
        records=records,
        timings={
            "model_load": load_seconds,
            "inference": inference_seconds,
        },
        raw_output_keys=sorted(outputs.keys()),
    )
    print(f"Mask2Former smoke test prepared {len(records)} masks: {result_path}")


if __name__ == "__main__":
    main()
