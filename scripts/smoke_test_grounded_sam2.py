#!/usr/bin/env python3

"""Run one local Grounding DINO + SAM2 image inference for smoke testing."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_convert


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = REPO_ROOT / "projects" / "grounded-sam2"
sys.path.insert(0, str(PROJECT_ROOT))

from grounding_dino.groundingdino.util.inference import (  # noqa: E402
    load_image,
    load_model,
    predict,
)
from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402
from full_comparison_common import normalize_instance_masks  # noqa: E402
from smoke_test_common import save_predictions, synchronize_cuda  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--prompt", required=True, help="Use lowercase phrases ending in periods.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sam2-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "sam2.1_hiera_large.pt",
    )
    parser.add_argument(
        "--sam2-config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument(
        "--grounding-dino-config",
        type=Path,
        default=PROJECT_ROOT / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    )
    parser.add_argument(
        "--grounding-dino-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "gdino_checkpoints/groundingdino_swint_ogc.pth",
    )
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image.resolve()
    sam2_checkpoint = args.sam2_checkpoint.resolve()
    dino_config = args.grounding_dino_config.resolve()
    dino_checkpoint = args.grounding_dino_checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    for path in (image_path, sam2_checkpoint, dino_config, dino_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    image = Image.open(image_path).convert("RGB")
    # SAM2's Hydra config search path is rooted at the Grounded SAM2 project.
    os.chdir(PROJECT_ROOT)
    load_start = time.perf_counter()
    sam2_model = build_sam2(args.sam2_config, str(sam2_checkpoint), device=args.device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)
    grounding_model = load_model(
        model_config_path=str(dino_config),
        model_checkpoint_path=str(dino_checkpoint),
        device=args.device,
    )
    synchronize_cuda(torch)
    load_seconds = time.perf_counter() - load_start

    image_source, image_tensor = load_image(str(image_path))
    height, width = image_source.shape[:2]
    sam2_predictor.set_image(image_source)

    inference_start = time.perf_counter()
    with torch.inference_mode():
        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image_tensor,
            caption=args.prompt,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            device=args.device,
        )
        scale = torch.tensor([width, height, width, height], dtype=boxes.dtype)
        input_boxes = box_convert(
            boxes=boxes * scale,
            in_fmt="cxcywh",
            out_fmt="xyxy",
        ).cpu().numpy()

        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if args.device.startswith("cuda")
            else contextlib.nullcontext()
        )
        with autocast_context:
            if len(input_boxes) > 0:
                masks, mask_scores, _ = sam2_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_boxes,
                    multimask_output=False,
                )
            else:
                masks = np.empty((0, height, width), dtype=bool)
                mask_scores = np.empty((0,), dtype=np.float32)
    synchronize_cuda(torch)
    inference_seconds = time.perf_counter() - inference_start

    masks = normalize_instance_masks(masks)
    confidences = confidences.detach().cpu().numpy()
    labels = list(labels)
    records = [
        {
            "mask": mask,
            "bbox_xyxy": box,
            "score": confidence,
            "mask_score": mask_score,
            "class_name": label,
            "task": "grounded_instance_segmentation",
        }
        for mask, box, confidence, mask_score, label in zip(
            masks,
            input_boxes,
            confidences,
            mask_scores,
            labels,
        )
    ]

    result_path = save_predictions(
        output_dir=output_dir,
        image=image,
        image_path=image_path,
        model="grounded-sam2",
        checkpoint=sam2_checkpoint,
        prompt=args.prompt,
        records=records,
        timings={
            "model_load": load_seconds,
            "inference": inference_seconds,
        },
        raw_output_keys=["boxes", "confidences", "labels", "masks", "mask_scores"],
    )
    print(f"Grounded SAM2 smoke test prepared {len(records)} masks: {result_path}")


if __name__ == "__main__":
    main()
