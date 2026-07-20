#!/usr/bin/env python3

"""Run one local-checkpoint SAM3 image inference for smoke testing."""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import torch
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "projects" / "sam3"))

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402
from smoke_test_common import save_predictions, synchronize_cuda  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = args.image.resolve()
    checkpoint = args.checkpoint.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    image = Image.open(image_path).convert("RGB")
    load_start = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=args.device,
    )
    processor = Sam3Processor(
        model,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
    )
    synchronize_cuda(torch)
    load_seconds = time.perf_counter() - load_start

    inference_start = time.perf_counter()
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.device.startswith("cuda")
        else contextlib.nullcontext()
    )
    with autocast_context:
        state = processor.set_image(image)
        state = processor.set_text_prompt(state=state, prompt=args.prompt)
    synchronize_cuda(torch)
    inference_seconds = time.perf_counter() - inference_start

    masks = state["masks"].detach().cpu().numpy()
    if masks.ndim == 4:
        masks = masks[:, 0]
    boxes = state["boxes"].float().detach().cpu().numpy()
    scores = state["scores"].float().detach().cpu().numpy()
    records = [
        {
            "mask": mask,
            "bbox_xyxy": box,
            "score": score,
            "class_name": args.prompt,
            "task": "text_prompt_instance_segmentation",
        }
        for mask, box, score in zip(masks, boxes, scores)
    ]

    result_path = save_predictions(
        output_dir=args.output_dir,
        image=image,
        image_path=image_path,
        model="sam3",
        checkpoint=checkpoint,
        prompt=args.prompt,
        records=records,
        timings={
            "model_load": load_seconds,
            "inference": inference_seconds,
        },
        raw_output_keys=sorted(state.keys()),
    )
    print(f"SAM3 smoke test prepared {len(records)} masks: {result_path}")


if __name__ == "__main__":
    main()
