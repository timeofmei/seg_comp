#!/usr/bin/env python3

"""Run the local SAM3 checkpoint over all static camera images."""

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
from full_comparison_common import (  # noqa: E402
    DEFAULT_TARGET_CLASSES,
    check_output_paths,
    collect_images,
    image_output_dir,
    normalize_instance_masks,
    parse_target_classes,
    target_prompt,
    write_summary,
)
from smoke_test_common import save_predictions, synchronize_cuda  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_TARGET_CLASSES),
        help="Comma-separated target classes.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_root = args.image_root.resolve()
    checkpoint = args.checkpoint.resolve()
    output_root = args.output_root.resolve()
    target_classes = parse_target_classes(args.classes)
    prompt = target_prompt(target_classes)
    images = collect_images(image_root)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    check_output_paths(
        output_root=output_root,
        images=images,
        overwrite=args.overwrite,
    )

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
    model_load_seconds = time.perf_counter() - load_start

    results = []
    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        inference_start = time.perf_counter()
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if args.device.startswith("cuda")
            else contextlib.nullcontext()
        )
        with autocast_context:
            state = processor.set_image(image)
            records = []
            for class_name in target_classes:
                state = processor.set_text_prompt(
                    state=state,
                    prompt=f"{class_name}.",
                )
                masks = normalize_instance_masks(state["masks"].detach().cpu().numpy())
                boxes = state["boxes"].float().detach().cpu().numpy()
                scores = state["scores"].float().detach().cpu().numpy()
                records.extend(
                    {
                        "mask": mask,
                        "bbox_xyxy": box,
                        "score": score,
                        "class_name": class_name,
                        "task": "text_prompt_instance_segmentation",
                    }
                    for mask, box, score in zip(masks, boxes, scores)
                )
        synchronize_cuda(torch)
        inference_seconds = time.perf_counter() - inference_start

        result_path = save_predictions(
            output_dir=image_output_dir(output_root, image_path),
            image=image,
            image_path=image_path,
            model="sam3",
            checkpoint=checkpoint,
            prompt=prompt,
            records=records,
            timings={
                "model_load": model_load_seconds,
                "inference": inference_seconds,
            },
            raw_output_keys=sorted(state.keys()),
        )
        results.append(
            {
                "image_path": str(image_path),
                "result_path": str(result_path),
                "num_instances": len(records),
                "inference_seconds": inference_seconds,
            }
        )
        print(f"[{index}/{len(images)}] SAM3: {image_path.name} -> {len(records)} masks")

    summary_path = write_summary(
        output_root=output_root,
        model="sam3",
        image_root=image_root,
        checkpoint=checkpoint,
        prompt=prompt,
        target_classes=target_classes,
        model_load_seconds=model_load_seconds,
        results=results,
    )
    print(f"SAM3 comparison completed: {len(results)} images -> {summary_path}")


if __name__ == "__main__":
    main()
