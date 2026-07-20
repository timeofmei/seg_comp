#!/usr/bin/env python3

"""Shared output helpers for the single-image smoke tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


COLORS = (
    (255, 64, 64),
    (64, 160, 255),
    (64, 220, 120),
    (255, 190, 64),
    (190, 96, 255),
    (64, 220, 220),
    (255, 96, 190),
    (160, 160, 255),
)


def synchronize_cuda(torch_module: Any) -> None:
    """Synchronize CUDA when available before recording an elapsed time."""

    if torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]


def _normalize_bbox(bbox: Any, mask: np.ndarray) -> list[float] | None:
    if bbox is None:
        return _bbox_from_mask(mask)
    if hasattr(bbox, "detach"):
        bbox = bbox.detach().cpu().tolist()
    elif hasattr(bbox, "tolist"):
        bbox = bbox.tolist()
    return [float(item) for item in bbox]


def save_predictions(
    *,
    output_dir: str | Path,
    image: Image.Image,
    image_path: str | Path,
    model: str,
    checkpoint: str | Path,
    prompt: str | None,
    records: Iterable[dict[str, Any]],
    timings: dict[str, float],
    raw_output_keys: list[str],
) -> Path:
    """Save masks, an overlay, and one normalized JSON result."""

    output_dir = Path(output_dir)
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    image = image.convert("RGB")
    width, height = image.size
    overlay = image.convert("RGBA")
    normalized_records: list[dict[str, Any]] = []

    for index, record in enumerate(records):
        mask = np.asarray(record["mask"]).astype(bool)
        if mask.ndim != 2:
            raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")
        if mask.shape != (height, width):
            raise ValueError(
                f"Mask shape {mask.shape} does not match image shape {(height, width)}"
            )

        mask_name = f"mask_{index:03d}.png"
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_dir / mask_name)

        color = COLORS[index % len(COLORS)]
        color_layer = np.zeros((height, width, 4), dtype=np.uint8)
        color_layer[mask] = (*color, 92)
        overlay = Image.alpha_composite(overlay, Image.fromarray(color_layer, mode="RGBA"))

        bbox = _normalize_bbox(record.get("bbox_xyxy"), mask)
        normalized: dict[str, Any] = {
            "instance_id": index,
            "class_name": record.get("class_name"),
            "class_id": _to_int(record.get("class_id")),
            "score": _to_float(record.get("score")),
            "bbox_xyxy": bbox,
            "mask_path": str(Path("masks") / mask_name),
        }
        if record.get("mask_score") is not None:
            normalized["mask_score"] = _to_float(record["mask_score"])
        if record.get("task") is not None:
            normalized["task"] = record["task"]
        normalized_records.append(normalized)

    draw = ImageDraw.Draw(overlay)
    for index, record in enumerate(normalized_records):
        bbox = record.get("bbox_xyxy")
        if bbox is None:
            continue
        x0, y0, x1, y1 = [int(round(value)) for value in bbox]
        color = COLORS[index % len(COLORS)]
        label = record.get("class_name") or "segment"
        if record.get("score") is not None:
            label = f"{label} {record['score']:.2f}"
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        draw.text((x0 + 3, y0 + 3), label, fill=color)

    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = output_dir / "overlay.png"
    overlay.convert("RGB").save(overlay_path)

    result = {
        "schema_version": 1,
        "model": model,
        "checkpoint": str(Path(checkpoint).resolve()),
        "image_path": str(Path(image_path).resolve()),
        "image_width": width,
        "image_height": height,
        "prompt": prompt,
        "raw_output_keys": raw_output_keys,
        "num_instances": len(normalized_records),
        "overlay_path": str(overlay_path),
        "timings_seconds": timings,
        "instances": normalized_records,
    }
    result_path = output_dir / "predictions.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result_path
