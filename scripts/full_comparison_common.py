#!/usr/bin/env python3

"""Shared helpers for the full-image comparison runners."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_CLASS_CONFIG = REPO_ROOT / "config" / "full_comparison_targets.txt"
DEFAULT_TARGET_CLASSES = tuple(
    item.strip()
    for item in TARGET_CLASS_CONFIG.read_text(encoding="utf-8").split(",")
    if item.strip()
)


def collect_images(image_root: str | Path) -> list[Path]:
    """Collect the first static frame from every camera directory."""

    image_root = Path(image_root).resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_root}")

    def natural_key(path: Path) -> list[Any]:
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path))
        ]

    images = sorted(image_root.glob("cam_*/frame_00000.jpg"), key=natural_key)
    if not images:
        raise FileNotFoundError(
            f"No camera images found under {image_root} "
            "with pattern cam_*/frame_00000.jpg"
        )
    return images


def parse_target_classes(value: str) -> list[str]:
    """Parse a comma-separated list of canonical target classes."""

    classes = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not classes:
        raise ValueError("At least one target class is required")
    if len(classes) != len(set(classes)):
        raise ValueError(f"Target classes must be unique: {classes}")
    return classes


def target_prompt(classes: Iterable[str]) -> str:
    """Format canonical classes as the period-separated grounding prompt."""

    return " ".join(f"{class_name}." for class_name in classes)


def canonical_grounded_label(label: str, target_classes: Iterable[str]) -> str | None:
    """Map a Grounding DINO label to the canonical comparison class."""

    label = label.strip().lower().rstrip(".")
    aliases = {"desk": "table", "dining table": "table"}
    canonical = aliases.get(label, label)
    return canonical if canonical in set(target_classes) else None


def canonical_mask2former_label(label: str) -> str:
    """Map COCO panoptic labels to the comparison vocabulary."""

    label = label.strip().lower()
    return {"dining table": "table", "table-merged": "table"}.get(label, label)


def image_output_dir(output_root: str | Path, image_path: str | Path) -> Path:
    """Return the output directory corresponding to one camera image."""

    return Path(output_root).resolve() / Path(image_path).parent.name


def normalize_instance_masks(masks: Any) -> np.ndarray:
    """Normalize SAM-style masks to an ``(instances, height, width)`` array."""

    masks = np.asarray(masks)
    if masks.ndim == 4:
        if masks.shape[1] == 1:
            masks = masks[:, 0]
        elif masks.shape[0] == 1:
            masks = masks[0]
        else:
            raise ValueError(f"Unsupported mask shape: {masks.shape}")
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape (N, H, W), got {masks.shape}")
    return masks


def check_output_paths(
    *,
    output_root: str | Path,
    images: Iterable[Path],
    overwrite: bool,
) -> None:
    """Prevent accidental reuse of an existing comparison directory."""

    output_root = Path(output_root).resolve()
    summary_path = output_root / "summary.json"
    existing = []
    if summary_path.exists():
        existing.append(summary_path)

    for image_path in images:
        output_dir = image_output_dir(output_root, image_path)
        if output_dir.exists():
            existing.append(output_dir)

    if existing and not overwrite:
        listed = "\n".join(f"  {path}" for path in existing[:5])
        more = "\n  ..." if len(existing) > 5 else ""
        raise FileExistsError(
            "Comparison output already exists; choose another --output-root "
            "or pass --overwrite:\n"
            f"{listed}{more}"
        )


def write_summary(
    *,
    output_root: str | Path,
    model: str,
    image_root: str | Path,
    checkpoint: str | Path,
    prompt: str | None,
    target_classes: list[str],
    model_load_seconds: float,
    results: list[dict[str, Any]],
    unsupported_classes: list[str] | None = None,
) -> Path:
    """Write one machine-readable summary after all images finish."""

    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "model": model,
        "image_root": str(Path(image_root).resolve()),
        "checkpoint": str(Path(checkpoint).resolve()),
        "prompt": prompt,
        "target_classes": target_classes,
        "unsupported_classes": unsupported_classes or [],
        "num_images": len(results),
        "model_load_seconds": model_load_seconds,
        "total_inference_seconds": sum(
            float(result["inference_seconds"]) for result in results
        ),
        "results": results,
    }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path
