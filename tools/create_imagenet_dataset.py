import sys
from pathlib import Path
from typing import Literal

import click
import cv2
import numpy as np
from tqdm import tqdm

from core.datasets.yolo import YOLOSegmentationDatasetNumpy
from core.domain.segmentation import ClassifiedPolygon


def get_roi_bbox(
    polygon: ClassifiedPolygon, img_h: int, img_w: int, padding_ratio: float
) -> tuple[int, int, int, int]:
    """
    Calculate the bounding box of the polygon with padding.
    Returns (x1, y1, x2, y2).
    """
    # Reshape polygon to (N, 2)
    points = polygon.polygon.reshape(-1, 2)

    # Scale to image dimensions
    points[:, 0] *= img_w
    points[:, 1] *= img_h

    min_x = np.min(points[:, 0])
    max_x = np.max(points[:, 0])
    min_y = np.min(points[:, 1])
    max_y = np.max(points[:, 1])

    width = max_x - min_x
    height = max_y - min_y

    pad_x = width * padding_ratio
    pad_y = height * padding_ratio

    x1 = int(max(0, min_x - pad_x))
    y1 = int(max(0, min_y - pad_y))
    x2 = int(min(img_w, max_x + pad_x))
    y2 = int(min(img_h, max_y + pad_y))

    return x1, y1, x2, y2


def process_split(
    dataset_path: Path,
    output_path: Path,
    split: Literal["train", "val", "test"],
    target_classes: tuple[str, ...],
    padding: float,
):
    try:
        dataset = YOLOSegmentationDatasetNumpy(dataset_path, split=split)
    except Exception:
        # Split might not exist or be empty
        return

    if len(dataset) == 0:
        return

    print(f"Processing {split} split with {len(dataset)} images...")

    # Build class map
    categories = dataset.notes.get("categories", [])
    id_to_name = {cat["id"]: cat["name"] for cat in categories}

    # Filter target class IDs
    if target_classes:
        target_ids = {cat["id"] for cat in categories if cat["name"] in target_classes}
        # Validate that all target classes were found
        found_classes = {cat["name"] for cat in categories if cat["id"] in target_ids}
        missing_classes = set(target_classes) - found_classes
        if missing_classes:
            print(f"Warning: Classes not found in dataset: {missing_classes}")
    else:
        target_ids = set(id_to_name.keys())

    # Create output directories for this split
    split_dir = output_path / split
    for class_id in target_ids:
        class_name = id_to_name[class_id]
        (split_dir / class_name).mkdir(parents=True, exist_ok=True)

    # Process images
    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        img_h, img_w = sample["image"].shape[:2]
        original_filename = dataset.images_path_list[i].stem

        for j, polygon in enumerate(sample["polygons"]):
            if polygon.class_id not in target_ids:
                continue

            x1, y1, x2, y2 = get_roi_bbox(polygon, img_h, img_w, padding)

            # Crop image
            crop = sample["image"][y1:y2, x1:x2]

            if crop.size == 0:
                continue

            class_name = id_to_name[polygon.class_id]
            output_filename = f"{original_filename}_crop_{j}.jpg"
            output_file = split_dir / class_name / output_filename

            cv2.imwrite(str(output_file), crop)


@click.command()
@click.argument(
    "dataset_path", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("output_path", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--target-classes",
    multiple=True,
    help="Target classes to extract. If not provided, all classes are extracted.",
)
@click.option("--padding", default=0.1, help="Padding ratio for ROI (default: 0.1)")
def create_imagenet_dataset(
    dataset_path: Path,
    output_path: Path,
    target_classes: tuple[str, ...],
    padding: float,
):
    """
    Convert a YOLO segmentation dataset to an ImageNet-style classification dataset.
    Extracts ROIs around segmentation masks and saves them into class-specific folders.
    """
    if output_path.exists():
        if not click.confirm(f"Output path {output_path} already exists. Continue?"):
            return

    # Process each split
    for split in ["train", "val", "test"]:
        # Cast split to Literal["train", "val", "test"] for type checker
        split_literal: Literal["train", "val", "test"] = split  # type: ignore
        process_split(dataset_path, output_path, split_literal, target_classes, padding)

    print(f"ImageNet dataset created at {output_path}")


if __name__ == "__main__":
    create_imagenet_dataset()
