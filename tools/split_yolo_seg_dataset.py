import random
import shutil
import sys
from pathlib import Path

import click

from core.datasets.yolo import YOLOSegmentationDatasetNumpy


def copy_split_files(pairs, output_path, split_name):
    if not pairs:
        return

    images_dir = output_path / split_name / "images"
    labels_dir = output_path / split_name / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with click.progressbar(pairs, label=f"Copying {split_name} files") as bar:
        for img_path, mask_path in bar:
            shutil.copy2(img_path, images_dir / img_path.name)
            shutil.copy2(mask_path, labels_dir / mask_path.name)


@click.command()
@click.argument(
    "dataset_path", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("output_path", type=click.Path(file_okay=False, path_type=Path))
@click.option("--train-ratio", default=0.7, help="Ratio of images for training")
@click.option("--val-ratio", default=0.2, help="Ratio of images for validation")
@click.option("--test-ratio", default=0.1, help="Ratio of images for testing")
@click.option("--seed", default=42, help="Random seed")
def split_dataset(
    dataset_path: Path,
    output_path: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
):
    """
    Split a YOLO segmentation dataset into train, val, and test sets.
    """
    # Validate ratios
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5:
        raise click.BadParameter("Ratios must sum to 1.0")

    random.seed(seed)

    # Load dataset to get file paths
    try:
        dataset = YOLOSegmentationDatasetNumpy(dataset_path)
    except Exception as e:
        raise click.ClickException(f"Failed to load dataset: {e}") from e

    images = dataset.images_path_list
    masks = dataset.masks_path_list

    if len(images) != len(masks):
        click.echo(
            f"Warning: Number of images ({len(images)}) and masks ({len(masks)}) do not match.",
            err=True,
        )

    # Pair images and masks assuming they are sorted and match
    # YOLOSegmentationDatasetNumpy sorts them in __init__
    data_pairs = list(zip(images, masks))
    random.shuffle(data_pairs)

    n_total = len(data_pairs)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    # n_test = n_total - n_train - n_val

    train_pairs = data_pairs[:n_train]
    val_pairs = data_pairs[n_train : n_train + n_val]
    test_pairs = data_pairs[n_train + n_val :]

    click.echo(f"Total images: {n_total}")
    click.echo(f"Train: {len(train_pairs)}")
    click.echo(f"Val: {len(val_pairs)}")
    click.echo(f"Test: {len(test_pairs)}")

    # Create output directories
    if output_path.exists():
        click.confirm(
            f"Output path {output_path} already exists. Overwrite?", abort=True
        )
        shutil.rmtree(output_path)

    copy_split_files(train_pairs, output_path, "train")
    copy_split_files(val_pairs, output_path, "val")
    copy_split_files(test_pairs, output_path, "test")

    # Copy notes.json if it exists
    if dataset.notes_path.exists():
        shutil.copy2(dataset.notes_path, output_path / "notes.json")
        click.echo("Copied notes.json")

    click.echo(f"Dataset split successfully to {output_path}")


if __name__ == "__main__":
    split_dataset()
