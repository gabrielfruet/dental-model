import random
import shutil
from pathlib import Path

import click
import rich


def copy_files(files: list[Path], destination: Path):
    if not files:
        return

    destination.mkdir(parents=True, exist_ok=True)

    # Use rich progress if possible, or click.progressbar
    from rich.progress import track

    for file_path in track(files, description=f"Copying to {destination.name}"):
        shutil.copy2(file_path, destination / file_path.name)


@click.command()
@click.argument(
    "dataset_path", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("output_path", type=click.Path(file_okay=False, path_type=Path))
@click.option("--train-ratio", default=0.7, help="Ratio of images for training")
@click.option("--val-ratio", default=0.2, help="Ratio of images for validation")
@click.option("--test-ratio", default=0.1, help="Ratio of images for testing")
@click.option("--seed", default=42, help="Random seed")
def main(
    dataset_path: Path,
    output_path: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
):
    """
    Split an ImageNet-style dataset (folder per class) into train, val, and test sets.
    """
    # Validate ratios
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5:
        raise click.BadParameter("Ratios must sum to 1.0")

    random.seed(seed)

    # Get all class directories
    class_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    if not class_dirs:
        rich.print(f"[red]No class directories found in {dataset_path}[/red]")
        return

    rich.print(f"Found {len(class_dirs)} classes: {[d.name for d in class_dirs]}")

    for class_dir in class_dirs:
        class_name = class_dir.name
        images = []
        # Support common image extensions
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
            images.extend(class_dir.glob(ext))
            images.extend(class_dir.glob(ext.upper()))

        # Remove duplicates if any (case sensitivity issues on some FS)
        images = sorted(list(set(images)))

        if not images:
            rich.print(
                f"[yellow]No images found for class {class_name}, skipping...[/yellow]"
            )
            continue

        # Shuffle
        random.shuffle(images)

        # Calculate split indices
        n_total = len(images)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        # Remaining goes to test to ensure sum is n_total

        train_files = images[:n_train]
        val_files = images[n_train : n_train + n_val]
        test_files = images[n_train + n_val :]

        rich.print(
            f"Class [bold]{class_name}[/bold]: {n_total} images -> {len(train_files)} train, {len(val_files)} val, {len(test_files)} test"
        )

        # Copy files
        # Structure: output/split/class_name/image.ext
        copy_files(train_files, output_path / "train" / class_name)
        copy_files(val_files, output_path / "val" / class_name)
        copy_files(test_files, output_path / "test" / class_name)

    rich.print("[bold green]Dataset split complete![/bold green]")


if __name__ == "__main__":
    main()
