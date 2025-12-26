import json
from pathlib import Path
from typing import Literal

import albumentations as A
import cv2
import numpy as np
import numpy.typing as npt
import torch

from core.domain.image import BatchedTorchImage, NumpyImage, TorchImage
from core.domain.segmentation import (
    ClassifiedPolygon,
    NumpySegmentationMask,
    SegmentationInput,
    SegmentationSample,
)


class YOLOSegmentationDatasetNumpy:
    def __init__(
        self, dataset_dir: Path, split: Literal["train", "val", "test"] | None = None
    ):
        if split not in (None, "train", "val", "test"):
            raise ValueError(f"Invalid split value: {split}")

        self.dataset_dir = dataset_dir
        self.data_dir = dataset_dir / split if split is not None else dataset_dir
        self.images_dir = self.data_dir / "images"
        self.masks_dir = self.data_dir / "labels"
        self.notes_path = dataset_dir / "notes.json"

        self.notes = json.loads(self.notes_path.read_text())
        self.images_path_list = sorted(self.images_dir.glob("*"))
        self.masks_path_list = sorted(self.masks_dir.glob("*"))

    @property
    def num_classes(self) -> int:
        return len(self.notes["categories"])

    @staticmethod
    def _load_image(image_path: Path) -> NumpyImage:
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        return NumpyImage(np.array(image, dtype=np.uint8))

    @staticmethod
    def _parse_polygon_line(line: str) -> ClassifiedPolygon:
        sep_by_space = line.strip().split(" ")
        cls_id = int(sep_by_space[0])
        polygon = np.array([float(x) for x in sep_by_space[1:]], dtype=np.float32)
        return ClassifiedPolygon(polygon=polygon, class_id=cls_id)

    def _load_polygons(self, ann_path: Path) -> list[ClassifiedPolygon]:
        content = ann_path.read_text()
        polygons = []
        for line in content.strip().split("\n"):
            if not line.strip():
                continue
            polygons.append(self._parse_polygon_line(line))
        return polygons

    def __len__(self) -> int:
        return len(self.images_path_list)

    def __getitem__(self, index: int) -> SegmentationSample:
        image = self._load_image(self.images_path_list[index])
        polygons = self._load_polygons(self.masks_path_list[index])
        return SegmentationSample(
            image=image, polygons=polygons, num_classes=self.num_classes
        )


class YOLOSegmentationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        image_size: tuple[int, int] = (640, 640),
        transform: A.Compose | None = None,
    ):
        self.numpy_dataset = YOLOSegmentationDatasetNumpy(dataset_dir)
        if transform is None:
            self.transform = A.Compose(
                [A.Resize(height=image_size[0], width=image_size[1])]
            )
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.numpy_dataset)

    def __getitem__(self, index: int) -> SegmentationInput:
        sample = self.numpy_dataset[index]

        if self.transform:
            transformed = self.transform(
                image=sample.image.array, mask=sample.mask.array
            )
            image = NumpyImage(transformed["image"])
            mask = NumpySegmentationMask(transformed["mask"])
        else:
            image = sample.image
            mask = sample.mask

        return SegmentationInput(input=image.to_torch(), target=mask.to_torch())
