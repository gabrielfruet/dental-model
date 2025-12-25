from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Float, UInt8


@dataclass(frozen=True)
class ClassifiedPolygon:
    polygon: npt.NDArray[np.float32]
    class_id: int

    def __post_init__(self) -> None:
        if (
            self.polygon.ndim != 1
            or self.polygon.size < 6
            or self.polygon.size % 2 != 0
        ):
            raise ValueError(
                "Polygon must be a 1D array with at least 3 points (6 values) and an even number of values."
            )

        if not np.issubdtype(self.polygon.dtype, np.floating):
            raise TypeError("Polygon array must be of float type.")

        if not isinstance(self.class_id, int) or self.class_id < 0:
            raise ValueError("Class ID must be a non-negative integer.")


@dataclass(frozen=True)
class SegmentationSample:
    image: UInt8[np.ndarray, "H W 3"]
    polygons: list[ClassifiedPolygon]
    num_classes: int
    mask: Float[np.ndarray, "H W N"] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("Image must be a HxWx3 array.")

        if not np.issubdtype(self.image.dtype, np.uint8):
            raise TypeError("Image array must be of uint8 type.")

        if not isinstance(self.num_classes, int) or self.num_classes <= 0:
            raise ValueError("Number of classes must be a positive integer.")

        object.__setattr__(self, "mask", self.rasterize(self.num_classes))

    def rasterize(
        self,
        num_classes: int,
    ) -> npt.NDArray[np.float32]:
        """
        Converts polygons to a dense mask numpy array of shape (H, W, C).
        This format is compatible with Albumentations.
        """
        height, width = self.image.shape[:2]
        mask = np.zeros((height, width, num_classes), dtype=np.float32)

        for classified_polygon in self.polygons:
            polygon = classified_polygon.polygon.copy()
            polygon[0::2] *= width
            polygon[1::2] *= height

            points = polygon.reshape(-1, 1, 2).astype(np.int32)

            class_mask = np.zeros((height, width), dtype=np.float32)
            cv2.fillPoly(class_mask, [points], color=(1.0,))

            mask[:, :, classified_polygon.class_id] = np.maximum(
                mask[:, :, classified_polygon.class_id], class_mask
            )

        return mask


@dataclass(frozen=True)
class SegmentationInput:
    image: Float[torch.Tensor, "C H W"]
    mask: Float[torch.Tensor, "N H W"]

    @classmethod
    def from_image_and_mask(
        cls, image: UInt8[np.ndarray, "H W 3"], mask: Float[np.ndarray, "H W N"]
    ) -> SegmentationInput:
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()
        return cls(image=image_tensor, mask=mask_tensor)


@dataclass(frozen=True)
class SegmentationBatchedInput:
    images: Float[torch.Tensor, "B C H W"]
    masks: Float[torch.Tensor, "B N H W"]

    @classmethod
    def collate(cls, batch: list[SegmentationInput]) -> SegmentationBatchedInput:
        images = torch.stack([item.image for item in batch], dim=0)
        masks = torch.stack([item.mask for item in batch], dim=0)
        return SegmentationBatchedInput(images=images, masks=masks)
