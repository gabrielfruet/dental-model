from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt
import torch
from jaxtyping import Float, UInt8

from core.domain.image import BatchedTorchImage, NumpyImage, TorchImage
from core.types.model import BatchInput, SingleInput
from core.types.tensor import SemanticTensor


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
class NumpySegmentationMask:
    array: Float[np.ndarray, "H W N"]

    def to_torch(self) -> TorchSegmentationMask:
        tensor_mask = torch.from_numpy(self.array).permute(2, 0, 1).float()
        return TorchSegmentationMask(tensor=tensor_mask)


class TorchSegmentationMask(SemanticTensor):
    tensor: Float[torch.Tensor, "H W N"]


class BatchedTorchSegmentationMask(SemanticTensor):
    tensor: Float[torch.Tensor, "B N H W"]


@dataclass(frozen=True)
class SegmentationSample:
    image: NumpyImage
    polygons: list[ClassifiedPolygon]
    num_classes: int
    mask: NumpySegmentationMask = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.image, NumpyImage):
            raise TypeError("Image must be an instance of NumpyImage.")

        if not isinstance(self.num_classes, int) or self.num_classes <= 0:
            raise ValueError("Number of classes must be a positive integer.")

        object.__setattr__(
            self, "mask", NumpySegmentationMask(self.rasterize(self.num_classes))
        )

        if not isinstance(self.mask, NumpySegmentationMask):
            raise TypeError("Mask must be an instance of NumpySegmentationMask.")

    def rasterize(
        self,
        num_classes: int,
    ) -> npt.NDArray[np.float32]:
        """
        Converts polygons to a dense mask numpy array of shape (H, W, C).
        This format is compatible with Albumentations.
        """
        height, width = self.image.array.shape[:2]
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
class SegmentationInput(SingleInput[TorchImage, TorchSegmentationMask]):
    input: TorchImage
    target: TorchSegmentationMask


@dataclass(frozen=True)
class SegmentationBatchedInput(
    BatchInput[BatchedTorchImage, BatchedTorchSegmentationMask]
):
    input: BatchedTorchImage
    target: BatchedTorchSegmentationMask

    def to(self, device: torch.device) -> SegmentationBatchedInput:
        return SegmentationBatchedInput(
            input=self.input.to(device), target=self.target.to(device)
        )
