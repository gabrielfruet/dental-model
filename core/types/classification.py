from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int

from .image import BatchedTorchImage, NumpyImage, TorchImage
from .model import BatchInput, SingleInput, TypedTensor

SingleClassID = Int[torch.Tensor, "1"]
BatchedClassID = Int[torch.Tensor, "B"]
BatchedClassProbabilities = Float[torch.Tensor, "B C"]


@dataclass(frozen=True)
class ClassificationInput(SingleInput[TorchImage, SingleClassID]):
    input: TorchImage
    target: SingleClassID


@dataclass(frozen=True)
class BatchedClassificationInput(BatchInput[BatchedTorchImage, BatchedClassID]):
    input: BatchedTorchImage
    target: BatchedClassID
