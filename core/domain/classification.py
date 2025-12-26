from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int

from core.domain.image import BatchedTorchImage, NumpyImage, TorchImage
from core.types.model import BatchInput, SingleInput
from core.types.tensor import SemanticTensor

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
