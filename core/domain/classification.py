from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int

from core.domain.image import BatchedTorchImage, NumpyImage, TorchImage
from core.types.model import BatchInput, SingleInput
from core.types.tensor import SemanticTensor


class SingleClassID(SemanticTensor):
    tensor: Int[torch.Tensor, "1"]


class BatchedClassID(SemanticTensor):
    tensor: Int[torch.Tensor, "B"]


class BatchedClassLogits(SemanticTensor):
    tensor: Float[torch.Tensor, "B C"]


@dataclass(frozen=True)
class ClassificationInput(SingleInput[TorchImage, SingleClassID]):
    input: TorchImage
    target: SingleClassID


@dataclass(frozen=True)
class BatchedClassificationInput(BatchInput[BatchedTorchImage, BatchedClassID]):
    input: BatchedTorchImage
    target: BatchedClassID
