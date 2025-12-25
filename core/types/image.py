from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Float, UInt8

from .model import TypedTensor


@dataclass(frozen=True)
class NumpyImage:
    array: UInt8[np.ndarray, "H W C"]

    def to_torch(self) -> TorchImage:
        # Convert HWC to CHW and to float32
        tensor_image = torch.from_numpy(self.array).permute(2, 0, 1).float()
        return TorchImage(tensor=tensor_image)


@dataclass(frozen=True)
class TorchImage(TypedTensor):
    tensor: Float[torch.Tensor, "C H W"]


@dataclass(frozen=True)
class BatchedTorchImage(TypedTensor):
    tensor: Float[torch.Tensor, "B C H W"]
