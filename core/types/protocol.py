from typing import Protocol, Tuple

import torch
from typing_extensions import Self


class TensorFlattable(Protocol):
    @classmethod
    def from_tensors(cls, *tensor: torch.Tensor) -> Self: ...

    def as_tensors(self) -> Tuple[torch.Tensor, ...]: ...
