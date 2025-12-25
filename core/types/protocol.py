from typing import Protocol, Tuple

import torch


class AsTensors(Protocol):
    def as_tensors(self) -> Tuple[torch.Tensor, ...]: ...
