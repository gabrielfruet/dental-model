import torch
from torch import nn

from core.domain.classification import BatchedClassID, BatchedClassLogits
from core.types.model import ModelDecoder, ModelEncoder

from .base import ClassificationHead


class LinearHead(ClassificationHead):
    def __init__(self, input_dim: int, num_classes: int, layer_norm: bool = False):
        super(LinearHead, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.layer_norm = nn.LayerNorm(input_dim) if layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        return self.linear(x)


class LinearHeadEncoder(ModelEncoder[BatchedClassID, BatchedClassLogits]):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def __call__(self, target: BatchedClassID) -> BatchedClassLogits:
        one_hot = torch.zeros(
            (target.tensor.size(0), self.num_classes), device=target.tensor.device
        )
        one_hot.scatter_(1, target.tensor.unsqueeze(1), 1.0)

        assert one_hot.ndim == 2
        assert one_hot.shape[1] == self.num_classes
        return BatchedClassLogits(one_hot)


class LinearHeadDecoder(ModelDecoder[BatchedClassLogits, BatchedClassID]):
    def __init__(self):
        super().__init__()

    def __call__(self, output: BatchedClassLogits) -> BatchedClassID:
        return BatchedClassID(output.tensor.argmax(dim=1))
