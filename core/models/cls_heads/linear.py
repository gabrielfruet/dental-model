import torch
from torch import nn

from core.domain.classification import BatchedClassID, BatchedClassProbabilities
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


class LinearHeadEncoder(ModelEncoder[BatchedClassID, BatchedClassProbabilities]):
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def __call__(self, target: BatchedClassID) -> BatchedClassProbabilities:
        one_hot = torch.zeros((target.size(0), self.num_classes), device=target.device)
        one_hot.scatter_(1, target.unsqueeze(1), 1.0)

        assert one_hot.ndim == 2
        assert one_hot.shape[1] == self.num_classes
        return one_hot


class LinearHeadDecoder(ModelDecoder[BatchedClassProbabilities, BatchedClassID]):
    def __init__(self):
        super().__init__()

    def __call__(self, output: BatchedClassProbabilities) -> BatchedClassID:
        return output.argmax(dim=1)
