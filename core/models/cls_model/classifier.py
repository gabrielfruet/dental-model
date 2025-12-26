import torch
from torch import nn

from core.domain.classification import BatchedClassProbabilities, BatchedTorchImage
from core.models.cls_heads.base import ClassificationHead
from core.types.model import Model


class Classifier(Model[BatchedTorchImage, BatchedClassProbabilities]):
    def __init__(self, backbone: nn.Module, head: ClassificationHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, input: BatchedTorchImage) -> BatchedClassProbabilities:
        x = input.tensor
        features = self.backbone(x)
        logits = self.head(features)
        return logits
