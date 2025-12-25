import torch
from torch import nn

from core.models.cls_heads.linear import LinearHead
from core.types.classification import BatchedClassProbabilities, BatchedTorchImage
from core.types.model import Model


class LinearModel(Model[BatchedTorchImage, BatchedClassProbabilities]):
    def __init__(self, backbone: nn.Module, backbone_out_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = LinearHead(input_dim=backbone_out_dim, num_classes=num_classes)

    def forward(self, input: BatchedTorchImage) -> BatchedClassProbabilities:
        x = input.tensor
        features = self.backbone(x)
        logits = self.head(features)
        return logits
