from typing import Protocol

import torch
from torch import nn

from core.models.cls_heads.linear import LinearHead
from core.types.classification import BatchedClassProbabilities, BatchedTorchImage
from core.types.model import Model


class DinoV2(Protocol):
    def forward_features(self, x: torch.Tensor) -> dict: ...


class DinoV2LinearModel(Model[BatchedTorchImage, BatchedClassProbabilities]):
    def __init__(self, backbone: DinoV2, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.backbone: DinoV2 = backbone
        self.dropout = nn.Dropout(dropout)
        self.pool = nn.AdaptiveMaxPool1d(1)
        # DINOv2 ViT-B/14 output dim is 768
        self.head = LinearHead(input_dim=768, num_classes=num_classes)

    def forward(self, input: BatchedTorchImage) -> BatchedClassProbabilities:
        x = input.tensor
        # DINOv2 forward pass with is_training=True to get intermediate layers if needed
        # But here we just need the patch tokens
        xdict = self.backbone.forward_features(x)
        x = xdict["x_norm_patchtokens"]

        # Pool features: (B, N, D) -> (B, D, N) -> (B, D, 1) -> (B, D)
        x = x.permute(0, 2, 1)
        x = self.pool(x).squeeze(-1)

        x = self.dropout(x)
        logits = self.head(x)
        return logits
