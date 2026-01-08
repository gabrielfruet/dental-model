from typing import Any

import torch
from torch import Tensor, nn
from torchvision.tv_tensors import Image

from core.domain.classification import ClassLogits, ClassProbabilities, Label
from core.models.backbones import FeatureProvider
from core.models.decoders import LambdaDecoder
from core.models.encoders import IdentityEncoder
from core.models.heads import BaseHeadModule
from core.models.losses.classification import ClassificationLoss
from core.types.model import Model


class LinearHead(BaseHeadModule[Tensor, ClassLogits]):
    def __init__(
        self, input_dim: int, dropout: float, num_classes: int, layer_norm: bool
    ):
        super().__init__()
        self.num_classes = num_classes
        output_channels = num_classes if num_classes > 2 else 1

        self.net = nn.Sequential(
            nn.Flatten(),
            # nn.LayerNorm(input_dim) if layer_norm else nn.Identity(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_channels),
        )

    def forward(self, x: Tensor) -> ClassLogits:
        return ClassLogits._wrap(self.net(x), num_classes=self.num_classes)

    def __call__(self, x: Tensor) -> ClassLogits:
        return super().__call__(x)


class LinearClassificationModel(
    Model[Image, ClassLogits, Label, Label, ClassProbabilities]
):
    def __init__(
        self,
        backbone: FeatureProvider[Image, Tensor],
        head: BaseHeadModule[Tensor, ClassLogits],
        pooler: nn.Module,
        num_classes: int,
        loss: ClassificationLoss,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.pooler = pooler
        self.encoder = IdentityEncoder[Label]()
        self.decoder = LambdaDecoder[ClassLogits, ClassProbabilities](
            decode_fn=lambda logits: logits.to_class_probs()
        )
        self.loss = loss

    def forward(self, x: Image, training: bool = False) -> ClassLogits:
        features: Tensor = self.backbone.extract_canonical_features(x)
        feat = self.pooler(features)
        logits = self.head(feat)

        return logits
