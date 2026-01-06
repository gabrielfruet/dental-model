from typing import Any

import torch
from torch import nn
from torchvision.tv_tensors import Image

from core.domain.classification import ClassLogits, ClassProbabilities, Label
from core.models.backbones import BackboneBase, FeatureProvider
from core.models.decoders import LambdaDecoder
from core.models.encoders import IdentityEncoder, LambdaEncoder
from core.types.model import BaseModule, ModelLoss, OutputDecoder


class LinearHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, layer_norm: bool = False):
        super(LinearHead, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.layer_norm = nn.LayerNorm(input_dim) if layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        return self.linear(x)


class CrossEntropyLoss(ModelLoss[ClassLogits, Label]):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, output: ClassLogits, target: Label) -> torch.Tensor:
        return self.loss_fn(output, target)


class LinearClassificationModel(
    BaseModule[Image, ClassLogits, Label, Label, ClassProbabilities]
):
    def __init__(self, backbone: FeatureProvider, num_classes: int):
        super().__init__()
        self.backbone = backbone
        output_dim = backbone.num_out_channels

        self.head = LinearHead(output_dim, num_classes)
        self.encoder = IdentityEncoder[Label]()
        self.decoder = LambdaDecoder[ClassLogits, ClassProbabilities](
            decode_fn=lambda logits: logits.to_class_probs()
        )
        self.loss = CrossEntropyLoss()

    def forward(
        self, x: Image, target: Label | None = None, return_loss: bool = False
    ) -> ClassProbabilities | torch.Tensor:
        feats = self.backbone.extract_canonical_features(x)
        logits = self.head(feats)

        if return_loss:
            if target is None:
                raise ValueError("Target must be provided when return_loss is True.")

            return self.loss(logits, self.encoder(target))

        return self.decoder(logits)
