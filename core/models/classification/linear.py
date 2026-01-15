from typing import Any, Callable

from jaxtyping import Float
from torch import Tensor, nn

from core.models.backbones import FeatureExtractor
from core.models.decoders import LambdaDecoder
from core.models.encoders import IdentityEncoder
from core.ops.functional.classification import logits_to_class_probs
from core.types import Model, TypedModule


class LinearHead(TypedModule):
    def __init__(
        self,
        input_dim: int,
        dropout: float,
        num_classes: int,
        norm_layer: Callable[[], nn.Module] | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.norm_layer = norm_layer() if norm_layer is not None else nn.Identity()
        output_channels = num_classes if num_classes > 2 else 1

        self.net = nn.Sequential(
            nn.Flatten(),
            self.norm_layer,
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_channels),
        )

    def forward(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B N"]:
        return self.net(x)

    def __call__(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B N"]:
        return super().__call__(x)


class LinearClassificationModel(
    Model[
        Float[Tensor, "B C H W"],
        Float[Tensor, "B N"],
        Float[Tensor, "B"],
        Float[Tensor, "B"],
        Float[Tensor, "B N"],
    ]
):
    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        pooler: nn.Module,
        num_classes: int,
        loss: nn.Module,
    ):
        super().__init__()
        if not isinstance(backbone, FeatureExtractor):
            raise TypeError(
                f"Backbone must be an instance of FeatureExtractor, got {type(backbone)}"
            )

        self.backbone = backbone
        self.head = head
        self.pooler = pooler
        self.encoder = IdentityEncoder()
        self.decoder = LambdaDecoder[Float[Tensor, "B N"], Float[Tensor, "B N"]](
            decode_fn=lambda logits: logits_to_class_probs(
                logits, num_classes=num_classes
            )
        )
        self.lossfn = loss

    def loss(
        self, output: Float[Tensor, "B N"], target: Float[Tensor, "B"]
    ) -> Float[Tensor, ""]:
        return self.lossfn(output, target)

    def encode(self, target: Float[Tensor, "B"]) -> Float[Tensor, "B"]:
        return self.encoder(target)

    def decode(self, output: Float[Tensor, "B N"]) -> Float[Tensor, "B N"]:
        return self.decoder(output)

    def forward(
        self, x: Float[Tensor, "B C H W"], training: bool = False
    ) -> Float[Tensor, "B N"]:
        features = self.backbone.extract_canonical_features(x)
        feat = self.pooler(features)
        logits = self.head(feat)

        return logits
