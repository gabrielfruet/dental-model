import torch
from jaxtyping import Float, Int
from torch import Tensor, Type, nn
from torchvision.ops import sigmoid_focal_loss

from core.types import TypedModule


class CrossEntropyLoss(TypedModule):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self, output: Float[Tensor, "B N"], target: Int[Tensor, "B"]
    ) -> Float[Tensor, ""]:
        return self.loss_fn(output, target)


class BCELoss(TypedModule):
    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    def forward(
        self, output: Float[Tensor, "B N"], target: Int[Tensor, "B"]
    ) -> Float[Tensor, ""]:
        if output.size(-1) == 1:
            output = output.squeeze(-1)

        return self.loss_fn(output, target.float())


class SigmoidFocalLoss(TypedModule):
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        pos_weight: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = torch.tensor(pos_weight)
        self.focal_loss = sigmoid_focal_loss

    def forward(
        self, output: Float[Tensor, "B N"], target: Int[Tensor, "B"]
    ) -> Float[Tensor, ""]:
        if output.size(-1) == 1:
            output = output.squeeze(-1)

        loss = self.focal_loss(
            inputs=output,
            targets=target.float(),
            alpha=self.alpha,
            gamma=self.gamma,
            reduction="none",
        )

        if self.pos_weight != 1.0:
            pos_mask = target == 1
            loss[pos_mask] = loss[pos_mask] * self.pos_weight

        return loss.mean()
